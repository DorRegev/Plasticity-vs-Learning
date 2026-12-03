"""automata_lib: grammar specs, streams and model-agnostic interpretability tools for 13_automata (Phase 3).

Sections
  1. Grammar specs: one format for every grammar, validity checks, the library of grammars used in Phase 3.
  2. Streams: random / grammar / random streams as prompt dicts (the format of the 06 notebook), mapped to real words,
     with the Bayes-optimal probability of every next word (the theoretical bound) and sanity checks.
  3. Model access: layers, heads, head_dim and GQA groups read from the model config (Llama-style decoders:
     Mistral, Llama, Qwen2, Gemma, ...), so Phase 4 can reuse everything with other models.
  4. Forward passes: logit lens (full-vocabulary and renormalized over the grammar's words), attention capture for
     chosen heads (attention recomputed per head, the model's output is unchanged), mean ablation of heads.
  5. Induction scoring: prefix matching, our copying score (direct path of the attended token), Olsson et al.'s
     OV-circuit copying score (eigenvalues).
  6. Analyses: learning score and lens jump, per-state reading (selectivity, diagonal advantage, counts), the counting
     test (ideal counter, recency counter, fixed preferences, adaptation after a swap), and the Conway add-on (learning
     speed by exposures, chunk strength).

Grammar spec format (a dict):
  name, start, states = {state: [(symbol, next_state, probability), ...]},
  end: strings end with the symbol END, which returns to `start` (an END arc), or by length ("length": (lo, hi),
       RegBench: END is not an arc, the string stops after a length drawn uniformly from lo..hi),
  max_len: strings with more letters are discarded and redrawn (Alamia et al.), or None,
  reading: "state" (per-state reading by the automaton state) or "previous word" (deterministic sequences, as in 11),
  second_half: optional {state: [(symbol, next_state, probability), ...]} with the same arcs and other probabilities,
       used from the middle of the grammar phase on (the swap variant),
  nondeterministic: True if a state has two arcs with the same symbol (Alamia et al. Grammar B),
  source, notes: citation and remarks (see grammars.md).
"""
import hashlib
import math
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

END = "END"

# =====================================================================================================================
# 1. Grammar specs
# =====================================================================================================================


def make_spec(name, start, states, source="", notes="", max_len=None, length=None, reading="state", second_half=None,
              nondeterministic=False, family=""):
  return {"name": name, "start": start, "states": {s: [tuple(a) for a in arcs] for s, arcs in states.items()},
          "max_len": max_len, "length": length, "reading": reading, "second_half": second_half,
          "nondeterministic": nondeterministic, "source": source, "notes": notes, "family": family}


def uniform(arcs):
  """[(symbol, next)] -> [(symbol, next, 1/m)]: every arc equally likely (the convention of every source here)."""
  return [(s, n, 1.0 / len(arcs)) for s, n in arcs]


def letters(spec):
  """The grammar's symbols without END, in a fixed order."""
  return sorted({a[0] for arcs in spec["states"].values() for a in arcs if a[0] != END})


def phase_states(spec, half=0):
  if half == 1 and spec.get("second_half"):
    return {s: [tuple(a) for a in arcs] for s, arcs in spec["second_half"].items()}
  return spec["states"]


def exit_probs(spec, state, half=0):
  """{symbol: probability} of the arcs leaving `state` (arcs with the same symbol are added up)."""
  out = defaultdict(float)
  for sym, _, p in phase_states(spec, half)[state]:
    out[sym] += p
  return dict(out)


def validate_spec(spec):
  """Raises AssertionError if the spec is not a valid probabilistic automaton; returns the list of checks passed."""
  st, start, name = spec["states"], spec["start"], spec["name"]
  checks = []
  assert start in st, f"{name}: start state {start} has no arcs"
  for half in ([0, 1] if spec.get("second_half") else [0]):
    S = phase_states(spec, half)
    assert set(S) == set(st), f"{name}: the second half must have the same states"
    for s, arcs in S.items():
      assert arcs, f"{name}: state {s} has no exit"
      assert all(p > 0 for _, _, p in arcs), f"{name}: state {s} has an arc with probability <= 0"
      assert abs(sum(p for _, _, p in arcs) - 1) < 1e-9, f"{name}: exits of {s} sum to {sum(p for _, _, p in arcs)}"
      for sym, nxt, _ in arcs:
        assert nxt in st, f"{name}: arc {s} -{sym}-> {nxt} leads to an undefined state"
        if sym == END:
          assert nxt == start, f"{name}: END must return to the start state"
          assert spec.get("length") is None, f"{name}: length-based grammars have no END arcs"
      if not spec.get("nondeterministic"):
        syms = [a[0] for a in arcs]
        assert len(syms) == len(set(syms)), f"{name}: state {s} has two arcs with the same symbol"
    if half == 1:
      for s in st:
        assert sorted((a[0], a[1]) for a in st[s]) == sorted((a[0], a[1]) for a in S[s]), f"{name}: second half changes arcs of {s}"
  checks.append("probabilities of every state's exits sum to 1, all > 0")
  seen, frontier = {start}, [start]
  while frontier:
    s = frontier.pop()
    for _, nxt, _ in st[s]:
      if nxt not in seen:
        seen.add(nxt)
        frontier.append(nxt)
  assert seen == set(st), f"{name}: states {set(st) - seen} cannot be reached from the start"
  checks.append("every state is reachable from the start")
  if spec.get("length") is None:
    can_end = {s for s, arcs in st.items() if any(a[0] == END for a in arcs)}
    changed = True
    while changed:
      changed = False
      for s, arcs in st.items():
        if s not in can_end and any(a[1] in can_end for a in arcs):
          can_end.add(s)
          changed = True
    assert can_end == set(st), f"{name}: from {set(st) - can_end} a string can never end"
    checks.append("a string can end from every state")
    if spec.get("max_len"):
      Z = end_within(spec)
      assert Z[start][spec["max_len"]] > 0, f"{name}: no string fits the length limit"
      checks.append(f"strings of at most {spec['max_len']} letters exist (P = {Z[start][spec['max_len']]:.3f} per draw)")
  else:
    lo, hi = spec["length"]
    assert 1 <= lo <= hi
    checks.append(f"strings stop after a length drawn uniformly from {lo}..{hi}")
  if not spec.get("nondeterministic"):
    checks.append("deterministic: the symbols leaving a state are all different")
  else:
    checks.append("NON-deterministic: some state has two arcs with the same symbol (the bound filters over states)")
  return checks


def end_within(spec, half=0):
  """Z[s][r] = probability that a walk from s emits END within r more letters (max_len grammars)."""
  S, R = phase_states(spec, half), spec["max_len"]
  Z = {s: np.zeros(R + 1) for s in S}
  for r in range(R + 1):
    for s, arcs in S.items():
      Z[s][r] = sum(p * (1.0 if sym == END else (Z[nxt][r - 1] if r >= 1 else 0.0)) for sym, nxt, p in arcs)
  return Z


def minimize_dfa(states, alphabet, accepting, start):
  """Moore partition refinement on a complete DFA {state: {symbol: next}}. Returns (new_states, new_start, class_of)."""
  reach, frontier = {start}, [start]
  while frontier:
    s = frontier.pop()
    for x in alphabet:
      n = states[s][x]
      if n not in reach:
        reach.add(n)
        frontier.append(n)
  part = {s: (s in accepting) for s in reach}
  while True:
    sig = {s: (part[s],) + tuple(part[states[s][x]] for x in alphabet) for s in reach}
    ids = {v: i for i, v in enumerate(sorted(set(sig.values()), key=repr))}
    new = {s: ids[sig[s]] for s in reach}
    if len(set(new.values())) == len(set(part.values())):
      part = new
      break
    part = new
  rep = {}
  for s in sorted(reach, key=repr):
    rep.setdefault(part[s], s)
  new_states = {f"M{c}": {x: f"M{part[states[r][x]]}" for x in alphabet} for c, r in rep.items()}
  return new_states, f"M{part[start]}", {s: f"M{part[s]}" for s in reach}


def regbench_spec(seed, shared_symbols=None, n_range=(4, 12), c_range=(4, 18), m_range=(1, 4), length=(1, 50)):
  """A random probabilistic automaton by the procedure of Akyurek et al. (2024, Section 3.1, p. 6):
  n states S1..Sn plus S0; c symbols from a shared set of 18; each state gets m in 1..4 out-edges with distinct symbols
  to distinct other states among S1..Sn; every other symbol leads to S0; the DFA is minimized (S1..Sn accepting);
  every kept edge gets probability 1/m, edges into S0 probability 0; strings start in S0 and have a length drawn
  uniformly from 1..50 (Section 3.2). S0 is taken to receive out-edges like the other states (it is where sampling
  starts)."""
  rng = np.random.default_rng(seed)
  shared = shared_symbols or [chr(ord("A") + i) for i in range(c_range[1])]
  n = int(rng.integers(n_range[0], n_range[1] + 1))
  c = int(rng.integers(c_range[0], c_range[1] + 1))
  alphabet = sorted(rng.choice(shared, size=c, replace=False).tolist())
  S = ["S0"] + [f"S{i}" for i in range(1, n + 1)]
  dfa = {}
  for s in S:
    m = int(rng.integers(m_range[0], m_range[1] + 1))
    targets = [t for t in S[1:] if t != s]
    m = min(m, len(targets), c)
    syms = rng.choice(alphabet, size=m, replace=False).tolist()
    nxts = rng.choice(targets, size=m, replace=False).tolist()
    dfa[s] = {x: "S0" for x in alphabet}
    for x, t in zip(syms, nxts):
      dfa[s][x] = t
  mini, start, cls = minimize_dfa(dfa, alphabet, set(S[1:]), "S0")
  sink = cls["S0"]
  states = {}
  for s, row in mini.items():
    edges = [(x, t) for x, t in row.items() if t != sink]
    if s == sink and s != start:
      continue
    states[s] = edges
  # keep states reachable from the start through kept edges
  reach, frontier = {start}, [start]
  while frontier:
    s = frontier.pop()
    for _, t in states[s]:
      if t not in reach:
        reach.add(t)
        frontier.append(t)
  states = {s: uniform(states[s]) for s in sorted(reach, key=lambda z: (z != start, int(z[1:])))}
  assert all(states[s] for s in states), "a state without out-edges survived minimization"
  return make_spec(f"regbench_{seed}", start, states, length=length, family="RegBench",
                   source="Akyurek, Wang, Kim & Andreas (2024), In-context language learning: architectures and algorithms, "
                          "ICML, arXiv:2401.12973, Section 3.1-3.2, p. 6",
                   notes=f"generated with seed {seed}: n = {n} states (+ S0), c = {c} symbols; "
                         f"{len(states)} states after minimization")


def grammar_library(regbench_seeds=(1, 2, 3)):
  """All Phase 3 grammars (definitions checked against the sources; see grammars.md)."""
  lib = {}
  # ---- our AGL grammar (06) and its controlled variants
  agl_arcs = {"q0": [("0", "q0"), ("1", "q1")], "q1": [("3", "q2"), ("0", "q3"), ("2", "q4")],
              "q2": [(END, "q0"), ("2", "q0")], "q3": [(END, "q0"), ("3", "q0")], "q4": [(END, "q0"), ("1", "q0")]}
  lib["agl"] = make_spec("agl", "q0", {s: uniform(a) for s, a in agl_arcs.items()}, family="ours",
                         source="our AGL grammar (06_transition_memory, cell 8)", notes="every exit equally likely")
  unequal = {"q0": [("0", "q0", 0.2), ("1", "q1", 0.8)],
             "q1": [("3", "q2", 0.7), ("0", "q3", 0.2), ("2", "q4", 0.1)],
             "q2": [(END, "q0", 0.8), ("2", "q0", 0.2)],
             "q3": [(END, "q0", 0.2), ("3", "q0", 0.8)],
             "q4": [(END, "q0", 0.8), ("1", "q0", 0.2)]}
  lib["agl_unequal"] = make_spec("agl_unequal", "q0", unequal, family="ours (variant)",
                                 source="our AGL grammar with unequal exit probabilities (this notebook)",
                                 notes="3-exit state 0.7/0.2/0.1, 2-exit states 0.8/0.2 (which exit is likely varies by state)")
  swapped = {s: [(sym, nxt, p) for (sym, nxt, _), (_, _, p) in zip(arcs, reversed(arcs))] for s, arcs in unequal.items()}
  lib["agl_swap"] = make_spec("agl_swap", "q0", unequal, second_half=swapped, family="ours (variant)",
                              source="our AGL grammar, unequal probabilities that swap halfway through the grammar phase (this notebook)",
                              notes="first half as agl_unequal; from the middle of the grammar phase each state's exit probabilities "
                                    "are reversed (0.8/0.2 -> 0.2/0.8, 0.7/0.2/0.1 -> 0.1/0.2/0.7)")
  # ---- our SRTT sequence (06) and the classic SRTT sequences
  def cycle(seq, name, source, notes, family):
    st = {f"p{i}": [(x, f"p{i + 1}", 1.0)] for i, x in enumerate(seq)}
    st[f"p{len(seq)}"] = [(END, "p0", 1.0)]
    return make_spec(name, "p0", st, reading="previous word", source=source, notes=notes, family=family)
  lib["srtt"] = cycle(list("01220231"), "srtt", "our SRTT sequence (06_transition_memory, cell 20)",
                      "8 items + END per cycle", "ours")
  lib["nissen_bullemer"] = cycle(list("4231324321"), "nissen_bullemer",
                                 "Nissen & Bullemer (1987), Cognitive Psychology 19, 1-32, as given by Cohen, Ivry & Keele (1990), "
                                 "JEP:LMC 16(1), 17-30, p. 18", "10 items; END added after every cycle, as in our SRTT", "SRTT")
  asrt = {}
  pattern = list("1243")
  for i, x in enumerate(pattern):
    asrt[f"P{i + 1}"] = [(x, f"R{i + 1}", 1.0)]
    nxt = f"P{i + 2}" if i < 3 else "E"
    asrt[f"R{i + 1}"] = uniform([(y, nxt) for y in "1234"])
  asrt["E"] = [(END, "P1", 1.0)]
  lib["asrt"] = make_spec("asrt", "P1", asrt, family="SRTT",
                          source="Howard & Howard (1997), Psychology and Aging 12(4), 634-656; pattern example 1r2r4r3r from "
                                 "Howard & Howard (2013), Frontiers in Psychology 4:817",
                          notes="pattern and random items alternate; random items uniform over 4; END added after every 8 items")
  # ---- classic AGL grammars
  lib["reber"] = make_spec("reber", "S1", {
    "S1": uniform([("T", "S2"), ("P", "S3")]), "S2": uniform([("S", "S2"), ("X", "S4")]),
    "S3": uniform([("T", "S3"), ("V", "S5")]), "S4": uniform([("X", "S3"), ("S", "S6")]),
    "S5": uniform([("P", "S4"), ("V", "S6")]), "S6": [(END, "S1", 1.0)]}, family="AGL",
    source="Reber (1967), JVLVB 6, 855-863; diagram as reproduced in Reber (1989), JEP:General 118(3), 219-235, Fig. 1, p. 220",
    notes="arc probabilities not given in the source: uniform; State 6 is terminal (END)")
  lib["ks_a"] = make_spec("ks_a", "S1", {
    "S1": uniform([("X", "S1"), ("V", "S2")]), "S2": uniform([("J", "S3"), ("T", "S5"), ("X", "S4")]),
    "S3": uniform([("T", "S1"), (END, "S1")]), "S4": uniform([("J", "S4"), (END, "S1")]),
    "S5": uniform([("V", "S4"), (END, "S1")])}, family="AGL",
    source="Knowlton & Squire (1996), JEP:LMC 22(1), 169-181, Grammar A, Fig. 1A, p. 172 (from Abrams & Reber, 1989)",
    notes="arc probabilities not given: uniform (the OUT arrows count as one exit each)")
  lib["alamia_a"] = make_spec("alamia_a", "S0", {
    "S0": uniform([("X", "S0"), ("V", "S2")]), "S2": uniform([("J", "S1"), ("T", "S4")]),
    "S1": uniform([("T", "S0"), (END, "S0")]), "S4": uniform([("V", "S3"), (END, "S0")]),
    "S3": uniform([("X", "S2"), ("J", "S3"), (END, "S0")])}, max_len=12, family="AGL",
    source="Alamia, Gauducheau, Paisios & VanRullen (2020), Scientific Reports 10:22172; arXiv:1902.04861, Fig. 1A and "
           "Section 2.1, p. 4",
    notes="arcs chosen at random (uniform); strings of 2 to 12 letters, longer strings discarded")
  lib["alamia_b"] = make_spec("alamia_b", "S0", {
    "S0": uniform([("M", "S1"), ("V", "S2")]), "S1": uniform([("V", "S4"), ("X", "S6")]),
    "S2": uniform([("M", "S6"), ("X", "S5")]), "S3": uniform([("T", "S3"), ("M", "S1"), ("V", "S2")]),
    "S4": uniform([("R", "S7"), ("M", "S6")]), "S5": uniform([("V", "S6"), ("T", "S8")]),
    "S6": uniform([("R", "S3"), ("R", "S7"), ("T", "S8")]), "S7": uniform([("V", "S7"), ("M", "S9"), (END, "S0")]),
    "S8": uniform([("R", "S8"), ("X", "S9"), (END, "S0")]), "S9": [(END, "S0", 1.0)]}, max_len=12,
    nondeterministic=True, family="AGL",
    source="Alamia, Gauducheau, Paisios & VanRullen (2020), Scientific Reports 10:22172; arXiv:1902.04861, Fig. 1A and "
           "Section 2.1, p. 4",
    notes="arcs chosen at random (uniform); strings of 3 to 12 letters, longer discarded; S6 has two R arcs "
          "(to S3 and S7): non-deterministic")
  for seed in regbench_seeds:
    sp = regbench_spec(seed)
    lib[sp["name"]] = sp
  return lib


# =====================================================================================================================
# 2. Streams
# =====================================================================================================================


def _pick(arcs, rng):
  i = rng.choice(len(arcs), p=np.array([a[2] for a in arcs]) / sum(a[2] for a in arcs))
  return arcs[i]


def sample_string(spec, rng, half=0):
  """One string: [(symbol, state before it, state after it)], ending with END."""
  S = phase_states(spec, half)
  while True:
    s, out = spec["start"], []
    if spec.get("length"):
      L = int(rng.integers(spec["length"][0], spec["length"][1] + 1))
      for _ in range(L):
        sym, nxt, _ = _pick(S[s], rng)
        out.append((sym, s, nxt))
        s = nxt
      out.append((END, s, spec["start"]))
      return out
    while True:
      sym, nxt, _ = _pick(S[s], rng)
      out.append((sym, s, nxt))
      s = nxt
      if sym == END:
        break
    if spec.get("max_len") is None or len(out) - 1 <= spec["max_len"]:
      return out


def string_bound(spec, string, half=0, Z=None):
  """Bayes-optimal distribution of every next symbol of one string, given the grammar (and the phase) and the
  string's earlier letters: a filter over states (exact for non-deterministic grammars), with the length rule
  (max_len: conditioned on the string being kept; length: P(END) = P(L = n | L >= n))."""
  S = phase_states(spec, half)
  alpha = {spec["start"]: 1.0}
  dists = []
  for n, (sym_obs, _, _) in enumerate(string):
    dist = defaultdict(float)
    if spec.get("length"):
      lo, hi = spec["length"]
      h = (1.0 / (hi - n + 1)) if lo <= n <= hi else 0.0
      for s, a in alpha.items():
        for sym, _, p in S[s]:
          dist[sym] += a * p * (1 - h)
      if h > 0:
        dist[END] += h
    elif spec.get("max_len"):
      r = spec["max_len"] - n
      for s, a in alpha.items():
        for sym, nxt, p in S[s]:
          dist[sym] += a * p * (1.0 if sym == END else (Z[nxt][r - 1] if r >= 1 else 0.0))
    else:
      for s, a in alpha.items():
        for sym, _, p in S[s]:
          dist[sym] += a * p
    tot = sum(dist.values())
    dist = {k: v / tot for k, v in dist.items()}
    dists.append(dist)
    new = defaultdict(float)
    for s, a in alpha.items():
      for sym, nxt, p in S[s]:
        if sym == sym_obs and sym != END:
          new[nxt] += a * p
    tot = sum(new.values())
    alpha = {k: v / tot for k, v in new.items()} if tot > 0 else {}
  return dists


def random_strings(syms, n_words, rng):
  """The random phase of the 06 notebook: every word uniform over the grammar's symbols (+ END, not right after END)."""
  words, probs = [], []
  while len(words) < n_words:
    first = True
    while True:
      choices = syms if first else syms + [END]
      w = choices[int(rng.integers(len(choices)))]
      words.append(w)
      probs.append({c: 1.0 / len(choices) for c in choices})
      first = False
      if w == END:
        break
  return words, probs


def build_stream(spec, n_random, n_grammar, seed, swap_fraction=0.5):
  """random / grammar / random stream (complete strings; each phase has at least the given number of words).
  Returns a prompt dict in the 06 format plus the state before/after every grammar-phase word and the swap index."""
  rng = np.random.default_rng(seed)
  syms = letters(spec)
  pre, pre_p = random_strings(syms, n_random, rng)
  Zs = {h: end_within(spec, h) for h in (0, 1)} if spec.get("max_len") else {0: None, 1: None}
  g_words, g_probs, g_before, g_after, halves = [], [], [], [], []
  swap_index = None
  half = 0
  while len(g_words) < n_grammar:
    if spec.get("second_half") and half == 0 and len(g_words) >= swap_fraction * n_grammar:
      half = 1
      swap_index = len(pre) + len(g_words)
    string = sample_string(spec, rng, half)
    for (sym, before, after), dist in zip(string, string_bound(spec, string, half, Zs[half])):
      g_words.append(sym)
      g_probs.append(dist)
      g_before.append(before)
      g_after.append(after)
      halves.append(half)
  post, post_p = random_strings(syms, n_random, rng)
  return {"placeholder_prompt": pre + g_words + post, "transition_probabilities": pre_p + g_probs + post_p,
          "structure_state_sequences": g_before, "state_after": g_after, "half": halves,
          "learning_begins": len(pre), "learning_ends": len(pre) + len(g_words), "swap_index": swap_index,
          "grammar": spec["name"], "seed": seed, "letters": syms}


def first_token_id(tokenizer, word):
  return tokenizer.encode(word, return_tensors="pt")[0, 1].item()


def sample_vocab(tokenizer, pool, n, rng, end_word=END):
  """n words from `pool` whose first subword tokens are all different (and different from END's), each mapping back
  to exactly one token when re-encoded (as prepare_lens_inputs requires)."""
  used = {first_token_id(tokenizer, end_word)}
  out = []
  for i in rng.permutation(len(pool)):
    w = pool[int(i)]
    if w == end_word:
      continue
    t = first_token_id(tokenizer, w)
    if t in used:
      continue
    piece = tokenizer.decode(t)
    re_ids = tokenizer.encode([piece], return_tensors="pt", is_split_into_words=True)[0].tolist()
    if len(re_ids) != 2 or re_ids[1] != t:
      continue
    used.add(t)
    out.append(w)
    if len(out) == n:
      return out
  raise ValueError(f"only {len(out)} usable words in the pool for {n} symbols")


def map_stream(prompt, vocab):
  """Adds mapped_prompt and vocab (symbol i of prompt['letters'] -> vocab[i]; END stays END)."""
  word_of = dict(zip(prompt["letters"], vocab))
  out = dict(prompt)
  out["mapped_prompt"] = [END if s == END else word_of[s] for s in prompt["placeholder_prompt"]]
  out["vocab"] = list(vocab)
  out["word_of"] = word_of
  return out


def check_stream(spec, prompt, min_visits=50):
  """Sanity checks of one stream against its spec. Returns a dict of findings; raises AssertionError on a violation."""
  lb, le = prompt["learning_begins"], prompt["learning_ends"]
  syms = prompt["placeholder_prompt"]
  before, after, halves = prompt["structure_state_sequences"], prompt["state_after"], prompt["half"]
  assert len(before) == le - lb == len(after) == len(halves)
  for probs in prompt["transition_probabilities"]:
    assert abs(sum(probs.values()) - 1) < 1e-9, "a next-word distribution does not sum to 1"
  for t, (s, probs) in enumerate(zip(syms, prompt["transition_probabilities"])):
    assert probs.get(s, 0) > 0, f"word {t} ({s}) has probability 0 under its own distribution"
  allowed = set(letters(spec)) | {END}
  for t in list(range(lb)) + list(range(le, len(syms))):
    assert syms[t] in allowed, "random phase uses a symbol outside the grammar's symbol set"
    if syms[t] == END:
      assert t > 0 and syms[t - 1] != END, "random phase: END right after END"
  assert syms[lb - 1] == END and syms[le - 1] == END, "phases must consist of complete strings"
  n_letters, lengths = 0, []
  counts = defaultdict(lambda: defaultdict(int))
  for i in range(le - lb):
    t = lb + i
    S = phase_states(spec, halves[i])
    s, sym = before[i], syms[t]
    if sym == END and spec.get("length"):
      assert after[i] == spec["start"]
    else:
      assert (sym, after[i]) in [(a[0], a[1]) for a in S[s]], f"word {t}: no arc {s} -{sym}-> {after[i]}"
    if i + 1 < le - lb:
      assert after[i] == before[i + 1], f"word {t}: state sequence broken"
    if sym == END:
      assert after[i] == spec["start"], f"word {t}: END must return to the start state"
      lengths.append(n_letters)
      n_letters = 0
    else:
      n_letters += 1
    counts[(halves[i], s)][sym] += 1
  if spec.get("max_len"):
    assert max(lengths) <= spec["max_len"], "a string is longer than the limit"
  if spec.get("length"):
    assert min(lengths) >= spec["length"][0] and max(lengths) <= spec["length"][1]
  worst_z, worst = 0.0, None
  for (half, s), c in counts.items():
    n = sum(c.values())
    if n < min_visits or spec.get("max_len") or spec.get("length"):
      continue  # length rules change the exit frequencies; checked through the bound instead
    for sym, p in exit_probs(spec, s, half).items():
      z = abs(c.get(sym, 0) / n - p) / math.sqrt(p * (1 - p) / n) if 0 < p < 1 else 0.0
      if z > worst_z:
        worst_z, worst = z, (half, s, sym, c.get(sym, 0) / n, p, n)
  assert worst_z < 5, f"exit frequencies far from the spec: {worst}"
  return {"strings": len(lengths), "mean length (letters)": float(np.mean(lengths)), "max length": int(max(lengths)),
          "largest |z| of an exit frequency": round(worst_z, 2)}


def reading_labels(spec, prompt):
  """For every grammar-phase word u: (reading state, symbol). Reading state = the automaton state ('state'), or the
  previous word ('previous word', as 11 did for SRTT)."""
  lb, le = prompt["learning_begins"], prompt["learning_ends"]
  syms = prompt["placeholder_prompt"]
  if spec["reading"] == "previous word":
    return {u: (syms[u - 1], syms[u]) for u in range(lb, le)}
  return {u: (prompt["structure_state_sequences"][u - lb], syms[u]) for u in range(lb, le)}


def reading_exits(spec):
  """{reading state: [symbols that can follow]} (END excluded for length-based grammars)."""
  out = {}
  if spec["reading"] == "previous word":
    succ = defaultdict(set)
    for s, arcs in spec["states"].items():
      for sym, nxt, _ in arcs:
        for sym2, _, _ in spec["states"][nxt]:
          succ[sym].add(sym2)
    return {k: sorted(v) for k, v in succ.items()}
  for s in spec["states"]:
    ex = sorted({a[0] for a in spec["states"][s] if not (a[0] == END and spec.get("length"))})
    out[s] = ex
  return out


def stream_key(prompt):
  return hashlib.md5(("|".join(prompt["mapped_prompt"])).encode()).hexdigest()[:10]


# =====================================================================================================================
# 3. Model access (read from the config)
# =====================================================================================================================


class ModelInfo:
  """Layer/head geometry from the config, and the modules the tools need. Llama-style decoders (model.model.layers[i]
  .self_attn.{q,k,v,o}_proj, input_layernorm, model.model.norm, model.lm_head): Mistral, Llama, Qwen2, Gemma, ..."""

  def __init__(self, model):
    cfg = getattr(model.config, "text_config", None) or model.config
    self.model = model
    self.n_layers = cfg.num_hidden_layers
    self.n_heads = cfg.num_attention_heads
    self.n_kv = getattr(cfg, "num_key_value_heads", None) or self.n_heads
    self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.n_heads
    self.group = self.n_heads // self.n_kv
    self.hidden = cfg.hidden_size
    base = getattr(model, "model", None)
    if base is None or not hasattr(base, "layers"):
      raise NotImplementedError("automata_lib supports Llama-style decoders (model.model.layers); add accessors for others")
    self.base = base

  def layer(self, l):
    return self.base.layers[l]

  def attn(self, l):
    return self.base.layers[l].self_attn

  def o_proj(self, l):
    return self.base.layers[l].self_attn.o_proj

  def v_proj(self, l):
    return self.base.layers[l].self_attn.v_proj

  def in_norm(self, l):
    return self.base.layers[l].input_layernorm

  @property
  def final_norm(self):
    return self.base.norm

  @property
  def lm_head(self):
    return self.model.lm_head

  @property
  def embed(self):
    return self.base.embed_tokens

  @property
  def device(self):
    return self.embed.weight.device

  def __repr__(self):
    return f"{self.n_layers} layers x {self.n_heads} heads (head_dim {self.head_dim}, {self.n_kv} KV heads: groups of {self.group})"


def set_attn_impl(model, impl):
  if hasattr(model, "set_attn_implementation"):
    model.set_attn_implementation(impl)
  else:
    for module in model.modules():
      if hasattr(module, "config") and hasattr(module.config, "_attn_implementation"):
        module.config._attn_implementation = impl


# =====================================================================================================================
# 4. Forward passes: attention capture, logit lens, mean ablation
# =====================================================================================================================

_CAP = {"heads": {}, "callback": None, "rows": None}


def _capture_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
  """The model's normal (sdpa) attention; for watched heads the attention pattern of the chosen query rows is also
  recomputed in float32 (one head at a time) and handed to the callback. The output is not changed."""
  from transformers.integrations.sdpa_attention import sdpa_attention_forward
  out, weights = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
  layer = getattr(module, "layer_idx", None)
  heads = _CAP["heads"].get(layer, [])
  if not heads or _CAP["callback"] is None:
    return out, weights
  assert query.shape[0] == 1 and query.shape[2] == key.shape[2], "capture expects one sequence and no KV cache"
  n_rep = query.shape[1] // key.shape[1]
  scale = scaling if scaling is not None else query.shape[-1] ** -0.5
  T = query.shape[2]
  rows = _CAP["rows"] if _CAP["rows"] is not None else torch.arange(T, device=query.device)
  rows = rows.to(query.device)
  cols = torch.arange(T, device=query.device)
  blocked = cols[None, :] > rows[:, None]
  window = kwargs.get("sliding_window")
  if window:
    blocked |= cols[None, :] <= rows[:, None] - window
  for h in heads:
    kv = h // n_rep
    scores = (query[0, h, rows].float() @ key[0, kv].float().T) * scale
    probs = torch.softmax(scores.masked_fill_(blocked, float("-inf")), dim=-1)
    del scores
    _CAP["callback"](layer, h, probs)
    del probs
  return out, weights


def register_capture():
  from transformers import AttentionInterface
  AttentionInterface.register("automata_capture", _capture_attention)


@contextmanager
def capture_attention(model, heads, callback, rows=None):
  """heads: [(layer, head)]; callback(layer, head, probs) with probs (len(rows), T) float32 attention of those query
  rows (all rows if None)."""
  register_capture()
  by_layer = defaultdict(list)
  for l, h in heads:
    by_layer[int(l)].append(int(h))
  previous = getattr(model.config, "_attn_implementation", "sdpa")
  _CAP.update(heads=dict(by_layer), callback=callback, rows=rows)
  set_attn_impl(model, "automata_capture")
  try:
    yield
  finally:
    _CAP.update(heads={}, callback=None, rows=None)
    set_attn_impl(model, previous if previous != "automata_capture" else "sdpa")


@contextmanager
def capture_head_inputs(info, layers=None):
  """Records the input of o_proj per layer (batch, T, heads*head_dim): every head's output before mixing."""
  store, handles = {}, []
  for l in (range(info.n_layers) if layers is None else layers):
    handles.append(info.o_proj(l).register_forward_pre_hook(lambda m, a, l=l: store.__setitem__(l, a[0].detach())))
  try:
    yield store
  finally:
    for h in handles:
      h.remove()


@contextmanager
def ablate_heads(info, heads, means=None):
  """Replaces each (layer, head)'s slice of the o_proj input with its mean (means: (layers, heads*head_dim)), or with
  zero if means is None. Other heads are untouched."""
  by_layer = defaultdict(list)
  for l, h in heads:
    by_layer[int(l)].append(int(h))
  handles = []
  for l, hs in by_layer.items():
    idx = torch.cat([torch.arange(h * info.head_dim, (h + 1) * info.head_dim) for h in hs])
    repl = None if means is None else torch.as_tensor(means[l])[idx]

    def pre_hook(module, args, idx=idx, repl=repl):
      x = args[0].clone()
      i = idx.to(x.device)
      x[..., i] = 0 if repl is None else repl.to(device=x.device, dtype=x.dtype)
      return (x,) + tuple(args[1:])

    handles.append(info.o_proj(l).register_forward_pre_hook(pre_hook))
  try:
    yield
  finally:
    for h in handles:
      h.remove()


def layer_logits(info, hidden, is_last):
  """Logit lens: the model's final norm + LM head on one layer's hidden state (the last hidden state is already
  normed in HF Llama-style models)."""
  h = hidden if is_last else info.final_norm(hidden)
  return info.lm_head(h).float()


def forward_pass(info, input_ids, cand_ids, target_col, lens=True, watch=(), reader=None, rows=None, ablate=None,
                 means=None):
  """One forward pass of one sequence. Returns
     final_lp: (N, C) final-output log-probabilities (full vocabulary) of the candidate words (row t predicts word t);
     p_full, p_renorm: (layers + 1, N) probability of the correct next word at every layer (logit lens; full
       vocabulary / renormalized over the candidate words), if lens;
     the reader's own results for the watched heads (reader(layer, head, probs) is called during the pass)."""
  model, device = info.model, info.device
  ids = input_ids.to(device)
  cand = torch.as_tensor(cand_ids, device=device)
  tgt = torch.as_tensor(target_col, device=device)
  out = {}
  ctx_capture = capture_attention(model, watch, reader, rows) if watch else _null()
  ctx_ablate = ablate_heads(info, ablate, means) if ablate else _null()
  with torch.no_grad(), ctx_capture, ctx_ablate:
    res = model(input_ids=ids, output_hidden_states=lens, use_cache=False)
    logits = res.logits[0, :-1].float()
    lp = logits[:, cand] - torch.logsumexp(logits, -1, keepdim=True)
    out["final_lp"] = lp.cpu().numpy().astype(np.float32)
    n = lp.shape[0]
    if lens:
      hs = res.hidden_states
      L = len(hs) - 1
      pf, pr = [], []
      for l in range(L + 1):
        if l == L:
          lg = logits
          err = (layer_logits(info, hs[l][0, :-1], True) - logits).abs().max().item()
          assert err < 1e-2, f"lens on the last layer != the model's output (max |diff| {err})"
        else:
          lg = layer_logits(info, hs[l][0, :-1], False)
        clp = lg[:, cand] - torch.logsumexp(lg, -1, keepdim=True)
        pf.append(clp[torch.arange(n, device=device), tgt].exp())
        pr.append(torch.softmax(clp, -1)[torch.arange(n, device=device), tgt])
        del lg, clp
      out["p_full"] = torch.stack(pf).cpu().numpy().astype(np.float32)
      out["p_renorm"] = torch.stack(pr).cpu().numpy().astype(np.float32)
    del res, logits
  return out


@contextmanager
def _null():
  yield


# =====================================================================================================================
# 5. Induction scoring
# =====================================================================================================================


def repeated_random_tokens(n_seqs, length, repeats, token_range, seed=0, bos_id=1):
  g = torch.Generator().manual_seed(seed)
  block = torch.randint(token_range[0], token_range[1], (n_seqs, length), generator=g)
  ids = torch.cat([torch.full((n_seqs, 1), bos_id)] + [block] * repeats, dim=1)
  return ids


def induction_targets(tokens):
  """mask[i, j] = True if position j holds the token right after an earlier occurrence of tokens[i] (j <= i)."""
  n = len(tokens)
  same = tokens[:, None] == tokens[None, :]
  mask = torch.zeros(n, n, dtype=torch.bool)
  mask[:, 1:] = same[:, :-1]
  mask &= torch.arange(n)[None, :] <= torch.arange(n)[:, None]
  return mask


def prefix_matching_scores(info, tokens, first_scored):
  """(layers, heads) mean attention on induction targets (Olsson et al.'s prefix matching), over positions >=
  first_scored of every sequence in `tokens` (n_seqs, T)."""
  scores = torch.zeros(info.n_layers, info.n_heads)
  heads = [(l, h) for l in range(info.n_layers) for h in range(info.n_heads)]
  for seq in tokens:
    mask = induction_targets(seq.cpu())
    rows = [i for i in range(first_scored, len(seq)) if mask[i].any()]
    m = mask[rows].float()

    def cb(l, h, probs, m=m):
      scores[l, h] += (probs.cpu() * m).sum(-1).mean()

    with torch.no_grad(), capture_attention(info.model, heads, cb, rows=torch.tensor(rows)):
      info.model(input_ids=seq[None].to(info.device), use_cache=False)
  return (scores / len(tokens)).numpy()


def copying_scores(info, tokens, first_scored, positions_per_seq=25, seed=0):
  """Our copying score: at sampled positions, the token each head attends to most; where it ranks in the head's
  direct-path logits (its o_proj slice -> final norm -> LM head), scaled to [-1, 1] (+1 = raised most, 0 = chance)."""
  rng = np.random.default_rng(seed)
  total = torch.zeros(info.n_layers, info.n_heads)
  heads = [(l, h) for l in range(info.n_layers) for h in range(info.n_heads)]
  for seq in tokens:
    rows = torch.tensor(sorted(rng.choice(np.arange(first_scored, len(seq)), size=min(positions_per_seq, len(seq) - first_scored), replace=False)))
    top = {}

    def cb(l, h, probs):
      top[(l, h)] = probs.argmax(-1).cpu()

    with torch.no_grad(), capture_attention(info.model, heads, cb, rows=rows), capture_head_inputs(info) as z:
      info.model(input_ids=seq[None].to(info.device), use_cache=False)
    with torch.no_grad():
      for l in range(info.n_layers):
        zr = z[l][0, rows.to(z[l].device)]
        for h in range(info.n_heads):
          x = torch.zeros_like(zr)
          sl = slice(h * info.head_dim, (h + 1) * info.head_dim)
          x[:, sl] = zr[:, sl]
          lg = info.lm_head(info.final_norm(info.o_proj(l)(x))).float()
          target = seq[top[(l, h)]].to(lg.device)
          tl = lg.gather(-1, target[:, None])
          rank = (lg > tl).sum(-1).float()
          total[l, h] += (1 - 2 * rank / (lg.shape[-1] - 1)).mean().cpu()
  return (total / len(tokens)).numpy()


def dense_weight(linear, in_features, dtype, device, chunk=1024):
  """Weight (out, in) as float32, read through the module (works for 8-bit, float16 and float32 layers)."""
  rows = []
  with torch.no_grad():
    for start in range(0, in_features, chunk):
      n = min(chunk, in_features - start)
      eye = torch.zeros(n, in_features, dtype=dtype, device=device)
      eye[torch.arange(n), start + torch.arange(n)] = 1
      rows.append(linear(eye).float())
  return torch.cat(rows).T.contiguous()


def eigen_copying(matrix):
  lam = torch.linalg.eigvals(matrix.detach().double().cpu())
  return float(lam.sum().real / lam.abs().sum())


@torch.no_grad()
def olsson_ov_scores(info, vocab_chunk=4096):
  """Olsson et al. (2022) copying score of every head's OV circuit, W_U N W_O W_V N W_E: sum(eigenvalues) /
  sum(|eigenvalues|), computed on the small (head_dim x head_dim) matrix with the same nonzero eigenvalues."""
  dtype, device = info.embed.weight.dtype, info.device
  W_E, W_U = info.embed.weight, info.lm_head.weight
  V, d = W_E.shape
  M = torch.zeros(d, d, dtype=torch.float32, device=device)
  with torch.no_grad():
    for s in range(0, V, vocab_chunk):
      M += W_E[s:s + vocab_chunk].float().T @ W_U[s:s + vocab_chunk].float()
  Mf = M * info.final_norm.weight.float()[None, :]
  scores = np.zeros((info.n_layers, info.n_heads))
  for l in range(info.n_layers):
    W_V = dense_weight(info.v_proj(l), d, dtype, device)
    W_O = dense_weight(info.o_proj(l), info.n_heads * info.head_dim, dtype, device)
    left = (W_V * info.in_norm(l).weight.float()[None, :]) @ Mf
    for h in range(info.n_heads):
      kv = h // info.group
      small = left[kv * info.head_dim:(kv + 1) * info.head_dim] @ W_O[:, h * info.head_dim:(h + 1) * info.head_dim]
      scores[l, h] = eigen_copying(small)
  return scores


def compute_head_means(info, batches):
  """Mean o_proj input per layer over the given token batches (BOS excluded): (layers, heads * head_dim)."""
  sums = torch.zeros(info.n_layers, info.n_heads * info.head_dim, dtype=torch.float64)
  count = 0
  with torch.no_grad(), capture_head_inputs(info) as z:
    for ids in batches:
      info.model(input_ids=ids.to(info.device), use_cache=False)
      for l in range(info.n_layers):
        sums[l] += z[l][:, 1:].double().sum(dim=(0, 1)).cpu()
      count += z[0][:, 1:].shape[0] * z[0][:, 1:].shape[1]
  return (sums / count).float()


# =====================================================================================================================
# 6. Analyses
# =====================================================================================================================


def mean_ci(x, n_boot=10000, seed=0):
  x = np.asarray(x, dtype=float)
  x = x[np.isfinite(x)]
  if len(x) == 0:
    return np.nan, np.nan, np.nan
  if len(x) == 1:
    return x[0], np.nan, np.nan
  rng = np.random.default_rng(seed)
  boots = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
  return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def fmt_ci(x, d=3, n_boot=10000):
  m, lo, hi = mean_ci(x, n_boot)
  return "n/a" if not np.isfinite(m) else (f"{m:.{d}f}" if not np.isfinite(lo) else f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]")


def gold_probs(prompt):
  return np.array([pr[s] for pr, s in zip(prompt["transition_probabilities"], prompt["placeholder_prompt"])])


def state_chance(spec, prompt):
  """Per grammar-phase position: 1 / number of allowed next symbols (the Bayes-optimal distribution's support)."""
  lb, le = prompt["learning_begins"], prompt["learning_ends"]
  return np.array([1.0 / sum(1 for v in prompt["transition_probabilities"][t].values() if v > 0) for t in range(lb, le)])


def learning_scores(p, prompt, last_n, warmup):
  """(P_last - P_random) / (bound - P_random), with P = probability of the correct next word."""
  lb, le = prompt["learning_begins"], prompt["learning_ends"]
  bound = gold_probs(prompt)[le - last_n:le].mean()
  base = p[..., warmup:lb].mean(-1)
  last = p[..., le - last_n:le].mean(-1)
  return (last - base) / (bound - base), last, base, bound


def jump_layer(norm_curves, n_boot=2000, seed=0):
  """norm_curves: (runs, layers + 1). Layer with the largest one-layer increase of the mean curve, with a bootstrap
  95% interval over runs."""
  def arg(c):
    return int(np.argmax(np.diff(c))) + 1
  rng = np.random.default_rng(seed)
  boots = [arg(norm_curves[rng.integers(0, len(norm_curves), len(norm_curves))].mean(0)) for _ in range(n_boot)]
  return arg(norm_curves.mean(0)), np.percentile(boots, 2.5), np.percentile(boots, 97.5), np.diff(norm_curves.mean(0)).max()


def reading_records(spec, prompt, final_lp, cand_cols, head_masses, groups, recency=(1, 3, 10), include_own=False):
  """Per-state reading of one run (the 11 notebook's records, for any grammar).
  head_masses: {head name: (n_q, E) attention on the earlier words of each exit of the query's reading state (column j
  = exit j of reading_exits(spec)[state], from exit_label_index); rows = query positions t = lb..le-1.
  groups: {group name: [head names]}, pooled by adding the masses.
  Returns {reading state: {key: array}} with, per position t in a state with >= 2 exits and an earlier visit:
    actual (index of the exit that comes next), c (running shares of the exits among earlier visits), c{k} (last k),
    n_seen, b (output split over the exits), p_true (the phase's exit probabilities; 'state' reading only), half,
    and per head/group a:{name} (attention split over the exits) and frac:{name} (attention on the exits' earlier
    words), frac_even (the share even attention over all earlier positions would give)."""
  lb, le = prompt["learning_begins"], prompt["learning_ends"]
  labels = reading_labels(spec, prompt)
  exits = reading_exits(spec)
  history = defaultdict(list)
  offset = 1 if include_own else 2  # history = words u <= t - offset (the query's own word t-1 is excluded)
  masses = dict(head_masses)
  for g, names in groups.items():
    masses[g] = sum(head_masses[n].astype(np.float32) for n in names)
  scale = {n: 1 for n in head_masses} | {g: len(names) for g, names in groups.items()}
  recs = defaultdict(lambda: defaultdict(list))
  for t in range(lb, le):
    u = t - offset
    if u >= lb and labels[u][1] in exits.get(labels[u][0], []):
      history[labels[u][0]].append(labels[u][1])
    state, actual = labels[t]
    ex = exits.get(state)
    if ex is None or len(ex) < 2 or actual not in ex or not history[state]:
      continue
    seen = history[state]
    r = recs[state]
    i = t - lb
    r["t"].append(t)
    r["actual"].append(ex.index(actual))
    r["n_seen"].append(len(seen))
    r["c"].append([seen.count(e) / len(seen) for e in ex])
    for k in recency:
      last = seen[-k:]
      r[f"c{k}"].append([last.count(e) / len(last) for e in ex])
    lp = final_lp[t, [cand_cols[e] for e in ex]].astype(np.float64)
    r["b"].append(np.exp(lp - lp.max()) / np.exp(lp - lp.max()).sum())
    half = prompt["half"][i]
    if spec["reading"] == "state":
      pe = exit_probs(spec, state, half)
      r["p_true"].append([pe.get(e, 0.0) for e in ex])
    r["half"].append(half)
    r["frac_even"].append(len(seen) / (t + 1))
    for name, m in masses.items():
      mass = m[i, :len(ex)].astype(np.float64)
      r[f"frac:{name}"].append(mass.sum() / scale[name])
      r[f"a:{name}"].append(mass / mass.sum() if mass.sum() > 0 else np.full(len(ex), np.nan))
  return {s: {k: np.array(v) for k, v in r.items()} for s, r in recs.items()}


def label_order(spec):
  """Fixed list of (reading state, symbol) labels."""
  ex = reading_exits(spec)
  return [(s, e) for s in sorted(ex) for e in ex[s]]


def label_matrix(spec, prompt, T):
  """Source matrix (n_labels, T): one-hot of input position u + 1 (BOS first) of every grammar-phase word u, by its
  (reading state, symbol) label; and exit_index (n_q, E): for every query row t = lb..le-1, the labels of the exits of
  its reading state (-1 = none). Attention on exit j of the query's state = (probs @ src.T)[:, exit_index[:, j]]."""
  lb, le = prompt["learning_begins"], prompt["learning_ends"]
  labels = reading_labels(spec, prompt)
  exits = reading_exits(spec)
  order = label_order(spec)
  idx = {lab: i for i, lab in enumerate(order)}
  src = np.zeros((len(order), T), dtype=np.float32)
  for u in range(lb, le):
    if labels[u] in idx:
      src[idx[labels[u]], u + 1] = 1.0
  E = max(len(v) for v in exits.values())
  exit_index = np.full((le - lb, E), -1, dtype=np.int64)
  for t in range(lb, le):
    ex = exits.get(labels[t][0], [])
    for j, e in enumerate(ex):
      exit_index[t - lb, j] = idx[(labels[t][0], e)]
  return src, exit_index


def diagonal_advantage(records, name):
  """Per run: mean over states and exits of [split on e | next = e] - [split on e | next != e].
  Computed within each half of the grammar phase separately (records' "half"), so that a change of the exit
  probabilities halfway (agl_swap) cannot create an advantage by itself; for one-phase grammars this is the plain value."""
  out = []
  for recs in records:
    vals = []
    for r in recs.values():
      a, act = r[f"a:{name}"], r["actual"]
      halves = np.asarray(r["half"]) if "half" in r else np.zeros(len(act), int)
      for h in np.unique(halves):
        m = halves == h
        for e in range(a.shape[1]):
          on, off = a[m & (act == e), e], a[m & (act != e), e]
          if len(on) and len(off):
            vals.append(np.nanmean(on) - np.nanmean(off))
    out.append(np.mean(vals) if vals else np.nan)
  return np.array(out)


def selectivity(records, name):
  """Per run: attention on the state's exits / the share even attention over all earlier positions would give."""
  out = []
  for recs in records:
    if not recs:
      out.append(np.nan)
      continue
    out.append(np.nanmean(np.concatenate([r[f"frac:{name}"] for r in recs.values()])) /
               np.mean(np.concatenate([r["frac_even"] for r in recs.values()])))
  return np.array(out)


def within_corr(records, x_key, y_key, within=True):
  """Per run: Pearson r of x and y over all (position, exit) values, each centred on its (state, exit) mean if within."""
  out = []
  for recs in records:
    xs, ys = [], []
    for r in recs.values():
      if x_key not in r or y_key not in r or len(r[x_key]) < 3:
        continue
      x, y = r[x_key].astype(float), r[y_key].astype(float)
      if within:
        x, y = x - np.nanmean(x, 0), y - np.nanmean(y, 0)
      xs.append(x.ravel())
      ys.append(y.ravel())
    if not xs:
      out.append(np.nan)
      continue
    x, y = np.concatenate(xs), np.concatenate(ys)
    ok = np.isfinite(x) & np.isfinite(y)
    out.append(np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 2 and x[ok].std() > 1e-9 and y[ok].std() > 1e-9 else np.nan)
  return np.array(out)


# ---- counting test


def counting_models(spec, prompt, recs, signal="b", ks=(1, 2, 3, 5, 10, 20, 50), smooth=1.0):
  """For one run: mean squared error between the model's split (signal: 'b' output or 'a:<group>' attention) and each
  predictor, over all positions of all states with >= 2 exits: true probabilities, ideal counter, recency counters
  (last k visits), fixed preferences (the run's mean split per state: a constant, fitted to the data)."""
  lb = prompt["learning_begins"]
  labels = reading_labels(spec, prompt)
  exits = reading_exits(spec)
  err = defaultdict(list)
  for state, r in recs.items():
    ex = exits[state]
    K = len(ex)
    y = r[signal].astype(float)
    ok = np.all(np.isfinite(y), 1)
    if ok.sum() < 3:
      continue
    # exit sequence of this state, in order (the history the counters use)
    hist = [labels[u][1] for u in range(lb, prompt["learning_ends"]) if labels[u][0] == state and labels[u][1] in ex]
    seq = np.array([ex.index(e) for e in hist])
    preds = {}
    n_seen = r["n_seen"]
    cum = np.zeros((len(seq) + 1, K))
    for j, e in enumerate(seq):
      cum[j + 1] = cum[j]
      cum[j + 1, e] += 1
    preds["ideal counter"] = (cum[n_seen] + smooth) / (n_seen[:, None] + K * smooth)
    for k in ks:
      lo = np.maximum(n_seen - k, 0)
      c = cum[n_seen] - cum[lo]
      preds[f"recency (last {k})"] = (c + smooth) / ((n_seen - lo)[:, None] + K * smooth)
    if "p_true" in r:
      preds["true probabilities"] = r["p_true"]
    preds["fixed preferences"] = np.repeat(np.nanmean(y[ok], 0)[None], len(y), 0)
    for name, pr in preds.items():
      err[name].append(((y[ok] - pr[ok]) ** 2).sum(1))
  return {name: float(np.mean(np.concatenate(v))) for name, v in err.items()}


def adaptation_curves(spec, prompt, recs, signal="b", pre_window=30, ks=(5, 10, 20), smooth=1.0, max_visits=400):
  """After the swap: for every state with >= 2 exits, the exit whose probability changes most; its share in the
  signal at each visit after the swap, as a fraction of the true change: s(v) = (x(v) - x_pre) / (p_post - p_pre).
  Also the same curve for the ideal counter and recency counters fed with the same stream. Returns {name: (n_states,
  max_visits) array}, NaN-padded."""
  if prompt.get("swap_index") is None:
    return None
  out = defaultdict(list)
  for state, r in recs.items():
    if "p_true" not in r:
      continue
    pre_m, post_m = r["half"] == 0, r["half"] == 1
    if pre_m.sum() < pre_window or post_m.sum() < 5:
      continue
    pt = r["p_true"]
    p_pre, p_post = pt[pre_m][-1], pt[post_m][0]
    e = int(np.argmax(np.abs(p_post - p_pre)))
    dp = p_post[e] - p_pre[e]
    signals = {"output" if signal == "b" else signal: r[signal][:, e].astype(float)}
    K = r["c"].shape[1]
    counts = r["c"] * r["n_seen"][:, None]
    signals["ideal counter"] = (counts[:, e] + smooth) / (r["n_seen"] + K * smooth)
    for name, x in signals.items():
      x_pre = np.nanmean(x[pre_m][-pre_window:])
      post = (x[post_m] - x_pre) / dp
      row = np.full(max_visits, np.nan)
      row[:min(max_visits, len(post))] = post[:max_visits]
      out[name].append(row)
  return {k: np.array(v) for k, v in out.items()}


def recency_curve(spec, prompt, recs, k, pre_window=30, smooth=1.0, max_visits=400):
  """Adaptation curve of a recency counter (last k visits) on the same stream, in the units of adaptation_curves."""
  lb = prompt["learning_begins"]
  labels = reading_labels(spec, prompt)
  exits = reading_exits(spec)
  rows = []
  for state, r in recs.items():
    if "p_true" not in r:
      continue
    pre_m, post_m = r["half"] == 0, r["half"] == 1
    if pre_m.sum() < pre_window or post_m.sum() < 5:
      continue
    ex = exits[state]
    K = len(ex)
    pt = r["p_true"]
    p_pre, p_post = pt[pre_m][-1], pt[post_m][0]
    e = int(np.argmax(np.abs(p_post - p_pre)))
    hist = [labels[u][1] for u in range(lb, prompt["learning_ends"]) if labels[u][0] == state and labels[u][1] in ex]
    seq = np.array([ex.index(z) for z in hist])
    cum = np.concatenate([[0], np.cumsum(seq == e)])
    n = r["n_seen"]
    lo = np.maximum(n - k, 0)
    x = (cum[n] - cum[lo] + smooth) / ((n - lo) + K * smooth)
    x_pre = np.nanmean(x[pre_m][-pre_window:])
    post = (x[post_m] - x_pre) / (p_post[e] - p_pre[e])
    row = np.full(max_visits, np.nan)
    row[:min(max_visits, len(post))] = post[:max_visits]
    rows.append(row)
  return np.array(rows)


def visits_to_half(curve, smooth_window=10):
  """First visit (1-based) at which the (moving-average smoothed) curve reaches 0.5; NaN if never."""
  c = pd.Series(curve).rolling(smooth_window, min_periods=1, center=False).mean().values
  hit = np.nonzero(c >= 0.5)[0]
  return float(hit[0] + 1) if len(hit) else np.nan


# ---- the Conway add-on (13 notebook, Parts 1-2), for any grammar


def exposure_table(prompt, p_correct):
  """One row per grammar-phase position t >= lb + 2: state visits, bigram/trigram exposures (counted within the
  grammar phase, words before t only), relative frequencies, gold (Bayes-optimal) probability, P(correct)."""
  lb, le = prompt["learning_begins"], prompt["learning_ends"]
  sym = prompt["placeholder_prompt"]
  states = prompt["structure_state_sequences"]
  gold = gold_probs(prompt)
  seen_state, seen_bi, seen_tri, seen_uni, seen_pair = (defaultdict(int) for _ in range(5))
  rows = []
  for t in range(lb, le):
    st = states[t - lb]
    bi, tri = (sym[t - 1], sym[t]), (sym[t - 2], sym[t - 1], sym[t])
    if t >= lb + 2:
      rows.append({"t": t, "state": st, "p": p_correct[t], "gold": gold[t],
                   "state visits": seen_state[st], "bigram exposures": seen_bi[bi], "trigram exposures": seen_tri[tri],
                   "bigram rel. freq.": seen_bi[bi] / seen_uni[sym[t - 1]] if seen_uni[sym[t - 1]] else np.nan,
                   "trigram rel. freq.": seen_tri[tri] / seen_pair[tri[:2]] if seen_pair[tri[:2]] else np.nan})
    seen_state[st] += 1
    if t >= lb + 1:
      seen_bi[bi] += 1
      seen_uni[sym[t - 1]] += 1
    if t >= lb + 2:
      seen_tri[tri] += 1
      seen_pair[tri[:2]] += 1
  return pd.DataFrame(rows)


def speed_curves(tables, p_random, p_final, kind, corrected=True, max_k=200):
  """(runs, K) level at k earlier exposures: chance-corrected (P(k) - P_random) / (final - P_random), or P(k) / final."""
  K = min(max_k, min(int(d[kind].max()) + 1 for d in tables))
  out = np.full((len(tables), K), np.nan)
  for i, d in enumerate(tables):
    m = d.groupby(kind)["p"].mean()
    for k in range(K):
      if k in m.index:
        out[i, k] = (m[k] - p_random[i]) / (p_final[i] - p_random[i]) if corrected else m[k] / p_final[i]
  return out


def crossing(curve, frac):
  hit = np.nonzero(curve >= frac)[0]
  return int(hit[0]) if len(hit) else np.nan


def speed_summary(curves_arr, thresholds=(0.5, 0.9), step_max=2, n_boot=1000, seed=1):
  mean_curve = np.nanmean(curves_arr, 0)
  rng = np.random.default_rng(seed)
  row = {}
  for f in thresholds:
    k = crossing(mean_curve, f)
    b = np.array([crossing(np.nanmean(curves_arr[rng.integers(0, len(curves_arr), len(curves_arr))], 0), f)
                  for _ in range(n_boot)], dtype=float)
    row[f"k{int(f * 100)}"] = k
    row[f"k{int(f * 100)} CI"] = (np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)) if np.isfinite(b).any() else (np.nan, np.nan)
  k50, k90 = row["k50"], row["k90"]
  row["shape"] = ("step-like" if np.isfinite(k90) and k90 <= step_max else
                  "fast, then gradual" if np.isfinite(k50) and k50 <= step_max else "gradual")
  return row, mean_curve


def _z(x):
  x = np.asarray(x, dtype=float)
  s = x.std()
  return (x - x.mean()) / s if s > 0 else x * 0


def _ols(y, X):
  X1 = np.column_stack([np.ones(len(y)), X])
  beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
  return 1 - (y - X1 @ beta).var() / y.var(), beta[1:]


def chunk_regression(tables, version="counts residualized on state visits"):
  """Per run: P(correct) on [grammar probability, log state visits] (base) and + bigram/trigram chunk strength (full).
  Returns {quantity: array over runs}, or None if the grammar probability does not vary (no branching)."""
  out = defaultdict(list)
  for d in tables:
    d = d.dropna()
    if d["gold"].std() == 0 or len(d) < 20:
      return None
    y = _z(d["p"].values)
    base = [_z(d["gold"]), _z(np.log1p(d["state visits"]))]
    if version == "counts":
      chunk = [_z(np.log1p(d["bigram exposures"])), _z(np.log1p(d["trigram exposures"]))]
    elif version == "counts residualized on state visits":
      v = np.column_stack([np.ones(len(d)), np.log1p(d["state visits"].values)])
      chunk = []
      for col in ("bigram exposures", "trigram exposures"):
        x = np.log1p(d[col].values)
        coef, *_ = np.linalg.lstsq(v, x, rcond=None)
        chunk.append(_z(x - v @ coef))
    else:
      chunk = [_z(d["bigram rel. freq."]), _z(d["trigram rel. freq."])]
    r2b, _ = _ols(y, np.column_stack(base))
    r2f, beta = _ols(y, np.column_stack(base + chunk))
    out["R2 base"].append(r2b)
    out["R2 full"].append(r2f)
    out["delta R2"].append(r2f - r2b)
    X = np.column_stack(base + chunk)
    for j, name in enumerate(["grammar probability", "log state visits", "bigram", "trigram"]):
      out[f"beta: {name}"].append(beta[j])
      r2j, _ = _ols(X[:, j], np.delete(X, j, axis=1))
      out[f"VIF: {name}"].append(1 / max(1 - r2j, 1e-12))
  return {k: np.array(v) for k, v in out.items()}
