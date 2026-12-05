"""models_lib: Phase 4 (14_other_models). Runs the Phase 3 tools (13_automata/code/automata_lib.py) on other open base
models: Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B (and Mistral-7B-v0.3 for checks).

automata_lib already reads layers, heads, head_dim and GQA groups from the config. This file adds what other models
need on top of it:
  1. Model access (Arch): the model split over several GPUs; Gemma-2's logit soft-capping (final output and attention
     scores), its "sandwich" norm after attention, RMSNorm weights stored as (1 + w), and alternating sliding-window
     layers; a BOS token for tokenizers without one (Qwen2.5: <|endoftext|>).
  2. Words: a word is used only if it is one token (as it appears after a space) in this model's tokenizer; streams
     are tokenized word by word (checked to equal the tokenizer's own encoding of the text).
  3. Forward passes: logit lens (chunked over positions, so 128k-256k vocabularies fit), attention capture that wraps
     the model's own attention function (eager or sdpa) and recomputes the watched heads with the same scaling,
     soft-capping and sliding window, mean ablation (automata_lib.ablate_heads), checks against the model's own outputs.
  4. Induction-head search as in 03: prefix matching on repeated random tokens (no repeats within a block), our copying
     score (direct path of the attended token, BOS excluded), Olsson et al.'s OV-circuit copying score; top heads and
     layer-matched random heads at any share of all heads.
  5. Instructed copying (12, C1 0-shot and C3) for any tokenizer.

Nothing here changes automata_lib; its grammar specs, streams and analyses are used as they are.
"""
import math
import sys
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch

import automata_lib as al

MODELS = {
  "mistral": {"hf": "mistralai/Mistral-7B-v0.3", "label": "Mistral-7B-v0.3"},
  "llama": {"hf": "meta-llama/Llama-3.1-8B", "label": "Llama-3.1-8B"},
  "qwen": {"hf": "Qwen/Qwen2.5-7B", "label": "Qwen2.5-7B"},
  "gemma": {"hf": "google/gemma-2-9b", "label": "Gemma-2-9B"},
}

# Our top-16 of 1,024 heads in Mistral (03): the share used for every model, and the dose-response shares.
TOP_SHARE = 16 / 1024
DOSE_SHARES = (4 / 1024, 8 / 1024, 16 / 1024, 32 / 1024)   # 0.4%, 0.8%, 1.6%, 3.1% ("3.2%") of all heads


def n_of_share(n_total, share):
  """Number of heads for a share of all heads, rounded half up (at least 1)."""
  return max(1, int(math.floor(n_total * share + 0.5)))


# =====================================================================================================================
# 1. Model access
# =====================================================================================================================


class Arch(al.ModelInfo):
  """al.ModelInfo plus what differs between model families."""

  def __init__(self, model, tokenizer):
    super().__init__(model)
    cfg = getattr(model.config, "text_config", None) or model.config
    self.model_type = cfg.model_type
    self.tokenizer = tokenizer
    self.final_softcap = getattr(cfg, "final_logit_softcapping", None)
    self.attn_softcap = getattr(cfg, "attn_logit_softcapping", None)
    self.norm_offset = 1.0 if self.model_type.startswith("gemma") else 0.0   # Gemma's RMSNorm scales by (1 + w)
    layer0 = self.layer(0)
    self.sandwich = hasattr(layer0, "pre_feedforward_layernorm")          # Gemma-2: a norm right after attention
    self.windows = [getattr(self.attn(l), "sliding_window", None) or None for l in range(self.n_layers)]
    if not any(self.windows) and getattr(cfg, "sliding_window", None) and getattr(cfg, "use_sliding_window", True):
      self.windows = [cfg.sliding_window] * self.n_layers                   # (Mistral-style config, if set)
    self.bos_id = bos_token_id(tokenizer)
    self.n_total = self.n_layers * self.n_heads
    self.last_hidden_normed = None                                          # set by the first lens pass

  def post_attn_norm(self, l):
    return self.layer(l).post_attention_layernorm if self.sandwich else None

  def norm_weight(self, norm):
    return norm.weight.float() + self.norm_offset

  @property
  def lm_device(self):
    return self.lm_head.weight.device

  def describe(self):
    win = sorted({w for w in self.windows if w})
    return (f"{self.model_type}: {self.n_layers} layers x {self.n_heads} heads = {self.n_total} heads (head_dim "
            f"{self.head_dim}, {self.n_kv} KV heads: groups of {self.group}); final logit soft-cap {self.final_softcap}; "
            f"attention soft-cap {self.attn_softcap}; sliding window {win if win else 'none'} on "
            f"{sum(1 for w in self.windows if w)} of {self.n_layers} layers; BOS id {self.bos_id}")


def bos_token_id(tokenizer):
  """The model's BOS, or for tokenizers without one (Qwen2.5 base) its <|endoftext|> document separator."""
  if tokenizer.bos_token_id is not None:
    return tokenizer.bos_token_id
  for tok in ("<|endoftext|>", tokenizer.eos_token):
    if tok is not None:
      i = tokenizer.convert_tokens_to_ids(tok)
      if i is not None and i != tokenizer.unk_token_id:
        return i
  raise ValueError("no BOS or end-of-text token")


def to_dev(x, ref):
  return x.to(ref.device if hasattr(ref, "device") else ref)


def logits_from_hidden(arch, h, normed):
  """Logit lens on hidden states h (N, d): final norm (unless already applied) + LM head + final soft-cap."""
  if not normed:
    h = arch.final_norm(to_dev(h, arch.final_norm.weight))
  lg = arch.lm_head(to_dev(h, arch.lm_head.weight)).float()
  if arch.final_softcap:
    lg = torch.tanh(lg / arch.final_softcap) * arch.final_softcap
  return lg


# =====================================================================================================================
# 2. Words and streams
# =====================================================================================================================


def word_ids(tokenizer, word):
  """Token ids of `word` as it appears after a space in running text (read off ': word')."""
  pre = tokenizer.encode(":", add_special_tokens=False)
  full = tokenizer.encode(": " + word, add_special_tokens=False)
  assert full[:len(pre)] == pre, (word, full, pre)
  return full[len(pre):]


def single_token_pool(tokenizer, words, end_word=al.END):
  """Words of `words` that are one token after a space, with distinct ids, not END's token; and the excluded words."""
  end = word_ids(tokenizer, end_word)
  assert len(end) == 1, f"{end_word} is {len(end)} tokens in this tokenizer"
  pool, seen, excluded = [], {end[0]}, []
  for w in words:
    ids = word_ids(tokenizer, w)
    if len(ids) != 1 or ids[0] in seen:
      excluded.append(w)
      continue
    seen.add(ids[0])
    pool.append(w)
  return pool, excluded


def sample_vocab(pool, n, rng):
  """n different words of a single-token pool (the pool's tokens are already distinct)."""
  if n > len(pool):
    raise ValueError(f"only {len(pool)} words for {n} symbols")
  return [pool[int(i)] for i in rng.permutation(len(pool))[:n]]


def encode_stream(tokenizer, arch, prompt):
  """Like 06's prepare_lens_inputs, for any tokenizer: BOS + one token per word; candidate ids (the run's words in
  letter order, END last) and, for every position t, the candidate column of the word that comes next."""
  ids_of = {w: word_ids(tokenizer, w) for w in set(prompt["mapped_prompt"])}
  bad = [w for w, i in ids_of.items() if len(i) != 1]
  assert not bad, f"words that are not one token: {bad}"
  input_ids = torch.tensor([[arch.bos_id] + [ids_of[w][0] for w in prompt["mapped_prompt"]]])
  words = [prompt["word_of"][s] for s in prompt["letters"]] + [al.END]
  cand_ids = [word_ids(tokenizer, w)[0] for w in words]
  assert len(set(cand_ids)) == len(cand_ids), "two words share a token"
  col = {t: c for c, t in enumerate(cand_ids)}
  target_col = np.array([col[t] for t in input_ids[0, 1:].tolist()], dtype=np.int64)
  return {"input_ids": input_ids, "cand_ids": cand_ids, "target_col": target_col}


def natural_tokenization_matches(tokenizer, words):
  """True if tokenizing ' ' + ' '.join(words) as text gives the same ids as one token per word."""
  ids = [word_ids(tokenizer, w)[0] for w in words]
  return tokenizer.encode(" " + " ".join(words), add_special_tokens=False) == ids


# =====================================================================================================================
# 3. Forward passes: capture, lens, ablation
# =====================================================================================================================

_CAP = {"heads": {}, "callback": None, "rows": None, "base": None, "verify": None}


def _base_attention(module):
  """The attention function the model was using: its own eager function, or a registered one (sdpa, ...)."""
  name = _CAP["base"]
  if name == "eager":
    return sys.modules[type(module).__module__].eager_attention_forward
  from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
  return ALL_ATTENTION_FUNCTIONS[name]


def recompute_probs(query, key, rows, h, n_rep, scaling, softcap, window):
  """Attention pattern of head h for query rows `rows`, in float32, with the model's scaling, soft-cap and window."""
  T = key.shape[2]
  cols = torch.arange(T, device=query.device)
  r = rows.to(query.device)
  blocked = cols[None, :] > r[:, None]
  if window:
    blocked |= cols[None, :] <= r[:, None] - window
  scores = (query[0, h, r].float() @ key[0, h // n_rep].float().T) * scaling
  if softcap:
    scores = torch.tanh(scores / softcap) * softcap
  return torch.softmax(scores.masked_fill_(blocked, float("-inf")), dim=-1)


def _capture_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
  """The model's own attention (output unchanged); watched heads are also recomputed and handed to the callback."""
  out, weights = _base_attention(module)(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
  layer = getattr(module, "layer_idx", None)
  heads = _CAP["heads"].get(layer, [])
  if not heads or _CAP["callback"] is None:
    return out, weights
  assert query.shape[0] == 1 and query.shape[2] == key.shape[2], "capture expects one sequence and no KV cache"
  n_rep = query.shape[1] // key.shape[1]
  scale = scaling if scaling is not None else query.shape[-1] ** -0.5
  T = query.shape[2]
  rows = _CAP["rows"] if _CAP["rows"] is not None else torch.arange(T)
  for h in heads:
    probs = recompute_probs(query, key, rows, h, n_rep, scale, kwargs.get("softcap"), kwargs.get("sliding_window"))
    _CAP["callback"](layer, h, probs)
    if _CAP["verify"] is not None:  # same forward pass: probs @ V must reproduce the model's own output of this head
      z = probs @ value[0, h // n_rep].float().to(probs.device)
      ref = out[0, rows.to(out.device), h].float().to(probs.device)
      _CAP["verify"][(layer, h)] = ((z - ref).norm() / ref.norm().clamp_min(1e-12)).item()
    del probs
  return out, weights


@contextmanager
def capture_attention(model, heads, callback, rows=None, verify=None):
  """heads: [(layer, head)]; callback(layer, head, probs (len(rows), T) float32). verify: a dict that is filled with
  (layer, head) -> relative error of probs @ V against the model's own output of that head (same forward pass)."""
  from transformers import AttentionInterface
  AttentionInterface.register("phase4_capture", _capture_attention)
  by_layer = defaultdict(list)
  for l, h in heads:
    by_layer[int(l)].append(int(h))
  previous = getattr(model.config, "_attn_implementation", None) or "sdpa"
  try:  # the mask must be built as for the model's own attention (else no causal / sliding-window mask is made)
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    AttentionMaskInterface.register("phase4_capture", ALL_MASK_ATTENTION_FUNCTIONS[previous])
  except ImportError:
    pass  # older transformers build the mask without looking up the attention name
  _CAP.update(heads=dict(by_layer), callback=callback, rows=rows, base=previous, verify=verify)
  al.set_attn_impl(model, "phase4_capture")
  try:
    yield
  finally:
    _CAP.update(heads={}, callback=None, rows=None, verify=None)
    al.set_attn_impl(model, previous)


@contextmanager
def _null():
  yield


def check_last_layer(arch, hidden_last, logits):
  """Decides once whether the last hidden state is already normed (it is in current HF models), by comparing with
  the model's own logits; returns the max |difference| of the lens on the last layer vs the output. The hidden state,
  the lens and the logits may sit on three different GPUs: everything is compared on the logits' device."""
  def diff(normed):
    lg = logits_from_hidden(arch, hidden_last, normed)
    return (lg.to(logits.device) - logits).abs().max().item()
  d_normed = diff(True)
  if arch.last_hidden_normed is None:
    d_raw = diff(False)
    arch.last_hidden_normed = d_normed <= d_raw
    return min(d_normed, d_raw)
  return d_normed if arch.last_hidden_normed else diff(False)


def forward_pass(arch, inp, lens=True, watch=(), reader=None, rows=None, ablate=None, means=None, chunk=512):
  """One sequence (06/13 conventions: row t predicts word t). Returns final_lp (N, C) log-probabilities of the
  candidates (full vocabulary); with lens, p_full / p_renorm (layers + 1, N): probability of the correct next word at
  every layer, over the full vocabulary / renormalized over the candidates. The lens is computed in chunks of
  positions, so large vocabularies fit."""
  model = arch.model
  ids = inp["input_ids"].to(arch.device)
  ctx_capture = capture_attention(model, watch, reader, rows) if watch else _null()
  ctx_ablate = al.ablate_heads(arch, ablate, means) if ablate else _null()
  out = {}
  with torch.no_grad(), ctx_capture, ctx_ablate:
    res = model(input_ids=ids, output_hidden_states=lens, use_cache=False)
  with torch.no_grad():
    logits_all = res.logits[0, :-1]
    dev = logits_all.device
    cand = torch.as_tensor(inp["cand_ids"], device=dev)
    tgt = torch.as_tensor(inp["target_col"], device=dev)
    n = logits_all.shape[0]
    lps = []
    for s in range(0, n, chunk):
      lg = logits_all[s:s + chunk].float()
      lps.append(lg[:, cand] - torch.logsumexp(lg, -1, keepdim=True))
    final_lp = torch.cat(lps)
    out["final_lp"] = final_lp.cpu().numpy().astype(np.float32)
    if lens:
      hs = res.hidden_states
      L = len(hs) - 1
      out["last_layer_max_diff"] = check_last_layer(arch, hs[L][0, :min(n, chunk)], logits_all[:min(n, chunk)].float())
      assert out["last_layer_max_diff"] < 0.05, f"lens on the last layer != the model's output ({out['last_layer_max_diff']})"
      pf, pr = [], []
      for l in range(L + 1):
        f_l, r_l = [], []
        for s in range(0, n, chunk):
          if l == L:
            clp = final_lp[s:s + chunk].to(arch.lm_device)
          else:
            lg = logits_from_hidden(arch, hs[l][0, s:s + chunk], False)
            clp = lg[:, cand.to(lg.device)] - torch.logsumexp(lg, -1, keepdim=True)
            del lg
          t = tgt[s:s + chunk].to(clp.device)
          ar = torch.arange(len(t), device=clp.device)
          f_l.append(clp[ar, t].exp().cpu())
          r_l.append(torch.softmax(clp, -1)[ar, t].cpu())
        pf.append(torch.cat(f_l))
        pr.append(torch.cat(r_l))
      out["p_full"] = torch.stack(pf).numpy().astype(np.float32)
      out["p_renorm"] = torch.stack(pr).numpy().astype(np.float32)
    del res
  return out


def own_attention_weights(arch, ids, layer):
  """The model's own attention weights of one layer (eager attention, output_attentions), for checking the capture."""
  model = arch.model
  previous = getattr(model.config, "_attn_implementation", None) or "sdpa"
  al.set_attn_impl(model, "eager")
  try:
    with torch.no_grad():
      res = model(input_ids=ids.to(arch.device), output_attentions=True, use_cache=False)
    return res.attentions[layer][0].float()
  finally:
    al.set_attn_impl(model, previous)


# =====================================================================================================================
# 4. Induction-head search (as in 03)
# =====================================================================================================================


def repeated_random_tokens(n_seqs, repeat_len, n_repeats, token_range, bos_id, seed=0):
  """03's sequences: BOS + a block of distinct random tokens repeated n_repeats times."""
  low, high = token_range
  g = torch.Generator().manual_seed(seed)
  blocks = torch.stack([low + torch.randperm(high - low, generator=g)[:repeat_len] for _ in range(n_seqs)])
  return torch.cat([torch.full((n_seqs, 1), bos_id), blocks.repeat(1, n_repeats)], dim=1)


def prefix_matching_scores(arch, tokens, first_scored):
  """(layers, heads): mean attention on induction targets (the token after an earlier copy of the current token),
  over positions >= first_scored."""
  scores = torch.zeros(arch.n_layers, arch.n_heads)
  heads = [(l, h) for l in range(arch.n_layers) for h in range(arch.n_heads)]
  for seq in tokens:
    mask = al.induction_targets(seq.cpu())
    rows = torch.tensor([i for i in range(first_scored, len(seq)) if mask[i].any()])
    m = mask[rows].float()

    def cb(l, h, probs, m=m):
      scores[l, h] += (probs.cpu() * m).sum(-1).mean()

    with torch.no_grad(), capture_attention(arch.model, heads, cb, rows=rows):
      arch.model(input_ids=seq[None].to(arch.device), use_cache=False)
  return (scores / len(tokens)).numpy()


def head_direct_logits(arch, l, z_rows):
  """Direct path of every head of layer l: (heads, P, vocab) logits of each head's own output alone, through o_proj,
  (Gemma-2: the norm after attention), the final norm and the LM head. The norms only rescale a vector and multiply by
  fixed weights, so ranks do not depend on how the normalization scale is frozen."""
  H, d = arch.n_heads, arch.head_dim
  P = z_rows.shape[0]
  x = torch.zeros(H, P, H * d, dtype=z_rows.dtype, device=z_rows.device)
  for h in range(H):
    x[h, :, h * d:(h + 1) * d] = z_rows[:, h * d:(h + 1) * d]
  o = arch.o_proj(l)(x)
  if arch.sandwich:
    o = arch.post_attn_norm(l)(o)
  return logits_from_hidden(arch, o.reshape(H * P, -1), False).reshape(H, P, -1)


def copying_scores(arch, tokens, first_scored, positions_per_seq=25, seed=1):
  """03's copying score: at random positions, the token each head attends to most (BOS excluded); its rank in the
  head's direct-path logits, scaled to [-1, 1] (+1 = raised most, 0 = chance)."""
  g = torch.Generator().manual_seed(seed)
  total = torch.zeros(arch.n_layers, arch.n_heads)
  heads = [(l, h) for l in range(arch.n_layers) for h in range(arch.n_heads)]
  positions = torch.arange(first_scored, tokens.shape[1])
  for seq in tokens:
    rows = positions[torch.randperm(len(positions), generator=g)[:positions_per_seq]].sort().values
    top = {}

    def cb(l, h, probs):
      top[(l, h)] = probs[:, 1:].argmax(-1).cpu() + 1

    with torch.no_grad(), capture_attention(arch.model, heads, cb, rows=rows), al.capture_head_inputs(arch) as z:
      arch.model(input_ids=seq[None].to(arch.device), use_cache=False)
    with torch.no_grad():
      for l in range(arch.n_layers):
        lg = head_direct_logits(arch, l, z[l][0, rows.to(z[l].device)])
        target = torch.stack([seq[top[(l, h)]] for h in range(arch.n_heads)]).to(lg.device)
        tl = lg.gather(-1, target[..., None])
        rank = (lg > tl).sum(-1).float()
        total[l] += (1 - 2 * rank / (lg.shape[-1] - 1)).mean(-1).cpu()
        del lg
  return (total / len(tokens)).numpy()


def dense_weight(linear, in_features, dtype, device, chunk=1024):
  """Weight (out, in) as float32, read through the module (8-bit, float16 or float32); a bias is removed."""
  rows = []
  with torch.no_grad():
    zero = linear(torch.zeros(1, in_features, dtype=dtype, device=device)).float()
    for start in range(0, in_features, chunk):
      n = min(chunk, in_features - start)
      eye = torch.zeros(n, in_features, dtype=dtype, device=device)
      eye[torch.arange(n), start + torch.arange(n)] = 1
      rows.append(linear(eye).float() - zero)
  return torch.cat(rows).T.contiguous()


@torch.no_grad()
def olsson_ov_scores(arch, vocab_chunk=4096, layers=None):
  """Olsson et al. (2022) copying score of each head's OV circuit W_U N_f [N_post] W_O W_V N_in W_E: sum of eigenvalues
  / sum of their absolute values (+1 = copies). Computed on the head_dim x head_dim matrix with the same nonzero
  eigenvalues. Norms enter as their weights (Gemma: 1 + w); constant scales do not change the score."""
  dev = arch.lm_device
  W_E, W_U = arch.embed.weight, arch.lm_head.weight
  V, d = W_U.shape
  M = torch.zeros(d, d, dtype=torch.float32, device=dev)
  for s in range(0, V, vocab_chunk):
    M += W_E[s:s + vocab_chunk].to(dev).float().T @ W_U[s:s + vocab_chunk].float()
  g_f = arch.norm_weight(arch.final_norm).to(dev)
  scores = np.zeros((arch.n_layers, arch.n_heads))
  for l in (range(arch.n_layers) if layers is None else layers):   # layers: a subset, for the smoke test
    attn = arch.attn(l)
    ldev, ldt = arch.in_norm(l).weight.device, arch.embed.weight.dtype
    W_V = dense_weight(attn.v_proj, d, ldt, ldev).to(dev)
    W_O = dense_weight(attn.o_proj, arch.n_heads * arch.head_dim, ldt, ldev).to(dev)
    g = g_f * (arch.norm_weight(arch.post_attn_norm(l)).to(dev) if arch.sandwich else 1.0)
    left = (W_V * arch.norm_weight(arch.in_norm(l)).to(dev)[None, :]) @ (M * g[None, :])
    for h in range(arch.n_heads):
      kv = h // arch.group
      small = left[kv * arch.head_dim:(kv + 1) * arch.head_dim] @ W_O[:, h * arch.head_dim:(h + 1) * arch.head_dim]
      scores[l, h] = al.eigen_copying(small)
  return scores


def wiki_tokens(tokenizer, bos_id, n_sequences, seq_len, split, dataset=("Salesforce/wikitext", "wikitext-103-raw-v1")):
  """03's text for the head means: (n_sequences, seq_len) = BOS + seq_len - 1 consecutive Wikipedia tokens (streamed)."""
  from datasets import load_dataset
  chunks, buffer = [], []
  for row in load_dataset(*dataset, split=split, streaming=True):
    if not row["text"].strip():
      continue
    buffer.extend(tokenizer.encode(row["text"], add_special_tokens=False))
    while len(buffer) >= seq_len - 1 and len(chunks) < n_sequences:
      chunks.append([bos_id] + buffer[:seq_len - 1])
      buffer = buffer[seq_len - 1:]
    if len(chunks) == n_sequences:
      break
  assert len(chunks) == n_sequences, f"only {len(chunks)} sequences of text in split {split!r}"
  return torch.tensor(chunks)


def head_means(arch, tokens, batch=4):
  """Mean o_proj input per layer over the token batches (BOS excluded): (layers, heads * head_dim), for mean ablation."""
  return al.compute_head_means(arch, [tokens[s:s + batch] for s in range(0, len(tokens), batch)])


def rank_heads(prefix, copy):
  """03's ranking: prefix matching x max(copying, 0), highest first."""
  score = prefix * np.clip(copy, 0, None)
  return [tuple(int(v) for v in np.unravel_index(i, score.shape)) for i in np.argsort(-score, axis=None)], score


def layer_matched_random(reference, n_heads, excluded, seed):
  """Random heads, not in `excluded`, with the same number per layer as `reference` (Crosbie & Shutova)."""
  rng = np.random.default_rng(seed)
  per_layer = defaultdict(int)
  for l, _ in reference:
    per_layer[l] += 1
  out = []
  for l, n in sorted(per_layer.items()):
    pool = [h for h in range(n_heads) if (l, h) not in excluded]
    assert len(pool) >= n, f"layer {l}: only {len(pool)} heads outside the excluded set for {n}"
    out += [(l, int(h)) for h in rng.choice(pool, size=n, replace=False)]
  return out


def head_sets(ranked, n_layers, n_heads, is_induction, shares=DOSE_SHARES, seed=0):
  """Top heads and layer-matched random heads for every share. Random heads never come from the largest top set or
  from the heads that pass 03's thresholds."""
  n_total = n_layers * n_heads
  ks = {s: n_of_share(n_total, s) for s in shares}
  excluded = set(ranked[:max(ks.values())]) | {(int(l), int(h)) for l, h in zip(*np.nonzero(is_induction))}
  out = {}
  for s, k in ks.items():
    top = ranked[:k]
    out[s] = {"k": k, "top": top, "random": layer_matched_random(top, n_heads, excluded, seed)}
  return out


def relative_depth(heads, n_layers):
  """(block + 1) / layers: the lens layer a head writes into, as a fraction of depth (Mistral: block 18 -> 19/32)."""
  return np.array([(l + 1) / n_layers for l, _ in heads])


# =====================================================================================================================
# 5. Instructed copying (12: C1 0-shot and C3)
# =====================================================================================================================

C1_TEMPLATES = ["The new word is: {w}\nPlease write the new word again:",
                "Here is a word: {w}\nRepeat the word:",
                "Remember this word: {w}\nNow write it again:"]
C3_SEPARATORS = [" ", " | "]


def make_pseudowords(tokenizer, n, rng, exclude, n_tokens=(2, 4)):
  """12's made-up words: 2-4 consonant-vowel(-coda) syllables, kept if they are 2-4 tokens in this tokenizer."""
  onsets = list("bdfgklmnprstvz") + ["br", "dr", "gl", "pl", "st", "tr"]
  vowels, codas = list("aeiou"), ["", "", "n", "r", "s", "l"]
  out, tries = [], 0
  while len(out) < n and tries < 200000:
    tries += 1
    w = "".join(rng.choice(onsets) + rng.choice(vowels) + rng.choice(codas) for _ in range(rng.integers(2, 5)))
    if w in exclude or w in out:
      continue
    if n_tokens[0] <= len(word_ids(tokenizer, w)) <= n_tokens[1]:
      out.append(w)
  assert len(out) == n, f"only {len(out)} made-up words with {n_tokens} tokens"
  return out


def copy_prompt(condition, w, i, rng, fillers):
  """C1 0-shot (template i % 3) or C3 plain repetition (separator i % 2; ends with the separator, as fixed in 12)."""
  if condition == "C1 copy 0-shot":
    return C1_TEMPLATES[i % 3].format(w=w)
  sep = C3_SEPARATORS[i % 2]
  fill = [fillers[j] for j in rng.choice(len(fillers), size=rng.integers(4, 7), replace=False)]
  j = int(rng.integers(1, len(fill)))
  seq = fill[:j] + [w] + fill[j:]
  return sep.join(seq) + sep + sep.join(seq[:j]) + sep.rstrip()


def copy_item(tokenizer, arch, prompt, w):
  """Teacher-forced input: BOS + prompt + ' ' + w. Answer positions are the word's tokens at the end; the word must
  also appear earlier (the copy to read from)."""
  wt = word_ids(tokenizer, w)
  ids = [arch.bos_id] + tokenizer.encode(prompt + " " + w, add_special_tokens=False)
  if ids[-len(wt):] != wt:
    return None
  body = ids[:-len(wt)]
  if not any(body[i:i + len(wt)] == wt for i in range(len(body) - len(wt) + 1)):
    return None
  return {"ids": torch.tensor([ids]), "answer": list(range(len(ids) - len(wt), len(ids))), "word": w, "n_tokens": len(wt)}


def copy_probs(arch, item, ablate=None, means=None):
  """Probability of each answer token given everything before it, and whether each is the top choice."""
  with torch.no_grad(), (al.ablate_heads(arch, ablate, means) if ablate else _null()):
    lg = arch.model(input_ids=item["ids"].to(arch.device), use_cache=False).logits[0].float()
  pos = torch.tensor(item["answer"], device=lg.device)
  tgt = item["ids"][0, pos.cpu()].to(lg.device)
  lp = torch.log_softmax(lg[pos - 1], -1)
  p = lp.gather(-1, tgt[:, None])[:, 0].exp().cpu().numpy()
  top1 = (lp.argmax(-1) == tgt).cpu().numpy()
  return p, top1
