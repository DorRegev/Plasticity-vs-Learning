# Grammar library (Phase 3)

These are the grammars that `code/automata_phase3.ipynb` runs. Each one is defined in `code/automata_lib.py`
(`grammar_library()`) in a single spec format:
- states, each with its exits (symbol, next state, probability);
- a start state;
- how a string ends: an END arc back to the start, or a length rule.

Every definition below was checked against the source's full text. The page and a short quote are given, and so is any
assumption the source leaves open. The notebook checks each spec automatically:
- exit probabilities are > 0 and sum to 1;
- every state can be reached, and a string can end from every state;
- the symbols leaving a state differ (except where noted);
- the generated streams match the spec.

Notation: `S1: T→S2, P→S3` means state S1 has two exits, the letter T (to S2) and the letter P (to S3). **END** is the
string separator, which returns to the start state. In the streams, letters are replaced by random English words (a
new set per run).

## Summary

The streams have a random phase of at least 400 words, a grammar phase of at least 2,400 words, and another random
phase of at least 400 words. They are made of complete strings. The numbers below are means over the 12 runs; they do
not depend on the model.

| grammar | family | states | words (+END) | states read (≥ 2 exits) | mean letters per string | bound (last 1,000) | chance 1/#allowed exits | chance 1/(#words+1) |
|---|---|---|---|---|---|---|---|---|
| `agl` | ours | 5 | 4 | 5 | 7.1 | 0.458 | 0.458 | 0.200 |
| `agl_unequal` | ours (variant) | 5 | 4 | 5 | 3.8 | 0.640 | 0.449 | 0.200 |
| `agl_swap` | ours (variant) | 5 | 4 | 5 | 7.0 | 0.663 | 0.476 | 0.200 |
| `srtt` | ours | 9 | 4 | 3 (previous word) | 8.0 | 1.000 | 1.000 | 0.200 |
| `nissen_bullemer` | SRTT | 11 | 4 | 4 (previous word) | 10.0 | 1.000 | 1.000 | 0.200 |
| `asrt` | SRTT | 9 | 4 | 4 | 8.0 | 0.667 | 0.667 | 0.200 |
| `reber` | AGL | 6 | 5 | 5 | 6.0 | 0.572 | 0.572 | 0.167 |
| `ks_a` | AGL | 5 | 4 | 5 | 4.6 | 0.464 | 0.464 | 0.200 |
| `alamia_a` | AGL | 5 | 4 | 5 | 4.8 | 0.496 | 0.490 | 0.200 |
| `alamia_b` | AGL | 10 | 5 | 9 | 5.2 | 0.472 | 0.459 | 0.167 |
| `regbench_1` | RegBench | 9 | 11 | 7 | 25.0 | 0.811 | 0.456 | 0.083 |
| `regbench_2` | RegBench | 11 | 7 | 7 | 25.7 | 0.610 | 0.393 | 0.125 |
| `regbench_3` | RegBench | 11 | 5 | 7 | 25.3 | 0.570 | 0.360 | 0.167 |

**Columns:**
- **bound:** the Bayes-optimal mean probability of the correct next word over the last 1,000 grammar words: the
  grammar's own probability of each next word, given the grammar and the current string's earlier letters, including
  the length rules.
- **chance 1/#allowed exits:** the mean of 1 / (the number of words that can come next).
- **chance 1/(#words+1):** uniform over the grammar's own words and END (the renormalized readout's chance level).

## Arc probabilities: an assumption for every classic grammar

None of the classic sources gives arc probabilities. Reber, Knowlton & Squire, and Alamia et al. generate strings by
following arrows. Alamia et al. state that an arc is chosen at random. Here **every exit of a state is equally likely**
(1/number of exits). An OUT arrow counts as one exit. The same rule holds in RegBench by construction (1/m per edge).

---

## Our grammars (`06_transition_memory`)

### `agl`: our AGL grammar
- **Source:** `06_transition_memory/code/transition_memory.ipynb`, cell 8 (`agl_transitions`); every exit equally
  likely (`generate_sequences_from_dfa` uses `random.choice`).
- **Spec:**
  - `q0: 0→q0, 1→q1`
  - `q1: 3→q2, 0→q3, 2→q4`
  - `q2: END→q0, 2→q0`
  - `q3: END→q0, 3→q0`
  - `q4: END→q0, 1→q0`

### `agl_unequal`: unequal exit probabilities (controlled variant, defined here)
- **Arcs:** as `agl`.
- **Probabilities:**
  - `q0: 0 0.2, 1 0.8`
  - `q1: 3 0.7, 0 0.2, 2 0.1`
  - `q2: END 0.8, 2 0.2`
  - `q3: END 0.2, 3 0.8`
  - `q4: END 0.8, 1 0.2`

  The likely exit differs between states (sometimes END, sometimes a word), so a model cannot just prefer END or a
  word everywhere.

### `agl_swap`: mid-stream change (controlled variant, defined here)
- **First half:** as `agl_unequal`.
- **Swap:** from the first string that starts after the middle of the grammar phase, every state's exit probabilities
  are reversed. Two-exit states go from 0.8/0.2 to 0.2/0.8, and `q1` from 0.7/0.2/0.1 to 0.1/0.2/0.7.
- **Arcs:** unchanged.

### `srtt`: our SRTT sequence
- **Source:** `06_transition_memory/code/transition_memory.ipynb`, cell 20 (`srtt_transitions`).
- **Spec:** the cycle `0 1 2 2 0 2 3 1 END`, which repeats.
- **Reading:** read by the **previous word**, as in `11`. Its exits are the words that can follow it.

---

## SRTT sequences

### `nissen_bullemer`: Nissen & Bullemer (1987) 10-item sequence
- **Source checked:** Cohen, A., Ivry, R. I., & Keele, S. W. (1990). Attention and structure in sequence learning.
  *Journal of Experimental Psychology: Learning, Memory, and Cognition, 16*(1), 17–30, **p. 18**.
  > "If the four spatial asterisk positions from left to right are labeled 1 through 4, their structured sequence can be
  > symbolized as 4231324321."
- **Original:** Nissen, M. J., & Bullemer, P. (1987). Attentional requirements of learning: Evidence from performance
  measures. *Cognitive Psychology, 19*, 1–32. The original was not accessible. The sequence is taken from Cohen, Ivry
  & Keele, who modelled their study on it.
- **Spec:** the cycle `4 2 3 1 3 2 4 3 2 1 END`.
  - END is added after every cycle, as in our SRTT; the original task runs continuously.
  - It is read by the previous word.

### `asrt`: Alternating Serial Reaction Time task (Howard & Howard 1997)
- **Source checked:** Howard, J. H., Jr., & Howard, D. V. (2013). Aging mind and brain: is implicit learning spared in
  healthy aging? *Frontiers in Psychology, 4*, 817 (PMC3819524), section on the ASRT.
  > "predictable and random events occur on alternate trials ... For example, a given participant might encounter the
  > regularity 1r2r4r3r1r2r4r3r …., where 1–4 represent different events and r represents any one of these."
- **Original:** Howard, J. H., Jr., & Howard, D. V. (1997). Age differences in implicit learning of higher order
  dependencies in serial patterns. *Psychology and Aging, 12*(4), 634–656. The original was not accessible. The
  definition is taken from the same authors' 2013 review.
- **Spec:**
  - pattern items `1, 2, 4, 3` (the review's example; the original varied the pattern across participants);
  - each pattern item is followed by a random item, uniform over the 4 events;
  - END after every 8 items.
  - States: `P1: 1→R1`; `R1: 1/2/3/4→P2` (1/4 each); … `P4: 3→R4`; `R4: 1/2/3/4→E`; `E: END→P1`.

---

## Classic AGL grammars

### `reber`: Reber (1967)
- **Source checked:** Reber, A. S. (1989). Implicit learning and tacit knowledge. *Journal of Experimental
  Psychology: General, 118*(3), 219–235, **Figure 1, p. 220**.
  > "This grammar was first used by Reber (1965, 1967)."

  > "Stimuli are generated by following any path of arrows leading from the initial State 1 to the terminal State 6.
  > The following are the five basic strings of the grammar with the loops or recursions in brackets: 1. T[S]XS;
  > 2. T[S]XX[[T]VPX]VV; 3. T[S]XX[[T]VPX]VPS; 4. P[[T]VPX]VV; 5. P[[T]VPX]VPS."
- **Original:** Reber, A. S. (1967). Implicit learning of artificial grammars. *Journal of Verbal Learning and Verbal
  Behavior, 6*, 855–863. The original was not accessible; the diagram is the author's own reproduction in the 1989
  review.
- **Spec** (read from Figure 1; the five basic strings above are all generated by it):
  - `S1: T→S2, P→S3`
  - `S2: S→S2, X→S4`
  - `S3: T→S3, V→S5`
  - `S4: X→S3, S→S6`
  - `S5: P→S4, V→S6`
  - `S6` (terminal): `END→S1`
- **Assumption:** uniform arc probabilities.

### `ks_a`: Knowlton & Squire (1996), Grammar A
- **Source checked:** Knowlton, B. J., & Squire, L. R. (1996). Artificial grammar learning depends on implicit
  acquisition of both abstract and exemplar-specific information. *Journal of Experimental Psychology: Learning,
  Memory, and Cognition, 22*(1), 169–181, **Figure 1A and Materials, p. 172**.
  > "Grammatical letter strings were generated from the finite-state Markovian rule system shown in Figure 1A. The
  > letter strings were formed by traversing the diagram from the in arrow to the out arrow, adding a letter at each
  > transition from one state to the next."

  > Figure 1 caption: "Grammar A was used in Experiment 1 (from Abrams & Reber, 1989)."
- **Spec** (read from Figure 1A):
  - `S1: X→S1, V→S2`
  - `S2: J→S3, T→S5, X→S4`
  - `S3: T→S1, END`
  - `S4: J→S4, END`
  - `S5: V→S4, END`
- **Check** (`automata.ipynb`, Part 3): this spec generates all 26 training entries (23 unique strings) and all 16 grammatical test items
  of the paper's Appendix, and rejects all 16 nongrammatical items.
- **Assumption:** uniform arc probabilities; an OUT arrow counts as one exit.

### `alamia_a` and `alamia_b`: Alamia et al. (2020), Grammars A and B
These are the grammars used by Ma & Xu (2025), Experiment 3.
- **Source checked:** Alamia, A., Gauducheau, V., Paisios, D., & VanRullen, R. (2020). Comparing feedforward and
  recurrent neural network architectures with human behavior in artificial grammar learning. *Scientific Reports,
  10*, 22172. Read in the arXiv version (arXiv:1902.04861), which is open: the publisher's page asked for a CAPTCHA.
  - Section 2.1, **p. 3**:
    > "In the regular grammars, the sequences' length ranged from 2 (grammar A) or 3 (grammar B) to an arbitrary
    > maximum length of 12 items. Longer sequences were discarded."
  - Figure 1 caption, **p. 4**:
    > "each correct sequence was generated starting at node S0 of each respective scheme, and then randomly choosing an
    > arc departing from that node and recording its letter. This procedure was iterated until one of the arc labeled
    > as 'out' was reached, thus terminating the string."
- **Grammar A** (Figure 1A, read from the rendered page). It is not the same as Knowlton & Squire's Grammar A: the
  X arc runs in the other direction, and there are different OUT arcs.
  - `S0: X→S0, V→S2`
  - `S2: J→S1, T→S4`
  - `S1: T→S0, END`
  - `S4: V→S3, END`
  - `S3: X→S2, J→S3, END`
- **Grammar B** (Figure 1A):
  - `S0: M→S1, V→S2`
  - `S1: V→S4, X→S6`
  - `S2: M→S6, X→S5`
  - `S3: T→S3, M→S1, V→S2`
  - `S4: R→S7, M→S6`
  - `S5: V→S6, T→S8`
  - `S6: R→S3, R→S7, T→S8`
  - `S7: V→S7, M→S9, END`
  - `S8: R→S8, X→S9, END`
  - `S9: END`
- **Non-deterministic:** `S6` has two R arcs (to S3 and to S7), so the same letters can come from different state
  paths. The bound therefore filters over the possible states (an observer cannot know which R arc was taken). The
  per-state reading uses the true state of the generator.
- **Length rule:** strings with more than 12 letters are discarded and redrawn. The bound conditions on this: an exit
  is weighted by the probability that the string can still end within the limit.
- **Assumption:** uniform arc choice ("randomly choosing an arc").

### Pothos (2007): excluded
Pothos, E. M. (2007). Theories of artificial grammar learning. *Psychological Bulletin, 133*(2), 227–244. The full
text was not accessible from this environment, so no grammar was taken from it. Any grammar it reproduces would also
need its original source checked.

---

## Random automata: RegBench (Akyurek et al. 2024)

- **Source checked:** Akyürek, E., Wang, B., Kim, Y., & Andreas, J. (2024). In-context language learning:
  architectures and algorithms. *ICML 2024*; arXiv:2401.12973 (v2), **Sections 3.1–3.2, p. 6**.
  > "1. Sample a number of states n uniformly from the interval (nmin = 4, nmax = 12). ... 2. Sample an alphabet size c
  > uniformly from the interval (cmin = 4, cmax = 18). ... 3. For each Si, choose a number of outgoing edges mi
  > uniformly from (mmin = 1, mmax = 4). Then, construct a set of edges (Si, xj, Sj), where all xj are sampled uniformly
  > without replacement from V, and all Sj are sampled uniformly without replacement from {S1, ..., Sn} \ Si. For every
  > symbol x′ not sampled in this step, construct an edge (Si, x′, S0). ... 4. Construct a new DFA A′ by minimizing A
  > (Hopcroft, 1971). 5. Finally, turn A′ into a probabilistic automaton without final states by defining each
  > T(Si, xj, Sj) = 1/mj for edges generated above (excluding edges into S0)"

  > Section 3.2: "(1) Sample a sequence length uniform between nmin = 1 and nmax = 50. (2) Initialize the sampling
  > procedure with S0."
- **Implementation** (`regbench_spec(seed)`):
  - The steps above are followed as written.
  - Minimization is done by partition refinement (Moore's algorithm). It gives the same minimal automaton as Hopcroft's.
  - S1…Sn are accepting; unreachable states are removed.
  - The public code (github.com/berlino/seq_icl) was not used; this is a re-implementation from the paper's text.
- **Readings we had to choose:**
  - "For each Si" is taken to include S0, which needs out-edges because sampling starts there.
  - Edges into S0 get probability 0, so S0 is never re-entered.
  - A string stops after its sampled length, and END follows. The bound gives END the probability
    P(length = n | length ≥ n) and spreads the rest over the state's edges. A learner can only reach this bound if it
    knows the length distribution.
  - END is not a state exit in the per-state reading, because the length decides it.
- **Seeds 1–3** (fixed, so every session builds the same automata):
  - `regbench_1` (n = 8 + S0, c = 11; 9 states after minimization):
    - `M0: E→M3, G→M4, J→M8`
    - `M1: J→M2`
    - `M2: H→M1`
    - `M3: G→M5, N→M7`
    - `M4: D→M2, H→M7, J→M6, R→M1`
    - `M5: B→M4, H→M7, I→M2, M→M1`
    - `M6: B→M5, H→M8, I→M2, M→M3`
    - `M7: B→M4, E→M3, R→M8`
    - `M8: A→M2, D→M5, G→M4, H→M3`
  - `regbench_2` (n = 11 + S0, c = 7; 11 states):
    - `M0: G→M10`
    - `M1: H→M5`
    - `M2: B→M10, H→M9`
    - `M3: G→M1`
    - `M4: G→M1, M→M3`
    - `M5: G→M3, M→M7`
    - `M6: G→M2, M→M5, Q→M8`
    - `M7: F→M3, H→M6, M→M5`
    - `M8: F→M10, G→M6, H→M4, M→M9`
    - `M9: D→M8`
    - `M10: D→M1, G→M7, M→M6, Q→M4`
  - `regbench_3` (n = 11 + S0, c = 5; 11 states):
    - `M0: N→M9, R→M4`
    - `M1: R→M7`
    - `M2: C→M8, D→M3, N→M6, R→M9`
    - `M3: P→M1`
    - `M4: N→M5, P→M9`
    - `M5: D→M8`
    - `M6: D→M3, N→M2, R→M5`
    - `M7: D→M3, N→M4, P→M10`
    - `M8: C→M2`
    - `M9: C→M6, N→M7, P→M1`
    - `M10: C→M3, D→M1, P→M7, R→M8`

  Every edge of a state has probability 1/(number of edges).
