# 15 · Sequence length and structure (Phase 3b): how fast does Mistral learn a repeating sequence?

**Question:** how does the learning speed of Mistral-7B-v0.3 (frozen, 8-bit) for a fixed repeating sequence depend on
the sequence's structure: its length *L*, the size of its vocabulary *V*, or **k\***, the shortest context (in words)
that fixes the next word uniquely?

**Status:** run on Kaggle (T4 x2); all 288 runs finished and all learned (P_final - P_random >= 0.10).
The executed notebook is `code/sequence_length_kaggle_executed.ipynb`. See [Results](#results).

**Notebook:** `code/sequence_length.ipynb`. It embeds `13_automata/code/automata_lib.py` unchanged (stream mapping,
forward pass with the logit lens, head ablation, learning score, speed-curve tools), so it does not need the repository.
It reuses Phase 3's setup cell, the word list of 06/13, Phase 3's tokenization (first subword of each word, BOS first)
and Phase 4's SMOKE_TEST pattern.

## Design
| | |
|---|---|
| Sequence length *L* | 3, 5, 8, 12, 20, 35, 50, 100 |
| Vocabulary *V* | 4, 8, 16 random real one-token words per run |
| Cells / runs | 24 cells, 12 runs each (own sequence and own words per run) = 288 streams |
| Stream | 400 random words, ~2,400 words of the repeating sequence (whole cycles), 400 random words: ~3,200 tokens (the Phase 3 format) |
| Sequence | *L* ≤ *V*: *L* different words (k\* = 1). *L* > *V*: all *V* words appear, the rest drawn with repeats, shuffled. Period exactly *L* (checked). |
| Readout | final layer, renormalized over the *V* words of the run (chance 1/*V*); the full-vocabulary version is also computed |

**k\*** (computed per sequence, around the cycle): the smallest *k* such that every window of the *k* previous words is
always followed by the same word. For *L* ≤ *V* it is 1 (no word repeats), whatever *L*. Mean k\* per cell is printed by
the notebook (e.g. 1.0 for *L* ≤ 8 at *V* = 8; 7.4 for *L* = 100, *V* = 4). Across cells, k\* correlates strongly with log *L*
(about 0.8) and negatively with log *V*, so the regressions below compare the three predictors against each other
rather than reading any one alone. The cells with *L* ≤ *V* (k\* = 1 at different *L*) are the clean test of *L*
against k\*; the cells with *L* > *V* at different *V* are the clean test of *V*.

## Measures
- **Cycles and tokens to 50% and 90% chance-corrected accuracy.** Cycle *c* = the *c*-th pass through the sequence
  (0 = first, unseen pass); tokens = cycles × *L*.
  - *relative* (as in Phase 3, C6): (P(c) − P_random) / (P_final − P_random);
  - *absolute* (check): (P(c) − P_random) / (1 − P_random).
  - P_random: first random phase (after 50 words of warm-up); P_final: the last whole cycles (about 800 tokens).
  - Per cell: the pooled crossing of the mean curve with a bootstrap 95% CI over runs, as in Phase 3, plus each run's own
    crossing (smoothed over at least 12 tokens, centred). Runs that never cross, or that did not learn
    (P_final − P_random < 0.10), are **censored** at the stream's number of cycles; "reached" counts the others.
- **Learning score** = (P_final − P_random) / (bound − P_random), bound = 1 (the next word is determined), final layer,
  renormalized and full vocabulary. The learning score by layer and the lens jump layer are also saved.
- **L, V or k\*?** Run-level OLS of log cycles and log tokens to 50% / 90% on log *L*, log *V*, k\* in all 7 combinations.
  Compared by leave-one-cell-out cross-validated R² (95% CI by resampling runs within cells). Tokens contain log *L* by
  construction, so judge the **cycles** rows.
- **Switch-off pass:** mean ablation (Wikipedia mean, as in Phase 3) of the top-16 induction heads vs the 16 layer-matched
  random heads (the sets of every earlier notebook), at *L* = 5, 20, 100 for all three *V* (`ABLATION_LENGTHS`,
  `ABLATION_VOCABS`). Loss of learning score, paired by run (95% CI), and cycles to 50% with the heads off.

## How to run (Kaggle, T4 x2)
1. Attach `HF_TOKEN` (Add-ons → Secrets), GPU on, Internet on. Optionally attach the dataset with the earlier cache
   (`induction_heads/head_means_*` is then reused; otherwise the head means are recomputed from Wikipedia, as in 14).
2. First run with `SMOKE_TEST = True` (3 cells × 2 runs, with switch-off passes; a few minutes plus model loading). It ends
   with "SMOKE TEST PASSED" and writes only to `sequence_length_smoke/`.
3. Set `SMOKE_TEST = False` and run all. 288 lens passes plus 2 × 108 switch-off passes (the 3 × 3 ablation cells,
   12 runs); the notebook prints the measured time per pass and the expected total after the first run. Every run is saved
   as it finishes, so a stopped session resumes. `RUN_MODEL = False` analyses saved runs without loading the model.

## Files written (`plasticity_lens_cache/sequence_length/`)
| File | Content |
|---|---|
| `L###_V##/mistral_trained_8bit_runNN.pkl` | one run: probabilities at every layer (full / renormalized), final log-probabilities, switch-off passes, the stream |
| `L###_V##/summary_L###_V##_*.pkl` | one cell's analysis (reused only if runs and analysis code are unchanged) |
| `summary_table.csv`, `run_table.csv` | one row per cell / per run |
| `regression_table.csv`, `ablation_table.csv`, `overview.png` | regression comparison, switch-off results, figure |

## Results
All 288 runs learned; the learning score is about 1.00 in every cell (0.998 at L = 3). First lens pass 17.5 s; whole run
about 109 min expected.

**Cycles to 50% / 90% (pooled crossing of the mean relative curve):**

| L | to 50%, V = 4 / 8 / 16 | to 90%, V = 4 / 8 / 16 |
|---|---|---|
| 3 | 7 / 5 / 5 | 16 / 12 / 12 |
| 5 | 5 / 4 / 3 | 10 / 8 / 7 |
| 8 | 4 / 3 / 2 | 9 / 5 / 5 |
| 12 | 3 / 2 / 2 | 6 / 4 / 3 |
| 20 | 3 / 2 / 2 | 4 / 3 / 2 |
| 35 | 2 / 1 / 1 | 3 / 2 / 2 |
| 50 | 2 / 1 / 1 | 2 / 2 / 2 |
| 100 | 1 / 1 / 1 | 2 / 2 / 2 |

Cycles fall as L grows; at a fixed L a larger V is faster. In tokens the cost rises with L (at L = 3: 21 tokens to 50% at
V = 4, 15 at V = 8 and 16). At V = 8 and 16, L = 3, 5 and 8 all have k\* = 1, yet their cycles still differ, so L matters
at fixed k\*.

**L, V or k\*** (leave-one-cell-out CV R², 95% CI over runs):

| predictors | cycles to 50% | cycles to 90% | tokens to 50% | tokens to 90% |
|---|---|---|---|---|
| L | 0.74 [0.72, 0.77] | 0.76 [0.73, 0.78] | 0.76 | 0.65 |
| V | -0.05 | -0.12 | -0.06 | -0.07 |
| k\* | 0.17 [0.13, 0.21] | 0.23 [0.16, 0.28] | 0.70 [0.60, 0.77] | 0.60 |
| L + V | **0.86** [0.84, 0.87] | **0.81** [0.77, 0.83] | 0.87 | 0.72 |
| L + k\* | 0.81 | 0.79 | 0.83 | 0.70 |
| V + k\* | 0.61 | 0.55 | 0.69 | 0.58 |
| L + V + k\* | 0.85 | 0.80 | 0.87 | 0.71 |

Speed follows L (inversely, in cycles) and V; k\* adds nothing to L + V. Caveats: k\* correlates about 0.83 with log L
across cells, so its signal largely overlaps L's; and tokens contain log L by construction, which is why k\* alone looks
good there. Judge the cycles columns.

**Switch-off** (loss of learning score, pooled over V, 36 runs per L, mean [95% CI]):

| L | top-16 off | random-16 off |
|---|---|---|
| 5 | 0.201 [0.162, 0.242] | 0.000 |
| 20 | 0.304 [0.270, 0.336] | 0.000 |
| 100 | 0.233 [0.210, 0.256] | 0.000 |

The induction heads matter at every length; random heads change nothing. The per-cell tables
(`summary_table.csv`, `ablation_table.csv`, regressions) are in the executed notebook's outputs and in the saved cache
files; they are not in the repository.

## Start-phase variant (added): where do the extra passes come from?
Short sequences and small vocabularies need more passes (see Results). One possible cause: the random start phase (400 random
words of the same vocabulary) is contrary evidence, since every word there is followed by every other. The variant changes
only that phase; the sequence, the words and the end phase are those of the main run (same seeds).

| Condition | Start phase | P_random |
|---|---|---|
| A, same words | 400 random words of the sequence's vocabulary (the main run; its saved runs are reused, not recomputed) | first random phase, as before |
| B, other words | 400 random words from *V* other words, disjoint from the vocabulary | 1/*V* |
| C, none | no start phase: the stream begins with the sequence (2,800 tokens) | 1/*V* |

Cells: *L* = 3, 5, 8, 20, 100 x *V* = 4, 16, 12 runs each, for B and C only (240 runs); no switch-off passes. For B and C the
full-vocabulary measures are not reported (their P_random is not 1/*V*). In B the next word of a start-phase word is not a
candidate, so those positions are not used.

**Tests, so the results can say which held:**
1. *If the contrary evidence in the start phase slows small vocabularies,* *V* = 4 should speed up in B and C toward *V* = 16:
   the gap in cycles to 50% / 90% between *V* = 4 and *V* = 16 should shrink from A to B and C.
2. *If short sequences need a fixed amount of repetition in any case* (about 15 tokens), the extra passes at *L* = 3-8 should
   remain in B and C: tokens to 50% about constant across conditions, cycles still above 1.

**How to run:** set `START_PHASE = "other"` (then `"none"`) in the settings and run all, once per value; smoke-test each value
first (`SMOKE_TEST = True`; a few minutes plus model loading). Attach the dataset holding the main run's output
(`sequence_length/`) so that A is found; the last part of the notebook then prints the comparison (per condition and cell:
cycles and tokens to 50% and 90%, "reached" counts for the censoring, the learning score, and the two tests above) and
saves `start_phase_comparison.csv`. Results go to `sequence_length_start_other/` and `sequence_length_start_none/`.
For a like-for-like comparison, A is also re-analysed from its saved runs with P_random = 1/*V* (analysis only; condition `same_1V`, summaries saved as `summary_*_p1V.pkl` next to the original ones, which are untouched). The comparison's pivots and the two tests use this version; its first table shows both A versions. Everywhere else in the notebook A keeps its original P_random (first random phase).
The analysis code version is 2 (the main run's summaries are recomputed from its run files with unchanged numbers).

**Status:** run on Kaggle for B and C (10 cells x 12 runs each; all 240 runs learned). Executed notebooks:
`code/sequence_length_start_other_kaggle_executed.ipynb` (B) and `code/sequence_length_start_none_kaggle_executed.ipynb`
(C; its last part shows the A/B/C comparison). The tables below use A re-analysed with P_random = 1/*V*.

### Results (pooled crossing; cycles to 50% / 90%, then tokens to 50%)
Columns L = 3, 5, 8, 20, 100.

| | A (1/V), V = 4 | B, V = 4 | C, V = 4 | A (1/V), V = 16 | B, V = 16 | C, V = 16 |
|---|---|---|---|---|---|---|
| cycles to 50% | 7 / 5 / 4 / 3 / 1 | 2 / 2 / 2 / 1 / 1 | 1 / 2 / 2 / 1 / 1 | 5 / 3 / 2 / 2 / 1 | 2 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 |
| cycles to 90% | 16 / 10 / 9 / 4 / 2 | 4 / 3 / 4 / 2 / 2 | 2 / 2 / 3 / 2 / 2 | 12 / 7 / 5 / 2 / 2 | 3 / 3 / 2 / 2 / 1 | 2 / 2 / 2 / 2 / 1 |
| tokens to 50% | 21 / 25 / 32 / 60 / 100 | 6 / 10 / 16 / 20 / 100 | 3 / 10 / 16 / 20 / 100 | 15 / 15 / 16 / 40 / 100 | 6 / 5 / 8 / 20 / 100 | 3 / 5 / 8 / 20 / 100 |

The learning score is about 1.00 in every cell and condition. Cycles are integers with a floor of 1 (the first repeat), so
the resolution is coarse. Censoring: every run reached both levels ("runs learned" 12/12 in all cells).

**Test 1: does V = 4 speed up toward V = 16 without the contrary evidence? Largely yes.** The gap in cycles to 50%
(V = 4 minus V = 16) at L = 3, 5, 8, 20, 100 is 2 / 2 / 2 / 1 / 0 in A, and 0 / 1 / 1 / 0 / 0 in both B and C. At 90% it is
4 / 3 / 4 / 2 / 0 in A, 1 / 0 / 2 / 0 / 1 in B and 0 / 0 / 1 / 0 / 1 in C. V = 4 at L = 3 drops from 7 cycles (A) to 2 (B)
and 1 (C).

**Test 2: do short sequences need a fixed amount of repetition (about 15 tokens)? No, mostly not.** Tokens to 50% at
L = 3-8 fall from 15-32 in A to 5-16 in B and 3-16 in C, and only 1-2 passes remain. A small floor remains: about 2 passes
to 90% at L = 3-8 even with no start phase, and 3 at L = 8, V = 4.

**Reading:** most of the extra passes that short sequences and small vocabularies need in the main design are caused by
the same-vocabulary random start phase (contrary evidence). Other words (B) already remove most of it; no start phase (C)
removes slightly more. What remains is about one to two passes (one exposure is the minimum). B and C are alike, so it is
the contrary evidence from the *same* words, not the mere presence of a preceding phase, that slows learning.
Regressions in these 10 cells (B): cycles to 50% is not predicted by L, V or k\* (CV R2 at most 0.04); cycles to 90% is
predicted best by L + k\* (0.66 against 0.44 for L alone), a weak and cautiously read hint that k\* matters once the
start phase's evidence is gone.

## Choices to know about
- The probability of the correct word is used (not argmax accuracy), as in Phase 3.
- For *L* ≤ *V* only *L* of the *V* words occur in the sequence; the others are candidates and appear in the random phases.
- The random phase before the sequence gives P_random; the random phase after it is kept only for the Phase 3 stream
  format (it is not used in the speed measures).
- Several cells with *V* = 4 and large *L* may not reach 90% within ~24–120 cycles; such runs are censored, not dropped.
