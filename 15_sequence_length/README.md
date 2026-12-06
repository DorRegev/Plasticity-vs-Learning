# 15 · Sequence length and structure (Phase 3b): how fast does Mistral learn a repeating sequence?

**Question:** how does the learning speed of Mistral-7B-v0.3 (frozen, 8-bit) for a fixed repeating sequence depend on
the sequence's structure: its length *L*, the size of its vocabulary *V*, or **k\***, the shortest context (in words)
that fixes the next word uniquely?

**Status:** the notebook is written and ready for Kaggle. **No results yet**: the GPU run is still to do. The design,
the k\* computation, the analysis and the regressions were checked locally on synthetic runs (no model). The
`SMOKE_TEST` below is what must be run on Kaggle first.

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

## Choices to know about
- The probability of the correct word is used (not argmax accuracy), as in Phase 3.
- For *L* ≤ *V* only *L* of the *V* words occur in the sequence; the others are candidates and appear in the random phases.
- The random phase before the sequence gives P_random; the random phase after it is kept only for the Phase 3 stream
  format (it is not used in the speed measures).
- Several cells with *V* = 4 and large *L* may not reach 90% within ~24–120 cycles; such runs are censored, not dropped.
