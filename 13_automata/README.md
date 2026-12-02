# 13 · Automata: prediction-based learning or chunking?

**Background:** Conway, Janacsek, Buffington & Ullman (2026), "The what, how and where of statistical learning: a
neurocognitive synthesis", *Nature Reviews Neuroscience*, doi:10.1038/s41583-026-01100-x (the PDF read here still
shows "Published online: xx xx xxxx"; quotes are from its p. 4). They distinguish two learning processes:
- **prediction-based learning:** "a fundamentally gradual process in which predictions are updated incrementally with
  each trial";
- **chunking:** "the rapid extraction of a chunk (potentially after a single exposure)". In EP tasks, learning "can
  occur very quickly, after only one or two exposures to the larger units".

In artificial grammar tasks, "'chunk strength' (for example, as measured by the relative frequency of two-element and
three-element groupings of letter strings) can influence participants' ability to distinguish grammatical from
ungrammatical test items". Their refs. 95–96 are Perruchet & Pacteau 1990 and Knowlton & Squire 1996.

**Question:** which of the two describes Mistral-7B's in-context learning of our grammars?

**Scope of this version:** AGL and SRTT. The set of 13 grammars is added by **Phase 3** (`code/automata_phase3.ipynb`,
see [Phase 3](#phase-3-different-automata) below), which also runs these parts on every grammar.

## Parts
1. **Learning speed:** P(correct next word) as a function of the number of earlier exposures, counted within the
   grammar phase:
   - SRTT: passes through the same point of the cycle;
   - AGL: visits to the current state, and earlier occurrences of the current 2-word and 3-word chunk.

   For each, the number of exposures to reach 50% and 90% of the final level (the mean over the last 1,000 grammar
   words), with bootstrap CIs over runs. **Label:** step-like if 90% is reached within 2 exposures, "fast, then gradual"
   if 50% is reached within 2, otherwise gradual.
2. **Chunk strength vs. grammar probability (AGL):** per run, P(correct) is regressed on the grammar's transition
   probability and log state visits (base model), then on the same plus the bigram and trigram chunk strength (full
   model).
   - Chunk strength is the running count, log(1 + count), following Knowlton & Squire's definition.
   - A second version uses the running relative frequency (an n-gram estimate).
   - Reported: delta R² and standardized coefficients, with 95% CIs over runs; the predictor correlations are printed,
     because counts and visits rise together.
   - SRTT has no branching, so it is not used here.
3. **Separating grammaticality from chunk strength:** the design of Knowlton & Squire (1996), Experiment 1, adapted to
   next-word prediction. It is described below.

**Data:** parts 1–2 use the existing streams (the 20 runs per grammar of `05` run 2 and `11`) and the final-output
probabilities saved on Drive by `05`, so they need no new forward passes. If those are missing, they are computed once
and saved under `05`'s name.

## Knowlton & Squire (1996): verified from the paper
Knowlton, B. J. & Squire, L. R. (1996). "Artificial grammar learning depends on implicit acquisition of both abstract
and exemplar-specific information". *J. Exp. Psychol. Learn. Mem. Cogn.* 22(1), 169–181. doi:10.1037/0278-7393.22.1.169.
Read from the open copy at lead.u-bourgogne.fr.

**Grammar A** (their Figure 1, p. 172, from Abrams & Reber 1989). Strings are formed "by traversing the diagram from
the in arrow to the out arrow, adding a letter at each transition":

| State | Next letters |
|---|---|
| S1 | X (stay), V → S2 |
| S2 | J → S3, T → S5, X → S4 |
| S3 | T → S1, or end |
| S4 | J (stay), or end |
| S5 | V → S4, or end |

The notebook checks this reading: it generates all 26 listed training strings and all 16 grammatical test items, and
rejects all 16 nongrammatical ones.

**The rest of the design:**
- **Training:** "Twenty-three training items". The Appendix lists 26 entries, 3 of them repeated.
- **Chunk strength:** "Chunks were defined as the bigrams and trigrams that appeared in the item … The associative
  strength of a chunk was defined as the number of times it had appeared in the training items. The chunk strength of
  each test item was calculated by averaging the associate strengths of each chunk in the item" (p. 172).
  - Our implementation of this definition, on the 23 unique training items, reproduces the Appendix values within 0.22
    on average (10 of 32 exactly). The paper does not fully specify the counting convention.
- **Test items:** 32 in total, "constructed so that chunk strength was equal for grammatical and nongrammatical items".
  - 16 nongrammatical items were made "by introducing an error in each of 16 different grammatical items".
  - There are 8 items each of grammatical/high (GH), grammatical/low (GL), nongrammatical/high (NGH) and
    nongrammatical/low (NGL) chunk strength, with mean chunk strength 8.6, 5.8, 8.6 and 5.4 (Appendix).
- **Result (controls, Table 3):** endorsement 64.6% GH, 62.5% GL, 54.9% NGH, 28.1% NGL. "Grammatical rule adherence
  and chunk strength exerted separate effects on grammaticality judgments". Chunk strength mattered most for the
  nongrammatical items.

**Our adaptation:**
- **Training stream:** per run, X, V, J, T and the string end are mapped to 5 random one-token words. The 26 training
  entries are shown in random order, 12 times over.
- **Test:** each of the 32 test items is then scored, with the training stream's cache reused. The score is the mean
  log-probability per word of the item and its end word, the analog of endorsement.
- **Analysis:** grammaticality, chunk-strength and interaction effects per run, and an item-level regression, with 95%
  CIs over 20 runs.

## Code
- [`code/automata.ipynb`](code/automata.ipynb), with plain-language explanations before every part.
  [Open in Colab](https://colab.research.google.com/github/DorRegev/Plasticity-vs-Learning/blob/main/13_automata/code/automata.ipynb)
- **Reused:** the setup, streams and lens tools of `06`; the final outputs saved by `05`.
- **Time on a Colab T4:**

  | Step | Time |
  |---|---|
  | Setup | ~10 min |
  | Parts 1–2 | ~1 min |
  | Part 3 | ~5 min |

  Part 3 is saved per run under `MyDrive/plasticity_lens_cache/automata/`.

## Run on Kaggle
The shared setup cells (from `06`, used by `13` and by notebooks built after it) detect Kaggle (`/kaggle` exists). On
Kaggle they:
- read saved results from a Kaggle dataset under `/kaggle/input/`, copied into the working folder (files over 500 MB,
  such as the tuned lens, are linked instead);
- write new results to `/kaggle/working/plasticity_lens_cache/`;
- skip `drive.mount`;
- take the Hugging Face token from Kaggle Secrets;
- stop with a message on a P100, where 8-bit loading may not be supported.

**1. Upload these files as a Kaggle dataset.** Keep the folders. Upload either the folder `plasticity_lens_cache` with
only these files in it, or the two subfolders themselves; both are found.

| File in `MyDrive/plasticity_lens_cache/` | Needed for | If missing |
|---|---|---|
| `induction_heads/repeat_scores_scores_mistral_trained_8bit_c8d03a42.npy` | setup (induction scores) | recomputed during setup (a few minutes) |
| `induction_heads/prev_token_scores_scores_mistral_trained_8bit_c8d03a42.npy` | setup | recomputed during setup (downloads Wikipedia text) |
| `induction_heads/srtt_prefix_scores_scores_mistral_trained_8bit_c8d03a42.npy` | setup | recomputed during setup (a few minutes) |
| `induction_heads/head_means_scores_mistral_trained_8bit_c8d03a42.npy` | setup | recomputed during setup (downloads Wikipedia text) |
| `head_specialization/agl_mistral_trained_8bit_baseline_b6639803_n20.pkl` | Parts 1–2 | recomputed by Part 1 (~4 min) |
| `head_specialization/srtt_mistral_trained_8bit_baseline_b6639803_n20.pkl` | Parts 1–2 | recomputed by Part 1 (~4 min) |
| `automata/ks1996_*.pkl` | Part 3 | written by this notebook; nothing to upload on the first run |

The notebook checks this list right after setup starts and prints `yes` or `MISSING` for each file, with what happens
if it is missing. Nothing in the list is required: every file can be recomputed. Uploading the first six saves about 10
minutes and keeps the induction heads identical to the earlier runs.

**2. Create a Kaggle notebook from this one.** In a new Kaggle notebook, choose File → Import Notebook and give it
`13_automata/code/automata.ipynb`: download the file from GitHub and upload it, or paste its GitHub URL if the dialog
offers that. Then:
- **Settings → Accelerator → GPU T4 x2** (not P100) and **Settings → Internet → on** (to download the model);
- **Add Input →** your dataset;
- **Add-ons → Secrets →** add `HF_TOKEN` (a Hugging Face token with access to `mistralai/Mistral-7B-v0.3`) and attach
  it to this notebook.

If you have several input datasets, you can set `KAGGLE_DATASET` in the first cell to the dataset's folder name; by
default all inputs are searched.

**3. Run all.** It takes the same time as on Colab. New results are in `/kaggle/working/plasticity_lens_cache/`. To
keep them, download them from the Output tab (or save the output as a new dataset version), and add them to Drive if
you want Colab to find them too.

## Testing before the GPU run
- The whole notebook ran on CPU with a tiny random Mistral, including every plot and table, and a second time loading
  the saved outputs.
- **Kaggle, simulated in the container:**
  - a read-only `/kaggle/input/<dataset>/plasticity_lens_cache/` with the test files, and `/kaggle/working`;
  - the notebook found the dataset, copied it, printed the file check, read Parts 1–2's outputs from it, and wrote
    Part 3's results to `/kaggle/working/plasticity_lens_cache/`.
  - The Kaggle Secrets call and the P100 stop could not be exercised there.
- **Sanity checks:**
  - one P(correct) per prompt word;
  - the exposure counts are recomputed from scratch using only earlier words;
  - the Grammar A reading and the chunk-strength definition are checked against the paper's items and values;
  - every mapped word is one token, and each test item tokenizes the same alone as after the training stream;
  - our chunk strength correlates with the paper's values (r = 0.97 in the test).

## Results (runs 1 and 2, Kaggle T4)
- **Files:**
  - run 2, the current notebook, with all the numbers below:
    [`code/automata_run2_kaggle_executed.ipynb`](code/automata_run2_kaggle_executed.ipynb), HTML
    [`code/automata_run2_kaggle_executed.html`](code/automata_run2_kaggle_executed.html);
  - run 1, before the chance-corrected speed, the VIFs, the residualized version and the human table were added:
    [`code/automata_run1_kaggle_executed.ipynb`](code/automata_run1_kaggle_executed.ipynb), HTML
    [`code/automata_run1_kaggle_executed.html`](code/automata_run1_kaggle_executed.html).
- **Data:**
  - Parts 1–2: 20 runs per grammar, 2,746 AGL and 2,878 SRTT grammar-phase positions per run. The six saved files were
    read from the Kaggle dataset.
  - Part 3: 20 runs, computed in each run (about 4 min). The values are identical in both runs.

### Part 1: learning speed
**P_random** (the random phase, after the first 50 words) and the **final level** (the last 1,000 grammar words), mean
[95% CI] over runs:
- AGL: P_random 0.193 [0.190, 0.196], final 0.391 [0.383, 0.399];
- SRTT: P_random 0.199 [0.195, 0.203], final 0.998 [0.997, 0.998].

**Chance-corrected, (P(k) − P_random) ÷ (final − P_random)** (0 = random-phase level, 1 = final level). This is the
version to use:

| Grammar | Exposure | to 50% | to 90% | level at k = 0 / 1 / 2 / 5 / 10 | label |
|---|---|---|---|---|---|
| AGL | state visits | 29 [23, 46] | 119 [66, 129] | −0.02 / 0.06 / 0.02 / 0.01 / 0.19 | gradual |
| AGL | bigram | 18 [17, 23] | 60 [54, 67] | −0.04 / −0.00 / 0.04 / 0.18 / 0.29 | gradual |
| AGL | trigram | 10 [8, 11] | 34 [29, 36] | −0.05 / 0.08 / 0.17 / 0.34 / 0.53 | gradual |
| SRTT | cycle (state visits) | 3 [3, 4] | 8 [7, 8] | −0.04 / 0.04 / 0.26 / 0.80 / 0.94 | gradual |
| SRTT | bigram | 3 [3, 3] | 7 [7, 8] | −0.03 / 0.05 / 0.28 / 0.81 / 0.95 | gradual |
| SRTT | trigram | 3 [3, 3] | 7 [7, 8] | −0.03 / 0.06 / 0.31 / 0.83 / 0.95 | gradual |

**Fraction of the final level, P(k) ÷ final** (kept for comparison; it ignores chance):

| Grammar | Exposure | to 50% | to 90% | level at k = 0 / 1 / 2 / 5 / 10 | label |
|---|---|---|---|---|---|
| AGL | state visits | 1 [0, 3] | 102 [62, 110] | 0.49 / 0.53 / 0.50 / 0.50 / 0.59 | fast, then gradual |
| AGL | bigram | 2 [1, 3] | 51 [43, 54] | 0.47 / 0.49 / 0.51 / 0.58 / 0.64 | fast, then gradual |
| AGL | trigram | 1 [0, 1] | 22 [18, 25] | 0.47 / 0.53 / 0.58 / 0.67 / 0.76 | fast, then gradual |
| SRTT | cycle (state visits) | 3 [3, 3] | 7 [6, 7] | 0.17 / 0.23 / 0.41 / 0.84 / 0.95 | gradual |
| SRTT | bigram | 3 [3, 3] | 7 [6, 7] | 0.18 / 0.24 / 0.43 / 0.85 / 0.96 | gradual |
| SRTT | trigram | 3 [3, 3] | 6 [6, 7] | 0.18 / 0.24 / 0.44 / 0.86 / 0.96 | gradual |

- **AGL is gradual.**
  - Half of the learning range takes 29 state visits, 18 bigram exposures or 10 trigram exposures.
  - 90% takes 119, 60 or 34.
  - After 2 exposures, at most 17% of the range is covered.
  - The "fast, then gradual" label of the uncorrected version came only from the k = 0 level already being near half
    the final level (the same 5 words filled the random phase).
- **SRTT is fast but not step-like.**
  - The level is about 5% after one cycle and about 28% after two.
  - 50% is reached at 3 cycles and 90% at 7–8 cycles: a short ramp, not a one-shot chunk.
- **Within AGL, the longer the chunk, the faster** (trigram < bigram < state, in exposures). Each trigram exposure is
  also more specific than a state visit.

### Part 2: chunk strength vs. grammar probability (AGL; 20 runs, 95% CI over runs)
| Chunk terms | R² base | R² full | delta R² | runs with delta R² > 0.01 |
|---|---|---|---|---|
| raw counts, log(1 + count) | 0.140 [0.112, 0.170] | 0.195 [0.167, 0.222] | **0.055 [0.037, 0.076]** | 17 of 20 |
| raw counts residualized on state visits | 0.140 [0.112, 0.170] | 0.195 [0.167, 0.222] | **0.055 [0.037, 0.076]** (identical by construction) | 17 of 20 |
| relative frequencies | 0.140 [0.112, 0.170] | 0.206 [0.168, 0.252] | **0.066 [0.044, 0.091]** | 17 of 20 |

**Standardized coefficients, with the VIF** (mean over runs; maximum in brackets):

| Chunk terms | grammar probability | log state visits | bigram | trigram |
|---|---|---|---|---|
| raw counts | 0.29 [0.25, 0.33]; VIF 1.23 (1.33) | 0.00 [−0.06, 0.07]; VIF 2.84 (3.03) | 0.24 [0.18, 0.31]; VIF 4.73 (5.41) | 0.09 [0.03, 0.14]; VIF 2.38 (2.62) |
| residualized on state visits | 0.29 [0.25, 0.33]; VIF 1.23 (1.33) | 0.24 [0.21, 0.27]; VIF 1.00 (1.01) | **0.15 [0.11, 0.19]**; VIF 1.81 (1.98) | **0.07 [0.02, 0.12]**; VIF 1.69 (1.85) |
| relative frequencies | 0.17 [0.13, 0.21]; VIF 1.33 (1.50) | 0.22 [0.19, 0.25]; VIF 1.03 (1.05) | **0.13 [0.08, 0.18]**; VIF 1.22 (1.30) | **0.15 [0.10, 0.19]**; VIF 1.55 (1.71) |

- **Chunk strength explains variance beyond the grammar probability and state visits:** delta R² is 0.055–0.066, with
  CIs excluding 0, in 17 of 20 runs.
- **Which coefficients are interpretable:**
  - **delta R² in every version.** It does not depend on how correlated predictors are split.
  - **the grammar-probability coefficient in every version** (VIF ≤ 1.5).
  - **not the raw-count coefficients of state visits and bigram counts.** State visits and bigram counts correlate
    0.78, and the bigram VIF reaches 5.41 in some runs. Their split is arbitrary: state visits get 0.00 there but 0.24
    once the chunk counts are residualized.
  - **the residualized chunk coefficients** (VIF ≤ 2). Chunk familiarity beyond the amount of exposure to the state:
    bigram 0.15 [0.11, 0.19], trigram 0.07 [0.02, 0.12].
  - **the relative-frequency coefficients** (VIF ≤ 1.7), the primary version: bigram 0.13 [0.08, 0.18] and trigram
    0.15 [0.10, 0.19].
- **Two readings agree:**
  - chunk **familiarity** (residualized counts; the chunking measure) and chunk **conditional frequency** (relative
    frequencies; an n-gram prediction statistic) each add about 0.1–0.15 SD per chunk term;
  - this is beyond the grammar's transition probability and the state visits (0.22–0.24 SD).
  - Relative frequencies are themselves prediction-based statistics, so this part alone does not decide between the
    two accounts. Part 1 (gradual) does point to prediction-based learning.

### Part 3: grammaticality vs. chunk strength (Knowlton & Squire design; 20 runs)
**Model scores (mean log P per word of each test item after the training stream, 95% CI over runs):**
- GH −1.31 [−1.40, −1.22]
- GL −1.53 [−1.66, −1.41]
- NGH −1.99 [−2.12, −1.88]
- NGL −2.54 [−2.68, −2.40]

**Human results (Knowlton & Squire 1996, Experiment 1, p. 173).** Endorsement rates in % (Table 3):

| Item type | Controls (n = 18) | Amnesic patients (n = 11) | Model (log P per word) |
|---|---|---|---|
| Grammatical, high chunk strength | 64.6 | 61.4 | −1.31 |
| Grammatical, low chunk strength | 62.5 | 63.7 | −1.53 |
| Nongrammatical, high chunk strength | 54.9 | 56.8 | −1.99 |
| Nongrammatical, low chunk strength | 28.1 | 30.7 | −2.54 |

| Effect | Controls | Amnesic patients | Model (95% CI over runs) |
|---|---|---|---|
| Grammaticality, G − NG | +22.0 points (63.5 vs. 41.5) | +18.7 points (62.5 vs. 43.8) | +0.85 [0.73, 0.96] log P; 20 of 20 runs |
| Chunk strength, H − L | +14.4 points (59.7 vs. 45.3) | +11.9 points (59.1 vs. 47.2) | +0.39 [0.31, 0.47]; 20 of 20 runs |
| Interaction, (NGH − NGL) − (GH − GL) | +24.7 points | +28.4 points | +0.32 [0.19, 0.46]; 17 of 20 runs |
| Point-biserial effect size, rule / chunk | .50 / .39 | .52 / .27 | (item regression: grammatical 0.81 [0.71, 0.92], chunk strength 0.12 [0.07, 0.17] per SD) |

Quotes (p. 173; group sizes from the degrees of freedom, t(17) and t(10)):
- "The controls endorsed 63.5% of the grammatical items and 41.5% of the nongrammatical items, t(17) = 5.27, p < .01.
  The amnesic patients endorsed 62.5% of the grammatical items and 43.8% of the nongrammatical items, t(10) = 3.28,
  p < .01."
- "Controls endorsed 59.7% of the high chunk-strength items and 45.3% of the low chunk-strength items,
  t(17) = 3.10, p < .05; whereas amnesic patients endorsed 59.1% of the high chunk-strength items and 47.2% of the low
  chunk-strength items, t(10) = 3.84, p < .05"
- "For the controls, the effect size was .50 for rule adherence and .39 for chunk strength, as calculated by
  point-biserial correlations. For amnesic patients, the effect size was .52 for rule adherence and .27 for chunk
  strength."
- "The ANOVA yielded main effects of grammatical status, F(1, 27) = 34.26 … and chunk strength, F(1, 27) = 16.6 … The
  significant interaction between grammaticality and chunk strength, F(1, 27) = 17.54 … reflected the fact that chunk
  strength exerted most of its effect on nongrammatical items."

**The model reproduces the human pattern:** both main effects, and chunk strength mattering mostly for nongrammatical
items. The units differ (a yes/no endorsement vs. a continuation probability), so only directions and relative sizes
are compared. As for the humans, grammaticality is the larger effect.

### What it shows
- **Learning speed:** once chance is accounted for, AGL learning is gradual: 50% of the range takes 10–29 exposures,
  90% takes 34–119. SRTT rises over 3 (50%) to 7–8 (90%) cycles. Neither shows the 1–2-exposure step that chunking predicts. This fits
  prediction-based learning (Conway et al.: "a fundamentally gradual process").
- **Chunk strength adds to the grammar:** in AGL it explains a further 5.5–6.6% of the variance in P(correct), beyond
  the transition probability and state visits. The interpretable coefficients (residualized counts or relative
  frequencies, VIF ≤ 2) give 0.07–0.15 SD per chunk term.
- **Knowlton & Squire's design:** the model is sensitive to both grammaticality and chunk strength, with the same
  interaction as human participants, amnesic patients included.

## Phase 3: different automata

**Question:** do our main findings hold beyond our one AGL grammar and our one SRTT sequence, and can "counting" be
tested properly? The main findings are:
- learning toward the bound;
- the lens jump;
- the role of the top-16 induction heads;
- per-state reading;
- the Conway learning-speed and chunk-strength results.

**Notebook:** [`code/automata_phase3.ipynb`](code/automata_phase3.ipynb), with plain-language explanations before every
part. It runs on Kaggle or Colab with the shared setup of `06`–`13`.
[Open in Colab](https://colab.research.google.com/github/DorRegev/Plasticity-vs-Learning/blob/main/13_automata/code/automata_phase3.ipynb)

**Status:** built and tested on CPU; not yet run on the GPU (no results yet).

### A. Grammar library ([`grammars.md`](grammars.md))
There are 13 grammars in one spec format: states; exits (symbol, next state, probability); a start state; and how a
string ends. Every definition was checked against the source's full text, and `grammars.md` gives the citation, page
and a short quote for each.

| family | grammars |
|---|---|
| ours | `agl` (our AGL grammar), `srtt` (our SRTT sequence) |
| controlled variants of `agl` | `agl_unequal` (exits 0.7/0.2/0.1 and 0.8/0.2); `agl_swap` (the same, every state's exit probabilities reversed halfway through the grammar phase) |
| SRTT | `nissen_bullemer` (4231324321; checked in Cohen, Ivry & Keele 1990, p. 18); `asrt` (pattern 1r2r4r3r; checked in Howard & Howard 2013) |
| classic AGL | `reber` (Reber 1967, diagram in Reber 1989, Fig. 1, p. 220); `ks_a` (Knowlton & Squire 1996, Grammar A, p. 172); `alamia_a`, `alamia_b` (Alamia et al. 2020, Fig. 1A; the grammars of Ma & Xu 2025, Exp. 3) |
| random automata | `regbench_1`–`regbench_3`: generated by the RegBench procedure (Akyurek et al. 2024, Sections 3.1–3.2, p. 6), seeds 1–3 |

**Excluded and assumed:**
- **Pothos (2007)** is excluded: its full text was not accessible.
- **Arc probabilities:** none of the classic sources gives them, so every exit is equally likely.
- **SRTT sequences:** they get an END after every cycle, as our SRTT does.
- **Readout:** the renormalized readout uses each grammar's own words (+ END). Both chance levels are reported:
  1/#allowed exits per state, and 1/(#words + 1).

### B. `code/automata_lib.py`
This file holds the tools, model-agnostic so that Phase 4 can reuse them for other models:
- layers, heads, head_dim and GQA groups are read from the model config (Llama-style decoders);
- grammar specs and validity checks;
- stream generation with the Bayes-optimal bound;
- attention capture: chosen heads are recomputed in float32 and read, and the output is unchanged;
- logit lens (full vocabulary and renormalized);
- mean ablation;
- induction scoring: prefix matching, our copying score, Olsson's OV-circuit copying score;
- the analyses below.

The notebook writes its own copy of the file to disk, so it needs no repository checkout. With Mistral 8-bit it uses
the existing top-16 and random-16 heads.

### C. Per grammar (12 runs; random 400 / grammar 2,400 / random 400 words; each run has its own random real words)
1. **C1.** P(correct) curve, and **learning score** = (P_last − P_random) / (bound − P_random). The bound is the
   Bayes-optimal probability of every next word, including the length rules (Alamia: at most 12 letters; RegBench:
   lengths 1–50). For the non-deterministic Alamia B, it filters over the states a string can be in.
2. **C2.** Renormalized logit lens: the layer with the largest one-layer increase, with a bootstrap 95% interval.
3. **C3.** Top-16 vs. random-16 mean ablation, paired, with 95% CIs. Reported: the change in P_last, the share of
   learning lost, and top − random.
4. **C4.** Per-state reading as in `11`: fraction of attention on the exits, selectivity, diagonal advantage, and
   attention vs. counts and vs. output within (state, exit). All of these are compared with the random-16 heads.
5. **C5.** Counting test. The output split and the attention split are compared with:
   - the true probabilities;
   - an ideal counter (all earlier visits);
   - recency counters (last *k* = 1–50 visits);
   - fixed preferences.

   For the swap variant: the visits until the output and the attention shift halfway, compared with the same measure
   for the ideal counter and the recency counters on the same streams.
6. **C6.** The Conway add-on (Parts 1–2 above) for every grammar:
   - chance-corrected learning speed by state visits, bigram exposures and trigram exposures (k50, k90, shape);
   - chunk-strength delta R², with the chunk counts residualized on state visits.
7. **D.** Summary table, one row per grammar, also saved as `automata_phase3/summary_table.csv`.

### Running it (Kaggle, like `12` and `13`)
1. **Dataset:** the same files as in "Run on Kaggle" above. Only the four `induction_heads/` files matter here; Phase 3
   needs no `head_specialization/` or `automata/` files.
2. **Notebook:** import `13_automata/code/automata_phase3.ipynb`. Then set:
   - GPU T4 x2;
   - Internet on;
   - Add Input → your dataset;
   - the `HF_TOKEN` secret.
3. **Run all.**
   - The notebook prints a check of the saved files, then a time estimate per grammar, measured on the first stream.
     Expect about 10 s per forward pass, 3 passes per run, so ~35 s per run: 13 grammars × 12 runs ≈ 90 min, plus
     ~10 min of setup.
   - **Subset:** set `GRAMMARS_TO_RUN` in the Phase 3 settings cell, e.g. `["agl", "agl_unequal", "agl_swap"]` for
     the counting variants alone. `RUN_MODEL = False` only analyses what is saved.
4. **Keep the output:** download `/kaggle/working/plasticity_lens_cache/automata_phase3/` from the Output tab, or save
   the output as a dataset.

**Saved per grammar** (resumable, and can be split across sessions):

| file | size | needed for |
|---|---|---|
| `automata_phase3/<grammar>/<grammar>_mistral_trained_8bit_runNN.pkl` | ~1.5 MB per run | resuming, and re-analysing without the GPU |
| `automata_phase3/<grammar>/summary_<grammar>_mistral_trained_8bit.pkl` | small | the tables C1–C6 and D |
| `automata_phase3/summary_table.csv` | small | the summary table |

- **Resuming:** a saved run is reused when its stream and heads match. A stopped session therefore continues from the
  last saved run.
- **Splitting across sessions:** run different `GRAMMARS_TO_RUN` in different sessions, saving each session's output
  as a dataset. Then add all those datasets (plus the main one) as inputs to the last session.
  - This notebook's setup reads **every** attached dataset that holds saved results. The shared setup of the other
    notebooks reads only the first one it finds.
  - A grammar with only its summary file uploaded still appears in the tables.

### Testing before the GPU run
- **CPU, tiny random Mistral (4 layers × 4 heads), 3 runs per grammar and shorter streams:**
  - the whole notebook ran, every table and plot included;
  - a second time, it loaded the saved runs and recomputed the summaries.
- **Kaggle, simulated in the container:**
  - two input datasets: the main cache, plus a "session 1" output holding `agl` and `srtt`;
  - `GRAMMARS_TO_RUN = ["ks_a"]`;
  - the notebook read both datasets, ran only `ks_a`, and showed `agl`, `srtt` and `ks_a` in the tables.
- **Library checks** (`automata_lib.py`, tiny model):
  - attention capture equals eager attention (max difference 7e-9) and leaves the output unchanged (0 difference);
  - the lens on the last layer equals the output;
  - mean ablation equals the shared `ablate_heads`;
  - prefix-matching, copying and OV scores run.

  On the GPU, the notebook repeats the capture and ablation checks, and compares the library's prefix-matching scores
  with `03`'s saved scores.
- **Sanity checks printed by the notebook:**
  - every spec is a valid probabilistic automaton;
  - all 156 streams match their specs: legal arcs, unbroken state sequences, distributions summing to 1, length rules,
    exit frequencies (largest |z| reported), one token per word;
  - attention rows sum to 1;
  - output and attention splits sum to 1;
  - the running counts are recomputed from scratch at random positions.
  - In the tiny random model (near-even attention), the attention-split adaptation curve equals the ideal counter's,
    as it must: even attention reproduces the counts.
