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

**Scope of this version:** AGL and SRTT. The planned set of 13 grammars was not defined in this repository when this
folder was created. The code takes any list of streams, so they can be added later (`streams13` and the Part 2
regression).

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

## Results
To be added after the Colab run.
