# 12 · Instructed copying

**Question:** when the prompt tells the model to repeat a word shown earlier (for example a made-up word), does
Mistral-7B use the same block-18 induction heads as in AGL/SRTT, or a different route?

This is about a **base** language model (Mistral-7B-v0.3, 8-bit, no chat template). "Following the instruction" means
continuing the text as the instruction implies.

## Stimuli
- **Words:**
  - pronounceable made-up words of 2–4 tokens, built from consonant–vowel syllables with a fixed seed and checked against
    the tokenizer;
  - a control set of real words of 2–4 tokens from the grammar streams' word list.
  - The notebook prints every word's tokenization and the token counts.
- **Prompts:** 200 per condition for made-up words and 100 for real words, each with a different target word, over 2–3
  templates per condition.

| Condition | Example |
|---|---|
| C1 instructed copy, 0-shot | `The new word is: <w>` / `Please write the new word again:` (3 templates) |
| C1 instructed copy, 1-shot | the same, after one worked example with a different word |
| C2 look-up among distractors | `A: <w1>` / `B: <w2>` / `C: <w3>` / `Write word B:` (3–4 words, 3 templates) |
| C3 plain repetition (no instruction) | a word list containing `<w>`, then the start of the same list again (pure induction) |
| C4 control: word not shown | `Invent a new made-up word:` → the baseline probability of `<w>` |

**First vs. later tokens:**
- the **first** answer token must be retrieved through the instruction or the label;
- the **later** tokens can be continued by induction from the earlier copy, since the current token was followed by
  the next one there.

## Measures (teacher-forced, per answer token)
1. **Behaviour:** the probability and rank of each correct token (first vs. later), and greedy whole-word accuracy
   (every answer token is the top choice, which is exactly what greedy decoding would produce).
2. **Logit lens:** the full-vocabulary probability and rank per layer. Emergence layer = the first layer at which the
   token is top-1 for most prompts, or reaches half its final probability. This is compared with AGL/SRTT: renormalized
   jump at layer 19, full-vocabulary rise from about layer 24.
3. **Attention:** for all 1,024 heads, the attention from the answer position to the earlier copy of the token being
   predicted:
   - for the first token, the source copy;
   - for later tokens, the token after the earlier copy of the current token (prefix matching).

   Reported: the top heads, the overlap of the top 16 by attention with our top 16, and the ranks of the block-18 heads.
4. **Causal:** mean ablation of four head sets:
   - the top 16;
   - 16 random layer-matched heads;
   - the `08` threshold set (prefix ≥ 0.3, OV copying > 0);
   - the 4 block-18 heads.

   Reported: the change in first-token and later-token probability, per condition, paired over prompts, with 95%
   bootstrap intervals, plus the change in accuracy.

   **Added after run 1 (Part 4b):** the first-token readers found in run 1 (28.0, 12.4, 20.28, 19.8) together, 28.0
   alone, 12.4 alone, and a **random-4** control (one random non-induction head from each of layers 28, 12, 20 and 19;
   fixed seed). These passes run 16 prompts at a time. In 8-bit, batching changes the rounding slightly, so these sets
   are compared with a baseline run the same batched way; the difference between the two baselines is printed.

   **Part 4c, direct-path copying:** for 28.0 (and 12.4, 20.28, 19.8, 18.0 and 18.3 for comparison), the head's own
   output at each answer position is passed through the final norm and the unembedding. This shows whether the head
   raises or lowers the source token's logit (and the token's rank). Checks: the per-head outputs reproduce the layer's
   output, and our norm scaling reproduces the model's final norm.
5. **Summary table** per condition and word type: baseline probability, the change under each switch-off (first /
   later), the emergence layer, and the attention-head overlap.

## Code
- [`code/instructed_copying.ipynb`](code/instructed_copying.ipynb), with plain-language explanations before every part.
  [Open in Colab](https://colab.research.google.com/github/DorRegev/Plasticity-vs-Learning/blob/main/12_instructed_copying/code/instructed_copying.ipynb)
- **Reused:**
  - the model setup, induction scores, head sets, mean-ablation tool and attention capture of `03`/`05`/`06`;
  - the logit lens of `01`/`02`;
  - the OV copying scores of `08`, loaded from its cache.
- **Saving:** each pass is saved under `MyDrive/plasticity_lens_cache/instructed_copying/`, and **Run all** resumes after
  a disconnect.
- **Time on a Colab T4:**

  | Step | Time |
  |---|---|
  | Setup | ~10 min |
  | Main pass (lens + attention of all heads, ~1,500 prompts) | ~15 min |
  | 4 switch-off passes | ~15 min |
  | First-token readers: batched baseline + direct path, 4 batched switch-off passes | ~10 min |
  | **Rerun after run 1** (everything above loads from Drive) | ~10 min setup + ~10 min (150 corrected C3 prompts) + ~10 min (new sets) |

  The notebook measures the time per prompt and prints its own estimate.

## Run on Kaggle
The notebook uses the shared setup cells that also run `13` on Kaggle. On Kaggle (`/kaggle` exists) they:
- read saved results from a Kaggle dataset under `/kaggle/input/`;
- write new results to `/kaggle/working/plasticity_lens_cache/` (no `drive.mount`);
- take `HF_TOKEN` from Kaggle Secrets (Colab's secrets are never touched on Kaggle; if the secret is missing, the
  notebook says so and falls back);
- stop on a P100.

Right after setup starts, the notebook checks the files below and prints **the expected total time**.

**1. Files you can upload** from `MyDrive/plasticity_lens_cache/` to skip recomputation (keep the folders):

| File | Needed for | If missing |
|---|---|---|
| `induction_heads/repeat_scores_scores_mistral_trained_8bit_c8d03a42.npy` | setup | recomputed (~4 min) |
| `induction_heads/prev_token_scores_scores_mistral_trained_8bit_c8d03a42.npy` | setup | recomputed (~3 min; downloads Wikipedia text) |
| `induction_heads/srtt_prefix_scores_scores_mistral_trained_8bit_c8d03a42.npy` | setup | recomputed (~3 min) |
| `induction_heads/head_means_scores_mistral_trained_8bit_c8d03a42.npy` | setup; every switch-off (mean ablation) | recomputed (~3 min; downloads Wikipedia text) |
| `metric_validation/olsson_ov_ov_mistral_trained_8bit.npz` | the `08` threshold set | recomputed (~5 min) |
| `instructed_copying/copy_mistral_trained_8bit_baseline_70bcbb23_capture.pkl` | run 1 main pass (lens + attention) | recomputed (~28 min) |
| `instructed_copying/copy_mistral_trained_8bit_top-16_70bcbb23.pkl` | run 1 switch-off | recomputed (~16 min) |
| `instructed_copying/copy_mistral_trained_8bit_random-16_70bcbb23.pkl` | run 1 switch-off | recomputed (~16 min) |
| `instructed_copying/copy_mistral_trained_8bit_threshold_set_08_70bcbb23.pkl` | run 1 switch-off | recomputed (~16 min) |
| `instructed_copying/copy_mistral_trained_8bit_block-18_4_heads_70bcbb23.pkl` | run 1 switch-off | recomputed (~16 min) |

The first four are the same files as for `13`, so the same dataset can serve both. The five run-1 files are reused for
every prompt that did not change since run 1, so only the 150 corrected C3 prompts are recomputed in them. If a later
Colab run already wrote per-group files (`instructed_copying/copy_*_C1…_pseudo_*.pkl`) or the batched reader passes
(`…batched16…`), upload the whole `instructed_copying/` folder; everything then loads.

**Expected time on a Kaggle T4** (based on run 1's measured speeds on a Colab T4):

| What you upload | Total |
|---|---|
| nothing | about 2 h (setup ~10 min, OV scores ~5, main pass ~28, 4 switch-offs ~64, batched reader passes ~10) |
| the 10 files above | about 30 min (setup ~10, the 150 corrected C3 prompts in the 5 run-1 passes ~11, batched reader passes ~10) |

**2. Create the Kaggle notebook:**
1. In a new Kaggle notebook, choose File → Import Notebook and give it `12_instructed_copying/code/instructed_copying.ipynb`:
   download it from GitHub and upload it, or paste its GitHub URL if the dialog offers that.
2. Set **Settings → Accelerator → GPU T4 x2** (not P100) and **Settings → Internet → on**.
3. **Add Input →** your dataset.
4. **Add-ons → Secrets →** `HF_TOKEN`, attached to the notebook.
5. Choose **Run all**.

**3. Keep the new results:** download `/kaggle/working/plasticity_lens_cache/instructed_copying/` from the Output tab,
or save it as a new dataset version, so a rerun loads everything.

## Testing before the GPU run
- **Kaggle version:** rebuilt with the shared Kaggle setup. It was tested on CPU on the normal path and on a simulated
  Kaggle machine (a read-only `/kaggle/input/<dataset>/plasticity_lens_cache/`; the results were written to
  `/kaggle/working/`). The file check and the time estimate ran on both.
- The whole notebook ran on CPU with a tiny random Mistral (4 layers × 4 heads), including every plot and table, and a
  second time loading every pass from the cache.
- **Built-in sanity checks:**
  - the tokenization of every target word is printed;
  - the answer tokens are found at the end of every prompt;
  - the earlier copy is found exactly once (none in C4), and its tokens equal the answer's tokens. Prompts where a word
    is tokenized differently in context are dropped and counted.
  - the C4 first-token probability for made-up words is near zero;
  - the `08` checks on the OV scores run if those scores must be recomputed.

## Results (runs 1 and 2)
- **Files:**
  - **run 2** (Kaggle T4; C3 fixed, first-token reader switch-offs, direct-path copying):
    [`code/instructed_copying_run2_kaggle_executed.ipynb`](code/instructed_copying_run2_kaggle_executed.ipynb), HTML
    [`code/instructed_copying_run2_kaggle_executed.html`](code/instructed_copying_run2_kaggle_executed.html);
  - **run 1** (Colab T4):
    [`code/instructed_copying_run1_executed.ipynb`](code/instructed_copying_run1_executed.ipynb), HTML
    [`code/instructed_copying_run1_executed.html`](code/instructed_copying_run1_executed.html).
- **Prompts:** 1,500 (200 made-up and 100 real words per condition); no prompt was dropped by the tokenization checks.
- **What run 2 computed:**
  - it reused run 1's results for the 1,350 unchanged prompts in every pass, and recomputed only the 150 corrected C3
    prompts;
  - it ran the four first-token reader sets and their batched baseline (the two baselines differ by a median of 0.005
    in first-token probability, from 8-bit batching);
  - its checks of the direct-path computation passed.
- **C3 fix:** in run 1, the C3 template with the " | " separator ended the prompt without the separator, so induction
  predicted " |" instead of the word. It is fixed, and **all C3 numbers below are from run 2.** C1, C2 and C4 are
  identical in both runs.

### 1. Behaviour (made-up / real words)
| Condition | P(first token) | first token top-1 | P(later tokens) | whole word correct (greedy) |
|---|---|---|---|---|
| C1 instructed copy, 0-shot | 0.72 / 0.75 | 100% / 100% | 0.97 / 0.98 | 99.5% / 100% |
| C1 instructed copy, 1-shot | 0.96 / 0.96 | 100% / 100% | 0.99 / 1.00 | 99.5% / 100% |
| C2 look-up among distractors | 0.15 / 0.13 | 10% / 14% | 0.95 / 0.98 | 10% / 14% |
| C3 plain repetition | 0.60 / 0.63 | 99% / 98% | 0.97 / 0.99 | 98.5% / 98% |
| C4 word not shown | 0.0001 / 0.00003 | 0% | 0.003 / 0.26 | 0% |

- **Instructed copying works almost perfectly**, even 0-shot. Plain repetition (C3) works too: the two C3 templates
  give 0.56 and 0.64 (made-up words).
- **The look-up (C2) mostly fails on the first token:** the median rank is 1, so another word is usually preferred.
  Once the first token is given, the rest of the word follows (0.95).
- **C4 confirms the floor** for made-up words. Real words have a higher later-token baseline (0.26), because a word's
  ending can be completed from lexical knowledge.

### 2. Where the answer appears (logit lens, full vocabulary)
- **First token:** top-1 for most prompts from layer 22–25 in C1 (C2: 24–29; C3: 29 for made-up words, 24 for real).
- **Later tokens:** top-1 from layer 27–28.
- **Half of the final probability:** reached at layer 22–29 for the first token and 28–30 for later tokens.
- **Comparison with AGL/SRTT:** there the renormalized reading jumped at layer 19, and the full-vocabulary probability
  rose from about layer 24. **Instructed copying looks similar to that full-vocabulary picture,** not earlier.

### 3. Attention to the earlier copy (made-up words)
- **Later tokens (prefix matching):** **18.0 is the top head in every condition** (attention 0.93–0.96), followed by
  12.6, 12.7, 18.2 and 20.6. Our top 16 have a median rank of 15–19 in this ranking.
- **First token, instructed (C1, C2):**
  - in C1 1-shot and C2 the ranking is led by **28.0** (0.46–0.65), a head with high prefix matching but *negative*
    copying (`08`: OV −0.60), which is not in our top 16;
  - in C1 0-shot it is led by 12.4 (0.56) and 20.28 (0.49), with 28.0 third (0.48);
  - 19.8, 18.3 and 18.2 follow;
  - **18.0 ranks 368–461** in C1 and 44 in C2, so it does not read the source copy here.
- **First token, plain repetition (C3):** an induction case, so the classic heads lead: 18.2 (0.87), 18.0 (0.77), then
  28.0 (0.63).
- **Overlap with our top 16:** only 5–9 of the top 16 heads by attention are in our top 16.

### 4. Switching heads off (change in probability, 95% CI over prompts; made-up words)
| Condition | top-16, first | top-16, later | random-16, first / later | threshold set (08), first / later | block-18 only, first / later |
|---|---|---|---|---|---|
| C1 0-shot | −0.15 [−0.16, −0.13] | −0.15 [−0.17, −0.13] | +0.01 / +0.00 | −0.17 / −0.22 | −0.04 / −0.02 |
| C1 1-shot | −0.09 [−0.11, −0.08] | −0.11 [−0.13, −0.09] | −0.00 / −0.00 | −0.08 / −0.17 | −0.01 / −0.00 |
| C2 look-up | −0.09 [−0.10, −0.08] | −0.35 [−0.39, −0.32] | −0.00 / +0.01 | −0.07 / −0.40 | −0.03 / −0.04 |
| C3 repetition | **−0.27 [−0.30, −0.25]** | −0.33 [−0.37, −0.30] | +0.01 / −0.00 | −0.29 / −0.37 | −0.06 / −0.03 |
| C4 not shown | −0.00 | −0.00 | −0.00 / +0.00 | −0.00 / −0.00 | +0.00 / +0.00 |

- **Random heads do nothing** (|change| ≤ 0.008 everywhere).
- **The induction sets hurt both tokens.**
  - With the top 16 off, the first token drops by 0.09–0.15 in the instructed conditions, and **by 0.27 (made-up)
    / 0.40 (real) in plain repetition**, the expected induction positive control.
  - Later tokens of made-up words drop by 0.11–0.35.
  - Whole-word accuracy with the top 16 off: −17 points in C1 0-shot, −54 points in C3. With the threshold set off:
    −28.5 and −56.5 points.
- **Real words lose much less on the later tokens** (−0.01 to −0.03), consistent with completing a known word from
  lexical knowledge rather than copying.
- **The 4 block-18 heads alone change little** (at most −0.11, in C3 real). The effect needs the larger sets:
  redundancy among the heads.

### 4b. Switching off the first-token readers (run 2; compared with the batched baseline)
Change in **first-token** probability, 95% CI, made-up / real words:

| Condition | 4 readers (28.0, 12.4, 20.28, 19.8) | 28.0 alone | 12.4 alone | random-4 (same layers) |
|---|---|---|---|---|
| C1 0-shot | −0.041 [−0.049, −0.033] / −0.033 | **+0.015 [+0.010, +0.021]** / +0.023 | **−0.053 [−0.058, −0.049]** / −0.052 | −0.004 / −0.002 |
| C1 1-shot | −0.012 [−0.016, −0.008] / −0.008 | +0.001 / +0.001 | −0.002 / −0.001 | +0.001 / −0.001 |
| C2 look-up | −0.012 [−0.018, −0.006] / −0.008 | +0.010 [+0.004, +0.015] / +0.010 | −0.001 / −0.001 | −0.008 / −0.004 |
| C3 repetition | +0.014 [+0.008, +0.020] / +0.028 | +0.018 [+0.012, +0.024] / +0.034 | +0.003 / +0.002 | −0.002 / −0.001 |
| C4 not shown | −0.000 | −0.000 | −0.000 | −0.000 |

- **Later tokens:** no reader set changes them (|change| ≤ 0.004).
- **Whole-word accuracy:** changes by at most 4 points.
- **The four readers together matter only modestly:** −0.04 in C1 0-shot, against −0.15 for the top 16, and −0.01 in
  C1 1-shot and C2. Random-4 stays within ±0.008.
- **12.4 accounts for all of it:** alone it lowers the C1 0-shot first token by 0.053, more than the four together.
  It matters only in 0-shot (1-shot: −0.002).
- **Switching off 28.0 helps:** the first token *rises* (+0.015 C1 0-shot, +0.010 C2, +0.018 / +0.034 C3).

### 4c. Direct-path copying of the readers (run 2; first token, made-up words)
Each head's own output at the answer position was passed through the final norm and the unembedding. The table shows
the change in the source token's logit relative to the mean change, the share of prompts where the head raises the
token, and the token's median rank among 32,768 tokens (0 = raised most):

| Head | C1 0-shot | C1 1-shot | C2 look-up | C3 repetition |
|---|---|---|---|---|
| **28.0** | **−0.09 [−0.10, −0.08]**; raised 14%; rank 32,159 | −0.11; 16%; 32,026 | −0.08; 16%; 31,261 | −0.10; 20%; 30,452 |
| 12.4 | +0.01; 70%; 9,131 | +0.00; 61%; 10,014 | −0.00; 52%; 14,762 | +0.00; 57%; 14,240 |
| 20.28 | +0.18; 100%; **24** | +0.14; 100%; **24** | +0.02; 88%; 1,151 | +0.02; 91%; 773 |
| 19.8 | +0.07; 99%; 201 | +0.11; 98%; 277 | +0.06; 98%; 399 | +0.06; 97%; 568 |
| 18.3 | +0.06; 100%; **24** | +0.09; 100%; **28** | +0.08; 97%; **57** | +0.08; 100%; **47** |
| 18.0 | +0.00; 88%; 3,797 | +0.01; 83%; 4,608 | +0.01; 93%; 106 | +0.17; 100%; **10** |

For the later tokens, 18.0 raises the token in 99–100% of positions with a median rank of 6–8. **28.0 lowers it**
(raised in 20–22%, median rank about 28,000).

- **28.0 is a copy-suppression head:**
  - it attends to the source copy and its direct output pushes that token's logit *down*: among the lowest of all
    tokens, in 80–86% of prompts;
  - this fits its high prefix matching with negative copying (`08`), and the rise in first-token probability when it is
    switched off.
- **The first token is written directly by 18.3, 20.28 and 19.8:** the source token is raised in 97–100% of prompts,
  with a median rank of 24–570.
  - 18.3 does it in every condition.
  - 20.28 does it mainly when instructed (rank 24 in C1, about 1,000 otherwise).
- **12.4 matters causally (0-shot) without copying directly** (median rank about 10,000). Its effect must go through
  later layers, for example by moving the source position's information to where 18.3, 20.28 or 19.8 read it.
- **18.0 is the later-token copier** (and the first-token copier only in plain repetition).

### What it shows
- **The later tokens of a copied word go through the same induction machinery as AGL/SRTT:**
  - 18.0 is the strongest prefix-matching reader and direct copier;
  - block-12 heads take part;
  - switching the sets off removes much of the probability.
- **The first token uses a partly different, partly shared route:**
  - **writers:** heads that copy it directly when the instruction or label points to the source. 18.3 and 19.8 are in
    our top 16; 20.28 copies mostly under instruction.
  - **an upstream helper:** 12.4 (needed in 0-shot only).
  - **a suppressor:** 28.0, which reads the same source but pushes the token down.
  - **18.0** does not take part in instructed first-token retrieval, only in induction (C3).
- **Switching off the top 16 lowers the first token by 0.09–0.15 under instruction but by 0.27–0.40 in plain
  repetition:** induction is the main route only when there is a prefix to match.
- This is a base model; a chat model could route instructions differently.
