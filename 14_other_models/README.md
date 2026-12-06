# 14 · Other models: are the findings specific to Mistral-7B?

**Question:** do our main findings on Mistral-7B-v0.3 also hold in other open base models?

**Models** (base, not instruct), loaded in 8-bit on Kaggle T4 x2 and split over both GPUs (`device_map="auto"`):

| Key | Model | Layers | Heads per layer (all) | KV groups | head_dim |
|---|---|---|---|---|---|
| `llama` | meta-llama/Llama-3.1-8B | 32 | 32 (1,024) | 8 (4 query heads each) | 128 |
| `qwen` | Qwen/Qwen2.5-7B | 28 | 28 (784) | 4 (7 query heads each) | 128 |
| `gemma` | google/gemma-2-9b | 42 | 16 (672) | 8 (2 query heads each) | 256 |
| (reference) | Mistral-7B-v0.3 | 32 | 32 (1,024) | 8 (4 query heads each) | 128 |

The notebook reads these numbers from each model's config. It does not rerun Mistral; Mistral's results are loaded from
earlier runs (see [Mistral files](#mistral-files-to-upload)).

**Notebook:** `code/other_models.ipynb`. It reuses `13_automata/code/automata_lib.py` (unchanged) and Phase 3's Kaggle
setup. Code specific to this folder is in `code/models_lib.py`. Both libraries are embedded in the notebook, so the
notebook does not need the repository.

## Parts
1. **Induction-head search (as in 03):**
   - Two scores: prefix matching on repeated random tokens, and our copying score.
   - Olsson et al.'s direct-path (OV) copying score is computed as well.
   - Ranking: prefix × copying, as in 03.
   - Top heads: the same share of all heads as Mistral's 16/1024 (1.6%, rounded half up).
   - Random heads: matched by layer, as in Crosbie & Shutova. They are never top heads, and never heads that pass 03's
     thresholds (prefix ≥ 0.3 and copying ≥ 0.7).
   - Depth is reported as relative depth = (layer + 1) / number of layers.
   - A table compares each model with Mistral: the number of heads passing both thresholds, the median relative depth of
     the top heads, and their median OV score.
2. **Behaviour on six grammars:** agl, srtt, agl_swap, reber, nissen_bullemer and regbench_2, with 12 runs each and the
   same automaton streams as Phase 3 (seed 2026). Reported: P(correct) curves and the learning score.
3. **Renormalized logit lens:** the jump layer, also as relative depth, to compare with Mistral's 19/32 = 0.59.
4. **Ablation:**
   - Top vs random heads, mean ablation, as a paired difference with a 95% CI.
   - Dose-response on agl and srtt: 0.4%, 0.8%, 1.6% and 3.2% of the heads, top vs random at each dose.
5. **Per-state reading (as in 11/13):** selectivity and diagonal advantage. Does "SRTT reads the exact word, AGL reads
   the state's options" hold?
6. **Swap test:** the number of visits until the output and the attention shift halfway, compared with the ideal and
   recency counters.
7. **Optional: instructed copying (as in 12).** C1 (0-shot) and C3, with the top heads on vs off, first vs later tokens,
   and made-up vs real words.

**Summary:** one table with a row per model. Mistral's row comes from its saved results. Columns:
- learning scores;
- jump layer (absolute and relative depth);
- where the top heads sit;
- ablation effect vs random;
- selectivity;
- diagonal advantage;
- adaptation after the swap.

The table is saved as `other_models/summary_table.csv` in the cache. It includes every model whose results are in the
cache (or attached), so the last session shows all four rows.

### Head shares
The counts are rounded half up.

| Share | Mistral / Llama (1,024 heads) | Qwen (784 heads) | Gemma (672 heads) |
|---|---|---|---|
| 0.4% (4/1024) | 4 | 3 | 3 |
| 0.8% (8/1024) | 8 | 6 | 5 |
| **1.6% (16/1024), main set** | **16** | **12** | **11** |
| 3.2% (32/1024) | 32 | 25 | 21 |

## Word streams
The word-selection rule is applied to each tokenizer:
- a word is used only if it is a single token after a space, taken in context (": word");
- the token ids must be distinct;
- no word may share END's token.

We also checked that encoding the stream word by word gives the same tokens as the tokenizer's own encoding of the
whole text, for all four tokenizers.

| Tokenizer | Single-token words (of 2,998) | Excluded |
|---|---|---|
| Mistral-7B-v0.3 | 2,876 | 122 |
| Llama-3.1-8B | 2,991 | African-American, e-mail, long-term, mm-hmm, n't, shrug, so-called |
| Qwen2.5-7B | 2,991 | the same 7 words |
| gemma-2-9b | 2,992 | the same minus "shrug" |

Mistral's earlier runs used the first piece of each multi-token word (122 words; for example "▁acc" for "accuse").
The new models need no such fallback: each stream draws its words only from that model's single-token list. Each
model's list is saved as `other_models/<model>/word_pool_<tag>.json`.

## Model specifics handled
- **Hooks.** Attention patterns are captured by a registered attention function that wraps the model's own attention
  and recomputes the watched heads. It uses the model's own scaling, soft-capping and sliding window. Ablation acts on
  the input of `o_proj`.
- **Hook sanity checks** (as in 13), run after loading:
  - the model's output is unchanged with the hooks on;
  - each watched head's recomputed output (attention × V) matches the model's own output of that head in the same
    forward pass (relative error below 0.05; this is the check that stops the run);
  - the captured patterns are compared with the model's own eager attention weights and printed. In float16 / 8-bit the
    model's own softmax input is rounded, so single entries of a sharply peaked head can differ by much more than the
    mean; this comparison is for information only;
  - the logit lens at the last layer matches the model's own output.
- **Gemma-2:**
  - final-logit soft-capping (tanh(x/30)·30) is applied in the logit lens as well;
  - attention-logit soft-capping and `query_pre_attn_scalar` are handled by the capture;
  - RMSNorm uses (1 + w);
  - the extra norm after attention (`post_attention_layernorm`) is included in the direct-path and OV scores;
  - eager attention is required, as Gemma-2 needs for soft-capping.
- **Gemma-2's sliding window:** layers alternate between a 4,096-token sliding window and global attention. Our streams
  are about 3,250 tokens, which is under the window, so the window never cuts them. The notebook asserts this, so a
  longer stream would stop with an error rather than mix the two kinds of layer.
- **Qwen2.5:**
  - it has no BOS token, so `<|endoftext|>` (id 151643) starts every sequence;
  - the q/k/v biases are removed where only the weight matrix is wanted (OV score).
- **Llama 3.1:** BOS is `<|begin_of_text|>` (id 128000).
- **Vocabularies of 128k–256k tokens:** the logit lens is computed in chunks over positions to save GPU memory.

## Mistral files to upload
Attach these from the cache of earlier runs (as a Kaggle dataset; the notebook mirrors every attached dataset). The path
is relative to `plasticity_lens_cache/`.

| File | Used for | Needed |
|---|---|---|
| `automata_phase3/<g>/summary_<g>_mistral_trained_8bit.pkl` for g = agl, srtt, agl_swap, reber, nissen_bullemer, regbench_2 | Mistral's row in parts 2–6 and the summary | yes |
| `induction_heads/repeat_scores_scores_mistral_trained_8bit_*.npy` | Part 1 comparison; the notebook checks it gives the same top 16 | optional |
| `metric_validation/olsson_ov_ov_mistral_trained_8bit.npz` | Mistral's OV score in the Part 1 comparison | optional |

- The agl_swap summary must come from the Phase 3 re-analysis (`ANALYSIS_VERSION = 2`); the notebook warns if it is
  older.
- Without these files, Mistral's columns show n/a. The new model's results are not affected.

Mistral's dose-response (from 03) and Part 7 numbers (from 12) are written in the notebook from those READMEs. 03's
dose-response used its own streams and learning measure, so compare only the shape of the curve.

## How to run on Kaggle
Run one model per session.

1. **Once, on Hugging Face:** accept the licences of meta-llama/Llama-3.1-8B and google/gemma-2-9b (Qwen has none).
   Create a read token.
2. **Once, on Kaggle:**
   - Add-ons → Secrets → add `HF_TOKEN`.
   - Create a dataset with the Mistral files above, keeping their folders.
3. **New notebook:** File → Import notebook → `14_other_models/code/other_models.ipynb`. Then:
   - Accelerator: **GPU T4 x2**.
   - Internet: **on**.
   - Tick `HF_TOKEN` under Secrets.
   - Add the Mistral dataset. From the second model on, also add the dataset with the earlier models' outputs (step 6).
4. **Smoke test first.** The settings cell starts with `SMOKE_TEST = True` (the default). Set `MODEL`, then run all:
   - It loads the model (about 3 minutes), runs every sanity check and one short pass of every part: one grammar
     (`agl_swap`), one run of 300 words, the lens, the attention reader, the head switch-offs with all four doses,
     the swap measure and instructed copying. Expect about 5–10 more minutes.
   - It writes only to `other_models_smoke/`; its numbers mean nothing.
   - It ends with "SMOKE TEST PASSED". Any error that only appears on the real machine (for example with the model
     split over two GPUs) shows up here, early.
5. **The real run:** set `SMOKE_TEST = False`, `MODEL = "llama"` (then `"qwen"`, then `"gemma"`), leave
   `PARTS = [1, 2, 3, 4, 5, 6]` (add `7` if there is time) and run all. The notebook does the following:
   - prints the hook sanity checks;
   - prints the expected time of each part before anything slow;
   - saves results per model, part and run under `/kaggle/working/plasticity_lens_cache/other_models/<model>/`.

   If the session stops, attach that output as a dataset and run again. Saved passes are skipped (the notebook prints
   "nothing to compute" when all are saved).
6. **Save the output:** Save Version → Quick save, or download the `other_models` folder. Make it (or add it to) a
   dataset, so the next model's session can show all rows in the summary.
7. **Analysis only:** with `RUN_MODEL = False`, the notebook reads only the cache. The model is still loaded for the
   word pool and Part 1 settings. To recompute the summaries from the run files, set `RECOMPUTE_SUMMARIES = True`.

**Expected time** (rough; the notebook prints its own estimate from the first measured passes):
- Each run has 3 passes on the four grammars without dose-response: base, top heads off, random heads off.
- agl and srtt have 9 passes: base, plus top and random at 4 doses.
- That is 360 passes per model.
- Mistral took about 14 s per pass. That suggests about 1.5–2 hours for Llama and Qwen, more for Gemma (42 layers,
  eager attention), plus about 10–20 minutes for Part 1.

If a session runs out of time, the run resumes from the saved passes.

## Results

### Llama-3.1-8B (Kaggle, T4 x2, 8-bit; `code/other_models_llama_kaggle_executed.ipynb` / `.html`)
Parts 1–6, 12 runs per grammar, the same streams as Phase 3 (longest stream 3,286 tokens). Model loading took 143 s,
Part 1 about 1 min, and the grammar passes about 46 min (the notebook had estimated 41). Part 7 was not run. Mistral
numbers are from the saved earlier runs. Intervals are 95% CIs over the 12 runs.

| | Mistral-7B-v0.3 | Llama-3.1-8B |
|---|---|---|
| Learning score (renormalized), agl / srtt / agl_swap / reber / N&B / regbench_2 | 0.77 / 1.00 / 0.88 / 0.96 / 1.00 / 0.82 | 0.82 / 1.00 / 0.87 / 0.98 / 1.00 / 0.83 |
| Renormalized lens, jump layer (relative depth) | 19 (0.59) in every grammar | 16, 25, 32, 25, 23, 32 over the six grammars (relative depth 0.50–1.00) |
| Heads passing both of 03's thresholds | 8 | 2 |
| Top-16 heads: median relative depth (range) | 0.69 (0.41–1.00) | 0.75 (0.19–0.97) |
| Top-16 heads: median OV (Olsson) score | 0.90 | 0.56 (all heads: 0.05) |
| Share of learning lost, top-16 (random-16), mean over grammars | 0.44 (0.00) | 0.39 (0.03) |
| Selectivity, top (random) | 2.59 (0.54) | 2.36 (0.54) |
| Diagonal advantage, deterministic: top (random) | 0.90 (0.22) | 0.93 (0.30) |
| Diagonal advantage, branching: top (random) | -0.006 (-0.004) | -0.004 (-0.004) |
| Swap: visits until the output is halfway (attention, top) | 12 (18) | 9 (13) |

What holds:
- **Learning:** the scores are within about 0.05 of Mistral's in all six grammars, and the same two grammars (srtt,
  nissen_bullemer) are learned perfectly.
- **The top heads matter:** switching off the top 16 lowers P(correct) in every grammar, by 0.10–0.22 (paired top − random
  −0.08 to −0.21, CIs exclude 0), and removes 22–53% of the learning; random layer-matched heads remove 0–10%.
- **Dose-response:** graded, as in Mistral. Learning score with the top heads off, from none to 0.4%, 0.8%, 1.6% and
  3.1% of heads: AGL 0.79, 0.67, 0.58, 0.43, 0.22; SRTT 1.00, 1.00, 0.98, 0.75, 0.17. Random heads: AGL 0.78, 0.76, 0.71,
  0.72; SRTT stays at 1.00. (Mistral from 03, other streams and measure: AGL 0.75, 0.59, 0.50, 0.37; SRTT 1.00, 0.99,
  0.95, 0.71.)
- **Per-state reading:** SRTT and Nissen–Bullemer read the exact word (diagonal advantage 0.93, random heads 0.27–0.33);
  AGL, agl_swap, Reber and regbench_2 read the state's options (diagonal advantage between -0.010 and -0.001, selectivity
  1.6–3.6 against 0.5–0.8 for random heads).
- **Swap:** the output reaches halfway after 9 visits [6, 11], like a recency counter over the last 5–10 visits (11 and
  12), not like the ideal counter, which does not get there. Mistral: 12 [11, 15].

What differs:
- **The lens jump does not replicate crisply.** Mistral jumps at layer 19 in every grammar; Llama's renormalized jump
  moves between layer 16 and 32 across grammars (32 of 32 for agl_swap and regbench_2 means no earlier jump), and the
  jump is smaller (0.13–0.31 against 0.27–0.47). With the full vocabulary the jump is late in both (Llama 25–32,
  Mistral 24–31). So "the jump sits near 0.59 of the depth" is Mistral-specific here.
- **The induction heads are weaker.** Only 2 heads pass both thresholds (Mistral 8), the top heads' OV scores are lower,
  and the top 16 are spread over mid layers (15–16, 20) and late layers (26–30) plus one in layer 5. The ablation effect
  is still as large as in Mistral, so the top-16 by our ranking are the heads that matter, but they are not clean
  induction heads by the old thresholds.
- Random heads are not exactly neutral in Llama: they remove 10% of AGL learning, 6% of agl_swap and 4% of Reber.

The 8-bit model's per-head o_proj sanity check gave a relative error of 3.3e-2 (the sum of separately quantized head
groups is only close to the full output); the limit for 8-bit models is now 0.15 instead of 0.05.

### Qwen2.5-7B (Kaggle, T4 x2, 8-bit; `code/other_models_qwen_kaggle_executed.ipynb` / `.html`)
Same settings as the Llama run (parts 1–6, 12 runs per grammar). Model loading took 149 s, Part 1 about 1 min, and the
grammar passes about 40 min (estimate 35). Top heads: 12 of 784 (1.5%); dose-response sets 3, 6, 12 and 25 heads.

| | Mistral-7B-v0.3 | Llama-3.1-8B | Qwen2.5-7B |
|---|---|---|---|
| Learning score (renorm.), agl / srtt / agl_swap / reber / N&B / regbench_2 | 0.77 / 1.00 / 0.88 / 0.96 / 1.00 / 0.82 | 0.82 / 1.00 / 0.87 / 0.98 / 1.00 / 0.83 | 0.83 / 1.00 / 0.87 / 0.95 / 0.99 / 0.88 |
| Jump layer (relative depth) | 19 (0.59), all grammars | 16–32, varies | 23 (0.82), all grammars |
| Heads passing both thresholds | 8 | 2 | 5 |
| Top heads: median relative depth (range) | 0.69 (0.41–1.00) | 0.75 (0.19–0.97) | 0.82 (0.79–0.96) |
| Top heads: median OV score | 0.90 | 0.56 | 0.76 |
| Share of learning lost, top (random) | 0.44 (0.00) | 0.39 (0.03) | 0.32 (0.02) |
| Selectivity, top (random) | 2.59 (0.54) | 2.36 (0.54) | 3.03 (0.90) |
| Diagonal advantage, deterministic: top (random) | 0.90 (0.22) | 0.93 (0.30) | 0.96 (0.72) |
| Diagonal advantage, branching: top (random) | -0.006 (-0.004) | -0.004 (-0.004) | -0.004 (-0.004) |
| Swap: visits until the output is halfway (attention) | 12 (18) | 9 (13) | 11 (15) |

What holds:
- **Learning:** within 0.06 of Mistral's in every grammar (srtt and nissen_bullemer are learned perfectly).
- **The top heads matter:** switching off the top 12 lowers P(correct) by 0.08–0.19 (paired top − random -0.08 to
  -0.19, all CIs exclude 0) and removes 22–43% of the learning; random layer-matched heads remove 0–5%.
- **Dose-response:** graded. Learning score with the top heads off, from none to 0.4%, 0.8%, 1.5% and 3.2% of heads:
  AGL 0.75, 0.67, 0.58, 0.46, 0.37; SRTT 1.00, 0.99, 0.94, 0.77, 0.43. Random heads: AGL 0.75, 0.75, 0.74, 0.69; SRTT stays
  at 1.00.
- **Per-state reading:** SRTT and Nissen–Bullemer read the exact word (diagonal advantage 0.96); AGL, agl_swap, Reber and
  regbench_2 read the state's options (diagonal advantage between -0.010 and -0.001; selectivity 2.2–4.0 against
  0.8–1.3 for random heads).
- **Swap:** the output reaches halfway after 11 visits [9, 12], like a recency counter over the last 5–10 visits; the
  ideal counter does not get there.
- **The lens jump is crisp**, as in Mistral: layer 23 of 28 in every grammar (CI [23, 23], except agl_swap [1, 28]).

What differs:
- **The jump is at another relative depth:** 0.82 against Mistral's 0.59. It sits right after the layer that holds the
  best heads (blocks 22–23 hold 8 of the top 12; in Mistral blocks 18–19 hold the best heads and the jump is at 19).
  So the jump follows the heads, not a fixed fraction of the depth. (In Llama the top heads are in blocks 15–16 and
  30, and its jump moves between 16 and 32.) In all three models most of the top heads lie in the second half of the network.
- **Random heads carry more of the exact word in Qwen:** the diagonal advantage of random heads in the deterministic
  grammars is 0.72 (Mistral 0.22–0.24, Llama 0.27–0.33), and random-head selectivity is higher too. The top heads are
  still better (0.96, selectivity 2.2–4.0), but "the top heads are the ones that read the word" is less specific
  in Qwen.
- The model's own float16 eager attention weights contain NaNs for some Qwen heads (the informational comparison in the
  sanity cell printed `mean nan`), so that comparison now ignores NaNs and reports their count. The check that stops
  the run (recomputed head output against the model's own, relative error 2.5e-4) is unaffected.

### Gemma-2-9B (Kaggle, T4 x2, 8-bit; `code/other_models_gemma_kaggle_executed.ipynb` / `.html`)
Same settings (parts 1–6, 12 runs per grammar). Model loading took 343 s, Part 1 about 1.5 min, and the grammar passes
about 66 min (estimate 59; a main pass takes 28 s here against 11–12 s in the 7–8B models). Top heads: 11 of 672 (1.6%);
dose-response sets 3, 5, 11 and 21 heads. Gemma-2 specifics, all checked: the final soft-cap is applied in the lens (the
lens on the last layer matches the model's output to 1.8e-2), the attention soft-cap is passed to the recomputation, and
the sliding window (4,096 tokens on 21 of 42 layers) never cut a stream (longest 3,286 tokens).

What holds:
- **The top heads matter in the branching grammars:** switching off the top 11 lowers P(correct) by 0.07–0.17 in agl,
  agl_swap, reber and regbench_2 (paired top − random -0.07 to -0.15, CIs exclude 0), removing 36–47% of the learning;
  random heads remove -3 to 5%.
- **Per-state reading:** SRTT and Nissen–Bullemer read the exact word (diagonal advantage 0.87 and 0.86, random heads
  0.30 and 0.37); AGL, agl_swap, Reber and regbench_2 read the state's options (diagonal advantage between -0.010 and
  -0.001; selectivity 2.0–4.3 against 0.5–0.8 for random heads).
- **Swap:** the output moves halfway after 15 visits [12, 19], within the range of a recency counter over the last 10–20
  visits (12 and 17), and the ideal counter does not get there.
- **The lens jump is at 29 of 42 (0.69)** in five of six grammars, right after block 28, which holds 3 of the 11 top heads
  including ranks 1 and 2 (the same "jump follows the best heads" pattern as in Mistral and Qwen). In agl_swap the point
  estimate is layer 1 (CI [1, 29]); the other CIs are wide on the upper side (29 [29, 33] to 29 [29, 41]).

What differs:
- **Weaker learning of the branching grammars:** renormalized learning scores 0.62 / 1.00 / 0.79 / 0.95 / 1.00 / 0.77
  (agl / srtt / agl_swap / reber / N&B / regbench_2), against Mistral 0.77 / 1.00 / 0.88 / 0.96 / 1.00 / 0.82.
- **The deterministic grammars barely depend on the top heads:** switching them off removes 5% of the SRTT and
  Nissen–Bullemer learning (Mistral 31% and 28%, Llama 26% and 22%, Qwen 23% and 22%). SRTT's dose-response is flat until
  the largest dose: 1.00, 0.99, 0.99, 0.94, 0.76 for none, 0.4%, 0.7%, 1.6% and 3.1%.
- **AGL's dose-response is not graded:** 0.61 with no heads off, 0.42 with the top 3 off (0.4%), then 0.44, 0.36 and
  0.44 with 5, 11 and 21 off. The first three heads (28.2, 28.6, 31.15) carry most of the effect; more heads do not
  remove more. Random heads leave AGL at 0.59–0.65.
- **Slower adaptation after the swap, and the attention is not later than the output:** the output reaches halfway after
  15 visits [12, 19] and is at 0.72 after 100 visits (Mistral 12 and 0.89); the top heads' attention reaches halfway after
  14 [13, 16] (in the other models the attention is later than the output).
- **The top heads' OV scores are low** (median 0.44, all heads 0.15; Mistral 0.90) and 4 heads pass 03's thresholds.

The Mistral columns of the Gemma notebook are partly stale: the notebook found Mistral's `agl_swap` summary from before
the Phase 3 re-analysis (diagonal advantage 0.158 instead of -0.005), so its branching diagonal advantage (0.035) and its
verdict "AGL → options: no" for Mistral are wrong there. The Gemma values and the Mistral values used in this README
(from the Llama and Qwen notebooks, which had the re-analysis attached) are not affected. Attach the Phase 3
re-analysis output *before* the older Phase 3 output when starting a session.

### Summary across the four models
| | Mistral-7B-v0.3 | Llama-3.1-8B | Qwen2.5-7B | Gemma-2-9B |
|---|---|---|---|---|
| Layers x heads; top heads | 32 x 32; 16 | 32 x 32; 16 | 28 x 28; 12 | 42 x 16; 11 |
| Learning score (renorm.), agl / srtt / agl_swap / reber / N&B / regbench_2 | 0.77 / 1.00 / 0.88 / 0.96 / 1.00 / 0.82 | 0.82 / 1.00 / 0.87 / 0.98 / 1.00 / 0.83 | 0.83 / 1.00 / 0.87 / 0.95 / 0.99 / 0.88 | 0.62 / 1.00 / 0.79 / 0.95 / 1.00 / 0.77 |
| Jump layer (relative depth) | 19 (0.59) | 16–32, varies | 23 (0.82) | 29 (0.69); agl_swap 1 |
| Heads passing both thresholds | 8 | 2 | 5 | 4 |
| Top heads: median relative depth (range) | 0.69 (0.41–1.00) | 0.75 (0.19–0.97) | 0.82 (0.79–0.96) | 0.69 (0.19–0.88) |
| Top heads: median OV score | 0.90 | 0.56 | 0.76 | 0.44 |
| Share of learning lost, top (random) | 0.44 (0.00) | 0.39 (0.03) | 0.32 (0.02) | 0.30 (0.01) |
| Selectivity, top (random) | 2.59 (0.54) | 2.36 (0.54) | 3.03 (0.90) | 3.31 (0.63) |
| Diagonal advantage, deterministic: top (random) | 0.90 (0.22) | 0.93 (0.30) | 0.96 (0.72) | 0.86 (0.34) |
| Diagonal advantage, branching: top (random) | -0.006 (-0.004) | -0.004 (-0.004) | -0.004 (-0.004) | -0.004 (-0.004) |
| Swap: visits until the output is halfway (attention) | 12 (18) | 9 (13) | 11 (15) | 15 (14) |

**Are the main findings specific to Mistral?** Mostly not:
- **Hold in all four models:** the grammars are learned in context (the deterministic ones perfectly, the branching ones
  62–98% of the way from the random-word baseline to the theoretical bound); a small set of heads (1.5% of all heads, found with the same rule) carries a large part of
  the learning in the branching grammars, while layer-matched random heads do not; the top heads read the exact next
  word in the deterministic grammars and the state's options in the branching ones (diagonal advantage about 0);
  after the swap the output follows the new probabilities like a recency counter over a few tens of visits, not like an
  ideal counter.
- **Do not transfer as stated:** a lens jump at 0.59 of the depth (it is at 0.69–0.82 in Qwen and Gemma, and unstable in
  Llama); it follows the layer of the best heads in Mistral, Qwen and Gemma. The heads are clean induction heads by 03's
  thresholds only in Mistral (8) and less so elsewhere (2–5), and their OV scores are lower. The effect of switching the
  top heads off on the deterministic grammars (30% of the learning in Mistral) is only 5% in Gemma. A graded
  dose-response holds in Mistral, Llama and Qwen but not for AGL in Gemma.

## Model split over two GPUs
With `device_map="auto"` the embedding, the layers, the final norm and `lm_head` can sit on different GPUs, and the
model's outputs are moved to the first GPU. Everything that meets weights from another device moves its tensors
explicitly: the lens (final norm and unembedding), the per-head outputs through `W_O`, the head means, the attention
capture and the reader. Results go to the CPU before they are collected.

Two GPUs cannot be tested on a CPU, so `code/virtual_devices.py` simulates them: every tensor carries a virtual device
("cuda:0" or "cuda:1"), the computation stays on the CPU, and any operation that mixes two devices (or `.numpy()` on a
tensor that is not on the CPU) raises the error a real machine would. It also places the model as accelerate does.
`code/test_multidevice.py` runs the library on tiny Mistral, Llama, Qwen and Gemma models under it, with `lm_head` on
either GPU and the hidden states left in place or moved. The whole notebook was also run under it, in smoke mode and
in full, for each family. This found the one real bug of the Llama run (the lens check compared logits from two
devices).

## Testing done (CPU)
- **Unit tests of `models_lib.py`** on tiny random Mistral, Llama, Qwen2 and Gemma-2 models, with and without a sliding
  window. Each result is the largest difference found:

  | Check | Largest difference |
  |---|---|
  | The capture changes the output | 0 |
  | Captured patterns vs the model's own eager weights | ≤ 6e-8 |
  | Logit lens at the last layer vs the output | 0 |
  | Per-head outputs summed vs the layer's output | ≤ 4e-7 |
  | OV score vs the full V×V circuit | ≤ 7e-7 |
  | Bias removal (Qwen) | 3e-8 |

- **The whole notebook** on tiny models of each family with the real tokenizers (Llama, Qwen, Gemma), all seven parts:
  - Resume: a rerun with everything saved computed nothing.
  - Analysis-only (`RUN_MODEL = False`): showed the four-row summary table.
  - Mistral's saved 03 scores: the check that they reproduce its top 16 was tested on synthetic scores.
  - The swap and diagonal values of the tiny model match Phase 3's CPU test, which confirms the same automaton streams.

## Caveats
- **Part 7, real words:** few real words are 2–4 tokens long in these tokenizers (none in Gemma's), so the real-word
  rows may be short or empty. They are skipped when empty, and made-up words are always used.
- **Mistral's dose-response** comes from 03, which used another stream and learning measure. The new models' doses are
  measured here on agl and srtt.
- **Mistral's words:** its streams used first pieces for 122 multi-token words, while the new models use whole
  single-token words.
