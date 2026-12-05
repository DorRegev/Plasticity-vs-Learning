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
