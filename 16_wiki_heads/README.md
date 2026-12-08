# 16 · Wiki heads (Phase 5): what do the induction heads do in ordinary text?

**Question:** the top-16 induction heads carry 28-69% of the in-context learning of our grammars (switching them off, mean
ablation, as in `13_automata` and `14_other_models`); 16 random layer-matched heads carry about 0%. An earlier side check
found that Wikipedia loss rises only 0.8% with the top 16 off, and the in-context-learning (ICL) score was too noisy to
read. What role do the same heads play in ordinary next-token prediction?

**Status:** the notebook is written and the analysis part was checked on CPU with synthetic data (torch stubbed). The parts
that need the model (model loading, data building from Hugging Face, the forward passes, LAMBADA decoding) have **not been
run**. No results yet; run `SMOKE_TEST = True` on Kaggle first.

**Notebook:** `code/wiki_heads.ipynb`. It embeds `13_automata/code/automata_lib.py` and `14_other_models/code/models_lib.py`
unchanged (head ablation, `Arch`, head ranking, layer-matched random sets, head means), so it does not need the repository.
The pre-registration is a markdown cell at the top of the notebook, written before any result; it is repeated below.

## Design
**Data** (each document is evaluated on its own, from BOS, no cross-document context; BOS + 1,024 text tokens, loss on the 1,024 text tokens):
| Dataset | Content | Bootstrap unit |
|---|---|---|
| Wikipedia | 500 articles streamed from the full English Wikipedia (`wikimedia/wikipedia`, `20231101.en`), first 1,024 tokens of each | the article |
| Code | ~300 Python files, `codeparrot/codeparrot-clean-valid`, first 1,024 tokens, permissive licences only (MIT, Apache-2.0, BSD-2/3, ISC, Unlicense, CC0), not auto-generated, no duplicates; evaluation only, not redistributed | the file |
| Positive control | 100 sequences of 200 random tokens (ids 1,000-20,000), each shown twice (BOS + 400 tokens) | the sequence |
| LAMBADA | `EleutherAI/lambada_openai` (en), whole last word greedy (all its tokens) and its log-probability | the passage |

- **Wikipedia source (changed from the first version):** the first version used the 60 test articles of WikiText-103 cut into windows, which gives the
  bootstrap only 60 independent units. Now: articles are streamed (`streaming=True`, shuffled with seed 0, buffer 10,000) from `wikimedia/wikipedia` `20231101.en`;
  every article whose title occurs in any WikiText-103 split (train, validation, test; titles read from the ` = Title = ` headings) is excluded; the first 500
  articles with >= 1,400 Mistral tokens (so that they also have >= 1,024 under the Llama, Qwen and Gemma tokenizers; the per-model assertion stays) are kept, one document each: its first 1,024 tokens, from BOS (no mid-article windows).
  An article that shares a 32-token window with the head-means text is **dropped and replaced from the stream**; the number dropped is printed and saved (`n_dropped_overlap` in `wiki_articles.json` and `data_info.json`). The selected texts (id, title, url, text) are saved in
  `plasticity_lens_cache/wiki_heads/wiki_articles.json`, above the model folders, so later sessions and other models read exactly the same articles
  (the smoke test has its own file under `wiki_heads_smoke/`). The change affects the data, not the hypotheses. Wikipedia text is CC BY-SA; the texts are used for evaluation only.
- **Overlap check:** the head means were computed on the first 32 x 512 tokens of the WikiText-103 *train* split (03/14). The
  notebook recomputes that text with the model's tokenizer and asserts that no evaluation document shares a 32-token window with it (selection already drops overlapping articles, so the final count must be zero; a model whose tokenizer finds an overlap in the cached texts fails the assertion).
- **The positive control** uses data similar to what the heads were selected on (03: repeated random tokens), so it checks the method, not the claim.

**Conditions:** none; top-16; 16 random layer-matched heads (5 draws, seeds 0-4); the heads passing 03's thresholds (14 in Mistral);
block 18 (the top-16 heads in block 18, 4); top-k for k = 3, 6, 12, 32 (same ranking). The head sets come from 03's saved scores
(the notebook checks that they reproduce the top-16 of every earlier notebook).

**Token groups** (model tokens; position p = 1..1,024):
- *copyable:* the previous token occurred earlier and was followed by this same token at least once; split into common / rare by unigram frequency
  in a separate sample (WikiText-103 *validation*; **rare = outside the 5,000 most frequent tokens**);
- *seen, other context:* the token occurred earlier but never after the current previous token;
- *new:* the token has not occurred earlier.

Every group is reported within position bins 1-50, 51-200, 201-500, 501-1,024 (and all).

**Summaries:** overall loss and its change per dataset and condition; change by group x position bin; ICL score (mean loss at positions 31-70
minus mean loss at positions 481-520; a 40-token window to reduce the noise) and the share of the in-context gain lost; the positive control's
second-copy loss; LAMBADA accuracy and log-probability; the 30 tokens hurt most by the top-16 off (with context); and one table comparing the share
of the in-context gain lost here with the 13 grammars' learning-score shares of phase 3.

**Statistics:** every CI is a bootstrap over clusters of documents (never tokens), 2,000 draws, on a ratio of sums over the resampled clusters (token-weighted).
Changes are paired by token (the same tokens in every condition). Random-16: the per-token mean over the 5 draws (= the mean of their changes) and the range of the draws' own changes.

## Pre-registered expectations (written before any result)
- The loss rise is concentrated on **copyable** tokens and grows with position; it is largest for **rare** copyable tokens. **New** and **seen, other context** tokens change little (about 0).
- Overall loss rises a little on Wikipedia (earlier check: +0.8%) and more on code. Random-16: about 0 everywhere.
- The share of the in-context gain lost on Wikipedia is **below** the grammar shares (28-69%); on code it is larger than on Wikipedia.
- Positive control: a large rise of the second-copy loss with the top-16 off; nothing with random-16.
- LAMBADA: accuracy falls modestly with the top-16 off; not with random-16.
- The effect grows monotonically with k; the 14 threshold heads are close to the top-16; block 18 alone carries a large part of it.
- **Against the expectation:** new tokens changing as much as copyable ones, or random-16 matching the top-16, would mean the heads are not copy-specific.

## How to run (Kaggle, T4 x2)
1. Add-ons -> Secrets -> `HF_TOKEN`; GPU T4 x2; Internet on. Attach the dataset with the earlier cache (`induction_heads/repeat_scores_*`,
   `induction_heads/head_means_*`); if they are missing the notebook computes them (a few minutes).
2. `SMOKE_TEST = True`: 5 documents per dataset, 20 LAMBADA passages, 2 conditions (none, top), small head means; writes only to `wiki_heads_smoke/`.
   It ends with "SMOKE TEST PASSED".
3. `SMOKE_TEST = False`: all conditions. The notebook prints the measured time of the first pass and the expected total. Results are saved per
   chunk (`loss_<dataset>__<condition>__cNNN.npy`) and per LAMBADA condition, so a stopped session resumes; `CONDITIONS = [...]` runs a subset (for example to split the run over two sessions).
4. `RUN_MODEL = False` re-does the whole analysis from the saved per-token results without loading the model.
5. `MODEL = "llama" / "qwen" / "gemma"` uses phase 4's head sets (`other_models/<model>/part1_heads_*.npz`, `head_means_*.npy`) with the top share
   16/1024 (k rounded half up); not tested yet (lower `BATCH_DOCS` for Gemma's large vocabulary).

## Files written (`plasticity_lens_cache/wiki_heads/<model>/`)
`../wiki_articles.json` (the fixed article texts), per-token losses and LAMBADA results, `conditions.json` (every head set), `data/` (token ids, article titles / file ids, licences, token strings, `data_info.json`), and
`overall_*.csv`, `group_by_position_*.csv` (also for all conditions), `positive_control.csv`, `lambada.csv`, `hurt_most.csv`, `comparison_with_phase3.csv`, `overview.png`.

## Caveats
- The ICL score is a difference of two noisy window means; the share lost is a ratio of two such numbers, so its CI can be wide when the ICL score itself is small (as in the earlier check).
- LAMBADA: a passage is skipped if the tokens of the context are not a prefix of the tokens of the whole text (count reported in `data_info.json`).
- The code dataset's files may overlap Mistral's pre-training data; we cannot check that.
- Mean ablation uses Wikipedia means (as everywhere in this repository); code and random tokens are therefore a slightly different distribution from the one the means come from.
- Title matching is by exact title after restoring WikiText's ` @-@ ` style tokens; an article renamed between the WikiText-103 dump (2016) and 2023 could pass the title filter. The 32-token overlap drop (and the final assertion) is what guards against shared text.
- The first run needs internet to stream Wikipedia (a few minutes); the cache makes it a one-off.
