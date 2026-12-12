# 16 · Wiki heads (Phase 5): what do the induction heads do in ordinary text?

**Question:** the top-16 induction heads carry 28-69% of the in-context learning of our grammars (switching them off, mean
ablation, as in `13_automata` and `14_other_models`); 16 random layer-matched heads carry about 0%. An earlier side check
found that Wikipedia loss rises only 0.8% with the top 16 off, and the in-context-learning (ICL) score was too noisy to
read. What role do the same heads play in ordinary next-token prediction?

**Status:** the notebook has been run in full on Kaggle (Mistral-7B-v0.3, 8-bit, T4 x2; all 13 conditions; about 34 min by the notebook's own timer; the "expected total ~402 min" printed after the first pass was ~10x too high).
The executed notebook is `code/wiki_heads_mistral_kaggle_executed.ipynb`. **One data problem is open:** the title exclusion of Wikipedia articles that are in WikiText-103 removed 0 of 7,975 streamed articles
(about 30 expected). The filter was rewritten afterwards (see "Title filter" below) and its effect on the evaluated articles has **not yet been measured**; the numbers below are for the 500 articles of the run. Llama, Qwen and Gemma are not run.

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

**Conditions:** none; top-16; 16 random layer-matched heads (5 draws, seeds 0-4); the heads passing 03's thresholds (8 in Mistral);
block 18 (the top-16 heads in block 18, 4); top-k for k = 3, 6, 12, 32 (same ranking). The head sets come from 03's saved scores
(the notebook checks that they reproduce the top-16 of every earlier notebook).

**Head sets.** *Top-k:* the ranking by prefix-matching score x max(copying score, 0) of 03 (rank-based copying score); top-16 = the main set. *Threshold set (this notebook, as in 03 and 14):* every head with
prefix score >= 0.3 **and** (rank-based) copying score >= 0.7 in 03's scores: **8 heads in Mistral** (03 README, 14 README). *Not the same as notebook 12's "threshold set (08)"*: that is Olsson's
definition from 08 (prefix >= 0.3 and OV copying > 0) with **14 heads** (08 README). The pre-registration cell wrongly says "14 in Mistral" for the threshold heads (it mixed up the two sets); it is left unchanged, and the executed run used the 8-head set
(the notebook prints `threshold heads: 8`). *Block 18:* the top-16 heads in block 18 (4). *Random:* 16 layer-matched heads, drawn from outside the top-32 and the threshold set.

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
4. `RUN_MODEL = False` re-does the whole analysis from the saved per-token results without loading the model. On a session **without a GPU** (Colab/Kaggle CPU) also set `ANALYSIS_ONLY = True` in the first cell, otherwise it stops with "No GPU"; the saved results must be in the cache (attached dataset or Drive).
5. `MODEL = "llama" / "qwen" / "gemma"` uses phase 4's head sets (`other_models/<model>/part1_heads_*.npz`, `head_means_*.npy`) with the top share
   16/1024 (k rounded half up); not tested yet (lower `BATCH_DOCS` for Gemma's large vocabulary).

## Files written (`plasticity_lens_cache/wiki_heads/<model>/`)
`../wiki_articles.json` (the fixed article texts), per-token losses and LAMBADA results, `conditions.json` (every head set), `data/` (token ids, article titles / file ids, licences, token strings, `data_info.json`), and
`overall_*.csv`, `group_by_position_*.csv` (also for all conditions), `positive_control.csv`, `lambada.csv`, `hurt_most.csv`, `comparison_with_phase3.csv`, `overview.png`, and (section 2b) `prob_correct_token.csv`, `wiki_prob_bars.png`, `wiki_prob_by_position.png`.

## Title filter
The first full run printed "0 excluded by WikiText-103 title" among 7,975 streamed articles; about 30 were expected, so the filter did not work as intended (cause not established: this environment cannot reach Hugging Face to reproduce it).
The notebook now (a) reads the titles with a more tolerant pattern and asserts that at least 25,000 were read (WikiText-103 has about 28,600 articles), (b) matches titles by a loose key (lower case, letters and digits only),
(c) asserts that the stream hits some titles if more than 2,000 articles were streamed, and (d) has a new analysis section 0 that applies the fixed filter to the evaluated articles, saves `wiki_title_check.json` (n_wikitext_titles, how many of the 500 evaluated
articles match, their titles), prints the main Wikipedia numbers with and without those articles, and, with `DROP_WIKITEXT_TITLES = True`, removes them from every later table. Run it on Kaggle with `RUN_MODEL = False` (needs internet for the titles, once).
**Result of that check: not yet available** (the per-token results are on Kaggle, not in this repository). The 32-token overlap check against the head-means text passed (0 documents) and is independent of the titles.
A fresh run with the fixed filter would select partly different articles than the executed run (the cached 500 are reused otherwise).

## Caveats
- The ICL score is a difference of two noisy window means; the share lost is a ratio of two such numbers, so its CI can be wide when the ICL score itself is small (as in the earlier check).
- LAMBADA: a passage is skipped if the tokens of the context are not a prefix of the tokens of the whole text (count reported in `data_info.json`).
- The code dataset's files may overlap Mistral's pre-training data; we cannot check that.
- Mean ablation uses Wikipedia means (as everywhere in this repository); code and random tokens are therefore a slightly different distribution from the one the means come from.
- Title matching is by exact title after restoring WikiText's ` @-@ ` style tokens; an article renamed between the WikiText-103 dump (2016) and 2023 could pass the title filter. The 32-token overlap drop (and the final assertion) is what guards against shared text.
- The first run needs internet to stream Wikipedia (a few minutes); the cache makes it a one-off.

## Results (Mistral-7B-v0.3, one full run; 500 Wikipedia articles, 300 code files, 100 random sequences, 5,153 LAMBADA passages)
Changes are top-16 off minus none, in nats per token, with 95% CIs from a bootstrap over articles / files / sequences / passages. Random-16 = mean of 5 draws. Mean token loss with nothing off: Wikipedia 1.703, code 0.836.

| | Wikipedia | Python code |
|---|---|---|
| Overall change, top-16 | +0.0192 [+0.0179, +0.0207] (+1.13%) | +0.0396 [+0.0373, +0.0418] (+4.7%) |
| Overall change, random-16 | +0.0110 [+0.0107, +0.0114] (+0.65%) | +0.0077 [+0.0073, +0.0082] (+0.93%) |
| Copyable tokens, top-16 / random-16 | +0.0705 / +0.0017 | +0.0799 / (random-16: see the notebook) |
| of which rare / common, top-16 | +0.182 / +0.050 | +0.110 / +0.045 |
| Seen, other context, top-16 / random-16 | +0.0202 / +0.0121 | +0.0237 |
| New tokens, top-16 / random-16 | **-0.0163** / +0.0165 | -0.0223 |
| ICL score (pre-registered measure), none | about **-0.17** (negative) | about +0.34 |
| Share of the in-context gain lost, top-16 (random-16) | **unusable** (-0.048 [-0.099, -0.020]; random +0.092) | 0.048 [0.019, 0.088] (random -0.008) |

| Dose-response | Wikipedia loss change (nats) | positive control: share of repetition gain lost | LAMBADA accuracy change (points) |
|---|---|---|---|
| top-3 | +0.0013 | 2.0% | -0.3 points |
| top-6 | +0.0054 | 7.3% | -4.0 |
| top-12 | +0.0146 | 13.9% | -8.2 |
| **top-16** | +0.0192 | **36.8%** [36.3, 37.4] | **-9.3** [-10.2, -8.5] (75.1% -> 65.7%; mean log-prob -0.40) |
| top-32 | +0.0677 | 64.5% | -25.7 |
| threshold set (8 heads) | +0.0097 | 10.6% | -5.2 |
| block 18 (4 heads) | +0.0017 | 3.6% | -0.2 |
| random-16 | +0.0110 | -0.1% | -0.5 |

(The middle column is the share of the repetition gain lost, the closest counterpart of the grammar learning-score shares; with the top-16 off the second-copy loss goes from 0.185 to 4.527 nats.)

**Comparison with the grammar shares (phase 3: 28-69%).** The pre-registered ICL-based share cannot be used on Wikipedia: the ICL score is negative even with nothing ablated (the loss at tokens 481-520 is *higher* than at 31-70), so the share of an
in-context gain that does not exist is meaningless. On code it is 5% (2-9%), far below the grammar shares. For the comparison we use instead the positive control (**37%** of the repetition gain lost with the top-16 off, within the range of the grammar shares, though the
heads were selected on similar data, so this checks the method) and the token-group changes: the loss rise is on copyable tokens (+0.0705 nats on a baseline of 0.559, i.e. +13%; rare tokens +0.182 on 0.489, i.e. +37%), while the average token changes by +0.019 nats (+1.1%).
Nothing here replaces the pre-registered measure; a copy-based in-context measure ("exploratory, defined after seeing the results") has not been added.

The 30 tokens hurt most by the top-16 off (Wikipedia and code) are almost all rare copyable word pieces inside a name or identifier that appeared earlier (loss from about 0-1.5 nats to 7-11 nats), for example a repeated surname or `@override_...` in code.

### Where the results contradict the pre-registration
1. **New tokens improve** with the top-16 off (Wikipedia -0.0163 [-0.0173, -0.0152], code -0.0223), instead of changing about 0. Random-16 makes them worse (+0.0165), so this is specific to the top heads.
2. **Random-16 is not about 0 overall:** +0.0110 nats (+0.65%) on Wikipedia, 57% of the top-16 effect (+0.0192), and +0.93% on code. It is concentrated on seen-other-context and new tokens (+0.012, +0.017), not on copyable tokens (+0.0017). The top-16 minus random-16 difference is only about +0.008 nats on Wikipedia, and it comes from the copyable tokens.
3. **Position:** the effect on copyable tokens does not grow with position. Wikipedia copyable: +0.088, +0.073, +0.067, +0.072 for positions 1-50, 51-200, 201-500, 501-1,024 (rare: +0.20, +0.18, +0.17, +0.19; common: +0.069, +0.054, +0.047, +0.050); code rare: +0.14, +0.15, +0.13, +0.097 (falling). The overall change grows with position (+0.009 to +0.023 on Wikipedia) only because the share of copyable tokens grows (6% to 32%).
4. **Seen, other context** tokens rise by +0.020 (code +0.024) instead of about 0, though random-16 also changes them (+0.012).
5. **ICL score on Wikipedia is negative** with nothing ablated, so the pre-registered share of the in-context gain lost is unusable there (above); the expectation "below 28%" cannot be tested on Wikipedia. On code the share is 5%, which is consistent with "below 28%" and "larger than Wikipedia" only in the sense that Wikipedia has no valid value.
6. **Threshold set** (8 heads) is about **half** of the top-16 effect (Wikipedia +0.0097 vs +0.0192; LAMBADA -5.2 vs -9.3 points; second copy 10.6% vs 36.8%), not "close to the top-16". It has half as many heads and a different selection (rank-based copying >= 0.7); the pre-registration's "14 threshold heads" was a wrong count.
7. **Block 18 alone** (4 heads) carries about **9%** of the Wikipedia top-16 effect (+0.0017 vs +0.0192) and about 10% of the second-copy loss (3.6% vs 36.8% of the repetition gain), not "a large part".
8. **LAMBADA** accuracy falls by 9.3 points (75.1% to 65.7%), more than "modestly"; random-16 -0.5 points.

Consistent with the pre-registration: the loss rise is concentrated on copyable tokens and is largest for rare copyable tokens; the overall rise is small on Wikipedia (+1.1%, close to the earlier +0.8%) and larger on code (+4.7%); the positive control rises strongly with top-16 and not with random-16; the effect grows monotonically with k.

## Figure for a slide (section 2b, analysis only)
Mean probability of the correct next token (mean over tokens of exp(-loss)) by token group (copyable rare, copyable common, seen other context, new) for Wikipedia and code:
all heads on, top-16 off, random-16 off (mean of the 5 draws; the error bar of the random bars is the range of the draws' own means, the others are 95% CIs from resampling documents).
`wiki_prob_bars.png` is the main figure; `wiki_prob_by_position.png` is the backup by position bin (lines, random-16 dashed). The numbers are printed and saved in `prob_correct_token.csv`.
It reads the saved per-token losses, so it runs with `RUN_MODEL = False` (no GPU). Tested on synthetic data only; not yet run on the real files.

## Copyable tokens: the first time versus the repeat (section 2c; exploratory, defined after the results)
A question from the lab, **not part of the pre-registration**. Analysis only: it reads the saved per-token losses (`RUN_MODEL = False`, no GPU); tested on synthetic data only, not yet run on the real files.

For every **copyable** token (rare and common together) at position p, q is the **first earlier position** where the same (previous token, token) pair occurred. **The lookback is all earlier tokens of the 1,024-token document**
(no other limit). With probability = exp(-loss): `p_first` = the probability at q with all heads on (the token could not be copied yet); `p_repeat` = the probability at p with all heads on, top-16 off, and random-16 off (mean of the 5 draws);
gain = `p_repeat` (all heads on) - `p_first`; share of the gain lost = (`p_repeat` all heads on - `p_repeat` with the heads off) / gain. Check: the probability at q with the top-16 off should barely differ from `p_first` (the notebook prints it).
The group assignment uses `p_first` with all heads on only.

Groups, in this order in the tables, the figures and here: (1) **old**: copyable rare / common by frequency (rare = outside the 5,000 most frequent tokens); (2) **new**, fixed in advance: surprising = `p_first` < 0.1, predictable = `p_first` >= 0.1;
(3) **four fine bins** of `p_first`: < 0.01, 0.01-0.1, 0.1-0.5, >= 0.5; (4) the **cross-table** old x new (token counts and shares, and how often the two definitions disagree: rare but predictable, common but surprising);
(5) the **distance** p - q (median, quartiles) per group. Per dataset (Wikipedia, code) and group: number of tokens, mean `p_first`, mean `p_repeat` under the three conditions, the gain, the share of the gain lost with top-16 off and random-16 off,
95% CIs by resampling documents (ratio of sums over documents). The share of the gain lost is unstable where the gain is near 0 (for example the predictable and the `p_first` >= 0.5 groups, where the first-time probability is already high): read it with its CI.

Figures (large fonts; bars = `p_first`, then `p_repeat` with all heads on, top-16 off, random-16 off; error bars = 95% CI over documents, for random-16 the range of the 5 draws): `wiki_copy_gain_old_vs_new.png` (old and new groups side by side, Wikipedia and code panels)
and `wiki_copy_gain_fine.png` (the four fine bins). Files: `copy_gain_by_group.csv` (all numbers with CIs, the draws' range and the distance quartiles), `copy_gain_crosstab.csv`.

### Results of the first-time-versus-repeat analysis (Mistral-7B-v0.3, Kaggle run; exploratory, defined after the results)
Executed notebook: `code/wiki_heads_mistral_copy_gain_executed.ipynb`; figures: `results/wiki_copy_gain_old_vs_new.png`, `results/wiki_copy_gain_fine.png`. Mean probability of the correct token; gain = `p_repeat` - `p_first` (all heads on);
share lost = share of the gain lost with the heads off. 95% CIs by resampling documents are in the notebook output (all shares below have CIs far narrower than the differences discussed, except where noted).

| Wikipedia (136,108 copyable tokens) | tokens | `p_first` | `p_repeat` all on | top-16 off | random-16 off | gain | share lost, top-16 | share lost, random-16 |
|---|---|---|---|---|---|---|---|---|
| copyable, rare | 21,637 | 0.539 | 0.788 | 0.719 | 0.786 | 0.249 | 27.6% | 0.7% |
| copyable, common | 114,471 | 0.592 | 0.730 | 0.706 | 0.729 | 0.139 | 17.3% | 0.8% |
| surprising (`p_first` < 0.1) | 24,304 | 0.032 | 0.593 | 0.521 | 0.591 | 0.561 | 12.8% | 0.3% |
| predictable (`p_first` >= 0.1) | 111,804 | 0.703 | 0.771 | 0.749 | 0.770 | 0.068 | 32.7% | 1.5% |
| `p_first` < 0.01 | 9,172 | 0.003 | 0.678 | 0.586 | 0.676 | 0.675 | 13.5% | 0.3% |
| 0.01 <= `p_first` < 0.1 | 15,132 | 0.050 | 0.541 | 0.481 | 0.539 | 0.491 | 12.2% | 0.4% |
| 0.1 <= `p_first` < 0.5 | 33,381 | 0.283 | 0.587 | 0.554 | 0.586 | 0.304 | 11.1% | 0.5% |
| `p_first` >= 0.5 | 78,423 | 0.882 | 0.850 | 0.832 | 0.849 | -0.032 | (-54%, not meaningful) | (-2.6%) |

| Python code (151,077 copyable tokens) | tokens | `p_first` | `p_repeat` all on | top-16 off | random-16 off | share lost, top-16 | share lost, random-16 |
|---|---|---|---|---|---|---|---|
| copyable, rare | 81,078 | 0.627 | 0.891 | 0.836 | 0.890 | 21.0% | 0.6% |
| copyable, common | 69,999 | 0.675 | 0.883 | 0.856 | 0.882 | 12.9% | 0.4% |
| surprising | 23,830 | 0.027 | 0.786 | 0.663 | 0.784 | 16.3% | 0.3% |
| predictable | 127,247 | 0.766 | 0.906 | 0.879 | 0.905 | 19.3% | 0.8% |
| `p_first` < 0.01 / 0.01-0.1 / 0.1-0.5 | 10,134 / 13,696 / 26,747 | 0.003 / 0.045 / 0.282 | 0.791 / 0.783 / 0.810 | 0.637 / 0.682 / 0.756 | 0.789 / 0.781 / 0.809 | 19.5% / 13.7% / 10.2% | 0.3% each |
| `p_first` >= 0.5 | 100,500 | 0.894 | 0.932 | 0.912 | 0.931 | 53.1% (gain only 0.038) | 2.8% |

Reading:
- **Surprising copyable tokens** (about 3% the first time) jump to 59% on Wikipedia (79% on code) at the repeat, and without the top-16 heads they still reach 52% (66% on code): these heads supply only about 13% (Wikipedia) to 16% (code) of the gain where the repeat helps most. The model has other ways to use an earlier occurrence.
- The **share of the gain lost** is larger where the gain is small (predictable tokens, the `p_first` >= 0.5 bin). In absolute probability the top-16 removes 0.07 for surprising and for rare tokens, 0.02 for predictable and for common ones.
- **The `p_first` >= 0.5 bin has a negative gain** (0.882 to 0.850). Grouping by `p_first` selects tokens on their first-time value, so part of every gain here is regression to the mean; only comparisons between conditions within a group are safe to read. Random-16 changes `p_repeat` by under 0.003 everywhere (draws' range under 0.01).
- **Check:** with the top-16 off the first-time probability at q changes by at most 0.012 (rare tokens, Wikipedia; others under 0.005): the first occurrence is almost copy-free, not entirely (the token may have appeared in another context).
- **The two definitions disagree** on 25.7% of copyable tokens on Wikipedia and 49.8% on code (rare but predictable, or common but surprising). On code, frequency says almost nothing about first-time surprise: rare tokens are 62% of the surprising and 52% of the predictable group. On Wikipedia 25% of rare and 17% of common copyable tokens are surprising.
- **Distance p - q** (median [Q1, Q3]): Wikipedia 305 [117, 564], code 190 [62, 424] for all copyable tokens; about the same in every group (Wikipedia 275-312, code 155-202).
