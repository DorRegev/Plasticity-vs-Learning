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

## Testing before the GPU run
- The whole notebook ran on CPU with a tiny random Mistral (4 layers × 4 heads), including every plot and table, and a
  second time loading every pass from the cache.
- **Built-in sanity checks:**
  - the tokenization of every target word is printed;
  - the answer tokens are found at the end of every prompt;
  - the earlier copy is found exactly once (none in C4), and its tokens equal the answer's tokens. Prompts where a word
    is tokenized differently in context are dropped and counted.
  - the C4 first-token probability for made-up words is near zero;
  - the `08` checks on the OV scores run if those scores must be recomputed.

## Results (run 1, Colab T4)
- Executed notebook: [`code/instructed_copying_run1_executed.ipynb`](code/instructed_copying_run1_executed.ipynb).
  HTML: [`code/instructed_copying_run1_executed.html`](code/instructed_copying_run1_executed.html).
- 1,500 prompts (200 made-up and 100 real words per condition); no prompt was dropped by the tokenization checks.

> **One flaw in run 1 (C3):** the C3 template with the " | " separator ended the prompt right after the last repeated
> word, without the separator. In the earlier copy that word is followed by " |", not by *w*, so induction correctly
> predicted " |" (first-token probability 0.002).
> - **Affected:** C3's **first-token** numbers, whole-word accuracy and first-token emergence layer. These mix the valid
>   space-separated half with the broken half.
> - **Valid:** C3's later tokens (continued after a teacher-forced first token), and C1, C2 and C4.
> - **Fixed in the notebook:** the prompt now ends with the separator. Saved results are reused for every unchanged
>   prompt, so a rerun recomputes only those 150 prompts (~10 min after setup). The C3 rows will be updated then.
>   Below, C3 first-token behaviour is given for the valid space-separated template only.

### 1. Behaviour (made-up / real words)
| Condition | P(first token) | first token top-1 | P(later tokens) | whole word correct (greedy) |
|---|---|---|---|---|
| C1 instructed copy, 0-shot | 0.72 / 0.75 | 100% / 100% | 0.97 / 0.98 | 99.5% / 100% |
| C1 instructed copy, 1-shot | 0.96 / 0.96 | 100% / 100% | 0.99 / 1.00 | 99.5% / 100% |
| C2 look-up among distractors | 0.15 / 0.13 | 10% / 14% | 0.95 / 0.98 | 10% / 14% |
| C3 plain repetition (space template) | 0.56 / 0.56 | – | 0.96 / 0.99 | 98% / 96% |
| C4 word not shown | 0.0001 / 0.00003 | 0% | 0.003 / 0.26 | 0% |

- **Instructed copying works almost perfectly**, even 0-shot.
- **The look-up (C2) mostly fails on the first token:** the median rank is 1, so another word is usually preferred.
  Once the first token is given, the rest of the word follows (0.95).
- **C4 confirms the floor** for made-up words. Real words have a higher later-token baseline (0.26), because a word's
  ending can be completed from lexical knowledge.

### 2. Where the answer appears (logit lens, full vocabulary)
- The first token becomes top-1 for most prompts from layer 22–25 in C1 (C2: 24–29). The later tokens become top-1
  from layer 27–28; half of the final probability is reached at layer 22–28 (first) and 28–30 (later).
- In AGL/SRTT the renormalized reading jumped at layer 19, and the full-vocabulary probability rose from about layer
  24. **Instructed copying looks similar to that full-vocabulary picture,** not earlier.
- The later tokens appear 2–5 layers *after* the first token.

### 3. Attention to the earlier copy (made-up words)
- **Later tokens (prefix matching):** **18.0 is the top head in every condition** (attention 0.93–0.95), followed by
  12.6, 12.7, 18.2 and 20.6. Our top 16 have a median rank of 15–19 in this ranking.
- **First token (retrieval guided by the instruction or the label):**
  - In C1 1-shot, C2 and C3 the ranking is led by **28.0** (0.46–0.65), a head with high prefix matching but *negative*
    copying (`08`: OV −0.60), which is not in our top 16.
  - In C1 0-shot it is led by 12.4 (0.56) and 20.28 (0.49), with 28.0 third (0.48).
  - 19.8, 18.3 and 18.2 follow.
  - **18.0 ranks 368–461** in C1 and 44 in C2, so it does *not* read the source copy for the first token. In C3, where
    the first token is also an induction case, it ranks 5.
  - Only 5–9 of the top 16 heads by attention are in our top 16.

### 4. Switching heads off (change in probability, 95% CI over prompts; made-up words)
| Condition | top-16, first | top-16, later | random-16, first / later | threshold set (08), first / later | block-18 only, first / later |
|---|---|---|---|---|---|
| C1 0-shot | −0.15 [−0.16, −0.13] | −0.15 [−0.17, −0.13] | +0.01 / +0.00 | −0.17 / −0.22 | −0.04 / −0.02 |
| C1 1-shot | −0.09 [−0.11, −0.08] | −0.11 [−0.13, −0.09] | −0.00 / −0.00 | −0.08 / −0.17 | −0.01 / −0.00 |
| C2 look-up | −0.09 [−0.10, −0.08] | −0.35 [−0.39, −0.32] | −0.00 / +0.01 | −0.07 / −0.40 | −0.03 / −0.04 |
| C3 repetition | (mixed, see note) | −0.35 [−0.38, −0.32] | +0.00 / +0.00 | (mixed) / −0.39 | (mixed) / −0.04 |
| C4 not shown | −0.00 | −0.00 | −0.00 / +0.00 | −0.00 / −0.00 | +0.00 / +0.00 |

- **Random heads do nothing** (|change| ≤ 0.008 everywhere).
- **The induction sets hurt both tokens:**
  - top 16: first token −0.09 to −0.15; later tokens of made-up words −0.11 to −0.35;
  - whole-word accuracy in C1 0-shot drops by 17 points with the top 16 off and by 28.5 points with the threshold set
    off.
- **Real words lose much less on the later tokens** (−0.01 to −0.06), consistent with completing a known word from
  lexical knowledge rather than copying.
- **The 4 block-18 heads alone change little** (at most −0.07). The effect needs the larger sets: redundancy among the
  heads.
- **The threshold set,** which adds the block-12 heads 12.6 and 12.4 among others, matches or exceeds the top 16,
  especially on the later tokens.

### What it shows
- **The later tokens of a copied word go through the same induction machinery as AGL/SRTT:** 18.0 is the strongest
  prefix-matching reader, block-12 heads take part, and switching the sets off removes much of the probability.
- **The first token uses a partly different route.**
  - Switching off the induction sets does lower it (by 0.09–0.15, with random heads at 0), so they contribute.
  - But the heads that read its source copy are led by 28.0, 12.4 and 20.28, and 18.0 does not read it at all.
  - **Suggested next step:** switch off 28.0 and the other first-token readers (12.4, 20.28, 19.8) directly.
- This is a base model; a chat model could route instructions differently.
