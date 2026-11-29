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

## Results
To be added after the Colab run.
