# 11 · Per-state reading maps

**Question:** in `06`, the AGL reading map compared a head's attention across all 11 transitions. From a given state,
though, only that state's exits can come next, so a head reading "the current state's exits" would make a pattern in
the 11 × 11 map without knowing which exit comes next. Within a state, does a head's attention:
- know the next word?
- follow the history counts?
- follow only the most recent occurrences?

How does that compare with the model's output, and with SRTT?

**AGL states and their exits:** q0: {0, 1}; q1: {3, 0, 2}; q2: {END, 2}; q3: {END, 3}; q4: {END, 1}.
**SRTT** (state = the previous word): after 2: {2, 0, 3}; after 0: {1, 2}; after 1: {2, END}.

## Method
At every grammar-phase position where the stream is in state *s*, three numbers per exit *e* of *s*:
- **(a) attention split:** a head's attention on the earlier words produced by each exit of *s*, renormalized over
  *s*'s exits. The fraction of the head's total attention that the exits get is reported separately.
- **(b) model output:** the final-output probabilities of *s*'s allowed next words, renormalized over them.
- **(c) history counts:** each exit's share among the earlier visits of *s*. Also computed over only the last 1, 3 and
  10 visits.

**Conventions:**
- The query's own (current) word is not counted as an earlier occurrence, in either (a) or (c), as in `06`
  (`INCLUDE_OWN_WORD = False`).
- A position is skipped while its state has no earlier visit.
- "Top-16 (pooled)" adds the 16 group heads' attention masses before renormalizing.

**Parts of the notebook:**
1. **Per-state panels** replacing the `06` AGL map, for heads 18.0–18.3, the top-16 group and the 4 random control heads
   of `08` Part 3a.
   - Rows: the next exit. Columns: the exit read. Cells: mean (a).
   - **Diagonal advantage:** for each exit, the split it gets when it is next minus when it is not; 0 = no knowledge of
     the next word.
2. **Counting test:** per-run Pearson and Spearman correlations of (a)–(c), (b)–(c) and (a)–(b), pooled over states.
   They are computed raw and within (state, exit), with 95% bootstrap intervals over runs. A plot of (a), (b) and (c)
   over the visits to q1 (one run and the mean).
3. **Recency vs. counting:** mean absolute error of (a) against the whole history and the last 1, 3 and 10 visits;
   uniform and (b) are given as references. The best window is reported per head.
4. **SRTT contrast:** the same, with the previous word as the state.
5. **Summary table** per head and grammar:
   - r(a, c) and r(b, c);
   - the best window;
   - the diagonal advantage;
   - the fraction of attention on the exits, and the **selectivity**: that fraction ÷ what even attention over all
     earlier positions would give.

**Reading the counting test: even attention already gives (a) = (c).** A head that spreads its attention evenly puts
on each exit a mass proportional to how many earlier words that exit produced, which is the count. The CPU test shows
this: every head of a random tiny model has r(a, c) ≈ 1. So the (a)–(c) correlation only means "counting" together with
**selectivity well above 1** (the head picks out the current state's exits). It also has to clearly exceed the random
control heads. The informative numbers are the selectivity, the diagonal advantage and the recency window.

## Code
- [`code/per_state_reading.ipynb`](code/per_state_reading.ipynb), with plain-language explanations before every part.
  [Open in Colab](https://colab.research.google.com/github/DorRegev/Plasticity-vs-Learning/blob/main/11_per_state_reading/code/per_state_reading.ipynb)
- **Reused from `06` (unchanged):** the setup, the streams, the model, the induction-head scores and head sets (loaded
  from Drive) and the attention-capture code.
- **Runs:** 20 per grammar. The first 10 are `06`'s paired runs; the other 10 were added because each run costs one
  forward pass.
- **What is new:** `06` saved its reading map only as averages over 400 sampled positions, so the per-position
  attention is new. It takes one forward pass per run, with the attention of the 20 heads captured; the output is not
  changed. Each run is saved under `MyDrive/plasticity_lens_cache/per_state_reading/`, and **Run all** resumes after a
  disconnect.
- **Time on a Colab T4:**

  | Step | Time |
  |---|---|
  | Setup | ~10 min |
  | Forward passes (40) | ~10 min |
  | Analyses | ~2 min |

## Testing before the GPU run
- The whole notebook ran on CPU with a tiny random Mistral (4 layers × 4 heads), including every plot and table, and
  a second time loading the saved runs.
- **Built-in sanity checks (all passed in the test):**
  - attention rows sum to 1;
  - the model output equals `05`'s saved plain output on the same streams;
  - the streams are identical to `05`/`06`;
  - the attention splits (a) and output splits (b) sum to 1;
  - the counts are recomputed from scratch at random positions, using only words before the query's own word;
  - the exits of a state map to different output words.

## Results
To be added after the Colab run.
