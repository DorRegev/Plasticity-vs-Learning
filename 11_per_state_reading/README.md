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

## Results (run 1, Colab T4)
- Executed notebook: [`code/per_state_reading_run1_executed.ipynb`](code/per_state_reading_run1_executed.ipynb).
  HTML: [`code/per_state_reading_run1_executed.html`](code/per_state_reading_run1_executed.html).
- 20 runs per grammar; 54,867 AGL and 44,720 SRTT positions.
- **All sanity checks passed:**
  - attention rows sum to 1 (within 6e-7);
  - the streams are identical to `05`/`06`, and the output equals `05`'s saved output exactly;
  - the splits sum to 1;
  - counts recomputed from the past alone match at 800 random positions.

### Summary (means over 20 runs; correlations are Pearson)
**Columns:**
- **r (a)–(c) within / r (b)–(c) within:** correlations computed within (state, exit);
- **diag. adv.:** the diagonal advantage;
- **on exits:** the fraction of the head's attention that lands on the current state's exits;
- **selectivity:** that fraction ÷ what even attention would give.

| Grammar | Head | r (a)–(c) within | r (b)–(c) within | best window | diag. adv. | on exits | selectivity |
|---|---|---|---|---|---|---|---|
| AGL | 18.0 | 0.23 | 0.12 | whole history | −0.001 | 0.56 | 2.6 |
| AGL | 18.1 | 0.29 | 0.12 | whole history | −0.002 | 0.55 | 2.5 |
| AGL | 18.2 | 0.31 | 0.12 | whole history | −0.003 | 0.72 | 3.3 |
| AGL | 18.3 | 0.35 | 0.12 | whole history | 0.000 | 0.70 | 3.2 |
| AGL | top-16 (pooled) | 0.42 | 0.12 | whole history | −0.002 | 0.42 | 2.0 |
| AGL | random 18.22 / 18.10 / 19.11 / 19.6 | 0.36 / 0.16 / 0.48 / 0.51 | 0.12 | whole history (18.10: last 1) | −0.002 to −0.001 | 0.07–0.25 | 0.3–1.1 |
| SRTT | 18.0 | −0.07 | −0.08 | (not meaningful, see below) | 0.983 | 0.67 | 3.6 |
| SRTT | 18.1 | −0.06 | −0.08 | | 0.917 | 0.71 | 3.8 |
| SRTT | 18.2 | −0.07 | −0.08 | | 0.980 | 0.97 | 5.2 |
| SRTT | 18.3 | −0.06 | −0.08 | | 0.929 | 0.66 | 3.5 |
| SRTT | top-16 (pooled) | −0.06 | −0.08 | | 0.897 | 0.39 | 2.1 |
| SRTT | random 18.22 / 18.10 / 19.11 / 19.6 | −0.02 / 0.21 / 0.01 / 0.07 | −0.08 | | 0.52 / −0.16 / 0.34 / 0.20 | 0.04–0.27 | 0.2–1.4 |

### What it shows
1. **AGL: the heads do not know the next word.**
   - In every state and every head, the rows of the panel are identical: the split over the exits is the same whatever
     comes next.
   - The diagonal advantage is 0 for all heads, with 95% CIs within ±0.008, for example 18.0: −0.001 [−0.005, 0.003].
   - So the `06` AGL diagonal over 11 transitions reflects **reading the current state's exits**, not reading the
     transition that is about to happen.
2. **AGL: the heads do select the current state's exits.**
   - The block-18 heads put 55–72% of their attention on the earlier words of the current state's exits, 2.5–3.3 times
     what even attention would give.
   - The random control heads put 7–25% there (0.3–1.1 times).
   - The selection of the state's options is specific to the induction heads.
3. **AGL: among the exits, it is not a clear count read-out.**
   - The within-(state, exit) correlation with the history counts is moderate for the block-18 heads (0.23–0.35; top-16
     pooled 0.42).
   - It is no higher than for the random heads (0.16–0.51), which spread their attention and therefore follow the
     counts by construction.
   - The whole history fits better than the last 1, 3 or 10 visits for every induction head, in 20 of 20 runs. So
     attention does not copy the most recent exit (MAE against the last visit 0.47, against the whole history
     0.09–0.16).
   - But the whole history beats the uniform split by only about 0.006 MAE, because the AGL exits are equally likely
     and the counts converge to 1/2 or 1/3.
   - Several heads have **fixed preferences for particular words** that the counts cannot explain. 18.1 gives END 68–73%
     of its exit attention in q2, q3 and q4; 18.3 favours the non-END exit (about 60%).
   - In run 0, the group stays at about 0.52 on q1's exit 3 while its count falls to 0.33. Over runs, exit 3 keeps
     0.38.
4. **AGL: attention and output move together more than either follows the counts.**
   - The within-cell correlation of (a) with (b) is 0.38–0.63 for the block-18 heads and 0.64 for the top-16 group.
   - The output's own correlation with the counts is only 0.12.
   - One random head (18.22, selectivity 1.1) also reaches 0.51, so this needs a causal test before it is read as the
     heads driving the output.
5. **SRTT: copying, as expected.**
   - Attention picks the one correct exit: diagonal advantage 0.92–0.98 for the block-18 heads.
   - It matches the output almost perfectly (r(a, b) ≈ 0.99) and does not follow the counts (r within ≈ −0.06).
   - In SRTT the counts are fixed at 1/2 or 1/3 by the cycle, so the "best window" there is not informative.
   - The random heads show weaker partial diagonals (0.2–0.5, with 18.10 at −0.16) while putting only 4–27% of their
     attention on the exits.

**Bottom line:**
- **AGL:** the induction heads pick out the options of the current grammar state and read them roughly in proportion
  to how often they occurred (with head-specific word preferences). They carry no information about which option comes
  next. This is the behaviour of a state-conditioned look-up, not of copying.
- **SRTT:** the same heads copy the correct next word.
