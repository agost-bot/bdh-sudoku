# Measurement plan: rule-based copy of the official model

This plan is final before the first trace run of the official model. Every result added after this
plan is final is marked as exploratory.

## 1. Goal

Find out whether simple Sudoku rules explain how the official model (`final_2`, update 125,000,
SHA-256 `e30f666d880b6b7c6a1ada22913af2a5e847e30fd2c9a1f1b8a102d1487707b6`) changes its answer grid
from step `t` to step `t + 1`.

One step of the official model uses its 2 layers. After each step, the model gives an answer grid
(one digit in `1..9` for each of the 81 cells) and a confidence (softmax probability) for each of
the 9 digits in each cell. A rule-based copy predicts the next answer grid using only the clues,
the current answer grid, the current confidences and Sudoku rules. It does not use the model or its
internal state vectors.

## 2. Data and run rules

- **Training set only.** Every puzzle comes from `arrays["training"]` of the project split
  (`data/split/`, verified against `bdh_sudoku.split.PROJECT_SHA256`). The study never uses the
  selection set, the confirmation set or `test.csv`.
- **No per-puzzle public results.** Public files in `results/rule_copy/` contain only counts,
  shares, margins and answers over sets of puzzles. Private traces stay in `runs/rule_copy/`.
- **Execution and lock.** On a GPU host, jobs run inside the dev container one at a time through
  `bdh_sudoku.run_training.run_job` (with the shared lock, GPU temperature monitor and time limit).
  Each run records its device, number format (`bfloat16` on CUDA, `float32` on CPU), PyTorch
  version, model checksum, plan checksum and code checksums in `results/rule_copy/study.json`.

## 3. Samples and grid-disjoint split

The study uses a fixed sample of **768 training puzzles** in two parts:

1. `main_part` (**384 puzzles**): the first 384 puzzles of `samples.draw_main(training)` (seed
   `72301`: stratified across `forum_hardest`, `01_file1` and other sources, one puzzle per
   canonical solution grid).
2. `hard_part` (**384 puzzles**): 384 training puzzles drawn uniformly without replacement (seed
   `72401`) from `forum_hardest` puzzles with 18 to 21 clues on solution grids not used in
   `main_part`. In the published error analysis (`results/results.json`), this clue-count range has
   about a 9% failure rate at step 2,048, providing enough unsolved puzzles for stable margins
   without inspecting model outputs before drawing the sample. Drawing without a one-puzzle-per-grid
   limit also retains multi-puzzle grids so grid-level resampling is exercised.

Each canonical solution grid (via `minlex`, invariant under all 3,359,232 Sudoku symmetries) is
assigned to **Part A** (`0`) or **Part B** (`1`) by `bdh_sudoku.interpretability.samples.GridIndex`
(seed `72302`).

- **Part A** is the fit set for the learned upper reference (`tree_copy`).
- **Part B** is the held-out test set. Part A and Part B have **zero solution grids in common**,
  even after Sudoku symmetries.
- Primary confirmatory comparisons evaluate all five predictors on **Part B** so the fixed copies,
  the learned upper reference and the baselines are compared on the exact same held-out grids.
- Fixed copies (`hard_copy`, `soft_copy`) and baselines (`keep_current`, `second_choice`) have no
  fitted parameters and are also reported on the full 768-puzzle sample (Parts A + B) as a
  secondary summary.

## 4. Recorded steps and transition windows

Each puzzle runs from step 1 to step **2,048** (4,096 passes, the official evaluation horizon) in
batches of 256 puzzles. The trace records the number of correct cells at every step `1..2048` and
saves full answers `(n, 81)` and 9-digit softmax confidences `(n, 81, 9)` at **56 steps**:

- **Early steps**: all steps `1..32` (**31 transitions**: `1 -> 2` through `31 -> 32`).
- **Late windows**: three 8-step windows (**21 transitions** total):
  - `window_128`: steps `121..128` (7 transitions)
  - `window_512`: steps `505..512` (7 transitions)
  - `window_2048`: steps `2041..2048` (7 transitions)

A puzzle is **solved** if all 81 cells match the solution at step 2,048, and **unsolved**
otherwise.

## 5. Predictors

Every predictor takes `(clues, answers_t, confidences_t)` at step `t` and outputs one predicted
next answer grid `(n, 81)` with digits in `1..9`, without seeing step `t + 1`. Let
`shown = where(clues > 0, clues, answers_t)` and let `peers(c)` be the 20 cells in the same row,
column or 3×3 box as cell `c`.

### Baselines

1. **`keep_current`** ("Keep the current answer"): predicts `answers_t[c]` for every cell.
2. **`second_choice`** ("Second choice"): predicts the digit `d != answers_t[c]` with the largest
   current confidence `confidences_t[c, d]` (ties broken by lowest digit).

### Rule-based copies (zero fitted parameters)

3. **`hard_copy`**: fixed deterministic Sudoku rules in strict priority order:
   1. **Clue**: if `clues[c] > 0`, keep `clues[c]`.
   2. **Naked single**: if only one digit has zero conflict with clue peers (`clue_allowed`), choose
      it; else if only one digit has zero conflict with all 20 current peers (`peer_allowed`, using
      `shown`), choose it.
   3. **Hidden single**: if a digit is allowed by clue peers in cell `c` and in no other empty cell
      of at least one of `c`'s 3 units (and is not a clue in that unit), choose it (breaking
      multiple-digit ties by highest current confidence); else apply the same test using
      `peer_allowed`.
   4. **Clue-conflict repair**: if `answers_t[c]` equals a clue in `peers(c)`, switch to the
      highest-confidence digit with `peer_allowed` (falling back to highest-confidence digit with
      `clue_allowed`, then `answers_t[c]`).
   5. **Keep**: all other cells keep `answers_t[c]`.

4. **`soft_copy`**: fixed score function combining log-confidence and the same rules. Clue cells
   keep `clues[c]`. For each empty cell `c` and digit `d in 1..9`:

   ```text
   score(c, d) = log(max(P_t(c, d), 1e-7))
                 - 10.0 * I[clue_peer_conflict(c, d)]
                 -  1.0 * sum_{p in empty_peers(c)} P_t(p, d)
                 +  2.0 * I[naked_single(c, d)]
                 +  2.0 * I[hidden_single(c, d)]
   ```

   Here `naked_single(c, d)` is True if `d` is a clue-peer or current-peer naked single at cell `c`,
   and `hidden_single(c, d)` is True if `d` is a clue-peer or current-peer hidden single at cell
   `c`. The prediction is `argmax_d score(c, d)` (ties broken by lowest digit).

### Learned upper reference

5. **`tree_copy`**: a small CART binary decision tree (`max_depth = 6`, `min_samples_leaf = 100`,
   Gini impurity, up to 64 quantile thresholds per continuous feature) fit on Part A only and tested
   on Part B only. To preserve Sudoku digit symmetry, the tree scores each `(cell, digit)` pair
   `(c, d)` using 12 rule and confidence features:
   1. `conf`: current confidence `P_t(c, d)`
   2. `log_conf`: `log(max(P_t(c, d), 1e-7))`
   3. `conf_gap`: `P_t(c, d) - max_{k != d} P_t(c, k)`
   4. `is_current`: `1` if `d == answers_t[c]` else `0`
   5. `is_second`: `1` if `d == second_choice[c]` else `0`
   6. `clue_conflict`: `1` if a clue peer has `d` else `0`
   7. `peer_answer_conflicts`: number of peers with `shown[p] == d` (`0..20`)
   8. `empty_peer_conf_sum`: sum of `P_t(p, d)` over empty peers `p`
   9. `empty_peer_conf_max`: max of `P_t(p, d)` over empty peers `p`
   10. `is_naked_single`: `1` if `d` is a clue-peer or current-peer naked single else `0`
   11. `is_hidden_single`: `1` if `d` is a clue-peer or current-peer hidden single else `0`
   12. `unit_other_max_conf`: minimum over the 3 units of `c` of `max_{q in unit, q != c} eff_P(q, d)`,
       where `eff_P` is one-hot for clues and `P_t` for empty cells.

   The binary target is `I[answers_{t+1}[c] == d]`. Fitting uses up to 200,000 empty cell-steps
   sampled uniformly without replacement from Part A (seed `72407`, 1,800,000 `(cell, digit)` rows;
   all Part A empty cell-steps if fewer). At prediction time on Part B, clue cells keep their clue
   and empty cells take `argmax_d tree_prob(c, d)` (breaking ties by highest current confidence,
   then lowest digit).

## 6. Measurements and margins

For each predictor and each slice, compute two agreement shares (ratios of sums over puzzles):

- **`all_empty`**: share of empty cell-steps (`clues == 0`) where `pred_{t+1} == answers_{t+1}`.
- **`changed_empty`**: share of changed empty cell-steps (`clues == 0` and
  `answers_{t+1} != answers_t`) where `pred_{t+1} == answers_{t+1}`. On these cells,
  `keep_current` is always `0.0%`.

Slices reported:

- **Primary slices** (Part B): `early` (`1..31`) and `late` (pooled `121..127`, `505..511`,
  `2041..2047`).
- **Outcome-by-regime slices** (Part B and full sample): `(early, solved)`, `(early, unsolved)`,
  `(late, solved)`, `(late, unsolved)`, plus `all` transitions and individual late windows
  (`window_128`, `window_512`, `window_2048`), and the early step-by-step curve (`t = 1..31`).
- Any slice with fewer than `10` puzzles with positive denominator is reported as `null` (too few
  puzzles).

Margins:

- Grid-clustered bootstrap (`bdh_sudoku.interpretability.stats.ratio_draws`) resampling whole
  canonical solution grids with replacement (`100,000` resamples, seed `72408`).
- Paired contrasts `(copy - keep_current)` and `(copy - second_choice)` are evaluated inside each
  grid resample with shared grid weights.
- When a share is identically `0` or `1`, the margin uses the exact Clopper-Pearson interval with
  the number of distinct grids in the slice as tries.
- Primary confirmatory family: `m = 12` tests (3 copies `hard_copy`, `soft_copy`, `tree_copy` ×
  2 metrics `all_empty`, `changed_empty` × 2 regimes `early`, `late`) at family-wise `alpha = 0.05`
  (Bonferroni interval level `1 - 0.05 / 12 = 99.58%`).

## 7. Answer rule

Threshold: **`DELTA = 0.02`** (+2.0 percentage points).

For each copy `C` in `{hard_copy, soft_copy, tree_copy}` and each primary `(metric, regime)` cell
on Part B, compute the Bonferroni-corrected interval for `C - keep_current` and for
`C - second_choice`:

- **`above_threshold`**: the lower margin is strictly above `+0.02` against **both** baselines
  (`min(low(C - keep_current), low(C - second_choice)) > 0.02`).
- **`at_or_below_threshold`**: the upper margin is at or below `+0.02` against at least one
  baseline (`min(high(C - keep_current), high(C - second_choice)) <= 0.02`).
- **`unclear`**: otherwise (the conservative contrast interval straddles `+0.02`).

Overall answer for simple rules (`hard_copy` and `soft_copy`):

- **`rules_explain_steps`**: in at least one regime (`early` or `late`), at least one of
  `hard_copy` or `soft_copy` is `above_threshold` on **both** `all_empty` and `changed_empty`.
- **`partial`**: at least one of `hard_copy` or `soft_copy` is `above_threshold` on at least one
  primary `(metric, regime)` cell, but neither clears both `all_empty` and `changed_empty` in the
  same regime.
- **`rules_do_not_explain_steps`**: both `hard_copy` and `soft_copy` are `at_or_below_threshold` on
  all four primary `(metric, regime)` cells.
- **`unclear`**: otherwise.

`tree_copy` is evaluated with the same rule as an upper reference on rule features. Comparing
`tree_copy` with `hard_copy` and `soft_copy` distinguishes whether simple rule features carry
signal that the fixed rule combinations missed or whether rule features themselves fail to predict
the model's step transitions.

## 8. Limits

- A rule-based copy that agrees with the model shows only that the rules **describe** the model's
  step-to-step answers. It does **not** show that the model computes or represents those rules
  inside.
- Conversely, a copy that fails to predict the next answer does not prove that the model ignores
  Sudoku constraints; the model passes a 256-dimensional vector per cell between steps, which can
  encode richer information than the current argmax grid and 9-digit confidences.
- Results apply only to the single frozen official model and training puzzles. If the trace runs on
  CPU (`float32`) rather than CUDA (`bfloat16`), individual wandering trajectories can differ from
  GPU runs, and the run record flags the exact device and precision.
