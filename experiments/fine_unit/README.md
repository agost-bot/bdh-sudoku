# A pair of neurons for a learned output, and weights in fine steps

**Short result.** No training ran here. The experiment tests one way to connect a learned part
to the hand-written search, so that small errors of the learned weights change nothing.

The model computes with whole numbers. A training gives weights with fractions, and the weights
are rounded to whole numbers before they go into the model. A rounded weight can make a sum
wrong by 1, and the hand-written search reads 1 as "on". Here each learned neuron becomes a
**pair** of neurons, and its weights are whole numbers of a small **unit**, 1/512 or 1/65,536.
The readers of a pair get a step: nothing if the sum of the neuron is below half a unit, and
the full output of the rule if it is half a unit or more. The two results:

1. **What a learned output must be.** The three tasks have 31 groups of learned neurons. With
   29 of them as pairs at the same time, each run of the model is the same as the run of the
   hand-written model, round by round: 300 made-up problems for each task, with a Sudoku of
   81 cells, mazes of 16 by 16 cells and formulas of 50 variables. The other two groups are
   the two counts of the Sudoku guess. They are pairs too if one of their readers reads one
   count in the place of two: then each run is the same with all 31 groups as pairs. Two
   rules came out. A neuron that writes a fact and the neuron that writes the copy of the
   fact must both be pairs, or none of them. And a pair keeps the gate of its neuron: an
   output that was a count because of its gate is a count with the pair too.
2. **Sums that are wrong by a known amount.** With the units 512 and 65,536, each sum of a
   neuron with a pair was made wrong by 0.02, 0.30 and 0.45 of the unit, in four ways. In
   each of the 672 cases, 336 at each size, each of the 300 runs is the same as the run of
   the hand-written model. With sums that are wrong by 0.60 of the unit, no run is the same.

The experiment does not show that a training gives sums that are this near to the sums of the
rule. This is the next step. The section "What the experiment does not show" has the other
limits.

## The words

- A **learned part** is a group of neurons whose input weights a training can set. The parts
  are the blocks of `trained.BLOCKS`. In this experiment each of them has its hand-written
  weights.
- The **sum** of a neuron is the sum of the outputs that it reads, each times its weight. The
  input `x` of the neuron is the sum if the sum is above 0, and 0 if not (relu). The **gate**
  of the neuron is a second number, from the memory of the model. The output of the neuron is
  `x` times its gate.
- The **unit** is the number that stands for the weight 1. With the unit 512, the weight 1 is
  the whole number 512, and the smallest change of a weight is 1/512. The numbers of the model
  stay whole numbers.
- A **pair** is two neurons with the same inputs and the same gate. With the sum `Z` and the
  threshold `c`, which is half of the unit, the first neuron has `x = relu(Z - c + 1)` and the
  second has `x = relu(Z - c)`. Each reader takes the first less the second. `Z` is a whole
  number, so the difference of the two `x` is exactly 1 if `Z` is `c` or more, and exactly 0
  if not. The reader gets this step times the gate. A pair adds no round to the model.
  `fine.paired` makes the pairs. The thresholds come from the neuron `on` of the task, which
  is 1 while the task runs. While it is 0, a pair gives nothing.
- A **run** is the model on one problem, until it stops. Two runs are **the same** if the same
  neurons have an output above 0 in each round, and if the two runs stop in the same round
  with the same answer and the same numbers of guesses and of steps back. A pair is one
  neuron in this comparison. The numbers of the outputs can be different in two same runs:
  the script names the groups where they are.
- A **step back**: the search takes back a guess.
- **With each output set to 0 at each rest**: a test of `shared.run`. At each rest of the search
  it sets the output of each neuron to 0. Only the synapses keep facts then.
- The **small** model has a Sudoku of 16 cells, mazes of 3 by 4 cells and formulas of 5
  variables. The **full** model has a Sudoku of 81 cells, mazes of 16 by 16 cells and formulas
  of 50 variables. The search of the small Sudoku takes no guess back on these problems, so
  the full model is the test of the steps back of the Sudoku.

## The problems

`fine.texts` makes the problems. No file of puzzles is read.

- The mazes and the formulas are those of `trained.problems`: some mazes have no way out and
  some formulas have no answer.
- The Sudoku puzzles are those of `trained.problems`, in four kinds in turn: as they are, with
  a quarter of their clues, with one more clue with a random digit, and with both changes.
  These puzzles come from one grid with its rows, columns and digits in a random order, so
  they are less different than their number says.
- The full model has a fifth kind: one puzzle with no solution (`fine.NO_ANSWER`), with its
  rows, columns and digits in a random order. The search of the hand-written model takes back
  58 guesses on this puzzle before it finds that there is no solution. The four other kinds
  have no puzzle with no answer and a step back.

The runs of the hand-written model on the 300 problems of each task:

| Model | Task | Different problems | With an answer | With none | Guesses | Steps back | Runs with a step back | Of these, with no answer |
|---|---|---|---|---|---|---|---|---|
| Small | Sudoku | 266 | 253 | 47 | 771 | 0 | 0 | 0 |
| Small | Maze | 246 | 271 | 29 | 912 | 147 | 76 | 16 |
| Small | Formulas | 273 | 266 | 34 | 1,121 | 57 | 50 | 6 |
| Full | Sudoku | 300 | 183 | 117 | 6,757 | 2,472 | 100 | 60 |
| Full | Maze | 290 | 248 | 52 | 12,739 | 4,131 | 207 | 49 |
| Full | Formulas | 298 | 144 | 156 | 10,915 | 5,698 | 129 | 47 |

## What a learned output must be

`outputs.py` makes groups of learned neurons pairs with the unit 1 and runs the 300 problems.
With the unit 1, the `x` of a pair is 1 where the `x` of the hand-written neuron is 1 or more.
If each run is the same, no reader of these groups needs a larger number from the sum.

The result at the full size (`logs/outputs_full.log`). It is the same with each output set to
0 at each rest.

| Task | Pairs | Runs the same, of 300 | The other runs |
|---|---|---|---|
| Sudoku | each of 13 groups alone: `naked`, `hidden_row`, `hidden_column`, `hidden_box`, `empty_cell`, `no_place`, `sound`, `pair`, `open`, `pick_pair`, `pick_open`, `branch`, `can_branch` | 300 | |
| Sudoku | `elim` and `trail` together | 300 | |
| Sudoku | the 15 groups above at once | 300 | |
| Sudoku | `two_up` alone, and `two_up` and `three_up` together | 0 | 300 with other neurons |
| Sudoku | `three_up` alone | 0 | 274 with a number that does not fit into 64 bits, 26 with other neurons |
| Sudoku | `three_up` and `open` together | 300 | |
| Sudoku | all 17 groups at once, with `open` from one count | 300 | |
| Sudoku | `elim` alone | 201 | 99 with a number that does not fit into 64 bits |
| Sudoku | `trail` alone | 201 | 99 with other neurons |
| Maze | each of 6 groups alone: `option`, `move`, `can_move`, `arrived`, `visit`, `step` | 300 | |
| Maze | the 6 groups at once | 300 | |
| Formulas | each of 6 groups alone: `free`, `force`, `empty`, `sound`, `pick`, `can_branch` | 300 | |
| Formulas | `false` and `trail` together | 300 | |
| Formulas | the 8 groups at once | 300 | |
| Formulas | `false` alone | 196 | 104 with a number that does not fit into 64 bits |
| Formulas | `trail` alone | 194 | 106 with other neurons |

A run with a number that does not fit into 64 bits, or a run with other neurons, shows that
this set of pairs does not work with these weights. It does not show that no other weights
of the readers work.

**The two counts.** `two_up` gives the number of the candidates of a cell less 1, and
`three_up` gives this number less 2. Their reader `open` takes the difference: 1 for a cell
with 2 or more candidates. With the hand-written weights of `open`, the two counts cannot be
pairs. Two other forms work:

- `three_up` and `open` as pairs, and `two_up` as it is.
- `fine.open_from_one_count`: `open` reads `two_up` only. A pair of `two_up` is 1 for a cell
  with 2 or more candidates by itself. The reader `pair` needs no change. With this model, all
  17 groups of the Sudoku are pairs.

No hand-written neuron reads the two counts: their readers are learned neurons, so a training
can find such a form.

**A fact and its copy.** `elim` writes into the memory that a candidate is removed, and `trail`
writes a copy on the level of the search. When the search takes back a guess, an eraser takes
the number of the copy out of the memory. In the hand-written model the two write the same
number, up to 17 in these runs: the number of the causes of the removal. As pairs they both
write 1. If one of the two is a pair and the other is not, the two numbers are different, and
a rest stays in the memory or too much is taken out. `false` and `trail` of the formulas are
the same case. In the maze, `visit` and `step` both give 1 in the hand-written model, and each
of them can be a pair alone.

**Other numbers in same runs.** With all groups as pairs, these groups have other numbers than
in the hand-written model, in runs that are the same: the neurons that write a fact (`elim`,
`trail`, `false`), their erasers (`unelim`, `untrail`, `unfalse`), the sum of the writes
(`activity`), and the two counts. Each other group has the same number in each round.

**The gate stays.** The gate of `force` of the formulas counts clauses. Its largest output is 7
in these runs, with the pair too. The gate of each other learned group was 0 or 1 in the same
runs: the largest output of each of them with pairs is 1.

**Readers outside the model.** `shared.maze_events` reads the output of `maze.step` to list the
moves of a run. With a unit above 1, the first neuron of a pair gives a large number, and
this reader then gives errors. `fine.Kernel` gives each pair as one neuron, and the reader is
right with it. A check of a trained maze needs this kernel. No other learned group is read
from outside the model, and no learned neuron is the key of a synapse.

At the small size (`logs/outputs_small.log`) the results are the same, with these differences.
The small Sudoku has no step back, so `elim` alone and `trail` alone give 300 same runs there.
`false` alone and `trail` alone of the formulas give 290 same runs each.

## Sums that are wrong by a known amount

`errors.py` makes learned neurons pairs with a unit of 512 or 65,536. Each weight to such a
neuron is the hand-written weight times the unit, as a trained weight in steps of 1/unit is.
Then it makes each sum wrong by a share of the unit, and it runs the 300 problems.

The four kinds of error:

- **Too large**: the sum of each neuron with a pair is too large by the share, in each round.
- **Too small**: the sum is too small by the share.
- **Random signs**: the sum is too large for a random half of the neurons and too small for
  the other neurons.
- **Random weights**: the weights from the neurons that the part can read have random errors,
  also a weight that the hand-written rule does not have. A random half of these weights is
  too large and the other half is too small. The errors are so large that the sum of a neuron
  is too large by the share in one state of the neurons that it reads, and too small by the
  share in another state. In most states it is wrong by less. This kind has errors that
  change with the state. The first three kinds have the largest error in each round.

The sets of neurons with pairs:

- **Border**: the groups that a hand-written neuron reads. The other learned neurons keep whole
  numbers.
- **Each**: each learned group but the two counts of the Sudoku. A learned neuron that reads
  another learned neuron reads a pair then.
- **Each and the counts**, for the Sudoku: all 17 groups, with `open` from one count.

A case is one task, one set, one unit, one share, one kind, with each output set to 0 at each
rest or without it. The three tasks have 7 sets together. For each size this gives 336 cases
with a share of 0.02, 0.30 or 0.45, and 56 cases with a share of 0.60, for the kinds "too
large" and "too small".

| Model | Cases with a share below one half | Cases where each of the 300 runs is the same |
|---|---|---|
| Small (`logs/errors_small.log`) | 336 | 336 |
| Full (`logs/errors_full.log`) | 336 | the run is not finished |

| Model | Cases with the share 0.60 | Cases where no run of the 300 is the same |
|---|---|---|
| Small | 56 | 56 |
| Full | 56 | the run is not finished |

The threshold of a pair is one half of the unit. A sum of 0 with 0.45 of the unit more stays
below it, and a sum of 1 unit with 0.45 less stays above it. With 0.60, a sum of 0 goes above
the threshold, or a sum of 1 unit goes below it. The cases with 0.60 show that the comparison
finds a wrong run: each of their runs has other neurons than the run of the hand-written
model.

The same pairs with the unit 1 and no error, and with the units 512 and 65,536 and no error,
also give 300 same runs in each case. These 42 cases for each size are not in the counts of the
tables.

In the cases with a share below one half, the groups with other numbers than in the
hand-written model are those of the list above: the neurons that write a fact, their erasers,
`activity`, and the two counts in the set with the counts.

Each weight of the models with the unit 65,536 fits into 32 bits, and each sum of their runs
fits into 64 bits: the C program of the runs checks both.

## What the experiment does not show

- **No training.** Each weight is the hand-written weight, with an error of a known size.
  The experiment shows what size of error does no harm. It does not show that a training
  gives errors of this size in each state of a search.
- **The form of the two counts is not trained.** The model with `open` from one count is
  written by hand here. That a training finds it is not shown.
- **Errors that change with the state.** A trained part can be wrong by different amounts in
  different states. Only the kind "random weights" has this, and its errors are below the
  share in most states. How large they are in the states of these runs was not measured.
- **One layer.** Each learned neuron has the weights of one layer here. A learned part with a
  layer of neurons of its own between its inputs and its outputs is not tested: there the
  errors of the first layer go into the second layer, unless the neurons of the first layer
  are pairs too.
- **A fact and its copy can differ after a training.** Here the two neurons have the same
  error or errors below the threshold, so both write or none. Two trained neurons can be on
  different sides of their thresholds in a state, and then one writes and the other does not.
- **What the comparison does not see.** It compares which neurons have an output in each
  round, and the end of the run. It does not compare the numbers in the synapses, and it
  names the groups with other outputs but does not judge them. It compares with the
  hand-written model: no second program checks that the answer of that model is right.
- **Made-up problems.** No puzzle of `data/train.csv` and no puzzle of the test set ran. The
  small Sudoku has no step back. The puzzles with no answer and a step back of the full
  Sudoku are 60 forms of one puzzle.
- **More neurons.** A pair is one more neuron for each learned neuron. The full model has
  21,145 neurons. With a pair for each learned neuron it has 5,915 more for the Sudoku, 2,562
  more for the maze and 642 more for the formulas. The time of a run was not measured.

## The files

- `src/bdh_sudoku/backtracking/fine.py`: the pairs, the kernel for a model with pairs, the
  models and the problems of the experiment, the errors, and the comparison of two runs.
- `outputs.py`: the list of the learned outputs. `logs/outputs_small.log` and
  `logs/outputs_full.log` have its output.
- `errors.py`: the runs with wrong sums. `logs/errors_small.log` and `logs/errors_full.log`
  have its output.
- `tests/test_fine.py`: the tests.

The commands, from the root of the repository:

    python experiments/fine_unit/outputs.py size=small problems=300
    python experiments/fine_unit/outputs.py size=full problems=300
    python experiments/fine_unit/errors.py size=small problems=300
    python experiments/fine_unit/errors.py size=full problems=300
