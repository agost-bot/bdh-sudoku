# A pair of neurons for a learned output, and weights in fine steps

**Short result.** The experiment tests one way to connect a learned part to the hand-written
search, so that small errors of the learned weights change nothing. Its first part has no
training: the results 1 to 3. Its second part trains with it: the results 4 and 5.

The model computes with whole numbers. A training gives weights with fractions, and the weights
are rounded to whole numbers before they go into the model. A rounded weight can make a sum
wrong by 1, and the hand-written search reads 1 as "on". Here each learned neuron becomes a
**pair** of neurons, and its weights are whole numbers of a small **step**: 1/512 or 1/65,536
of the weight 1. The weight 1 is the **unit**: 512 or 65,536 steps. The readers of a pair get
a step times the gate of the neuron: nothing if the sum of the neuron is below half a unit,
and the gate if it is half a unit or more. The results:

1. **What a learned output must be.** The three tasks have 31 groups of learned neurons. The
   pairs are those of one task at a time. With each learned group of a task as a pair at once,
   but the two counts of the Sudoku guess, each run of the model is the same as the run of
   the hand-written model, round by round: 15 groups of the Sudoku, the 6 of the maze and the
   8 of the formulas, on 300 made-up problems for each task, with a Sudoku of 81 cells, mazes
   of 16 by 16 cells and formulas of 50 variables. The two counts are pairs too if one of
   their readers reads one count in the place of two: then each run is the same with all 17
   groups of the Sudoku as pairs. Two rules came out. A neuron that writes a fact and the
   neuron that writes the copy of the fact must write the same number: where they write a
   count, both are pairs or none. And a pair keeps the gate of its neuron: an output that was
   a count because of its gate is a count with the pair too.
2. **Sums that are wrong by a known amount.** With the units 512 and 65,536, each sum of a
   neuron with a pair was made wrong by 0.02, 0.30 and 0.45 of the unit in each round, in
   three ways. In each of these 504 cases, 252 at each size, each of the 300 runs is the same
   as the run of the hand-written model. With sums that are wrong by 0.60 of the unit in each
   round, no run is the same. A fourth way, random errors of the weights, changed no run in
   168 cases, but it is a weak test: the sums of most parts were wrong by much less than its
   limit.
3. **What this asks of a training.** If the sum of a neuron is wrong by less than half a
   unit, its pair gives the right step. A larger error can give the wrong step. The error of
   a sum is the sum of the errors of the weights, each times the output of its source. In
   these runs, with each learned group as a pair, the outputs that a neuron of the full model
   reads in one round add up to as much as 731. So a rounding of each weight to a step of
   1/512 can make a sum wrong by 0.71 of the unit in the worst case, and a rounding to a
   step of 1/65,536 by 0.006. This is the error of the rounding alone, for these problems.
   And a weight from a neuron that counts has its error times the count: errors that are
   small enough for 300 problems gave a wrong answer on another problem.
4. **Trainings with the last weights in fine steps.** A training ends with whole numbers, one
   set of weights after the other, and it stops if the model is then wrong in more than one
   tenth of its examples. Here the
   weights of the last set stay fractions, in steps of 1/65,536, and their neurons are pairs.
   Two parts of the model were trained at the small sizes: `writes` of the Sudoku and `moves`
   of the maze. Before, each had its own share of **resting**, a setting of the training.
   A comparison with a rule that was fixed before the run, on 12 new seeds for each part,
   has this result: with the share 0.02, a training gives a model that passes each check in
   12 of 12 trainings of the Sudoku and in 9 of 12 of the maze. The rule asks for 10 and 9.
   With no resting the counts are 11 and 5. The whole numbers of the same trainings alone
   pass in 4 and 8 trainings with the share 0.02. For the Sudoku, the difference is in the
   checks of the examples: a control with rounded weights is wrong in most examples of its
   lesson, and with the share 0.02 it is right in each run of the checks. A model of the
   maze in fine steps often
   has more neurons in use than the model has places. A function that takes neurons out of
   use, by the examples of the lesson alone, made 13 of 16 such models fit. 5 of these 13
   were then wrong for inputs that no lesson has, and the checks found them.
5. **The full size.** The two chains then ran at the sizes of the model with the share 0.02,
   each with a rule that was fixed before its run. The maze of 16 by 16 cells has the 12
   seeds of the comparison. The script trains each seed again at the small size, and it puts
   the weights into the larger grid: 9 of 12 give a model that passes, the count of the
   small size, and the rule asks for 9. The Sudoku of 81 cells failed its rule. Its first
   two trainings stopped at the **stop check** of a training, which ends a training that is
   wrong in more than one tenth of its examples at a fixed step. They stopped with a smaller
   share of resting too. With the stop check off, each of 4 trainings gives a model that
   passes, with each of the two shares. 7 of these 8 trainings end with right whole numbers,
   and one needs the fine steps for its examples. The count that the stop check reads is
   above its limit in more than half of the 287 checks before it, in each of 12 trainings
   that end right. The runs with no stop check came after the failure, on seeds that were
   read before: they are no fair measure.

The comparison is at the small sizes, and the maze is at the limit of its rule at both
sizes. The Sudoku at the full size has 12 runs of a training, of 4 seeds that were read
before: 4 stopped at the stop check, and 8 ran to their end. They are 8 different
trainings: each run that stopped has the seed and the share of a run with no stop check,
and the same checks to the step of the stop. The section "What the experiment does not
show" has the limits.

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
  stay whole numbers. A **step** is this smallest change. A share "of the unit" is a share of
  the weight 1: with the unit 65,536, half a unit is 32,768 steps, and 0.45 of the unit is
  29,491 steps.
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
If each run is the same, no reader of these groups needs a larger number from the sum in
these runs.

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
  17 groups of the Sudoku are pairs. The pairs come after this change: the function refuses a
  model with pairs.

No hand-written neuron reads the two counts: their readers are learned neurons, so the
weights that a training sets can have such a form. That a training finds it is not shown.

**A fact and its copy.** `elim` writes into the memory that a candidate is removed, and `trail`
writes a copy on the level of the search. When the search takes back a guess, an eraser takes
the number of the copy out of the memory. The rule is that the two write the same number. In
the hand-written model they do, up to 17 in these runs: the number of the causes of the
removal. As pairs they both write 1. If one of the two is a pair and the other is not, the two
numbers are different, and a rest stays in the memory or too much is taken out. `false` and
`trail` of the formulas are the same case. In the maze, `visit` and `step` both give 1 in the
hand-written model, and each of them can be a pair alone.

**Other numbers in same runs.** With all groups as pairs, these groups have other numbers than
in the hand-written model, in runs that are the same: the neurons that write a fact (`elim`,
`trail`, `false`), their erasers (`unelim`, `untrail`, `unfalse`), the sum of the writes
(`activity`), and the two counts. Each other group has the same number in each round.

**The gate stays.** The gate of `force` of the formulas counts clauses. Its largest output is 7
in these runs, with the pair too. In the runs that are the same, each other learned group as a
pair has a largest output of 1, with one exception: `false` of the formulas as a pair without
`trail` gives up to 3.

**Readers outside the model.** `shared.maze_events` reads the output of `maze.step` to list the
moves of a run. With a unit above 1, the first neuron of a pair gives a large number, and
this reader then gives errors. `fine.Kernel` gives each pair as one neuron, and the reader is
right with it. A check of a trained maze needs this kernel. No other learned group is read
from outside the model, and no learned neuron is the key of a synapse.

At the small size (`logs/outputs_small.log`) the results are the same, with these differences.
The small Sudoku has no step back, so `elim` alone and `trail` alone give 300 same runs there.
`false` alone and `trail` alone of the formulas give 290 same runs each. Of the runs with
`three_up` alone, 192 have a number that does not fit into 64 bits and 108 have other neurons.
With each output set to 0 at each rest, these counts are 206 and 94.

## Sums that are wrong by a known amount

`errors.py` makes learned neurons pairs with a unit of 512 or 65,536. Each weight to such a
neuron is the hand-written weight times the unit, as a trained weight in steps of 1/unit is.
Then it makes each sum wrong by a share of the unit, and it runs the 300 problems. An error
is a whole number of steps: the share times the unit, with the fraction cut. For the unit 512
the shares 0.02, 0.30, 0.45 and 0.60 are 10, 153, 230 and 307 steps.

Three kinds of error have their full size in each round in which the task runs (the neuron
`on` of the task is 1):

- **Too large**: the sum of each neuron with a pair is too large by the share.
- **Too small**: the sum is too small by the share.
- **Random signs**: the sum is too large for a random part of the neurons, about a half, and
  too small for the other neurons.

The fourth kind has errors that change with the state of the search:

- **Random weights**: the weights from the neurons that the part can read have random
  errors, also a weight that the hand-written rule does not have. For each neuron, a random
  half of these weights can be too large and the other half can be too small. Where the
  limit is small for the number of the weights, most of them have no error: with the unit
  512 and the limit 0.02, a neuron of the part `writes` of the small Sudoku has 10 weights
  that are too large by one step, 10 that are too small by one step, and 492 with no
  error. Here the share is a limit and not the error of a run. The errors are
  so small that no sum is wrong by more than the share with the largest output that each
  source has in the 300 runs of the hand-written model. The script measures the largest
  error that a sum of each part has in the runs (`fine.reached`).

The sets of neurons with pairs:

- **Border**: the groups of the learned parts that are not an inner part of a chain of learned
  parts (`inner.SHARED_CHAINS`). Hand-written neurons read most of these groups. The other
  learned neurons keep whole numbers.
- **Each**: each learned group but the two counts of the Sudoku. A learned neuron that reads
  another learned neuron reads a pair then. The readers of the two counts read whole numbers.
- **Each and the counts**, for the Sudoku: all 17 groups, with `open` from one count.

A case is one task, one set, one unit, one share, one kind, with each output set to 0 at each
rest or without it. The three tasks have 7 sets together. For each size this gives 252 cases
of the first three kinds and 84 cases of the kind "random weights", with a share of 0.02, 0.30
or 0.45, and 56 cases with a share of 0.60, for the kinds "too large" and "too small".

| Model | Kinds | Share | Cases | Cases where each of the 300 runs is the same | Cases where no run is the same |
|---|---|---|---|---|---|
| Small | too large, too small, random signs | 0.02, 0.30, 0.45 | 252 | 252 | |
| Small | random weights | limit 0.02, 0.30, 0.45 | 84 | 84 | |
| Small | too large, too small | 0.60 | 56 | | 56 |
| Full | too large, too small, random signs | 0.02, 0.30, 0.45 | 252 | 252 | |
| Full | random weights | limit 0.02, 0.30, 0.45 | 84 | 84 | |
| Full | too large, too small | 0.60 | 56 | | 56 |

The threshold of a pair is one half of the unit. A sum of 0 with 0.45 of the unit more stays
below it, and a sum of 1 unit with 0.45 less stays above it. With 0.60, a sum of 0 goes above
the threshold, or a sum of 1 unit goes below it. The cases with 0.60 show that the comparison
finds a wrong run for these two kinds: each of their runs has other neurons than the run of
the hand-written model. An error above one half does not change each run by a rule: on a
neuron with a closed gate, or with a sum far below 0, it does nothing.

The same pairs with the unit 1 and no error, and with the units 512 and 65,536 and no error,
also give 300 same runs in each case. These 42 cases for each size are not in the table.

Over the cases with a share below one half and the cases with no error of a set together, the
groups with other numbers than in the hand-written model are those of the list above: the
neurons that write a fact, their erasers, `activity`, and the two counts in the set with the
counts.

Each weight of the models with the unit 65,536 fits into 32 bits, and each sum of their runs
fits into 64 bits: the C program of the runs checks both.

### The kind "random weights" is a weak test

The largest error that a sum of a part has in the 300 runs, as a share of the unit, for the
limit 0.45 and the unit 65,536, with each learned group as a pair (the last set of each task),
without the test of the memory:

| Model | Task | Smallest of the parts | Largest of the parts | One part |
|---|---|---|---|---|
| Small | Sudoku | 0.031 | 0.386 | `writes` 0.064 |
| Small | Maze | 0.035 | 0.386 | `move` 0.115 |
| Small | Formulas | 0.162 | 0.450 | `writes` 0.162 |
| Full | Sudoku | 0.003 | 0.206 | `writes` 0.021 |
| Full | Maze | 0.002 | 0.099 | `move` 0.007 |
| Full | Formulas | 0.047 | 0.355 | `writes` 0.054 |

The last column has the part `writes` of the Sudoku and of the formulas, which writes the
facts, and the part `move` of the maze, which chooses the move.

With the limit 0.02 the errors are smaller still. In 2 of the 84 cases of the full model, the
largest error of each part is below 0.0005 of the unit: the maze with the set "border", the
unit 65,536 and the limit 0.02, with the test of the memory and without it. These two cases
test almost nothing.

The limit takes each source at its largest output at the same time. For a part with many
sources, the states of a search are far from this: most sources are off in a round. A part
with a few sources comes near the limit. So the test of the threshold is the first three
kinds, and this kind shows only that errors of this form, which change with the state, change
no run while they stay small.

### Errors that are right for the sample only

The limit of the kind "random weights" holds for the 300 problems: it uses their largest
outputs. `force` of the formulas counts clauses, and it gives 3 at most in the 300 small
formulas. The formula with the clause "not 2" eight times gives 8. With the errors of the
case of the unit 512 and the limit 0.45, a sum of the part `writes` is wrong by 0.70 of the
unit on this formula, and the run is another one (the test
`test_errors_for_some_problems_are_larger_on_another_problem`). The same formula with the
clause two times runs as before.

A wrong answer comes from the same cause. With the pairs of the set "border" and the same
unit and limit, each of the 300 runs is the same. The formula with the clause "not 5" six
times and the clause "4 or 5" has an answer: 4 is true and 5 is false. The hand-written model
finds it. The model with the errors says that the formula has no answer.

So a weight from a neuron that counts must be right for the largest count of any problem,
and not for the counts of some examples.

## The size of the unit

The error of a sum is the sum of the errors of the weights, each times the output of its
source. `errors.py` prints, for each learned part, the largest sum of the outputs that a
neuron of the part reads in one round, in the model with the pairs of the set and the unit 1.
If each weight is wrong by half a step of 1/unit at most, as after a rounding, then a sum is
wrong by this number times half a step at most. This is the error that the rounding adds for
these outputs. An error that the weights have before the rounding comes on top, and so does a
larger output in another problem or of another learned part.

The full model with each learned group as a pair, without the test of the memory:

| Task | Part | Largest sum of the outputs in a round | Worst error of a sum, steps of 1/512 | Steps of 1/65,536 |
|---|---|---|---|---|
| Sudoku | `naked` | 729 | 0.712 | 0.005562 |
| Sudoku | `hidden` | 729 | 0.712 | 0.005562 |
| Sudoku | `empty_cell` | 730 | 0.713 | 0.005569 |
| Sudoku | `no_place` | 730 | 0.713 | 0.005569 |
| Sudoku | `sound` | 325 | 0.317 | 0.002480 |
| Sudoku | `counters` | 730 | 0.713 | 0.005569 |
| Sudoku | `kinds` | 162 | 0.158 | 0.001236 |
| Sudoku | `pick_pair` | 24 | 0.023 | 0.000183 |
| Sudoku | `pick_open` | 81 | 0.079 | 0.000618 |
| Sudoku | `branch` | 731 | 0.714 | 0.005577 |
| Sudoku | `can_branch` | 1 | 0.001 | 0.000008 |
| Sudoku | `writes` | 324 | 0.316 | 0.002472 |
| Maze | `option` | 251 | 0.245 | 0.001915 |
| Maze | `move` | 4 | 0.004 | 0.000031 |
| Maze | `can_move` | 1 | 0.001 | 0.000008 |
| Maze | `arrived` | 1 | 0.001 | 0.000008 |
| Maze | `enters` | 1 | 0.001 | 0.000008 |
| Formulas | `free` | 101 | 0.099 | 0.000771 |
| Formulas | `force` | 50 | 0.049 | 0.000381 |
| Formulas | `empty` | 263 | 0.257 | 0.002007 |
| Formulas | `sound` | 74 | 0.072 | 0.000565 |
| Formulas | `pick` | 50 | 0.049 | 0.000381 |
| Formulas | `can_branch` | 1 | 0.001 | 0.000008 |
| Formulas | `writes` | 43 | 0.042 | 0.000328 |

A worst error above 0.5 is above the threshold of a pair. The worst case needs each error at
half a step and with the sign that adds up. Errors with random signs cancel for the most
part. No case of this experiment has rounded weights: the table is a calculation from the
measured sums.

With the two counts of the Sudoku as whole numbers (the set "each"), the part `kinds` reads
the counts and not their pairs: its largest sum is 1,215 then. With the test of the memory,
the largest sum of the part `writes` of the Sudoku is 366.

## Trainings with the last weights in fine steps

This part trains. `trainings.py` runs the training of a seed and checks its models: the text
at the head of that file has each detail. `compare.sh` has the comparison and its rule, and
`compare.py` counts the result from the logs.

### The words of this part

- A **chain** is a set of blocks of the model that learn together in one training. This part
  has two chains, each at the small sizes: `writes` of a Sudoku of 16 cells, and `moves` of a
  maze of 3 rows and 4 columns. `writes` writes the candidates that leave, and the copies for
  a step back. `moves` says into which cells the search of a maze can go. Each learns from
  2,000 problems and their answers: no search program gives a target. For the Sudoku, the
  count that gives the targets also reads the answers of 2,000 more puzzles.
- The **lesson** of a training has its examples: states with the outputs that the answers
  ask for. A lesson has about 300,000 examples. For the Sudoku they are 200,000 random
  states, 100,000 states with few candidates and 1,024 made states. For the maze they are
  the states of the ways of its 2,000 mazes and 300,000 random states.
- The **test** has about 61,000 examples, made in the same way with 400 other problems and
  60,000 random states. A test is not all new. In the trainings of the comparison whose log
  has this count, 16% to 17% of the examples of a test of the Sudoku have the inputs of an
  example of the lesson, and 97% to 98% of those of the maze: the small maze has 53,248
  inputs in all.
- A **seed** is the number that fixes the problems of a training and its random first
  weights.
- The model has a fixed number of inner neurons of each kind: its **places**. A training has
  more neurons than places. After the training, the neurons in use must fit into the places.
- **Stages.** A training ends with whole numbers. It does this for one set of weights after
  the other: it pulls the weights of the set to whole numbers, rounds them, and goes on. A
  set is a stage. The training stops if the model is wrong in more than one tenth of the
  examples of its lesson after a stage. A training that ends can be wrong in some examples:
  then its whole numbers are not **exact**. The
  **last stage** is the block `writes` for the chain `writes`, and the input weights of the
  inner block `move` for the chain `moves`.
- **Resting.** In the first part of a training, each inner neuron is off in a share of the
  examples. The training then makes copies of a neuron, and not neurons that do one work in
  parts with fractions. The share is a setting of a chain. Before this part, the chain of the
  maze had the share 0.1, and the chain of the Sudoku had no resting.

### The question

Two things stood in the way of one setting for both chains. The first is the whole numbers
of the last stage: in the logs of `../removal_from_count`, 9 of 21 trainings of `writes`
stopped there. The second is the share of resting: the maze needs some, and the section "The
earlier seeds" has what each share did to each chain.

The question: if the weights of the last stage stay fractions, does one share of resting give
a right model for both chains?

### The models of a training

A training calls a function before each stage, with a copy of its weights. The script keeps
the copy of the last stage: each other weight of the chain is a whole number there. It makes
these models of one training:

- `whole`: the whole numbers that the training ends with, if it gives some.
- `fine`: the weights of the last stage in steps of 1/65,536, and each neuron of that stage as
  a pair.
- `rounded`: a control for the fractions. It is the copy with each weight of the last stage
  as the nearest whole number, and then the same steps as for `fine`. The rounding is
  before the inner neurons with the same input weights are joined, so it is not the model
  `fine` with rounded weights: two such neurons with 0.375 each for a reader give 0 here,
  and the nearest whole number of their joined weight, 0.75, is 1. It is also not the model
  `whole`: a training pulls its weights before it rounds them.
- `simple`, only if the model `fine` has more inner neurons in use than the model has places:
  the model `fine` with fewer neurons in use (`fine.simpler`). The function reads the inputs
  of the lesson and no target. It has three changes:
  1. A **silent** neuron gives 0 in each example of the lesson. It gets input weights of 0.
  2. A **spare** neuron has an output that is a sum of the outputs of other neurons of its
     kind, each times a number, in each example of the lesson. Its output weights go to
     these neurons.
  3. If the neurons then still do not fit, the **weak** neuron leaves: the one with the
     smallest part in the sums of its readers. This goes on, one neuron at a time, while each
     reader keeps its output in each example of the lesson, with its sum 0.1 of the unit or
     more from its threshold.

### The checks of a model

A model **passes** with each of these:

1. It fits into the places of the model.
2. No example of the lesson and of the test is wrong: no sum of a neuron with a target is
   wrong by half a unit or more. The largest error is below 0.4 of the unit. For the maze,
   whose pairs are inner neurons, no sum of a pair comes nearer than 0.1 of the unit to its
   threshold.
3. For the maze: the same for each input of the chain. These are 53,248 inputs: the search
   is in no cell or in one of the 12 cells, with each set of free cells.
4. The model runs on 300 made-up problems, some with no answer, and each run stops with the
   verdict of the hand-written model. No sum of a pair comes nearer than 0.1 of the unit to
   its threshold in these runs.
5. The check by runs of the training script of the task is good: 2,000 puzzles for the
   Sudoku, and 200 mazes and the made-up mazes with a way for the maze.
6. For the Sudoku: each of the 288 full grids, and each of them with one empty cell, runs to
   its full grid: 4,896 puzzles.

The model `simple` must also give the outputs of the model `fine` in each example of the
lesson. These limits were fixed before the first run of a training of this part. The checks
are examples and runs: they are no proof.

### The model that a training gives

A training gives one model, by a rule that reads the lesson only: no example of the test, no
input outside the lesson, and no run.

1. `whole`, if the training ends with whole numbers that fit and that are right in each
   example of its lesson.
2. If not, `fine`, if it fits.
3. If not, `simple`, if it fits.
4. If not, no model.

A training is **passed** if this model passes each check. The same rule from its step 2 gives
the model of a training with **fine steps only**: it does not use the whole numbers of the
last stage.

### The comparison

The rule was written before the run, at the head of `compare.sh`. It has two shares of
resting, 0.0 and 0.02, and 12 seeds for each chain: 600, 620, ... 820 for the Sudoku and
1200, 1220, ... 1420 for the maze. No earlier training of the same task in the repository
has one of these seeds, and no choice of the method read them. One of them, 1400 of the
maze, was the seed of a second training of the Sudoku in the notes of
`../removal_from_count`. One training for each
seed and share: 48 trainings, each run one time. A share **serves** both chains if 10 or
more of the 12 trainings of the Sudoku and 9 or more of the 12 trainings of the maze are
passed. If both shares serve, the result is the share 0.0. A training with no line in its
log, and each training of a job that fails, is not passed.

| Share of resting | Sudoku: passed of 12 | Maze: passed of 12 | Serves both chains |
|---|---|---|---|
| 0.0 | 11 | 5 | no |
| 0.02 | 12 | 9 | yes |

**The result is the share 0.02.** The maze is at the limit of the rule: with one passed
training less, no share serves. Each of the 6 jobs ended with the exit status 0, and each of
the 48 trainings has its line. The hand-written model passes its checks for each seed.

The next table has no rule. It counts the trainings in which a model passes: each model
alone, and the two rules of the section before.

| Share | Chain | `whole` | `fine` | `simple` | `rounded` | Fine steps only | The model of the rule |
|---|---|---|---|---|---|---|---|
| 0.0 | Sudoku | 5 | 11 | 0 | 5 | 11 | 11 |
| 0.0 | maze | 2 | 2 | 3 | 2 | 5 | 5 |
| 0.02 | Sudoku | 4 | 12 | 0 | 4 | 12 | 12 |
| 0.02 | maze | 8 | 4 | 5 | 8 | 9 | 9 |

- **The Sudoku needs the fractions for the checks of the examples.** 15 of its 24 trainings
  stopped in the last stage, 7 with no resting and 8 with the share 0.02: they gave no whole
  numbers. The model `fine` of each of the 24 trainings fits and is right in each example,
  and 23 pass. The model `rounded` of each of the 15 is wrong in 190,691 to 264,820 of the
  301,024 examples of its lesson.
- **The runs do not show that the Sudoku needs the fractions.** 11 of these 15 models
  `rounded` are right in each run of the checks 4 to 6: the 8 with the share 0.02, and 3 of
  the 7 with no resting. The check of the examples counts a sum that is wrong by half a
  unit or more, also where the pair gives the right step.
- **The maze needs the resting.** With whole numbers alone, 2 trainings pass with no resting
  and 8 with the share 0.02.
- **The fine steps with `fine.simpler` add 4 trainings of the maze**, 3 with no resting and 1
  with the share 0.02: each of the 4 passes with the model `simple`. The runs do not say
  what the fractions alone add there. For the seeds 1220 and 1340 the model `rounded` fits
  and is wrong in most examples of its lesson. For the seeds 1200 and 1260 it is right in
  each example and each input, and it does not fit: no run made a rounded model smaller.
- **Fine steps only** have the counts of the rule in each row. At the share 0.02 they serve
  both chains with no use of the whole numbers of the last stage.
- **The model of the rule** at the share 0.02: for the Sudoku `whole` in 4 trainings and
  `fine` in 8; for the maze `whole` in 8, `simple` in 1 and no model in 3.

### The trainings that are not passed

- **Sudoku, no resting, the seed 780.** The training stopped in the last stage. Its model
  `fine` is right in each example and in each run. Its largest error of a sum is 0.43 of the
  unit, and the limit is 0.4.
- **Maze, the share 0.02, three seeds.** The training of the seed 1220 stopped in the second
  of its three stages: it has no model. The models `fine` of the seeds 1280 and 1360 have 73
  and 95 neurons of the kind `option` in use for 48 places, and 54 and 53 after
  `fine.simpler`: they do not fit. The whole numbers of the seed 1360 fit, and they are wrong
  in 20,171 examples of the lesson.
- **Maze, no resting, seven seeds.** The training of the seed 1240 stopped in the first
  stage. The model of the seed 1420 does not fit: 50 neurons of the kind `option` are left.
  The five others are in the next section.

### A simple model can be wrong outside its lesson

16 models of the maze in fine steps did not fit: 9 with no resting and 7 with the share 0.02.
`fine.simpler` made 13 of them fit. Each of the 13 gives the outputs of its model `fine` in
each example of its lesson, and it is right in each example of its lesson and of its test. 8
of them pass each check. The 5 others, all with no resting, are wrong in 3,072 or 4,096 of
the 53,248 inputs of the check 3, and in the runs. For 4 of them a number of a run does not
fit into 64 bits. The fifth stops each run with the right verdict, and finds a way in 185
of the 200 mazes of the check 5.

`outside.py` runs each of the 13 models on each input of the chain, next to its model `fine`.
For each of the 5, each input with another output has no position: the search is in no
cell. A run has such inputs, and no example of a lesson has one: a lesson has about 46,000
different inputs of the 53,248. The model with the silent neurons out differs from the
model `fine` in no input, for each of the 13. So the change 2 makes the wrong inputs: a sum
of outputs that holds in each example of the lesson does not hold with no position. The 5
simple models with no spare neuron pass. Of the 8 with spare neurons, 3 pass.

So the change 2 is not safe if the lesson does not have each kind of input. The check 3
found these models, and it can only be there because the small maze has few inputs. A model
of the full size has no such check.

The change 3 took neurons out of 3 models. Two of them still do not fit. The third, the seed
1200 with the share 0.02, fits because of it and passes. The rule names `whole` for this
training, so the change 3 changes no count of the rule: it changes the count of the fine
steps only, from 8 to 9. The change 3 was added after the models of two earlier seeds were
read.

### The earlier seeds

The method of this part was made with other seeds: 400 to 405 for the Sudoku and 30 to 33
for the maze. They first ran on 2026-12-30. `earlier.sh` ran them again after the comparison,
with the code of the comparison and four shares of resting: 40 trainings, each run one time.
This table has no rule, and it is no fair measure: choices read these seeds.

| Share | Chain | Trainings | `whole` | `fine` | `simple` | `rounded` | Fine steps only | The model of the rule |
|---|---|---|---|---|---|---|---|---|
| 0.0 | Sudoku | 6 | 1 | 6 | 0 | 1 | 6 | 6 |
| 0.0 | maze | 4 | 0 | 0 | 3 | 0 | 3 | 3 |
| 0.02 | Sudoku | 6 | 3 | 6 | 0 | 3 | 6 | 6 |
| 0.02 | maze | 4 | 2 | 2 | 1 | 2 | 3 | 4 |
| 0.05 | Sudoku | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.05 | maze | 4 | 3 | 2 | 2 | 3 | 4 | 4 |
| 0.1 | Sudoku | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.1 | maze | 4 | 3 | 0 | 3 | 3 | 3 | 3 |

- **The Sudoku does not train with the share 0.05 or 0.1.** Each of these 12 trainings stops
  in its first part, before the first stage: it has no model. With the shares 0.0 and 0.02,
  each of the 12 trainings is passed. 8 of them stopped in the last stage.
- **With no resting, the whole numbers of the maze pass in none of its 4 trainings.** The
  two trainings of the maze that are not passed, the seed 30 with no resting and the seed 32
  with the share 0.1, stopped in the second of their three stages.
- **The share 0.02 of the comparison came from these seeds.** In their first runs, it was
  the largest of the four shares with which the Sudoku trained. In this table it is the only
  share with each training of both chains passed.
- **The simple models.** 10 models of the maze in fine steps did not fit, and `fine.simpler`
  made each of them fit. Each of the 10 is right in each input of the check 3, also the 8
  with spare neurons. So these seeds did not show what the section before shows. 9 of the 10
  pass. The tenth, the seed 30 with the share 0.02, is right in each example, each input and
  each run: one sum comes to 0.07 of the unit from its threshold, and the limit is 0.1. The
  rule gives the model `whole` of this training, which passes.

## The trainings at the full size

The comparison is at the small sizes. This part has the two chains at the sizes of the
model: a Sudoku of 81 cells, and a maze of 16 rows and 16 columns. `full_maze.sh` and
`full_sudoku.sh` have the runs and their rules. `full.py` counts the result from the logs in
`logs/full`.

### The words of this part

- **The maze trains at the small size.** The chain `moves` has the same weights for each
  cell of a grid, so it learns them with the maze of 3 rows and 4 columns also for the model
  of 16 by 16 cells. The script trains a seed again, with the seed, the lesson and the
  settings of its training of the comparison. It does not read the weights of the
  comparison. The weights of the training then go into the larger grid: each weight between
  two neurons gets the value of the weight of the small grid between two neurons of the same
  kinds, with the same offset between their cells (`inner.widen`). The checks are those of
  the larger model: its 1,024 places for each of the two kinds of inner neurons, a lesson of
  about 344,000 examples and a test of about 69,000 examples of mazes of 16 by 16 cells, and
  runs on such mazes.
- **The Sudoku trains at 81 cells.** The lesson of the chain `writes` has 765,888 states,
  from 15,000 puzzles and their answers. Its test has 285,888 states, from 3,000 other
  puzzles. The model has 4,131 places for the inner neurons of the chain, and a training
  has four neurons for each place: 16,524. A training has 120,000 steps in its first part.
  Its two stages come after them. It takes about 2 hours 30 minutes on the graphics card.
- **The stop check.** Each 250 steps, a training counts the examples of its lesson that are
  wrong, and writes the count to its notes. At some steps it compares such a count with
  a limit: if more than one tenth of the examples is wrong, the training stops. These
  steps are the **stop check** (`give_up` of `inner.learn`). A training that stops before
  its last stage gives no model. A training that stops after its last stage gives no
  whole numbers, and the script makes its models in fine steps from the copy of that
  stage. With the stop check, a training that goes wrong does not run to its end, and a
  next training with other first weights can start sooner. For `writes` at 81 cells, the
  first stop check is at the step 72,000: the cost of the size of the weights has its
  full size from this step on. The two other stop checks are after the two stages, one
  after each.
- **The limit of rounds.** A wrong model can search for a long time, and a round of the
  model of the full size is slow. At the full size, a run of a learned model ends at a
  limit: 20 times the rounds of the longest run of the hand-written model on the 300
  made-up problems of the seed. A run that ends at the limit is not right. So a model
  that passes has no such run.
- **The share 0.00155.** With the share 0.02, about 26 of the 1,280 neurons of a training
  of the small Sudoku rest in an example. At 81 cells the same share is about 330 of
  16,524 neurons. The share 0.00155 is about 26 of 16,524: the number of the small size.

### The rules

Each rule was written before its first run, on 2026-12-31. The two launch scripts have
the rules at their heads. A seed has one training.

- **The maze.** The 12 seeds of the comparison, with the share 0.02. A seed is passed if
  the model of its training passes at 16 by 16 cells, and if it passed in the comparison
  at the small size. The share serves the maze with 9 or more seeds passed.
- **The Sudoku.** The seeds 400, 401, 402 and 403, one after the other. A setting serves
  with 3 or more seeds passed. The run stops after the second seed that is not passed.

The seeds of the Sudoku are not new. They are the seeds of the four trainings of
`../removal_at_81`, with the same lessons and no resting: a seed fixes the puzzles of a
lesson and the random first weights. The method of this experiment was also made with
these seeds at the small size.

### The maze of 16 by 16 cells

**9 of the 12 seeds are passed, and the rule asks for 9.** For each seed, each model has
the result of the small size:

| Size | `whole` | `fine` | `simple` | `rounded` | Fine steps only | The model of the rule |
|---|---|---|---|---|---|---|
| 3 by 4 cells (the comparison) | 8 | 4 | 5 | 8 | 9 | 9 |
| 16 by 16 cells | 8 | 4 | 5 | 8 | 9 | 9 |

- **The trainings are second runs of the trainings of the comparison.** A seed fixes
  the lesson and the random first weights. The two runs were made on one computer, on its
  graphics card: the logs say `device cuda`, and not which card. The logs have three
  numbers of a training. Two are the same in the two logs for each of the 12 seeds: the
  number of the examples of the lesson, and where the training stopped. The third is
  the same for the 11 seeds that have it: the wrong examples of the copies of the
  stages on the lesson. The training of the seed 1220 stopped before its last stage, and
  it has no copy. No log has the weights. So this run is no second draw of 12 trainings.
  It shows what the step to the larger grid does to 12 trainings with the results of the
  comparison.
- **The step to the larger grid changed no result.** The model of the rule is `whole` for
  8 seeds and `simple` for the seed 1340, as at the small size. The seeds 1220, 1280 and
  1360 have no model at each of the two sizes. Each of the 9 models is right in each
  example of the lesson and of the test of the larger model, in each of 300 made-up
  mazes, and in each maze of the check of the script: 200 mazes, and the 236 to 254
  made-up mazes with a way.
- **The test of the larger model is mostly new.** In the 8 trainings whose log has this
  count, 636 to 758 of the about 69,000 examples of a test have the inputs of an example
  of the lesson. At the small size, 97% to 98% do.
- **No check has each input.** The check 3 is for a maze of 16 cells or fewer. The model
  `simple` of the seed 1340 is made from the lesson of the larger model, and the section
  "A simple model can be wrong outside its lesson" has what such a model can do.

### The Sudoku of 81 cells

| Share of resting | Stop check | Run | Seeds that ran | Passed | By the rule |
|---|---|---|---|---|---|
| 0.02 | on | 2026-12-31 | 400, 401 | 0 | does not serve |
| 0.00155 | on | 2027-01-01 | 400, 401 | 0 | does not serve |
| 0.00155 | off | 2027-01-01 | 400 to 403 | 4 | serves |
| 0.02 | off | 2027-01-01 and 02 | 400 to 403 | 4 | serves |

- **With the stop check, no training had a model.** Each of the 4 trainings stopped at the
  step 72,000, with 30.2% and 31.3% of its examples wrong for the share 0.02, and 16.9% and
  15.7% for the share 0.00155. The run with the smaller share came after the first
  failure: it asked if the number of resting neurons was the cause.
- **With no stop check, each of the 8 trainings gives a model that passes.** 7 of them end
  with whole numbers that are right in each state of the lesson and of the test. Their
  models `whole` and `fine` pass each check: 300 of 300 made-up puzzles, and the answer of
  each of 500 puzzles.
- **One training needs the fine steps for its examples.** With the share 0.02, the whole
  numbers of the seed 403 are wrong in 387,148 of the 765,888 states of the lesson and in
  77,283 states of the test. The check of the notes before the last rounding has no wrong
  state. The rule gives the model `fine` of this training. It fits, it is right in each
  state of the lesson and of the test with a largest error of 0.049 of the unit, and it
  passes each check. The control `rounded` of the seed is wrong in 387,148 states of the
  lesson too, and it is right in each run: 300 of 300 made-up puzzles and 500 of 500
  puzzles. As at the small size, the runs do not show that the Sudoku needs the fractions. A
  second training of this seed, on 2027-01-02, has the same results and a largest error of
  0.051 of the unit: the text on the second runs of the full size, below, has its numbers.
- **The runs with no stop check are no fair measure.** They came after the runs with the
  stop check had failed, with a changed method, on seeds whose trainings had been read to
  the step 72,000.

### What the stop check reads

The count of the wrong examples is not steady in the first part of a training. The table
has the count at the step 72,000, as a share of the 765,888 examples. The row with no
resting has the four earlier trainings of `../removal_at_81`, which had the stop check.

| Share of resting | 400 | 401 | 402 | 403 | Above the limit of 10% |
|---|---|---|---|---|---|
| none | 9.6% | 0.5% | 0.1% | 7.0% | 0 of 4 |
| 0.00155 | 16.9% | 15.7% | 11.4% | 0.2% | 3 of 4 |
| 0.02 | 30.2% | 31.3% | 7.9% | 21.0% | 3 of 4 |

The 4 earlier trainings end with right whole numbers, and each of the 8 trainings with
resting and no stop check ends with a model that passes. 6 of these 8 have a count above
the limit at the step 72,000. 4 of the 6 are the seeds 400 and 401, whose trainings with
the stop check stopped there. The 2 others did not run with the stop check.

The notes have 287 counts before the step 72,000, one each 250 steps:

| Share of resting | Counts above the limit, of 287 | Counts with no wrong example |
|---|---|---|
| none | 173, 185, 196, 176 | 10, 18, 5, 14 |
| 0.00155 | 204, 183, 180, 195 | 6, 2, 11, 1 |
| 0.02 | 266, 265, 255, 251 | 0, 0, 0, 0 |

- **One count is one sample.** In each of the 12 trainings, more than half of the counts
  before the stop check are above the limit: 173 to 266 of 287. With no resting or with
  the share 0.00155, the same training also has counts with no wrong example. The count
  at the step 72,000 is one of these numbers.
- **The resting makes the counts higher, and the trainings end right.** With the share
  0.02, no count of the first part has no wrong example: the lowest of the 479 counts of
  a training is 869 to 3,707 examples. The first count with no wrong example is in the
  first stage, where no neuron rests.
- **A training with no stop check is the training that stopped, to the step of the stop.**
  For the seeds 400 and 401 and both shares, the 287 counts and losses before the step
  72,000 are the same in the two notes.

So the trainings of the Sudoku at 81 cells failed at the stop check, and not at their
models. The resting makes the counts of the first part higher, and the stop check reads
one of them. The argument `give_up=0` of `trainings.py` turns the check off for the chain
of the question. It does not repair the check: a training that goes wrong then runs to
its end.

## What the experiment does not show

The trainings of the results 4 and 5:

- **The comparison is at the small sizes.** A Sudoku of 16 cells and a maze of 12 cells.
  Only the comparison has seeds that no choice read.
- **The Sudoku at the full size: 4 seeds that were read before, and a rule that failed
  first.** The runs with no stop check came after the runs with it had failed. They show
  that these 8 trainings give a model that passes. They do not show how often a training
  at 81 cells does.
- **The stop check is off for one chain, and it is not repaired.** With `give_up=0`, a
  training of `writes` that goes wrong runs to its end: about 2 hours 30 minutes at 81
  cells, where the stop check ended a training after about 1 hour 20 minutes. No run has
  a stop check that reads more than one count. The stop check is on in each other
  training of this experiment: the two chains at the small sizes, and the maze at the
  full size. No run shows what these trainings do with no stop check.
- **No run shows that the Sudoku at 81 cells gains from the resting.** With no resting
  and with the stop check, the four seeds gave right whole numbers in `../removal_at_81`.
  With the share 0.02, three of them do, and the fourth has its model in fine steps.
  Three against four trainings is no measured difference. The share 0.02 is there so that
  the two chains have one share.
- **The maze at the full size has no new draw of trainings.** Its 12 trainings are second
  runs of those of the comparison, with the same seeds.
- **Two chains, and the last stage only.** Each other weight of a chain is still a whole
  number. A training that stops before its last stage gives no model: 2 of the 24 trainings
  of the maze.
- **The maze is at the limit of the rule**, with 9 of 12 trainings, at both sizes. The
  rule is a count of 12 trainings for each chain. It does not show how many of 100
  trainings pass.
- **Two shares.** The comparison has the shares 0.0 and 0.02. It does not show that 0.02 is
  the best share. The share 0.02 came from the earlier seeds.
- **What the fractions alone do.** For the Sudoku, most models with rounded weights are
  right in each run of the checks. For the maze, no run made a rounded model smaller. The
  section "The comparison" has both.
- **A test is not all new.** Most examples of a test of the maze have the inputs of an
  example of the lesson. The check 3, with each input, does not have this limit.
- **A simple model can be wrong outside its lesson**: the section with this name. For a
  model of the full size, no check has each input.
- **Numbers that were chosen by hand.** The unit, the limits 0.4 and 0.1 of the checks, the
  limit of the weak neurons, the stage that has fine steps, and the limit of rounds of a
  run at the full size.
- **The earlier seeds were read.** The models, their checks, the rule of the model that a
  training gives, and the function `fine.simpler` were made with the Sudoku seeds 400 to 405
  and 500, 501, and the maze seeds 20, 21 and 30 to 33. Only the comparison is on seeds that
  no choice read. The 8 simple models with spare neurons of the earlier seeds are right in
  each input, and 5 of the 8 of the comparison are wrong.
- **The checks are no proof.** A review built a Sudoku model by hand that passes each check
  and gives a wrong verdict for a puzzle that no check has.

The results 1 to 3:

- **No training.** Each weight is the hand-written weight, with an error of a known size.
  These results show what size of error does no harm.
- **No rounded weights.** A trained weight is rounded to a step of 1/unit. The section "The
  size of the unit" has the worst case of this as a calculation. No run of these results has
  such weights.
- **Values between 0 and 1 inside a learned part.** A pair gives nothing or the gate. A trained
  part with a layer of neurons of its own can use values between: two neurons with 0.4 each
  that add up to 0.8. As pairs, both give nothing. So either the training has the step of
  the pair in its own calculation, or only the last layer of the part gets pairs. The
  hand-written weights of this experiment have no such values.
- **The form of the two counts is not trained.** The model with `open` from one count is
  written by hand here. That a training finds it is not shown.
- **Errors that change with the state.** Only the kind "random weights" has them, and the
  sums of most parts are wrong by much less than its limit.
- **Problems outside the sample.** The limits of the errors and the measured sums are those of
  300 made-up problems for each task. Another problem can give a larger output of a neuron
  that counts.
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
- **The check of a trained part.** `experiments/wide_reads/train.py` checks a trained part
  with `fast.FastKernel`. For a model with pairs it must use `fine.Kernel`: the reader of the
  moves of a maze is wrong without it.
- **More neurons.** A pair is one more neuron for each learned neuron. The full model has
  21,145 neurons. With a pair for each learned neuron it has 5,915 more for the Sudoku, 2,562
  more for the maze and 642 more for the formulas. The time of a run was not measured.

## The files

- `src/bdh_sudoku/backtracking/fine.py`: the pairs, the kernel for a model with pairs, the
  models and the problems of the experiment, the errors, the comparison of two runs, and the
  measurement of the error of a sum in a run.
- `outputs.py`: the list of the learned outputs. `logs/outputs_small.log` and
  `logs/outputs_full.log` have its output.
- `errors.py`: the runs with wrong sums. `logs/errors_small.log` and `logs/errors_full.log`
  have its output.
- `trainings.py`: the training of a seed, its models and their checks.
- `compare.sh`: the 48 trainings of the comparison, with its rule. `logs/comparison` has the
  six logs, and `compare.end` there has the exit status of each job. The comparison ran one
  time, on 2026-12-31, with the code of the commit `fcf1a44`, from a copy of the script with
  other paths. The script makes the folder of new logs, which is its argument, and it
  stops if the folder is there.
- `earlier.sh`: the 40 trainings of the earlier seeds, with the same code. `logs/earlier` has
  the 12 logs, and `earlier.end` there has the exit status of each job. The logs are the run
  of 2026-12-31, after the comparison, from a copy of the script with other paths.
- `compare.py`: the counts of the two sets of logs, and the result of the comparison. With
  a folder as its second argument, it counts the logs of that folder.
- `outside.py`: the inputs for which a simple model of the maze differs from its model in
  fine steps. `logs/outside_0.0.log` and `logs/outside_0.02.log` have its output. It reads
  the tables that `compare.sh` keeps next to its logs: 38 MB, which are not in the
  repository. With `logs=<folder>` it reads the logs and the tables of a new run.
- **The code after the comparison.** A review changed the module and the training script
  after the run: a made-up puzzle with a clue in each cell, one neuron alone in its pool
  in `fine.simpler`, the count `outputs` of `fine.simpler` for the pairs with a target, a
  check of the argument `rest`, and the name of a folder with the sign `=` as an argument.
  No training ran again. With the code of the branch,
  `fine.simpler` gives the numbers of the logs for each of the 26 simple models of the two
  sets of logs, from the kept tables: `outside.py` checks this for the 13 of its logs, and
  the others came from a script that is not in the repository. The four logs with no
  training are the same, line by line, with the code of the commit `fcf1a44`. Of the
  functions that their scripts call, only `fine.texts` changed after it, and it gives the
  same problems for the seeds of each log.
- `full_maze.sh` and `full_sudoku.sh`: the runs of the full size, with their rules.
  `logs/full` has their logs: the folder `maze` with the 12 logs of the maze, and a folder
  for each of the four sets of the Sudoku, with the log and the notes of each seed. The
  file `maze.end` or `sudoku.end` of a folder has the exit status of each job. A script
  makes the folder of new logs, which is its first argument, and it stops if the folder is
  there. The kept trainings of a set of the Sudoku are 1.6 GB, which are not in the
  repository.
- `full.py`: the counts of these logs by the two rules, and the counts of the notes. With
  a folder as its argument, it counts the logs of that folder.
- **The code of the runs of the full size.** The runs were made from copies of the two
  scripts with other paths. The maze ran with the code of the commit `b1c46d1`, and the
  two sets of the Sudoku with the stop check with that of the commit `ab976c5`. The two
  sets with no stop check ran with the code of the commit `b1c46d1`, before `trainings.py`
  had the argument `give_up`. A wrapper of a few lines, which is not in the repository,
  gave the chain the share 0 and printed the first line of these logs. The argument and
  the two scripts came with the commit `d32e3bd`.
- **The second runs of the full size.** `logs/full/again` has runs of 2027-01-02 with the
  two scripts themselves. A second run of a seed is no new draw. `full.py` compares each
  log with the log of the first run of its seed, and it names the numbers of a log that
  differ. These runs have the code of `d32e3bd`:
  - `maze`: the 12 trainings of the maze again, on 2027-01-02. Each of the 12 logs has
    the lines of its first run, but for the numbers of seconds.
  - `sudoku_stop_0.02`, `sudoku_stop_0.00155`, `sudoku_0.00155` and `sudoku_0.02`: the
    checks of the 12 trainings of the Sudoku again. No training of `writes` ran: the
    script read each one from the file that its first run kept (`KEPT`). Each of the 12
    logs has the lines of its first run, but for the numbers of seconds and a line with
    the name of the kept file. The 4 logs of the two sets with the stop check also have
    the rounds of the hand-written model, which the code of their first runs did not
    print.
  - `sudoku_0.02_trained`: the seed 403 with the share 0.02 and no stop check again, with a
    new training of `writes`. The second training has the results of the first one, and not
    each of its numbers. The seed is passed again with its model in fine steps, and the
    whole numbers, the control `rounded` and each run of a model have the numbers of the
    first run. Each of its 529 checks has the count of wrong examples of the first training.
    The loss is the same in the 488 checks to the step 122,000. The 41 checks after it are
    checks of the two stages of the whole numbers, and the loss differs in 14 of them. 5
    numbers of the model in fine steps differ. Its largest error is 0.051 and not 0.048 in
    the lesson, and 0.051 and not 0.049 in the test. Three of its four numbers `closest`,
    which say how near a sum comes to its threshold in the runs, differ by 1 to 11 steps.
    The two trainings had the same chain, examples and targets, and the same options that
    are numbers or texts: the file that each of them kept has the name
    `sudoku_403_c5e3313d79f74512.pickle`, with a digest of these. No file of `src` changed
    between the code of the two runs: `trainings.py` got the argument `give_up`, in the
    place of the wrapper. So a training of the Sudoku of 81 cells on the graphics card does
    not give each number again, and the step that gives other numbers is not known. Each
    training of the maze gave each line again, in each of its runs. The head of this log has
    `give_up 0.0`: the first run had the wrapper. The 11 other runs of a training of the
    Sudoku did not run again.
- **The code after these runs.** A review changed the code after `d32e3bd`. `fine.simpler`:
  the search for the weak neurons keeps numbers of each example only for the neurons in use
  of a pool and for the pairs with a weight for one of them. Before, it kept them for each
  neuron of the pool and of its readers: 22 GiB for the seed 1340 of the maze at the full
  size. `trainings.py`: the argument `train`, and the function of the notes is no part of
  the name of a kept training. The name of a training with notes is as before. A file that a
  run with no notes kept before has another name now: the script does not find it, and it
  trains again. `full_sudoku.sh`: the checks of the share and of the folder of `KEPT`. Both
  launch scripts read a folder from the folder of the call, also with a variable `CDPATH`.
  `full.py`: a log of the maze must have the stop check, and notes or a log that end in the
  middle of a line do not stop the count. Of the files of `src`, only `fine.py` changed: the
  module of the trainings, `inner.py`, is the same. `logs/full/again/after_review` has runs
  with the code of the commit `fb66b62`:
  - `maze`: the 12 trainings of the maze again. Each of the 12 logs has the lines of its
    first run, but for the numbers of seconds. `memory.txt` has the largest memory of the
    process of each seed, read each 2 seconds by a loop next to the run: 12.1 to 14.0 GiB
    for the 4 seeds in which the search for the weak neurons starts, and 5.4 to 5.6 GiB for
    the 8 others. With the code of `d32e3bd`, the same measure gave 59.8 GiB for the seed
    1200 and 58.9 GiB for the seed 1340 (`memory_before.txt`). The number grows with the
    neurons in use of a pool.
  - `sudoku_0.02`: the checks of the seed 403 with the share 0.02 and no stop check again,
    from the file that its first run kept. Its log has the lines of its first run, but for
    the numbers of seconds and the line with the name of the kept file.
- `tests/test_fine.py`: the tests of the module and of `trainings.py`.
  `tests/test_fine_unit_logs.py`: the tests of `compare.py` and of `full.py`, of the four
  launch scripts, of the logs and of the numbers of this text.

The commands, from the root of the repository:

    python experiments/fine_unit/outputs.py size=small problems=300
    python experiments/fine_unit/outputs.py size=full problems=300
    python experiments/fine_unit/errors.py size=small problems=300
    python experiments/fine_unit/errors.py size=full problems=300
    python experiments/fine_unit/compare.py comparison
    python experiments/fine_unit/compare.py earlier
    python experiments/fine_unit/full.py

The trainings again, into new folders. A second run of the same seeds is no new draw:

    experiments/fine_unit/compare.sh new_logs/comparison
    experiments/fine_unit/earlier.sh new_logs/earlier
    python experiments/fine_unit/compare.py comparison new_logs/comparison
    python experiments/fine_unit/compare.py earlier new_logs/earlier
    python experiments/fine_unit/outside.py share=0.0 logs=new_logs/comparison
    python experiments/fine_unit/outside.py share=0.02 logs=new_logs/comparison

The runs of the full size again. The maze takes about 50 minutes and about 15 GiB of memory,
and a training of the Sudoku about 2 hours 40 minutes with its checks. The name of a folder
of the Sudoku says what the set is: `full.py` reads the sets with the names of `logs/full`.

    experiments/fine_unit/full_maze.sh new_logs/full/maze
    experiments/fine_unit/full_sudoku.sh new_logs/full/sudoku_0.02 0.02 off 400 401 402 403
    experiments/fine_unit/full_sudoku.sh new_logs/full/sudoku_stop_0.02 0.02 on 400 401 402 403
    python experiments/fine_unit/full.py new_logs/full
