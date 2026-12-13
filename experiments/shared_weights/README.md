# Tries: gradient descent with shared weights

These scripts are the first tries of one idea. They are not part of the package, and no test
runs them. `src/bdh_sudoku/backtracking/inner.py` has the methods that the model uses. The
idea is now one of them: the method "shared" (see
[The method in the module](#the-method-in-the-module)).

## The idea

A chain is a set of blocks of rule neurons that learn together: its inner blocks have no
targets, and only the blocks after them have targets (see `inner.py`). `guess` has one such
block, and `moves` has two. In the runs of the module, plain gradient descent did not solve
the chain `guess` of Sudoku. The script of the module does not train the chain `moves` of
the maze at 16 by 16: it has no weights for it at this size.

Here the weights are shared. A group is a set of neurons that does the same work at another
place: a cell of the Sudoku, or a cell of the maze. Each group has the same weights. Then
gradient descent has few numbers to learn, and each number gets a signal from each group.

- `guess`: the groups come from the examples (the steps 1 to 3 of `inner.derive`). A weight
  between two groups depends on the offset of the two groups in the order of the groups.
- `moves`: the grid is given by hand. A weight depends on the offset of the two cells: a
  convolution.

## Results

"Search" is the training with fractions: an example is wrong if a neuron is more than 0.3
away from its target. "Whole numbers" is the result after the rounding: an example is wrong if
a neuron is not equal to its target. Each line has 4 seeds, the small maze has 3.

| Chain | Size | Search | Whole numbers |
|---|---|---|---|
| `guess` | 16 cells | 4 seeds with at most 437 of 317,531 wrong | 2 seeds exact |
| `guess` | 81 cells | 2 seeds with 782 and 4,724 of 1,229,772 wrong | 1 seed exact |
| `moves` | 3 by 4 | 3 seeds with 0 wrong | 1 seed exact |
| `moves` | 16 by 16 | 4 seeds with 0 wrong | 2 seeds exact |

The lines come from `logs/run_grid9.log`, `logs/run_full3.log` and `logs/run_maze_full2.log`.
The runs of the small maze printed to the screen: they have no log. The other logs are older
tries. No result is in the model: the weights are not in the form of `trained.py`.

The runs of `guess` with 16 cells had first weights of the size 0.1 for the pick neurons. The
code now takes this size from the number of inputs of the neuron: with 16 cells, 0.09 for
`pick_pair` and 0.064 for `pick_open`. So a new run gives other numbers.

## The method in the module

`inner.py` has the idea as a method of a chain: "shared" (`inner.SHARED_CHAINS`, and
`inner.train`). `module_run.py` runs it, and `module_check.py` runs a model with its weights.
It differs from the tries above:

- The result must fit the model: the inner neurons in use must not be more than the places of
  the model. The tries above did not check this.
- The unit of a neuron is its smallest clear output, divided by a whole number if its input
  weights then are whole numbers.
- A training with more than 10% wrong examples stops, and the next one starts with other
  random weights and the same examples: up to 8 trainings for a chain, and up to 24 for
  `guess`.
- A counter of Sudoku has one weight for the candidates of its cell (`Chain.alike`): it
  counts them, and it does not see the digits. With a weight for each digit, trainings gave
  counters that fit no whole numbers.
- Each inner block of `guess` starts with spare neurons, and they leave in the training
  (`Chain.fade`). The block `branch` has targets: it has the neurons of the model only, and
  none of them leaves. A pool keeps as many kinds of neurons as the model has places in a
  cell. The other kinds leave one after the other, from the step at which the cost of the
  size of a weight has its whole size, and only while the training is right. The next kind
  is the one that the others miss the least. A kind that they do not miss leaves at once.
  The output of another kind falls slowly while the training stays right, and the neurons
  that stay learn its work. A kind whose work they do not learn comes back, and another one
  is the next. At 85% of the steps, each kind that is still spare leaves at once.
- The two pick blocks of `guess` are one block in the training (`Chain.loose`). In the
  model, a `pick_pair` neuron reads the `pair` neurons only, and a `pick_open` neuron reads
  both kinds. In the training, each pick neuron reads both kinds, and the training chooses
  which kind of neuron does which work. When the spare kinds have left, each kind that
  stays gets a group of the model: the choice with the smallest weights that the model does
  not have. These weights then leave like a spare kind, and the result has the blocks of
  the model.
- The weight of a counter for the candidates of its cell is not below 0: it counts upward.
- The chain `guess` has options of its own (`Chain.options`). Its first weights are 0.3
  times those of the method. The cost of the size of a weight starts at 5% of the steps,
  and it has its whole size at 30%: with the method, it starts at 30% and is whole at 60%.
  The cost is 0.0001, a tenth of the cost of the method. The optimizer has the `eps` 0.001:
  a step is then small if the gradient of a weight is small.
  [The changes for `guess`](#the-changes-for-guess) has the reasons of these four points.
- `guess` also trains with examples of two states (`Chain.late`, see
  [Examples of two states](#examples-of-two-states)).
- The inner neurons of the maze rest in 10% of the examples (`Chain.rest`). The training
  then makes copies of a neuron, and not neurons that do one work in parts with fractions.
  Neurons that do one work in parts become one neuron before the rounding (`_join_parts`).
- Each choice of the rounding is one for a kind of neuron, and not for a neuron: a cell at
  the border of a grid has fewer weights than a cell in the middle.
- The chain of the maze trains with the sizes of the small model, 3 by 4 cells, for a model
  of each size (`Chain.small`). The class of a weight is the kinds of its two neurons and the
  offset between their cells: its value does not depend on the size of the grid. So the
  whole numbers of the small model go to the sizes of the model (`inner.widen`), and the
  examples of the model check them.

### Examples of two states

An early version of the chain `guess` trained with
examples of one state: the candidates, and the guess of the program for them. With 8
trainings at most, it solved 2 of 3 seeds of the small model, and the seed 0 at 81 cells,
with 0 of 965,874 examples wrong (`logs/module_guess_one_state_small.log`,
`logs/module_guess_one_state_full.log`). The model with these weights did not solve
puzzles: the comparison stopped with a number that does not fit into 64 bits
(`logs/module_check_sudoku_one_state.log`). Of the first 40 puzzles of the sample of
`train.csv`, 12 ended so.

The reason is the time between two rests of the search. In the model, each block of a chain
has a round of its own. The block `branch` reads the pick neurons, and it reads the
candidates too: 3 rounds after the counters did. While the candidates change, the pick
neuron of a cell comes from older candidates than those that `branch` reads. The search
makes a guess if the sum of three neurons is above 2: `can_branch`, "the search is at rest"
and "there is no conflict". `can_branch` is a sum of `branch` neurons. With the hand-written
weights, one `branch` neuron at most fires in each round: the sum is then above 2 at a rest
only. The learned weights had a rule that is right in each state and wrong between two
states: "the digit 8 is the guess of a picked cell with the candidates 8 and 9", and "the
digit 9 is never the guess". With newer candidates, two `branch` neurons of a cell can then
fire in one round. `can_branch` is then 2, and with no conflict the search makes a guess
while it is not at rest.

So the chain now also trains with examples of two states (`inner.two_states`): the
candidates of a first state for the counters, and those of a second state for `branch`. The
second state is the first one with a share of the candidates of another example. The target
is the rule of the program for both: the smallest candidate, in the second state, of the
cell that the first state picks. The weights of the version with one state are wrong in
3,675 of 46,183 such examples at 81 cells, and the hand-written weights in none. A `branch`
neuron that never fires in one state (the digit 9) gets its place in a cell from these
examples (`inner.late_sites`). The counts of the 40 puzzles and of the 46,183 examples come
from runs that printed to the screen: they have no log.

The chain `moves` of the maze has no block that reads a given group after its first block:
it needs no such examples.

### The changes for `guess`

Before the last four points of the list above, most trainings of `guess` failed: 3 of 24
solved the chain in the small model, and 2 of 34 at 81 cells (see
[`guess` before the changes](#guess-before-the-changes)). The states of trainings that
failed showed three reasons. Each one has a change:

- **No pick neuron fired at the start.** With the first weights of the method, each pick
  neuron stopped to fire in about the first 25 steps. The training was then wrong in each
  example with a guess, until the cost of the size of a weight started at 30% of the steps.
  With first weights of 0.3 times the size, the pick neurons learn from the first step: a
  training of the small model then had no wrong example after 750 to 1,500 steps, with no
  cost. So the cost can start at 5% of the steps.
- **The kinds had the work of other groups than in the model.** A training often made the
  rule with a `pick_pair` neuron that did the work of `pick_open`, or with a spare kind.
  It lost the rule when the spare kinds left from a fixed step on. Now the kinds leave one
  after the other, and only while the training is right. The two pick blocks read the same
  groups (`loose`), and each kind gets its group of the model at the end.
- **At 81 cells, the cost took the rule away.** A cell has up to 9 candidates there. The
  kind `open` must say the same for a cell with 2 candidates and for one with 9. With the
  cost of the method, a training found the rule: 7,902 of its 2,195,646 examples were
  wrong at the step 6,000. It lost the rule while the cost grew. In two other trainings
  that lost it, most mistakes were in examples with a guess and no pair, and in cells with
  7 to 9 candidates. With a tenth of the cost, the first weights of 0.3 times the size and
  the larger `eps` of the optimizer, the training keeps the rule.

`rate.py` counts the trainings that solve the chain. Each training of a seed runs to its
end, also after one that solved the chain. A training solves the chain here if its whole
numbers are right in each example of the training and fit the places of the model:

| Version | Size | Trainings | Solved the chain |
|---|---|---|---|
| before the changes | 16 cells | 24 | 3 |
| before the changes | 81 cells | 34 | 2 |
| with the changes | 16 cells | 18 | 8 |
| with the changes | 81 cells | 6 | 5 |

The lines with the changes come from `logs/rate_guess_small.log` and
`logs/rate_guess_full.log`. A seed of the small model has 6 trainings: 4, 2 and 2 of them
solved the chain with the seeds 0, 1 and 2. A seed at 81 cells has 2: 2, 2 and 1 solved it.
Of the 10 trainings of the small model that did not solve the chain, 4 stopped in the
search, 5 when the spare neurons had left, and 1 after the whole numbers of the counters.
The one at 81 cells stopped in the search. A training that solved the chain took 128 to 169
seconds in the small model and 578 to 589 seconds at 81 cells. Other runs used the graphics
card at the same time.

What two of the changes do, from runs of the small model with a trial version of the code.
Each run had the new way to leave, and the cost from 5% of the steps on. Each one had the
first weights, the cost and the `eps` of the method. The runs printed to the screen: they
have no log.

| `loose` | Counter not below 0 | Trainings | Solved the chain |
|---|---|---|---|
| yes | yes | 18 | 12 |
| yes | no | 12 | 5 |
| no | yes | 18 | 8 |
| no | no | 6 | 0 |

At 81 cells, 14 trainings with the cost of the method solved nothing: 8 with the settings
of the first line of this table, and 6 with others, as a smaller step, a later cost, the
groups of the model from the start, or the smaller first weights and the larger `eps`. One
training with 0.0003 as the cost stopped in the search. The first training with 0.0001
solved the chain. These runs have no log too.

The cost that fits 81 cells is not the best one for the small model.
`logs/rate_guess_small_cost_1e-3.log` has the 18 trainings of the small model with the cost
of the method, 0.001, and with each other option of the chain: 13 of 18 solve the chain
(4, 4 and 5 with the seeds 0, 1 and 2), and 8 of 18 with the cost of the chain. The chain
has the cost for 81 cells: this is the size of the model of the comparison. The two other
options of the optimizer and of the first weights show no such difference in the small
model. The seed 2 had 6 trainings with the first weights of the method, and 6 with its
`eps`: 2 of 6 solved the chain each time, as with the options of the chain. These two runs
have no log.

### Results

A seed here is a set of examples. A chain is solved if one of the trainings of the seed gives
whole numbers that are right in each example and that fit the places of the model. "Search"
is a training that stopped with fractions, "fade" is one that stopped when the spare neurons
had left, and "stage" is one that stopped after the rounding of a block: of `counters`, of
`option`, of `move`, or of the two blocks with a target, `can_move` and `enters`
("targets"). The trainings of a seed end with the first one that solves the chain: the last
one of a solved seed is not in the list.

| Chain | Size | Seed | Result | The trainings |
|---|---|---|---|---|
| `guess` | 16 cells | 0 | solved: 0 of 315,483 examples wrong | 1 |
| `guess` | 16 cells | 1 | solved: 0 of 315,601 examples wrong | 2: search 1 |
| `guess` | 16 cells | 2 | solved: 0 of 315,469 examples wrong | 5: fade 1, search 2, `counters` 1 |
| `guess` | 81 cells | 0 | solved: 0 of 965,874 examples wrong | 1 |
| `guess` | 81 cells | 1 | solved: 0 of 964,758 examples wrong | 1 |
| `guess` | 81 cells | 2 | solved: 0 of 965,122 examples wrong | 2: search 1 |
| `moves` | 3 by 4 | 0 | solved: 0 of 209,104 examples wrong | 3: stage of `move` 1, of `option` 1 |
| `moves` | 3 by 4 | 1 | solved: 0 of 208,973 examples wrong | 3: stage of `move` 2 |
| `moves` | 3 by 4 | 2 | solved: 0 of 208,941 examples wrong | 2: stage of the targets 1 |
| `moves` | 16 by 16 | 0 | solved: 0 of 354,792 examples wrong | 2: stage of `move` 1 |
| `moves` | 16 by 16 | 1 | solved: 0 of 353,930 examples wrong | 3: targets 1, search 1 |
| `moves` | 16 by 16 | 2 | solved: 0 of 354,465 examples wrong | 1 |

The examples of `guess` in the table are the examples of one state. A training of `guess`
also has as many examples of two states, and the states that the search for the sites made
(2,048 with 16 cells, 263,898 with 81 cells): the whole numbers of a solved seed are right
in each of them. A solved chain is also right in each of its test examples. For `guess`,
the test examples of one state come from a fifth as many searches as the examples: 193,101
test examples for 964,758 examples with the seed 1 at 81 cells. There are as many test
examples of two states. The
trainings of `moves` at 16 by 16 are trainings with 3 by 4 cells: their whole numbers then
have no wrong example of the 16 by 16 model. The lines come from
`logs/module_guess_small_loose.log`,
`logs/module_maze_small.log` and `logs/module_maze_full.log`, and those of `guess` at 81
cells from `logs/module_check_sudoku_loose_seed0.log` (and `seed1`, `seed2`).
The lines of `guess` are those of the chain with its changes
([The changes for `guess`](#the-changes-for-guess)). The runs of `moves` ran again with
the code of these changes: they gave the same trainings and the same counts as the logs.

`module_check.py` trains a chain, puts its weights into the model of the comparison, and runs
the model. Each other block has the weights of `trained.py`.

| Chain | Model | Seed | Problems | Result |
|---|---|---|---|---|
| `moves` | 16 by 16 | 0 | 2,000 mazes of each of 3 sets | the moves of the program: 6,000 |
| `moves` | 16 by 16 | 1 | 2,000 mazes of each of 3 sets | the moves of the program: 6,000 |
| `moves` | 16 by 16 | 2 | 2,000 mazes of each of 3 sets | the moves of the program: 6,000 |
| `moves` | 31 by 31 | 0 | 500 mazes of each of 4 sets | the moves of the program: 2,000 |
| `guess` | 81 cells | 0 | 191,600 puzzles of `train.csv` | solved: 191,600 (see below) |
| `guess` | 81 cells | 1 | 191,600 puzzles of `train.csv` | solved: 191,600 (see below) |
| `guess` | 81 cells | 2 | 191,600 puzzles of `train.csv` | solved: 191,600 (see below) |

The sets of the mazes are those of the comparison that fit the grid: 8 by 8 and 16 by 16
with random walls, 15 by 15 and 31 by 31 with corridors. The 31 by 31 model has 0 wrong
examples of 374,952 with the weights of a training with 3 by 4 cells. The puzzles are a
random sample of 5% of `train.csv`, the same one for each seed: the model solves each one,
and each run ends as the run of the model for Sudoku alone. The comparison reads the
guesses and the steps back of the first 2,000 puzzles only: they are those of the program
in each of them. It does not read the `branch` neurons in each round. In this model,
`can_branch` has the weights of `trained.py`: they read the `branch` neurons of the digits
1 to 8, and not the one of the digit 9, which fires in no example of one state. The part
that writes the digit of a guess reads each `branch` neuron. The lines come from
`logs/module_check_maze_16_seed0.log` (and `seed1`, `seed2`), `logs/module_check_maze_31.log`
and `logs/module_check_sudoku_loose_seed0.log` (and `seed1`, `seed2`).

What the runs show:

- The method solves `moves` with each of the 3 seeds, in the small model and at 16 by 16. A
  training with 12 cells gives the weights of a grid of each size that ran, and the model
  with them makes the moves of the program. With the first version of the method, no
  training of `moves` gave whole numbers that are right.
- The method solves `guess` with each of the 3 seeds, in the small model and at 81 cells:
  after 1, 2 and 5 trainings in the small model, and after 1, 1 and 2 at 81 cells. Before
  the changes, the seed 0 at 81 cells was not solved after 24 trainings.
- The model with the weights of each of the 3 seeds at 81 cells solves each of 191,600
  puzzles of `train.csv`, a random sample of 5%. Each run ends as the run of the model for
  Sudoku alone, and the model makes the guesses of the program in each of the 2,000 puzzles
  whose guesses the comparison reads. The script does not read `test.csv`.
- A part of the trainings of `guess` still fails: 8 of 18 trainings solve the chain in the
  small model, and 5 of 6 at 81 cells. Before the changes, 3 of 24 and 2 of 34 did. The
  chain still has up to 24 trainings for a seed.

What is not known:

- No chain has more than 3 seeds. The shares of the trainings of `guess` that solve the
  chain come from 18 trainings of the small model and from 6 at 81 cells.
- No cost of the size of a weight is good for both sizes of `guess`. The small model does
  better with 0.001: 13 of 18 trainings solve the chain, and 8 of 18 with 0.0001. At 81
  cells, 0.001 solved none of 14 trainings. A cost that does not depend on the size of the
  model is not known. A cell has up to 4 candidates in the small model and up to 9 at 81
  cells: a cost that reads the largest sum of the inputs of a neuron has no run.
- No run at 81 cells has the cost of the chain with the first weights of the method, or
  with its `eps`: it is not known if 81 cells need these two options.
- The chains `conflict` have no run.
- No weight of this method is in the saved results: the script of the module, its saved
  weights and the notebook do not use the method.
- The examples of two states have a second state with random changes: it is not a state
  that a search gives. The comparison above reads the answers of the puzzles, and the
  guesses and the steps back of 2,000 of them: no run reads the `branch` neurons in each
  round of a search.
- In the model of the comparison, `can_branch` does not read the `branch` neuron of the
  digit 9. The part that writes the digit of a guess reads it (`decide` of `circuit.py`).
  In an example of one state, the target of this neuron is 0: only the examples of two
  states need it to fire.

### `guess` before the changes

Before the changes, the chain had the groups of the model from the start, and the first
weights, the cost and the `eps` of the method. Each spare kind was chosen at one step, when
the cost had its whole size, and the outputs of all of them fell to 0 until 85% of the
steps. Its results, in the form of the first table of the results:

| Size | Seed | Result | The trainings |
|---|---|---|---|
| 16 cells | 0 | solved: 0 of 315,483 examples wrong | 14: fade 10, search 3 |
| 16 cells | 1 | solved: 0 of 315,601 examples wrong | 1 |
| 16 cells | 2 | solved: 0 of 315,469 examples wrong | 9: fade 4, search 4 |
| 81 cells | 0 | not solved | 24: fade 16, search 8 |
| 81 cells | 1 | solved: 0 of 964,758 examples wrong | 6: fade 3, search 2 |
| 81 cells | 2 | solved: 0 of 965,122 examples wrong | 4: fade 1, search 2 |

The lines come from `logs/module_guess_small.log` and `logs/module_check_sudoku_seed0.log`
(and `seed1`, `seed2`). The model with the weights of the seed 1, and the one with those of
the seed 2, solved each of the 191,600 puzzles of `train.csv`, with the guesses of the
program in each of the 2,000 puzzles whose guesses the comparison reads. The seed 0 at 81
cells was not solved: none of its 24 trainings gave whole numbers that are right. 3 of the
24 trainings of the small model solved the chain, and 2 of 34 at 81 cells. At 81 cells, a
training took 4.1 minutes (seed 0), 6.8 minutes (seed 1) and 4.3 minutes (seed 2) on
average: the time of the run of the chain divided by the number of its trainings. Other
runs used the graphics card at the same time. An earlier version, with 8 trainings at most
and examples of one state, solved 1 of 3 seeds of the small model.

Why a training of `guess` failed then, from the weights of trainings with examples of one
state:

- With spare neurons to the end, the whole numbers that are right use 3 kinds of neurons in
  a cell, and the model has places for 2 (`pair` and `open`).
- The two pick neurons of a cell often have the work of each other. A pick neuron then reads
  kinds of neurons that leave. When they have left, it has no input above 0, and it does not
  come back. With examples of two states, 6 trainings of the small model that stopped at
  "fade" were wrong in 12% to 76% of their examples (they printed to the screen).
- Some trainings have counters that fit no small whole numbers together with the kinds, such
  as a counter of "one more than the candidates". The weights of the pick neurons are then
  thirds, and they round to 0.

Tries that did not help then, each with the small model of `guess`. The first six had examples
of one state only, and their trainings printed to the screen: they have no log.

- No spare pick neurons (the first version), with the new counters: 12 trainings, none with
  a fit.
- Spare neurons to the end: 5 trainings, 2 with whole numbers that are right, none with a
  fit.
- No spare kinds of neurons: 6 of 7 trainings stopped in the search.
- The neurons leave until 95% of the steps: one of the two trainings that solved the chain
  with 85% no longer solved it.
- A pick neuron that reads one kind of neuron only: 10 trainings, 1 solved.
- A unit of a neuron from the smallest whole numbers that give its outputs: the rounding of
  the kinds then worked in 3 of 4 trainings in which it had failed, and each of the 3 then
  failed at the pick neurons.
- With examples of two states, a training that goes on with up to 25% of wrong examples in
  place of 10%: 5 trainings, none solved. The 2 that then passed the search were wrong in
  more than 70% of the examples after the rounding of the counters.

## Files

- `tied_lib.py`: the examples and the groups of `guess`, the shared weights, the training.
  `train4` is the last version. The older functions are the tries before it.
- `grid5.py`: runs `guess` for some seeds and settings.
- `maze_lib.py`, `maze1.py`: the same for `moves`.
- `try1.py` to `try4.py`, `diag1.py`: older tries.
- `module_run.py`: runs the method "shared" of the module.
- `rate.py`: counts the trainings of `guess` with the method that solve the chain.
- `module_check.py`: trains a chain with the method, and compares the model that has its
  weights with the programs.

## Run

In the dev container, from this folder, with `src` on the path:

```bash
PYTHONPATH=../../src python grid5.py 0,1,2,3 cost=1e-3,ramp=0.3,offset=1,show=1,train=4
```

```bash
PYTHONPATH=../../src python grid5.py full:0,1,2,3 cost=1e-3,ramp=0.3,offset=1,show=1,train=4
```

```bash
PYTHONPATH=../../src python maze1.py size=full seed=1 own=1 steps=30000
```

The method of the module, for the small model and for the model of the comparison:

```bash
PYTHONPATH=../../src python module_run.py sudoku seeds=0,1,2
```

```bash
PYTHONPATH=../../src python module_run.py maze seeds=0,1,2
```

```bash
PYTHONPATH=../../src python module_run.py maze size=full seeds=0,1,2
```

The share of the trainings of `guess` that solve the chain:

```bash
PYTHONPATH=../../src python rate.py seeds=0,1,2
```

```bash
PYTHONPATH=../../src python rate.py size=full seeds=0,1,2 trainings=2
```

A model with the weights of the method, against the programs:

```bash
PYTHONPATH=../../src python module_check.py maze 16 16
```

```bash
PYTHONPATH=../../src python module_check.py maze 31 31 500
```

The last arguments of the check of Sudoku are the share of the puzzles and the seed:

```bash
PYTHONPATH=../../src python module_check.py sudoku 0.05 1
```
