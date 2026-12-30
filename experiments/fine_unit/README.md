# A pair of neurons for a learned output, and weights in fine steps

**Short result.** No training ran here. The experiment tests one way to connect a learned part
to the hand-written search, so that small errors of the learned weights change nothing.

The model computes with whole numbers. A training gives weights with fractions, and the weights
are rounded to whole numbers before they go into the model. A rounded weight can make a sum
wrong by 1, and the hand-written search reads 1 as "on". Here each learned neuron becomes a
**pair** of neurons, and its weights are whole numbers of a small **unit**, 1/512 or 1/65,536.
The readers of a pair get exactly 1 if the sum of the neuron is half a unit or more, and exactly
0 if it is less. The result of the list:

1. **What a learned output must be.** With 81 cells, mazes of 16 by 16 cells and formulas of 50
   variables, each group of learned neurons of the three tasks can be such pairs, with two
   exceptions.
   The two counts of the Sudoku guess (`two_up`, `three_up`) must give a number. And a neuron
   that writes a fact must be a pair together with the neuron that writes the copy of the
   fact on the level of the search. On 300 made-up problems of each task, each run of the model
   with the pairs of one group is the same as the run of the hand-written model, round by
   round.

The experiment does not show that a training gives sums that are near enough to the sums of
the rule. The section "What the experiment does not show" has the other limits.

## The words

- A **learned part** is a group of neurons whose input weights a training can set. The parts
  are the blocks of `trained.BLOCKS`. In this experiment each of them has its hand-written
  weights.
- The **sum** of a neuron is the sum of the outputs that it reads, each times its weight. The
  input `x` of the neuron is the sum if the sum is above 0, and 0 if not (relu). The output of
  the neuron is `x` times its gate.
- The **unit** is the number that stands for the weight 1. With the unit 512, the weight 1 is
  the whole number 512, and the smallest change of a weight is 1/512. The numbers of the model
  stay whole numbers.
- A **pair** is two neurons with the same inputs and the same gate. With the sum `Z` and the
  threshold `c`, which is half of the unit, the first neuron has `x = relu(Z - c + 1)` and the
  second has `x = relu(Z - c)`. Each reader takes the first less the second. `Z` is a whole
  number, so the difference is exactly 1 if `Z` is `c` or more, and exactly 0 if not. A pair
  adds no round to the model. `fine.paired` makes the pairs.
- A **run** is the model on one problem, until it stops. Two runs are **the same** if they stop
  in the same round, with the same answer, the same number of guesses and of steps back, and
  if the same neurons have an output above 0 in each round. A pair is one neuron in this
  comparison.
- A **step back**: the search takes back a guess.
- **With each output set to 0 at each rest**: a test of `shared.run`. At each rest of the search
  it sets the output of each neuron to 0. Only the synapses keep facts then.
- The **small** model has a Sudoku of 16 cells, mazes of 3 by 4 cells and formulas of 5
  variables. The **full** model has a Sudoku of 81 cells, mazes of 16 by 16 cells and formulas
  of 50 variables. The search of the small Sudoku takes no guess back, so the full model is
  the test of the steps back of the Sudoku.

## The problems

`fine.texts` makes the problems. The mazes and the formulas are those of `trained.problems`:
some mazes have no way out and some formulas have no answer. Of four Sudoku puzzles, one is a
puzzle of `trained.problems` as it is, one has half of its clues, one has one more clue with a
random digit, and one has both changes. Thus some puzzles need guesses and some have no answer.
No file of puzzles is read.

Some of the 300 problems of a task are the same problem two times:

| Model | Sudoku | Maze | Formulas |
|---|---|---|---|
| Small: different problems of 300 | 300 | 246 | 273 |
| Full: different problems of 300 | 300 | 290 | 298 |

The runs of the hand-written model on these problems:

| Model | Task | With an answer | With none | Guesses | Steps back |
|---|---|---|---|---|---|
| Small | Sudoku | 225 | 75 | 420 | 0 |
| Small | Maze | 271 | 29 | 912 | 147 |
| Small | Formulas | 266 | 34 | 1,121 | 57 |
| Full | Sudoku | 220 | 80 | 3,792 | 55 |
| Full | Maze | 248 | 52 | 12,739 | 4,131 |
| Full | Formulas | 144 | 156 | 10,915 | 5,698 |

## What a learned output must be

`outputs.py` takes each group of learned neurons, makes it pairs with the unit 1, and runs the
300 problems. With the unit 1, a pair gives 1 where the neuron of the hand-written model has an
`x` of 1 or more. If each run is the same, no reader of the group needs a larger number.

The result at the full size (`logs/outputs_full.log`). It is the same with each output set to
0 at each rest.

| Task | Groups | Runs the same, of 300 |
|---|---|---|
| Sudoku | `naked`, `hidden_row`, `hidden_column`, `hidden_box`, `empty_cell`, `no_place`, `sound`, `pair`, `open`, `pick_pair`, `pick_open`, `branch`, `can_branch` | 300, each group alone |
| Sudoku | `two_up`, `three_up` | 0, alone and together |
| Sudoku | `elim` and `trail` together | 300 |
| Sudoku | `elim` alone | 0: a number of a run does not fit into 64 bits |
| Sudoku | `trail` alone | 270 |
| Maze | `option`, `move`, `can_move`, `arrived`, `visit`, `step` | 300, each group alone |
| Formulas | `free`, `force`, `empty`, `sound`, `pick`, `can_branch` | 300, each group alone |
| Formulas | `false` and `trail` together | 300 |
| Formulas | `false` alone | 0: a number of a run does not fit into 64 bits |
| Formulas | `trail` alone | 194 |

The two kinds of exception:

- **The two counts.** `two_up` gives the number of the candidates of a cell less 1, and
  `three_up` gives this number less 2. Their readers `pair` and `open` take a difference of
  the two, and the difference is right only if both numbers are exact. No hand-written neuron
  reads the two counts: their readers are learned neurons. `fine.AMOUNTS` names the two
  groups.
- **A fact and its copy.** `elim` writes into the memory that a candidate is removed, and
  `trail` writes a copy on the level of the search. When the search takes back a guess, an
  eraser takes the number of the copy out of the memory. In the hand-written model the two
  write a number up to 12, the number of the causes of the removal. If one of the two is a
  pair and the other is not, the two numbers are different and a rest stays in the memory.
  `false` and `trail` of the formulas are the same case.

At the small size (`logs/outputs_small.log`) the result is the same, with one difference. The
small Sudoku has no step back, so `elim` alone and `trail` alone give 300 same runs there. `trail`
alone of the formulas gives 290 same runs.

No learned neuron is the key of a synapse. `fine.paired` refuses such a neuron: a synapse grows
by the product of two outputs, and a difference of two neurons cannot be its key.

## What the experiment does not show

- **No training.** Each weight is the hand-written weight. The list says what the readers
  of a learned output need. It does not say that a training gives it.
- **The two counts have no error.** `two_up` and `three_up` keep their whole numbers. A
  training of these two with a fine unit needs another form: for example, two outputs "2 or
  more candidates" and "3 or more candidates" that are each 0 or 1. This form is not built.
- **The gate stays.** A pair makes the input `x` of a neuron 0 or 1. The output is `x` times
  the gate. The gate of `force` of the formulas is a count, so its output is up to 7 in these
  runs, with pairs too.
- **Made-up problems.** No puzzle of `data/train.csv` and no puzzle of the test set ran. The
  small Sudoku has no step back. The full Sudoku has 55 steps back in 300 puzzles, far fewer
  than the mazes (4,131) and the formulas (5,698).
- **More neurons.** A pair is one more neuron for each learned neuron. The full model has
  21,145 neurons. With a pair for each learned neuron but the two counts it has 5,753 more
  for the Sudoku, 2,562 more for the maze and 642 more for the formulas. The time of a run was
  not measured.

## The files

- `src/bdh_sudoku/backtracking/fine.py`: the pairs, the models and the problems of the
  experiment, the errors, and the comparison of two runs.
- `outputs.py`: the list of the learned outputs. `logs/outputs_small.log` and
  `logs/outputs_full.log` have its output.
- `errors.py`: runs with sums that are wrong by a known amount. Its logs and its text are
  not here yet.
- `tests/test_fine.py`: the tests.

The commands, from the root of the repository. The second one takes about 10 minutes with 12
threads.

    python experiments/fine_unit/outputs.py size=small problems=300
    python experiments/fine_unit/outputs.py size=full problems=300
