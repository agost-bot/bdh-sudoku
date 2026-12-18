# Fewer targets that a person wrote

This experiment asks how a lesson with no teacher can have fewer targets that a person wrote down as
a rule. It has two parts: a count that ends one way to get there, and a search that finds a part of
the rule of the maze in the ways out of mazes.

**The short result.**

- **Longer chains do not get there.** One idea was to train more blocks of neurons together, so that
  only the last block has a target. A count in the model shows where this ends. 17 groups of neurons
  have a target in the chains of the model. A hand-written neuron reads 16 of them: these groups
  need their target, whatever trains together. The one other group, `force` of the formulas, would
  end one target of 17, and the rule of this target would stay in the lesson. No training ran for
  this way (sections 1 and 2).
- **A count finds two conditions of a move in the ways.** The lesson of the maze had its targets
  from a sum that a person wrote: the search enters the first free cell that a link from its place
  enters. A count over the steps of the ways now finds what the steps into a cell have in common:
  the search was in a neighbor of the cell, and the cell was free. The count is not told what a
  neighbor or a free cell is, and it knows no maze: it reads which neurons were on (sections 3 and
  4).
- **The targets are the same numbers.** With the 2,000 mazes of a lesson, each of 40 draws at each
  size gives these two things and nothing more. The lesson of the maze now takes its targets from
  them. The six trainings of each log of `experiments/maze_ways` ran again with this lesson, and
  each of the 76 lines is the line of the log there but for its seconds (section 5).
- **What a person still writes for the targets of the maze.** That the search takes the first of the
  cells that it can enter, in the order of the cells, and that it has arrived if it is in the goal.
  That a cell must be free and a neighbor is no longer written down (section 6).
- **Too few mazes give a rule that is too narrow.** The count returns each thing that the steps have
  in common, also by chance. A check with the steps of other mazes stops most such lessons before a
  training. It let up to 5 of 40 lessons pass with a wrong rule: with 50 mazes or fewer at the small
  size, and with 500 at the full size. None passed with the 2,000 mazes of a lesson (section 4).

## The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas (SAT) by a search inside the model. Most of its weights are written by hand.
- A **block** is a group of neurons with the weights that they read. A training gives a block its
  weights: the block is then **learned**.
- A **target** is the value that a neuron must give in a state of an example. A **chain** is a set
  of blocks that one training solves together. Its **inner** neurons have no target: the training
  finds what they say from the targets at the end of the chain.
- The **teacher** is the rule function of a normal search program. In the first trainings it gave
  each target. Since `experiments/answer_targets`, `experiments/formula_answers` and
  `experiments/maze_ways`, a **lesson** has no teacher: its targets come from puzzles and their
  answers. But a person wrote the sums that make a target from an answer, with knowledge of the
  rule.
- A **maze** is a grid of cells. A cell is free or a wall, one free cell is the start and one is the
  goal. A **way** is the answer of a maze: cells from the start to the goal, each one a neighbor of
  the cell before it, none a wall and none two times. A **step** of a way goes from a cell of the
  way to the next one.
- A **state** of a search of a maze is which neurons are on: the neuron `here` of the cell where the
  search is, and the neuron `free` of each cell that is no wall and that the search did not enter.
- A **link** is a pair of two cells of which the second follows the first in a way
  (`experiments/maze_ways`).

## 1. Which groups of neurons need a target

A group of neurons with a target can do without it only if it becomes a group of inner neurons of a
longer chain. That works only if each neuron that reads the group learns in that chain too. A
hand-written neuron that reads the group needs what the group says today, and only a target keeps
that. `readers.py` builds the model with the net of the module (`inner.NET_FORM`) and follows its
edges. A neuron reads a group in one of three ways: by an input weight, by a gate (the attention
value of a neuron of the group opens or closes it), or by the memory of the synapses that the
Hebbian rule writes. A reader is learned if its weight is a weight of a table of a chain of
`inner.COST_CHAINS`. Each other reader is hand-written.

The model has 8,224 neurons at the small size and 89,139 at the full size. The groups and their
readers are the same at both sizes (`logs/readers_small.log`, `logs/readers_full.log`):

| Task | Chain | Group with a target | Neurons, small and full | Hand-written readers | Learned readers |
|---|---|---|---|---|---|
| Sudoku | `guess` | `level` | 960 and 10,935 | `absent` (input) | none |
| Sudoku | `guess` | `pick` | 64 and 729 | `branch` (input), `cell_pick` (input) | none |
| Sudoku | `guess` | `pick_over` | 64 and 729 | `branch` (input), `cell_pick` (input) | none |
| Sudoku | `writes` | `elim` | 64 and 729 | `cand` (gate), `elim` (gate), `trail` (gate), `activity` (input), the memory of the synapses | none |
| Sudoku | `writes` | `trail` | 64 and 729 | `unelim` (gate), `untrail` (gate), the memory of the synapses | none |
| Sudoku | `conflict` | `sound` | 1 and 1 | `done` (input), `failed` (input), `pop` (input), `push` (input) | none |
| Sudoku | `naked` | `naked` | 64 and 729 | `answer` (input) | `elim`, `trail` |
| maze | `moves` | `can_move` | 1 and 1 | `failed` (input), `pop` (input), `push` (input) | none |
| maze | `moves` | `visit` | 12 and 256 | `depart` (gate), `free` (gate), `path` (gate), `activity` (input), the memory of the synapses | none |
| maze | `moves` | `step` | 12 and 256 | `here` (gate), `left` (gate), `unstep` (gate), the memory of the synapses | none |
| maze | `arrived` | `arrived` | 1 and 1 | `done` (input), `failed` (input), `pop` (input), `push` (input) | none |
| SAT | `values` | `force` | 10 and 100 | none | `false`, `trail` |
| SAT | `values` | `pick` | 5 and 50 | `decide` (input) | `can_branch` |
| SAT | `conflict` | `sound` | 1 and 1 | `done` (input), `failed` (input), `pop` (input), `push` (input) | none |
| SAT | `writes` | `false` | 10 and 100 | `alive` (gate), `false` (gate), `trail` (gate), `activity` (input), the memory of the synapses | none |
| SAT | `writes` | `trail` | 10 and 100 | `unfalse` (gate), `untrail` (gate), the memory of the synapses | none |
| SAT | `can_branch` | `can_branch` | 1 and 1 | `done` (input), `push` (input) | none |

The hand-written readers are of three kinds. The neurons of the control (`push`, `pop`, `done`,
`failed`) read the groups that say if the search can go on. The memory of the search reads the
groups that write to it or take from it: by a gate, and by a synapse. And single hand-written
neurons read the choice of a guess (`absent`, `branch`, `cell_pick`, `decide`, `answer`).

## 2. Why the one group is not worth a longer chain

`force` of the formulas is the one group that only learned neurons read: the block `writes`. So a
chain with the blocks of `values` and of `writes` could have it as inner neurons. Three things speak
against a training of this chain.

- **It ends one target of 17.** Each other group keeps its target.
- **The rule of the target stays in the lesson.** The target of `force` says that the variable of
  the literal has no value. The block `writes` gets the target `falsify`, and the sum of that target
  reads which literals a clause forces. The lesson makes these values with the same rule: a clause
  forces a literal only while its variable has no value (`sat_answers.states`,
  `sat_answers.cause_roles`). A person would write one sum less, and the same knowledge.
- **The neuron has a gate.** The count of the attention opens the gate of a neuron of `force`. A
  training of a chain has no gate inside the chain: its inner neurons are sums with a threshold. So
  this chain needs a new kind of training first.

So no training ran for this way. What it would take to get further on it is to learn the control and
the memory of the search too, which are hand-written in each task.

## 3. What the steps of a way have in common

The other way is to find a condition of a target in the answers, in place of writing it down. For
the maze this works with a count.

A way is a list of steps, and each step enters a cell. Take each step of each way of a lesson, with
the state of the search before the step: where the search is, and which cells are free.
`maze_answers.common` counts, for each cell, over the steps that enter it:

- the neurons that were on in each of these steps (`always`),
- the neurons that were on in none of them (`never`).

The function gets tables of numbers and the choice of each state. It knows no maze, no row and no
column. A state then **allows** a step into a cell if each `always` neuron of the cell is on and
each `never` neuron is off (`maze_answers.possible`). This is the narrowest rule of this form that
fits each step.

An example with 3 rows and 4 columns (`S` start, `G` goal, `#` wall), and the numbers of its cells:

    G # . #
    . . S .
    . . # .

     0  1  2  3
     4  5  6  7
     8  9 10 11

One way is 6, 5, 4, 0. Its first step enters the cell 5: the search is in the cell 6, and the cells
0, 2, 4, 5, 7, 8, 9 and 11 are free. Over many ways, the steps into the cell 5 have two things in
common. The search was never in a cell other than 1, 4, 6 and 9: the four neighbors of the cell 5.
And the cell 5 was free each time. No other cell was free each time or never, and no single cell was
the place each time.

The lesson of the maze takes its targets from this (`maze_answers.move_roles`): the search enters
the first cell, in the order of the cells, that the state allows. The sum that a person wrote for
the same target stays in the module as a check (`maze_answers.link_roles`): the first free cell that
a link from the place enters.

## 4. How many mazes the count needs

With too few mazes, the steps into a cell have more in common, by chance: a cell that happened to be
free in each of them. The rule is then too narrow. `steps.py` draws 40 lessons for each number of
mazes and counts what they give. A lesson fails with a reason before a training if a step of the
mazes of its test, a fifth as many others, is no link or does not have each common thing
(`inner.maze_moves`). The last column has the count of `experiments/maze_ways` for the same 40
draws: how often the ways give each link of the grid.

The small size, 3 rows and 4 columns (`logs/steps_small.log`):

| Mazes of a lesson | The rule of the grid, and nothing more | A step of the test is no link | A step of the test strays | Other things, and a training would start | Most neurons that must be on | Each link, in `experiments/maze_ways` |
|---|---|---|---|---|---|---|
| 5 | 0 of 40 | 33 | 6 | 1 | 75 | 0 of 40 |
| 10 | 0 of 40 | 31 | 7 | 2 | 56 | 0 of 40 |
| 20 | 0 of 40 | 29 | 7 | 4 | 40 | 0 of 40 |
| 50 | 17 of 40 | 8 | 10 | 5 | 17 | 30 of 40 |
| 100 | 38 of 40 | 1 | 1 | 0 | 12 | 39 of 40 |
| 300 | 40 of 40 | 0 | 0 | 0 | 12 | 40 of 40 |
| 2,000 | 40 of 40 | 0 | 0 | 0 | 12 | 40 of 40 |

The full size, 16 rows and 16 columns (`logs/steps_full.log`):

| Mazes of a lesson | The rule of the grid, and nothing more | A step of the test is no link | A step of the test strays | Other things, and a training would start | Most neurons that must be on | Each link, in `experiments/maze_ways` |
|---|---|---|---|---|---|---|
| 100 | 0 of 40 | 40 | 0 | 0 | 4,646 | 0 of 40 |
| 250 | 0 of 40 | 38 | 2 | 0 | 538 | 0 of 40 |
| 500 | 20 of 40 | 8 | 9 | 3 | 261 | 28 of 40 |
| 1,000 | 40 of 40 | 0 | 0 | 0 | 256 | 40 of 40 |
| 2,000 | 40 of 40 | 0 | 0 | 0 | 256 | 40 of 40 |
| 4,000 | 40 of 40 | 0 | 0 | 0 | 256 | 40 of 40 |

- **The mazes of a lesson are enough.** From 300 mazes at the small size and from 1,000 at the full
  size, each of 40 draws gives the rule of the grid and nothing more: one neuron that must be on for
  each cell, the neuron that says that the cell is free. A training has 2,000 mazes.
- **The free cell needs more mazes than the links.** With 50 mazes at the small size, 30 of 40 draws
  give each link, and 17 give the whole rule.
- **A lesson can pass the check with a wrong rule.** With few mazes, up to 5 of 40 lessons passed
  both checks with other common things than the rule of the grid: the mazes of the test had no step
  that shows it. A training would start with such a lesson. This is the count of the column before
  the last one.
- **The check after a training does not use the teacher either.** It reads mazes and ways.

## 5. The trainings are the same

With the rule of the grid, the targets of the count are the targets of the sum that a person wrote,
in each state: a test compares the two in random states at both sizes
(`tests/test_maze_answers.py`). So a training with the new lesson gets the same examples as before.
To see it, the four logs of the trainings of `experiments/maze_ways` ran again with the code of this
experiment, with the same arguments (`logs/train_small.log`, `logs/train_full.log`,
`logs/fresh_small.log`, `logs/fresh_full.log`): 6 seeds each, with the two chains of the maze and
the comparison of the learned model with the normal program. Each of the 76 lines is the line of the
log there but for its seconds. `experiments/maze_ways/README.md` has what these lines say: each
chain is solved for each of the 12 seeds at each size, and each learned model makes the moves of the
normal program with the order of the cells.

## 6. What this changes, and what is still by hand

The project asks for one training method that gives a model the rules of a task from examples, with
no step that a person designs for the task. Two limits stand in the way.

**Limit 1: a teacher gives the targets.**

- **Moved a little, for the maze.** Two conditions of a move come from the ways and no longer from a
  sum: that the search goes to a neighbor, and that the cell is free. The first was already found as
  the links.
- **Still written by a person for the maze:** that the search takes the first cell that it can
  enter, in the order of the cells, and that it has arrived if it is in the goal. A way gives no
  order of the neighbors of a cell.
- **The count finds conditions of one form only:** a neuron that is on each time, or off each time,
  for one choice. It cannot find "one of these neurons is on" but through the neurons that are off
  each time, and it finds no number, as "two clauses force this literal".
- **Sudoku and the formulas are as they were.** Their targets come from sums over the causes of the
  answers. No count of this kind ran for them: their states are made by hand from an answer, and not
  by the steps of an answer.
- **A grid of one row or one column gets a rule that is too narrow.** The cell at an end has one
  neighbor, and each step into it has this neighbor as the place of the search, which is thus never
  free. A search never has a free place, and a random state of a lesson can have one: the targets
  differ there. No model here is such a grid.

**Limit 2: people choose the layout.**

- **Not moved.** Which neurons a rule may read is still chosen by hand: the count gets the groups
  `here` and `free`, which are the groups that the chain `moves` reads. With the group of the goal
  too, it would find one more thing, that the search was never in the goal before a step, and the
  chain cannot read that.
- The states of the count are made by hand from a way: the search goes along the way with no step
  back. And the mazes are made up with knowledge of the grid.

**What a next step can be.**

- **The same count for the formulas and for Sudoku.** It needs states that the steps of an answer
  give, and choices in them: which value a variable or a cell gets.
- **The control and the memory of the search.** They read 16 of the 17 groups with a target, and
  they are hand-written in each task. As long as they are, these groups need targets.

## 7. How to run

Each command runs in the dev container, in this folder. `run.sh` writes the output of a script to a
log of `logs/`, with the command as its first line. `runs.sh` has the runs of the eight logs in
their order. The first four need no graphics card and take about three minutes. The last four are
the trainings of `experiments/maze_ways`: about 45 minutes with one graphics card and 16 threads.

```bash
./run.sh readers_small readers.py size=small
./run.sh steps_full steps.py size=full counts=100,250,500,1000,2000,4000 draws=40
./run.sh train_small ../maze_ways/train.py size=small seeds=0,1,2,3,4,5 device=cuda \
    compare=2000 threads=16
```

The docstring of each script has its arguments and the meaning of each key of a line. The tests of
`tests/test_fewer_targets.py` run `readers.py` and `steps.py` on the processor. Two of them read the
logs: one checks the numbers of this text, and one compares the four logs of the trainings with
those of `experiments/maze_ways`.
