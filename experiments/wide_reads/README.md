# What a block reads, from one rule and from runs of the model

**Short result.** A **block** is a set of neurons with the neurons that they read. The module has a
list of what each block reads, and each list is written by hand, with knowledge of the rules of the
task. Here one rule that knows no task gives what a block reads: each block reads the groups of its
list and each **given group** of its task that its own chain does not make. A given group is a group
of neurons that a list names as a source of a block of the chains of the task, and that no inner
block of the same chain makes (section 1). With the rule, a training can find weights that are right
in each example and wrong when the model runs. So runs of the model accept a training: a training
is **accepted** if the model with its weights solves each of 200 made-up problems that have an
answer. The check needs no teacher. For a maze it reads the ways of 2,000 made-up mazes, the 200 of
the runs and 1,800 more (section 3). A seed gets trainings until one is accepted.

The results, for the formulas and the maze, with the seeds 30 to 35 at two sizes of the model. A
**run of a seed** is one seed of one task at one size, with each of its trainings: there are 24
(sections 4 and 5).

- **Each run of a seed ends with an accepted training.** 20 of the 24 are accepted at their first
  training, 3 at their second and 1 at its third: 29 trainings, of which 24 are accepted. Each of
  the 29 solves each chain.
- **Each accepted model makes the moves of the normal program.** The model of each of the 24
  accepted trainings gives the answer of the normal program and makes its guesses or its moves in
  the same order, for each problem of its comparison. Over the 24 models, these are 72,000 of
  72,000 comparisons of a model with a formula and 48,000 of 48,000 with a maze. A model has 2,000
  to 10,000 problems, and the 6 models of one task and size have the same problems. The program of
  the maze has the order of the directions of the learned model (section 4). No acceptance reads
  this comparison.
- **The runs reject what a lesson cannot see.** The 5 other trainings solve each chain too: 0 of
  their 27,442,388 examples are wrong, in their lessons, their tests and the states of the teacher.
  In runs they are wrong: 181, 172, 115, 43 and 3 of 200 runs are good, and none of them gives the
  answer of the normal program for each problem of its comparison.
- **The formulas end with no weight from a group more.** The tables of each of the 12 accepted
  trainings of the formulas have no weight from a group that the rule adds. The 3 rejected ones have
  such weights: the blocks `force` and `pick` read `alive`.
- **The maze ends with two groups more.** In each of the 14 trainings of the maze, the block `move`
  has weights from `here` and from `free`, two groups that its list does not have. 12 of these
  trainings are accepted and 2 are rejected, so these weights alone do not tell the two apart.
- **The lists of the module pass the same acceptance.** With the lists in the place of the rule,
  each of the 24 runs of a seed is accepted at its first training.
- **A second draw of seeds has the same result.** The seeds 40 to 45 ran one time, after the last
  change of the code. Each of their 24 runs of a seed with the rule ends with an accepted training,
  20 at the first training and 4 at the second, and each accepted model makes the moves of the
  normal program. The runs reject 4 trainings, which have 0 wrong examples (section 6).

The maze has fewer different trainings than these numbers say. Its larger chain learns the weights
of one cell with a grid of 3 by 4 cells at both sizes, with the same lesson and the same seed. So
the 7 trainings of the maze at the full size have the lessons and the first weights of the small
size again, and the rejected training of the seed 34 is one training at two sizes (section 4).

What this does not do:

- **The groups of a task still come from the lists.** The rule takes away the choice of the groups
  of each block. The groups that it gives are those that the lists name as sources for the chains
  of the task. A lesson has values for other groups too, the targets of the chains. The rule gives
  a target to another block only if a list names it as a source: `force` and `pick` of the formulas
  are such targets, and `can_move` and `arrived` of the maze are not.
- **The chains are by hand.** Which blocks train together, which neurons are inner, and which inner
  block a block reads are as before. So are the examples and the settings of each chain.
- **Sudoku is not here.** Two of its three chains that train from answers allow one given group
  only, and the script has the formulas and the maze (section 7).
- **The acceptance has problems with an answer only.** A run on a problem with no answer has no
  check here. The comparison with the normal program has such problems, and no acceptance reads it
  (section 4).
- **A training more costs time.** A seed with a rejected training trains each chain again.

## The words

- A **group** is a set of neurons of the model with a name. Examples from the formulas: `alive` has
  a neuron for each literal, which is on while the search has not made the literal false, and
  `tight` has a neuron for each clause.
- A **block** is a set of neurons with the neurons that they read: its **sources**, which are
  groups. A **chain** is a set of blocks that one training solves together. An **inner** block is a
  block of a chain for which no example has a target: the training must find what its neurons say.
- A **lesson** is the set of the examples of a training. An example is one state of a search: a
  value for each neuron of some groups, and the target of each neuron of the chain that has one. A
  **given group** is a group for which a lesson has values, and which a block of a chain reads. The
  lessons here come from made-up problems and their answers, with no teacher
  (`experiments/formula_answers`, `experiments/maze_ways`).
- The **hand-written** weights are the weights written by hand for the model before any training.
  The **learned** model has the weights of the trained chains in their place.
- A **run** is the model on one problem: it reads the problem as tokens, and then it searches,
  round by round, until nothing changes. In a round, a neuron reads what the other neurons gave in
  the round before.
- A chain is **solved** if a training gives whole numbers that give each target of each example. A
  **seed** sets the random numbers of a training: the problems, the states and the first weights.
  A **training** here trains each chain of a task one time, and a **run of a seed** is the
  trainings of one seed of one task at one size, until one is accepted.
- The **normal program** is the same search as plain code (`sat.dpll`, `maze.escape`). The
  **teacher** is its rule function, which says in each state what each neuron must give. No
  training and no acceptance here asks the program or the teacher. Both are checks after.
- The **small** model has formulas with up to 5 variables and 8 clauses, and mazes of 3 by 4
  cells. The **full** model has up to 50 variables and 240 clauses, and mazes of 16 by 16 cells.

## 1. The rule

The lists of the module (`trained.BLOCKS`) say, for example, that the block `pick` of the formulas
reads the inner block `free`, and that `free` reads `alive`. The rule (`inner.wide_blocks`):

1. The **given groups** of a task are the sources of the blocks of its chains that no inner block
   of the same chain makes (`inner.given_groups`). The target of one chain can be a given group of
   another chain.
2. Each block of a chain reads its own sources, and then each given group of the task that is no
   target of a block of its own chain.
3. One kind of group is left out: a group from which the hand-written model has weights to the
   neurons of the block. A training leaves such weights as they are. No block of the formulas or of
   the maze has such a group.

Steps 1 and 2 read the names of the groups in the lists only. Step 3 reads the weights of the
hand-written model, and it changes nothing for the two tasks here. The two tables have what the
rule gives.

**The formulas.** The given groups are `alive`, `tight`, `force`, `decide`, `undecide` and `pick`.

| Block | Chain | Reads by its list | Reads more by the rule |
|---|---|---|---|
| `free` (inner) | `values` | `alive` | `tight`, `decide`, `undecide` |
| `force` | `values` | `free` | `alive`, `tight`, `decide`, `undecide` |
| `pick` | `values` | `free` | `alive`, `tight`, `decide`, `undecide` |
| `empty` (inner) | `conflict` | `tight` | `alive`, `force`, `decide`, `undecide`, `pick` |
| `sound` | `conflict` | `empty` | `alive`, `tight`, `force`, `decide`, `undecide`, `pick` |
| `writes` | `writes` | `force`, `decide`, `undecide` | `alive`, `tight`, `pick` |
| `can_branch` | `can_branch` | `pick` | `alive`, `tight`, `force`, `decide`, `undecide` |

**The maze.** The given groups are `here`, `free` and `arrive`.

| Block | Chain | Reads by its list | Reads more by the rule |
|---|---|---|---|
| `option` (inner) | `moves` | `here`, `free` | `arrive` |
| `move` | `moves` | `option` | `here`, `free`, `arrive` |
| `can_move` | `moves` | `move` | `here`, `free`, `arrive` |
| `enters` | `moves` | `move` | `here`, `free`, `arrive` |
| `arrived` | `arrived` | `arrive` | `here`, `free` |

The rule gives the 7 blocks of the formulas 30 groups more, and the 5 blocks of the maze 12.

## 2. Why a lesson cannot check the reads

In a run, a neuron reads what the other neurons gave in the round before. So an inner neuron
gives its output one round after the groups that it reads, and a block that reads the inner neuron
follows one round later again. The lists keep this order. The block `pick` of the formulas reads
`free` only, and `free` reads `alive`: when `alive` changes, `free` follows in the next round, and
`pick` in the round after that. `pick` never reads a new `alive` next to an old `free`.

A lesson does not have rounds. An example is one state, with the value of each group at rest. With
the rule, `pick` reads `free` and also `alive`, the group that `free` reads. A training can then
give the weights another form: `free` says another thing, and `pick` takes a part of what it needs
from `alive` itself. In each state at rest, the outputs are the same. In a run, `pick` then reads a
new `alive` next to a `free` that is one round old.

The logs have such trainings. In `logs/sat_small_wide.log`, the first two trainings of the seed 34
solve each of the four chains. The block `force` has 10 weights from `alive` and `pick` has 15, and
the tables of `free`, `force` and `pick` have 10, 20 and 30 weights where the hand-written ones have
15, 10 and 15. Of 200 runs, 181 and 172 are good. The third training of the seed has no weight from
a group more and 200 good runs. The seed 35 of `logs/sat_full_wide.log` is the same case at the full
size: 100 and 1,275 weights from `alive`, and 115 good runs of 200.

That the rounds are the cause is a reading of these weights, and no log of this folder measures
it. The logs show the weights and the runs. They do not show in which round a run goes wrong. A
trace of one such model of an earlier trial, which is not in this folder, had its first other round
one round after a change of `alive`: `pick` was on one round before that of the hand-written model.

So a list of the module says more than which groups matter for a block. It also keeps a block away
from a group that would let it be early. The maze shows that a count of the weights is no check for
this. Its block `move` reads `here` and `free` after each training, the accepted ones and the
rejected ones, and the logs do not say what is different in the rejected ones.

## 3. The acceptance by runs

A seed has trainings until one is accepted, 8 at most (`train.py`). A training trains each chain of
the task with the settings of the training script of the task (`experiments/formula_answers`,
`experiments/maze_ways`), and with another lesson and other first weights than the training before.
If each chain is solved, the model with the learned tables runs on 200 made-up problems that have an
answer each. The training is **accepted** if each of the 200 runs is good:

- **A formula.** The run stops with a value for each variable, and the values make each clause of
  the formula true. The check reads the formula and the values.
- **A maze.** The run stops, and its moves make a way from the start to the goal: no wall, no cell
  two times, and the cells that the model marks are the cells of the way. Each step of the way is a
  **link**: a pair of two cells of which the second follows the first in a way of the made-up mazes
  (`maze_answers.links`). The check is not told which cells are neighbors. A move that the run
  takes back has the same check: it goes to no wall, and by a link.

The links of a maze come from the ways of 2,000 made-up mazes: the 200 mazes of the runs and 1,800
more, drawn with them. So the acceptance of the maze reads more answers than it has runs. It needs
them: with the ways of few mazes, some steps of the grid are in no way, and a right run with such a
step is then not good. A test has this case with the ways of 25 mazes
(`tests/test_wide_reads.py`).

The problems are drawn as those of a lesson, with a seed that no lesson has. The same problem can
be in a lesson and in the acceptance: the small size has few different problems. The hand-written
model has 200 good runs of 200 for each seed of each log, so the acceptance rejects no training for
a reason that this model would have too.

## 4. The runs

The four logs have the seeds 30 to 35, with the rule (`reads=wide`). No trial that chose the rule or
the acceptance had these seeds. The rule was fixed before any run. The acceptance was fixed after
trials with other seeds on the processor and on the graphics card, which are not in this folder.
One check of the acceptance of the maze is newer than the first two runs of these seeds: the check
of a move that a run takes back, which came from a review (section 8). It changes no line of the
logs. The logs are the third run of these four commands: section 8 has the two earlier ones.
Section 6 has other seeds, which ran one time, after this change.

| Log | Runs of a seed with an accepted training | The accepted training of each seed | Trainings | Rejected |
|---|---|---|---|---|
| `logs/sat_small_wide.log` | 6 of 6 | 1, 1, 1, 1, 3, 1 | 8 | 2 |
| `logs/sat_full_wide.log` | 6 of 6 | 1, 1, 1, 1, 1, 2 | 7 | 1 |
| `logs/maze_small_wide.log` | 6 of 6 | 1, 1, 1, 1, 2, 1 | 7 | 1 |
| `logs/maze_full_wide.log` | 6 of 6 | 1, 1, 1, 1, 2, 1 | 7 | 1 |

Each of the 29 trainings solves each chain of its task, with 0 wrong examples of 143,984,992: the
examples of the lesson and of its test, and the states of the teacher and of its test, counted for
each chain. The hand-written model has 200 good runs of 200 on the problems of the acceptance of
each seed.

**The accepted trainings.** The comparison runs the model and the normal program on the sets of
problems of the training script of the task, 2,000 of each set. A model of the small size has one
set, and a model of the full size has 5 sets of formulas or 3 sets of mazes. The sets have a seed
of their own, so the 6 accepted models of a log have the same problems. A row of the table counts a
problem one time for each of the 6 models: it has 6 times the problems of one model.

| Log | Problems | Same answer | Same guesses or moves | Weights from a group more |
|---|---|---|---|---|
| `logs/sat_small_wide.log` | 12,000 | 12,000 | 12,000 | none |
| `logs/sat_full_wide.log` | 60,000 | 60,000 | 60,000 | none |
| `logs/maze_small_wide.log` | 12,000 | 12,000 | 12,000 | `move`: 12 or 24 from `here`, 12 from `free` |
| `logs/maze_full_wide.log` | 36,000 | 36,000 | 36,000 | `move`: 256 from `here`, 256 from `free` |

The program of the maze has the order of the directions of the learned model, as in
`experiments/maze_ways`. With the order of the hand-written model, the program finds another way in
a part of the mazes: the 12 accepted models then have the same answer in 27,666 of the 48,000
comparisons, and the same moves in 9,972. The logs have both counts.

One accepted training of the maze has two weights from `here` for each cell, 24 of them: the second
one of the seed 34 at the small size. Each other one has one weight for each cell, 12 at the small
size and 256 at the full size. This training is the one that does not repeat on the graphics card:
at the full size it has one weight for each cell here, and it had two in the earlier runs
(section 8).

**The rejected trainings.** Each one solves each chain, and 0 of its examples are wrong.

| Log | Seed | Training | Examples, 0 wrong | Good runs of 200 | Same answer | Weights from a group more |
|---|---|---|---|---|---|---|
| `logs/sat_small_wide.log` | 34 | 1 | 8,015,680 | 181 | 1,926 of 2,000 | `force`: 10 from `alive`. `pick`: 15 from `alive` |
| `logs/sat_small_wide.log` | 34 | 2 | 8,015,736 | 172 | 1,908 of 2,000 | `force`: 10 from `alive`. `pick`: 15 from `alive` |
| `logs/sat_full_wide.log` | 35 | 1 | 8,243,216 | 115 | 2,555 of 10,000 | `force`: 100 from `alive`. `pick`: 1,275 from `alive` |
| `logs/maze_small_wide.log` | 34 | 1 | 1,484,406 | 43 | 0 of 2,000 | `move`: 12 from `here`, 12 from `free` |
| `logs/maze_full_wide.log` | 34 | 1 | 1,683,350 | 3 | 0 of 6,000 | `move`: 256 from `here`, 256 from `free` |

**The trainings of the maze at two sizes.** The chain `moves` of the maze learns the weights of one
cell with a grid of 3 by 4 cells, at both sizes of the model, with the same lesson and the same seed
(`experiments/maze_ways`). The full size then checks these weights at each cell of its grid. So a
training of the full size has the lesson and the first weights of the training of the small size
again. A **descent** is one fit of a chain from first weights: a chain that is not solved after a
descent starts again with other first weights, 8 times at most. In 6 of the 7 pairs, the chain
`moves` has the same number of descents at
both sizes: 4, 2, 2, 6, 3 and 1. The second training of the seed 34 has 5 descents at the small
size and 7 at the full size: it is the training that does not repeat on the graphics card
(section 8). The maze so has 7 lessons of this chain with their first weights, not 14, and one
rejected training, seen at two sizes.

**The cost.** With the rule, the chain `moves` needs more descents: 23 in the 7 trainings of the
small size, where the lists need 8 in 6 trainings (section 5). The chains of the formulas need 36
descents in 8 trainings at the small size, where the lists need 27 in 6. Section 6 has the descents
of each log of both draws: the formulas do not need more descents in each of them.

## 5. The lists of the module in the same script

The same script with the lists of the module (`reads=own`), the same seeds and the same acceptance:

| Log | Runs of a seed with an accepted training | The accepted training of each seed | Same answer | Same guesses or moves |
|---|---|---|---|---|
| `logs/sat_small_own.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 12,000 of 12,000 | 12,000 |
| `logs/sat_full_own.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 60,000 of 60,000 | 60,000 |
| `logs/maze_small_own.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 12,000 of 12,000 | 12,000 |
| `logs/maze_full_own.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 36,000 of 36,000 | 36,000 |

So the acceptance rejects no training of the lists here, and the 5 rejected trainings of section 4
come with the rule. A training of the lists has the lesson of the training of the rule with the same
seed: the lessons do not read what a block reads.

## 6. A second draw: the seeds 40 to 45

The eight commands again, with the seeds 40 to 45: the logs `logs/<name>_40.log`. No run before had
these seeds with this script, and the logs are their one run. The code is that of this folder,
after each change of the rule and of the acceptance.

**With the rule.** Each of the 24 runs of a seed ends with an accepted training: 20 at the first
training and 4 at the second. These are 28 trainings. Each one solves each chain, with 0 wrong
examples of 135,752,066.

| Log | Runs of a seed with an accepted training | The accepted training of each seed | Trainings | Rejected | Same answer | Same guesses or moves |
|---|---|---|---|---|---|---|
| `logs/sat_small_wide_40.log` | 6 of 6 | 2, 1, 2, 1, 1, 1 | 8 | 2 | 12,000 of 12,000 | 12,000 |
| `logs/sat_full_wide_40.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 6 | 0 | 60,000 of 60,000 | 60,000 |
| `logs/maze_small_wide_40.log` | 6 of 6 | 2, 1, 1, 1, 1, 1 | 7 | 1 | 12,000 of 12,000 | 12,000 |
| `logs/maze_full_wide_40.log` | 6 of 6 | 2, 1, 1, 1, 1, 1 | 7 | 1 | 36,000 of 36,000 | 36,000 |

The two last columns are of the accepted models, counted as in section 4: a problem counts one time
for each of the 6 models of a log. Each of the 12 accepted trainings of the formulas has no weight
from a group more. In each of the 14 trainings of the maze, the block `move` has one weight from
`here` and one from `free` for each cell: 12 and 12 at the small size, 256 and 256 at the full
size.

**The rejected trainings.** Each one solves each chain, and 0 of their 19,192,942 examples are
wrong.

| Log | Seed | Training | Examples, 0 wrong | Good runs of 200 | Same answer | Weights from a group more |
|---|---|---|---|---|---|---|
| `logs/sat_small_wide_40.log` | 40 | 1 | 8,015,240 | 183 | 1,926 of 2,000 | `force`: 10 from `alive`. `pick`: 15 from `alive` |
| `logs/sat_small_wide_40.log` | 42 | 1 | 8,015,768 | 188 | 1,926 of 2,000 | `force`: 10 from `alive`. `pick`: 15 from `alive` |
| `logs/maze_small_wide_40.log` | 40 | 1 | 1,483,880 | 38 | 0 of 2,000 | `move`: 12 from `here`, 12 from `free` |
| `logs/maze_full_wide_40.log` | 40 | 1 | 1,678,054 | 0 | 0 of 6,000 | `move`: 256 from `here`, 256 from `free` |

The two rejected trainings of the maze have one lesson and the same first weights: one training at
two sizes, as in the first draw.

**With the lists.** Each of the 24 runs of a seed is accepted at its first training.

| Log | Runs of a seed with an accepted training | The accepted training of each seed | Same answer | Same guesses or moves |
|---|---|---|---|---|
| `logs/sat_small_own_40.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 12,000 of 12,000 | 12,000 |
| `logs/sat_full_own_40.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 60,000 of 60,000 | 60,000 |
| `logs/maze_small_own_40.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 12,000 of 12,000 | 12,000 |
| `logs/maze_full_own_40.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 36,000 of 36,000 | 36,000 |

**Both draws.** With the rule, 48 of 48 runs of a seed end with an accepted training: 40 at the
first training, 7 at the second and 1 at the third. The runs reject 9 of the 57 trainings: 5 of the
formulas, and 4 of the maze, which are 2 lessons at two sizes each. Each of the 48 accepted models
gives the answer of the program and makes its guesses or moves for each problem of its comparison:
144,000 comparisons of a model with a formula and 96,000 with a maze. None of the 9 rejected models
does.

**What the seeds share.** For the maze, the test of a lesson has mazes of another seed: the 400
test mazes of a seed are the first 400 of the 2,000 lesson mazes of the seed 5 higher. So the
lesson of the seed 35 has the test mazes of the seed 30, the lesson of the seed 40 those of the
seed 35, and the lesson of the seed 45 those of the seed 40. The two draws so share the mazes of
one test. A sum of examples over the seeds is thus not a count of different examples. The formulas
do not have this: the test formulas of a seed are not the first lesson formulas of the seed 5
higher. The problems of the acceptance have other seeds than each lesson and each test
(`tests/test_wide_reads.py`).

**The descents of both draws.** The descents of each chain of a log together, with the trainings of
the log:

| Task and size | Seeds | With the rule: trainings, descents | With the lists: trainings, descents |
|---|---|---|---|
| Formulas, small | 30 to 35 | 8, 36 | 6, 27 |
| Formulas, full | 30 to 35 | 7, 35 | 6, 31 |
| Maze, small | 30 to 35 | 7, 30 | 6, 14 |
| Maze, full | 30 to 35 | 7, 32 | 6, 14 |
| Formulas, small | 40 to 45 | 8, 33 | 6, 29 |
| Formulas, full | 40 to 45 | 6, 25 | 6, 35 |
| Maze, small | 40 to 45 | 7, 33 | 6, 14 |
| Maze, full | 40 to 45 | 7, 36 | 6, 14 |

The maze needs more than two times the descents with the rule, in each of its 4 rows. The formulas
need more descents with the rule in 3 rows and fewer in 1. So the logs show a cost in descents for
the maze. For the formulas they show the cost of the rejected trainings only.

## 7. What this changes, and what is still by hand

Before, each block of the two tasks had a list of its groups, chosen by hand for the rule of the
block. Now one rule gives the groups of the 12 blocks, and it reads no rule of a task. The price is
a check that a lesson cannot give: runs of the model on problems with an answer.

Still by hand:

- The groups of a task. The rule gives a block the groups that the lists name as sources for the
  chains of the task. A lesson has values for other groups too: `can_move` and `arrived` of the
  maze are targets that no list names as a source. The rule gives them to no block.
- The chains: which blocks train together, which are inner, and which inner block a block reads.
- The examples of a lesson and the settings of each chain.
- Sudoku. The lessons of two of its three chains that train from answers have one given group
  only, and the code refuses a chain with more (`inner._cause_form`, `inner._forced_form`). The
  hand-written model has weights from the candidates to the neurons of the block `writes` of the
  third chain, which a training leaves as they are: step 3 of the rule is for this block.

The acceptance is a part of the training now, so its 200 problems are no test of the result. The
comparison with the normal program is the test, and it has problems with no answer too.

## 8. How to run

`runs.sh` has the runs of the logs, in their order. The fit of a training is on the graphics card,
and each run of the model is on the processor.

```bash
cd experiments/wide_reads
./runs.sh
```

The script `train.py` has the arguments in its first lines. Each log is a run of a command of
`runs.sh` through `run.sh`, with up to four runs on the graphics card at a time. The code of the
runs is the code of this folder.

**The earlier runs of the seeds 30 to 35.** The logs of these seeds are the last of three runs of
the four commands with the rule, and the last of two runs of the four commands with the lists.

| Run | Logs | The code of the run |
|---|---|---|
| First | `logs/first/`: the 4 logs with the rule | The script took the value 50 of the argument `tries`, which it now refuses. The acceptance of the maze had no check of a move that a run takes back |
| Second | `logs/second/`: the 8 logs | The acceptance of the maze had no check of a move that a run takes back. The script left the wider reads in the module after its trainings, which changes no run of one command |

A review of this work found the missing check after the second run: a model could go into a wall,
go back, and have a good run. The acceptance now checks each move (section 3).

Each of the 341 lines of the second run is the line of the log here but for the seconds, but two
lines of `maze_full_wide.log`. Each of the 181 lines of the first run is the line of the log here
but for the seconds, but two lines of `maze_small_wide.log` and two of `maze_full_wide.log`. Each
of these lines is of one training: the second one of the seed 34 of the maze. Its chain `moves`
ends after 5 or after 7 descents, and its block `move` then has two weights or one weight from
`here` for each cell:

| Run | Small size: descents, weights from `here` | Full size: descents, weights from `here` |
|---|---|---|
| First | 7 descents, 12 weights | 5 descents, 512 weights |
| Second | 5 descents, 24 weights | 5 descents, 512 weights |
| The logs here | 5 descents, 24 weights | 7 descents, 256 weights |

The training was accepted each of these 6 times, with 200 good runs of 200, and its model gave the
answers and the moves of the program each time. So a training on the graphics card does not repeat
in each number. Each other training has the same line in each run, with the new check of the
acceptance too: the check changes the result of no training of these seeds that repeats. The three
runs are one draw of the trainings, not three. Section 6 has a second draw.

**A run that ended early.** In the second run, the command of `sat_full_own` ran two times. The
first time it ended with no memory left on the graphics card, next to three other runs of the full
size, before its first training ended. `logs/second/sat_full_own.log` is the second time, with the
same command.

The tests of the rule, of the acceptance and of the script are in `tests/test_wide_reads.py`, and
the tests of this text against the logs are in `tests/test_wide_reads_logs.py`.
