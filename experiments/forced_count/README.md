# The forced digit of a cell of Sudoku, from a count of the answers

A training of this project with no teacher makes the **target** of a neuron from the answers of
the problems of a lesson. Until now a person wrote this step as a **sentence**: a short rule that
reads the causes of the answers. `../search_sentences` has the five sentences in one module. This
experiment takes the first sentence out of one target: the target of the neurons `naked` of
Sudoku. Such a neuron says that a digit is the only one that is left in its cell.

**Short result**

- **What is new.** With the option `forced`, the target of a neuron `naked` is a **count** of the
  answers of the lesson: the candidate is alive, an answer of the lesson is inside the state, and
  each answer inside has the candidate (`sentences.forced`). No cause and no sentence goes into
  the target. The lesson has no state of a puzzle or of a search. A person wrote a recipe for
  its states: for each cell, each subset of the candidates of the cell, with each candidate of
  each other cell. These are 256 states for 16 cells, and 41,472 states for 81 cells.
- **Result: 24 of 24 runs.** For 12 seeds at each of two sizes, the first training gives the
  table of the hand-written model, and the teacher finds 0 wrong of 27,088,182 states of its
  own. Six of the seeds at each size, 100 to 105, ran one time, after each choice of the code.
- **The chain needs the cells as its sites.** With the cells as the **sites**, a neuron reads
  the candidates of its own cell only, and the weights of a cell are the weights of each other
  cell. A training then has one weight for each pair of digits: 16 at the small size and 81 at
  the full size. This is also what the hand-written table reads. With one site, a neuron reads
  each candidate of the grid and no two weights are tied. Then the count
  as the target solves 3 of 6 seeds at the small size and 0 of 6 at the
  full size. The earlier lesson solved 6 of 6 at each size without shared weights
  (`../guess_inside`). It has the sentence as its target, and 900,000 states of searches,
  random states and states with few candidates. In the states of the recipe the count and the
  sentence give the same targets, so the two lessons differ by their states.
- **The count is the sentence only in these states.** The recipe shows the count one cell at a
  time, and there the count names the candidate that is alone in its cell. In a state of a
  search it gives other numbers. With one answer of the lesson inside the state, it names
  each candidate of that answer. With no answer of the lesson inside, it names none. So the
  recipe has a part of what the sentence had: a person chose states in which the count is
  the rule.
- **The check of the teacher has no input that a site did not see.** A neuron of a site reads
  the candidates of one cell, and the lesson has each of the 16 sets of candidates that a cell
  of the small grid can have, and each of the 512 of the full grid. Nearly each state of the
  teacher is new as a whole state. No state of it is new for a site. The check says that the
  sites and the table are right. It does not say what the chain does with a new input: for a
  site there is none.
- **The first sentence is still in the lessons of Sudoku.** The chain `writes` reads the role
  `naked` as an input of its lesson, and the sentence gives this input. The target of that
  chain also counts a candidate as written if it is the only one that is left of a row, a
  column or a box, and the sentence says this too. This experiment changes neither.
- **Against the two limits of the project** (section 6). Limit 1, the targets: one more target
  is a count of the answers and not a sentence. Limit 2, the layout: it grew, by the recipe of
  the states and by the sites.

## 1. The words

- The **model** is one net of neurons of the BDH family. It solves a Sudoku by a search inside
  the model, and a person wrote the search. A **small** model has a grid of 16 cells with the
  digits 1 to 4. A **full** model has 81 cells and the digits 1 to 9.
- A **candidate** is one digit in one cell. The small grid has 64 candidates, and the full grid
  729. A **state** of the search says which candidates are **alive**: the search did not remove
  them.
- An **answer** is a solved grid. An answer is **inside** a state if each of its candidates is
  alive in the state. The answer of a cell is one candidate of the cell.
- A **cause** is a set of candidates of which each answer has exactly one. A search over the
  answers of a lesson finds the causes, with no rule of the puzzle (`answers.causes`). For
  Sudoku they are the cells, and the digits of each row, column and box.
- A cause is a **place** if its candidates are one cell. The lesson is given the cell of each
  candidate: the candidate of a digit in a cell has the number cell * side + digit, and a
  person wrote this number. No search finds the cells.
- A **target** is the value that a neuron must have in a state of a lesson. The **teacher** is
  the rule function of a normal search program. It gives no target here. It is a check after
  a training.
- A **chain** is a set of blocks of neurons that one training solves together. The chain of this
  experiment is the block `naked`: one neuron for each candidate. A chain is **solved** if the
  whole numbers of its weights give the target of each example of its lesson.
- A **site** is a place where the same work is done. The weights of the sites of a chain are
  tied: a training has one set of weights for all sites. A chain with **one site** has no tied
  weights.
- The **hand-written table** is the table of weights of the block in the model that a person
  wrote. In it, a neuron of `naked` reads the candidates of its own cell only.

## 2. The count

The first sentence (`sentences.single`) says: a candidate is **single** in a cause if it is alive
and no other candidate of the cause is alive. For the cause of a cell this is the target of
`naked` in each earlier lesson.

The count (`sentences.forced`) reads no cause. It reads a state and the answers of the lesson:

1. Take the answers that are inside the state.
2. If there is none, no candidate is forced.
3. A candidate is **forced** if it is alive and each of these answers has it.

Three states of the small grid show what the count says. The lesson has the answers of 2,000
puzzles.

| State | Answers inside | The count | The first sentence, for the cells |
|---|---|---|---|
| The cell 0 has the digit 3 only. Each other cell has each digit. | each answer with a 3 in the cell 0 | the 3 in the cell 0 is forced, and no other candidate | the same |
| The cell 0 has the digits 1 and 3. Each other cell has each digit. | each answer with a 1 or a 3 in the cell 0 | no candidate is forced | the same |
| A random state with one answer of the lesson inside, in which each cell still has two digits or more. | one answer | each of the 16 candidates of that answer is forced | no candidate is alone in its cell |

The first two states have a part of one cell and all of each other cell. In such states the count
and the sentence say the same, if the lesson has enough answers: each digit must be in each cell
in an answer, and no candidate of another cell may be in each answer that has a given digit in
the cell. A test has an example with too few answers: with the answers of 30 puzzles of the small
grid, 5 of the targets of the count are not those of the sentence
(`tests/test_forced_count.py`). The logs have this number for each seed as `other`. It is 0 in
each run.

The third state shows why a lesson with the count does not have states of a search. There the
count says what follows from the answers of the lesson after any number of steps, and a neuron
of `naked` reads one cell. The count also knows the answers of the lesson only: the 2,000
puzzles of a seed of the small grid have 96 of its 288 answers, so a candidate that the count
names can be one that the rules do not force. In an end of a search that is not the answer,
the count names no candidate, and the sentence still names some.

## 3. The lesson

**The states.** For each cause that is a place and each subset of its candidates, the lesson has
one state: this subset of the cell, and each candidate of each other cell
(`answers.subset_states`, `inner._forced_states`). The small grid has 16 cells with 16 subsets
each, which are 256 states. The full grid has 81 cells with 512 subsets each, which are 41,472
states. The state with each candidate is there once for each cell. No state comes from a puzzle
or from a search, and no state depends on the seed.

**The targets.** The count over the answers of the 2,000 puzzles of the seed. In each run, 64
targets of the small grid are 1 and 729 of the full grid: one for each candidate, in the state
in which it is alone in its cell.

**The test of a lesson.** It has the same states. Its targets are the count over the answers of
400 other puzzles. So the test says if other answers give the same count. It does not say what
the chain does in other states.

**The sites.** With `sites=places`, the causes that are a place are the sites of the chain
(`inner.PLACE_NAKED`). A neuron then reads the candidates of its own cell, and the weights of a
cell are those of each other cell. With `sites=one`, a neuron reads each candidate of the grid,
and no two weights are tied (`inner.ANSWER_NAKED`, the chain of `../guess_inside`).

**The check.** After a training, the teacher gives its own `naked` for the states of 2,000
searches, 300,000 random states and 600,000 states with few candidates, and for a second set of
a fifth of this size with other puzzles. These are the states of the check of
`../guess_inside/naked.py` for the same seed. No training reads them.

## 4. The runs

`runs.sh` has the commands, and `logs/` has their output. Each run is on a graphics card, with
2,000 puzzles for a seed.

| Log | Target | Sites | Size | Seeds | Solved | Trainings of a seed | States of a lesson | Hand-written table | Wrong for the teacher, solved seeds |
|---|---|---|---|---|---|---|---|---|---|
| `forced_small` | count | the cells | small | 0 to 5 | 6 | 1 | 256 | 6 of 6 | 0 of 6,592,327 |
| `forced_full` | count | the cells | full | 0 to 5 | 6 | 1 | 41,472 | 6 of 6 | 0 of 6,951,161 |
| `one_small` | count | one | small | 0 to 5 | 3 | 3 to 8 | 256 | 3 of 6 | 0 of 3,296,531 |
| `one_full` | count | one | full | 0 to 5 | 0 | 8 | 41,472 | 0 of 6 | no seed solved |
| `sentence_small` | sentence 1 | the cells | small | 0 to 5 | 6 | 1 | 900,000 | 6 of 6 | 0 of 6,592,327 |
| `sentence_full` | sentence 1 | the cells | full | 0 to 5 | 6 | 1 | 900,000 | 6 of 6 | 0 of 6,951,161 |
| `fresh_small` | count | the cells | small | 100 to 105 | 6 | 1 | 256 | 6 of 6 | 0 of 6,592,592 |
| `fresh_full` | count | the cells | full | 100 to 105 | 6 | 1 | 41,472 | 6 of 6 | 0 of 6,952,102 |

- **The count with the cells as the sites** (`forced_*`, `fresh_*`). Each run is solved in
  its first training, and its table is the hand-written one: 256 weights that are not 0 at the
  small size, and 6,561 at the full size. The teacher finds no wrong state. The seeds 100 to
  105 have other states of the check than the seeds 0 to 5.
- **The count with one site** (`one_*`). At the small size, the seeds 1, 3, 5 are solved, in
  their trainings 3, 6, 6. Their table is the hand-written one, and the teacher finds no wrong
  state. Each of the 36 other trainings of the small size is stopped by the module at its
  first check: more than a tenth of the states of the lesson are mistakes there (`give_up` of
  `inner.SHARED`; `../guess_inside` describes this check). At the full size no seed is solved.
  47 of the 48 trainings of the full size end with whole numbers that are wrong in 729 states
  of the lesson, and the module stopped 1. The full lesson has 729 states with a target of 1,
  less than a tenth of its 41,472 states, and the small lesson has 64 of 256. The log does not
  say which states are wrong. A line of a seed that is not solved has a check of the teacher
  if its last training ended with whole numbers. 5 lines of the full size have one, and the
  teacher finds 5,307,832 of their 5,791,605 states wrong. This is the check of wrong
  numbers, and the table leaves it out: its last column has the solved seeds only.
  Two things differ between a neuron with weights of its own and a neuron of a site. The
  first reads each candidate of the grid, 64 or 729, and the second reads the 4 or 9
  candidates of its cell. The lesson has one state in which the first must be on, and the
  tied weights of the second have 16 or 81 such states, one for each cell. No run tests which
  of the two makes the difference.
- **The sentence with the cells as the sites** (`sentence_*`). This is the control for the
  sites: the lesson of the earlier experiment, with its 900,000 states of searches, random
  states and states with few candidates, and with tied weights. Each of the 12 runs is solved
  in its first training, with the hand-written table, and the teacher finds no wrong state.
  With one site, the same lesson took 1 to 4 trainings of a seed at the full size
  (`../guess_inside/logs/naked_full.log`).
- **The sentence with one site** is the lesson of `../guess_inside/naked.py`, and
  `../guess_inside/logs/` has its runs: 6 of 6 seeds are solved at each size.
  `logs/before_small.log` is that script with the code of this experiment: 6 of 6 lines are
  the lines of the earlier log but for their seconds.

## 5. What the runs do not show

- **No input of a site is new in the check.** `teacher_new` of a line counts the states of the
  teacher that are no state of the lesson: 26,991,816 of the 27,088,182 states of the runs with
  the cells as the sites. This counts whole states. A site reads one cell, and the lesson has
  each set of candidates that a cell can have. So each input of a site in the check is an input
  of the lesson.
- **The count is not tested outside the recipe.** No run has the count as a target in a state of
  a search. Section 2 says why it is not the sentence there.
- **The lessons have many answers.** Each run has the answers of 2,000 puzzles. At the small
  size these are 96 different answers of a seed, of the 288 that the small grid
  has. No run has fewer puzzles. A test shows that 30 puzzles of the small grid are too few.
- **The seeds 0 to 5 were not free of choices.** This is the account of the author, and no log
  shows it. Trials with the seed 0 came before the form of the lesson, and a first batch with
  the seeds 0 to 5 ran before the last change of the code, which bounds the memory of the
  count and changes no number. The runs of the seeds 100 to 105 ran one time, after each
  choice. Their check has other states than each earlier run. Their lesson has the same 256 or
  41,472 states as each other lesson, and the same targets: `other` is 0 in each line, so the
  count gives the targets of the sentence in each lesson. Only the first weights of a training
  and the answers of the count differ. So a run of a new seed is a training of the same lesson
  from other first weights, with another check.
- **The seeds of a log share puzzles at the small size.** The made-up puzzles of the test of
  a seed are drawn with the seed 5 more: the 400 puzzles of the test of the seed 0 are the
  first 400 puzzles of the lesson of the seed 5. At the full size, a lesson has puzzles of the
  first half of the data and its test has puzzles of the second half.
- **One chain only.** The run trains the block `naked` alone. No run here puts the learned
  table into a model and solves puzzles with it. The table is the hand-written one in each
  solved run with the cells as the sites, so such a model is the hand-written model in this
  block.

## 6. Against the two limits

The project has two limits on the way to a general training method. Limit 1: a teacher or a
person gives the targets. Limit 2: a person chooses the layout, which is the chains, what they
read, the examples and the settings.

Limit 1, the targets of the rule neurons of Sudoku:

| Target | Before this experiment | Now |
|---|---|---|
| A candidate is forced in its cell (`naked`) | sentence 1, for the cause of the cell | a count of the answers, with `forced` |
| A candidate is removed (`causes`) | sentence 3 with a count; what is written is sentence 1, a clue and a guess | no change |
| The state is dead (`sound`) | sentence 2, or a mark and a count (`../search_sentences`) | no change |
| The guess (`branch`) | the cells of a class, the smallest digit | no change |
| The input `naked` of the lesson of the chain `writes` | sentence 1 | no change |
| Which candidates are one cell | the number of a candidate | no change |

So one more target has no sentence. Limit 1 is not at zero for Sudoku: the list has what is
left, and `../search_sentences` has the list for the other two tasks.

Limit 2, the layout:

| Item | Change |
|---|---|
| The states of a lesson | one recipe more, by a person: a part of one cell, and all of each other cell |
| The sites of the chain `naked` | one choice more: the cells as the sites. A neuron then reads its own cell only, as in the hand-written table, and a training has 16 or 81 weights. With one site, no seed of the full size is solved |
| The settings | no new number: the lesson has the 2,000 puzzles of a seed |
| The 380,000 states that one chain asks the teacher | no change: a lesson from answers asks the teacher nothing |

The recipe of the states is the cost of this step. A count of the answers can take the place of
the sentence because a person chose states in which the count sees one cell. The knowledge that
a forced digit of a cell depends on that cell alone moved from the target to the states, and
the sites say it once more: they give a neuron the candidates of its cell as its only inputs.

## 7. The files

- `train.py`: the training of the block `naked` with the count or the sentence as its target,
  and with the cells or one site.
- `runs.sh`: the commands that make the logs again. Their order is not the order of the trials.
  `run.sh` writes a log with its command.
- `logs/`: the 9 logs.
- `src/bdh_sudoku/backtracking/sentences.py`: the count (`forced`).
- `src/bdh_sudoku/backtracking/answers.py`: the states (`subset_states`).
- `src/bdh_sudoku/backtracking/inner.py`: the option (`Problems.forced`), the lesson
  (`_forced_states`), the sites (`_place_sites`) and the chain (`PLACE_NAKED`).
- `tests/test_forced_count.py` and `tests/test_forced_count_logs.py`: the tests.
