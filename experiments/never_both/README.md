# Never both: a kind of rule that the trainings do not read from answers

A training of this project reads the rules of a task from answers, as sets of which each answer has
exactly one member. Some rules do not have this form. This experiment takes the simplest other form,
"these two are never both true", and measures what the model does with a task that has such a rule,
and whether the rule can be read from answers at all. It changes no training and no model.

**The short result.** Section 1 has the words. In short: a **candidate** is one digit in one cell, a
**cause** is a set of candidates of which each answer has exactly one, and a **pair** is two
candidates that no answer of a count has both and that are in no cause together.

- **Two tasks with pairs.** `knight` is Sudoku with one rule more: equal digits are never a move of
  a chess knight apart. At 9 by 9 cells this rule is 2,016 pairs of candidates, of which 1,368 are
  in no rule of Sudoku. `consecutive` is Sudoku in which two digits that differ by 1 are never side
  by side: 2,304 pairs, none in a rule of Sudoku.
- **The search for causes finds the rules of Sudoku, and no more.** In 2,000 answers of the task
  `knight` it finds 324 causes, and each is a rule of Sudoku. It is the same for the task
  `consecutive`. The causes are what a training reads from a lesson: so nothing that a training
  reads says that the task has one rule more. The answers themselves do say it (the count below).
- **The one training that ran gives the model of Sudoku.** One training of the three chains of the
  rules, on 2,000 puzzles of the task `knight` and their answers, with one seed, is solved for each
  chain, and each learned rule is the rule of the hand-written model of Sudoku. On 500 puzzles of
  the knight with as few clues as the search finds, each run of the learned model ends as the run of
  that model does, and with a wrong grid. Each other run of a model in this text is a run of the
  hand-written model of Sudoku.
- **The hand-written model of Sudoku gives wrong answers.** On 500 puzzles of the task `knight` with
  one answer and as few clues as the search finds (13.39 on average), each of the 500 runs of the
  model of Sudoku ends with a full grid that fits the rules of Sudoku and breaks the rule of the
  knight. This is so for both seeds, and for the puzzles with 16 clues. With 24 clues it is so for
  500 and 499 of 500, with 32 clues for 420 and 419, with 40 clues for 194 and 220, and with 57
  clues, where most puzzles have one answer by the rules of Sudoku alone, still for 19 and 19. The
  task `consecutive` gives the same picture: 500 of 500 wrong grids with 16 clues, and 13 with 57.
- **The pairs can be read from answers, with enough of them.** Count for each two candidates if an
  answer has both. The pairs that are left, outside the causes, have each of the 1,368 pairs of the
  knight at each count from 50 answers on (the causes are those of 2,000 answers at each count).
  They also have pairs by chance: two candidates that an answer can have both, and that no answer of
  the count has. With 500 answers there are 956 and 835 of them (two seeds), with 1,000 answers 36
  and 32, with 2,000 answers 4 and 4, with 4,000 answers 1 and 1, and with 8,000 and with 16,000
  answers none. For the task `consecutive` they are gone at 4,000 answers, and for the plain Sudoku
  at 2,000.
- **Against the two limits of the project** (section 7): nothing moved. This is a measurement of a
  gap. `experiments/removal_rule` and `experiments/never_both_learned` act on it.

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas by a search inside the model. For Sudoku it has rule neurons for the rules of Sudoku. The
  **model of Sudoku** here is the hand-written one (`shared.build`).
- A **candidate** is one digit in one cell: "5 is in the first cell". At 9 by 9 cells there are 729.
  An answer has 81 of them, one for each cell.
- A **cause** is a set of candidates of which each answer has exactly one. The 9 digits of a cell
  are a cause, and so are the 9 places of a digit in a row, in a column or in a box. A search finds
  the causes in answers, with no knowledge of the rules (`answers.causes`): for Sudoku it finds 324,
  the rules. A training with no teacher makes its examples from the causes.
- A **pair** is two candidates that no answer of a count of answers has both, and that are in no
  cause together. "5 is in the first cell" and "5 is in the second cell" are no pair: the first row
  is a cause with both.
- A **pair of the task** is a pair that a rule of the task names: no answer of the task has both.
  A **pair by chance** is a pair that some answer of the task has both: no answer of the count has
  them because the count was too small. A pair by chance is a wrong rule.
- A **teacher** is the rule function of a normal search program. No step here runs one.
- A **clue** is a digit that a puzzle gives. A **guess** is a digit that the search of the model
  tries when no rule gives one.

## 2. The tasks, their answers and their puzzles

`tasks.py` has the tasks and a plain search for their answers: the search of
`../other_regions/regions.py`, with one step more, in which a candidate that goes into the grid
takes out each candidate that it has a pair with. No training reads this file.

| Task | The rule more | Pairs | In a rule of Sudoku | New |
| --- | --- | ---: | ---: | ---: |
| `knight` | equal digits are never a knight's move apart | 2,016 | 648 | 1,368 |
| `consecutive` | digits that differ by 1 are never side by side | 2,304 | 0 | 2,304 |
| `sudoku` | none | 0 | 0 | 0 |

A pair of the knight is in a rule of Sudoku if its two cells are in one box.

A measurement of a task and a seed draws 16,000 answers for its counts and 4,000 more answers as
a test. For the tasks `knight` and `sudoku` the 16,000 are 16,000 different grids, and none of the
4,000 is among them. The draws of the task `consecutive` repeat: 15,752 of its 16,000 answers are
different grids, and 115 of the 4,000 are among the 16,000.

A **puzzle** of a task is an answer with some digits taken out, so that it still has one answer by
the rules of the task. It can have more than one by the rules of Sudoku alone.

At the small size of 4 by 4 cells the tasks are of no use: `knight` has 24 answers, which are one
grid with each order of its 4 digits, and `consecutive` has none, so each script stops with a
sentence for it. The runs are of the full size.

## 3. What the search for causes finds

`measure.py` gives the search 2,000 answers of the task, as a lesson of a training has.

| Run | Causes found | Of them rules of Sudoku |
| --- | ---: | ---: |
| `knight`, seed 0 | 324 | 324 |
| `knight`, seed 1 | 324 | 324 |
| `consecutive`, seed 0 | 324 | 324 |
| `sudoku`, seed 0 | 324 | 324 |

So the causes of a lesson of the task `knight` or `consecutive` are those of a lesson of Sudoku.

## 4. The pairs that answers show

For a number of answers, `measure.py` counts the pairs: two candidates that no answer of the count
has both, and that are in no found cause together (`read_pairs`). Some are pairs of the task, which
its rule names. Each other one is of one of two kinds. If some answer of the task has both
candidates, it is a pair by chance. If none has, it follows from the rules of the task, and a count
cannot tell it from a pair of the task. For the tasks here each other one is a pair by chance
(below).

**Each pair of the task is there at each count**, from 50 answers on: 1,368 of 1,368 for the
knight, with both seeds, and 2,304 of 2,304 for `consecutive`. No answer has both candidates of a
pair of the task, so a count keeps it if no cause has both. The causes are found once, in the 2,000
answers of a lesson (section 3), and each count takes out the pairs of these causes: the count of
50 answers is no search of 50 answers from start to end. These causes are the rules of Sudoku,
which have no pair of the task among the 1,368 and the 2,304.

**The pairs by chance**, for a number of answers:

| Answers | `knight`, seed 0 | `knight`, seed 1 | `consecutive`, seed 0 | `sudoku`, seed 0 |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 133,910 | 133,129 | 135,208 | 135,381 |
| 100 | 72,230 | 71,420 | 73,266 | 71,512 |
| 200 | 22,101 | 21,523 | 23,051 | 20,335 |
| 500 | 956 | 835 | 1,185 | 494 |
| 1,000 | 36 | 32 | 46 | 1 |
| 2,000 | 4 | 4 | 1 | 0 |
| 4,000 | 1 | 1 | 0 | 0 |
| 8,000 | 0 | 0 | 0 | 0 |
| 16,000 | 0 | 0 | 0 | 0 |

**The answers of the test that a rule made from these pairs would leave no place for**: of the
4,000, those with both candidates of a pair of the count.

| Answers | `knight`, seed 0 | `knight`, seed 1 | `consecutive`, seed 0 | `sudoku`, seed 0 |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 4,000 | 4,000 | 4,000 | 4,000 |
| 100 | 4,000 | 4,000 | 3,999 | 4,000 |
| 200 | 4,000 | 4,000 | 3,999 | 4,000 |
| 500 | 3,995 | 3,996 | 3,987 | 3,981 |
| 1,000 | 426 | 449 | 816 | 41 |
| 2,000 | 44 | 29 | 7 | 0 |
| 4,000 | 9 | 4 | 0 | 0 |
| 8,000 | 0 | 0 | 0 | 0 |
| 16,000 | 0 | 0 | 0 | 0 |

- **Each pair that is no pair of the task is a pair by chance.** For each of them, an answer of the
  test has both candidates, or a search finds an answer of the task with both (`tasks.with_both`).
  So in these counts no pair is one that follows from the rules and that the rule does not name.
  The search had to decide 1 pair, in the counts of 50 to 500 answers of the knight with the seed 0.
- **A lesson of 2,000 answers is too small for the knight.** It leaves 4 pairs by chance, and 44 and
  29 of the 4,000 other answers have one. 8,000 answers leave none in these two draws. That a larger
  count leaves none in each draw is not shown: two draws are two draws.
- **A limit of the numbers of the task `consecutive`**: 115 of its 4,000 answers of the test are
  among the 16,000 answers of the counts (section 2). An answer that a count has can have no pair of
  that count. No count here says how many of the 115 are among the answers of each smaller count, so
  the table does not say by how much its numbers would be larger, if at all, with 4,000 answers that
  no count has.

## 5. The runs of the model of Sudoku on puzzles of a task

`measure.py` runs the hand-written model of Sudoku on 500 puzzles of a set. A set has a number of
clues to keep, of the 81. The cells of an answer lose their digits one by one, in a random order, if
the puzzle still has one answer, until the puzzle has that number of clues or each cell had its
turn: so a puzzle can keep more. With the number 0, a puzzle has as few clues as this search finds.
"Clues" in the table is the mean of a set. The puzzles of the first set of the knight have 11 to 16
clues, with each seed. In the set of 16 of the knight with the seed 0, the most clues of a puzzle
are 17. Each puzzle of each other set of the table has the number of its line.

Each run of each set stops with a full grid that fits the clues and the rules of Sudoku. "Right" is
the number of the runs whose grid is the answer of the puzzle, and "wrong" the number of those whose
grid has a pair of the task: the two are the 500 runs. "One answer by Sudoku" is the number of the
puzzles that have one answer by the rules of Sudoku alone. The numbers of the knight are for the
seeds 0 and 1, and the task `consecutive` has one seed. A puzzle of that task with as few clues as
the search finds takes minutes to make, so its sets start with 16 clues.

| Task | Clues | One answer by Sudoku | Right | Wrong | Guesses of a run |
| --- | ---: | ---: | ---: | ---: | ---: |
| `knight` | 13.39, 13.39 | 0, 0 | 0, 0 | 500, 500 | 25.67, 25.81 |
| `knight` | 16 | 0, 0 | 0, 0 | 500, 500 | 22.32, 22.06 |
| `knight` | 24 | 0, 0 | 0, 1 | 500, 499 | 11.22, 11.17 |
| `knight` | 32 | 25, 27 | 80, 81 | 420, 419 | 3.67, 3.51 |
| `knight` | 40 | 186, 170 | 306, 280 | 194, 220 | 1.04, 1.14 |
| `knight` | 49 | 374, 367 | 437, 438 | 63, 62 | 0.28, 0.32 |
| `knight` | 57 | 453, 461 | 481, 481 | 19, 19 | 0.10, 0.08 |
| `consecutive` | 16 | 0 | 0 | 500 | 22.57 |
| `consecutive` | 24 | 0 | 1 | 499 | 11.19 |
| `consecutive` | 32 | 17 | 65 | 435 | 3.57 |
| `consecutive` | 40 | 156 | 263 | 237 | 1.20 |
| `consecutive` | 49 | 393 | 444 | 56 | 0.24 |
| `consecutive` | 57 | 479 | 487 | 13 | 0.04 |

- **A puzzle of the knight needs few clues**, about 13, because its rule does much of the work. The
  model of Sudoku does not have that rule: for it such a puzzle has many answers, it guesses, and it
  stops at the first grid that fits the rules that it has.
- **More clues help, and not all the way.** With 57 of 81 clues, 47 and 39 of the 500 puzzles still
  have more than one answer by the rules of Sudoku, and the model gives a wrong grid for 19 of them.
  The model is right for more puzzles than have one answer by Sudoku: for some of the others, its
  first grid is the answer.
- **The plain Sudoku, as a check of the method**: for the task `sudoku`, with no pair, the model is
  right for 500 of 500 puzzles of each of the 7 sets, with 24.32 clues in the set with the fewest.
  Its puzzles keep more clues than the first three sets ask for: 21 to 28, 21 to 28 and 24 to 28,
  where the sets ask for 0, 16 and 24.

## 6. A training with puzzles of the task

Sections 3 and 5 take the hand-written model of Sudoku for what a training on such a task gives.
`learn.py` runs one training to see if that is so: the training of `../other_regions/train.py`,
with the three chains of the rules and no teacher, at the full size, with the seed 0. Its lesson
has 2,000 puzzles of the task `knight` and their answers. Nothing gives the training the pairs of
the task.

| Chain | Solved | Trainings | Wrong of the 900,000 examples of the lesson | Wrong of the 180,000 examples of the check | The learned rule is that of the model of Sudoku |
| --- | --- | ---: | ---: | ---: | --- |
| `writes` | yes | 2 | 0 | 0 | yes |
| `conflict` | yes | 1 | 0 | 0 | yes |
| `naked` | yes | 1 | 0 | 0 | yes |

- **Each chain is solved, and with the rule of Sudoku.** The search finds 324 causes in the lesson,
  the rules of Sudoku. The first training of `writes` ends with whole numbers that do not give each
  example, and a second one with other random numbers is solved.
- **The check of a chain** has 60,000 states made from 400 other puzzles of the knight and their
  answers, and 120,000 states with few candidates, which are made from no puzzle. Of the 180,000
  examples, 10,132 (`writes`) and 14,293 (each other chain) have the same given values as an
  example of the lesson.
- **The learned model is the model of Sudoku, run for run.** The 500 puzzles are those of the first
  line of the table of section 5: the knight with the seed 0 and 13.39 clues. Each of the 500 runs
  of the learned model ends as the run of the hand-written model of Sudoku: with the same grid and
  the same end, after as many guesses, guesses taken back and rounds. Each of the 500 grids fits
  the rules of Sudoku and has a pair of the knight: no run gives the answer of its puzzle.
- **The 500 puzzles are new for the training.** `overlap.py` makes them again, with the answers of
  the lesson and of its check (the log `overlap_knight`). Each of the 500 has 11 to 16 clues, and a
  puzzle of the lesson or of the check keeps 24 clues or more: none of the 500 is one of them. None
  of the 500 answers is one of the 2,000 answers of the lesson or of the 400 of the check.
- **This is one training:** one seed of one task. The task `consecutive` has no training here.

## 7. Against the two limits of the project

The project asks for one training method that gives a model the rules of a task from examples, with
no step that is designed by hand for the task. Two limits stand in the way.

- **Limit 1, a teacher gives the targets.** Nothing moved. No teacher runs here, as in each training
  from answers of this project, and the sums that make a target from a cause are still written by
  hand.
- **Limit 2, the layout is chosen by hand.** Nothing moved. The measurement adds a fact to
  it: the form of what a training reads from answers, the cause, is itself a choice by hand,
  and it leaves out rules of this other form. The one training that ran, on puzzles of the
  knight with one seed, gives a model that is wrong for each of 500 puzzles with as few
  clues as the search finds, and no check of that training says so: each check of a training
  reads the causes. The other numbers of the wrong grids, for the other seed, for more clues
  and for the task `consecutive`, are runs of the hand-written model of Sudoku: no training
  ran for them.
- **What was chosen by hand here.** The two tasks, as known kinds of Sudoku with a rule of
  this form. The numbers of the counts, of the answers and of the puzzles. The search for
  the answers and the puzzles, which knows the rule of the task: it makes the examples, as
  the data of a task would.

## 8. What this does not show

- **Rules of other forms.** "Never both" is one form. A rule over sums, as "the digits of this cage
  add up to 15", is no cause and no pair. No task with such a rule was measured.
- **Pairs that follow.** For the knight, each pair that the answers show is a pair that the rule
  names or a pair by chance. Another task can have two candidates that no answer has both because of
  its rules together, while no rule names the two. Such a pair is no pair by chance, and a count of
  the answers cannot tell it from one: it shows both among the pairs that the rule does not name. A
  search for an answer with both candidates can tell them apart (`never` in a line of a count).
- **All answers of a task.** The answers are those that the search of `tasks.py` draws. It is no
  even draw over all answers of a task, and the number of the pairs by chance at a count depends on
  the draw.
- **Other sizes.** The small size has no task of this kind with enough answers (section 2).
- **More trainings.** Section 6 has one training, of the task `knight` with one seed, and its
  learned model ran on one set of puzzles. That a training of another seed or of the task
  `consecutive` gives the model of Sudoku too is likely, since its lesson has the same causes, and
  it is not shown.

## 9. The files

- `tasks.py`: the tasks, their pairs, and the search for answers and puzzles.
- `measure.py`: the measurement of sections 3 to 5.
- `learn.py`: the training of section 6.
- `overlap.py`: the count of section 6, of the puzzles of the runs against the lesson.
- `run.sh` writes a log, whose first line is its command. `runs.sh` has the runs of the logs in
  their order.
- `logs/`: `knight_0`, `knight_1`, `sudoku_0` and `consecutive_0` are measurements, and
  `learn_knight` is the training, and `overlap_knight` the count of its puzzles.
  `notes/learn_knight.txt` has the states of that training.

```
./runs.sh
```

**Each log of this folder is of a run with the code of this branch.** After a review from outside,
the folder got a check that a task has an answer and a count of the pairs of a grid that takes some
grids at a time, and each run ran again: the four measurements, the count of the puzzles and the
training. The training ran on the same graphics card as before, and it gives the lines of its first
run but for the seconds. That first run was before the change of `../shared_cells`, which adds
another form of the chain `writes` (the sites `units`): this training, with the sites `digits`, is
the same with that change.

With 32 processes and the machine to itself, a measurement of the knight took about 35 minutes and
one of the task `consecutive` about 70, most of it for the 20,000 answers. The logs of this folder
are of a second run of the measurements, which shared the processor with other jobs: their seconds
add up to 58 and 43 minutes for the knight and to 91 for `consecutive`. The training needs a
graphics card, and about an hour. The count of `overlap.py` takes about 5 minutes.
