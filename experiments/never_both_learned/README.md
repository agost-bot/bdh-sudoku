# A rule that is no cause, learned from the count of the answers

`experiments/never_both` measured a gap: a task whose answers obey a rule of the form "these two are
never both true", which the trainings of this project could not see. `experiments/removal_rule` then
made the removal of candidates from a count over the answers. This experiment puts the two together:
it trains the model on tasks with such a rule, with the count.

**The short result.** Section 1 has the words. In short: a **candidate** is one digit in one cell, a
**cause** is a set of candidates of which each answer has exactly one (the rules of Sudoku are
causes), and a **pair** is two candidates that no answer has both, and that are in no cause
together.

- **Before.** The trainings found the causes of the answers and nothing more. For a task with pairs
  they gave the model of Sudoku, and that model gives a grid with a broken rule for a large part of
  the puzzles (`../never_both`).
- **Now.** With the argument `together` of the training script, a written candidate removes each
  candidate that is never together with it in the answers of a count (`../removal_rule`). The count
  has the pairs of the task among the others, and the sum that makes the target of the removal
  takes both kinds alike.
- **The small size, a made-up task.** In a Sudoku of 4 by 4 cells whose first and last cell never
  have the same digit, the learned model gives the answer of 2,000 of 2,000 puzzles, for 3 of 3
  seeds. The model of Sudoku gives a wrong grid for 393 to 400 of the same puzzles, and so does the
  model that the training gives without the count (395 of 2,000, one seed).
- **The full size, the knight.** One training with one seed, from 2,000 puzzles with their answers
  and 16,000 answers more for the count. Each chain is exact with its first training. The table of
  the count has 1,368 pairs that are in no cause together, as many as the rule of the knight has.
  On 500 puzzles with as few clues as the search finds, 13.39 of 81 as a mean, the learned model
  gives the answer of 499 and a wrong grid for none. One run does not end in the 4,000,000 rounds
  that the script gives a run. The model of Sudoku gives a wrong grid for each of the 500. No
  answer of these puzzles is an answer of the lesson, of its test or of the count.
- **The full size, digits that differ by 1.** One training with one seed, with 8,000 answers more
  for the count. Each chain is exact with its first training, and the table has 2,304 pairs that
  are in no cause together, as many as the rule has. On 500 puzzles with 16 clues the learned
  model gives the answer of 500, and the model of Sudoku a wrong grid for each. None of the 500
  is a puzzle of the lesson, and 7 of their answers are answers of the lesson, of its test or of
  the count.
- **The guesses.** The learned model of the knight guesses much: half of its 500 runs have 281
  guesses or fewer, and 9 of 10 have 2,203 or fewer. Section 4 has two possible reasons, and no
  run here tests either. For `consecutive`, half of the runs have 3 or fewer.
- **What it costs.** More answers: the count must have each two candidates together that can be
  together. And the rule must fit the weights that the model ties (section 5): a rule for the
  digits 5 and 7 only would not.
- **Against the two limits of the project** (section 6). Limit 1, the targets: a rule of the task
  that is no cause now reaches the targets, with no hand-written sum for it. Limit 2, the layout:
  nothing moved.

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas by a search inside the model. A **chain** is a set of blocks of neurons that one training
  solves together. The model has three rule chains for Sudoku: `naked`, `writes` and `conflict`.
- A **candidate** is one digit in one cell that the search has not ruled out. A **cause** is a set
  of candidates of which each answer has exactly one: the 9 digits of a cell, or the 9 places of a
  digit in a row, a column or a box. A search finds the causes in answers, with no knowledge of the
  rules (`answers.causes`).
- A **pair** is two candidates that no answer has both, and that are in no cause together. The
  rules of Sudoku give none. The tasks here have a rule more that gives some.
- A candidate is **written** when the search takes it as a part of the answer: it is the one
  candidate left of a cause, a clue of the puzzle, or the guess of the search. A guess can be
  wrong, and the search then takes it back. The **removal** is the step of the search that rules
  candidates out, and the chain `writes` learns it.
- The **count** is a table: for each two candidates, whether an answer of some thousand answers has
  both (`answers.never_together`). With the count, a written candidate removes each candidate that
  is never together with it.
- A **wrong grid** is a full grid that fits the rules of Sudoku and the clues of a puzzle, and that
  breaks the rule more of the task. The model of Sudoku can give one when the puzzle has more than
  one answer by the rules of Sudoku alone: it ends with one of them, and that can be the answer
  of the task too.
- A **teacher** is the rule function of a normal search program. No step here runs one.

## 2. The tasks

The tasks are those of `../never_both/tasks.py`. Each is a Sudoku with one rule more.

| Task | The rule more | Size | Pairs |
| --- | --- | --- | ---: |
| `corners` | the first and the last cell never have the same digit | 4 by 4 | 8 |
| `knight` | equal digits are never a move of a chess knight apart | 9 by 9 | 1,368 |
| `consecutive` | digits that differ by 1 are never side by side | 9 by 9 | 2,304 |

The task `corners` is made up for the small grid, where the knight leaves 24 answers and
`consecutive` none: it leaves 216 of the 288 answers of the size. Its rule names 4 pairs, one for
each digit. The count finds 8: with the rule, the third cell of the second row and the second cell
of the third row never have the same digit either, and that gives 4 pairs more. A digit in both of
these cells would have only the two corners left in the first and in the last row. These 4 pairs
follow from the rule and the rules of Sudoku together, and none of them was written down by hand.

A lesson has puzzles of the task and their answers. Nothing gives a training the rule, the pairs,
or the fact that the task has a rule more.

## 3. The runs of the small size

The lessons are those of `../never_both/learn.py` for the task `corners`: 2,000 puzzles and their
answers, and with the argument `together` 2,000 answers more for the count. The task has 216
answers. The 2,000 answers of a lesson are 215, 216 and 216 different ones, for the seeds 0, 1 and
2, so a lesson has nearly each answer of the task, and a count has as many or more.

**The count** of each run with it: 328 pairs of candidates that are never together, and 8 of them
with no cause that has both (`together.outside`). These are the 4 pairs of the rule and the 4 that
follow from it (section 2). No answer of the 400 puzzles of the test of a lesson has two candidates
that the table keeps apart. At this size that check says nothing: the count of each run has each
answer of the puzzles of its test.

| Run | Removal | Chains with exact whole numbers | Trainings of a chain | Rule of `writes` |
| --- | --- | ---: | ---: | --- |
| `small_sums_0` | the hand-written sum | 3 of 3 | 1 | that of the model of Sudoku |
| `small_count_0` | the count | 3 of 3 | 1 | another |
| `small_count_1` | the count | 3 of 3 | 1 | another |
| `small_count_2` | the count | 3 of 3 | 1 | another |

"Exact" is: 0 wrong states of the 300,000 of the lesson, and 0 of the 60,000 of the test. The test
is no set of new states only: of its 60,000 states, 9,619 to 9,813 for the chain `writes` and
14,872 to 15,089 for the other two chains have the same given values as a state of the lesson. The
given values are what a chain gets of a state, and not the whole state (`../removal_rule`,
section 4).

**The runs** of the model of Sudoku and of the learned model, on 2,000 puzzles of the task with as
few clues as the search finds (4.1 clues of 16 as a mean):

| Run | Answers, model of Sudoku | Wrong grids, model of Sudoku | Answers, learned model | Wrong grids, learned model |
| --- | ---: | ---: | ---: | ---: |
| `small_sums_0` | 1,605 | 395 | 1,605 | 395 |
| `small_count_0` | 1,605 | 395 | 2,000 | 0 |
| `small_count_1` | 1,607 | 393 | 2,000 | 0 |
| `small_count_2` | 1,600 | 400 | 2,000 | 0 |

- **Without the count, the training gives the model of Sudoku**: the learned rule of each chain is
  that of this model, and each of the 2,000 runs ends with the grid of the run of this model after
  as many guesses, guesses taken back and rounds, with its 395 wrong grids.
- **With the count, the learned model gives the answer of each of these puzzles.** Its mean number
  of guesses for a puzzle is 0.0, 0.0 and 0.01, with the two decimals of a log, and that of the
  model of Sudoku 0.44 to 0.45.
- **The puzzles are not 2,000 different ones.** The 2,000 puzzles of a run are 1,920, 1,925 and
  1,901 different puzzles, for the seeds 0, 1 and 2. At most 1 of them is a puzzle of the lesson of
  the run.
- **The answers of these puzzles are not new.** The task has 216 answers, and a lesson has nearly
  each of them. Of the 2,000 puzzles of a run, 11, 0 and 0 have an answer that no puzzle of the
  lesson has, and none has an answer that is in none of the three: the lesson, its test and the
  count. So the small size checks the method, and the full size is where an answer is new.

## 4. The runs of the full size

Each task has one run, with the seed 0: one training of the three chains on a graphics card, and
then the runs of the two models on 500 other puzzles of the task. A lesson has 2,000 puzzles of the
task with their answers, and the answers more of the count: 16,000 for the knight and 8,000 for
`consecutive`. The script is `../never_both/learn.py`.

**The count.**

| Run | Answers of the count | Pairs never together | of these, in no cause together | Pairs of the task |
| --- | ---: | ---: | ---: | ---: |
| `knight_count_0` | 18,000 | 11,574 | 1,368 | 1,368 |
| `consecutive_count_0` | 10,000 | 12,510 | 2,304 | 2,304 |

- **The other pairs** of a table are the 10,206 pairs of candidates that share a cause, as for the
  plain Sudoku (`../removal_rule`).
- **A table has the pairs of its task and no pair by chance.** Each pair of the task is in the
  table, since no answer of the task has both of its candidates. The table has as many pairs in no
  cause together as the task has, so it has no other one. A pair by chance is two candidates that
  an answer can have both, while no answer of the count has them. With the 2,000 answers of the
  lesson alone, the table of the knight would have 4 such pairs, and that of `consecutive` 1
  (`pairs_apart` of the notes: 11,578 and 12,511).
- **The guard.** No answer of the 400 puzzles of the test of a lesson has two candidates that its
  table keeps apart. For the knight none of these 400 answers is an answer of the count. For
  `consecutive` 8 of them are (`check_seen` of the log `overlap_consecutive`): there the guard
  reads 392 answers that the count did not get.

**The trainings.** Each chain of the two runs is exact with its first training: 0 wrong states of
the 900,000 of its lesson, and 0 of the 180,000 of its test. Of the 180,000 states of a test,
10,132 for the chain `writes` and 14,293 or 14,303 for the two other chains have the same given
values as a state of the lesson (section 3). The learned rule of the chain `writes` is another
rule than that of the model of Sudoku. The learned rules of the two other chains are those of that
model.

**The runs** of the two models on 500 puzzles of the task:

| Run | Clues of a puzzle | Wrong grids, model of Sudoku | Answers, learned model | Wrong grids, learned model | Runs with no end, learned model |
| --- | --- | ---: | ---: | ---: | ---: |
| `knight_count_0` | 11 to 16, 13.39 as a mean | 500 | 499 | 0 | 1 |
| `consecutive_count_0` | 16 | 500 | 500 | 0 | 0 |

- **The model of Sudoku gives a wrong grid for each puzzle.** These are the puzzles of the
  measurement of `../never_both`, which has the same counts. The training without the count gives
  this model for the knight (the log `learn_knight` there).
- **The two learned models give no wrong grid.** Each task has its own training, and so its own
  model. Together the two give the answer of 999 of their 1,000 puzzles, and one run has no end.
- **One run of the knight has no end.** The script gives a run 4,000,000 rounds
  (`shared.ROUNDS`), and the model itself has no limit. No log says if this run ends with more
  rounds.
- **The puzzles of the knight are new, and so are their answers:** none of the 500 answers is
  one of the 2,000 answers of the lesson, of the 400 of its test or of the 16,000 more of the
  count (the log `overlap_knight`). A puzzle has one answer, so none of the 500 is a puzzle of the
  lesson or of its test.
- **The puzzles of `consecutive` are new, and 7 of their answers are not.** Each of the 500
  puzzles has 16 clues, and each puzzle of the lesson and of its test has 24 or more, so none of
  the 500 is one of them. 7 of the 500 answers are an answer of the lesson, of its test or of the
  count: the log `overlap_consecutive` does not say of which. The answers of this task repeat in a
  draw: the 500 puzzles have 499 different answers, and the 8,000 answers more of the count are
  7,942 different ones.

**The guesses.** A model guesses when its rules give no next step, and it takes the guess back
when a cause has no candidate left. With the argument `spread=1` a log has how the guesses of the
500 runs spread over the puzzles.

| Run | Model | Guesses for a puzzle, mean | Half of the runs have at most | 9 of 10 runs have at most | The most |
| --- | --- | ---: | ---: | ---: | ---: |
| `knight_count_0` | of Sudoku | 25.67 | 26 | 29 | 43 |
| `knight_count_0` | learned | 1,034.03 | 281 | 2,203 | 69,682 |
| `consecutive_count_0` | of Sudoku | 22.57 | 22 | 26 | 122 |
| `consecutive_count_0` | learned | 4.77 | 3 | 10 | 96 |

- **The model of Sudoku** guesses until its grid is full, and that grid is wrong.
- **The learned model of the knight guesses much more.** Half of its runs have 281 guesses or
  fewer, and 9 of 10 have 2,203 or fewer. The run with no end has 69,682 guesses in its 4,000,000
  rounds. It is in the mean with them: they are 139 of the 1,034.
- **Two possible reasons, and no run here tests either.** The puzzles of the knight have few
  clues, about 13 of 81. The puzzles of the plain Sudoku with as few clues as the search finds have
  about 24, and a model needs about 1.5 guesses for one as a mean (`../removal_rule`). That is
  another task too, and not only another number of clues. And no target teaches the model to
  reason with a pair (section 5): no run compares with a model that does.
- **The learned model of `consecutive` guesses less than the model of Sudoku does** before its
  wrong grid: half of its runs have 3 guesses or fewer, and 9 of 10 have 10 or fewer.
- **The two tasks do not compare.** The puzzles of `consecutive` are made with 16 clues each, and
  those of the knight with as few as the search finds, 11 to 16. No run has puzzles of the knight
  that are made with 16 clues each.

## 5. Which rules the model can hold

A training ties weights: the block that removes candidates has one weight for each class
(`inner._ties`). A class is the neuron that reads without its digit (its group of neurons and its
cell), the neuron that it reads without its digit, and the **difference of the two digits**. The
block has two groups of neurons that read, and the weights of the one are not tied to those of
the other. So a learned removal says: "a digit that is written in this cell removes the digit
that is so much higher in that cell", for each digit alike.

- The knight fits: the same digit, difference 0, in two cells.
- `consecutive` fits: a difference of 1 up or down, in two cells side by side.
- The task `corners` fits: the same digit in two cells.
- A rule for one pair of digits, as "a 5 here and a 7 there are never both true", does not fit if
  other digits have the same difference. The count would see its pairs, but no weights of this
  model make them without the same rule for 1 and 3, for 2 and 4, and so on. One difference has
  one pair of digits only, that of 1 and 9: by the tie, a rule for these two digits alone would
  fit. No run here has a rule for one pair of digits.

This tie is a choice by hand for Sudoku, and it is as before.

**The other targets do not know the pairs.** Three targets are made from the causes alone, with
the count as without it (`answers.cause_roles`): a candidate that is the last one of its cell (the
chain `naked`), a candidate that is the last one of another cause (the inner neurons of the chain
`writes`), and a cause with no candidate (the chain `conflict`). So no target teaches the model to
reason with a pair, as "this digit has two places left in the row, and both remove that
candidate". By its targets, the model removes by the pairs, it guesses, and it turns back at a
cause with no candidate.

**Is that enough for the answer?** If the removal does in each state what the sentence of the
count says, and if the table of the count is right, a grid that the search fills has no two
candidates that are never together. Neither is shown for each state: a chain is exact in the
states of its lesson and of its test (section 7). What the runs show is a count: no wrong grid in
the 7,000 runs of the learned models with the count, 6,000 of the small size and 1,000 of the
full size.

## 6. What was chosen by hand, and the two limits of the project

The project asks for one training method that gives a model the rules of a task from examples, with
no step that is designed by hand for the task. Two limits stand in the way: a teacher gives the
targets, and the layout of the model and of the training is chosen by hand.

**What was chosen by hand here.**

1. **The tasks.** Two rules that puzzle makers use, and one made-up rule for the small grid. Each
   fits the weights that the model ties (section 5). A task that does not fit was not tried.
2. **The number of the answers of the count**, from the measurement of `../never_both`: 16,000 for
   the knight and 8,000 for `consecutive`, next to the 2,000 of the lesson.
3. **The puzzles of the runs** of the task `consecutive` have 16 clues, since a puzzle of this task
   with as few clues as the search finds takes minutes to make.

**Against the two limits.**

- **Limit 1, a teacher gives the targets.** One item moved. No teacher runs, as before. A
  rule of the form "never both" that is no cause now reaches the target of the removal, by
  the count. No sum for the knight was written by hand, and the lesson of the knight has no
  other kind of thing than the lesson of the plain Sudoku: puzzles, their answers, and
  answers more for the count. What is left: the sums for a candidate that is the last one of
  a cause and for a cause with no candidate. And a rule of another form, as a sum of the
  digits of some cells, is still out of reach.
- **Limit 2, the layout is chosen by hand.** Nothing moved. The tie of the weights decides
  which pairs the model can hold, and it was chosen by hand.

## 7. What this does not show

- **More than one seed at the full size.** Each task has one training, and one draw of the
  answers of its count. A second run with the same seed on the same graphics card is the same
  training.
- **How many answers a count needs.** The numbers here were set by hand from
  the measurement of `../never_both`. With too few answers a table has pairs by chance, and the
  guard of a lesson is a sample of 400 answers.
- **That the learned model gives the answer of each puzzle.** One run of the knight has no end
  in the rounds of the script.
- **Why the learned model of the knight guesses so much,** and a search that is as short as it
  could be. Section 4 has two possible reasons. No run here has a model that reasons with a pair
  (section 5), and none has puzzles of the knight with more clues.
- **A rule that the tie of the weights does not fit** (section 5), and a rule of another form, as
  a sum of the digits of some cells.
- **Puzzles of `consecutive` with as few clues as the search finds.** The puzzles of its runs have
  16 clues.
- **That the learned weights are the sentence in each state.** A chain is exact in the states of
  its lesson and of its test, and no check compares its weights with weights written by
  hand for the sentence (`../removal_rule`).

## 8. The files

- `run.sh` writes a log, whose first line is its command. `runs.sh` has the runs of the logs in
  their order. The script of a training is `../never_both/learn.py`. The first line of a log is
  not the whole setting of its run: `run.sh` also gives each library of numbers one thread, and
  `runs.sh` hides the graphics card from the four runs of the small size. So run a log again with
  `runs.sh`, and not with its first line alone.
- `logs/` and `notes/`: `small_sums_0` is a run of the task `corners` with the hand-written
  sum for the removal, for the comparison, and `small_count_0`, `small_count_1` and
  `small_count_2` are the runs with the count. `knight_count_0` and `consecutive_count_0` are the
  runs of the full size. `overlap_knight` and `overlap_consecutive` are the counts of the puzzles
  of these two runs against their lessons (`../never_both/overlap.py`).

**Which code the runs of the logs had.** This paragraph is a report of how the runs went. The
repository has no copy of the first runs and no list of the files of the copies of the code, so
the files here do not show it. The trainings had a frozen copy of the code of this branch: each
of its python files in `src/` and in the folders of the experiments was the file of this branch,
byte for byte. Since then a review changed one sentence of a docstring of `learn.py`. Each
training ran twice: first with the code before the argument `spread`, and then with the code of
this branch. The log is of the second run. It gives the lines of the first run but for the
seconds. A second run of the full size also has the argument `spread` in its command and in its
head, and the spread in the line of its runs. That is no second seed: the same seed on the same
machine gives the same training. The two counts of the puzzles ran once, with the first of the
two copies of the code. That copy had the task `corners`, and `learn.py` is the one file that
changed between the two copies: the script of the count does not read it.

```
./runs.sh
```
