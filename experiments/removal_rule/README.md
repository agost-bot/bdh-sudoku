# One rule for the removal of candidates, from a count of the answers

A training of this project with no teacher makes the target of a neuron from answers, by a sum that
a person wrote for the task. This experiment replaces one of these sums of Sudoku, the one for the
removal of candidates, by a sentence that names no cell, no row and no kind of rule, and a table
that a count over the answers fills.

**The short result.** Section 1 has the words. In short: a **candidate** is one digit in one cell, a
**cause** is a set of candidates of which each answer has exactly one, and a candidate is
**written** when the search takes it as a part of the answer: a clue, a guess, or the one candidate
left of a cause.

- **Before.** A person wrote which written candidate removes which other candidate, in two parts
  with different rules: one for the candidates of the same cell, one for the candidates of the same
  row, column or box. The answers gave only the causes.
- **Now, with the argument `together`.** One sentence: *a written candidate removes each candidate
  that is never together with it in an answer.* "Never together" is a table that a count fills: for
  each two candidates, whether an answer of the count has both (`answers.never_together`).
- **The small size, 4 by 4 cells: 3 of 3 trainings give an exact model.** Each of the three rule
  chains ends with whole numbers that are right in each state of its lesson and of its test, in its
  first training. The learned model gives the answer of 2,000 of 2,000 puzzles, with each of the
  three seeds.
- **The full size, 9 by 9 cells: 2 of 2 trainings give an exact model.** Each of the three rule
  chains ends with whole numbers that are right in each state of its lesson and of its test. The
  chain `writes` takes one training with the seed 0 and two with the seed 1. The learned model
  gives the answer of 500 of 500 puzzles with as few clues as the search finds, with each of the
  two seeds. Its mean number of guesses for a puzzle is that of the hand-written model, to two
  decimals.
- **The learned rule is another rule than that of the hand-written model, and it gives the same
  answers for the puzzles of the runs.** By the sentence, a clue or a guess removes its digit from
  its row, its column and its box in the same step, where the hand-written rule first removes the
  other digits of its cell. No check here shows that the learned weights are the sentence in each
  state: a chain is exact in the states of its lesson and of its test.
- **The cost: more answers.** The count needs answers that have each two candidates together that
  can be together. For the plain Sudoku, 2,000 answers were enough in the one draw that
  `../never_both` counted, and a lesson here has 8,000. A lesson fails if an answer of the puzzles
  of its test has two candidates that the table keeps apart. At the full size none of these 400
  answers is an answer of the count. At the small size each of them is, and this check says
  nothing there.
- **Against the two limits of the project** (section 6). Limit 1, the targets: one of the sums that
  a person wrote for Sudoku is gone, and the sentence in its place does not name the task. The sums
  for a candidate that is single in a cause, and for a state with no answer, are as before, and so
  is each sum of the mazes and of the formulas. Limit 2, the layout: nothing moved.

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas by a search inside the model. A **chain** is a set of blocks of neurons that one training
  solves together. The model has three rule chains for Sudoku: `naked`, `writes` and `conflict`.
- A **candidate** is one digit in one cell that the search has not ruled out. At 9 by 9 cells there
  are 729. An answer has 81 of them, one for each cell.
- A **cause** is a set of candidates of which each answer has exactly one: the 9 digits of a cell,
  or the 9 places of a digit in a row, a column or a box. A search finds the causes in answers, with
  no knowledge of the rules (`answers.causes`).
- A candidate is **written** when the search takes it as a part of the answer: it is the one
  candidate left of a cause, a clue of the puzzle, or the guess of the search. A guess can be
  wrong. What is written holds for the branch of the search after its guesses, and the search
  takes a wrong guess back with what followed from it. A random state of a lesson has clues and a
  guess that come from no answer (`answers.marks`). A candidate is written once for each of the
  three reasons: a candidate that is the last one of its cell and of its row is written twice.
- The **removal** is the step of the search that rules candidates out. The chain `writes` learns
  it. Its target, for each candidate of a state, is a number: how many times the candidates that
  remove it are written. The candidate is removed if the number is above 0.
- A **lesson** is what a training gets: states of a search, and for each state the targets of some
  neurons. A lesson here is made from puzzles and their answers. The **teacher** is the rule
  function of a normal search program: no step here runs one.
- Two candidates are **never together** if no answer of a count has both.

## 2. The sum that a person wrote, and the sentence in its place

Both make the target of the removal from the same things: the state, the causes of the answers, the
clues and the guess. `answers.cause_roles` has both.

**The sum that a person wrote** has two parts, and the parts treat the causes in two ways.

1. A candidate that is single in a cause removes each candidate that shares a cause with it, *but
   for the causes that are a cell*.
2. A candidate that is single in a cause that is no cell, a clue and a guess remove each candidate
   *of their cell*.

A cause "is a cell" if its candidates have one cell in common: the sum reads this from the numbers
of the candidates. The split follows the hand-written model, whose rule neurons for a cell and for a
row are of two kinds. It is knowledge of Sudoku, in the form of a sum.

**The sentence** has one part: a written candidate removes each candidate that is never together
with it. The target of a candidate is the number of times that the candidates which are never
together with it are written. No cause and no cell is in this sum. The causes are in it only through
the question which candidate is single.

**The table** behind "never together" is a count (`answers.never_together`): for each two
candidates, whether an answer has both. Two candidates of one cause are never together, since an
answer has exactly one candidate of a cause. For the plain Sudoku the table of each count of the
runs is the table "share a cause": each of its pairs has a cause with both candidates
(`together.outside` of a log is 0). This is a fact of this task, and not of each task whose rules
are all causes: several causes can keep two candidates apart that no cause has both. With this
table, the sentence removes what the two parts of the sum remove, and more:

- a candidate that is the last one of its cell also removes the other digits of its cell (they are
  gone already: this changes a number and no candidate);
- a clue or a guess also removes its digit from its row, its column and its box at once. With the
  sum of the person this took two steps: the clue removed the other digits of its cell, and the
  digit, then single in its cell, removed the rest.

So a search with the rule of the sentence is not the search of the hand-written model. With a
right table, the sentence removes only candidates that no answer has together with a written one:
such a search loses no answer that has each written candidate, which is each answer of its branch.
After a wrong guess it removes candidates of the answer of the puzzle, as each rule does, and the
search takes the guess back. Two things are not shown by this. That the table is right: the guard
below is a sample. And that the learned weights are the sentence in each state: a chain is exact in
the states of its lesson and of its test, and a log compares its weights with those of the
hand-written model only (`reference_rule`), whose rule is another. The runs check the answers of
their puzzles.

**Too few answers give a wrong table.** Two candidates that an answer can have both, and that no
answer of the count has, are never together by chance. The removal would then rule out a candidate
that an answer needs. A lesson guards against this with the answers of the puzzles of its test,
which are another draw than the answers of the count. If one of them has two candidates that the
table keeps apart, the lesson fails with the reason, and no chain is trained (`check.together` of a
line of a log is this number of answers: 0 in each run). The guard tests the table only with those
of its answers that the count did not get:

- At the full size these are each of the 400, with each of the two seeds (`check_seen` of the logs
  `overlap_0` and `overlap_1` is 0).
- At the small size they are none. The size has 288 answers, and the count of each of the three
  seeds has each answer of its test: the guard says nothing there.

The guard is a sample: it does not prove that the table is right.

**The answers more of the count check the causes too.** The sentence reads the causes for "the one
candidate left of a cause", so a right table does not help a lesson with a wrong cause. With few
puzzles the search can find a cause that is no rule and that the few answers of the test fit by
chance. If an answer more of the count does not have exactly one candidate of each cause, the
lesson fails with the reason.

## 3. The code

- `answers.never_together(grids, order)` is the count, and `answers.both(grids, never, order)` the
  number of answers that have two candidates which the table keeps apart.
- `answers.cause_roles(..., never=table)` makes the target of the removal with the sentence. Without
  `never` it is the sum that a person wrote.
- `inner.Problems` has a field more, `together`: a function that gives more answers for the count.
  With it, a lesson counts the answers of its puzzles and these answers, and its states have the
  targets of the sentence (`inner._answer_lesson`). The lesson fails if an answer more does not
  fit a cause, or if an answer of the test has two candidates that the table keeps apart: its
  result then has the reason and no facts. The teacher of the project gives the other sum, so such
  a lesson has no check with the teacher: asking for both is an error.
- `../never_both/overlap.py`, the count of the puzzles of the runs of a training against its
  lesson, has the argument `together` too: the answers of the count are answers that the training
  saw. Its line then has `check_seen`: the answers of the puzzles of the test that are answers of
  the lesson or of the count.
- `../never_both/learn.py` has the argument `together`, a number of answers for the count. The
  script trains the three rule chains from puzzles and answers of a task of `../never_both`: here
  the task `sudoku`, the plain Sudoku. The answers of the count are answers of the task with no
  puzzle, of a kind of their own, so they are not those of the lesson or of its test but by chance.

## 4. The runs of the small size

The lessons are those of `../never_both/learn.py` for the plain Sudoku of 4 by 4 cells with 4 boxes
of 2 by 2: 2,000 puzzles and their answers, and with the argument `together` 2,000 answers more for
the count. The size has 288 answers in all, and the 2,000 answers of a lesson are 288, 288 and 286
different ones, for the seeds 0, 1 and 2. The table of each count is the right one: 320 pairs of
candidates that are never together, and each of the 320 has a cause with both candidates
(`together.outside` is 0). The question of too few answers is one of the full size.

| Run | Removal | Chains with exact whole numbers | Trainings of a chain | Rule of `writes` |
| --- | --- | ---: | ---: | --- |
| `small_sums_0` | the sum of a person | 3 of 3 | 1 | that of the hand-written model |
| `small_count_0` | the count | 3 of 3 | 1 | another |
| `small_count_1` | the count | 3 of 3 | 1 | another |
| `small_count_2` | the count | 3 of 3 | 1 | another |

"Exact" is: 0 wrong states of the 300,000 of the lesson, and 0 of the 60,000 of the test. The test
is no set of new states only: of its 60,000 states, 9,032 to 9,264 for the chain `writes` and
14,180 to 14,284 for the other two chains have the same given values as a state of the lesson. The
given values are what the blocks of a chain get of a state, and not the whole state: the candidates
for the chains `naked` and `conflict`, and for the chain `writes` also the candidates that are the
last one of their cell, the clues and the guess. A training counts this for each chain
(`test_seen`). The chains `conflict` and `naked` learn the rule of the hand-written model in each
run: their targets are as before.

**The runs of the learned model** on 2,000 puzzles of the task with as few clues as the search
finds (4.3 clues of 16 as a mean), next to the hand-written model of Sudoku:

| Run | Answers of the hand-written model | Answers of the learned model | Wrong grids | Same run |
| --- | ---: | ---: | ---: | ---: |
| `small_sums_0` | 2,000 | 2,000 | 0 | 2,000 |
| `small_count_0` | 2,000 | 2,000 | 0 | 69 |
| `small_count_1` | 2,000 | 2,000 | 0 | 65 |
| `small_count_2` | 2,000 | 2,000 | 0 | 64 |

"Same run" counts the puzzles for which the run of the learned model ends as the run of the
hand-written model does, with its last grid, and has its numbers of guesses, of guesses taken back
and of rounds. It is one number for all of these: a log does not say in which of them a run is
another. With the sum of a person the learned rule is that of the hand-written model, and each of
the 2,000 runs is the same run. With the count the answers are the same, and about 65 of 2,000 runs
only: by the sentence a clue removes more in a step (section 2), so a run can have fewer rounds.
The mean number of guesses of a puzzle is 0.0 for each model. A log has this mean with two
decimals, so a model has fewer than 10 guesses in its 2,000 runs: the logs do not say that it has
none.

The 2,000 puzzles of a run are 1,962, 1,951 and 1,958 different puzzles, for the seeds 0, 1 and 2,
and at most 1 of them is a puzzle of the lesson of the run. But nearly each answer of the size is
the answer of a puzzle of the lesson, so nearly no puzzle here has an answer that the training did
not see: the small size checks the method, and the full size is where an answer is new.

A run takes 55 to 66 minutes with one thread of a processor, and 48 to 57 of them
are for the chain `writes`, with the count as with the sum. Other jobs ran on the machine at the
time.

## 5. The runs of the full size

The lessons are those of `../never_both/learn.py` for the plain Sudoku of 9 by 9 cells: 2,000
puzzles and their answers, and with the argument `together` 6,000 answers more for the count, 8,000
in all. The table of each count is the right one: 10,206 pairs of candidates that are never
together, and each of the 10,206 has a cause with both candidates (`together.outside` is 0). None
of the 400 answers of the test has two candidates that the table keeps apart (`check.together` is
0).

| Run | Chain | Exact whole numbers | Trainings | Rule |
| --- | --- | --- | ---: | --- |
| `full_count_0` | `writes` | yes | 1 | another |
| `full_count_0` | `conflict` | yes | 1 | that of the hand-written model |
| `full_count_0` | `naked` | yes | 2 | that of the hand-written model |
| `full_count_1` | `writes` | yes | 2 | another |
| `full_count_1` | `conflict` | yes | 1 | that of the hand-written model |
| `full_count_1` | `naked` | yes | 1 | that of the hand-written model |

"Exact" is: 0 wrong states of the 900,000 of the lesson, and 0 of the 180,000 of the test. The test
has 60,000 states made from 400 other puzzles and their answers, and 120,000 states with few
candidates, which are made from no puzzle. It is no set of new states only: of its 180,000 states,
10,132 and 9,890 for the chain `writes`, and 14,293 and 13,995 for the other two chains, have the
same given values as a state of the lesson, for the seeds 0 and 1.

- **A second training.** With the seed 1, the first training of `writes` ends with whole numbers
  that are wrong in 521,652 of the 900,000 states of its lesson, and a second one, with other
  random weights and the same lesson, is exact. This happens with the sum of a person too: the
  training of `../never_both` on puzzles of the knight has it. With the seed 0, the first training
  of `naked` stops in its first part, and the second one is exact.

**The runs of the learned model** on 500 puzzles of the task with as few clues as the search finds,
next to the hand-written model of Sudoku:

| Run | Clues, mean | Answers of the hand-written model | Answers of the learned model | Wrong grids | Guesses, hand-written | Guesses, learned | Same run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_count_0` | 24.37 | 500 | 500 | 0 | 1.49 | 1.49 | 1 |
| `full_count_1` | 24.4 | 500 | 500 | 0 | 1.48 | 1.48 | 2 |

- **Each puzzle gets its answer, and these puzzles need guesses:** about 1.5 for a puzzle, as a
  mean, for each model. The two means of a run are the same with the two decimals of a log, which
  does not say that the two sums are the same. The run of the learned model is the same run as
  that of the hand-written model, in the sense of section 4, for 1 and 2 of the 500 puzzles
  only: the search with the learned rule is another search (section 2).
- **The puzzles are new for the training.** `../never_both/overlap.py` makes the puzzles of the
  runs again, with the answers of the lesson, of its test and of the count (the logs `overlap_0`
  and `overlap_1`). The 500 puzzles of a run have 500 different answers, and none of them is one
  of the 2,000 answers of the lesson, of the 400 of the test or of the 6,000 more of the count. A
  puzzle has one answer, so none of the 500 is a puzzle of the lesson or of the test.
- **The guard of the table reads answers that the count did not get.** None of the 400 answers of
  the test is an answer of the lesson or of the count, with each seed (`check_seen` of the two
  logs is 0).

A run takes about half an hour with one graphics card if each chain has one training, and about
an hour with a second training of `writes`: one training of `writes` takes 1,612 seconds, and the
two of the seed 1 take 3,278.

## 6. What a person chose, and the two limits of the project

The project asks for one training method that gives a model the rules of a task from examples, with
no step that a person designs for the task. Two limits stand in the way: a teacher gives the
targets, and people choose the layout of the model and of the training.

**What a person chose here.**

1. **The sentence.** "A written candidate removes each candidate that is never together with it" is
   still a rule that a person wrote. It is a rule about search, and not about Sudoku: it holds for
   each task whose state is a set of candidates and whose answers have some of them.
2. **What "written" means:** single in a cause, a clue, or the guess. These are the three ways of
   the model of Sudoku to take a candidate as a part of the answer, and they are as before.
3. **The number of the answers of the count:** 2,000 more at the small size, 6,000 more at the full
   size. `../never_both` counted how many pairs by chance are left for a number of answers.
4. **The task of the runs:** the plain Sudoku. `../never_both_learned` has tasks with a rule that is
   no cause.

**Against the two limits.**

- **Limit 1, a teacher gives the targets.** One item moved. No teacher runs, as before. Of the sums
  that make the targets of Sudoku from the causes, the one for the removal is gone: its place has a
  sentence that names no cell and no kind of cause, and a table that a count fills. What is left of
  the hand-written sums of Sudoku: a candidate that is single in a cause (the target of the chain
  `naked`, and inside the sentence), and a state in which a cause has no candidate (the chain
  `conflict`). These two also name no rule of Sudoku, but the first still tells a cell from each
  other cause. The sums of the mazes and of the formulas are untouched: a formula has its rules in
  its clauses and not in what its answers have in common, so this count does not apply to them.
- **Limit 2, people choose the layout.** Nothing moved. Which neurons learn together, what a block
  reads, the examples and the settings are as before. The number of the answers of the count is one
  setting more.

## 7. What this does not show

- **More seeds, and other draws of the answers.** The full size has two trainings, each with one
  draw of 8,000 answers. No count here says how often 8,000 answers of the plain Sudoku leave two
  candidates apart by chance. `../never_both` counted one draw: 1 such pair with 1,000 answers,
  and none from 2,000 on.
- **That the table is right for a task in general.** For the plain Sudoku the table of the runs is
  the table "share a cause", which the log can check (`together.outside`). The guard of a lesson
  is a sample of 400 answers: it does not prove a table right.
- **A task with a rule that is no cause.** The runs are the plain Sudoku. `../never_both_learned`
  has the tasks `knight` and `consecutive`.
- **That the search with the learned rule gives the answer of each puzzle.** It does for 2,000
  puzzles of each of 3 seeds at the small size, and for 500 of each of 2 seeds at the full size.
- **That the learned weights are the rule of the sentence in each state.** A chain is exact in the
  states of its lesson and of its test. No check here compares its weights with weights that a
  person would write for the sentence.
- **The other sums that a person wrote.** A candidate that is single in a cause, and a state with
  no answer, are as before, and so is each sum of the mazes and of the formulas.
## 8. The files

- `run.sh` writes a log, whose first line is its command. `runs.sh` has the runs of the logs in
  their order. The script of each run is `../never_both/learn.py`.
- `logs/` and `notes/`: `small_sums_0` is a run with the sum that a person wrote, for the
  comparison. `small_count_0`, `small_count_1` and `small_count_2` are the runs of section 4, and
  `full_count_0` and `full_count_1` those of section 5. The notes have the states of the
  trainings. `overlap_0` and `overlap_1` are the counts of the puzzles of the runs of section 5,
  by `../never_both/overlap.py`.

```
./runs.sh
```

**Each log of this folder is of a run with the code of this branch.** After a review from outside,
a lesson got a check of its causes with the answers of the count, and each run ran again: the four
trainings of the small size on the processor, the two of the full size on the same graphics card as
before, and the two counts of the puzzles. Each training gives the lines of its first run but for
the seconds. The first runs of the full size were before the change of `../shared_cells`, which
adds another form of the chain `writes` (the sites `units`): these trainings, with the sites
`digits`, are the same with that change.
