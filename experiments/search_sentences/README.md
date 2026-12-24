# One set of sentences for the targets of each task, and marks for two targets

A training of this project with no teacher makes the target of a neuron from the answers of its
problems. Until now a person wrote the step from the answers to a target for each task: a sum for
Sudoku, another for the formulas (SAT), another for the maze. This experiment takes a part of
the knowledge of a task out of these steps, for the **rule neurons**: the neurons that say what
follows from a state of the search, or that a state is wrong.

**The short result.** Section 1 has the words. In short: a **candidate** is one digit in one cell,
or one literal of a formula. A **cause** is a set of candidates of which each answer has exactly
one. A **mark** says how a state was made, for example "the answer is inside". The **teacher** is
the rule function of a normal search program: no training here reads it, and it is a check after a
training.

- **One module makes the targets of the three tasks.** `sentences.py` has five sentences about a
  search. Its code names no task: it has no cell, no clause and no maze, and it imports no
  module of a task. The lessons of Sudoku, of the formulas and of the maze call it. Without a
  new argument, the targets of a lesson are the numbers of before.
- **Three targets that a person wrote for one task now come from the answers.** Each is behind
  an argument, so a run without the argument is the run of before: a run of the maze with no
  new argument gives 19 of 19 lines of the earlier log again, but for their seconds.
  - *Formulas, the removal of a literal:* a count over the answers, as for Sudoku in
    `../removal_rule`. The count finds 50 pairs of literals that are never together at the full
    size, the two literals of each variable, and no other pair.
  - *Maze, "the search arrived":* the mark of the end of a way. Before, the lesson read the
    neurons of the goal for it.
  - *Sudoku, "this state is dead":* a mark of the state, and a count of the answers inside it.
    Before, a sentence read the causes for it.
- **The formulas: 12 of 12 runs, the same trainings as before.** These are 6 seeds at each of
  two sizes. The table of the count has the pairs of the causes and no other pair, and the two
  sums then give the same numbers. Each of the 62 lines of the two logs is the line of the
  earlier log but for its seconds and for the two facts of the count, which 48 of the lines
  have. This is no new evidence that the chains learn: the seeds and the device are the same.
- **The maze: 24 of 24 runs with the marks, if one weight is shared over the cells.** These are
  12 seeds at each of two sizes. The lesson of the chain for the arrival then has the states of
  the ways only, 300,000 fewer than before, and its table is the hand-written one in each run.
  The teacher finds 0 wrong of 9,576,109 states. With a weight of its own for each cell, the
  full size fails for 6 of 6 seeds: 2 to 10 of the 256 cells are the end of no state of a
  lesson, and the weight of such a cell gets no example (section 4.2).
- **Sudoku: 12 of 12 runs with the marks and the states of the causes.** The chain for a dead
  state learns the rule of the hand-written model in its first training, for 6 seeds at each
  of two sizes. The teacher finds 0 wrong of 9,223,488 states of its own. Its lesson has the
  states that are made for each cause. With the marks and without these states, none of 3
  runs is solved, with 8 trainings each: the seeds 0 and 1 at the small size, and the seed 0
  at the full size (section 4.3).
- **What a person still writes.** The five sentences. For each task, what writes a candidate
  and the order in which a guess is tried. For the formulas, the check of a value for each
  variable against the clauses. For Sudoku, which candidates are one cell, and the target of
  the guess. One of the sentences has a count of the answers in its place in this experiment.
  Two are the order of the tries of the search, and they stay while a person writes the
  search (section 5).
- **Against the two limits of the project** (section 6). Limit 1, the targets: three targets
  that a person wrote for one task come from the answers now. It is not at zero, and what is
  left is not the same for each task. Limit 2, the layout: it grew. The marks need a shared
  weight in the maze, and states that are made for the causes in Sudoku.

## 1. The words

- **Candidate.** One thing that an answer can have: a digit in a cell of Sudoku, or a literal of
  a formula, which is a variable or its opposite. A **state** of a search is the set of the
  candidates that are still alive.
- **Answer.** For Sudoku, the grid of a puzzle. For a formula, a value for each variable. For a
  maze, a way from the start to the goal.
- **Cause.** A set of candidates of which each answer has exactly one. A search over the answers
  finds these sets (`answers.causes_of`). For Sudoku they are the 9 digits of a cell, and the 9
  cells of a digit in a row, a column or a box. For a formula they are the two literals of a
  variable.
- **Never together.** Two candidates that no answer of a count has both
  (`sentences.never_together`).
- **Written.** The search takes a candidate as a part of the answer: a clue, a guess, or the
  one candidate that is left of a cause.
- **Target.** The value that a neuron must have in a state of a lesson. A **sum** is a step from
  a state and from tables to a target.
- **Mark.** What is known of a state from how it was made, with no look at its neurons. Example:
  a state that was made from an answer by adding candidates has this answer inside.
- **Chain.** A set of blocks of neurons that one training solves together. **Solved** means: the
  whole numbers of the training give each target of each state of the lesson.
- **Site.** A place of the model where the same work is done: a cell, or a cause. The weights of
  the sites of a chain are shared: one value for each site.

## 2. The five sentences

`src/bdh_sudoku/backtracking/sentences.py` has them. The tables come from counts of the answers.

| | Sentence | In plain words | Reads |
|---|---|---|---|
| 1 | `single` | A candidate is the one that is left of a cause. Each answer in the state has it. | the causes |
| 2 | `dead` | A cause has no candidate left. No answer is in the state. | the causes |
| 3 | `removed` | A written candidate removes each candidate that is never together with it. | "never together" |
| 4 | `open_causes` | A cause has more than one candidate left. The search can choose there. | the causes |
| 5 | `first` | Of the things that the search can choose, it takes the first one. | an order |

The sentences 1 to 3 are steps of logic. They follow from "each answer has exactly one candidate
of a cause" and from "no answer has both". The sentences 4 and 5 are the order of the tries of the
hand-written search. A person wrote all five.

The module has one more function, `inside`: a state has an answer of a table inside. It is a
count for a mark, and no sentence. A later experiment, `../forced_count`, adds a second count
that is no sentence, `forced`.

## 3. What makes each target

"Before" is the state of `../removal_rule` and `../maze_ways`. The last column says what turns
the new form on. Without the argument, a lesson is the lesson of the earlier logs.

| Task | Target | Before | Now | Argument |
|---|---|---|---|---|
| Sudoku | a candidate is forced | sentence 1, with the cell of a candidate from its number | the same, with the cell through one helper | none |
| Sudoku | a candidate is removed | sentence 3 with a count (`../removal_rule`), or a sum of a person | the same | `together` |
| Sudoku | the state is dead | sentence 2 | a mark, and a count of the answers inside | `marks` |
| Formulas | a variable has no value, the guess | sentences 4 and 5 | the same | none |
| Formulas | a literal is removed | a sum of a person over the two literals of a variable | sentence 3 with a count | `together` |
| Formulas | the state is dead | a mark, and for a value of each variable a check of the clauses | the same | none |
| Maze | the search can enter a cell | a count over the steps of the ways, and sentence 5 | the same | none |
| Maze | the search arrived | the neurons of the goal of the state | the mark of the end of a way | `marks` |

Six notes on this table.

- **The cell of a candidate of Sudoku.** The neurons that give the answer of Sudoku read the
  candidates of a cell. So a lesson must know which causes are cells. The lesson is given this,
  before and now: the candidate of a digit in a cell has the number cell * side + digit, and
  the lesson reads the cell from this number. Now it does so through one helper: a cause is a
  **place** if its candidates have one place in common (`sentences.one_place`), and the lesson
  gives the helper the place of each candidate. No search finds the places. What a lesson
  knows did not change here.
- **What writes a candidate.** The sentence 3 reads which candidates are written, and each
  task says this by hand. Sudoku writes a candidate that is single in a cause, a clue and a
  guess (`answers.cause_roles`). The formulas write a literal once for each clause that forces
  it, for a cause that is open only, and the literal of a guess or of a guess that is taken
  back (`sat_answers.states`, `sat_answers.guess_marks`).
- **A dead state of the formulas.** A lesson of the formulas has two kinds of states. A state
  with the answer of its formula inside is sound: this is a mark. A state with a value for
  each variable is sound if the values are an answer, and the lesson checks this with the
  clauses of the formula (`sat_answers.states`). This check knows what a formula is. A person
  wrote it, and this experiment does not change it.
- **An open cause.** The sentence 4 says that a cause is open if more than one of its
  candidates is alive. The sums of the formulas of the earlier runs had "each candidate of
  the cause is alive". For the two literals of a variable this is the same. For a wider cause
  it is not: `sat_answers.states` and `sat_answers.cause_roles` then give other numbers than
  before. No lesson has such causes: a lesson of the formulas fails if its causes are not the
  pairs.
- **The marks of a dead state of Sudoku.** A lesson has random states of three kinds
  (`answers.random_states`). A state of the first kind has the answer of its puzzle inside: it
  is sound. A state of the third kind is an end inside the puzzle that is not its answer: each
  cell has one digit or none, each clue is there, and the puzzle has one answer. So it is dead.
  A state of the second kind has no such mark, and the chain does not get it.
- **The states of the sites.** The chain for a dead state has the causes as its sites: each
  inner neuron reads the candidates of one cause. Its lesson has 10 made-up states for each cause
  at the full size (5 at the small size): each candidate of the cause is off and each other
  candidate is on, and the same with one candidate of the cause on. Before, the sentence 2 gave
  their targets. With `marks` the target is a count: 1 if an answer of the lesson is inside the
  state (`sentences.inside`).

## 4. The runs

Each run has 2,000 problems for a seed, and the sizes of the model are those of the earlier
experiments: the small size has 16 cells of Sudoku, 5 variables and a maze of 3 by 4 cells. The
full size has 81 cells of Sudoku, 50 variables and a maze of 16 by 16 cells. The trainings ran on
the graphics card.

### 4.1 The formulas: the removal from a count

`logs/formulas_small.log` and `logs/formulas_full.log`: the four chains of the formulas for the
seeds 0 to 5, with 2,000 answers more for the count (`together=2000`).

| Size | Seeds | Chains solved | Answers of the count | Pairs | Pairs outside the causes | Lines that are those of `../formula_answers` |
|---|---|---|---|---|---|---|
| small | 6 | 24 of 24 | 4,000 | 5 | 0 | 31 of 31 |
| full | 6 | 24 of 24 | 4,000 | 50 | 0 | 31 of 31 |

- The count finds the two literals of each variable, and no other pair. With such a table the
  sentence 3 gives the numbers of the sum that a person wrote: a test compares the two sums
  (`tests/test_search_sentences.py`). So a training is the training of
  `../formula_answers/logs/train_small.log` and `train_full.log` again: same seed, same device,
  same numbers. A line here is the line there but for `seconds` and for the two facts of the
  count (`together` and `check_together`), which the 24 lines of the chains of a log have and
  the earlier lines do not. The same lines show that the trainings ran as before. They do not
  show the targets one by one.
- No answer of the 400 formulas of the test of a seed has two literals of a pair
  (`check_together` is 0 in each line).
- A count of few answers can go wrong. With 10 formulas in a lesson and no answer more, two
  literals of two variables are never together by chance. A test of the code has two such
  lessons: one fails by the check with the answers of the test, and one passes with two pairs
  that are no rule (`tests/test_search_sentences.py`).

### 4.2 The maze: the arrival from the end of a way

The chain `arrived` is one neuron. It reads, for each cell, a neuron that is on if the search is in
this cell and the cell is the goal. Before, the target was "one of these neurons is on": the
lesson told the neuron its own rule. With `marks=1` the target is 1 for a state that is the last
one of its way, and the chain gets the states of the ways only. In these states the two targets
are the same numbers. The random states of the earlier lessons have no mark.

`logs/maze_small.log` and `logs/maze_full.log` have the cells as the sites of the chain
(`cells=1`): one weight, the same for each cell. So do `logs/maze_fresh_small.log` and
`logs/maze_fresh_full.log`, with other seeds. `logs/maze_one_small.log` and
`logs/maze_one_full.log` have one site, as the earlier experiments: a weight of its own for each
cell.

| Log | Weights of `arrived` | Size | Seeds | Solved | States of a lesson | Hand-written table | Wrong in the test of the lesson | Wrong for the teacher |
|---|---|---|---|---|---|---|---|---|
| `maze_small` | one for all cells | small | 0 to 5 | 6 | 9,029 to 9,262 | 6 of 6 | 0 of 11,016 | 0 of 2,225,341 |
| `maze_full` | one for all cells | full | 0 to 5 | 6 | 43,637 to 45,165 | 6 of 6 | 0 of 53,920 | 0 of 2,561,366 |
| `maze_one_small` | one for each cell | small | 0 to 5 | 6 | 9,029 to 9,262 | 6 of 6 | 0 of 11,016 | 0 of 2,225,341 |
| `maze_one_full` | one for each cell | full | 0 to 5 | 6 | 43,637 to 45,165 | 0 of 6 | 28 of 53,920 | 11,694 of 2,561,366 |
| `maze_fresh_small` | one for all cells | small | 100 to 105 | 6 | 9,115 to 9,332 | 6 of 6 | 0 of 11,184 | 0 of 2,226,106 |
| `maze_fresh_full` | one for all cells | full | 100 to 105 | 6 | 43,583 to 45,382 | 6 of 6 | 0 of 53,101 | 0 of 2,563,296 |

"Solved" counts the seeds whose chain is right in each state of its lesson, in one training. The
states of the teacher are those of its lesson and of its test, over the seeds of the log. The
earlier lesson of a seed had 300,000 random states more, and its test 60,000 more.

- **With the shared weight, the table of the chain is the hand-written one in 24 of 24 runs.**
  The teacher finds 0 wrong of 9,576,109 states. The chain `moves` does not read the marks: its
  lines are those of `../maze_ways/logs` but for `seconds` and for the number of the states with
  a mark. The model with the learned tables runs as the model of the earlier log: each of the 24
  lines of a model is the earlier line but for its seconds.
- **With a weight for each cell, the full size fails for 6 of 6 seeds.** A maze gives a state for
  each cell of its way, and 48 states for a longer way. For the seed 0 at the full size, 1,938
  of the 2,000 ways have their end among these states, and 8 of the 256 cells are the end of
  none. Over the six seeds, 2 to 10 cells are the end of none. The training leaves the weight of
  such a cell at 0. The chain is still "solved": each state of its lesson is right.
- **The wrong states are the new states.** A state of a check is **new** if no state of the
  lesson of the seed has the same values of the neurons that the chain reads. At the full
  size, 11,694 of the 2,561,366 states of the teacher are new for the seeds 0 to 5, and 28 of
  the 53,920 states of the test of the lesson: the search is in the goal, in a cell that is the
  end of no state of the lesson. With a weight for each cell, the chain is wrong in each of
  these states and in no other. With the shared weight, it is right in each of them, and in the
  8,460 new states of the teacher for the seeds 100 to 105. At the small size no state of a
  check is new.
- **The model with the wrong table.** The check of a model has 2,000 mazes of 16 by 16 cells,
  of which 1,571 have a way. With a weight for each cell, the model of a seed gives the answer
  of the program for 1,947 to 1,987 of the 2,000: the same cells of the way, or no way. It
  makes the moves of the program in the same mazes. With the shared weight it does both for
  each of the 2,000, as the model of the earlier log.
- **The seeds 100 to 105.** The shared weight was chosen after the seed 0 failed at the full
  size with a weight for each cell. The runs of the seeds 100 to 105 with the marks and the
  shared weight ran one time, after this choice. Their mazes are not new: they are the mazes
  of `../maze_ways/logs/fresh_small.log` and `fresh_full.log`, where they ran with the earlier
  target. This order of the trials is the account of the author. No log shows it: `runs.sh`
  has the commands in another order.
- **The shared weight is a choice of a person.** It says that the rule is the same in each cell.
  The sites come from the ways of the lesson, as for the chain `moves` (`../maze_ways`).
- **A run with no new argument.** `logs/maze_before_small.log` is the run of
  `../maze_ways/logs/train_small.log` again, with the code of this experiment: 19 of 19 lines
  are the same but for their seconds.

### 4.3 Sudoku: a dead state from marks

`marks.py` trains the chain `conflict` alone. `logs/marks_small.log` and `logs/marks_full.log`
have the marks. `logs/sentence_small.log` and `logs/sentence_full.log` have the sentence 2 as the
target, as the earlier lessons, for one seed. `logs/puzzles_small.log` and
`logs/puzzles_full.log` have the marks and no state of the sites (`alone=0`).

| Log | Target of a dead state | Size | Seeds | Solved | Trainings of a seed | States with a target | Made-up states | Wrong for the teacher |
|---|---|---|---|---|---|---|---|---|
| `marks_small` | marks | small | 6 | 6 | 1 | 133,333 | 320 | 0 of 2,272,327 |
| `marks_full` | marks | full | 6 | 6 | 1 | 200,000 | 3,240 | 0 of 6,951,161 |
| `sentence_small` | sentence 2 | small | 1 | 1 | 1 | 300,000 | 320 | 0 of 378,542 |
| `sentence_full` | sentence 2 | full | 1 | 1 | 1 | 900,000 | 3,240 | 0 of 1,158,440 |
| `puzzles_small` | marks | small | 2 | 0 | 8 | 133,333 | 0 | no check |
| `puzzles_full` | marks | full | 1 | 0 | 8 | 200,000 | 0 | no check |

"States with a target" are the random states of a lesson, without the made-up states. The states
of the teacher are those of its lesson and of its test, over the seeds of the log.

- **With the marks, each training gives the rule of the hand-written model.** `reference_rule` is
  true in each line: the learned blocks have one neuron for each cause, which is on if the cause
  has no candidate. The lesson has 4 of 9 as many states as the lesson with the sentence at the
  small size, and 2 of 9 at the full size.
- **The check.** The teacher makes states of its own: the states of searches, random states
  and states with few candidates. It gives the targets of its rule function. With marks, no
  target of the lesson comes from the sentence 2, and the learned blocks give the `sound` of
  the teacher in each of these states.
- **Without the states of the sites, 3 of 3 runs fail.** A training then has the marks of the
  puzzles only. Each of the 8 trainings of each of the 3 runs is stopped at the check after the
  stage of `empty_cell+no_place`, which makes whole numbers of the weights of the inner
  neurons: more than a tenth of the examples are wrong there. The runs are the seeds 0 and 1
  at the small size and the seed 0 at the full size, with the settings of the other runs. No
  run tried other settings for such a lesson, so the runs do not show that no lesson without
  these states can work. The count `alone_kinds` of a line gives a likely reason. In nearly
  each dead state of a lesson, a row, a column and a box have no place for a digit at once: a
  cell that lacks the digit of the answer takes the place of this digit from all three. By the
  counts of each kind, this is so in 66,294 or more of the 66,666 dead states of a seed
  at the small size, and in 99,991 or more of the 100,000 at the full size. At the
  full size, in at most 2 of the 100,000 dead states of a seed the causes with no candidate are
  of one kind only, and never the cells only or the boxes only. So these states do not say
  which cause makes a state dead. No run tests this reason alone: the made-up states also have
  another source of their targets, the count.

## 5. What a person still writes, and why

For the targets of the rule neurons of the three tasks:

- **The five sentences.** With `marks`, Sudoku does not use the sentence 2, and four are left.
- **What writes a candidate,** for each task (section 3). Sudoku: a single candidate, a clue,
  a guess. The formulas: a literal that a clause forces if its cause is open, and the literal
  of a guess.
- **The order of the tries.** A guess of the formulas writes the first literal of its variable,
  and a guess that is taken back writes the second one (`sat_answers.guess_marks`). The maze
  enters the first cell in the order of the cells.
- **What an answer of a formula is.** A lesson of the formulas checks a value for each variable
  with the clauses (section 3).
- **Which candidates of Sudoku are one cell.** The numbers of the candidates say it.
- **The kinds of states with a mark,** for Sudoku and for the formulas.

One target is outside this experiment, and it knows its task: **the guess of Sudoku**. Its target
is the first cell of a class of cells, and the smallest digit of this cell
(`answers.guess_roles`). A count of the cost of a search gives the order of the classes, and a
person chose the classes (`../answer_targets`).

Why the sentences are there. The neurons that learn here are read by a search that a person
wrote. That search needs each neuron to mean one fixed thing: "this candidate is forced", "this
candidate is removed", "this state is dead", "the search can choose here". A lesson must say
this meaning to the neuron.

- **The sentences 1, 2 and 3 are steps of logic from the answers.** For the sentence 2 this
  experiment has a count in its place: "no answer of the lesson is inside the state". In the
  states that are made for one cause, this count gives the numbers of the sentence (section
  4.3). In a state of a search it does not: a state can have no answer inside while each
  cause still has a candidate. For the sentences 1 and 3, counts of this kind are other
  targets: "each answer inside the state has the candidate", and "no answer inside has it".
  They are not the sentences. In a state with no answer inside, the second count removes each
  candidate, and the sentence removes none if nothing is written. And the two sentences give
  a number of causes or of written candidates, where such a count says yes or no. No run here
  uses a count for the sentences 1 and 3. If one can take the place of a sentence in a lesson
  is open. A later experiment, `../forced_count`, has the first count as the target of one
  chain of Sudoku, in states that a person made for one cell at a time.
- **The sentences 4 and 5 do not follow from the answers.** They are the order of the tries of
  the search that a person wrote. They go only if the search itself is learned. The original
  model of the BDH papers learns the whole way from a puzzle to its answer, and no run of this
  project does that for a search.

## 6. Against the two limits

The two limits of the project, with each item.

**Limit 1: a teacher gives the targets.**

| Item | Before this experiment | Now |
|---|---|---|
| The teacher in a lesson | not used, in each task | the same |
| Formulas: the removal of a literal | a sum that a person wrote for the formulas | sentence 3 with a count, with `together` |
| Maze: "arrived" | the neurons of the goal | the mark of the end of a way, with `marks` |
| Sudoku: "this state is dead" | sentence 2 | a mark and a count, with `marks` |
| Sudoku: which candidates are one cell | the number of a candidate | no change: the same number, through one helper |
| Sudoku: the target of the guess | the cells of a class, the smallest digit | no change |
| Formulas: what an answer is | a check of the clauses for a value of each variable | no change |
| Each task: what writes a candidate | by hand | no change |
| Each task: the order of the tries | by hand | no change |
| Sentences that know no task | written three times, once for each task | 5, in one module |
| Targets from marks | dead state of the formulas | also: dead state of Sudoku, arrival of the maze |

So three targets that a person wrote for one task come from the answers now. Limit 1 is not at
zero. A person wrote the five sentences, what writes a candidate, the order of the tries, the
check of an answer of a formula, the cell of a candidate of Sudoku, the kinds of states with a
mark, and the target of the guess of Sudoku. Section 5 says what a count can do for the sentences.

**Limit 2: people choose the layout.**

| Item | Change |
|---|---|
| Which neurons learn together, what they read | no change |
| The sites of the arrival of the maze | one choice more: the cells as the sites, needed with the marks at the full size |
| The states of a lesson | no new states. With `marks`, the states that are made for the causes of Sudoku carry the rule: without them the training fails |
| The settings | one more: the number of the answers of the count of the formulas (2,000) |
| The 380,000 states that one chain asks the teacher | no change: a lesson from answers asks the teacher nothing, here as before |

Limit 2 grew a little. A mark gives fewer states with a target than a sentence gives: only the
states that were made in a known way. The layout must make up for that.

## 7. What the runs do not show

- **No new evidence that the formulas learn.** The 12 runs are those of `../formula_answers`:
  the seeds 0 to 5 at each of two sizes, on the same device, with the same targets. They are
  the same trainings.
- **The marks of the maze are the old numbers.** In the states of the ways, "the last state of
  the way" and "a neuron of the goal is on" are the same. What changed is where the lesson reads
  the target, and that the random states are gone from this chain.
- **The marks of Sudoku need puzzles with one answer.** An end inside a puzzle with two answers
  can be its other answer, and the mark "dead" is then wrong. The puzzles of the lessons have one
  answer each.
- **A solved chain can be wrong.** The chain `arrived` with one site is solved at the full size,
  and wrong in states of the check. "Solved" reads the states of the lesson only.
- **Most states of a check are not new.** For the arrival of the maze, no state of a check is
  new at the small size, and 20,154 of 5,124,662 states of the teacher are new at the full
  size (section 4.2). The lines of Sudoku do not have this count. `../formula_answers` has it
  for the formulas.
- **The new states of the maze are few different states.** The chain `arrived` reads the
  neurons `arrive`, of which none or one is on. So a model of 16 by 16 cells has 257 different
  inputs of this chain at most. The 20,154 new states are counted one by one. They are
  states with the search in the goal, in a cell that is the end of no state of the lesson: a
  seed has 2 to 10 such cells.
- **The seeds of a log share mazes.** The mazes of the test of a seed are drawn with the seed 5
  more, and a draw makes its mazes one after the other. So the 400 mazes of the test of the
  seed 0 are the first 400 mazes of the lesson of the seed 5, and those of the seed 100 are
  the first 400 of the seed 105. The answers of the formulas of a test repeat in the same
  way, with other formulas, and so do the made-up puzzles of the small Sudoku. The puzzles
  of 81 cells do not: a lesson has puzzles of the first half of the data, and its test of
  the second half. The six seeds of a log are not six draws that share nothing.
- **The model was not run with the learned blocks of Sudoku.** `marks.py` trains one chain. Its
  blocks give the rule of the hand-written model (`reference_rule`), and no run of a model
  with them checks this again.
- **The seeds 0 to 5 were not free of choices.** This is the account of the author, and no
  log shows it. The seed 0 ran first, on 2026-12-23, and the forms of this text were chosen
  with sight of it: the states of the sites for Sudoku, and the shared weight for the maze.
  The author left out no seed that ran. Of the runs with the marks, only those of the seeds
  100 to 105 of the maze ran after the last choice, and their mazes ran before with the
  earlier target.

## 8. The files

- `src/bdh_sudoku/backtracking/sentences.py`: the five sentences and the counts.
- `marks.py`: the training of the chain `conflict` of Sudoku with marks.
- `../formula_answers/train.py` with `together`, and `../maze_ways/train.py` with `marks` and
  `cells`: the runs of the formulas and of the maze.
- `runs.sh`: the commands that make the 15 logs again. Their order is not the order of the
  trials. `run.sh` writes a log with its command.
- `logs/`: the 15 logs.

```bash
./runs.sh
```

The runs take about 3 hours with a graphics card and 16 processors, one after the other. The
full size of Sudoku reads `data/train.csv`.
