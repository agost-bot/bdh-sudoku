# The targets of the three rule chains of Sudoku from counts and marks, in one model

Three earlier experiments each replaced one target that a person wrote for Sudoku by a count
over answers or by a mark. Each of them trained one part of the model alone. This experiment
trains the three parts with the three new targets at once, puts them into one model, and runs
that model on puzzles. It then does the same for a task that none of the three experiments
read.

Section 1 has the words. Section 2 has the plan and its bars, which were written and
committed before the first run of the full size. The results come after the runs.

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas by a search inside the model. A **chain** is a set of blocks of neurons that one
  training solves together. The model has three rule chains for Sudoku: `writes`, `conflict`
  and `naked`.
- A **candidate** is one digit in one cell that the search has not ruled out. At 9 by 9 cells
  there are 729. A **state** says which candidates are left.
- A **cause** is a set of candidates of which each answer has exactly one: the 9 digits of a
  cell, or the 9 places of a digit in a row, a column or a box. A search finds the causes in
  answers, with no knowledge of the rules (`answers.causes`).
- A **target** is the value that a training asks of a neuron in a state. A **lesson** is the
  states of a training with their targets.
- A chain is **solved** if its weights are whole numbers that give each target of its lesson
  and of the test of its lesson (`exact` in a log).
- The **teacher** is a normal search program that gives targets. No training of this
  experiment reads it.

The three new targets, each from an earlier experiment. An answer is **inside** a state if
each candidate of the answer is left in the state.

- **`together`, for the chain `writes`** (`../removal_rule`). Before, a sum that a person
  wrote for Sudoku said which candidates a written candidate removes. Now: a written
  candidate removes each candidate that is never together with it in an answer, and a count
  over answers fills the table "never together".
- **`marks`, for the chain `conflict`** (`../search_sentences`). Before: a state has a
  conflict if a cause has no candidate left. Now a state has a mark that says how it was
  made: with an answer inside, or as an end with no answer. States with one cause alone get
  their target from a count of the answers inside.
- **`forced`, for the chain `naked`** (`../forced_count`). Before: a candidate is forced if
  it is the one candidate left of its cell. Now: a candidate is forced if each answer inside
  the state has it. This is a count, in states that are made for one cell at a time.

## 2. The plan and its bars

**Why.** `../removal_rule` trained the three chains with `together` and ran the model, with 2
seeds at the full size. `../search_sentences` trained the chain `conflict` alone with `marks`,
and `../forced_count` the chain `naked` alone with `forced`. No model ran with the blocks of
these two, and no run had the three arguments together.

**The runs.** `../never_both/learn.py` has the two arguments `marks` and `forced` for this.
Each run is one seed at the full size of 9 by 9 cells, on a graphics card, with the three
arguments. It trains the three chains, puts the learned weights into the model, and runs the
model on 500 other puzzles with as few clues as a search finds (`share=0.0`).

- **Plain Sudoku**, the seeds 200 to 205. No earlier run of this project has a lesson of
  Sudoku with one of these seeds, so no choice of the three targets read these lessons.
- **The task `king`**, the seeds 200 to 205: a Sudoku in which equal digits never touch at a
  corner (`../never_both/tasks.py`). The task is new in this experiment. The three targets
  were made with the plain Sudoku, and `together` also with the tasks `knight`, `consecutive`
  and `corners` of `../never_both_learned`. The count of `together` gets 16,000 answers more,
  as for the task `knight`: nobody looked at answers of `king` to choose this number.

- **Plain Sudoku at the small size** of 4 by 4 cells, the seeds 200 to 205, on the
  processor, with 2,000 other puzzles each. These six runs were added to the plan after the
  first run of the full size had started and before any run had a result. The small size
  is a weak check: it has 288 answers, and a lesson has each of them. The task `king` has
  no answer at this size.

- **The task `corners` at the small size**, the seeds 200 to 205, as the plain Sudoku of
  that size: the first and the last cell of the grid never have the same digit
  (`../never_both_learned`). These six runs were added to the plan after the first run of
  the plain Sudoku of the full size had its result, and before any run of a task with a
  pair rule had one. `../never_both_learned` trained this task with `together` alone, with
  the seeds 0 to 2.

**The bars**, for each of the two tasks at the full size, and for the two tasks at the small
size with 2,000 puzzles in the place of 500:

1. Each of the 18 chains (3 chains, 6 seeds) is solved.
2. Each of the 6 learned models gives the answer of each of its 500 puzzles: 3,000 runs with
   no wrong grid and no run that does not stop.

A lesson that fails before its training (too few answers for a count, for example) counts as
a chain that is not solved. These numbers are reported with no bar: the trainings that a
chain takes, if a learned rule is that of the hand-written model, the guesses of the learned
model and of the hand-written model of Sudoku, and how many runs end as its run.

For the task `king` the second bar is the weaker one to expect. In `../never_both_learned`,
the learned model of the task `knight` solved 499 of 500 puzzles and took far more guesses
than a search needs, because the chain `conflict` sees a conflict only when a cause is empty.
Nothing in this experiment changes that.

**Each run is made once.** If a run stops for a reason of the script (an error of the code),
the script is repaired and the run is made again, and section 3 says so.

**Two counts with no bar.** Both scripts were written after this plan, and they train
nothing.

- `removal_count.py` counts what the answers give in the place of the one sentence that is
  left in the targets of the three chains. Section 5 has it.
- `stop_count.py` counts where a rule that reads only the answers stops the draw of the
  answers of the count of `together`, in the place of the number that a person gave for a
  task. Section 6 has it. The script was tried with answers of the plain Sudoku and of the
  tasks `corners` and `knight`, and it was committed before its six runs for the task
  `king`: no value of the script was chosen with answers of `king`.

## 3. The results

`runs.sh` has the commands, and `logs/` has the output of each: one log for a run. `notes/`
has the lines that a training wrote while it ran. In the table, a **wrong grid** is a grid
that fits the rules of Sudoku and the clues and breaks the pair rule of the task: the plain
Sudoku has none by this count. The hand-written model of Sudoku ran on the same puzzles.

| Logs | Task | Size | Chains solved | Trainings of a chain | Puzzles | Answers of the learned models | Wrong grids | Runs that do not stop | Mean guesses of a learned model | Wrong grids of the hand-written model of Sudoku | Its mean guesses |
|---|---|---|---|---|---|---|---|---|---|---|---|
KING-TODO rows

- **The plain Sudoku of the full size meets both bars.** Each of the 18 chains is solved:
  17 in the first training, and the chain `writes` of the seed 204 in its second one. The
  module stopped its first training at the stage of the block `writes` (`tried` of the
  log). Each of the 6 learned models gives the answer of each of its 500 puzzles. A puzzle
  has 24.4 clues as a mean. For each seed, the mean number of guesses of the learned model
  is that of the hand-written model on the same puzzles.
- KING-TODO the task `king`
- **The small size meets both bars**, for the plain Sudoku and for the task `corners`. 36 of
  36 chains are solved in the first training, and the 12 learned models give 24,000 of
  24,000 answers. A puzzle of the plain Sudoku of this size needs no guess. For the task
  `corners`, the hand-written model of Sudoku gives 2,401 wrong grids for the 12,000
  puzzles: it does not have the pair rule, and by the rules of Sudoku alone such a puzzle
  has more than one answer. The learned models give no wrong grid.
- **The learned rules.** KING-TODO In each of the 24 runs, the learned table of `naked` is
  the hand-written table, and the learned rule of `conflict` is that of the hand-written
  model, with its inner neurons in other places (`reference` and `reference_rule` of a
  log). The learned rule of `writes` is another one. With the count of the pairs, a clue or
  a guess removes its digit from its row, its column and its box in one step, where the
  hand-written model takes two (`../removal_rule`). So a run of a learned model has other
  rounds than the run of the hand-written model on the same puzzle: 0 to 4 of the 500
  runs of a seed of the plain Sudoku of the full size end with the same numbers of guesses
  and of rounds (`same_run`).
- **The time.** The three chains of a run of the plain Sudoku of the full size take 28 to
  29 minutes on the graphics card (`seconds` of a log), and one training of the chain
  `writes` takes 27 of them. Those of the seed 204 take 56 minutes. The chains of a run of
  the small size take 46 to 53 minutes on 4 processors. KING-TODO time

## 4. What the runs show, and what they do not

**What they show.** The three replacements of the earlier experiments hold together. Each
was tested alone before. Here one run trains the three chains with the three new targets,
and the model with the three learned parts solves puzzles whose answers no lesson and no
count had.

- **The puzzles of the full size are new.** For each seed, none of the 500 answers of the
  runs is an answer of the lesson, of its test or of the count (`answers_seen` of the 12
  logs `overlap_*` is 0). The count of the overlap makes the puzzles of a run again, and
  runs no model on them.
- **The puzzles of the small size are not.** The size has 288 answers, and the task
  `corners` 216. A lesson has 284 to 288 of them for the plain Sudoku and 215 or 216 for
  `corners`. The small runs show that the learned parts work together in the model. They
  do not show it for answers that are new.
- **The guard of the count of the pairs.** No answer of the 400 puzzles of the test of a
  lesson has two candidates that the table keeps apart (`check.together` is 0 in each run).
  At the full size none of these 400 answers is an answer of the lesson or of the count
  (`check_seen` of the logs `overlap_*` is 0), so the guard tests the table with each.

**What they do not show.**

- **That a learned chain is right in each state.** A chain is solved if it is right in the
  states of its lesson and of its test. For the chain `naked`, the test has the states of
  the lesson, with a count over other answers. For the chain `writes`, 9,972 to 10,157 of
  the 180,000 states of a test of the plain Sudoku of the full size are states of the
  lesson (`test_seen`), and for the chain `conflict` 2 to 10 of 40,000. No teacher checks a
  chain here. The check of the whole is the runs on puzzles.
- **What each of the three arguments does alone.** No run of this experiment has two of
  the three, or one. The earlier experiments have each one alone, with other seeds.
- **More than six seeds for a task and a size.** Each run is made once, and no run was
  left out.
- **A task with a rule of another kind.** The causes and the pairs are what a training
  reads from answers. `king` and `corners` have rules of these two kinds only.
- **A model that learns its search.** The guess, the taking back of a guess and the neurons
  that read a puzzle are hand-written weights in each model of these runs.

**What was read of the task `king` before its runs.** The author wrote the task, counted
its pairs, saw that it has no answer at 4 by 4 cells, and timed a draw of its puzzles with
three other seeds. Then three counts read answers of the seeds of the runs, before the
first run of the task: the count of the overlap (`overlap_king_*`), `removal_count.py` for
the seed 200, and `stop_count.py` (`stop_king_*`). No training and no model ran on the
task before the six runs. The commands of the six runs were fixed before these counts:
they ran from a copy of the code that was made before the first run of the experiment.

## 5. The sentence that is left, and what a count gives in its place

**What is left.** With the three arguments, two of the three chains have no target from a
sentence that a person wrote. The third one has:

- `naked`: a count of the answers, in the states of one cell.
- `conflict`: a mark of how a state was made, and a count of the answers inside, in the
  states of one cause.
- `writes`: a number for each candidate, which says how many times the candidates that are
  never together with it are written. The table "never together" is a count. "Written" is
  not: a candidate is written if it is a clue, if it is the guess, or if it is the one
  candidate left of a cause. The last part is a sentence that a person wrote
  (`sentences.single`), and it reads the causes. The same sentence gives the input `naked`
  of the lesson of this chain. In the model, the learned neurons `naked` give that input.

**A count for it.** What the removal is for can be said with no cause and no written
candidate: a candidate is **ruled out** in a state if it is alive, an answer is inside the
state, and no answer inside has the candidate. `removal_count.py` counts this over the
answers of a lesson, and compares it with the sentence. The states are those of the lesson
of `forced`, for each cause and not only for the cells: each part of the candidates of one
cause, with each candidate of each other cause. No state has a clue or a guess. The seed is
200, and no training reads the script.

| Log | Task | Size | States | The same candidates | The count rules out more | Candidates more |
|---|---|---|---|---|---|---|
| `removal_small` | plain Sudoku | small | 1,024 | 896 | 128 | 256 |
| `removal_sudoku` | plain Sudoku | full | 165,888 | 162,000 | 3,888 | 23,328 |
| `removal_king` | `king` | full | 165,888 | 151,956 | 13,932 | 39,312 |

- **The sentence never removes a candidate that the count keeps**: 0 states of each log.
- **With no candidate, one candidate or each candidate of the cause left, the two are the
  same**, in each state of each log. One candidate left is the case of the sentence.
- **With 2 or 3 candidates left, the count rules out more in some states.** For the plain
  Sudoku these are the states in which the places that are left for a digit in a row or a
  column are in one box, or those left in a box are in one row or one column. No answer
  inside then has the digit in the other cells of that box, or of that line. The numbers of
  the log are the numbers of these states by the rules: 2,916 with 2 places and 972 with 3,
  each with 6 candidates more (`tests/test_targets_at_once_logs.py` has the sum). Players of
  Sudoku know this rule as "locked candidates". The hand-written model does not have it.
- **The pair rule of the task `king` adds such states**, also with 4 and 5 places left: a
  candidate can be never together with each place that is left because it touches each of
  them at a corner.
- **No state of a cell is among them** (`kinds.place` of a log is 0). For the cells, the
  count says what the sentence says: this is the lesson of `forced`.

**What follows for a lesson of `writes` from this count.** No training here tried one. The
count asks for a stronger rule than the sentence in 2.3% of these states of the plain Sudoku
of the full size (3,888 of 165,888). A training of this project ends with whole numbers that
give each target of its lesson (`exact`). So there are two ways, and each has a price:

1. A lesson with only the states in which the two agree. A person then chooses the states
   with knowledge of the rule that the neurons can hold. This is what the lessons of `forced`
   and of `marks` do: their states are made so that the count is the simple rule.
2. A lesson with each state, and neurons that can hold the stronger rule. The chain
   `writes` has inner neurons for "the one candidate left of a cause", as the hand-written
   model has. A training would have to find the neurons for the other rule, and the model
   would then remove more than the hand-written one. For the plain Sudoku of the full size,
   972 neurons more can hold it: one for each state with 3 places left of the table. Such
   a neuron is on if no place of its cause is left outside one box, or outside one line.
   It reads the candidates of one cause, as an inner neuron of the chain does now. Its
   state with 3 places and the 3 states with 2 of these places are the 3,888 states.

The same holds for the target `sound`. A state can have no answer inside while each cause
still has a candidate, and the chain `conflict` reads only if a cause is empty. This is why
a lesson with marks leaves a third of its random states with no mark (`answers.kinds`).

## 6. The number of answers of the count of the pairs

**The number that a person gave.** With `together`, a lesson counts the answers of its 2,000
puzzles and a number of answers more. A person gave that number: 2,000 at the small size,
6,000 for the plain Sudoku of the full size, and 16,000 for a task with a pair rule. The
last number was chosen for the task `knight` (`../never_both_learned`), and the runs of
`king` took it. With too few answers the table has a pair by chance: two candidates that
an answer can have both, and that no answer of the count has. The removal then rules out
a candidate that an answer needs.

**What `stop_count.py` counts.** It draws answers of the kind that a lesson gets for its
count, and it looks at the table after each 50 answers (10 at the small size). It says at
which number of answers the table changes last: from there on, the table is the table of
all the answers of the script. Then it tries a rule that reads only the answers: stop the
draw when the number of answers is `times` times the number at the last change. A stop is
wrong if the table at the stop has a pair that the table of all the answers does not
have. The script does this for the answers in the order of the draw, and for 100 random
orders of the same answers. A cell "0 of 89" says: 89 of the 100 orders stop before the
last answer of the script, and none of these stops is wrong.

| Log | Task | Answers of the script | Answers that a lesson counts | Last change of the table, order of the draw | Last change, 100 orders | Wrong stops with `times` 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `stop_corners` | `corners`, small size | 8,000 | 4,000 | 360 | 90 to 490 | 6 of 100 | 0 of 100 | 0 of 100 | 0 of 100 |
| `stop_sudoku` | plain Sudoku | 40,000 | 8,000 | 950 | 900 to 1,350 | 0 of 100 | 0 of 100 | 0 of 100 | 0 of 100 |
| `stop_knight` | `knight` | 20,000 | 18,000 | 2,450 | 1,750 to 7,050 | 8 of 100 | 1 of 99 | 0 of 89 | 0 of 17 |
| `stop_king_200` | `king` | 40,000 | 18,000 | 1,250 | 1,050 to 2,500 | 0 of 100 | 0 of 100 | 0 of 100 | 0 of 100 |
| `stop_king_201` | `king` | 40,000 | 18,000 | 1,950 | 1,150 to 3,150 | 2 of 100 | 0 of 100 | 0 of 100 | 0 of 100 |
| `stop_king_202` | `king` | 40,000 | 18,000 | 1,500 | 1,050 to 2,950 | 2 of 100 | 0 of 100 | 0 of 100 | 0 of 100 |
| `stop_king_203` | `king` | 40,000 | 18,000 | 1,350 | 1,050 to 3,050 | 0 of 100 | 0 of 100 | 0 of 100 | 0 of 100 |
| `stop_king_204` | `king` | 40,000 | 18,000 | 1,350 | 1,050 to 2,400 | 0 of 100 | 0 of 100 | 0 of 100 | 0 of 100 |
| `stop_king_205` | `king` | 40,000 | 18,000 | 1,500 | 1,100 to 2,800 | 1 of 100 | 0 of 100 | 0 of 100 | 0 of 100 |

- **The table of all the answers of a script is the table of the runs of its task.** It has
  as many pairs, and as many pairs in no cause, as `together` of the logs of the runs says.
  For the plain Sudoku, `knight` and `king`, the pairs in no cause are as many as the pairs
  of the rule of the task. So the table has the pairs of the rules and no pair by chance.
- **A table is complete far below the number of a person.** For the plain Sudoku the
  table changes last at 900 to 1,350 answers. The 2,000 answers of a lesson are enough, and
  a lesson counts 8,000. For `king` the table changes last at 1,050 to 3,150 answers, in
  the orders of six seeds, and a lesson counts 18,000. For `knight` it changes last at
  1,750 to 7,050 answers, in the orders of one seed, and its lesson counts 18,000
  (`../never_both_learned`). So the number that was chosen for `knight` is more than 5
  times what `king` needs in these orders. Nobody chose it for `king`: the count says this
  after the arguments of the runs were fixed.
- **The rule.** With `times` 2, 19 of the 900 random orders stop with a pair by chance.
  With 3, 1 of the 899 orders that stop does. With 4 and with 8, no order stops wrong: 889
  and 817 orders stop. A larger `times` costs answers. With 4, the stops of the plain
  Sudoku and of `king` are at 3,600 to 12,600 answers, fewer than their lessons count now.
  For `knight`, 11 of 100 orders do not stop within the 20,000 answers of the script with
  4, and 83 with 8.

**What this count is, and what it is not.**

- No training of this experiment uses the rule. A lesson reads its count through the table
  only (`inner.py`, the lesson of Sudoku). With the same table each target is the same, so
  a lesson that stops its draw at a complete table is the lesson of a run here.
- The rule has a number of a person too: `times`. It is one number for each task, where
  the runs have a number that was chosen for a task.
- The 100 orders of a log are orders of one set of answers, and not other draws. The task
  `knight` has one seed.
- The script reads no answer of a puzzle of a lesson. A lesson of the runs counts these
  2,000 answers first.

## 7. Against the two limits

The project has two limits on the way to a general training method. Limit 1: a teacher or a
person gives the targets. Limit 2: a person chooses the layout, which is the chains, what
they read, the examples and the settings.

**Limit 1: a teacher gives the targets.** The rule neurons of Sudoku, with the three
arguments:

| Item | What gives it in these runs |
|---|---|
| The teacher in a lesson | not used |
| A candidate is forced in its cell (`naked`) | a count of the answers (`forced`) |
| The state is dead (`sound`) | a mark of how the state was made, and a count (`marks`) |
| Which candidates a written candidate removes | a count of the answers (`together`) |
| Which candidates are written | a sentence of a person: a clue, the guess, and the one candidate left of a cause |
| The input `naked` of the lesson of the chain `writes` | the same sentence |
| The kinds of states that have a mark | a person chose them |
| The guess, the search and the neurons that read a puzzle | hand-written weights: no training of this experiment |

This experiment replaces no target. It shows that the three replacements of the earlier
experiments hold together: the three chains learn from them in one run, and the model with
the learned weights of the three gives the answers. One sentence is left in the targets of
the rule chains. Section 5 has what a count gives in its place, and why no training here
tried it. The last row is the larger part of what is left: no step of this project learns the
search itself from puzzles and answers.

**Limit 2: people choose the layout.**

| Item | In these runs |
|---|---|
| Which neurons learn together, and what they read | chosen by a person, as before: three chains, their blocks and their inputs |
| The sites of a chain | found in the answers (the causes), but a person chose which chain has which sites: the digits, the causes, and with `forced` the cells |
| The states of a lesson | three recipes of a person: random states and states with few candidates, the states of one cause alone (`marks`), each part of one cell (`forced`) |
| The settings | no new number for the plain Sudoku and for `corners`. For `king`: the 16,000 answers more of the count, taken from the task `knight`. Section 6 has what a rule gives in the place of this number |
| The 380,000 states that one chain asks the teacher | not asked: a lesson from answers asks the teacher nothing |

The runs of the task `king` measure this limit and do not move it. A person gave this task
three things: the program that makes its puzzles (`tasks.king`, 12 lines), the number of
answers of the count, and the choice of puzzles with as few clues as a search finds. The
code of the trainings got nothing: no line of `src/` and no line of the training names the
task. Each choice of the layout was made with the plain Sudoku and with the tasks `knight`,
`consecutive` and `corners`, before the task `king` was written.

## 8. The files

- `../never_both/learn.py`: the training script, with the arguments `marks` and `forced` of
  this experiment. `../never_both/tasks.py` has the task `king`.
- `removal_count.py`: the count of section 5. `stop_count.py`: the count of section 6.
- `runs.sh`: the commands that make the logs again. Their order is not the order in which
  they ran. `run.sh` writes a log with its command.
- `logs/`: the 48 logs. 24 are runs, 12 are counts of the overlap, 3 are counts of the
  removal, and 9 are counts of the rule that stops a draw. `notes/` has the notes of the
  24 runs.
- `tests/test_targets_at_once.py`: the tests of the code. `tests/test_targets_at_once_logs.py`:
  the tests that read the logs and this text.
