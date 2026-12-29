# The targets of the three rule chains of Sudoku from counts and marks, in one model

Three earlier experiments each replaced one hand-written target of Sudoku by a count
over answers or by a mark. One of them ran its new target in a whole model, with the two
other targets written by hand. The two others each trained one part of the model alone. This
experiment trains the three parts with the three new targets at once, puts them into one
model, and runs that model on puzzles. It then does the same for a task that is new in this
experiment. Section 1 has the words of this text.

**Short result**

- **What is new.** No target is new. One run of `../never_both/learn.py` trains the three
  rule chains of Sudoku with the three targets that earlier experiments made from the
  answers (`together`, `marks`, `forced`), puts the learned weights into one model, and runs
  that model on other puzzles. No lesson asks a teacher. Two bars were committed before the
  first note of a run: each chain is solved, and each learned model gives the answer of each
  puzzle. The first plan had the two groups of runs of the full size. The runs of the small
  size and two checks came into the plan later, with the same bars (section 2 has the
  times).
- **Plain Sudoku at 81 cells: 6 of 6 runs meet both bars.** 18 of 18 chains are solved, 17
  in the first training and one in its second. The 6 learned models give 3,000 of 3,000
  answers. No answer of a run is an answer of its lesson, of the test of its lesson or of
  its count.
- **The new task `king` at 81 cells: 6 of 6 runs meet both bars.** In this task, equal
  digits never touch at a corner. 18 of 18 chains are solved, 17 in the first training and
  one in its second. The 6 learned models give 3,000 of 3,000 answers, where the
  hand-written model of Sudoku gives none. The 6 trainings of `naked` are those of the plain
  Sudoku again. The one failed first training has the first weights and two thirds of the
  states of the failed one of the plain Sudoku: the two are not two failures apart, and no
  log says that they have one reason (section 4). A check with six seeds of its own came
  after a review: 6 of 6 runs meet both bars (section 3). Its trainings of `writes` and
  `conflict` share no first weights and no draw with another run. The lesson of `naked` is
  the same in each run of a size. The rule of the task was written by hand into the list of
  the tasks, which makes the puzzles, and the number of answers of the count was set by hand
  for the runs. No line of the code of the trainings names the task. The task has the form of
  the earlier task `knight`.
  The layout (which neurons learn together, what they read, the examples and the settings)
  was made with `knight` among other tasks.
- **16 cells: 12 of 12 runs meet both bars**, 6 for the plain Sudoku and 6 for the task
  `corners`: 24,000 of 24,000 answers. This size is a weak check, since a lesson has
  nearly each answer of its task.
- **What the runs on puzzles test** (section 4). In each run, the learned rules of two of
  the three chains are the rules of the hand-written model. So a learned model differs from
  the hand-written one by the chain `writes` only. No run has one or two of the three
  arguments, and an argument changes more than its target.
- **Two hand-written sentences are left** in the target of the chain `writes` (section 5). A
  count of the answers was compared with them in 165,888 states of the plain Sudoku at 81
  cells: each has a part of one cause, and no clue and no guess. A cause is a set of
  candidates of which each answer has exactly one, as the 9 digits of a cell. The count
  removes the same candidates in 162,000 of these states and more in the other 3,888: there
  it asks for a stronger rule than the sentences. For the task `king` the numbers are
  151,956 and 13,932. The comparison is of which candidates go, and not of the numbers that
  a training asks. No training tried a lesson from the count, and no run says if the neurons
  of the chain can hold the stronger rule. (This sentence is from before the experiment
  `../removal_from_count`, which tried it at 16 cells.)
- **The number of answers of a count** (section 6). The count of the pairs of `king` had 16,000
  answers more than the 2,000 of a lesson, a number set by hand. In each of the 30 runs, the 2,000
  answers of the lesson give the table alone: the answers more change no pair. In 600 random
  orders of answers of the task, its table is complete after 1,050 to 3,150. A rule that
  reads only the answers was tried with 900 orders: 100 random orders of each of nine sets
  of answers, of four tasks. The rule stops a draw when the answers are a number of times
  the answers at the last change of the table. With this number at 4, 889 of the 900 orders
  stop before the last answer of the script, each with the right table, and 11 orders of
  `knight` do not stop before the last answer. This number was chosen with these same
  orders. A check with 17 other sets of answers came after the choice: 1,695 of its 1,700
  orders stop, none with a wrong table, and 5 orders of `knight` do not stop before the last
  answer. No training used the rule.
- **Against the two limits** (section 7). Limit 1, the targets: nothing moves. The three
  earlier replacements hold together in one model, and two sentences and the hand-written
  search are left. Limit 2, the layout: nothing moves. The runs of `king` measure it: the
  layout holds for a second task of the form of `knight`, with no new choice but the number
  of answers of its count, which is the number of `knight`. The runs do not show this for a
  task of another form.

Section 2 has the plan and its bars. Its first part, the two groups of runs of the full size
and the two bars, was committed before the first note of a run. Each other part came later,
and section 2 says when. Sections 3 to 7 have the results.

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas by a search inside the model. A **block** is a group of neurons with one table
  of weights, and a **chain** is a set of blocks that one training solves together. The
  model has three rule chains for Sudoku: `writes`, `conflict` and `naked`.
- The **hand-written model** has the weights written by hand for the rules of Sudoku.
  A **learned model** has the weights of the three chains from a training in their place.
  Each other weight of a learned model is hand-written: the guess, the taking back of a
  guess, and the neurons that read a puzzle. A **round** is one step of a model.
- A **candidate** is one digit in one cell that the search has not ruled out. At 9 by 9 cells
  there are 729. A **state** says which candidates are left. A candidate is **written** if
  the search takes it as a part of the answer.
- A **cause** is a set of candidates of which each answer has exactly one: the 9 digits of a
  cell, or the 9 places of a digit in a row, a column or a box. A search finds the causes in
  answers, with no knowledge of the rules (`answers.causes`).
- A **pair** is two candidates that no answer has both. Two candidates of one cause are a
  pair. A **task with a pair rule** is Sudoku with one rule more, which gives pairs in no
  cause: `knight` (one digit never in two cells a knight's move apart), `consecutive`,
  `corners` and `king`, which section 2 has.
- A run of a model on a puzzle ends with a **grid**, or it does not stop within its limit
  of rounds. The grid is the **answer**, or it is a **wrong grid**: it fits the rules of
  Sudoku and the clues, and it has a pair of the rule of the task. The plain Sudoku has no
  wrong grid by this count.
- A **target** is the value that a training asks of a neuron in a state. A **lesson** is the
  states of a training with their targets.
- A chain has **inner neurons**, which read the state, and the neurons of its target, which
  read the inner ones. A chain has **sites**: a small set of neurons that comes many times
  in the chain, each time with the same weights. The chain `writes` has a site for each
  digit, and the chain `conflict` one for each cause.
- A chain is **solved** if its weights are whole numbers that give each target of its lesson
  (`exact` in a log) and each target of the test of its lesson (`test_wrong_examples` is 0).
  `exact` does not read the test, and the script puts a learned model together from `exact`
  alone. Each of the 90 chains of these runs has no wrong state in its test.
- The **teacher** is a normal search program that gives targets. No training of this
  experiment reads it.

The three new targets, each from an earlier experiment. An answer is **inside** a state if
each candidate of the answer is left in the state.

- **`together`, for the chain `writes`** (`../removal_rule`). Before, a hand-written
  sum of Sudoku said which candidates a written candidate removes. Now: a written
  candidate removes each candidate that is never together with it in an answer, and a count
  over answers fills the table "never together".
- **`marks`, for the chain `conflict`** (`../search_sentences`). The neuron `sound` of this
  chain says that a state has no conflict. Before: a state has a conflict if a cause has no
  candidate left. Now a state has a mark that says how it was made. A state with the mark 1
  is made from the answer of a puzzle, so the answer is inside. A state with the mark 0 is
  an end inside a puzzle that is not its answer: one or more cells with no clue have another
  digit or no candidate, and each other cell has the digit of the answer. A puzzle has one
  answer, so no answer is inside such an end. That a puzzle has one answer comes from the
  program that makes the puzzles, which was written by hand with the rule of the task. The lesson
  also has the states with one cause alone: for each cause, the state with no candidate of
  the cause and each other candidate, and that state with one candidate of the cause more.
  These get their target from a count of the answers inside.
- **`forced`, for the chain `naked`** (`../forced_count`). Before: a candidate is forced if
  it is the one candidate left of its cell. Now: a candidate is forced if an answer is
  inside the state and each answer inside has it. This is a count, in states that are made
  for one cell at a time. With this argument the chain `naked` has a site for each cell, so
  a neuron reads the candidates of its own cell only.

An argument changes more than its target. Section 4 has what else each one changes.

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
  (After the runs: this holds for the chains `writes` and `conflict`. The lesson of
  `naked` with `forced` is the same for each seed and each task. Section 4 has it.)
- **The task `king`**, the seeds 200 to 205: a Sudoku in which equal digits never touch at a
  corner (`../never_both/tasks.py`). The task is new in this experiment. The three targets
  were made with the plain Sudoku, and `together` also with the tasks `knight`, `consecutive`
  and `corners` of `../never_both_learned`. The count of `together` gets 16,000 answers more,
  as for the task `knight`: nobody looked at answers of `king` to choose this number. The
  task `consecutive` had 8,000 there. (This last sentence is from after the runs: the
  plan named only `knight`.)

- **Plain Sudoku at the small size** of 4 by 4 cells, the seeds 200 to 205, on the
  processor, with 2,000 other puzzles each. These six runs were added to the plan after the
  first run of the full size had started and before any run had a result. The small size
  is a weak check: it has 288 answers, and a lesson has nearly each of them (section 4; the
  plan said "each of them", which the runs corrected). The task `king` has no answer at this
  size.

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

The author expected that the task `king` meets the first bar, and was less sure of the
second one. In `../never_both_learned`, the learned model of the task `knight` solved 499 of
500 puzzles with many guesses: half of its runs had 281 or fewer. That experiment names two
possible reasons, few clues and no target that teaches a model to reason with a pair, and it
tests neither. Nothing in this experiment changes either.

**Each run is made once.** If a run stops for a reason of the script (an error of the code),
the script is repaired and the run is made again, and section 3 says so.

**Two counts with no bar.** Both scripts were written after this plan, and they train
nothing.

- `removal_count.py` counts what the answers give in the place of the sentences that are
  left in the targets of the three chains. Section 5 has it.
- `stop_count.py` counts where a rule that reads only the answers stops the draw of the
  answers of the count of `together`, in the place of the number that was set by hand for
  a task. Section 6 has it. The script was tried with answers of the plain Sudoku and of the
  tasks `corners` and `knight`, and it was committed before its six counts for the task
  `king`: the four values of `times` that it tries were fixed with no answer of `king`. The
  choice of 4 among the four came after these counts, and with them (section 6).

**A check of the rule with other seeds.** This part of the plan was added after the first
nine counts of `stop_count.py`, when a review of this text said that the value 4 of `times`
was chosen and tested with the same orders (section 6). Each of the 17 counts `stop_check_*`
has a task and a seed that no count of the script had together before: the seeds 201 to 205
for the plain Sudoku and for `corners`, 206 to 211 for `king`, and 1 for `knight`. The first
counts of `king` had the seeds 201 to 205 too. The answers of a count come from its task and
its seed, so these are other answers. The random orders come from the seed and the number of
answers alone: the five counts of the plain Sudoku of the check have the 100 orders of the
first counts of `king` with their seeds, for other answers. Each other argument is that of
the first count of its task. The value 4 is fixed before them. These counts have no bar. A
wrong stop with 4 in one of their 1,700 random orders speaks against the rule.

**A check of the task `king` with seeds of its own.** This part of the plan was added after
the 24 runs, when a review of this text said that two runs with one seed are not two
trainings apart (section 4). The six runs `king_300`, `king_310`, `king_320`, `king_330`,
`king_340` and `king_350` have seeds that no run of this project has. The seeds are 10
apart, so no test of one of them repeats a draw of the lesson of another, and the chains
`writes` and `conflict` do not start from the first weights of another run. Two draws can
still have a state in common: the states with few candidates are of a small set. Each other
argument is that of the runs `king_200` to `king_205`, and the code is the code of those
runs. The two bars are the same: each of the 18 chains is solved, and each of the 6 learned
models gives the answer of each of its 500 puzzles. The chain `naked` has the lesson and the
first weights, which are 0, of each other run of the full size again, with other draws of
its examples. The chain `conflict` has the 3,240 states of one cause alone of each other run
again. Six counts `overlap_king_*` say if the puzzles of these runs are new for their
trainings. Each run is made once.

**The order in time.** Six commits of this branch have the times of the plan: `b65c1c4`,
`e5d5337`, `f6cd3d3`, `e0fffba`, `1584fc9` and `dd55a5e`. A squash of the branch loses them.
The notes of a run have the time of day of each of their lines, by the clock of the
container of the runs. That clock is one hour behind the clock of the commits: no file says
so, the author does. The first note of a training comes at its step 250, and no file has the
time at which a run starts. One gap says how long a start can take: 59 seconds lie between
the last note of the first run of the full size and the first note of the second one, with
the 500 puzzles of the first run and the start of the second in between. By the clock of the
commits: the plan was committed at 19:29:16, and the first note of the first run of the full
size is from 19:30:23. The runs of the full size ran from a checkout of the commit of the
plan, which is again a statement of the author. The six small runs of the plain Sudoku came
into the plan at 19:32:09, 21 seconds after the first note of the first of them, and 26
minutes before the last note of the first run of the full size (19:58:21), which comes
before its result: these six runs started before their part of the plan was committed. The
six runs of `corners` came into the plan at 20:04:13, and their first note is from 20:24:52.
`stop_count.py` was committed at 22:03:18, and the check of its rule came into the plan at
00:05:30 of the next day. The logs of the counts have no time: that a count ran after its
commit is in no file. What the author read before a commit is in no file either. The check
of `king` with seeds of its own came into the plan at 03:01:11, and the first note of its
first run is from 03:04:00.

## 3. The results

`runs.sh` has the commands, and `logs/` has the output of each: one log for a run. `notes/`
has the lines that a training wrote while it ran. The hand-written model of Sudoku ran on
the same puzzles as the learned model of a run.

| Logs | Task | Size | Chains solved | Trainings of a chain | Puzzles | Answers of the learned models | Wrong grids | Runs that do not stop | Mean guesses of a learned model | Wrong grids of the hand-written model of Sudoku | Its mean guesses |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `sudoku_200` to `sudoku_205` | plain Sudoku | full | 18 of 18 | 1 to 2 | 3,000 | 3,000 | 0 | 0 | 1.34 to 1.89 | 0 | 1.34 to 1.89 |
| `king_200` to `king_205` | `king` | full | 18 of 18 | 1 to 2 | 3,000 | 3,000 | 0 | 0 | 38.28 to 52.07 | 3,000 | 15.42 to 18.87 |
| `small_sudoku_200` to `small_sudoku_205` | plain Sudoku | small | 18 of 18 | 1 | 12,000 | 12,000 | 0 | 0 | 0.00 | 0 | 0.00 |
| `small_corners_200` to `small_corners_205` | `corners` | small | 18 of 18 | 1 | 12,000 | 12,000 | 0 | 0 | 0.00 to 0.01 | 2,401 | 0.43 to 0.47 |
| `king_300` to `king_350` | `king`, the check | full | 18 of 18 | 1 | 3,000 | 3,000 | 0 | 0 | 39.16 to 45.28 | 3,000 | 15.36 to 15.67 |

- **The plain Sudoku of the full size meets both bars.** Each of the 18 chains is solved:
  17 in the first training, and the chain `writes` of the seed 204 in its second one. In
  its first training, too many states were wrong after the weights of the block `writes`
  became whole numbers. The code then stops a training and makes one more (`tried` of the
  log). Each of the 6 learned models gives the answer of each of its 500 puzzles. A puzzle
  has 24.4 clues as a mean. For each seed, the mean number of guesses of the learned model
  is that of the hand-written model on the same puzzles, with the two decimals of a log.
- **The task `king` meets both bars.** Each of the 18 chains is solved: 17 in the first
  training, and the chain `writes` of the seed 204 in its second one, as for the plain
  Sudoku with this seed (section 4 has why this is likely one event). In each run, the count
  has 10,710 pairs: the 10,206 pairs of the causes and the 504 pairs of the rule of the task
  that share no cause. The 6 learned models give 3,000 answers, no wrong grid, and no run
  that does not stop. A puzzle of the task has 19.3 clues as a mean. The hand-written model
  of Sudoku gives a wrong grid for each of the 3,000 puzzles: it does not have the rule of
  the task, and by the rules of Sudoku alone each of these puzzles has more than one answer.
  A learned model takes 38.28 to 52.07 guesses for a puzzle as a mean, against 15.42 to
  18.87. These two numbers do not compare two searches for one answer: the hand-written
  model stops at a grid that breaks the rule of the task. The mean of a learned model is far
  above its middle run: half of the 500 runs of a seed take 19 to 22 guesses or fewer, 9 of
  10 take 90 to 104 or fewer, and the longest run of the six seeds takes 2,621 guesses
  (`spread` of a log).
- **The check of `king` with seeds of its own meets both bars** (the runs `king_300` to
  `king_350`, section 2). Each of their 18 chains is solved in its first training. The 6
  learned models of the check give 3,000 of their 3,000 answers, with no wrong grid and no
  run that does not stop, and the hand-written model of Sudoku gives a wrong grid for each
  puzzle. A learned model of the check takes 39.16 to 45.28 guesses for a puzzle as a mean,
  against 15.36 to 15.67. None of the 500 answers of a run is an answer of the lesson of
  that run, of its test or of its count (the six logs `overlap_king_300` to
  `overlap_king_350`). No count compares the answers of a run with the lesson of another
  run. The chains of a run of the check take 29 to 30 minutes. The trainings of `writes` and
  `conflict` of the check do not start from the first weights of another run, and the
  progress lines of each training of the check are other lines than those of each other run
  of the full size. So for these two chains the result of the task `king` does not rest on
  the first weights and the draws that its first six runs share with the runs of the plain
  Sudoku. Three things are the same in each run of the full size, the check among them: the
  41,472 states of the lesson of `naked` with their targets, the first weights of this
  chain, which are 0, and the 3,240 states of one cause alone of the lesson of `conflict`.
- **The small size meets both bars**, for the plain Sudoku and for the task `corners`. 36 of
  36 chains are solved in the first training, and the 12 learned models give 24,000 of
  24,000 answers. 6 of the 12 trainings of `naked` are repeats of the other 6 (section 4).
  For the plain Sudoku of this size, the mean number of guesses of each model is 0.00, with
  the two decimals of a log. For the task `corners`, the hand-written model of Sudoku gives
  2,401 wrong grids for the 12,000 puzzles: it does not have the pair rule, and by the rules
  of Sudoku alone each of these 2,401 puzzles has more than one answer. The learned models
  give no wrong grid.
- **The learned rules.** In each of the 30 runs, the learned table of `naked` is the
  hand-written table (18 trainings, not 30: section 4), and the learned rule of `conflict`
  is that of the hand-written model, with its inner neurons in another order (`reference`
  and `reference_rule` of a log). With `forced`, a neuron `naked` reads its own cell only,
  as the hand-written table does, and a training has 81 weights at the full size. The
  learned rule of `writes` is another one. `../removal_rule` says of the rule of the count:
  a clue or a guess removes its digit from its row, its column and its box in one step,
  where the sum of the hand-written model takes two. This experiment did not measure the
  rounds of a model. A log counts the runs of the learned model that end as the run of the
  hand-written model on the same puzzle: 0 to 4 of the 500 runs of a seed of the plain
  Sudoku of the full size end with the same grid and the same numbers of guesses, of guesses
  taken back and of rounds (`same_run`). The log does not say which of these differ in the
  other runs.
- **The time.** The three chains of a run of the plain Sudoku of the full size take 28 to 29
  minutes on the graphics card (`seconds` of a log), and one training of the chain `writes`
  takes 27 of them. Those of the seed 204 take 56 minutes. The chains of a run of the small
  size take 46 to 53 minutes on 4 processors. Those of a run of the task `king` take 28 to
  29 minutes, and those of its seed 204 take 56.

## 4. What the runs show, and what they do not

**What they show.** The three replacements of the earlier experiments hold together. Before,
`together` ran in a model whose two other chains had hand-written targets, and
`marks` and `forced` each trained one chain that no model ran. Here one run trains the three
chains with the three new targets, and the model with the three learned parts solves
puzzles. At the full size, the lesson and the count of a run did not have the answers of the
puzzles of that run.

- **What the runs on puzzles test.** In each run, the learned rules of `conflict` and of
  `naked` are the rules of the hand-written model (section 3). So a learned model differs
  from the hand-written one by its chain `writes` only, and the second bar tests that chain
  with the two others in their place. For the plain Sudoku, `../removal_rule` had such runs
  with 2 seeds. New for the plain Sudoku is the first bar with the three arguments: from a
  mark and from counts, and with the puzzles of this script, the chains `conflict` and
  `naked` come to the hand-written rule in each run. For `naked` the new part is small: its
  lesson has the 41,472 states and the count of the lesson of `../forced_count`, which 12
  other seeds solved there at this size. A seed here gives it other draws of its examples
  only: its weights start at 0.

- **The answers of the puzzles of the full size are new for their run.** For each seed, none
  of the 500 answers of the runs is an answer of the lesson, of its test or of the count
  (`answers_seen` of the 18 logs `overlap_*` is 0, the six of the check among them). The
  count of the overlap makes the puzzles of a run again, and runs no model on them.
- **The answers of the small size are not new.** The size has 288 answers, and the task
  `corners` 216. A lesson has 284 to 288 of them for the plain Sudoku and 215 or 216 for
  `corners`. The clues of a puzzle can still be new for its lesson: no count of this folder
  says. The small runs show that the learned parts work together in the model. They do not
  show it for answers that are new.
- **The guard of the count of the pairs.** No answer of the 400 puzzles of the test of a
  lesson has two candidates that the table keeps apart (`check.together` is 0 in each run).
  At the full size none of these 400 answers is an answer of the lesson or of the count
  (`check_seen` of the logs `overlap_*` is 0): each of them is a new answer for the table.

**What they do not show.**

- **That a learned chain is right in each state.** A chain is solved if it is right in the
  states of its lesson and of its test. For the chain `naked`, the test has the states of
  the lesson, with a count over the answers of the 400 puzzles of the test. At the full
  size these are other answers. At the small size they are 165 to 215 different answers, and
  the lesson has nearly each answer of the task. For the chain `writes`, 9,972 to 10,157 of
  the 180,000 states of a test of the plain Sudoku of the full size are states of the
  lesson (`test_seen`), and for the chain `conflict` 2 to 10 of 40,000. No teacher checks a
  chain here. The check of the whole is the runs on puzzles.
- **What each of the three arguments does alone.** No run of this experiment has two of the
  three, or one. The earlier experiments have each one alone, with other seeds. Those of
  `marks` and `forced` also have other puzzles: at the full size the puzzles of
  `data/train.csv`, and at the small size puzzles of another maker (`answers.puzzles_of`),
  where the runs here make their puzzles with `tasks.puzzles`. And an argument changes more
  than its target. `marks=1` puts the random states of a lesson in another order before they
  get their clues and their guess, so the lesson of `writes` is another one than with
  `marks=0`. It also changes the lesson of the chain `conflict`: of the random states it has
  those with a mark only, it has no state with few candidates, and it has the 3,240 states
  of one cause alone (320 at the small size, `made` of a log), with a count of the answers
  inside as their target. `forced=1` gives the chain `naked` the cells as its sites. No run
  separates these changes from the targets.
- **Runs that share nothing.** Two runs with one seed are not two trainings apart, and each
  of the seeds 200 to 205 has a run of two tasks at a size.
  - The chain `naked` has one training for both tasks. Its states with `forced` read neither
    the seed nor the task, the count gives the same targets, its weights start at 0, and the
    seed gives the same draws of the examples of each step. The 68 progress lines of this
    chain in the notes (a step, a loss and a number of mistakes, with no time of day) are
    the same in the runs of the two tasks of a size with one seed. The last line of the
    notes of a chain, with its time, is not. So the 24 runs with the seeds 200 to 205 have
    12 trainings of `naked`, one for each seed and size, and the 30 runs have 18. The
    trainings of two seeds differ by the draws of the examples only. At the small size their
    progress lines differ in one line of 68 or in none: those of the seeds 201 and 202 are
    the same too, and those of 203 and 205. So the equal lines of two tasks are a weak sign
    there, and the claim rests on the code. At the full size the progress lines of two of
    the 12 seeds differ in 13 lines or more.
  - The chains `writes` and `conflict` have the same first weights in both tasks of a seed
    and a size: a training draws them from the seed before it reads an example. So the 12
    trainings of these two chains of a task with a pair rule, with the seeds 200 to 205, are
    trainings of their own, from the starts of the runs of the plain Sudoku. The two tasks
    of a seed also share what reads no puzzle. For `writes` these are the states with few
    candidates, 600,000 of the 900,000 states of a lesson of the full size and 120,000 of
    the 180,000 of its test, and the clues and the guess of each random state
    (`answers.marks`). For `conflict` these are the states of one cause alone, which are the
    same in each run of a size.
  - The first training of the chain `writes` fails for the seed 204 in both tasks, and at
    the same stage: after the weights of the block `writes` became whole numbers. The two
    have the same start and two thirds of the same states, so they are not two failures
    apart. They differ too: 535,511 states are wrong at that stage for the plain Sudoku and
    358,729 for `king`, and the two tables of the pairs are not the same. No log says that
    the two failures have one reason.
  - The seeds 200 to 205 are six numbers in a row, and the test of a seed draws its states
    with the seed 5 more. So the first 100,000 of the 120,000 states with few candidates of
    the test of the seed 200 are the first 100,000 of the lesson of the seed 205: one draw.
    The last 20,000 are another draw. A state of it can be a state of that lesson too, as a
    state of a test can be a state of its own lesson (`test_seen`, above). No run reads the
    lesson of another run, and no result of a run changes by this.
  - The check of section 3 has six runs of `king` that share no seed with another run. They
    share what is the same in each run of the full size: the lesson of `naked`, its first
    weights, and the states of one cause alone.
- **More than six seeds for a task and a size**, or 12 for `king` at the full size. Each run
  is made once, and no run was left out.
- **A task with a rule of another kind.** The causes and the pairs are what a training
  reads from answers. `king` and `corners` have rules of these two kinds only. And `king`
  has the form of `knight`: one digit in two cells a fixed step apart. Section 7 has what
  this means for the layout.
- **A model that learns its search.** The guess, the taking back of a guess and the neurons
  that read a puzzle are hand-written weights in each model of these runs. Another
  experiment of the project learned a score for the guess (`../guess_learned`). None of
  these runs uses it.

**What was read of the task `king` before its runs.** This part is the account of the
author. The logs of the three counts have no time, and their commit (23:28:13) is from after
the first note of the first run of the task (22:53:50). The author wrote the task, counted
its pairs, saw that it has no answer at 4 by 4 cells, and timed a draw of its puzzles with
three other seeds. Then three counts read answers of the seeds of the runs, before the first
run of the task: the count of the overlap (`overlap_king_*`), `removal_count.py` for the
seed 200, and `stop_count.py` (`stop_king_*`). No training and no model ran on the task
before the six runs. The commands of the six runs were fixed before these counts: they ran
from a copy of the code that was made before the first run of the experiment.

## 5. The sentences that are left, and what a count gives in their place

**What is left.** `sentences.py` has five hand-written sentences for the targets of
a lesson. With the three arguments, two of the three chains have no target from one of
them. The third one has two:

- `naked`: a count of the answers, in the states of one cell.
- `conflict`: a mark of how a state was made, and a count of the answers inside, in the
  states of one cause.
- `writes`: a number for each candidate, which says how many times the candidates that are
  never together with it are written. This form is sentence 3 of the module: a written
  candidate removes each candidate that is never together with it. Its table "never
  together" is a count. "Written" is not: a candidate is written if it is a clue, if it is
  the guess, or if it is the one candidate left of a cause. The last part is sentence 1
  (`sentences.single`), and it reads the causes. A candidate counts once for each cause of
  which it is the one left, once more as a clue and once more as the guess: this way
  to count is a choice by hand too. The same sentence gives the input `naked` of the lesson
  of this chain. In the model, the learned neurons `naked` give that input.

**A count for both.** What the removal is for can be said with no cause and no written
candidate: a candidate is **ruled out** in a state if it is left, an answer is inside the
state, and no answer inside has the candidate. `removal_count.py` counts this over the
answers of a lesson, and compares it with the sentences: the candidates that the count rules
out, against the candidates that the target of `writes` removes one time or more. It does
not compare the numbers of that target, which a training has to give. The states are made as
those of the lesson of `forced`, for each cause and not only for the cells: a state has a
part of the candidates of one cause, and each candidate that is not of that cause. An
example: the cause is the 9 places of the digit 5 in the first row, and the state has two of
these places and each candidate of the grid that is not one of the nine. No state has a clue
or a guess. The seed is 200, and no training reads the script.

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
  candidate outside the cause can be never together with each place that is left, with
  some by a cause that the two share, and with the others by a corner at which they touch.
- **No state of a cell is among them** (`kinds.place` of a log is 0). For the cells, the
  count says what the sentence says. These are the states of the lesson of `forced`, which
  counts the forced candidates of a cell with the answers of the puzzles of a lesson, and no
  removal.

**What follows for a lesson of `writes` from this count.** No training here tried one. The
count asks for a stronger rule than the sentences in 2.3% of these states of the plain Sudoku
of the full size (3,888 of 165,888). A training of this project ends with whole numbers that
give each target of its lesson (`exact`). So there are two ways, and each has a price:

1. A lesson with only the states in which the two agree. The states are then chosen by hand
with knowledge of the rule that the neurons can hold. This is what the lessons of `forced`
and of `marks` do: their states are chosen so that the count is the simple rule. For `marks`
and a task with a pair rule, the recipe does not make sure of this: an end can have one
digit in each cell, fit each cause, and break the pair rule only. No cause is empty then. In
each run, the learned rule of `conflict` is that of the hand-written model, and it is right
in each state of the lesson and of its test. So no lesson and no test of these runs had such
an end. 2. A lesson with each state, and neurons that can hold the stronger rule. The chain
`writes` has inner neurons for "the one candidate left of a cause", as the hand-written
model has. A training would have to find the neurons for the other rule, and the model would
then remove more than the hand-written one. For the plain Sudoku of the full size, the 3,888
states are 972 groups of 4: a state with 3 places left, and the 3 states with 2 of these
places. No run tried such a lesson, and this text does not say which neurons would hold the
rule.

The same holds for the target `sound`. A state can have no answer inside while each cause
still has a candidate, and the chain `conflict` reads only if a cause is empty. This is why
a lesson with marks leaves a third of its random states with no mark (`answers.kinds`).

## 6. The number of answers of the count of the pairs

**The number set by hand.** With `together`, a lesson counts the answers of its 2,000
puzzles and a number of answers more. That number was set by hand: 2,000 at the small size,
6,000 for the plain Sudoku of the full size, 16,000 for the task `knight` and 8,000 for the
task `consecutive` (`../never_both_learned`). The runs of `king` took the number of
`knight`. With too few answers the table has a pair by chance: two candidates that
an answer can have both, and that no answer of the count has. The removal then rules out
a candidate that an answer needs.

**What `stop_count.py` counts.** It draws answers of the kind that a lesson gets for its
count, and it looks at the table after each 50 answers (10 at the small size). It says at
which number of answers the table changes last: from there on, the table is the table of all
the answers of the script. Then it tries a rule that reads only the answers: stop the draw
when the number of answers is `times` times the number at the last change. A stop is wrong
if the table at the stop has a pair that the table of all the answers does not have. The
script does this for the answers in the order of the draw, and for 100 random orders of the
same answers. An entry "0 of 89" of the table says: 89 of the 100 orders stop before the
last answer of the script, and none of these stops is wrong. A stop at the last answer does
not count: the table there is the table of all the answers for sure. So an order that does
not stop is an order that does not stop before the last answer of the script.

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
- **For the plain Sudoku and `king`, a table is complete far below the number set
  by hand.** For the plain Sudoku the
  table changes last at 900 to 1,350 answers, and a lesson counts 8,000. For `king` the
  table changes last at 1,050 to 3,150 answers, in the orders of six seeds, and a lesson
  counts 18,000. For `knight` it changes last at 1,750 to 7,050 answers, in the orders of
  one seed, and its lesson counts 18,000 (`../never_both_learned`). So a lesson of `king`
  counts more than 5 times the answers that its table needs in these orders. The count
  says this after the arguments of the runs were fixed.
- **The rule.** With `times` 2, 19 of the 900 random orders stop with a pair by chance. With
  3, 1 of the 899 orders that stop does. With 4 and with 8, no order stops wrong: 889 and
  817 orders stop. So 4 is the smallest of the four values with no wrong stop here. The same
  orders gave this value and tested it. The check below has other draws. A larger `times`
  costs answers. With 4, the stops of the plain Sudoku and of `king` are at 3,600 to 12,600
  answers, fewer than their lessons count now. For `knight`, 11 of 100 orders do not stop
  before the last of the 20,000 answers of the script with 4, and 83 with 8.

### The check of the rule with other seeds

The 17 counts `stop_check_*` came into the plan with the value 4 fixed, after the nine
counts above (section 2 has the times of the commits). Each has 100 random orders of the
answers of one task and seed that no count of the script had together before (section 2). A
row of the table has the counts of one task.

| Logs | Task | Seeds | Random orders | Last change of the table, order of the draw | Last change, random orders | Wrong stops with `times` 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `stop_check_corners_*` | `corners`, small size | 201 to 205 | 500 | 130 to 270 | 110 to 640 | 25 of 500 | 0 of 500 | 0 of 500 | 0 of 500 |
| `stop_check_sudoku_*` | plain Sudoku | 201 to 205 | 500 | 950 to 1,100 | 900 to 1,650 | 0 of 500 | 0 of 500 | 0 of 500 | 0 of 500 |
| `stop_check_king_*` | `king` | 206 to 211 | 600 | 1,250 to 1,800 | 1,050 to 3,050 | 8 of 600 | 0 of 600 | 0 of 600 | 0 of 600 |
| `stop_check_knight_*` | `knight` | 1 | 100 | 5,150 | 1,800 to 9,650 | 4 of 100 | 0 of 98 | 0 of 95 | 0 of 24 |

- **No order of the check stops wrong with 4.** 1,695 of the 1,700 orders stop before the
  last answer, and each stop has the table of the task. The same holds with 3 (1,698 orders
  stop) and with 8 (1,624). With 2, 37 of 1,700 stops are wrong.
- **The table of each count is the table of its task.** The pairs, the pairs in no cause
  and the pairs of the rule are those of the first count of the task.
- **In some orders the last change comes later than in the first counts.** For `corners`
  at up to 640 answers (first counts: 490), for the plain Sudoku at up to 1,650 (1,350),
  and for `knight` at up to 9,650 (7,050). For `king` the largest number is 3,050 (3,150).
  A lesson of `knight` counts 18,000 answers, which is less than 2 times 9,650.
- **For `knight` the rule can cost more answers than the number set by hand.** With 4, 5 of the 100
  orders of `knight` do not stop before the last of the 20,000 answers of the script, and
  its order of the draw does not stop either: 4 times its last change is 20,600 answers.
- **What the check is.** The orders of a count are orders of one set of answers. The check
  has 17 sets: 5, 5, 6 and 1. The five sets of `corners` have the same 216 different
  answers each, in another order and with other repeats. The sets of the plain Sudoku and
  of `corners` have seeds of the runs: their first 6,000 and 2,000 answers are the answers
  that the lessons of these runs counted. No training and no count of this folder read the
  answers of the sets of `king` and of `knight` before.

### What these counts are, and what they are not

- No training of this experiment uses the rule. The targets of a lesson read the count
  through the table only (`inner.py`, the lesson of Sudoku): with the same table, each
  target of the same puzzles and states is the same. A lesson also checks its causes with
  the answers of the count, and it fails if one of them does not have one candidate of each
  cause. A lesson that stops its draw early has fewer answers for this check.
- The rule has numbers set by hand too: `times`, and `step`, the number of answers between
  two looks at the table (50, and 10 at the small size). A larger `step` moves the last
  change and each stop to a later look, so it changes where the rule stops. These are two
  numbers for all the tasks of a size, where the runs have a number for each task.
- The 100 orders of a log are orders of one set of answers, and not other draws. The task
  `knight` has one seed in the first counts and one in the check.
- The script draws the answers more of a count only, and not the answers of the 2,000
  puzzles of a lesson, which a lesson counts first. An answer of the script can still be an
  answer of a puzzle of a lesson: at the small size nearly each one is.
- In each of the 30 runs, the answers of the 2,000 puzzles give the table alone: these
  answers have as many pairs as the count with the answers more (`pairs_apart` and
  `together` of the notes). So no answer more changed a table of these runs.
- A review found two mistakes in the script after its counts. A stop counted a candidate
  that no answer had yet as a half pair with itself (`left` and `most_left` of a log), and
  the middle of an even number of stops lost its half. The script was corrected, and the 26
  counts ran again with it. The logs of this folder are those of the second counts. By a
  comparison of the author, each of their numbers but the times is the number of the first
  counts, which are in the history of the branch.

## 7. Against the two limits

The project has two limits on the way to a general training method. Limit 1: the targets come from
a teacher or are written by hand. Limit 2: the layout, which is the chains, what they read, the
examples and the settings, is chosen by hand.

**Limit 1: a teacher gives the targets.** The rule neurons of Sudoku, with the three
arguments:

| Item | What gives it in these runs |
|---|---|
| The teacher in a lesson | not used |
| A candidate is forced in its cell (`naked`) | a count of the answers (`forced`) |
| The state is dead (`sound`) | a mark of how the state was made, and a count (`marks`) |
| That a written candidate removes the candidates that are never together with it | a hand-written sentence (sentence 3 of `sentences.py`) |
| Which candidates are never together | a count of the answers (`together`) |
| Which candidates are written, and how many times | a clue, the guess, and by a hand-written sentence (sentence 1) the one candidate left of a cause. That a candidate counts once for each of these was chosen by hand |
| The input `naked` of the lesson of the chain `writes` | the same sentence 1 |
| The kinds of states that have a mark | chosen by hand |
| That a puzzle has one answer, which the mark 0 of an end needs | the program that makes the puzzles, which was written by hand with the rule of the task (`tasks.py`) |
| The guess, the search and the neurons that read a puzzle | hand-written weights: no training of this experiment |

This experiment replaces no target. It shows that the three replacements of the earlier
experiments hold together: the three chains learn from them in one run, and the model with
the learned weights of the three gives the answers. Two sentences are left in the target of
the chain `writes`. Section 5 has what a count gives in their place, and why no training
here tried it. The last row is the larger part of what is left: the search of these models
is hand-written. Another experiment learned a score for the guess from puzzles
(`../guess_learned`), and none of these runs uses it.

**Limit 2: the layout is chosen by hand.**

| Item | In these runs |
|---|---|
| Which neurons learn together, and what they read | chosen by hand, as before: three chains, their blocks and their inputs |
| The sites of a chain | `conflict`: the causes, which a search finds in the answers. `writes`: the digits, which the order of the neurons of the model gives. `naked` with `forced`: the cells, which are the causes that are a place of an answer (next row). Which chain has which sites was chosen by hand |
| Which candidates are one cell | the number of a candidate, which was written by hand. The states of `forced` and the sites of `naked` read it |
| The tie of the weights of the chain `writes` | chosen by hand, as before: a learned removal is the same for each two digits with one difference (`../never_both_learned`, section 5). It decides which pair rules the model can hold |
| The states of a lesson | three hand-written recipes: random states and states with few candidates, the states of one cause alone (`marks`), each part of one cell (`forced`) |
| The settings | no new number for the plain Sudoku and for `corners`. For `king`: the 16,000 answers more of the count, the larger of the two numbers of `../never_both_learned`. Section 6 has what a rule gives in the place of this number, with two numbers of its own |
| The states that a chain asks the teacher first, in a training with a teacher (about 380,000 for one chain: the main text of the project has it) | not asked: a lesson from answers asks the teacher nothing |

The runs of the task `king` measure this limit and do not move it. Five things of this task were
added by hand: the function that says its pairs (`tasks.king`), its number in the list of the
tasks (`tasks.NUMBERS`), which goes into the random numbers of each of its puzzles, the
number of answers of the count, the choice of puzzles with as few clues as a search finds,
and the argument `spread=1`, which adds numbers to a log and changes no run. The code of the
trainings got nothing: no line of `src/` and no line of the training script names the task.
Each choice of the layout was made with the plain Sudoku and with the tasks `knight`,
`consecutive` and `corners`, before the task `king` was written.

**The task `king` is new, and its form is not.** It has the form of `knight`: one digit in
two cells a fixed step apart. The weights of the chain `writes` are tied by the difference
of two digits: a learned removal says that a digit in one cell removes the digit that is so
much higher in another cell, for each digit alike. `knight`, `corners` and `king` have the
difference 0, and `consecutive` has 1. A rule for one pair of digits fits only if no other
two digits have its difference, and `../never_both_learned` says that no task was tried that
does not fit this tie. So these runs show that the layout holds for a second task of a form
that it was made with. They do not show it for a task of another form.

## 8. The files

- `../never_both/learn.py`: the training script, with the arguments `marks` and `forced` of
  this experiment. `../never_both/tasks.py` has the task `king`.
- `removal_count.py`: the count of section 5. `stop_count.py`: the count of section 6.
- `runs.sh`: the commands that make the logs again. Their order is not the order in which
  they ran. `run.sh` writes a log with its command.
- `logs/`: the 77 logs. 30 are runs, 18 are counts of the overlap, 3 are counts of the
  removal, and 26 are counts of the rule that stops a draw: the 9 first ones and the 17 of
  the check. `notes/` has the notes of the 30 runs.
- `tests/test_targets_at_once.py`: the tests of the code. `tests/test_targets_at_once_logs.py`:
  the tests that read the logs and this text.
