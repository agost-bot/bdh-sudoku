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
