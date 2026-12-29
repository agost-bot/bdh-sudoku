# The count of the removal for the formulas

The lessons of Sudoku have a count of the answers in the place of the two hand-written
sentences of the removal of candidates (`../removal_from_count`, `../removal_at_81`). The
count removes more there than the sentences. This experiment gives the lessons of the
formulas (SAT) the same count, for the removal of a literal. The questions: is the count
another target than the hand-written one, and does the model learn another rule from it?
Section 1 has the words of this text.

**Short result**

- **The count changes no target of a lesson of the formulas.** A lesson has 2,000 made-up
  formulas with an answer each, and 900,000 states. In each of 24 lessons, 12 seeds at each
  of two sizes, the count over the answers of the lesson gives the number of the
  hand-written sum for each literal of each state: 0 of 1,188,000,000 targets differ
  (section 3).
- **The reason is in the answers.** The count reads what the answers of all formulas of a
  lesson have in common. That is one rule only: a variable is true or false. The rules
  that tie the variables of one formula together are its clauses. Each formula has its
  own clauses, so the answers of the other formulas do not have them. The model reads the
  clauses with a hand-written part, the attention, and no training changes it
  (section 4).
- **The trainings are those of before.** With the count, each of the 62 lines of the two
  logs of the trainings is the line of the earlier log but for its seconds and for the
  two facts of the count. So the 12 runs are no new evidence that the chains learn
  (section 5).
- **The count needs 40 answers here.** With the first 40 or the first 80 answers of a
  lesson, the count gives the sum in 24 of 24 lessons. With 20 answers it does in 11 of 12
  lessons at 5 variables and in 0 of 12 at 50 variables. With 10 answers it does in 2 of
  12 and in 0 of 12. A count with too few answers has rules that are no rules of the
  formulas (section 3).
- **The limits.** Limit 1, the targets: with the option, the target of the removal of a
  literal reads no hand-written sum, no sentence and no table of pairs. Each number of
  the target is the number of before, so the step takes no knowledge out of a training.
  Limit 2, the layout: nothing is added (section 6).

## 1. The words

- A **formula** is a list of clauses. A **clause** is a list of literals, and a
  **literal** is a variable or its opposite. An **answer** gives each variable a value,
  so that each clause has a true literal. The small size has 5 variables and 10 literals,
  and the full size has 50 variables and 100 literals.
- The **model** is one net of neurons of the BDH family that solves a formula by a search
  inside the model. A **block** is a group of neurons with one table of weights, and a
  **chain** is a set of blocks that one training solves together. The chain `writes`
  removes literals.
- A **state** says which literals are alive: a literal that is not alive is false. A
  literal is **written** if the search takes it as true: a clause forces it, or it is a
  guess. A clause forces a literal if it is the one literal of the clause that is alive.
  The hand-written attention of the model counts this for each literal (`force`).
- A **cause** is a set of literals of which each answer has exactly one. A search finds
  the causes in the answers of a lesson, with no knowledge of the rules
  (`sat_answers.causes`). For the formulas they are the two literals of each variable.
- A **target** is the value that a training asks of a neuron in a state. A **lesson** is
  the states of a training with their targets. The target of the removal is a number for
  each literal of each state: how many times the literal is removed.
- A chain is **solved** if its weights are whole numbers that give each target of its
  lesson (`exact` in a log).

The removal of a literal has three forms in this text. What writes a literal is the same
in the three, and by hand.

- **The sum.** The hand-written sum of the lessons of `../formula_answers`: a written
  literal removes the other literal of its cause.
- **The sentence.** The form of `../search_sentences`: a written literal removes each
  literal that is never together with it in an answer. A count of the answers fills the
  table of these pairs (`together` of the script).
- **The count.** The form of the lessons of Sudoku (`sentences.ruled_times`, `ruled=1` of
  the script). Take one cause and one state. Some literals of the cause are alive. Take
  the answers that have one of these literals. A literal that none of these answers has
  is ruled out by the cause alone. In the same way, a written literal rules out each
  literal that no answer with it has. The target of a literal is the number of the causes
  that rule it out alone, each times the number of its literals that are alive, and the
  number of times that a literal which rules it out is written. No sentence and no table
  of pairs goes into it.

## 2. The runs

`runs.sh` has the four runs, and `logs/` their logs.

| Log | Script | What runs |
|---|---|---|
| `same_small`, `same_full` | `same.py` | The three forms of the removal in the states of 12 lessons, with no training |
| `ruled_small`, `ruled_full` | `../formula_answers/train.py` with `ruled=1` | The four chains of the formulas for the seeds 0 to 5, and the learned models |

The counts have the seeds 0 to 11. A seed of a count has the lesson that a training has
with this seed, and the seeds 0 to 5 are those of the trainings of `../formula_answers`
and of `../search_sentences`. No run chose a setting: the experiment has no setting of its
own, and each run of its final scripts is in a log.

## 3. The count and the sum, target for target

`same.py` makes the lesson of a seed as the training script does. It then counts the
targets of the removal in which two forms differ. A count with fewer answers reads the
first answers of the lesson. The states and the causes stay those of the whole lesson.

| Size | Answers of the count | Lessons in which the count is the sum | Targets of the count that differ | Pairs outside the causes | Targets of the sentence that differ |
|---|---|---|---|---|---|
| 5 variables | 2,000 | 12 of 12 | 0 | 0 | 0 |
| 5 variables | 10 | 2 of 12 | 0 to 3,021,281 | 0 to 5 | 0 to 1,731,470 |
| 5 variables | 20 | 11 of 12 | 0 to 806,990 | 0 to 1 | 0 to 450,347 |
| 5 variables | 40 | 12 of 12 | 0 | 0 | 0 |
| 5 variables | 80 | 12 of 12 | 0 | 0 | 0 |
| 50 variables | 2,000 | 12 of 12 | 0 | 0 | 0 |
| 50 variables | 10 | 0 of 12 | 48,283,813 to 62,775,012 | 200 to 522 | 20,476,418 to 33,482,273 |
| 50 variables | 20 | 0 of 12 | 3,540,424 to 21,689,253 | 5 to 49 | 1,524,229 to 9,029,819 |
| 50 variables | 40 | 12 of 12 | 0 | 0 | 0 |
| 50 variables | 80 | 12 of 12 | 0 | 0 | 0 |

A lesson has 9,000,000 targets at 5 variables and 90,000,000 at 50 variables. A pair
outside the causes is two literals of two variables of which one, when it is written,
rules the other one out: a rule that the answers of the count have by chance.

- **With the answers of the lesson.** The count has the two literals of each variable as
  its pairs, and no other pair. No cause rules a literal out alone in a state. So each
  target is that of the sum and that of the sentence. At 5 variables, the 2,000 answers of
  a lesson are the 32 different answers that 5 variables have.
- **With 10 or 20 answers.** In 35 of these 48 counts, the answers have pairs outside the
  causes. The count then removes more than the sum, and more than the sentence with the
  table of the same answers: a cause also rules a literal out alone, in 446,970 to
  54,890,045 targets of a lesson. The sentence needs a written literal for each removal.
- **Fewer than the sum.** In one of the 12 lessons at 50 variables, no answer of the first
  10 has two of the literals (`absent` of the logs). Such a literal rules nothing out when
  it is written: the count says nothing with no answer inside. The count is then below
  the sum in 317,708 targets of this lesson. In each other line of the two logs, no target
  of the count is below the sum.

A lesson with too few answers does not pass as a lesson with enough: the targets of its
test come from a count of the answers of the formulas of the test, and the check with the
teacher reads the rule of the normal program (`inner._formula_lesson`,
`tests/test_formula_count.py`).

## 4. Why the count adds nothing here

Take two variables, A and B, and their four answers. The literals are A, not A, B and
not B.

- **A cause alone.** The cause of A has the literals A and not A. With both alive, each
  of the four answers fits, and they have each literal. With A alone, the two answers with
  A fit. One has B and the other one has not B, so no literal of B is ruled out. The
  literal not A is not alive, so there is nothing to remove.
- **A written literal.** The two answers with A have B and not B. They do not have not A.
  So a written A rules out not A, and no other literal. This is the hand-written sum.

In Sudoku the same count finds more. Take a cell with one digit left. Each answer that
fits has this digit in the cell, and no such answer has the digit in another cell of the
row. So the cell alone rules out candidates of other causes. The rules of Sudoku tie the
causes together, and each puzzle has the same rules: the answers of many puzzles show
them.

The answers of the made-up formulas do not tie two variables together. The answer of a
formula is drawn first, with a random value for each variable, and the clauses are drawn
after it. What ties the variables of one formula together is its clauses, and the next
formula has other clauses. A test has the other case: with answers in which two
variables have the same value, a value of the first variable rules out a literal of the
second one, and no literal is written for it
(`test_the_count_removes_more_with_a_rule_between_two_variables`).

The rule of a clause is in the model: a clause with one literal that is alive forces this
literal. The hand-written attention reads the clauses of the formula and gives the count
`force` to the learned neurons. No learned neuron has this rule as its target, so no
count of the answers can stand in for it here.

## 5. The trainings

The two logs `ruled_small` and `ruled_full` have the runs of `../formula_answers/runs.sh`
again, with `ruled=1`: the four chains of the formulas for the seeds 0 to 5 at each size,
on the graphics card, and the model with the learned tables of each seed.

- **The same lines.** Each of the 62 lines of the two logs is the line of the earlier log
  `../formula_answers/logs/train_<size>.log` but for its seconds and for the two facts of
  the count (`ruled` and `check_ruled`), which the 48 lines of the chains have. The lesson
  has the same states and the same targets, and the device and the seeds are the same.
- **The facts of the count.** In each of the 48 lines, the count of the lesson has no
  target of a cause alone, the two literals of each variable as its pairs, and no target
  that is not that of the sum. The count of the test has the same. The test has the
  answers of 400 other formulas. The lesson of a training is the lesson of its seed in the
  logs of the counts: the two logs have the same number of targets above 0 for it.
- **What follows.** The 48 chains are solved as before, and the 12 learned models make
  the guesses of the normal program as before. This says that the option runs at both
  sizes. It does not say again that the chains learn: a run with the same examples, the
  same seeds and the same device is the same run.

## 6. The limits

The project measures a training method against two limits.

- **Limit 1: a teacher or a hand-written rule gives the targets.** With the option, the
  target of the removal of a literal comes from a count that reads the answers and the
  causes only. The hand-written sum and the sentence of the removal are not in it. But
  each number of the target is the number of before, so the training needs no knowledge
  less. Still by hand in this target: what writes a literal. That is a clause that forces
  it, a guess, and a guess that the search takes back. Still by hand in the other targets
  of the formulas: when a cause is open, which open cause the search takes first, and the
  check of an answer against its clauses.
- **Limit 2: the layout is chosen by hand.** The option adds no state, no neuron and no
  setting. A cause counts as in the lesson of Sudoku (`inner.RULED_EACH`), which changes
  no number here.

**What the runs do not show.**

- **The rule of a clause.** No run trains the part of the model that reads the clauses.
  A count for this rule needs the answers of one formula, and a lesson has one answer for
  each formula. No run has such a count.
- **Other formulas.** The answers are those of the made-up formulas of the lessons, with
  random values. Formulas of a set whose answers have a rule in common can give the count
  more to find: the tests have one made-up case, and no run has such a set.
- **A learned search.** The search of the model is hand-written, as before.

## 7. The files

- `same.py`: the count of the targets in which the three forms differ.
- `runs.sh`, `run.sh`: the runs of the logs. The count of the full size takes about 10
  minutes on one processor, and that of the small size about 1 minute. The two trainings
  take about 30 minutes together on a graphics card.
- `logs/`: the four logs. The first line of a log is its command.
- `tests/test_formula_count.py` and `tests/test_formula_count_logs.py`: the tests of the
  count, of the scripts, of the logs and of this text.
