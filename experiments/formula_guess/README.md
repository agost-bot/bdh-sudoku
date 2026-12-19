# A guess for formulas, learned from the cost of a first guess

**Short result.** The model for formulas (SAT) guesses a value when no clause forces one. Its guess
is fixed: the first variable with no value is true. Here a small net learns a better guess from
searches alone, with no teacher and with no answer of a formula. In plain searches of 2,000 formulas
with 50 variables that no training read, the six learned scores make 22.55 to 24.91 guesses for a
formula. The present rule makes 240.20, which is 9.6 to 10.7 times as many, and a rule that a person
wrote makes 36.58. A lesson has formulas with 20 and with 12 variables only.

**What this is not.** No model has the learned guess. Each search of this folder is a plain program:
the search program of the model with another rule for its guess. The model has no neurons for the
numbers that the score reads. So this is a count in plain searches, which comes before a change of
the model. A later part says what the model would need.

## The terms

- A **formula** is a list of clauses. A **clause** is a list of literals, and a **literal** is a
  variable or its opposite. An **answer** gives each variable a value so that each clause has a true
  literal.
- The **search** of the model: a literal is **alive** if the search has not made it false. A clause
  with one alive literal makes this literal true. A clause with none is a **conflict**. When nothing
  more follows, the search makes a **guess**: it makes a literal of a variable with no value true.
  After a conflict it takes its last guess back, and the literal of the guess is false from then on.
  A formula has no answer if a conflict comes with no guess left to take back.
- A **state** is what the search knows when it must guess: which literals are false.
- The **cost** of a first guess in a state is the number of the guesses of a search that starts at
  the state with this guess, until it has an answer or no guess left to take back. A guess that is
  taken back is counted among the guesses too.
- What a literal **reads**: six counts. How many clauses with exactly 2 alive literals have it, how
  many with exactly 3, how many with 4 or more, and the same three counts of its opposite.
- A **score** is a small net that gives a literal a number from what it reads: an estimate of the
  logarithm of the cost. The search with a score guesses the literal with the lowest number.
- A **turn** is one round of the method: searches, a count of costs, and a fit of a new net.

## The method

The method is that of the learned guess of Sudoku (`costed.py`), with a new net. The code is
`src/bdh_sudoku/backtracking/sat_costed.py`.

1. **Searches.** The search of each of 2,000 formulas of the lesson runs. In the first turn
   its guesses are random. Each state in which it must guess is kept.
2. **Costs.** For 4,000 kept states, chosen at random, up to 8 literals of variables with no
   value are the first guess of a search, chosen at random. The number of its guesses is
   the cost of this first guess.
3. **Fit.** A net with two layers of 16 hidden neurons learns the logarithm of the cost
   from what the literal reads, with gradient descent (backpropagation, the rule of Adam).
   The loss compares the literals of one state with each other only: the search needs to
   know which literal of a state is cheaper, and not what a state costs.
4. **The next turn** does the same with the guesses of the new score in the place of the
   random guesses.

A training reads formulas only. It reads no answer of a formula, no teacher (the rule function of a
normal search program), and no model. The rule of its searches is the rule of the task itself, which
the formula gives: the clause with one alive literal, and the conflict. A training takes 9 to 11
seconds with 20 processes, and no graphics card.

## The runs

`train.py` trains scores for the seeds 0 to 5, each with three kinds of what the net reads: both
halves of the six counts, the three counts of the literal only, and the three of its opposite only.
That is 18 trainings of 2 turns. The lesson of a seed has 3,000 random formulas with 3 literals in a
clause, 20 variables and 60 to 110 clauses, and 1,000 mixed formulas with 12 variables and up to 40
clauses of 0 to 4 literals. `searches.py` then searches 2,000 other formulas of each of five sets
with each score: formulas with 3 literals and 10, 20, 30 and 50 variables, with about 3 to 5.5
clauses for each variable, and mixed formulas with 12 variables. These are the sets of the script of
`sat.py`: with about 4.3 clauses for a variable, about half of the formulas with 3 literals have an
answer.

The formulas of `searches.py` are a draw that no training and no check read. The form of the net and
the numbers of a training were chosen with other formulas, in trials that are not in this folder.
Two trials of the script, with scores of tiny trainings, then read the first 60 formulas of each set
to find a mistake of the script. Nothing of a training changed after them, and the run of the log is
the only run with the scores of the log. Of its 2,000 formulas of a set, 2,000, 2,000, 2,000, 2,000
and 1,938 are in no lesson and in no check of the six seeds: a short mixed formula can come twice,
and 62 of them do.

**Guesses for a formula** (the mean of 2,000 formulas; for a learned score, the lowest and the
highest of 6 trainings):

| Rule of the guess | 3 literals, 10 variables | 3 literals, 20 variables | 3 literals, 30 variables | 3 literals, 50 variables | mixed, 12 variables |
|---|---|---|---|---|---|
| the present model: the first variable is true | 5.90 | 15.11 | 37.92 | 240.20 | 5.39 |
| random | 5.82 | 15.22 | 37.54 | 244.67 | 5.42 |
| written by a person | 5.08 | 9.47 | 15.42 | 36.58 | 5.98 |
| **learned, reads both: first turn** | 3.83 to 3.92 | 6.66 to 6.78 | 10.60 to 10.97 | 22.55 to 24.91 | 4.56 to 4.79 |
| learned, reads both: second turn | 3.84 to 3.92 | 6.68 to 6.85 | 10.67 to 11.12 | 23.95 to 25.82 | 4.49 to 4.62 |
| learned, reads the literal only: first turn | 5.02 to 5.11 | 9.22 to 9.67 | 15.03 to 16.73 | 36.27 to 44.69 | 5.47 to 5.94 |
| learned, reads the literal only: second turn | 5.05 to 5.21 | 9.44 to 9.83 | 16.01 to 17.28 | 39.29 to 47.79 | 5.08 to 5.72 |
| learned, reads the opposite only: first turn | 4.68 to 4.71 | 8.40 to 8.50 | 14.52 to 15.17 | 38.51 to 42.14 | 4.56 to 4.62 |
| learned, reads the opposite only: second turn | 4.68 to 4.74 | 8.35 to 8.49 | 14.34 to 14.80 | 37.21 to 39.57 | 4.49 to 4.61 |

**Guesses that the search takes back, for a formula:**

| Rule of the guess | 3 literals, 10 variables | 3 literals, 20 variables | 3 literals, 30 variables | 3 literals, 50 variables | mixed, 12 variables |
|---|---|---|---|---|---|
| the present model: the first variable is true | 3.59 | 11.49 | 32.55 | 232.22 | 0.38 |
| random | 3.48 | 11.63 | 32.20 | 236.64 | 0.37 |
| written by a person | 1.69 | 4.09 | 7.62 | 24.82 | 0.06 |
| **learned, reads both: first turn** | 1.74 to 2.00 | 3.54 to 3.85 | 6.07 to 6.49 | 15.94 to 18.29 | 0.29 to 0.36 |
| learned, reads both: second turn | 1.87 to 2.00 | 3.74 to 3.99 | 6.36 to 7.07 | 17.56 to 19.72 | 0.36 to 0.41 |
| learned, reads the literal only: first turn | 1.85 to 2.03 | 4.25 to 4.93 | 7.79 to 9.96 | 25.25 to 34.39 | 0.09 to 0.13 |
| learned, reads the literal only: second turn | 2.05 to 2.35 | 4.71 to 5.28 | 9.14 to 10.75 | 28.63 to 37.74 | 0.11 to 0.48 |
| learned, reads the opposite only: first turn | 3.13 to 3.20 | 5.93 to 6.06 | 11.16 to 11.69 | 33.33 to 36.94 | 0.34 to 0.35 |
| learned, reads the opposite only: second turn | 3.15 to 3.24 | 5.90 to 6.09 | 10.92 to 11.26 | 31.90 to 34.13 | 0.34 to 0.37 |

## What the runs say

- **The learned score makes far fewer guesses than the present rule, and fewer than the rule of a
  person.** With 50 variables, the present rule makes 9.6 to 10.7 times as many guesses as a learned
  score, and takes back 12.7 to 14.6 times as many. Against the rule that a person wrote, a learned
  score makes 32% to 38% fewer guesses, and takes back 26% to 36% fewer. That rule is a form of the
  rule of Jeroslow and Wang, a known rule of hand-written solvers, with the three sizes of a clause
  that a literal reads here (`sat_costed.short_rule`).
- **It carries over to formulas with more variables.** A lesson has no formula with more than 20
  variables. The score reads counts of clauses, and not the place of a variable, so it is a score
  for a formula of any size. The gap to the present rule grows with the size: the present rule makes
  2.2 to 2.3 times as many guesses with 20 variables, 3.5 to 3.6 with 30, and 9.6 to 10.7 with 50.
- **The present rule is as good as a random guess.** 240.20 guesses against 244.67 with 50
  variables: the number of a variable says nothing about a random formula.
- **The score needs both halves of what it reads.** With the counts of the literal only, a score
  makes 36.27 to 44.69 guesses with 50 variables, and with those of the opposite only 38.51 to
  42.14. The rule of a person, which reads the counts of the literal only, makes 36.58. With both, a
  score makes 22.55 to 24.91. So a model with this guess needs the counts of the clauses of a
  literal and of its opposite.
- **The second turn does not help.** With 50 variables, the score of the first turn makes fewer
  guesses than that of the second turn in 6 of 6 trainings, and in the checks of the trainings
  (formulas with 30 variables) in 6 of 6. I did not look for the reason.
- **Mixed formulas: fewer guesses, and about as many taken back.** These formulas are small and most
  need few guesses. The learned score makes 4.56 to 4.79 guesses against 5.39, and takes back 0.29
  to 0.36 against 0.38. The rule of a person takes back 0.06, far fewer, and makes more guesses
  (5.98). The cost that the score learns is the number of the guesses, and that is what it makes
  fewer.
- **Each search is right.** For each of the 10,000 formulas, the search with each rule says the same
  as the search with the present rule: an answer, or none. Each answer satisfies its formula, and no
  search ended at its limit of 20,000 guesses. A test compares the search with the present rule with
  the search program of the model (`sat.dpll`), guess by guess.

## Against the two limits of a general training

- **A teacher gives the targets.** Not here: the target of the fit is a cost that searches measure.
  No function says what a neuron must give, and no answer of a formula is read. This was so for the
  learned guess of Sudoku too.
- **People choose the layout.** Not better here. A person chose what a literal reads (the three
  sizes of a clause, for the literal and its opposite), the form of the net, the cost (the number of
  the guesses), the formulas of a lesson and the numbers of a training. The runs remove no step that
  a person designs. They show that the method of the guess of Sudoku gives a much better guess for a
  second task, with a net that was written for this task.

## What a model with this guess would need

This is not built. The model has the formula in its synapses, and its attention gives each clause
the number of its alive literals (`sat.rules`: `tight` is 1 for a clause with one alive literal and
2 for a clause with none). A model with the learned guess would need:

- neurons that say that a clause has exactly 2, exactly 3, or 4 or more alive literals, from the
  same count of the attention;
- a second read of the synapses of the formula, which gives each literal the number of such clauses
  that have it: today the only read of this kind is that of the clauses with one alive literal
  (`force`);
- the net as neurons with whole numbers as weights (the net here reads logarithms and has weights
  with fractions), and neurons that find the literal with the lowest number, as `relayed.py` has
  them for Sudoku;
- a guess of a literal in the place of a guess of a variable: today a guess makes its variable true,
  and the memory of a guess is the variable;
- more rounds between a write and the next guess, since the score needs more steps than `pick` does
  today.

## Not verified

- Formulas with more than 50 variables, and formulas that are not random: none was searched.
- The number of the rounds of a model with this guess. A guess of the model costs rounds, and the
  neurons of a score would add rounds to each guess: fewer guesses are not as many fewer rounds.
- Other forms of the net and other costs (the guesses that are taken back, in the place of the
  guesses): the trials before the runs were few.

## The files

- `train.py`: the trainings and their checks. `logs/train.log` has the scores themselves.
- `searches.py`: the searches of formulas that no training read. `logs/fresh.log`.
- `runs.sh`: the two runs of the logs, in their order: about 4 minutes and about 2.5 minutes with 20
  processes.
- `tests/test_sat_costed.py` and `tests/test_formula_guess.py`: the tests. One of them reads the
  logs and the numbers of this text.
