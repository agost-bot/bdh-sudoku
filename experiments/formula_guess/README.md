# A guess for formulas, learned from the cost of a first guess

**Short result.** The model for formulas (SAT) guesses a value when no clause forces one. Its guess
is fixed: the first variable with no value is true. Here a small net learns a better guess from
searches alone, with no teacher and with no answer of a formula. In plain searches of 2,000 formulas
with 50 variables that no training read, the scores of the first turn of the six trainings make
22.55 to 24.91 guesses for a formula: each number is a mean of the 2,000 formulas, and the two are
the lowest and the highest of the six trainings. The present rule makes 240.20, which is 9.6 to 10.7
times as many, and the rule of Jeroslow and Wang, a known rule that a person wrote, makes 35.62. The
scores of the second turn, which the method gives at its end, make 23.95 to 25.82. A lesson has
formulas with 20 and with 12 variables only.

**What this is not.** No model has the learned guess of this folder. Each search of this folder is a
plain program: the search program of the model with another rule for its guess. The score here is a
net with numbers with a point, which reads logarithms: no model can have it as it is. So this is a
count in plain searches, which comes before a change of the model. A later part says what the model
would need, and a later experiment, `../formula_marks`, learns a score with whole numbers by the
same method and gives it to the model.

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
  many with exactly 3, how many with 4 or more, and the same three counts of its opposite. A clause
  that has the literal in two places counts twice (a mixed formula can have such a clause). A clause
  that is already true counts too: a true literal is alive.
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

The formulas of `searches.py` are another draw than those of the lessons and the checks. Of its
2,000 formulas of a set, 2,000, 2,000, 2,000, 2,000 and 1,938 are in no lesson and in no check of
the six seeds: a short mixed formula can come twice, and 62 of them do. The numbers below are means
of all 2,000 formulas of a set, with these 62. The form of the net and the numbers of a training
were chosen with other formulas, in trials that are not in this folder. Two trials of the script,
with scores of tiny trainings, then read the first 60 formulas of each set to find a mistake of the
script: these formulas are in the means too. Nothing of a training changed after them. The searches
ran twice with the scores of the log: the second run, after an outside review, added the rule of
Jeroslow and Wang, and each other line of the first run came again with the same numbers.

**Guesses for a formula** (the mean of 2,000 formulas; for a learned score, the lowest and the
highest of 6 trainings):

| Rule of the guess | 3 literals, 10 variables | 3 literals, 20 variables | 3 literals, 30 variables | 3 literals, 50 variables | mixed, 12 variables |
|---|---|---|---|---|---|
| the present model: the first variable is true | 5.90 | 15.11 | 37.92 | 240.20 | 5.39 |
| random | 5.82 | 15.22 | 37.54 | 244.67 | 5.42 |
| written by a person, on what a score reads | 5.08 | 9.47 | 15.42 | 36.58 | 5.98 |
| written by a person: the rule of Jeroslow and Wang | 5.40 | 10.04 | 15.86 | 35.62 | 6.17 |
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
| written by a person, on what a score reads | 1.69 | 4.09 | 7.62 | 24.82 | 0.06 |
| written by a person: the rule of Jeroslow and Wang | 1.56 | 3.81 | 6.82 | 21.83 | 0.04 |
| **learned, reads both: first turn** | 1.74 to 2.00 | 3.54 to 3.85 | 6.07 to 6.49 | 15.94 to 18.29 | 0.29 to 0.36 |
| learned, reads both: second turn | 1.87 to 2.00 | 3.74 to 3.99 | 6.36 to 7.07 | 17.56 to 19.72 | 0.36 to 0.41 |
| learned, reads the literal only: first turn | 1.85 to 2.03 | 4.25 to 4.93 | 7.79 to 9.96 | 25.25 to 34.39 | 0.09 to 0.13 |
| learned, reads the literal only: second turn | 2.05 to 2.35 | 4.71 to 5.28 | 9.14 to 10.75 | 28.63 to 37.74 | 0.11 to 0.48 |
| learned, reads the opposite only: first turn | 3.13 to 3.20 | 5.93 to 6.06 | 11.16 to 11.69 | 33.33 to 36.94 | 0.34 to 0.35 |
| learned, reads the opposite only: second turn | 3.15 to 3.24 | 5.90 to 6.09 | 10.92 to 11.26 | 31.90 to 34.13 | 0.34 to 0.37 |

## What the runs say

Each number is a mean of the 2,000 formulas of a set, and a range is the lowest and the highest of
the six trainings. No number is a bound for one formula or for another training. If nothing else is
said, a learned score is the score of the first turn that reads both halves.

- **The learned score makes far fewer guesses than the present rule, and fewer than the rules of a
  person.** With 50 variables, the present rule makes 9.6 to 10.7 times as many guesses as a learned
  score, and takes back 12.7 to 14.6 times as many. The rule of Jeroslow and Wang
  (`sat_costed.open_rule`) is a known rule of hand-written solvers: a clause that is not yet true
  weighs more if it has fewer literals left. Against it, a learned score makes 30% to 37% fewer
  guesses with 50 variables, and takes back 16% to 27% fewer. That rule leaves out the clauses that
  are already true, which no score here reads. The same rule on what a score reads
  (`sat_costed.short_rule`) counts those clauses too: against it, a learned score makes 32% to 38%
  fewer guesses, and takes back 26% to 36% fewer. With 10, 20 and 30 variables, the rule of Jeroslow
  and Wang makes more guesses than the same rule on what a score reads, and takes back fewer.
- **It carries over to formulas with more variables.** A lesson has no formula with more than 20
  variables. The score reads counts of clauses, and not the place of a variable, so it can score a
  formula of any size. The gap to the present rule grows with the size: the present rule makes 2.2
  to 2.3 times as many guesses with 20 variables, 3.5 to 3.6 with 30, and 9.6 to 10.7 with 50.
- **The present rule is about as good as a random guess.** 240.20 guesses against 244.67 with 50
  variables: the number of a variable says nothing about a random formula.
- **Reading both halves gives fewer guesses for formulas with 3 literals.** With the counts of the
  literal only, the six scores make 36.27 to 44.69 guesses with 50 variables, and with those of the
  opposite only 38.51 to 42.14. With both, they make 22.55 to 24.91. Each of the three kinds makes
  far fewer guesses than the present rule. With mixed formulas, the scores that read the opposite
  only make about as few guesses as those that read both (4.56 to 4.62 against 4.56 to 4.79). So the
  runs show a gain from both halves for these nets and these sets. They do not show that a model
  needs both.
- **The second turn: fewer guesses for some sets, more for others.** For the score that reads both
  halves, the first turn makes fewer guesses than the second with 50 variables in 6 of 6 trainings,
  with 30 variables in 5 of 6, with 20 in 4 of 6, with 10 in 2 of 6, and with mixed formulas in 1 of
  6. For the score that reads the opposite only, the second turn makes fewer guesses with 50
  variables in 5 of 6 trainings. The six trainings of a kind are compared on one draw of formulas
  here, so they are not six draws. Each training also has a check of its own, another draw for each
  seed: there, with 30 variables, the first turn of the score that reads both makes fewer guesses in
  6 of 6. I did not look for the reason.
- **Mixed formulas: fewer guesses, and about as many taken back.** These formulas are small and most
  need few guesses. The learned score makes 4.56 to 4.79 guesses against 5.39, and takes back 0.29
  to 0.36 against 0.38. The two rules of a person take back 0.06 and 0.04, far fewer, and make more
  guesses (5.98 and 6.17). The cost that the score learns is the number of the guesses, and that is
  what it makes fewer.
- **Each answer is right, and the rules agree.** For each of the 10,000 formulas, the search with
  each rule says the same as the search with the present rule: an answer, or none. Each answer
  satisfies its formula, and no search ended at its limit of 20,000 guesses. That a formula has no
  answer rests on this agreement alone: each rule runs in the same search program, so a mistake of
  the program that each rule shares would not show here. A test compares the search with the present
  rule with the search program of the model (`sat.dpll`), guess by guess, for 300 other formulas of
  each kind, and not for these 10,000.

## Against the two limits of a general training

- **A teacher gives the targets.** Not here: the target of the fit is a cost that searches measure,
  and no function says what a neuron must give. This was so for the learned guess of Sudoku too. No
  answer of a formula is read either. That is not so for Sudoku: its training reads the answers of
  its puzzles.
- **People choose the layout.** Not better here. A person chose what a literal reads (the three
  sizes of a clause, for the literal and its opposite, with the clauses that are already true), the
  form of the net, the cost (the number of the guesses), the formulas of a lesson and the numbers of
  a training. The runs remove no step that
  a person designs. They show that the method of the guess of Sudoku gives a much better guess for a
  second task, with a net that was written for this task.

## What a model with this guess would need

This is not built in this folder: `../formula_marks` builds it, and its text says what it took. The
list below is as it was written before. The model has the formula in its synapses, and its attention
gives each clause
the number of its alive literals (`sat.rules`: `tight` is 1 for a clause with one alive literal and
2 for a clause with none). A model with the learned guess would need:

- neurons that say that a clause has exactly 2, exactly 3, or 4 or more alive literals, from the
  same count of the attention;
- a second read of the synapses of the formula, which gives each literal the number of such clauses
  that have it: today the only read of this kind is that of the clauses with one alive literal
  (`force`);
- the net as neurons with whole numbers as weights (the net here reads logarithms and has weights
  with fractions), and neurons that find the literal with the lowest number. `relayed.py` has
  neurons of this kind for Sudoku, but they sort the costs into classes and take the first candidate
  of the best class, which need not be the one with the lowest cost. With such classes the guesses
  of a model can differ from those of the searches here, and the count would have to be made again;
- a guess of a literal in the place of a guess of a variable: today a guess makes its variable true,
  and the memory of a guess is the variable;
- more rounds between a write and the next guess, since the score needs more steps than `pick` does
  today.

## Not verified

- Formulas with more than 50 variables, and formulas that are not random: none was searched.
- A score that reads the clauses that are not yet true only, as the rule of Jeroslow and Wang does:
  none was trained.
- Why the second turn makes more guesses for some sets and fewer for others.
- The number of the rounds of a model with this guess. A guess of the model costs rounds, and the
  neurons of a score would add rounds to each guess: fewer guesses are not as many fewer rounds.
- Other forms of the net and other costs (the guesses that are taken back, in the place of the
  guesses): the trials before the runs were few.
- Runs with other arguments than those of the logs. An outside review found two things in the seeds
  that no run of the logs meets or that touch one line only, and they are as they were: the random
  guesses of `searches.py` draw from the same list of seeds as the formulas of a set, which touches
  the line of the random rule; and a training with 3 turns would share a seed with one of its
  checks. A lesson with no formula gives a score that learned nothing, with no error.

## The files

- `train.py`: the trainings and their checks. `logs/train.log` has the scores themselves.
- `searches.py`: the searches of another draw of formulas. `logs/fresh.log`.
- `runs.sh`: the two runs of the logs, in their order: about 4 minutes and about 2.5 minutes with 20
  processes.
- `tests/test_sat_costed.py` and `tests/test_formula_guess.py`: the tests. One of them reads the
  logs and the numbers of this text.
