# A learned guess for formulas, inside the model

**Short result.** The model for formulas (SAT) guesses a value when no clause forces one. Its guess
is fixed: the first variable with no value is true. `../formula_guess` learned a better guess from
searches alone, but only plain search programs had it: its score is a net with numbers with a point,
and the model had no neurons for what the net reads. Here the model itself has a learned guess.

- **A score that neurons can compute.** The same training gives a score with whole numbers: sums
  with a threshold at 0, and classes. In plain searches of 2,000 formulas with 50 variables of a
  second draw, which are in no lesson and not among the formulas that I chose the form with, the
  six scores make 22.80 to 25.80 guesses for a formula. The present rule makes 255.92, the rule of
  Jeroslow and Wang, a known rule that a person wrote, makes 36.07, and the six nets of
  `../formula_guess` make 24.24 to 26.09. Each number is a mean of the 2,000 formulas, and a range
  is the lowest and the highest of six trainings.
- **The score in the model.** `sat.build` has an argument `guess` for such a score. The model then
  counts the clauses of each literal, and makes the marks, the number and the class of each
  literal and the guess, with neurons and synapses alone. For each of the six scores and each of
  10,000 formulas, the model makes the guesses of the plain search with the score and takes the
  same guesses back, in the same order, and it ends with the same answer: 60,000 runs, and none
  differs.
- **What it costs.** The model for 50 variables has 8,887 neurons with the guess and 2,679 without.
  A search waits 3 rounds longer before each guess. For the 2,000 formulas with 50 variables
  together, the runs of a model with a score still take 6.9 to 7.6 times fewer rounds than those
  of the model with none, since it makes about a tenth of the guesses. For the 2,000 mixed
  formulas with 12 variables together, where the present rule makes few guesses, they take 6.0% to
  6.6% more rounds.

**What this is not.** The training does not run inside the model. Plain searches count the costs
and gradient descent fits the weights, as for each trained part of this repository, and the model
gets the finished whole numbers as weights of its edges. The model for three tasks (`shared.py`)
does not have the guess: only the model for formulas alone has it. A person still chose what a
literal reads and the form of the score (section 6).

## 1. The words

- A **formula** is a list of clauses. A **clause** is a list of literals, and a **literal** is a
  variable or its opposite. An **answer** gives each variable a value so that each clause has a true
  literal.
- The **search** of the model: a literal is **alive** if the search has not made it false. A clause
  with one alive literal makes this literal true. A clause with none is a **conflict**. When nothing
  more follows, the search makes a **guess**: it makes a literal of a variable with no value true.
  After a conflict it takes its last guess back, and the literal of the guess is false from then on.
  A variable is **free** if it has no value. A **state** is what the search knows when it must
  guess: which literals are false.
- The **cost** of a first guess in a state is the number of the guesses of a search that starts at
  the state with this guess, until it has an answer or no guess left to take back.
- What a literal **reads**: six counts. How many clauses with exactly 2 alive literals have it, how
  many with exactly 3, how many with 4 or more, and the same three counts of its opposite. A clause
  that has the literal twice counts twice. A clause that is already true counts too: no count
  knows which clauses are true.
- A **mark** of a literal is a sum of its six counts with weights and a bias, or 0 if this sum is
  below 0. The **number** of a literal is a sum of its marks with weights: an estimate of the
  logarithm of the cost of the guess, times a whole number.
- The **levels** are rising thresholds of this number. The **class** of a literal is the number of
  the levels that its number is above: the class 0 is the best one.
- The **form** of a training is the number of the marks of its net and the largest number of the
  classes of its score: 8:16. A score can have fewer marks than its net: the step to whole numbers
  leaves out a mark whose weight in the number of a literal is rounded to 0.
- A **turn** is one round of the training: searches, a count of costs, a fit, whole numbers, levels.
- A **round** is one step of the model: each neuron reads the outputs of the round before.

## 2. The score with whole numbers

The training is that of `../formula_guess`, with another net and two steps more. The code is
`src/bdh_sudoku/backtracking/sat_marked.py`.

1. **Searches and costs,** as before: the searches of 2,000 formulas of the lesson give states, and
   for 4,000 of them up to 8 literals of free variables are the first guess of a search. The number
   of its guesses is the cost.
2. **Fit.** A net with one layer of 8 marks learns the logarithm of the cost from the six counts,
   as they are, with gradient descent (backpropagation, the rule of Adam). The loss compares the
   literals of one state with each other only.
3. **Whole numbers.** Each mark is multiplied by a number of its own, so that its largest weight is
   32, and its weights and its bias are rounded. Its weight in the number of a literal is divided by
   the same number, multiplied by 4,096, and rounded.
4. **Levels.** The numbers of the literals of the free variables of the 4,000 states give up to 15
   levels (`costed.levels_of`, the function of the learned guess of Sudoku): the cut into 16 classes
   that loses least against a cut into about 512.
5. **The next turn** does the same with the guesses of the new score. A training has 2 turns.

**The guess** of a score is the first literal of a free variable in the best class that such a
literal has, in the order of the literals. It need not be the literal with the lowest number: two
literals of one class count as equal. A score with no level has one class, and its guess is the
guess of the present model.

A training reads formulas only: no answer of a formula, no teacher (the rule function of a normal
search program) and no model. It takes under 10 seconds with 20 processes, and no graphics card.
The score of the last turn of the training with the seed 0, as an example:

```
marks   [-27, -5, 17, -32, -3, -18]   bias  43    weight in the number  -16
        [-12, -19, 16, 13, -32, -6]         -15                          18
        ... 6 marks more
levels  -1480, -1311, -1150, -981, -813, -651, -493, -295, -102, 83, 280, 500, 652, 840, 974
```

## 3. The score in the model

The model for formulas has the formula in its synapses, and no weight of its graph knows a formula
(`sat.py`). Its attention gives each clause the number of its alive literals. With `guess`, the
model has these neurons more (`sat._guess`), all with whole numbers:

1. **The size of a clause.** Neurons that say that a clause has exactly 2, exactly 3, or 4 or more
   alive literals, from the same count of the attention.
2. **The counts of a literal.** The formula is in the synapses a third time, once for each of the
   three sizes. The attention with the clauses of one size as keys gives each literal the number of
   these clauses that have it. A literal of a variable with a value reads nothing.
3. **The marks.** A neuron for each mark and each literal. Its weights are those of the score: the
   three counts of the literal, the three of its opposite, and the bias.
4. **The class.** Two neurons for each level and each literal compare the number of the literal, a
   sum of its marks, with the level. Their difference is 1 if the number is not above the level.
   One neuron for each level says that no literal of a free variable has a number up to it.
5. **The guess.** The best class that is there is the number of the levels that no literal of a
   free variable is under. A neuron for each literal says that the literal is in this class, and
   the first such literal is the guess.
6. **A guess of a literal.** The present model guesses a variable, which becomes true. Here the
   memory of a guess has the literal: its opposite becomes false with the guess, and the literal
   itself when the guess is taken back.

**The rounds.** What the control of the search reads of the guess is settled 10 rounds after a
write, where that of the present model takes 5. So the search waits for 8 rounds with no write
before a guess, and not for 5 (`sat.GUESS_WINDOW`; the comment there has the argument). A test
has its parts for 183 small formulas: no write comes more than 5 rounds after the write or the
pulse of the control before it, and each rest comes 10 rounds or more after the last of them.
With a wait of 7 rounds, the same test finds rests at which the control reads a number that is
not settled yet, and runs in which the neuron that says "done" is active in the middle of a
search.

**The plain search** with the same guess is `sat_costed.search` with the score as its rule, and
`sat_marked.agreement` compares the model with it.

## 4. The runs

`runs.sh` has the three runs. The formulas of the searches are those of `../formula_guess`: 2,000 of
each of five sets, random formulas with 3 literals in a clause and 10, 20, 30 or 50 variables, and
mixed formulas with 12 variables and clauses of 0 to 4 literals. A lesson has formulas with 20 and
with 12 variables only. `draw` is the seed of the formulas of the searches.

**The run `sizes`: five forms, on the formulas of the draw 0.** These are the formulas of
`../formula_guess/logs/fresh.log`. The table has the guesses for a formula with 50 variables: the
lowest and the highest mean of the six trainings of a form. The present rule makes 240.20 there, the
rule of Jeroslow and Wang 35.62, and the nets of `../formula_guess` 22.55 to 24.91 (first turn) and
23.95 to 25.82 (second turn).

| Form (marks:classes) | First turn | Second turn |
| --- | ---: | ---: |
| 4:16 | 23.05 to 26.87 | 23.14 to 25.52 |
| 8:16 | 23.22 to 28.53 | 23.13 to 25.54 |
| 16:16 | 22.68 to 25.87 | 23.20 to 24.70 |
| 8:8 | 24.17 to 30.04 | 24.15 to 26.38 |
| 8:32 | 22.60 to 29.10 | 23.00 to 27.70 |

Four of the 60 scores have fewer marks than their net: 14 and 15 of 16, and twice 7 of 8. I chose
the form 8:16, the default of the code, and the two numbers of the step to whole numbers with sight
of these formulas. So they are no fair measure of the form, and the next run has other formulas.

**The run `fresh`: the form 8:16 on the formulas of the draw 1,** run once. Of its 8,000 formulas
with 3 literals in a clause, none is in a lesson of the six trainings or in the draw 0. Of its
2,000 mixed formulas, 55 are also in a lesson and 51 of these also in the draw 0: formulas with
one clause or none, which a draw makes again. The lines of the nets are the six scores of
`../formula_guess/logs/train.log` that
read the counts of the literal and of its opposite, searched on the same formulas. Two rules that a
person wrote are measures: the rule of Jeroslow and Wang, which also reads which clauses are already
true, and the same rule on the six counts that a score reads. Guesses for a formula:

| Set | Present rule | Jeroslow and Wang | The same on the six counts | Nets, first turn | Nets, second turn | Whole numbers, first turn | Whole numbers, second turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 literals, 10 variables | 5.86 | 5.47 | 5.15 | 3.82 to 3.98 | 3.83 to 3.90 | 3.93 to 4.26 | 3.85 to 4.02 |
| 3 literals, 20 variables | 14.94 | 10.00 | 9.53 | 6.71 to 6.81 | 6.72 to 6.90 | 6.91 to 7.66 | 6.67 to 7.05 |
| 3 literals, 30 variables | 39.79 | 16.00 | 15.50 | 10.64 to 11.13 | 10.86 to 11.19 | 10.87 to 12.53 | 10.75 to 11.40 |
| 3 literals, 50 variables | 255.92 | 36.07 | 37.54 | 23.00 to 25.55 | 24.24 to 26.09 | 23.55 to 29.26 | 22.80 to 25.80 |
| mixed, 12 variables | 5.24 | 6.10 | 5.88 | 4.47 to 4.74 | 4.39 to 4.48 | 4.65 to 4.86 | 4.46 to 4.62 |

Each search of the run ends below its limit of 20,000 guesses. Each search with an answer has values
that satisfy its formula, and each rule says for each formula what the present rule says: that there
is an answer, or that there is none. Each score of the run has 8 marks and 16 classes. No weight
of an edge that a score of the run gives a model is above 4,369 in size: an edge of the fast kernel
has 32 bits.

**The run `inside`: the model with each score of the second turn of `fresh`,** on the same
formulas. A model is built for the variables of a set and its largest number of clauses. A plain
search of the comparison has the limit of 20,000 guesses of `fresh`, and no search reaches it.

| Set | Neurons, no score | Neurons, with a score | Rounds for a formula, no score | Rounds for a formula, with a score |
| --- | ---: | ---: | ---: | ---: |
| 3 literals, 10 variables | 594 | 1,892 | 379.9 | 330.8 to 339.1 |
| 3 literals, 20 variables | 1,159 | 3,737 | 1,021.2 | 668.4 to 690.4 |
| 3 literals, 30 variables | 1,649 | 5,417 | 2,668.7 | 1,086.6 to 1,142.5 |
| 3 literals, 50 variables | 2,679 | 8,887 | 17,917.9 | 2,359.0 to 2,613.2 |
| mixed, 12 variables | 577 | 1,975 | 175.5 | 186.0 to 187.2 |

For each of the 6 scores and each of the 5 sets, each of the 2,000 runs of the model stops by
itself, makes the guesses of the plain search with the score and takes the same guesses back, in the
same order, and ends as the plain search does: with the same value for each variable, or with no
solution. That is 60,000 runs. 40,542 of them have an answer, and each answer satisfies its formula,
in a check that does not use the plain search. The sums of the guesses of the models are those of
the plain searches of `fresh`, which are other runs of the same searches. For the model with no
score, only sums are compared: for each set it makes as many guesses as the plain searches with
the present rule, and takes as many back. That is 511,845 guesses for the 2,000 formulas with 50
variables.

**The sums stay whole.** A kernel that counts with floats is exact up to 2**52. `Marked.most`
is a bound of each sum that the neurons of the guess make, for the most places that a literal has
in a formula and for the literals of the model. The comparison asks it before a run. The largest
bound of the 30 lines of the log is 33,103,832.

## 5. What the runs say

- **What the whole numbers cost: little in the fit, and not measured in guesses.** In each of the
  12 turns of `fresh`, the score with whole numbers and no level fits the costs of its turn a
  little worse than its net: its loss is 0.00003 to 0.00076 above that of the net, where the net
  is 0.01046 to 0.05344 below one number for each literal. No search ran with the net of a
  training before its whole numbers, so no run says what the step costs in guesses. The nets of
  the table are other nets, those of `../formula_guess`. On the formulas of the draw 1, the scores
  with whole numbers of the second turn make 22.80 to 25.80 guesses for a formula with 50
  variables, and the nets with numbers with a point 23.00 to 25.55 and 24.24 to 26.09 in their two
  turns. The ranges overlap. For the mixed formulas, each of the six scores of the second turn
  makes more guesses than the net with the same seed: 4.46 to 4.62 against 4.39 to 4.48. The scores
  of the first turn have a wider range, 23.55 to 29.26.
- **The model has the guess.** The comparison is exact, guess for guess, for 60,000 runs. The guess
  is in the weights of edges and in the synapses, as each other part of the search of the model is.
- **Fewer guesses are fewer rounds, for the larger formulas.** A model with a score has 3.2 to 3.4
  times the neurons, and each rest of its search is 3 rounds longer. For 50 variables a run takes a
  mean of 2,359 to 2,613 rounds, where a run of the present model takes a mean of 17,918. For the
  mixed formulas with 12 variables it takes more rounds than the present model: 186.0 to 187.2
  against 175.5. Each number is a mean of the 2,000 runs of a set: no run is compared with the run
  of the present model for the same formula.
- **Larger formulas than a lesson has.** A lesson has formulas with 20 and with 12 variables. For
  each of the five sets, also those with 30 and with 50 variables, each of the six scores of the
  second turn makes fewer guesses than the present rule and than each of the two rules of a person.
  For the mixed formulas, the two rules of a person make more guesses than the present rule.

## 6. Against the two limits of a general training

The project asks for one training method that gives a model the rules of a task from examples, with
no step that a person designs for the task. Two limits stand in the way.

- **Limit 1, a teacher gives the targets.** Not here, as in `../formula_guess`: the target of the
  fit is a cost that searches measure. No function says what a neuron must give, and no answer of a
  formula is read. What is new: the result of this training is now in the model, where before it
  was only in a plain program.
- **Limit 2, people choose the layout.** Nothing moved forward, and the list is longer. A person
  chose:
  1. what a literal reads: the three sizes of a clause, for the literal and its opposite;
  2. the form of the score: marks, a number and classes, and the form 8:16;
  3. the two numbers of the step to whole numbers, 32 and 4,096;
  4. the neurons of the model for the score (section 3), which I wrote by hand for this form;
  5. the cost, the formulas of a lesson and the numbers of a training, as in `../formula_guess`.

So this experiment moves a learned part into the model and removes no choice of a person. The
weights of the guess are learned, and the wiring that carries them is written by hand.

## 7. What this does not show

- **The model for three tasks** has no learned guess for formulas: `shared.py` builds the rules of
  formulas without `guess`. Its search has one window for its three tasks, which would grow.
- **The training inside the model.** The costs come from plain searches and the fit from gradient
  descent outside the model.
- **Other formulas.** Formulas with more than 50 variables, and formulas that are not random: none
  was searched. That a formula has no answer is checked only by the agreement of the rules and of
  the model, which all do one kind of search.
- **Other forms on formulas that no choice read.** Only the form 8:16 has a run on the draw 1.
- **Why the second turn has a narrower range** than the first: no run looked.
- **A wrong run with a shorter wait.** With a wait of 7 rounds, the 183 formulas of the test still
  end as the plain searches, guess for guess. In trials that are in no log and in no test, so did
  runs with a wait of 5 and of 6 rounds. So the wait of 8 rounds is what the argument of `sat.py`
  asks for, and no run shows that the search goes wrong with less.
- **What the step to whole numbers costs in guesses** (section 5): no search ran with the net of
  a training of this experiment.
- **Sums near the bound.** The bound of the sums is derived by hand from the neurons of the guess.
  A test compares the three forms of the round, also the one with floats, for a small model with
  small numbers. No test runs a model whose sums come near 2**52.
- **That a formula of the draw 1 was not seen** is a count of equal formulas: 55 mixed formulas of
  the draw are in a lesson. A formula that differs in one literal from one of a lesson counts as
  another one.
- **The numbers of a model with the outputs of its neurons set to 0 at each rest** (the test of the
  memory of `sat.solve`). The tests run it for small models, and no run of the logs does.

## 8. The files

- `learn.py` trains the scores and counts the guesses of plain searches with them. `inside.py` runs
  the model with each score of a log of `learn.py` and compares it with the plain search.
- `run.sh` writes a log, whose first line is its command. `runs.sh` has the runs of the logs in
  their order.
- `logs/sizes.log`, `logs/fresh.log` and `logs/inside.log`: the three runs of section 4. A line of
  `learn.py` with a score has the score itself, as lists of whole numbers.

```
./runs.sh
```

The runs need no graphics card. With 20 processes they take about 5 minutes each.
