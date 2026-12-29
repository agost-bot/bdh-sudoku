# A count in the place of the two sentences of the removal, at 16 cells

The model removes candidates with a rule that players of Sudoku call "singles". The
experiment `../targets_at_once` left two hand-written sentences in the target of this part
of the model. This experiment puts a count of the answers in their place, at the small
size of 16 cells. The count removes more than the two sentences: it also has a rule that
players call "locked candidates". The question: does a training give the model this rule
from puzzles and their answers, with no hand-written sentence in its target? Section 1 has
the words of this text.

**Short result**

- **12 of 12 runs meet both bars.** The bars were committed before the first note of a
  run (section 2). 36 of 36 chains are solved, and the 12 learned models give 24,000 of
  24,000 answers. No hand-written sentence is in a target of these runs.
- **The learned chain has the rule that the sentences do not state.** In the test of a
  lesson, the count removes 4,349 to 4,735 candidates that the two sentences leave, in
  2,701 to 2,932 of 61,024 states. 2,525 to 2,753 of these states are no states of the
  lesson. Each solved chain `writes` gives each target of its test.
- **The stage of the output weights is the weak step.** Each of the 21 trainings of
  `writes` had no wrong state of its lesson before its first rounding. 9 of the 21 then
  had 190,123 to 228,983 wrong states of 301,024 after the rounding of the output weights,
  and the chain trained again with other first weights: 8 of 14 trainings with 8 spare
  units, and 1 of 7 with 16. In 8 of the 9, the last check before that rounding had 286 to
  72,457 wrong states already: the steps before a rounding pull the weights to whole
  numbers. So the notes do not show what the rounding alone does. No chain needed more
  than 4 of its 8 trainings.
- **With the earlier settings, or with no spare unit, no run solves the chain.** With the
  cost of the weights and the steps of the earlier experiments, 0 of 6 runs solve the
  chain: 48 of 48 trainings fail at the rounding. With no spare unit, 0 of 2 runs solve
  it: 5 of 16 trainings give whole numbers that are right in each state of the lesson, and
  these have more inner neurons in use than the model has places.
- **The stronger rule saves no round at this size.** The hand-written model guesses on
  none of these puzzles. A learned model stops after a mean of 58.68 to 58.78 rounds, and
  the hand-written model after 62.54 to 62.66. The two sentences save the same rounds: a
  rule of whole numbers for them stops after the same number of rounds as one for the
  count, on each of the 12,000 puzzles (section 3).
- **What the runs do not show.** No training has 81 cells. A lesson of 16 cells has each
  of the 288 answers, so no puzzle of these runs has a new answer. More settings are by
  hand than before: the spare units, the cost, the steps and the way to count (section 5).

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles by a
  search inside the model. A **block** is a group of neurons with one table of weights, and
  a **chain** is a set of blocks that one training solves together. The model has three
  rule chains for Sudoku: `writes`, `conflict` and `naked`. The chain `writes` removes
  candidates.
- The **hand-written model** has the weights written by hand for the rules of Sudoku. A
  **learned model** has the weights of the three chains from a training in their place. A
  **round** is one step of a model.
- A **candidate** is one digit in one cell that the search has not ruled out. At 16 cells
  there are 64. A **state** says which candidates are left. A candidate is **written** if
  it is a clue or a guess.
- A **cause** is a set of candidates of which each answer has exactly one: the 4 digits of
  a cell, or the 4 places of a digit in a row, a column or a box. At 16 cells there are 64
  causes. A search finds the causes in answers, with no knowledge of the rules
  (`answers.causes`).
- A **target** is the value that a training asks of a neuron in a state. A **lesson** is
  the states of a training with their targets.
- A chain is **solved** if its weights are whole numbers that give each target of its
  lesson (`exact` in a log) and each target of the test of its lesson
  (`test_wrong_examples` is 0).
- A **spare unit** is 16 places for inner neurons of the chain `writes` that no
  hand-written rule uses (`pool`, `../spare_places`). The hand-written model has 192 places.

**The two sentences.** Before, the target of the chain `writes` came from two hand-written
sentences (`sentences.py`). Sentence 1: a candidate is written too if it is the one
candidate left of a cause. Sentence 3: a written candidate removes each candidate that is
never together with it in an answer. Players of Sudoku call the two together "singles".

**The count.** Take one cause and one state. Some candidates of the cause are left. Take
the answers that have one of these candidates. A candidate that none of these answers has
is **ruled out by the cause alone**. The new target of a candidate is a number of times:
for each cause that rules it out alone, once for each candidate that is left of the cause,
and once for each written candidate that no answer has together with it
(`sentences.ruled_times`). No sentence goes into this target. The causes say which sets of
candidates are counted alone. The search of the model reads only if the number is above 0.

With one candidate left of a cause, the count removes what the two sentences remove. With
two or more left, the count can remove candidates that the sentences leave. The count
reads one cause at a time: it does not find a candidate that only two causes together
rule out.

**An example.** A puzzle has two clues, the 2 and the 3 of row 1:

```text
          column
          1 2   3 4
row 1     . . | 2 3
row 2     . . | . .
          ----+----
row 3     . . | . .
row 4     . . | . .
```

The two sentences remove the 2 and the 3 from the cells that share a row, a column or a
box with their clue. After that, each cause that has no clue has two or more candidates
left, so the sentences remove nothing more. Row 1 still needs a 1 and a 4. Columns 3 and
4 of row 1 are full, so the 1 and the 4 of row 1 go into columns 1 and 2. These two cells
are in the top left box. A box has one 1 and one 4, so the two other cells of that box, in
row 2, can have neither. The count removes these four candidates: the cause "the 1 of row
1" has two candidates left, both in the box, and no answer with one of them has a 1 in
row 2 of the box. None of the 24 answers with the two clues has one of the four
(`tests/test_removal_from_count.py` has this grid).

## 2. The plan and its bars

**The runs.** Each training is a run of `../never_both/learn.py` at the small size, with
the three targets of `../targets_at_once` (`marks=1 forced=1 together=2000`) and with the
count of the removal (`ruled=1`). The seeds are 400 to 405: no earlier run of this project
has them, and no pilot of this experiment. `runs.sh` has the commands.

| Group | Runs | What |
| --- | --- | --- |
| `pool8` | 6 | the three chains, a model with 8 spare units |
| `pool16` | 6 | the three chains, a model with 16 spare units |
| `earlier` | 6 | as `pool8`, with the cost of the weights and the steps of the earlier experiments |
| `pool0` | 2 | as `pool8`, with no spare unit |
| `harder` | 6 | counts of the lesson of each seed, with no training |

**The two bars**, for the 12 runs of `pool8` and `pool16`:

1. Each of the three chains of each run is solved.
2. Each learned model gives the answer of each of its 2,000 puzzles.

A run that does not meet a bar is in the results as it is. No run is left out, and no run
is done again with another seed.

**With no bar**, the results also have:

- the number of trainings that a chain needed (a chain has up to 8, each with other first
  weights), and the places in use;
- the mean number of rounds of the learned model and of the hand-written model on the
  same puzzles (`rounds`);
- the states of the test in which the count removes more than the two sentences
  (`harder.py`). A solved chain gives the count in each state of its test, so it removes
  these candidates there;
- the groups `earlier` and `pool0`. They say if the higher cost, the longer training and
  the spare units are needed with these seeds. In the pilot they were.

**What a pass says, and what it does not.** A pass says that this training gives the model
a rule that no hand-written sentence states, at 16 cells, from puzzles and their answers.
It does not say that the same holds at 81 cells: no run of this experiment has that size.
At 16 cells a lesson has each of the 288 answers, so each puzzle of bar 2 has an answer
that the lesson has. Bar 2 is a check of the whole model, and no check with new answers.

**What `ruled=1` changes.** The target of the chain `writes`. Its lesson: the states of
the lesson as before, and 1,024 states more, one for each cause and each set of its
candidates. One input of the lesson, which says that a candidate is the one left of its
cell: it came from sentence 1, and it is now a count of the answers too
(`inner._place_singles`). The cost of the weights of the chain, 10 times that of the
earlier experiments, and its steps, 4 times as many (`inner.RULED_WRITES`). The log of a
run also has the mean number of rounds. The two other chains are those of
`../targets_at_once`.

**The pilot, and what it chose.** Each pilot training had the seed 9, 19 or 29, and the
chain `writes` alone if nothing else is said. The logs of the pilot are not in this
folder: they are from scratch programs, on the processor and on the graphics card. The
group `earlier` does the comparison of the cost and the steps again, with the seeds of the
runs. The pilot chose four things by hand:

- **The states of the lesson.** A first form had only the about 1,100 states that are made
  for one cause each, with a target of 0 or 1. Each pilot training had no wrong state
  before the rounding to whole numbers and 96 or more wrong states after it. The form of
  this experiment has the 300,000 states of the lesson too.
- **The way to count.** A cause can count once, or once for each candidate that is left of
  it. A rule of whole numbers gives each of the two targets
  (`tests/test_removal_from_count.py`). With a cause that counts once, 6 pilot trainings
  with 0 to 16 spare units each had more than 280,000 wrong states of 301,024 after the
  rounding. The form of this experiment counts once for each candidate that is left.
- **The cost of the weights and the steps.** With the cost and the steps of the earlier
  experiments, 6 pilot trainings with 8 spare units had more than 280,000 wrong states
  after the rounding. Their weights gave each target before the rounding: some neurons did
  one work in parts, with output weights such as 0.33 and 0.67. With 10 times the cost
  alone, 6 of 6 trainings failed, and with 4 times the steps alone, 2 of 2. With both, 4
  of 4 pilot runs solved the chain: 2 in their first training and 2 in their second. One
  pilot run with 30 times the cost and 4 times the steps solved it in its first training:
  the runs keep 10 times. One run of the three chains with all arguments of the runs,
  seed 9, met both bars.
- **The spare units.** The solved pilot runs had 256 or 260 places in use. A model with
  no spare unit has 192. The runs have 8 spare units (320 places) and 16 (448 places).

**After the first note of a run**, three things changed. `harder.py` got the arguments
`marks` and `forced`: its first form made its lesson without the marks, which is not the
lesson of the runs. The group `full`, a count in a lesson of 81 cells, is new. After the
last training, `harder.py` got the count `seen`: the states of a test that its lesson has
too. The seven logs of the groups `harder` and `full` are from that form of the
script. No training reads `harder.py`, and no training ran again.

**After the review of the pull request**, the code changed again, and no log did.
`harder.py` got two checks of its arguments: a seed is under 1000, and `marks` needs 3
random states or more, as in a training. `sentences.ruled_times` got checks of its causes
and of its written candidates, whole numbers of 64 bits for a sum above 32,767, and a
faster product for the written candidates. A lesson refuses problems with the count and
the teacher (`inner.Problems`). No run of the logs has such arguments or such numbers.
With this code, the seven runs of the groups `harder` and `full` print each number of
their logs again, and only the seconds are others. No training ran again.

## 3. The results

### The 12 runs of the two bars

Each run meets both bars.

| Run | Trainings of `writes` | Places in use | Answers of the learned model | Rounds, hand-written | Rounds, learned |
| --- | --- | --- | --- | --- | --- |
| `pool8_400` | 3 | 256 of 320 | 2,000 of 2,000 | 62.64 | 58.78 |
| `pool8_401` | 2 | 256 of 320 | 2,000 of 2,000 | 62.57 | 58.74 |
| `pool8_402` | 1 | 256 of 320 | 2,000 of 2,000 | 62.66 | 58.78 |
| `pool8_403` | 2 | 256 of 320 | 2,000 of 2,000 | 62.64 | 58.78 |
| `pool8_404` | 4 | 256 of 320 | 2,000 of 2,000 | 62.60 | 58.74 |
| `pool8_405` | 2 | 256 of 320 | 2,000 of 2,000 | 62.54 | 58.68 |
| `pool16_400` | 2 | 256 of 448 | 2,000 of 2,000 | 62.64 | 58.78 |
| `pool16_401` | 1 | 256 of 448 | 2,000 of 2,000 | 62.57 | 58.74 |
| `pool16_402` | 1 | 256 of 448 | 2,000 of 2,000 | 62.66 | 58.78 |
| `pool16_403` | 1 | 256 of 448 | 2,000 of 2,000 | 62.64 | 58.78 |
| `pool16_404` | 1 | 256 of 448 | 2,000 of 2,000 | 62.60 | 58.74 |
| `pool16_405` | 1 | 260 of 448 | 2,000 of 2,000 | 62.54 | 58.68 |

- **Bar 1.** Each chain is solved: no wrong state of its lesson and none of its test. The
  chains `conflict` and `naked` are solved in their first training, each with the rule of
  the hand-written model (`reference_rule`). The chain `writes` has another rule than the
  hand-written model in each run.
- **Bar 2.** Each learned model stops on each of its 2,000 puzzles with the answer. The
  hand-written model does too. The puzzles have a mean of 4.30 to 4.33 clues. They are a
  new draw for the seed, and the draw does not read the lesson. Of the 2,000 puzzles of a
  seed, 1,949 to 1,959 are different, and 0 to 2 are a puzzle of the lesson. The 12,000
  puzzles of the 6 seeds are 10,509 different puzzles, and 5 of the 12,000 are a puzzle
  of the lesson of their seed.
- **The trainings of `writes`.** A training has three parts that matter here: it learns
  with real numbers, it rounds the weights of the inner neurons, and it rounds the output
  weights. The 5,000 steps before a rounding pull the weights to whole numbers. At its
  last look before the first rounding, each of the 21 trainings had no wrong state of the
  301,024 of its lesson. After the rounding of the inner weights, 20 had no wrong state
  and one had 8. After the rounding of the output weights, 12 had no wrong state, and 9
  had 190,123 to 228,983: these 9 stopped, and the chain trained again. At the last look
  before the rounding of the output weights, 250 steps before it, 8 of these 9 had 286 to
  72,457 wrong states, and one had none. Each of the 12 others had none there. So in 8 of
  the 9 the pull to whole numbers had wrong states before the rounding, and the notes do
  not show what the rounding alone does.
  The trainings of the chain `writes` of a run took 328 to 1,178 seconds together, with
  two or three runs at a time on one graphics card.
- **The places.** A solved chain has 256 inner neurons in use in 11 runs and 260 in one.
  The hand-written model has 192.
- **The guesses.** The hand-written model guesses on none of the 12,000 puzzles: a test
  runs it on them again. A log has the mean number of guesses of a model with two
  decimals. For each learned model it is 0.0, which is 9 guesses at most in 2,000 runs.
  The logs do not keep the learned weights, so they have no exact count of the guesses of
  a learned model.
- **The rounds.** A learned model stops after fewer rounds in the mean, and 60 to 85 of
  its 2,000 runs end as the run of the hand-written model does, with the same number of
  rounds. The two learned models of one seed have the same numbers in the log.
- **The stronger rule does not save these rounds.** A test runs three models on the 2,000
  puzzles of each seed again: the hand-written model, and two models with a rule of whole
  numbers in the place of the learned rule, one for the two sentences and one for the
  count (`tests/test_removal_from_count_logs.py`). The model with the rule of the count
  has each number that the log has for the learned models of the seed. The model with
  the rule of the two sentences stops after the same number of rounds, with the same
  grid, on each of the 12,000 puzzles. A run of the hand-written model has 4 rounds more,
  or the same number. So the two sentences save these rounds already. Their sum is not
  the sum of the hand-written model: with the sentences, a clue removes each candidate
  that is never together with it, and in the hand-written model it removes the other
  candidates of its cell only (`answers.cause_roles`). A rule of whole numbers is not the
  learned rule of a run: the logs do not keep the learned weights.

### The states in which the count removes more

`harder.py` counts them in the states of the lessons of the runs. `less`, the candidates
that only the sentences remove, is 0 in each line. The last column has the states of the
test in which the count removes more and that are no states of the lesson: no state of
the lesson has their input values.

| Seed | States of the lesson | Candidates more | States of the test | Candidates more | Of these states, new |
| --- | --- | --- | --- | --- | --- |
| 400 | 13,570 of 301,024 | 20,722 | 2,932 of 61,024 | 4,735 | 2,753 |
| 401 | 13,544 of 301,024 | 20,686 | 2,701 of 61,024 | 4,349 | 2,525 |
| 402 | 13,280 of 301,024 | 20,579 | 2,812 of 61,024 | 4,481 | 2,636 |
| 403 | 13,662 of 301,024 | 20,887 | 2,854 of 61,024 | 4,586 | 2,676 |
| 404 | 13,574 of 301,024 | 20,835 | 2,791 of 61,024 | 4,424 | 2,615 |
| 405 | 13,773 of 301,024 | 21,126 | 2,829 of 61,024 | 4,550 | 2,653 |

A solved chain gives each target of its test, so it gives the count in each of these new
states. 10,011 to 10,216 of the 61,024 states of a test are states of its lesson, and 176
to 179 of them are states in which the count removes more. The 1,024 states that are made
for one cause are in a lesson and in its test, and the count removes more in 176 of them.

A lesson has each of the 288 answers in its count. The count of a test has the answers of
the puzzles of the test, 198 to 214 different ones. The facts of the lesson of a line of
`harder.py` are those of the line of the chain `writes` of each run of its seed (`ruled`),
and its `seen` is the `test_seen` of that line.

### The cost and the steps of the earlier experiments

The group `earlier` has 8 spare units and no bar. 0 of 6 runs solve the chain `writes`:
each of the 48 trainings had 279,220 to 289,863 wrong states after the rounding of the
output weights. 32 of the 48 had no wrong state before the first rounding, and 16 had 1 to
1,369. The two other chains of these runs are solved. With no solved chain `writes`, a run
has no learned model.

### A model with no spare unit

The group `pool0` has no bar. 0 of 2 runs solve the chain `writes`. 5 of the 16 trainings
gave whole numbers with no wrong state of the lesson: 3 with the seed 400 and 2 with the
seed 401. These whole numbers have more inner neurons in use than the 192 places of the
model, so the chain trained again. A log does not say how many they have in use. The 11
other trainings had 145,381 to 270,411 wrong states after the rounding of the output
weights. The two other chains of these runs are solved, and a run has no learned model.

### A lesson of 81 cells: a count, and no training

The group `full` came after the plan. In the lesson of the seed 400 at 81 cells, the
count removes 652,555 candidates that the two sentences leave, in 160,343 of 1,065,888
states. 3,888 of these states are among the 165,888 that are made for one cause, and
156,455 are among the 900,000 other states of the lesson. Of these, 300,000 are random
states of the puzzles of the lesson, and 600,000 are states with few candidates, which
no puzzle goes into (`inner.sudoku_few`). The log does not count the two kinds apart.
`less` is 0. The count of this lesson has 8,000 answers. In the draws of `../targets_at_once`
(section 6), the table of the pairs of candidates that no answer has together changes
last after 900 to 1,350 answers.

The log has a line for the test of this lesson too. This text does not use it: its count
has the 400 answers of the puzzles of the test, fewer than these 900.

## 4. What the runs show, and what they do not

- **They show** that a training gives the chain `writes` a rule that no hand-written
  sentence states, at 16 cells. The target is a count of the answers of puzzles, one cause
  at a time. The learned whole numbers give the count in each state of the lesson and of
  its test, also in the states where the two sentences remove less.
- **12 runs are not 12 lessons.** The two runs of a seed have the same lesson and the
  same puzzles. They differ in the places of the model, and so in the first weights. The
  lessons and puzzles of two seeds are other draws.
- **No new answers.** A lesson has each of the 288 answers of the small Sudoku. So the
  runs do not say that a count from a part of the answers gives a rule for the other
  answers. At 81 cells a lesson has 8,000 answers, a small part of all.
- **The states of a test are in part those of its lesson**: 10,011 to 10,216 of 61,024.
  The 1,024 states that are made for one cause are in both. Of the states of a test in
  which the count removes more, 2,525 to 2,753 are new, and 176 to 179 are not.
- **No run at 81 cells.** The count of the group `full` says that the stronger rule has
  work there: in 17% of the states of a lesson that are not made for one cause, against
  4.4% to 4.5% at 16 cells. These states are of two kinds: random states of the puzzles,
  and states with few candidates, which no puzzle goes into. 300,000 of 900,000 are
  random states at 81 cells, and 200,000 of 300,000 at 16 cells. No log counts the two
  kinds apart. So the two shares are no exact comparison, and neither is a share of the
  states of puzzles. The count does not say that a training finds the rule at 81 cells,
  or how many spare units it needs.
- **The rounding fails often.** 9 of 21 trainings stop after the rounding of the output
  weights, though each had no wrong state before its first rounding. The runs do not say
  why. In the pilot, a failed training had neurons that do one work in parts.
- **What the 64 neurons more are.** The logs of the runs do not keep the weights. In one
  solved pilot training (seed 29, 8 spare units), 192 inner neurons have the form of the
  hand-written rule: they read the 4 places of a digit in a row, a column or a box, one
  with the weight 1 and three with -1. 64 more read 6 candidates of one digit. An
  example: the neuron reads the 1 of row 1 in columns 1 and 2 with the weight -4, and the
  1 of row 1 in columns 3 and 4 and of row 2 in columns 1 and 2 with the weight 1. It is
  on if the 1 has no place left in row 1, columns 1 and 2. Then the 1 of row 1 is in the
  top right box, and the 1 of the top left box is in row 2: the neuron removes the 1 of
  row 2 in columns 3 and 4. This is the rule "locked candidates". No log of the runs says
  that their neurons have this form: they have the same count in use, 256, in 11 of 12
  runs.
- **How many spare units.** A solved chain has 64 or 68 inner neurons more in use than
  the 192 of the hand-written model. 8 spare units are 128 places more. No run has a
  number of spare units between 0 and 8.
- **The search.** The puzzles of these runs need no guess with the hand-written rule, so
  the stronger rule can save no guess here. It saves no round either: the two sentences
  save the same rounds (section 3). No run has puzzles that need guesses.

## 5. Against the two limits

**Limit 1: a teacher gives the targets.** Before this experiment, two hand-written
sentences were left in the targets of the three rule chains of Sudoku
(`../targets_at_once`, section 5). In these runs, no sentence is in a target: the targets
of `writes` and `naked` are counts of answers, and the target of `conflict` is a mark and
a count. This holds at 16 cells only. By hand in the target of `writes`, still:

- the form of the count: one cause at a time, and a number of times in the place of "yes
  or no";
- the states of a lesson and their written candidates, the clues and a guess: a
  hand-written program draws them. The random states come from puzzles and their
  answers. The states with few candidates come from no puzzle (`inner.sudoku_few`), and
  the clues and the guess of a state do not depend on its candidates (`answers.marks`);
- the 1,024 states that are made for one cause each.

**Limit 2: the layout is chosen by hand.** This experiment adds choices by hand, and takes
none away:

- the spare units of the model, 8 or 16: with none, 0 of 2 runs solve the chain;
- the cost of the weights and the steps of the chain `writes`, which a pilot chose: with
  the earlier ones, 0 of 6 runs solve the chain;
- the way to count a cause, which the pilot chose too.

The blocks of the chain and what they read are those of the earlier experiments
(`../targets_at_once`).

## 6. The files

- `runs.sh`: the commands of the runs, by group. `run.sh` writes the log of one run.
- `logs/`: the log of each run. `notes/`: the steps of each training.
- `harder.py`: the states in which the count removes more than the two sentences.
- `cost_and_steps.py`: a training with another cost of the weights and other steps.
- `../never_both/learn.py`: the training script, with the arguments `ruled` and `pool`.
- `sentences.ruled_times` and `inner._ruled_states`: the count and its lesson.
- `tests/test_removal_from_count.py`: the tests of the count, of the lesson and of the
  scripts. `tests/test_removal_from_count_logs.py`: the tests of the logs and of this text,
  and the puzzles of the runs again with two rules of whole numbers.
