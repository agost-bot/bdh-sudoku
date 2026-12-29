# The removal of candidates from a count, at 81 cells

The experiment `../removal_from_count` trained the part of the model that removes
candidates from a count of the answers, at the small size of 16 cells. No hand-written
sentence is in the target of that training, and the count has a rule that players of
Sudoku call "locked candidates". This experiment does the same training at 81 cells, the
size of a Sudoku. The question: does the training give the model this rule at 81 cells,
in whole-number weights that are right in states that its lesson does not have? Section 1
has the words of this text.

**Short result**

One training at 81 cells gives the chain `writes` the rule of the count in whole-number
weights, and three more with other seeds give it too. The first is the run `plain_400`:
the seed 400 and the settings of 16 cells. It meets the three bars of section 2.

- Its whole-number weights give each target of the 765,888 states of its lesson and of the
  285,888 states of its test. 113,385 states of the test are not in the lesson. In 20,956
  of them the count removes more than the two sentences.
- The learned model gives the answer of each of its 500 puzzles, with a mean of 1.12
  guesses. The hand-written model has a mean of 1.67 guesses on these puzzles.
- **Three more seeds.** The runs `plain_401`, `plain_402` and `plain_403` came after it,
  with its settings and with the seeds 401, 402 and 403. Each of the three runs meets the
  three bars. The seed 400 chose the settings, and these three seeds chose nothing
  (section 4).
- The first run with these settings stopped for the memory of the graphics card. The code
  of this branch reads the first step of the rounding in parts.
- Two runs with other options do not meet the bars. One was stopped by hand. One has a
  tenth of the cost of the weights: its whole-number output weights are wrong in 303,530
  states.
- Four trainings do not give a rate. How often a training at 81 cells gives right whole
  numbers is not measured: if a training gave them half the time, three of three would
  come in 1 of 8 cases.

Section 2 has the plan and its bars in the order of the runs. A review after the runs
corrected three sentences of it: where the cost starts, and what the run `run_400` shows
of the cycle. Section 3 has the results of the runs with the seed 400. Section 4 has the
three runs with other seeds.

## 1. The words

The words of `../removal_from_count` (its section 1) are the words of this text: a chain,
a cause, the count of the removal, a spare unit, a lesson and its test, the rounding to
whole numbers, a solved chain. These are new:

- **A check.** Every 250 steps, a training counts the states of its lesson in which its
  weights give a wrong target. A line of the notes of a run has this number (`mistakes`).
- **The list of mistakes.** The wrong states of the last check. Half of the 4,096 places
  of a batch of a training go to states that are drawn from this list, if it is not
  empty. The other half goes to states that are drawn from the whole lesson.
- **A jump.** A check with more than 10% of the states of the lesson wrong, when one of
  the two checks before it had fewer than 1,000 wrong states. Jumps that are 500 steps
  apart or less are one jump.
- **The main part of a training.** Its first 120,000 steps (`grow`). The cost of the
  size of the weights starts at the step 36,000 and is whole from the step 72,000. At the
  step 72,000, a training with more than 10% of the states wrong stops. The rounding to
  whole numbers comes after the main part.
- **The calm part.** The 2,000 steps after the main part (`calm`), with the whole cost
  and with smaller steps.
- **The settings of 16 cells.** The chain `writes` of a lesson with the count as the code
  has it (`inner.RULED_WRITES`): a cost of 1e-3, 120,000 steps of the main part, and each
  other option of the training and of the rounding as `inner.learn` and `inner.SHARED`
  have it. The lesson and the model are not those of the runs at 16 cells. A run of this
  text has 15,000 puzzles and 24 spare units. It has no answers more for the count (the
  argument `together` of those runs), and it has one training of the chain, where those
  runs had up to 8.
- **The stages of the rounding.** The chain `writes` has inner neurons, and neurons with
  a target. Its rounding has two stages: the first for the weights of the inner neurons,
  the second for the output weights, which go from the inner neurons to the neurons with
  a target. A stage has 5,000 steps with no cost, in which a pull moves its weights to
  whole numbers (`harden`). Then its weights become whole numbers and stay (`round`). If
  a state is wrong then and weights are still free, 5,000 more steps repair the other
  weights (`adapt`). A training with more than 10% of the states wrong after a stage
  stops.

## 2. The plan and its bars

**The first run, with the settings of 16 cells.** One training of the chain `writes` at
81 cells had the code and the settings of `../removal_from_count`: the seed 400, a model
with 24 spare units, and a lesson of 15,000 puzzles with 765,888 states. It gave no
result:

- 10 of the 479 checks of the main part had no wrong state, the last of them at the step
  60,000. Each check after it had 267 to 172,809 wrong states.
- The first 40,000 steps had 8 jumps.
- From the step 60,000 on, 27 checks had fewer than 3,000 wrong states. 25 of them had a
  check with more than 10% wrong states right after them.
- The first step of the rounding then needed more memory than the graphics card has
  (16 GiB). The run has no whole-number weights and no test.

**The pilot, and what it chose.** Three scratch trials with the seed 400 and the lesson
of the first run, each with one training of `writes` and one or two changed options. Their
logs and the log of the first run are not in this folder: they are from scratch programs.
A trial ran its first steps only: the table has how many.

| Run | Options | Steps | Checks under 1,000 wrong | Checks with 0 wrong | Jumps |
| --- | --- | --- | --- | --- | --- |
| the first run | none | 40,000 of 120,000 | 25 of 160 | 9 | 8 |
| trial a | `returns=8` | 18,750 | 7 of 75 | 0 | 2 |
| trial b | `rate=0.005` | 40,000 | 86 of 160 | 53 | 3 |
| trial e | `returns=8 eps=1e-3` | 25,750 | 17 of 103 | 0 | 2 |

The trials a and e were stopped by hand after their second jump. Trial e had more than
300,000 wrong states at each check from the step 19,000 to its end. In its first 18,750
steps the first run had 3 jumps, and trial b had none. The pilot chose two options by
hand, for two things that the first run shows:

- **`rate=0.005`, half the size of a step.** The option makes the steps of each part of
  a training half as large: the main part, and the pull to whole numbers of the rounding
  too. Trial b is the one trial with more checks at 0 wrong states than the first run. It
  does not end the jumps: it had 3.
- **`returns=8`, a limit for the list of mistakes.** A state of the list comes back in
  the batches up to the next check. With a list of 627 states, each state comes back
  about 800 times: half of the 250 batches, 512,000 places, go to 627 states. With
  `returns=8` the list has 8 places for each of its states in the mean, and the places
  that are left go to draws from the whole lesson. Such a draw can be a state of the list
  too. The reason is the count above of the first run: a short list comes before a check
  with more than 10% wrong states. No trial tests this reason. The cost of the size of
  the weights starts at the step 36,000, and the first run had its cycle from the step
  60,000 on, which no trial reaches. The runs of this plan are the test.

The option `eps=1e-3` of trial e is not in the runs.

**The runs.** Two runs of `training_options.py`, which runs `../never_both/learn.py` with
the count of the removal (`ruled=1`) and with the two options for the chain `writes`.
The first run has the seed 400 and the second the seed 401. The seed 400 is the seed of
the pilot: it chose the options. The seed 401 is in no run of the pilot and in no earlier
training at 81 cells. The runs at 16 cells of `../removal_from_count` had it: a seed gives
other puzzles at another size. Each run has one training of `writes` (`tries=1`): at 16
cells a chain had up to 8, and 9 of 21 trainings failed at the rounding. A run has the
three chains `writes`, `conflict` and `naked` and the three targets of
`../targets_at_once` (`marks=1 forced=1`), as the runs at 16 cells. `runs.sh` has the
commands.

**The bars**, for each run:

1. The chain `writes` is solved by its one training: its whole-number weights give each
   target of the 765,888 states of its lesson and of the 285,888 states of its test.
2. The chains `conflict` and `naked` are solved.
3. The learned model gives the answer of each of its 500 puzzles.

A run that does not meet a bar is in the results as it is. If the first run fails before
its rounding, the second run can get other options: this text then says so, with the
reason, before the second run starts.

**After the first run.** The run `run_400` (the seed 400, `returns=8 rate=0.005`) was
stopped by hand at its step 45,000. Its log and its notes are in this folder as they are.

- Up to the step 40,000, 68 of its 160 checks had no wrong state, and it had 5 jumps.
  After the first jump, at the step 9,250, 15 checks had more than 1,000 wrong states.
  After each of the other four, one or two had.
- The wrong states rose with the cost of the size of the weights. The run did not reach
  the step 60,000, from which the first run had its cycle. The last check with no wrong
  state was at the step 40,500, where the cost was an eighth of its whole size. The 10
  checks from the step 42,750 to the stop had 12,290 to 24,374 wrong states, at 0.19 to
  0.25 of the cost.

So the two options do not keep the rule against a cost of this size. The run does not show
what the limit `returns=8` does to the cycle: it has half the rate too, and it stopped
before the step 60,000. The cost of 1e-3 is that of 16 cells. The earlier training of the
chain at 81 cells, with the two sentences as its target (`../targets_at_once`, the seed
200), had a cost of 1e-4 and no limit for the list of mistakes. From its step 20,750, with
its whole cost, no check of it had a wrong state, and the chain was solved. A reading of
these two facts, which no run has tested: the same cost is larger at 81 cells against the
error of the examples than at 16 cells.

The second run is `cost_400` of `runs.sh`: the seed 400, `cost=1e-4 rate=0.005`, no limit
`returns`, and one training of `writes`. The bars are the same. If it meets its bars, a
run with the seed 401 and its options follows. The run `run_401` of the first plan does
not run.

**After the second run.** The run `cost_400` did not solve the chain: the rounding of its
output weights failed (section 3). Two counts at 16 cells came before a third run. A
training takes minutes there.

- The logs of `../removal_from_count` have the cost of 1e-3. With 8 spare units, the first
  training of a run gave right whole numbers in 1 of 6 runs. With 16 spare units, it did
  in 5 of 6 runs. Each other first training failed in the rounding of the output weights.
- A second pilot had trainings at 16 cells on the card with `rate=0.005`, one for each
  seed. Its programs are scratch programs, and its logs are not in this folder.

| Cost | Other option | Spare units | Seeds | Right whole numbers |
| --- | --- | --- | --- | --- |
| 1e-4 | none | 8 | 400 to 405 | 0 of 6 |
| 1e-4 | none | 16 | 400 to 403 | 0 of 4 |
| 1e-4 | `harden=20000` | 16 | 400, 401 | 0 of 2 |
| 1e-4 | `rest=0.1` | 8 | 400, 401 | 0 of 2 |
| 3e-4 | none | 16 | 400 | 0 of 1 |
| 1e-3 | none | 8 | 400 | 0 of 1 |
| 1e-3 | none | 16 | 400 to 402 | 3 of 3 |

The two trainings with `rest=0.1` had more than 10% wrong states at the check of the
step 72,000. Each other training with no right whole numbers failed in the rounding of
the output weights, as `cost_400`. `harden=20000` gives a stage of the rounding four
times its steps, and `rest=0.1` makes inner neurons rest in a tenth of the examples.

With these seeds, a training at 16 cells with the cost of 1e-4 does not round, and one
with the cost of 1e-3 and 16 spare units does. Half the rate does not stop the rounding.
At 81 cells the wrong states of `run_400` rose with the cost of 1e-3, and the cost of
`cost_400` is too low for the rounding. No run at 81 cells has shown the rounding after a
main part with the cost of 1e-3. The first run of this text stopped before it: the first
step of the rounding needed more memory than the card has, and the code of this branch
reads that step in parts.

The third run is `plain_400` of `runs.sh`: the seed 400, the settings of 16 cells with no
other option, and one training of `writes`. These are the settings of the first run of
this text. The bars are the same.

**With no bar**, the results also have:

- the states of a test in which the count removes more than the two sentences, and which
  the lesson does not have (`harder`, with no training). The seeds 400 to 403 have
  20,956, 20,970, 20,938 and 21,040 such states. A solved chain gives the count in each
  state of its test, so it removes these candidates there;
- the wrong states at the checks of the main part, and the jumps;
- the time of a run.

**What a pass says, and what it does not.** A pass of a run says that one training gave
the model the rule of the count at 81 cells, in whole numbers, from puzzles and their
answers: the two sentences, and the cases of locked candidates in the states of its test.
It does not say how often a training does this: the plan has two trainings, and one of
them has the seed that chose the options. The count of a test has the 3,000 answers of
its puzzles, and the count of a lesson has 15,000. If the count of 3,000 answers removes
a candidate that the count of 15,000 leaves, a chain that has the rule of its lesson is
wrong in that state of the test. Such a state can make a right chain fail the bar. It
cannot make a wrong chain pass.

**What changes in the code.** `inner.learn` has the new option `returns`, which is off if
it is not given. The first step of the rounding reads the examples of the units in parts
if their outputs are more than 600,000,000 numbers. The parts give the numbers of the
whole table up to the rounding of the sums of numbers of 4 bytes. An output at the edge
of a share of the rule of the units (15% of the largest output of a neuron) can thus
fall on the other side. A test has the same units from the parts as from the whole
table, for its inputs. The chain of
a lesson with the count (`inner.RULED_WRITES`) does not change. The layout is chosen by
hand as at 16 cells. The run that meets the bars has no option that the runs at 16 cells
do not have. Its 24 spare units are chosen by hand for this size. The script
`training_options.py` has the options of the two other runs.

## 3. The results

The third run meets the three bars. The first two runs do not.

| Run | Options of `writes` | The chain `writes` | `conflict`, `naked` | Learned model |
| --- | --- | --- | --- | --- |
| `run_400` | `returns=8 rate=0.005` | stopped by hand at the step 45,000 | not run | none |
| `cost_400` | `cost=1e-4 rate=0.005` | not solved: the rounding of the output weights fails | solved | none |
| `plain_400` | none | solved by its one training | solved | 500 of 500 answers |

**The run `run_400`** is in section 2, after the first run.

**The run `plain_400`.** Its one training of `writes` has the settings of 16 cells.

- **The main part.** 10 of its 479 checks had no wrong state, the last of them at the step
  60,000, and it had 22 jumps. Of the 239 checks after the step 60,000, 98 had more than
  10% wrong states.
- **The calm part.** Its 8 checks had 5,506 to 156,484 wrong states.
- **The rounding of the inner neurons.** The first check of its 5,000 steps had 10,817
  wrong states, and the 19 others had none. The whole-number weights of the inner neurons
  then had no wrong state.
- **The rounding of the output weights.** Each of the 20 checks of its 5,000 steps had no
  wrong state. The whole-number weights then had no wrong state in the 765,888 states of
  the lesson (the first bar, the lesson).
- **The test.** No state of the 285,888 states of the test is wrong (the first bar, the
  test). 172,503 of them are in the lesson, and 113,385 are not. In 20,956 of the states
  that are not in the lesson, the count removes more than the two sentences
  (`harder_400`).
- **The other chains.** `conflict` and `naked` are solved, each by its first training (the
  second bar).
- **The learned model.** It gives the answer of each of the 500 puzzles (the third bar),
  with a mean of 1.12 guesses and 272.6 rounds. The hand-written model, with the two
  sentences, has a mean of 1.67 guesses and 309.76 rounds on these puzzles.
- **The model.** 3,159 of the 4,131 places of the inner neurons of `writes` are in use.
- **The time.** The training of `writes` took 2 hours 21 minutes.

**The run `cost_400`.** Its one training of `writes` ran to its end.

- **The main part.** It had 5 jumps, the last at the step 53,750. From the step 36,250 to
  the step 70,500 the cost grew to 0.96 of its whole size, and 127 of the 138 checks had
  no wrong state. Of the 197 checks after them, up to the end of the main part at the
  step 120,000, none had no wrong state: they had 1 to 15,322 wrong states, and 150 of
  them had fewer than 1,000.
- **The calm part.** Its 8 checks had 36 to 10,339 wrong states.
- **The rounding of the inner neurons.** In the 5,000 steps before it, 16 of 20 checks had
  no wrong state, and the others had 5 at the most. The whole-number weights of the inner
  neurons then had no wrong state in the 765,888 states of the lesson.
- **The rounding of the output weights.** In the 5,000 steps before it, 19 of 20 checks
  had no wrong state, and one had 7,428. The whole-number weights then were wrong in
  303,530 states, 40% of the lesson, and the training stopped. The run has one training
  of `writes`: the chain is not solved, and it has no test.
- **The other chains.** `conflict` and `naked` are solved, each by its first training: no
  wrong state in the lesson and in the test of each (the second bar).
- **The learned model.** With no solved chain `writes` the run has no learned model, so
  the third bar has no measure. The hand-written model gives the answer of each of the
  500 puzzles, with a mean of 1.67 guesses.
- **The time.** The training of `writes` took 2 hours 18 minutes.

**The second pilot, after the start of the third run.** Five more trainings of the second
pilot of section 2 ended after the third run started: 16 cells, 16 spare units,
`rate=0.005`, one training for each seed.

| Cost | Other option | Seeds | Right whole numbers |
| --- | --- | --- | --- |
| 1e-4 | `pull=10` | 400, 401 | 0 of 2 |
| 3e-4 | none | 401 | 0 of 1 |
| 5e-4 | none | 400, 401 | 0 of 2 |

Each failed in the rounding of the output weights. `pull=10` makes the pull to whole
numbers ten times as strong. With the table of section 2, the second pilot has 24
trainings: 0 of the 20 with a cost of 5e-4 or less gave right whole numbers, and 3 of the
4 with the cost of 1e-3 did.

**What the runs show, and what they do not.**

- **The first run of this text stopped for the memory of the card, and for nothing else
  that a run shows.** `plain_400` has its seed and its settings, and the reading in parts.
  The sentences of section 2 on the main part of the first run are true of the notes of
  `plain_400`.
- **The wrong states of the main part did not stop the rounding.** In the main part and
  in the calm part the cost of the weights is on, and 98 of the 239 checks after the step
  60,000 had more than 10% wrong states. In the two stages of the rounding the cost is
  off, and 39 of their 40 checks had no wrong state. The pilot of section 2 took the
  jumps and the cycle of the first run for what a run needs to end. It was wrong: the
  run that meets the bars has no option of that pilot.
- **A lower cost is not a way to this result.** `cost_400` kept its fit and did not round,
  and no training of the second pilot with a cost of 5e-4 or less rounded.
- **One training is not a rate.** The result of this section is one training with the
  seed 400, which is the seed of each run of this section and of each pilot of this text.
  At 16 cells, 9 of the 21 trainings of `../removal_from_count` did not give right whole
  numbers. A training at 81 cells takes 2 hours 21 minutes. Section 4 has three more
  trainings with these settings.

## 4. The runs with three other seeds

The run `plain_400` has the seed that chose its settings. Three runs came after it:
`plain_401`, `plain_402` and `plain_403` of `runs.sh`, with the seeds 401, 402 and 403.

- **What was fixed before the runs.** Each run has the settings of `plain_400` and one
  training of `writes`. The three ran one after the other from one copy of the code, with
  no change between them. The bars are those of section 2. A run that does not meet a bar
  is in the results as it is.
- **What these seeds chose.** Nothing. The settings are those of `plain_400`, and each run
  and each trial at 81 cells of sections 2 and 3 has the seed 400. In this folder, the
  counts `harder` of the three seeds have no training, and no setting came from them. The
  second pilot of section 2 had the seeds at 16 cells: a seed gives other puzzles at
  another size.
- **The logs of the other folders.** In the other folders of this repository, each log
  that names one of the three seeds is a log of the small size. A test searches the logs.
  It reads the word `seed` or `seeds` with its numbers, the seed of a layout
  (`layout=133:20`), and the number of seeds of the two scripts that take one
  (`other_regions/layouts.py`, `spare_places/fit.py`: the seeds 0 to N - 1). It does not
  find a seed in another form.
- **The result.** Each of the three runs meets the three bars.

The two tables have the run `plain_400` too, for the comparison.

### The training of `writes` in each run

A check has the wrong states of the 765,888 states of a lesson. The two stages of the
rounding have 40 checks before their weights become whole numbers: 20 for the inner
neurons, then 20 for the output weights. A repair is the 5,000 more steps of section 1
(`adapt`), after whole-number weights that are wrong in a state.

| Run | Checks of the main part with no wrong state | The last of them, at the step | Jumps | Checks after the step 60,000 with more than 10% wrong states | Wrong states at a check of the calm part | Checks of the rounding with a wrong state, and their wrong states | Wrong states of the whole-number weights of the inner neurons | Repair | Places in use | Time of the training |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `plain_400` | 10 of 479 | 60,000 | 22 | 98 of 239 | 5,506 to 156,484 | 1 of 40: 10,817 | 0 | none | 3,159 of 4,131 | 2 hours 21 minutes |
| `plain_401` | 18 of 479 | 40,250 | 22 | 102 of 239 | 1,174 to 115,683 | 1 of 40: 20,129 | 0 | none | 3,168 of 4,131 | 2 hours 21 minutes |
| `plain_402` | 5 of 479 | 20,750 | 11 | 108 of 239 | 5,252 to 155,520 | 2 of 40: 4,868 and 28 | 3 | 5,000 steps | 3,177 of 4,131 | 2 hours 26 minutes |
| `plain_403` | 14 of 479 | 25,500 | 16 | 103 of 239 | 4,927 to 171,512 | 1 of 40: 23,412 | 0 | none | 3,159 of 4,131 | 2 hours 21 minutes |

- **With the cost of the weights on.** In each of the four runs, 98 to 108 of the 239
  checks after the step 60,000 had more than 10% wrong states.
- **With the cost off.** In each of the four runs, 38 or 39 of the 40 checks of the two
  stages of the rounding had no wrong state. The first check of the rounding had 4,868 to
  23,412 wrong states.
- **The repair.** The whole-number weights of the inner neurons of `plain_402` were wrong
  in 3 states of its lesson. The 5,000 steps of the repair came then, and each of their
  checks after the first had no wrong state. The three other runs had no repair.

### The three bars in each run

| Run | Wrong states, lesson | Wrong states, test | States of the test that are not in the lesson | Of them, the count removes more | `conflict`, `naked` | Answers of the learned model | Guesses, learned | Guesses, hand-written | Rounds, learned | Rounds, hand-written |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `plain_400` | 0 of 765,888 | 0 of 285,888 | 113,385 | 20,956 | solved | 500 of 500 | 1.12 | 1.67 | 272.6 | 309.76 |
| `plain_401` | 0 of 765,888 | 0 of 285,888 | 113,369 | 20,970 | solved | 500 of 500 | 1.1 | 1.58 | 272.37 | 303.98 |
| `plain_402` | 0 of 765,888 | 0 of 285,888 | 113,569 | 20,938 | solved | 500 of 500 | 1.06 | 1.53 | 266.71 | 297.14 |
| `plain_403` | 0 of 765,888 | 0 of 285,888 | 113,335 | 21,040 | solved | 500 of 500 | 1.22 | 1.77 | 276.37 | 313.64 |

The guesses and the rounds are means of the 500 puzzles of a run. The hand-written model
has the two sentences.

- **The rule in new states.** In 20,938 to 21,040 states of a test that are not in the
  lesson, the count removes more than the two sentences, and the whole-number weights give
  each target there.
- **The learned models.** The learned models have a mean of 1.06 to 1.22 guesses, and the
  hand-written model has a mean of 1.53 to 1.77 on the same puzzles. Each learned model
  has fewer guesses and fewer rounds in the mean than the hand-written model on its
  puzzles.

### What the four runs show, and what they do not

- **The result of `plain_400` is not from its seed alone.** Three seeds that chose
  nothing give right whole numbers with the same settings.
- **Four trainings do not give a rate.** If a training gave right whole numbers half the
  time, three of three would come in 1 of 8 cases. The runs do not show that each
  training at 81 cells gives them.
- **The layout is by hand, as before.** The settings of 16 cells and the 24 spare units
  are chosen by hand. The three runs change nothing of this.

## 5. The files

- `training_options.py`: the training script with other options of the chain `writes`.
- `run.sh`, `runs.sh`: the commands of the runs. A log has its command in its first line.
- `logs/`, `notes/`: the logs and the notes of the runs.
