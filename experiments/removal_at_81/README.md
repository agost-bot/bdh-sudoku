# The removal of candidates from a count, at 81 cells

The experiment `../removal_from_count` trained the part of the model that removes
candidates from a count of the answers, at the small size of 16 cells. No hand-written
sentence is in the target of that training, and the count has a rule that players of
Sudoku call "locked candidates". This experiment does the same training at 81 cells, the
size of a Sudoku. The question: does the training give the model this rule at 81 cells,
in whole-number weights that are right in states that its lesson does not have? Section 1
has the words of this text.

**Short result**

The runs of the plan have not run. This text has the plan and its bars (section 2), which
are committed before the first note of a run.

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
  `returns=8` a state of the list comes back 8 times in the mean, and the places that are
  left go to states of the whole lesson. The reason is the count above of the first run:
  a short list comes before a check with more than 10% wrong states. No trial tests this
  reason. The first 40,000 steps of a training have no cost of the size of the weights,
  and the first run had its cycle after them. The runs of this plan are the test.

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
- The cycle of the first run of this text did not come back. The wrong states rose with
  the cost of the size of the weights in its place. The last check with no wrong state
  was at the step 40,500, where the cost was an eighth of its whole size. The 10 checks from
  the step 42,750 to the stop had 12,290 to 24,374 wrong states, at 0.19 to 0.25 of the
  cost.

So the limit `returns=8` ends the cycle, and it does not keep the rule against a cost of
this size. The cost of 1e-3 is that of 16 cells. The earlier training of the chain at 81
cells, with the two sentences as its target (`../targets_at_once`, the seed 200), had a
cost of 1e-4 and no limit for the list of mistakes. From its step 20,750, with its whole
cost, no check of it had a wrong state, and the chain was solved. A reading of these two
facts, which no run has tested: the same cost is larger at 81 cells against the error of
the examples than at 16 cells.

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
  the lesson does not have (`harder`, with no training). The seed 400 has 20,956 such
  states and the seed 401 has 20,970. A solved chain gives the count in each state of
  its test, so it removes these candidates there;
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
if their outputs are more than 600,000,000 numbers: the result is the same. The chain of
a lesson with the count (`inner.RULED_WRITES`) does not change. The layout is chosen by
hand as at 16 cells, and two options more are chosen by hand now.

## 3. The results

No run meets the first bar: at 81 cells no training of these runs gave the chain `writes`
whole-number weights that are right.

| Run | Options of `writes` | The chain `writes` | `conflict`, `naked` | Learned model |
| --- | --- | --- | --- | --- |
| `run_400` | `returns=8 rate=0.005` | stopped by hand at the step 45,000 | not run | none |
| `cost_400` | `cost=1e-4 rate=0.005` | not solved: the rounding of the output weights fails | solved | none |

**The run `run_400`** is in section 2, after the first run.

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
  303,530 states. No weight is free after this step, so the training ends there. The run
  has one training of `writes`: the chain is not solved, and it has no test.
- **The other chains.** `conflict` and `naked` are solved, each by its first training: no
  wrong state in the lesson and in the test of each (the second bar).
- **The learned model.** With no solved chain `writes` the run has no learned model, so
  the third bar has no measure. The hand-written model gives the answer of each of the
  500 puzzles, with a mean of 1.67 guesses.
- **The time.** The training of `writes` took 2 hours 18 minutes.

## 4. The files

- `training_options.py`: the training script with other options of the chain `writes`.
- `run.sh`, `runs.sh`: the commands of the runs. A log has its command in its first line.
- `logs/`, `notes/`: the logs and the notes of the runs.
