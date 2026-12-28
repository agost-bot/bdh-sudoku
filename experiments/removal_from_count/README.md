# The removal of candidates from a count of the answers

The model removes candidates with a rule that players of Sudoku call "singles". The
experiment `../targets_at_once` left two hand-written sentences in the target of this part
of the model. This experiment puts a count of the answers in their place, at the small
size of 16 cells. The count removes more than the two sentences: it also has a rule that
players call "locked candidates". The question: does a training give the model this rule
from puzzles and their answers, with no hand-written sentence in its target? Section 1 has
the words of this text.

**Short result**

The runs are not done. This text is the plan and its bars (section 2), from before the
first note of a run.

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

## 3. The results

The runs are not done.

## 4. The files

- `runs.sh`: the commands of the runs, by group. `run.sh` writes the log of one run.
- `harder.py`: the states in which the count removes more than the two sentences.
- `cost_and_steps.py`: a training with another cost of the weights and other steps.
- `../never_both/learn.py`: the training script, with the arguments `ruled` and `pool`.
- `sentences.ruled_times` and `inner._ruled_states`: the count and its lesson.
- `tests/test_removal_from_count.py`: the tests.
