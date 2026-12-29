# Spare places: regions whose answers give more sets than the model has rules

The model of Sudoku has one place for each rule of Sudoku, and no place more.
`experiments/other_regions` gave the trainings a fourth task, a Sudoku with other regions,
and found this as its limit: the answers of most layouts of regions give more sets than
their rules name, the model has no places for them, and so the regions of that task were
chosen by hand to fit the model. This experiment gives the model spare places, changes the
training so that it can use them, and counts how many layouts fit then.

**The short result.** Section 1 has the words. In short: a **layout** is a way to cut the grid into
regions, a **unit** is a set of cells that holds each digit once in each answer, as a row does, and
a **chain** is a set of blocks of neurons that one training solves together. The model has three
rule chains for Sudoku: `conflict`, `naked` and `writes`.

- **The pool.** The model gets places for the rule neurons of 5 units more than the rows, the
  columns and the boxes: 450 neurons at the full size of 9 by 9 cells, which read no neuron and
  which no neuron reads. A training can now leave places with no work. The model with a pool runs as
  the model with no pool.
- **The count: 102 of 1,050 layouts have the places, against 3.** Of 1,050 random layouts of regions
  of the full size, the answers of 3 give the sets of their rules and no more, and those of 99 give
  1 to 5 units more. 699 give a set of more than one digit, which no pool of this kind holds, 114
  give 6 to 24 units more, and 135 more sets than the search counts. The count reads 120 answers of
  a layout, so it can leave out a layout that fits, and for one it does (section 5): 102 is a floor.
- **The trainings of the full size: all three chains for 2 of 4 layouts,** with one seed each. The
  chains `conflict` and `naked` are solved for each of the 4 layouts. The chain `writes` is solved
  for 3:30 and 5:30, and not for 2:30 and 4:4, with one training each. For 3:30 and 5:30, each of
  the 4,000 runs of the learned model on other puzzles ends as the run of a hand-written model with
  the units of the layout, which no training read. The 4 layouts are the first of the count that fit
  the pool with units more.
- **The learned model has units that no rule names.** For the 2,000 puzzles of 3:30 with one answer
  it makes a mean of 55.36 guesses, and the hand-written model with the rules of the layout alone a
  mean of 216.49.
- **Where `writes` is not solved** (section 8). 2:30 and 4:4 have pairs of units that share 7 of
  their 9 cells, and 3:30 and 5:30 have none. At the start of the pull to whole numbers, rule
  neurons of cells that such a pair shares are missing, and each other rule neuron is there. That
  the shared cells are the reason is a guess: no change of the training tested it. 72 of the 99
  layouts that the pool adds have such a pair.
- **The small size, 4 by 4 cells: 60 of 60 chains are solved** for 10 layouts and 2 seeds, and each
  of 80,000 runs ends as the run of the model of the check. This is a weak check. None of these 10
  layouts needs a place of the pool (section 5): with the pool, what these trainings need is the
  change that a training can leave places with no work. And of the 6 layouts with units more, 4 are
  the small Sudoku with other names for its boxes (section 6).
- **Against the two limits of the project** (section 9). No teacher runs, as before. The regions of
  a task need not give exactly as many sets as the model has places. The layouts of the runs were
  still chosen to fit the pool, by the count. The size of the pool and the form of its places are
  new choices by hand, and each other choice of the layout is as before.

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas (SAT) by a search inside the model. A **chain** is a set of blocks of neurons that one
  training solves together. Its **inner** neurons have no target: the training finds what they say.
  A **place** is an inner neuron of the model that can take the work of one cause.
- A **lesson** is what a training of a chain gets: states of a search, and for each state the value
  that some neurons must give. Here a lesson comes from puzzles and their answers. The **teacher**
  is the rule function of a normal search program: no step here runs one.
- A **candidate** is a digit that a cell can still get. A **cause** is a set of candidates of which
  each answer has exactly one. The 4 candidates of a cell of the small grid are a cause, and so are
  the 4 places of a digit in a row. A search finds the causes in answers, with no knowledge of the
  rules (`answers.causes`).
- A **region** is a set of cells that holds each digit once, as a box of Sudoku does. A **layout**
  is a way to cut the grid into regions. The task is a Sudoku with the regions of a layout in the
  place of the boxes.
- A **unit** is a set of cells that holds each digit once in each answer: a row, a column, a region,
  or another such set that follows from them. A unit gives one cause for each digit: the places of
  the digit in the unit.
- The **side** is the number of the digits: 4 at the small size (16 cells) and 9 at the full size
  (81 cells).
- The **pool** is a number of spare units of the model: places for the rule neurons of this many
  units more than the rows, the columns and the boxes.

## 2. What the answers of a layout give

The rules of a layout name its causes: the cells, and each digit in each row, column and region. The
search for the causes reads answers only, and it finds each set of candidates of which each answer
has exactly one. That can be more sets than the rules name. There are two kinds of them.

- **More units.** At the small size, take the layout with the first row, the last row and two boxes
  in the middle as its regions: the cells 0 to 3, 12 to 15, (4, 5, 8, 9) and (6, 7, 10, 11). The
  columns 0 and 1 hold each digit twice. The region (4, 5, 8, 9) holds each once. So the other four
  cells of the two columns, (0, 1, 12, 13), hold each digit once: a unit that no rule names. The
  cells (2, 3, 14, 15) are a second one. The answers give 64 sets: the 56 different sets of the
  rules (a region that is a row gives no new set) and 8 more, one for each digit of the two units.
- **Sets of more than one digit.** Take the first two rows and the cells (8, 9, 10, 12) and (11, 13,
  14, 15) as the regions. The third row has the cells 8 to 11, and the third region has the cells 8,
  9, 10 and 12: so the cells 11 and 12 hold the same digit in each answer. Each way to split the
  digits in two then gives a set: the cell 11 has a digit of the one part, or the cell 12 has a
  digit of the other part. That is 14 sets, and the answers of this layout give 78: the 56 of its
  rules, 8 of two more units, and these 14. At the full size, 698 of the 699 layouts of the count
  with such sets gave 888 sets or more, against the 324 of the rules, and 1 gave 376. The count does
  not say how the sets of each of these layouts come.

## 3. The pool in the model

The hand-written model of Sudoku has two groups of rule neurons that this is about
(`circuit.rules`). A neuron of `no_place` says that a digit has no place left in a unit: one neuron
for each digit of each row, column and box. A neuron of `hidden_row`, `hidden_column` or
`hidden_box` says that a cell is the only place of a digit in its unit: one neuron for each cell,
digit and kind of unit. With `empty_cell` (a cell has no candidate left), these are the inner
neurons of two of the three rule chains:

| Inner neurons | Chain | Small, no pool | Small, pool 4 | Full, no pool | Full, pool 5 |
|---|---|---|---|---|---|
| `empty_cell` and `no_place` | `conflict` | 64 | 80 | 324 | 369 |
| `hidden_row`, `hidden_column`, `hidden_box` | `writes` | 192 | 256 | 2,187 | 2,592 |

`shared.build` has a new argument `pool`. A model with a pool of `pool` units has `pool` times
`side` neurons more at the end of `no_place`, and `pool` times `side` times `side` neurons more at
the end of `hidden_box`: 450 neurons more at the full size with a pool of 5. A neuron of the pool
has the gate that each neuron of Sudoku has, from the start neuron of the task, and no other weight:
it reads no neuron, and no neuron reads it. So the model runs as the model with no pool does: a test
compares the two on 40 puzzles of the small size, run by run. The third chain, `naked`, has no inner
neurons, and a pool does not change it.

The same function has a second new argument, `more`: a list of units. The model then has the
hand-written rules of these units too, in the first places of the pool. No training reads
such a model. It is the model of the check: what would be written by hand for a layout whose
answers give these units. A region that is a row or a column is one unit, and it gets its
rule neurons once: before this change, the model of such a layout had two neurons for one
rule, and the comparison with a learned rule would have said that the two differ.

## 4. A training with spare places

A training of a chain gives each cause some inner neurons, and the neurons of one cause read the
candidates of this cause only (`inner.py`). Before this change, a training needed a number of inner
neurons that is a whole number for each cause, and so exactly as many causes as the model has
places: the lesson of the four rows as regions, with 48 causes for 64 places, failed before a
training. Now a cause gets as many neurons of each group as the group has for each cause, and the
neurons that are left have no cause and get no weight (`inner.Sites.rest`). More causes than places
is a failure as before.

**What the change takes away.** With too few answers, a set of candidates has one candidate in each
answer by chance, and the search calls it a cause. Before, such a lesson failed unless the number of
its causes was that of the places. Now it trains if the causes fit the places. One guard is left: a
lesson checks its causes with other answers, a fifth as many as it has, and fails if one of them
does not fit a cause (`misfits` in a log, 0 in each run here). A set that holds by chance in these
answers too gets past it.

After a training, the learned neurons go to the places of the model, and those of the pool are
places as the others. Which place a learned neuron gets is not fixed, so two models with the same
rule can differ place by place. The comparison of a learned rule with a hand-written one is
therefore that of `experiments/other_regions`: the rule of a chain in a form with no places
(`train.rule_of`).

Nothing in a training says which causes are rules of the layout and which are the units more. The
lesson is that of `experiments/other_regions` with no change: puzzles of the layout and their
answers. A training gets these and the size of the pool, and nothing else of this folder.

## 5. How many layouts fit

`fit.py` takes the layouts and the answers of `../other_regions/layouts.py` and sorts each layout by
what its answers give. At the small size these are the 117 ways to cut the grid into 4 regions of
one piece, each with all of its answers. At the full size they are 1,050 layouts: for each of 150
seeds, a random walk from the boxes of Sudoku in which two regions trade a cell in each step, after
4, 6, 8, 10, 14, 20 and 30 trades, with 120 answers each. If the 120 answers leave a candidate out,
the count draws 480: the log of the same draws in `experiments/other_regions` says that this is so
for 2 layouts (`again`). So the layouts of the full size are 7 steps of each of 150 walks, and not
1,050 draws with nothing in common.

| What the answers give | Small: 117 layouts | Full: 1,050 layouts |
|---|---|---|
| No answer | 8 | 0 |
| The sets of the rules and no more | 3 | 3 |
| More units, no more than the pool has (4, 5) | 6 | 99 |
| More units than the pool has | 0 | 114 |
| A set of more than one digit | 72 | 699 |
| More sets than the limit of the search (2,000) | 28 | 135 |

- **Full size.** 3 layouts fit the model with no pool: Sudoku itself and two layouts with 5 boxes of
  Sudoku each. With the pool of 5 units, 102 fit: these 3 and 99 whose answers give 1 to 5 units
  more. 114 give 6 to 24 units more: a larger pool would have places for them, and a pool of 9 for
  97 of them. The number of the units more is, for the 213 layouts: 1: 3, 2: 14, 3: 9, 4: 43, 5: 30,
  6: 41, 7: 28, 8: 23, 9: 5, 10: 6, 11: 2, 12: 2, 13: 1, 14: 1, 16: 1, 18: 2, 24: 2.
- **What no pool of this kind holds.** 699 layouts of the full size, two of three, give a set of
  more than one digit. A rule neuron of `hidden_row`, `hidden_column` and `hidden_box` is for one
  digit, and so is the hand-written model of a unit: a set with two digits has no place there,
  whatever the size of the pool. The chain `conflict` can hold such a set (section 6), but 698 of
  these layouts give 888 sets or more, and its places with the pool are 369. 135 layouts more gave
  over 2,000 sets, which is where the search stops: this count does not say what kind their sets are
  of.
- **Small size.** 3 layouts give the sets of their rules: the boxes of Sudoku, the four rows and the
  four columns. 6 give 2 units more, as the example of section 2. These 6 have 64 sets, as many as
  the model with no pool has places for the chain `conflict`: a region that is a row or a column
  takes 8 sets away, and the 2 units bring 8. So for these layouts the places of the pool are not
  what a training needs. With the pool, a training of each of them leaves places with no work. With
  no pool, the lesson of these 6 fit the training before the change too, but the hand-written model
  has no place for their units, so there is no model to compare a learned rule with. The four rows
  and the four columns need a training with fewer causes than places.
- **How sure the classes are.** With 120 answers, a set can have one candidate in each answer by
  chance, and more answers take such a set away. So a count of 120 answers can say `more units than
  the pool has` or `a set of more than one digit` of a layout that fits with more answers. It cannot
  say that a layout fits when it does not: a set that each answer keeps is found with any number of
  answers. So the 102 layouts that fit are a floor, and each other class is what 120 answers show.
  Before its trainings, each run of section 6 counts each answer of its layout, and each run of
  section 7 counts 1,000 other answers: the line `check` of a log.
- **One layout that the count leaves out fits.** A set of more than one digit that holds in each
  answer needs two cells that hold the same digit in each answer: if two candidates of the set, of
  two cells and two digits, could be true in one answer, an answer with other names for the digits
  would have both. Two such cells give 510 sets, one for each way to split the 9 digits between
  them. The layout with 376 sets has fewer than the 324 of its rules and 510 more. So its sets of
  more than one digit come from the 120 answers and not from its regions, and with all of its
  answers it has 5 units more at most: it fits the pool. The other 698 have 888 sets or more, which
  says nothing either way.

## 6. The trainings of the small size

`pool.py` trains the three rule chains of a layout with the model with the pool, and then runs the
learned model. A lesson is that of `experiments/other_regions`: 2,000 puzzles of the layout and
their answers, the causes that a search finds in the answers, and 300,000 states with the targets
that the causes give. A chain is solved if the whole numbers of a training give each target of each
example of the lesson. A training that does not solve a chain runs again with another seed, up to 8
times. Each log has the seeds 0 and 1, so 6 chains. For each solved chain of the logs, the whole
numbers also give each target of the examples of a check, a fifth as many, which are made from 400
other draws of puzzles. These are not all new states (`test_seen` in a log). A small layout has 576
answers at most, so the answers of its check are answers of its lesson, but for 0 to 18 of them
(`test_answers_new`).

Before the trainings, the script counts each answer of the layout and says what the answers give:
the line `check` of a log. No training reads this count. If the answers give whole units, the script
builds **the model of the check**: the hand-written model with the rules of the layout, and with
these units in its pool. The learned rule of a chain is compared with its rule. Then the learned
model runs 2,000 puzzles with one answer and 2,000 puzzles with few clues for each seed, and so does
the model of the check. Of the 2,000 puzzles of a set, 1,997 to 2,000 are no puzzles of the lesson
(`new` in a log), and 1,943 to 2,000 are different puzzles (`different`). A run ends as another run
if it ends with the same grid and the same end, after as many guesses, guesses taken back and
rounds.

| Log | Regions | The answers give | Causes of a lesson | Chains solved | Trainings | In use, `conflict` | In use, `writes` | Rule of the model of the check | Runs that end as its runs |
|---|---|---|---|---|---|---|---|---|---|
| `small_9` | layout 9 | 64 sets, 56 of the rules, 2 units more | 64 | 6 of 6 | 6 | 64 of 80 | 192 of 256 | 6 of 6 | 8,000 of 8,000 |
| `small_2` | layout 2 | 64 sets, 56 of the rules, 2 units more | 64 | 6 of 6 | 6 | 64 of 80 | 192 of 256 | 6 of 6 | 8,000 of 8,000 |
| `small_47` | layout 47 | 64 sets, 56 of the rules, 2 units more | 64 | 6 of 6 | 6 | 64 of 80 | 192 of 256 | 6 of 6 | 8,000 of 8,000 |
| `small_55` | layout 55 | 64 sets, 56 of the rules, 2 units more | 64 | 6 of 6 | 6 | 64 of 80 | 192 of 256 | 6 of 6 | 8,000 of 8,000 |
| `small_105` | layout 105 | 64 sets, 56 of the rules, 2 units more | 64 | 6 of 6 | 6 | 64 of 80 | 192 of 256 | 6 of 6 | 8,000 of 8,000 |
| `small_113` | layout 113 | 64 sets, 56 of the rules, 2 units more | 64 | 6 of 6 | 6 | 64 of 80 | 192 of 256 | 6 of 6 | 8,000 of 8,000 |
| `small_0` | the four rows | 48 sets, 48 of the rules | 48 | 6 of 6 | 6 | 48 of 80 | 128 of 256 | 6 of 6 | 8,000 of 8,000 |
| `small_116` | the four columns | 48 sets, 48 of the rules | 48 | 6 of 6 | 6 | 48 of 80 | 128 of 256 | 6 of 6 | 8,000 of 8,000 |
| `small_task` | the fourth task | 64 sets, 64 of the rules | 64 | 6 of 6 | 6 | 64 of 80 | 192 of 256 | 6 of 6 | 8,000 of 8,000 |
| `small_boxes` | the boxes of Sudoku | 64 sets, 64 of the rules | 64 | 6 of 6 | 6 | 64 of 80 | 192 of 256 | 6 of 6 | 8,000 of 8,000 |

- **The 6 layouts with 2 units more.** Each of the 36 chains is solved, with 36 trainings. A
  training of `conflict` uses 64 of the 80 places and a training of `writes` 192 of the 256. The
  rule of each of the 36 chains is the rule of the model of the check, which has the 2 units. For
  the 24 chains with inner neurons it is not the rule of the hand-written model with the rules of
  the layout alone: the trainings learned the 2 units that no rule names, from puzzles and answers.
  Each of the 48,000 runs of the learned models ends as the run of the model of the check.
- **Four of the 6 are the small Sudoku.** For the layouts 2, 47, 55 and 113, the 2 units more are
  boxes of 2 by 2 cells, and the units of the layout with them are the rows, the columns and the
  four boxes. So the model before a training, with the boxes of Sudoku, has the rule of each chain
  and gives a right grid for each puzzle. A training reads no table of the model, but these four
  runs show no rule that the model did not have. The layouts 9 and 105 have units that are no boxes:
  the model before a training gives a right grid for 2,229 and 2,294 of their 8,000 puzzles, and the
  learned models for 8,000 each.
- **Fewer causes than places.** The four rows and the four columns as regions give 48 causes. Before
  the change of section 4 such a lesson failed before a training. Now each of the 12 chains is
  solved: a training of `conflict` uses 48 of the 80 places, and one of `writes` 128 of 256. Each of
  the 16,000 runs ends as the run of the model of the check.
- **The regions of the fourth task, and the boxes.** Their answers give the 64 sets of their rules.
  With the pool, the trainings are solved as they are with no pool in `experiments/other_regions`,
  and 16 of the 80 places of `conflict` and 64 of the 256 of `writes` stay with no weight.
- **Fewer neurons in a training.** A training has `spare` neurons for each place, and the ones that
  are not needed leave: 4 in each run above. With 2 (`small_9_spare2`), each of the 6 chains of
  layout 9 is solved, with 6 trainings, and each has the rule of the model of the check.
- **No pool.** Layout 9 and the four rows train with a model with no pool too (`small_9_pool0`,
  `small_0_pool0`): 12 of 12 chains are solved, with 12 trainings, and `conflict` uses 64 of 64
  places and 48 of 64. For the four rows, each of the 8,000 runs of the learned models ends as the
  run of the model of the check. For layout 9 the hand-written model with no pool has no place for
  the 2 units, so there is no model of the check: each of the 8,000 runs of the learned models ends
  with a right grid, and for each seed and each set of puzzles the line of the runs has the numbers
  of the line of the learned model with the pool: as many right grids, and the same means of the
  guesses, the guesses taken back and the rounds. This is the count of section 5 as a training:
  these layouts need no place of the pool. The four rows need the change of the training, with 48
  causes for 64 places. Layout 9 has 64 causes for 64 places, so with no pool its lesson fit the
  training before the change too: `experiments/other_regions` says so, and ran no such training to
  its end. What it did not have is a model of the check with the 2 units.
- **A layout with sets of more than one digit** (`small_1`, the second example of section 2, with 78
  sets). The chain `conflict` is solved for both seeds, with one training each, and uses 78 of the
  80 places: a neuron of this chain says that a set has no candidate left, whatever the set is, so
  for this chain a place of the pool holds a set of more than one digit too. The chain `naked` is
  solved. The chain `writes` is not: each of its 8 trainings for a seed stops in its first part,
  with over a tenth of the examples wrong. An inner neuron of this chain reads the candidates of one
  digit only, and some targets of this layout come from sets of more than one digit: a reason that
  fits, and that no run tested. With one chain that is not solved there is no learned model to run.

## 7. The trainings of the full size

A layout of the full size has the name of its line of the count: `3:30` is the layout of the
walk with the seed 3 after 30 trades. **The 4 layouts of the runs** are 2:30, 3:30, 4:4 and
5:30: the first 4 lines of the count whose answers give 1 to 5 units more. So the count
chose them, because they fit the pool, and nobody looked at their regions. The count
of a layout reads the first 120 answers of the lesson of the seed 0, so it is no check of
its own for these runs: the line `check` of a log counts 1,000 other answers.

A training of the chain `writes` with the pool of 5 starts with 10,368 inner neurons, 4 for each of
the 2,592 places. It takes about 30 minutes on the graphics card of the runs. During a run,
`nvidia-smi` showed about 15 of the 16 GiB of the card in use: this is why the runs have a pool of 5
units with 4 neurons for a place. No log has this number. Each run has the seed 0 only. So each
chain of a line below has one seed, and a training with another seed can end in another way.

| Log | Layout | Units more | Shared cells | Chains | Solved | Trainings | In use, `conflict` | In use, `writes` | Rule of the model of the check | Runs that end as its runs |
|---|---|---|---|---|---|---|---|---|---|---|
| `full_2_30_conflict` | 2:30 | 5 | 7 | `conflict`, `naked` | 2 of 2 | 4 | 369 of 369 |  | 2 of 2 | no run |
| `full_4_4_conflict` | 4:4 | 4 | 7 | `conflict`, `naked` | 2 of 2 | 2 | 360 of 369 |  | 2 of 2 | no run |
| `full_5_30_conflict` | 5:30 | 5 | 6 | `conflict`, `naked` | 2 of 2 | 2 | 369 of 369 |  | 2 of 2 | no run |
| `full_3_30` | 3:30 | 3 | 6 | `writes`, `conflict`, `naked` | 3 of 3 | 3 | 351 of 369 | 2,430 of 2,592 | 3 of 3 | 4,000 of 4,000 |
| `full_5_30` | 5:30 | 5 | 6 | `writes`, `conflict`, `naked` | 3 of 3 | 3 | 369 of 369 | 2,592 of 2,592 | 3 of 3 | 4,000 of 4,000 |
| `full_2_30_writes` | 2:30 | 5 | 7 | `writes` | 0 of 1 | 1 |  |  | 0 of 1 | no run |
| `full_4_4_writes` | 4:4 | 4 | 7 | `writes` | 0 of 1 | 1 |  |  | 0 of 1 | no run |

`Shared cells` is the largest number of cells that a unit more has in common with another unit of
the layout, of 9. Section 8 says why it is in the table.

- **With no pool, no training.** The answers of 2:30 give 369 sets and the model with no pool has
  324 places for the chain `conflict`: the lesson fails before a training, with the words "There are
  more causes than places for inner neurons." (`full_2_30_pool0`). This is the limit that
  `experiments/other_regions` found.
- **`conflict` and `naked`.** With the pool, both chains are solved in each of the 5 runs that train
  them, for 4 layouts, and each has the rule of the model of the check. A training of `conflict`
  uses 324 places and 9 for each unit more: each of the 369 places for 2:30 and 5:30. Each chain is
  solved with its first training, but for `naked` of 2:30: two trainings stop in their first part,
  with over a tenth of the examples wrong, and the third solves it.
- **`writes`.** Solved for 3:30 and 5:30, with one training each: these are the layouts whose units
  more share 6 cells at most with another unit. Not solved for 2:30 and 4:4, with one training each,
  which is what their runs allow (`tries=1`): these are the layouts with a pair of units that share
  7 cells. That is 2 and 2 layouts with one seed each, and no more.
- **The learned models of 3:30 and 5:30.** Each has the rule of the model of the check for each
  chain, and each of its 4,000 runs on other puzzles ends as the run of the model of the check: with
  the same grid and the same end, after as many guesses, guesses taken back and rounds. Each of the
  2,000 puzzles with one answer ends with its answer. The model before a training, with the boxes of
  Sudoku, gives a right grid for none of the 2,000 puzzles with one answer of 3:30 and of 5:30.
- **The units more make the search shorter.** The model of the check has the units that the answers
  give, and the hand-written model with the rules of the layout alone does not. Both solve each
  puzzle. As a mean of the 2,000 puzzles with one answer, the model of the check makes 55.36 against
  216.49 guesses for 3:30, and 17.44 against 85.23 guesses for 5:30. The learned model runs as the
  model of the check, so it has this from its lesson: no unit was named by hand.

## 8. Why the chain `writes` is not solved for 2:30 and 4:4

The notes of a run (`notes=`) have a line for each 250 steps of a training, with the number of the
examples of the lesson for which the chain gives a wrong value: a sum that is more than 0.3 away
from its target. A lesson of the full size has 900,000 examples. A line counts the weights before
the step of its number. So the line of step 30,000 counts the weights at the end of the growth, and
the line of step 32,000 the weights at the start of the pull to whole numbers. For the chain
`writes` the notes also have a line `kinds`: what `pool.kinds_of` finds in the weights of the inner
neurons at the start of the pull. The function is a check only, and no training reads it.

**The rule neuron** of a unit, a cell and a digit says that the cell is the only place of the digit
in the unit. As a line of weights: a weight above 0 for the digit in the cell, a weight below 0 that
is as large for the digit in each other cell of the unit, and no other weight. The hand-written
model has one for each cell and digit of each unit, 81 for a unit. `kinds_of` counts a neuron as
this rule neuron if each weight below 0 has 0.7 of the size of the weight above 0 or more, and each
other weight is under 0.3 of it. It reads the weights that a neuron reads with, and not what the
neuron writes: `rule neurons` below are neurons with weights of this form, near enough, and `other
neurons in use` are neurons with another line of weights that is not 0.

| Notes | Layout | Units | Shared cells | Wrong examples, end of the growth | Wrong examples, start of the pull | Rule neurons at the start of the pull | Other neurons in use | Wrong examples, after the whole numbers of `hidden` |
|---|---|---|---|---|---|---|---|---|
| `full_3_30` | 3:30 | 30 | 6 | 0 | 0 | 2,430 of 2,430 | 63 | 0 |
| `full_5_30` | 5:30 | 32 | 6 | 0 | 0 | 2,592 of 2,592 | 207 | 0 |
| `full_2_30_writes` | 2:30 | 32 | 7 | 34 | 9 | 2,475 of 2,592 | 657 | 298,154 |
| `full_4_4_writes` | 4:4 | 31 | 7 | 0 | 891 | 2,430 of 2,511 | 1,143 | 56,548 |

- **3:30 and 5:30.** The table of weights has each rule neuron of each unit at the start of the
  pull, and the whole numbers give each target of each example.
- **2:30.** 117 of the 2,592 rule neurons are missing: those of 13 pairs of a unit and a cell, for
  each of the 9 digits. The layout has 4 pairs of units that share 7 cells, and each missing rule
  neuron is that of a cell that its unit shares with the other unit of such a pair. Rule neurons are
  missing for 3 of the 4 pairs. At the start of the pull, the chain gets 9 of the 900,000 examples
  wrong. With the whole numbers of `hidden` it gets 298,154 wrong, and with those of `writes`
  616,021: the training ends there. Of the 8 shared cells with a missing rule neuron, 5 miss it for
  both units of the pair and 3 for one unit only. The layout also has 2 pairs of units that share 6
  cells: no rule neuron is missing for a cell that only such a pair shares.
- **4:4.** 81 of the 2,511 rule neurons are missing: those of 9 pairs of a unit and a cell, for each
  of the 9 digits. The layout has 4 pairs of units that share 7 cells, and each missing rule neuron
  is that of a cell that its unit shares with the other unit of such a pair. Rule neurons are
  missing for 1 of the 4 pairs. At the start of the pull, the chain gets 891 of the 900,000 examples
  wrong. With the whole numbers of `hidden` it gets 56,548 wrong, and with those of `writes`
  600,824: the training ends there. Of the 6 shared cells with a missing rule neuron, 3 miss it for
  both units of the pair and 3 for one unit only.

**What the notes show, and what they do not.** For the layouts with pairs of units that share 7
cells, rule neurons of shared cells are missing at the start of the pull, and each other rule neuron
is there. These trainings have more other neurons in use than the two that are solved. The notes do
not say what the other neurons read or write, or which examples they get right: no run looked at
that.

**A guess at the reason, and no proof.** The two rule neurons of one cell and one digit, of two
units, lead to the same write: the digit goes to the cell. If the two units differ in 2 cells only,
one neuron that reads their 7 common cells could do most of the work of both, and neurons with
weights that are no whole numbers could repair the examples that it gets wrong. The pull to whole
numbers would break these. With 6 common cells, the trainings here found each rule neuron. Two other
readings do not fit the runs. One is that 5 units more are too many, the other that a pool with no
place left is the reason. 5:30 has 5 units more, as 2:30 has, and its training has a rule neuron in
each of the 2,592 places: it is solved. 4:4 has 4 units more, so its rules leave 81 places of the
pool with no work: it is not solved. No change of the training tested the guess: the evidence is 2
layouts on the one side and 2 on the other, with one training each. Chance, the number of such pairs
or something else that the two layouts share would fit these runs as well.

**What it means for the count.** For each layout with units more that the pool has places for,
`fit.py` gives the largest number of cells that a unit more shares with another unit. Of the 99
layouts of the full size that the pool of 5 adds, 72 have a unit more that shares 7 cells with
another unit. For 25 the largest such number is 6, and for 2 it is 5. The runs do not say how many
of the 72 a training solves: 2 of them have a run, with one training each, and neither is solved.
For these 2, the places of the pool are not what holds the training back.

**A later experiment** (`../shared_cells`) runs the training of `writes` for these 2 layouts again,
with two seeds each, counts what the trainings make in the cells that two units share, and trains
the chain with one rule more for what an inner neuron may read. Its text has the result. The runs
and the numbers of this text are as they were.

## 9. What was chosen by hand, and the two limits of the project

The project asks for one training method that gives a model the rules of a task from examples, with
no step that is designed by hand for the task. `experiments/other_regions` has the list of what was
added by hand for a Sudoku with other regions. This is what changes with the pool.

**New choices by hand.**

1. **The size of the pool:** 5 units at the full size and 4 at the small size. With 5
   units and 4 neurons for a place, a training of `writes` fills most of the memory of the
   graphics card of the runs.
2. **What a place of the pool is:** a place for the rule neurons of a unit, so in the chain
   `writes` a neuron for one digit. This is the form of the rules of Sudoku. A set of more
   than one digit has no place in this chain.
3. **The neurons of a training for each place** (`spare`): 4, as in each other training of
   the repository. One run of the small size has 2.
4. **The trainings of a chain at the full size:** 1 or 2 for `writes` (`tries`), where a
   chain has up to 8 by default. A training of `writes` takes half an hour.
5. **The layouts of the runs of the full size:** the first 4 of the count that fit the pool
   with units more. A count chose them, by a rule set by hand.

**Against the two limits.**

- **Limit 1, a teacher gives the targets.** Nothing moved. No teacher runs, as in
  `experiments/other_regions`: a lesson is puzzles and their answers. The sums that make a target
  from a cause are still those written by hand for Sudoku. The model of the check, the count of
  the sets before a training and the look at the weights are checks: no training reads them.
- **Limit 2, the layout is chosen by hand: the regions of the task.** One item moved in
  part. Before, the answers of the regions had to give exactly as many causes as the model
  has places, and such regions were chosen by hand: 3 of the 1,050 random layouts of the
  count have them. With the pool and the change of the training, a layout needs places for
  its units and no more: by the count, 102 or more of the 1,050 have the places. The layouts
  of the runs are the first 4 of these with units more, so they were still chosen to fit: by
  a count, and not by hand from a look at the regions. The trainings give less than the
  places: all three chains are solved for 2 of the 4 layouts of the full size that have a
  run of `writes`. 72 of the 99 layouts that the pool adds have a pair of units as the 2
  that are not solved.
- **Limit 2, the other items.** Nothing moved. Which neurons learn together, what each block reads,
  the examples of a lesson and the settings of a training are those of Sudoku, written by hand, but
  for the number of the trainings of a chain (choice 4). The units more are not among them: the
  search finds them in the answers, and nothing in a lesson says which cause is a rule and which is
  a unit more.

## 10. What this does not show

- **One seed for each training of the full size.** 2 layouts have a run with each chain, and 2 have
  a run of `writes` that is not solved after the one training that it allows. Trainings vary from
  seed to seed, and the 7 trainings more that the script runs by default were not run for these: a
  chain that is not solved here can be solved with another seed.
- **4 layouts of 99.** The other 95 layouts that the pool adds have no training. The 4 are the first
  of the count, and not a draw from the 99. What section 8 says of the others is the count of their
  units, and no more.
- **No repair.** The training of `writes` was not changed for the layouts that it does not solve.
  Whether another cost, other examples or other sites help is open.
- **Runs that are not in the logs,** on older copies of the code, which no test reads. Two more
  trainings of `writes` for 2:30 were not solved. They have the settings and the seed of the run of
  the logs, so they are that training again and no evidence more. One training of `writes` at the
  full size with the pool of 5 and the regions of `experiments/other_regions`, whose answers give no
  unit more, was solved with its first training and used 2,187 of the 2,592 places.
- **Most layouts stay out.** In 120 answers, 699 of the 1,050 layouts give a set of more than one
  digit, and the chain `writes` has no place for it in a pool of units. 114 give more units than the
  pool has, and 135 more sets than the search counts.
- **The classes of the count come from 120 answers** for a layout of the full size (section 5), and
  the layouts are 7 steps of each of 150 walks.
- **The small size is a weak check.** A layout of 4 by 4 cells has 576 answers at most. None of the
  10 layouts whose chains are all solved needs a place of the pool: the trainings there that use
  places of the pool are the two of `conflict`, one for each seed, for the layout with sets of more
  than one digit.
- **What the script does not handle.** With no pool and units more, a line of a chain says `known:
  false`, because the script then drops the units that the answers give. The run `small_9_pool0`
  meets this: each of its 6 lines says `known: false` for the 64 sets of the check. `known` is a
  word of the line only: no training reads it. With fewer answers than the runs have, the line
  `check` cannot tell a candidate that no answer has from more sets than the limit: no run of the
  logs meets this. The outside review found these two and two more. These two are not repaired: a
  repair of the first one changes the lines of the run `small_9_pool0`, and the run did not run
  again. The two more are repaired, and no run of the logs meets them: the script stops with the
  reason for a small layout with no answer, and `circuit.rules` refuses a cell of `more` that is
  no whole number.
- **The guess** is the hand-written guess of Sudoku, which reads no region and no unit. No guess was
  learned for a layout.

## 11. How to run

Each command runs in the dev container, in this folder. `run.sh` writes the output of a script to a
log of `logs/`, with the command as its first line. `runs.sh` has the runs of the logs in their
order, where `$card` is `device=cuda workers=12 threads=12`:

```bash
./run.sh fit_small fit.py size=small
./run.sh fit_full fit.py size=full workers=12
./run.sh full_3_30 pool.py size=full layout=3:30 seeds=0 compare=2000 tries=2 \
    notes=notes/full_3_30.txt $card
./run.sh small_9 pool.py layout=9 seeds=0,1 compare=2000 $card
./run.sh small_2 pool.py layout=2 seeds=0,1 compare=2000 $card
./run.sh small_47 pool.py layout=47 seeds=0,1 compare=2000 $card
./run.sh small_55 pool.py layout=55 seeds=0,1 compare=2000 $card
./run.sh small_105 pool.py layout=105 seeds=0,1 compare=2000 $card
./run.sh small_113 pool.py layout=113 seeds=0,1 compare=2000 $card
./run.sh small_0 pool.py layout=0 seeds=0,1 compare=2000 $card
./run.sh small_116 pool.py layout=116 seeds=0,1 compare=2000 $card
./run.sh small_task pool.py layout=task seeds=0,1 compare=2000 $card
./run.sh small_boxes pool.py layout=boxes seeds=0,1 compare=2000 $card
./run.sh small_1 pool.py layout=1 seeds=0,1 compare=2000 $card
./run.sh small_9_spare2 pool.py layout=9 seeds=0,1 spare=2 compare=2000 $card
./run.sh small_9_pool0 pool.py layout=9 seeds=0,1 pool=0 compare=2000 $card
./run.sh small_0_pool0 pool.py layout=0 seeds=0,1 pool=0 compare=2000 $card
./run.sh full_2_30_pool0 pool.py size=full layout=2:30 seeds=0 pool=0 chains=conflict $card
./run.sh full_2_30_conflict pool.py size=full layout=2:30 seeds=0 \
    chains=conflict,naked $card
./run.sh full_4_4_conflict pool.py size=full layout=4:4 seeds=0 \
    chains=conflict,naked $card
./run.sh full_5_30_conflict pool.py size=full layout=5:30 seeds=0 \
    chains=conflict,naked $card
./run.sh full_2_30_writes pool.py size=full layout=2:30 seeds=0 chains=writes tries=1 \
    notes=notes/full_2_30_writes.txt $card
./run.sh full_5_30 pool.py size=full layout=5:30 seeds=0 compare=2000 tries=2 \
    notes=notes/full_5_30.txt $card
./run.sh full_4_4_writes pool.py size=full layout=4:4 seeds=0 chains=writes tries=1 \
    notes=notes/full_4_4_writes.txt $card
```

The two counts need no graphics card: the count of the full size takes about 12 minutes with 12
processes. A run of the small size takes about 3 minutes with one graphics card. A training of the
chain `writes` of the full size takes about 30 minutes and fills 15 GiB of the memory of the card.
`notes/` has the notes of the four runs of the full size that train `writes`. A run adds its lines
to its file of notes: `runs.sh` removes the files of `notes/` first, and a single run that is made
again needs its file removed by hand.

| File | What it has |
|---|---|
| `pool.py` | The trainings with the pool, the model of the check, the look at the weights |
| `fit.py` | The count of the layouts that fit a pool |
| `run.sh`, `runs.sh` | The runs of the logs |
| `logs/`, `notes/` | The logs of the runs, and the notes of four trainings |
| `../other_regions/` | The puzzles of a layout, the layouts of the count, the lines of a training |
| `../../src/bdh_sudoku/backtracking/shared.py` | `build` with `pool` and `more` |
| `../../src/bdh_sudoku/backtracking/circuit.py` | `rules`: the rule neurons of the pool and of the units more |
| `../../src/bdh_sudoku/backtracking/inner.py` | The training: `Sites.rest`, `keep` |
| `../../tests/test_spare_places.py` | The tests, with the numbers of this text |
