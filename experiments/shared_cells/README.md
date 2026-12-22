# Shared cells: a training that fails for units with most cells in common, and a repair

`experiments/spare_places` trained the model on Sudoku with regions of other shapes. For some shapes
one of its three trainings did not work, and the text had a guess at the reason that no run tested.
This experiment looks at what these trainings make in the place of the rule, changes the training,
and runs it again.

**The short result.** Section 1 has the words. In short: a **unit** is a set of 9 cells that holds
each digit once in each answer, as a row does. The chain `writes` is the part of the model that
learns the rule "a digit with one cell left in a unit goes there". The **rule neuron** of a unit, a
cell and a digit is the neuron that says so for that cell.

- **What failed.** For two layouts of regions whose answers give two units with 7 of their 9 cells
  in common, the training of `writes` gave no whole numbers. Here it runs again with two seeds each:
  none of the 4 trainings is solved.
- **What the trainings make there.** In each of the 4 trainings, each place of such a pair that has
  the rule neuron of neither unit has one **neuron between the two rules** or more: a neuron with
  the weights of the common part of both rules, which is the rule neuron of neither. There are 45,
  36, 27 and 54 such places. Each rule neuron that a training does not have is a rule neuron of
  such a pair. This is a count of weights: no run of a neuron says what it does in a state.
- **The repair.** Each inner neuron of the chain may read the candidates of the cells of one unit
  only. The units come from the answers of the lesson, as the examples do, and nothing says which
  unit is a row. Each cell that a neuron reads is then a cell of its one unit.
- **With the repair, each of the 4 trainings is solved,** with its one training. Before the pull to
  whole numbers the weights have each rule neuron of each unit. With the two other chains of the
  rules trained too, the model ends each of 16,000 runs on other puzzles as the hand-written model
  with the units of the answers does.
- **A draw of 12 other layouts** (section 5). A script drew 12 layouts at random from the 95 others
  that fit the model, and each ran once with the repair and once without it. With the repair each
  of the 12 is solved, and the learned model ends each of 48,000 runs on other puzzles as the
  hand-written model with the units of the answers does. Without the repair 5 of the 12 trainings
  of `writes` are solved. One of the 7 others is of a layout whose units have 6 common cells at
  most: the failure is not one of 7 common cells only.
- **Against the two limits of the project** (section 7). No teacher runs, as before. The repair
  takes away no choice of a person: it adds one, a rule for what a neuron may read, which is made
  from the answers and written for the form of the rules of Sudoku.

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas by a search inside the model. A **chain** is a set of blocks of neurons that one training
  solves together. Its **inner** neurons have no target: the training finds what they say.
- A **candidate** is one digit in one cell that the search has not ruled out. A **cause** is a set
  of candidates of which each answer has exactly one: the 9 digits of a cell, or the 9 places of a
  digit in a row. A search finds the causes in answers, with no knowledge of the rules
  (`answers.causes`), and a lesson of a training is made from them. No teacher, the rule function of
  a normal search program, runs here.
- A **layout** is a way to cut the grid into 9 regions of 9 cells. The name of a layout is the seed
  and the number of steps of the random walk that made it: `2:30`.
- A **unit** is a set of 9 cells whose 9 candidates of a digit are a cause, for each digit: a row, a
  column or a region. The answers of nearly each layout give sets that no rule names, and for some
  layouts each of these sets is a unit: for 213 of the 1,050 random layouts of
  `experiments/spare_places`. The layout 2:30 has 5 such units and the layout 4:4 has 4, next to
  their 27 rows, columns and regions.
- The chain **`writes`** has an inner block of neurons that read the candidates, and a block that
  reads these neurons and removes candidates. The **rule neuron** of a unit, a cell and a digit is
  on if the digit is a candidate of the cell and of no other cell of the unit. As a line of weights:
  one weight above 0, for the digit in the cell, and a weight below 0 that is as large for the digit
  in each other cell of the unit. The hand-written model has one for each cell and digit of each
  unit.
- A training of the chain has two parts. First the weights are free numbers. Then they are pulled
  to **whole numbers** and rounded. A training is **solved** if the whole numbers give the target of
  each example of the lesson.
- A **place** of two units is a cell that both have, and a digit. Each of the two units has a rule
  neuron for it, and both lead to the same write: the digit goes into the cell.

## 2. What the trainings make in the shared cells

`cells.py` is the training script of `../spare_places` with one line more in its notes: `shared`.
It reads the weights of the inner neurons at the start of the pull to whole numbers, and it is a
look only: no training reads it. For each pair of units with 2 cells or more in common, and each of
their places, it counts the rule neurons that the weights have (as `pool.kinds_of` finds them: each
weight below 0 has 0.7 of the size of the weight above 0 or more, and each other weight is under 0.3
of it), and the neurons between the two rules.

A neuron is **between the two rules** of a place if its largest weight is above 0 and is that of
the candidate of the place, if its weight of the digit in each other common cell of the two units
is below 0 and half as large or more, and if it is the rule neuron of no unit. Its weights are
those of both rules in the cells that the two units share, and something else, or nothing, in the
cells that they do not share.

- **This is a count of weights.** A rule neuron and a neuron between two rules are forms of a line
  of weights. No run of a neuron says what it gives in a state: a neuron with a weight of a half in
  a common cell is counted, and it does not give 0 in each state in which a rule neuron does.
- **A neuron counts for the pairs with the most common cells.** A neuron with these weights for a
  pair has them too for each pair of units whose common cells are among these cells and have the
  cell of the place. The count gives such a neuron to the pairs with the most common cells among
  the pairs that it has the weights for, to each of them if they are more than one, and to no pair
  with fewer common cells. So the numbers of the pairs with fewer common cells are the neurons that
  fit no pair with more.
- **A neuron that reads both units** (`two_units` of the notes) is a neuron between the two rules
  of a pair that has, for the digit, a weight of a tenth of its largest weight or more in size for
  a cell that only the first unit has, and one for a cell that only the second unit has.

The runs with the training of `../spare_places` (the sites `digits`, section 3), one training for
each seed. Both layouts have 4 pairs of units with 7 cells in common: 252 places.

| Layout, seed | Solved | Rule neurons | Missing | Places of the 4 pairs with both rule neurons | with one | with none | of these, with one neuron or more between the two rules |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2:30, 0 | no | 2,475 of 2,592 | 117 | 180 | 27 | 45 | 45 |
| 2:30, 1 | no | 2,520 of 2,592 | 72 | 216 | 0 | 36 | 36 |
| 4:4, 0 | no | 2,430 of 2,511 | 81 | 198 | 27 | 27 | 27 |
| 4:4, 1 | no | 2,403 of 2,511 | 108 | 198 | 0 | 54 | 54 |

- **Each missing rule neuron is one of these pairs.** A place with one rule neuron lacks 1, and a
  place with none lacks 2: 27 + 2 × 45 = 117, 2 × 36 = 72, 27 + 2 × 27 = 81 and 2 × 54 = 108.
- **Each place with no rule neuron has one neuron or more between the two rules**, in each of the
  4 trainings. The count says that there is one, and not that there is one only.
- **The neurons of these pairs.** The 4 pairs with 7 common cells have 90, 63, 54 and 54 places with
  one such neuron or more, and 99, 72, 90 and 63 such neurons, in the 4 trainings.
- **Most of them read both units.** Of these neurons,
  99 of 99, 72 of 72, 72 of 90 and 63 of 63
  read both units of their pair: such a neuron has a weight of a tenth of its largest weight or
  more in size for a cell that only the first unit has, and one for a cell that only the second
  unit has. The 18 others, of the layout 4:4 with the seed 0, have no such weight for one of the
  two units, or for both.
- **Pairs with fewer common cells.** The layouts have pairs of units with 2 to 6 cells in common
  too. For none of their places both rule neurons are missing. Neurons between two rules are there
  too, for some places of pairs with 2, 3, 4 or 6 common cells, next to the rule neurons.

So the guess of `../spare_places` has a count on its side now: where the two rule neurons of a cell
are missing, a training has neurons with the weights of what the two rules have in common.

**A guess at why a training would do so, which no run tested.** A training pays for the size of its
weights. Two units with 7 common cells have two rule neurons for a common cell that agree on the
cell and on 6 other cells, and differ in 2 cells each. One neuron for the common part has fewer
weights than the two. The guess needs more than that. Where the digit has only this cell left in
both units, both rule neurons are on, and the examples count two reasons for the write
(`answers.cause_roles`). The one neuron must then give as much as two: by larger weights of its
own, or by a larger weight to the block that reads it. And in an example in which the digit is a
candidate of a cell that only one unit has, it gives another sum than the two, which small
weights that are no whole numbers would have to repair before the pull. The count reads the
weights that go into the inner neurons, and nothing else: not their weights to the next block, not
the cost of the weights, and not the sums in the examples. So it does not show that this guess is
right.

## 3. The repair: one unit for each inner neuron

The trainings of this project tie weights. The inner block of `writes` has the same weights for
each of the 9 digits: a neuron of the block is one of 9 copies, one for each digit, and it reads the
candidates of its digit. In the words of the code the digits are the **sites** of the chain, and the
form of `../spare_places` is the sites `digits`. Inside its digit, a neuron could read each of the
81 cells.

With the sites `units` (`inner._unit_sites`), a neuron reads the candidates of its digit in the 9
cells of **one unit**, and each other weight is 0 from the first step on:

- **The units are those of the answers.** The causes of the lesson give them: a set of cells whose
  candidates of one digit are a cause, for each digit. Nothing says which unit is a row, a region or
  a unit that no rule names.
- **Each unit gets the same number of neurons**, or one more: the neurons of a digit get the units
  in turn. With 4 neurons for each place of the model, a unit of the layout 2:30 has 36 neurons for
  each digit, and it needs 9.
- **The causes give no sites** if a cause that is no cell has more than one digit, if a set of cells
  is a cause for some digits only, or if a unit would get fewer neurons than it has cells. The chain
  is then not trained, and the line of the run says why.

With one unit for each neuron, each cell that a neuron reads is a cell of its unit. This does not
keep a neuron from cells of two other units: a unit can have common cells of two other units and a
cell more of each. In the layout 4:4, the third region has the cells 23 and 24, which the third row
and a unit that the answers give share, the cell 25, which only that row has of the two, and the
cells 15 and 33, which only that unit has. Each layout has 17 such cases of a unit and a pair of
other units. So the count of section 2 can still find a neuron between two rules: a neuron of one
unit with a part of the rule of its unit. Section 4 has them: none for the layout 2:30, and
9 and 27 neurons for the layout 4:4 with the seeds 0 and 1.

`pool.py` and `cells.py` have the argument `sites=units` for it. The chain of the earlier runs keeps
the sites `digits` without the argument, so the logs of `../spare_places` are still the runs of its
script.

## 4. The runs with the repair

The two layouts again, with the sites `units` for the chain `writes`, the same two seeds, and so
the same lessons as in section 2. These runs train each chain of the rules of Sudoku, and then
they run the learned model. The chain `writes` has one training, as in section 2
(`tries=writes:1`): a second training with other random numbers is not allowed. Each other chain
has as many trainings as without the argument.

The **model of the check** is the hand-written model with the rules of the layout and with the
units that the answers give (`../spare_places`). A run **ends as** another run if it ends with
the same grid and the same end, after as many guesses, guesses taken back and rounds.

| Layout, seed | `writes` solved | Trainings of `writes` | Rule neurons before the pull | Places of the 4 pairs with both rule neurons | Trainings of `conflict` | Trainings of `naked` | Runs of the learned model that end as the run of the model of the check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2:30, 0 | yes | 1 | 2,592 of 2,592 | 252 of 252 | 1 | 3 | 4,000 of 4,000 |
| 2:30, 1 | yes | 1 | 2,592 of 2,592 | 252 of 252 | 1 | 1 | 4,000 of 4,000 |
| 4:4, 0 | yes | 1 | 2,511 of 2,511 | 252 of 252 | 1 | 1 | 4,000 of 4,000 |
| 4:4, 1 | yes | 1 | 2,511 of 2,511 | 252 of 252 | 1 | 2 | 4,000 of 4,000 |

- **Each of the 4 trainings of `writes` is solved,** where none of the 4 of section 2 is. Its whole
  numbers give the target of each of the 900,000 examples of its lesson, and of each of the 180,000
  examples of its check. The check has 60,000 states made from 400 other puzzles and their
  answers, and 120,000 states with few candidates, which are made from no puzzle. Of the 180,000
  examples of a training,
  10,132, 9,890, 10,133 and 9,888
  have the same given values as an example of its lesson, in the order of the table. Its rule is
  the rule of the model of the check.
- **Before the pull, each rule neuron is there.** For each pair of units with 2 cells or more in
  common, and each of their places, the weights have the rule neuron of both units: 2,187 places of
  78 pairs for the layout 2:30, and 2,196 places of 82 pairs for the layout 4:4, in both seeds.
- **Neurons that the count of section 2 takes for neurons between two rules** are still there for
  the layout 4:4, and none for the layout 2:30. The seed 0 has 9 of them, for 9 places of pairs with
  4 common cells. The seed 1 has 18 for 27 places of pairs with 3 common cells, and 9 for 9 places
  of pairs with 7 common cells. By the rule of the sites, each of them reads the cells of its one
  unit only: its weights are a part of the rule of its unit, and this part has the common cells.
  Of the 9 of the seed 0, none read both units of their pair, and of the 27 of the seed
  1, none: a neuron of a third unit can. Each is next to the two rule neurons of its
  place, and not in their place.
  The result of each training has as many inner neurons in use as its layout has rule neurons,
  2,592 and 2,511.
- **The two other chains are solved too.** `conflict` with its first training in each run. `naked`
  takes 3 trainings for the layout 2:30 with the seed 0 and 2 for the layout 4:4 with the seed 1:
  the trainings before stop in their first part, as two trainings of this chain do in
  `../spare_places`. The repair does not touch this chain.
- **The learned models.** For each layout and seed, the model with the three learned chains runs
  2,000 puzzles with one answer and 2,000 puzzles with few clues. The 2,000 puzzles of a set are
  2,000 different puzzles, and none is a puzzle of the lesson. No count says if a puzzle is in both
  sets of a layout and seed. Each of the 16,000 runs ends as the run of the model of the
  check, and each of the 8,000 puzzles with one answer ends with its answer. The model before a
  training, with the boxes of Sudoku, gives a right grid for 0, 0, 3 and 1 of the 2,000 puzzles
  with one answer.
- **A training of `writes`** takes 1,840 to 1,880 seconds with the sites `units`, and
  1,914 to 1,946 seconds with the sites `digits`. Other jobs ran on the machine at the time,
  so the two are no measure of which is faster. A training with the sites `digits` runs to its end
  too: both blocks get whole numbers, the inner neurons at the step 37,000 and the block `writes`
  at the step 47,000, and it stops there because the whole numbers do not give each example.

## 5. A draw of 12 layouts that no choice read

Sections 2 to 4 have two layouts, and I wrote the repair with sight of both. So they are no fair
measure of it. This section has 12 layouts that I did not choose: a script drew them at random.
No other log of `experiments/` has a training of one of the 12. The draw ran after the last change
of the code of the repair: this is my report, and no file shows it.

**The draw.** `../spare_places` counted 1,050 random layouts of the full size. 99 of them fit the
model with its pool of spare places: each set that the answers give more than the rules name is a
unit, and there are 1 to 5 such units. The trainings of `../spare_places` had the first 4 of the
99, and 2 of these 4 are the layouts of sections 2 to 4. `draw.py` draws 12 of the other 95 with
the random numbers of the seed 0, each layout with the same chance. The count 12 and the seed 0
are the values of the script with no argument. While I wrote the script I saw draws with other
arguments too: the only trainings are those of the draw with no argument. 7 of the 12 have two
units with 7 common cells, as the two layouts of the repair. In the 5 others, no two units have
more than 6.

**The runs.** Each layout has two runs, with the seed 0:

- **With the repair:** the three chains of the rules, with the sites `units` for the chain
  `writes`, and then the runs of the learned model, as in section 4. The chain `writes` has one
  training.
- **Without it:** the chain `writes` alone with the sites `digits`, as in section 2, with one
  training.

In the table, a run with the repair is solved if each of its three chains is. The rule neurons
are those that the weights of the inner neurons have before the pull to whole numbers (section
2), of those of the units of the layout. The last column has the places of two units with the
rule neuron of neither unit, and how many cells the two units of such a place have in common.

| Layout | Units more | Most common cells of two units | With the repair: solved | Runs of the learned model that end as the run of the model of the check | Without the repair: `writes` solved | Rule neurons, without the repair | Missing | Places with the rule neuron of neither unit, and the common cells of their pairs |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | --- |
| 57:8 | 4 | 7 | yes | 4,000 of 4,000 | yes | 2,493 of 2,511 | 18 | 9 (pairs with 7) |
| 133:20 | 5 | 7 | yes | 4,000 of 4,000 | no | 2,430 of 2,592 | 162 | 63 (pairs with 7), 9 (pairs with 6) |
| 14:6 | 4 | 7 | yes | 4,000 of 4,000 | no | 2,457 of 2,511 | 54 | 18 (pairs with 7) |
| 29:8 | 5 | 7 | yes | 4,000 of 4,000 | no | 2,502 of 2,592 | 90 | 45 (pairs with 7) |
| 75:30 | 5 | 6 | yes | 4,000 of 4,000 | yes | 2,592 of 2,592 | 0 | none |
| 38:10 | 2 | 7 | yes | 4,000 of 4,000 | no | 2,286 of 2,349 | 63 | 27 (pairs with 7) |
| 146:20 | 2 | 6 | yes | 4,000 of 4,000 | yes | 2,349 of 2,349 | 0 | none |
| 57:4 | 4 | 7 | yes | 4,000 of 4,000 | no | 2,430 of 2,511 | 81 | 36 (pairs with 7) |
| 73:30 | 4 | 6 | yes | 4,000 of 4,000 | yes | 2,511 of 2,511 | 0 | none |
| 48:20 | 3 | 6 | yes | 4,000 of 4,000 | yes | 2,430 of 2,430 | 0 | none |
| 30:30 | 4 | 6 | yes | 4,000 of 4,000 | no | 2,475 of 2,511 | 36 | 9 (pairs with 5) |
| 146:30 | 5 | 7 | yes | 4,000 of 4,000 | no | 2,520 of 2,592 | 72 | 36 (pairs with 7) |

- **With the repair, each of the 12 layouts is solved.** The one training of `writes` gives whole
  numbers that give the target of each of the 900,000 examples of its lesson and of each of the
  180,000 examples of its check, and its rule is the rule of the model of the check. Of the 180,000
  examples of a check, 10,132 or 10,133 have the same given values as an example of its lesson.
  Before the pull the weights have each rule neuron of each unit. `conflict` is solved with its
  first training in each run. `naked` takes 2 trainings for the layouts 133:20 and 57:4, 3 for the
  layout 29:8, and 1 for the 9 others.
- **The learned models.** For each layout, the model with the three learned chains runs 2,000
  puzzles with one answer and 2,000 puzzles with few clues. The 2,000 puzzles of a set are 2,000
  different puzzles, and none is a puzzle of the lesson. Each of the 48,000 runs ends as the run of
  the model of the check, and each of the 24,000 puzzles with one answer ends with its answer. The
  model before a training, with the boxes of Sudoku, gives a right grid for none of the 24,000
  puzzles with one answer.
- **Without the repair, 5 of the 12 trainings are solved:** those of the layouts 57:8, 75:30,
  146:20, 73:30 and 48:20. That is 1 of the 7 layouts with two units that have 7 common cells, and 4
  of the 5 others.
- **The failure is not one of 7 common cells only.** The layout 30:30 has no two units with more
  than 6 common cells, and its training without the repair is not solved. A missing rule neuron is
  that of a unit, a cell and a digit. For 9 of the 36 of the layout 30:30, the unit has the cell in
  common with a unit that it shares 6 cells with, and for the 27 others, with a unit that it shares
  5 cells with. For 18 of the 162 of the layout 133:20, the unit has the cell in common with a unit
  that it shares 6 cells with and with none that it shares 7 with. For each other missing rule
  neuron of the draw, the unit has the cell in common with a unit that it shares 7 cells with.
  Section 2 has no place with the rule neuron of neither unit for a pair with fewer than 7 common
  cells. The draw has 9 such places of pairs with 6 common cells, in the layout 133:20, and 9 of
  pairs with 5, in the layout 30:30.
- **Each place with the rule neuron of neither unit has one neuron or more between the two rules,**
  in each of the 8 trainings without the repair that have such a place, as in section 2.
- **The 7 trainings that are not solved** lack 36 to 162 rule neurons. 5 of them run to their end,
  as those of section 2: both blocks get whole numbers, and the whole numbers do not give each
  example. Those of the layouts 57:4 and 30:30 stop before, after the whole numbers of the inner
  neurons: a training gives up there if too many examples are wrong.
- **One solved training without the repair lacks rule neurons.** The training of the layout 57:8 is
  solved: its whole numbers give the target of each example of its lesson and of its check. Before
  the pull its weights lack 18 rule neurons, and 9 places of pairs with 7 common cells have the
  rule neuron of neither unit. Its rule is not the rule of the model of the check (`reference_rule`
  of the log). No model with these weights ran, so no run says if it ends a puzzle as the model of
  the check does. The 4 other solved trainings without the repair have each rule neuron before the
  pull, and the rule of the model of the check.
- **The repair harms no layout of the draw.** Each of the 5 layouts whose training is solved without
  it is solved with it.
- **Neurons that the count of section 2 takes for neurons between two rules** are still there with
  the repair, in 9 of the 12 trainings: 9 to 27 of them. Each is next to the two rule neurons of its
  place, and none reads both units of its pair.
- **A pull that leaves wrong examples.** After the whole numbers of the inner neurons, at the step
  37,000, a training counts the examples of its lesson with a sum that is more than 0.3 from its
  target. With the repair this count is 0 for 11 layouts and 916 for the layout 30:30. A training
  with such examples has a part more, in which the block `writes` learns with the whole numbers of
  the inner neurons, and this block gets its whole numbers at the step 47,000, and not at the step
  42,000. For the layout 30:30 they give each example. Without the repair, the solved training of
  the layout 75:30 has 6,558 such examples and the same part more.
- **What 12 of 12 says about the 95 layouts.** Each layout ran with one seed. If 20 of the 95
  layouts or more were not solved in a run of this form, a draw of 12 would have 12 solved layouts
  with a chance of 4.8% at most. With 19 it is 5.7%. So the draw speaks against 20 such layouts or
  more, and it does not show that each of the 95 is solved.
- **A training of `writes`** takes 1,833 to 2,023 seconds with the repair. Without it, a solved one
  takes 1,841 to 2,032 seconds, and one that is not solved 1,701 to 1,912. Other jobs ran on the
  machine at the time, so these are no measure of which is faster.

## 6. What the repair is, and what it is not

- **It makes the problem of the training easier, by a rule about what a neuron may read.** The
  training no longer has to find out that a rule reads one unit. This is the form of the rules of
  Sudoku, "one digit, one unit", and a person wrote it into the training.
- **The chain `conflict` of the model has had such a rule from the start.** Its inner neurons each
  read the candidates of one cause of the answers. The chain `writes` now has the same kind of
  help.
- **The neurons between two rules were not shown to be the reason** in the strict sense. The count
  says that they are where the rule neurons are missing. The repair takes away each neuron that
  reads a cell outside its one unit, and the trainings are solved. Another effect of the repair
  could be what helps: a neuron has 9 weights to learn for the candidates in the place of 81.
- **Do the neurons between two rules read two units?** With the sites `digits`, the neurons of the
  pairs with 7 common cells do (section 2). With the sites `units`, no neuron between the two
  rules of such a pair can: in both layouts, no third unit has the 7 common cells of a pair, so a
  neuron with a weight for each of them is a neuron of one of the two units, and it has no weight
  for a cell that only the other unit has. The count agrees for the 9 neurons that it finds for
  such pairs (the layout 4:4, the seed 1): none of them reads both units.

## 7. What a person chose, and the two limits of the project

The project asks for one training method that gives a model the rules of a task from examples, with
no step that a person designs for the task. Two limits stand in the way: a teacher gives the
targets, and people choose the layout of the model and of the training.

**New choices of a person.**

1. **What an inner neuron of `writes` may read:** the candidates of one unit. This is a new rule of
   the layout of the training, written for the form of the rules of Sudoku.
2. **How the neurons are dealt to the units:** in turn, so each unit has as many, or one more.
   A training has 1,152 inner neurons of the chain for each digit: 36 for each of the 32 units of
   the layout 2:30, and for the 31 units of the layout 4:4, 37 for each of 26 and 38 for each of 5.
3. **The two layouts of the runs of sections 2 to 4:** the two of `../spare_places` whose training
   failed. I wrote the repair with sight of these two layouts, so they are no fair measure of it.
4. **The draw of section 5:** what it draws from (the layouts of the count of `../spare_places`
   that fit the pool and had no training), its count 12 and its seed 0. I chose them before a
   training of the draw ran.

**Against the two limits.**

- **Limit 1, a teacher gives the targets.** Nothing moved. No teacher runs, and the sums that make a
  target from a cause are those that a person wrote for Sudoku.
- **Limit 2, people choose the layout.** One item moved back, and nothing moved forward. Back:
  the training of `writes` has a new rule for what a neuron reads (choice 1), where it had none.
  The rule is filled from the answers and not by hand: no person names a unit. The draw of
  section 5 takes away no choice of a person. It measures the training with this rule on tasks
  that I did not pick: of its 12 layouts, the training of `writes` without the repair is solved
  for 5, and with the repair for 12, each with one seed. The two layouts of sections 2 to 4 are
  no such measure, because I wrote the repair with sight of them. The measure is one of a draw of
  12 from the 95 layouts that fit the pool: it is none of each of the 95, and none of a layout
  that does not fit the pool (section 8). `../spare_places` counted 72 layouts with two units that
  share 7 cells among the 99 that its pool adds. The runs of sections 2 to 4 have 2 of them, and
  the draw has 7 others.

## 8. What this does not show

- **Each layout that fits the pool.** The draw has 12 of the 95 layouts, each with one seed. 12
  solved layouts of 12 do not show that each of the 95 is solved (section 5). No layout of the
  draw ran with a second seed.
- **Layouts that do not fit the pool.** The draw is from the 99 layouts of the count of
  `../spare_places` that fit the pool. The 951 other layouts of the count had no run here.
- **That the repair does no harm to each layout.** In the draw, each of the 5 layouts whose
  training is solved with the sites `digits` is solved with the sites `units`. 5 layouts with one
  seed each do not show it for each layout.
- **What the solved training of the layout 57:8 without the repair does in a search.** Its whole
  numbers give each example, and its rule is not the rule of the model of the check. No model
  with its weights ran.
- **Why the training of the layout 30:30 fails without the repair.** Its units have 6 common cells
  at most, and no run looks for the reason.
- **The reason of the failure.** Sections 2 and 6 have counts of weights and a guess. No run
  tests the guess: a training with the sites `digits` and no cost of the weights, or with more
  neurons, was not run, and no count reads the weights to the next block.
- **What a neuron between two rules does.** The count reads the form of its weights. No run of
  such a neuron in the states of a lesson says where it is on.
- **More than one training.** The chain `writes` has one training in each run. Whether a second
  training with other random numbers would solve a layout with the sites `digits` was not run.
- **Other tasks.** The sites `units` need causes of one form: the candidates of one digit in a set
  of cells, for each digit. For a task whose causes have another form the chain gets no sites and
  is not trained.
- **The weights themselves.** The notes of the runs have the counts only, and not the weights.

## 9. The files

- `cells.py`: the training script of `../spare_places` with the line `shared` in its notes.
- `draw.py`: the draw of the layouts of section 5 from the count of `../spare_places`
  (`../spare_places/logs/fit_full.log`).
- `run.sh` writes a log, whose first line is its command. `runs.sh` has the runs of the logs in
  their order.
- `logs/` and `notes/`: `full_2_30_digits` and `full_4_4_digits` are the runs of section 2, with the
  chain `writes` alone. `full_2_30_units` and `full_4_4_units` are the runs of section 4, with each
  chain and the runs of the learned model. `draw` is the log of the draw. For each of its 12
  layouts, as `draw_57_8` for the layout 57:8, `_units` is the run with the repair and `_digits`
  the run without it (section 5).

```
./runs.sh
```

The runs need a graphics card with 16 GiB. A run of sections 2 and 4 with the sites `digits` takes
about an hour for its two seeds, and one with the sites `units` about 70 minutes. The 24 runs of
the draw have one seed each. Their trainings take 12.9 hours together, by the seconds of the logs,
and the lessons and the runs of the models come on top.
