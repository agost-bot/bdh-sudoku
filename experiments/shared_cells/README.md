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
  the rule neuron of neither unit has a **neuron between the two rules**: one neuron that does the
  common part of both rules and is the rule of neither. There are 45, 36, 27 and 54 such places.
  Each rule neuron that a training does not have is a rule neuron of such a pair.
- **The repair.** Each inner neuron of the chain may read the candidates of the cells of one unit
  only. The units come from the answers of the lesson, as the examples do, and nothing says which
  unit is a row. No neuron can then read cells of two units.
- **With the repair, each of the 4 trainings is solved,** with its one training. Before the pull to
  whole numbers the weights have each rule neuron of each unit. With the two other chains of the
  rules trained too, the model ends each of 16,000 runs on other puzzles as the hand-written model
  with the units of the answers does.
- **Against the two limits of the project** (section 6). No teacher runs, as before. The repair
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
  column or a region. The answers of most layouts give units that no rule names
  (`experiments/spare_places`): the layout 2:30 has 5 of them and the layout 4:4 has 4, next to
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

A neuron is **between the two rules** of a place if its largest weight is the candidate of the
place, if its weight of the digit in each other common cell of the two units is below 0 and half as
large or more, and if it is the rule neuron of no unit. It does what both rules do with the cells
that the two units share, and something else, or nothing, with the cells that they do not share.

The runs with the training of `../spare_places` (the sites `digits`, section 3), one training for
each seed. Both layouts have 4 pairs of units with 7 cells in common: 252 places.

| Layout, seed | Solved | Rule neurons | Missing | Places of the 4 pairs with both rule neurons | with one | with none | of these, with a neuron between the two rules |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2:30, 0 | no | 2,475 of 2,592 | 117 | 180 | 27 | 45 | 45 |
| 2:30, 1 | no | 2,520 of 2,592 | 72 | 216 | 0 | 36 | 36 |
| 4:4, 0 | no | 2,430 of 2,511 | 81 | 198 | 27 | 27 | 27 |
| 4:4, 1 | no | 2,403 of 2,511 | 108 | 198 | 0 | 54 | 54 |

- **Each missing rule neuron is one of these pairs.** A place with one rule neuron lacks 1, and a
  place with none lacks 2: 27 + 2 × 45 = 117, 2 × 36 = 72, 27 + 2 × 27 = 81 and 2 × 54 = 108.
- **Each place with no rule neuron has a neuron between the two rules**, in each of the 4 trainings.
- **Pairs with fewer common cells.** The layouts have pairs of units with 2 to 6 cells in common
  too. For none of their places both rule neurons are missing. Neurons between two rules are there
  too, for some places of pairs with 2, 3, 4 or 6 common cells, next to the rule neurons.

So the guess of `../spare_places` has a count on its side now: in the place of the two rule neurons
of a cell, a training makes one neuron for what the two have in common.

**Why a training would do so.** This is an argument, and no run tested it by itself. A training
pays for the size of its weights. Two units with 7 common cells have two rule neurons for a common
cell that agree on the cell and on 6 other cells, and differ in 2 cells each. One neuron for the
common part is cheaper than the two, and it gives the same sum in each example in which the digit is
no candidate of the 4 cells that only one unit has. Small weights that are no whole numbers can
repair the other examples before the pull, and the pull to whole numbers takes them away.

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

With one unit for each neuron, no neuron reads a cell that only another unit has. The count of
section 2 does not ask what a neuron reads outside the common cells of two units. So it can still
find a neuron of one unit that does a part of the rule of its unit, and section 4 has 9 of them.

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
  numbers give the target of each of the 900,000 examples of its lesson, and of each of 180,000
  examples from 400 other answers. Its rule is the rule of the model of the check.
- **Before the pull, each rule neuron is there.** For each pair of units with 2 cells or more in
  common, and each of their places, the weights have the rule neuron of both units: 2,187 places of
  78 pairs for the layout 2:30, and 2,196 places of 82 pairs for the layout 4:4, in both seeds.
- **Neurons that the count of section 2 takes for neurons between two rules** are still there for
  the layout 4:4, and none for the layout 2:30. The seed 0 has 9 of them, for 9 places of pairs with
  4 common cells. The seed 1 has 18 for 27 places of pairs with 3 common cells, and 9 for 9 places
  of pairs with 7 common cells. By the rule of the sites, each of them reads one unit only: it
  does a part of the rule of its unit, and this part has the common cells. Each is next to the two
  rule neurons of its place, and not in their place. The result of each training has as many
  inner neurons in use as its layout has rule neurons, 2,592 and 2,511.
- **The two other chains are solved too.** `conflict` with its first training in each run. `naked`
  takes 3 trainings for the layout 2:30 with the seed 0 and 2 for the layout 4:4 with the seed 1:
  the trainings before stop in their first part, as two trainings of this chain do in
  `../spare_places`. The repair does not touch this chain.
- **The learned models.** For each layout and seed, the model with the three learned chains runs
  2,000 puzzles with one answer and 2,000 puzzles with few clues. Each puzzle is another one, and
  none is a puzzle of the lesson. Each of the 16,000 runs ends as the run of the model of the
  check, and each of the 8,000 puzzles with one answer ends with its answer. The model before a
  training, with the boxes of Sudoku, gives a right grid for 0, 0, 3 and 1 of the 2,000 puzzles
  with one answer.
- **A training of `writes`** takes 1,832 to 1,836 seconds with the sites `units`, and 1,914 to
  2,067 seconds with the sites `digits`, where it stops after the pull of the inner neurons.

## 5. What the repair is, and what it is not

- **It makes the problem of the training easier, by a rule about what a neuron may read.** The
  training no longer has to find out that a rule reads one unit. This is the form of the rules of
  Sudoku, "one digit, one unit", and a person wrote it into the training.
- **The chain `conflict` of the model has had such a rule from the start.** Its inner neurons each
  read the candidates of one cause of the answers. The chain `writes` now has the same kind of
  help.
- **The neurons between two rules were not shown to be the reason** in the strict sense. The count
  says that they are where the rule neurons are missing. The repair takes away each neuron that
  reads cells of two units, and the trainings are solved. Another effect of the repair could be
  what helps: a neuron has 9 weights to learn for the candidates in the place of 81.
- **Do the neurons between two rules read two units?** The count of section 2 does not say. I
  looked once, by hand, at one training: the layout 2:30 with the seed 1 and the sites `digits`,
  run again to save its weights before the pull. Its counts for the 4 pairs with 7 common cells
  are those of the log. It has 72 neurons between the two rules of these pairs. Each of the 72 has
  a weight of a tenth of its largest weight or more for a cell that only the first unit has, and
  for a cell that only the second unit has, and no weight above 0.003 of its largest weight outside
  the two units. So in this training these neurons read cells of both units, and the repair makes
  such a neuron impossible. The saved weights are in no file of this repository, and no test checks
  this look.

## 6. What a person chose, and the two limits of the project

The project asks for one training method that gives a model the rules of a task from examples, with
no step that a person designs for the task. Two limits stand in the way: a teacher gives the
targets, and people choose the layout of the model and of the training.

**New choices of a person.**

1. **What an inner neuron of `writes` may read:** the candidates of one unit. This is a new rule of
   the layout of the training, written for the form of the rules of Sudoku.
2. **How the neurons are dealt to the units:** in turn, so each unit has as many.
3. **The two layouts of the runs:** the two of `../spare_places` whose training failed. I wrote
   the repair with sight of these two layouts, so they are no fair measure of it (section 7).

**Against the two limits.**

- **Limit 1, a teacher gives the targets.** Nothing moved. No teacher runs, and the sums that make a
  target from a cause are those that a person wrote for Sudoku.
- **Limit 2, people choose the layout.** One item moved back, and one forward. Back: the training of
  `writes` has a new rule for what a neuron reads (choice 1), where it had none. The rule is filled
  from the answers and not by hand: no person names a unit. Forward: with it, the trainings of the
  two layouts are solved, so the layouts whose units share 7 cells no longer have to be left out by
  the person who picks the regions of a task. `../spare_places` counted 72 such layouts among the 99
  that its pool adds.

## 7. What this does not show

- **Other layouts.** The runs have 2 layouts with 2 seeds each, and I wrote the repair with sight
  of both. A draw of 12 layouts that no choice read, each trained once with the sites `units` and
  once with the sites `digits`, is the work of the next pull request.
- **That the repair does no harm.** No layout whose training is solved with the sites `digits` ran
  with the sites `units` at the full size. The draw of 12 layouts will have such layouts.
- **The reason of the failure.** Section 5 has a count, one look by hand and an argument. No run
  tests the argument: a training with the sites `digits` and no cost of the weights, or with more
  neurons, was not run.
- **More than one training.** The chain `writes` has one training in each run. Whether a second
  training with other random numbers would solve a layout with the sites `digits` was not run.
- **Other tasks.** The sites `units` need causes of one form: the candidates of one digit in a set
  of cells, for each digit. For a task whose causes have another form the chain gets no sites and
  is not trained.
- **The count of the neurons between two rules** does not tell a neuron that reads two units from
  a neuron of one unit that does a part of a rule (section 4). The notes of the runs have the
  counts only, and not the weights.

## 8. The files

- `cells.py`: the training script of `../spare_places` with the line `shared` in its notes.
- `run.sh` writes a log, whose first line is its command. `runs.sh` has the runs of the logs in
  their order.
- `logs/` and `notes/`: `full_2_30_digits` and `full_4_4_digits` are the runs of section 2, with the
  chain `writes` alone. `full_2_30_units` and `full_4_4_units` are the runs of section 4, with each
  chain and the runs of the learned model.

```
./runs.sh
```

The runs need a graphics card with 16 GiB. A run with the sites `digits` takes about an hour for
its two seeds, and a run with the sites `units` about 70 minutes.
