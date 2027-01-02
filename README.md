# BDH Sudoku

This project trains a [Dragon Hatchling (BDH)](https://pathway.com/research/bdh-explainer) model on
the [Sudoku Extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme) dataset. It has a
Python package with the BDH implementation and notebooks for data exploration, error analysis and
interpretability. Scripts train and score the models.

This is an independent project. It is not affiliated with Pathway.

## Main result

The best model has an accuracy of 98.26% on the Sudoku Extreme test set after 2,048 steps. The
accuracy is the ratio of solved test puzzles to all test puzzles. The model solves a puzzle only if
all digits of its answer are correct.

The best model has 8,192 neurons and 2 layers. The weights of the best model are in the Hugging Face
repo [agostbiro/bdh-sudoku](https://huggingface.co/agostbiro/bdh-sudoku).

## Quick start

The project first did a basic hyperparameter search with models of 1, 2 and 4 layers. After that, it
continued the winner in a final run. The steps below train and score these models.

The project needs Docker, the NVIDIA Container Toolkit, the `devcontainer` command and GNU Make. It
also needs an NVIDIA graphics processing unit (GPU) with 16 GB of memory and native bf16 (bfloat16).
Run `make` on the host. The scripts of the project run in the dev container.

### 1. Make the dev container

```bash
make container
```

### 2. Download the data

This command downloads `train.csv` (about 719 MB) into the folder `data/` and tests its checksum:

```bash
make data
```

### 3. Make the split

This command makes a training set and two validation sets (selection and confirmation):

```bash
make split
```

### 4. Train the search models

This command starts the training script in the background. The script does the three search runs
with 1, 2 and 4 layers, one after another. The section [Training script](#training-script) tells how
to stop and restart it.

```bash
make train
```

### 5. Monitor the jobs

This command shows the status and the last messages each 30 seconds. Push Ctrl+C to stop the
display. The section [Training script](#training-script) tells what the status means.

```bash
make monitor
```

### 6. Score the search models

After the search, this command scores the three models on the selection set. The section
[Scores](#scores) tells how to find the winner.

```bash
make score ARGS=selection
```

### 7. Do the final run

This command continues the winner from update 50,000. The example uses the model with 2 layers.

```bash
make train CONFIG=configs/final_2.json
```

### 8. Score the final model

```bash
make score ARGS="selection final_2/named/update_00125000.pt"
```

The section [Scores](#scores) gives the next steps: the choice and the freeze of the official model
and its scores. The section [Results](#results) gives the commands that make the results and run the
results notebook.

## Environment

The dev container is the only supported setup. The [quick start](#quick-start) tells what it needs
and how to make it.

- `.devcontainer/devcontainer.json` gives the base image with its digest. It also gives the exact
  version of Python. `.devcontainer/devcontainer-lock.json` gives the digest of each dev container
  feature.
- `requirements.in` gives the direct packages. `requirements.lock` gives the version and the hashes
  of each package, also of the indirect packages.
- The package compiles a small C program with `gcc`. The Python feature installs `gcc` in the
  container.

This command makes a new container and installs the packages. If there is an old container of
this folder, the command first removes it.

```bash
make rebuild
```

After a change of `requirements.in`, this command makes `requirements.lock` again:

```bash
make lock
```

After a change of `requirements.lock` or of the container config, make a new container.

## Data and split

The project uses the dataset
[sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme), revision
`58942f96baeb572ca3127e2a9e9c70f330783d6b`. The exploration and the split use only `train.csv`. The
[quick start](#quick-start) has the command that downloads this file.

The split command in the [quick start](#quick-start) explores the data and makes the split. The
module `bdh_sudoku.split` describes the sets and has the rule and the draw.

The [data notebook](notebooks/data.ipynb) has the data exploration and the split. It reads
`train.csv` and the files in `data/split/`. This command runs the notebook from top to bottom in a
new kernel and saves its outputs:

```bash
make data-notebook
```

## Model

The module `bdh_sudoku.model` has the model and describes its calculation. The model uses the layers
of BDH-GPU from the initial [The Dragon Hatchling: The Missing Link between the Transformer and
Models of the Brain](https://arxiv.org/abs/2509.26507) paper.

It is not the exact BDH-GPU model of the paper. In the paper, a token reads only earlier tokens. In
this model, each cell reads all other cells.

The paper's model keeps a state of fixed size for each layer, from token to token. This model keeps
no such state. Between the steps, it keeps only two vectors for each cell: the current vector and
the first vector. A step uses 1, 2 or 4 layers. Each layer calculates its linear attention again
from the current vectors of all cells. As in the paper, all layers use the same weights. Thus the
number of parameters is the same with each layer count.

The model has 8,192 neurons. This gives it a number of parameters that is similar to
[TRM](https://arxiv.org/abs/2510.04871), the Tiny Recursive Model. The model has 6,317,056
parameters. That is 1.26 times TRM-MLP (5,028,866) and 0.93 times TRM-Att (6,828,034). To keep the
project short, this project did not test other sizes.

## Training

The module `bdh_sudoku.train` has the trainer. It describes the config files, the runs, the stops
and the files of a run. The folder `configs/` has these config files:

- `search_1.json`, `search_2.json` and `search_4.json` are for the search runs with 1, 2 and 4
  layers. Each run has 62,500 updates.
- Each of the files `final_1.json`, `final_2.json` and `final_4.json` continues one search run. The
  final run starts from the checkpoint at update 50,000 and ends at update 125,000.

This table has the main training settings.

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, betas 0.9 and 0.999, weight decay 0.1, gradient norm limit 1.0 |
| Learning rate | 0.001. It increases linearly for 1,000 updates and stays constant to update 50,000 (search runs) or update 100,000 (final run). After that, it decreases linearly toward 0.0001 at the end of the run. The last update uses 0.000100072 (search runs) or 0.000100036 (final run). |
| Averaged weights | Exponential moving average (EMA), decay `min(0.999, (1 + t) / (10 + t))`. `t` is the number of complete updates before this update. All scores use these weights. |
| Batch | 256 puzzles (4 groups of 64) |
| Number format | bf16 (bfloat16) autocast and `torch.compile` |
| Dropout | 0 |
| Data | Each use of a puzzle gets a new random Sudoku symmetry. The project permits no other augmentation. |

A run needs the GPU, `data/train.csv` and the split in `data/split/`. The trainer makes sure that
the split has the checksums in `bdh_sudoku.split`. For the runs of this project, use the training
script below. It also monitors the GPU and counts the time. This command starts one run with no
monitor:

```bash
make train-one CONFIG=configs/search_1.json
```

If a run stopped early and has a checkpoint, use the same command with `RESUME=1`. The run continues
from its last checkpoint.

### Training script

The module `bdh_sudoku.run_training` has the training script. It does the three search runs, one
after another, and it monitors the GPU. For each run, the script finds the last checkpoint. If the
run has no checkpoint, the run starts from its beginning. If the last checkpoint has all updates of
the run and its last progress score, the script skips the run. If not, the script uses `--resume`,
and the run continues from the last checkpoint. The trainer repeats the updates after this
checkpoint and a progress score that the stop interrupted. If all runs are complete, a new start
changes nothing, and the exit code is 0. Only one copy of the script can run at a time.

Steps 4 and 5 of the [quick start](#quick-start) have the commands that start the script in the
background and show its status. Some seconds after each start, make sure that the state is `running`
and the time is new. If the state is different or the time is old, read `runs/monitor/output.log`.
This file has the error messages of the script and the output of the trainer. During a run and its
stop, the script replaces the status file about each 15 seconds. If its state is `running` and its
time is more than 2 minutes old, the script is not active. The status file has only the active
warnings. The file `runs/monitor/messages.log` has all warnings.

After a stop, use the start command again, with no `USED_HOURS`. For a final run, give its config
file in `CONFIG`, for example `make train CONFIG=configs/final_2.json`.

This command stops the script and its run:

```bash
make stop
```

The script sends SIGTERM to the trainer and waits for its checkpoint. After that, the state is
`stopped`.

All jobs together can use 168 GPU hours. The script saves the total time in `runs/total_hours.json`,
and it stops a job before this limit. If other GPU jobs used time before the first run, give
this time for the first start. For 2 hours, use `make train USED_HOURS=2`. After that, the file has
this time. Do not give the time again. If the script cannot read the file, it stops with an error.
It does not start again from 0. During a job, the total also has a reserve of 195 seconds. If the
script dies during a job, the total can be up to about 195 seconds too high. If the trainer also
does not stop in 180 seconds, the total can be too low.

The temperature limits of the script are for the GPU of this project. The limit of this GPU is
88 °C. Thus `WARM` is 10 °C below this limit, and `HOT` is 3 °C below it. Before the first start on
a different GPU, use this command:

```bash
make gpu-limit
```

The sum of the two values is the limit of the GPU. If it is not 88 °C, change `WARM` and `HOT` in
the module to the same distances below the new limit. The script does not read the Xid errors of the
GPU driver, because the container cannot read the kernel log.

### Scores

The module `bdh_sudoku.score` has the functions for all scores. If all 81 digits of its answer are
correct, the model solves the puzzle. The progress scores are preliminary.

The module `bdh_sudoku.evaluate` has the evaluation script. It describes all scores, their files and
the freeze of the official model. If the training script is active, the evaluation script cannot
start. After the three search runs, this command scores their models on the selection set. It runs
in the background, as the training script does:

```bash
make score ARGS=selection
```

The status and the messages are in the same files as for the training script. After the last job is
complete, start the next job. After a stop, use the same command again. The results are in
`runs/scores/`, and Git ignores this folder.

The file `runs/monitor/messages.log` gives the number of solved random puzzles of each score. The
search model with the most solved random selection puzzles is the winner. If two models are equal,
the model with fewer layers wins. If the final model solves at least as many random selection
puzzles as the winner, it is the official model. If not, the search model of the winner is the
official model.

After the selection score of the final model, the jobs come in this order. For a background job,
give its arguments in `ARGS`, as in the command above. The examples use the model with 2 layers.

1. `make score ARGS="training search_2/named/update_00062500.pt"` scores the winner on 5,000
   training puzzles. If the final model is the official model, also use
   `make score ARGS="training final_2/named/update_00125000.pt"`.
2. `make freeze SCORE=NAME` freezes the official model in the foreground. `NAME` is the folder of
   its selection score in `runs/scores/`, for example `selection_final_2_125000_run1`.
3. `make freeze-analysis` saves the error analysis of the official model.
4. `make score ARGS=repeat`, `make score ARGS=confirmation`, `make score ARGS=symmetry` and
   `make score ARGS=more_passes` score the frozen model, one after another.
5. The official test is the last score. The project owner must approve it. After the approval,
   `make test-data` downloads
   [`test.csv`](https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/test.csv)
   into `data/`. Then `make score ARGS='test --approved "YYYY-MM-DD PERSON"'` does the test.
6. The section [Results](#results) gives the commands that make the public results and run the
   results notebook.

## Results

The module `bdh_sudoku.results` makes the public results from the files in `runs/`, `train.csv` and
the split. It uses only the central processing unit (CPU) and starts no training and no score. The
module describes the rules of the choice, the decisions of the project owner and the freeze of the
analysis code. This command saves the results in `results/`:

```bash
make results
```

The [results notebook](notebooks/results.ipynb) shows the results and the error analysis. This
command runs the notebook from top to bottom in a new kernel and saves its outputs:

```bash
make results-notebook
```

## Interpretability study

The [interpretability notebook](notebooks/interpretability.ipynb) shows the interpretability study
of the official model. The study asks six questions about how the model solves Sudoku puzzles. It
compares the official model with an untrained model of the same design. It uses only puzzles of the
final training set. The files in `results/interpretability/` are the public summaries of the study.
They have only values over sets of puzzles.

The GPU jobs write private job folders in `runs/interp/`. They need the dataset, the GPU, the
frozen official model and its training score. Steps 1 and 2 of the section [Scores](#scores) make
the training score and the freeze. Each job uses the lock and the GPU monitor of the training
script. The first command starts all jobs in the background, and `make monitor` shows their status.
Start the analysis only after the message "All study jobs are complete." The analysis makes the
public summaries on the CPU. The last command runs the notebook and saves its outputs:

```bash
make interpretability-jobs
make interpretability-analysis
make interpretability-notebook
```

The module `bdh_sudoku.interpretability.jobs` describes the jobs. The module
`bdh_sudoku.interpretability.summary` describes the summaries.

After the study, an exploratory test set y = 0 for the y neurons that are silent or rare. The
module `bdh_sudoku.interpretability.y_off` describes it. It needs the job folders of the study.
Its GPU jobs write private job folders in `runs/interp_extra/y_off/`. The first command starts them
in the background. Start the second command only after the message "All conditions are complete."
The second command writes the summary `results/interpretability/y_off.json`:

```bash
make interpretability-y-off
make interpretability-y-off-summary
```

The GPU jobs of the published summaries ran with the job code of commit f30fe67. At that commit,
the module had the path `src/bdh_sudoku/interp/`. The file `study.json` gives the checksums of
that job code. If the job folders come from that commit, the job script tells you to do job J0
again.

## Rule-based copy study

The [rule-based copy notebook](notebooks/rule_copy.ipynb) tests whether simple Sudoku rules explain
how the official model changes its answer grid from one step to the next. It compares a hard copy,
a soft copy and a small decision tree (fit on a grid-disjoint half of the sample) against two
baselines ("keep the current answer" and "second choice"). It uses only puzzles of the final
training set. The pre-registered measurement plan is in
[docs/rule_copy_plan.md](docs/rule_copy_plan.md), and the public summaries are in
`results/rule_copy/`. They contain only values over sets of puzzles.

The trace job writes private files in `runs/rule_copy/` and uses the lock and GPU monitor of the
training script when run on a GPU host:

```bash
make rule-copy-jobs
make rule-copy-analysis
make rule-copy-notebook
```

The module `bdh_sudoku.rule_copy.jobs` describes the trace job. The module
`bdh_sudoku.rule_copy.summary` describes the public summaries. The exploratory module
`bdh_sudoku.rule_copy.probabilistic` has the independent, human-readable probabilistic Sudoku rule
copy (2-layer BDH-inspired step transition rules, dual-memory standalone solver, and purely parallel
continuous reflection model). You can run the standalone solver directly without PyTorch or model
weights:

```bash
python -m bdh_sudoku.rule_copy.probabilistic --file data/train.csv --limit 10
```

## Backtracking model

The [backtracking notebook](notebooks/backtracking.ipynb) shows a second model. It is a model of
the BDH family that solves a Sudoku with a backtracking search inside the model. Nobody trained
it: the module `bdh_sudoku.backtracking.circuit` writes each weight. The last four parts of this
section have other rules for its guess. In the last two of them gradient descent learns the rule,
and a program still writes the rest of the model. This part of the project does
not use the split, the trained models or the rules of the official test. It never reads
`test.csv`. The parts of the search that know nothing about Sudoku are in
`bdh_sudoku.backtracking.parts` (see "Maze model" below).

- The state is the output of each neuron and one matrix of synapses. One round has four lines:
  the input over a graph of neurons, linear attention on the synapses, the gated output and the
  Hebbian rule. `bdh_sudoku.backtracking.kernel` has these lines.
- The model reads the puzzle as a sequence of 81 tokens, one token in each round. A token is the
  digit of a cell, 0 for an empty cell. Nothing outside the model sets a neuron. The Hebbian rule
  writes each clue to a synapse in the round of its token, and the token of the last cell starts
  the search.
- The memory of the search is in the synapses: the clues, the removed candidates, the list of
  what each level of the search removed, the guesses and the current level. At each rest of the
  search, the outputs of all neurons can be set to 0 and the model goes on from the synapses.
- The model stops by itself: when the grid is full, a round does not change the state. The model
  has no limit of rounds.
- The model has 12,178 neurons. It solves all 3,831,994 puzzles of `train.csv`. The model has no
  learned weights, thus each of these puzzles is a test puzzle for it.

The model reads a token in the way of the trained model of this project, with some differences:

| | Trained model | Backtracking model |
|---|---|---|
| Token | The digit of a cell, 0 for an empty cell | The same |
| Vector of a token | Digit embedding plus cell embedding | The same |
| Size and numbers | 256 learned numbers, then a LayerNorm | 28 whole numbers that a program wrote, no LayerNorm |
| From the vector to the neurons | A matrix and a ReLU, in each layer, on the current vector of each cell | A matrix (the encoder) and a ReLU, one time for each token |
| Time | All 81 tokens at the same time, one set of neuron activity for each cell | One token in each round, one set of neurons for the whole grid |
| How the cells meet | Attention between the cells in each layer | Each token with a digit writes a synapse, and the search reads the synapses |
| Later input | The vectors of the tokens are added again after each step | No input after the last token |

The activity of a token is added to the output y of the neurons and not to their input x. With
empty synapses, each gate of this model is closed, and an input to x could not start anything.

This command runs the model on all puzzles of `train.csv`. It uses only the CPU, with a fast form
of the round in C (`kernel.c`) that gives the same numbers. The script gives each puzzle a limit
of 4,000,000 rounds, so that it ends in a known time. It writes the result of each puzzle to
`runs/backtracking/train.npz` and the public summary to `results/backtracking/summary.json`:

```bash
make backtracking
```

This command runs the notebook. The notebook reads the public summary. It also runs the model on
some puzzles and compares the forms of the round:

```bash
make backtracking-notebook
```

The module `bdh_sudoku.backtracking.search` has the same search as a normal program. The tests
use it to check each guess of the model.

### A guess from the four causes of a candidate

The model above makes its guess in the first cell with 2 candidates. `circuit.build` can make a
second form of the model, with an order of the classes of `bdh_sudoku.backtracking.choice`. This
form chooses its guess with a rule that reads the four causes of each candidate: its cell, and
the places of its digit in the row, in the column and in the box. A cause with exactly 2
candidates is a pair, and the rule has four classes of candidates, by the pairs among the four
causes of a candidate. The classes are chosen by hand. Their order comes from a count over
puzzles and their answers (`answers.choice_costs`). The count runs plain searches with random
guesses, whose rules are the causes that the answers give, and it reads no teacher. 6 of 6
counts at 81 cells give the same order. A program writes the weights of the new neurons from
this order: no training ran. The search, its memory in the synapses and its timing do not
change. This form has 17,204 neurons. On 199,391 puzzles of the second half of `train.csv`, it
takes back 28.15 guesses for a puzzle and the model above 53.70 (47.6% fewer), it needs 42.9%
fewer rounds, and each answer is right. In a run of 1,992 puzzles with each of the 24 orders of
the classes, the model with this order takes back the fewest guesses. On each of the 3,831,994
puzzles of `train.csv`, this form ends with a right answer. The notebook, `make backtracking`
and the models of the later sections (the maze, SAT and the three tasks) use the model above.
`experiments/guess_causes/README.md` has the rule, the count and the runs.

### Classes of the guess from a count in turns

The four classes of the rule above were chosen by hand. `bdh_sudoku.backtracking.patterns` lets a
count make the classes. It gives each candidate a pattern: the number of the candidates of each
of its four causes, up to a cap of 4. It measures what a first guess with each pattern costs,
and it puts the patterns in the order of this cost: a pattern starts a new class if the count is
sure that it costs more than a pattern of the class so far. The count runs in turns: after the
first turn, its searches guess with the classes of the turn before. It reads puzzles and their
answers, and no teacher. On 19,955 puzzles of the second half of `train.csv` that no count and
no check of this part read, the classes of three counts take back 1.1% to 5.4% more guesses than
the four classes, and 45.2% to 47.4% fewer than the rule of the model above. The classes of the
first turn alone, whose searches guess at random, take back 31.7% to 32.8% more than the four
classes. No model has the counted classes: this part has plain searches only, and no training
ran. `experiments/guess_turns/README.md` has the count and the runs.

### A learned score for the guess

The classes above were chosen by hand, or come from a count of patterns whose form was chosen by
hand. `bdh_sudoku.backtracking.scored` has a small net that gives each candidate a cost. The net
reads how many candidates each of the four causes of the candidate has: no class is given, and no
cap. `bdh_sudoku.backtracking.learned` sets its weights by gradient descent, in turns, from the
costs of first guesses that plain searches measure. It reads puzzles and their answers, and no
teacher. `circuit.build(3, score=...)` writes the net into the model as neurons, so the model makes
the guess itself. On 19,645 puzzles of the second half of `train.csv` that no training and no check
of this part read, and with which no choice of it was made, plain searches with the last scores of
six trainings take back 1.7% to 11.0% fewer guesses than the four classes: each of the six is
ahead, and the scores of two trainings differ by several percent. The model was run with the scores
of three of the trainings, and has 44,351 to 49,454 neurons with them. On 199,391 puzzles that no
training read, each of its runs ends with a correct grid that has the clues, and it takes back 4.4%
to 10.6% fewer guesses than the model with the four classes. What the net reads was still chosen by
hand. `experiments/guess_learned/README.md` has the training and the runs.

### A layout of the net from the graph of the causes

What the net above reads, and which causes share their weights, were chosen by hand.
`bdh_sudoku.backtracking.relayed` takes this layout from the graph of the causes: the candidates,
the causes, and which candidate is in which cause. A rule that knows no cell, no row and no box says
which causes are of one kind, and the causes of one kind share their weights: for Sudoku it finds
the cells, the rows with the columns, and the boxes. A candidate reads the causes that it is in, and
in a second form of the net it also hears what the other candidates of its causes send.
`bdh_sudoku.backtracking.costed` sets the weights by gradient descent, in turns, from the costs of
first guesses that plain searches measure, with no teacher. Two bars were stated before the
trainings ran: the net that reads only was to be no worse than the learned score above, and the net
that also hears was to be better than the net that reads only. With a first form of the loss, the
first bar is missed (+12.6% guesses taken back, as a mean of six trainings on the puzzles of their
checks) and the second is met. A control with the layout by hand says that the fault was in the
loss. With a second form of the loss, chosen after these results, both bars are met: the net that
reads only takes back 8.1% fewer guesses than the learned score above, as a mean of six trainings on
the puzzles of their checks, and the net that also hears takes back 50.8% fewer than the learned
score. On 19,450 puzzles of the second half of `train.csv` with which no choice of this part or of
the part above was made, and which no training and no search of a check of either read, plain
searches with the six nets that also hear take back 52.1% to 57.7% fewer guesses than the four
classes, and 45.9% to 55.8% fewer than the learned score above of the same seed. `circuit.build(3,
score=...)` writes such a net into the model as neurons. The model was run with three of the nets
and has 80,172 neurons. On the same puzzles, each of its runs ends with a correct grid that has the
clues, and it takes back 53.5% to 57.7% fewer guesses than the model with the four classes. The form
of the net and of the training is still chosen by hand, and the training runs outside the model: the
next part moves it into the module of the inner neurons. `experiments/guess_relayed/README.md` has
the layout, the training and the runs.

### The guess as a chain of the module of the inner neurons

The training of the net above ran outside the model, and a program built a model around each
trained net. Now the model for three tasks has the neurons of the net before a training, in a fixed
form: for each candidate 16 numbers to send, 48 marks and 15 levels. It has 89,139 neurons, against
21,145 with no net, and with no score its guess is the first open candidate. The module of the
inner neurons (below) trains the guess as one more chain of Sudoku, with a new method `cost`. The
method runs the training of `costed` with the puzzles and the answers of the chain, makes a table
of weights for each of the seven blocks of the net (`relayed.tables`), and checks in states of
searches that each neuron of these blocks has, with its table, the output of the learned rule.
`inner.wire` then puts the tables into the model: a training changes weights of the model, and no
neuron. Three bars and one comparison were stated before the runs. For each of six seeds, the
training in the module gives the score of the training above with the same seed, number for number:
these are the same trainings, and no new measure of the rule. No state of a check is wrong (0 of
3,600). On the 2,000 puzzles of the check of each seed, the model with the tables ends each run
with a correct grid that has the clues, and for each puzzle it makes, guess by guess, the guesses
of the plain search with the learned rule: it takes back 25,658 guesses as a mean of the six seeds.
For the seed 0, the model with the net takes back 162,796 guesses before its training and 27,300
after it, and the model with no net takes back 111,320. The same counts hold with the learned
weights of a saved run for the other chains. One more run of the module trains the chains of Sudoku
together, from 2,000 puzzles and their answers, for the seed 0: the model with its tables takes
back the same 27,300 guesses. The search of a model with the net waits 3 rounds longer at each
rest. On 3,000 mazes and 1,000 formulas, each model with the net still has the answer and each move
or guess of the normal programs, and the mean of the rounds of a run of a set is 5.0% to 19.4%
higher. This part changes where the weights of the guess come from. The form of the net, the
numbers of its neurons, and the numbers and the loss of the training are still chosen by hand.
`experiments/guess_inside/README.md` has the trainings and the runs.

### The block `naked` of Sudoku from puzzles and answers

The Sudoku of the model with the net has 13 blocks that learn: a block is a set of neurons with the
neurons that they read. The chains `writes`, `conflict` and `guess` have 12 of them. The last one,
`naked`, says that a candidate is the only one of its cell: the answer neurons read it, and so do
the neurons that remove candidates. Its learned weights still came from a training with the teacher,
the rule function of the normal search program (`trained.py`), and the model of the run above had
its hand-written weights. It is now a fourth chain of the module (`inner.ANSWER_NAKED`). It has no
inner neuron: each of its neurons has a target in each example. Its states are those of the two rule
chains: random states made from puzzles and their answers, and states with few candidates, which
need no puzzle. Its target comes from the causes that the answers give: the candidate is alive, and
no other candidate of the cause of its cell is. No two weights are shared: at 81 cells each of its
729 neurons can read each of the 729 candidates, and the training finds the 9 that it needs.

The chain is solved for each of 6 seeds at 16 cells and for each of 6 seeds at 81 cells: the
training gives whole numbers that are right in each example of its own (0 of 6,480,000 wrong at each
size) and in each example of the teacher (0 of 6,592,327 and 0 of 6,951,161), which is a check after
the training: its states with few candidates are those of the training again. Each time the table is
the hand-written one, weight for weight. At 16 cells the first training of a seed solves the chain.
At 81 cells it does for 3 of the 6 seeds: the module stopped 5 trainings at its first check, with
more than a tenth of the examples far from their targets, and the next training of the seed
followed, with other random batches of the same examples: 2, 2 and 4 trainings for the three other
seeds. In a control with no such stop, the first training solves the chain for each of the 6 seeds:
for this chain the stop comes too early. One run of the module trains the four chains together, for
the seed 0 at 81 cells and for three seeds at 16 cells. At 81 cells, the model with the tables of
the 13 blocks takes back the same 27,300 guesses on the 2,000 puzzles of its check, and it makes,
guess by guess, the guesses of the plain search.

So no state and no target of a training of this Sudoku comes from the teacher. Still by hand: the
sum that makes the target from the causes, in which the numbers of the candidates say which cause is
a cell, and each choice that the parts above name. The chain is for the model with the net. In the
model with no net, the blocks `naked` and `can_branch` of Sudoku are in no chain, and their learned
weights are still those of a training with the teacher. The formulas and the maze have chains
with no teacher since later steps: the parts "The formulas from formulas and their answers" and
"The maze from mazes and their ways out" below have them. Section 5 of
`experiments/guess_inside/README.md` has the runs.

## Maze model

The [maze notebook](notebooks/maze.ipynb) shows a third model. It is a model of the BDH family
that finds the way out of a maze with a depth-first search inside the model. Nobody trained it.
It answers one question: do the parts of the search of the backtracking model work on a second
task?

- The module `bdh_sudoku.backtracking.parts` has the parts that know nothing about a task: the
  start of a run, the facts in the synapses, the stack of levels, the detector of a rest and the
  stop. The backtracking model and the maze model call the same code.
- The module `bdh_sudoku.backtracking.maze` adds the maze. The four neighbor relations of the
  grid are edges of the graph, and the walls close them. A move is a guess that opens a level,
  and a dead end takes the move back.
- The model reads the maze as a sequence of tokens, one token in each round: free, wall, start
  or goal for each cell. The same code runs the rounds of the two models (`kernel.py` and
  `kernel.c`).
- The function `maze.escape` is the same search as a normal program. The model makes the same
  moves in the same order on all 222,000 random mazes of the comparison. 40,421 of these mazes
  have no way out. The grids have from 8 by 8 to 31 by 31 cells, and the models have from 1,621
  to 24,046 neurons.
- A model for a large grid also walks each smaller maze: the smaller maze goes into a corner of
  the grid, with walls around it.
- The way of the model is not always the shortest way. It is the way of a depth-first search
  that tries the directions in the order up, right, down, left.

This command compares the model with the program on the 222,000 mazes. It uses only the CPU and
writes the counts to `results/maze/summary.json`:

```bash
make maze
```

This command runs the notebook. The notebook reads the counts. It also runs the model on some
mazes and compares the forms of the round:

```bash
make maze-notebook
```

## SAT model

The [SAT notebook](notebooks/sat.ipynb) shows a fourth model. It is a model of the BDH family
that solves a SAT problem with a backtracking search inside the model. Nobody trained it. The
models for Sudoku and for the maze read a grid: each token has a fixed place, and the relations
between the cells are weights of the graph. The SAT model answers one question: does the same
search work with none of the two?

- The model reads a formula as a stream of tokens, one token in each round: the literals of
  each clause, a token that closes the clause, and a token for the end. A token has no place.
  The model counts the clauses by itself, and a stream can have any length.
- The weights are the same for each formula. No weight says which literal is in which clause.
  While the model reads, the Hebbian rule writes the formula to the synapses: a synapse for each
  pair of a clause and a literal, in two directions.
- The rule of the search is "a clause with one literal that is not false makes this literal
  true". The model reads it from the synapses by attention. One direction gives each clause the
  number of its literals that are not false. The other direction gives each literal the clauses
  in which it is the last one.
- The search is made of the parts of `bdh_sudoku.backtracking.parts`, with no change to them:
  the stack of levels, the entries of a level, the detector of a rest and the stop.
- The function `sat.dpll` is the same search as a normal program. The model makes the same
  guesses in the same order on all 262,000 random formulas of the comparison. 81,078 of these
  formulas have no solution. The formulas have from 10 to 50 variables and up to 240 clauses,
  and the models have from 577 to 2,679 neurons.
- One model takes each formula up to its numbers of variables and clauses.
- The search is the simplest backtracking search, with a fixed order of the guesses. It is slow
  on hard formulas, and a search can be too long for a computer: with n variables it can need
  about 2^n guesses. The programs that run the model hold each number in 64 bits.
- As means of the runs, about 4% of the neurons have an output and from 12% to 18% have an
  input. The BDH paper measures about 5% on a language model. This number is a measurement, not
  a part of the definition of the family.

This command compares the model with the program on the 262,000 formulas. It uses only the CPU
and writes the counts to `results/sat/summary.json`:

```bash
make sat
```

This command runs the notebook. The notebook reads the counts. It also runs the model on some
formulas and compares the forms of the round:

```bash
make sat-notebook
```

## Model for three tasks

The [shared model notebook](notebooks/shared.ipynb) shows a fifth model. It is one model of the
BDH family that does the three tasks of the models above: it solves a Sudoku, it finds the way
out of a maze, and it solves a SAT problem. Nobody trained it: the module
`bdh_sudoku.backtracking.shared` writes each weight. The three models above get a problem as
tokens that are made for their task. This model answers two questions: can one graph do the
three tasks with one search, and can it read each problem as plain text?

- The input is a text in ASCII. A token is one character, and the model reads one character in
  each round. A character has no place. The three kinds of text, each one on one line:

  ```text
  5 3 . . 7 . . . . 6 . . 1 9 5 . . .      (and so on: 81 symbols, a dot for an empty cell)
  . # . . . . # . # . S . . # G . # . # .
  BEGIN not-x1 x2 CLOSE not-x1 x3 CLOSE not-x2 not-x3 x4 CLOSE END
  ```

- The model counts the cells of a grid by itself. It reads the words `CLOSE`, `END` and `not-`
  letter by letter, and the number of a variable digit by digit. Of the word `BEGIN` it reads
  only the letter `B`, which opens the reading of a formula. While the model reads, the Hebbian
  rule writes the problem to the synapses.
- The text does not say which task it is. The model finds the task after the end of the text:
  in the first round after it for a formula, and one round later for a grid. A text that ends
  with the word `END` is a formula. A grid with the letter `S` is a maze, and a grid with no
  `S` is a Sudoku.
- The three tasks use one search. The stack of levels, the detector of a rest, the pulses of a
  guess and of a step back and the two ends are the same neurons for each task. Each task has
  its own rule neurons. In a run of one task, the rule neurons of the two other tasks have no
  output.
- The run of a task is the run of the model for this task alone, some rounds later: the same
  answer, and the same guesses or moves in the same order. One thing is different for the maze:
  the search waits 5 rounds at each rest, and the model for the maze alone waits 3 rounds.
- The model of the comparison is for a Sudoku of 9 by 9, a maze of 16 by 16, and formulas with
  up to 50 variables and 240 clauses. It has 21,145 neurons. The three models for one task with
  these sizes have 21,278 neurons together: this model has the search one time, and the reading
  of a text is new.
- This model solves all 3,831,994 puzzles of `train.csv`. On each of them, the run has the
  answer and the numbers of guesses of the backtracking model, and 84 rounds more: 80 rounds
  for the spaces of the text, and 4 rounds for the start of the search. For the first 2,000
  puzzles, each guess is the guess of the normal program `search.search`.
- The model makes the moves of the normal program `maze.escape` in the same order on all 222,000
  random mazes of the comparison. 40,421 of them have no way out. The 2,000 mazes of 31 by 31
  are larger than the grid of the model. A second model with a larger grid for the maze runs
  them. It has 40,180 neurons.
- The model makes the guesses of the normal program `sat.dpll` in the same order on all 262,000
  random formulas of the comparison. 81,078 of them have no solution. The program gets the 50
  variables of the model for each formula. 260,000 of the formulas are from sets with fewer
  variables. A variable that is in no clause has no value: the model and this program guess a
  value for it when the search comes to it.
- The model does not check the text. A text that ends in a wrong place starts no task. Other
  errors have no defined result: some wrong texts start a task. The sizes are in the weights: a
  smaller maze gets walls around it, and the search of a formula can guess values for
  variables that the formula does not use.
- A run takes more time than a run of a model for one task. In one measurement, it takes about
  1.5 times as long for a Sudoku, 2 times for a formula with 50 variables and 5 times for a
  maze of 16 by 16.
- As means of the runs, from 0.1% to 1.7% of the neurons have an output and from 1.3% to 5.0%
  have an input. The BDH paper measures about 5% on a language model. This number is a
  measurement, not a part of the definition of the family.

This command compares the model with the three programs. It uses only the CPU, it reads
`train.csv` and writes the counts to `results/shared/summary.json`:

```bash
make shared
```

This command runs the notebook. The notebook reads the counts. It also runs a small model on
one example of each task and compares the forms of the round:

```bash
make shared-notebook
```

## Trained rules of the model for three tasks

The [trained rules notebook](notebooks/trained.ipynb) shows a second version of the model for
three tasks. In the first version, a program writes each weight. Here a training finds the
weights of the rules of the three tasks (`bdh_sudoku.backtracking.trained`). The reading of the
text and the search stay written by hand: these are the parts that the three tasks share.

- **What the training learns.** The input weights of the rule neurons of each task: the edges
  of the graph gx that come to these neurons. A rule neuron says what follows from a state, if
  a state has a conflict, or which guess is the next one. In the model of the comparison, 236,102
  of the 272,679 edges of gx are learned (87%). The hand-written code gets these weights from
  tables: which cells are in one unit, which cells are neighbors, and the order of the guesses.
  A neuron that learns gets no such table. It can read each neuron of its source groups, and
  each of its weights is 0 at the start.
- **What stays written by hand.** The reading of the text, the search, the gates (gy), the
  places of the synapses (gs), and the inputs that the neurons of the memory get from the
  search. The choice of the groups that a rule neuron can read is by hand too.
- **The teacher** is the normal program of each task. It gives the number that each rule neuron
  must have in a state of the search. An example is one state. The training does not start
  from problems and answers only: the model learns the connections of a rule, and not the idea
  of the rule.
- **The examples** are of three kinds: the states of the searches of made-up problems, random
  states, and practice examples for a part of the rule neurons. In a state, the search of a
  maze is in one cell, and a Sudoku has one cell for the next guess at most. Most practice
  examples have many such cells at a time, and the rule of the program gives the answer. The
  training makes up its own problems. 24 of its 2,000 formulas are also formulas of the
  comparison: short ones, mostly the empty formula. No maze and no puzzle of the training is
  in the comparison.
- **The training** is gradient descent from weights of 0. The model needs whole numbers. Thus a
  second part of the training rounds the weights in each step. It stops when the rounded weights
  give each training example exactly.
- **The result.** The rule neurons of the model of the comparison learn in 24 blocks. A block
  is a set of rule neurons that learn from the same source groups. Each block gives each
  training example and each test example exactly. 18 blocks learned the hand-written weights:
  each weight is the same. The other 6 learned other weights that give the same numbers in
  each example. For example, a neuron does not learn a weight from a neuron that is 0 in each
  state. An example is a state. In the rounds between two states, one learned neuron of the
  Sudoku has other outputs than the hand-written one, and the runs stay the same.
- **The comparison.** The trained model runs the problems of the comparison of the model above.
  It solves all 3,831,994 puzzles of `train.csv`. On each of them, the run has the answer, the
  numbers of guesses and the number of rounds of the model with the hand-written weights. For
  the first 2,000 puzzles, each guess is the guess of the normal program. The model makes the
  moves of the normal program in the same order on all 222,000 mazes, and the guesses of the
  normal program in the same order on all 262,000 formulas. The 2,000 mazes of 31 by 31 need a
  second model, and its maze neurons have their own training.
- **What each kind of example is for.** An experiment trains each block again with a part of
  the kinds. With the states of searches only, 15 of the 24 blocks are wrong in some states of
  other searches. With the random states too, one block is: the one that chooses the digit of
  a guess of a Sudoku, in 20% of these states. Its training did not end: its weights are wrong
  in 19% of its own examples too. With the practice examples too, its training finds exact
  weights, and each block is exact in each test. The experiment has one run. It does not show
  if more steps find exact weights for this block without the practice examples.
- **Limits.** The teacher names the role of each neuron. The random states and the practice
  examples were designed with knowledge of the rules. Exact on examples is no proof, and no
  example shows the rounds between two states. The weights are for one size: another grid of
  the maze needs a new training. A training on a graphics card does not give the same numbers
  in each run, and the weights file of the repository is the record of this run.

This command compares the trained model with the three programs. It uses the weights of
`results/trained/weights.npz` and only the CPU, and it writes the counts to
`results/trained/summary.json`:

```bash
make trained
```

This command trains the weights again, on a graphics card if there is one, and then does the
comparison. It also writes `results/trained/training.json`. The new weights replace the old
files when the comparison ends:

```bash
make trained-again
```

This command does the experiment with the kinds of examples and writes
`results/trained/kinds.json`:

```bash
make trained-kinds
```

This command runs the notebook. The notebook reads these files. It also trains a small model
on the CPU and compares it with the three programs:

```bash
make trained-notebook
```

## Inner neurons: rule neurons that learn with no target

The [inner neurons notebook](notebooks/inner.ipynb) shows the next step of the training of the
rules. In the section above, the teacher gives each rule neuron a target in each example: the
number that the neuron must have. Thus the teacher names the role of each neuron. Here a part
of the rule neurons gets no target (`bdh_sudoku.backtracking.inner`).

- **Inner neurons.** A rule neuron keeps its target if a hand-written part of the model reads
  it: the search, the memory or the answer. This part needs a fixed meaning. Each other rule
  neuron is an inner neuron: only learned neurons read it, and no example says what it must
  say. One block is an exception: the `force` neurons of SAT keep their target, because each
  of them has its own gate to the memory. A chain is a set of blocks that learn together: one
  or more blocks of inner neurons, and the blocks with a target that read them. The model has
  6 chains: 3 of Sudoku, 1 of the maze and 2 of SAT. In the model of the comparison, 5,335 of
  the 9,119 rule neurons are in inner blocks. The training gave weights to 3,287 of them (see
  below).
- **Three methods.** In the run of this section, each chain has one of three methods of
  training. A fourth method has a run of its own, with the option `--shared` (below). 3
  chains have gradient descent on the error of the targets at the ends of the chain. The
  error goes back to the
  inner neurons through the weights between them (backpropagation). The training starts with
  4 times as many inner neurons as the model has places for them, and with random weights. A
  cost of the size of each weight removes the neurons that the examples do not need. A last
  part makes each weight a whole number. The 2 chains for a conflict have the method `build`,
  which uses no gradient. It makes one inner neuron after the other. Each new neuron starts
  from one example that is still wrong, and it keeps only the input weights that the examples
  need. At the end, each neuron that the examples do not need leaves. The chain for the cell
  of a guess of Sudoku has the method `derive` (next point). With each method, a chain is
  solved if its inner neurons fit into the places of the model, and its whole numbers give
  each training example exactly.
- **The method `derive`.** The chain for the cell of a guess has four blocks of inner neurons
  in three layers, and gradient descent on the whole chain gives up its inner neurons. The
  method takes the chain apart. First it finds which neurons with a target can share an
  inner neuron: these are the cells of the Sudoku, which no example names. For this, it makes
  states itself and asks the teacher for their targets. The two blocks that count the
  candidates of a cell do not learn weight by weight: the method tries a short list of
  settings, the same for each cell. This is an assumption about the rule. The neurons that
  pick the first cell then learn with gradient descent, each neuron alone, from targets that
  the method adds up from the targets at the end of the chain.
- **A fourth method, in a model of its own.** The module also has the method `shared`:
  gradient descent on a whole chain, in which each cell has the same weights. It takes no
  chain apart and has no list of settings. It solves the chain of the maze with each of 3
  sets of examples, in the small model and at 16 by 16: the training has 3 by 4 cells, and
  its weights go to a grid of each size. It solves the chain for the cell of a guess with
  each of 3 sets of examples, in the small model and at the full size. A part of its
  trainings of this chain fails: 15 of 36 solve it in the small model, and 7 of 12 at the
  full size. In an earlier version, 3 of 24 and 2 of 34 did, and one set at the full size
  was not solved after 24 trainings. Since then, the training chooses which kind of neuron
  does which work, the spare neurons leave one after the other while the training is
  right, and the chain has a smaller cost of the size of a weight. This cost fits the full
  size: the small model does better with the larger one. Models with these weights ran
  against the programs: the same moves on each of 6,000 mazes, for each of the 3 sets of
  examples, and, for each of the 3 sets of Sudoku, each of 191,600 puzzles of `train.csv`
  solved, with the guesses of the program in each of the 2,000 that the comparison reads.
  The method also has the four other chains of the model. Three of them are the hidden
  singles of Sudoku and the two chains of SAT. For these chains, each digit, each variable
  or each clause has the same weights: the order of the neurons says which neuron is of
  which digit, variable or clause. It solves each of the three with each of 3 sets of
  examples, in the small model and at the full size. The chain for a conflict of SAT trains with 8
  clauses, and its weights go to 240 clauses. With the 240 clauses, 14 of 24 trainings
  solve this chain and the 10 others stop in the search: none of 6 tested changes of one
  setting let each training pass. Models with these weights ran against the
  programs, for each of the 3 sets: the answer and the guesses of the program in each of
  10,000 formulas, and each of 191,600 puzzles of `train.csv` solved. The fourth chain
  is the conflict of Sudoku. With a digit as the place that has the same weights, no
  training solved it at 81 cells, and 14 of 18 trainings solved it in the small model (1
  of 18 before two changes of the training). Its places are now the causes of a conflict:
  the candidates of a cell, and those of a digit in a row, a column or a box. A state has
  a conflict if each candidate of one cause is gone. The method is not told the causes.
  It finds them by asking the teacher, as it does for the cell of a guess: about 380,000
  states at 81 cells. With these places, 18 of 18 trainings solved the chain in the small
  model, and 12 of 12 at 81 cells. For each of 3 sets of examples, a model with these
  weights solved each of 191,600 puzzles of `train.csv`, with the guesses of the program
  in each of the 2,000 that the comparison reads. In this chain, the search gives a large
  part of the rule, which candidates belong together, and the training gives the values
  of 45 kinds of weights. With the option `--shared`, the script trains each of the six
  chains with this method and puts the weights of each solved chain into one model. In
  each of 3 runs, with 3 sets of examples, each chain was solved: 8,187 of the 9,119
  rule neurons of the model have the weights of the run, and the other 932 are in no
  chain. A chain needed 1 to 3 trainings. In 7 of the 19 tables of these weights, the
  method gave the table of the training of the section above, number for number. In
  each run, the model solved each of the 191,600 puzzles of the sample of `train.csv`,
  and each run of a puzzle ended as the run of the hand-written model for Sudoku alone.
  In the 2,000 puzzles whose guesses the comparison reads, each guess was the guess of
  the program. The model made the moves of the program on each of 11,000 mazes, and the
  guesses of the program on each of 13,100 formulas. The 100 mazes of 31 by 31 of the
  sample have a second model, for which the chain of the maze trains again: it made the
  moves of the program on each of them. The weights of the first run are in
  `results/inner/shared_weights.npz`. Without this option, and without the option
  `--answers` of a point below, the script, its saved results and the notebook do not use
  the method (`experiments/shared_weights/README.md`).
- **A try with no teacher for the rules of Sudoku.** The scripts of `experiments/answer_targets`
  train the two rule chains of Sudoku with no target of the teacher. They are tries, and the
  module has taken a part of them: see the next point. A search reads the answers of puzzles and
  returns the sets of candidates of which each answer has exactly one. In each run with 150 to
  2,000 answers of 81 cells (3 seeds for each number), these were the 324 causes of a conflict:
  the cells, and each digit in each row, column and box. The search is told this form of a
  cause. It is not told what a row or a box is. The causes are the places with the same weights
  of the conflict chain, and they give its targets. With no question to the teacher and with no
  state of a search, 18 of 18 trainings in the small model and 12 of 12 at 81 cells were right
  in each example of the teacher. With states of the searches of the normal program too, the
  counts are the same. A model with the tables of each of these 24 trainings at 81 cells ran
  1,000 puzzles of `train.csv`: each run ended with a correct grid, with the answer of the
  hand-written model and with its numbers of guesses, of guesses taken back and of rounds of the
  search. With targets that come straight from the answer of each puzzle, 18 of 18 trainings in
  the small model and 19 of 24 at 81 cells were right in each example of the teacher. These runs
  have the causes as the places with the same weights, states of searches, and one new hand-made
  number: a weight of 0.1 for the examples whose target a rule cannot always find. The chain of
  the hidden singles learns from the causes too, with a hand-written rule that makes its targets
  from them. For each of 3 seeds in the small model and 3 at 81 cells, the first training was
  right in each example of the teacher, and a model at 81 cells with both learned rule chains,
  each trained with no state of a search, ran the 1,000 puzzles with the answers and the counts
  of the hand-written model. The target of the chain for the cell of a guess is the way of the
  search, with no row, no column and no box in it, and no answer says which cell a guess is for.
  A measurement with a plain search and no neuron tried other rules for this guess. A rule that
  guesses the candidate that is most often the digit of the answer is right in 60% of its
  guesses where a digit can be right, and the rule of the teacher in 49%. On 6,000 puzzles, the
  searches of that rule still take back 46% more guesses than those of the teacher. A search can
  count the cost of a first guess itself. A rule from a table of these costs takes back 48%
  fewer guesses than the rule of the teacher, and 47% fewer if random guesses are in the place
  of the rule of the teacher in the count. No neuron learns such a rule here: the chain for the
  guess reads the candidates of one cell, and the rule reads more. With what the chain reads,
  the cost of a first guess says one thing: if a guess is first for a cell with 2 candidates, or
  for a cell with more. At 81 cells it says a cell with 2 candidates, which is the rule of the
  teacher, and the chain learns the guesses of this order with no target of the teacher (the
  next point has the run). For the conflict chain, the tries also take one hand-made choice of
  the layout away at a time, in the small model, with 18 trainings a run and the examples of the
  teacher. The chain of the module solved 18 of 18. With no shared weights of the causes, 2 of
  18 trainings solved the chain, and with no limit of the weights to `sound`, 10 of 18. With the
  four numbers of the method in the place of those of the chain (the rate, the cost, the steps,
  and no new weights for idle neurons), 18 of 18 did. Four of these runs have a copy at 81
  cells, with 12 trainings a run: the chain of the module solved 12 of 12 (these are the 12
  trainings at 81 cells of the bullet above again, and no second measurement), with no limit of
  the weights to `sound` 5 of 12 did, with no limit of the weights for the candidates 8 of 12,
  and with the four numbers of the method 12 of 12 (`experiments/answer_targets/README.md`).
- **Puzzles and answers as a source in the module.** The module has taken the search for the
  causes and the targets that the causes give from these tries
  (`bdh_sudoku.backtracking.answers`). A chain now says where its examples come from: the
  teacher, or puzzles and their answers. With the option `--answers`, the script trains each
  of the six chains with the method `shared`, and the three chains of Sudoku have the second
  source: the hidden singles, the conflict, and the cell of a guess. Their training reads
  2,000 puzzles of the first half of `train.csv` and their answers. It gets no state of a
  search, no target of the teacher, and no answer of the teacher to a question. The search
  finds the 324 causes in the answers. The causes give the targets of the two rule chains,
  and they are the places with the same weights of the conflict chain. The states are random
  states made from the puzzles and their answers, and random states with few candidates,
  which need no puzzle. A chain has no training if an answer of other puzzles does not fit a
  cause: the answers were then too few. A chain is solved if its whole numbers are right in
  each of its own examples and its inner neurons fit the places of the model. The examples
  of the conflict chain also have 3,240 states with one cause alone, whose targets the
  causes give too. The teacher is a check after the training, and it does not choose the
  result. In the saved run, the first training solved each of the two rule chains. Each was
  right in each of its 900,000 examples, and in each of the 180,000 examples of its test:
  60,000 states made from 400 other puzzles, of the second half of the file, and 120,000
  states with few candidates. Then each was right in each of the 965,874 examples of the
  teacher and in each of the 192,566 examples of its test. Not each state of these checks is
  new to a chain. 600,000 and 120,000 of the states of the teacher are the states with few
  candidates of the chain again, with targets that the teacher made. Of its other 365,874
  states, which come from its searches and its own random draws, 1,979 have the candidates
  of a state of the training, which is all that the conflict chain reads, and 40 have its
  clues and its guess too, which the chain for the hidden singles reads as well. So the
  teacher checks the conflict chain in about 364,000 states that its training did not have.
  In the test of a chain, 11 of the 60,000 states made from other puzzles have the
  candidates of a state of the training, and 14,283 of the 120,000 states with few
  candidates do: 5 and 10,128 have its clues and its guess too
  (`experiments/answer_targets/repeats.py`). With two other seeds, for these two chains
  alone, the first training solved each chain again, with no wrong example of the teacher.
  The chain for the cell of a guess gets its targets from a count. A plain search with the
  causes as its rules and with random guesses counts what a first guess costs in a cell with
  2 candidates, and in a cell with more. At 81 cells it costs less in a cell with 2
  candidates. The targets are then the guesses of the search program, and no part of the
  training reads the rule of that program. The lesson has the states of the two rule chains,
  an example of two states for each of them, and 263,898 states with one cell alone or with
  two cells alone. In the saved run the fifth training solved the chain: the 4 before it
  gave no whole numbers. The result was right in each of its examples. Then it was right in
  each of the 965,874 examples of the teacher, in the 192,566 of its test, and in its
  192,566 examples of two states. With two other seeds, for this chain alone, the ninth and
  the seventh training solved it, with no wrong example of the teacher. That is 3 of 21
  trainings, and with the teacher 7 of 12 trainings solved the chain. The cost chooses
  between two orders of two classes of cells, and the classes are chosen by hand. The rule
  is the rule of the search program again, so the search of the model does not get shorter.
  A rule that makes it shorter is in the hand-written model for Sudoku alone, and in no chain
  of this section: a score of a candidate that gradient descent learns from the cost of a
  search ("A learned score for the guess" above).
  In the small model the count gives the other order, for puzzles with few clues, and no
  training solved the chain with it (part 8 of `experiments/answer_targets/README.md`). The
  weights of the two rule chains are those that the teacher gives. The three tables of the
  conflict chain are the tables of the run with `--shared`, number for number. Each of the
  2,187 neurons for a hidden single has the weights of a neuron of that run: 45 are in the
  same place, and the others are in another place. The chain for the guess has three tables
  of that run, and other whole numbers in its two tables that pick the cell. The three other
  chains keep the teacher, with the seeds of that run: their trainings are the same
  trainings again, and they gave the same tables. So the model is not the model of the run
  with `--shared`: it has 270,129 weights between its neurons, and that model has 270,733.
  The model solved each of the 191,600 puzzles of the sample, and each run ended as the run
  of the hand-written model for Sudoku alone. In the 2,000 puzzles whose guesses the
  comparison reads, each guess was the guess of the program. The model made the moves of the
  program on each of 11,000 mazes and the guesses of the program on each of 13,100 formulas.
  The 100 mazes of 31 by 31 of the sample have a second model, for which the chain of the
  maze trains again, with the teacher: it made the moves of the program on each of them. 96
  of the 2,000 puzzles of the training are among the 191,600 of the sample. The answers do
  not give the rest. The chain of the maze and the two chains of SAT keep the teacher. The
  search is told the form of a cause, the sums that make the targets of the hidden singles
  from the causes are written by hand, the two classes of cells of a guess and the order of
  the cells in a class are chosen by hand, and the layout of each chain is as hand-made as
  before. The weights are in `results/inner/answers_weights.npz`. Without the option, the
  script, its saved results and the notebook do not use this source.
- **The guess with a measured cost.** The module has one more method, `cost`, for the chain of the
  guess of a model whose Sudoku has the net of `relayed.py` (`inner.COST_GUESS`,
  `inner.COST_CHAINS`). Its target is no output of a neuron. It comes from the cost of a first guess
  that plain searches measure: the logarithm of the cost, compared among the candidates of one
  state. Gradient descent comes near it and does not meet it. So `exact` says less for this chain:
  the training gave a rule, and in each state of two checks each neuron of the seven blocks of the
  net has, with its table, the output of this rule. How good the rule is, the guesses that a search
  takes back say. The script of this module does not train this chain. The part "The guess as a
  chain of the module of the inner neurons" above and `experiments/guess_inside/README.md` have its
  runs.
- **The block `naked` as a chain.** A chain can have no inner block: it is then one block with a
  target, and each of its neurons has a target in each example. `inner.ANSWER_NAKED` is the block
  `naked` of Sudoku as such a chain, with puzzles and their answers as its source and with no shared
  weight. `inner.COST_CHAINS` has it with the three other chains of a model with the net: each block
  of the Sudoku of such a model that learns is then in a chain with no state and no target of the
  teacher. The script of this module does not train this chain. The part "The block `naked` of
  Sudoku from puzzles and answers" above has its runs.
- **The formulas from formulas and answers.** A chain of SAT can have this source too
  (`inner.ANSWER_FORMULAS`, `sat_answers.py`). Its lesson has made-up formulas with an answer each.
  The search for the causes reads the answers and finds the two literals of each variable, and sums
  over these pairs give the targets of `values`, of `writes` and of `can_branch`. The chain
  `conflict` learns from what an answer is: a state with the answer of its formula inside is sound,
  and a state with a value for each variable is sound if the values are an answer. The blocks
  `writes` and `can_branch` of SAT are chains with no inner block there. `inner.COST_CHAINS` has the
  four chains: each block of the SAT of a model with the net that learns is then in a chain with no
  state and no target of the teacher. The script of this module does not train these chains. The
  part "The formulas from formulas and their answers" below has their runs.
- **The maze from mazes and their ways.** A chain of the maze can have this source too
  (`inner.ANSWER_MAZE`, `maze_answers.py`). Its lesson has made-up mazes with a way out each. The
  ways give the links: the pairs of two cells of which the second follows the first in a way. Sums
  over the links give the targets of `moves`, and the block `arrived` of the maze is a chain with no
  inner block there. A way gives no order of the neighbors of a cell, so the targets take the order
  of the cells: a model with these tables makes another search than the hand-written model.
  `inner.COST_CHAINS` has the two chains: each block of the maze of a model with the net that learns
  is then in a chain with no state and no target of the teacher. The script of this module does not
  train these chains. The part "The maze from mazes and their ways out" below has their runs.
- **A small model.** The script trains each chain of a model for a Sudoku of 4 by 4, a maze of
  3 by 4, and formulas with 5 variables, 3 times with different random numbers at the start.
  Each of the 6 chains is solved each time: the hidden singles, the conflict and the cell of a
  guess of Sudoku, the moves of the maze, and the two chains of SAT. The experiment also
  trains the three chains of the methods `build` and `derive` with gradient descent: this
  solves the conflict chain of SAT each time, and the two chains of Sudoku no time. Gradient
  descent gets the examples only, and not the answers of the teacher to the states that
  `derive` makes. With the 6 solved chains, the small model makes the guesses and the moves
  of the three programs on 300 made-up problems of each task.
- **What the inner neurons learn.** In the inner blocks that read the state, each learned
  neuron has the weights of one hand-written neuron: the hidden singles of Sudoku, the cells
  with no candidate and the units with no place for a digit of Sudoku, the variables with no
  value and the clauses with a conflict of SAT. A learned neuron is in another place than the
  hand-written one. No example names the roles of the neurons of Sudoku and of the clauses
  with a conflict: the training finds them from the targets at the ends of the chain. The
  variables with no value are a weak test: the target of a `force` neuron is the number of the
  hand-written neuron for its variable, so the targets name these roles. The chain for the
  cell of a guess finds the hand-written rule with small differences: the same counters, the
  same two kinds of cells (a cell with 2 candidates, an open cell), and the same neurons for
  the first cell with 2 candidates. Its neurons for the first open cell have fewer weights
  for the same rule. The maze learns another rule, with fewer neurons: one neuron for each
  cell that a move enters. With the first seed, 18 and 12 learned neurons do the work of 34
  and 34 hand-written neurons.
- **The model of the comparison.** The three methods solve 5 of the 6 chains at this size: the
  hidden singles of Sudoku with 2,187 inner neurons, the conflict of Sudoku with 324, the
  cell of a guess of Sudoku with 486, the variables with no value of SAT with 50, and the
  clauses with a conflict of SAT with 240. Each chain gives each of its more than 960,000
  training examples and each of its more than 190,000 test examples exactly. In the 4 chains
  other than the guess, each of the 2,801 learned inner neurons has the weights of a
  hand-written neuron. None of the 2,187 neurons for a hidden single is in the place of that
  neuron, and 1 of the 324 neurons for a conflict of Sudoku is. For the chain of the guess,
  the method `derive` finds the 81 cells, and it asks the teacher for the targets of 437,548
  states that it makes itself. On one graphics card, the training of the hidden singles
  needs 23 minutes, the one of the conflict of Sudoku needs 5 minutes, and the one of the
  guess needs 23 seconds. This run does not train the chain of the maze: its blocks keep
  the weights of the section above.
- **The comparison.** The model with these weights runs a random sample of the problems of the
  comparison of the model above: 5% of the puzzles of `train.csv`, and 5% of each set of mazes
  and of formulas. It solves all 191,600 puzzles of the sample. On each of them, the run has
  the answer, the numbers of guesses and of guesses taken back, and the number of rounds after
  the reading of the hand-written model for Sudoku alone. This does not compare each guess.
  For the first 2,000 puzzles of the sample, each guess is the guess of the normal program.
  The model makes the moves of the normal program in the same order on all 11,100 mazes of
  the sample, and the guesses of the normal program in the same order on all 13,100
  formulas. The sample says nothing of the other 95% of the problems. The mazes say nothing
  new about inner neurons: this model has no trained chain of the maze.
- **Limits.** The teacher still names the role of each rule neuron that a hand-written part
  reads. With the option `--answers`, puzzles and their answers give the targets of the
  three chains of Sudoku in its place: the model of this section and the notebook do not
  have this, and the three other chains have the teacher in each run of the script. The chains of
  SAT and of the maze have this source in the chains of a model with the net only, which the
  script does not train. With these three methods,
  the chain of the maze is solved in the small model only:
  the method `shared` solves it at the full size. The method `derive` uses
  more than the examples: it asks the teacher for the targets of states that it makes. Its
  324 neurons that count the candidates of a cell at the full size are not learned weight by
  weight: they come from a list of settings, under the assumption that each cell has the
  same counters. The methods `build` and `derive` are each for one form of rule, and
  they were chosen by hand for their chains with knowledge of the rules. Which blocks are inner,
  the groups that a block can read and the number of places are chosen by hand too. The
  examples are designed with knowledge of the rules, and the settings come from tries. Exact
  on examples is no proof, and the comparison runs a sample of the problems. The model of
  the full size has one run, and the weights file of the repository is its record.

This command compares the model with the three programs on the random sample. It uses the
weights of `results/inner/weights.npz` and of `results/trained/weights.npz`, and only the CPU.
It writes the counts to `results/inner/summary.json`. The script has the option `--sample`
for another share of the problems: with `--sample 1` it runs each problem, which takes about
2.5 hours:

```bash
make inner
```

This command trains the five chains again, on a graphics card if there is one, and then does
the comparison. It also writes `results/inner/training.json`. The new weights replace the old
files when the comparison ends:

```bash
make inner-again
```

This command compares the model that has the method `shared` in each chain with the three
programs, on the same sample. It uses the weights of `results/inner/shared_weights.npz` and
of `results/trained/weights.npz`, and only the CPU. It writes the counts to
`results/inner/shared_summary.json`. If `shared_weights.npz` and
`shared_training.json` are not there, it trains each chain first, as the next command
does:

```bash
make inner-shared
```

This command trains the six chains with the method `shared` again, on a graphics card, and
then does this comparison. It also writes `results/inner/shared_training.json`:

```bash
make inner-shared-again
```

This command compares the model whose three chains of Sudoku learned from puzzles and
their answers with the three programs, on the same sample. It uses the weights of
`results/inner/answers_weights.npz` and of `results/trained/weights.npz`, and only the CPU.
It writes the counts to `results/inner/answers_summary.json`. If `answers_weights.npz` and
`answers_training.json` are not there, it trains each chain first, as the next command
does:

```bash
make inner-answers
```

This command trains the six chains again, on a graphics card, and then does this
comparison. The three chains of Sudoku learn from puzzles of `data/train.csv` and their
answers, so this file must be there. It also writes `results/inner/answers_training.json`:

```bash
make inner-answers-again
```

This command does the experiment with the small model. It writes `results/inner/small.json`
and the weights of the solved chains of the first seed to `results/inner/small.npz`:

```bash
make inner-small
```

This command runs the notebook. The notebook reads these files:

```bash
make inner-notebook
```

### The formulas from formulas and their answers

The SAT of the model for three tasks has 7 blocks that learn: a block is a set of neurons with the
neurons that they read. Each of their trainings had the teacher, the rule function of the normal
search program: the chains `values` and `conflict` above, and the blocks `writes` and `can_branch`,
which were in no chain (`trained.py`). The module now has four chains for them with formulas and
their answers as the source (`inner.ANSWER_FORMULAS`), and they are the chains of SAT of a model
with the net (`inner.COST_CHAINS`). A training reads made-up formulas with an answer each. The
answer is drawn first, and each clause is drawn again until the answer has a true literal in it, so
no program solves a formula. Two things come from the answers.

- **Which literals belong together.** The search that finds the causes in the answers of Sudoku
  reads these answers too. A cause is a set of literals of which each answer has exactly one true
  literal, and the search is not told what a variable is. It finds the two literals of each
  variable. The targets of `values`, of `writes` and of `can_branch` are sums over these pairs. The
  sums are hand-written: they are the rule of the teacher, with the causes in the place of the
  variables.
- **What an answer is.** The chain `conflict` has no such sum. Its lesson has states of two kinds
  with a mark. A state with the answer of its formula inside is sound. A state with a value for each
  variable is sound if these values are an answer, and only then. A state of a search can be of
  neither kind, and no such state has a mark in the lesson. No run counted how many are.

Each of the four chains is solved for each of 6 seeds at the small size, 5 variables and 8 clauses,
and at the full size, 50 variables and 240 clauses. It is also solved for each of 6 more seeds of
each size, which no trial ran: 96 of 96 chains, with 116 trainings. The first training solves each
chain but `values`: at the full size it solves `values` for 5 of the 12 seeds. The module trains a
chain again, with the same examples, up to 8 times, and one seed needed the 8. So the count is for
these seeds with these numbers, and no promise for another seed: in a check with the small numbers
of the tests, which has no log, `values` was solved for 15 of 16 seeds, and one seed failed each of
its 8 trainings. A count of 30 more seeds of `values` alone had no seed that failed, at each size,
with 5 trainings at most for a seed. 166 of the 168 learned tables are the hand-written ones, weight
for weight. The 2 others are the table of the block `sound` of one seed at each size: the same
lesson of the small sizes and the same seed, trained two times. In a replay of these trainings the
table has the weight -2 where the hand-written table has -1, and it gives the same output in each
state. The model with the tables of a seed makes the guesses of the normal program, in the same
order, on each of the 1,000 formulas of its comparison at the full size, for each of the 12 seeds.
The program gets the 50 variables of the model there, also for a formula with fewer. The teacher is
a check after a training: it makes states of its own, with the targets of its rule function. Most of
them are states that it draws at random, 1,080,000 for a seed, and the others are the states of its
searches, about 81,000 for a seed at the full size. At the full size, 0 of its 55,732,912 examples
are wrong, and 34,647,794 of them are new to their chain: no example of the training has the same
values of the neurons that the chain reads. At the small size 0 of 52,988,732 are wrong and
7,251,920 are new: a model with 5 variables has few states, and its checks say little that the
training did not see.

So no state and no target of a training of the Sudoku or of the SAT of a model with the net comes
from the teacher. The chain of the maze had it then: the next part is for it. Still by hand for the
formulas: the clauses
are not learned, a hand-written attention reads them from the synapses. For three of the four
chains, the answers give only which two literals are one variable, and the sums that make the
targets hold the rest of the rule. The blocks, what they read, the sites of the shared weights, the
two kinds of states and the settings of each chain are chosen by hand. The settings of `writes`
and `can_branch` as chains are new choices of this step, and no run compared them with others. And
the learned tables give the outputs of the hand-written ones, so the search is the same search: the
model guesses the first variable with no value. `experiments/formula_answers/README.md` has the
runs.

### The maze from mazes and their ways out

The maze of the model for three tasks has 5 blocks that learn. Each of their trainings had the
teacher, the rule function of the normal search program, which finds the cells next to a cell from
its row and its column: the chain `moves` above, and the block `arrived`, which was in no chain
(`trained.py`). The module now has two chains for them with mazes and their ways out as the source
(`inner.ANSWER_MAZE`), and they are the chains of the maze of a model with the net
(`inner.COST_CHAINS`). A training reads made-up mazes with a way each: the cells from the start to
the goal, in their order. The way is drawn first, and each other cell is then a wall or free at
random, so no program solves a maze. One thing comes from the ways.

- **Which cells are next to each other.** A link is a pair of two cells of which the second follows
  the first in a way. What reads the ways gets the numbers of the cells only, and no row and no
  column. With the 2,000 mazes of a lesson, the links are the 960 pairs of two neighbors of the
  grid of 16 by 16 cells, for each of 40 draws. The targets of the chain `moves` are sums over the
  links. The sums are hand-written: the search enters the first free cell that a link from its
  place enters. The target of `arrived` reads no link: it says that the search is in the goal,
  which is the last cell of the way in a state of a way.

A way gives no order of the neighbors of a cell: a search may try each free neighbor that it did not
enter, and a way does not say which one first. The targets take the order of the cells, which is the
order of the neurons, so the search tries up, left, right, down. The hand-written model tries up,
right, down, left. So the learned tables of the maze do not give the outputs of the hand-written
ones, which is new for the maze: each earlier training of it had the targets of the teacher. A model
with these tables makes another depth-first search, and the normal program that checks it has its
order (`maze.escape` with `maze.CELL_ORDER`).

Each of the two chains is solved for each of 6 seeds at the small size, a grid of 3 by 4 cells, and
at the full size, 16 by 16 cells. It is also solved for each of 6 more seeds of each size, which no
trial ran: 48 of 48 chains. The chain `moves` learns the weights of one cell with a small grid, at
both sizes: its trainings at the full size are those of the small size again, and the full size adds
the check of the weights at each cell of the larger grid. So the 12 seeds have 15 different
trainings of it, and each ran at both sizes. The first training solves it for 9 of the 12 seeds, and
no seed needed more than 2: a count of these seeds, and no promise for another one. The teacher is a
check after a training, with the order of the cells as its order: it makes states of its own, with
the targets of its rule function, and 0 of its 19,152,218 examples are wrong. At the full size,
5,084,087 of the 5,124,662 examples of the teacher of `moves` are new to the chain: no example of
the lesson of the same seed at this size has the same values of the neurons that the chain reads.
The fit of `moves` has examples of the small grid only, and the counts are for each seed. The model
with the tables of a seed makes the moves of the normal program with the order of the cells, in the
same order, on each of the 6,000 mazes of its comparison at the full size, for each of the 12 seeds.
The two orders find a way out of the same 5,178 of these mazes, and the same way, cell for cell, for
2,538 of them.

So no state and no target of a training of a model with the net comes from the teacher, in each of
the three tasks. Still by hand for the maze: the sums that make the targets from the links, which
say that the search goes to a free cell and to the first one; the order of the search; the states of
a lesson; and the layout. The sites of the shared weights of `moves` are the cells of the grid, and
their classes come from the rows and the columns: this part of the training still gets the grid.
What reads the ways and what makes the targets get no row and no column, but a program that knows
the grid makes the mazes of a lesson. And a lesson with too few mazes can miss a link and pass its
check: with 500 mazes at the full size, 4 of 40 lessons do. A fact of the lesson that compares the
links with the grid says so, and no step of the method reads it. `experiments/maze_ways/README.md`
has the runs.

### Fewer hand-written targets

A lesson with no teacher still has its targets from hand-written sums, with knowledge of the
rule. `experiments/fewer_targets` asks how a lesson can have fewer of them. It has two parts.

- **Longer chains do not get there, with the present training.** A group of neurons with a target
  can be a group of inner neurons of a longer chain only if each neuron that reads the group learns
  in the same chain. A count in the model with the net follows the edges. The chains teach 17 groups
  of neurons. An example gives a target to each neuron of 14 of them, from 11 roles of a lesson; the
  3 others are the groups of the guess of Sudoku, whose tables come from a fit of costs. A
  hand-written neuron reads 13 of the 14 groups, in the control of the search, in its memory or as a
  single neuron. The one other group, `force` of the formulas, would end the target of one group of
  14, and the rule of that target would stay in the lesson. The count is a first check for the
  present training, and no proof of more. No training ran for this way.
- **A count finds two conditions of a move of the maze in the ways.** The lesson of the maze took
  its targets from a sum: the search enters the first free cell that a link from its place enters.
  `maze_answers.moves` now counts, for each cell, which neurons were on in each step of a way into
  the cell, and which in none. It gets the state of a search as the model has it, written down by
  hand: the neuron `here` of the place, and the neuron `free` of each cell that is no wall and was
  not entered. It is not told which cells are neighbors, and not which neurons matter for a step
  into a cell. With the 2,000 mazes of a lesson, each of 40 draws at each size gives two things and
  nothing more: the search was in a neighbor of the cell, and the cell was free. So does the lesson
  of each training of the logs. The lesson takes its targets from them (`maze_answers.move_roles`),
  and with them a target is the number of the sum before in each state. The four logs of the
  trainings of `experiments/maze_ways` ran again, and each of the 76 lines is the line there but
  for its seconds.

Still hand-written for the targets of the maze: what the neurons `here` and `free` say, that
the search takes the first of the cells that it can enter, in the order of the cells, that it can
move if there is such a cell, and that it has arrived if it is in the goal. The grid still gives the
shared weights of the chain. The count finds conditions of one form only: a neuron that is on in
each step, or off in each step. Sudoku and the formulas are as they were. With too few mazes the
found rule is too narrow, and a check with the steps of other mazes stops most such lessons: up to 5
of 40 passed it, with 50 mazes at the small size, and none with the 2,000 mazes of a lesson. These
are the counts of these draws: the check is no proof, and mazes that are all alike pass it with a
wrong rule, however many they are. `experiments/fewer_targets/README.md` has the runs.

### The sites of a chain from the data

A chain with sites learns one set of weights, and each site uses it: a cell of the maze, or a
variable of a formula. A training must then know which neuron belongs to which site, and where each
site is. It was given by hand. `experiments/sites_from_data` takes two of these things from the
answers of the problems of a lesson.

- **The rows and the columns of the maze.** `maze_answers.grid_of` reads a row and a column for
  each cell from the links of the ways alone: from the numbers of the links between the cell and two
  corners. The chain `moves` has these positions for its sites (the sites "links"). The rows and
  the columns of the model give no position. Two checks of the sites read them, and a check can
  only refuse a lesson: the links are for as many cells as the model has, and their grid has as
  many rows and columns. Links that are no grid, or a grid of another form, give the chain no
  training, with a reason. A lesson of the maze also reads the sizes of the model in the program
  that makes up its mazes, as the number of the cells, and in two facts of the log that nothing
  reads.
- **The variables of a formula.** The chains `values` and `writes` took the two literals of a
  variable from the order of the neurons. They now take them from the causes that the search finds
  in the answers of the lesson (the sites "causes"). The step is narrow: a lesson writes an answer
  as literals, two for each variable with one of them true, so the pairs are there for the search
  to find.

The logs of the trainings came out the same. Four logs of `experiments/maze_ways` and of
`experiments/formula_answers` ran again, 6 seeds each at the small and at the full size: each of the
100 lines is the line there but for its seconds. A line has counts and no site: that the sites
are the same follows from the links and the causes of each lesson, which a line calls `known`, and
from tests. One thing is better. A lesson of the maze with too few mazes can miss a link and pass
its checks. In the count of `experiments/fewer_targets`, 15 lessons of 520 passed with a wrong
rule. With 11 of them the links are no grid, and the chain now has no training with such a
lesson. The other 4 pass with the grid of the model and with more in common than the rule: they
still pass. None of this happened with the 2,000 mazes of a lesson, in 40 draws at each size.

The first half of a lesson with no teacher is now one function for the three tasks
(`inner.found_of`): draw problems with their answers, find what the answers have in common, and
check it with other problems. A task gives it a record of 14 fields (`inner.Problems`), and
`inner.train` takes a table from a task to such a record (`problems`), so the lessons of a task can
have other problems than those of the module. The guess of Sudoku that learns from the cost of a
search is not part of this: it draws its puzzles itself. The second half, the states and their
targets, is still a function of its own for each task. Still from the order of the neurons: the
digits and the cells of Sudoku, and the clauses of a formula.
`experiments/sites_from_data/README.md` has the runs.

### A fourth task: a Sudoku with other regions

The lessons with no teacher were written for three tasks. `experiments/other_regions` measures how
far they are from a method for a task that nobody prepared the code for. It gives the training a
fourth task, and lists what had to be added by hand.

- **The task.** A Sudoku whose regions are not the boxes: an answer has each digit once in each row,
  each column and each region. No file of `src/` knows the regions. The model is the model of
  Sudoku, with the hand-written rules of the boxes: before a training it gives a right grid for 133
  of 24,000 puzzles of the task with one answer, at the full size.
- **The training.** `inner.train` gets a record of the task (`inner.Problems`) with puzzles of the
  task and their answers, and runs the steps of a lesson of Sudoku with no change. No teacher runs,
  also not as a check after a training: the teacher of the module knows the boxes only.
- **The result.** The three rule chains train for 12 seeds at each of two sizes: 72 of 72 chains are
  solved, with 75 trainings. Each learned rule is the rule of a hand-written model of the regions,
  which no training read. At the full size, the 12 learned models end 24,000 of 24,000 runs on other
  puzzles with one answer with the answer, and each run ends with the grid of the run of the
  hand-written model of the regions, after as many guesses and rounds. The small grid has 288
  answers, so its tests are a weak check: the full size is the measure.
- **What had to be added by hand.** A program that makes puzzles and answers of the task, with the
  settings of its puzzles; the record of the task, with 4 fields other than those of Sudoku; one
  switch of the module, which is not about this task; and the choice of the regions.
- **The limit that this found.** The model has as many places for the rule neurons of a conflict as
  Sudoku has rules: 324. The search finds each set of candidates of which each answer has exactly
  one, also a set that no rule names, and with more sets than places the chain `conflict` has no
  training. Of 1,050 random layouts of regions (7 steps of each of 150 random walks, with 120
  answers each), 2 other than Sudoku gave exactly the sets of their rules. So the regions of the
  task were chosen to fit the model. The text of a puzzle, the search, the blocks, the states, the
  sums that make a target, and the guess are those of Sudoku, written by hand: none was learned
  again.

`experiments/other_regions/README.md` has the runs.

### Spare places: regions that give more sets than the model has rules

The fourth task found a limit: the model has exactly as many places for rule neurons as Sudoku has
rules, so regions that fit were chosen by hand. `experiments/spare_places` gives the model spare
places, changes the training so that it can leave places with no work, counts the layouts of
regions that fit then, and trains four of them.

- **The pool.** `shared.build` has an argument `pool`: places for the rule neurons of this many
  units more, where a unit is a set of cells that holds each digit once, as a row does. The pool of
  the full size has 5 units: 450 neurons that read no neuron and that no neuron reads. The model
  with a pool runs as the model with no pool.
- **The count.** Of the 1,050 random layouts of the count of the fourth task, 3 have the places in
  the model with no pool, and 102 in the model with the pool. 699 give a set of more than one digit,
  which no pool of units holds. The count reads 120 answers of a layout, so it can leave out a
  layout that fits: 102 is a floor.
- **The trainings.** At the full size, with one seed each: the chains `conflict` and `naked` are
  solved for each of the 4 layouts that have a run, and the chain `writes` for 2 of 4. For these 2,
  each of the 4,000 runs of the learned model on other puzzles ends as the run of a hand-written
  model with the units of the layout. For the 2,000 puzzles of one of them with one answer, the
  learned model makes a mean of 55.36 guesses, and the hand-written model with the rules of the
  layout alone 216.49: the training found units that no rule names. The 4 layouts are the first of
  the count that fit the pool with units more.
- **Where `writes` is not solved.** The 2 layouts have a pair of units that share 7 of their 9
  cells, and before the whole numbers of a training some rule neurons of the shared cells are
  missing. That the shared cells are the reason is a guess that no change of the training tested. 72
  of the 99 layouts that the pool adds have such a pair.
- **The limits.** No teacher runs, as in the fourth task. Regions that give exactly as many sets as
  the model has places are no longer chosen by hand: a count chose the layouts of the runs, because
  they fit the pool. The size of the pool and the form of its places, for one digit, are new
  choices by hand.

`experiments/spare_places/README.md` has the runs. The next part trains `writes` for the 2 layouts
again, with a change of the training.

### Shared cells: the training of `writes` for units with most cells in common

`experiments/shared_cells` looks at what the trainings of the chain `writes` make for the 2 layouts
of the part above for which they gave no whole numbers, changes the training, and runs it again.
Then it runs the training with the change and without it for 12 layouts that a draw chose.
A rule neuron of a unit, a cell and a digit is the neuron that says "the digit has only this cell
left in the unit".

- **What the trainings make.** With two seeds for each of the 2 layouts, none of the 4 trainings is
  solved. Each rule neuron that a training does not have is that of a cell which two units with 7
  common cells share. In each of the 4 trainings, each place of such a pair with the rule neuron of
  neither unit has one neuron or more with the weights of the common part of both rules, which is
  the rule neuron of neither: 45, 36, 27 and 54 places. This is a count of weights, and no run of
  such a neuron says what it does in a state. Why a training makes these neurons is a guess that no
  run tested.
- **The repair.** Each inner neuron of the chain may read the candidates of one unit only
  (`sites=units`). The units come from the answers of the lesson, and nothing says which unit is a
  row. With it, each of the 4 trainings is solved with its one training, and before the whole
  numbers the weights have each rule neuron of each unit.
- **The learned models.** With the two other chains of the rules trained too, the model ends each
  of 16,000 runs on other puzzles as the hand-written model with the units of the answers does.
- **A draw of 12 other layouts.** A script drew 12 layouts at random from the 95 others of the
  count that the pool adds to the model, and each ran once with the repair and once without it,
  with one seed. With the repair each of the 12 is solved, and the learned model ends each of
  48,000 runs on other puzzles as the hand-written model with the units of the answers does.
  Without the repair 5 of the 12 trainings are solved. One of the 7 others is of a layout whose
  units share 6 cells at most: the failure is not one of 7 common cells only. Each of the 5 layouts
  whose training of `writes` is solved without the repair has a solved one with it.
- **The limits.** No teacher runs, as before. The repair removes no choice by hand and adds
  one: a rule for what a neuron may read, written for the form of the rules of Sudoku and filled
  from the answers. I wrote it with sight of the 2 first layouts, so they are no fair measure of
  it. The draw is a measure of 12 layouts with one seed each: 12 solved layouts of 12 do not show
  that each of the 95 is solved, and 5 layouts do not show that the repair harms no layout. Three
  more limits of the draw: 2 of the 95 names are the same layout, so the 95 are 94 layouts. The
  count that made the set of the draw read 120 answers of the lesson of each layout. And with the
  repair the code gives an inner neuron first weights 3 times as large, so the two runs of a
  layout differ in this too, and no run has the one without the other.

`experiments/shared_cells/README.md` has the runs.

### A guess for formulas from the cost of a first guess

The model for formulas (SAT) guesses that the first variable with no value is true.
`experiments/formula_guess` learns another guess with the method of the learned guess of Sudoku:
searches measure what a first guess costs, and a small net learns this cost. No model has the
learned guess of this experiment: each search of the experiment is a plain program, the search
program of the model with another rule for its guess. The next part gives the model a learned guess.

- **The score.** A literal (a variable or its opposite) reads six counts: how many clauses with 2,
  with 3, and with 4 or more literals that are not false have it, and the same for its opposite. A
  clause that is already true counts too. A net with two layers of 16 hidden neurons gives the
  literal a number, and the search guesses the literal with the lowest number.
- **The training.** It reads formulas only: no answer of a formula, no teacher and no model. A
  lesson has formulas with 20 and with 12 variables, and a training takes about 10 seconds with 20
  processes.
- **The result.** In searches of 2,000 formulas with 50 variables that no training read, the scores
  of the first turn of the six trainings make 22.55 to 24.91 guesses for a formula, the present rule
  240.20, and the rule of Jeroslow and Wang, which is hand-written, 35.62. Each number is a mean of
  the 2,000 formulas, and a range is the lowest and the highest of the six trainings. The scores of
  the second turn make 23.95 to 25.82. The six scores that read the counts of the literal only make
  36.27 to 44.69, and those that read the counts of its opposite only 38.51 to 42.14: for these
  formulas, both halves give fewer guesses than one.
- **The limits.** The runs remove no step that is designed by hand: what a literal reads, the net
  and the cost were chosen by hand. No model can have this net as it is: it has numbers with a point
  and reads logarithms. That a formula has no answer is checked only by the agreement of the rules,
  which all run in one search program.

`experiments/formula_guess/README.md` has the runs.

### A learned guess for formulas inside the model

`experiments/formula_marks` learns a score for the guess of a formula that neurons can compute, and
gives it to the model for formulas: the model then makes the learned guess with its own neurons.

- **The score.** Whole numbers only. A mark of a literal is a sum of its six counts with a threshold
  at 0, the number of a literal is a sum of its 8 marks, and rising levels sort the numbers into 16
  classes. The guess is the first literal of a variable with no value in the best class. The
  training is that of `experiments/formula_guess`, with two steps more: whole numbers, and levels.
- **In plain searches.** For 2,000 formulas with 50 variables of a second draw, which are in no
  lesson and not among the formulas that the form of the score was chosen with, the six scores make
  22.80 to 25.80 guesses for a formula, the present rule 255.92, the rule of Jeroslow and Wang
  36.07, and the six nets of `experiments/formula_guess` 24.24 to 26.09. A range is the lowest and
  the highest mean of six trainings. No search ran with the net of a training before its whole
  numbers: what this step costs in guesses is not measured.
- **In the model.** `sat.build` has an argument `guess`. The model with a score has neurons that
  say how many alive literals a clause has, the formula in its synapses a third time, so that each
  literal gets its counts, neurons for the marks and the classes with the weights of the score, and
  a guess of a literal in the place of a guess of a variable. For each of the six scores and each
  of 10,000 formulas, the model makes the guesses of the plain search with the score and takes the
  same guesses back, in the same order, and ends with the same answer: 60,000 runs, and none
  differs.
- **The cost.** The model for 50 variables has 8,887 neurons with the guess and 2,679 without, and
  its search waits 8 rounds before a guess and not 5. For the 2,000 formulas with 50 variables
  together its runs still take 6.9 to 7.6 times fewer rounds. For the 2,000 mixed formulas with 12
  variables together they take 6.0% to 6.6% more.
- **The limits.** No teacher runs and no answer of a formula is read, as before. No choice by
  hand is gone: what a literal reads and the form of the score were chosen by hand, and I wrote the
  neurons that carry the score by hand. The training runs outside the model, and the model for
  three tasks does not have the guess.

`experiments/formula_marks/README.md` has the runs.

### Never both: a kind of rule that the trainings do not read from answers

`experiments/never_both` measures a gap. It changes no training and no model. A training reads the
rules of a task from answers as causes: sets of candidates of which each answer has exactly one. A
rule of the form "these two candidates are never both true" is no cause.

- **Two tasks.** `knight` is Sudoku in which equal digits are never a move of a chess knight apart:
  1,368 pairs of candidates that no rule of Sudoku has. `consecutive` is Sudoku in which digits that
  differ by 1 are never side by side: 2,304 pairs.
- **The search for causes finds the rules of Sudoku and no more:** 324 causes in 2,000 answers of
  each task. One training on puzzles of the knight, with one seed, is solved for each of the three
  chains of the rules, and each learned rule is that of the hand-written model of Sudoku.
- **That model gives wrong answers.** On 500 puzzles of the knight with as few clues as the search
  finds, 13.39 on average, each run of the hand-written model of Sudoku ends with a grid that breaks
  the rule of the knight, and each run of the learned model ends as that run does. With 57 of 81
  clues, 19 of 500 runs still end so, with each of two seeds: these are runs of the hand-written
  model, and the learned model ran on the first set only.
- **Answers show the pairs, with enough of them.** The pairs of candidates that no answer of a count
  has both, outside the causes of 2,000 answers, have each pair of the task from 50 answers on. They
  also have pairs by chance, which an answer can have both: 4 with 2,000 answers of the knight, 1
  with 4,000, and none with 8,000 and with 16,000, with each of two seeds.
- **The limits.** Nothing moved: no teacher runs, as before, and no choice by hand is gone. The
  measurement adds that the form of what a training reads from answers is such a choice.

`experiments/never_both/README.md` has the runs.

### The removal of candidates from a count of the answers

`experiments/removal_rule` takes away one of the hand-written sums of Sudoku. A training
with no teacher makes the target of a neuron from answers by such a sum. The one for the removal of
candidates had two parts, with one rule for the candidates of a cell and another for those of a
row, a column or a box.

- **The sentence in its place:** a written candidate removes each candidate that is never together
  with it in an answer. A count over the answers fills the table "never together"
  (`answers.never_together`). A candidate is written if it is the one left of a cause, a clue, or
  the guess.
- **The small size:** 3 of 3 trainings give an exact model, each chain with its first training,
  and the learned model gives the answer of 2,000 of 2,000 puzzles.
- **The full size:** 2 of 2 trainings give an exact model, from 2,000 puzzles with their answers
  and 6,000 answers more for the count. The learned model gives the answer of 500 of 500 puzzles
  with as few clues as the search finds, none of them a puzzle of its lesson, with each seed.
- **The learned rule is another rule** than that of the hand-written model: by the sentence, a
  clue removes its digit from its row, its column and its box in the same step. The answers of the
  puzzles of the runs are the same. No check shows that the learned weights are the sentence in
  each state.
- **The limits.** Limit 1, the targets: one hand-written sum of Sudoku is gone, and two are left,
  for a candidate that is single in a cause and for a state with no answer. No teacher runs, as
  before. Limit 2, the layout: nothing moved, and the number of the answers of the count is one
  setting more.

`experiments/removal_rule/README.md` has the runs.

### A rule that is no cause, learned from the count

`experiments/never_both_learned` trains the model on tasks with a rule of the form "these two
candidates are never both true", with the count of `experiments/removal_rule`. The sum that makes
the target of the removal takes such a rule as it takes a rule of Sudoku: the table of the count
has the pairs of both kinds.

- **The small size:** a made-up task, a Sudoku of 4 by 4 cells whose first and last cell never
  have the same digit. 3 of 3 trainings give an exact model, and the learned model gives the
  answer of 2,000 of 2,000 puzzles. The model of Sudoku gives a wrong grid for 393 to 400 of
  them, and so does the model that the training gives without the count (395, one seed).
- **The knight, at the full size:** one training, from 2,000 puzzles with their answers and 16,000
  answers more for the count. On 500 puzzles with as few clues as the search finds, none of them
  with an answer of the lesson, of its test or of the count, the learned model gives the answer
  of 499 and a wrong grid for none. One run does not end in the 4,000,000 rounds of the script.
  The model of Sudoku gives a wrong grid for each of the 500.
- **Digits that differ by 1, at the full size:** one training, with 8,000 answers more. On 500
  puzzles with 16 clues the learned model gives the answer of 500, and the model of Sudoku a
  wrong grid for each. None of the 500 is a puzzle of the lesson, and 7 of their answers are
  answers of the lesson, of its test or of the count.
- **The guesses:** the learned model of the knight guesses much. Half of its 500 runs have 281
  guesses or fewer, and 9 of 10 have 2,203 or fewer. Two possible reasons, and no run tests
  either: its puzzles have about 13 clues, and no target teaches the model to reason with a pair.
  For digits that differ by 1, half of the runs have 3 guesses or fewer.
- **The limits.** Limit 1, the targets: a rule of the task that is no cause now reaches the
  targets, with no hand-written sum for it. Limit 2, the layout: nothing moved. The weights that
  the model ties decide which such rules it can hold, and the number of the answers of the
  count was chosen by hand.

`experiments/never_both_learned/README.md` has the runs.

### One set of sentences for the targets of the rule neurons

`experiments/search_sentences` takes a part of the knowledge of a task out of the step from the
answers of a lesson to the target of a rule neuron. A **sentence** is such a step that names no
task. A **mark** says how a state was made, for example "the answer is inside".

- **One module for the three tasks.** `sentences.py` has five sentences: a candidate is the one
  left of a cause, a cause has no candidate left, a written candidate removes what is never
  together with it, a cause is open, and the search takes the first thing that it can choose.
  The lessons of Sudoku, of the formulas and of the maze call it. Without a new argument, the
  targets of a lesson are the numbers of before.
- **The formulas:** with the argument `together`, the removal of a literal is a count over 4,000
  answers. At the full size the count finds the two literals of each of the 50 variables and no
  other pair. Each of the 62 lines of the two logs is the line of
  `experiments/formula_answers` but for its seconds and for the two facts of the count: the
  same trainings, and no new evidence that the chains learn.
- **The maze:** with `marks`, "the search arrived" is the mark of the end of a way. With one
  weight for all cells, the table is the hand-written one in 24 of 24 runs, 12 seeds at each
  of two sizes, and the teacher finds 0 wrong of 9,576,109 states. With a weight of its own
  for each cell, 6 of 6 seeds are wrong at the full size: 2 to 10 of the 256 cells are the end
  of no state of a lesson.
- **Sudoku:** with `marks`, "this state is dead" is a mark of a random state, and a count of the
  answers inside the states that are made for each cause. 12 of 12 runs, 6 seeds at each of
  two sizes, learn the rule of the hand-written model in the first training, and the teacher
  finds 0 wrong of 9,223,488 states.
  With the marks and without the made-up states, none of 3 runs is solved.
- **The limits.** Limit 1, the targets: three hand-written targets, each for one task, come
  from the answers now. It is not at zero. Still hand-written: the five sentences, what
  writes a candidate and the order of the tries of each task, the check of an answer of a
  formula against its clauses, which candidates of Sudoku are one cell, and the target of the
  guess of Sudoku. One of the sentences has a count of the answers in its place here. Two are
  the order of the tries, and they stay while the search is hand-written. Limit 2, the
  layout: it grew, by the shared weight of the maze and by the made-up states of Sudoku.

`experiments/search_sentences/README.md` has the runs.

### The forced digit of a cell from a count of the answers

`experiments/forced_count` takes the first sentence out of one target of Sudoku: the target of
the neurons `naked`, which say that a digit is the only one that is left in its cell.

- **The target.** With the option `forced`, it is a count of the answers of the lesson: the
  candidate is alive, an answer is inside the state, and each answer inside has the candidate.
  No cause and no sentence goes into it.
- **The lesson.** No state of it is made from a puzzle or by a search. Its states come from a
  hand-written recipe: for each cell, each subset of the candidates of the cell, with each candidate
  of each other cell. In these states the count names the candidate that is alone in its cell. In
  a state of a search it can give other numbers than the sentence.
- **The runs.** With the cells as the sites of the chain, 24 of 24 runs, 12 seeds at each of two
  sizes, give the hand-written table in the first training, and the teacher finds 0 wrong of
  27,088,182 states. The check counts each state that it draws, also one that comes more than
  once. With one site, a neuron reads the whole grid and no two weights are tied. Then the count
  solves 3 of 6 seeds at the small size and 0 of 6 at the full size. No run has other settings
  for one site, so the runs do not show that the count needs the cells as its sites.
- **The limits.** Limit 1, the targets: one more target is a count and not a sentence. The
  first sentence is still in the lessons of Sudoku: it gives the input `naked` of the lesson
  of the chain `writes`, and it says what is written for the removal. Limit 2, the layout: it
  grew, by the recipe of the states and by the sites. A site reads one cell, and the lesson
  has each set of candidates that a cell can have: with the cells as the sites, the check of
  the teacher has no input of a site that is new.

`experiments/forced_count/README.md` has the runs.

### The three new targets of Sudoku in one model, and a new task of a known form

`experiments/targets_at_once` puts three earlier steps together. Each of them took one
hand-written target of Sudoku and made it from the answers: `together` for the removal of
candidates, `marks` for the dead state, and `forced` for the forced digit of a cell. The first
one ran in a model whose two other parts had hand-written targets. The two others each
trained one part that no model ran.

- **The runs.** One run trains the three rule chains with the three new targets, puts the learned
  weights into the model, and runs the model on other puzzles. The two bars were committed before
  the first note of a run: each chain is solved, and the learned model gives the answer of each
  puzzle. The runs at 16 cells and two checks came into the plan later, with the same bars.
- **The plain Sudoku.** 6 of 6 runs at 81 cells meet both bars. 18 of 18 chains are solved, one
  of them in its second training, and the 6 learned models give 3,000 of 3,000 answers. For
  each seed, the mean number of guesses is that of the hand-written model, with the two decimals
  of a log. 12 of 12 runs at 16 cells meet both bars too, 6 of them for a task with a pair rule:
  24,000 of 24,000 answers.
- **A new task.** `king` is a Sudoku in which equal digits never touch at a corner. It is new in
  this experiment, and no line of the code of the trainings names it. 6 of 6 runs meet both bars:
  18 of 18 chains are solved, one of them in its second training, and the 6 learned models give
  3,000 of 3,000 answers with no wrong grid. The hand-written model of Sudoku gives a wrong grid
  for each of these puzzles. Six more runs of `king`, with seeds that no other run has, meet both
  bars too: 18 of 18 chains in the first training, and 3,000 of 3,000 answers. The task has the
  form of the earlier task `knight`: one digit in two cells a fixed step apart.
- **What the runs on puzzles test.** In each run, two of the three learned chains have the rule of
  the hand-written model. So a learned model differs from the hand-written one by the chain that
  removes candidates, and the runs on puzzles test that chain with the two others in their place.
  Two runs with one seed are not two trainings apart: one of the three chains has the same training
  for each task of a size, and the two others have the same first weights. The six more runs of
  `king` have first weights and draws of their own for these two chains. The lesson of the third
  chain is the same in each run of a size.
- **The sentences that are left.** Two hand-written sentences are left in the target of the chain
  that removes candidates: a written candidate removes the candidates that are never together with
  it, and the one candidate left of a cause is written. A count of the answers in their place
  removes the same candidates in 162,000 of 165,888 states of one cause of the plain Sudoku, and
  more in the other 3,888: there it asks for a stronger rule than the sentences. No training tried
  a lesson from the count, and no run says if the neurons of the chain can hold that rule. (A
  later experiment tried it at 16 cells: the next section.)
- **The number of answers of a count.** The count of the pairs had 16,000 answers more than the
  2,000 of a lesson for the task `king`, set by hand from the number of an earlier task. A count of
  this experiment says that the table of `king` is complete after 1,050 to 3,150 answers, in 600
  random orders of the answers of six seeds. A rule that reads only the answers stops the draw at 4
  times the answers of the last change of the table. 889 of 900 orders stop before the last answer
  of their count, none with a wrong table. The value 4 was chosen with these same orders. A check
  with other sets of answers came after the choice: none of its 1,695 stops is wrong. For the
  earlier task `knight`, 16 of 200 orders do not stop before the last of 20,000 answers. No
  training used the rule.
- **The limits.** Limit 1, the targets: no target is new here. The three new targets hold together
  in one model, and two sentences and the hand-written search are left. Limit 2, the layout: the
  runs of `king` measure it and do not move it. The layout holds for a second task of the form of
  `knight`, with no new choice but the number of answers of its count. The runs do not show this
  for a task of another form.

`experiments/targets_at_once/README.md` has the runs.

### A count in the place of the two sentences of the removal, at 16 cells

`experiments/removal_from_count` takes the two hand-written sentences out of the target of the
chain that removes candidates, at the small size of 16 cells. A count of the answers is in their
place. It takes one cause at a time: a candidate is ruled out if no answer has it together with a
candidate that is left of the cause. With one candidate left of a cause, the count removes what
the two sentences remove: players of Sudoku call this rule "singles". With two or more left, it
can remove more: players call that rule "locked candidates".

- **The runs.** One run trains the three rule chains with no hand-written sentence in a target,
  puts the learned weights into the model, and runs the model on 2,000 puzzles of a new draw. The
  draw does not read the lesson: 5 of the 12,000 puzzles of the 6 seeds are a puzzle of the lesson
  of their seed, and the 12,000 are 10,509 different puzzles. The two bars are those of
  `experiments/targets_at_once`, committed before the first note of a run. The models have 8 or
  16 spare units, and no earlier run has the seeds.
- **The result.** 12 of 12 runs meet both bars: 36 of 36 chains are solved, and the 12 learned
  models give 24,000 of 24,000 answers. In the test of a lesson, the count removes 4,349 to 4,735
  candidates that the two sentences leave. 2,525 to 2,753 of the states with such a candidate are
  no states of the lesson, and each solved chain gives each target of its test.
- **The rounding.** Each of the 21 trainings of the chain had no wrong state of its lesson before
  its first rounding to whole numbers. 9 of the 21 had 190,123 to 228,983 wrong states of 301,024
  after the last rounding, and the chain trained again with other first weights. 8 of these 9 had
  286 to 72,457 wrong states already at the last check before that rounding: the notes do not
  show what the rounding alone does.
- **The settings.** A pilot chose a cost of the weights 10 times that of the earlier experiments,
  and 4 times the steps. With the earlier ones, 0 of 6 runs solve the chain. With no spare unit,
  0 of 2 runs solve it: 5 of 16 trainings give whole numbers that are right in each state of the
  lesson, with more inner neurons in use than the model has places.
- **The search.** The hand-written model guesses on none of these puzzles, and a learned model
  has 9 guesses at most in its 2,000 runs: a mean of 0.0 in its log. A learned model stops after a
  mean of 58.68 to 58.78 rounds, and the hand-written model after 62.54 to 62.66. The stronger rule
  does not save these rounds: a rule of whole numbers for the two sentences stops after the same
  number of rounds as one for the count, on each of the 12,000 puzzles.
- **What the runs do not show.** No training has 81 cells. A count in one lesson of that size says
  that the stronger rule has work there: the count removes more than the sentences in 160,343 of
  1,065,888 states. A lesson of 16 cells has each of the 288 answers, so no puzzle of these runs
  has a new answer. The logs do not keep the weights: the form of the new neurons is from one
  pilot training.
- **The limits.** Limit 1, the targets: at 16 cells, no hand-written sentence is left in a target
  of the three rule chains of Sudoku. The form of the count, the states of a lesson and the search
  are by hand. Limit 2, the layout: more is by hand than before. The spare units, the cost of the
  weights, the steps and the way to count a cause were chosen by hand, the last three in a pilot.

`experiments/removal_from_count/README.md` has the runs.

### The count of the removal at 81 cells

`experiments/removal_at_81` does the training of `experiments/removal_from_count` at 81 cells,
the size of a Sudoku. Each run has one training of the chain that removes candidates. The seed
400 chose the settings. Three runs with the seeds 401, 402 and 403 came after it, with no
change.

- **One training gives the rule at 81 cells.** With the settings of 16 cells, the whole-number
  weights of the chain give each target of the 765,888 states of its lesson and of the 285,888
  states of its test. 113,385 states of the test are not in the lesson. In 20,956 of them the
  count removes more than the two sentences.
- **The learned model answers its puzzles.** It gives the answer of each of 500 puzzles, with a
  mean of 1.12 guesses and 272.6 rounds. The hand-written model, with the two sentences, has a
  mean of 1.67 guesses and 309.76 rounds on these puzzles.
- **Three more seeds give it too.** With the seeds 401, 402 and 403 and no other change, each
  training gives whole-number weights with no wrong state in its lesson and in its test. Each
  learned model gives the answer of each of its 500 puzzles, with a mean of 1.06 to 1.22
  guesses. The hand-written model has 1.53 to 1.77.
- **The first run stopped for the memory of the graphics card.** The first step of the rounding
  now reads its examples in parts. With the cost of the weights on, 98 of the 239 checks after
  the step 60,000 had more than 10% wrong states. With the cost off, in the rounding, 39 of 40
  checks had none.
- **A lower cost does not round.** A run with a tenth of the cost kept its fit, and its
  whole-number output weights were wrong in 303,530 states. A pilot at 16 cells, with scratch
  programs, had the same: 0 of 20 trainings with a cost of 5e-4 or less gave right whole
  numbers, and 3 of 4 with the cost of 1e-3 did.
- **What the result does not say.** Four trainings do not give a rate. How often a training at
  81 cells gives right whole numbers is not measured: at 16 cells, 9 of 21 trainings did not.
- **The limits.** Limit 1, the targets: at 81 cells too, no hand-written sentence is in a target
  of the three rule chains of Sudoku. Limit 2, the layout: the run has no option that the runs
  at 16 cells do not have. Its 24 spare units are chosen by hand for this size.

`experiments/removal_at_81/README.md` has the runs.

### The count of the removal for the formulas

`experiments/formula_count` gives the lessons of the formulas the count that the lessons of
Sudoku have for the removal of candidates. For a formula it is the removal of a literal.

- **The count changes no target.** In each of 24 lessons, 12 seeds at each of two sizes, the
  count over the 2,000 answers of the lesson gives the number of the hand-written sum for each
  literal of each of the 900,000 states: 0 of 1,188,000,000 targets differ.
- **The reason.** The answers of the formulas of a lesson have one rule in common: a variable is
  true or false. So no cause rules a literal out alone, and a written literal rules out the
  other literal of its variable only. The clauses tie the variables of one formula together,
  and each formula has its own. The hand-written attention of the model reads them, and no
  training changes it.
- **The trainings.** Each of the 62 lines of the two logs of the trainings with the count is the
  line of `experiments/formula_answers` but for its seconds and for the two facts of the count:
  the same trainings, and no new evidence that the chains learn.
- **Few answers.** With the first 40 answers of a lesson, the count gives the sum in 24 of 24
  lessons. With 10 answers it does in 2 of 24: a count with too few answers has rules that are
  no rules of the formulas. No training learned such a rule: of 18 short trainings with
  lessons of 10, 20 and 40 formulas, 13 are solved with the hand-written table, and 5 gave no
  right whole numbers.
- **The limits.** Limit 1, the targets: the target of the removal of a literal reads no
  hand-written sum, no sentence and no table of pairs, and each of its numbers is the number
  of before. Still by hand for the formulas: what writes a literal, when a cause is open, which
  open cause the search takes first, and the check of an answer against its clauses. Limit 2,
  the layout: nothing is added.

`experiments/formula_count/README.md` has the runs.

### What a block reads, from one rule

`experiments/wide_reads` gives what a block reads by one rule that knows no task, for the 7
blocks of the formulas and the 5 blocks of the maze that train from answers. Until now a list
written by hand gave it for each block. By the rule, a block reads the groups of its list and
each **given group** of its task that its own chain does not make. A given group is a group of
neurons that a list names as a source of a block of the chains of the task, and that no inner
block of the same chain makes. A lesson has values for other groups too, the targets of the
chains: the rule gives a target to another block only if a list names it as a source.

- **A lesson cannot check the reads.** A lesson has single states, and a model runs in rounds.
  With the rule, a training can find whole numbers that are right in each state and wrong in a
  run. So runs of the model accept a training: the model with the learned tables must solve
  each of 200 made-up problems that have an answer. The check reads the problem and the run.
  For a maze it also reads the ways of 2,000 made-up mazes, the 200 of the runs and 1,800
  more: each move of a run must be a step of one of these ways. It asks no search program and
  no teacher.
- **The runs.** Each of the 24 runs of a seed ends with an accepted training, 20 of them at the
  first one: six seeds for each of the two tasks at each of two sizes, 29 trainings. The model
  of each accepted training gives the answer of the normal program and makes its guesses or
  moves in the same order, for each problem of its comparison: 120,000 comparisons of a model
  with a problem, over the 24 accepted models. A model has 2,000 to 10,000 problems, and the 6
  models of one task and size have the same ones. The program of the maze has the order of the
  directions of the learned model. The maze has 7 different lessons of its larger chain at
  the two sizes, not 14: the full size trains with the lesson of the small size.
- **What the runs reject.** The 5 rejected trainings have 0 wrong examples of 27,442,388 in
  their lessons, their tests and the states of the teacher, and from 3 to 181 good runs of 200.
- **A second draw.** Six other seeds ran one time, after the last change of the code. Each of
  their 24 runs of a seed ends with an accepted training, 20 of them at the first one, and each
  accepted model gives the answers and the guesses or moves of the program. The runs reject 4
  of the 28 trainings, which have 0 wrong examples of 19,192,942 and from 0 to 188 good runs
  of 200.
- **The limits.** Limit 2, the layout: the choice of the groups of each of these 12 blocks is
  gone. Still by hand: the groups that the lists name as sources, the chains with their inner
  blocks, the examples, the settings, and each block of Sudoku. Limit 1, the targets: nothing
  changes.

`experiments/wide_reads/README.md` has the runs.

### A pair of neurons for a learned output, and one share of resting for two chains

`experiments/fine_unit` connects a learned part to the hand-written search in another way. The
model computes with whole numbers, and a training rounds its weights to whole numbers before
they go into the model. A rounded weight can make a sum wrong by 1, and the search reads 1 as
"on". Here each learned neuron becomes a **pair** of neurons, and its weights are whole
numbers of a small **step**: 1/65,536 of the weight 1. The weight 1 is the **unit**: 65,536
steps. The readers of a pair get nothing if the sum of the neuron is below half a unit.

- **With no training.** With each learned group of a task as a pair, but the two counts of
  the Sudoku guess, each run of the model is the same as the run of the hand-written model,
  on 300 made-up problems for each of the three tasks at the full sizes. Two runs are the
  same if the same neurons are on in each round, and if the runs stop in the same round with
  the same answer and the same numbers of guesses and of steps back. The numbers of some
  outputs are different in such runs. Sums that are wrong by up to 0.45 of the unit in each
  round change no run in this sense, in 504 cases at the two sizes. Sums that are wrong by
  0.60 of the unit change each run.
- **With a training.** A training ends with whole numbers, one set of weights after the
  other, and it stops if the model is then wrong in more than one tenth of its examples.
  Here the weights of the last set stay fractions, in steps of 1/65,536. Two chains were
  trained at the small sizes: `writes` of the Sudoku and `moves` of the maze. Before, each
  had its own share of **resting**: the share of the examples in which an inner neuron is
  off in the first part of a training. The maze had 0.1, and the Sudoku had none.
- **The comparison.** A rule was fixed before the run: 12 seeds for each chain that no
  earlier training of the same task has, the
  shares 0.0 and 0.02, and a share serves both chains if 10 of the 12 trainings of the Sudoku
  and 9 of the 12 of the maze give a model that passes each check. The share 0.02 serves
  both, with 12 and 9: the maze is at the limit of the rule. With no resting the counts are 11
  and 5. The whole numbers of the same trainings alone pass in 4 and 8 trainings with the
  share 0.02, and in 5 and 2 with no resting: the maze needs the resting.
- **What the fractions do.** For the Sudoku, 15 of the 24 trainings gave no whole numbers,
  and each of them has a model in fine steps that is right in each example. A control with
  rounded weights is wrong in most examples of the lesson for each of the 15. In the runs
  of the checks, 11 of these 15 controls are right in each puzzle: the runs do not show
  that the Sudoku needs the fractions. For the maze, the fine steps add 4 passed trainings,
  each with a model that a function made smaller, and no run made a control smaller.
- **A model that is made smaller from its lesson can be wrong outside it.** A model of the
  maze in fine steps often has more neurons in use than the model has places. A function
  takes neurons out of use, by the examples of the lesson alone. It made 13 of 16 such models
  fit. 5 of the 13 were then wrong for the inputs with no position of the search, which no
  lesson has. A check of each input of the small maze found them, and so did the runs. A
  model of the full size has no check of each input.
- **The full size.** The two chains then ran at the sizes of the model with the share 0.02,
  each with a rule that was fixed before its run. The maze of 16 by 16 cells has the 12
  seeds of the comparison: the script trains each seed again at the small size, and it puts
  the weights into the larger grid. 9 of 12 give a model that passes, as at the small size,
  and the rule asks for 9. The Sudoku of 81 cells failed its rule. Its first two trainings
  stopped at the **stop check** of a training, which ends a training that is wrong in more
  than one tenth of its examples at a fixed step. With this check off, each of 4 trainings
  gives a model that passes: 3 with right whole numbers, and 1 with its model in fine steps.
  In these 4 trainings, the count of the check is above its limit in 251 to 266 of the 287
  checks before that step. The runs with no stop check came after the failure, on seeds that
  were read before: they are no fair measure.
- **What it does not show.** The comparison is at the small sizes, for two chains, with
  fine steps in the last set of weights only. 12 trainings for each chain do not show how
  many of 100 pass, and 4 trainings of the Sudoku at 81 cells show less. The stop check is
  off for that chain, and it is not repaired: a training that goes wrong runs to its end.
- **The limits.** Limit 2, the settings: the share of resting is one number for these two
  chains, at the small sizes and at the full size, where each chain had its own. The
  Sudoku at 81 cells has a new setting by hand for it: no stop check. New by hand too: the
  unit, the limits of the checks, the set of weights that has fine steps, and a limit of
  rounds for a run at the full size. Limit 1, the targets: nothing changes.

`experiments/fine_unit/README.md` has the runs.

## Tests

Most tests use made-up data. Some tests read real files. One test reads the real results in
`results/`. One test reads the saved outputs of the data notebook. Two tests read the trained
weights and the counts in `results/trained/`, and one test reads the saved outputs of the notebook
of the trained rules. Six tests read the files in `results/inner/`. One of them also reads
the files of two more runs in `experiments/shared_weights/logs/`, and one more test reads
the logs of the trainings of the conflict chain of SAT there. Six tests read the logs in
`experiments/answer_targets/logs/`, and two of these also read a file of `results/inner/`.
One test reads the logs in `experiments/guess_causes/logs/`, and one those in
`experiments/guess_turns/logs/`. One test reads the logs in
`experiments/guess_learned/logs/`. One test reads the logs in `experiments/guess_relayed/logs/`.
One test reads the logs in `experiments/guess_inside/logs/`, with two logs of
`experiments/guess_relayed/logs/` and a file of `results/inner/`.
One test reads the logs in `experiments/formula_answers/logs/`.
Two tests read the logs in `experiments/maze_ways/logs/` or the text of its folder.
Four tests read the logs in `experiments/other_regions/logs/` or the text of its folder.
Six tests read the logs, the notes or the text of `experiments/spare_places/`.
Ten tests read the logs, the notes or the text of `experiments/shared_cells/`, and two more read
a log of `experiments/spare_places/` for the script of the draw.
Two tests read the logs in `experiments/formula_guess/logs/`, and one of them reads the text of
its folder.
Two tests read the logs in `experiments/formula_marks/logs/` or the text of its folder.
Six tests read the logs, the notes or the text of `experiments/never_both/`.
Seven tests read the logs, the notes or the text of `experiments/removal_rule/`.
Seven tests read the logs, the notes or the text of `experiments/never_both_learned/`.
Ten tests read the logs or the text of `experiments/search_sentences/`.
Ten tests read the logs or the text of `experiments/forced_count/`.
Thirteen tests read the logs, the notes or the text of `experiments/targets_at_once/`.
Ten tests read the logs, the notes, the script of the runs or the text of
`experiments/removal_from_count/`.
Ten tests are for `experiments/removal_at_81/`: its scripts, its logs, its notes and its text.
Seven tests read the logs or the text of `experiments/formula_count/`.
Five tests read the logs or the text of `experiments/wide_reads/`.
Thirty-three tests are for `experiments/fine_unit/`: its two counting scripts, its four launch
scripts, its logs and its text.
A last test reads two
files of `results/inner/` with the saved outputs of the notebook of the inner neurons. This
command does the tests that use only the CPU:

```bash
make tests
```

This command does one test that uses the GPU. The first command does not start it:

```bash
make gpu-tests
```

For each pull request, GitHub starts the CPU tests. It runs them in 16 parts, side by side, and
each test is in exactly one part. The option `--part` of pytest runs one part: `--part=3/16` is
the third of 16 parts. The tests of a file stay in one part, and the parts take about the same
time: the split uses the seconds of the test files and of their long test functions in
`tests/part_times.json`. Only a file that takes longer than one part is cut. This command
measures the seconds again:

```bash
make part-times
```
