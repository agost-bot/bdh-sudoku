# BDH Sudoku

This project will train a Baby Dragon Hatchling (BDH) model on the Sudoku Extreme dataset. It will
have a tested Python package and two notebooks. Scripts will do the training and the scores.

This repo has the software environment, the data exploration, the split of the data, the code of the
model, the trainer and the training script. It has no trained model and no results yet.

This is an independent project. It is not affiliated with Pathway.

## Environment

The dev container is the only supported setup. It needs Docker, the NVIDIA Container Toolkit and
the `devcontainer` command. It also needs an NVIDIA graphics processing unit (GPU) with 16 GB of
memory and native bf16 (bfloat16).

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
devcontainer up --workspace-folder . --remove-existing-container --frozen-lockfile
```

After it installs the packages, the new container compares the environment with the files of the
repo. If a part is different, the command stops with an error. This command does the comparison
again in the same container:

```bash
devcontainer exec --workspace-folder . python -m bdh_sudoku.environment
```

The module `bdh_sudoku.environment` tells what the comparison can show. After a change of
`requirements.in`, this command makes `requirements.lock` again:

```bash
devcontainer exec --workspace-folder . bash .devcontainer/lock.sh
```

After a change of `requirements.lock` or of the container config, make a new container.

### Sources

The base image comes from Docker Hub. The dev container features come from the GitHub Container
Registry. They install Ubuntu packages and build Python from its source code. In the tested build,
the Python packages came from the Python Package Index (PyPI), PyTorch and NVIDIA.

The digests identify the base image and the features. The hashes in `requirements.lock` identify
the files of the Python packages. They do not show which host gave a file. The two package indexes
in this file do not limit the hosts, because their pages can link to other hosts. The digests and
hashes do not include the Ubuntu packages or the Python source code. The project does not promise
an identical environment.

## Data and split

The project uses the dataset
[sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme), revision
`58942f96baeb572ca3127e2a9e9c70f330783d6b`. The exploration and the split use only `train.csv`.
This command downloads `train.csv` (about 719 MB) into the folder `data/`. If its checksum (Secure
Hash Algorithm 256-bit, SHA-256) is not correct, the command does not make `train.csv`.

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p data && cd data &&
  curl --fail --location --output train.csv.part \
    https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/train.csv &&
  echo "64b46674db0148e0d73a16346dadeb2b1c00824d3fca3f85b2ae7037f6b4b38e  train.csv.part" |
  sha256sum --check && mv train.csv.part train.csv'
```

Git ignores the folder `data/`. The code also tests the checksum of `train.csv`, its number of
puzzles and each solution.

This command explores the data and makes the split:

```bash
devcontainer exec --workspace-folder . python -m bdh_sudoku.split
```

The command uses only the central processing unit (CPU). If the folder `data/split/` exists, the
command stops, because a saved split does not change. Before it saves the split, it does the data
tests and the leak tests. It also makes sure that all arrays agree with the draw. It saves the
files in a temporary folder, loads them and does these tests again. Only after that, it gives the
folder its final name. If the command stops early, it can leave a folder with a name that starts
with `split-`. Remove that folder. The command saves these files in `data/split/`:

- `training.npy`, `selection.npy` and `confirmation.npy` have the row numbers of each set. The first
  puzzle of `train.csv` has the row number 0. The selection set and the confirmation set have only
  puzzles with a score. The selection set has a fixed random order.
- `selection_random.npy` and `confirmation_random.npy` tell if each of these puzzles is a random
  puzzle.
- `grids.npy` has the number of the solution grid of each puzzle in `train.csv`.
- `settings.json` has the values of the rule, each option, the selected option and the result of
  the draw. It also has the audit table and the row count of each `.npy` file.
- `exploration.json` has the totals of the data exploration.
- `checksums.json` has the checksum of each other file. When the code loads the split, it tests all
  files and row counts.

The module `bdh_sudoku.split` describes the sets and has the rule and the draw.

## Model

The module `bdh_sudoku.model` has the model and describes its calculation. The model is a form of
BDH-GPU from [The Dragon Hatchling](https://arxiv.org/abs/2509.26507), a paper from Pathway. It has
1, 2 or 4 layers in each step. All layers use the same weights. Thus the model has 6,317,056
parameters with each layer count.

The file `tests/reference.npz` has the made-up puzzles and the reference logits of the regression
test. This test compares the outputs of the model (its logits) with these saved outputs. It finds
accidental changes to the calculation. The file does not have the random weights.
`tests/test_model.py` makes the weights from their seed, order and shapes.

## Training

The module `bdh_sudoku.train` has the trainer. It describes the config files, the runs, the stops
and the files of a run. The folder `configs/` has these config files:

- `search_1.json`, `search_2.json` and `search_4.json` are for the search runs with 1, 2 and 4
  layers. Each run has 62,500 updates.
- Each of the files `final_1.json`, `final_2.json` and `final_4.json` continues one search run. The
  final run starts from the checkpoint at update 50,000 and ends at update 125,000.

A run needs the GPU, `data/train.csv` and the split in `data/split/`. The trainer makes sure that
the split has the checksums in `bdh_sudoku.split`. For the runs of this project, use the training
script below. It also monitors the GPU and counts the time. This command starts one run with no
monitor:

```bash
devcontainer exec --workspace-folder . python -m bdh_sudoku.train configs/search_1.json
```

A run can stop early. If it has a checkpoint, use the same command with `--resume`. The run
continues from its last checkpoint. If it has no checkpoint, use the first command again, also if
its folder exists. The run saves its files in `runs/`. Git ignores this folder.

At the end of a run, the exit code is 0. If SIGTERM or SIGINT stops the training, the trainer saves
a checkpoint and the exit code is 3. Before the training starts, these signals end the process
immediately, because it has nothing new to save. In this case, a shell shows the exit code 143 for
SIGTERM and 130 for SIGINT.

### Training script

The module `bdh_sudoku.run_training` has the training script. It does the three search runs, one
after another, and it monitors the GPU. If a run has a checkpoint, the script uses `--resume`. It
skips a complete run. Only one copy of the script can run at a time. The module tells when the
script gives a warning and when it stops. It also describes the files and the exit codes.

This command starts the script in the background:

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.run_training < /dev/null >> runs/monitor/output.log 2>&1'
```

This command shows the status and the last messages:

```bash
devcontainer exec --workspace-folder . bash -c \
  'cat runs/monitor/status.json; tail -n 20 runs/monitor/messages.log'
```

Some seconds after each start, make sure that the state is `running` and the time is new. If the
state is different or the time is old, read `runs/monitor/output.log`. This file has the error
messages of the script and the output of the trainer. During a run and its stop, the script
replaces the status file about each 15 seconds. If its state is `running` and its time is more than
2 minutes old, the script is not active. The status file has only the active warnings. The file
`runs/monitor/messages.log` has all warnings.

After a stop, use the start command again, with no `--used-hours`. For a final run, put its config
file after `bdh_sudoku.run_training`, for example `configs/final_2.json`.

This command stops the script and its run:

```bash
devcontainer exec --workspace-folder . pkill -f 'bdh_sudoku[.]run_training'
```

The script sends SIGTERM to the trainer and waits for its checkpoint. After that, the state is
`stopped`.

All jobs together can use 168 GPU hours. The script saves the total time in `runs/total_hours.json`,
and it stops a job before this limit. If other GPU jobs used time before the first run, use
`--used-hours` for the first start, for example `--used-hours 2`. After that, the file has this
time. Do not use the option again. If the script cannot read the file, it stops with an error. It
does not start again from 0. During a job, the total also has a reserve of 195 seconds. If the
script dies during a job, the total can be up to about 195 seconds too high. If the trainer also
does not stop in 180 seconds, the total can be too low.

The temperature limits of the script are for the GPU of this project. The limit of this GPU is
88 °C. Thus `WARM` is 10 °C below this limit, and `HOT` is 3 °C below it. Before the first start on
a different GPU, use this command:

```bash
devcontainer exec --workspace-folder . nvidia-smi \
  --query-gpu=temperature.gpu,temperature.gpu.tlimit --format=csv
```

The sum of the two values is the limit of the GPU. If it is not 88 °C, change `WARM` and `HOT` in
the module to the same distances below the new limit. The script does not read the Xid errors of the
GPU driver, because the container cannot read the kernel log.

### Scores

The module `bdh_sudoku.score` has the functions for all scores. If all 81 digits of its answer are
correct, the model solves the puzzle. The progress scores are preliminary.

## Tests

This command does the tests in the container:

```bash
devcontainer exec --workspace-folder . python -m pytest
```

This command does one test on the GPU. The first command does not start this test:

```bash
devcontainer exec --workspace-folder . python -m pytest -m gpu
```

All tests use only made-up data. The tests of the first command use only the CPU. They show these
facts:

- The image name in the container config has a digest. It also has version 13.4 or older of CUDA
  (Compute Unified Device Architecture). The config gives this name and access to the GPU
  (`--gpus=all`) to the container.
- `.devcontainer/devcontainer-lock.json` has the digest of each feature in the container config.
- `requirements.lock` has the version and a hash of each package, and it agrees with
  `requirements.in`. It permits only wheels, and it gives only the package indexes of PyPI and
  PyTorch.
- The installed packages are the same as the packages in the lock file. PyTorch can use NumPy
  arrays in a calculation on the CPU.
- The environment comparison finds each type of difference.
- Each Sudoku symmetry keeps a solution valid and does not change its canonical form. With many
  random symmetries, the test finds no difference from equal chances in three counts. They are the
  orders of the rows and of the columns, the allowed pairs of two parts, and the different orders
  of the digits. Equal random numbers do not change the chances.
- For three solutions, the canonical form is the smallest grid that a search of all 3,359,232
  symmetries of the cells finds.
- The canonical form refuses a wrong input before it calls the C code.
- The simple rules give the same result as a slow version that does one rule at a time.
- The data reader refuses a wrong file. If a file changes after the checksum, the code still uses
  the content that has the checksum. The data tests find each type of problem. The exploration
  gives the known totals of small examples.
- The split rule agrees with the formulas, the limits, the targets and the order in
  `bdh_sudoku.split`. All its comparisons have no round-off.
- For each of the 126 options, the draw agrees with a slow version that draws one grid at a time.
  After a rejected draw, the rule selects the best of the other options.
- The sets share no known solution grid. The leak tests find a shared grid, also if the puzzles are
  different. They also find a shared puzzle.
- The split test compares each array with a new draw. It finds an absent, additional or duplicate
  puzzle, a wrong order, a wrong mark for a random puzzle, and wrong grid numbers.
- A second run gives the same files. The code refuses a changed or absent file. A stopped save, or
  a failed test of the saved files, leaves no folder with the final name.
- The logits of the model agree with the reference logits for 1, 2 and 4 layers, after each of four
  steps. The largest difference is at most 1e-5. The numbers are float32.
- The puzzles in `tests/reference.npz` are made-up puzzles from a fixed seed.
- The model has 6,317,056 parameters with each layer count. It refuses other layer counts. Its
  first weights are normal random numbers with a standard deviation of 0.02. They come only from
  the generator that the code gives to the model.
- For each weight matrix, the gradient agrees with the effect of small changes to the weights. Two
  calculations of the gradient on the CPU give the same numbers.
- The batches keep the order of the puzzles. The number of puzzles in a batch does not include the
  empty puzzles that fill the last batch. If one cell is wrong, the model does not solve the
  puzzle. A number of layer passes must be a complete number of steps. The confidence of an answer
  uses only the empty cells.
- The learning rates agree with the formulas at the important updates of the search runs and the
  final runs. The decay of the averaged weights agrees with its formula.
- Each epoch uses each training puzzle one time. All layer counts use the same puzzles and
  symmetries. Each type of random draw has its own stream of random numbers.
- The trainer uses only the training set and the progress puzzles. The progress puzzles are fixed
  random puzzles of the selection set.
- The loss, the gradient and the update agree with a separate calculation of the recipe. The
  gradient of each part of the loss goes only through the steps of that part. For each layer count,
  one part has 16 layer passes.
- If the loss or the gradient norm is not finite, the trainer stops. It does not do the update and
  it saves no new checkpoint.
- A progress score uses the averaged weights. It does not change the training.
- On the CPU, a run that stops and continues is exactly the same as a run with no stop. The test
  compares all saved values, except the times, and the next random draws. It stops a run in the
  middle of an epoch, before, during and after a progress score, and at each named checkpoint. One
  test uses the full model.
- On the CPU, a branch with the final schedule is exactly the same as one run that uses it from the
  start. The branch can also stop and continue.
- A resume refuses a changed setting, different data or a different layer count. A branch needs a
  named checkpoint and must end after it. It changes only its listed settings, and it records three
  checksums. It continues from its own checkpoint, also if the first run changes its named
  checkpoint later.
- A checkpoint gets its final name only after its content is on the disk. Before the trainer
  deletes an old checkpoint, the new name and the new folders are also on the disk. If a save fails
  before the new name, all old checkpoints stay. The trainer keeps the last three regular
  checkpoints and all named ones.
- If the number of updates is not a multiple of the log interval, the log also has the last updates.
- During the training, the signals SIGTERM and SIGINT stop the trainer after it saves a checkpoint.
  A stop also ends a progress score after its current batch. A stop during a save does not start a
  new update. Before the training, these signals end the process, also if a shell started it with
  ignored signals. If a run has no checkpoint, the first command can start it again.
- The training script starts its jobs in order. It continues a stopped run and skips a complete run.
  If a progress score is due at the end and is absent, the run is not complete. If a job fails or
  stops early, the script starts no other job.
- If the script gets SIGTERM or SIGINT, it sends SIGTERM to the job and waits for it. A made-up hot
  GPU also stops a made-up slow job, and so does an error of the script. If a job does not stop, the
  script kills it. During the stop, the script continues to read the GPU. If a job fails during a
  stop, the state is `failed`. Each job starts with the normal handlers of these signals.
- The monitor uses each limit in `bdh_sudoku.run_training`. The readings of `nvidia-smi` and the
  work speeds are made-up. The speed of a branch uses only the updates after its start. The
  current speed uses only the updates after the job starts.
- The total time is the sum of the times of all jobs, also of failed jobs. The script stops a
  made-up job before the time limit. After a restart, the total is the same, and the script starts
  no job above the limit. If the script cannot read the saved total, it stops and starts no job.
- A second copy of the script cannot start. If the script dies, its job gets SIGTERM, and the saved
  total includes a reserve for its stop. A new copy can start only after this job ends.

The GPU test does three updates, one progress score and one resume with the 2-layer model. It uses
bf16. It also uses `torch.compile` for the model and its averaged weights. It does not measure the
speed or the memory. It does not test if two runs on the GPU give the same numbers.

For each pull request, `.github/workflows/tests.yml` starts the CPU tests on GitHub. The GitHub job
does not use the dev container. It uses the same Python version and the same packages.
