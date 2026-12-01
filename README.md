# BDH Sudoku

This project will train a Baby Dragon Hatchling (BDH) model on the Sudoku Extreme dataset. It will
have one reproducible notebook and a tested Python package.

This repo has the software environment, the data exploration, the split of the data and the code of
the model. It has no trained model and no results yet.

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
`58942f96baeb572ca3127e2a9e9c70f330783d6b`. The exploration and the split use only `train.csv`. Put
this file in the folder `data/`. Git ignores this folder. The code tests the checksum of the file,
its number of puzzles and each solution.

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

## Tests

This command does the tests in the container:

```bash
devcontainer exec --workspace-folder . python -m pytest
```

The tests use only the CPU and made-up data. They show these facts:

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

For each pull request, `.github/workflows/tests.yml` starts these tests on GitHub. The GitHub job
does not use the dev container. It uses the same Python version and the same packages.
