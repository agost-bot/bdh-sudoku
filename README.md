# BDH Sudoku

This project will train a Baby Dragon Hatchling (BDH) model on the Sudoku Extreme dataset. It will
have one reproducible notebook and a tested Python package.

This repo has the software environment and its tests. It has no model and no results yet.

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

## Tests

This command does the tests in the container:

```bash
devcontainer exec --workspace-folder . python -m pytest
```

The tests use only the central processing unit (CPU). They show these facts:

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

For each pull request, `.github/workflows/tests.yml` starts these tests on GitHub. The GitHub job
does not use the dev container. It uses the same Python version and the same packages.
