"""The test of the software environment.

The dev container is the only supported setup. This module compares these parts of the environment
with the files of the repo:

- The Python version must be the version in `.devcontainer/devcontainer.json`.
- The installed packages must be the packages of `requirements.lock`.
- The image name in the variable `BDH_SUDOKU_IMAGE` must be the image name in
  `.devcontainer/devcontainer.json`. The container config sets this variable. The comparison finds
  a missing or different name. It does not find other changes of the config. It does not test the
  image, because a container cannot read the digest of its image.

This command does the comparison: `python -m bdh_sudoku.environment`
"""

import dataclasses
import importlib.metadata
import json
import os
import platform
import re
from pathlib import Path

from packaging.utils import canonicalize_name
from packaging.version import Version

REPO_DIR = Path(__file__).resolve().parents[2]
CONTAINER_CONFIG = REPO_DIR / ".devcontainer" / "devcontainer.json"
LOCK_FILE = REPO_DIR / "requirements.lock"
PYTHON_FEATURE = "ghcr.io/devcontainers/features/python:1"

# The container config puts the name and the digest of its image in this environment variable.
IMAGE_VARIABLE = "BDH_SUDOKU_IMAGE"

# The lock file does not have this package, because it is the package of this repo.
THIS_PACKAGE = "bdh-sudoku"


@dataclasses.dataclass(frozen=True)
class Environment:
    """The parts of the environment that `differences` compares."""

    image: str | None  # The image name, or None if the variable has no value.
    python: str  # The full version of Python.
    packages: dict[str, Version]  # The version of each package. The keys are canonical names.


def locked_packages(text):
    """Return the version of each package in the text of a lock file."""
    pins = re.findall(r"^([A-Za-z0-9._-]+)==([^\s;]+)", text, flags=re.MULTILINE)
    return {canonicalize_name(name): Version(version) for name, version in pins}


def installed_packages():
    """Return the version of each installed package, but not of this package.

    If a package has two different versions, raise an error.
    """
    packages = {}
    for distribution in importlib.metadata.distributions():
        name, version = canonicalize_name(distribution.name), Version(distribution.version)
        if packages.setdefault(name, version) != version:
            raise RuntimeError(
                f"The package {name} has two versions: {packages[name]} and {version}."
            )
    packages.pop(THIS_PACKAGE, None)
    return packages


def expected_environment():
    """Return the environment that the container config and the lock file give."""
    config = json.loads(CONTAINER_CONFIG.read_text())
    return Environment(
        image=config["image"],
        python=config["features"][PYTHON_FEATURE]["version"],
        packages=locked_packages(LOCK_FILE.read_text()),
    )


def current_environment(variables=os.environ):
    """Return the environment of this process. `variables` has the environment variables."""
    return Environment(
        image=variables.get(IMAGE_VARIABLE),
        python=platform.python_version(),
        packages=installed_packages(),
    )


def differences(expected, current):
    """Return one line of text for each difference between two environments."""
    pairs = {
        "image": (expected.image, current.image),
        "Python": (expected.python, current.python),
    }
    for name in sorted(expected.packages.keys() | current.packages.keys()):
        pairs[f"package {name}"] = (expected.packages.get(name), current.packages.get(name))
    return [
        f"{part}: the repo needs {want or 'nothing'}, and this setup has {have or 'nothing'}."
        for part, (want, have) in pairs.items()
        if want != have
    ]


def check_environment(variables=os.environ):
    """Return the current environment. If it is not the expected environment, raise an error."""
    current = current_environment(variables)
    lines = differences(expected_environment(), current)
    if lines:
        raise RuntimeError(
            "The environment is not correct. Use a new dev container.\n" + "\n".join(lines)
        )
    return current


def main():
    current = check_environment()
    print(
        f"The environment is correct: {current.image}, Python {current.python}, "
        f"{len(current.packages)} locked packages."
    )


if __name__ == "__main__":
    main()
