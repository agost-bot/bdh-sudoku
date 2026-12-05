"""This module has the functions that the scripts use to record their work."""

import json
import subprocess

import torch

from bdh_sudoku.paths import REPO_DIR


def write_json(path, value):
    """Replace a file. Other programs can read the old or the new file, but not a part."""
    new = path.with_suffix(".tmp")
    new.write_text(json.dumps(value, indent=1) + "\n")
    new.replace(path)


def nvidia_smi(*names):
    """Return the values of `nvidia-smi` for the first graphics processing unit (GPU) as texts."""
    query = "--query-gpu=" + ",".join(names)
    command = ["nvidia-smi", "--id=0", query, "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    return [text.strip() for text in result.stdout.split(",")]


def versions():
    """Return the commit, the state of the work tree, and the GPU, driver and PyTorch versions."""

    def git(*arguments):
        command = ["git", "--no-optional-locks", *arguments]
        result = subprocess.run(
            command, cwd=REPO_DIR, stdout=subprocess.PIPE, text=True, check=True
        )
        return result.stdout.strip()

    gpu, driver = nvidia_smi("name", "driver_version")
    return {
        "commit": git("rev-parse", "HEAD"),
        "clean_tree": git("status", "--porcelain") == "",
        "gpu": gpu,
        "driver": driver,
        "pytorch": torch.__version__,
    }
