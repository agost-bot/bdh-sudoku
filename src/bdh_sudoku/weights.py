"""This module exports the weights of a model to a `safetensors` file and loads this file.

Only these two functions need the package `safetensors`. The scores of checkpoints do not need it.
"""

import torch

from bdh_sudoku.model import BDH


def export(model, path):
    """Save the weights of a model. The metadata of the file has the number of layers."""
    from safetensors.torch import save_file

    save_file(model.state_dict(), path, metadata={"layers": str(model.layers)})


def load(path):
    """Return the model in a file of `export`."""
    from safetensors import safe_open

    with safe_open(path, framework="pt") as file:
        model = BDH(int(file.metadata()["layers"]), torch.Generator())
        model.load_state_dict({name: file.get_tensor(name) for name in file.keys()})
    return model
