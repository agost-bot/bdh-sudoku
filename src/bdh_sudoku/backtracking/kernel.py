"""One round of the model, in two reference forms.

The state of the model is the output y of each neuron (n,) and the synapse matrix sigma (n, n).
One round changes the state with these four lines. `relu` makes negative numbers 0.

    x     = drive + relu(gx @ y)
    a     = sigma @ x
    y     = relu(gy @ a) * x
    sigma = sigma + gs * outer(y_before, x)

- x is the input of each neuron. `drive` is a constant input. It is 1 for the bias neuron only.
- a is the linear attention. The x of the key neurons is the query. It reads the synapses.
- The new y of a neuron is its x multiplied by its gate. The gate reads the attention.
- The last line is the Hebbian rule. A synapse (v, k) of the graph gs grows by the product of
  the y of its value neuron (before the round) and the x of its key neuron.

`dense_step` does these four lines with matrices. `sparse_step` does the same operations on the
lists of edges. It is faster for a large model. All numbers are whole numbers and the sums stay
far below 2**53. Thus the two forms give the same numbers in float64.
"""

import dataclasses

import numpy as np


def checked_clues(model, clues):
    """Return the clues of some puzzles (puzzles, cells) after a check of the digits."""
    clues = np.asarray(clues)
    if clues.size % model.cells:
        raise ValueError(f"A puzzle must have {model.cells} cells.")
    clues = clues.reshape(-1, model.cells)
    if clues.size and not 0 <= clues.min() <= clues.max() <= model.side:
        raise ValueError(f"A clue must be a digit from 0 to {model.side}.")
    return clues


def encode(model, clues):
    """Return the first y of a puzzle (n,). `clues` has one digit for each cell, 0 for empty.

    The first y is the only place where the puzzle enters the model. It has the start neuron and
    one clue neuron for each given digit.
    """
    clues = checked_clues(model, clues).reshape(model.cells)
    y = np.zeros(model.count, dtype=np.float64)
    y[model.groups["start"]] = 1
    given = np.flatnonzero(clues)
    y[model.groups["clue"][given, clues[given] - 1]] = 1
    return y


def decode(model, y):
    """Return the digit of each cell from the answer neurons, and 0 for a cell with no answer."""
    answer = np.asarray(y)[model.groups["answer"]] > 0
    digits = answer.argmax(axis=1) + 1
    return np.where(answer.sum(axis=1) == 1, digits, 0).astype(np.uint8)


@dataclasses.dataclass
class SparseState:
    y: np.ndarray  # (n,)
    sigma: np.ndarray  # One number for each synapse of gs.
    x: np.ndarray | None = None  # The x of the last round.
    a: np.ndarray | None = None  # The attention of the last round.


def sparse_start(model, clues):
    """Return the state before the first round."""
    return SparseState(encode(model, clues), np.zeros(len(model.gs_value), dtype=np.float64))


def sparse_step(model, state):
    """Return the state after one round."""
    n = model.count
    y = state.y
    x = model.drive + np.maximum(
        np.bincount(model.gx_target, model.gx_weight * y[model.gx_source], n), 0
    )
    a = np.bincount(model.gs_value, state.sigma * x[model.gs_key], n)
    gate = np.maximum(np.bincount(model.gy_target, model.gy_weight * a[model.gy_value], n), 0)
    sigma = state.sigma + y[model.gs_value] * x[model.gs_key]
    return SparseState(gate * x, sigma, x, a)


def dense_matrices(model, device="cpu"):
    """Return the matrices gx, gy and gs (n, n) and the vector `drive` as float64 tensors."""
    import torch

    def matrix(rows, columns, values):
        result = torch.zeros(model.count, model.count, dtype=torch.float64, device=device)
        result[torch.as_tensor(rows), torch.as_tensor(columns)] = torch.as_tensor(
            values, dtype=torch.float64, device=device
        )
        return result

    gx = matrix(model.gx_target, model.gx_source, model.gx_weight)
    gy = matrix(model.gy_target, model.gy_value, model.gy_weight)
    gs = matrix(model.gs_value, model.gs_key, np.ones(len(model.gs_value)))
    drive = torch.as_tensor(model.drive, dtype=torch.float64, device=device)
    return gx, gy, gs, drive


def dense_step(matrices, y, sigma):
    """Return x, the new y and the new sigma after one round."""
    import torch

    gx, gy, gs, drive = matrices
    x = drive + torch.relu(gx @ y)
    a = sigma @ x
    new_y = torch.relu(gy @ a) * x
    sigma = sigma + gs * torch.outer(y, x)
    return x, new_y, sigma
