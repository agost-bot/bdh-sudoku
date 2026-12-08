"""A copy of the layer of `BDH` that can change the read and the heads, and can record values.

With no change, `layer` does the same operations as `BDH.layer` in the same order. Thus it gives
the same numbers. A `Change` can do these things:

- `read`: "peers" keeps only the read weights from the 20 peers of a cell. "nonpeers" keeps only
  the weights from the other 60 cells. "zero" sets all read weights to 0.
- `swap`: the puzzles make fixed pairs, positions 2k and 2k + 1 of the batch. Each puzzle reads
  the x and v of the other puzzle of its pair. The batch must have an even number of puzzles.
- `heads_off`: the heads in this tuple have x = 0 in each layer. Then they do not read or write.
- `layer_heads_off`: pairs (layer, head). The head has x = 0 only in this layer of each step. The
  first layer of a step is layer 0.
- `layers`: the number of layers in each step. None keeps the number of the model.

The read weight of cell i on cell j for one head is w_ij = x_i · x_j, with j different from i.
"""

import dataclasses

import numpy as np
import torch
import torch.nn.functional as F

from bdh_sudoku.grid import UNITS, UNITS_OF_CELL
from bdh_sudoku.model import HEADS, D, layer_norm

# PEER_MASK[i, j] is True if cell j is one of the 20 peers of cell i.
PEER_MASK = np.zeros((81, 81), dtype=bool)
for _cell, _units in enumerate(UNITS_OF_CELL):
    PEER_MASK[_cell, UNITS[_units].ravel()] = True
np.fill_diagonal(PEER_MASK, False)
PEERS = np.array([np.flatnonzero(row) for row in PEER_MASK])  # (81, 20)
PEER_TENSOR = torch.from_numpy(PEER_MASK)


@dataclasses.dataclass(frozen=True)
class Change:
    """A change of the layer. The default is no change."""

    read: str | None = None
    swap: bool = False
    heads_off: tuple = ()
    layer_heads_off: tuple = ()
    layers: int | None = None

    def __post_init__(self):
        if self.read not in (None, "peers", "nonpeers", "zero"):
            raise ValueError(f"The read change {self.read} is not known.")


def head_keep(change, position, device, dtype):
    """Return a tensor (HEADS) with 0 for each head that is off in this layer, or None."""
    off = set(change.heads_off)
    off |= {head for layer, head in change.layer_heads_off if layer == position}
    if not off:
        return None
    keep = torch.ones(HEADS, device=device, dtype=dtype)
    keep[sorted(off)] = 0
    return keep


def partners(n, device):
    """Return the position of the other puzzle of each pair: 1, 0, 3, 2 and so on."""
    if n % 2:
        raise ValueError("The swap of reads needs an even number of puzzles.")
    return torch.arange(n, device=device) ^ 1


def read_weights(x, change):
    """Return the read weights (HEADS, n, 81, 81) of the layer. x is (HEADS, n, 81, neurons)."""
    own_cell = torch.eye(81, dtype=torch.bool, device=x.device)
    source = x[:, partners(x.shape[1], x.device)] if change.swap else x
    weights = (x @ source.mT).masked_fill(own_cell, 0.0)
    if change.read == "zero":
        weights = torch.zeros_like(weights)
    elif change.read in ("peers", "nonpeers"):
        peers = PEER_TENSOR.to(x.device)
        keep = peers if change.read == "peers" else ~peers & ~own_cell
        weights = weights.masked_fill(~keep, 0.0)
    return weights


def layer(model, v, position=0, change=Change(), record=None):
    """Do one layer on the vectors (n, 81, D) with a change.

    `position` is the place of the layer in the step, from 0. If `record` is a dict, the function
    puts the values x, the read weights and y of this layer into it.
    """
    n = len(v)
    x = F.relu(v.reshape(1, n * 81, D) @ model.D_x).view(HEADS, n, 81, -1)
    keep = head_keep(change, position, x.device, x.dtype)
    if keep is not None:
        x = x * keep[:, None, None, None]
    weights = read_weights(x, change)
    a = weights @ (v[partners(n, v.device)] if change.swap else v)
    y = F.relu(layer_norm(a).view(HEADS, n * 81, D) @ model.D_y).view_as(x) * x
    if record is not None:
        record.update(x=x, weights=weights, y=y)
    changes = y.view(HEADS, n * 81, -1) @ model.E.view(HEADS, -1, D)
    return layer_norm(v + layer_norm(changes.sum(0).view_as(v)))


def layer_count(model, change):
    """Return the number of layers in each step."""
    return model.layers if change.layers is None else change.layers


def step(model, v, v0, change=Change()):
    """Do one step with a change: each layer one time, then add v0 and normalize the sum."""
    for position in range(layer_count(model, change)):
        v = layer(model, v, position, change)
    return layer_norm(v + v0)
