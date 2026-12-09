"""A graph of neurons whose weights are written by hand.

A `Builder` makes the three graphs of the model from names. `Builder.model` gives the result as a
`Model`. The three graphs are:

- `gx`: the weight `gx[i, j]` goes from the output y of neuron j to the input x of neuron i.
- `gy`: the weight `gy[i, v]` goes from the attention value of neuron v to the gate of neuron i.
- `gs`: the synapse (v, k) is in the graph if the Hebbian rule can change it. Neuron v is its value
  neuron and neuron k is its key neuron.

A weight can be positive (excitatory) or negative (inhibitory). All weights are whole numbers.
"""

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Model:
    """The graphs of one model. Each edge array has one entry for each edge."""

    count: int  # The number of neurons, n.
    groups: dict[str, np.ndarray]  # The neuron numbers of each named group.
    drive: np.ndarray  # The constant input to x (n,). It is 1 for the bias neuron only.
    gx_target: np.ndarray
    gx_source: np.ndarray
    gx_weight: np.ndarray
    gy_target: np.ndarray
    gy_value: np.ndarray
    gy_weight: np.ndarray
    gs_value: np.ndarray
    gs_key: np.ndarray
    order: int  # The side of a box. A normal Sudoku has the order 3.

    @property
    def side(self):
        return self.order * self.order

    @property
    def cells(self):
        return self.side * self.side

    def names(self):
        """Return the name of each neuron, for example `cand[3,4]`."""
        names = np.empty(self.count, dtype=object)
        for group, numbers in self.groups.items():
            for position in np.ndindex(numbers.shape):
                inside = ",".join(str(part) for part in position)
                names[numbers[position]] = f"{group}[{inside}]" if inside else group
        return names


def _coalesce(first, second, weight, count):
    """Add the weights of equal edges and remove the edges with the weight 0."""
    if not first:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    first, second, weight = (np.concatenate(parts) for parts in (first, second, weight))
    keys, inverse = np.unique(first * count + second, return_inverse=True)
    total = np.zeros(len(keys), dtype=np.int64)
    np.add.at(total, inverse, weight)
    keep = total != 0
    return keys[keep] // count, keys[keep] % count, total[keep]


class Builder:
    """Collects the neurons and the edges of a model."""

    def __init__(self, order):
        self.order = order
        self.count = 0
        self.groups = {}
        self._gx = ([], [], [])
        self._gy = ([], [], [])
        self._gs = ([], [], [])

    def neurons(self, name, *shape):
        """Make a group of new neurons with the shape and return their numbers."""
        if name in self.groups:
            raise ValueError(f"The group {name} is already in the graph.")
        size = int(np.prod(shape, dtype=np.int64))
        numbers = np.arange(self.count, self.count + size).reshape(shape)
        self.count += size
        self.groups[name] = numbers
        return numbers

    @staticmethod
    def _add(lists, first, second, weight):
        first, second, weight = np.broadcast_arrays(first, second, weight)
        for parts, array in zip(lists, (first, second, weight), strict=True):
            parts.append(np.asarray(array, dtype=np.int64).ravel())

    def excite(self, targets, sources, weight=1):
        """Add `weight` to gx[target, source]. The three arguments broadcast together."""
        self._add(self._gx, targets, sources, weight)

    def excite_matrix(self, targets, sources, weights):
        """Add the matrix `weights` (targets, sources) to gx. The groups are flattened."""
        targets, sources, weights = np.ravel(targets), np.ravel(sources), np.asarray(weights)
        if weights.shape != (len(targets), len(sources)):
            raise ValueError("The matrix must have one line for each target neuron.")
        # Only the entries that are not 0 become edges.
        rows, columns = np.nonzero(weights)
        self.excite(targets[rows], sources[columns], weights[rows, columns])

    def gate(self, targets, values, weight=1):
        """Add `weight` to gy[target, value]. The three arguments broadcast together."""
        self._add(self._gy, targets, values, weight)

    def synapses(self, values, keys):
        """Put the synapses (value, key) into gs. The two arguments broadcast together."""
        self._add(self._gs, values, keys, 1)

    def model(self, bias):
        """Return the finished model. `bias` is the neuron that gets the constant input 1."""
        drive = np.zeros(self.count, dtype=np.int64)
        drive[bias] = 1
        gx = _coalesce(*self._gx, self.count)
        gy = _coalesce(*self._gy, self.count)
        gs_value, gs_key, _ = _coalesce(*self._gs, self.count)
        return Model(self.count, dict(self.groups), drive, *gx, *gy, gs_value, gs_key, self.order)
