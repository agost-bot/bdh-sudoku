"""The fast kernel in C and the function that solves puzzles with it.

The C code is in `kernel.c`. The module compiles it with `gcc` when a process first needs it. The
C code does the same round as `kernel.py` and gives the same numbers. `FastKernel.checksums` and
`reference_checksums` let a test compare the two, round by round.

A run has no limit of rounds if the caller gives none. It ends when a round changes nothing.
"""

import ctypes
import dataclasses
import functools
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bdh_sudoku.backtracking import kernel

SOURCE = Path(__file__).with_name("kernel.c")

_POINTERS = (
    "xs_ptr xs_target xs_weight ys_ptr ys_target ys_weight sk_ptr sk_value sv_ptr sv_key sv_pos"
).split()


class _Graph(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int32), ("bias", ctypes.c_int32)] + [
        (name, ctypes.POINTER(ctypes.c_int32)) for name in _POINTERS
    ]


@functools.cache
def _library():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "kernel.so"
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", path, SOURCE], check=True)
        library = ctypes.CDLL(str(path))

    def array(dtype, ndim=1):
        return np.ctypeslib.ndpointer(dtype, ndim=ndim, flags="C_CONTIGUOUS")

    graph = ctypes.POINTER(_Graph)
    int32, int64 = array(np.int32), array(np.int64)
    count, size = ctypes.c_int64, ctypes.c_int32
    table = array(np.int64, 2)
    library.bdh_run.argtypes = [graph, count, int64, int32, count, size, int32, size, int32, size]
    library.bdh_run.argtypes += [int64, table, array(np.uint8, 2), table]
    library.bdh_trace.argtypes = [graph, int32, count, count, array(np.uint64, 2)]
    library.bdh_record.argtypes = [graph, int32, count, count, size, int32, size, int64, int32]
    library.bdh_record.argtypes += [table, table]
    for function in (library.bdh_run, library.bdh_trace, library.bdh_record):
        function.restype = ctypes.c_int
    return library


def _check(status):
    """Raise the error of a status of `kernel.c`."""
    if status == 1:
        raise MemoryError("The C kernel has no memory for the state of a run.")
    if status == 2:
        raise OverflowError("A number of the run does not fit into 64 bits.")
    if status:
        raise RuntimeError(f"The C kernel returned the unknown status {status}.")


def _grouped(keys, count):
    """Return the stable order that groups the entries by key, and the start of each group."""
    order = np.argsort(keys, kind="stable")
    starts = np.zeros(count + 1, dtype=np.int32)
    np.cumsum(np.bincount(keys, minlength=count), out=starts[1:])
    return order, starts


def _mix(count):
    """Return the multiplier of each position in a checksum. `kernel.c` has the same function."""
    with np.errstate(over="ignore"):
        z = np.arange(count, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


@dataclasses.dataclass(frozen=True)
class Runs:
    """The result of the runs of some first states. The arrays have one line for each run."""

    rounds: np.ndarray  # The first round that did not change the state, or -1 for none.
    watched: np.ndarray  # For each watched neuron, the number of rounds with an output.
    active: np.ndarray  # For each read neuron, True if it has an output at the end.
    x_active: np.ndarray  # The sum, on the rounds, of the number of neurons with x > 0.
    y_active: np.ndarray  # The same for y.
    max_sigma: np.ndarray  # The largest synapse.
    x_peak: np.ndarray  # The largest number of neurons with x > 0 in one round.
    y_peak: np.ndarray  # The same for y.
    wipes: np.ndarray  # The number of times that the run set each y to 0.


class FastKernel:
    """The graphs of a model in the form that `kernel.c` reads."""

    def __init__(self, model):
        n = model.count
        # A list of the C kernel can hold two entries for each neuron, and its counter has 32
        # bits.
        if not 1 <= n < 2**30:
            raise ValueError("The C kernel needs a model with 1 to 2**30 - 1 neurons.")
        # The place of the 1 in `drive` becomes the number of the bias neuron in C. Thus `drive`
        # must have exactly one number for each neuron.
        if np.shape(model.drive) != (n,):
            raise ValueError("The constant input must have one number for each neuron.")
        if (model.drive == 1).sum() != 1 or (model.drive != 0).sum() != 1:
            raise ValueError("The C kernel needs exactly one neuron with the constant input 1.")
        ends = (model.gx_target, model.gx_source, model.gy_target, model.gy_value)
        for numbers in (*ends, model.gs_value, model.gs_key):
            if len(numbers) >= 2**31:
                raise ValueError("The C kernel needs less than 2**31 edges in a graph.")
            if len(numbers) and not 0 <= numbers.min() <= numbers.max() < n:
                raise ValueError("An edge of the model has a neuron that is not in the model.")
        for numbers in (*ends, model.gs_value, model.gs_key, model.gx_weight, model.gy_weight):
            # C gets whole numbers. A weight such as 2.5 would lose its fraction on the way.
            if not np.issubdtype(np.asarray(numbers).dtype, np.integer):
                raise ValueError("The C kernel needs whole numbers for the edges and the weights.")
        for weights in (model.gx_weight, model.gy_weight):
            # The check is on the smallest and the largest weight, not on absolute values: the
            # absolute value of the most negative 64-bit number does not fit into 64 bits.
            if len(weights) and not -(2**31) <= weights.min() <= weights.max() < 2**31:
                raise ValueError("The C kernel needs weights that fit into 32 bits.")
        self.model = model
        by_source, xs_ptr = _grouped(model.gx_source, n)
        by_value, ys_ptr = _grouped(model.gy_value, n)
        # The order of sigma in C: by key neuron, then by value neuron.
        self.sigma_order = np.lexsort((model.gs_value, model.gs_key))
        _, sk_ptr = _grouped(model.gs_key, n)
        position = np.empty(len(self.sigma_order), dtype=np.int64)
        position[self.sigma_order] = np.arange(len(self.sigma_order))
        of_value, sv_ptr = _grouped(model.gs_value, n)
        arrays = {
            "xs_ptr": xs_ptr,
            "xs_target": model.gx_target[by_source],
            "xs_weight": model.gx_weight[by_source],
            "ys_ptr": ys_ptr,
            "ys_target": model.gy_target[by_value],
            "ys_weight": model.gy_weight[by_value],
            "sk_ptr": sk_ptr,
            "sk_value": model.gs_value[self.sigma_order],
            "sv_ptr": sv_ptr,
            "sv_key": model.gs_key[of_value],
            "sv_pos": position[of_value],
        }
        # The structure has pointers into these arrays. Thus the object keeps the arrays.
        self._arrays = {
            name: np.ascontiguousarray(array, dtype=np.int32) for name, array in arrays.items()
        }
        pointer = ctypes.POINTER(ctypes.c_int32)
        self._graph = _Graph(
            n,
            int(np.flatnonzero(model.drive)[0]),
            *(self._arrays[name].ctypes.data_as(pointer) for name in _POINTERS),
        )

    def _neurons(self, numbers):
        """Return the numbers of some neurons in the form of C. An unknown number is an error."""
        numbers = np.asarray(numbers, dtype=np.int64).ravel()
        if len(numbers) and not 0 <= numbers.min() <= numbers.max() < self.model.count:
            raise ValueError("A neuron number is not in the model.")
        return np.ascontiguousarray(numbers, dtype=np.int32)

    def _first(self, first, ndim):
        """Return the first y of some runs after a check of its shape."""
        first = np.asarray(first)
        if first.ndim != ndim or first.shape[-1] != self.model.count:
            raise ValueError("A first y must have one number for each neuron of the model.")
        return first

    def run(self, first, max_rounds=None, watch=(), read=(), threads=None, batch=64, wipe=None):
        """Run each first state until a round changes nothing.

        `first` (runs, n) has the first y: each number that is not 0 becomes 1. `max_rounds` is
        a limit of rounds for each run. With None, there is no limit. `wipe` is a neuron for a
        test of the memory. Each time it starts to have an output, the run sets each y to 0, but
        not two times in a row.
        """
        first = self._first(first, 2)
        if max_rounds is not None and max_rounds < 1:
            raise ValueError("The limit of rounds must be 1 or more.")
        watch, read = self._neurons(watch), self._neurons(read)
        wipe = -1 if wipe is None else int(self._neurons(wipe)[0])
        library = _library()

        def work(start):
            part = first[start : start + batch]
            lines, neurons = np.nonzero(part)
            starts = np.zeros(len(part) + 1, dtype=np.int64)
            np.cumsum(np.bincount(lines, minlength=len(part)), out=starts[1:])
            rounds = np.empty(len(part), dtype=np.int64)
            watched = np.empty((len(part), len(watch)), dtype=np.int64)
            active = np.empty((len(part), len(read)), dtype=np.uint8)
            totals = np.empty((len(part), 6), dtype=np.int64)
            neurons = neurons.astype(np.int32)
            inputs = (len(part), starts, neurons, max_rounds or 0)
            sizes = (len(watch), watch, len(read), read, wipe)
            outputs = (rounds, watched, active, totals)
            _check(library.bdh_run(ctypes.byref(self._graph), *inputs, *sizes, *outputs))
            return rounds, watched, active.astype(bool), totals

        # ctypes lets the other threads work during the C function.
        with ThreadPoolExecutor(threads or os.cpu_count()) as pool:
            parts = list(pool.map(work, range(0, len(first), batch)))
        if not parts:
            empty = np.zeros(0, dtype=np.int64)
            watched = np.zeros((0, len(watch)), dtype=np.int64)
            return Runs(empty, watched, np.zeros((0, len(read)), dtype=bool), *(empty,) * 6)
        joined = (np.concatenate(part) for part in zip(*parts, strict=True))
        rounds, watched, active, totals = joined
        return Runs(rounds, watched, active, *totals.T)

    def checksums(self, first, rounds):
        """Return the checksums of x, y and sigma after each round (rounds, 3) for one first y."""
        neurons = np.flatnonzero(self._first(first, 1)).astype(np.int32)
        sums = np.empty((rounds, 3), dtype=np.uint64)
        graph = ctypes.byref(self._graph)
        _check(_library().bdh_trace(graph, neurons, len(neurons), rounds, sums))
        return sums

    def record(self, first, rounds, neurons=(), sets=()):
        """Return what some neurons do after each round, for one first y.

        The result is the y of each neuron of `neurons` (rounds, neurons) and, for each group of
        neurons of `sets`, the number of its neurons with y > 0 (rounds, sets).
        """
        active = np.flatnonzero(self._first(first, 1)).astype(np.int32)
        neurons = self._neurons(neurons)
        sets = [self._neurons(members) for members in sets]
        starts = np.zeros(len(sets) + 1, dtype=np.int64)
        np.cumsum([len(members) for members in sets], out=starts[1:])
        members = np.concatenate([*sets, np.zeros(0, dtype=np.int32)])
        y = np.empty((rounds, len(neurons)), dtype=np.int64)
        counts = np.empty((rounds, len(sets)), dtype=np.int64)
        inputs = (active, len(active), rounds, len(neurons), neurons, len(sets), starts, members)
        _check(_library().bdh_record(ctypes.byref(self._graph), *inputs, y, counts))
        return y, counts


def reference_checksums(fast, first, rounds):
    """Return the same checksums as `FastKernel.checksums`, from the reference kernel."""
    model = fast.model
    neuron_mix, synapse_mix = _mix(model.count), _mix(len(model.gs_value))
    # As in C, each first y that is not 0 counts as 1.
    first = (np.asarray(first) != 0).astype(np.float64)
    state = kernel.SparseState(first, np.zeros(len(model.gs_value)))
    sums = np.empty((rounds, 3), dtype=np.uint64)
    for number in range(rounds):
        state = kernel.sparse_step(model, state)
        sigma = state.sigma[fast.sigma_order]
        for column, (values, mix) in enumerate(
            ((state.x, neuron_mix), (state.y, neuron_mix), (sigma, synapse_mix))
        ):
            sums[number, column] = (values.astype(np.uint64) * mix).sum(dtype=np.uint64)
    return sums


@dataclasses.dataclass(frozen=True)
class Solutions:
    """The result of the model for some puzzles. The arrays have one line for each puzzle."""

    digits: np.ndarray  # The answer (n, cells), uint8. The digit 0 is a cell with no answer.
    rounds: np.ndarray  # The round in which the model stopped changing, or -1 for none.
    done: np.ndarray  # True if the neuron `done` is active at the end.
    failed: np.ndarray  # True if the neuron `failed` is active at the end.
    pushes: np.ndarray  # The number of guesses.
    pops: np.ndarray  # The number of guesses that the model took back.
    x_active: np.ndarray  # The mean part of the neurons with x > 0 in a round.
    y_active: np.ndarray  # The same for y.
    max_sigma: np.ndarray  # The largest synapse.
    x_peak: np.ndarray  # The largest part of the neurons with x > 0 in one round.
    y_peak: np.ndarray  # The same for y.
    wipes: np.ndarray  # The number of times that the run set each y to 0 (see `solve`).


def first_states(model, clues):
    """Return the first y of each puzzle (puzzles, n), uint8."""
    clues = kernel.checked_clues(model, clues)
    first = np.zeros((len(clues), model.count), dtype=np.uint8)
    first[:, model.groups["start"]] = 1
    lines, cells = np.nonzero(clues)
    first[lines, model.groups["clue"][cells, clues[lines, cells] - 1]] = 1
    return first


def solve(fast, clues, max_rounds=None, threads=None, wipe=False):
    """Run the model on each puzzle (puzzles, cells) and return its `Solutions`.

    `max_rounds` is a limit of rounds for each puzzle. With None, there is no limit: each run
    goes on until a round changes nothing. With `wipe`, the run sets the y of all neurons to 0
    at each rest of the search. The model must then go on from the synapses alone.
    """
    model = fast.model
    groups = model.groups
    clues = kernel.checked_clues(model, clues)
    watch = [groups["push"][0], groups["pop"][0]]
    read = np.concatenate([groups["answer"].ravel(), [groups["done"], groups["failed"]]])
    wipe = groups["quiet"] if wipe else None
    # A part with no puzzle gives the shapes of the result if there is no puzzle at all.
    parts = [fast.run(np.zeros((0, model.count), dtype=np.uint8), max_rounds, watch, read)]
    # The first states of many puzzles are large. Thus the puzzles go in parts.
    for start in range(0, len(clues), 16384):
        first = first_states(model, clues[start : start + 16384])
        parts.append(fast.run(first, max_rounds, watch, read, threads, wipe=wipe))
    fields = zip(*map(dataclasses.astuple, parts), strict=True)
    runs = Runs(*(np.concatenate(part) for part in fields))
    answer = runs.active[:, :-2].reshape(len(clues), model.cells, model.side)
    digits = np.where(answer.sum(axis=2) == 1, answer.argmax(axis=2) + 1, 0).astype(np.uint8)
    # A run that the limit ended has no round without a change. It did `max_rounds` rounds.
    rounds = np.where(runs.rounds < 0, max_rounds or 0, runs.rounds)
    return Solutions(
        digits,
        runs.rounds,
        runs.active[:, -2],
        runs.active[:, -1],
        runs.watched[:, 0],
        runs.watched[:, 1],
        runs.x_active / rounds / model.count,
        runs.y_active / rounds / model.count,
        runs.max_sigma,
        runs.x_peak / model.count,
        runs.y_peak / model.count,
        runs.wipes,
    )
