"""The fast kernel in C and the function that solves puzzles with it.

The C code is in `kernel.c`. The module compiles it with `gcc` when a process first needs it. The
C code does the same round as `kernel.py` and gives the same numbers. `FastKernel.checksums` and
`reference_checksums` let a test compare the two, round by round.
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
    library.bdh_run.argtypes = [graph, count, int64, int32, count, size, int32, size, int32]
    library.bdh_run.argtypes += [int64, table, array(np.uint8, 2), table]
    library.bdh_run.restype = None
    library.bdh_trace.argtypes = [graph, int32, count, count, array(np.uint64, 2)]
    library.bdh_trace.restype = None
    library.bdh_record.argtypes = [graph, int32, count, count, size, int32, table]
    library.bdh_record.restype = None
    return library


def _grouped(keys, count):
    """Return the stable order that groups the entries by key, and the start of each group."""
    order = np.argsort(keys, kind="stable")
    starts = np.zeros(count + 1, dtype=np.int32)
    np.cumsum(np.bincount(keys, minlength=count), out=starts[1:])
    return order, starts


def _mix(count):
    """Return the multiplier of each position in a checksum. `kernel.c` has the same function."""
    return np.arange(1, count + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)


@dataclasses.dataclass(frozen=True)
class Runs:
    """The result of the runs of some first states. The arrays have one line for each run."""

    rounds: np.ndarray  # The first round that did not change the state, or -1 for none.
    watched: np.ndarray  # For each watched neuron, the number of rounds with an output.
    active: np.ndarray  # For each read neuron, True if it has an output at the end.
    x_active: np.ndarray  # The sum, on the rounds, of the number of neurons with x > 0.
    y_active: np.ndarray  # The same for y.
    max_sigma: np.ndarray  # The largest synapse.


class FastKernel:
    """The graphs of a model in the form that `kernel.c` reads."""

    def __init__(self, model):
        if sorted(model.drive.tolist())[-2:] != [0, 1]:
            raise ValueError("The C kernel needs exactly one neuron with the constant input 1.")
        self.model = model
        n = model.count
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

    def run(self, first, max_rounds, watch=(), read=(), threads=None, batch=64):
        """Run each first state to its fixed point. `first` (runs, n) has the first y, 0 or 1."""
        first = np.asarray(first)
        watch = np.ascontiguousarray(watch, dtype=np.int32)
        read = np.ascontiguousarray(read, dtype=np.int32)
        library = _library()

        def work(start):
            part = first[start : start + batch]
            lines, neurons = np.nonzero(part)
            starts = np.zeros(len(part) + 1, dtype=np.int64)
            np.cumsum(np.bincount(lines, minlength=len(part)), out=starts[1:])
            rounds = np.empty(len(part), dtype=np.int64)
            watched = np.empty((len(part), len(watch)), dtype=np.int64)
            active = np.empty((len(part), len(read)), dtype=np.uint8)
            totals = np.empty((len(part), 3), dtype=np.int64)
            neurons = neurons.astype(np.int32)
            outputs = (rounds, watched, active, totals)
            sizes = (len(watch), watch, len(read), read)
            graph = ctypes.byref(self._graph)
            library.bdh_run(graph, len(part), starts, neurons, max_rounds, *sizes, *outputs)
            return rounds, watched, active.astype(bool), totals

        # ctypes lets the other threads work during the C function.
        with ThreadPoolExecutor(threads or os.cpu_count()) as pool:
            parts = list(pool.map(work, range(0, len(first), batch)))
        joined = (np.concatenate(part) for part in zip(*parts, strict=True))
        rounds, watched, active, totals = joined
        return Runs(rounds, watched, active, totals[:, 0], totals[:, 1], totals[:, 2])

    def checksums(self, first, rounds):
        """Return the checksums of x, y and sigma after each round (rounds, 3) for one first y."""
        neurons = np.flatnonzero(first).astype(np.int32)
        sums = np.empty((rounds, 3), dtype=np.uint64)
        _library().bdh_trace(ctypes.byref(self._graph), neurons, len(neurons), rounds, sums)
        return sums

    def record(self, first, rounds, neurons):
        """Return the y of the neurons after each round (rounds, neurons) for one first y."""
        active = np.flatnonzero(first).astype(np.int32)
        neurons = np.ascontiguousarray(np.ravel(neurons), dtype=np.int32)
        y = np.empty((rounds, len(neurons)), dtype=np.int64)
        _library().bdh_record(
            ctypes.byref(self._graph), active, len(active), rounds, len(neurons), neurons, y
        )
        return y


def reference_checksums(fast, first, rounds):
    """Return the same checksums as `FastKernel.checksums`, from the reference kernel."""
    model = fast.model
    neuron_mix, synapse_mix = _mix(model.count), _mix(len(model.gs_value))
    state = kernel.SparseState(np.asarray(first, dtype=np.float64), np.zeros(len(model.gs_value)))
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


def first_states(model, clues):
    """Return the first y of each puzzle (puzzles, n), uint8."""
    clues = np.asarray(clues).reshape(-1, model.cells)
    first = np.zeros((len(clues), model.count), dtype=np.uint8)
    first[:, model.groups["start"]] = 1
    lines, cells = np.nonzero(clues)
    first[lines, model.groups["clue"][cells, clues[lines, cells] - 1]] = 1
    return first


def solve(fast, clues, max_rounds, threads=None):
    """Run the model on each puzzle (puzzles, cells) and return its `Solutions`."""
    model = fast.model
    groups = model.groups
    clues = np.asarray(clues).reshape(-1, model.cells)
    watch = [groups["push"][0], groups["pop"][0]]
    read = np.concatenate([groups["answer"].ravel(), [groups["done"], groups["failed"]]])
    parts = []
    # The first states of many puzzles are large. Thus the puzzles go in parts.
    for start in range(0, len(clues), 16384):
        first = first_states(model, clues[start : start + 16384])
        parts.append(fast.run(first, max_rounds, watch, read, threads))
    fields = zip(*map(dataclasses.astuple, parts), strict=True)
    runs = Runs(*(np.concatenate(part) for part in fields))
    answer = runs.active[:, :-2].reshape(len(clues), model.cells, model.side)
    digits = np.where(answer.sum(axis=2) == 1, answer.argmax(axis=2) + 1, 0).astype(np.uint8)
    rounds = np.where(runs.rounds < 0, max_rounds, runs.rounds)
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
    )
