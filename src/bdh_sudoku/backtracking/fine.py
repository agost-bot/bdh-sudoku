"""A learned output as a pair of neurons: an exact 0 or 1 from a sum that is a little wrong.

A learned neuron of `trained.py` has whole-number weights. Its input is then exact, and the
hand-written search reads it as it is. This module is for learned weights in a finer unit, for
example steps of 1/65,536. The sum of such weights can be 1.02 where the rule says 1. The search
cannot read that: a rest of 0.02 is an output where the rule says none.

`paired` changes a model so that a neuron T becomes a pair of neurons, T and a new neuron
`over`. With the unit D and the threshold c = D / 2, and Z the sum of the inputs of T in the
unit 1 / D:

    x of T      = relu(Z - c + 1)
    x of `over` = relu(Z - c)

Both read the same inputs in the same round, and each reader of T reads `over` with the
opposite weight. The reader gets the difference. All numbers are whole numbers, so the
difference is exactly 1 if Z is c or more, and exactly 0 if not. A sum that is wrong by less
than half a unit of the rule gives the output of the rule. The pair adds no round: T fires in
the round in which it fired before.

What a pair copies, for each neuron T:

- each edge of gx to T, with its weight times D, to `over`,
- each edge of gx from T, with the opposite weight, from `over`,
- each edge of gy to T (the gate of T) to `over`, so that the two have the same gate,
- each synapse with T as its value neuron, and each edge of gy that reads the attention value
  of T, with the opposite weight.

A neuron that is the key of a synapse cannot be a pair: the Hebbian rule multiplies the x of
the key into the synapse when it writes and again when it reads, and the difference of two
products is not the product of the difference. `paired` refuses such a neuron.

The output of a pair is 0 or 1. A neuron whose readers need a larger number (a count) cannot
be a pair with one threshold. `experiments/fine_unit/README.md` has the list of the learned
outputs of the three tasks and what the readers of each need.

`hand_model` and `texts` give the models and the made-up problems of the experiment.
`bias_errors` and `weight_errors` make sums that are wrong by a known amount, for a test with
no training. `outputs` reads the outputs of a run with the pairs taken together. `trace` keeps
the runs of a model in a short form, and `compare` runs a model with pairs on the same texts and
counts the runs that are the same.
"""

import dataclasses
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from bdh_sudoku.backtracking import graph, inner, maze, shared, trained

# The sizes of the two models of the experiment, and the places of the pool of the Sudoku of
# each. The small one is the model of the small trainings. The full one has a Sudoku of 81
# cells: the search of the small Sudoku takes no guess back.
SIZES = {
    "small": (inner.SMALL_SIZES, 8),
    "full": (shared.Sizes(3, 16, 16, 50, 240), 0),
}
# The limit of rounds of a run of each model. The longest run of the hand-written models is
# much shorter.
ROUNDS = {"small": 200_000, "full": 4_000_000}
# The group that says the answer of each task.
READ = {"sudoku": "sudoku.answer", "maze": "maze.path", "sat": "sat.answer"}
# The seed of the made-up problems of the experiment.
SEED = 7_000
# The learned groups whose readers need a number larger than 1 (the list of
# `experiments/fine_unit/outputs.py`): they cannot be pairs. Each is a neuron of an inner block
# of a chain of `inner.SHARED_CHAINS`: only learned neurons read it.
AMOUNTS = {"sudoku": ("two_up", "three_up"), "maze": (), "sat": ()}


@dataclasses.dataclass(frozen=True)
class Paired(graph.Model):
    """A model with pairs. `low[k]` and `over[k]` are the two neurons of the pair k: `low` is a
    neuron of the model before the change, and `over` is new. The model carries its sizes, as
    `inner.Sized` does: the weights of its maze do not show the grid."""

    sizes: shared.Sizes
    low: np.ndarray
    over: np.ndarray


def cut_of(unit):
    """Return the threshold of a pair for the unit 1 / `unit`: the smallest sum that gives 1.
    It is half of the unit of the rule, and 1 for the unit 1."""
    return (int(unit) + 1) // 2


def _both(first, second, weight, place, over):
    """Return the edges of a graph with the edges of the new neurons. An edge goes from the
    neuron `second` to the reader `first`. Each edge from a neuron of a pair gets a copy from
    its neuron `over` with the opposite weight. Then each edge to a neuron of a pair gets a
    copy to its neuron `over`: the copies of the first step too."""
    read = place[second] >= 0
    first = np.concatenate([first, first[read]])
    second = np.concatenate([second, over[place[second[read]]]])
    weight = np.concatenate([weight, -weight[read]])
    into = place[first] >= 0
    return (
        np.concatenate([first, over[place[first[into]]]]),
        np.concatenate([second, second[into]]),
        np.concatenate([weight, weight[into]]),
    )


def paired(model, neurons, on, unit=1, extra=None):
    """Return the model in which each neuron of `neurons` is a pair (see the text of the
    module), as a `Paired`.

    `on` is a neuron with the output 1 in each round of the search, for the thresholds: one
    neuron for each neuron of `neurons`, or one for all. `unit` is the number D: each weight
    of gx to a neuron of `neurons` is multiplied by it. `extra` has more edges of gx to these
    neurons, in the unit 1 / D: three arrays, the targets, the sources and the weights. A
    test gives the errors of the weights in this way.

    A `ValueError`: a neuron that is there twice, that is the key of a synapse, that has a
    constant input or an input from the text, or a neuron of `on` that is a pair itself.
    """
    neurons = np.asarray(neurons, dtype=np.int64).ravel()
    count, pairs = model.count, len(neurons)
    if unit < 1:
        raise ValueError("The unit must be 1 or more.")
    if pairs and not 0 <= neurons.min() <= neurons.max() < count:
        raise ValueError("A neuron of a pair is not in the model.")
    if len(np.unique(neurons)) != pairs:
        raise ValueError("A neuron can be one pair only.")
    on = np.broadcast_to(np.asarray(on, dtype=np.int64).ravel(), neurons.shape)
    place = np.full(count + pairs, -1, dtype=np.int64)
    place[neurons] = np.arange(pairs)
    over = count + np.arange(pairs)
    if (place[model.gs_key] >= 0).any():
        raise ValueError("A neuron that is the key of a synapse cannot be a pair.")
    if model.drive[neurons].any() or np.asarray(model.encoder)[:, neurons].any():
        raise ValueError("A neuron with a constant input or an input from the text is no pair.")
    if (place[on] >= 0).any():
        raise ValueError("The neuron of a threshold cannot be a pair.")
    sizes = shared.sizes(model)
    cut = cut_of(unit)

    target, source = model.gx_target, model.gx_source
    weight = np.where(place[target] >= 0, model.gx_weight * int(unit), model.gx_weight)
    if extra is not None:
        more = [np.asarray(part, dtype=np.int64).ravel() for part in extra]
        if len(more[0]) and (place[more[0]] < 0).any():
            raise ValueError("An extra edge must go to a neuron of a pair.")
        target, source, weight = (
            np.concatenate(both) for both in zip((target, source, weight), more, strict=True)
        )
    target, source, weight = _both(target, source, weight, place, over)
    target = np.concatenate([target, neurons, over])
    source = np.concatenate([source, on, on])
    weight = np.concatenate([weight, np.full(pairs, 1 - cut), np.full(pairs, -cut)])
    size = count + pairs
    error = "An edge names a neuron that the model has not."
    gx = graph._coalesce([target], [source], [weight], size, size, error)
    gates = _both(model.gy_target, model.gy_value, model.gy_weight, place, over)
    gy = graph._coalesce(*([part] for part in gates), size, size, error)
    stored = place[model.gs_value] >= 0
    values = [model.gs_value, over[place[model.gs_value[stored]]]]
    keys = [model.gs_key, model.gs_key[stored]]
    ones = [np.ones(len(part), dtype=np.int64) for part in values]
    gs_value, gs_key, _ = graph._coalesce(values, keys, ones, size, size, error)

    fields = {field.name: getattr(model, field.name) for field in dataclasses.fields(model)}
    fields.pop("low", None), fields.pop("over", None)
    encoder = np.asarray(model.encoder)
    fields |= {
        "count": size,
        "drive": np.concatenate([model.drive, np.zeros(pairs, dtype=np.int64)]),
        "encoder": np.concatenate(
            [encoder, np.zeros((encoder.shape[0], pairs), dtype=encoder.dtype)], axis=1
        ),
        "sizes": sizes,
        "low": np.concatenate([getattr(model, "low", neurons[:0]), neurons]),
        "over": np.concatenate([getattr(model, "over", neurons[:0]), over]),
    }
    names = ("gx_target", "gx_source", "gx_weight", "gy_target", "gy_value", "gy_weight")
    fields |= dict(zip(names, (*gx, *gy), strict=True)) | {"gs_value": gs_value, "gs_key": gs_key}
    return Paired(**fields)


def hand_model(name):
    """Return the hand-written model of a size of `SIZES`."""
    size, pool = SIZES[name]
    sizes = (size.rows, size.columns, size.variables, size.clauses, size.order)
    return shared.build(*sizes, pool=pool)


def texts(task, size, count, seed):
    """Return the texts of `count` made-up problems of a task for a model with the sizes
    `size`. The Sudoku puzzles are those of `trained.problems`, in four parts: as they are,
    with half of their clues, with one more clue with a random digit in an empty cell, and
    with both changes. The mazes and the formulas are those of `trained.problems`: some
    mazes have no way out and some formulas have no answer."""
    drawn = trained.problems(task, size, count, seed)
    if task == "maze":
        tokens = maze.checked_mazes(np.array(drawn), size.rows, size.columns)
        return [shared.maze_text(line) for line in tokens]
    if task == "sat":
        return [shared.formula_text(formula) for formula in drawn]
    rng = np.random.default_rng(seed + 1)
    side = size.order**2
    result = []
    for number, clues in enumerate(drawn):
        clues = np.array(clues)
        given = np.flatnonzero(clues)
        if number % 4 in (1, 3):
            clues[rng.choice(given, size=len(given) // 2, replace=False)] = 0
        if number % 4 in (2, 3):
            clues[rng.choice(np.flatnonzero(clues == 0))] = rng.integers(1, side + 1)
        result.append(shared.sudoku_text(clues))
    return result


def summary(texts, runs):
    """Return the runs of `shared.run` on some problems as a text: the number of the
    problems and of the different ones, of the runs that stop, of the runs with an answer
    and with none, of the guesses, and of the steps back."""
    ends = runs.active[:, -2:].sum(axis=0)
    return (
        f"{len(texts)} problems ({len(set(texts))} different),"
        f" {int((runs.rounds > 0).sum())} runs stopped,"
        f" {int(ends[0])} with an answer and {int(ends[1])} with none,"
        f" {int(runs.watched[:, 0].sum())} guesses, {int(runs.watched[:, 1].sum())} steps back"
    )


def learned_groups(task, inner_too=True):
    """Return the names of the learned groups of a task that can be pairs: each group of
    `trained.BLOCKS` that is not in `AMOUNTS`. With `inner_too` False, the groups of the
    inner blocks of the chains of `inner.SHARED_CHAINS` are left out: the result has the
    groups that a hand-written neuron reads."""
    inside = {name for chain in inner.SHARED_CHAINS[task] for name in chain.inner}
    return tuple(
        group
        for block in trained.BLOCKS[task]
        if inner_too or block.name not in inside
        for group in block.targets
        if group not in AMOUNTS[task]
    )


def group_neurons(model, task, names):
    """Return the numbers of the neurons of some groups of a task, in one array."""
    return np.concatenate([model.groups[f"{task}.{name}"].ravel() for name in names])


def bias_errors(neurons, on, size, signs):
    """Return extra edges for `paired` that make the sum of each neuron wrong by `size`, in
    the unit of the pair, in each round: an edge from the neuron `on`. `signs` is 1, -1 or an
    array with one of the two for each neuron."""
    neurons = np.asarray(neurons, dtype=np.int64).ravel()
    signs = np.broadcast_to(np.asarray(signs, dtype=np.int64), neurons.shape)
    on = np.broadcast_to(np.asarray(on, dtype=np.int64).ravel(), neurons.shape)
    return neurons, on, signs * int(size)


def weight_errors(model, task, block, size, rng, largest=1):
    """Return extra edges for `paired` that make each weight of a block wrong by a random
    amount: an edge from each source of the block to each of its neurons, also where the
    hand-written weight is 0. An error is a whole number of the unit of the pair. The sizes
    of the errors of one neuron, each times the largest output of its source, add up to
    `size` or less, and to more than `size` less the largest output of a source: thus the
    sum of a neuron is wrong by `size` at most, in each state. `largest` is the largest
    output of a source of the block, one number or one for each source. If `size` is small
    for the number of the sources, most of the errors are 0 and the others are 1 or -1."""
    targets, sources = trained.neurons(model, task, block)
    draws = rng.uniform(-1.0, 1.0, size=(len(targets), len(sources)))
    largest = np.broadcast_to(np.asarray(largest, dtype=np.int64), draws.shape)
    amount = np.abs(draws) / (np.abs(draws) * largest).sum(axis=1, keepdims=True) * int(size)
    whole = np.floor(amount).astype(np.int64)
    # The parts that the rounding loses: one more for the sources with the largest lost
    # parts, while the sum of the sizes stays at `size` or below.
    left = int(size) - (whole * largest).sum(axis=1, keepdims=True)
    order = np.argsort(whole - amount, axis=1)
    cost = np.cumsum(np.take_along_axis(largest, order, axis=1), axis=1)
    np.put_along_axis(whole, order, np.take_along_axis(whole, order, axis=1) + (cost <= left), 1)
    errors = np.where(draws < 0, -whole, whole)
    rows, columns = np.nonzero(errors)
    return targets[rows], sources[columns], errors[rows, columns]


def outputs(fast, tokens, rounds, wipe=False):
    """Return the outputs that are not 0 in a run of one text, with each pair as one neuron.

    The result is two arrays in the order of the rounds: a key, which is the round times the
    number of neurons of the model before the pairs plus the number of the neuron, and the
    output. The output of a pair is the difference of its two neurons. `wipe` is the test of
    the memory of `shared.run`.
    """
    model = fast.model
    none = np.zeros(0, dtype=np.int64)
    low, over = (np.asarray(getattr(model, name, none)) for name in ("low", "over"))
    count = model.count - len(over)
    watched = model.groups["quiet"] if wipe else None
    lines = fast.firings(tokens, int(rounds), np.arange(model.count), wipe=watched)
    neuron, value = lines[:, 1].copy(), lines[:, 2].copy()
    second = neuron >= count
    value[second] = -value[second]
    neuron[second] = low[neuron[second] - count]
    keys, inverse = np.unique(lines[:, 0] * count + neuron, return_inverse=True)
    total = np.zeros(len(keys), dtype=np.int64)
    np.add.at(total, inverse.ravel(), value)
    return keys[total != 0], total[total != 0]


@dataclasses.dataclass(frozen=True)
class Trace:
    """The runs of a model on some texts, in a short form, for a comparison.

    `runs` is the result of `shared.run`. `marks` has two numbers for each text: a hash of
    the neurons with an output in each round of its run, and a hash of these outputs. A run
    that did not stop has None. `largest` is the largest output of each neuron in the runs
    that stopped (neurons,).
    """

    runs: object
    marks: tuple
    largest: np.ndarray


def _marks(fast, tokens, rounds, wipe):
    """Return the two hashes of `Trace.marks` for one run, and the largest output of each
    neuron of the model before the pairs."""
    keys, total = outputs(fast, tokens, rounds, wipe)
    count = fast.model.count - len(getattr(fast.model, "over", ()))
    largest = np.zeros(count, dtype=np.int64)
    np.maximum.at(largest, keys % count, total)
    hashes = (hashlib.sha256(part.tobytes()).digest() for part in (keys, total))
    return *hashes, largest


def _threads(threads):
    """Return the number of threads of a comparison: the processors of this process."""
    return threads or len(os.sched_getaffinity(0))


def trace(fast, texts, read, max_rounds, wipe=False, threads=None):
    """Run a model on each text and return the `Trace` of the runs. `read` has the neurons
    that `shared.run` reads at the end, and `max_rounds` is the limit of rounds of a run."""
    runs = shared.run(fast, texts, read, max_rounds, threads, wipe)
    lines = [shared.tokens_of(text) for text in texts]
    count = fast.model.count - len(getattr(fast.model, "over", ()))
    largest = np.zeros(count, dtype=np.int64)

    def work(number):
        if runs.rounds[number] <= 0:
            return None
        return _marks(fast, lines[number], int(runs.rounds[number]), wipe)

    with ThreadPoolExecutor(_threads(threads)) as pool:
        found = list(pool.map(work, range(len(texts))))
    for one in found:
        if one is not None:
            np.maximum(largest, one[2], out=largest)
    marks = tuple(None if one is None else one[:2] for one in found)
    return Trace(runs, marks, largest)


def compare(first, second, texts, read, max_rounds, wipe=False, threads=None):
    """Run a model with pairs on each text and compare the runs with those of the model
    before the pairs. `first` is the `Trace` of that model for the same texts and the same
    arguments, and `second` is the `FastKernel` of the model with the pairs. Return a
    dictionary:

    - `runs`: the number of texts, and `stopped`: the runs of the first model that stopped by
      themselves before `max_rounds`.
    - `same_end`: the runs where both models stop in the same round, with the same outputs of
      the neurons `read`, of `done` and of `failed` at the end, and with the same numbers of
      guesses and of steps back.
    - `same_neurons`: of these, the runs in which the same neurons have an output in each
      round, among the neurons of the first model. A pair counts as its one neuron.
    - `same_outputs`: of these, the runs in which each such output is the same number too.
    - `guesses`, `backs`: the sums of the guesses and of the steps back of the first model.
    - `overflow`: True if a number of a run of the second model does not fit into 64 bits. The
      C kernel then ends the runs with an error, and no run counts as the same.
    """
    one = first.runs
    stopped = one.rounds > 0
    try:
        two = shared.run(second, texts, read, max_rounds, threads, wipe)
    except OverflowError:
        overflow = True
        same = np.zeros(len(texts), dtype=bool)
    else:
        overflow = False
        same = stopped & (one.rounds == two.rounds)
        same &= (one.watched == two.watched).all(axis=1) & (one.active == two.active).all(axis=1)
    lines = [shared.tokens_of(text) for text in texts]

    def work(number):
        return _marks(second, lines[number], int(one.rounds[number]), wipe)[:2]

    with ThreadPoolExecutor(_threads(threads)) as pool:
        found = list(pool.map(work, np.flatnonzero(same).tolist()))
    neurons = values = 0
    for number, (keys, total) in zip(np.flatnonzero(same).tolist(), found, strict=True):
        if keys == first.marks[number][0]:
            neurons += 1
            values += total == first.marks[number][1]
    return {
        "runs": len(texts),
        "stopped": int(stopped.sum()),
        "same_end": int(same.sum()),
        "same_neurons": int(neurons),
        "same_outputs": int(values),
        "guesses": int(one.watched[:, 0].sum()) if len(texts) else 0,
        "backs": int(one.watched[:, 1].sum()) if len(texts) else 0,
        "overflow": overflow,
    }
