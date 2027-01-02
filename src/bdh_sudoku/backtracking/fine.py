"""A learned output as a pair of neurons: an exact step from a sum that is a little wrong.

A learned neuron of `trained.py` has whole-number weights. Its input is then exact, and the
hand-written search reads it as it is. This module is for learned weights in finer steps, for
example steps of 1/65,536. The sum of such weights can be 1.02 where the rule says 1. The search
cannot read that: a rest of 0.02 is an output where the rule says none.

The **unit** D is the whole number that stands for the weight 1 of the rule, for example
65,536. A **step** is 1 of these whole numbers: 1 / D of the weight 1. A share "of the unit"
is a share of the weight 1: one half of the unit 65,536 is 32,768 steps.

`paired` changes a model so that a neuron T becomes a pair of neurons, T and a new neuron
`over`. With the unit D and the threshold c = D / 2, with Z the sum of the inputs of T in
steps of 1 / D, and with h the output of the neuron `on` of the thresholds:

    x of T      = relu(Z + (1 - c) * h)
    x of `over` = relu(Z - c * h)

Both read the same inputs in the same round and have the same gate g, and each reader of T
reads `over` with the opposite weight. The reader gets the difference of the two outputs. All
numbers are whole numbers. So, while h is 1, the difference is exactly g if Z is c or more, and
exactly 0 if not: a step at the threshold, times the gate that T had before. A sum that is
wrong by less than half a unit of the rule gives the step of the rule. While h is 0, the two
have the same x, and the difference is 0. The pair adds no round: T fires in the round in which
it fired before.

The gate is not changed. For most learned neurons it is 0 or 1, and the difference is then 0
or 1. The gate of `force` of the formulas is a count, and so is the difference.

What a pair copies, for each neuron T:

- each edge of gx to T, with its weight times D, to `over`,
- each edge of gx from T, with the opposite weight, from `over`,
- each edge of gy to T (the gate of T) to `over`, so that the two have the same gate,
- each synapse with T as its value neuron, and each edge of gy that reads the attention value
  of T, with the opposite weight.

A neuron that is the key of a synapse cannot be a pair: the Hebbian rule multiplies the x of
the key into the synapse when it writes and again when it reads, and the difference of two
products is not the product of the difference. `paired` refuses such a neuron.

A program that reads the outputs of a run must take the difference too. `Kernel` is the C
kernel for a model with pairs: its `firings` gives each pair as its one neuron. The functions
of `shared.py` that read the guesses of a run (`shared.maze_events` reads `maze.step`) need it.

`experiments/fine_unit/README.md` has the list of the learned outputs of the three tasks and
what the readers of each need.

`stepped`, `placed` and `wire` put the weights of a training into a model: the weights of
some blocks in steps of 1/unit, with a pair for each neuron of these blocks. They are the
blocks of the last stage of the whole numbers of a training: the blocks with a target, or an
inner block. `example_errors` says how wrong the sums of such weights are in the examples of
a lesson, and `closest` how near the sums of the pairs come to their thresholds in runs.

`hand_model` and `texts` give the models and the made-up problems of the experiment.
`bias_errors` and `weight_errors` make sums that are wrong by a known amount, for a test with
no training. `outputs` reads the outputs of a run with the pairs taken together. `trace` keeps
the runs of a model in a short form, and `compare` runs a model with pairs on the same texts and
counts the runs that are the same.
"""

import dataclasses
import hashlib
import operator
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from bdh_sudoku.backtracking import fast, graph, inner, maze, shared, trained

# The sizes of the two models of the experiment, and the places of the pool of the Sudoku of
# each. The small one is the model of the small trainings. The full one has a Sudoku of 81
# cells: the search of the small Sudoku takes almost no guess back.
SIZES = {
    "small": (inner.SMALL_SIZES, 8),
    "full": (shared.Sizes(3, 16, 16, 50, 240), 0),
}
# The limit of rounds of a run of the hand-written model of each size. Its longest run is
# much shorter.
ROUNDS = {"small": 200_000, "full": 4_000_000}
# The group that says the answer of each task.
READ = {"sudoku": "sudoku.answer", "maze": "maze.path", "sat": "sat.answer"}
# The seed of the made-up problems of the experiment.
SEED = 7_000
# The two counts of the guess of the Sudoku. With the hand-written weights of their readers
# they cannot be pairs: `open` reads the difference of the two numbers. They can be pairs in
# the model of `open_from_one_count`. Only learned neurons read them.
AMOUNTS = {"sudoku": ("two_up", "three_up"), "maze": (), "sat": ()}
# The learned groups that a program outside the model reads, with the function that reads
# each. Such a program needs the `Kernel` of this module for a model with pairs.
READ_OUTSIDE = {"maze.step": "shared.maze_events"}
# A puzzle of 81 cells with no solution: the plain search `search.search` finds none. The
# search of the hand-written model takes back 58 guesses before it says so. It is no puzzle of
# the dataset: each puzzle of the dataset has a solution.
NO_ANSWER = (
    "100007090030020008009600500005300900010080002600004000300000010040000007007000309"
)


# The two fields of a `Paired` with the neurons of its pairs.
PAIR = ("low", "over")


@dataclasses.dataclass(frozen=True)
class Paired(graph.Model):
    """A model with pairs. `low[k]` and `over[k]` are the two neurons of the pair k: `low` is a
    neuron of the model before the change, and `over` is new. The model carries its sizes, as
    `inner.Sized` does: the weights of its maze do not show the grid."""

    sizes: shared.Sizes
    low: np.ndarray
    over: np.ndarray


def cut_of(unit):
    """Return the threshold of a pair for weights in steps of 1 / `unit`: the smallest sum,
    as a number of steps, that gives the step of the pair. It is half of the unit, which is
    one half of the weight 1 of the rule, and 1 for the unit 1."""
    return (int(unit) + 1) // 2


def _whole(values, what):
    """Return some numbers as a flat array of 64-bit whole numbers. Numbers of another kind
    are a `ValueError`: a fraction is not cut, and a number that does not fit is not changed
    to another number."""
    values = np.asarray(values)
    if values.size and not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{what} must be whole numbers.")
    if values.size and int(values.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{what} must fit into 64 bits.")
    return values.astype(np.int64).ravel()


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
    neurons, in steps of 1 / D: three arrays, the targets, the sources and the weights. A
    test gives the errors of the weights in this way. Each neuron of the arguments is a
    neuron of `model`.

    A `ValueError`: a model that has pairs already, a unit below 1 or of 2**31 or more, a
    number that is not a whole number or does not fit into 64 bits, a weight of the model
    that does not fit into 32 bits, a neuron that is not in the model, a neuron that is there
    twice, that is the key of a synapse, that has a constant input or an input from the text,
    a neuron of `on` that is a pair itself, `extra` with another number of arrays than three,
    or an extra edge that does not go to a pair.

    The weights of the result are not checked here: a weight times the unit, or with an
    extra edge, can be too large for 32 bits. The kernel refuses such a model
    (`fast.FastKernel`).
    """
    if isinstance(model, Paired):
        raise ValueError("The model has pairs already: one call makes all pairs of a model.")
    try:
        unit = operator.index(unit)
    except TypeError:
        raise ValueError("The unit must be a whole number.") from None
    if not 1 <= unit < 2**31:
        raise ValueError("The unit must be 1 or more and below 2**31.")
    neurons = _whole(neurons, "The neurons of the pairs")
    count, pairs = model.count, len(neurons)
    if pairs and not 0 <= neurons.min() <= neurons.max() < count:
        raise ValueError("A neuron of a pair is not in the model.")
    if len(np.unique(neurons)) != pairs:
        raise ValueError("A neuron can be one pair only.")
    on = _whole(on, "The neurons of the thresholds")
    if len(on) and not 0 <= on.min() <= on.max() < count:
        raise ValueError("A neuron of a threshold is not in the model.")
    on = np.broadcast_to(on, neurons.shape)
    place = np.full(count, -1, dtype=np.int64)
    place[neurons] = np.arange(pairs)
    over = count + np.arange(pairs)
    if (place[model.gs_key] >= 0).any():
        raise ValueError("A neuron that is the key of a synapse cannot be a pair.")
    if np.asarray(model.drive)[neurons].any() or np.asarray(model.encoder)[:, neurons].any():
        raise ValueError("A neuron with a constant input or an input from the text is no pair.")
    if (place[on] >= 0).any():
        raise ValueError("The neuron of a threshold cannot be a pair.")
    sizes = shared.sizes(model)
    cut = cut_of(unit)

    # The weights as 64-bit numbers before the product with the unit: an array of the model
    # can have a smaller kind of number.
    target, source, weight = (
        _whole(part, "The numbers of the edges of the model")
        for part in (model.gx_target, model.gx_source, model.gx_weight)
    )
    gates = [
        _whole(part, "The numbers of the gates of the model")
        for part in (model.gy_target, model.gy_value, model.gy_weight)
    ]
    # With weights of 32 bits, the product with the unit fits into 64 bits, and so does the
    # opposite of a weight. The smallest number of 64 bits has no opposite.
    for part in (weight, gates[2]):
        if len(part) and not -(2**31) <= part.min() <= part.max() < 2**31:
            raise ValueError("A weight of the model does not fit into 32 bits.")
    weight = np.where(place[target] >= 0, weight * unit, weight)
    if extra is not None:
        extra = tuple(extra)
        if len(extra) != 3:
            raise ValueError("The extra edges are three arrays of one length.")
        names = ("The targets", "The sources", "The weights")
        more = [
            _whole(part, f"{name} of the extra edges")
            for part, name in zip(extra, names, strict=True)
        ]
        if len({len(part) for part in more}) != 1:
            raise ValueError("The extra edges are three arrays of one length.")
        ends = np.concatenate(more[:2])
        if len(ends) and not 0 <= ends.min() <= ends.max() < count:
            raise ValueError("A neuron of an extra edge is not in the model.")
        if (place[more[0]] < 0).any():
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
    gy = graph._coalesce(*([part] for part in _both(*gates, place, over)), size, size, error)
    gs_value, gs_key = (
        _whole(part, "The numbers of the synapses of the model")
        for part in (model.gs_value, model.gs_key)
    )
    stored = place[gs_value] >= 0
    values = [gs_value, over[place[gs_value[stored]]]]
    keys = [gs_key, gs_key[stored]]
    ones = [np.ones(len(part), dtype=np.int64) for part in values]
    gs_value, gs_key, _ = graph._coalesce(values, keys, ones, size, size, error)

    fields = {field.name: getattr(model, field.name) for field in dataclasses.fields(model)}
    encoder = np.asarray(model.encoder)
    fields |= {
        "count": size,
        "drive": np.concatenate([model.drive, np.zeros(pairs, dtype=np.int64)]),
        "encoder": np.concatenate(
            [encoder, np.zeros((encoder.shape[0], pairs), dtype=encoder.dtype)], axis=1
        ),
        "sizes": sizes,
        "low": neurons,
        "over": over,
    }
    names = ("gx_target", "gx_source", "gx_weight", "gy_target", "gy_value", "gy_weight")
    fields |= dict(zip(names, (*gx, *gy), strict=True)) | {"gs_value": gs_value, "gs_key": gs_key}
    return Paired(**fields)


class Kernel(fast.FastKernel):
    """The C kernel of a model with pairs. `firings` gives each pair as its one neuron: the
    output of the first neuron less the output of the second. So a program that reads the
    outputs of a run, such as `shared.maze_events`, reads the model with the pairs as it
    reads the model before. A model with no pair runs as with `fast.FastKernel`."""

    def firings(self, tokens, rounds, neurons, wipe=None):
        """Return the outputs of some neurons that are not 0, as `FastKernel.firings` does,
        in the order of the rounds and then of the places in `neurons`. `neurons` are
        neurons of the model before the pairs, each one time."""
        model = self.model
        low, over = (np.asarray(getattr(model, name, ()), dtype=np.int64) for name in PAIR)
        neurons = np.asarray(neurons, dtype=np.int64).ravel()
        count = model.count - len(over)
        if len(neurons) and not 0 <= neurons.min() <= neurons.max() < count:
            raise ValueError("A neuron number is not in the model before the pairs.")
        if len(np.unique(neurons)) != len(neurons):
            raise ValueError("A neuron is there twice.")
        place = np.full(count, -1, dtype=np.int64)
        place[low] = np.arange(len(low))
        mine = np.flatnonzero(place[neurons] >= 0)
        asked = np.concatenate([neurons, over[place[neurons[mine]]]])
        lines = super().firings(tokens, rounds, asked, wipe=wipe)
        if not len(lines):
            return lines
        position, value = lines[:, 1].copy(), lines[:, 2].copy()
        second = position >= len(neurons)
        value[second] = -value[second]
        position[second] = mine[position[second] - len(neurons)]
        keys, inverse = np.unique(lines[:, 0] * len(neurons) + position, return_inverse=True)
        total = np.zeros(len(keys), dtype=np.int64)
        np.add.at(total, inverse.ravel(), value)
        keys, total = keys[total != 0], total[total != 0]
        return np.stack([keys // len(neurons), keys % len(neurons), total], axis=1)


def open_from_one_count(model):
    """Return the hand-written model in which `open` of the Sudoku reads `two_up` only: the
    edges from `three_up` to `open` are not there.

    `two_up` is the number of the candidates of a cell less 1, and `three_up` is this number
    less 2. `open` is their difference: 1 for a cell with 2 or more candidates. If `two_up`
    is a pair, it is 1 for such a cell by itself, and `open` needs no second number. `pair`
    reads `two_up` less `three_up` times the side: with both as pairs it is 1 for a cell with
    exactly 2 candidates, as before. The model of this function is right if `two_up` is a
    pair, or if `open` is a pair: a pair of `open` is 1 where `two_up` is 1 or more.

    The pairs come after this function: a model with pairs is a `ValueError`, because the
    function does not take away the copies of the edges that `paired` makes.
    """
    if isinstance(model, Paired):
        raise ValueError("The model has pairs already: change `open` before the pairs.")
    inside = np.zeros((2, model.count), dtype=bool)
    inside[0, model.groups["sudoku.open"]] = True
    inside[1, model.groups["sudoku.three_up"]] = True
    keep = ~(inside[0][model.gx_target] & inside[1][model.gx_source])
    if keep.all():
        raise ValueError("The model has no edge from `three_up` to `open`.")
    edges = {name: getattr(model, name)[keep] for name in ("gx_target", "gx_source", "gx_weight")}
    return dataclasses.replace(model, **edges)


def hand_model(name):
    """Return the hand-written model of a size of `SIZES`."""
    size, pool = SIZES[name]
    sizes = (size.rows, size.columns, size.variables, size.clauses, size.order)
    return shared.build(*sizes, pool=pool)


def _shuffled(clues, order, rng):
    """Return a puzzle with the rows, the columns and the digits of another one in a random
    order that keeps the rules of the Sudoku, and with rows and columns changed over or
    not. The new puzzle has a solution if and only if the first one has."""
    side = order * order
    lines = [
        np.concatenate([band * order + rng.permutation(order) for band in rng.permutation(order)])
        for _ in range(2)
    ]
    grid = np.asarray(clues).reshape(side, side)[lines[0]][:, lines[1]]
    if rng.integers(2):
        grid = grid.T
    return np.concatenate([[0], rng.permutation(side) + 1])[grid].ravel().astype(np.uint8)


def texts(task, size, count, seed):
    """Return the texts of `count` made-up problems of a task for a model with the sizes
    `size`.

    The mazes and the formulas are those of `trained.problems`: some mazes have no way out
    and some formulas have no answer. The Sudoku puzzles are those of `trained.problems`, in
    four kinds in turn: as they are, with a quarter of their clues, with one more clue with a
    random digit in an empty cell, and with both changes. A puzzle with a clue in each cell
    gets no digit. For 81 cells there is a fifth
    kind: the puzzle `NO_ANSWER` with its rows, columns and digits in a random order. The
    search takes back many guesses on it before it finds that there is no solution.
    """
    drawn = trained.problems(task, size, count, seed)
    if task == "maze":
        tokens = maze.checked_mazes(np.array(drawn), size.rows, size.columns)
        return [shared.maze_text(line) for line in tokens]
    if task == "sat":
        return [shared.formula_text(formula) for formula in drawn]
    rng = np.random.default_rng(seed + 1)
    side = size.order**2
    hard = np.array([int(digit) for digit in NO_ANSWER], dtype=np.uint8)
    kinds = 5 if size.order == 3 else 4
    result = []
    for number, clues in enumerate(drawn):
        clues = np.array(clues)
        kind = number % kinds
        if kind == 4:
            clues = _shuffled(hard, size.order, rng)
        given = np.flatnonzero(clues)
        if kind in (1, 3):
            clues[rng.choice(given, size=len(given) - len(given) // 4, replace=False)] = 0
        empty = np.flatnonzero(clues == 0)
        # A puzzle with a clue in each cell has no cell for one more digit: it stays as it is.
        if kind in (2, 3) and len(empty):
            clues[rng.choice(empty)] = rng.integers(1, side + 1)
        result.append(shared.sudoku_text(clues))
    return result


def summary(texts, runs):
    """Return the runs of `shared.run` on some problems as a text: the number of the
    problems and of the different ones, of the runs that stop, of the runs with an answer
    and with none, of the guesses and of the steps back, of the runs with a step back, and
    of the runs with a step back and no answer."""
    answer, none = runs.active[:, -2], runs.active[:, -1]
    back = runs.watched[:, 1] > 0
    return (
        f"{len(texts)} problems ({len(set(texts))} different),"
        f" {int((runs.rounds > 0).sum())} runs stopped,"
        f" {int(answer.sum())} with an answer and {int(none.sum())} with none,"
        f" {int(runs.watched[:, 0].sum())} guesses, {int(runs.watched[:, 1].sum())} steps back"
        f" in {int(back.sum())} runs ({int((back & none).sum())} of them with no answer)"
    )


def learned_groups(task, inner_too=True, counts=False):
    """Return the names of the learned groups of a task: each group of `trained.BLOCKS`.
    With `counts` False, the groups of `AMOUNTS` are left out: the others can be pairs in the
    hand-written model. With `inner_too` False, the groups of the inner blocks of the chains
    of `inner.SHARED_CHAINS` are left out: the result has the groups that a hand-written
    neuron reads."""
    inside = {name for chain in inner.SHARED_CHAINS[task] for name in chain.inner}
    return tuple(
        group
        for block in trained.BLOCKS[task]
        if inner_too or block.name not in inside
        for group in block.targets
        if counts or group not in AMOUNTS[task]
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


def _spread(weights, largest, size):
    """Return whole numbers in the proportions of `weights` (rows, sources), which are 0 or
    more. In each row with a weight above 0, the numbers times `largest` add up to `size` or
    less, and to more than `size` less the largest number of `largest`. A weight of 0 gives
    0, so a row with no weight above 0 gives no number."""
    cost = (weights * largest).sum(axis=1, keepdims=True)
    amount = np.divide(weights * int(size), cost, out=np.zeros_like(weights), where=cost > 0)
    whole = np.floor(amount).astype(np.int64)
    # The parts that the rounding loses: one more for the sources with the largest lost
    # parts, while the sum stays at `size` or below.
    left = np.where(cost > 0, int(size), 0) - (whole * largest).sum(axis=1, keepdims=True)
    order = np.argsort(np.where(weights > 0, whole - amount, 1.0), axis=1)
    step = np.cumsum(np.take_along_axis(largest, order, axis=1), axis=1)
    more = (step <= left) & np.take_along_axis(weights > 0, order, axis=1)
    np.put_along_axis(whole, order, np.take_along_axis(whole, order, axis=1) + more, axis=1)
    return whole


def weight_errors(model, task, block, size, rng, largest=1):
    """Return random errors of the weights of a block: the neurons of the block, the neurons
    that the block can read (its sources, `trained.neurons`), and an array with the error of
    the weight from each source to each neuron (neurons, sources), also where the
    hand-written weight is 0. `extra_edges` makes edges for `paired` of them.

    An error is a whole number of the unit of the pair. A random half of the sources of a
    neuron have an error above 0 or of 0, and the others have an error below 0 or of 0.
    `largest` is a number for each source, or one for all, and 1 at least. The errors above
    0 of one neuron, each times the number of its source, add up to `size`, or to less than
    one such number below it. The errors below 0 add up to the same, if the neuron has two
    sources or more.

    So if `largest` has the largest output of each source in some runs, the sum of a neuron
    is wrong by `size` at most in these runs. This is a limit and not the error of a run:
    the outputs of a state of a search are mostly smaller, and `reached` measures the error.
    In a run in which a source gives more than its number, the error can be larger. If
    `size` is small for the number of the sources, most of the errors are 0 and the others
    are 1 or -1.
    """
    targets, sources = trained.neurons(model, task, block)
    shape = (len(targets), len(sources))
    # A random half of the sources of each neuron, with one more for an odd number.
    order = rng.permuted(np.broadcast_to(np.arange(shape[1]), shape), axis=1)
    above = order < (shape[1] + 1) // 2
    draws = 1.0 - rng.uniform(0.0, 1.0, size=shape)
    largest = np.broadcast_to(np.maximum(np.asarray(largest, dtype=np.int64), 1), shape)
    errors = _spread(np.where(above, draws, 0.0), largest, size)
    errors -= _spread(np.where(above, 0.0, draws), largest, size)
    return targets, sources, errors


def extra_edges(parts):
    """Return the extra edges of `paired` for some blocks: `parts` has the result of
    `weight_errors` for each block."""
    edges = [[], [], []]
    for targets, sources, errors in parts:
        rows, columns = np.nonzero(errors)
        for column, part in zip(edges, (targets[rows], sources[columns], errors[rows, columns])):
            column.append(part)
    return tuple(np.concatenate(column) for column in edges)


# The number of rounds that `reached` takes at one time.
_ROUNDS_AT_ONCE = 512


def _unread(lines, place):
    """Return the rounds of a run with the test of the memory whose outputs no round reads:
    the test sets them to 0. `lines` are the lines of `FastKernel.firings`, and `place` is
    the place of the neuron `quiet` in them. The rule is that of the C kernel: each time the
    neuron starts to have an output, the outputs are set to 0 after the round, but not two
    times in a row."""
    rounds = lines[lines[:, 1] == place, 0]
    unread, last, starts = [], -2, 0
    for number in rounds.tolist():
        if number != last + 1:
            starts += 1
            if starts & 1:
                # The outputs are 0 after this round: the next round is a new start.
                unread.append(number)
                continue
        last = number
    return np.array(unread, dtype=np.int64)


def reached(fast, texts, rounds, parts, wipe=False, threads=None):
    """Return what the neurons of some blocks read in the runs of a model on some texts, and
    how wrong their sums are.

    `rounds` has the number of rounds of each run: a run with 0 or less is left out. For a
    run that stops, this is the number of `shared.run`: the round with this number reads the
    outputs of the last round of the count. A smaller number counts the outputs of its last
    round too, as if a next round read them. `parts` has three things for each block, as
    `weight_errors` gives them: the neurons of the block, its sources, and the errors of the
    weights (neurons, sources) or None. A source is a neuron of the model before the pairs,
    and a pair is one neuron: a model with pairs needs a `Kernel`. No source has an input
    from the text.

    The result has three whole numbers for each block (blocks, 3), each the largest of all
    rounds of all runs:

    - the sum of the outputs of the sources of the block;
    - the error of the sum of a neuron of the block above 0: the errors of its weights times
      the outputs of the sources;
    - the same below 0, as a number above 0.

    The rounds are those whose outputs the next round reads. With `wipe`, the test of the
    memory of `shared.run` sets the outputs of some rounds to 0 before a round reads them.

    The sums are calculated with 64-bit fractions, which are exact for whole numbers below
    2**53. An `OverflowError`: the errors of a neuron, each times the largest output of a
    run, can add up to 2**52 or more.
    """
    model = fast.model
    count = _before(model)
    if count != model.count and not isinstance(fast, Kernel):
        raise TypeError("A model with pairs needs the `Kernel` of this module.")
    watched = np.unique(np.concatenate([part[1] for part in parts]))
    if np.asarray(model.encoder)[:, watched].any():
        raise ValueError("A source has an input from the text.")
    quiet = int(np.ravel(model.groups["quiet"])[0]) if wipe else None
    asked = watched
    if wipe and quiet not in watched:
        asked = np.concatenate([watched, [quiet]])
    columns = [np.searchsorted(watched, part[1]) for part in parts]
    tables = [None if part[2] is None else part[2].T.astype(np.float64) for part in parts]
    # The largest sum of the sizes of the errors of a neuron. As a fraction it is right to
    # some parts in 2**53: the check below leaves room for this.
    most = max(
        (float(np.abs(table).sum(axis=0).max()) for table in tables if table is not None),
        default=0.0,
    )
    lines = [shared.tokens_of(text) for text in texts]

    def work(number):
        found = np.zeros((len(parts), 3), dtype=np.int64)
        limit = int(rounds[number])
        if limit <= 0:
            return found
        fired = fast.firings(lines[number], limit, asked, wipe=quiet)
        if wipe:
            place = int(np.flatnonzero(asked == quiet)[0])
            fired = fired[~np.isin(fired[:, 0], _unread(fired, place))]
            fired = fired[fired[:, 1] < len(watched)]
        if len(fired) and most * float(fired[:, 2].max()) >= 2.0**52:
            raise OverflowError("A sum of the errors can be too large for an exact number.")
        dense = np.zeros((_ROUNDS_AT_ONCE, len(watched)))
        for start in range(0, limit, _ROUNDS_AT_ONCE):
            part = fired[np.searchsorted(fired[:, 0], start) :]
            part = part[: np.searchsorted(part[:, 0], start + _ROUNDS_AT_ONCE)]
            if not len(part):
                continue
            dense[part[:, 0] - start, part[:, 1]] = part[:, 2]
            for block, (column, table) in enumerate(zip(columns, tables, strict=True)):
                seen = dense[:, column]
                found[block, 0] = max(found[block, 0], int(seen.sum(axis=1).max()))
                if table is not None:
                    sums = seen @ table
                    found[block, 1] = max(found[block, 1], int(sums.max()))
                    found[block, 2] = max(found[block, 2], int(-sums.min()))
            dense[part[:, 0] - start, part[:, 1]] = 0.0
        return found

    result = np.zeros((len(parts), 3), dtype=np.int64)
    with ThreadPoolExecutor(_threads(threads)) as pool:
        for found in pool.map(work, range(len(texts))):
            np.maximum(result, found, out=result)
    return result


def _before(model):
    """Return the number of the neurons of a model before its pairs."""
    return model.count - len(getattr(model, "over", ()))


def outputs(fast, tokens, rounds, wipe=False):
    """Return the outputs that are not 0 in a run of one text, with each pair as one neuron.

    The result is two arrays in the order of the rounds: a key, which is the round times the
    number of neurons of the model before the pairs plus the number of the neuron, and the
    output. The output of a pair is the difference of its two neurons. `wipe` is the test of
    the memory of `shared.run`. A model with pairs needs a `Kernel`.
    """
    model = fast.model
    count = _before(model)
    if count != model.count and not isinstance(fast, Kernel):
        raise TypeError("A model with pairs needs the `Kernel` of this module.")
    watched = model.groups["quiet"] if wipe else None
    lines = fast.firings(tokens, int(rounds), np.arange(count), wipe=watched)
    keys = lines[:, 0] * count + lines[:, 1]
    order = np.argsort(keys, kind="stable")
    return keys[order], lines[order, 2]


def labels(model):
    """Return the names of the groups of a model in the order of the alphabet, with "no
    group" at the end, and the place of the name of each neuron of the model before the
    pairs. A neuron of two groups has the name of the later one."""
    names = sorted(model.groups)
    label = np.full(_before(model), len(names), dtype=np.int64)
    for place, name in enumerate(names):
        label[np.ravel(model.groups[name])] = place
    return (*names, "no group"), label


@dataclasses.dataclass(frozen=True)
class Marks:
    """One run in a short form. `neurons` is a hash of the neurons with an output in each
    round. `numbers` has a hash of these outputs for each group of `labels` (groups,).
    `negative` is True if an output is below 0: a pair whose second neuron gives more than
    its first. `largest` is the largest output of each neuron (neurons,)."""

    neurons: bytes
    numbers: np.ndarray
    negative: bool
    largest: np.ndarray


def _marks(fast, tokens, rounds, wipe, label, groups):
    """Return the `Marks` of one run. `label` and `groups` are the places of the names of
    `labels` and their number."""
    keys, total = outputs(fast, tokens, rounds, wipe)
    count = _before(fast.model)
    largest = np.zeros(count, dtype=np.int64)
    np.maximum.at(largest, keys % count, total)
    mine = label[keys % count]
    order = np.argsort(mine, kind="stable")
    ends = np.searchsorted(mine[order], np.arange(groups + 1))
    numbers = total[order]
    hashes = [
        hashlib.blake2b(numbers[start:stop].tobytes(), digest_size=8).digest()
        for start, stop in zip(ends[:-1], ends[1:], strict=True)
    ]
    return Marks(
        hashlib.sha256(keys.tobytes()).digest(),
        np.frombuffer(b"".join(hashes), dtype=np.uint64),
        bool((total < 0).any()),
        largest,
    )


@dataclasses.dataclass(frozen=True)
class Trace:
    """The runs of a model on some texts, in a short form, for a comparison.

    `runs` is the result of `shared.run`. `marks` has the `Marks` of the run of each text,
    or None for a run that did not stop. `largest` is the largest output of each neuron in
    the runs that stopped (neurons,).
    """

    runs: object
    marks: tuple
    largest: np.ndarray


def _threads(threads):
    """Return the number of threads of a comparison: the processors of this process."""
    return threads or len(os.sched_getaffinity(0))


def trace(fast, texts, read, max_rounds, wipe=False, threads=None):
    """Run a model on each text and return the `Trace` of the runs. `read` has the neurons
    that `shared.run` reads at the end, and `max_rounds` is the limit of rounds of a run."""
    runs = shared.run(fast, texts, read, max_rounds, threads, wipe)
    lines = [shared.tokens_of(text) for text in texts]
    names, label = labels(fast.model)

    def work(number):
        if runs.rounds[number] <= 0:
            return None
        return _marks(fast, lines[number], int(runs.rounds[number]), wipe, label, len(names))

    with ThreadPoolExecutor(_threads(threads)) as pool:
        marks = tuple(pool.map(work, range(len(texts))))
    largest = np.zeros(_before(fast.model), dtype=np.int64)
    for one in marks:
        if one is not None:
            np.maximum(largest, one.largest, out=largest)
    return Trace(runs, marks, largest)


# What a run of the second model of `compare` can be, in the order of the checks.
KINDS = ("first", "overflow", "negative", "neurons", "late", "end", "same")


def compare(first, second, texts, read, wipe=False, threads=None):
    """Run a model with pairs on each text and compare each run with the run of the model
    before the pairs. `first` is the `Trace` of that model for the same texts and the same
    `wipe`, and `second` is the `Kernel` of the model with the pairs.

    The run of the second model on a text has a limit of rounds: the number of rounds of the
    run of the first model. A run that needs more rounds is not the same. Each run is
    exactly one of the kinds of `KINDS`, the first that is true:

    - `first`: the run of the first model did not stop.
    - `overflow`: a number of the run of the second model does not fit into 64 bits.
    - `negative`: a pair has an output below 0 in a round up to the limit.
    - `neurons`: another set of neurons has an output above 0 in a round up to the limit,
      among the neurons of the first model. A pair counts as its one neuron.
    - `late`: the same neurons have an output in each round, and the run does not stop by
      the limit.
    - `end`: it stops in another round, or with other outputs of the neurons `read`, of
      `done` or of `failed` at the end, or with another number of guesses or of steps back.
    - `same`: none of these. The runs are the same.

    Return a dictionary with the number of the runs of each kind, and:

    - `runs`: the number of texts.
    - `same_outputs`: the same runs in which each output is the same number too.
    - `changed`: the names of the groups (`labels`) with another number in a same run.
    - `largest`: the largest output of each neuron in the same runs (neurons,).
    - `guesses`, `backs`: the sums of the guesses and of the steps back of the first model.
    """
    one = first.runs
    lines = [shared.tokens_of(text) for text in texts]
    names, label = labels(second.model)

    def work(number):
        limit = int(one.rounds[number])
        if limit <= 0:
            return "first", None
        try:
            two = shared.run(second, [texts[number]], read, limit, 1, wipe)
            marks = _marks(second, lines[number], limit, wipe, label, len(names))
        except OverflowError:
            return "overflow", None
        if marks.negative:
            return "negative", None
        if marks.neurons != first.marks[number].neurons:
            return "neurons", None
        if two.rounds[0] <= 0:
            return "late", None
        if not (
            two.rounds[0] == limit
            and (two.watched[0] == one.watched[number]).all()
            and (two.active[0] == one.active[number]).all()
        ):
            return "end", None
        return "same", marks

    with ThreadPoolExecutor(_threads(threads)) as pool:
        found = list(pool.map(work, range(len(texts))))
    result = {kind: 0 for kind in KINDS} | {"runs": len(texts), "same_outputs": 0}
    changed = np.zeros(len(names), dtype=bool)
    largest = np.zeros(_before(second.model), dtype=np.int64)
    for number, (kind, marks) in enumerate(found):
        result[kind] += 1
        if kind == "same":
            other = marks.numbers != first.marks[number].numbers
            changed |= other
            result["same_outputs"] += not other.any()
            np.maximum(largest, marks.largest, out=largest)
    return result | {
        "changed": tuple(name for name, other in zip(names, changed, strict=True) if other),
        "largest": largest,
        "guesses": int(one.watched[:, 0].sum()) if len(texts) else 0,
        "backs": int(one.watched[:, 1].sum()) if len(texts) else 0,
    }


# The words of `verdict` for the kinds of `KINDS` of a run that is not the same.
WORDS = {
    "first": "where the first model does not stop",
    "overflow": "with a number that does not fit into 64 bits",
    "negative": "with an output of a pair below 0",
    "neurons": "with other neurons",
    "late": "with the same neurons that do not stop in time",
    "end": "with the same neurons and another end",
}


def verdict(result):
    """Return the result of `compare` as a text: the number of the same runs, and the
    number of the runs of each other kind."""
    text = f"{result['same']} of {result['runs']} runs the same"
    other = [f"{result[kind]} {words}" for kind, words in WORDS.items() if result[kind]]
    return f"{text} ({', '.join(other)})" if other else text


# ---- The weights of a training in fine steps ---------------------------------------------------


def _join_same(layout, tables):
    """Make one neuron of the inner neurons of a pool with the same input weights, in the
    tables of whole numbers of a layout: the output weights of the first of them become the
    sum of the output weights of all of them, and the others get output weights of 0. The
    blocks go in the order of the rounds: the input weights of a later block are output
    weights of an earlier one. Return the number of the neurons that left."""
    gone = 0
    for block in layout.blocks:
        if block.name not in layout.inner:
            continue
        same = {}
        for pool, lines, reader, columns in inner._readers(layout, block):
            if pool not in same:
                keys = tables[block.name][lines]
                group = np.unique(keys, axis=0, return_inverse=True)[1].ravel()
                first = np.full(int(group.max()) + 1 if len(group) else 0, len(lines))
                np.minimum.at(first, group, np.arange(len(lines)))
                same[pool] = (group, first)
                gone += len(lines) - len(first)
            group, first = same[pool]
            part = tables[reader.name][:, columns]
            total = np.zeros((len(part), len(first)), dtype=np.int64)
            np.add.at(total, (slice(None), group), part)
            part = np.zeros_like(part)
            part[:, first] = total
            tables[reader.name][:, columns] = part
    return gone


def _fine_of(layout, fine):
    """Return the names of the blocks of a chain with their weights in fine steps: those
    of `fine`, or each block with a target if `fine` is None."""
    names = [block.name for block in layout.blocks]
    if fine is None:
        return tuple(name for name in names if name not in layout.inner)
    fine = tuple(fine)
    if set(fine) - set(names):
        raise ValueError(f"The chain has no block {sorted(set(fine) - set(names))[0]}.")
    return fine


def stepped(layout, tables, unit, fine=None, join=True):
    """Return the tables of a training of a chain as whole numbers for neurons with pairs,
    in the layout of the training.

    `layout` is the layout of the training, and `tables` has its tables with fractions: the
    copy that `keep` of `inner.learn` gets in a stage of the whole numbers. `fine` has the
    names of the blocks of this stage: the weights of each other block are whole numbers in
    the copy, and the weights of these blocks are not yet. With None, they are the blocks
    with a target. The result has, for each block of the layout:

    - a block of `fine`: each weight times `unit`, as the nearest whole number. The
      neurons of such a block are for pairs of this unit (`wire`);
    - each other block: its whole numbers.

    Each weight is rounded first. Then the inner neurons of a pool with the same input
    weights become one neuron (`joined`). Without `join` they stay as they are: the tables
    then have one value for each class of the weights of a training with sites, and
    `inner.widen` can put them into the layout of another size.

    A `ValueError`: a block with no table, a weight that is no number, a weight of a block
    that is not of `fine` and that is no whole number, or a weight that does not fit into
    32 bits in its unit, before or after the neurons become one. A chain with blocks of
    `loose` is a `ValueError` too: its blocks read more groups in the training than in the
    model, and the function does not take these away (`inner._tighten`).
    """
    unit = operator.index(unit)
    if not 1 <= unit < 2**31:
        raise ValueError("The unit must be 1 or more and below 2**31.")
    if layout.chain.loose:
        raise ValueError(f"The chain {layout.chain.name} has blocks of `loose`.")
    fine = _fine_of(layout, fine)
    whole = {}
    for block in layout.blocks:
        if block.name not in tables:
            raise ValueError(f"The block {block.name} has no table.")
        table = np.asarray(tables[block.name], dtype=np.float64)
        if table.shape != layout.shape(block):
            raise ValueError(f"The table of the block {block.name} has a wrong form.")
        if not np.isfinite(table).all():
            raise ValueError(f"The block {block.name} has a weight that is no number.")
        if block.name in fine:
            table = table * unit
        elif not np.array_equal(table, np.rint(table)):
            text = f"The block {block.name} has a weight that is no whole number"
            raise ValueError(f"{text}: the tables are not those of the stage of {', '.join(fine)}.")
        table = np.rint(table)
        if table.size and not -(2**31) <= table.min() <= table.max() < 2**31:
            raise ValueError(f"A weight of the block {block.name} does not fit into 32 bits.")
        whole[block.name] = table.astype(np.int64)
    return joined(layout, whole) if join else whole


def joined(layout, tables):
    """Return tables of whole numbers of a layout with the inner neurons of a pool that
    have the same input weights as one neuron (`_join_same`). A sum of output weights that
    does not fit into 32 bits is a `ValueError`."""
    whole = {name: np.array(table, dtype=np.int64) for name, table in tables.items()}
    _join_same(layout, whole)
    for name, table in whole.items():
        # A sum of the output weights of neurons that became one can be too large.
        if table.size and not -(2**31) <= int(table.min()) <= int(table.max()) < 2**31:
            raise ValueError(f"A weight of the block {name} does not fit into 32 bits.")
    return whole


def fitted(layout, tables):
    """Return the tables of `stepped` or of `simpler` in the places of the model, and the
    number of the inner neurons in use of each pool: the neurons in use go to the places of
    `layout.narrow()` (`inner._narrow`). The tables are None if a pool has more neurons in
    use than places."""
    return inner._narrow(layout, tables)


def placed(layout, tables, unit, fine=None):
    """Return the tables of `stepped` in the places of the model, and the number of the
    inner neurons in use of each pool (`fitted`)."""
    return fitted(layout, stepped(layout, tables, unit, fine))


def _sums(layout, used, values, cut, fine):
    """Give each block of a chain with the sums of its neurons in some examples, in the
    order of the rounds. `used` has the tables and `values` the given groups of the
    examples, as 64-bit floats. `values` gets the outputs of the inner neurons: 1 or 0 for
    a pair of a block of `fine` (`cut` is the threshold of a pair), and the sum where it is
    above 0 for each other inner neuron."""
    import torch

    some = next(iter(values.values()))
    for block in layout.blocks:
        # A block of `late` reads the outputs of the second state, where there is one.
        late = block.name in layout.chain.late
        parts = [
            values.get(inner.later(name), values[name]) if late else values[name]
            for name in block.sources
        ]
        if block.bias:
            parts.append(some.new_ones((len(some), 1)))
        total = torch.cat(parts, dim=1) @ used[block.name].T
        if block.name in layout.inner:
            output = (total >= cut).double() if block.name in fine else torch.relu(total)
            for name, (begin, end) in layout.rows(block).items():
                values[name] = output[:, begin:end]
        yield block, total


# A column of outputs is a sum of other columns if what is left of it, after these are
# taken away, is below this share of its sum of squares.
LEFT = 1e-9


def _independent(gram):
    """Return the first columns of a table of outputs (examples, neurons) that are no sum
    of the chosen columns before them, each times a number: their places, in their order.
    `gram` has the sum of the products of each two columns (neurons, neurons). A column of
    0 is never chosen. The numbers are floats: `simpler` counts what its changes do to the
    outputs with exact numbers after them."""
    gram = np.asarray(gram, dtype=np.float64)
    chosen, lower = [], np.zeros((0, len(gram)))
    left = np.diag(gram).copy()
    for place in range(len(gram)):
        if left[place] > LEFT * gram[place, place]:
            line = (gram[place] - lower[:, place] @ lower) / np.sqrt(left[place])
            lower = np.vstack([lower, line])
            left = left - line**2
            chosen.append(place)
    return chosen


def _pool_state(layout, first, now, pieces, block, lines, used, keep, cut, fine):
    """Return what the search for the weak neurons of a pool keeps of the examples, as
    arrays of the processor.

    `lines` are the lines of the neurons of the pool in the inner block `block`, and
    `used` says which of them are in use: only such a neuron can leave. `keep` has, for
    each reader block of the pool whose neurons are pairs, the neurons of the block with
    a weight for a neuron in use of the pool: only their sums change when a neuron
    leaves. An array of the examples has a column for each such neuron only. With a
    column for each neuron of a block, one array of sums has 10.5 GiB for 344,000
    examples and a block of 4,096 neurons.

    For each block of `keep`:

    - `out`: what the block reads of the neurons in use of the pool (examples, neurons
      in use). These are their outputs, or the outputs of the second state for a block of
      `Chain.late`. A neuron that leaves changes no output of the pool.
    - `sums`: the sums of its neurons of `keep` (examples, such neurons) with the tables
      `now`.
    - `steps`: if such a sum is the threshold `cut` or more with the tables `first`.
    - `other`: for each neuron of the block, if its pair gives another output with `now`
      than with `first` in an example.
    - `near`: for each neuron of the block, the smallest distance of its sum from the
      threshold in the examples.
    - `where`: for each neuron of the block, its column in `sums` and `steps`, or -1.

    And `column`: for each neuron of the pool, its column in `out`, or -1.

    `pieces` gives the examples in pieces. `first` and `now` are tables as floats: those
    of the call of `simpler`, and those of the pool before its first weak neuron leaves.
    """
    import torch

    names = sorted(keep)
    used = np.asarray(used, dtype=bool)
    device = next(iter(now.values())).device
    index = torch.as_tensor(np.asarray(lines)[used], device=device)
    some = {name: torch.as_tensor(np.asarray(keep[name]), device=device) for name in names}
    width = {
        name: layout.shape(next(one for one in layout.blocks if one.name == name))[0]
        for name in names
    }
    sums, steps = {name: [] for name in names}, {name: [] for name in names}
    other = {name: np.zeros(width[name], dtype=bool) for name in names}
    near = dict.fromkeys(names)
    # A block of `late` reads the outputs of the second state, where there is one.
    kinds = {name in layout.chain.late for name in names}
    out = {kind: [] for kind in kinds}
    with torch.no_grad():
        for values in pieces():
            step = {}
            for tables, last in ((first, False), (now, True)):
                left, own = set(names), dict(values)
                for reader, total in _sums(layout, tables, own, cut, fine):
                    if reader.name == block.name and last:
                        for kind in kinds:
                            read = torch.zeros_like(total)
                            for name, (begin, end) in layout.rows(block).items():
                                later = own.get(inner.later(name)) if kind else None
                                read[:, begin:end] = own[name] if later is None else later
                            out[kind].append(read[:, index].cpu().numpy())
                    if reader.name not in names:
                        continue
                    name = reader.name
                    if not last:
                        step[name] = total >= cut
                        steps[name].append(step[name][:, some[name]].cpu().numpy())
                    else:
                        sums[name].append(total[:, some[name]].cpu().numpy())
                        # Each neuron of the block, from this piece of the examples.
                        if len(total):
                            differ = ((total >= cut) != step[name]).any(dim=0)
                            other[name] |= differ.cpu().numpy()
                            close = (total - cut).abs().amin(dim=0).cpu().numpy()
                            before = near[name]
                            near[name] = close if before is None else np.minimum(before, close)
                    left.discard(name)
                    # No later block of the chain is a reader.
                    if not left:
                        break

    def whole(parts, count, kind=np.float64):
        """One array of the pieces. The pieces are not kept after it."""
        result = np.concatenate(parts) if parts else np.zeros((0, count), dtype=kind)
        parts.clear()
        return result

    out = {kind: whole(parts, int(used.sum())) for kind, parts in out.items()}
    column = np.full(len(used), -1)
    column[used] = np.arange(int(used.sum()))
    state = {"out": {}, "sums": {}, "steps": {}, "other": other, "near": {}, "where": {}}
    state["column"] = column
    for name in names:
        count = len(keep[name])
        state["out"][name] = out[name in layout.chain.late]
        state["sums"][name] = whole(sums[name], count)
        state["steps"][name] = whole(steps[name], count, bool)
        close = near[name]
        state["near"][name] = np.full(width[name], float(cut)) if close is None else close
        where = np.full(width[name], -1)
        where[np.asarray(keep[name], dtype=np.int64)] = np.arange(count)
        state["where"][name] = where
    return state


def _without(state, tables, readers, place, cut):
    """Return what the pairs of the readers of a pool get without the neuron `place` of the
    pool: for each reader block the neurons with a weight for it, their new sums in each
    example, and the smallest distance of each neuron of the block from the threshold
    then. `state` is that of `_pool_state` for the tables `tables`. The sum of a pair
    changes by what its block reads of the neuron times the weight of the pair for it, and
    no other sum changes. None if a pair then gives another output in an example than with
    the tables of the call of `simpler`. The neuron and the pairs with a weight for it
    must be among those that `state` has columns for."""
    weights = {}
    for reader, columns in readers:
        line = tables[reader.name][:, columns[place]]
        weights[reader.name] = weights.get(reader.name, 0) + line
    column = state["column"][place]
    moved = {}
    for name, line in weights.items():
        some = np.flatnonzero(line)
        kept = state["where"][name][some]
        if column < 0 or (kept < 0).any():
            raise ValueError("The search for the weak neurons has no column for a neuron.")
        read = state["out"][name][:, column]
        sums = state["sums"][name][:, kept] - np.outer(read, line[some])
        if ((sums >= cut) != state["steps"][name][:, kept]).any():
            return None
        # A pair with no weight for the neuron keeps its outputs.
        other = state["other"][name].copy()
        other[some] = False
        if other.any():
            return None
        close = state["near"][name].copy()
        if len(sums):
            close[some] = np.abs(sums - cut).min(axis=0)
        moved[name] = (some, sums, close)
    return moved


def simpler(layout, tables, unit, given, fine=None, device=None, near=None):
    """Return the tables of `stepped` with fewer inner neurons in use, and what changed.

    `tables` are the tables of `stepped` with this unit and these blocks `fine`, in the
    layout of the training. `given` has the given groups of some examples of the chain
    (`inner.examples`): those of the lesson. The function reads no target. The outputs of
    the neurons are those of `example_errors`. There are two changes, and a third one
    with `near`:

    1. A **silent** inner neuron gives 0 in each example. Each input weight of it becomes
       0: the neuron then gives 0 for each input.
    2. A **spare** neuron of a pool has an output that is a sum of the outputs of other
       neurons of the pool, each times a number, in each example. With c = 2 a + b in each
       example, a reader with the weights 5, 0 and 3 for a, b and c has the same sums with
       the weights 11, 3 and 0. The function does this for a pool that only blocks of
       `fine` read: a weight of such a reader is a number of fine steps, and each new
       weight is the nearest step (one of the two nearest ones for a weight in the middle
       of two steps). It keeps the first neurons of the pool, in the order of
       their lines, whose outputs are no such sum of the kept neurons before them. Each
       other neuron is spare: its output weights become 0. A neuron that is silent, or
       that no reader has a weight for, is not kept and is not counted as spare. The
       function finds the sums with floats and a limit (`_independent`): an output that
       is such a sum but for a share below `LEFT` of its sum of squares counts as a sum
       too. A neuron that gives 0 in each example after a change to an earlier pool is
       spare: the sum of no neuron.
    3. Only with `near`, a share of the unit, and only for a pool that still has more
       neurons in use than places in the model, and that only inner blocks of `fine`
       read: each reader is a pair, which gives 1 or 0. The part of a neuron of the pool
       in a sum is its output weight times its largest output in the examples. The
       **weak** neuron is the neuron in use whose largest part is the smallest one. Its
       output weights become 0 if then, in each example, each pair of the readers gives
       the output of the tables of the call, and the sum of each such pair in use stays
       `near` of the unit or more from the threshold. This goes on, one neuron at a time,
       until the pool fits. If the weak neuron cannot leave, no more neuron leaves the
       pool.

    The count of the neurons in use (`inner._narrow`) reads the signs of the weights. So it
    counts a silent neuron that has a weight above 0, and each spare neuron. After the
    changes these neurons are not in use (`fitted`).

    The second part of the result says what changed:

    - `pools`: for each pool of inner neurons, `in_use` and `left`, the neurons in use by
      that count before and after; `silent`, the silent ones among those in use before;
      `spare`; and `weak`.
    - `outputs`: the number of the outputs in the examples that are not the same after the
      changes: those of the inner neurons, and the steps of the pairs with a target (the
      neurons with a target of a block of `fine`). With 0, each of these neurons gives the
      same output in each example. The change 1 alone changes no output.
    - `change`: the largest change of a sum of a neuron with a target in the examples, as
      a share of the unit. The change 2 rounds the new weights, and its sums have a
      limit, so a sum can change. The change 3 changes sums of pairs, which have no
      target.

    For an input that is not in the examples, the model can give another output after the
    changes: a neuron that is silent in the examples can fire there, and a sum of outputs
    that is right in each example can be wrong there.

    A `ValueError`: tables that are no whole numbers, examples with other numbers of
    examples, a new weight that does not fit into 32 bits, a share `near` that is not from
    0 to one half, or what `_fine_of` refuses.
    Sums of 2**52 or more are an `OverflowError`.
    """
    import torch

    device = trained._device(device)
    unit = operator.index(unit)
    fine = _fine_of(layout, fine)
    cut = cut_of(unit)
    old = {}
    for block in layout.blocks:
        table = np.asarray(tables[block.name])
        if not np.issubdtype(table.dtype, np.integer):
            raise ValueError(f"The table of the block {block.name} must have whole numbers.")
        old[block.name] = table.astype(np.int64)
    if near is not None and not 0 <= near <= 0.5:
        raise ValueError("The share `near` must be from 0 to one half.")
    given = {name: torch.as_tensor(value, device=device) for name, value in given.items()}
    count = len(next(iter(given.values())))
    if any(len(value) != count for value in given.values()):
        raise ValueError("The tables of the examples do not have the same number of examples.")

    def floats(some):
        return {
            name: torch.as_tensor(table, dtype=torch.float64, device=device)
            for name, table in some.items()
        }

    def copy_tables(some):
        return {name: table.copy() for name, table in some.items()}

    def exact(some):
        if not _most(layout, some, given, unit, fine) < 2**52:
            raise OverflowError("The sums are too large for exact numbers.")

    new = copy_tables(old)
    first = floats(old)
    exact(first)
    part = max(1, inner._part(first) // 2)

    def pieces():
        for begin in range(0, count, part):
            yield {name: value[begin : begin + part].double() for name, value in given.items()}

    def output_of(block, total):
        return (total >= cut).double() if block.name in fine else torch.relu(total)

    # 1. The neurons that give 0 in each example: `top` has the largest output of each.
    top = {
        block.name: torch.zeros(layout.shape(block)[0], dtype=torch.float64, device=device)
        for block in layout.blocks
        if block.name in layout.inner
    }
    with torch.no_grad():
        for values in pieces():
            for block, total in _sums(layout, first, values, cut, fine):
                if block.name in layout.inner and len(total):
                    high = output_of(block, total).amax(dim=0)
                    top[block.name] = torch.maximum(top[block.name], high)
    top = {name: high.cpu().numpy() for name, high in top.items()}
    fires = {name: high > 0 for name, high in top.items()}
    for name, mask in fires.items():
        new[name][~mask] = 0
    # 2. The neurons whose output is a sum of the outputs of other neurons of their pool.
    spare = {}
    for block in layout.blocks:
        if block.name not in layout.inner:
            continue
        for pool in layout.pools[block.name]:
            readers = [
                (reader, columns)
                for other, _, reader, columns in inner._readers(layout, block)
                if other == pool
            ]
            spare[pool] = 0
            if not readers or any(reader.name not in fine for reader, _ in readers):
                continue
            lines = layout.lines_of(block, pool)
            read = np.zeros(len(lines), dtype=bool)
            for reader, columns in readers:
                read |= (new[reader.name][:, columns] != 0).any(axis=0)
            some = np.flatnonzero(read & fires[block.name][lines])
            # One neuron alone can be spare: it gives 0 in each example after a change to an
            # earlier pool.
            if not len(some):
                continue
            now = floats(new)
            gram = torch.zeros((len(some), len(some)), dtype=torch.float64, device=device)
            index = torch.as_tensor(lines[some], device=device)
            with torch.no_grad():
                for values in pieces():
                    for other, total in _sums(layout, now, values, cut, fine):
                        if other.name == block.name:
                            output = output_of(other, total)[:, index]
                            gram += output.T @ output
                            break
            gram = gram.cpu().numpy()
            kept = _independent(gram)
            rest = [place for place in range(len(some)) if place not in set(kept)]
            if not rest:
                continue
            # The output of each other neuron as a sum of the outputs of the kept ones.
            # No neuron is kept if each of them gives 0 now, after a change to an earlier
            # pool.
            shares = np.zeros((0, len(rest)))
            if kept:
                shares = np.linalg.solve(gram[np.ix_(kept, kept)], gram[np.ix_(kept, rest)])
            for reader, columns in readers:
                table = new[reader.name]
                moved = table[:, columns[some[rest]]].astype(np.float64) @ shares.T
                value = np.rint(table[:, columns[some[kept]]] + moved)
                if kept and not -(2**31) <= value.min() <= value.max() < 2**31:
                    text = f"A weight of the block {reader.name} does not fit into 32 bits."
                    raise ValueError(text)
                table[:, columns[some[kept]]] = value.astype(np.int64)
                table[:, columns[some[rest]]] = 0
            spare[pool] = len(rest)
    # 3. The neurons with the smallest part in the sums of pairs, for a pool that does
    # not fit.
    weak = dict.fromkeys(spare, 0)
    for block in layout.blocks:
        if near is None or block.name not in layout.inner:
            continue
        for pool in layout.pools[block.name]:
            readers = [
                (reader, columns)
                for other, _, reader, columns in inner._readers(layout, block)
                if other == pool
            ]
            if not readers or any(
                reader.name not in fine or reader.name not in layout.inner
                for reader, _ in readers
            ):
                continue
            lines = layout.lines_of(block, pool)
            names = {reader.name for reader, _ in readers}
            # What the search keeps of the examples (`_pool_state`). It is made with the
            # first neuron that can leave, for the neurons that are in use then: a neuron
            # that is not in use does not leave, and a weight that is 0 stays 0.
            state = None
            # Each neuron that leaves is one neuron in use less.
            for _ in range(len(lines)):
                used = inner._in_use(layout, new)
                if used[pool].sum() <= layout.places(pool):
                    break
                share = np.zeros(len(lines))
                for reader, columns in readers:
                    largest = np.abs(new[reader.name][:, columns]).max(axis=0)
                    share = np.maximum(share, largest * top[block.name][lines])
                place = np.flatnonzero(used[pool])[np.argmin(share[used[pool]])]
                trial = copy_tables(new)
                for reader, columns in readers:
                    trial[reader.name][:, columns[place]] = 0
                # The pairs of the readers that are in use without the neuron.
                live = inner._in_use(layout, trial)
                if state is None:
                    keep = {}
                    for reader, columns in readers:
                        has = (new[reader.name][:, columns[used[pool]]] != 0).any(axis=1)
                        keep[reader.name] = keep.get(reader.name, False) | has
                    keep = {name: np.flatnonzero(has) for name, has in keep.items()}
                    state = _pool_state(
                        layout, first, floats(new), pieces, block, lines, used[pool], keep,
                        cut, fine,
                    )
                moved = _without(state, new, readers, place, cut)
                nearest = float(cut)
                for name in names if moved is not None else ():
                    other = next(reader for reader, _ in readers if reader.name == name)
                    mask = np.zeros(layout.shape(other)[0], dtype=bool)
                    for group in layout.pools[other.name]:
                        mask[layout.lines_of(other, group)] = live[group]
                    if count and mask.any():
                        nearest = min(nearest, float(moved[name][2][mask].min()))
                if moved is None or nearest < near * unit:
                    break
                for name, (some, sums, close) in moved.items():
                    state["sums"][name][:, state["where"][name][some]] = sums
                    state["other"][name][some] = False
                    state["near"][name] = close
                new = trial
                weak[pool] += 1
    # What the changes do to the outputs and to the sums, in the examples.
    last = floats(new)
    exact(last)
    outputs, change = 0, 0.0
    with torch.no_grad():
        for values in pieces():
            both = zip(
                _sums(layout, first, values, cut, fine),
                _sums(layout, last, dict(values), cut, fine),
                strict=True,
            )
            for (block, before), (_, after) in both:
                if block.name in layout.inner:
                    differ = output_of(block, before) != output_of(block, after)
                    outputs += int(differ.sum())
                elif before.numel():
                    scale = 1 if block.name in fine else unit
                    change = max(change, float((before - after).abs().max()) * scale)
                    if block.name in fine:
                        # A neuron with a target that is a pair gives a step too.
                        outputs += int(((before >= cut) != (after >= cut)).sum())
    before, after = inner._in_use(layout, old), inner._in_use(layout, new)
    pools = {}
    for block in layout.blocks:
        for pool in layout.pools.get(block.name, ()):
            quiet = before[pool] & ~fires[block.name][layout.lines_of(block, pool)]
            pools["+".join(pool)] = {
                "in_use": int(before[pool].sum()),
                "silent": int(quiet.sum()),
                "spare": spare[pool],
                "weak": weak[pool],
                "left": int(after[pool].sum()),
            }
    return new, {"pools": pools, "outputs": outputs, "change": change / unit}


def wire(model, task, tables, unit, fine):
    """Return the model with the learned tables of some blocks of a task: a `Paired`.

    `tables` has a table of whole numbers (neurons, sources) for each block, by its name
    (`trained.wire`). The blocks of `fine` have their weights in steps of 1 / `unit`: the
    weight w is the whole number w times `unit`, as `placed` gives it. Each neuron of such a
    block becomes a pair with this unit (`paired`). So a hand-written input of such a neuron
    from a neuron that is no source of its block is multiplied by the unit, and each reader
    of the neuron gets its step. Each other block has plain neurons with whole-number
    weights.

    A `ValueError`: a table that has no whole numbers, a weight that does not fit into 32
    bits, a block of `fine` with no table, or what `trained.wire` and `paired` refuse.
    """
    fine = tuple(fine)
    if set(fine) - set(tables):
        raise ValueError(f"The block {sorted(set(fine) - set(tables))[0]} has no table.")
    learned = {}
    for name, table in tables.items():
        table = np.asarray(table)
        if not np.issubdtype(table.dtype, np.integer):
            raise ValueError(f"The table of the block {name} must have whole numbers.")
        # Before the change of the type: a number above 2**63 would become another number.
        if table.size and not -(2**31) <= int(table.min()) <= int(table.max()) < 2**31:
            raise ValueError(f"A weight of the block {name} does not fit into 32 bits.")
        table = table.astype(np.int64)
        learned[task, name] = (np.zeros_like(table) if name in fine else table, table)
    # The model with no edge from a source of a block of `fine` to its neurons: the pairs
    # multiply each edge that is there by the unit, and these weights have their unit.
    plain = {key: both[0] for key, both in learned.items()}
    wired = inner.wire(model, plain, shared.sizes(model))
    parts = []
    for name in fine:
        targets, sources = trained.neurons(model, task, trained.block_of(task, name))
        parts.append((targets, sources, learned[task, name][1]))
    if not parts:
        return paired(wired, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), unit)
    neurons = np.concatenate([part[0] for part in parts])
    on = int(np.ravel(model.groups[f"{task}.on"])[0])
    return paired(wired, neurons, on, unit, extra_edges(parts))


def _most(layout, tables, given, unit, fine):
    """Return a number that no sum of `example_errors` is above, in the unit of the pairs:
    the sums of the blocks of `fine` in their steps, and the sums of each other block with
    a target times the unit. The bound goes through the chain, as in `inner._bound`: an
    inner pair gives 1 at most, and each other inner neuron gives its sum at most."""
    import torch

    high = {name: float(value.max()) if value.numel() else 0.0 for name, value in given.items()}
    most = 0.0
    for block in layout.blocks:
        table = tables[block.name].abs()
        # A block of `late` reads the outputs of the second state, where there is one.
        late = block.name in layout.chain.late
        tops = [
            high.get(inner.later(name), high[name]) if late else high[name]
            for name in block.sources
        ]
        parts = [
            table.new_full((layout.width[name],), top)
            for name, top in zip(block.sources, tops, strict=True)
        ]
        if block.bias:
            parts.append(table.new_ones(1))
        sums = table @ torch.cat(parts)
        scale = 1 if block.name in fine or block.name in layout.inner else unit
        most = max(most, float(sums.max()) * scale if sums.numel() else 0.0)
        if block.name in layout.inner:
            for name, (begin, end) in layout.rows(block).items():
                top = float(sums[begin:end].max()) if end > begin else 0.0
                high[name] = min(top, 1.0) if block.name in fine else top
    return most


def example_errors(layout, tables, unit, given, targets, device=None, fine=None):
    """Return how wrong the sums of some tables are in some examples: the number of the
    examples that count, the number of them with an error of a sum of half a unit or more,
    the largest error of a sum as a share of the unit, and the smallest distance of a sum
    of an inner pair from its threshold as a share of the unit (None with no such pair).

    `layout` and `tables` are `layout.narrow()` and the tables of `placed` with this unit
    and these blocks `fine`, or the layout of the training and the tables of `stepped`:
    steps of 1 / `unit` for the blocks of `fine`, whose neurons are pairs, and whole
    numbers for each other block. `given` and `targets` are examples
    of the chain (`inner.examples`). The outputs are those of the model:

    - an inner neuron that is a pair gives 1 if its sum is the threshold of the pair or
      more (`cut_of`), and 0 if not. A training has no target for it. So the function
      gives how near its sum comes to the threshold, in the examples that count;
    - each other inner neuron gives its sum where this is above 0.

    The error of a sum of a neuron with a target is that of the trainings
    (`inner._errors`): the sum less its target, and for a target of 0 of a block with relu
    only what the sum is above 0. For a pair, with an error below one half, the pair gives
    the step of the target, also with a hand-written input of a whole number on top. The
    sum of a neuron that is no pair is a whole number: an error of it is one unit or more.
    A soft example does not count (`inner.SOFT`).

    The numbers are exact: each sum is a whole number of steps below 2**52. Larger numbers
    are an `OverflowError`.
    """
    import torch

    device = trained._device(device)
    unit = operator.index(unit)
    fine = _fine_of(layout, fine)
    cut = cut_of(unit)
    used = {
        name: torch.as_tensor(np.asarray(table), dtype=torch.float64, device=device)
        for name, table in tables.items()
    }
    given = {name: torch.as_tensor(value, device=device) for name, value in given.items()}
    targets = {name: torch.as_tensor(value, device=device) for name, value in targets.items()}
    count = len(next(iter(given.values())))
    if any(len(value) != count for value in (*given.values(), *targets.values())):
        raise ValueError("The tables of the examples do not have the same number of examples.")
    if not _most(layout, used, given, unit, fine) < 2**52:
        raise OverflowError("The sums are too large for exact numbers.")
    part = max(1, inner._part(used) // 2)
    counted, wrong, worst, nearest = 0, 0, 0.0, None
    with torch.no_grad():
        for begin in range(0, count, part):
            piece = slice(begin, begin + part)
            values = {name: value[piece].double() for name, value in given.items()}
            size = len(values[next(iter(values))])
            counts = torch.ones(size, dtype=torch.bool, device=device)
            if inner.SOFT in targets:
                # A soft example has a factor that is not 1 as a float32 (`inner._batch`).
                counts = (targets[inner.SOFT][piece].to(torch.float32) == 1).all(dim=1)
            errors = torch.zeros(size, dtype=torch.float64, device=device)
            for block, total in _sums(layout, used, values, cut, fine):
                if block.name in layout.inner:
                    if block.name in fine:
                        near = (total - cut).abs()[counts]
                        if near.numel():
                            near = float(near.min())
                            nearest = near if nearest is None else min(near, nearest)
                    continue
                # The errors of a block of whole numbers go to the unit of the pairs.
                scale = unit if block.name in fine else 1
                goal = targets[block.name][piece].double() * scale
                error = total - goal
                if not block.linear:
                    error = torch.where(goal > 0, error, torch.relu(total))
                error = error.abs().amax(dim=1) * (unit // scale)
                errors = torch.maximum(errors, error)
            errors = errors[counts]
            counted += len(errors)
            wrong += int((2 * errors >= unit).sum())
            worst = max(worst, float(errors.max()) if len(errors) else 0.0)
    return counted, wrong, worst / unit, None if nearest is None else nearest / unit


def closest(fast, texts, rounds, on, threads=None):
    """Return how near the sum of each pair of a model comes to its threshold in the runs of
    the model on some texts: two whole numbers for each pair (pairs, 2), in steps of the
    unit of the pairs.

    - The smallest sum less the threshold, of the rounds in which the sum is the threshold
      or more: the pair gives its step in such a round if its gate is open.
    - The smallest threshold less the sum, of the rounds in which the sum is below the
      threshold.

    These are the two sides of the threshold, before the gate: a round with a closed gate
    counts too, so a number can be smaller than the distance that decides an output. A
    number is -1 if no round is of its kind. The sum of a pair has each input of its
    neuron: the learned ones and the hand-written ones. Only the rounds count that read an
    output of the neuron `on` of the thresholds: in the other rounds a pair has no
    threshold. `rounds` has the number of rounds of each run, as for `reached`. The runs
    have no test of the memory.

    The numbers are exact below 2**52: a larger sum is an `OverflowError`. A source of a
    pair with an input from the text is a `ValueError`.
    """
    model = fast.model
    over = np.asarray(getattr(model, "over", ()), dtype=np.int64)
    result = np.full((len(over), 2), -1, dtype=np.int64)
    if not len(over):
        return result
    place = np.full(model.count, -1, dtype=np.int64)
    place[over] = np.arange(len(over))
    into = place[model.gx_target] >= 0
    watched = np.unique(np.concatenate([model.gx_source[into], [int(on)]]))
    if np.asarray(model.encoder)[:, watched].any():
        raise ValueError("A source of a pair has an input from the text.")
    # The sum of the second neuron of a pair is the sum of the pair less its threshold.
    table = np.zeros((len(watched), len(over)))
    lines = np.searchsorted(watched, model.gx_source[into])
    np.add.at(table, (lines, place[model.gx_target[into]]), model.gx_weight[into])
    most = float(np.abs(table).sum(axis=0).max())
    column = int(np.searchsorted(watched, int(on)))
    tokens = [shared.tokens_of(text) for text in texts]
    none = np.iinfo(np.int64).max

    def work(number):
        found = np.full((len(over), 2), none, dtype=np.int64)
        limit = int(rounds[number])
        if limit <= 0:
            return found
        # The outputs of each neuron, and not those of a pair as one neuron.
        fired = fast_firings(fast, tokens[number], limit, watched)
        if len(fired) and most * float(fired[:, 2].max()) >= 2.0**52:
            raise OverflowError("A sum of a pair is too large for an exact number.")
        dense = np.zeros((_ROUNDS_AT_ONCE, len(watched)))
        for start in range(0, limit, _ROUNDS_AT_ONCE):
            part = fired[np.searchsorted(fired[:, 0], start) :]
            part = part[: np.searchsorted(part[:, 0], start + _ROUNDS_AT_ONCE)]
            if not len(part):
                continue
            dense[part[:, 0] - start, part[:, 1]] = part[:, 2]
            seen = dense[dense[:, column] > 0]
            if len(seen):
                sums = np.rint(seen @ table).astype(np.int64)
                found[:, 0] = np.minimum(found[:, 0], np.where(sums >= 0, sums, none).min(axis=0))
                found[:, 1] = np.minimum(found[:, 1], np.where(sums < 0, -sums, none).min(axis=0))
            dense[part[:, 0] - start, part[:, 1]] = 0.0
        return found

    least = np.full((len(over), 2), none, dtype=np.int64)
    with ThreadPoolExecutor(_threads(threads)) as pool:
        for found in pool.map(work, range(len(texts))):
            np.minimum(least, found, out=least)
    return np.where(least == none, -1, least)


def fast_firings(kernel, tokens, rounds, neurons):
    """Return the outputs of some neurons of a model in a run that are not 0, with the two
    neurons of a pair as two neurons: the lines of `fast.FastKernel.firings`, also for a
    `Kernel`, which gives a pair as one neuron."""
    return fast.FastKernel.firings(kernel, tokens, rounds, neurons)
