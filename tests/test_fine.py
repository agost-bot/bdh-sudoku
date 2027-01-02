"""Tests of the pairs of `fine.py` and of the scripts of `experiments/fine_unit`."""

import dataclasses
import importlib.util
import json
import re
import sys
import types

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import (
    fast,
    fine,
    inner,
    kernel,
    maze,
    maze_answers,
    search,
    shared,
    trained,
)
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "fine_unit"
SIZE = fine.SIZES["small"][0]
# The limit of rounds of a run of the hand-written model in the tests. Its longest run on
# these problems is much shorter.
ROUNDS = 20_000
PROBLEMS = 40
# The unit of the tests and the threshold of its pairs: a sum of 256 or more gives the step.
UNIT = 512
CUT = 256
# The groups whose numbers are other numbers with pairs, on the problems of the tests: a
# neuron that writes a fact gives the number of its causes in the hand-written model,
# `activity` is their sum, and an eraser gives the number that was written. The small Sudoku
# takes no guess back, so its erasers do not fire.
WRITERS = {
    "sudoku": {"activity", "sudoku.elim", "sudoku.trail"},
    "maze": set(),
    "sat": {"activity", "sat.false", "sat.trail", "sat.unfalse", "sat.untrail"},
}
GX = ("gx_target", "gx_source", "gx_weight")
GY = ("gy_target", "gy_value", "gy_weight")


@pytest.fixture(scope="module")
def model():
    """The hand-written model of the small sizes."""
    return fine.hand_model("small")


@pytest.fixture(scope="module")
def first(model):
    return fast.FastKernel(model)


@pytest.fixture(scope="module")
def full():
    """The hand-written model of the full sizes and its kernel."""
    model = fine.hand_model("full")
    return model, fast.FastKernel(model)


@pytest.fixture(scope="module")
def scripts():
    """The two scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("outputs", "errors"):
        spec = importlib.util.spec_from_file_location(f"fine_unit_{name}", FOLDER / f"{name}.py")
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


def texts_of(task, count=PROBLEMS):
    """The made-up problems of a task, as the scripts draw them."""
    return fine.texts(task, SIZE, count, fine.SEED + 10 * trained.TASKS.index(task))


def pairs_of(model, task, groups, unit=1, size=0, signs=1, start=None):
    """The model with the groups of a task as pairs, with sums that are wrong by `size`.
    `start` is another model with the same neurons, for the pairs."""
    neurons = fine.group_neurons(model, task, groups)
    on = model.groups[f"{task}.on"]
    extra = fine.bias_errors(neurons, on, size, signs) if size else None
    return fine.paired(model if start is None else start, neurons, on, unit, extra)


def edges(one, names, neuron, end):
    """The edges of a graph to a neuron or from it: the other neuron and the weight."""
    first, second, weight = names
    mine = getattr(one, first if end == "to" else second) == neuron
    other = getattr(one, second if end == "to" else first)[mine]
    return dict(zip(other.tolist(), getattr(one, weight)[mine].tolist(), strict=True))


def kinds_of(result):
    """The numbers of the kinds of runs of a result of `fine.compare`, without the zeros."""
    assert sum(result[kind] for kind in fine.KINDS) == result["runs"]
    return {kind: result[kind] for kind in fine.KINDS if result[kind]}


def test_the_threshold_of_a_pair_is_half_of_the_unit():
    units = (1, 2, 3, 5, 512, 65_536)
    assert [fine.cut_of(unit) for unit in units] == [1, 1, 2, 3, CUT, 32_768]


def test_the_learned_groups_are_the_groups_of_the_blocks():
    every = fine.learned_groups("sudoku")
    assert len(every) == 15 and not set(every) & {"two_up", "three_up"}
    with_counts = fine.learned_groups("sudoku", counts=True)
    assert len(with_counts) == 17 and set(with_counts) - set(every) == {"two_up", "three_up"}
    assert fine.learned_groups("sudoku", inner_too=False) == (
        "naked",
        "sound",
        "branch",
        "can_branch",
        "elim",
        "trail",
    )
    assert fine.learned_groups("maze") == ("option", "move", "can_move", "arrived", "visit", "step")
    assert fine.learned_groups("maze", inner_too=False) == ("can_move", "arrived", "visit", "step")
    assert fine.learned_groups("sat", inner_too=False) == (
        "force",
        "sound",
        "pick",
        "can_branch",
        "false",
        "trail",
    )
    # 31 groups in the three tasks.
    counted = [len(fine.learned_groups(task, counts=True)) for task in trained.TASKS]
    assert counted == [17, 6, 8]


def test_the_learned_groups_that_the_readers_of_events_read(model, first, monkeypatch):
    """`READ_OUTSIDE` has each learned group that a function of `shared` reads to list the
    events of a run, with the name of the function."""
    learned = {
        f"{task}.{group}"
        for task in trained.TASKS
        for group in fine.learned_groups(task, counts=True)
    }
    asked = {}
    firings = shared._firings

    def watched(fast, text, rounds, names, wipe):
        asked[reader] = set(names) & learned
        return firings(fast, text, rounds, names, wipe)

    monkeypatch.setattr(shared, "_firings", watched)
    problems = {
        "sudoku_events": trained.problems("sudoku", SIZE, 1, 1)[0],
        "maze_events": np.asarray(trained.problems("maze", SIZE, 1, 1)[0]),
        "sat_events": trained.problems("sat", SIZE, 1, 1)[0],
    }
    for reader, problem in problems.items():
        getattr(shared, reader)(first, problem, 50)
    assert sorted(asked) == sorted(problems)
    found = {name: f"shared.{reader}" for reader, names in asked.items() for name in names}
    assert found == fine.READ_OUTSIDE == {"maze.step": "shared.maze_events"}


@pytest.mark.parametrize("task", trained.TASKS)
def test_a_pair_gives_the_step_of_the_rule_in_each_round(model, first, task):
    """The reference rounds of `kernel.py`, and not the C kernel, with sums that are wrong by
    255 of 512. In each round the same neurons have an output. Each neuron that is no writer
    has the same number, and a writer has a number that is not larger. The model with the
    pairs stops in the same round, by the same rule. The runs are chosen so that neurons of
    each group of the pairs fire."""
    lines = texts_of(task)
    read = model.groups[fine.READ[task]]
    base = fine.trace(first, lines, read, ROUNDS)
    groups = fine.learned_groups(task)
    neurons = fine.group_neurons(model, task, groups)
    signs = np.random.default_rng(1).choice(np.array([-1, 1]), size=len(neurons))
    changed = pairs_of(model, task, groups, UNIT, CUT - 1, signs)
    assert changed.count == model.count + len(neurons)
    assert np.array_equal(changed.low, neurons)
    assert np.array_equal(changed.over, model.count + np.arange(len(neurons)))
    assert shared.sizes(changed) == SIZE
    names, label = fine.labels(model)
    writer = np.isin(label, [names.index(name) for name in WRITERS[task]])
    chosen = []
    for group in groups:
        mine = model.groups[f"{task}.{group}"].ravel()
        fires = [number for number, one in enumerate(base.marks) if one.largest[mine].any()]
        assert fires, group
        if not set(fires) & set(chosen):
            chosen.append(fires[0])
    # A run with a guess, and for the maze and the formulas with a step back.
    busy = base.runs.watched[:, 0] > 0
    if task != "sudoku":
        busy &= base.runs.watched[:, 1] > 0
    chosen.append(int(np.flatnonzero(busy)[0]))
    smaller = False
    for number in chosen:
        tokens = shared.tokens_of(lines[number])
        rounds = int(base.runs.rounds[number])
        one, two = kernel.sparse_start(model, tokens), kernel.sparse_start(changed, tokens)
        for step in range(rounds):
            before = one, two
            one, two = kernel.sparse_step(model, one), kernel.sparse_step(changed, two)
            y = two.y[: model.count].copy()
            y[changed.low] -= two.y[changed.over]
            assert np.array_equal(y > 0, one.y > 0), step
            assert y.min() >= 0
            assert np.array_equal(y[~writer], one.y[~writer]), step
            assert (y[writer] <= one.y[writer]).all()
            smaller |= bool((y[writer] < one.y[writer]).any())
            stops = [kernel.stopped(old, new) for old, new in zip(before, (one, two), strict=True)]
            assert stops == [step == rounds - 1] * 2
    # A neuron that writes a fact for more than one cause shows that the two numbers differ.
    # The chosen runs of the Sudoku have such a neuron, and no neuron of the maze is one.
    if task != "sat":
        assert smaller == (task == "sudoku")


def test_the_gate_of_a_pair_stays(model, first):
    """`force` of the formulas has a gate that counts clauses. A formula with the same clause
    of one variable two times gives the output 2, with a pair too."""
    lines = [shared.formula_text([[1], [1]])]
    read = model.groups["sat.answer"]
    force = model.groups["sat.force"].ravel()
    base = fine.trace(first, lines, read, ROUNDS)
    assert base.largest[force].max() == 2
    second = fine.Kernel(pairs_of(model, "sat", ("force",), UNIT, CUT - 1))
    result = fine.compare(base, second, lines, read)
    assert kinds_of(result) == {"same": 1} and result["same_outputs"] == 1
    assert result["largest"][force].max() == 2 and result["changed"] == ()


def test_a_pair_gives_nothing_while_the_neuron_of_its_threshold_is_off(model):
    """A run of a Sudoku with the pairs of the maze: the neuron `on` of the maze is off. The
    two neurons of a pair have the same x then, also where it is above 0."""
    changed = pairs_of(model, "maze", fine.learned_groups("maze"), UNIT)
    on = model.groups["maze.on"].ravel()
    state = kernel.sparse_start(changed, shared.tokens_of(texts_of("sudoku", 1)[0]))
    above = 0
    for _ in range(120):
        state = kernel.sparse_step(changed, state)
        assert not state.y[on].any()
        assert np.array_equal(state.x[changed.low], state.x[changed.over])
        assert np.array_equal(state.y[changed.low], state.y[changed.over])
        above += int((state.x[changed.low] > 0).sum())
    assert above > 0


@pytest.mark.parametrize("task", trained.TASKS)
def test_an_error_below_one_half_changes_no_run_and_one_above_changes_runs(model, first, task):
    lines = texts_of(task)
    read = model.groups[fine.READ[task]]
    base = fine.trace(first, lines, read, ROUNDS)
    assert (base.runs.rounds > 0).all() and base.runs.watched[:, 0].sum() > 0
    groups = fine.learned_groups(task)

    def result_of(unit, size=0, signs=1):
        second = fine.Kernel(pairs_of(model, task, groups, unit, size, signs))
        result = fine.compare(base, second, lines, read)
        assert result["runs"] == PROBLEMS
        return result

    for unit in (1, UNIT, 65_536):
        result = result_of(unit)
        assert kinds_of(result) == {"same": PROBLEMS}
        assert set(result["changed"]) <= WRITERS[task]
    # A sum of 0 with 255 more is below the threshold, and with 256 more it is not. A sum of
    # 512 with 256 less is the threshold, and with 257 less it is below it.
    assert kinds_of(result_of(UNIT, CUT - 1, 1)) == {"same": PROBLEMS}
    assert kinds_of(result_of(UNIT, CUT, -1)) == {"same": PROBLEMS}
    for size, sign in ((CUT, 1), (CUT + 1, -1)):
        wrong = result_of(UNIT, size, sign)
        # Runs with other neurons: not only runs that a limit ended.
        assert wrong["same"] < PROBLEMS and wrong["neurons"] > 0 and wrong["late"] == 0
    signs = np.random.default_rng(2).choice(np.array([-1, 1]), size=len(base.largest))
    signs = signs[fine.group_neurons(model, task, groups)]
    mixed = result_of(UNIT, CUT - 1, signs)
    assert kinds_of(mixed) == {"same": PROBLEMS}
    if task == "maze":
        # No output of the maze is a count: each output is the number of the hand-written
        # model too.
        assert mixed["same_outputs"] == PROBLEMS and mixed["changed"] == ()
    else:
        assert mixed["same_outputs"] < PROBLEMS and set(mixed["changed"]) == WRITERS[task]


def test_a_model_that_does_not_stop_is_not_the_same(model, first):
    """A second model with one synapse more, which grows in each round and which no gate
    reads: each neuron has the outputs of the first model, and no run stops."""
    lines = texts_of("maze", 12)
    read = model.groups[fine.READ["maze"]]
    base = fine.trace(first, lines, read, ROUNDS)
    on = model.groups["maze.on"].ravel()
    assert not ((model.gs_value == on[0]) & (model.gs_key == on[0])).any()
    grows = dataclasses.replace(
        model,
        gs_value=np.concatenate([model.gs_value, on]),
        gs_key=np.concatenate([model.gs_key, on]),
    )
    second = fine.Kernel(grows)
    longest = int(base.runs.rounds.max())
    runs = shared.run(second, lines, read, 4 * longest)
    assert (runs.rounds <= 0).all()
    for line, rounds in zip(lines, base.runs.rounds.tolist(), strict=True):
        tokens = shared.tokens_of(line)
        both = zip(
            fine.outputs(first, tokens, rounds), fine.outputs(second, tokens, rounds), strict=True
        )
        for one, two in both:
            assert np.array_equal(one, two) and len(one)
    assert kinds_of(fine.compare(base, second, lines, read)) == {"late": 12}
    # The other way: the first model of the comparison does not stop.
    late = fine.trace(second, lines, read, 4 * longest)
    assert late.marks == (None,) * 12 and not late.largest.any()
    assert kinds_of(fine.compare(late, fine.Kernel(model), lines, read)) == {"first": 12}


def test_compare_sees_a_pair_below_0_and_a_larger_number(model, first):
    lines = [shared.formula_text([[1], [1]]), *texts_of("sat", 5)]
    read = model.groups["sat.answer"]
    base = fine.trace(first, lines, read, ROUNDS)
    changed = pairs_of(model, "sat", ("force",), UNIT)
    on = model.groups["sat.on"].ravel()[0]
    # The two thresholds change places: the second neuron of a pair gives more than the first.
    weight = changed.gx_weight.copy()
    from_on = changed.gx_source == on
    weight[from_on & np.isin(changed.gx_target, changed.low)] -= 1
    weight[from_on & np.isin(changed.gx_target, changed.over)] += 1
    turned = fine.Kernel(dataclasses.replace(changed, gx_weight=weight))
    keys, numbers = fine.outputs(turned, shared.tokens_of(lines[0]), int(base.runs.rounds[0]))
    force = np.isin(keys % model.count, model.groups["sat.force"])
    assert force.any() and (numbers[force] == -2).all() and (numbers[~force] > 0).all()
    result = fine.compare(base, turned, lines, read)
    assert kinds_of(result) == {"negative": len(lines)}
    assert fine.verdict(result) == "0 of 6 runs the same (6 with an output of a pair below 0)"
    # A model with the double weights to the answer: the same neurons, with other numbers.
    answer = np.isin(model.gx_target, read)
    double = dataclasses.replace(model, gx_weight=np.where(answer, 2, 1) * model.gx_weight)
    result = fine.compare(base, fine.Kernel(double), lines, read)
    with_answer = int(base.runs.active[:, -2].sum())
    assert 0 < with_answer < len(lines)
    assert kinds_of(result) == {"same": len(lines)}
    assert result["same_outputs"] == len(lines) - with_answer
    assert result["changed"] == ("sat.answer",)
    assert fine.verdict(result) == f"{len(lines)} of {len(lines)} runs the same"


def test_the_outputs_of_a_run_are_those_of_the_reference_rounds(model, first):
    lines = texts_of("sat", 6)
    read = model.groups["sat.answer"]
    runs = shared.run(first, lines, read, ROUNDS)
    number = int(np.argmax(runs.watched[:, 1]))
    assert runs.watched[number, 1] > 0
    tokens, rounds = shared.tokens_of(lines[number]), int(runs.rounds[number])
    state = kernel.sparse_start(model, tokens)
    keys, numbers = [], []
    for step in range(rounds):
        state = kernel.sparse_step(model, state)
        fired = np.flatnonzero(state.y)
        keys.append(step * model.count + fired)
        numbers.append(state.y[fired])
    found = fine.outputs(first, tokens, rounds)
    assert np.array_equal(found[0], np.concatenate(keys))
    assert np.array_equal(found[1], np.concatenate(numbers))
    # With pairs and the unit 512 the kernel of this module gives the same neurons.
    second = fine.Kernel(pairs_of(model, "sat", fine.learned_groups("sat"), UNIT, CUT - 1))
    assert np.array_equal(fine.outputs(second, tokens, rounds)[0], found[0])
    plain = fast.FastKernel(second.model)
    with pytest.raises(TypeError, match="needs the `Kernel`"):
        fine.outputs(plain, tokens, rounds)
    with pytest.raises(ValueError, match="before the pairs"):
        second.firings(tokens, rounds, [model.count])
    with pytest.raises(ValueError, match="twice"):
        second.firings(tokens, rounds, [3, 3])
    # A model with no pair: the lines of `FastKernel.firings`, in the order of the neurons.
    some = model.groups["sat.decide"].ravel()
    lines_of = [one.firings(tokens, rounds, some) for one in (first, fine.Kernel(model))]
    order = np.lexsort((lines_of[0][:, 1], lines_of[0][:, 0]))
    assert len(lines_of[0]) and np.array_equal(lines_of[0][order], lines_of[1])


def test_the_moves_of_a_maze_are_read_through_the_pairs(model, first):
    """`shared.maze_events` reads `maze.step`. With the unit 512 the first neuron of a pair
    gives a large number: the kernel of this module gives the difference."""
    drawn = trained.problems("maze", SIZE, 30, fine.SEED + 10)
    runs = shared.run(first, texts_of("maze", 30), model.groups["maze.path"], ROUNDS)
    number = int(np.argmax(runs.watched[:, 1]))
    assert runs.watched[number, 1] > 0
    grid, rounds = np.asarray(drawn[number]), int(runs.rounds[number])
    events = shared.maze_events(first, grid, rounds)
    assert {kind for kind, _ in events} == {"move", "back"}
    for groups in (("step",), fine.learned_groups("maze")):
        changed = pairs_of(model, "maze", groups, UNIT, CUT - 1)
        assert shared.maze_events(fine.Kernel(changed), grid, rounds) == events
        plain = shared.maze_events(fast.FastKernel(changed), grid, rounds)
        assert "error" in {kind for kind, _ in plain}


def test_the_counts_and_the_writers(model, first):
    """With the hand-written weights the two counts of the Sudoku cannot both be pairs, with
    `open` as a pair or not. `three_up` and `open` can be pairs, and all three in the model
    in which `open` reads one count. A neuron that writes a fact and the neuron that writes
    its copy on the level must write the same number: the eraser takes back the number of
    the copy."""

    def result_of(task, groups, start=None, wipe=False):
        lines = texts_of(task)
        read = model.groups[fine.READ[task]]
        base = fine.trace(first, lines, read, ROUNDS, wipe)
        second = fine.Kernel(pairs_of(model, task, groups, start=start))
        return fine.compare(base, second, lines, read, wipe)

    for groups in (("two_up",), ("two_up", "three_up"), ("two_up", "three_up", "open")):
        assert kinds_of(result_of("sudoku", groups)) == {"neurons": PROBLEMS}
    assert kinds_of(result_of("sudoku", ("pair", "open"))) == {"same": PROBLEMS}
    both = result_of("sudoku", ("three_up", "open"))
    assert kinds_of(both) == {"same": PROBLEMS} and both["changed"] == ("sudoku.three_up",)
    every = fine.learned_groups("sudoku", counts=True)
    one_count = fine.open_from_one_count(model)
    assert len(one_count.gx_weight) == len(model.gx_weight) - len(model.groups["sudoku.open"])
    for wipe in (False, True):
        result = result_of("sudoku", every, one_count, wipe)
        assert kinds_of(result) == {"same": PROBLEMS}
        counts = {"sudoku.two_up", "sudoku.three_up"}
        assert set(result["changed"]) == WRITERS["sudoku"] | counts
    # The model with one count for `open` is wrong with no pair of `two_up` or of `open`, and
    # right with a pair of `open` alone: it is 1 where `two_up` is 1 or more.
    wrong = result_of("sudoku", ("naked",), one_count)
    assert kinds_of(wrong) == {"overflow": 24, "neurons": 16}
    alone = result_of("sudoku", ("open",), one_count)
    assert kinds_of(alone) == {"same": PROBLEMS} and alone["changed"] == ()
    with pytest.raises(ValueError, match="no edge"):
        fine.open_from_one_count(one_count)
    # The pairs come after the change of `open`: the other order is refused.
    with pytest.raises(ValueError, match="before the pairs"):
        fine.open_from_one_count(pairs_of(model, "sudoku", ("two_up", "open")))

    alone = result_of("sat", ("false",))
    # Most runs are the same, and one has a number that does not fit into 64 bits.
    assert kinds_of(alone) == {"overflow": 1, "neurons": 3, "same": 36}
    assert "1 with a number that does not fit into 64 bits" in fine.verdict(alone)
    assert kinds_of(result_of("sat", ("trail",))) == {"neurons": 4, "same": 36}
    together = result_of("sat", ("false", "trail"))
    assert kinds_of(together) == {"same": PROBLEMS} and together["backs"] > 0
    # The outputs of these writers are counts in the hand-written model, and 0 or 1 here.
    assert together["same_outputs"] < PROBLEMS
    assert set(together["changed"]) == WRITERS["sat"]
    writers = fine.group_neurons(model, "sat", ("false", "trail"))
    assert together["largest"][writers].max() == 1


def test_paired_refuses_what_cannot_be_a_pair(model):
    on = model.groups["sudoku.on"]
    cell = model.groups["sudoku.naked"].ravel()[:1]

    def refuses(words, *arguments, start=model, **more):
        with pytest.raises(ValueError, match=words):
            fine.paired(start, *arguments, **more)

    refuses("key of a synapse", model.groups["depth"].ravel()[:1], on)
    refuses("one pair only", np.repeat(cell, 2), on)
    refuses("threshold cannot be a pair", on, on)
    refuses("input from the text", model.groups["tick"], on)
    # A constant input alone: the neuron of the model with one is the key of a synapse too.
    assert not model.drive[cell].any()
    drive = np.where(np.arange(model.count) == cell[0], 1, model.drive)
    refuses("constant input", cell, on, start=dataclasses.replace(model, drive=drive))
    refuses("pair is not in the model", [model.count], on)
    refuses("pair is not in the model", [-1], on)
    refuses("threshold is not in the model", cell, [model.count])
    refuses("pairs must be whole numbers", cell.astype(float), on)
    refuses("thresholds must be whole numbers", cell, [0.5])
    for unit in (0, -3, 2**31):
        refuses("1 or more and below", cell, on, unit=unit)
    refuses("unit must be a whole number", cell, on, unit=1.5)
    refuses("must go to a neuron of a pair", cell, on, extra=(cell + 1, on, [1]))
    refuses("extra edge is not in the model", cell, on, extra=(cell, [model.count], [1]))
    refuses("weights of the extra edges must be whole", cell, on, extra=(cell, on, [0.5]))
    refuses("three arrays of one length", cell, on, extra=(cell, on, [1, 2]))
    refuses("three arrays of one length", cell, on, extra=(cell, on, [1], [1]))
    refuses("three arrays of one length", cell, on, extra=(cell, on))
    # A number that does not fit is not changed to another number: 2**64 - 1 is not -1.
    most = np.array([2**64 - 1], dtype=np.uint64)
    refuses("extra edges must fit into 64 bits", cell, on, extra=(cell, on, most))
    refuses("pairs already", cell + 1, on, start=fine.paired(model, cell, on))
    # A weight of the model with a fraction is not cut, and a weight to a pair must leave
    # room for the unit.
    mine = np.flatnonzero(model.gx_target == cell[0])[:1]
    weight = model.gx_weight.astype(float)
    weight[mine] += 0.75
    refuses("edges of the model must be whole", cell, on, start=dataclasses.replace(
        model, gx_weight=weight))
    # A weight of the model of more than 32 bits: its product with the unit, or its
    # opposite, can be another number. -2**31 fits, and 2**31 and -2**63 do not.
    for number, fits in ((-(2**31), True), (2**31 - 1, True), (2**31, False), (-(2**63), False)):
        weight = model.gx_weight.astype(np.int64)
        weight[mine] = number
        large = dataclasses.replace(model, gx_weight=weight)
        if fits:
            changed = fine.paired(large, cell, on, 2)
            assert edges(changed, GX, cell[0], "to")[model.gx_source[mine][0]] == 2 * number
        else:
            refuses("does not fit into 32 bits", cell, on, start=large)
            refuses("does not fit into 32 bits", cell + 1, on, start=large)
    gate = model.gy_weight.astype(np.int64)
    gate[0] = -(2**63)
    refuses("does not fit into 32 bits", cell, on, start=dataclasses.replace(
        model, gy_weight=gate))
    # The shape of `on`: one neuron, or one for each neuron of the pairs.
    two = model.groups["sudoku.naked"].ravel()[:2]
    assert fine.paired(model, two, np.repeat(on, 2)).count == model.count + 2
    refuses("broadcast", two, np.repeat(on, 3))


def test_a_pair_copies_each_edge_of_its_neuron(model):
    """One neuron of `elim` as a pair, with the unit 512: the edges to the new neuron are
    those to the old one with one threshold less, each reader has the opposite weight from
    it, and it has the same gate and the same synapses."""
    unit = UNIT
    low = model.groups["sudoku.elim"].ravel()[5:6]
    on = model.groups["sudoku.on"]
    changed = fine.paired(model, low, on, unit)
    over = changed.over[0]
    assert changed.count == model.count + 1 and changed.drive.shape == (changed.count,)
    assert changed.encoder.shape[1] == changed.count and not changed.encoder[:, over].any()

    before = edges(model, GX, low[0], "to")
    after_low, after_over = (edges(changed, GX, neuron, "to") for neuron in (low[0], over))
    threshold = int(on.ravel()[0])
    scaled = {source: weight * unit for source, weight in before.items()}
    assert after_low == scaled | {threshold: scaled[threshold] + 1 - CUT}
    assert after_over == scaled | {threshold: scaled[threshold] - CUT}
    assert edges(changed, GX, low[0], "from") == edges(model, GX, low[0], "from") != {}
    readers = edges(model, GX, low[0], "from")
    assert edges(changed, GX, over, "from") == {one: -weight for one, weight in readers.items()}
    # The gate of this neuron reads its own value, with the weight -1. So the gate of each
    # of the two reads the value of both, with opposite weights.
    gate = edges(model, GY, low[0], "to")
    assert gate[low[0]] == -1 and len(gate) > 1
    assert edges(changed, GY, low[0], "to") == edges(changed, GY, over, "to") == gate | {over: 1}
    gates = edges(model, GY, low[0], "from")
    assert edges(changed, GY, low[0], "from") == gates | {over: gates[low[0]]}
    opposite = {reader: -weight for reader, weight in gates.items()}
    assert edges(changed, GY, over, "from") == opposite | {over: -gates[low[0]]}
    keys = [
        set(one.gs_key[one.gs_value == neuron].tolist())
        for one, neuron in ((model, low[0]), (changed, low[0]), (changed, over))
    ]
    assert keys[0] == keys[1] == keys[2] != set()
    assert changed.groups.keys() == model.groups.keys()
    # Weights of a small kind of number: the product with the unit is not cut. A weight of
    # 1000 times 512 does not fit into 16 bits.
    assert np.abs(model.gx_weight).max() < 2**15 and max(before.values()) * unit >= 2**15
    small = dataclasses.replace(model, gx_weight=model.gx_weight.astype(np.int16))
    again = fine.paired(small, low, on, unit)
    for name in GX:
        assert np.array_equal(getattr(again, name), getattr(changed, name))


def test_an_edge_between_two_pairs_and_an_extra_edge(model):
    """`can_move` of the maze reads `move`. With both as pairs, each of the two neurons of
    `can_move` reads the two neurons of `move`, with opposite weights. An extra edge between
    them, an error of a weight, goes the same way."""
    reader = model.groups["maze.can_move"].ravel()[:1]
    mine = model.gx_target == reader[0]
    moves = np.intersect1d(model.gx_source[mine], model.groups["maze.move"])
    source = moves[:1]
    weight = edges(model, GX, reader[0], "to")[source[0]]
    on = model.groups["maze.on"]
    both = np.concatenate([source, reader])
    assert weight == 1
    for extra, expected in ((None, UNIT), ((reader, source, [-2]), UNIT - 2)):
        changed = fine.paired(model, both, on, UNIT, extra)
        low = dict(zip(changed.low.tolist(), changed.over.tolist(), strict=True))
        for target in (reader[0], low[reader[0]]):
            into = edges(changed, GX, target, "to")
            assert into[source[0]] == expected and into[low[source[0]]] == -expected


def test_the_errors_of_the_weights_of_a_neuron_add_up_to_their_size(model):
    block = trained.block_of("sudoku", "kinds")
    largest = np.random.default_rng(3).integers(1, 4, size=32)
    # 10 is small for the number of the sources: most of the errors are 0 then.
    for size in (10, 153, 100_000):
        rng = np.random.default_rng(4)
        targets, sources, table = fine.weight_errors(model, "sudoku", block, size, rng, largest)
        for one, two in zip((targets, sources), trained.neurons(model, "sudoku", block)):
            assert np.array_equal(one, two)
        assert table.shape == (len(targets), 32) and table.dtype == np.int64
        # The state with the largest sum: each source with an error above 0 at its largest
        # output and each other source at 0. And the same for the smallest sum.
        above = np.maximum(table, 0) @ largest
        below = np.maximum(-table, 0) @ largest
        for one in (above, below):
            assert (one <= size).all() and (one > size - largest.max()).all()
        values = np.random.default_rng(5).integers(0, largest + 1, size=(200, len(sources)))
        wrong = values @ table.T
        assert (wrong <= above).all() and (wrong >= -below).all()
        if size == 10:
            assert set(np.unique(table).tolist()) <= {-2, -1, 0, 1, 2}
            assert (table == 0).mean() > 0.5
        # One half of the sources of each neuron on each side: 16 of 32. A small error of a
        # source can be 0.
        for side in (table > 0, table < 0):
            assert (side.sum(axis=1) <= 16).all()
            if size > 10:
                assert side.any(axis=1).all()
            if size == 100_000:
                assert (side.sum(axis=1) == 16).all()
        edges_of = fine.extra_edges([(targets, sources, table), (targets[:2], sources, table[:2])])
        assert len(edges_of[0]) == (table != 0).sum() + (table[:2] != 0).sum()
        place = int(np.flatnonzero(table[1])[0])
        mine = (edges_of[0] == targets[1]) & (edges_of[1] == sources[place])
        assert edges_of[2][mine].tolist() == [table[1, place]] * 2
    # A largest output of 0 counts as 1, and one number is for each source.
    plain = fine.weight_errors(model, "sudoku", block, 153, np.random.default_rng(4), 0)[2]
    assert np.abs(plain).sum() == 2 * 153 * len(targets)
    # A neuron with no source on one side has no error on this side.
    ones = np.ones((2, 3), dtype=np.int64)
    assert not fine._spread(np.zeros((2, 3)), ones, 230).any()
    weights = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 2.0]])
    assert fine._spread(weights, ones * [[2], [1]], 7).tolist() == [[3, 0, 0], [2, 2, 3]]


@pytest.mark.parametrize("wipe", [False, True])
def test_the_error_that_a_sum_reaches_is_that_of_the_reference_rounds(
    model, first, wipe, monkeypatch
):
    """`reached` against the reference rounds of `kernel.py`: the sum of each neuron of a
    pair in the model with the errors, less its sum in the model without them, for the
    outputs that each round reads. With the test of the memory, the outputs of some rounds
    are set to 0 before a round reads them, by the rule of the C kernel."""
    task, unit, size = "sat", UNIT, 230
    lines = texts_of(task, 12)
    read = model.groups[fine.READ[task]]
    base = fine.trace(first, lines, read, ROUNDS, wipe)
    groups = fine.learned_groups(task)
    neurons = fine.group_neurons(model, task, groups)
    on = model.groups[f"{task}.on"]
    rng = np.random.default_rng(8)
    parts = [
        fine.weight_errors(model, task, block, size, rng, base.largest[sources])
        for block in trained.BLOCKS[task]
        for sources in [trained.neurons(model, task, block)[1]]
    ]
    plain = fine.paired(model, neurons, on, unit)
    wrong = fine.paired(model, neurons, on, unit, fine.extra_edges(parts))
    second = fine.Kernel(wrong)
    assert kinds_of(fine.compare(base, second, lines, read, wipe)) == {"same": 12}
    found = fine.reached(second, lines, base.runs.rounds, parts, wipe)
    assert found.shape == (len(parts), 3) and found.dtype == np.int64
    # The limit of `weight_errors` holds, and the largest error of all blocks is near it.
    assert (found[:, 1:] <= size).all() and found[:, 1:].max() > 0.9 * size
    assert (found[:, 1:].max(axis=1) > 0).all()

    def sums(one, y):
        return np.bincount(one.gx_target, one.gx_weight * y[one.gx_source], one.count)

    quiet = int(model.groups["quiet"].ravel()[0])
    expected = np.zeros((len(parts), 3), dtype=np.int64)
    wipes = 0
    for line, rounds in zip(lines, base.runs.rounds.tolist(), strict=True):
        state = kernel.sparse_start(wrong, shared.tokens_of(line))
        was_active, starts = False, 0
        for _ in range(rounds):
            state = kernel.sparse_step(wrong, state)
            is_active = bool(state.y[quiet] > 0)
            if wipe and is_active and not was_active:
                starts += 1
                if starts & 1:
                    state = dataclasses.replace(state, y=np.zeros_like(state.y))
                    is_active = False
                    wipes += 1
            was_active = is_active
            # The next round reads this y.
            error = (sums(wrong, state.y) - sums(plain, state.y))[: model.count]
            y = state.y[: model.count].copy()
            y[wrong.low] -= state.y[wrong.over]
            for place, (targets, sources, _) in enumerate(parts):
                numbers = (y[sources].sum(), error[targets].max(), -error[targets].min())
                expected[place] = np.maximum(expected[place], numbers)
    assert np.array_equal(found, expected)
    assert wipes == (base.runs.wipes.sum() if wipe else 0) and (wipes > 0) == wipe
    # The same with a few rounds at one time: a run has many parts then.
    assert base.runs.rounds.min() > 30
    monkeypatch.setattr(fine, "_ROUNDS_AT_ONCE", 7)
    assert np.array_equal(fine.reached(second, lines, base.runs.rounds, parts, wipe), found)
    # The sums of the outputs alone, with no table of errors.
    alone = [(*part[:2], None) for part in parts]
    alone = fine.reached(second, lines, base.runs.rounds, alone, wipe)
    assert np.array_equal(alone[:, 0], found[:, 0]) and not alone[:, 1:].any()
    # A run that is left out, and a model with pairs with the plain kernel.
    assert not fine.reached(second, lines, np.zeros(12, dtype=np.int64), parts, wipe).any()
    with pytest.raises(TypeError, match="needs the `Kernel`"):
        fine.reached(fast.FastKernel(wrong), lines, base.runs.rounds, parts, wipe)
    # Errors that are too large for an exact sum are refused: 2**52 times an output of 1.
    large = [(part[0], part[1], part[2] * 2**44) for part in parts]
    with pytest.raises(OverflowError, match="too large for an exact number"):
        fine.reached(second, lines, base.runs.rounds, large, wipe)


def test_the_rounds_that_the_test_of_the_memory_sets_to_0(model, first, monkeypatch):
    """The rule of the C kernel: the outputs are set to 0 after each round in which the
    neuron `quiet` starts to have an output, but not two times in a row."""
    lines = np.array(
        [[3, 0, 1], [3, 1, 5], [4, 0, 1], [5, 0, 1], [9, 0, 1], [10, 0, 1], [12, 0, 1]]
    )
    # Round 3 is a start: set to 0. Round 4 is the next start: not two times in a row. Round
    # 5 goes on. Round 9 is the third start: set to 0. Round 10 is the fourth start, and
    # round 12 the fifth.
    assert fine._unread(lines, 0).tolist() == [3, 9, 12]
    assert fine._unread(lines[:0], 0).tolist() == []
    # In the runs of the model, the number of these rounds is the number that the kernel gives.
    texts = texts_of("maze", 6)
    runs = shared.run(first, texts, model.groups["maze.path"], ROUNDS, wipe=True)
    quiet = model.groups["quiet"]
    for text, rounds, wipes in zip(texts, runs.rounds.tolist(), runs.wipes.tolist(), strict=True):
        fired = first.firings(shared.tokens_of(text), rounds, quiet, wipe=quiet)
        assert len(fine._unread(fired, 0)) == wipes > 0
    # A source that is the neuron `quiet` itself: its place in the lines is found.
    parts = [(quiet.ravel()[:1], np.append(model.groups["maze.move"].ravel(), quiet), None)]
    assert fine.reached(first, texts, runs.rounds, parts, wipe=True)[0, 0] > 0
    # `reached` leaves out the rounds that `_unread` names: with each round, nothing is left.
    monkeypatch.setattr(fine, "_unread", lambda lines, place: np.unique(lines[:, 0]))
    assert fine.reached(first, texts, runs.rounds, parts, wipe=True)[0, 0] == 0
    assert fine.reached(first, texts, runs.rounds, parts)[0, 0] > 0


def test_errors_for_some_problems_are_larger_on_another_problem(model, first, scripts):
    """The errors of the weights have the size for the largest outputs of the runs of some
    problems. `force` of the formulas counts clauses: it gives 3 at most in these runs. A
    formula with the clause "not 2" eight times gives 8, and the sum of a neuron that reads
    `force` is wrong by more than one half then: the run is another one."""
    script = scripts["errors"]
    task, unit, share = "sat", UNIT, 0.45
    lines = texts_of(task, 300)
    read = model.groups[fine.READ[task]]
    base = fine.trace(first, lines, read, ROUNDS)
    force = model.groups["sat.force"].ravel()
    assert base.largest[force].max() == 3
    groups = fine.learned_groups(task)
    rng = np.random.default_rng([fine.SEED, unit, int(1000 * share)])
    size = int(share * unit)
    extra, parts = script.errors(model, task, groups, size, "random weights", rng, base.largest)
    second = fine.Kernel(fine.paired(
        model, fine.group_neurons(model, task, groups), model.groups["sat.on"], unit, extra))
    assert kinds_of(fine.compare(base, second, lines, read)) == {"same": 300}
    assert fine.reached(second, lines, base.runs.rounds, parts)[:, 1:].max() <= size
    for count, same in ((2, True), (8, False)):
        other = [shared.formula_text([[-2]] * count)]
        new = fine.trace(first, other, read, ROUNDS)
        assert new.largest[force].max() == count
        result = fine.compare(new, second, other, read)
        assert kinds_of(result) == ({"same": 1} if same else {"neurons": 1})
        found = fine.reached(second, other, new.runs.rounds, parts)[:, 1:].max(axis=1)
        most = found.max()
        assert (most <= size) == same and (most < unit / 2) == same
        if not same:
            # The part `writes` is the last one. The text of the experiment has this number.
            assert trained.BLOCKS[task][-1].name == "writes"
            assert found.argmax() == len(found) - 1 and f"{most / unit:.2f}" == "0.70"
    # The same with the pairs of the set "border": a formula with an answer, "not 5" six
    # times and "4 or 5". The model with the errors says that it has no answer.
    groups = fine.learned_groups(task, inner_too=False)
    rng = np.random.default_rng([fine.SEED, unit, int(1000 * share)])
    extra, parts = script.errors(model, task, groups, size, "random weights", rng, base.largest)
    second = fine.Kernel(fine.paired(
        model, fine.group_neurons(model, task, groups), model.groups["sat.on"], unit, extra))
    assert kinds_of(fine.compare(base, second, lines, read)) == {"same": 300}
    other = [shared.formula_text([[-5]] * 6 + [[4, 5]])]
    hand, wrong = (shared.run(one, other, read, ROUNDS) for one in (first, second))
    assert hand.active[0, -2:].tolist() == [True, False] and hand.rounds[0] == 159
    assert wrong.active[0, -2:].tolist() == [False, True] and wrong.rounds[0] == 117


def test_a_small_limit_gives_a_few_errors_of_one_step(model, first, scripts):
    """The case of the text of the experiment: the unit 512 and the limit 0.02, which is 10
    steps, for the part `writes` of the small Sudoku with its 512 sources."""
    task = "sudoku"
    lines = texts_of(task, 300)
    base = fine.trace(first, lines, model.groups[fine.READ[task]], ROUNDS)
    groups = fine.learned_groups(task)
    rng = np.random.default_rng([fine.SEED, UNIT, 20])
    size = int(0.02 * UNIT)
    parts = scripts["errors"].errors(
        model, task, groups, size, "random weights", rng, base.largest
    )[1]
    targets, sources, table = parts[-1]
    assert size == 10 and table.shape == (128, 512)
    assert ((table == 1).sum(axis=1) == 10).all() and ((table == -1).sum(axis=1) == 10).all()
    assert ((table == 0).sum(axis=1) == 492).all()
    text = (FOLDER / "README.md").read_text()
    assert "has 10 weights\n  that are too large by one step, 10 that are too small" in text
    assert "and 492 with no\n  error." in text
    assert "the shares 0.02, 0.30, 0.45 and 0.60 are 10, 153, 230 and 307 steps." in text
    assert [int(share * UNIT) for share in (0.02, 0.30, 0.45, 0.60)] == [10, 153, 230, 307]


def test_a_run_with_the_same_neurons_and_another_end(model, first):
    """The kind `end` of `compare`: the same neurons in each round, and another number of
    guesses at the end."""
    lines = texts_of("maze", 6)
    read = model.groups[fine.READ["maze"]]
    base = fine.trace(first, lines, read, ROUNDS)
    assert kinds_of(fine.compare(base, fine.Kernel(model), lines, read)) == {"same": 6}
    watched = base.runs.watched.copy()
    watched[2:4, 0] += 1
    other = dataclasses.replace(base, runs=dataclasses.replace(base.runs, watched=watched))
    result = fine.compare(other, fine.Kernel(model), lines, read)
    assert kinds_of(result) == {"end": 2, "same": 4}
    assert fine.verdict(result) == "4 of 6 runs the same (2 with the same neurons and another end)"
    rounds = base.runs.rounds.copy()
    rounds[0] -= 1
    other = dataclasses.replace(base, runs=dataclasses.replace(base.runs, rounds=rounds))
    # One round less for the first run: the model does not stop by this limit, and the
    # outputs of the rounds up to it are no longer those of the whole run.
    assert kinds_of(fine.compare(other, fine.Kernel(model), lines, read)) == {
        "neurons": 1,
        "same": 5,
    }


def test_the_errors_of_a_sum_are_edges_from_the_threshold_neuron():
    neurons, on = np.array([7, 9, 11]), np.array([3])
    assert [part.tolist() for part in fine.bias_errors(neurons, on, 5, -1)] == [
        [7, 9, 11],
        [3, 3, 3],
        [-5, -5, -5],
    ]
    assert fine.bias_errors(neurons, on, 5, np.array([1, -1, 1]))[2].tolist() == [5, -5, 5]


def test_the_made_up_puzzles_of_16_cells(model, first):
    lines = texts_of("sudoku", 80)
    runs = shared.run(first, lines, model.groups["sudoku.answer"], ROUNDS)
    done, failed = runs.active[:, -2], runs.active[:, -1]
    assert (runs.rounds > 0).all() and (done ^ failed).all()
    assert done.sum() >= 40 and failed.sum() >= 10 and runs.watched[:, 0].sum() >= 40
    # One puzzle of four is a puzzle of `trained.problems` with no change, and one has a
    # quarter of its clues.
    drawn = trained.problems("sudoku", SIZE, 80, fine.SEED)
    same = [lines[k] == shared.sudoku_text(drawn[k]) for k in range(8)]
    assert same == [True, False, False, False] * 2
    clues = [shared.sudoku_text(np.where(np.arange(16) < count, 1, 0)) for count in range(17)]
    given = [clues.index(shared.sudoku_text(np.sort(drawn[k] > 0)[::-1])) for k in (0, 1)]
    assert [sum(a != b for a, b in zip(lines[k], clues[0], strict=True)) for k in (0, 1)] == [
        given[0],
        given[1] // 4,
    ]
    text = fine.summary(lines, runs)
    assert text.startswith(f"80 problems ({len(set(lines))} different), 80 runs stopped, ")
    back = int((runs.watched[:, 1] > 0).sum())
    assert text.endswith(f" steps back in {back} runs (0 of them with no answer)")


def test_a_puzzle_with_a_clue_in_each_cell_gets_no_digit(monkeypatch):
    """The second and the third kind of the made-up puzzles get one more digit in an empty
    cell. A drawn puzzle can have a clue in each cell: it then stays as it is."""
    size = inner.SMALL_SIZES
    drawn = trained.problems("sudoku", size, 8, 3)
    before = fine.texts("sudoku", size, 8, 3)

    def clues_of(line):
        return sum(word != "." for word in line.split())

    # The four kinds: the puzzle, fewer clues, one clue more, and both changes.
    for number, line in enumerate(before):
        clues = clues_of(shared.sudoku_text(np.array(drawn[number])))
        kept = clues // 4
        assert clues_of(line) == (clues, kept, clues + 1, kept + 1)[number % 4]
    assert before[0] == shared.sudoku_text(np.array(drawn[0]))
    # A full grid in the place of the puzzle 2, which gets one more digit.
    grid = np.array([1, 2, 3, 4, 3, 4, 1, 2, 2, 1, 4, 3, 4, 3, 2, 1], dtype=np.uint8)
    assert search.search(grid, 2)[0] is not None and len(np.asarray(drawn[2])) == 16
    full = [grid if number == 2 else clues for number, clues in enumerate(drawn)]
    monkeypatch.setattr(trained, "problems", lambda *some: [np.array(one) for one in full])
    after = fine.texts("sudoku", size, 8, 3)
    assert after[2] == shared.sudoku_text(grid)
    # The puzzles before it are the same. The full grid takes no random number.
    assert after[:2] == before[:2] and len(after) == 8
    # A puzzle with one empty cell gets its digit there.
    one = grid.copy()
    one[5] = 0
    full[2] = one
    words = fine.texts("sudoku", size, 8, 3)[2].split()
    assert shared.sudoku_text(one).split()[5] == "." and words[5] in "1234"
    assert [word for place, word in enumerate(words) if place != 5] == [
        str(digit) for place, digit in enumerate(grid) if place != 5
    ]


def test_the_puzzle_with_no_answer_and_its_forms(full):
    """The fifth kind of the puzzles of 81 cells: the search takes back many guesses before
    it finds that there is no solution, with pairs too."""
    model, first = full
    hard = np.array([int(digit) for digit in fine.NO_ANSWER], dtype=np.uint8)
    assert search.search(hard, 3)[0] is None
    size = fine.SIZES["full"][0]
    lines = fine.texts("sudoku", size, 15, fine.SEED)
    forms = [lines[k] for k in (4, 9, 14)]
    assert len(set(forms)) == 3 and shared.sudoku_text(hard) not in forms
    lines = [shared.sudoku_text(hard), *lines]
    read = model.groups["sudoku.answer"]
    base = fine.trace(first, lines, read, fine.ROUNDS["full"])
    runs = base.runs
    assert (runs.rounds[0], *runs.watched[0]) == (3573, 58, 58) and runs.active[0, -1]
    for number in (5, 10, 15):
        assert runs.active[number, -1] and runs.watched[number, 1] >= 20
    assert "steps back in" in fine.summary(lines, runs)
    every = fine.learned_groups("sudoku", counts=True)
    neurons = fine.group_neurons(model, "sudoku", every)
    start = fine.open_from_one_count(model)
    on = model.groups["sudoku.on"]
    extra = fine.bias_errors(neurons, on, CUT - 1, 1)
    second = fine.Kernel(fine.paired(start, neurons, on, UNIT, extra))
    assert kinds_of(fine.compare(base, second, lines, read)) == {"same": 16}
    # A form of a puzzle has a solution if and only if the puzzle has one.
    solved = search.search(trained.problems("sudoku", size, 1, 5)[0], 3)[0]
    assert solved is not None
    rng = np.random.default_rng(6)
    for _ in range(3):
        form = fine._shuffled(solved, 3, rng).reshape(9, 9)
        boxes = form.reshape(3, 3, 3, 3).swapaxes(1, 2).reshape(9, 9)
        for unit in (form, form.T, boxes):
            assert (np.sort(unit, axis=1) == np.arange(1, 10)).all()
        assert not np.array_equal(form.ravel(), solved)
    # One clue goes to other cells and gets other digits, and it stays one clue.
    one = np.zeros(81, dtype=np.uint8)
    one[0] = 5
    forms = [fine._shuffled(one, 3, rng) for _ in range(40)]
    assert all((form > 0).sum() == 1 for form in forms)
    assert len({int(form.argmax()) for form in forms}) > 3
    assert len({int(form.max()) for form in forms}) > 3


def parts_of(lines):
    """The lines of an output of a script, in parts: for each line of a task, the task,
    whether each output is set to 0 at each rest, the line, and the lines below it."""
    parts = []
    for line in lines:
        head = line.split(": ")[0]
        if head.split(",")[0] in trained.TASKS and " problems (" in line:
            parts.append((head.split(",")[0], "at each rest" in head, line, []))
        elif parts:
            parts[-1][3].append(line)
    return parts


def pairs_lines(lines):
    """The result of each line "as pairs" of the script of the list, by the name above it."""
    found, name = {}, None
    for line in lines:
        if line.startswith("  ") and not line.startswith("    "):
            name = line.strip().split(" (block ")[0]
        elif line.startswith("    as pairs: "):
            assert name not in found
            found[name] = line.removeprefix("    as pairs: ")
    return found


def test_the_script_of_the_list(scripts, monkeypatch, capsys):
    wipes = []
    compare = fine.compare

    def watched(first, second, texts, read, wipe=False):
        wipes.append(wipe)
        return compare(first, second, texts, read, wipe)

    monkeypatch.setattr(fine, "compare", watched)
    lines = run(scripts["outputs"], monkeypatch, capsys, "size=small", "problems=24", "tasks=sat")
    assert lines[0].startswith("size small: Sizes(order=2, rows=3, columns=4, variables=5")
    parts = parts_of(lines)
    assert [(task, wipe) for task, wipe, _, _ in parts] == [("sat", False), ("sat", True)]
    assert parts[0][2].startswith("sat: 24 problems (22 different), 24 runs stopped, ")
    names = [group for block in trained.BLOCKS["sat"] for group in block.targets]
    for _, wipe, _, below in parts:
        found = pairs_lines(below)
        assert list(found) == [*names, "false and trail together", "each group at once"]
        for name, text in found.items():
            alone = name in ("false", "trail")
            assert text.startswith("24 of 24 runs the same | ") != alone, name
        assert found["false and trail together"].endswith(
            "| largest output 1 | other numbers in: activity, sat.false, sat.trail,"
            " sat.unfalse, sat.untrail"
        )
        # The gate of `force` is a count: its largest output is above 1, with the pairs too.
        assert "  force (block force, a sum with other inputs): largest output 2" in below
        assert found["force"].endswith("| largest output 2 | other numbers in: -")
        assert sum("edges to: " in line for line in below) == (0 if wipe else len(names))
    place = lines.index("  force (block force, a sum with other inputs): largest output 2")
    assert lines[place + 1] == (
        "    edges to: false, trail | gates of: - | keys of its synapses: - | its gate: reads seen"
        " | read outside the model by: -"
    )
    assert wipes == [False] * 10 + [True] * 10
    assert "IT IS THE KEY" not in "\n".join(lines)
    with pytest.raises(SystemExit, match="usage"):
        run(scripts["outputs"], monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="usage"):
        run(scripts["outputs"], monkeypatch, capsys, "tasks=chess")


def test_the_script_of_the_list_has_the_counts_and_the_reader_outside(scripts, monkeypatch, capsys):
    script = scripts["outputs"]
    lines = run(script, monkeypatch, capsys, "size=small", "problems=8", "tasks=sudoku,maze")
    parts = parts_of(lines)
    found = pairs_lines(parts[0][3])
    last = [
        "each group but the two counts at once",
        "three_up and open together",
        "each group at once, with open from one count",
    ]
    assert list(found)[-3:] == last
    assert all(found[name].startswith("8 of 8 runs the same") for name in last)
    assert found["two_up"].startswith("0 of 8 runs the same (")
    assert list(pairs_lines(parts[2][3]))[-1] == "each group at once"
    outside = [line for line in lines if "read outside the model by: s" in line]
    assert len(outside) == 1 and outside[0].endswith("by: shared.maze_events")
    assert lines[lines.index(outside[0]) - 1].startswith("  step (block enters")


def reached_of(line):
    """The largest error of a sum of each block in a line of the script of the errors, as a
    share of the unit, by the name of the block."""
    words = line.split(" | largest error of a sum, by block: ")[1].split(", ")
    return {word.split(" ")[0]: float(word.split(" ")[1]) for word in words}


def test_the_script_of_the_errors_runs_each_case(scripts, monkeypatch, capsys):
    script = scripts["errors"]
    monkeypatch.setattr(script, "UNITS", (UNIT,))
    monkeypatch.setattr(script, "SHARES", (0.45,))
    # What goes into each model, and what the script measures of it.
    built, measured = [], []
    paired, reached = fine.paired, fine.reached

    def watched_pairs(model, neurons, on, unit=1, extra=None):
        changed = paired(model, neurons, on, unit, extra)
        built.append((model, changed, neurons, unit, extra))
        return changed

    def watched_sums(second, texts, rounds, parts, wipe=False):
        measured.append((second.model, parts))
        return reached(second, texts, rounds, parts, wipe)

    monkeypatch.setattr(fine, "paired", watched_pairs)
    monkeypatch.setattr(fine, "reached", watched_sums)
    lines = run(script, monkeypatch, capsys, "size=small", "problems=16")
    monkeypatch.undo()
    # 14 sets, each with 8 models: 2 with no error, 5 with an error for each sum and 1 with
    # errors of the weights.
    assert len(built) == 14 * 8 and len(measured) == 14 * 2
    sizes = [None if extra is None else sorted(set(np.abs(extra[2]).tolist()))
             for _, _, _, _, extra in built]
    assert sizes[:8] == [None, None, [230], [230], [230]] + [sizes[5]] + [[307], [307]]
    assert sizes[5][0] >= 1 and sizes[5][-1] <= 230 and len(sizes[5]) > 3
    for number in range(14):
        # An error for each sum: an edge from the neuron `on` to each pair, of the size of
        # the case, in the model that runs.
        start, changed, neurons, unit, extra = built[8 * number + 2]
        task = next(name for name in trained.TASKS if neurons[0] in fine.group_neurons(
            start, name, fine.learned_groups(name, counts=True)))
        on = int(start.groups[f"{task}.on"].ravel()[0])
        assert np.array_equal(extra[0], neurons) and (extra[1] == on).all()
        for neuron in neurons[:: max(1, len(neurons) // 7)]:
            before = edges(start, GX, neuron, "to").get(on, 0)
            assert edges(changed, GX, neuron, "to")[on] == UNIT * before + 230 + 1 - CUT
        # The errors of the weights: the model that runs has the edges of the tables that
        # the script measures, and the measurement is of this model.
        start, changed, neurons, unit, extra = built[8 * number + 5]
        model_of, parts = measured[2 * number + 1]
        assert model_of is changed and measured[2 * number][0] is built[8 * number][1]
        again = fine.extra_edges(parts)
        for one, two in zip(extra, again, strict=True):
            assert np.array_equal(one, two)
        targets, sources, table = parts[-1]
        row, column = (int(place[0]) for place in np.nonzero(table))
        mine = edges(changed, GX, targets[row], "to")
        before = edges(start, GX, targets[row], "to").get(int(sources[column]), 0)
        if sources[column] not in neurons and sources[column] != on:
            assert mine[int(sources[column])] == UNIT * before + table[row, column]
        # A weight that the hand-written rule does not have is there too.
        new = (table != 0) & ~np.isin(
            targets[:, None] * start.count + sources[None, :],
            start.gx_target * start.count + start.gx_source,
        )
        assert new.any()
    parts = parts_of(lines)
    assert [(task, wipe) for task, wipe, _, _ in parts] == [
        (task, wipe) for task in trained.TASKS for wipe in (False, True)
    ]
    assert parts[2][2].startswith("maze: 16 problems (16 different), 16 runs stopped, ")
    heads = (
        "unit 1, no error",
        "unit 512, no error",
        "unit 512, error 0.45, too large",
        "unit 512, error 0.45, too small",
        "unit 512, error 0.45, random signs",
        "unit 512, error 0.45, random weights",
        "unit 512, error 0.60, too large, must change runs",
        "unit 512, error 0.60, too small, must change runs",
    )
    border = {
        "sudoku": "border: 258 pairs, the groups naked, sound, branch, can_branch, elim, trail",
        "maze": "border: 26 pairs, the groups can_move, arrived, visit, step",
        "sat": "border: 37 pairs, the groups force, sound, pick, can_branch, false, trail",
    }
    writers = {
        "sudoku": "activity, sudoku.elim, sudoku.trail",
        "maze": "-",
        "sat": "activity, sat.false, sat.trail, sat.unfalse, sat.untrail",
    }
    counts = ", sudoku.three_up, sudoku.trail, sudoku.two_up"
    for task, _, _, below in parts:
        sets = [line.strip() for line in below if " pairs, the groups " in line]
        assert sets[0] == border[task]
        expected = script.SETS if task == "sudoku" else script.SETS[:2]
        assert tuple(line.split(":")[0] for line in sets) == expected
        if task == "sudoku":
            assert sets[2].startswith("each and the counts: 770 pairs, the groups ")
            assert "two_up, three_up" in sets[2] and "two_up" not in sets[1]
        cases = [line.strip() for line in below if line.startswith("    unit ")]
        assert [line.split(": ")[0] for line in cases] == list(heads) * len(sets)
        blocks = [
            [block.name for block in script.blocks_of(task, line.split("groups ")[1].split(", "))]
            for line in sets
        ]
        assert [len(names) for names in blocks][:2] == {
            "sudoku": [5, 11],
            "maze": [3, 5],
            "sat": [5, 7],
        }[task]
        for number, line in enumerate(cases):
            names = blocks[number // len(heads)]
            if "must change runs" in line:
                assert line.endswith(": 0 of 16 runs the same (16 with other neurons)")
            elif "random weights" in line:
                # The errors of the weights are there: the sum of a neuron of each block is
                # wrong in a run, by the share at most, and one sum by a tenth of a unit.
                assert ": 16 of 16 runs the same | largest error of a sum, by block: " in line
                shares = reached_of(line)
                assert list(shares) == names
                assert 0 < min(shares.values()) and 0.1 < max(shares.values()) <= 0.45
            else:
                assert line.endswith(": 16 of 16 runs the same")
        sums = [line.strip() for line in below if "largest sum of the outputs" in line]
        assert len(sums) == len(sets)
        for line, names in zip(sums, blocks, strict=True):
            words = line.split("in a round: ")[1].split(", ")
            assert [word.split(" ")[0] for word in words] == names
            assert all(int(word.split(" ")[1]) >= 1 for word in words)
        assert below[below.index("    " + sums[0]) - 1].startswith("    unit 1, no error: ")
        other = [line.strip() for line in below if "other numbers in a same run" in line]
        ends = [writers[task]] * 2 + [writers[task].replace(", sudoku.trail", counts)]
        assert other == [
            f"other numbers in a same run of these cases: {end}" for end in ends[: len(sets)]
        ]
    # The sum of the outputs that the block `can_branch` of the Sudoku reads: one cell is
    # the cell of the guess.
    assert "can_branch 1," in "\n".join(parts[0][3])
    with pytest.raises(SystemExit, match="usage"):
        run(script, monkeypatch, capsys, "problems=0")


def test_the_script_of_the_errors_says_an_error_above_the_share(scripts, monkeypatch, capsys):
    """The outputs of some sources are larger than the script takes them to be: `force` of
    the formulas gives 2 and the script takes 1. The errors of its weights are too large
    then, and the line of a case with such an error says so."""
    script = scripts["errors"]
    monkeypatch.setattr(script, "UNITS", (UNIT,))
    monkeypatch.setattr(script, "SHARES", (0.45,))
    errors = script.errors

    def smaller(model, task, groups, size, kind, rng, largest):
        return errors(model, task, groups, size, kind, rng, np.minimum(largest, 0))

    monkeypatch.setattr(script, "errors", smaller)
    lines = run(script, monkeypatch, capsys, "size=small", "problems=16", "tasks=sat")
    cases = [line for line in lines if "random weights: " in line]
    assert len(cases) == 4
    said = [line.endswith(" | AN ERROR OF A SUM IS ABOVE THE SHARE") for line in cases]
    assert any(said)
    for line, one in zip(cases, said, strict=True):
        # A case with no such error has the errors of its blocks, as it has them without
        # the change.
        assert one or max(reached_of(line).values()) <= 0.45


TASK_NAMES = {"sudoku": "Sudoku", "maze": "Maze", "sat": "Formulas"}
# The pairs of the list with runs that are not the same, and the number of the same runs of
# each at the two sizes. Each other line of the list has 300 same runs.
NOT_ALL = {
    ("sudoku", "two_up"): (0, 0),
    ("sudoku", "three_up"): (0, 0),
    ("sudoku", "two_up and three_up together"): (0, 0),
    ("sudoku", "elim"): (300, 201),
    ("sudoku", "trail"): (300, 201),
    ("sat", "false"): (290, 196),
    ("sat", "trail"): (290, 194),
}
# The groups with other numbers in the same runs of the full model, with each group as a pair.
OTHER = {
    "sudoku": "activity, sudoku.elim, sudoku.trail, sudoku.unelim, sudoku.untrail",
    "maze": "-",
    "sat": "activity, sat.false, sat.trail, sat.unfalse, sat.untrail",
}
WITH_COUNTS = (
    "activity, sudoku.elim, sudoku.three_up, sudoku.trail, sudoku.two_up, sudoku.unelim,"
    " sudoku.untrail"
)


def log_parts(name):
    """The parts of a log of the experiment (see `parts_of`), and the text of the README."""
    lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    parts = parts_of(lines)
    assert [(task, wipe) for task, wipe, _, _ in parts] == [
        (task, wipe) for task in trained.TASKS for wipe in (False, True)
    ]
    return parts, (FOLDER / "README.md").read_text()


@pytest.mark.parametrize("place, name", [(0, "small"), (1, "full")])
def test_the_text_has_the_numbers_of_the_logs_of_the_list(place, name):
    parts, text = log_parts(f"outputs_{name}")
    for task, wipe, head, below in parts:
        numbers = [int(number) for number in re.findall(r"\d+", head.split(": ", 1)[1])]
        count, different, stopped, answers, none, guesses, backs, with_back, failed = numbers
        assert count == stopped == answers + none == 300
        row = f"| {name.title()} | {TASK_NAMES[task]} | {different} | {answers} | {none} |"
        assert f"{row} {guesses:,} | {backs:,} | {with_back} | {failed} |" in text
        found = pairs_lines(below)
        groups = [group for block in trained.BLOCKS[task] for group in block.targets]
        together = [
            " and ".join(block.targets) + " together"
            for block in trained.BLOCKS[task]
            if len(block.targets) > 1
        ]
        last = ["each group at once"]
        if task == "sudoku":
            last = [
                "each group but the two counts at once",
                "three_up and open together",
                "each group at once, with open from one count",
            ]
        assert sorted(found) == sorted(groups + together + last)
        for group, line in found.items():
            same = int(line.split(" of 300 runs the same")[0])
            assert same == NOT_ALL.get((task, group), (300, 300))[place], (task, group)
            assert ("(" in line.split(" | ")[0]) == (same < 300)
        assert not any("KEY OF A SYNAPSE" in line for line in below)
        if name == "small":
            continue
        # The lines of the table of the full model, and the sentences on the numbers.
        for group, others in NOT_ALL.items():
            if group[0] == task and 0 < others[1] < 300 or group == (task, "three_up"):
                reason = found[group[1]].split("(")[1].split(")")[0]
                row = f"| {TASK_NAMES[task]} | `{group[1]}` alone | {others[1]} | {reason} |"
                assert row in text
        for group in last[:1] + last[2:]:
            wanted = WITH_COUNTS if "one count" in group else OTHER[task]
            assert found[group].endswith(f" | other numbers in: {wanted}")
        largest = {
            group: int(line.split("largest output ")[1].split(" ")[0])
            for group, line in found.items()
            if "largest output" in line
        }
        gates = {group: number for group, number in largest.items() if number != 1}
        if task == "sat":
            assert gates == {"force": 7, "false": 3, "each group at once": 7}
            assert "Its largest output is 7\nin these runs, with the pair too." in text
            assert "`false` of the formulas as a pair without\n`trail` gives up to 3." in text
        else:
            assert gates == {}
        if task == "sudoku":
            assert "  elim (block writes, a sum with other inputs): largest output 17" in below
            assert "they do, up to 17 in these runs" in text
    if name == "small":
        assert "`false` alone and `trail` alone of the formulas give 290 same runs each." in text


# The learned part of each task in the last column of the table of the kind "random weights".
ONE_PART = {"sudoku": "writes", "maze": "move", "sat": "writes"}


def numbers_of(line, mark):
    """The number of each part in a line of the script of the errors, after the words
    `mark`, by the name of the part."""
    words = line.split(mark)[1].split(", ")
    return {word.split(" ")[0]: float(word.split(" ")[1]) for word in words}


@pytest.mark.parametrize("name", ["small", "full"])
def test_the_text_has_the_numbers_of_the_logs_of_the_errors(scripts, name):
    script = scripts["errors"]
    parts, text = log_parts(f"errors_{name}")
    title = name.title()
    heads = ["unit 1, no error"]
    for unit in script.UNITS:
        heads.append(f"unit {unit}, no error")
        heads += [
            f"unit {unit}, error {share:.2f}, {kind}"
            for share in script.SHARES
            for kind in script.KINDS
        ]
        heads += [
            f"unit {unit}, error {share:.2f}, {kind}, must change runs"
            for share in script.PLANTED
            for kind in script.KINDS[:2]
        ]
    assert len(heads) == 31
    plain, first, weights, planted, sets = 0, 0, 0, 0, 0
    reached, sums, most, nothing = [], [], 0, []
    for task, wipe, head, below in parts:
        assert " 300 problems (" in head and ", 300 runs stopped, " in head
        names = [line.split(":")[0].strip() for line in below if " pairs, the groups " in line]
        assert tuple(names) == (script.SETS if fine.AMOUNTS[task] else script.SETS[:2])
        sets += len(names)
        groups = [line.split("groups ")[1].split(", ") for line in below if " groups " in line]
        blocks = [[block.name for block in script.blocks_of(task, one)] for one in groups]
        cases = [line.strip() for line in below if line.startswith("    unit ")]
        # Each case of each set is there one time, in the order of the script.
        assert [line.split(": ")[0] for line in cases] == heads * len(names)
        for number, line in enumerate(cases):
            mine = blocks[number // len(heads)]
            if "must change runs" in line:
                assert line.endswith(": 0 of 300 runs the same (300 with other neurons)")
                planted += 1
            elif "random weights" in line:
                assert ": 300 of 300 runs the same | largest error of a sum, by block: " in line
                found = numbers_of(line, "by block: ")
                share = float(line.split("error ")[1].split(",")[0])
                assert list(found) == mine and max(found.values()) <= share
                # A line has three places after the point: 0.000 is below 0.0005.
                nothing.append((task, line.split(":")[0]) if not max(found.values()) else None)
                weights += 1
            else:
                assert line.endswith(": 300 of 300 runs the same")
                plain += ", no error" in line
                first += ", no error" not in line
        lines = [line for line in below if "largest sum of the outputs" in line]
        assert len(lines) == len(names)
        for line, mine in zip(lines, blocks, strict=True):
            assert below[below.index(line) - 1].startswith("    unit 1, no error: ")
            assert list(numbers_of(line, "in a round: ")) == mine
        other = [line.split(": ")[1] for line in below if "other numbers in a same run" in line]
        assert len(other) == len(names)
        for one, which in zip(other, names, strict=True):
            allowed = WITH_COUNTS if which == script.SETS[2] else OTHER[task]
            assert set(one.split(", ")) <= set(allowed.split(", ")) | {"-"}
        if wipe:
            continue
        # The tables of the text: the last set of the task, without the test of the memory.
        last = len(heads) * (len(names) - 1)
        line = cases[last + heads.index("unit 65536, error 0.45, random weights")]
        found = numbers_of(line, "by block: ")
        reached.append(
            f"| {title} | {TASK_NAMES[task]} | {min(found.values()):.3f} "
            f"| {max(found.values()):.3f} | `{ONE_PART[task]}` {found[ONE_PART[task]]:.3f} |"
        )
        for block, number in numbers_of(lines[-1], "in a round: ").items():
            most = max(most, int(number))
            sums.append(
                f"| {TASK_NAMES[task]} | `{block}` | {int(number):,} | {number / 1024:.3f} "
                f"| {number / 131072:.6f} |"
            )
    assert (sets, plain, first, weights, planted) == (14, 42, 252, 84, 56)
    # The cases of the kind "random weights" in which the errors do almost nothing.
    nothing = [one for one in nothing if one]
    if name == "full":
        assert nothing == [("maze", "unit 65536, error 0.02, random weights")] * 2
        assert "In 2 of the 84 cases of the full model" in text
    else:
        assert nothing == []
    kinds = "too large, too small, random signs"
    for row in (
        f"| {title} | {kinds} | 0.02, 0.30, 0.45 | 252 | 252 | |",
        f"| {title} | random weights | limit 0.02, 0.30, 0.45 | 84 | 84 | |",
        f"| {title} | too large, too small | 0.60 | 56 | | 56 |",
        *reached,
    ):
        assert row in text, row
    assert len(reached) == 3
    assert "In each of these 504 cases, 252 at each size, each of the 300 runs" in text
    assert "changed no run in\n   168 cases" in text
    assert "These 42 cases for each size" in text
    assert "The three tasks have 7 sets together." in text
    if name == "full":
        for row in sums:
            assert row in text, row
        assert f"reads in one round add up to as much as {most:,}. So" in text
        assert f"can make a sum wrong by {most / 1024:.2f} of the unit in the worst case" in text
        assert f"step of 1/65,536 by {most / 131072:.3f}. This" in text
        assert most / 1024 > 0.5 > most / 131072
        # The two other numbers of the section: the set "each", and the test of the memory.
        each = [line for _, _, _, below in parts[:2] for line in below if "kinds 1215," in line]
        assert len(each) == 2 and "its largest sum is 1,215 then" in text
        assert [
            numbers_of(line, "in a round: ")["writes"]
            for _, _, _, below in parts[:2]
            for line in below
            if "largest sum of the outputs" in line
        ] == [324] * 3 + [366] * 3
        assert "the largest sum of the part `writes` of the Sudoku is 366." in text
    else:
        # The largest output of `force` in the small formulas, and the error of the test
        # `test_errors_for_some_problems_are_larger_on_another_problem`.
        assert "it gives 3 at most in the 300 small\nformulas" in text
        assert "a sum of the part `writes` is wrong by 0.70 of the\nunit" in text


def test_the_text_has_the_number_of_the_pairs_of_the_full_model(full):
    text = (FOLDER / "README.md").read_text()
    model = full[0]
    counts = [
        len(fine.group_neurons(model, task, fine.learned_groups(task, counts=True)))
        for task in trained.TASKS
    ]
    assert f"{model.count:,} neurons" in text
    assert f"it has {counts[0]:,} more for the Sudoku, {counts[1]:,}\n  more for the maze" in text
    assert f"and {counts[2]:,} more for the formulas" in text
    groups = [len(fine.learned_groups(task, counts=True)) for task in trained.TASKS]
    assert groups == [17, 6, 8] and "have 31 groups of learned neurons." in text
    assert "15 groups of the Sudoku, the 6 of the maze and the\n   8 of the formulas" in text
    assert "with all 17\n   groups of the Sudoku as pairs" in text


# ---- The weights of a training in fine steps ---------------------------------------------------


def chain_of(model, task, chain, spare=2):
    """A chain of a task with the layout of a training, the layout of the model, and the
    hand-written tables in the first places of each group of the layout of the training."""
    layout = inner.Layout(task, chain, inner.sizes_of(model, task), spare)
    narrow = layout.narrow()
    tables = {}
    for block in layout.blocks:
        wide = np.zeros(layout.shape(block), dtype=np.float32)
        lines, columns = [], []
        for name in block.targets:
            begin, (first, end) = layout.rows(block)[name][0], narrow.rows(block)[name]
            lines.append(np.arange(begin, begin + end - first))
        for name in block.sources:
            begin, (first, end) = layout.columns(block)[name][0], narrow.columns(block)[name]
            columns.append(np.arange(begin, begin + end - first))
        if block.bias:
            columns.append([wide.shape[1] - 1])
        hand = trained.hand(model, task, block)
        wide[np.ix_(np.concatenate(lines), np.concatenate(columns))] = hand
        tables[block.name] = wide
    return layout, narrow, tables


def cell_order(tables):
    """The tables of the chain of the moves of the maze with the four directions in the
    order of the cells, from the hand-written tables in the first places of each group: a
    chain that learns from mazes and their ways has this order. The option of the place j
    of a cell has the direction j of `maze.CELL_ORDER`, and its move enters the neighbor
    in this direction. The table of `move` stays: the first option of a cell is the move."""
    order = [maze.DIRECTIONS.index(way) for way in maze.CELL_ORDER]
    cells = SIZE.rows * SIZE.columns
    places = (np.arange(cells)[:, None] * 4 + np.array(order)).ravel()
    new = {name: table.copy() for name, table in tables.items()}
    new["option"][: len(places)] = tables["option"][places]
    new["enters"][:, : len(places)] = tables["enters"][:, places]
    return new


def forward(layout, tables, given, pairs=(), cut=1):
    """The sums of the neurons with a target of a chain, with whole numbers, and the
    outputs of each group: the outputs of the inner neurons are their sums where these are
    above 0. An inner neuron of a block of `pairs` gives 1 for a sum of `cut` or more and 0
    if not: the key `near` of the outputs then has the smallest distance of such a sum
    from `cut`, and the key `nears` has it for each example."""
    values, sums = dict(given), {}
    for block in layout.blocks:
        parts = [values[name] for name in block.sources]
        if block.bias:
            parts.append(np.ones((len(parts[0]), 1), dtype=np.int64))
        total = np.concatenate(parts, axis=1).astype(np.int64) @ tables[block.name].T
        if block.name in layout.inner:
            output = np.maximum(total, 0)
            if block.name in pairs:
                output = (total >= cut).astype(np.int64)
                nears = np.abs(total - cut).min(axis=1)
                values["nears"] = np.minimum(nears, values.get("nears", nears))
                values["near"] = int(values["nears"].min())
            for name, (begin, end) in layout.rows(block).items():
                values[name] = output[:, begin:end]
        else:
            sums[block.name] = total
    return sums, values


def same_graph(one, two):
    """If two models have the same edges, gates and synapses, in any order."""
    for names in (GX, GY, ("gs_value", "gs_key")):
        parts = [[np.asarray(getattr(each, name)) for name in names] for each in (one, two)]
        orders = [np.lexsort(part[:2][::-1]) for part in parts]
        for first, second in zip(*parts, strict=True):
            if not np.array_equal(first[orders[0]], second[orders[1]]):
                return False
    return one.count == two.count


def test_the_tables_of_a_training_go_to_the_model_in_fine_steps(model, first):
    """`placed` and `wire` against `paired`: the model with the hand-written inner block
    and with fractions in the weights of `writes` is the hand-written model with pairs and
    with the same fractions as extra edges."""
    task, unit = "sudoku", UNIT
    layout, narrow, tables = chain_of(model, task, inner.RULED_WRITES)
    assert [block.name for block in layout.blocks] == ["hidden", "writes"]
    assert layout.shape(layout.blocks[0]) == (640, 64) and narrow.shape(narrow.blocks[0])[0] == 320
    block = trained.block_of(task, "writes")
    hand = trained.hand(model, task, block)
    rng = np.random.default_rng(3)
    # Whole steps of the unit, and a quarter of a step more or less, which the rounding
    # takes away. Each number is exact as a float32.
    steps = rng.integers(-2, 3, hand.shape) * (rng.random(hand.shape) < 0.2)
    less = rng.integers(-1, 2, hand.shape) / (4 * unit)
    wide = layout.shape(layout.blocks[1])
    lines, columns = np.nonzero(tables["writes"] != 0)
    fractions = np.zeros(wide, dtype=np.float64)
    # The places of the hand-written table in the table of the training.
    column = np.concatenate(
        [
            np.arange(begin, begin + narrow.width[name])
            for name, (begin, _) in layout.columns(layout.blocks[1]).items()
        ]
    )
    fractions[:, column] = steps / unit + less
    tables["writes"] = (tables["writes"] + fractions).astype(np.float32)
    stored = tables["writes"][:, column].astype(np.float64)
    assert np.array_equal(stored, hand + steps / unit + less)
    # A second neuron with the input weights of the first inner neuron, in a spare place:
    # the two share the output weights of the first one, a quarter and three quarters.
    spare = layout.rows(layout.blocks[0])["hidden_row"][1] - 1
    assert not tables["hidden"][spare].any() and tables["hidden"][0].any()
    tables["hidden"][spare] = tables["hidden"][0]
    begin = layout.columns(layout.blocks[1])["hidden_row"][0]
    out = tables["writes"][:, begin].copy()
    assert out.any()
    tables["writes"][:, begin + spare] = 0.75 * out
    tables["writes"][:, begin] = 0.25 * out
    # A neuron with input weights and no output weight is not in use.
    tables["hidden"][spare - 1, :3] = 2
    found, in_use = fine.placed(layout, tables, unit)
    assert in_use == {"hidden_row+hidden_column+hidden_box": 192}
    # The same weights in the layout of the training: the second neuron has left.
    wide = fine.stepped(layout, tables, unit)
    assert {name: table.shape for name, table in wide.items()} == {
        "hidden": (640, 64),
        "writes": (128, 832),
    }
    assert not wide["writes"][:, begin + spare].any() and wide["hidden"][spare].any()
    assert np.array_equal(inner._narrow(layout, wide)[0]["writes"], found["writes"])
    assert set(found) == {"hidden", "writes"} and found["writes"].dtype == np.int64
    assert np.array_equal(found["hidden"], trained.hand(model, task, narrow.blocks[0]))
    # Each weight is rounded first, and then the two neurons become one: the weight of the
    # one neuron is the sum of the two rounded parts. This is not always the rounded sum.
    expected = hand * unit + steps
    # An inner neuron with no input weight gives 0: its output weights are left out.
    first_place = narrow.columns(narrow.blocks[1])["hidden_row"][0]
    idle = first_place + np.flatnonzero(~trained.hand(model, task, narrow.blocks[0]).any(axis=1))
    assert len(idle) == 320 - 192 and expected[:, idle].any()
    expected[:, idle] = 0
    place = first_place
    parts = [np.rint(share * out.astype(np.float64) * unit) for share in (0.25, 0.75)]
    both = (parts[0] + parts[1]).astype(np.int64)
    assert (both != expected[:, place]).any() and np.abs(both - expected[:, place]).max() == 1
    expected[:, place] = both
    assert np.array_equal(found["writes"], expected)
    wired = fine.wire(model, task, narrow.split(found), unit, ("writes",))
    targets, sources = trained.neurons(model, task, block)
    on = model.groups[f"{task}.on"]
    steps = expected - hand * unit
    other = fine.paired(model, targets, on, unit, fine.extra_edges([(targets, sources, steps)]))
    assert isinstance(wired, fine.Paired) and same_graph(wired, other)
    assert np.array_equal(wired.low, targets) and len(wired.over) == 128
    # An edge of a neuron of `writes` from a neuron that is no source of its block is
    # multiplied by the unit: the hand-written model has such edges.
    assert trained.other_inputs(model, task, block) > 0
    cand = set(model.groups["sudoku.cand"].ravel().tolist())
    mine = edges(model, GX, targets[0], "to")
    new = edges(wired, GX, targets[0], "to")
    outside = [source for source in mine if source in cand]
    assert outside and all(new[source] == unit * mine[source] for source in outside)
    # The errors of the sums are below one half here, and each run is the same.
    lines = texts_of(task)
    read = model.groups[fine.READ[task]]
    base = fine.trace(first, lines, read, ROUNDS)
    assert np.abs(steps).sum(axis=1).max() < CUT
    assert kinds_of(fine.compare(base, fine.Kernel(wired), lines, read)) == {"same": PROBLEMS}
    # With no block in fine steps, the model is that of `inner.wire`, with no pair.
    whole = {name: trained.hand(model, task, one) for name, one in zip(found, narrow.blocks)}
    plain = fine.wire(model, task, whole, unit, ())
    assert len(plain.over) == 0 and same_graph(plain, model)


def test_placed_says_when_the_neurons_do_not_fit_and_refuses_wrong_tables(model):
    task = "sudoku"
    layout, narrow, tables = chain_of(model, task, inner.RULED_WRITES)
    rows = layout.rows(layout.blocks[0])
    begin = layout.columns(layout.blocks[1])["hidden_row"][0]
    # 129 more neurons in use, each with other input weights: 321 neurons for 320 places.
    free = np.flatnonzero(~tables["hidden"].any(axis=1))[:129]
    assert len(free) == 129 and rows["hidden_box"][1] == 640
    for number, line in enumerate(free):
        tables["hidden"][line, number % 64] = 2 + number // 64
        tables["writes"][0, begin + line] = 0.5
    found, in_use = fine.placed(layout, tables, UNIT)
    assert found is None and in_use == {"hidden_row+hidden_column+hidden_box": 321}
    tables["writes"][0, begin + free[-1]] = 0
    found, in_use = fine.placed(layout, tables, UNIT)
    assert in_use == {"hidden_row+hidden_column+hidden_box": 320}
    assert found["writes"].shape == (128, 512) and (found["writes"] == CUT).sum() == 128
    # A weight below half a step is 0 after the rounding, and its neuron is not in use.
    tables["writes"][0, begin + free[0]] = 0.4 / UNIT
    assert fine.placed(layout, tables, UNIT)[1] == {"hidden_row+hidden_column+hidden_box": 319}

    def refuses(text, change, unit=UNIT):
        wrong = {name: table.copy() for name, table in tables.items()}
        change(wrong)
        with pytest.raises(ValueError, match=text):
            fine.placed(layout, wrong, unit)

    refuses("is no whole number", lambda wrong: wrong["hidden"].__setitem__((0, 0), 0.5))
    refuses("is no number", lambda wrong: wrong["writes"].__setitem__((0, 0), np.nan))
    refuses("is no number", lambda wrong: wrong["hidden"].__setitem__((0, 0), np.inf))
    refuses("has no table", lambda wrong: wrong.pop("writes"))
    refuses("has a wrong form", lambda wrong: wrong.__setitem__("writes", wrong["writes"][:5]))
    refuses("does not fit into 32 bits", lambda wrong: wrong["writes"].__setitem__((0, 0), 2**22))
    refuses("does not fit into 32 bits", lambda wrong: wrong["hidden"].__setitem__((0, 0), 2**31))
    refuses("The unit must be 1 or more", lambda wrong: None, unit=0)
    with pytest.raises(ValueError, match="The chain has no block naked"):
        fine.placed(layout, tables, UNIT, ("naked",))
    # Two neurons with the same input weights become one, and the sum of their output
    # weights must fit too: each of the two fits alone.
    double = {name: table.copy() for name, table in tables.items()}
    double["hidden"][free[1]] = double["hidden"][free[0]]
    double["writes"][0, begin + free[:2]] = 2**30 / UNIT
    with pytest.raises(ValueError, match="writes does not fit into 32 bits"):
        fine.placed(layout, double, UNIT)
    double["writes"][0, begin + free[1]] = 2**30 / UNIT - 1
    found = fine.placed(layout, double, UNIT)[0]
    assert found["writes"].max() == 2**31 - UNIT
    # A chain whose blocks read more groups in the training than in the model.
    loose = next(chain for chain in inner.SHARED_CHAINS["sudoku"] if chain.loose)
    wide = inner.Layout(task, loose, inner.sizes_of(model, task), 2)
    with pytest.raises(ValueError, match=f"The chain {loose.name} has blocks of `loose`"):
        fine.placed(wide, {}, UNIT)
    # With the inner block in fine steps, the block with a target must have whole numbers.
    with pytest.raises(ValueError, match="writes has a weight that is no whole number"):
        fine.placed(layout, tables, UNIT, ("hidden",))
    # The largest weights that fit in the unit, as 64-bit numbers: a 32-bit number has no
    # 2**31 - 1 after the division.
    tables["writes"][0, 0] = 2**21
    assert fine.placed(layout, tables, UNIT)[0]["writes"][0, 0] == 2**30
    large = {name: table.astype(np.float64) for name, table in tables.items()}
    for steps in (2**31 - 1, -(2**31) + 1, -(2**31)):
        large["writes"][0, 0] = steps / UNIT
        assert fine.placed(layout, large, UNIT)[0]["writes"][0, 0] == steps
    for steps in (2**31, -(2**31) - 1):
        large["writes"][0, 0] = steps / UNIT
        with pytest.raises(ValueError, match="writes does not fit into 32 bits"):
            fine.placed(layout, large, UNIT)


def test_wire_refuses_fractions_and_a_block_with_no_table(model):
    task = "sudoku"
    block = trained.block_of(task, "writes")
    hand = trained.hand(model, task, block)
    with pytest.raises(ValueError, match="must have whole numbers"):
        fine.wire(model, task, {"writes": hand * 0.5}, UNIT, ("writes",))
    with pytest.raises(ValueError, match="The block writes has no table"):
        fine.wire(model, task, {}, UNIT, ("writes",))
    with pytest.raises(ValueError, match="have a wrong form"):
        fine.wire(model, task, {"writes": hand[:, :5]}, UNIT, ("writes",))
    # A number that does not fit into 32 bits, also one that would be -1 in 64 bits, and
    # also for a block that is not in fine steps.
    for kind, number in ((np.uint64, 2**64 - 1), (np.int64, 2**31), (np.int64, -(2**31) - 1)):
        large = hand.astype(kind)
        large[0, 0] = number
        for pairs in (("writes",), ()):
            with pytest.raises(ValueError, match="writes does not fit into 32 bits"):
                fine.wire(model, task, {"writes": large}, UNIT, pairs)
    # A table that is in the unit already is not multiplied again.
    wired = fine.wire(model, task, {"writes": hand * UNIT}, UNIT, ("writes",))
    targets = trained.neurons(model, task, block)[0]
    assert same_graph(wired, fine.paired(model, targets, model.groups[f"{task}.on"], UNIT))


@pytest.mark.parametrize("task, most", [("sudoku", 40), ("maze", 300)])
def test_the_errors_of_the_examples_are_those_of_whole_numbers(model, task, most):
    """`example_errors` against sums with whole numbers: random states of the given
    groups, with the sums of the hand-written weights as the targets, and weights of the
    neurons with a target that are wrong by known steps, `most` steps at most. A neuron
    of the maze has few sources that are on in an example, so its steps are larger."""
    chain = inner.RULED_WRITES if task == "sudoku" else inner.ANSWER_MAZE[0]
    layout, narrow, tables = chain_of(model, task, chain, spare=1)
    unit = UNIT
    hand = {block.name: trained.hand(model, task, block) for block in narrow.blocks}
    rng = np.random.default_rng(5)
    count = 400
    given = {
        name: (rng.random((count, narrow.width[name])) < 0.3).astype(np.int8)
        for name in narrow.given
    }
    goals, values = forward(narrow, hand, given)
    taught = [block for block in narrow.blocks if block.name not in narrow.inner]
    assert all(goal.any() for goal in goals.values())
    assert [block.linear for block in taught] == ([True] if task == "sudoku" else [False, True])
    stepped = {name: table.copy() for name, table in hand.items()}
    for block in taught:
        table = hand[block.name] * unit
        wrong = rng.integers(-most, most + 1, table.shape) * (rng.random(table.shape) < 0.3)
        if block.bias:
            # The weight of the bias is in the sum of each example.
            wrong[:, -1] = np.clip(wrong[:, -1], -40, 40)
        stepped[block.name] = table + wrong
    sums, _ = forward(narrow, stepped, given)
    errors = np.zeros(count)
    for block in taught:
        error = (sums[block.name] - unit * goals[block.name]).astype(np.float64)
        if not block.linear:
            # A sum below a target of 0 is no error: relu makes it 0.
            error = np.where(goals[block.name] > 0, error, np.maximum(sums[block.name], 0))
        errors = np.maximum(errors, np.abs(error).max(axis=1))
    expected = (count, int((2 * errors >= unit).sum()), errors.max() / unit, None)
    found = fine.example_errors(narrow, stepped, unit, given, goals, "cpu")
    assert found == expected and 0 < expected[1] < count and expected[2] > 0.5
    # With the hand-written weights in the unit, no sum is wrong.
    exact = {name: table * (1 if name in narrow.inner else unit) for name, table in hand.items()}
    assert fine.example_errors(narrow, exact, unit, given, goals, "cpu") == (count, 0, 0.0, None)
    # A soft example does not count: here each example with an error of one half or more.
    soft = np.where(2 * errors >= unit, 0.5, 1.0).astype(np.float32)[:, None]
    found = fine.example_errors(narrow, stepped, unit, given, goals | {inner.SOFT: soft}, "cpu")
    rest = errors[2 * errors < unit]
    assert found == (len(rest), 0, rest.max() / unit, None) and found[2] < 0.5
    # An error of exactly one half is wrong: one weight of one neuron, from the first
    # source that gives 1 in an example and no more in each example.
    half = {name: table.copy() for name, table in exact.items()}
    name = taught[-1].name
    inputs = np.concatenate([values[source] for source in taught[-1].sources], axis=1)
    source = int(np.flatnonzero(inputs.max(axis=0) == 1)[0])
    half[name][0, source] += unit // 2
    found = fine.example_errors(narrow, half, unit, given, goals, "cpu")
    assert found[2] == 0.5 and found[1] == (inputs[:, source] == 1).sum() > 0
    half[name][0, source] -= 1
    found = fine.example_errors(narrow, half, unit, given, goals, "cpu")
    assert found[1] == 0 and found[2] == (unit // 2 - 1) / unit
    if task == "maze":
        # A block with relu: a sum below a target of 0 is no error. Half of the weights
        # of `can_move` are below 0 here, and its target is its output.
        signed = {name: table.copy() for name, table in hand.items()}
        signed["can_move"][:, ::2] *= -1
        sums, _ = forward(narrow, signed, given)
        below = int((sums["can_move"] < 0).sum())
        assert 0 < below < count and not taught[0].linear and taught[0].name == "can_move"
        output = sums | {"can_move": np.maximum(sums["can_move"], 0)}
        own = {
            name: table * (1 if name in narrow.inner else unit) for name, table in signed.items()
        }
        assert fine.example_errors(narrow, own, unit, given, output, "cpu") == (count, 0, 0.0, None)
        # The same sum is an error for a target above 0.
        other = output | {"can_move": output["can_move"] + (sums["can_move"] < 0)}
        result = fine.example_errors(narrow, own, unit, given, other, "cpu")
        assert result[:2] == (count, below) and result[2] >= 2
    with pytest.raises(ValueError, match="the same number of examples"):
        short = {key: value[:5] for key, value in goals.items()}
        fine.example_errors(narrow, stepped, unit, given, short, "cpu")
    with pytest.raises(OverflowError, match="too large for exact numbers"):
        large = {key: table * 2.0**45 for key, table in stepped.items()}
        fine.example_errors(narrow, large, unit, given, goals, "cpu")


@pytest.mark.parametrize("task, size", [("sat", 100), ("sat", -100), ("sat", -CUT), ("maze", 37)])
def test_the_nearest_sum_of_a_pair_is_that_of_the_reference_rounds(
    model, first, task, size, monkeypatch
):
    """`closest` against the reference rounds of `kernel.py`: the sum of the second neuron
    of each pair is the sum of the pair less its threshold."""
    lines = texts_of(task, 10)
    read = model.groups[fine.READ[task]]
    base = fine.trace(first, lines, read, ROUNDS)
    groups = fine.learned_groups(task)
    wrong = pairs_of(model, task, groups, UNIT, abs(size), 1 if size > 0 else -1)
    second = fine.Kernel(wrong)
    assert kinds_of(fine.compare(base, second, lines, read)) == {"same": 10}
    on = int(model.groups[f"{task}.on"].ravel()[0])
    found = fine.closest(second, lines, base.runs.rounds, on)
    assert found.shape == (len(wrong.over), 2) and found.dtype == np.int64
    none = np.iinfo(np.int64).max
    expected = np.full((len(wrong.over), 2), none, dtype=np.int64)
    rounds_on = 0
    for line, rounds in zip(lines, base.runs.rounds.tolist(), strict=True):
        state = kernel.sparse_start(wrong, shared.tokens_of(line))
        for _ in range(rounds):
            state = kernel.sparse_step(wrong, state)
            if state.y[on] <= 0:
                continue
            rounds_on += 1
            # The next round reads this y.
            sums = np.bincount(
                wrong.gx_target, wrong.gx_weight * state.y[wrong.gx_source], wrong.count
            ).astype(np.int64)[wrong.over]
            expected[:, 0] = np.minimum(expected[:, 0], np.where(sums >= 0, sums, none))
            expected[:, 1] = np.minimum(expected[:, 1], np.where(sums < 0, -sums, none))
    expected[expected == none] = -1
    assert rounds_on > 100 and np.array_equal(found, expected)
    # A sum of the rule is a whole number of units, and each sum is wrong by `size`: a pair
    # that gives its step has one unit or more, and a pair that gives none has 0 or less.
    # With an error of one half below, a sum of one unit is exactly the threshold: the
    # pair gives its step, and the distance is 0.
    on_side, off_side = found[found[:, 0] >= 0, 0], found[found[:, 1] >= 0, 1]
    assert len(on_side) and len(off_side) == len(found)
    assert on_side.min() == UNIT - CUT + size and off_side.min() == CUT - size
    # The same with a few rounds at one time, and with the plain kernel of the model.
    monkeypatch.setattr(fine, "_ROUNDS_AT_ONCE", 7)
    assert np.array_equal(fine.closest(second, lines, base.runs.rounds, on), found)
    plain = fast.FastKernel(wrong)
    assert np.array_equal(fine.closest(plain, lines, base.runs.rounds, on), found)
    # A run that is left out has no round, and a model with no pair has no line.
    assert (fine.closest(second, lines, np.zeros(10, dtype=np.int64), on) == -1).all()
    assert fine.closest(first, lines, base.runs.rounds, on).shape == (0, 2)
    # The rounds before the neuron `on` has an output do not count: with the neuron `on`
    # of another task, which has no output in these runs, no round counts.
    other = "sudoku" if task != "sudoku" else "sat"
    off = int(model.groups[f"{other}.on"].ravel()[0])
    assert (fine.closest(second, lines, base.runs.rounds, off) == -1).all()


def test_an_inner_block_in_fine_steps(model, first):
    """The maze makes whole numbers of the input weights of its inner block `move` last.
    With these weights in fine steps, the neurons of `move` are pairs, and the blocks with
    a target have whole numbers."""
    task, unit, pairs = "maze", UNIT, ("move",)
    layout, narrow, tables = chain_of(model, task, inner.ANSWER_MAZE[0])
    names = [block.name for block in narrow.blocks]
    assert names == ["option", "move", "can_move", "enters"] and set(narrow.inner) == set(names[:2])
    hand = {block.name: trained.hand(model, task, block) for block in narrow.blocks}
    rng = np.random.default_rng(11)
    # Errors of whole steps where the hand-written rule has a weight, 50 steps at most.
    steps = rng.integers(-50, 51, hand["move"].shape) * (hand["move"] != 0)
    assert np.abs(steps).sum(axis=1).max() < CUT and (hand["move"] != 0).sum(axis=1).max() > 1
    lines = np.arange(hand["move"].shape[0])
    tables["move"][np.ix_(lines, np.arange(hand["move"].shape[1]))] += steps / unit
    found, in_use = fine.placed(layout, tables, unit, pairs)
    assert {name: table.dtype for name, table in found.items()} == dict.fromkeys(names, np.int64)
    # 14 of the 48 hand-written neurons of each inner block never fire in a grid of 3 by
    # 4: a move out of the grid. The neurons in use go to the first places, so the tables
    # are not those of the hand-written model place by place.
    assert in_use == {"option": 34, "move": 34}
    assert not found["move"][34:].any() and found["move"][:34].any(axis=1).all()
    kept = np.sort(found["move"][found["move"] != 0])
    assert set(kept.tolist()) <= set((hand["move"] * unit + steps).ravel().tolist())
    with pytest.raises(ValueError, match="move has a weight that is no whole number"):
        fine.placed(layout, tables, unit)
    wired = fine.wire(model, task, narrow.split(found), unit, pairs)
    targets = trained.neurons(model, task, trained.block_of(task, "move"))[0]
    assert np.array_equal(wired.low, targets) and len(wired.over) == 48
    texts = texts_of(task)
    read = model.groups[fine.READ[task]]
    # The inner neurons have other places, so the runs are not the same neuron by neuron.
    # Each run has the same number of rounds, the same end, and the same steps back.
    base = shared.run(first, texts, read, ROUNDS)
    runs = shared.run(fine.Kernel(wired), texts, read, ROUNDS)
    assert base.rounds.min() > 0 and base.watched[:, 1].sum() > 0
    for name in ("rounds", "active", "watched"):
        assert np.array_equal(getattr(runs, name), getattr(base, name))
    # The examples: the outputs of the pairs are 0 and 1, and the sums of the blocks with a
    # target are whole numbers. The targets are the sums of the hand-written weights.
    count = 400
    given = {
        name: (rng.random((count, narrow.width[name])) < 0.3).astype(np.int8)
        for name in narrow.given
    }
    goals, plain = forward(narrow, hand, given)
    assert max(plain[name].max() for name in ("option", "move")) == 1
    # The same sums as the hand-written tables with these errors, in their own places: the
    # sums of the neurons with a target, and the nearest sum of a pair to its threshold.
    stepped = hand | {"move": hand["move"] * unit + steps}
    expected, reference = forward(narrow, stepped, given, pairs, CUT)
    sums, values = forward(narrow, found, given, pairs, CUT)
    assert all(np.array_equal(sums[name], goals[name]) for name in goals)
    assert all(np.array_equal(sums[name], expected[name]) for name in goals)
    most = np.abs(steps).sum(axis=1).max()
    assert CUT - most <= values["near"] == reference["near"] < CUT
    result = fine.example_errors(narrow, found, unit, given, goals, "cpu", pairs)
    assert result == (count, 0, 0.0, values["near"] / unit)
    # A sum of exactly the threshold gives the step: each weight above 0 is the threshold
    # here, and the outputs are those of the hand-written rule. One step less, and a
    # neuron with one source gives no step.
    edge = hand | {"move": np.where(hand["move"] > 0, CUT, hand["move"] * unit)}
    result = fine.example_errors(narrow, edge, unit, given, goals, "cpu", pairs)
    assert result == (count, 0, 0.0, 0.0)
    edge = hand | {"move": np.where(hand["move"] > 0, CUT - 1, hand["move"] * unit)}
    result = fine.example_errors(narrow, edge, unit, given, goals, "cpu", pairs)
    assert result[1] > 0 and result[2] >= 1 and result[3] == 1 / unit
    # A weight that is wrong by more than one half: a neuron of `move` then gives a step
    # in examples in which the hand-written neuron gives none, and a sum of whole numbers
    # of a block with a target is wrong by one unit or more.
    wrong = {name: table.copy() for name, table in found.items()}
    neuron, source = np.argwhere(found["move"] < 0)[0].tolist()
    wrong["move"][neuron, source] += 2 * unit
    sums, values = forward(narrow, wrong, given, pairs, CUT)
    errors = np.zeros(count)
    for block in narrow.blocks[2:]:
        error = (sums[block.name] - goals[block.name]).astype(np.float64)
        if not block.linear:
            error = np.where(goals[block.name] > 0, error, np.maximum(sums[block.name], 0))
        errors = np.maximum(errors, np.abs(error).max(axis=1))
    assert 0 < (errors > 0).sum() < count and errors.max() >= 1
    result = fine.example_errors(narrow, wrong, unit, given, goals, "cpu", pairs)
    assert result == (count, int((errors > 0).sum()), errors.max(), values["near"] / unit)
    # A soft example does not count: here each example with an error, and each example
    # with the nearest sum of all. The smallest distance is then that of the others.
    left = (errors > 0) | (values["nears"] == values["near"])
    soft = np.where(left, 0.5, 1.0).astype(np.float32)[:, None]
    near = int(values["nears"][~left].min())
    assert near > values["near"] and 0 < left.sum() < count
    result = fine.example_errors(
        narrow, wrong, unit, given, goals | {inner.SOFT: soft}, "cpu", pairs
    )
    assert result == (int((~left).sum()), 0, 0.0, near / unit)


# ---- The script of the trainings ---------------------------------------------------------------


def random_examples(layout, count, share=0.5, seed=4):
    """Some examples of a chain with random given neurons: a neuron is on with `share`."""
    rng = np.random.default_rng(seed)
    return {
        name: (rng.random((count, layout.width[name])) < share).astype(np.float32)
        for name in layout.given
    }


def copy_of(tables):
    return {name: table.copy() for name, table in tables.items()}


def same_tables(one, two):
    return set(one) == set(two) and all(np.array_equal(one[name], two[name]) for name in one)


def test_the_first_columns_that_are_no_sum_of_other_columns():
    rng = np.random.default_rng(5)
    a, b, c, d = rng.integers(0, 4, (4, 200))
    none = np.zeros(200, dtype=np.int64)
    table = np.stack([a, b, 2 * a + b, none, a, c, a - b + 3 * c, d], axis=1)
    assert fine._independent(table.T @ table) == [0, 1, 5, 7]
    # The first columns are the chosen ones: in another order, other columns are chosen.
    other = table[:, [2, 0, 1, 4, 6, 5, 3, 7]]
    assert fine._independent(other.T @ other) == [0, 1, 4, 7]
    # A column that is a sum in each example but one is no sum.
    other = table.copy()
    other[17, 2] += 1
    assert fine._independent(other.T @ other) == [0, 1, 2, 5, 7]
    # 60 columns that are sums of 30 columns: the first 30 of them are chosen.
    wide = rng.integers(0, 6, (500, 30)) @ rng.integers(0, 3, (30, 60))
    assert np.linalg.matrix_rank(wide[:, :30]) == 30
    assert fine._independent(wide.T @ wide) == list(range(30))
    assert fine._independent(np.zeros((3, 3))) == [] == fine._independent(np.zeros((0, 0)))


def test_simpler_takes_silent_and_spare_neurons_out_of_use(model):
    task, pairs = "maze", ("move",)
    layout, narrow, tables = chain_of(model, task, inner.ANSWER_MAZE[0])
    whole = fine.stepped(layout, tables, UNIT, pairs)
    option, move = layout.blocks[:2]
    assert (option.name, option.sources, option.bias) == ("option", ("here", "free"), True)
    assert (move.name, move.sources, move.bias) == ("move", ("option",), False)
    # The columns of an option: 12 of `here`, 12 of `free`, and the threshold.
    assert layout.shape(option) == (96, 25) and layout.shape(move) == (96, 96)
    given = random_examples(layout, 300)
    counted = {name: value.astype(np.int64) for name, value in given.items()}
    # The hand-written tables have no silent and no spare neuron in use: 34 options and
    # 34 moves, one for each cell and each neighbor of it. A cell at the border has no
    # neighbor in a direction: the move of such a place has input weights and no option.
    # It is silent and not in use, and it loses its input weights.
    border = np.flatnonzero(~whole["option"][:48].any(axis=1))
    assert len(border) == 14 and whole["move"][border].any()
    same, facts = fine.simpler(layout, whole, UNIT, given, pairs)
    hand = {"in_use": 34, "silent": 0, "spare": 0, "weak": 0, "left": 34}
    assert facts == {"pools": {"option": hand, "move": hand}, "outputs": 0, "change": 0.0}
    expected = copy_of(whole)
    expected["move"][border] = 0
    assert same_tables(same, expected) and all(same[name] is not whole[name] for name in whole)
    new = copy_of(whole)
    # The option 1 is on with the search in the cell 0 and the cell 1 free.
    assert np.array_equal(np.flatnonzero(new["option"][1]), [0, 13, 24])
    assert new["move"][1, 1] == UNIT and not new["option"][48:].any()
    # A silent option with an output weight: its sum is below 0 in each example.
    new["option"][50, [0, 24]] = 1, -2
    new["move"][1, 50] = 7
    # An option with two times the output of the option 1.
    new["option"][51] = 2 * new["option"][1]
    new["move"][1, 51] = 3
    # The options a, b and c with c = 2 a + b in each example: a is the search in the
    # cell 2 and b is the cell 3 as a free cell. A move reads a and c with 5 and 3 times
    # 64 steps, and another move reads b.
    new["option"][52, 2] = 1
    new["option"][53, 15] = 1
    new["option"][54, [2, 15]] = 2, 1
    new["move"][62, [52, 54]] = 5 * 64, 3 * 64
    new["move"][63, 53] = 4 * 64
    # A silent move: its sum stays below the threshold. Only this move reads the option 55.
    new["option"][55, 4] = 1
    new["move"][60, [1, 55]] = CUT - 5, 3
    new["can_move"][0, [60, 62, 63]] = 1
    # An option with two times the output of the option 2, that no move reads: it is not
    # in use, and it does not count as spare.
    new["option"][56] = 2 * new["option"][2]
    result, facts = fine.simpler(layout, new, UNIT, given, pairs)
    assert facts == {
        "pools": {
            "option": {"in_use": 40, "silent": 1, "spare": 2, "weak": 0, "left": 36},
            "move": {"in_use": 37, "silent": 1, "spare": 0, "weak": 0, "left": 36},
        },
        "outputs": 0,
        "change": 0.0,
    }
    expected = copy_of(new)
    expected["option"][50] = 0
    expected["move"][[*border, 60]] = 0
    expected["move"][1, [1, 51]] = UNIT + 2 * 3, 0
    expected["move"][62, [52, 53, 54]] = 11 * 64, 3 * 64, 0
    assert same_tables(result, expected)
    assert fine.fitted(layout, new)[1] == {"option": 40, "move": 37}
    assert fine.fitted(layout, result)[1] == {"option": 36, "move": 36}
    # The numbers of the shares are whole numbers here: each sum is the same.
    before = forward(layout, new, counted, pairs, CUT)
    after = forward(layout, result, counted, pairs, CUT)
    assert same_tables(before[0], after[0]) and np.array_equal(before[1]["move"], after[1]["move"])
    assert before[1]["move"][:, [62, 63]].any(axis=0).all()
    # The examples say which neuron is silent. With the search never in the cell 0, the
    # two options of this cell are silent too, and the option with two times the output
    # of one of them. For an example with the search in this cell, the moves are others.
    quiet = copy_of(given)
    quiet["here"][:, 0] = 0
    less, facts = fine.simpler(layout, new, UNIT, quiet, pairs)
    counts = {"in_use": 40, "silent": 4, "spare": 1, "weak": 0, "left": 34}
    assert facts["pools"]["option"] == counts
    assert facts["outputs"] == 0 and not less["option"][[1, 2, 50, 51]].any()
    other = forward(layout, less, counted, pairs, CUT)
    assert not np.array_equal(before[1]["move"], other[1]["move"])
    # Only blocks of whole numbers read the moves: two moves with the same output stay.
    double = copy_of(whole)
    double["move"][61] = double["move"][1]
    double["can_move"][0, 61] = 1
    result, facts = fine.simpler(layout, double, UNIT, given, pairs)
    assert facts["pools"]["move"] == {"in_use": 35, "silent": 0, "spare": 0, "weak": 0, "left": 35}
    expected = copy_of(double)
    expected["move"][border] = 0
    assert same_tables(result, expected)
    # With the blocks with a target in fine steps, the moves are a pool that only such
    # blocks read, and the options are not: the move with two times the output of the
    # move 1 gives its output weight away, and the option with two times an output stays.
    last = ("can_move", "enters")
    plain = fine.stepped(layout, tables, UNIT, last)
    assert plain["move"][1, 1] == 1 and plain["can_move"][0, 1] == UNIT
    plain["option"][51] = 2 * plain["option"][1]
    plain["move"][1, 51] = 3
    plain["move"][61] = 2 * plain["move"][1]
    plain["can_move"][0, 61] = 5
    result, facts = fine.simpler(layout, plain, UNIT, given, last)
    assert facts["pools"] == {
        "option": {"in_use": 35, "silent": 0, "spare": 0, "weak": 0, "left": 35},
        "move": {"in_use": 35, "silent": 0, "spare": 1, "weak": 0, "left": 34},
    }
    expected = copy_of(plain)
    expected["move"][border] = 0
    expected["can_move"][0, [1, 61]] = UNIT + 2 * 5, 0
    assert same_tables(result, expected) and facts["outputs"] == 0 and facts["change"] == 0


def test_simpler_takes_weak_neurons_out_of_a_pool_that_does_not_fit(model):
    task, pairs = "maze", ("move",)
    layout, narrow, tables = chain_of(model, task, inner.ANSWER_MAZE[0])
    whole = fine.stepped(layout, tables, UNIT, pairs)
    given = random_examples(layout, 300)
    assert layout.places(("option",)) == 48
    moves = np.flatnonzero(whole["option"][:48].any(axis=1))[:16]

    def more(first):
        """16 more options with an output of their own: the search in a cell, or a free
        cell. A move of the rule reads each of them, the option k with `first` + k
        steps: 50 options are in use, for 48 places."""
        new = copy_of(whole)
        for number, move in enumerate(moves):
            new["option"][48 + number, number] = 1
            new["move"][move, 48 + number] = first + number
        return new

    def pool(weak, left, in_use=50):
        return {"in_use": in_use, "silent": 0, "spare": 0, "weak": weak, "left": left}

    new = more(1)
    # A pair that is not in use: it has no output weight. Its sum is at the threshold in
    # some examples, which does not count.
    new["move"][61, [1, 2]] = 250, 6
    counted = {name: value.astype(np.int64) for name, value in given.items()}
    assert forward(layout, new, counted, pairs, CUT)[1]["move"][:, 61].any()
    plain, facts = fine.simpler(layout, new, UNIT, given, pairs)
    assert facts["pools"]["option"] == pool(0, 50) and fine.fitted(layout, plain)[0] is None
    assert plain["move"][61].any()
    # With a limit for the sums, the options with the smallest parts leave until the pool
    # fits: those with 1 step and with 2 steps.
    result, facts = fine.simpler(layout, new, UNIT, given, pairs, near=0.1)
    assert facts["pools"]["option"] == pool(2, 48)
    assert facts["outputs"] == 0 and facts["change"] == 0
    expected = copy_of(plain)
    expected["move"][moves[:2], [48, 49]] = 0
    assert same_tables(result, expected)
    assert fine.fitted(layout, result)[1] == {"option": 48, "move": 34}
    # A sum of a move that is off is 16 steps at most here, 240 steps from the threshold
    # of 256: with a limit of 0.4 of the unit the two options leave, and with a limit of
    # one half no option can leave.
    facts = fine.simpler(layout, new, UNIT, given, pairs, None, 0.4)[1]
    assert facts["pools"]["option"] == pool(2, 48)
    facts = fine.simpler(layout, new, UNIT, given, pairs, None, 0.5)[1]
    assert facts["pools"]["option"] == pool(0, 50)
    # The parts are the weights times the largest outputs: with an output of 40 for the
    # option with 2 steps, the options with 1 step and with 3 steps leave.
    large = copy_of(new)
    large["option"][49, 1] = 40
    result, facts = fine.simpler(layout, large, UNIT, given, pairs, near=0.1)
    assert facts["pools"]["option"] == pool(2, 48)
    assert not result["move"][:, [48, 50]].any() and result["move"][moves[1], 49] == 2
    # A weak neuron that a pair needs: the options a and b are on with the search in two
    # cells, and with two free cells. A move is on with a and b only: 200 and 110 steps.
    # The part of b is the smallest one, and the pair is off without it: no neuron leaves.
    needs = more(120)
    needs["option"][70, [2, 3, 24]] = 1, 1, -1
    needs["option"][71, [17, 18, 24]] = 1, 1, -1
    needs["move"][62, [70, 71]] = 200, 110
    needs["can_move"][0, 62] = 1
    plain, facts = fine.simpler(layout, needs, UNIT, given, pairs)
    assert facts["pools"]["option"] == pool(0, 52, 52)
    result, facts = fine.simpler(layout, needs, UNIT, given, pairs, near=0.1)
    assert facts["pools"]["option"] == pool(0, 52, 52) and same_tables(result, plain)
    # Without b, each sum of this pair is 56 steps from the threshold, or more: only the
    # output of the pair keeps b.
    without = copy_of(needs)
    without["move"][62, 71] = 0
    values = forward(layout, without, counted, pairs, CUT)[1]
    assert values["near"] >= 56 > 0.1 * UNIT
    assert forward(layout, needs, counted, pairs, CUT)[1]["move"][:, 62].any()
    assert not values["move"][:, 62].any()
    # A weak neuron that keeps a sum from the threshold: b is a free cell now, and it is
    # free in each example with a. The move has 301 steps for a and 10 steps for b: its
    # sum with a is 311 steps, 55 from the threshold, and 45 without b. The pair keeps
    # its output, and b leaves only with a smaller limit.
    close = more(120)
    close["option"][70, [2, 3, 24]] = 1, 1, -1
    close["option"][71, 17] = 1
    close["move"][62, [70, 71]] = 301, 10
    close["can_move"][0, 62] = 1
    both = copy_of(given)
    both["free"][(both["here"][:, [2, 3]] == 1).all(axis=1), 5] = 1
    assert 50 < (both["here"][:, [2, 3]] == 1).all(axis=1).sum() < 100
    result, facts = fine.simpler(layout, close, UNIT, both, pairs, near=0.1)
    assert facts["pools"]["option"] == pool(0, 52, 52)
    result, facts = fine.simpler(layout, close, UNIT, both, pairs, near=0.05)
    assert facts["pools"]["option"] == pool(4, 48, 52) and facts["outputs"] == 0
    assert not result["move"][:, [71, 48, 49, 50]].any() and result["move"][moves[4], 52] == 124
    for share in (-0.01, 0.51):
        with pytest.raises(ValueError, match="The share `near` must be from 0 to one half"):
            fine.simpler(layout, close, UNIT, both, pairs, near=share)
    # With the blocks with a target in fine steps, the moves are no pairs: they have
    # whole numbers, and the pool of the options stays.
    last = ("can_move", "enters")
    plain = fine.stepped(layout, tables, UNIT, last)
    for number, move in enumerate(moves):
        plain["option"][48 + number, number] = 1
        plain["move"][move, 48 + number] = 1
    result, facts = fine.simpler(layout, plain, UNIT, given, last, None, 0.1)
    assert facts["pools"]["option"] == pool(0, 50)
    assert np.array_equal(result["move"][moves, 48 + np.arange(16)], np.ones(16))
    # The readers of the inner neurons of `writes` of the Sudoku are no pairs: a pool
    # that does not fit stays. 129 more inner neurons, each with one candidate and not
    # another one, and each with a weight of one step: 321 neurons for 320 places.
    layout, narrow, tables = chain_of(model, "sudoku", inner.RULED_WRITES)
    new = fine.stepped(layout, tables, UNIT)
    given = random_examples(layout, 600)
    begin = layout.columns(layout.blocks[1])["hidden_row"][0]
    free = np.flatnonzero(~new["hidden"].any(axis=1))[:129]
    two = [(one, other) for one in range(64) for other in range(one + 1, 64)]
    for line, (one, other) in zip(free, two):
        new["hidden"][line, [one, other]] = 1, -1
        new["writes"][0, begin + line] = 1
    result, facts = fine.simpler(layout, new, UNIT, given, near=0.1)
    name = "hidden_row+hidden_column+hidden_box"
    assert facts["pools"][name] == pool(0, 321, 321)
    assert layout.places(tuple(name.split("+"))) == 320
    assert fine.fitted(layout, result)[0] is None and same_tables(result, new)


def test_simpler_with_two_pools_of_one_block(model, monkeypatch):
    """The chain of the guess of the Sudoku has an inner block with two pools, `pair` and
    `open`: the lines of the second pool are not the first lines of the block, and one
    reader has the columns of the two pools in the other order."""
    task, pairs = "sudoku", ("pick_pair", "pick_open")
    chain = next(chain for chain in inner.CHAINS[task] if chain.name == "guess")
    layout, narrow, tables = chain_of(model, task, chain)
    kinds = next(block for block in layout.blocks if block.name == "kinds")
    readers = {block.name: block for block in layout.blocks if block.name in pairs}
    assert layout.pools["kinds"] == [("pair",), ("open",)]
    assert np.array_equal(layout.lines_of(kinds, ("open",)), np.arange(32, 64))
    assert np.array_equal(layout.columns_of(readers["pick_open"], ("pair",)), np.arange(32, 64))
    assert np.array_equal(layout.columns_of(readers["pick_open"], ("open",)), np.arange(32))
    assert layout.columns_of(readers["pick_pair"], ("open",)) is None
    new = fine.stepped(layout, tables, UNIT, pairs)
    given = random_examples(layout, 300, 0.8)
    counted = {name: value.astype(np.int64) for name, value in given.items()}
    # The hand-written neurons have the first 16 places of each group. A neuron of `pair`
    # with three times the output of the first one, and a neuron of `open` with two times
    # the output of the first one of `open`.
    assert new["kinds"][0].any() and new["kinds"][32].any() and not new["kinds"][[16, 48]].any()
    new["kinds"][16] = 3 * new["kinds"][0]
    new["kinds"][48] = 2 * new["kinds"][32]
    # A reader of `pair`, and a reader of `open` and of `pair`, with these neurons.
    assert not new["pick_pair"][20].any() and not new["pick_open"][20].any()
    new["pick_pair"][20, [0, 16]] = 300, 5
    new["pick_open"][20, [0, 16, 32 + 16]] = 300, 7, 4
    branch = layout.blocks[-1]
    columns = layout.columns(branch)
    assert branch.name == "branch" and columns["pick_pair"][0] == 64
    new["branch"][0, [columns["pick_pair"][0] + 20, columns["pick_open"][0] + 20]] = 1
    result, facts = fine.simpler(layout, new, UNIT, given, pairs)
    spare = {name: pool["spare"] for name, pool in facts["pools"].items()}
    assert spare == {"two_up+three_up": 0, "pair": 1, "open": 1, "pick_pair": 0, "pick_open": 0}
    assert facts["outputs"] == 0 and facts["change"] == 0
    # The silent neurons by the rounds of the test, and the weights of the two neurons.
    values = forward(layout, new, counted, pairs, CUT)[1]
    assert values["pair"][:, 0].any() and values["open"][:, 0].any()
    assert values["pick_pair"][:, 20].any() and values["pick_open"][:, 20].any()
    expected, silent = copy_of(new), 0
    for block in layout.blocks:
        if block.name in layout.inner:
            for name, (begin, end) in layout.rows(block).items():
                quiet = ~values[name].any(axis=0)
                silent += int((quiet & expected[block.name][begin:end].any(axis=1)).sum())
                expected[block.name][begin:end][quiet] = 0
    # Most neurons of `pick_open` are silent in random examples.
    assert silent > 10
    expected["pick_pair"][20, [0, 16]] = 300 + 3 * 5, 0
    expected["pick_open"][20, [0, 16, 32, 32 + 16]] = 300 + 2 * 7, 0, 3 * 4, 0
    assert same_tables(result, expected)
    after = forward(layout, result, counted, pairs, CUT)
    assert same_tables(forward(layout, new, counted, pairs, CUT)[0], after[0])
    assert all(np.array_equal(values[name], after[1][name]) for name in ("pick_pair", "pick_open"))
    # With one of the two readers of `pair` in fine steps, a block of whole numbers
    # reads this pool too: its neuron with three times an output stays.
    one = fine.stepped(layout, tables, UNIT, ("pick_pair",))
    one["kinds"][16] = 3 * one["kinds"][0]
    one["pick_pair"][20, [0, 16]] = 300, 5
    one["pick_open"][20, [0, 32 + 16]] = 1, 1
    one["branch"][0, [columns["pick_pair"][0] + 20, columns["pick_open"][0] + 20]] = 1
    result, facts = fine.simpler(layout, one, UNIT, given, ("pick_pair",))
    assert all(pool["spare"] == 0 for pool in facts["pools"].values())
    assert np.array_equal(result["pick_pair"][20], one["pick_pair"][20])
    assert np.array_equal(result["pick_open"][20], one["pick_open"][20])
    # Weak neurons of the pool `pair`, which has 16 places: three more neurons of it, each
    # with one neuron of the counts as its output, which is 3 at most. A pair of
    # `pick_open` reads them with 400, 3 and 2 steps, in the columns of `pair` of its
    # table. The two with the smallest parts leave. The pair is off without the third
    # one, which stays.
    assert layout.places(("pair",)) == 16 and not new["kinds"][17:20].any()
    weak = copy_of(new)
    weak["kinds"][[17, 18, 19], [0, 1, 2]] = 1
    weak["pick_open"][21, 32 + np.array([17, 18, 19])] = 400, 3, 2
    weak["branch"][0, columns["pick_open"][0] + 21] = 1
    values = forward(layout, weak, counted, pairs, CUT)[1]
    assert values["pair"][:, 17:20].any(axis=0).all() and values["pair"][:, 17:20].max() == 3
    assert values["pick_open"][:, 21].any() and not values["pick_open"][:, 21].all()
    plain, facts = fine.simpler(layout, weak, UNIT, given, pairs)
    assert facts["pools"]["pair"]["left"] == 19 and facts["pools"]["pair"]["weak"] == 0
    # What the search gets of `simpler`: the neurons in use of the pool, and the pairs of
    # the reader with a weight for one of them.
    asked, state_of = [], fine._pool_state

    def search(layout, first, now, pieces, block, lines, used, keep, cut, fine_):
        asked.append((block.name, len(lines), np.flatnonzero(used), keep))
        return state_of(layout, first, now, pieces, block, lines, used, keep, cut, fine_)

    monkeypatch.setattr(fine, "_pool_state", search)
    result, facts = fine.simpler(layout, weak, UNIT, given, pairs, near=0.1)
    assert facts["pools"]["pair"]["weak"] == 2 and facts["pools"]["pair"]["left"] == 17
    expected = copy_of(plain)
    expected["pick_open"][21, 32 + np.array([18, 19])] = 0
    assert same_tables(result, expected) and result["pick_open"][21, 32 + 17] == 400
    # The pool has 32 lines, and 19 of them are in use after the neuron with three times
    # an output left. The pairs are those with a weight for one of the 19 in the tables
    # of that time, and not each pair of a block.
    ((name, count, used, keep),) = asked
    assert (name, count) == ("kinds", 32) and len(used) == 19 and 16 not in used
    assert sorted(keep) == ["pick_open", "pick_pair"]
    for name, some in keep.items():
        reads = plain[name][:, layout.columns_of(readers[name], ("pair",))].copy()
        if name == "pick_open":
            reads[21, [18, 19]] = 3, 2
        assert np.array_equal(some, np.flatnonzero(reads[:, used].any(axis=1)))
        assert 0 < len(some) < len(reads) == 32
    assert 21 in keep["pick_open"]
    asked.clear()
    # The second step of `simpler` gives a pair a weight for a neuron that it did not read
    # before: a neuron with two times the output of the neuron 17, and a pair that reads
    # only this neuron. The search has a column for this pair.
    assert not weak["kinds"][20].any() and not weak["pick_open"][22].any()
    twice = copy_of(weak)
    twice["kinds"][20] = 2 * twice["kinds"][17]
    twice["pick_open"][22, 32 + 20] = 200
    twice["branch"][0, columns["pick_open"][0] + 22] = 1
    result, facts = fine.simpler(layout, twice, UNIT, given, pairs, near=0.1)
    assert facts["pools"]["pair"]["weak"] == 2 and facts["pools"]["pair"]["left"] == 17
    assert list(result["pick_open"][22, 32 + np.array([17, 20])]) == [400, 0]
    assert list(result["pick_open"][21, 32 + np.array([17, 18, 19])]) == [400, 0, 0]
    ((name, count, used, keep),) = asked
    assert 17 in used and 20 not in used and {21, 22} <= set(keep["pick_open"])
    monkeypatch.undo()
    # A neuron that leaves changes the sums that the search keeps. Two neurons have the
    # outputs x + y and x + z of three counts, each with 20 steps for a pair that has 290
    # steps for a neuron with the output x. The pair is on with x of 1 or more. Without
    # one of the two, its smallest sum above the threshold of 256 is 310: 54 steps from the
    # threshold, and `near` asks for 51.2 here. Without both, it is 290: the second
    # neuron stays. With the sums of before the first one left, it is 310 again.
    kept = copy_of(new)
    kept["kinds"][17, 0] = 1
    kept["kinds"][18, [0, 2]] = 1
    kept["kinds"][19, [0, 1]] = 1
    kept["pick_open"][21, 32 + np.array([17, 18, 19])] = 290, 20, 20
    kept["branch"][0, columns["pick_open"][0] + 21] = 1
    values = forward(layout, kept, counted, pairs, CUT)[1]
    count = values["pair"][:, 17]
    assert (count == 1).any() and (count == 0).any()
    assert np.array_equal(values["pick_open"][:, 21] > 0, count >= 1)
    result, facts = fine.simpler(layout, kept, UNIT, given, pairs, near=0.1)
    assert facts["pools"]["pair"]["weak"] == 1 and facts["pools"]["pair"]["left"] == 18
    assert result["pick_open"][21, 32 + 17] == 290
    assert sorted(result["pick_open"][21, 32 + np.array([18, 19])]) == [0, 20]


@pytest.mark.parametrize("task, pairs", [("maze", ("move",)), ("sudoku", ("branch",))])
def test_the_search_for_the_weak_neurons_keeps_the_sums_of_a_pass(model, task, pairs):
    """`_pool_state` and `_without` against a pass of each example: what the pairs of a
    reader get without one neuron of a pool. The search keeps a column of the examples
    only for a neuron of the pool that is in use, and for a pair with a weight for such a
    neuron. The second case is the chain `guess` with
    `branch` as a block of `late`: such a block reads the given groups of the second state
    of an example, and the inner neurons of the first state. `simpler` has no such case:
    it looks for weak neurons where each reader is an inner block, and a block of `late`
    has targets."""
    import torch

    chain = inner.ANSWER_MAZE[0]
    if task == "sudoku":
        chain = next(chain for chain in inner.CHAINS[task] if chain.name == "guess")
        chain = dataclasses.replace(chain, late=pairs)
    (name,) = pairs
    assert (name in chain.late) == (task == "sudoku")
    layout, _, tables = chain_of(model, task, chain)
    new = fine.stepped(layout, tables, UNIT, pairs)
    # The first pool that the block reads.
    block, lines, reader, columns = next(
        (block, lines, reader, columns)
        for block in layout.blocks
        if block.name in layout.inner
        for _, lines, reader, columns in inner._readers(layout, block)
        if reader.name == name
    )
    # Six more neurons of the pool, each with the input weights of a neuron of the rule.
    # Ten pairs of the reader have a weight of 60 steps or fewer for each of them.
    rng = np.random.default_rng(6)
    ruled = np.flatnonzero(new[block.name][lines].any(axis=1))
    idle = ~new[block.name][lines].any(axis=1) & ~new[name][:, columns].any(axis=0)
    free = np.flatnonzero(idle)[:6]
    assert len(free) == 6 and len(ruled) >= 6
    for place, first in zip(free, ruled):
        new[block.name][lines[place]] = new[block.name][lines[first]]
        some = rng.choice(len(new[name]), 10, replace=False)
        new[name][some, columns[place]] = rng.integers(1, 61, 10) * rng.choice([-1, 1], 10)
    given = random_examples(layout, 200, 0.6)
    if chain.late:
        second = random_examples(layout, 200, 0.6, seed=9)
        given |= {inner.later(key): value for key, value in second.items()}
    values = {key: torch.as_tensor(value, dtype=torch.float64) for key, value in given.items()}

    def pieces():
        for begin in (0, 120):
            yield {key: value[begin : begin + 120] for key, value in values.items()}

    def floats(some):
        return {key: torch.as_tensor(table, dtype=torch.float64) for key, table in some.items()}

    def sums_of(some):
        """The sums of the reader in each example, by a pass with these tables."""
        for other, total in fine._sums(layout, floats(some), dict(values), CUT, pairs):
            if other.name == name:
                return total.numpy()

    first = sums_of(new)
    # Twelve neurons of the pool that a pair has a weight for, and the pairs with a weight
    # for one of them: `simpler` gives each neuron in use of the pool, and their pairs.
    tried = np.array([*free, *ruled[:6]])
    assert new[name][:, columns[tried]].any(axis=0).all()
    used = np.zeros(len(lines), dtype=bool)
    used[tried] = True
    keep = np.flatnonzero(new[name][:, columns[used]].any(axis=1))
    assert 0 < len(keep) < first.shape[1]
    state = fine._pool_state(
        layout, floats(new), floats(new), pieces, block, lines, used, {name: keep}, CUT, pairs
    )
    # A column for each neuron in use, and for each pair with a weight for one of them.
    assert state["out"][name].shape == (len(first), used.sum())
    assert np.array_equal(state["column"][used], np.arange(used.sum()))
    assert (state["column"][~used] == -1).all()
    assert np.array_equal(state["where"][name][keep], np.arange(len(keep)))
    assert (np.delete(state["where"][name], keep) == -1).all()
    assert np.array_equal(state["sums"][name], first[:, keep])
    assert np.array_equal(state["steps"][name], (first >= CUT)[:, keep])
    # Each neuron of the block has its distance from the threshold.
    assert not state["other"][name].any() and len(state["other"][name]) == first.shape[1]
    assert np.array_equal(state["near"][name], np.abs(first - CUT).min(axis=0))
    # A neuron that is not in use has no column, and a pair with no weight for a neuron
    # in use has none: the search does not ask for them.
    idle = int(np.flatnonzero(~used)[0])
    with pytest.raises(ValueError, match="has no column for a neuron"):
        fine._without(state, new, [(reader, columns)], idle, CUT)
    heard = copy_of(new)
    heard[name][np.delete(np.arange(first.shape[1]), keep)[0], columns[free[0]]] = 1
    with pytest.raises(ValueError, match="has no column for a neuron"):
        fine._without(state, heard, [(reader, columns)], free[0], CUT)
    # The tables of the call are other tables: a pair that gives another output with them
    # in an example is marked, and the steps are those of the tables of the call.
    before = copy_of(new)
    before[name][keep[:3], columns[tried[0]]] += 40_000
    start = sums_of(before)
    differs = ((first >= CUT) != (start >= CUT)).any(axis=0)
    assert differs.any() and not differs.all()
    changed = fine._pool_state(
        layout, floats(before), floats(new), pieces, block, lines, used, {name: keep}, CUT, pairs
    )
    assert np.array_equal(changed["other"][name], differs)
    assert np.array_equal(changed["steps"][name], (start >= CUT)[:, keep])
    assert np.array_equal(changed["sums"][name], first[:, keep])
    assert np.array_equal(changed["near"][name], state["near"][name])
    # The pieces in another order: the examples in which one pair differs, and then the
    # others. The mark of this pair is from the first piece alone.
    moves = (first >= CUT) != (start >= CUT)
    pair = int(np.flatnonzero(differs)[0])
    order = np.concatenate([np.flatnonzero(moves[:, pair]), np.flatnonzero(~moves[:, pair])])
    count = int(moves[:, pair].sum())
    assert 0 < count < len(order)

    def sorted_pieces():
        for some in (order[:count], order[count:]):
            yield {key: value[some] for key, value in values.items()}

    split = fine._pool_state(
        layout, floats(before), floats(new), sorted_pieces, block, lines, used, {name: keep},
        CUT, pairs,
    )
    assert np.array_equal(split["other"][name], differs)
    assert np.array_equal(split["sums"][name], first[order][:, keep])
    assert np.array_equal(split["steps"][name], (start >= CUT)[order][:, keep])
    assert np.array_equal(split["near"][name], state["near"][name])
    stays = leaves = 0
    for place in tried:
        trial = copy_of(new)
        trial[name][:, columns[place]] = 0
        direct = sums_of(trial)
        moved = fine._without(state, new, [(reader, columns)], place, CUT)
        if ((direct >= CUT) != (first >= CUT)).any():
            # A pair gives another output without the neuron.
            assert moved is None
            stays += 1
            continue
        some, sums, close = moved[name]
        assert np.array_equal(some, np.flatnonzero(new[name][:, columns[place]]))
        assert np.array_equal(sums, direct[:, some])
        rest = np.setdiff1d(np.arange(direct.shape[1]), some)
        assert np.array_equal(direct[:, rest], first[:, rest])
        assert np.array_equal(close, np.abs(direct - CUT).min(axis=0))
        leaves += 1
    assert stays and leaves


def test_simpler_rounds_the_new_weights_and_counts_what_changes(model):
    task = "sudoku"
    layout, narrow, tables = chain_of(model, task, inner.RULED_WRITES)
    whole = fine.stepped(layout, tables, UNIT)
    hidden, writes = layout.blocks
    given = random_examples(layout, 300)
    counted = {name: value.astype(np.int64) for name, value in given.items()}
    pool = "hidden_row+hidden_column+hidden_box"
    same, facts = fine.simpler(layout, whole, UNIT, given)
    hand = {"in_use": 192, "silent": 0, "spare": 0, "weak": 0, "left": 192}
    assert facts == {"pools": {pool: hand}, "outputs": 0, "change": 0.0}
    assert same_tables(same, whole)
    # Four more inner neurons, from the first two candidates x and y: a = x + y,
    # b = x - y and c = y - x where these are above 0, and d = x. In each example,
    # d = (a + b - c) / 2. The column of an inner neuron in the table of `writes` is its
    # line and the first column of the inner neurons.
    a, b, c, d, e, f = np.flatnonzero(~whole["hidden"].any(axis=1))[:6]
    begin = layout.columns(writes)["hidden_row"][0]
    assert np.array_equal(layout.columns_of(writes, tuple(pool.split("+"))), begin + np.arange(640))
    new = copy_of(whole)
    new["hidden"][a, [0, 1]] = 1, 1
    new["hidden"][b, [0, 1]] = 1, -1
    new["hidden"][c, [0, 1]] = -1, 1
    new["hidden"][d, 0] = 1
    new["writes"][1, begin + np.array([a, b, c])] = 8
    # A weight of 4 steps for d is 2, 2 and -2 steps for a, b and c: each sum is the same.
    new["writes"][0, begin + d] = 4
    result, facts = fine.simpler(layout, new, UNIT, given)
    more = {"in_use": 196, "silent": 0, "spare": 1, "weak": 0, "left": 195}
    assert facts == {"pools": {pool: more}, "outputs": 0, "change": 0.0}
    expected = copy_of(new)
    expected["writes"][0, begin + np.array([a, b, c, d])] = 2, 2, -2, 0
    assert same_tables(result, expected)
    assert same_tables(forward(layout, new, counted)[0], forward(layout, result, counted)[0])
    # Two more inner neurons from the third candidate z: e = 3 z, and f = z, a third of
    # e. A weight of 4 steps for f is 4/3 steps for e: the nearest step is 1, and the sum
    # of an example with z is one step less. With 5 steps it is 2, and one step more.
    for steps, weight, less in ((4, 1, 1), (5, 2, -1)):
        new["hidden"][[e, f], 2] = 3, 1
        new["writes"][1, begin + e] = 8
        new["writes"][0, begin + f] = steps
        result, facts = fine.simpler(layout, new, UNIT, given)
        most = {"in_use": 198, "silent": 0, "spare": 2, "weak": 0, "left": 196}
        assert facts == {"pools": {pool: most}, "outputs": 0, "change": 1 / UNIT}
        expected = copy_of(new)
        expected["writes"][0, begin + np.array([a, b, c, d, e, f])] = 2, 2, -2, 0, weight, 0
        assert same_tables(result, expected)
        before, after = forward(layout, new, counted)[0], forward(layout, result, counted)[0]
        lost = before["writes"][:, 0] - after["writes"][:, 0]
        assert np.array_equal(lost, less * counted["cand"][:, 2]) and lost.any()
        assert np.array_equal(after["writes"][:, 1:], before["writes"][:, 1:])

    def refuses(error, text, some=None, examples=None, names=None):
        with pytest.raises(error, match=text):
            fine.simpler(layout, new if some is None else some, UNIT, examples or given, names)

    refuses(ValueError, "writes must have whole numbers", new | {"writes": new["writes"] / 2})
    short = given | {"naked": given["naked"][:5]}
    refuses(ValueError, "do not have the same number of examples", examples=short)
    refuses(ValueError, "The chain has no block naked", names=("naked",))
    large = given | {"cand": given["cand"].astype(np.float64) * 2.0**45}
    refuses(OverflowError, "The sums are too large for exact numbers", examples=large)
    # The check of the size reads the tables of the call: a silent neuron counts in it.
    heavy = copy_of(whole)
    heavy["hidden"][a] = -(2**30)
    heavy["writes"][0, begin + a] = 2**30
    refuses(OverflowError, "The sums are too large for exact numbers", heavy)
    # A new weight that does not fit: the output of d is four times that of a here.
    wide = copy_of(whole)
    wide["hidden"][a, 0], wide["hidden"][d, 0] = 1, 4
    wide["writes"][0, begin + np.array([a, d])] = 8, 2**29 - 2
    refuses(ValueError, "A weight of the block writes does not fit into 32 bits", wide)
    wide["writes"][0, begin + d] = 2**29 - 3
    result = fine.simpler(layout, wide, UNIT, given)[0]
    assert result["writes"][0, begin + a] == 2**31 - 4 and result["writes"][0, begin + d] == 0


def test_simpler_counts_a_step_of_a_pair_with_a_target_that_the_rounding_changes(model):
    """The neurons of `writes` have a target, and they are pairs. A rounding of the change 2
    that takes a sum of such a neuron below its threshold is a changed output."""
    layout, narrow, tables = chain_of(model, "sudoku", inner.RULED_WRITES)
    new = fine.stepped(layout, tables, UNIT)
    hidden, writes = layout.blocks
    given = random_examples(layout, 300)
    e, f = np.flatnonzero(~new["hidden"].any(axis=1))[:2]
    begin = layout.columns(writes)["hidden_row"][0]
    # Two more inner neurons from the third candidate z: e = 3 z, and f = z, a third of
    # e. The first neuron of `writes` reads only them, e with 84 steps and f with 4 steps:
    # with z, its sum is the threshold of 256 steps. The 4 steps for f are 4/3 steps for
    # e, and the nearest step is 1: the sum is then 255 steps, and the pair is off.
    new["hidden"][[e, f], 2] = 3, 1
    new["writes"][0] = 0
    new["writes"][0, begin + np.array([e, f])] = 84, 4
    result, facts = fine.simpler(layout, new, UNIT, given)
    assert result["writes"][0, begin + e] == 85 and result["writes"][0, begin + f] == 0
    changed = int((given["cand"][:, 2] == 1).sum())
    assert 100 < changed < 200 and facts["outputs"] == changed
    assert facts["change"] == 1 / UNIT
    pool = facts["pools"]["hidden_row+hidden_column+hidden_box"]
    assert (pool["spare"], pool["in_use"] - pool["left"]) == (1, 1)
    # With one step more for f, the sum stays at the threshold or above it.
    new["writes"][0, begin + f] = 5
    result, facts = fine.simpler(layout, new, UNIT, given)
    assert result["writes"][0, begin + e] == 86 and facts["outputs"] == 0
    assert facts["change"] == 1 / UNIT


def test_simpler_counts_an_output_of_a_pair_that_the_rounding_changes(model):
    task, pairs = "maze", ("move",)
    layout, narrow, tables = chain_of(model, task, inner.ANSWER_MAZE[0])
    new = fine.stepped(layout, tables, UNIT, pairs)
    given = random_examples(layout, 300)
    # Two more options, from the search in the cell 0 (x): a = 3 x, and d = x, a third
    # of a. A move reads a with 84 steps and d with 4 steps: with x, its sum is the
    # threshold of 256 steps. The 4 steps for d are 4/3 steps for a, and the nearest step
    # is 1: the sum is then 255 steps, and the pair is off.
    new["option"][52, 0] = 3
    new["option"][55, 0] = 1
    new["move"][62, [52, 55]] = 84, 4
    new["can_move"][0, 62] = 1
    result, facts = fine.simpler(layout, new, UNIT, given, pairs)
    expected = copy_of(new)
    # The moves of the rule with no option are silent.
    expected["move"][np.flatnonzero(~new["option"][:48].any(axis=1))] = 0
    expected["move"][62, [52, 55]] = 85, 0
    assert same_tables(result, expected)
    changed = int((given["here"][:, 0] == 1).sum())
    assert 100 < changed < 200 and facts["outputs"] == changed
    # The neuron `can_move` has a whole number for the move: its sum is one unit less.
    assert facts["change"] == 1.0
    counts = {"in_use": 36, "silent": 0, "spare": 1, "weak": 0, "left": 35}
    assert facts["pools"]["option"] == counts
    # A neuron with a target and whole numbers is no pair: a large change of its sum is
    # no changed step.
    new["can_move"][0, 62] = 300
    facts = fine.simpler(layout, new, UNIT, given, pairs)[1]
    assert facts["outputs"] == changed and facts["change"] == 300.0
    new["can_move"][0, 62] = 1
    # With one step more for d, the sum stays at the threshold or above it.
    new["move"][62, 55] = 5
    result, facts = fine.simpler(layout, new, UNIT, given, pairs)
    assert result["move"][62, 52] == 86 and facts["outputs"] == 0 and facts["change"] == 0
    # A pool whose neurons all give 0 after the change to the pool before it. The blocks
    # with a target are in fine steps too, and they read two moves only: the move 62 of
    # above, and the move 63 with the same options from the search in the cell 1. Both
    # are off after the rounding: each is the sum of no neuron, and loses its output
    # weights.
    three = ("move", "can_move", "enters")
    new = fine.stepped(layout, tables, UNIT, three)
    for name in ("can_move", "enters"):
        block = next(block for block in layout.blocks if block.name == name)
        begin, end = layout.columns(block)["move"]
        new[name][:, begin:end] = 0
    new["option"][[52, 53], [0, 1]] = 3
    new["option"][[55, 56], [0, 1]] = 1
    new["move"][62, [52, 55]] = 84, 4
    new["move"][63, [53, 56]] = 84, 4
    new["can_move"][0, [62, 63]] = 7
    result, facts = fine.simpler(layout, new, UNIT, given, three)
    assert facts["pools"]["option"]["spare"] == 2 and facts["pools"]["move"] == {
        "in_use": 2,
        "silent": 0,
        "spare": 2,
        "weak": 0,
        "left": 0,
    }
    assert not result["can_move"].any() and new["can_move"].any()
    assert result["move"][62, 52] == 85 and result["move"][63, 53] == 85
    both = (given["here"][:, 0] == 1).sum() + (given["here"][:, 1] == 1).sum()
    assert facts["outputs"] == both > 200
    # The sum of `can_move` was 7 or 14 steps of 512 with one or two of the moves.
    assert facts["change"] == 14 / UNIT
    # The same with one move alone in its pool: it is spare too.
    new["move"][63] = 0
    new["can_move"][0, 63] = 0
    result, facts = fine.simpler(layout, new, UNIT, given, three)
    assert facts["pools"]["option"]["spare"] == 1 and facts["pools"]["move"] == {
        "in_use": 1,
        "silent": 0,
        "spare": 1,
        "weak": 0,
        "left": 0,
    }
    assert not result["can_move"].any() and new["can_move"].any()
    # One move alone that still has an output is kept.
    new["move"][62, 55] = 5
    result, facts = fine.simpler(layout, new, UNIT, given, three)
    assert facts["pools"]["move"]["spare"] == 0 and facts["pools"]["move"]["left"] == 1
    assert result["can_move"][0, 62] == 7


@pytest.fixture(scope="module")
def trainings():
    """The script of the trainings as a module, under a name of its own."""
    spec = importlib.util.spec_from_file_location("fine_unit_trainings", FOLDER / "trainings.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_grid_of_a_run_must_fit_the_rules_and_the_clues(trainings):
    good = np.array([1, 2, 3, 4, 3, 4, 1, 2, 2, 1, 4, 3, 4, 3, 2, 1])
    # Each row and each column has each digit, and the first box has the 2 twice.
    boxes = np.array([1, 2, 3, 4, 2, 3, 4, 1, 3, 4, 1, 2, 4, 1, 2, 3])
    rows = good.copy()
    rows[[0, 4]] = rows[[4, 0]]
    empty = good.copy()
    empty[5] = 0
    grids = np.array([good, good, good, boxes, rows, empty])
    clues = np.zeros((6, 16), dtype=np.int64)
    clues[1, [0, 15]] = [1, 1]
    clues[2, 15] = 2
    assert trainings.fits(grids, clues, 2).tolist() == [True, True, False, False, False, False]
    texts = [shared.sudoku_text(line) for line in clues]
    assert texts[1].split()[0] == "1" and texts[1].split()[1] == "."
    assert np.array_equal(trainings.clues_of(texts), clues)
    # The grid of a run: the digit of a cell with one answer neuron, and 0 for each other.
    active = np.zeros((2, 16 * 4 + 2), dtype=bool)
    active[0, np.arange(16) * 4 + good - 1] = True
    active[1, np.arange(16) * 4 + good - 1] = True
    active[1, [0, 1]] = True
    active[1, 4 * 5 + good[5] - 1] = False
    found = trainings.grids_of(types.SimpleNamespace(active=active), 4)
    assert np.array_equal(found[0], good) and found[1, 0] == 0 and found[1, 5] == 0
    assert np.array_equal(np.delete(found[1], [0, 5]), np.delete(good, [0, 5]))


def test_the_check_of_the_problems_counts_the_right_ends(trainings, model, first, monkeypatch):
    task, count = "sudoku", 60
    texts = fine.texts(task, SIZE, count, trainings.PROBLEMS)
    read = model.groups[fine.READ[task]]
    hand = shared.run(first, texts, read, ROUNDS)
    answers = int(hand.active[:, -2].sum())
    assert 0 < answers < count
    line, runs = trainings.problems_of(task, SIZE, hand, first, texts, 2)
    expected = {"problems": count, "stopped": count, "verdict": count, "right": count}
    assert {key: line[key] for key in expected} == expected
    assert line["guesses"] == hand.watched[:, 0].sum() and np.array_equal(runs.rounds, hand.rounds)
    # A model with sums that are wrong by 0.6 of a unit: most runs are not right. A run can
    # have a right end by chance, so the script has the checks of the sums too.
    groups = fine.learned_groups(task)
    wrong = fine.Kernel(pairs_of(model, task, groups, UNIT, 307))
    assert trainings.problems_of(task, SIZE, hand, wrong, texts, 2)[0]["right"] < count // 4
    # A run with the verdict of the hand-written model and a grid against the rules or a
    # clue is not right. A run with no answer needs no grid.
    real = shared.run
    with_answer = np.flatnonzero(hand.active[:, -2])
    none = np.flatnonzero(hand.active[:, -1])

    def changed(*arguments, **more):
        runs = real(*arguments, **more)
        active = runs.active.copy()
        # Two cells of a row change their digits: the rows keep each digit.
        for number in with_answer[:3]:
            cells = active[number, :-2].reshape(16, 4)
            cells[[0, 1]] = cells[[1, 0]]
        active[none[0], :8] = True
        return dataclasses.replace(runs, active=active)

    monkeypatch.setattr(shared, "run", changed)
    line = trainings.problems_of(task, SIZE, hand, first, texts, 2)[0]
    assert (line["verdict"], line["right"]) == (count, count - 3)
    # A run that does not stop, and a number that is too large for the kernel.
    limit = int(np.median(hand.rounds))
    monkeypatch.setattr(shared, "run", lambda *a, **more: real(*a[:3], limit, **more))
    line = trainings.problems_of(task, SIZE, hand, first, texts, 2)[0]
    assert 0 < line["stopped"] == line["right"] < count
    # A run that does not stop is not right, also if the other run did not stop either.
    short = shared.run(first, texts, read)
    assert (short.rounds > 0).sum() == line["stopped"]
    assert trainings.problems_of(task, SIZE, short, first, texts, 2)[0]["right"] == line["stopped"]

    def overflow(*arguments, **more):
        raise OverflowError("too large")

    monkeypatch.setattr(shared, "run", overflow)
    line, runs = trainings.problems_of(task, SIZE, hand, first, texts, 2)
    assert line == {"problems": count, "overflow": True, "right": 0} and runs is None


def study_lines(trainings, model, task, capsys, change=None, **more):
    """The lines of the script for one made-up training of a task: the copies of its stages
    are the hand-written tables, with `change` for the copy of the last stage. More
    arguments:

    - `last` False: the training stops before its last stage.
    - `whole` False: the training has no whole numbers.
    - `bad`, `raises`: the check of the script is bad, or raises an `OverflowError`, for
      the kernels with these names.
    - `unit`: the unit of the pairs. `sets`: the number of the sets of examples that the
      training makes: the lesson, the test, and a set with other targets. `soft`: each
      example of the test is a soft one.
    - `quiet`: a given group and a neuron of it that is off in each example of the lesson.
    - `test_wrong`: the wrong examples of the test in the facts of the training.
    - `none`: the script makes no training of the chain.
    - `spoil`: one target of one example of the test is another number.
    - `no_fact`: the facts of the training do not have the wrong examples of the test.
    - `copies`: the folder of the argument `copies` of the script.
    - `directions`: "hand" for the maze with the order of the directions of the
      hand-written model. Without it, the tables have the order of the cells
      (`cell_order`), as the targets of the check of each input.
    - `cap`: the runs of a learned model have the limit of rounds of the full size.
    - `first`: the result is the line of the hand-written model and the line of the
      training. The check of the script has the limit of rounds of its call (`rounds`).
    """
    last, whole = more.pop("last", True), more.pop("whole", True)
    bad, raises = more.pop("bad", ()), more.pop("raises", ())
    unit, sets, soft = more.pop("unit", UNIT), more.pop("sets", 2), more.pop("soft", False)
    quiet, test_wrong = more.pop("quiet", None), more.pop("test_wrong", 0)
    none, directions = more.pop("none", False), more.pop("directions", "cells")
    spoil, no_fact = more.pop("spoil", False), more.pop("no_fact", False)
    copies, cap, first = more.pop("copies", None), more.pop("cap", False), more.pop("first", False)
    assert not more
    chain = inner.RULED_WRITES if task == "sudoku" else inner.ANSWER_MAZE[0]
    layout, narrow, tables = chain_of(model, task, chain)
    hand = {block.name: trained.hand(model, task, block) for block in narrow.blocks}
    if task == "maze" and directions == "cells":
        tables, hand = cell_order(tables), cell_order(hand)
    rng = np.random.default_rng(2)

    def examples_of(count, off=None):
        given = {
            name: (rng.random((count, narrow.width[name])) < 0.3).astype(np.float32)
            for name in narrow.given
        }
        if off is not None:
            given[off[0]][:, off[1]] = 0
        goals = forward(narrow, hand, given)[0]
        return given, {name: goal.astype(np.float32) for name, goal in goals.items()}

    lesson, test = examples_of(300, quiet), examples_of(100)
    if soft:
        test = (test[0], test[1] | {inner.SOFT: np.full((100, 1), 0.5, dtype=np.float32)})
    if spoil:
        name = next(iter(test[1]))
        test[1][name][17, 0] += 1
    stages = [["hidden"], ["writes"]]
    if task == "maze":
        stages = [["option"], ["can_move", "enters"], ["move"]]
    study = trainings.Study(task, unit, "cpu", 30, 2, copies, None, cap)

    def learn(layout, given, targets, keep=None, seed=None):
        for number, names in enumerate(stages if last else stages[:-1]):
            copy = {name: table.copy() for name, table in tables.items()}
            if change is not None and number == len(stages) - 1:
                change(copy, layout, narrow)
            keep(names, copy)
        return (dict(hand) if whole else None), {"rounds": [0]}

    def train(size, model, tasks, chains, seed):
        # A set after the test is not that of the test: here it has targets of 0.
        other = (test[0], {name: np.zeros_like(goal) for name, goal in test[1].items()})
        for examples in (lesson, test, other, other)[:sets]:
            study.given(layout, examples)
        if not none:
            study.learned(layout, *lesson, seed=seed + 7)
        learned = {(task, name): table for name, table in hand.items()} if whole else {}
        fact = {"chain": trainings.CHAINS[task], "exact": whole, "tried": [{"seed": seed + 7}]}
        return learned, [fact | ({} if no_fact else {"test_wrong_examples": test_wrong})]

    def made(layout, roles):
        # The examples of the training are made already. The inputs of the maze are roles.
        return roles if isinstance(roles, tuple) else inner.examples(layout, roles)

    def script(model, kernel, seed, size):
        if kernel.__name__ in raises:
            raise OverflowError("a number of the check is too large")
        line = {"good": kernel.__name__ not in bad, "kernel": kernel.__name__}
        return line | ({"rounds": shared.ROUNDS} if first else {})

    study.learn, study.train, study.made, study.script = learn, train, made, script
    capsys.readouterr()
    learned, facts = study.trained(SIZE, model, (task,), {}, seed=3)
    assert len(learned) == (len(hand) if whole else 0) and len(facts) == 1
    lines = [json.loads(text) for text in capsys.readouterr().out.splitlines()]
    assert len(lines) == 2 and lines[0]["model"] == "hand"
    assert lines[0]["script"]["kernel"] == "FastKernel" and lines[0]["passes"]
    assert lines[0]["problems"]["right"] == 30
    assert none or lines[1]["training"] == 10
    return tuple(lines) if first else lines[1]


def test_the_dense_puzzles_of_the_small_sudoku(trainings, model, first, monkeypatch):
    full = trainings.full_grids(2)
    assert full.shape == (288, 16) and len({tuple(grid) for grid in full}) == 288
    assert trainings.fits(full, np.zeros_like(full), 2).all()
    with pytest.raises(ValueError, match="for a Sudoku of 16 cells"):
        trainings.full_grids(3)
    quiz, answers = trainings.dense_puzzles(2)
    assert quiz.shape == answers.shape == (288 * 17, 16)
    assert np.array_equal(quiz[:288], full) and np.array_equal(answers[:288], full)
    one = quiz[288:]
    assert ((one == 0).sum(axis=1) == 1).all() and len({tuple(line) for line in one}) == 288 * 16
    # Each cell of each grid is the empty cell of one puzzle, with the grid as the answer.
    assert np.array_equal((one == 0).argmax(axis=1), np.tile(np.arange(16), 288))
    assert ((one == answers[288:]) | (one == 0)).all()
    assert np.array_equal(answers[288:].reshape(288, 16, 16)[:, 7], full)
    # 15 clues act on the last cell of this puzzle at one time.
    many = [4, 1, 3, 2, 2, 3, 1, 4, 3, 4, 2, 1, 1, 2, 4, 0]
    assert (quiz == many).all(axis=1).sum() == 1
    assert trainings.dense_of(first, 2, 2) == {"puzzles": 4896, "answer": 4896, "good": True}
    # A run with another grid, a run that does not stop and a run that fails are not good.
    real = shared.solve

    def changed(*arguments, **more):
        result = real(*arguments, **more)
        digits, rounds = result.digits.copy(), result.rounds.copy()
        done, failed = result.done.copy(), result.failed.copy()
        digits[[3, 300], 5] = digits[[3, 300], 5] % 4 + 1
        rounds[7], done[11], failed[13] = 0, False, True
        return dataclasses.replace(result, digits=digits, rounds=rounds, done=done, failed=failed)

    monkeypatch.setattr(shared, "solve", changed)
    assert trainings.dense_of(first, 2, 2) == {"puzzles": 4896, "answer": 4891, "good": False}
    monkeypatch.setattr(shared, "solve", real)
    # Sums that are wrong by 0.6 of a unit: 288 of the 4,896 runs or fewer have their answer.
    wrong = fine.Kernel(pairs_of(model, "sudoku", fine.learned_groups("sudoku"), UNIT, 307))
    line = trainings.dense_of(wrong, 2, 2)
    assert line["answer"] <= 288 and not line["good"]


def test_each_input_of_the_chain_of_the_maze(trainings):
    roles = trainings.maze_inputs(SIZE)
    cells = SIZE.rows * SIZE.columns
    count = (cells + 1) * 2**cells
    assert sorted(roles) == ["arrived", "can_move", "enters", "free", "here"]
    assert roles["here"].shape == roles["free"].shape == roles["enters"].shape == (count, cells)
    # No place in the first inputs, and one place in each other: with each set of free
    # cells, each one time.
    places = roles["here"].sum(axis=1)
    assert (places[: 2**cells] == 0).all() and (places[2**cells :] == 1).all()
    both = np.concatenate([roles["here"], roles["free"]], axis=1)
    assert len(np.unique(both, axis=0)) == count
    assert not roles["enters"][: 2**cells].any() and not roles["can_move"][: 2**cells].any()
    # The targets are those of the hand-written rule with the order of the cells.
    here, free = roles["here"][2**cells :], roles["free"][2**cells :]
    hand = trained.maze_roles(
        here, free, np.zeros_like(here), SIZE.rows, SIZE.columns, maze.CELL_ORDER
    )
    assert np.array_equal(roles["enters"][2**cells :], hand["enters"].astype(np.int64))
    moves = hand["can_move"].reshape(-1).astype(np.int64)
    assert np.array_equal(roles["can_move"][2**cells :, 0], moves) and 0 < moves.mean() < 1
    with pytest.raises(ValueError, match="for a maze of 16 cells or fewer"):
        trainings.maze_inputs(dataclasses.replace(SIZE, rows=17, columns=1))


def test_the_checks_of_the_scripts_count_the_good_runs(trainings, model, first, monkeypatch):
    """The check by runs of each task, with the hand-written model and with sums that are
    wrong by 0.6 of a unit. The limit of the rounds of a run is small here: a run of the
    wrong model can go on to the limit."""
    monkeypatch.setattr(shared, "ROUNDS", 3000)
    # The maze: the mazes of the acceptance of a seed, and the made-up mazes with a way.
    spec = importlib.util.spec_from_file_location(
        "fine_unit_wide_reads_test", FOLDER.parent / "wide_reads" / "train.py"
    )
    wide = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wide)
    kept = wide.FastKernel
    check = trainings.maze_script(wide, 20, 200, 30, 2)
    texts = fine.texts("maze", SIZE, 30, trainings.PROBLEMS + 3)
    runs = shared.run(first, texts, model.groups[fine.READ["maze"]], ROUNDS)
    ways = int(runs.active[:, -2].sum())
    assert 0 < ways < 30
    line = check(model, fast.FastKernel, 3, SIZE)
    assert line == {"mazes": 20, "ways": 20, "made_up": ways, "made_up_ways": ways, "good": True}
    # The runs have the kernel that the check gets: one for each of its two kinds of maze.
    built = []

    class Counted(fast.FastKernel):
        def __init__(self, *arguments, **more):
            built.append(self)
            super().__init__(*arguments, **more)

    assert check(model, Counted, 3, SIZE) == line and len(built) == 2
    wrong = pairs_of(model, "maze", fine.learned_groups("maze"), UNIT, 307)
    line = check(wrong, fine.Kernel, 3, SIZE)
    assert line["ways"] < 20 and line["made_up_ways"] < ways and not line["good"]
    assert (line["mazes"], line["made_up"]) == (20, ways) and wide.FastKernel is kept
    # One bad run of each kind of maze alone: the first call has the mazes of the
    # acceptance, and the second call has the made-up mazes.
    for bad in (1, 2):
        calls = []

        def good_mazes(model, grids, linked, threads, bad=bad):
            calls.append(len(grids))
            return len(grids) - (len(calls) == bad)

        monkeypatch.setattr(wide, "good_mazes", good_mazes)
        line = check(model, fast.FastKernel, 3, SIZE)
        assert calls == [20, ways] and not line["good"]
        assert (line["ways"], line["made_up_ways"]) == (20 - (bad == 1), ways - (bad == 2))
    monkeypatch.undo()
    monkeypatch.setattr(shared, "ROUNDS", 3000)
    # The Sudoku: the puzzles of a seed are drawn one time, with the arguments of the
    # comparison of the script.
    quiz, answers = trainings.dense_puzzles(2)
    quiz, answers, calls = quiz[288:400], answers[288:400], []

    def puzzles(*arguments):
        calls.append(arguments)
        return quiz, answers if arguments[3] == 1003 else np.roll(answers, 1, axis=0)

    learn = types.SimpleNamespace(
        plain=types.SimpleNamespace(boxes=lambda side: f"boxes of {side}"),
        tasks=types.SimpleNamespace(puzzles=puzzles),
    )
    check = trainings.sudoku_script(learn, 112, 2, 3)
    line = check(model, fast.FastKernel, 3, SIZE)
    assert line == {"puzzles": 112, "answer": 112, "guesses": 0, "good": True}
    assert check(model, fine.Kernel, 3, SIZE) == line
    assert calls == [("boxes of 4", "sudoku", 112, 1003, "comparison", 0.0, 0.0, 3)]
    wrong = pairs_of(model, "sudoku", fine.learned_groups("sudoku"), UNIT, 307)
    line = check(wrong, fine.Kernel, 3, SIZE)
    assert line["answer"] < 112 and not line["good"] and len(calls) == 1
    # Another seed has other puzzles: here with answers of other puzzles.
    line = check(model, fast.FastKernel, 4, SIZE)
    assert line["answer"] < 112 and not line["good"] and calls[1][3] == 1004


@pytest.mark.parametrize("task", ["sudoku", "maze"])
def test_the_lines_of_a_training_with_the_hand_written_tables(trainings, model, task, capsys):
    line = study_lines(trainings, model, task, capsys)
    assert line["seed"] == 3 and line["chain"] == trainings.CHAINS[task]
    # The model in fine steps fits: there is no simple model, and the whole numbers of
    # the training are its model.
    assert line["simple"] is None and line["export"] == {"model": "whole", "passes": True}
    assert line["fine_only"] == {"model": "fine", "passes": True}
    whole = line["whole"]
    right = {"problems": 30, "stopped": 30, "verdict": 30, "right": 30}
    assert whole["passes"] and whole["exact"] and whole["script"]["kernel"] == "Kernel"
    assert {key: whole["problems"][key] for key in right} == right
    assert whole["test_wrong_examples"] == 0 and "closest" not in whole
    # A sum of the hand-written rule is a whole number of units: one half from a threshold.
    # The model with the rounded weights is the same model here.
    near = None if task == "sudoku" else 0.5
    groups = {"sudoku": ["elim", "trail"], "maze": ["move"]}[task]
    for name in ("fine", "rounded"):
        second = line[name]
        assert second["passes"] and second["fits"] and second["unit"] == UNIT
        assert {key: second["problems"][key] for key in right} == right
        assert second["copy_mistakes"] == {"first": 0, "last": 0}
        assert second["lesson"] == {"examples": 300, "wrong": 0, "largest": 0.0, "nearest": near}
        assert second["test"] == {"examples": 100, "wrong": 0, "largest": 0.0, "nearest": near}
        assert second["closest"] == {group: {"on": CUT, "off": CUT} for group in groups}
        assert second["stages"][-1] == list(trainings.LAST[task])
        assert second["wrong_after_cycles"] == [0] and second["script"]["kernel"] == "Kernel"
    if task == "sudoku":
        # Each full grid, and each of them with one empty cell.
        dense = {"puzzles": 4896, "answer": 4896, "good": True}
        for name in ("whole", "fine", "rounded"):
            assert line[name].get("dense") == dense and "inputs" not in line[name]
    else:
        # Each input of the chain: 13 places of the search with each set of free cells.
        inputs = {"examples": 13 * 4096, "wrong": 0, "largest": 0.0}
        assert whole.get("inputs") == inputs | {"nearest": None}
        for name in ("fine", "rounded"):
            assert line[name].get("inputs") == inputs | {"nearest": 0.5}
            assert "dense" not in line[name] and "dense" not in whole
        # The hand-written model has another order of the directions than the targets of
        # the inputs, which have that of a training from mazes and their ways. The check
        # counts each input with another move, and the runs have the same verdicts.
        line = study_lines(trainings, model, task, capsys, directions="hand")
        cells = SIZE.rows * SIZE.columns
        free = ((np.arange(2**cells)[:, None] >> np.arange(cells)) & 1).astype(bool)
        here = np.repeat(np.eye(cells, dtype=bool), 2**cells, axis=0)
        free = np.tile(free, (cells, 1))
        moves = [
            trained.maze_roles(here, free, np.zeros_like(here), SIZE.rows, SIZE.columns, order)
            for order in (maze.DIRECTIONS, maze.CELL_ORDER)
        ]
        other = int((moves[0]["enters"] != moves[1]["enters"]).any(axis=1).sum())
        assert other == 7168
        for name in ("whole", "fine", "rounded"):
            inputs = line[name].get("inputs", {})
            assert inputs.get("wrong") == other and not line[name]["passes"]
            assert inputs["largest"] == 1 and line[name]["problems"]["right"] == 30
            assert line[name]["script"]["good"]
        assert line["fine"]["lesson"]["wrong"] == line["fine"]["test"]["wrong"] == 0
        assert line["export"] == {"model": "whole", "passes": False} and line["simple"] is None
        assert line["fine_only"] == {"model": "fine", "passes": False}


def test_each_limit_of_a_training_alone(trainings, model, capsys, monkeypatch):
    """The limit of the largest error of the examples, the limit of the nearest sum in the
    runs, and the limit of the nearest sum of an inner pair in the examples: each one
    alone decides if a training passes, with the two others far from their limits."""

    def by(amount):
        def change(copy, layout, narrow):
            copy["writes"][0, 0] += amount

        return change

    real = (fine.closest, fine.example_errors)

    def far(*arguments, **more):
        return np.full_like(real[0](*arguments, **more), CUT)

    monkeypatch.setattr(fine, "closest", far)
    line = study_lines(trainings, model, "sudoku", capsys, by(0.375))["fine"]
    assert (line["lesson"]["largest"], line["closest"]["elim"]["off"]) == (0.375, CUT)
    assert line["passes"]
    line = study_lines(trainings, model, "sudoku", capsys, by(0.4375))["fine"]
    assert (line["lesson"]["largest"], line["closest"]["elim"]["off"]) == (0.4375, CUT)
    assert not line["passes"] and (trainings.LARGEST, trainings.NEAR) == (0.4, 0.1)
    monkeypatch.setattr(fine, "closest", real[0])
    monkeypatch.setattr(fine, "example_errors", lambda *a, **more: (300, 0, 0.0, None))
    line = study_lines(trainings, model, "sudoku", capsys, by(0.375))["fine"]
    assert line["closest"]["elim"]["off"] == 64 and line["passes"]
    line = study_lines(trainings, model, "sudoku", capsys, by(0.4375))["fine"]
    assert line["closest"]["elim"]["off"] == 32 and not line["passes"]
    # The limit of the runs is for the steps themselves, and not for a rounded share: with
    # the unit 65,536, a distance of 6,553 steps is 0.09999 and does not pass.
    # One side of one pair of one group has this distance, and each other one is far.
    for steps, passes in ((6553, False), (6554, True)):
        for column, side in enumerate(("on", "off")):

            def near(kernel, *arguments, steps=steps, column=column, **more):
                found = np.full_like(real[0](kernel, *arguments, **more), 30000)
                pair = int(np.ravel(kernel.model.groups["sudoku.trail"])[5])
                found[list(kernel.model.low).index(pair), column] = steps
                return found

            monkeypatch.setattr(fine, "closest", near)
            line = study_lines(trainings, model, "sudoku", capsys, unit=65536)["fine"]
            assert line["closest"]["trail"] == {"on": 30000, "off": 30000} | {side: steps}
            assert line["closest"]["elim"] == {"on": 30000, "off": 30000}
            assert line["passes"] == passes and line["unit"] == 65536
    monkeypatch.setattr(fine, "closest", real[0])
    monkeypatch.setattr(fine, "example_errors", lambda *a, **more: (300, 0, 0.0, 51 / UNIT))
    assert not study_lines(trainings, model, "maze", capsys)["fine"]["passes"]
    monkeypatch.setattr(fine, "example_errors", lambda *a, **more: (300, 0, 0.0, 52 / UNIT))
    line = study_lines(trainings, model, "maze", capsys)["fine"]
    assert line["passes"] and line["lesson"]["nearest"] == round(52 / UNIT, 6)
    monkeypatch.setattr(fine, "example_errors", lambda *a, **more: (300, 1, 0.0, None))
    assert not study_lines(trainings, model, "maze", capsys)["fine"]["passes"]
    # A set with no example that counts does not pass.
    monkeypatch.setattr(fine, "example_errors", lambda *a, **more: (0, 0, 0.0, None))
    assert not study_lines(trainings, model, "sudoku", capsys)["fine"]["passes"]

    # A number of the examples that is too large: the line says so, with the numbers that
    # the model has already, and the model of the training has its own checks.
    def too_large(*arguments, **more):
        raise OverflowError("a sum is too large")

    monkeypatch.setattr(fine, "example_errors", too_large)
    line = study_lines(trainings, model, "sudoku", capsys)
    for name in ("fine", "rounded"):
        assert line[name]["failed"] == "OverflowError: a sum is too large"
        assert not line[name]["passes"] and line[name]["fits"] and "problems" not in line[name]
    assert line["whole"]["passes"]
    monkeypatch.setattr(fine, "example_errors", real[1])
    # One problem that is not right, and a bad check of the script: each one alone.
    line = study_lines(trainings, model, "maze", capsys, bad=("Kernel",))
    assert not line["whole"]["passes"] and not line["fine"]["passes"]
    assert line["fine"]["problems"]["right"] == line["whole"]["problems"]["right"] == 30
    problems = trainings.problems_of

    def one_less(*arguments):
        found, runs = problems(*arguments)
        # The line of the hand-written model has the other kernel.
        less = isinstance(arguments[3], fine.Kernel)
        return found | {"right": found["right"] - less}, runs

    monkeypatch.setattr(trainings, "problems_of", one_less)
    line = study_lines(trainings, model, "maze", capsys)
    assert not line["whole"]["passes"] and not line["fine"]["passes"]
    assert line["fine"]["script"]["good"] and line["fine"]["lesson"]["wrong"] == 0


def test_the_lines_of_a_training_that_does_not_pass(trainings, model, capsys, tmp_path):
    task = "sudoku"
    begin = 0

    def by(amount):
        """A weight of the first neuron of `writes` from its first source, wrong by this."""

        def change(copy, layout, narrow):
            copy["writes"][0, begin] += amount

        return change

    # An error of 0.25 is below the limits of the examples. The sum of the pair in the
    # runs then comes nearer to its threshold than 0.1 only if the error is above 0.4.
    line = study_lines(trainings, model, task, capsys, by(0.25))["fine"]
    assert line["lesson"]["largest"] == 0.25 and line["lesson"]["wrong"] == 0
    assert line["closest"]["elim"]["off"] == 128 and line["passes"]
    both = study_lines(trainings, model, task, capsys, by(0.4375))
    line = both["fine"]
    assert line["lesson"] == {"examples": 300, "wrong": 0, "largest": 0.4375, "nearest": None}
    assert line["problems"]["right"] == 30 and line["closest"]["elim"]["off"] == 32
    # A training counts an example as wrong from an error of 0.3: these are the examples
    # of the lesson with the changed source.
    mistakes = line["copy_mistakes"]
    assert not line["passes"] and mistakes["first"] == 0 and 60 < mistakes["last"] < 120
    # The model with the rounded weights has the whole number of the rule there: it passes.
    line = both["rounded"]
    assert line["lesson"]["largest"] == 0 and line["closest"]["elim"]["off"] == CUT
    assert line["passes"] and line["copy_mistakes"] == {"first": 0, "last": 0}
    both = study_lines(trainings, model, task, capsys, by(0.625))
    line = both["fine"]
    assert line["lesson"]["wrong"] > 0 and line["test"]["wrong"] > 0 and not line["passes"]
    # The rounded weight is one more than that of the rule.
    line = both["rounded"]
    assert line["lesson"]["largest"] == 1
    assert line["lesson"]["wrong"] == both["fine"]["lesson"]["wrong"]
    assert not line["passes"] and line["dense"]["answer"] < 4896
    # An error in the examples of the test alone: a neuron that is off in the lesson.
    line = study_lines(trainings, model, task, capsys, by(0.625), quiet=("naked", 0))["fine"]
    assert line["lesson"]["wrong"] == 0 and line["lesson"]["largest"] == 0
    assert line["test"]["wrong"] > 0 and not line["passes"]
    # A training with no examples of a test, or with soft examples only in it.
    line = study_lines(trainings, model, task, capsys, sets=1)
    assert line["fine"].get("failed") == line["rounded"].get("failed")
    assert line["fine"].get("failed") == "The training has no examples of a test."
    assert not line["fine"]["passes"] and line["whole"]["passes"]
    # The sets after the first two are not those of the lesson and of the test.
    line = study_lines(trainings, model, task, capsys, sets=4)["fine"]
    assert line["passes"] and line["test"]["wrong"] == 0 and line["test"]["examples"] == 100
    line = study_lines(trainings, model, task, capsys, soft=True)["fine"]
    assert line["test"] == {"examples": 0, "wrong": 0, "largest": 0.0, "nearest": None}
    assert line["lesson"]["examples"] == 300 and not line["passes"]
    # A check that raises is a failed check of its model, and the others go on.
    line = study_lines(trainings, model, task, capsys, raises=("Kernel",))
    for name in ("whole", "fine", "rounded"):
        failed = line[name].get("script", {})
        assert failed.get("failed") == "OverflowError: a number of the check is too large"
        assert not failed["good"] and "failed" not in line[name]
        assert not line[name]["passes"] and line[name]["dense"]["good"]
    # A wrong example of the test of the training: the whole numbers do not pass. They do
    # not pass without this number of the training either.
    line = study_lines(trainings, model, task, capsys, test_wrong=1)
    assert not line["whole"]["passes"] and line["whole"]["test_wrong_examples"] == 1
    assert line["fine"]["passes"] and line["whole"]["problems"]["right"] == 30
    line = study_lines(trainings, model, task, capsys, no_fact=True)
    assert not line["whole"]["passes"] and "test_wrong_examples" not in line["whole"]
    assert line["fine"]["passes"] and line["whole"]["dense"]["good"]
    # One wrong target of the test, with the tables of the rule: each other check is good.
    for name in ("fine", "rounded"):
        part = study_lines(trainings, model, task, capsys, spoil=True)[name]
        assert part["test"] == {"examples": 100, "wrong": 1, "largest": 1.0, "nearest": None}
        assert part["lesson"]["wrong"] == 0 and part["problems"]["right"] == 30
        assert part["dense"]["good"] and part["script"]["good"] and part["fits"]
        assert set(part["closest"]["elim"].values()) == {CUT} and not part["passes"]
    # The copy of the last stage of the training goes to the folder of `copies`.
    change = by(0.25)
    study_lines(trainings, model, task, capsys, change, copies=tmp_path / "kept")
    names = sorted(path.name for path in (tmp_path / "kept").glob("*"))
    assert names == ["sudoku_3_10.npz", "sudoku_3_learned.npz"]
    # The tables that the training script gave for the blocks of the task.
    kept = np.load(tmp_path / "kept" / "sudoku_3_learned.npz")
    narrow = chain_of(model, task, inner.RULED_WRITES)[1]
    hand = {block.name: trained.hand(model, task, block) for block in narrow.blocks}
    assert sorted(kept.files) == sorted(hand)
    assert all(np.array_equal(kept[name], hand[name]) for name in hand)
    # A training script that gives no table writes the copy only.
    study_lines(trainings, model, task, capsys, change, whole=False, copies=tmp_path / "one")
    assert [path.name for path in (tmp_path / "one").glob("*")] == ["sudoku_3_10.npz"]
    kept = np.load(tmp_path / "kept" / "sudoku_3_10.npz")
    layout, _, tables = chain_of(model, task, inner.RULED_WRITES)
    change(tables, layout, None)
    assert sorted(kept.files) == sorted(tables)
    assert all(np.array_equal(kept[name], tables[name]) for name in tables)
    weight = kept["writes"][0, begin]
    assert weight == tables["writes"][0, begin] and weight != np.rint(weight)
    # A script that makes no training of the chain says so.
    line = study_lines(trainings, model, task, capsys, none=True)
    assert line == {
        "seed": 3,
        "chain": "writes",
        "solved": {"writes": True},
        "failed": "The training script made no training of the chain.",
    }
    # A training that stops before its last stage, and a copy that is not of that stage.
    line = study_lines(trainings, model, task, capsys, last=False)
    assert line["fine"]["failed"] == "The training has no copy of its last stage."
    assert not line["fine"]["passes"] and line["fine"]["stages"] == [["hidden"]]
    assert line["whole"]["passes"] and line["rounded"] == line["fine"]
    # A model with no check of its places has no simple model.
    assert line["simple"] is None and line["export"] == {"model": "whole", "passes": True}
    assert line["fine_only"] == {"model": None, "passes": False}

    def inner_fraction(copy, layout, narrow):
        copy["hidden"][0, 0] += 0.5

    line = study_lines(trainings, model, task, capsys, inner_fraction)["fine"]
    assert "hidden has a weight that is no whole number" in line["failed"] and not line["passes"]

    def too_wide(copy, layout, narrow):
        free = np.flatnonzero(~copy["hidden"].any(axis=1))[:129]
        first = layout.columns(layout.blocks[1])["hidden_row"][0]
        for number, row in enumerate(free):
            copy["hidden"][row, number % 64] = 2 + number // 64
            copy["writes"][0, first + row] = 0.001

    # The examples are then those of the neurons of the training: 129 weights of 0.001.
    line = study_lines(trainings, model, task, capsys, too_wide)["fine"]
    assert line["in_use"] == {"hidden_row+hidden_column+hidden_box": 321}
    assert not line["fits"] and not line["passes"] and "problems" not in line
    assert line["lesson"]["wrong"] == 0 and 0 < line["lesson"]["largest"] < 0.5
    # A training with no whole numbers: the second model has its own checks.
    line = study_lines(trainings, model, task, capsys, whole=False)
    assert line["whole"] == {
        "exact": False,
        "tried": [{"seed": 10}],
        "test_wrong_examples": 0,
        "passes": False,
    }
    assert line["fine"]["passes"] and line["solved"] == {"writes": False}


def test_the_model_that_a_training_gives(trainings):
    """The rule reads `exact` of the whole numbers and `fits` of the two other models."""

    def both(whole, fine, simple=None):
        found = trainings.exports({"whole": whole, "fine": fine, "simple": simple})
        assert set(found) == {"export", "fine_only"}
        return found["export"], found["fine_only"]

    good, bad = {"fits": True, "passes": True}, {"fits": True, "passes": False}
    wide = {"fits": False, "passes": False}
    exact, stopped = {"exact": True, "passes": True}, {"exact": False, "passes": False}
    none = {"model": None, "passes": False}
    fits = {"model": "fine", "passes": True}
    assert both(exact, good) == ({"model": "whole", "passes": True}, fits)
    # The whole numbers of a training are its model, also if a check of them fails.
    wrong = {"exact": True, "passes": False}
    assert both(wrong, good)[0] == {"model": "whole", "passes": False}
    assert both(stopped, good)[0] == {"model": "fine", "passes": True}
    # A model in fine steps that fits is the model, also if it fails a check.
    assert both(stopped, bad, good) == ({"model": "fine", "passes": False},) * 2
    assert both(stopped, wide, good) == ({"model": "simple", "passes": True},) * 2
    assert both(stopped, wide, bad) == ({"model": "simple", "passes": False},) * 2
    assert both(stopped, wide, wide) == (none, none) == both(stopped, wide)
    assert both(exact, wide, wide) == ({"model": "whole", "passes": True}, none)
    # A model with no check of its places: a training with no copy of its last stage.
    assert both(stopped, {"failed": "no copy", "passes": False}) == (none, none)
    # A part that passes with no whole numbers of the lesson is not chosen.
    assert both({"exact": False, "passes": True}, wide)[0] == none


def test_the_simple_model_of_a_training_that_does_not_fit(
    trainings, model, capsys, monkeypatch, tmp_path
):
    task = "maze"
    saved = []
    real = np.savez
    monkeypatch.setattr(np, "savez", lambda *some, **more: saved.append(1) or real(*some, **more))

    def doubles(copy, layout, narrow):
        """20 more options, each with two times the output of an option of the rule. The
        option of the rule keeps a half of its output weights, and the new option has a
        quarter of them: each sum is the same."""
        used = np.flatnonzero(copy["option"][:48].any(axis=1))[:20]
        assert len(used) == 20 and not copy["option"][48:].any()
        for number, line in enumerate(used):
            copy["option"][48 + number] = 2 * copy["option"][line]
            copy["move"][:, 48 + number] = 0.25 * copy["move"][:, line]
            copy["move"][:, line] *= 0.5

    line = study_lines(trainings, model, task, capsys, doubles, whole=False, copies=tmp_path)
    # One copy: the simple model writes no copy of its own.
    assert len(saved) == 1 and len(list(tmp_path.iterdir())) == 1
    # The model in fine steps has 54 options for 48 places: it has the checks of its
    # examples only, with the neurons of the training.
    first = line["fine"]
    assert first["fits"] is False and not first["passes"] and "problems" not in first
    assert first["in_use"] == {"option": 54, "move": 34} and "simpler" not in first
    inputs = {"examples": 13 * 4096, "wrong": 0, "largest": 0.0, "nearest": 0.5}
    assert first["inputs"] == inputs and first["lesson"]["wrong"] == 0
    simple = line["simple"]
    assert simple["fits"] and "simpler" in simple
    assert simple["simpler"] == {
        "pools": {
            "option": {"in_use": 54, "silent": 0, "spare": 20, "weak": 0, "left": 34},
            "move": {"in_use": 34, "silent": 0, "spare": 0, "weak": 0, "left": 34},
        },
        "outputs": 0,
        "change": 0.0,
    }
    assert simple["fits"] and simple["passes"] and simple["in_use"] == {"option": 34, "move": 34}
    assert simple["places"] == {"option": 48, "move": 48} and simple["inputs"] == inputs
    assert simple["lesson"] == {"examples": 300, "wrong": 0, "largest": 0.0, "nearest": 0.5}
    assert simple["test"] == {"examples": 100, "wrong": 0, "largest": 0.0, "nearest": 0.5}
    assert simple["problems"]["right"] == 30 and simple["script"]["kernel"] == "Kernel"
    assert simple["closest"] == {"move": {"on": CUT, "off": CUT}}
    assert line["export"] == {"model": "simple", "passes": True} == line["fine_only"]
    # With whole numbers of the training, these are its model.
    line = study_lines(trainings, model, task, capsys, doubles)
    assert line["export"] == {"model": "whole", "passes": True} and line["simple"]["passes"]
    assert line["fine_only"] == {"model": "simple", "passes": True}
    # The simple model reads the inputs of the lesson. With the search never in the cell
    # 0 there, the two options of this cell and the two with two times their outputs are
    # silent, and the model is wrong for the inputs with the search in this cell: the
    # test and the check of each input have such inputs.
    line = study_lines(trainings, model, task, capsys, doubles, whole=False, quiet=("here", 0))
    simple = line["simple"]
    assert simple["fits"] and simple["simpler"]["outputs"] == 0
    assert simple["simpler"]["pools"]["option"] == {
        "in_use": 54,
        "silent": 4,
        "spare": 18,
        "weak": 0,
        "left": 32,
    }
    assert simple["lesson"]["wrong"] == 0 and simple["test"]["wrong"] > 0
    assert simple["inputs"]["wrong"] > 0 and not simple["passes"]
    assert line["fine"]["inputs"] == inputs and line["fine"]["test"]["wrong"] == 0
    assert line["export"] == {"model": "simple", "passes": False}

    def others(copy, layout, narrow):
        """20 more options with an output of their own: the search in a cell, or a free
        cell. A move of the rule reads each of them with one step."""
        used = np.flatnonzero(copy["option"][:48].any(axis=1))[:20]
        for number, line in enumerate(used):
            copy["option"][48 + number, number] = 1
            copy["move"][line, 48 + number] = 1 / UNIT

    # No option is silent or spare. Each has a part of one step in a sum: six of them
    # leave as weak neurons, and the simple model fits.
    line = study_lines(trainings, model, task, capsys, others, whole=False)
    simple = line["simple"]
    assert simple["fits"] and simple["simpler"]["pools"]["option"] == {
        "in_use": 54,
        "silent": 0,
        "spare": 0,
        "weak": 6,
        "left": 48,
    }
    assert simple["inputs"] == inputs | {"nearest": round((CUT - 1) / UNIT, 6)}
    assert simple["passes"] and line["export"] == {"model": "simple", "passes": True}

    def near_ones(copy, layout, narrow):
        """The 20 options with 0.45 of a unit each: the sum of a move that is off is then
        0.05 of a unit from the threshold, with or without one of them."""
        others(copy, layout, narrow)
        copy["move"][:, 48:68] *= 0.45 * UNIT

    # No option can leave: the simple model does not fit, and there is no model.
    line = study_lines(trainings, model, task, capsys, near_ones, whole=False)
    simple = line["simple"]
    assert simple["simpler"]["pools"]["option"] == {
        "in_use": 54,
        "silent": 0,
        "spare": 0,
        "weak": 0,
        "left": 54,
    }
    assert simple["fits"] is False and not simple["passes"] and "problems" not in simple
    assert simple["inputs"] == inputs | {"nearest": round((CUT - 230) / UNIT, 6)}
    none = {"model": None, "passes": False}
    assert line["export"] == none == line["fine_only"]
    # A simple model with an output of the lesson that is not the same does not pass.
    plain = fine.simpler

    def changed(*some):
        tables, facts = plain(*some)
        return tables, facts | {"outputs": 1}

    monkeypatch.setattr(fine, "simpler", changed)
    line = study_lines(trainings, model, task, capsys, doubles, whole=False)
    simple = line["simple"]
    assert simple["fits"] and simple["problems"]["right"] == 30 and simple["script"]["good"]
    assert simple["inputs"] == inputs and not simple["passes"]
    assert line["export"] == {"model": "simple", "passes": False} == line["fine_only"]


def test_the_runs_of_a_learned_model_have_a_limit_at_the_full_size(
    trainings, model, capsys, monkeypatch
):
    """With `cap`, a run of a learned model has `LONGER` times the rounds of the longest run
    of the hand-written model on the made-up problems of the seed, at most."""
    task, limit = "sudoku", shared.ROUNDS
    hand, line = study_lines(trainings, model, task, capsys, first=True)
    assert "longest" not in hand and "limit" not in hand
    assert hand["script"]["rounds"] == limit
    assert all(line[name]["script"]["rounds"] == limit for name in ("whole", "fine", "rounded"))
    hand, line = study_lines(trainings, model, task, capsys, cap=True, first=True)
    texts = fine.texts(task, SIZE, 30, trainings.PROBLEMS + 3)
    runs = shared.run(
        fast.FastKernel(model), texts, model.groups[fine.READ[task]], shared.ROUNDS, 2
    )
    longest = int(runs.rounds.max())
    assert trainings.LONGER == 20 and 0 < 20 * longest < limit
    assert (hand["longest"], hand["limit"]) == (longest, 20 * longest)
    # The hand-written model runs with the limit of the module, and each learned model
    # with the limit of the seed. The module has its limit again after the checks.
    assert hand["script"]["rounds"] == limit == shared.ROUNDS and hand["passes"]
    for name in ("whole", "fine", "rounded"):
        assert line[name]["script"]["rounds"] == 20 * longest and line[name]["passes"]
    assert line["export"] == {"model": "whole", "passes": True}
    # The limit is that of each run of a learned model. With 0 rounds, which a run does not
    # take as a limit, each learned model fails, and the module has its limit again. The
    # runs of the hand-written model are as before.
    monkeypatch.setattr(trainings, "LONGER", 0)
    low, line = study_lines(trainings, model, task, capsys, cap=True, first=True)
    assert low == hand | {"limit": 0}
    for name in ("whole", "fine", "rounded"):
        assert line[name]["failed"] == "ValueError: The limit of rounds must be 1 or more."
        assert not line[name]["passes"] and "script" not in line[name]
    assert line["export"] == {"model": "whole", "passes": False} and shared.ROUNDS == limit


def small_maze_training(model):
    """A made-up training of the chain `moves` with the sizes of the small model, for a
    run with a larger model: a maze of 5 by 6 cells. Return the layout of the training,
    its sites, the copy of its last stage, the sizes and the model of the run, its layout
    with the spare neurons, and the links of its grid.

    The copy is a rule with shared weights (`maze_rule` of the tests of `inner`), with
    two changes. The input weights of `move` are 1.25 times the whole numbers: the last
    stage has fractions. And two more kinds of move neurons have the input weights of the
    first two kinds: each reader has the weights 2 and -1 for such two neurons, and not
    the weight 1 for one."""
    from test_inner import maze_rule

    task = "maze"
    low = inner.Layout(task, inner.ANSWER_MAZE[0], inner.sizes_of(model, task), 2)
    links = maze_answers.known_links(SIZE.rows, SIZE.columns)
    sites = inner.sites_of(task, SIZE, low, None, None, links=links)[0]
    cells = SIZE.rows * SIZE.columns
    rule = maze_rule(low, SIZE.rows, SIZE.columns)
    copy = {name: table.astype(np.float64) for name, table in rule.items()}
    blocks = {block.name: block for block in low.blocks}
    for new, old in ((3, 0), (4, 1)):
        lines, first = new * cells + np.arange(cells), old * cells + np.arange(cells)
        copy["move"][lines] = copy["move"][first]
        for reader in ("can_move", "enters"):
            start = low.columns(blocks[reader])["move"][0]
            copy[reader][:, start + lines] = -copy[reader][:, start + first]
            copy[reader][:, start + first] *= 2
    copy["move"] *= 1.25
    size = shared.Sizes(2, 5, 6, 5, 8)
    large = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    full = inner.Layout(task, inner.ANSWER_MAZE[0], inner.sizes_of(large, task), 2)
    return low, sites, copy, size, large, full, maze_answers.known_links(size.rows, size.columns)


def test_a_training_of_a_smaller_size_goes_to_the_layout_of_the_model(trainings, model):
    """`Study.wider`: the tables in fine steps of a training with the sizes of a smaller
    model go to the layout of the model of the run, and then the inner neurons with the
    same input weights become one neuron."""
    task, pairs = "maze", ("move",)
    low, sites, copy, size, large, full, links = small_maze_training(model)

    def in_use(layout, tables):
        return {pool: int(live.sum()) for pool, live in inner._in_use(layout, tables).items()}

    # The copy is right in the states of the small maze, with the whole numbers for `move`.
    whole = {name: np.rint(table / (1.25 if name == "move" else 1)) for name, table in copy.items()}
    roles = inner.states_of(task, SIZE, 30, 3000, 0, seed=4)
    assert inner.wrong(low, whole, *inner.examples(low, roles), "cpu") == 0
    # Without `join`, the neurons with the same input weights stay: the tables have one
    # value for each class of the weights, and 5 kinds of move neurons in each cell.
    plain = fine.stepped(low, copy, UNIT, pairs, False)
    assert np.array_equal(plain["move"], np.rint(copy["move"] * UNIT))
    assert all(np.array_equal(plain[name], copy[name]) for name in ("option", "can_move", "enters"))
    assert in_use(low, plain) == {("option",): 4 * 12, ("move",): 5 * 12}
    assert same_tables(fine.joined(low, plain), fine.stepped(low, copy, UNIT, pairs))
    # The two more kinds leave. In the cell of the last row and the first column, two
    # times two option neurons have the same input weights: the cell has no cell below
    # it and none to its left. The two move neurons that read them are then the same too.
    assert in_use(low, fine.joined(low, plain)) == {("option",): 4 * 12 - 2, ("move",): 3 * 12 - 1}
    assert same_tables(plain, fine.stepped(low, copy, UNIT, pairs, join=False))
    # The study has the layout of the model, and the arguments of the search for its sites.
    study = trainings.Study(task, UNIT, "cpu", 30, 2)
    calls = []

    def sites_of(*some, **more):
        calls.append((some, more))
        return inner.sites_of(*some, **more)

    study.sites_of = sites_of
    study.layouts.append(full)
    study.sited.append((task, size, full.narrow(), (None, None), {"links": links}))
    one = {"layout": low, "sites": sites}
    wide = study.wider(one, plain)
    # The sites are those of the layout of the model with its spare neurons.
    assert calls == [((task, size, full, None, None), {"links": links})]
    assert {name: table.shape for name, table in wide.items()} == {
        "option": (240, 61),
        "move": (240, 240),
        "can_move": (1, 240),
        "enters": (60, 240),
    }
    # The model has 4 places of each kind in a cell. The 5 kinds of move neurons of the
    # training do not fit, and the 3 kinds that are left do. The same neurons of the one
    # cell in the corner are one neuron here too.
    apart = inner.widen(low, sites, plain, full, one["places"])
    assert in_use(full, apart) == {("option",): 120, ("move",): 150}
    assert fine.fitted(full, apart)[0] is None
    assert same_tables(wide, fine.joined(full, apart))
    tables, counts = fine.fitted(full, wide)
    assert counts == {"option": 118, "move": 89} and tables is not None
    # The model is right in the states of the larger maze, which no part of the training
    # read, in the layout with the spare neurons and in the places of the model.
    given, goals = inner.examples(full, inner.states_of(task, size, 30, 3000, 0, seed=3))
    for layout, used in ((full, wide), (full.narrow(), tables)):
        count, wrong, largest, nearest = fine.example_errors(
            layout, used, UNIT, given, goals, "cpu", pairs
        )
        assert count == len(next(iter(given.values()))) > 3000
        assert (wrong, largest, nearest) == (0, 0.0, 0.5)
    # The second call has the sites of the first one.
    again = study.wider(one, plain)
    assert len(calls) == 1 and same_tables(again, wide)
    # A layout of the model with too few neurons in a site, and a model with no sites.
    study.layouts[0] = inner.Layout(task, full.chain, inner.sizes_of(large, task), 1)
    with pytest.raises(ValueError, match="The layout of the model has too few neurons in a site."):
        study.wider({"layout": low, "sites": sites}, plain)
    study.sites_of = lambda *some, **more: (None, None, None, {"failed": "no grid"})
    with pytest.raises(ValueError, match="The layout of the model has no sites."):
        study.wider({"layout": low, "sites": sites}, plain)


def test_the_checks_of_a_training_of_a_smaller_size_are_those_of_the_model(trainings, model):
    """The models in fine steps of a training with the sizes of a smaller model: the copy
    is counted with the examples of the training, and each check has the layout, the
    lesson and the test of the model of the run."""
    task = "maze"
    low, sites, copy, size, large, full, links = small_maze_training(model)
    study = trainings.Study(task, UNIT, "cpu", 30, 2)
    lesson = inner.examples(full, inner.states_of(task, size, 30, 3000, 0, seed=3))
    test = inner.examples(full, inner.states_of(task, size, 10, 1000, 0, seed=8))
    study.examples += [lesson, test]
    study.layouts += [full, full]
    study.sited.append((task, size, full.narrow(), (None, None), {"links": links}))
    study.script = lambda model, kernel, seed, size: {"good": True, "kernel": kernel.__name__}
    given, targets = inner.examples(low, inner.states_of(task, SIZE, 30, 3000, 0, seed=4))
    stages = [["option"], ["can_move", "enters"], ["move"]]
    texts = fine.texts(task, size, 30, 5)
    read = large.groups[fine.READ[task]]
    hand = shared.run(fast.FastKernel(large), texts, read, shared.ROUNDS, 2)
    assert (hand.rounds > 0).all() and 0 < hand.active[:, -2].sum() < 30

    def second(**more):
        one = {"layout": low, "given": given, "targets": targets, "sites": sites, "seed": 7}
        one |= {"copies": [(names, copy) for names in stages], "facts": {"rounds": [0]}}
        return study.second(size, large, {}, one, texts, hand, 3, **more)

    sets = (("l", lesson), ("t", test))
    counts = {name: len(next(iter(some[0].values()))) for name, some in sets}
    assert counts["l"] > 3000 and counts["t"] > 1000 and len(next(iter(given.values()))) > 3000
    for more in ({}, {"rounded": True}):
        line = second(**more)
        assert "failed" not in line and line["passes"] and line["fits"]
        assert line["stages"] == stages and line["wrong_after_cycles"] == [0]
        # The copies are right in the examples of the training, as a training counts them.
        assert line["copy_mistakes"] == {"first": 0, "last": 0}
        # The neurons in use and the places are those of the model of 5 by 6 cells.
        assert line["in_use"] == {"option": 118, "move": 89}
        assert line["places"] == {"option": 120, "move": 120}
        right = {"wrong": 0, "largest": 0.0, "nearest": 0.5}
        assert line["lesson"] == {"examples": counts["l"]} | right
        assert line["test"] == {"examples": counts["t"]} | right
        # The check of each input is for a maze of 16 cells or fewer.
        assert "inputs" not in line and "simpler" not in line
        assert line["problems"]["right"] == line["problems"]["stopped"] == 30
        assert line["script"] == {"good": True, "kernel": "Kernel"}
    # The simple model has the lesson of the model too. The move neurons in use that give
    # 0 in each of its examples leave: a move out of the grid, at its border.
    plain = fine.stepped(low, copy, UNIT, ("move",), False)
    wide = study.wider({"layout": low, "sites": sites}, plain)
    counted = {name: value.astype(np.int64) for name, value in lesson[0].items()}
    fires = forward(full, wide, counted, ("move",), CUT)[1]["move"].any(axis=0)
    silent = int((inner._in_use(full, wide)[("move",)] & ~fires).sum())
    assert silent == 11
    line = second(simple=True)
    assert line["passes"] and line["simpler"]["outputs"] == 0
    assert line["simpler"]["pools"]["move"] == {
        "in_use": 89,
        "silent": silent,
        "spare": 0,
        "weak": 0,
        "left": 89 - silent,
    }
    # With one set of examples, the training has no test of the model.
    study.examples.pop()
    assert second()["failed"] == "The training has no examples of a test."
    study.examples.append(test)
    # A model with no sites gives no model in fine steps: the line has the reason.
    study.sites_of = lambda *some, **more: (None, None, None, {"failed": "no grid"})
    line = second()
    assert line["failed"] == "ValueError: The layout of the model has no sites."
    assert not line["passes"] and "fits" not in line


def test_the_script_keeps_a_training_and_reads_it_again(trainings, model, tmp_path, capsys):
    """With the folder `keep`, the result of a training of the chain of the question goes
    to a file. A later training with the same chain, options and examples reads the file."""
    task, folder = "sudoku", tmp_path / "logs=1" / "keep"
    layout, _, tables = chain_of(model, task, inner.RULED_WRITES)
    rng = np.random.default_rng(3)
    given = {name: rng.random((5, 3)).astype(np.float32) for name in ("cand", "row")}
    targets = {"writes": rng.random((5, 2)).astype(np.float32)}
    calls = []

    def learn(layout, given, targets, keep=None, **options):
        calls.append(options)
        if keep is not None:
            for names in (["hidden"], ["writes"]):
                keep(names, {name: table + len(calls) for name, table in tables.items()})
        return {"writes": np.arange(4) + len(calls)}, {"rounds": [len(calls)]}

    def run(layout=layout, given=given, targets=targets, keep=folder, only=False, **options):
        """A training of a new study. Return its result, its copies of the stages, the
        stages that the function `keep` of the caller got, and the lines of the script."""
        keep = None if keep is None else str(keep)
        study = trainings.Study(task, UNIT, "cpu", 30, 2, None, keep, False, only)
        study.learn, outer = learn, []
        capsys.readouterr()
        result = study.learned(
            layout, given, targets, keep=lambda *stage: outer.append(stage), **options
        )
        kept = [one["copies"] for one in study.trainings]
        return result, kept, outer, capsys.readouterr().out.splitlines()

    def files():
        return sorted(path.name for path in folder.iterdir()) if folder.exists() else []

    def same(one, two):
        (tables, facts), kept, outer, _ = one
        (other, more), again, called, _ = two
        stages = [(names, sorted(some)) for (names, some) in kept[0]]
        return (
            facts == more
            and same_tables(tables, other)
            and stages == [(names, sorted(some)) for (names, some) in again[0]]
            and all(same_tables(a[1], b[1]) for a, b in zip(kept[0], again[0], strict=True))
            and [names for names, _ in called] == [names for names, _ in outer]
            and all(same_tables(a[1], b[1]) for a, b in zip(outer, called, strict=True))
        )

    options = {"seed": 5, "steps": 10, "rate": 0.5, "loss": "group", "report": print}
    new = run(**options)
    (name,) = files()
    assert len(calls) == 1 and new[3] == []
    assert re.fullmatch(r"sudoku_5_[0-9a-f]{16}\.pickle", name)
    # The training got the options, and a function that keeps the copies of its stages:
    # the study has them, and the function of the caller has them too.
    assert calls[0] == options
    assert [names for names, _ in new[1][0]] == [["hidden"], ["writes"]] == [
        names for names, _ in new[2]
    ]
    assert new[0][1] == {"rounds": [1]} and np.array_equal(new[0][0]["writes"], np.arange(4) + 1)
    # The same training again: no call of the training, and the result of the file. An
    # option that is no number and no text does not count. The function of the notes
    # does not count with no notes too, where it is None.
    for more in ({}, {"report": len}, {"report": None}, {"sites": np.arange(3)}):
        again = run(**options | more)
        assert len(calls) == 1 and files() == [name] and same(new, again)
        assert [json.loads(line) for line in again[3]] == [{"seed": 5, "kept": name}]
    # Another seed, another option, other examples, and another chain: another file.
    other = inner.Layout(
        task, dataclasses.replace(inner.RULED_WRITES, rest=0.5), inner.sizes_of(model, task), 2
    )
    far = {key: value + (key == "row") for key, value in given.items()}
    goals = {"writes": targets["writes"] * 2}
    changes = (
        {"seed": 6},
        {"steps": 11},
        {"rate": 0.25},
        {"loss": "each"},
        {"quiet": None},
        {"given": far},
        {"targets": goals},
        {"layout": other},
    )
    for number, change in enumerate(changes, start=2):
        result = run(**options | change)
        assert len(calls) == number and len(files()) == number and result[3] == []
        assert result[0][1] == {"rounds": [number]}
        again = run(**options | change)
        assert len(calls) == number and len(files()) == number and same(result, again)
    assert sum(text.startswith("sudoku_6_") for text in files()) == 1
    # A study that only reads: a training of the folder is read, and the script stops for
    # a training that the folder does not have. It trains nothing and writes no file.
    count, before = len(calls), files()
    again = run(only=True, **options)
    assert same(new, again) and [json.loads(line) for line in again[3]] == [
        {"seed": 5, "kept": name}
    ]
    with pytest.raises(SystemExit, match=r"has no training sudoku_7_[0-9a-f]{16}\.pickle"):
        run(only=True, **options | {"seed": 7})
    assert len(calls) == count and files() == before
    # A file is whole when it is there: no part of a file stays.
    assert all(re.fullmatch(r"sudoku_[56]_[0-9a-f]{16}\.pickle", text) for text in files())
    # With no folder, each training runs, and no file is written.
    before = files()
    for number in (10, 11):
        result = run(keep=None, **options)
        assert len(calls) == number and result[3] == [] and files() == before
    # A training of another chain of the task runs as it is: the study keeps nothing.
    conflict = next(chain for chain in inner.CHAINS[task] if chain.name == "conflict")
    result = run(layout=inner.Layout(task, conflict, inner.sizes_of(model, task), 2), **options)
    assert len(calls) == 12 and files() == before and result[1] == [] and len(result[2]) == 2
    assert calls[-1] == options
    # Such a chain trains in a study that only reads, too.
    run(layout=inner.Layout(task, conflict, inner.sizes_of(model, task), 2), only=True, **options)
    assert len(calls) == 13 and files() == before


def test_the_script_of_the_trainings_checks_its_arguments(trainings, monkeypatch, capsys):
    calls = []

    def loaded(path, name):
        def main(**more):
            chain = more["writes"] if more else inner.ANSWER_MAZE[0]
            calls.append((path.name, path.parent.name, list(sys.argv[1:]), chain))
            calls.append((inner.learn, inner.train, inner.examples))

        return types.SimpleNamespace(main=main, ACCEPT=0)

    monkeypatch.setattr(trainings, "module_of", loaded)
    for name in ("learn", "train", "examples", "sites_of", "ANSWER_MAZE", "RULED_WRITES"):
        monkeypatch.setattr(inner, name, getattr(inner, name))
    real = (inner.learn, inner.train, inner.examples)

    def run(*arguments):
        """Run the script, and return the head of its log."""
        monkeypatch.setattr(sys, "argv", ["trainings.py", *arguments])
        capsys.readouterr()
        trainings.main()
        return capsys.readouterr().out.splitlines()[0]

    for arguments, text in (
        (("unit=4", "unit=8"), "twice"),
        (("task=sat",), "sudoku or maze"),
        (("device=gpu",), "cpu or cuda"),
        (("width=full",), "no argument `width`"),
        (("size=large",), "small or full"),
        (("task=maze", "notes=some.txt"), "`notes` is for the Sudoku"),
        (("unit=0",), "1 or more"),
        (("problems=0",), "1 or more"),
        (("rest=nan",), "`rest` is a share"),
        (("rest=-0.1",), "`rest` is a share"),
        (("rest=1",), "`rest` is a share"),
        (("rest=2",), "`rest` is a share"),
        (("rest=some",), "`rest` is a share"),
        (("give_up=-0.1",), "`give_up` is a share"),
        (("give_up=1.5",), "`give_up` is a share"),
        (("give_up=nan",), "`give_up` is a share"),
        (("give_up=off",), "`give_up` is a share"),
        (("train=never",), "`train` is yes or no"),
        (("train=no",), "needs the folder of the argument `keep`"),
    ):
        with pytest.raises(SystemExit, match=text):
            run(*arguments)
    assert not calls and (inner.learn, inner.train, inner.examples) == real
    head = run("seeds=400,401", "device=cuda", "threads=3")
    assert head == (
        "task sudoku, chain writes, unit 65536, rest 0.0, tries 1, problems 300, "
        "compare 2000, device cuda"
    )
    (file, folder, arguments, chain), patched = calls
    assert (file, folder) == ("learn.py", "never_both")
    small = trainings.SUDOKU["small"].split()
    assert arguments == [*small, "seeds=400,401", "device=cuda", "compare=0",
                         "threads=3", "workers=4"]
    assert chain == dataclasses.replace(inner.RULED_WRITES, tries=1)
    assert all(new != old for new, old in zip(patched, real, strict=True))
    # Without `give_up`, the chain has no share of its own for the stop of a training: the
    # share is that of the method. With it, the chain has this share after its other
    # options, and the head says so. The share 0 is no stop.
    options = inner.RULED_WRITES.options
    assert "give_up" not in dict(options) and inner.SHARED["give_up"] == 0.1
    head = run("seeds=400", "size=full", "give_up=0")
    assert head == (
        "task sudoku, chain writes, unit 65536, rest 0.0, tries 1, problems 300, "
        "compare 500, size full, give_up 0.0, device cpu"
    )
    assert calls[-2][3] == dataclasses.replace(
        inner.RULED_WRITES, tries=1, options=(*options, ("give_up", 0.0))
    )
    assert options and inner.RULED_WRITES.options == options
    run("seeds=400", "rest=0.02", "give_up=1")
    assert calls[-2][3].options == (*options, ("give_up", 1.0)) and calls[-2][3].rest == 0.02
    # A share of the chain itself leaves for the share of the argument.
    own = dataclasses.replace(inner.RULED_WRITES, options=(("give_up", 0.5), *options))
    monkeypatch.setattr(inner, "RULED_WRITES", own)
    run("seeds=400", "give_up=0.25")
    assert calls[-2][3].options == (*options, ("give_up", 0.25))
    run("seeds=400")
    assert calls[-2][3].options == (("give_up", 0.5), *options)
    monkeypatch.setattr(inner, "RULED_WRITES", dataclasses.replace(own, options=options))
    calls.clear()
    run("task=maze", "seeds=30", "rest=0.0")
    (file, folder, arguments, chain), _ = calls[-2:]
    assert (file, folder) == ("train.py", "maze_ways")
    assert arguments == ["size=small", "seeds=30", "device=cpu", "compare=0", "threads=4"]
    assert (chain.name, chain.tries, chain.rest) == ("moves", 1, 0.0)
    run("task=maze", "seeds=30", "rest=0.02")
    assert calls[-2][3].rest == 0.02
    # The chain of the maze, with the share of the argument.
    first = inner.ANSWER_MAZE[0]
    head = run("task=maze", "seeds=30", "give_up=0")
    assert head.endswith(", compare 200, give_up 0.0, device cpu")
    assert calls[-2][3].options == (*first.options, ("give_up", 0.0))
    assert "give_up" not in dict(first.options)
    # The name of the folder of the copies can have the sign `=`.
    made, real_study = [], trainings.Study
    monkeypatch.setattr(trainings, "Study", lambda *some: made.append(some) or real_study(*some))
    run("task=maze", "seeds=30", "copies=/logs/run=2/copies_maze_0.0")
    # The folder of the copies is the sixth argument of the study.
    assert made[-1][5] == "/logs/run=2/copies_maze_0.0"
    run("task=maze", "seeds=30")
    assert made[-1][5:] == (None, None, False, False)
    # The folder of the trainings, and the limit of the rounds of the full size.
    run("task=maze", "seeds=30", "size=full", "keep=/logs/run=2/keep")
    assert made[-1][5:] == (None, "/logs/run=2/keep", True, False)
    assert calls[-2][2][0] == "size=full"
    # A run that only reads the trainings of the folder.
    run("task=maze", "seeds=30", "keep=/logs/run=2/keep", "train=no")
    assert made[-1][5:] == (None, "/logs/run=2/keep", False, True)
    run("task=maze", "seeds=30", "keep=/logs/run=2/keep", "train=yes")
    assert made[-1][5:] == (None, "/logs/run=2/keep", False, False)
    assert inner.ANSWER_MAZE[1].name == "arrived" and len(inner.ANSWER_MAZE) == 2
