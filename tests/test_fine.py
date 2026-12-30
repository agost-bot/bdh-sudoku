"""Tests of the pairs of `fine.py` and of the scripts of `experiments/fine_unit`."""

import dataclasses
import importlib.util

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import fast, fine, kernel, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "fine_unit"
SIZE = fine.SIZES["small"][0]
# The limit of rounds of a run of the tests. The longest run of the hand-written model on
# these problems is much shorter. A model with a wrong sum can run with no end.
ROUNDS = 20_000
PROBLEMS = 40
# The unit of the tests and the threshold of its pairs: a sum of 256 or more gives 1.
UNIT = 512
CUT = 256


@pytest.fixture(scope="module")
def model():
    """The hand-written model of the small sizes."""
    return fine.hand_model("small")


@pytest.fixture(scope="module")
def first(model):
    return fast.FastKernel(model)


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


def pairs_of(model, task, groups, unit=1, size=0, signs=1):
    """The model with the groups of a task as pairs, with sums that are wrong by `size`."""
    neurons = fine.group_neurons(model, task, groups)
    on = model.groups[f"{task}.on"]
    extra = fine.bias_errors(neurons, on, size, signs) if size else None
    return fine.paired(model, neurons, on, unit, extra)


def test_the_threshold_of_a_pair_is_half_of_the_unit():
    assert [fine.cut_of(unit) for unit in (1, 2, 512, 65_536)] == [1, 1, CUT, 32_768]


def test_the_learned_groups_are_the_groups_of_the_blocks_with_no_count():
    every = fine.learned_groups("sudoku")
    assert len(every) == 15 and not set(every) & {"two_up", "three_up"}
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
    for task in trained.TASKS:
        named = {group for block in trained.BLOCKS[task] for group in block.targets}
        assert set(fine.AMOUNTS[task]) <= named
        assert set(fine.learned_groups(task)) == named - set(fine.AMOUNTS[task])


@pytest.mark.parametrize("task", trained.TASKS)
def test_a_pair_gives_the_output_of_the_rule_in_each_round(model, first, task):
    """The reference rounds of `kernel.py`, and not the C kernel: in a run with a guess, and
    for the maze and the formulas with a step back, the same neurons have an output in each
    round, with sums that are wrong by 255 of 512. The model with the pairs stops in the same
    round, by the same rule."""
    lines = texts_of(task)
    runs = shared.run(first, lines, model.groups[fine.READ[task]], ROUNDS)
    busy = runs.watched[:, 0] > 0
    if task != "sudoku":
        busy &= runs.watched[:, 1] > 0
    number = int(np.flatnonzero(busy)[0])
    rounds = int(runs.rounds[number])
    groups = fine.learned_groups(task)
    neurons = fine.group_neurons(model, task, groups)
    signs = np.random.default_rng(1).choice(np.array([-1, 1]), size=len(neurons))
    changed = pairs_of(model, task, groups, UNIT, CUT - 1, signs)
    assert changed.count == model.count + len(neurons)
    assert np.array_equal(changed.low, neurons)
    assert shared.sizes(changed) == SIZE
    tokens = shared.tokens_of(lines[number])
    one, two = kernel.sparse_start(model, tokens), kernel.sparse_start(changed, tokens)
    fired = np.zeros(model.count, dtype=bool)
    for step in range(rounds):
        before = one, two
        one, two = kernel.sparse_step(model, one), kernel.sparse_step(changed, two)
        y = two.y[: model.count].copy()
        y[changed.low] -= two.y[changed.over]
        assert np.array_equal(y > 0, one.y > 0), step
        assert y.min() >= 0
        fired |= one.y > 0
        if task == "maze":
            # No output of the maze is a count: each number is the same too.
            assert np.array_equal(y, one.y), step
        stops = [kernel.stopped(old, new) for old, new in zip(before, (one, two), strict=True)]
        assert stops == [step == rounds - 1] * 2
    # The run uses the pairs: neurons of each group of the pairs fire in it.
    for group in groups:
        assert fired[model.groups[f"{task}.{group}"]].any() or group in ("empty_cell", "no_place")


@pytest.mark.parametrize("task", trained.TASKS)
def test_an_error_below_one_half_changes_no_run_and_one_above_changes_runs(model, first, task):
    lines = texts_of(task)
    read = model.groups[fine.READ[task]]
    base = fine.trace(first, lines, read, ROUNDS)
    assert (base.runs.rounds > 0).all() and base.runs.watched[:, 0].sum() > 0
    groups = fine.learned_groups(task)

    def same(unit, size=0, signs=1):
        second = fast.FastKernel(pairs_of(model, task, groups, unit, size, signs))
        result = fine.compare(base, second, lines, read, ROUNDS)
        assert result["runs"] == result["stopped"] == PROBLEMS and not result["overflow"]
        assert result["same_outputs"] <= result["same_neurons"] <= result["same_end"]
        return result["same_neurons"]

    assert same(1) == same(UNIT) == same(65_536) == PROBLEMS
    # A sum of 0 with 255 more is below the threshold, and with 256 more it is not. A sum of
    # 512 with 256 less is the threshold, and with 257 less it is below it.
    assert same(UNIT, CUT - 1, 1) == PROBLEMS
    assert same(UNIT, CUT, 1) < PROBLEMS
    assert same(UNIT, CUT, -1) == PROBLEMS
    assert same(UNIT, CUT + 1, -1) < PROBLEMS
    signs = np.random.default_rng(2).choice(np.array([-1, 1]), size=len(base.largest))
    signs = signs[fine.group_neurons(model, task, groups)]
    assert same(UNIT, CUT - 1, signs) == PROBLEMS
    if task == "maze":
        # No output of the maze is a count: the output of each pair is the number of the
        # hand-written model too, in each round.
        second = fast.FastKernel(pairs_of(model, task, groups, UNIT, CUT - 1, signs))
        assert fine.compare(base, second, lines, read, ROUNDS)["same_outputs"] == PROBLEMS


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
    second = fast.FastKernel(grows)
    longest = int(base.runs.rounds.max())
    runs = shared.run(second, lines, read, 4 * longest)
    assert (runs.rounds <= 0).all()
    tokens = shared.tokens_of(lines[0])
    rounds = int(base.runs.rounds[0])
    for one, two in zip(
        fine.outputs(first, tokens, rounds), fine.outputs(second, tokens, rounds), strict=True
    ):
        assert np.array_equal(one, two) and len(one)
    result = fine.compare(base, second, lines, read, 4 * longest)
    assert result["stopped"] == 12 and result["same_end"] == result["same_neurons"] == 0


def test_the_counts_and_one_writer_alone_cannot_be_pairs(model, first):
    """The readers of the two counts of the Sudoku need the number. A neuron that writes a
    fact and the neuron that writes its copy on the level must be pairs together: the eraser
    takes back the number of the copy."""

    def same(task, groups):
        lines = texts_of(task)
        read = model.groups[fine.READ[task]]
        base = fine.trace(first, lines, read, ROUNDS)
        second = fast.FastKernel(pairs_of(model, task, groups))
        return fine.compare(base, second, lines, read, ROUNDS)

    assert same("sudoku", ("two_up",))["same_neurons"] == 0
    assert same("sudoku", ("pair", "open"))["same_neurons"] == PROBLEMS
    alone = same("sat", ("false",))
    assert alone["overflow"] and alone["same_end"] == alone["same_neurons"] == 0
    assert same("sat", ("trail",))["same_neurons"] < PROBLEMS
    together = same("sat", ("false", "trail"))
    assert together["same_neurons"] == PROBLEMS and together["backs"] > 0
    # The outputs of these writers are counts in the hand-written model, and 0 or 1 here.
    assert together["same_outputs"] < PROBLEMS


def test_paired_refuses_a_neuron_that_cannot_be_a_pair(model):
    on = model.groups["sudoku.on"]
    cell = model.groups["sudoku.naked"].ravel()[:1]
    with pytest.raises(ValueError, match="key of a synapse"):
        fine.paired(model, model.groups["depth"].ravel()[:1], on)
    with pytest.raises(ValueError, match="one pair only"):
        fine.paired(model, np.repeat(cell, 2), on)
    with pytest.raises(ValueError, match="threshold cannot be a pair"):
        fine.paired(model, on, on)
    with pytest.raises(ValueError, match="input from the text"):
        fine.paired(model, model.groups["tick"], on)
    with pytest.raises(ValueError, match="not in the model"):
        fine.paired(model, [model.count], on)
    with pytest.raises(ValueError, match="1 or more"):
        fine.paired(model, cell, on, unit=0)
    with pytest.raises(ValueError, match="extra edge"):
        fine.paired(model, cell, on, extra=(cell + 1, on, [1]))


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

    def edges(one, first, second, weight, neuron, end):
        mine = getattr(one, first if end == "to" else second) == neuron
        other = getattr(one, second if end == "to" else first)[mine]
        return dict(zip(other.tolist(), getattr(one, weight)[mine].tolist(), strict=True))

    gx, gy = ("gx_target", "gx_source", "gx_weight"), ("gy_target", "gy_value", "gy_weight")
    before = edges(model, *gx, low[0], "to")
    after_low, after_over = (edges(changed, *gx, neuron, "to") for neuron in (low[0], over))
    threshold = int(on.ravel()[0])
    scaled = {source: weight * unit for source, weight in before.items()}
    assert after_low == scaled | {threshold: scaled[threshold] + 1 - CUT}
    assert after_over == scaled | {threshold: scaled[threshold] - CUT}
    assert edges(changed, *gx, low[0], "from") == edges(model, *gx, low[0], "from") != {}
    readers = edges(model, *gx, low[0], "from")
    assert edges(changed, *gx, over, "from") == {one: -weight for one, weight in readers.items()}
    # The gate of this neuron reads its own value, with the weight -1. So the gate of each
    # of the two reads the value of both, with opposite weights.
    gate = edges(model, *gy, low[0], "to")
    assert gate[low[0]] == -1 and len(gate) > 1
    assert edges(changed, *gy, low[0], "to") == edges(changed, *gy, over, "to") == gate | {over: 1}
    gates = edges(model, *gy, low[0], "from")
    assert edges(changed, *gy, low[0], "from") == gates | {over: gates[low[0]]}
    opposite = {reader: -weight for reader, weight in gates.items()}
    assert edges(changed, *gy, over, "from") == opposite | {over: -gates[low[0]]}
    keys = [
        set(one.gs_key[one.gs_value == neuron].tolist())
        for one, neuron in ((model, low[0]), (changed, low[0]), (changed, over))
    ]
    assert keys[0] == keys[1] == keys[2] != set()
    assert changed.groups.keys() == model.groups.keys()


def test_the_errors_of_the_weights_of_a_neuron_add_up_to_their_size_at_most(model):
    block = trained.block_of("sudoku", "kinds")
    targets, sources = trained.neurons(model, "sudoku", block)
    largest = np.random.default_rng(3).integers(1, 4, size=len(sources))
    place = np.full(model.count, -1)
    place[sources] = np.arange(len(sources))
    row = np.full(model.count, -1)
    row[targets] = np.arange(len(targets))
    # 10 is small for the number of the sources: most of the errors are 0 then.
    assert len(sources) > 10
    for size in (10, 153, 100_000):
        edges = fine.weight_errors(model, "sudoku", block, size, np.random.default_rng(4), largest)
        assert set(edges[0].tolist()) == set(targets.tolist())
        assert set(edges[1].tolist()) <= set(sources.tolist())
        total = np.zeros(model.count, dtype=np.int64)
        np.add.at(total, edges[0], np.abs(edges[2]) * largest[place[edges[1]]])
        # The sizes of the errors of a neuron add up to the size, less a part that is
        # smaller than the largest output of a source.
        assert (total[targets] <= size).all() and (total[targets] > size - largest.max()).all()
        assert (edges[2] > 0).any() and (edges[2] < 0).any()
        # The sum of a neuron is wrong by the size at most, in each state of these outputs.
        values = np.random.default_rng(5).integers(0, largest + 1, size=(200, len(sources)))
        table = np.zeros((len(targets), len(sources)), dtype=np.int64)
        table[row[edges[0]], place[edges[1]]] = edges[2]
        assert np.abs(values @ table.T).max() <= size
        # In the state with the largest wrong sum, the sum is wrong by the sum of the sizes.
        worst = np.where(table[0] > 0, largest, 0)
        other = np.where(table[0] < 0, largest, 0)
        assert worst @ table[0] - other @ table[0] == total[targets[0]]


def test_the_errors_of_a_sum_are_edges_from_the_threshold_neuron():
    neurons, on = np.array([7, 9, 11]), np.array([3])
    assert [part.tolist() for part in fine.bias_errors(neurons, on, 5, -1)] == [
        [7, 9, 11],
        [3, 3, 3],
        [-5, -5, -5],
    ]
    assert fine.bias_errors(neurons, on, 5, np.array([1, -1, 1]))[2].tolist() == [5, -5, 5]


def test_the_made_up_puzzles_have_guesses_and_puzzles_with_no_answer(model, first):
    lines = texts_of("sudoku", 80)
    assert len(set(lines)) > 70
    runs = shared.run(first, lines, model.groups["sudoku.answer"], ROUNDS)
    done, failed = runs.active[:, -2], runs.active[:, -1]
    assert (runs.rounds > 0).all() and (done ^ failed).all()
    assert done.sum() >= 40 and failed.sum() >= 10 and runs.watched[:, 0].sum() >= 40
    # One puzzle of four is a puzzle of `trained.problems` with no change.
    drawn = trained.problems("sudoku", SIZE, 80, fine.SEED)
    same = [lines[k] == shared.sudoku_text(drawn[k]) for k in range(8)]
    assert same == [True, False, False, False] * 2


def test_the_script_of_the_list_says_what_the_readers_of_a_group_need(scripts, monkeypatch, capsys):
    lines = run(scripts["outputs"], monkeypatch, capsys, "size=small", "problems=24", "tasks=sat")
    assert lines[0].startswith("size small: Sizes(order=2, rows=3, columns=4, variables=5")
    assert lines[2].startswith("sat: 24 problems (22 different), 24 runs stopped, ")
    text = "\n".join(lines)
    assert text.count("as 0 or 1: 24 of 24 runs the same: 0 or 1 is enough") == 14
    assert text.count("the readers need more") == 4
    assert text.count("a number of a run does not fit into 64 bits") == 2
    assert "IT IS THE KEY" not in text
    start = "  force (block force, a sum with other inputs): largest output "
    place = next(number for number, line in enumerate(lines) if line.startswith(start))
    assert int(lines[place].removeprefix(start)) > 1
    assert lines[place + 1] == (
        "    edges to: false, trail | gates of: - | keys of its synapses: - | its gate: reads seen"
    )
    assert "  false and trail together" in lines
    with pytest.raises(SystemExit, match="usage"):
        run(scripts["outputs"], monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="usage"):
        run(scripts["outputs"], monkeypatch, capsys, "tasks=chess")


def test_the_script_of_the_errors_runs_each_case(scripts, monkeypatch, capsys):
    script = scripts["errors"]
    # A model with a wrong sum can run to the limit of rounds: a smaller limit for the test.
    monkeypatch.setitem(fine.ROUNDS, "small", ROUNDS)
    monkeypatch.setattr(script, "UNITS", (UNIT,))
    monkeypatch.setattr(script, "SHARES", (0.45,))
    lines = run(script, monkeypatch, capsys, "size=small", "problems=16", "tasks=maze")
    assert lines[2].startswith("maze: 16 problems (16 different), 16 runs stopped, ")
    assert lines[3] == "  border: 26 pairs, the groups can_move, arrived, visit, step"
    cases = [line for line in lines if line.startswith("    unit ")]
    # Two sets, with the test of the memory and without it: 8 cases each.
    assert len(cases) == 4 * 8
    assert [line.split(": ")[0].strip() for line in cases[:8]] == [
        "unit 1, no error",
        "unit 512, no error",
        "unit 512, error 0.45, too large",
        "unit 512, error 0.45, too small",
        "unit 512, error 0.45, random signs",
        "unit 512, error 0.45, random weights",
        "unit 512, error 0.60, too large, must change runs",
        "unit 512, error 0.60, too small, must change runs",
    ]
    planted = [line for line in cases if "must change runs" in line]
    assert all(line.endswith(": 16 of 16 runs the same") for line in cases if line not in planted)
    assert len(planted) == 8 and all(": 0 of 16 runs the same" in line for line in planted)
    with pytest.raises(SystemExit, match="usage"):
        run(script, monkeypatch, capsys, "problems=0")
