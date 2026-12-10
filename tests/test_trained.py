"""Tests of the rules that the model for three tasks learns from the normal programs.

The tests train a small model on the CPU: a Sudoku of 16 cells, a maze of 3 rows and 4 columns,
and formulas with 5 variables. They compare the teacher of the training with the three normal
programs and with the hand-written weights, and they run the trained model against the programs.
"""

import json
import types

import numpy as np
import pytest
from made_up import random_clues, random_solutions

from bdh_sudoku.backtracking import circuit, maze, sat, shared, trained
from bdh_sudoku.backtracking import trained_report as report
from bdh_sudoku.backtracking.fast import FastKernel
from bdh_sudoku.backtracking.search import search

# A limit of rounds for the runs of the tests: an endless run fails a test and does not block it.
LIMIT = 5_000_000

# The sizes of the small model.
SIZE = shared.Sizes(2, 3, 4, 5, 8)

# The blocks of the small model whose learned weights are not the hand-written weights. They
# give the same numbers in each example (see `test_the_training_learns_each_block_exactly`).
OTHER_WEIGHTS = {
    ("sudoku", "kinds"),
    ("sudoku", "pick_open"),
    ("sudoku", "can_branch"),
    ("maze", "move"),
    ("maze", "can_move"),
}


def build(size):
    return shared.build(size.rows, size.columns, size.variables, size.clauses, order=size.order)


@pytest.fixture(scope="module")
def written():
    """The small model with the hand-written weights."""
    return build(SIZE)


@pytest.fixture(scope="module")
def lesson():
    """The learned weights of the small model and the facts of the training, on the CPU."""
    numbers = {"searches": 150, "random": 10_000, "practice": 10_000}
    return trained.train(SIZE, steps=1500, batch=1024, device="cpu", **numbers)


def block_of(task, name):
    return next(block for block in trained.BLOCKS[task] if block.name == name)


def hand_store(*sizes):
    """Return a store with the hand-written weights of the models with these sizes."""
    store = {}
    for size in sizes:
        model = build(size)
        for task in trained.TASKS:
            store[trained.key(task, size)] = {
                block.name: trained.hand(model, task, block) for block in trained.BLOCKS[task]
            }
    return store


def edges(model):
    """Return the edges of gx of a model as a set of (target, source, weight)."""
    return set(zip(model.gx_target.tolist(), model.gx_source.tolist(), model.gx_weight.tolist()))


def test_the_steps_make_the_guesses_of_the_programs():
    for order in (2, 3):
        puzzles, grids = trained.sudoku_puzzles(12, order, seed=3)
        assert puzzles.shape == grids.shape == (12, order**4)
        assert ((puzzles == 0) | (puzzles == grids)).all() and (puzzles == 0).any()
        for clues in puzzles:
            mine, theirs = [], []
            answer, states = trained.sudoku_steps(clues, order, mine)
            solution = search(clues, order=order, events=theirs)[0]
            assert mine == theirs and (answer == solution).all()
            side = order * order
            assert states["alive"].shape == (len(states["decide"]), side * side, side)
            # The first state has the clues, and each state after a guess has this guess.
            assert states["recall"][0].sum() == (clues > 0).sum() and not states["recall"][1:].any()
            assert states["decide"].sum() == sum(kind == "guess" for kind, _, _ in mine)
    # Two clues with the same digit in one row: there is no solution.
    clues = np.zeros(16, dtype=np.uint8)
    clues[:2] = 1
    mine, theirs = [], []
    assert trained.sudoku_steps(clues, 2, mine)[0] is None
    assert search(clues, order=2, events=theirs)[0] is None and mine == theirs

    size = shared.Sizes(2, 5, 7, 9, 30)
    moved = solved = 0
    for grid in trained.problems("maze", size, 60, seed=4):
        mine, theirs = [], []
        way, states = trained.maze_steps(grid, mine)
        assert way == maze.escape(grid, events=theirs) and mine == theirs
        assert states["here"].sum(axis=1).tolist() == [1] * len(states["here"])
        moved += bool(mine)
        solved += way is not None
    assert moved > 40 and 10 < solved < 60

    solvable = guessed = 0
    for formula in trained.problems("sat", size, 80, seed=5):
        mine, theirs = [], []
        values, states = trained.sat_steps(formula, size.variables, size.clauses, mine)
        assert values == sat.dpll(formula, size.variables, events=theirs) and mine == theirs
        assert states["tight"].shape == (len(states["alive"]), size.clauses)
        solvable += values is not None
        guessed += bool(mine)
    assert 10 < solvable < 80 and guessed > 40
    with pytest.raises(ValueError, match="2 clauses at most"):
        trained.sat_steps([[1], [2], [3]], 3, 2)


def test_the_roles_are_the_numbers_of_the_hand_written_neurons(written):
    """The teacher of the training and the hand-written weights give the same numbers."""
    for task in trained.TASKS:
        roles = trained.task_roles(task, SIZE, searches=40, random=3000, seed=21)
        for block in trained.BLOCKS[task]:
            sets = [trained.examples(block, roles)]
            more = trained.practice(task, block, SIZE, 2000, seed=22)
            assert (more is None) == (not block.practice)
            if more is not None:
                sets.append(trained.examples(block, more))
            weights = trained.hand(written, task, block)
            for inputs, targets in sets:
                x = inputs.astype(np.int64) @ weights.T
                assert ((x if block.linear else np.maximum(x, 0)) == targets).all(), block.name
                assert targets.any() and inputs.shape[1] == weights.shape[1]
                assert not block.bias or (inputs[:, -1] == 1).all()
    # A block reads only its source groups. The other inputs of its neurons stay hand-written.
    assert trained.other_inputs(written, "sudoku", block_of("sudoku", "naked")) == 0
    assert trained.other_inputs(written, "sudoku", block_of("sudoku", "writes")) > 0
    assert trained.other_inputs(written, "maze", block_of("maze", "enters")) > 0
    targets, sources = trained.neurons(written, "maze", block_of("maze", "option"))
    assert sources[-1] == written.groups["maze.on"] and len(targets) == 3 * 4 * 4


def test_the_made_up_examples():
    states = trained.sudoku_random(600, 2, seed=31)
    assert {name: value.shape for name, value in states.items()} == {
        "alive": (600, 16, 4),
        "recall": (600, 16, 4),
        "decide": (600, 16, 4),
    }
    roles = trained.roles_of("sudoku", states, {"order": 2})
    kind = np.minimum(np.arange(600) % 6, 3)
    sound = roles["sound"][:, 0]
    # A correct grid with more candidates has no conflict. One fault makes a conflict.
    assert sound[kind == 1].all() and not sound[kind == 2].any()
    assert sound[kind == 0].mean() < 0.5
    # In the states for the choice of the guess, each cell is the picked cell in some states.
    picked = (roles["pick_pair"] + roles["pick_open"])[kind == 3]
    assert picked.sum(axis=1).max() == 1 and picked.any(axis=0).all()
    assert roles["pick_pair"][kind == 3].any() and roles["pick_open"][kind == 3].any()
    assert states["decide"].sum(axis=(1, 2)).max() == 1 and states["recall"].any()

    picks = trained.sudoku_picks(4000, 2, seed=32)
    assert (picks["pair"] <= picks["open"]).all()
    assert picks["pick_pair"].sum(axis=1).max() == picks["pick_open"].sum(axis=1).max() == 1
    assert not (picks["pick_pair"].any(axis=1) & picks["pick_open"].any(axis=1)).any()
    # Each pair of cells is alone in some examples.
    two = picks["open"][picks["open"].sum(axis=1) == 2]
    assert len(np.unique(two, axis=0)) == 16 * 15 // 2

    digits = trained.sudoku_digits(4000, 2, seed=33)
    marks = digits["pick_pair"] + digits["pick_open"]
    assert marks.max() == 1 and (marks.sum(axis=1) > 1).mean() > 0.5
    assert (digits["branch"] <= digits["cand"]).all() and digits["branch"].any(axis=0)[:3].all()
    # No neuron for the last digit of a cell fires: a guess is the smallest of 2 candidates.
    assert digits["branch"].reshape(-1, 16, 4)[:, :, :3].any() and digits["branch"].any()

    places = trained.maze_places(2000, 3, 4, seed=34)
    assert (places["here"].sum(axis=1) > 1).mean() > 0.5 and places["option"].any(axis=0).sum() > 30
    for name, cells in (("maze", 12), ("sat", 10)):
        random = trained.random_states(name, SIZE, 500, seed=35)
        assert len(random["alive" if name == "sat" else "here"]) == 500
        assert random["alive" if name == "sat" else "free"].shape == (500, cells)

    for grid in trained.problems("maze", SIZE, 30, seed=36):
        assert grid.shape == (3, 4)
        assert (grid == maze.START).sum() == (grid == maze.GOAL).sum() == 1
    for formula in trained.problems("sat", SIZE, 30, seed=37):
        assert len(sat.literals_of(formula, SIZE.variables)) <= SIZE.clauses
    assert len(trained.problems("sudoku", SIZE, 7, seed=38)) == 7
    # A search gives a part of its states only.
    few = trained.search_states("maze", SIZE, 20, seed=39, keep=3)
    assert 20 <= len(few["here"]) <= 60
    assert len(trained.search_states("maze", SIZE, 20, seed=39)["here"]) > len(few["here"])


def test_the_training_of_one_block():
    rng = np.random.default_rng(41)
    inputs = (rng.random((4000, 7)) < 0.5).astype(np.int8)
    inputs[:, -1] = 1
    # A neuron that fires if the first two inputs are active, and a neuron that counts.
    both = np.maximum(inputs[:, 0] + inputs[:, 1] - 1, 0)
    count = np.maximum(inputs[:, 2:5].sum(axis=1) - 1, 0)
    targets = np.stack([both, count], axis=1).astype(np.int8)
    weights = trained.learn(inputs, targets, linear=False, steps=1000, batch=512, device="cpu")
    assert weights.dtype == np.int64
    assert weights.tolist() == [[1, 1, 0, 0, 0, 0, -1], [0, 0, 1, 1, 1, 0, -1]]
    assert trained.wrong(weights, inputs, targets, False, "cpu") == (0, 0)
    weights[0, 0] = 2
    examples, values = trained.wrong(weights, inputs, targets, False, "cpu")
    assert examples == values == int(inputs[:, 0].sum())
    # A block that learns a sum with no relu.
    sums = np.stack([2 * inputs[:, 0] + inputs[:, 3], inputs[:, 5] - inputs[:, 1]], axis=1)
    weights = trained.learn(inputs[:, :6], sums, linear=True, steps=1000, batch=512, device="cpu")
    assert weights.tolist() == [[2, 0, 0, 1, 0, 0], [0, -1, 0, 0, 0, 1]]
    assert trained.wrong(weights, inputs[:, :6], sums, True, "cpu") == (0, 0)
    assert trained.wrong(weights, inputs[:, :6], sums, False, "cpu")[0] > 0


def test_the_training_learns_each_block_exactly(lesson, written):
    learned, facts = lesson
    names = [(task, block.name) for task in trained.TASKS for block in trained.BLOCKS[task]]
    assert list(learned) == [(fact["task"], fact["block"]) for fact in facts] == names
    for fact in facts:
        # The rounded weights give each example exactly: the examples of the training, and
        # the examples of the test, which the training did not see.
        assert fact["wrong_examples"] == fact["wrong_values"] == 0, fact
        assert fact["test_wrong_examples"] == fact["test_wrong_values"] == 0, fact
        assert fact["examples"] > fact["test_examples"] > 1000 and fact["weights"] > 0
    for task in trained.TASKS:
        blocks = {name: weights for (other, name), weights in learned.items() if other == task}
        for fact in trained.against_hand(written, task, blocks):
            # Most blocks learn the hand-written weights. The other blocks learn weights
            # that are different and give the same numbers.
            other = (task, fact["block"]) in OTHER_WEIGHTS
            assert (fact["differ"] > 0) == other, fact
            assert fact["hand_weights"] > 0
    # Two of these blocks. A cell with 2 candidates has `two_up` 1 and `three_up` 0, and one
    # with 3 candidates has 2 and 1. The hand-written weight from `three_up` is -4. The
    # training finds that -2 is sufficient.
    kinds = learned["sudoku", "kinds"]
    assert kinds[0, 0] == 1 and kinds[0, 16] == -2
    assert trained.hand(written, "sudoku", block_of("sudoku", "kinds"))[0, 16] == -4
    # `pick_open` of a cell needs no weight from `pair` of a cell before it: `open` of this
    # cell stops it already. The hand-written weights have -1 from each `pair`.
    pick_open = learned["sudoku", "pick_open"]
    assert not pick_open[5, 16 : 16 + 5].any() and (pick_open[5, 16 + 5 :] == -1).all()
    assert (pick_open[5, :5] == -1).all() and pick_open[5, 5] == 1 and not pick_open[5, 6:16].any()


def test_the_trained_model_makes_the_guesses_of_the_programs(lesson, written):
    model = trained.wire(written, lesson[0])
    assert model.count == written.count and model.groups.keys() == written.groups.keys()
    assert edges(model) != edges(written)
    inside = sum(int(np.count_nonzero(weights)) for weights in lesson[0].values())
    # More than a half of the edges of gx are learned. The other graphs are the hand-written
    # ones.
    assert inside > len(model.gx_weight) / 2
    for name in ("gy_target", "gy_value", "gy_weight", "gs_value", "gs_key", "encoder", "drive"):
        assert (getattr(model, name) == getattr(written, name)).all()
    fast, alone = FastKernel(model), FastKernel(circuit.build(order=2))

    clues = trained.sudoku_puzzles(60, 2, seed=51, least=0.1, most=0.4)[0]
    answers = np.stack([search(line, order=2)[0] for line in clues])
    counts = shared.compare_puzzles(fast, alone, clues, answers, 60, LIMIT)
    assert counts["puzzles"] == counts["stopped"] == counts["solved"] == 60
    assert counts["same_as_alone"] == counts["compared_guesses"] == counts["same_guesses"] == 60
    assert counts["guesses_max"] > 0

    mazes = maze.random_mazes(300, 3, 4, seed=52)
    counts = shared.compare_mazes(fast, mazes, LIMIT)
    assert counts["mazes"] == counts["stopped"] == 300
    assert counts["same_answer"] == counts["same_moves"] == 300 and 50 < counts["way_out"] < 300

    formulas = sat.mixed_formulas(150, 5, 0, 8, seed=53)
    formulas += sat.random_formulas(150, 5, 5, 8, seed=54)
    counts = shared.compare_formulas(fast, formulas, LIMIT)
    assert counts["formulas"] == counts["stopped"] == 300
    assert counts["same_answer"] == counts["same_guesses"] == 300
    assert counts["satisfied"] == counts["solvable"] and 100 < counts["solvable"] < 300


def test_the_experiment_with_the_kinds_of_examples():
    seen = []
    numbers = {"searches": 60, "random": 4000, "practice": 4000}
    options = {"steps": 600, "batch": 512, "patience": 1, "device": "cpu"}
    facts = trained.kinds(SIZE, ("maze",), report=seen.append, **numbers, **options)
    assert seen == facts
    # A block has one training for each set of kinds, and none with practice examples if it
    # has none.
    assert [(fact["block"], tuple(fact["with"])) for fact in facts] == [
        (block.name, chosen)
        for block in trained.BLOCKS["maze"]
        for chosen in trained.SETS
        if block.practice or "practice" not in chosen
    ]
    for fact in facts:
        block = block_of("maze", fact["block"])
        last = len(fact["with"]) == (3 if block.practice else 2)
        assert list(fact["tests"]) == list(trained.KINDS[: 3 if block.practice else 2])
        assert fact["tests"]["random"]["examples"] == 800
        assert not block.practice or fact["tests"]["practice"]["examples"] == 800
        assert fact["task"] == "maze" and fact["wrong_examples"] == 0
        # The examples of each more kind come to the ones before.
        more = 4000 * (len(fact["with"]) - 1)
        assert fact["examples"] == facts[0]["examples"] + more > more
        # With each kind of example, a block is exact in each test.
        assert not last or not any(part["wrong_examples"] for part in fact["tests"].values())
    # `option` learns a wrong rule from the states of searches: it is right in these states,
    # and wrong in most practice examples.
    assert facts[0]["tests"]["practice"]["wrong_examples"] > 400
    assert facts[1]["tests"]["practice"]["wrong_examples"] > 400

    result = {"blocks": facts}
    table = report.kinds_table(result).splitlines()
    assert table[0] == (
        "| Examples of the training | Test: other states of searches | "
        "Test: other random states | Test: other practice examples |"
    )
    assert table[2].startswith("| States of searches | ") and table[2].endswith("| 0 of 2 |")
    assert table[4] == (
        "| States of searches, random states, practice examples | 5 of 5 | 5 of 5 | 2 of 2 |"
    )
    blocks = report.kinds_blocks_table(result)
    assert "| The maze | `option` | " in blocks and "practice examples 8" in blocks
    # A block that is exact in each test of each training is not in the second table.
    assert "`arrived`" not in blocks
    assert report._share({"wrong_examples": 1, "examples": 100_000}) == "<0.01%"
    assert report._share({"wrong_examples": 25, "examples": 1000}) == "2.5%"


def test_the_texts_of_the_notebook(lesson, written):
    learned, facts = lesson
    text = report.small_text(written, learned, facts)
    assert "1,725 neurons" in text and "**24 of the 24 blocks give" in text
    assert "19 blocks learned the hand-written weights" in text
    parts = report.parts_text(written, learned)
    assert "**782** of them are rule neurons" in parts
    assert "712 inputs of rule neurons from the search and from the memory" in parts
    assert f"gx has {len(written.gx_weight):,} edges" in parts
    for task in trained.TASKS:
        table = report.blocks_table(task)
        assert len(table.splitlines()) == 2 + len(trained.BLOCKS[task])
    assert "| `option` | The search is in the cell" in report.blocks_table("maze")
    assert "`here`, `free` and a threshold | the input x | yes |" in report.blocks_table("maze")
    assert "| a sum, a part of the input | no |" in report.blocks_table("sat")
    assert set(report.MEANING) == {
        (task, block.name) for task in trained.TASKS for block in trained.BLOCKS[task]
    }

    naked = report.neuron_text(written, "sudoku", "naked", learned["sudoku", "naked"], 0)
    assert "The neuron `sudoku.naked[0,0]` can read 64 neurons" in naked
    assert "- weight +1 from `sudoku.cand[0,0]`\n- weight -1 from `sudoku.cand[0,1]`" in naked
    move = report.neuron_text(written, "maze", "move", learned["maze", "move"], 22)
    assert "- weight -1 from `maze.option[5,0]`, `maze.option[5,1]`" in move

    # The third state of the search of the maze of the notebook.
    grid, roles = report.maze_example(report.MAZE, 2)
    assert grid.shape == (3, 4)
    table = report.roles_table(written, "maze", roles, ("here", "option", "move", "can_move"))
    assert "| `here` | 12 | `maze.here[5]` |" in table
    assert "| `option` | 48 | `maze.option[5,1]`, `maze.option[5,2]` |" in table
    assert "| `move` | 48 | `maze.move[5,1]` |" in table
    sudoku = trained.roles_of("sudoku", trained.sudoku_random(6, 2, seed=81), {"order": 2})
    counts = report.roles_table(written, "sudoku", sudoku, ("two_up", "pick_pair"), 3)
    assert " = 2" in counts or " = 3" in counts
    figure, caption = report.maze_figure(report.MAZE, 2)
    assert figure.get_label() == "trained_maze_examples" and "A dot is a place" in caption
    assert len(figure.axes) == 2

    for task, name in (("sudoku", "pick_open"), ("maze", "option"), ("sat", "pick")):
        figure, caption = report.weights_figure(written, learned, task, name)
        assert figure.get_label() == f"trained_weights_{task}_{name}"
        same = (task, name) not in OTHER_WEIGHTS
        assert ("The two tables are the same." in caption) == same
    caption = report.weights_figure(written, learned, "sudoku", "pick_open")[1]
    assert "differ in 120 places" in caption
    figure, _ = report.weights_figure(written, learned, "sudoku", "writes", shown=(20, 30))
    assert figure.axes[0].images[0].get_array().shape == (20, 30)

    differences = report.differences_text(written, learned)
    assert "from `three_up` is -4. The training found -2." in differences
    assert "have 120 such weights. The training has 0 of them, and 272 weights" in differences
    assert "each of the 64 `branch` neurons. 16 of them never fire" in differences
    assert "`move` has 68 learned weights, and 120 hand-written ones." in differences
    assert "`pick` (SAT)" not in differences
    store = {trained.key(task, SIZE): {name: learned[task, name]} for task, name in learned}
    for (task, name), weights in learned.items():
        store[trained.key(task, SIZE)][name] = weights
    assert report.learned_of(store, SIZE).keys() == learned.keys()
    assert "**`move` for the grid 3 by 4.** 68 weights." in report.move_text(store)
    assert "No weight comes from another cell." in report.move_text(store)
    # The neuron `move[5,3]` goes left from the cell 5. The option `option[0,1]` points from
    # the cell 0 to the cell 1, which is the neighbor of the cell 5 in the direction 0: a
    # negative weight from it changes no number.
    far = {"maze-3x4": {"move": learned["maze", "move"].copy()}}
    far["maze-3x4"]["move"][23, 1] = -1
    assert "and 1 come from an `option` neuron of another cell" in report.move_text(far)
    assert "Thus these weights change no number of the model." in report.move_text(far)
    # A positive weight is not of this kind, and a weight from an option that points to a
    # later neighbor of the cell (`option[8,1]` for `move[5,1]`) or to no neighbor of the cell
    # (`option[11,0]` for `move[5,3]`, `option[5,0]` for `move[0,1]`) is not.
    for neuron, source, weight in ((23, 1, 1), (21, 33, -1), (23, 44, -1), (1, 20, -1)):
        other = {"maze-3x4": {"move": learned["maze", "move"].copy()}}
        other["maze-3x4"]["move"][neuron, source] = weight
        assert "**1 of them are NOT of the kind" in report.move_text(other), (neuron, source)
    near = report._near(3, 4)
    assert near[5].tolist() == [1, 6, 9, 4] and near[0].tolist() == [-1, 1, 4, -1]
    assert near[11].tolist() == [7, -1, -1, 10]

    check = report.small_check(trained.wire(written, learned), SIZE, count=40)
    assert "**Sudoku of 4 by 4.** 40 puzzles." in check
    assert "the same order on 40. The puzzle" in check
    assert "the same moves in the same order on 40." in check
    assert "the same guesses in the same order on 40." in check

    blocks = [fact for fact in facts if fact["task"] == "maze"]
    more = {name: weights for (task, name), weights in learned.items() if task == "maze"}
    plain = report.training_table(blocks, hand=False)
    assert "| `option` | 48 | 25 | 20,639 | 0 | 4,178 | 0 | 102 |" in plain
    hand = trained.against_hand(written, "maze", more)
    both = [fact | other for fact, other in zip(blocks, hand, strict=True)]
    assert "| 0 | 102 | 102 | yes |" in report.training_table(both)
    assert "| 0 | 68 | 120 | no |" in report.training_table(both)
    training = {
        "options": trained.TRAINING,
        "weights": {
            "maze-3x4": {"seconds": 90, "blocks": both},
            "sat-5x8": {"seconds": 30, "blocks": [dict(both[0], differ=0)]},
        },
    }
    text = report.training_text(training)
    assert "The script trained 6 blocks" in text and "**6 of them give each example" in text
    assert "the weights `maze-3x4` and `sat-5x8`" in text
    assert "4 blocks learned the hand-written weights" in text and "took 2 minutes" in text
    examples = report.examples_text(training | {"weights": {"maze-3x4": {"blocks": both}}}, SIZE)
    assert "2,000 made-up problems, 600,000 random states" in examples
    assert "- **The maze.** 10,639 examples for a block, and 20,639 for a block with" in examples
    assert "The test has 2,178 examples or more for a block." in examples
    both[0]["test_wrong_examples"] = 1
    assert "**5 of them give each example" in report.training_text(training)


def test_the_weights_go_into_the_model(written):
    by_hand = {
        (task, block.name): trained.hand(written, task, block)
        for task in trained.TASKS
        for block in trained.BLOCKS[task]
    }
    # With the hand-written weights of each block, the model does not change.
    assert edges(trained.wire(written, by_hand)) == edges(written)
    assert edges(trained.wire(written, {})) == edges(written)
    # A block of zeros takes the edges of the block out of the model, and no other edge.
    naked = by_hand["sudoku", "naked"]
    without = trained.wire(written, {("sudoku", "naked"): np.zeros_like(naked)})
    assert len(without.gx_weight) == len(written.gx_weight) - np.count_nonzero(naked)
    assert edges(without) < edges(written)
    # A weight of a block with other inputs: the other inputs stay.
    writes = by_hand["sudoku", "writes"].copy()
    writes[3, 7] += 5
    changed = trained.wire(written, {("sudoku", "writes"): writes})
    targets, sources = trained.neurons(written, "sudoku", block_of("sudoku", "writes"))
    assert len(edges(changed) ^ edges(written)) in (1, 2)
    assert (targets[3], sources[7]) in {edge[:2] for edge in edges(changed) ^ edges(written)}
    with pytest.raises(ValueError, match="wrong form"):
        trained.wire(written, {("sudoku", "naked"): naked[:, :-1]})
    with pytest.raises(StopIteration):
        trained.wire(written, {("sudoku", "no such block"): naked})


def test_the_weights_file(tmp_path, written):
    store = hand_store(SIZE)
    assert list(store) == ["sudoku-2", "maze-3x4", "sat-5x8"]
    store["maze-3x4"]["move"][2, 1] = -7
    trained.save(tmp_path / "folder" / "weights.npz", store)
    again = trained.load(tmp_path / "folder" / "weights.npz")
    assert again.keys() == store.keys()
    for name, blocks in store.items():
        assert again[name].keys() == blocks.keys()
        for block, weights in blocks.items():
            assert again[name][block].dtype == np.int64 and (again[name][block] == weights).all()
    store = hand_store(SIZE)
    model = trained.trained_model(store, 3, 4, 5, 8, order=2)
    assert edges(model) == edges(written)
    # The weights of a task are for the sizes of this task.
    with pytest.raises(ValueError, match="maze-3x5"):
        trained.trained_model(store, 3, 5, 5, 8, order=2)
    with pytest.raises(ValueError, match="sudoku-3"):
        trained.trained_model(store, 3, 4, 5, 8)


def test_the_script_trains_and_compares(tmp_path, monkeypatch, capsys):
    clues = random_clues(random_solutions(30, 61), 62, smallest=24, largest=40)
    puzzles = types.SimpleNamespace(clues=clues, solutions=np.stack([search(c)[0] for c in clues]))
    base = {"rows": 4, "columns": 5, "variables": 6, "clauses": 14}
    monkeypatch.setattr(shared, "load_train", lambda path: puzzles)
    monkeypatch.setattr(shared, "REPO_DIR", tmp_path)
    monkeypatch.setattr(trained, "REPO_DIR", tmp_path)
    monkeypatch.setattr(shared, "BASE", base)
    monkeypatch.setattr(shared, "ROUNDS", LIMIT)
    monkeypatch.setattr(maze, "SETS", (("random walls", 3, 4, 50), ("corridors", 5, 7, 50)))
    monkeypatch.setattr(sat, "SETS", (("3 literals", 4, 6, 14, 50), ("mixed", 3, 0, 8, 50)))
    sizes = [shared.Sizes(3, 4, 5, 6, 14), shared.Sizes(3, 5, 7, 6, 14)]
    by_hand = hand_store(*sizes)
    calls = []

    def train(size, tasks, report, **options):
        """A training that is ready at once: it gives the hand-written weights."""
        calls.append((size, tasks, options))
        (task,) = tasks
        learned = {(task, name): w for name, w in by_hand[trained.key(task, size)].items()}
        facts = [
            {"task": task, "block": name, "weights": int(np.count_nonzero(weights)), "seconds": 0.0}
            | {"examples": 9, "wrong_examples": 0, "test_examples": 3, "test_wrong_examples": 0}
            for (_, name), weights in learned.items()
        ]
        for fact in facts:
            report(fact)
        return learned, facts

    monkeypatch.setattr(trained, "train", train)
    arguments = ["--puzzles", "20", "--mazes", "30", "--formulas", "30", "--events", "5"]
    monkeypatch.setattr("sys.argv", ["trained", *arguments, "--steps", "7", "--seed", "3"])
    trained.main()
    # The script trains each task one time for its sizes: the second model has a larger maze
    # and gets the weights of the Sudoku and of the formulas from the first one.
    assert [(trained.key(tasks[0], size)) for size, tasks, _ in calls] == [
        "sudoku-3",
        "maze-4x5",
        "sat-6x14",
        "maze-5x7",
    ]
    assert calls[0][2] == trained.TRAINING | {"steps": 7, "seed": 3}
    summary = json.loads((tmp_path / trained.SUMMARY_FILE).read_text())
    assert summary["base"]["neurons"] == shared.build(**base).count
    part = summary["sudoku"]
    assert part["puzzles"] == part["stopped"] == part["solved"] == part["same_as_alone"] == 20
    assert part["compared_guesses"] == part["same_guesses"] == 5
    for part in summary["mazes"]["sets"]:
        assert part["mazes"] == part["stopped"] == part["same_answer"] == part["same_moves"] == 30
    for part in summary["formulas"]["sets"]:
        assert part["formulas"] == part["same_guesses"] == part["same_answer"] == 30
    training = json.loads((tmp_path / trained.TRAINING_FILE).read_text())
    assert training["options"] == trained.TRAINING | {"steps": 7, "seed": 3}
    assert list(training["weights"]) == ["sudoku-3", "maze-4x5", "sat-6x14", "maze-5x7"]
    for part in training["weights"].values():
        assert all(fact["differ"] == 0 and fact["hand_weights"] > 0 for fact in part["blocks"])
    assert trained.load(tmp_path / trained.WEIGHTS_FILE).keys() == by_hand.keys()

    # A second run finds the weights in the file and does not train. `--train` trains again.
    calls.clear()
    monkeypatch.setattr("sys.argv", ["trained", *arguments])
    trained.main()
    assert not calls
    assert json.loads((tmp_path / trained.TRAINING_FILE).read_text()) == training
    monkeypatch.setattr("sys.argv", ["trained", *arguments, "--train"])
    trained.main()
    assert len(calls) == 4
    for wrong in (["--puzzles", "0"], ["--puzzles", "31"], ["--mazes", "0"], ["--events", "-1"]):
        monkeypatch.setattr("sys.argv", ["trained", *wrong])
        with pytest.raises(SystemExit):
            trained.main()

    # A larger maze needs new weights. The weights of one file have the same numbers of the
    # training: the script does not add weights that are trained with other numbers.
    calls.clear()
    monkeypatch.setattr(maze, "SETS", (("random walls", 6, 6, 50),))
    monkeypatch.setattr("sys.argv", ["trained", *arguments, "--steps", "8"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        trained.main()
    assert not calls and "no weights `maze-6x6`" in capsys.readouterr().err
    assert trained.load(tmp_path / trained.WEIGHTS_FILE).keys() == by_hand.keys()

    # `--kinds` does the experiment only.
    made = []

    def kinds(size, report, **options):
        made.append((size, options))
        tests = {"searches": {"examples": 2, "wrong_examples": 1}}
        fact = {"task": "maze", "block": "option", "with": ["searches", "random"], "tests": tests}
        report(fact)
        return [fact]

    monkeypatch.setattr(trained, "kinds", kinds)
    monkeypatch.setattr("sys.argv", ["trained", "--kinds", "--practice", "9"])
    trained.main()
    assert not calls and made == [(shared.Sizes(3, **base), trained.TRAINING | {"practice": 9})]
    result = json.loads((tmp_path / trained.KINDS_FILE).read_text())
    assert result["options"]["practice"] == 9 and result["sizes"] == {"order": 3, **base}
    assert len(result["blocks"]) == 1 and result["blocks"][0]["tests"] == {
        "searches": {"examples": 2, "wrong_examples": 1}
    }
    line = "maze option with searches + random: wrong in the test: 1 of 2 searches\n"
    assert line in capsys.readouterr().out
