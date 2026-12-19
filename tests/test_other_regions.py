"""Tests of the experiment `experiments/other_regions`: the puzzles of a Sudoku with other
regions, the scripts, and the texts against the logs of the runs."""

import dataclasses
import importlib
import json
import sys

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import answers, circuit, inner, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "other_regions"
SIZE = inner.SMALL_SIZES
SCRIPTS = ("regions", "layouts", "train")
# The blocks of the model in which a weight depends on the rows, the columns or the boxes.
UNIT_BLOCKS = ("hidden", "writes", "no_place")


@pytest.fixture(scope="module")
def scripts():
    """The scripts of the experiment as modules. They import each other by their names, so
    their folder is on the path while the tests of this file run. A module that another
    test loaded with one of these names is set aside, and it comes back at the end."""
    kept = {name: sys.modules.pop(name) for name in SCRIPTS if name in sys.modules}
    sys.path.insert(0, str(FOLDER))
    try:
        yield {name: importlib.import_module(name) for name in SCRIPTS}
    finally:
        sys.path.remove(str(FOLDER))
        for name in SCRIPTS:
            sys.modules.pop(name, None)
        sys.modules.update(kept)


@pytest.fixture(scope="module")
def regions(scripts):
    return scripts["regions"]


@pytest.fixture(scope="module")
def model():
    """The small model with the hand-written weights, and with no net for the guess."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def sets_of(found):
    return sorted(sorted(cause) for cause in found)


def test_the_regions_of_the_task(regions):
    """The regions of the two sizes: each cell is in one region, a region has as many
    cells as the grid has rows, and they are not the boxes of Sudoku."""
    for layout, side in ((regions.SMALL, 4), (regions.FULL, 9)):
        assert len(layout) == side and all(len(region) == side for region in layout)
        assert sorted(cell for region in layout for cell in region) == list(range(side * side))
        assert all(list(region) == sorted(region) for region in layout)
        boxes = regions.boxes(side)
        assert sorted(cell for box in boxes for cell in box) == list(range(side * side))
        assert set(layout) != set(boxes)
    assert regions.boxes(4) == ((0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15))
    assert regions.boxes(9)[4] == (30, 31, 32, 39, 40, 41, 48, 49, 50)
    # The small grid: the boxes of Sudoku one row down. Two regions have the halves of the
    # last row and of the first row, so no region is a box.
    moved = {tuple(sorted((cell + 4) % 16 for cell in box)) for box in regions.boxes(4)}
    assert set(regions.SMALL) == moved and not set(regions.SMALL) & set(regions.boxes(4))
    # The full grid: 5 boxes of Sudoku and 4 other regions, each of one piece. It is the
    # layout of a seed and a number of trades (`layouts.py` says why this one).
    assert regions.FULL == regions.layout(9, 11, 6)
    assert len(set(regions.FULL) & set(regions.boxes(9))) == 5
    assert all(regions._joined(region, 9) for region in regions.FULL)
    other = [region for region in regions.FULL if region not in regions.boxes(9)]
    assert sorted(cell for region in other for cell in region) == sorted(
        cell for box in (0, 1, 3, 4) for cell in regions.boxes(9)[box]
    )


def test_a_layout_of_random_trades(regions, monkeypatch):
    """`layout`: the boxes after trades of cells between regions that are next to each
    other. Each region stays one piece, and the layout has an answer."""
    assert regions.layout(9, 3, 0) == regions.boxes(9)
    assert regions.layout(4, 0, 0) == regions.boxes(4)
    seen = set()
    for seed in range(4):
        layout = regions.layout(9, seed, 8)
        assert layout == regions.layout(9, seed, 8)
        assert sorted(cell for region in layout for cell in region) == list(range(81))
        assert all(len(region) == 9 and regions._joined(region, 9) for region in layout)
        assert layout != regions.boxes(9)
        (grid,) = regions.grids(layout, 1, 0)
        assert regions.fits(grid[None], layout).all()
        seen.add(layout)
    assert len(seen) == 4
    assert not regions._joined((0, 1, 2, 12), 4) and regions._joined((0, 1, 5, 9), 4)
    assert sorted(regions._near(5, 4)) == [1, 4, 6, 9] and sorted(regions._near(0, 4)) == [1, 4]
    # A layout with no answer is not returned: the function makes the next one.
    calls, real = [], regions._grid

    def grid(layout, rng, tries=None):
        calls.append(layout)
        return None if len(calls) == 1 else real(layout, rng, tries)

    monkeypatch.setattr(regions, "_grid", grid)
    found = regions.layout(9, 3, 8)
    assert len(calls) == 2 and found == calls[1] != calls[0]


def test_the_search_counts_the_grids_that_fit_a_puzzle(regions):
    """`solutions`: a plain search with the rows, the columns and the regions."""
    empty = np.zeros(16, dtype=np.int64)
    # A grid of 16 cells has 288 answers with the boxes of Sudoku, and as many with the
    # boxes one row down: an answer of the one is an answer of the other, one row down.
    assert regions.solutions(empty, regions.boxes(4), 1000) == 288
    assert regions.solutions(empty, regions.SMALL, 1000) == 288
    assert regions.solutions(empty, regions.SMALL) == 2
    assert regions.solutions(empty, regions.SMALL, 7) == 7
    # With four rows as regions, a region gives no rule: each grid with each digit once
    # in each row and each column fits.
    rows = tuple(tuple(range(4 * row, 4 * row + 4)) for row in range(4))
    assert regions.solutions(empty, rows, 1000) == 576
    # Answers of Sudoku with its boxes: some fit the boxes one row down too, and some do
    # not. One row down, each of them fits.
    boxed = regions.grids(regions.boxes(4), 40, 0)
    assert regions.fits(boxed, regions.boxes(4)).all()
    both = regions.fits(boxed, regions.SMALL)
    assert 0 < both.sum() < len(boxed)
    assert regions.fits(np.roll(boxed, 4, axis=1), regions.SMALL).all()
    grid = boxed[~both][0]
    down = np.roll(grid, 4)
    assert not regions.fits(down[None], regions.boxes(4)).any()
    assert regions.solutions(down, regions.SMALL) == 1
    assert regions.solutions(grid, regions.SMALL) == 0
    # Two clues that break a rule: the same digit two times in a region.
    puzzle = empty.copy()
    puzzle[[4, 9]] = 3
    assert regions.solutions(puzzle, regions.SMALL) == 0
    assert regions.solutions(puzzle, regions.boxes(4), 1000) > 0
    # `fits`: a digit two times in a row, in a column, or in a region.
    for cells in ((0, 1), (0, 4), (4, 9)):
        wrong = down.copy()
        wrong[cells[1]] = wrong[cells[0]]
        assert not regions.fits(wrong[None], regions.SMALL).any()
    # Two cells of one region change their digits. In one column: two rows are wrong, and
    # nothing else. In one row: two columns are wrong, and nothing else.
    for cells in ([4, 8], [4, 5]):
        assert all(cell in regions.SMALL[0] for cell in cells)
        wrong = down.copy()
        wrong[cells] = wrong[cells[::-1]]
        assert not regions.fits(wrong[None], regions.SMALL).any()
    assert regions.fits(np.stack([down, grid, down]), regions.SMALL).tolist() == [True, False, True]


@pytest.mark.parametrize("size", ["small", "full"])
def test_the_puzzles_have_one_answer(size, regions):
    """`puzzles`: each puzzle has the clues of its answer and no other answer, and the
    answer fits the regions. The kinds and the seeds have other puzzles."""
    layout, count = (regions.SMALL, 40) if size == "small" else (regions.FULL, 6)
    cells = len(layout) ** 2
    quiz, grids = regions.puzzles(layout, count, 3)
    assert quiz.shape == grids.shape == (count, cells) and quiz.dtype == grids.dtype == np.int64
    assert regions.fits(grids, layout).all()
    assert ((quiz == 0) | (quiz == grids)).all()
    assert all(regions.solutions(puzzle, layout) == 1 for puzzle in quiz)
    clues = (quiz > 0).sum(axis=1)
    # A puzzle keeps the share of its draw or more: 0.3 of the cells at least, and some
    # cell has no clue.
    assert clues.min() >= round(0.3 * cells) and clues.max() < cells
    assert clues.max() <= round(0.6 * cells)
    half = regions.puzzles(layout, 10, 3, least=0.5, most=0.5)[0]
    assert ((half > 0).sum(axis=1) == round(0.5 * cells)).all()
    assert not regions.fits(grids, regions.boxes(len(layout))).all()
    # The same call gives the same puzzles, with one process or with more.
    again = regions.puzzles(layout, count, 3, workers=2)
    assert np.array_equal(again[0], quiz) and np.array_equal(again[1], grids)
    # Fewer puzzles are the first ones: a puzzle has random numbers of its own.
    fewer = regions.puzzles(layout, 3, 3)
    assert np.array_equal(fewer[0], quiz[:3]) and np.array_equal(fewer[1], grids[:3])
    # Another kind and another seed have other answers, and no kind has those of another
    # seed of another kind.
    seen = {"training": grids}
    for kind in regions.KINDS[1:]:
        seen[kind] = regions.puzzles(layout, count, 3, kind)[1]
    seen["seed"] = regions.puzzles(layout, count, 4)[1]
    seen["test of 2"] = regions.puzzles(layout, count, 2, "test")[1]
    names = list(seen)
    for place, name in enumerate(names):
        for other in names[place + 1 :]:
            assert not np.array_equal(seen[name], seen[other])
    assert regions.KINDS == ("training", "test", "comparison")
    with pytest.raises(ValueError):
        regions.puzzles(layout, 2, 0, "check")
    # `grids`: answers alone, with each cell. They are the answers of the first puzzles
    # of a training of the seed.
    whole = regions.grids(layout, 5, 3)
    assert regions.fits(whole, layout).all() and whole.shape == (5, cells)
    assert np.array_equal(whole, grids[:5])
    # With a share of 0, a puzzle loses each digit that it can lose: each clue is needed.
    hard, solved = regions.puzzles(layout, 2, 1, least=0.0, most=0.0)
    for puzzle, grid in zip(hard, solved, strict=True):
        assert regions.solutions(puzzle, layout) == 1 and ((puzzle == 0) | (puzzle == grid)).all()
        for cell in np.flatnonzero(puzzle):
            less = puzzle.copy()
            less[cell] = 0
            assert regions.solutions(less, layout) == 2


@pytest.mark.parametrize("size", ["small", "full"])
def test_the_answers_give_the_sets_of_the_rules(size, regions):
    """`rules`: the sets of candidates of which an answer has exactly one, by the rules.
    The search for the causes finds these sets in the answers, and no more: the model has
    a place for each of them."""
    layout, order = (regions.SMALL, 2) if size == "small" else (regions.FULL, 3)
    side = order * order
    rules = regions.rules(layout)
    assert len(rules) == 4 * side * side == len({tuple(rule) for rule in rules})
    assert rules == sorted(rules) and all(rule == sorted(rule) for rule in rules)
    assert all(len(rule) == side for rule in rules)
    # The sets of the cells, and those of a digit in a region.
    lines = [list(range(cell * side, cell * side + side)) for cell in (0, side)]
    assert all(line in rules for line in lines)
    assert all(
        sorted(cell * side + digit for cell in region) in rules
        for region in layout
        for digit in range(side)
    )
    # They are not the sets of Sudoku: the boxes give other ones.
    known = sets_of(answers.known_causes(order))
    shared_ones = set(map(tuple, rules)) & set(map(tuple, known))
    assert rules != known and len(shared_ones) >= 3 * side * side
    assert regions.rules(regions.boxes(side)) == known
    grids = regions.grids(layout, 300 if size == "small" else 120, 0)
    found, facts = answers.causes(grids, order)
    assert sets_of(found) == rules and facts["causes"] == len(rules)
    other = regions.grids(layout, 50, 1)
    assert answers.misfits(other, found, order) == 0
    # An answer of Sudoku with its boxes does not fit them.
    boxed = regions.grids(regions.boxes(side), 20, 0)
    assert answers.misfits(boxed, found, order) > 0


def test_the_problems_of_the_task(scripts, regions):
    """What the task gives a lesson: puzzles of its regions for the training and other ones
    for the test, the sets of its rules as the known causes, and no teacher. The search
    for the causes and the counts are those of Sudoku."""
    train = scripts["train"]
    layout, sudoku = regions.SMALL, inner.PROBLEMS["sudoku"]
    given = train.problems_of(layout)
    assert given.teacher is False and sudoku.teacher is True
    for name in ("find", "misfits", "unfit", "counts", "form"):
        assert getattr(given, name) is getattr(sudoku, name)
    clues, grids = given.draw(30, SIZE, 5)
    again = given.draw(30, SIZE, 5)
    assert (clues == again[0]).all() and (grids == again[1]).all()
    assert regions.fits(grids, layout, clues).all()
    other, other_grids = given.fresh(30, SIZE, 5)
    assert (other == regions.puzzles(layout, 30, 5, "test")[0]).all()
    assert regions.fits(other_grids, layout, other).all() and not (other == clues).all()
    rules = regions.rules(layout)
    assert given.known([set(rule) for rule in reversed(rules)], SIZE)
    assert not given.known(rules[1:], SIZE)
    assert not given.known(regions.rules(regions.boxes(4)), SIZE)
    # The first half of a lesson with these problems: the answers give the sets of the
    # rules of the regions, and each answer of the test fits them.
    found = inner.found_of(given, SIZE, 300, 2)
    assert sets_of(found["found"]) == rules and found["facts"]["known"]
    assert found["check"]["answers"] == 60 and found["check"]["misfits"] == 0
    # With the puzzles of Sudoku for the test, answers do not fit the found sets.
    mixed = dataclasses.replace(given, fresh=sudoku.fresh)
    assert "failed" in inner.found_of(mixed, SIZE, 300, 2)


def test_the_hand_written_model_of_the_regions(scripts, regions, model, monkeypatch):
    """The model of the check has the rows, the columns and the regions as the units of
    its hand-written rules. With the boxes as the regions it is the model of Sudoku. With
    the regions of the task, it has other weights in the blocks of `UNIT_BLOCKS` only. The
    units of the module are back after the block, also after an error."""
    train = scripts["train"]
    kept = circuit.units
    with train.units_of(regions.boxes(4)):
        assert np.array_equal(circuit.units(2), kept(2))
    with pytest.raises(RuntimeError), train.units_of(regions.SMALL):
        units = circuit.units(2).tolist()
        assert units[:8] == kept(2)[:8].tolist()
        assert units[8:] == [sorted(region) for region in regions.SMALL]
        raise RuntimeError
    assert circuit.units is kept
    boxed = train.reference(SIZE, regions.boxes(4))
    other = train.reference(SIZE, regions.SMALL)
    assert circuit.units is kept
    for name in ("gx_target", "gx_source", "gx_weight"):
        assert np.array_equal(getattr(boxed, name), getattr(model, name))
    differ = set()
    for block in trained.BLOCKS["sudoku"]:
        tables = [trained.hand(one, "sudoku", block) for one in (other, model)]
        if not np.array_equal(*tables):
            differ.add(block.name)
    assert differ == set(UNIT_BLOCKS)

    def edges(one):
        order = np.lexsort((one.gx_weight, one.gx_source, one.gx_target))
        return np.stack([one.gx_target, one.gx_source, one.gx_weight])[:, order]

    # No other weight of the model depends on the regions: with the tables of these three
    # blocks of the model of Sudoku, the model of the regions is the model of Sudoku.
    assert not np.array_equal(edges(other), edges(model))
    back = trained.wire(other, tables_of(model, UNIT_BLOCKS))
    assert np.array_equal(edges(back), edges(model))
    assert np.array_equal(edges(trained.wire(model, tables_of(other, UNIT_BLOCKS))), edges(other))
    # The three chains of the task train these blocks, and three that read no unit.
    trained_ones = [(*chain.inner, *chain.taught) for chain in train.CHAINS.values()]
    others = {"naked", "empty_cell", "sound"}
    assert {name for names in trained_ones for name in names} == {*UNIT_BLOCKS, *others}
    # The hand-written model of the regions solves their puzzles, and that of Sudoku does
    # not: its runs end with a grid that is no answer.
    clues, grids = regions.puzzles(regions.SMALL, 60, 0, "comparison", least=0.0, most=0.0)
    line, result = train.runs(other, clues, regions.SMALL, 2)
    assert line["puzzles"] == line["stopped"] == line["right"] == 60
    assert (result.digits == grids).all()
    line, boxed_runs = train.runs(model, clues, regions.SMALL, 2)
    assert line["stopped"] == 60 and line["right"] < 60
    # Some of its runs end with a full grid and no conflict, and the grid does not fit the
    # regions: such a run is not right.
    ended = int((boxed_runs.done & ~boxed_runs.failed).sum())
    fit = int(regions.fits(boxed_runs.digits, regions.SMALL, clues).sum())
    assert line["right"] == fit < ended
    same, _ = train.runs(other, clues, regions.SMALL, 2, result)
    assert same["same_run"] == 60
    assert train.runs(model, clues, regions.SMALL, 2, result)[0]["same_run"] < 60
    # The same run: the grid, the rounds, the two ends, the guesses and those taken back.
    for name in ("digits", "rounds", "done", "failed", "pushes", "pops"):
        values = getattr(result, name)
        moved = ~values if values.dtype == bool else values + 1
        moved = dataclasses.replace(result, **{name: moved})
        assert train.runs(other, clues, regions.SMALL, 2, moved)[0]["same_run"] == 0, name
    # A run that the limit of the rounds ends did not stop by itself, and it is not right.
    monkeypatch.setattr(shared, "ROUNDS", 5)
    line, cut = train.runs(other, clues[:12], regions.SMALL, 2)
    assert (cut.rounds < 0).all() and line["stopped"] == line["right"] == 0


def test_the_sets_of_puzzles_of_the_comparison(scripts, regions):
    """The two sets: puzzles with one answer of which each clue is needed, and puzzles
    with few clues at random, most of which have more answers. Each set has other random
    numbers, and so has each seed."""
    train = scripts["train"]
    layout = regions.SMALL
    quiz = train.sets_of(layout, 40, 3)
    assert list(quiz) == list(train.SETS) == ["one answer", "few clues"]
    assert all(clues.shape == (40, 16) for clues in quiz.values())
    counts = [regions.solutions(clues, layout, limit=2) for clues in quiz["one answer"]]
    assert counts == [1] * 40
    for clues in quiz["one answer"][:10]:
        for cell in np.flatnonzero(clues):
            less = clues.copy()
            less[cell] = 0
            assert regions.solutions(less, layout, limit=2) == 2
    more = [regions.solutions(clues, layout, limit=2) for clues in quiz["few clues"]]
    assert set(more) == {1, 2} and more.count(2) > 20
    shares = (quiz["few clues"] > 0).mean(axis=1)
    assert 0.25 <= shares.min() and shares.max() <= 0.45
    dug = regions.puzzles(layout, 40, 3, "comparison", 0.0, 0.0)[0]
    assert (quiz["one answer"] == dug).all()
    # The second set has the seed 1,000 more.
    few = regions.puzzles(layout, 40, 1003, "comparison", least=0.25, most=0.45, one=False)[0]
    assert (quiz["few clues"] == few).all()
    assert not (train.sets_of(layout, 40, 4)["few clues"] == quiz["few clues"]).all()
    # A run on a puzzle with more answers is right with any of them.
    reference = train.reference(SIZE, layout)
    line, result = train.runs(reference, quiz["few clues"], layout, 2)
    assert line["right"] == line["stopped"] == 40 and line["with_guess"] > 0
    assert line["rounds"] == round(float(result.rounds.mean()), 2)
    assert line["guesses"] == round(float(result.pushes.mean()), 2)
    assert line["backs"] == round(float(result.pops.mean()), 2)
    assert line["with_guess"] == int((result.pushes > 0).sum())
    assert len({line["rounds"], line["guesses"], line["backs"]}) == 3
    assert regions.fits(result.digits, layout, quiz["few clues"]).all()
    wrong = result.digits.copy()
    wrong[:, [0, 1]] = wrong[:, [1, 0]]
    assert not regions.fits(wrong, layout).any()
    # A grid with each digit once in each unit and another digit than a clue is not right.
    grid = regions.grids(layout, 1, 0)[0]
    clue = np.zeros(16, dtype=grid.dtype)
    clue[0] = grid[0] % 4 + 1
    assert regions.fits(grid[None], layout).all()
    assert not regions.fits(grid[None], layout, clue[None]).any()


def tables_of(model, names):
    return {
        ("sudoku", name): trained.hand(model, "sudoku", trained.block_of("sudoku", name))
        for name in names
    }


def test_the_rule_of_a_chain_does_not_depend_on_the_places(scripts, regions, model):
    """Two inner neurons of a chain change places: the tables are other ones, and the rule
    of the chain is the same (`rule_of`). With another weight, or with the boxes of Sudoku,
    the rule is another one."""
    train = scripts["train"]
    reference = train.reference(SIZE, regions.SMALL)
    conflict, writes = train.CHAINS["conflict"], train.CHAINS["writes"]
    for chain in train.CHAINS.values():
        assert train.rule_of(reference, chain) == train.rule_of(reference, chain)
        boxed = train.rule_of(model, chain) == train.rule_of(reference, chain)
        assert boxed == (chain.name == "naked")
    # An inner neuron of `empty_cell` and one of `no_place` change their weights. The
    # block `sound` reads each of them with the same weight.
    learned = tables_of(reference, (*conflict.inner, *conflict.taught))
    first, second = learned["sudoku", "empty_cell"], learned["sudoku", "no_place"]
    assert first.shape[1] == second.shape[1] and not np.array_equal(first[0], second[0])
    first[0], second[0] = second[0].copy(), first[0].copy()
    moved = inner.wire(reference, learned, SIZE)
    assert not np.array_equal(
        trained.hand(moved, "sudoku", trained.block_of("sudoku", "empty_cell")),
        trained.hand(reference, "sudoku", trained.block_of("sudoku", "empty_cell")),
    )
    assert train.rule_of(moved, conflict) == train.rule_of(reference, conflict)
    # One weight of an inner neuron less: another rule.
    column = int(np.flatnonzero(first[0])[0])
    first[0, column] = 0
    less = inner.wire(reference, learned, SIZE)
    assert train.rule_of(less, conflict) != train.rule_of(reference, conflict)
    # Another weight from an inner neuron to a neuron with a target: another rule.
    learned = tables_of(reference, (*conflict.inner, *conflict.taught))
    sound = learned["sudoku", "sound"]
    _, sources = trained.neurons(reference, "sudoku", trained.block_of("sudoku", "sound"))
    inner_ones, _ = trained.neurons(reference, "sudoku", trained.block_of("sudoku", "empty_cell"))
    column = [int(source) for source in sources].index(int(inner_ones[0]))
    sound[int(np.flatnonzero(sound[:, column])[0]), column] *= 2
    heavy = inner.wire(reference, learned, SIZE)
    assert train.rule_of(heavy, conflict) != train.rule_of(reference, conflict)
    # Two inner neurons of `hidden` change their weights, and `writes` reads each with its
    # old weights: another rule. With the weights of `writes` moved too, the same rule.
    learned = tables_of(reference, (*writes.inner, *writes.taught))
    hidden, table = learned["sudoku", "hidden"], learned["sudoku", "writes"]
    block = trained.block_of("sudoku", "writes")
    _, sources = trained.neurons(reference, "sudoku", block)
    inner_ones, _ = trained.neurons(reference, "sudoku", trained.block_of("sudoku", "hidden"))
    place = {int(neuron): number for number, neuron in enumerate(sources)}
    a, b = 0, len(hidden) - 1
    assert not np.array_equal(hidden[a], hidden[b])
    hidden[[a, b]] = hidden[[b, a]]
    swapped = inner.wire(reference, learned, SIZE)
    assert train.rule_of(swapped, writes) != train.rule_of(reference, writes)
    columns = [place[int(inner_ones[a])], place[int(inner_ones[b])]]
    table[:, columns] = table[:, columns[::-1]]
    both = inner.wire(reference, learned, SIZE)
    assert train.rule_of(both, writes) == train.rule_of(reference, writes)
    old = trained.hand(reference, "sudoku", block)
    assert not np.array_equal(trained.hand(both, "sudoku", block), old)


def test_a_chain_of_the_task_learns_with_no_teacher(scripts, regions, model, monkeypatch):
    """The chain `conflict` trained on the CPU with the puzzles of the regions of the task
    and their answers, and with the model of Sudoku. No function of the teacher runs: not
    for a state, not for a target, and not for a check after the training. The learned rule
    is that of the hand-written model of the regions, and not that of Sudoku."""
    train = scripts["train"]
    layout, chain = regions.SMALL, train.CHAINS["conflict"]
    few = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
    few |= {"harden": 1500, "batch": 1024, "device": "cpu", "seed": 2}
    for name in ("teacher", "_cause_sites", "states_of"):
        monkeypatch.setattr(inner, name, no_teacher)
    seen, asked, real = [], [], inner.learn

    def learn(layout, given, targets, **named):
        asked.append((given, targets, named["sites"]))
        seen.append(real(layout, given, targets, **named))
        return seen[-1]

    monkeypatch.setattr(inner, "learn", learn)
    keyed, real_keys = [], inner._keys

    def keys(values):
        keyed.append(values)
        return real_keys(values)

    monkeypatch.setattr(inner, "_keys", keys)
    given = {"sudoku": train.problems_of(layout)}
    learned, (fact,) = inner.train(
        SIZE, model, ("sudoku",), {"sudoku": (chain,)}, problems=given, **few
    )
    assert (fact["chain"], fact["method"], fact["source"]) == ("conflict", "shared", "answers")
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["examples"] == 40_000 and fact["test_examples"] == 8_000
    assert not [name for name in fact if name.startswith("teacher")]
    # Some examples of the test are no new state: the training has the same candidates.
    # The count is that of the examples of the test with a state of the lesson.
    assert "test_seen" in fact and len(keyed) == 2
    own, test = (np.asarray(values["cand"]) for values in keyed[:2])
    assert set(keyed[0]) == set(keyed[1]) == {"cand"}
    assert len(own) == 40_000 and len(test) == 8_000
    states = {row.tobytes() for row in np.ascontiguousarray(own.reshape(len(own), -1))}
    count = sum(row.tobytes() in states for row in np.ascontiguousarray(test.reshape(8_000, -1)))
    assert 0 < fact["test_seen"] == count < 8_000
    told = fact["answers"]
    assert (told["answers"], told["causes"], told["known"]) == (300, 64, True)
    assert told["check"] == {"answers": 60, "misfits": 0, "states": 8_000}
    assert 1 <= len(fact["tried"]) == len(seen) <= inner.SHARED["tries"]
    assert fact["tried"][-1]["fits"] and fact["tried"][-1]["wrong"] == 0
    # The inner neurons have the sets of the rules of the regions, one each.
    empty, place = learned["sudoku", "empty_cell"], learned["sudoku", "no_place"]
    both = np.concatenate([empty, place])
    assert sorted(np.flatnonzero(line[:64]).tolist() for line in both) == regions.rules(layout)
    reference = train.reference(SIZE, layout)
    wired = inner.wire(model, learned, SIZE)
    assert train.rule_of(wired, chain) == train.rule_of(reference, chain)
    assert train.rule_of(wired, chain) != train.rule_of(model, chain)
    line = train.line_of(2, fact, learned, {"reference": reference, "boxes": model}, wired)
    assert line["reference_rule"] is True and line["boxes_rule"] is False
    assert line["causes"] == 64 and line["known"] is True and line["exact"] is True
    assert line["test_seen"] == fact["test_seen"]
    assert not [name for name in line if name.startswith("teacher")]
    # With a teacher for the check, the same call with the same trainings asks it.
    results = iter(list(seen))
    monkeypatch.setattr(inner, "learn", lambda *given, **named: next(results))
    with pytest.raises(AssertionError, match="The teacher got a question"):
        again = {"sudoku": dataclasses.replace(given["sudoku"], teacher=True)}
        inner.train(SIZE, model, ("sudoku",), {"sudoku": (chain,)}, problems=again, **few)
    assert next(results, None) is None

    # The training does not read the hand-written weights of the blocks that it trains:
    # with a model in which each of them is 0, each training gets the same examples and
    # the same sites.
    names = (*chain.inner, *chain.taught)
    blank = {key: np.zeros_like(table) for key, table in tables_of(model, names).items()}
    empty = inner.wire(model, blank, SIZE)
    assert not any(tables_of(empty, names)[key].any() for key in blank)
    results, checked = iter(list(seen)), []

    def same(layout, given, targets, **named):
        old_given, old_targets, old_sites = asked[len(checked)]
        for mine, old in ((given, old_given), (targets, old_targets)):
            assert set(mine) == set(old)
            assert all(np.array_equal(mine[name], old[name]) for name in old)
        sites = named["sites"]
        assert np.array_equal(sites.spots, old_sites.spots)
        for mine, old in ((sites.site, old_sites.site), (sites.kind, old_sites.kind)):
            assert set(mine) == set(old)
            assert all(np.array_equal(mine[name], old[name]) for name in old)
        checked.append(True)
        return next(results)

    monkeypatch.setattr(inner, "learn", same)
    again, (other,) = inner.train(
        SIZE, empty, ("sudoku",), {"sudoku": (chain,)}, problems=given, **few
    )
    assert len(checked) == len(seen) and other["exact"]
    assert all(np.array_equal(again[key], learned[key]) for key in learned)


def test_the_lines_of_the_script_of_the_training(scripts, regions, model, monkeypatch, capsys):
    """Trainings that are made up: the tables of the hand-written model of the regions, a
    chain that is not solved, the tables of the model of Sudoku, and the arguments."""
    train = scripts["train"]
    layout = regions.SMALL
    reference = train.reference(SIZE, layout)
    names = {chain.name: (*chain.inner, *chain.taught) for chain in train.CHAINS.values()}
    assert list(names) == ["writes", "conflict", "naked"]
    calls = []

    def made_up(size, given, tasks, chains, **options):
        calls.append((size, given, tasks, chains, options))
        seed = options["seed"]
        record = options["problems"]["sudoku"]
        record.draw(options["searches"], size, seed + 7)
        record.fresh(options["searches"] // 5, size, seed + 7)
        learned, facts = {}, []
        for chain in chains["sudoku"]:
            solved = seed != 3 or chain.name != "writes"
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5, "exact": solved}
            if solved:
                learned |= tables_of(reference if seed == 0 else model, names[chain.name])
                check = {"answers": 6, "misfits": 0, "states": 9}
                known = seed == 0
                fact["answers"] = {"causes": 64, "known": known, "check": check, "sizes": [4]}
                fact |= {"examples": 7, "wrong_examples": 0}
                fact |= {"test_examples": 3, "test_wrong_examples": 0, "made": 11}
                fact |= {"test_seen": 2}
                tried = [{"seed": seed, "fits": False, "stopped": "made up"}]
                fact["tried"] = tried + [{"seed": seed + 1000, "fits": True, "wrong": 0}]
            else:
                fact |= {"failed": "made up"}
            facts.append(fact)
        return learned, facts

    monkeypatch.setattr(inner, "train", made_up)
    arguments = ("seeds=0,3,5", "lesson=30", "random=7", "few=5", "device=cuda")
    lines = run(train, monkeypatch, capsys, *arguments, "compare=40", "workers=1", "threads=2")
    head, where, *lines = lines
    text = "small size, regions other, {'random': 7, 'few': 5}, device cuda, lesson 30"
    assert head == f"{text}, compare 40, chains writes,conflict,naked"
    assert json.loads(where) == {"regions": [list(region) for region in layout]}
    # Each training has the model of Sudoku, the three chains, and the problems of the task.
    for (size, given, tasks, chains, options), seed in zip(calls, (0, 3, 5), strict=True):
        assert size == SIZE and tasks == ("sudoku",)
        assert chains == {"sudoku": tuple(train.CHAINS.values())}
        assert np.array_equal(given.gx_weight, model.gx_weight)
        assert np.array_equal(given.gx_source, model.gx_source)
        (task, problems), = options.pop("problems").items()
        assert task == "sudoku" and problems.teacher is False
        assert options == {"searches": 30, "random": 7, "few": 5, "seed": seed, "device": "cuda"}
    lines = [json.loads(line) for line in lines]
    assert [line["seed"] for line in lines] == [0] * 7 + [3] * 7 + [5] * 7
    # The line of the repeated puzzles of each seed comes after the lines of its chains.
    counts = [lines.pop(start) for start in (17, 10, 3)][::-1]
    for line, seed in zip(counts, (0, 3, 5), strict=True):
        assert list(line) == ["seed", "lesson", "quiz"] and line["seed"] == seed
        clues, grids = regions.puzzles(layout, 30, seed + 7)
        test, test_grids = regions.puzzles(layout, 6, seed + 7, "test")
        mine, other = ({tuple(row) for row in table.tolist()} for table in (clues, test))
        answers = {tuple(grid) for grid in grids.tolist()}
        others = {tuple(grid) for grid in test_grids.tolist()}
        assert line["lesson"] == {
            "seeds": [seed + 7],
            "puzzles": len(mine),
            "answers": len(answers),
            "test": len(other),
            "test_answers": len(others),
            "test_new": len(other - mine),
            "test_answers_new": len(others - answers),
        }
        quiz = train.sets_of(layout, 40, seed)
        assert [one["kind"] for one in line["quiz"]] == list(quiz)
        for one, clues in zip(line["quiz"], quiz.values(), strict=True):
            rows = [tuple(row) for row in clues.tolist()]
            assert one["puzzles"] == 40 and one["different"] == len(set(rows))
            assert one["new"] == sum(row not in mine | other for row in rows)
    for start in (0, 6, 12):
        assert [line.get("chain") for line in lines[start : start + 3]] == list(names)
        models = [line.get("model") for line in lines[start + 3 : start + 6]]
        assert models == ["reference", "boxes", "learned"]
    # The seed 0: the tables of the hand-written model of the regions.
    for line in lines[:3]:
        name = line["chain"]
        assert line == {
            "seed": 0,
            "chain": name,
            "method": "shared",
            "source": "answers",
            "causes": 64,
            "known": True,
            "check": {"answers": 6, "misfits": 0, "states": 9},
            "exact": True,
            "examples": 7,
            "wrong_examples": 0,
            "test_examples": 3,
            "test_wrong_examples": 0,
            "test_seen": 2,
            "trainings": 2,
            "tried": [{"stopped": "made up", "fits": False}, {"fits": True, "wrong": 0}],
            "weights": line["weights"],
            "reference": {block: True for block in names[name]},
            "reference_rule": True,
            "boxes": line["boxes"],
            "boxes_rule": name == "naked",
            "seconds": 1.5,
        }
        tables = tables_of(reference, names[name])
        assert line["weights"] == {
            block: int(np.count_nonzero(tables["sudoku", block])) for block in names[name]
        }
        assert line["boxes"] == {
            block: block in ("naked", "empty_cell", "sound") for block in names[name]
        }
    kinds = ["one answer", "few clues"]
    hand, boxed, learned = lines[3:6]
    for line in (hand, boxed, learned):
        assert [one["kind"] for one in line["sets"]] == kinds
        assert all(one["puzzles"] == one["stopped"] == 40 for one in line["sets"])
    assert set(hand) == set(boxed) == {"seed", "model", "sets", "seconds"}
    assert [one["right"] for one in hand["sets"]] == [40, 40]
    assert all(one["right"] < 40 for one in boxed["sets"])
    assert (learned["solved"], learned["blocks"]) == (3, 6)
    for mine, other in zip(learned["sets"], hand["sets"], strict=True):
        assert mine == other | {"same_run": 40}
        assert list(mine) == [
            "kind", "puzzles", "stopped", "right", "same_run", "rounds", "guesses", "backs",
            "with_guess",
        ]
    assert hand["sets"][1]["with_guess"] > 0 == hand["sets"][0]["with_guess"]
    # The seed 3: a chain that is not solved. No model has the learned tables.
    failed, *rest = lines[6:9]
    assert failed == {
        "seed": 3, "chain": "writes", "method": "shared", "source": "answers", "exact": False,
        "failed": "made up", "trainings": 0, "tried": [], "weights": {}, "reference": {},
        "boxes": {}, "seconds": 1.5,
    }
    assert all("reference_rule" not in line and "boxes_rule" not in line for line in rest)
    # The chain `conflict` of this seed has the tables of Sudoku: the block of the regions
    # is another one, and the two blocks that read no unit are the same.
    assert rest[0]["exact"] and rest[0]["chain"] == "conflict" and rest[0]["known"] is False
    assert rest[0]["reference"] == {"empty_cell": True, "no_place": False, "sound": True}
    assert {key: lines[11][key] for key in lines[11] if key != "seconds"} == {
        "seed": 3, "model": "learned", "solved": 2, "blocks": 4,
    }
    assert lines[9]["sets"] != hand["sets"]
    # The seed 5: the tables of the model of Sudoku, which is the model before a training.
    for line in lines[12:15]:
        assert line["exact"] and all(line["boxes"].values()) and line["boxes_rule"] is True
        assert line["known"] is False
        assert line["reference_rule"] is (line["chain"] == "naked")
    assert lines[17]["solved"] == 3
    for mine, other, right in zip(lines[17]["sets"], lines[16]["sets"], lines[15]["sets"]):
        assert mine["right"] == other["right"] < right["right"] == 40
        assert mine["same_run"] < 40
    # The puzzles of the comparison of a seed are those of `sets_of`.
    quiz = train.sets_of(layout, 40, 5)
    for kind, counts in zip(kinds, lines[16]["sets"], strict=True):
        assert {"kind": kind} | train.runs(model, quiz[kind], layout, 2)[0] == counts

    # The boxes of Sudoku as the regions, one chain, and no comparison.
    calls.clear()
    head, where, line = run(train, monkeypatch, capsys, "regions=boxes", "chains=naked")
    assert head.startswith("small size, regions boxes, {'random': ")
    assert head.endswith(", device cpu, lesson 2000, compare 0, chains naked")
    assert json.loads(where) == {"regions": [list(box) for box in regions.boxes(4)]}
    assert json.loads(line)["chain"] == "naked"
    ((_, _, _, chains, options),) = calls
    assert chains == {"sudoku": (train.CHAINS["naked"],)}
    numbers = {name: inner.SMALL_TRAINING[name] for name in ("random", "few")}
    assert {name: options[name] for name in numbers} == numbers
    assert options["searches"] == 2000 and options["device"] == "cpu" and options["seed"] == 0
    boxes = options["problems"]["sudoku"]
    assert boxes.known(regions.rules(regions.boxes(4)), SIZE) and boxes.teacher is False

    # The full size: the regions of the task with 81 cells, the numbers of the states of
    # the module for this size, and the model of 81 cells. The training is made up, with
    # no chain.
    assert train.layout_of("small") == layout and train.layout_of("full") == regions.FULL
    assert train.layout_of("small", "boxes") == regions.boxes(4)
    assert train.layout_of("full", "boxes") == regions.boxes(9)
    calls.clear()

    def no_chain(size, given, tasks, chains, **options):
        calls.append((size, given, tasks, chains, options))
        return {}, []

    monkeypatch.setattr(inner, "train", no_chain)
    arguments = ("size=full", "lesson=5", "workers=1", "threads=1")
    head, where = run(train, monkeypatch, capsys, *arguments)
    numbers = {name: inner.TRAINING[name] for name in ("random", "few")}
    text = f"full size, regions other, {numbers}, device cpu, lesson 5"
    assert head == f"{text}, compare 0, chains writes,conflict,naked"
    assert json.loads(where) == {"regions": [list(region) for region in regions.FULL]}
    ((size, given, _, _, options),) = calls
    assert size == shared.Sizes(3, **shared.BASE)
    assert len(given.gx_weight) > len(model.gx_weight)
    assert {name: options[name] for name in numbers} == numbers and options["searches"] == 5
    assert options["problems"]["sudoku"].known(regions.rules(regions.FULL), size)
    assert not options["problems"]["sudoku"].known(regions.rules(regions.boxes(9)), size)

    def no_training(*given, **named):
        raise AssertionError("A training started with a wrong argument.")

    monkeypatch.setattr(inner, "train", no_training)
    wrong = {
        "size=large": "The argument `size` is small or full.",
        "regions=rows": "The argument `regions` is other or boxes.",
        "steps=3": "The script has no argument `steps`.",
        "seeds=-1": "The argument `seeds` is 0 or more.",
        "compare=-1": "The argument `compare` is 0 or more.",
        "few=-1": "The argument `few` is 0 or more.",
        "lesson=0": "The argument `lesson` is 1 or more.",
        "workers=0": "The argument `workers` is 1 or more.",
        "threads=0": "The argument `threads` is 1 or more.",
        "seeds=1,1": "A seed or a chain is there twice.",
        "chains=naked,naked": "A seed or a chain is there twice.",
        "chains=guess": "There is no chain `guess`.",
        "device=": "The argument `device` is cpu or cuda.",
        "device=gpu": "The argument `device` is cpu or cuda.",
    }
    calls.clear()
    for argument, text in wrong.items():
        monkeypatch.setattr(sys, "argv", ["train.py", argument])
        with pytest.raises(SystemExit, match=text):
            train.main()
    # An argument that is there twice is an error: the first one would have no effect.
    monkeypatch.setattr(sys, "argv", ["train.py", "seeds=0", "lesson=30", "seeds=100"])
    with pytest.raises(SystemExit, match="The argument `seeds` is there twice."):
        train.main()
    assert not calls
    assert train.options_of(["a=1", "b=x=y"]) == {"a": "1", "b": "x=y"}


def test_the_counts_of_the_repeated_puzzles(scripts, regions):
    """The line of a seed with the puzzles that are there more than once: a small grid has
    few answers, so a puzzle of a test or of the comparison can be one of the training."""
    train = scripts["train"]
    one = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0]])
    grids = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [4, 2, 1, 3], [2, 4, 3, 1]])
    test = np.array([[1, 0, 0, 0], [0, 0, 0, 4], [0, 0, 0, 4]])
    test_grids = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [3, 1, 2, 4]])
    drawn = [("training", 9, one[:2], grids[:2]), ("test", 9, test, test_grids)]
    drawn += [("training", 9, one, grids), ("training", 4, one[3:], grids[3:])]
    quiz = {"first": np.array([[0, 2, 0, 0], [0, 0, 0, 4], [0, 0, 0, 0], [0, 0, 0, 0]])}
    quiz["second"] = np.array([[4, 4, 4, 4]])
    line = train.repeats(drawn, quiz)
    assert line == {
        "lesson": {
            "seeds": [4, 9],
            "puzzles": 3,
            "answers": 3,
            "test": 2,
            "test_answers": 2,
            "test_new": 1,
            "test_answers_new": 1,
        },
        "quiz": [
            {"kind": "first", "puzzles": 4, "different": 3, "new": 2},
            {"kind": "second", "puzzles": 1, "different": 1, "new": 1},
        ],
    }
    assert json.loads(json.dumps(line)) == line
    # Each count is of its own puzzles or answers: 3 puzzles with 1 answer, and a test of
    # 2 puzzles with 1 answer.
    other = [("training", 1, one, grids[[0, 0, 0, 0]]), ("test", 1, test, grids[[3, 3, 3]])]
    counts = train.repeats(other, {})["lesson"]
    names = ("puzzles", "answers", "test", "test_answers", "test_new", "test_answers_new")
    assert [counts[name] for name in names] == [3, 1, 2, 1, 1, 1]
    assert train.repeats([], {}) == {
        "lesson": {
            "seeds": [],
            "puzzles": 0,
            "answers": 0,
            "test": 0,
            "test_answers": 0,
            "test_new": 0,
            "test_answers_new": 0,
        },
        "quiz": [],
    }
    # The record of a lesson adds each call for puzzles to a list.
    drawn = []
    record = train.problems_of(regions.SMALL, drawn=drawn)
    clues, answers = record.draw(5, SIZE, 3)
    other, _ = record.fresh(2, SIZE, 3)
    assert [(kind, seed) for kind, seed, _, _ in drawn] == [("training", 3), ("test", 3)]
    assert drawn[0][2] is clues and drawn[0][3] is answers and drawn[1][2] is other
    assert (clues == regions.puzzles(regions.SMALL, 5, 3)[0]).all()
    assert (other == regions.puzzles(regions.SMALL, 2, 3, "test")[0]).all()
    # A real lesson at the small size: the grid has 288 answers, so nearly each answer of
    # the test is an answer of the training, and puzzles repeat.
    drawn.clear()
    found = inner.found_of(record, SIZE, 2000, 0)
    assert "failed" not in found
    lesson = train.repeats(drawn, {})["lesson"]
    assert 250 < lesson["answers"] <= 288 and lesson["test_answers_new"] <= 10
    assert lesson["test_new"] < lesson["test"] <= 400 and lesson["puzzles"] <= 2000


def test_the_script_of_the_layouts(scripts, regions, monkeypatch, capsys):
    """The count of the layouts of the small grid, with each of its answers, and one
    layout of the full grid: the one of the task."""
    layouts = scripts["layouts"]
    grids = layouts.latin(4)
    assert grids.shape == (576, 16) and len({tuple(grid) for grid in grids.tolist()}) == 576
    square = grids.reshape(576, 4, 4)
    assert (np.sort(square, axis=1) == np.arange(1, 5)[:, None]).all()
    assert (np.sort(square, axis=2) == np.arange(1, 5)).all()
    cut = list(layouts.cuts(4))
    assert len(cut) == len(set(cut)) == 117 and regions.boxes(4) in cut
    for layout in cut:
        assert sorted(cell for region in layout for cell in region) == list(range(16))
    # The layout of the task is none of them: two of its regions are not one piece. Its
    # answers give the sets of its rules, 64 different ones.
    assert tuple(sorted(regions.SMALL)) not in {tuple(sorted(layout)) for layout in cut}
    fine = regions.fits(grids, regions.SMALL)
    assert fine.sum() == 288
    assert layouts.count_of(regions.SMALL, grids[fine], 2000) == (64, True)
    assert layouts.different(regions.SMALL) == layouts.different(regions.boxes(4)) == 64
    # A layout with two rows as regions: 56 different sets of the rules, and the answers
    # give 64 sets, which are thus not those of the rules.
    rows = ((0, 1, 2, 3), (4, 5, 8, 9), (6, 7, 10, 11), (12, 13, 14, 15))
    assert rows in cut and layouts.different(rows) == 56
    assert layouts.count_of(rows, grids[regions.fits(grids, rows)], 2000) == (64, False)
    assert layouts.count_of(rows, grids[regions.fits(grids, rows)], 63) == (None, False)
    # With 3 answers a cell has 3 of its 4 digits at most: a candidate is in none of them,
    # and the count says so with a 0. With each answer but those with one candidate too.
    assert layouts.count_of(regions.SMALL, grids[fine][:3], 2000) == (0, False)
    most = grids[fine & (grids[:, 0] != 1)]
    assert len(most) == 216 and layouts.count_of(regions.SMALL, most, 2000) == (0, False)
    assert layouts.boxes_of(rows) == 0 and layouts.boxes_of(regions.boxes(4)) == 4
    assert layouts.boxes_of(regions.FULL) == 5

    head, line, totals = run(layouts, monkeypatch, capsys, "size=small")
    assert head == "small size: each layout of 4 regions, with each of its answers"
    assert json.loads(line) == {
        "answers": 288,
        "sets": 64,
        "boxes": 4,
        "regions": [list(box) for box in regions.boxes(4)],
    }
    assert totals.startswith("totals ")
    other = {"48": 2, "64": 6, "78": 12, "124": 40, "200": 2, "228": 18, "over": 28}
    assert json.loads(totals.removeprefix("totals ")) == {
        "layouts": 117, "no_answer": 8, "rules": 1, "sudoku": 1, "again": 0, "never": 0,
        "other": other,
    }
    assert sum(other.values()) + 8 + 1 == 117
    numbers = [int(regions.fits(grids, layout).sum()) for layout in cut]
    assert numbers.count(0) == 8 and numbers.count(1) == 0

    # The layout of the task at the full size: the trades 6 of the seed 11.
    asked, real = [], regions.grids

    def answers_of(layout, count, seed):
        asked.append((count, seed))
        return real(layout, count, seed)

    monkeypatch.setattr(regions, "grids", answers_of)
    seed, trades, layout, drawn, sets, same, again = layouts._full((11, 6, 120, 2000))
    assert (seed, trades, layout, sets, same) == (11, 6, regions.FULL, 324, True)
    # The answers of a layout have the seed 0, whatever the seed of the layout.
    assert (drawn, again) == (120, False) and asked == [(120, 0)]
    arguments = ("size=full", "seeds=1", "trades=4", "answers=40", "workers=1")
    head, *lines, totals = run(layouts, monkeypatch, capsys, *arguments)
    assert head == "full size: 1 seeds, trades 4, 40 answers, limit 2000"
    totals = json.loads(totals.removeprefix("totals "))
    assert totals["layouts"] == 1 and totals["no_answer"] == 0
    # 40 answers are too few for 729 candidates: one of them is in none. The layout gets
    # 160 answers, which have each candidate, and the search runs. With 8 answers and then
    # 32, a candidate is still in none: the layout is under `never`, and not over the limit.
    assert totals["rules"] == len(lines) == 0
    assert (totals["again"], totals["never"], sum(totals["other"].values())) == (1, 0, 1)
    for number in (0, 1):
        asked.clear()
        seed, trades, layout, drawn, sets, same, again = layouts._full((number, 4, 40, 2000))
        assert (seed, trades, drawn, again, same) == (number, 4, 160, True, False)
        assert sets is None or sets > 324
        # The more answers have the seed 0 too, whatever the seed of the layout.
        assert asked == [(40, 0), (160, 0)]
        assert layouts.count_of(layout, real(layout, 40, 0), 2000) == (0, False)
    full = ("size=full", "seeds=1", "trades=4", "workers=1")
    for more, counts in (("answers=120", (0, 0, 1)), ("answers=8", (1, 1, 0))):
        *_, totals = run(layouts, monkeypatch, capsys, *full, more)
        totals = json.loads(totals.removeprefix("totals "))
        assert (totals["again"], totals["never"], sum(totals["other"].values())) == counts
        assert totals["rules"] == totals["no_answer"] == 0 and totals["layouts"] == 1
    wrong = {
        "size=large": "The argument `size` is small or full.",
        "steps=3": "The script has no argument `steps`.",
        "seeds=0": "The argument `seeds` is 1 or more.",
        "answers=0": "The argument `answers` is 1 or more.",
        "limit=0": "The argument `limit` is 1 or more.",
        "workers=0": "The argument `workers` is 1 or more.",
        "trades=4,0": "The argument `trades` is 1 or more.",
    }
    for argument, text in wrong.items():
        monkeypatch.setattr(sys, "argv", ["layouts.py", argument])
        with pytest.raises(SystemExit, match=text):
            layouts.main()
    monkeypatch.setattr(sys, "argv", ["layouts.py", "seeds=1", "size=full", "seeds=2"])
    with pytest.raises(SystemExit, match="The argument `seeds` is there twice."):
        layouts.main()
    # The lines of the full size, with layouts that are made up: each has its seed, its
    # trades, the number of its answers and the number of its boxes of Sudoku.

    def made_up(job):
        seed, trades, count, limit = job
        return seed, trades, regions.FULL, count * (1 + 3 * seed), 324, True, bool(seed)

    monkeypatch.setattr(layouts, "_full", made_up)
    arguments = ("size=full", "seeds=2", "trades=6,9", "answers=120", "workers=1")
    head, *lines, totals = run(layouts, monkeypatch, capsys, *arguments)
    where = [list(region) for region in regions.FULL]
    assert [json.loads(line) for line in lines] == [
        {"seed": seed, "trades": trades, "answers": count, "sets": 324, "boxes": 5,
         "regions": where}
        for seed, count in ((0, 120), (1, 480))
        for trades in (6, 9)
    ]
    assert json.loads(totals.removeprefix("totals ")) == {
        "layouts": 4, "no_answer": 0, "rules": 4, "sudoku": 0, "again": 2, "never": 0,
        "other": {},
    }


class Asked(Exception):
    """A training asked for its first training: the test has what it wanted."""


@pytest.mark.parametrize("name", ["writes", "conflict", "naked"])
def test_a_lesson_reads_no_table_of_its_blocks(name, scripts, regions, model, monkeypatch):
    """Each chain of the task gets the same examples and the same sites with the model of
    Sudoku and with a model in which each weight of the blocks of the chain is 0. So a
    lesson reads no hand-written table of a block that it trains: no rule of the boxes
    comes into a training this way."""
    train = scripts["train"]
    chain = train.CHAINS[name]
    few = {"searches": 300, "random": 4_000, "few": 4_000, "device": "cpu", "seed": 2}
    for teacher in ("teacher", "_cause_sites", "states_of"):
        monkeypatch.setattr(inner, teacher, no_teacher)
    names = (*chain.inner, *chain.taught)
    assert any(table.any() for table in tables_of(model, names).values())
    blank = {key: np.zeros_like(table) for key, table in tables_of(model, names).items()}
    empty = inner.wire(model, blank, SIZE)
    assert not any(table.any() for table in tables_of(empty, names).values())
    asked = []

    def learn(layout, given, targets, **named):
        asked.append((given, targets, named["sites"]))
        raise Asked

    monkeypatch.setattr(inner, "learn", learn)
    for one in (model, empty):
        given_by = {"sudoku": train.problems_of(regions.SMALL)}
        with pytest.raises(Asked):
            inner.train(SIZE, one, ("sudoku",), {"sudoku": (chain,)}, problems=given_by, **few)
    (given, targets, sites), (other_given, other_targets, other_sites) = asked
    for mine, other in ((given, other_given), (targets, other_targets)):
        assert set(mine) == set(other) and mine
        assert all(np.array_equal(mine[key], other[key]) for key in mine)
        assert all(len(values) > 0 for values in mine.values())
    assert np.array_equal(sites.spots, other_sites.spots)
    for mine, other in ((sites.site, other_sites.site), (sites.kind, other_sites.kind)):
        assert set(mine) == set(other)
        assert all(np.array_equal(mine[key], other[key]) for key in mine)
