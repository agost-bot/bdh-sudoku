"""Tests of the experiment `experiments/never_both`: Sudoku with a rule of the form "these
two candidates are never both in an answer", the pairs that answers show, and the runs of
the model of Sudoku on such puzzles."""

import importlib
import itertools
import json
import sys

import numpy as np
import pytest
from test_spare_places import read_notes

from bdh_sudoku.backtracking import answers, inner, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "never_both"
POOL = REPO_DIR / "experiments" / "spare_places"
OTHER = REPO_DIR / "experiments" / "other_regions"
SIZE = inner.SMALL_SIZES
SCRIPTS = ("regions", "layouts", "train", "pool", "fit", "tasks", "measure", "learn", "overlap")
KNIGHT = ((1, 2), (2, 1), (1, -2), (2, -1), (-1, 2), (-2, 1), (-1, -2), (-2, -1))


@pytest.fixture(scope="module")
def scripts():
    """The scripts of the experiment, and those of `experiments/other_regions` and of
    `experiments/spare_places`, which they read, as modules. They import each other by
    their names, so the three folders are on the path while the tests of this file run. A
    module that another test loaded with one of these names is set aside, and it comes
    back at the end."""
    kept = {name: sys.modules.pop(name) for name in SCRIPTS if name in sys.modules}
    folders = [str(FOLDER), str(POOL), str(OTHER)]
    sys.path[:0] = folders
    try:
        yield {name: importlib.import_module(name) for name in SCRIPTS}
    finally:
        for folder in folders:
            while folder in sys.path:
                sys.path.remove(folder)
        for name in SCRIPTS:
            sys.modules.pop(name, None)
        sys.modules.update(kept)


@pytest.fixture(scope="module")
def model():
    """The small model with the hand-written weights."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)


@pytest.fixture(scope="module")
def every(scripts):
    """Each answer of the small Sudoku (288), by a count that is no search of the
    experiment: the grids with each digit once in each row and column, which fit the
    boxes."""
    regions, layouts = scripts["regions"], scripts["layouts"]
    grids = layouts.latin(4)
    return grids[regions.fits(grids, regions.boxes(4))]


def by_hand(grid, name, side):
    """Return if a grid breaks the rule of a task, with no list of pairs."""
    square = np.asarray(grid).reshape(side, side)
    for row, column in itertools.product(range(side), repeat=2):
        if not square[row, column]:
            continue
        steps = KNIGHT if name == "knight" else ((0, 1), (1, 0), (0, -1), (-1, 0))
        for down, right in steps:
            if not (0 <= row + down < side and 0 <= column + right < side):
                continue
            other = square[row + down, column + right]
            if name == "knight" and other == square[row, column]:
                return True
            if name == "consecutive" and other and abs(int(other) - int(square[row, column])) == 1:
                return True
    return False


def test_the_pairs_of_the_tasks(scripts, every):
    """The pairs of a task are two candidates each: one digit in two cells a knight's move
    apart, or two digits that differ by 1 in two cells side by side. `broken` counts the
    pairs that a grid has both candidates of."""
    tasks = scripts["tasks"]
    assert sorted(tasks.PAIRS) == ["consecutive", "corners", "king", "knight", "sudoku"]
    # Each task has a number of its own for the random numbers of its puzzles.
    assert tasks.NUMBERS == {
        "consecutive": 0, "knight": 1, "sudoku": 2, "corners": 3, "king": 4,
    }
    assert tasks.PAIRS["sudoku"](9) == [] and tasks.PAIRS["sudoku"](4) == []
    for side, knights, steps in ((4, 96, 144), (9, 2016, 2304)):
        pairs = tasks.knight(side)
        # 2 * (side - 1) * (side - 2) pairs of cells in each of the two forms of the move.
        assert len(pairs) == 4 * (side - 1) * (side - 2) * side == knights
        assert pairs == sorted(set(pairs)) and all(first < second for first, second in pairs)
        for first, second in pairs:
            assert first % side == second % side
            rows = abs(first // side // side - second // side // side)
            columns = abs(first // side % side - second // side % side)
            assert sorted((rows, columns)) == [1, 2]
        pairs = tasks.consecutive(side)
        # 2 * side * (side - 1) pairs of cells side by side, side - 1 pairs of digits, and
        # two ways to give the two digits to the two cells.
        assert len(pairs) == 2 * side * (side - 1) * (side - 1) * 2 == steps
        assert pairs == sorted(set(pairs)) and all(first < second for first, second in pairs)
        for first, second in pairs:
            assert abs(first % side - second % side) == 1
            rows = abs(first // side // side - second // side // side)
            columns = abs(first // side % side - second // side % side)
            assert sorted((rows, columns)) == [0, 1]
    foes = tasks.foes_of([(0, 5), (0, 9), (5, 9)])
    assert foes == {0: [5, 9], 5: [0, 9], 9: [0, 5]} and tasks.foes_of([]) == {}
    # The count of `broken` against a count with no list of pairs, for each answer of the
    # small Sudoku, and for grids with cells that have no digit.
    rng = np.random.default_rng(0)
    holes = every * (rng.random(every.shape) < 0.6)
    for name in ("knight", "consecutive"):
        pairs = tasks.PAIRS[name](4)
        for grids in (every, holes):
            counts = tasks.broken(grids, pairs, 4)
            assert counts.shape == (288,) and counts.dtype == np.int64
            assert [count > 0 for count in counts] == [by_hand(grid, name, 4) for grid in grids]
    assert tasks.broken(every, [], 4).tolist() == [0] * 288
    # The count takes some grids at a time: the same numbers for each size of its table.
    pairs = tasks.knight(4)
    whole = tasks.broken(holes, pairs, 4)
    assert whole.sum() > 0 and whole.tolist() == [
        sum(grid[one // 4] == one % 4 + 1 and grid[two // 4] == two % 4 + 1 for one, two in pairs)
        for grid in holes.tolist()
    ]
    for part in (1, 96, 97, 500, 96 * 288, 10**9):
        assert np.array_equal(tasks.broken(holes, pairs, 4, part), whole)
    none = tasks.broken(holes[:0], pairs, 4)
    assert none.shape == (0,) and none.dtype == np.int64
    grid = np.zeros(16, dtype=np.int64)
    grid[[0, 6, 9]] = 3
    # The cells 0 and 6, 0 and 9: a knight's move apart. The cells 6 and 9 are not.
    assert tasks.broken([grid], tasks.knight(4), 4).tolist() == [2]


def test_the_search_with_pairs(scripts, every):
    """The search counts the grids that fit the rules of Sudoku and have no pair: the
    same grids as a count over each answer of the small Sudoku."""
    tasks, regions = scripts["tasks"], scripts["regions"]
    boxes, empty = regions.boxes(4), np.zeros(16, dtype=np.int64)
    wanted = {}
    for name in ("sudoku", "knight", "consecutive"):
        pairs = tasks.PAIRS[name](4)
        fine = every[tasks.broken(every, pairs, 4) == 0]
        wanted[name] = len(fine)
        assert tasks.solutions(empty, boxes, pairs, limit=1000) == len(fine)
        assert tasks.solutions(empty, boxes, pairs) == min(2, len(fine))
        # With clues: the answers that have them.
        for cells in ([0], [0, 5], [3, 6, 12]):
            puzzle = empty.copy()
            puzzle[cells] = every[7][cells]
            has = (fine[:, cells] == every[7][cells]).all(axis=1)
            assert tasks.solutions(puzzle, boxes, pairs, limit=1000) == int(has.sum())
    assert wanted == {"sudoku": 288, "knight": 24, "consecutive": 0}
    # The 24 answers of the task `knight` are one grid with each order of its digits.
    fine = every[tasks.broken(every, tasks.knight(4), 4) == 0]
    forms = set()
    for grid in fine.tolist():
        # The digits get the names of their places in the first row.
        forms.add(tuple(grid[:4].index(digit) for digit in grid))
    assert len(forms) == 1 and len({tuple(grid) for grid in fine.tolist()}) == 24
    # Two clues that are a pair, or that break a rule of Sudoku: no answer.
    puzzle = empty.copy()
    puzzle[[0, 6]] = 2
    assert tasks.solutions(puzzle, boxes, tasks.knight(4)) == 0
    assert tasks.solutions(puzzle, boxes, []) == 2
    # One pair alone, of the two clues: the other grids of Sudoku stay, and none has both.
    assert tasks.solutions(puzzle, boxes, [(1, 25)]) == 0
    assert tasks.solutions(puzzle, boxes, [(1, 26)]) == 2
    one = empty.copy()
    one[0] = 2
    with_one = every[every[:, 0] == 2]
    assert tasks.solutions(one, boxes, [(1, 25)], limit=1000) == int((with_one[:, 6] != 2).sum())
    puzzle[1] = 2
    assert tasks.solutions(puzzle, boxes, []) == 0
    with pytest.raises(ValueError, match="A clue is a digit from 1 to 4"):
        tasks.solutions(np.full(16, 5), boxes, [])
    with pytest.raises(ValueError, match="The limit of a count of answers is 1 or more."):
        tasks.solutions(empty, boxes, [], limit=0)
    # A search of more steps than it may take.
    with pytest.raises(regions._TooLong):
        tasks.solutions(empty, boxes, [], limit=1000, steps=20)
    assert tasks.solutions(empty, boxes, [], limit=1, steps=20) == 1
    # The search puts the grid back as it was: the cover after a search that found each
    # answer is the cover before it.
    foes = tasks.foes_of(tasks.knight(4))
    fill, rules_of = regions._cover(boxes)
    before = {rule: set(some) for rule, some in fill.items()}
    assert tasks._search(fill, rules_of, foes, [], 1000) == 24
    assert fill == before


def test_the_puzzles_of_a_task(scripts, every):
    """A puzzle of a task has one answer that fits the rules of Sudoku and has no pair,
    and it can have more grids that fit the rules of Sudoku alone."""
    tasks, regions = scripts["tasks"], scripts["regions"]
    boxes, pairs = regions.boxes(4), tasks.knight(4)
    # The answers of a task, with each cell as a clue: grids of Sudoku with no pair, by a
    # check that reads no list of pairs.
    whole, grids = tasks.puzzles(boxes, "knight", 30, 3, least=1.0, most=1.0)
    assert np.array_equal(whole, grids) and regions.fits(grids, boxes).all()
    assert not any(by_hand(grid, "knight", 4) for grid in grids)
    quiz, solved = tasks.puzzles(boxes, "knight", 12, 3, least=0.0, most=0.0)
    assert quiz.shape == solved.shape == (12, 16) and quiz.dtype == np.int64
    assert regions.fits(solved, boxes, quiz).all()
    assert tasks.broken(solved, pairs, 4).tolist() == [0] * 12
    for puzzle, answer in zip(quiz, solved, strict=True):
        assert tasks.solutions(puzzle, boxes, pairs) == 1
        # No clue can leave: the puzzle has as few clues as this order of the cells gives.
        for cell in np.flatnonzero(puzzle):
            less = puzzle.copy()
            less[cell] = 0
            assert tasks.solutions(less, boxes, pairs) == 2
    # The 24 answers are one grid with other names of its digits: 3 clues name them, and
    # the rules of Sudoku alone leave more grids.
    assert ((quiz > 0).sum(axis=1) == 3).all()
    assert all(regions.solutions(puzzle, boxes) == 2 for puzzle in quiz)
    # The same puzzles with more processes, and other puzzles for another seed or kind.
    again = tasks.puzzles(boxes, "knight", 12, 3, least=0.0, most=0.0, workers=2)
    assert np.array_equal(again[0], quiz) and np.array_equal(again[1], solved)
    for more in ({"seed": 4}, {"kind": "test"}):
        named = {"seed": 3, "kind": "training"} | more
        other = tasks.puzzles(boxes, "knight", 12, named["seed"], named["kind"], 0.0, 0.0)
        assert not np.array_equal(other[1], solved)
    # A share of the cells keeps its clues, and with each cell a puzzle is its answer.
    quiz, solved = tasks.puzzles(boxes, "knight", 6, 0, least=0.5, most=0.5)
    assert ((quiz > 0).sum(axis=1) == 8).all() and regions.fits(solved, boxes, quiz).all()
    quiz, solved = tasks.puzzles(boxes, "knight", 6, 0, least=1.0, most=1.0)
    assert np.array_equal(quiz, solved)
    # The task with no pairs: puzzles of Sudoku, with one answer by its rules.
    quiz, solved = tasks.puzzles(boxes, "sudoku", 6, 0, least=0.0, most=0.0)
    assert all(regions.solutions(puzzle, boxes) == 1 for puzzle in quiz)
    with pytest.raises(ValueError, match="There is no task `queen`."):
        tasks.puzzles(boxes, "queen", 1, 0)
    # A task with no answer for these regions has no puzzle: the small grid has no answer
    # in which no two digits that differ by 1 are side by side.
    assert tasks.has_answer(boxes, "sudoku") and tasks.has_answer(boxes, "knight")
    assert not tasks.has_answer(boxes, "consecutive")
    assert error_of(tasks.puzzles, boxes, "consecutive", 2, 0) == (
        ValueError, "The task `consecutive` has no answer with these regions.",
    )


def test_an_answer_with_two_candidates(scripts):
    """`with_both` says if an answer of a task can have two candidates: it finds one, or
    its search ends with none."""
    tasks, regions = scripts["tasks"], scripts["regions"]
    boxes, pairs = regions.boxes(4), tasks.knight(4)
    rng = np.random.default_rng(0)
    # The digit 1 in the cells 0 and 6: a pair of the task. In the cells 0 and 5: one box.
    assert tasks.with_both(0 * 4 + 0, 6 * 4 + 0, boxes, pairs, rng) == (None, True)
    assert tasks.with_both(0 * 4 + 0, 5 * 4 + 0, boxes, pairs, rng) == (None, True)
    # Two digits of one cell.
    assert tasks.with_both(0 * 4 + 0, 0 * 4 + 1, boxes, pairs, rng) == (None, True)
    # With no pairs, the digit 1 can be in the cells 0 and 6.
    grid, sure = tasks.with_both(0 * 4 + 0, 6 * 4 + 0, boxes, [], rng)
    assert sure and grid[0] == 1 and grid[6] == 1 and regions.fits([grid], boxes).all()
    # Each two candidates, against the 24 answers of the task.
    fine = np.array(
        [grid for grid in scripts["layouts"].latin(4) if regions.fits([grid], boxes).all()]
    )
    fine = fine[tasks.broken(fine, pairs, 4) == 0]
    assert len(fine) == 24
    for first, second in itertools.combinations(range(0, 64, 5), 2):
        grid, sure = tasks.with_both(first, second, boxes, pairs, rng)
        has = (fine[:, first // 4] == first % 4 + 1) & (fine[:, second // 4] == second % 4 + 1)
        assert sure and (grid is not None) == bool(has.any())
        if grid is not None:
            assert grid[first // 4] == first % 4 + 1 and grid[second // 4] == second % 4 + 1
            assert any((grid == one).all() for one in fine)
    # A search that may take no step is not sure.
    assert tasks.with_both(0, 21, boxes, pairs, rng, tries=0) == (None, False)


def test_the_pairs_that_answers_show(scripts, every):
    """`read_pairs` gives the pairs of candidates that no answer has both, outside the
    causes: with each answer of the small Sudoku none, and with the answers of the task
    `knight` each pair of the task."""
    tasks, regions, measure = scripts["tasks"], scripts["regions"], scripts["measure"]
    boxes = regions.boxes(4)
    rules = regions.rules(boxes)
    assert measure.read_pairs(every, rules, 4) == []
    # With no causes, the pairs are those inside the rules: two candidates of one rule.
    inside = {
        (first, second) for rule in rules for first in rule for second in rule if first < second
    }
    assert set(measure.read_pairs(every, [], 4)) == inside
    # A candidate that no answer has is a pair with each other candidate that is in no
    # cause with it, and no pair with itself.
    alone = measure.read_pairs(every[:1], [], 4)
    assert all(first < second for first, second in alone)
    has = set(np.flatnonzero(answers.one_hot(every[:1], 4).reshape(-1)).tolist())
    assert len(has) == 16 and len(alone) == 64 * 63 // 2 - 16 * 15 // 2
    # A few answers show pairs by chance, and each pair is two candidates that no answer
    # of them has both.
    few = every[::40]
    pairs = measure.read_pairs(few, rules, 4)
    assert pairs == sorted(pairs) and len(pairs) > 0 and not set(pairs) & inside
    hot = answers.one_hot(few, 4).reshape(len(few), -1)
    for first, second in itertools.combinations(range(64), 2):
        together = bool((hot[:, first] * hot[:, second]).any())
        assert ((first, second) in pairs) == (not together and (first, second) not in inside)
    # The answers of the task `knight`: each pair of the task, and more. They are one
    # grid with each order of its digits, so two cells that it gives one digit never have
    # two digits, and no answer of the task can have both candidates of such a pair.
    knight = tasks.knight(4)
    fine = every[tasks.broken(every, knight, 4) == 0]
    pairs = measure.read_pairs(fine, rules, 4)
    assert set(knight) <= set(pairs) and not set(knight) & inside
    rng = np.random.default_rng(0)
    for first, second in set(pairs) - set(knight):
        assert tasks.with_both(first, second, boxes, knight, rng) == (None, True)


def run(script, monkeypatch, capsys, *arguments):
    """Run a script with arguments and return the lines of its output."""
    monkeypatch.setattr(sys, "argv", [f"{script.__name__}.py", *arguments])
    script.main()
    return capsys.readouterr().out.splitlines()


def error_of(call, *given):
    """Return the kind and the text of the error that a call stops with, or None: a test
    says with it which error it wants, and another error is no crash of the test."""
    try:
        call(*given)
    except BaseException as error:
        return type(error), str(error)
    return None


def test_the_runs_of_a_model_on_puzzles_of_a_task(scripts, model, monkeypatch):
    """`runs_of` counts the runs of a model that end with a grid of Sudoku, with the
    answer of the puzzle, and with a grid that has a pair of the task. The model of Sudoku
    knows no pair: for puzzles with more than one grid of Sudoku it can end with another
    grid than the answer."""
    tasks, regions, measure = scripts["tasks"], scripts["regions"], scripts["measure"]
    boxes, pairs = regions.boxes(4), tasks.knight(4)
    quiz, solved = tasks.puzzles(boxes, "knight", 40, 0, "comparison", 0.0, 0.0)
    line, result = measure.runs_of(model, quiz, solved, pairs, boxes, 2)
    assert list(line) == ["stopped", "grid", "answer", "wrong", "guesses"]
    assert line["stopped"] == line["grid"] == 40
    # A grid of Sudoku with the clues is the answer, or it has a pair of the task: the
    # puzzle has one answer with no pair.
    assert line["answer"] + line["wrong"] == 40 and line["wrong"] > 0
    assert regions.fits(result.digits, boxes, quiz).all()
    same = (result.digits == solved).all(axis=1)
    assert line["answer"] == int(same.sum())
    assert (tasks.broken(result.digits, pairs, 4) > 0).tolist() == (~same).tolist()
    assert line["guesses"] == round(float(result.pushes.mean()), 2) > 0
    # With the runs of a model: the runs that end as its run does.
    again, _ = measure.runs_of(model, quiz, solved, pairs, boxes, 2, result)
    assert again == line | {"same_run": 40}
    # With their answers as the puzzles, each run ends with the answer and no guess.
    line, _ = measure.runs_of(model, solved, solved, pairs, boxes, 2)
    assert line == {"stopped": 40, "grid": 40, "answer": 40, "wrong": 0, "guesses": 0.0}
    # A grid that does not fit the clues or the rules of Sudoku is no grid of the count.
    line, _ = measure.runs_of(model, quiz, solved[::-1], pairs, boxes, 2)
    assert line["grid"] == 40 and line["answer"] < 40
    clash = quiz.copy()
    clash[:, :2] = 1
    line, _ = measure.runs_of(model, clash, solved, pairs, boxes, 2)
    assert (line["grid"], line["answer"], line["wrong"]) == (0, 0, 0)
    # A run that ends with a grid of Sudoku that does not fit the clues: the runs of the
    # puzzles, counted for puzzles with another digit as each clue.
    facts = scripts["train"].runs(model, quiz, boxes, 2, None)
    monkeypatch.setattr(scripts["train"], "runs", lambda *given: facts)
    line, _ = measure.runs_of(model, quiz, solved, pairs, boxes, 2)
    assert line["grid"] == 40
    other = np.where(quiz > 0, quiz % 4 + 1, 0)
    assert ((quiz > 0).sum(axis=1) > 0).all()
    line, _ = measure.runs_of(model, other, solved, pairs, boxes, 2)
    assert (line["stopped"], line["grid"], line["answer"], line["wrong"]) == (40, 0, 0, 0)


def test_the_lines_of_the_measurement(scripts, model, every, monkeypatch, capsys):
    """The script at the small size, with the task `sudoku` and with the task `knight`:
    each number of a line against a count of this test."""
    tasks, regions, measure = scripts["tasks"], scripts["regions"], scripts["measure"]
    boxes, rules = regions.boxes(4), regions.rules(regions.boxes(4))
    arguments = ("size=small", "answers=200", "counts=10,50,200", "lesson=100", "test=50")
    arguments += ("puzzles=20", "shares=0,0.5", "workers=1", "threads=2")
    # A search for the pairs that are left, if they are 10 or fewer.
    monkeypatch.setattr(measure, "CHECKED", 10)
    lines = run(measure, monkeypatch, capsys, *arguments, "task=sudoku", "seed=2")
    text = "small size, task sudoku, seed 2, answers 200, lesson 100, test 50, puzzles 20"
    assert lines[0] == f"{text}, shares 0.0,0.5"
    lines = [json.loads(line) for line in lines[1:]]
    assert lines[0] == {"pairs": 0, "inside": 0, "new": 0}
    grids = tasks.puzzles(boxes, "sudoku", 200, 2, "training", 1.0, 1.0)[1]
    others = tasks.puzzles(boxes, "sudoku", 50, 2, "test", 1.0, 1.0)[1]
    seen = {tuple(grid) for grid in grids.tolist()}
    assert lines[1] == {
        "answers": 200, "different": len(seen), "test": 50,
        "test_seen": sum(tuple(grid) in seen for grid in others.tolist()),
        "seconds": lines[1]["seconds"],
    }
    assert 1 < len(seen) < 200
    assert lines[2] == {"causes": {"answers": 100, "found": 64, "named": 64}}
    rng = np.random.default_rng(0)
    for line, count in zip(lines[3:6], (10, 50, 200), strict=True):
        pairs = measure.read_pairs(grids[:count], rules, 4)
        assert list(line)[:6] == ["count", "found", "task", "other", "misfits", "in_test"]
        assert (line["count"], line["found"], line["task"]) == (count, len(pairs), 0)
        assert line["other"] == len(pairs)
        assert line["misfits"] == int((tasks.broken(others, pairs, 4) > 0).sum())
        seen = [pair for pair in pairs if tasks.broken(others, [pair], 4).any()]
        assert line["in_test"] == len(seen)
        if len(pairs) - len(seen) <= measure.CHECKED:
            # Each two candidates outside the rules of Sudoku are in an answer together.
            assert line["possible"] == len(pairs) - len(seen)
            assert (line["never"], line["unsure"]) == (0, 0)
            assert list(line)[6:] == ["possible", "never", "unsure", "seconds"]
        else:
            assert list(line)[6:] == ["seconds"]
    left = [line["other"] - line["in_test"] for line in lines[3:6]]
    assert left[0] > measure.CHECKED >= left[1] > left[2] == 0
    assert lines[3]["misfits"] > 0 and lines[4]["in_test"] > 0 and lines[4]["possible"] > 0
    monkeypatch.setattr(measure, "CHECKED", 200)
    learned = measure.read_pairs(grids[:100], rules, 4)
    for line, share, place in zip(lines[6:], (0.0, 0.5), (1, 2), strict=True):
        seed = 2 + 1000 * place
        quiz, solved = tasks.puzzles(boxes, "sudoku", 20, seed, "comparison", share, share)
        assert list(line) == [
            "share", "puzzles", "clues", "fewest", "most", "one_sudoku", "stopped", "grid",
            "answer", "wrong", "guesses", "cut", "seconds",
        ]
        assert (line["share"], line["puzzles"]) == (share, 20)
        clues = (quiz > 0).sum(axis=1)
        assert line["clues"] == round(float(clues.mean()), 2)
        assert (line["fewest"], line["most"]) == (int(clues.min()), int(clues.max()))
        # A puzzle of Sudoku has one grid, and the model ends with it.
        assert line["one_sudoku"] == line["stopped"] == line["grid"] == line["answer"] == 20
        assert line["wrong"] == 0
        assert line["cut"] == int((tasks.broken(solved, learned, 4) > 0).sum())
    assert len(lines) == 8 and lines[6]["clues"] < lines[7]["clues"] == 8.0
    # The puzzles with as few clues as the search finds do not all have as many, and each
    # puzzle of the other set has 8.
    assert lines[6]["fewest"] < lines[6]["clues"] < lines[6]["most"]
    assert (lines[7]["fewest"], lines[7]["most"]) == (8, 8)
    # The task `knight`: its 24 answers give the search for the causes more sets than its
    # limit, and the script stops there.
    with pytest.raises(SystemExit) as stop:
        run(measure, monkeypatch, capsys, *arguments, "task=knight")
    assert str(stop.value) == "The search for the causes needs more answers."
    lines = capsys.readouterr().out.splitlines()
    assert json.loads(lines[1]) == {"pairs": 96, "inside": 0, "new": 96}
    assert json.loads(lines[2])["different"] == 24
    line = json.loads(lines[3])["causes"]
    assert (line["answers"], line["found"]) == (100, None)
    assert "More than 2000 sets" in line["reason"]
    assert len(lines) == 4
    # With the causes of Sudoku as what the search finds: each pair of the task is a pair
    # that the answers show, from the first count on.
    asked = []

    def causes(grids, order, limit):
        asked.append((len(grids), order, limit))
        return rules, {}

    monkeypatch.setattr(measure.answers, "causes", causes)
    lines = run(measure, monkeypatch, capsys, *arguments, "task=knight")
    # The search gets the answers of the lesson, and not each answer of the run.
    assert asked == [(100, 2, 2000)]
    lines = [json.loads(line) for line in lines[1:]]
    assert lines[2] == {"causes": {"answers": 100, "found": 64, "named": 64}}
    knight = tasks.knight(4)
    grids = tasks.puzzles(boxes, "knight", 200, 0, "training", 1.0, 1.0)[1]
    others = tasks.puzzles(boxes, "knight", 50, 0, "test", 1.0, 1.0)[1]
    for line, count in zip(lines[3:6], (10, 50, 200), strict=True):
        pairs = measure.read_pairs(grids[:count], rules, 4)
        assert (line["found"], line["task"]) == (len(pairs), 96)
        assert line["other"] == len(pairs) - 96 > 0
        assert line["misfits"] == int((tasks.broken(others, pairs, 4) > 0).sum())
        seen = [pair for pair in pairs if tasks.broken(others, [pair], 4).any()]
        assert line["in_test"] == len(seen) and not set(seen) & set(knight)
        assert "possible" not in line and len(pairs) - 96 - len(seen) > measure.CHECKED
    # The first 10 answers do not have each of the 24 answers: an answer of the test has a
    # pair that they show. The 200 answers have each of them, and each other pair is one
    # that no answer of the task can have both of.
    assert len({tuple(grid) for grid in grids[:10].tolist()}) < 24 and lines[3]["misfits"] > 0
    assert len({tuple(grid) for grid in grids.tolist()}) == 24
    assert lines[5]["misfits"] == 0 and lines[5]["other"] > measure.CHECKED
    for pair in set(measure.read_pairs(grids, rules, 4)) - set(knight):
        assert tasks.with_both(*pair, boxes, knight, rng) == (None, True)
    # With a larger number of pairs that get a search, the line says the same.
    monkeypatch.setattr(measure, "CHECKED", 10_000)
    again = run(measure, monkeypatch, capsys, *arguments, "task=knight")
    again = [json.loads(line) for line in again[1:]]
    assert (again[5]["in_test"], again[5]["possible"], again[5]["unsure"]) == (0, 0, 0)
    assert again[5]["never"] == again[5]["other"]
    # Against the 24 answers of the task: a pair by chance is one that one of them has
    # both candidates of, in an answer of the test or not, and each other pair is one
    # that no answer of the task has.
    fine = every[tasks.broken(every, knight, 4) == 0]
    for mine, count in zip(again[3:6], (10, 50, 200), strict=True):
        more = set(measure.read_pairs(grids[:count], rules, 4)) - set(knight)
        seen = {pair for pair in more if tasks.broken(others, [pair], 4).any()}
        able = {pair for pair in more if tasks.broken(fine, [pair], 4).any()}
        assert seen <= able and mine["in_test"] == len(seen)
        assert (mine["possible"], mine["unsure"]) == (len(able - seen), 0)
        assert mine["never"] == len(more - able) == again[5]["never"]
    assert again[3]["in_test"] > 0
    for mine, line in zip(again[3:], lines[3:], strict=True):
        assert {key: mine[key] for key in line if key != "seconds"} == {
            key: line[key] for key in line if key != "seconds"
        }
    # The puzzles with as few clues as the search finds have 3 clues and more than one
    # grid of Sudoku: the model ends with a grid of Sudoku for each, and with a pair of
    # the task for some.
    first, second = lines[6:]
    assert (first["clues"], first["one_sudoku"]) == (3.0, 0)
    assert first["stopped"] == first["grid"] == 20
    assert first["answer"] + first["wrong"] == 20 and first["wrong"] > 0
    # With 8 clues, some puzzles have one grid of Sudoku: the model ends with the answer
    # for each of them.
    quiz, solved = tasks.puzzles(boxes, "knight", 20, 2000, "comparison", 0.5, 0.5)
    one = [regions.solutions(puzzle, boxes) == 1 for puzzle in quiz]
    assert (second["clues"], second["one_sudoku"]) == (8.0, sum(one)) and 0 < sum(one) < 20
    mine, result = measure.runs_of(model, quiz, solved, knight, boxes, 2)
    assert {key: second[key] for key in mine} == mine
    assert (result.digits == solved).all(axis=1)[one].all()
    assert second["answer"] + second["wrong"] == 20 and second["answer"] >= sum(one)
    assert first["cut"] == second["cut"] == 0
    # The arguments.
    for wrong, text in (
        (("size=large",), "The argument `size` is small or full."),
        (("task=queen",), "There is no task `queen`."),
        (("tasks=knight",), "The script has no argument `tasks`."),
        (("answers=0",), "The argument `answers` is 1 or more."),
        (("test=0",), "The argument `test` is 1 or more."),
        (("puzzles=0",), "The argument `puzzles` is 1 or more."),
        (("workers=0",), "The argument `workers` is 1 or more."),
        (("seed=-1",), "The argument `seed` is 0 or more, and under 1000."),
        (("seed=1000",), "The argument `seed` is 0 or more, and under 1000."),
        (("counts=0,10",), "A count and the lesson have 1 answer or more, and `answers` at most."),
        (("counts=10,300", "answers=200"),
         "A count and the lesson have 1 answer or more, and `answers` at most."),
        (("lesson=300", "answers=200", "counts=10"),
         "A count and the lesson have 1 answer or more, and `answers` at most."),
        (("lesson=0",), "The argument `lesson` is 1 or more."),
        (("counts=50,10",), "The counts go up, and no share is there twice."),
        (("counts=10,10",), "The counts go up, and no share is there twice."),
        (("shares=0.2,0.2",), "The counts go up, and no share is there twice."),
        (("shares=-0.1",), "A share of `shares` is from 0 to 1."),
        (("shares=1.5",), "A share of `shares` is from 0 to 1."),
    ):
        with pytest.raises(SystemExit) as stop:
            run(measure, monkeypatch, capsys, *wrong)
        assert str(stop.value) == text
    # A task with no answer at a size stops the script with a text, before a draw.
    assert error_of(run, measure, monkeypatch, capsys, "size=small", "task=consecutive") == (
        SystemExit, "The task `consecutive` has no answer at the small size.",
    )


def test_the_pairs_of_a_measurement_of_the_full_size(scripts, monkeypatch, capsys):
    """The first line of a measurement of the full size: the pairs of the task, and how
    many of them a rule of Sudoku has already. A pair of the knight is in a rule of Sudoku
    if its two cells are in one box. The measurement stops here at its first draw."""
    tasks, regions, measure = scripts["tasks"], scripts["regions"], scripts["measure"]
    boxes = regions.boxes(9)
    rules = [sorted(rule) for rule in regions.rules(boxes)]

    def box(candidate):
        cell = candidate // 9
        return cell // 9 // 3, cell % 9 // 3

    knight = tasks.knight(9)
    new = measure.new_pairs(knight, rules)
    assert new == [pair for pair in knight if box(pair[0]) != box(pair[1])]
    assert (len(knight), len(new)) == (2016, 1368)
    assert measure.new_pairs(tasks.consecutive(9), rules) == tasks.consecutive(9)
    # Two candidates of one cell, and two of one row, are in a rule together.
    assert measure.new_pairs([(0, 5), (0, 9 * 8), (0, 9 * 12), (4, 9 * 80 + 4)], rules) == [
        (0, 9 * 12), (4, 9 * 80 + 4),
    ]  # fmt: skip
    assert measure.new_pairs([], rules) == []

    class Stopped(Exception):
        pass

    def stop(*given, **named):
        raise Stopped

    asked = []
    monkeypatch.setattr(tasks, "puzzles", stop)
    monkeypatch.setattr(tasks, "has_answer", lambda regions, name: asked.append(name) or True)
    wanted = {"knight": (2016, 648, 1368), "consecutive": (2304, 0, 2304), "sudoku": (0, 0, 0)}
    for name, numbers in wanted.items():
        capsys.readouterr()
        with pytest.raises(Stopped):
            run(measure, monkeypatch, capsys, f"task={name}", "workers=1", "threads=1")
        head, line = capsys.readouterr().out.splitlines()
        assert head.startswith(f"full size, task {name}, seed 0, answers 16000, lesson 2000")
        assert json.loads(line) == dict(zip(("pairs", "inside", "new"), numbers, strict=True))
    assert asked == list(wanted)


def test_the_lines_of_the_training(scripts, model, monkeypatch, capsys, tmp_path):
    """A training that is made up: the script gives it puzzles of the task with no
    teacher, and it says if the learned rule of each chain is that of the model of
    Sudoku."""
    tasks, regions, train = scripts["tasks"], scripts["regions"], scripts["train"]
    measure, learn = scripts["measure"], scripts["learn"]
    boxes, knight = regions.boxes(4), tasks.knight(4)
    names = {chain.name: (*chain.inner, *chain.taught) for chain in train.CHAINS.values()}
    calls = []

    def made_up(size, given, tasks_of, chains, **options):
        calls.append((size, given, tasks_of, chains, options))
        if "progress" in options:
            assert "report" in options and "keep" not in options
            options["progress"]({"step": 3})
        learned, facts = {}, []
        for chain in chains["sudoku"]:
            for name in names[chain.name]:
                table = trained.hand(given, "sudoku", trained.block_of("sudoku", name))
                # The training with the seed 2 gives a model with no rule of `naked`.
                learned["sudoku", name] = table * (options["seed"] != 2 or name != "naked")
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5}
            fact |= {"exact": options["seed"] != 1 or chain.name != "naked"}
            fact["answers"] = {"causes": 64, "known": True, "check": {"answers": 6}}
            facts.append(fact)
        return learned, facts

    monkeypatch.setattr(inner, "train", made_up)
    notes = tmp_path / "notes.txt"
    arguments = ("size=small", "seeds=0,1", "lesson=30", "random=7", "few=5", "workers=1")
    lines = run(learn, monkeypatch, capsys, *arguments, "threads=2", "compare=20", f"notes={notes}")
    text = "small size, task knight, {'random': 7, 'few': 5}, device cpu, lesson 30"
    assert lines[0] == f"{text}, compare 20, share 0.3, chains writes,conflict,naked"
    lines = [json.loads(line) for line in lines[1:]]
    assert [line["seed"] for line in lines] == [0] * 4 + [1] * 4
    for (size, given, tasks_of, chains, options), seed in zip(calls, (0, 1), strict=True):
        assert size == SIZE and given is not None and tasks_of == ("sudoku",)
        assert chains == {"sudoku": tuple(train.CHAINS.values())}
        ((task, record),) = options.pop("problems").items()
        assert task == "sudoku" and record.teacher is False
        assert sorted(options) == [
            "device", "few", "progress", "random", "report", "searches", "seed",
        ]
        assert (options["searches"], options["random"], options["few"]) == (30, 7, 5)
        assert (options["seed"], options["device"]) == (seed, "cpu")
        # The puzzles of a lesson are those of the task: one answer with no pair.
        for draw, kind in ((record.draw, "training"), (record.fresh, "test")):
            quiz, solved = draw(5, SIZE, seed)
            wanted = tasks.puzzles(boxes, "knight", 5, seed, kind)
            assert np.array_equal(quiz, wanted[0]) and np.array_equal(solved, wanted[1])
            assert tasks.broken(solved, knight, 4).tolist() == [0] * 5
            assert all(tasks.solutions(puzzle, boxes, knight) == 1 for puzzle in quiz)
        assert record.known(regions.rules(boxes)[::-1], SIZE)
        assert not record.known(regions.rules(boxes)[1:], SIZE)
    first, second = lines[:4], lines[4:]
    for mine, seed in ((first, 0), (second, 1)):
        assert [line.get("chain") for line in mine[:3]] == ["writes", "conflict", "naked"]
        assert all(line["known"] is True and line["causes"] == 64 for line in mine[:3])
        assert all(all(line["reference"].values()) for line in mine[:3])
        # The rule of a chain is compared if each chain of the seed is solved.
        assert all(("reference_rule" in line) == (seed == 0) for line in mine[:3])
        assert list(mine[3])[:4] == ["seed", "puzzles", "share", "clues"]
        assert (mine[3]["puzzles"], mine[3]["share"]) == (20, 0.3)
        quiz, solved = tasks.puzzles(boxes, "knight", 20, seed + 1000, "comparison", 0.3, 0.3)
        assert mine[3]["clues"] == round(float((quiz > 0).sum(axis=1).mean()), 2)
        wanted, _ = measure.runs_of(model, quiz, solved, knight, boxes, 2)
        assert mine[3]["sudoku"] == wanted
        assert ("learned" in mine[3]) == (seed == 0)
    assert all(line["reference_rule"] is True for line in first[:3])
    # The learned model has the tables of the model of Sudoku: each run ends as its run.
    assert first[3]["learned"] == first[3]["sudoku"] | {"same_run": 20}
    assert first[3]["sudoku"]["wrong"] > 0
    assert [json.loads(line)["state"] for line in notes.read_text().splitlines()] == [
        {"step": 3}, {"step": 3},
    ]
    # A learned model with other tables: the runs are those of this model, and some end
    # another way than the runs of the model of Sudoku.
    more = ("size=small", *arguments[2:], "threads=2", "compare=20", "seeds=2")
    lines = run(learn, monkeypatch, capsys, *more)
    last = json.loads(lines[-1])
    quiz, solved = tasks.puzzles(boxes, "knight", 20, 1002, "comparison", 0.3, 0.3)
    wanted, before = measure.runs_of(model, quiz, solved, knight, boxes, 2)
    assert last["sudoku"] == wanted and json.loads(lines[3])["reference"] == {"naked": False}
    # The rule of the changed chain is not that of the model of Sudoku, and the rules of
    # the two other chains are.
    control = [json.loads(line) for line in lines[1:4]]
    assert [line["chain"] for line in control] == ["writes", "conflict", "naked"]
    assert [line["reference_rule"] for line in control] == [True, True, False]
    learned, _ = made_up(SIZE, model, ("sudoku",), {"sudoku": tuple(train.CHAINS.values())}, seed=2)
    calls.pop()
    mine = inner.wire(model, learned, SIZE)
    wanted, _ = measure.runs_of(mine, quiz, solved, knight, boxes, 2, before)
    assert last["learned"] == wanted and wanted["same_run"] < 20
    # Without `compare` and `notes`: the lines of the chains alone, and no notes.
    lines = run(learn, monkeypatch, capsys, *arguments, "chains=naked", "task=sudoku")
    assert lines[0].endswith("compare 0, share 0.3, chains naked") and len(lines) == 3
    assert "small size, task sudoku" in lines[0]
    assert "progress" not in calls[-1][4] and "report" not in calls[-1][4]
    assert calls[-1][3] == {"sudoku": (train.CHAINS["naked"],)}
    for wrong, text in (
        (("size=large",), "The argument `size` is small or full."),
        (("task=queen",), "There is no task `queen`."),
        (("device=tpu",), "The argument `device` is cpu or cuda."),
        (("tries=2",), "The script has no argument `tries`."),
        (("seeds=-1",), "The argument `seeds` is 0 or more."),
        (("compare=-1",), "The argument `compare` is 0 or more."),
        (("random=-1",), "The argument `random` is 0 or more."),
        (("seeds=1000",), "The argument `seeds` has numbers under 1000."),
        (("lesson=0",), "The argument `lesson` is 1 or more."),
        (("threads=0",), "The argument `threads` is 1 or more."),
        (("share=1.5",), "The argument `share` is from 0 to 1."),
        (("seeds=0,0",), "A seed or a chain is there twice."),
        (("chains=naked,naked",), "A seed or a chain is there twice."),
        (("chains=guess",), "There is no chain `guess`."),
    ):
        with pytest.raises(SystemExit) as stop:
            run(learn, monkeypatch, capsys, *wrong)
        assert str(stop.value) == text
    assert error_of(run, learn, monkeypatch, capsys, "size=small", "task=consecutive") == (
        SystemExit, "The task `consecutive` has no answer at the small size.",
    )


START = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python "
CPU = "workers=32 threads=16"
# The measurements of the logs, and the training.
MEASURES = {
    "knight_0": "task=knight seed=0",
    "knight_1": "task=knight seed=1",
    "sudoku_0": "task=sudoku seed=0",
    "consecutive_0": "task=consecutive seed=0 shares=0.2,0.3,0.4,0.5,0.6,0.7",
}
TRAINING = (
    "task=knight seeds=0 compare=500 share=0.0 notes=notes/learn_knight.txt "
    "device=cuda workers=24 threads=12"
)
# The count of the puzzles of the runs of the training against its lesson.
OVERLAP = "task=knight seed=0 compare=500 share=0.0 workers=32"
COUNTS = (50, 100, 200, 500, 1000, 2000, 4000, 8000, 16000)
SHARES = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def read_measure(name):
    """Return the facts of a log of `measure.py`: its task and its seed, its three first
    lines, the lines of its counts and the lines of its sets of puzzles."""
    text = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    command, head, pairs, drawn, causes, *lines = text
    assert command == f"{START}measure.py {MEASURES[name]} {CPU}"
    given = dict(part.split("=") for part in MEASURES[name].split())
    shares = [float(share) for share in given["shares"].split(",")] if "shares" in given else SHARES
    told = f"full size, task {given['task']}, seed {given['seed']}, answers 16000, lesson 2000"
    assert head == f"{told}, test 4000, puzzles 500, shares {','.join(map(str, shares))}"
    lines = [json.loads(line) for line in lines]
    counts, sets = lines[: len(COUNTS)], lines[len(COUNTS) :]
    assert [line["count"] for line in counts] == list(COUNTS)
    assert [line["share"] for line in sets] == list(shares)
    for line in sets:
        assert list(line) == [
            "share", "puzzles", "clues", "fewest", "most", "one_sudoku", "stopped", "grid",
            "answer", "wrong", "guesses", "cut", "seconds",
        ]
        # A puzzle keeps the share of its 81 clues, or more if it has no one answer with it.
        assert round(line["share"] * 81) <= line["fewest"] <= line["clues"] <= line["most"] <= 81
        if line["fewest"] == line["most"]:
            assert line["clues"] == line["fewest"]
    return {
        "task": given["task"], "seed": int(given["seed"]), "pairs": json.loads(pairs),
        "drawn": json.loads(drawn), "causes": json.loads(causes)["causes"],
        "counts": counts, "sets": sets,
    }


def test_the_count_of_the_puzzles_of_the_runs(scripts, monkeypatch, capsys):
    """The count of `overlap.py` is that of the puzzles as `learn.py` draws them: the
    lesson and its check with their own clues, and the puzzles of the runs with the seed
    1,000 more. A puzzle of a lesson keeps the fewest clues of the count, or more."""
    tasks, overlap = scripts["tasks"], scripts["overlap"]
    boxes = tasks.plain.boxes(4)

    def keys(grids):
        return {grid.tobytes() for grid in grids}

    cases = (("sudoku", 0, 100, 30, 0.0), ("knight", 3, 40, 20, 0.5))
    for name, seed, lesson, count, share in cases:
        line = overlap.counts_of(boxes, name, seed, lesson, count, share)
        quiz, solved = tasks.puzzles(boxes, name, count, seed + 1000, "comparison", share, share)
        first, first_answers = tasks.puzzles(boxes, name, lesson, seed)
        second, second_answers = tasks.puzzles(boxes, name, lesson // 5, seed, "test")
        clues = (quiz > 0).sum(axis=1)
        seen = keys(first_answers) | keys(second_answers)
        assert line == {
            "puzzles": count, "clues": round(float(clues.mean()), 2),
            "fewest": int(clues.min()), "most": int(clues.max()),
            "lesson": lesson, "check": lesson // 5, "least": 5,
            "fewer": int((clues < 5).sum()),
            "answers_seen": sum(grid.tobytes() in seen for grid in solved),
            "different": [len(keys(some)) for some in (solved, first_answers, second_answers)],
        }
        kept = (np.concatenate([first, second]) > 0).sum(axis=1)
        assert kept.min() >= line["least"] and kept.min() < 8
        if name == "sudoku":
            # Some answers of the runs are answers of the lesson, and some are not; some
            # puzzles have fewer clues than a puzzle of the lesson, and some do not.
            assert 0 < line["answers_seen"] < count and 0 < line["fewer"] < count
            assert line["different"][1] < lesson and line["fewest"] < 5 <= line["most"]
            # The lesson and the check count, each of them.
            alone = sum(grid.tobytes() in keys(first_answers) for grid in solved)
            assert 0 < alone < line["answers_seen"]
        else:
            assert line["fewer"] == 0 and line["fewest"] >= 5
    # The script: its two lines, and its arguments.
    given = ("size=small", "task=sudoku", "lesson=100", "compare=30")
    head, last = run(overlap, monkeypatch, capsys, *given, "workers=2")
    assert head == "small size, task sudoku, seed 0, lesson 100, compare 30, share 0.0"
    last = json.loads(last)
    assert last.pop("seconds") >= 0
    assert last == overlap.counts_of(boxes, "sudoku", 0, 100, 30, 0.0)
    calls, asked = [], []
    monkeypatch.setattr(overlap, "counts_of", lambda *given: calls.append(given) or {})
    assert error_of(run, overlap, monkeypatch, capsys, "size=small", "task=consecutive") == (
        SystemExit, "The task `consecutive` has no answer at the small size.",
    )
    assert not calls
    # The search for one answer of a task of the full size takes seconds: a stand-in.
    monkeypatch.setattr(tasks, "has_answer", lambda regions, name: asked.append(name) or True)
    head, last = run(overlap, monkeypatch, capsys, "workers=3")
    assert head == "full size, task knight, seed 0, lesson 2000, compare 500, share 0.0"
    (call,) = calls
    assert [list(region) for region in call[0]] == [list(one) for one in tasks.plain.boxes(9)]
    assert call[1:] == ("knight", 0, 2000, 500, 0.0, 3, 0)
    assert list(json.loads(last)) == ["seconds"]
    run(overlap, monkeypatch, capsys, "seed=7", "share=0.25", "task=consecutive", "workers=1")
    assert calls[-1][1:] == ("consecutive", 7, 2000, 500, 0.25, 1, 0)
    for wrong, text in (
        (("size=large",), "The argument `size` is small or full."),
        (("task=queen",), "There is no task `queen`."),
        (("seeds=0",), "The script has no argument `seeds`."),
        (("seed=-1",), "The argument `seed` is 0 or more, and under 1000."),
        (("seed=1000",), "The argument `seed` is 0 or more, and under 1000."),
        (("lesson=0",), "The argument `lesson` is 1 or more."),
        (("compare=0",), "The argument `compare` is 1 or more."),
        (("workers=0",), "The argument `workers` is 1 or more."),
        (("share=1.5",), "The argument `share` is from 0 to 1."),
        (("share=-0.1",), "The argument `share` is from 0 to 1."),
        (("seed=0", "seed=1"), "The argument `seed` is there twice."),
    ):
        with pytest.raises(SystemExit) as stop:
            run(overlap, monkeypatch, capsys, *wrong)
        assert str(stop.value) == text
    assert len(calls) == 2 and asked == ["knight", "consecutive"]


def read_learn(folder, name, given, script="learn.py"):
    """Return what a log of `learn.py` in a folder has for each of its seeds: the lines of
    its three chains by their names, and its line of the runs (None with no `compare`).
    `given` has the arguments of the run, and `script` the script as the run names it."""
    command, head, *lines = (folder / "logs" / f"{name}.log").read_text().splitlines()
    assert command == f"{START}{script} {given}"
    options = dict(part.split("=") for part in given.split())
    size = options.get("size", "full")
    numbers = inner.SMALL_TRAINING if size == "small" else inner.TRAINING
    states = {key: numbers[key] for key in ("random", "few")}
    count, share = int(options.get("compare", 0)), float(options.get("share", 0.3))
    told = f"{size} size, task {options.get('task', 'knight')}, {states}"
    told = f"{told}, device {options.get('device', 'cpu')}, lesson 2000, compare {count}"
    told = f"{told}, share {share}, chains writes,conflict,naked"
    told += f", together {options['together']}" if "together" in options else ""
    told += "".join(f", {key} 1" for key in ("marks", "forced") if options.get(key) == "1")
    assert head == told + (", spread 1" if options.get("spread") == "1" else "")
    lines = [json.loads(line) for line in lines]
    seeds = [int(seed) for seed in options.get("seeds", "0").split(",")]
    width = 3 + bool(count)
    assert len(lines) == width * len(seeds)
    found = {}
    for number, seed in enumerate(seeds):
        own = lines[width * number : width * (number + 1)]
        assert all(line["seed"] == seed for line in own)
        assert [line.get("chain") for line in own[:3]] == ["writes", "conflict", "naked"]
        found[seed] = ({line["chain"]: line for line in own[:3]}, own[3] if count else None)
    return found


def test_the_logs_are_the_runs_of_the_script():
    """The logs of the folder are the runs of `runs.sh`, each with its whole command and in
    the order of the script, and the notes are those of the training. The script takes
    away the file of notes of its training before the runs, and no other file."""
    text = (FOLDER / "runs.sh").read_text()
    lines = [" ".join(line.split()) for line in text.replace("\\\n", " ").splitlines()]
    assert [line for line in lines if line.startswith("cpu=")] == [f'cpu="{CPU}"']
    commands = [f"./run.sh {name} measure.py {given} $cpu" for name, given in MEASURES.items()]
    commands.append(f"./run.sh learn_knight learn.py {TRAINING}")
    commands.append(f"./run.sh overlap_knight overlap.py {OVERLAP}")
    assert [line for line in lines if line.startswith("./run.sh ")] == commands
    rest = [line for line in lines if line and not line.startswith(("#", "./run.sh ", "cpu="))]
    assert rest == [
        "set -eu", 'cd "$(dirname "$0")"', "mkdir -p notes", "rm -f notes/learn_knight.txt",
    ]
    assert "*" not in text and lines[0] == "#!/usr/bin/env bash"
    logs = {path.stem for path in (FOLDER / "logs").glob("*.log")}
    assert logs == set(MEASURES) | {"learn_knight", "overlap_knight"}
    assert {path.stem for path in (FOLDER / "notes").glob("*.txt")} == {"learn_knight"}


def test_the_logs_of_the_measurements(scripts):
    """What each measurement of the logs has: the pairs of its task, answers that are all
    different, the causes of Sudoku and no more, each pair of the task at each count, and
    runs of the model of Sudoku that all end with a grid."""
    tasks, regions = scripts["tasks"], scripts["regions"]
    rules = regions.rules(regions.boxes(9))
    inside = {(one, two) for rule in rules for one in rule for two in rule if one < two}
    for name in MEASURES:
        log = read_measure(name)
        pairs = tasks.PAIRS[log["task"]](9)
        new = [pair for pair in pairs if pair not in inside]
        assert log["pairs"] == {
            "pairs": len(pairs), "inside": len(pairs) - len(new), "new": len(new),
        }
        drawn = dict(log["drawn"])
        drawn.pop("seconds")
        # The draws of the task `consecutive` repeat, and the others do not.
        repeats = (15752, 115) if log["task"] == "consecutive" else (16000, 0)
        wanted = {"answers": 16000, "test": 4000}
        assert drawn == wanted | {"different": repeats[0], "test_seen": repeats[1]}
        assert log["causes"] == {"answers": 2000, "found": 324, "named": 324}
        for line in log["counts"]:
            # Each pair of the task is among the pairs of each count.
            assert line["task"] == len(new) and line["found"] == line["task"] + line["other"]
            assert 0 <= line["in_test"] <= line["other"] and 0 <= line["misfits"] <= 4000
            assert (line["misfits"] == 0) == (line["in_test"] == 0)
            # A search says what each other pair is that no answer of the test has: each
            # of them is a pair by chance.
            assert line["other"] - line["in_test"] <= 200
            assert line["possible"] == line["other"] - line["in_test"]
            assert line["never"] == line["unsure"] == 0
        others = [line["other"] for line in log["counts"]]
        assert others == sorted(others, reverse=True) and others[0] > 100_000
        for line in log["sets"]:
            assert line["puzzles"] == line["stopped"] == line["grid"] == 500
            assert line["answer"] + line["wrong"] == 500
            assert 0 <= line["cut"] <= 500 and 0 <= line["one_sudoku"] <= line["answer"]
        if log["task"] == "sudoku":
            assert all(line["answer"] == 500 and line["cut"] == 0 for line in log["sets"])
            assert all(line["one_sudoku"] == 500 for line in log["sets"])
    # The counts of the knight: pairs by chance up to 4,000 answers, and none from 8,000.
    for name, wanted in (("knight_0", [956, 36, 4, 1, 0, 0]), ("knight_1", [835, 32, 4, 1, 0, 0])):
        log = read_measure(name)
        assert [line["other"] for line in log["counts"]][3:] == wanted
        assert [line["task"] for line in log["counts"]] == [1368] * 9
        # With as few clues as the search finds, each run ends with a grid that has a
        # pair. The wrong grids get fewer with more clues.
        wrong = [line["wrong"] for line in log["sets"]]
        assert wrong[:2] == [500, 500] and wrong == sorted(wrong, reverse=True)
        assert wrong[-1] == 19 and log["sets"][0]["one_sudoku"] == 0
    plain = read_measure("sudoku_0")
    assert [line["other"] for line in plain["counts"]][3:] == [494, 1, 0, 0, 0, 0]
    # The second task: each of its pairs at each count, none by chance from 4,000 answers
    # on, and a wrong grid for each puzzle with 16 clues.
    log = read_measure("consecutive_0")
    assert [line["task"] for line in log["counts"]] == [2304] * 9
    assert [line["other"] for line in log["counts"]][3:] == [1185, 46, 1, 0, 0, 0]
    wrong = [line["wrong"] for line in log["sets"]]
    assert wrong == [500, 499, 435, 237, 56, 13]
    assert [line["clues"] for line in log["sets"]] == [16.0, 24.0, 32.0, 40.0, 49.0, 57.0]


def test_the_log_of_the_training():
    """The training on puzzles of the knight: each chain is solved with the rule of the
    model of Sudoku, and the learned model ends each run as the hand-written model does."""
    ((chains, runs),) = read_learn(FOLDER, "learn_knight", TRAINING).values()
    for name, trainings in (("writes", 2), ("conflict", 1), ("naked", 1)):
        line = chains[name]
        assert (line["method"], line["source"], line["causes"]) == ("shared", "answers", 324)
        assert line["exact"] and line["known"] and line["reference_rule"]
        assert (line["examples"], line["wrong_examples"]) == (900_000, 0)
        assert (line["test_examples"], line["test_wrong_examples"]) == (180_000, 0)
        assert line["check"] == {"answers": 400, "misfits": 0, "states": 180_000}
        assert line["trainings"] == trainings == len(line["tried"])
        assert line["tried"][-1] == {"fits": True, "wrong": 0}
    assert chains["writes"]["tried"][0] == {"stopped": "the stage of writes", "fits": False}
    # The puzzles of the runs are those of the first set of the measurement with the seed
    # 0: the hand-written model has the same counts in both logs.
    first = read_measure("knight_0")["sets"][0]
    hand = {key: first[key] for key in ("stopped", "grid", "answer", "wrong", "guesses")}
    assert hand == {"stopped": 500, "grid": 500, "answer": 0, "wrong": 500, "guesses": 25.67}
    told = {key: runs[key] for key in ("seed", "puzzles", "share", "clues")}
    assert told == {"seed": 0, "puzzles": 500, "share": 0.0, "clues": first["clues"]}
    assert runs["sudoku"] == hand and runs["learned"] == hand | {"same_run": 500}
    # The notes have each training of each chain of the log, in the order of the log, and
    # the facts of a chain after its last training are those of its line of the log.
    trainings = read_notes("learn_knight", FOLDER)
    wanted = [
        (name, number) for name, line in chains.items() for number in range(line["trainings"])
    ]
    assert [one["chain"] for one in trainings] == [name for name, _ in wanted]
    for one, (name, number) in zip(trainings, wanted, strict=True):
        line = chains[name]
        steps = [state["step"] for state in one["states"]]
        assert steps == sorted(steps) and steps[0] == 250 and len(steps) > 50
        assert all(state["mistakes"] >= 0 for state in one["states"])
        assert ("fact" in one) is (number == line["trainings"] - 1)
        if "fact" not in one:
            continue
        fact = one["fact"]
        for key in ("exact", "seconds", "examples", "wrong_examples", "test_examples"):
            assert fact[key] == line[key], (name, key)
        assert fact["test_wrong_examples"] == line["test_wrong_examples"]
        assert fact["test_seen"] == line["test_seen"]
        # A line of the log has the trainings of the facts, without their seeds: a next
        # training of a chain has the seed 1,000 more.
        tries = [{key: tried[key] for key in tried if key != "seed"} for tried in fact["tried"]]
        assert tries == line["tried"]
        assert [tried["seed"] for tried in fact["tried"]] == [
            1000 * attempt for attempt in range(line["trainings"])
        ]
    # The first training of `writes` ran to its end: both blocks got whole numbers, and
    # the whole numbers of the second block are wrong in some examples. The second
    # training ends with whole numbers that are right in each.
    first, second = (
        [state for state in one["states"] if state["part"] == "round"] for one in trainings[:2]
    )
    assert [(state["step"], state["weights"]) for state in first] == [
        (37_000, ["hidden"]), (47_000, ["writes"]),
    ]  # fmt: skip
    assert first[-1]["mistakes"] == 522_370
    assert [(state["weights"], state["mistakes"]) for state in second] == [
        (["hidden"], 0), (["writes"], 0),
    ]  # fmt: skip


def read_overlap():
    """Return the line of the log of the count of the puzzles of the runs of the training.
    Its arguments are those of the training: the task, the seed, and the puzzles of the
    runs and their share of clues."""
    path = FOLDER / "logs" / "overlap_knight.log"
    command, head, line = path.read_text().splitlines()
    assert command == f"{START}overlap.py {OVERLAP}"
    assert head == "full size, task knight, seed 0, lesson 2000, compare 500, share 0.0"
    mine = dict(part.split("=") for part in OVERLAP.split())
    training = dict(part.split("=") for part in TRAINING.split())
    assert mine.pop("seed") == training["seeds"] and mine.pop("workers") == "32"
    assert mine == {key: training[key] for key in ("task", "compare", "share")}
    return json.loads(line)


def test_the_log_of_the_count_of_the_puzzles():
    """The puzzles of the runs of the training are new for it: each has fewer clues than a
    puzzle of the lesson or of the check keeps, and none of their answers is an answer of
    the lesson or of the check."""
    line = read_overlap()
    ((chains, runs),) = read_learn(FOLDER, "learn_knight", TRAINING).values()
    assert (line["puzzles"], line["clues"]) == (runs["puzzles"], runs["clues"])
    assert line["lesson"] == 2000 and line["check"] == chains["writes"]["check"]["answers"]
    assert line["least"] == 24 and line["fewer"] == line["puzzles"] == 500
    assert line["fewest"] <= line["clues"] <= line["most"] < line["least"]
    assert line["answers_seen"] == 0 and line["different"] == [500, 2000, 400]
    assert sorted(line) == sorted([
        "puzzles", "clues", "fewest", "most", "lesson", "check", "least", "fewer",
        "answers_seen", "different", "seconds",
    ])


def cells_of(logs, place, key, form="{}"):
    """Return a number of a set of puzzles of some logs as the text has it: with commas."""
    return ", ".join(form.format(log["sets"][place][key]) for log in logs)


def test_the_numbers_of_the_text():
    """Each number of the tables and of the short result of the text is one of the logs."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    names = ("knight_0", "knight_1", "consecutive_0", "sudoku_0")
    one, two, side, plain = (read_measure(name) for name in names)
    assert set(names) == set(MEASURES)
    # --- The tasks ---
    rules = {
        "knight": "equal digits are never a knight's move apart",
        "consecutive": "digits that differ by 1 are never side by side", "sudoku": "none",
    }
    assert text.count("| Task | The rule more | Pairs | In a rule of Sudoku | New |\n") == 1
    for log in (one, side, plain):
        pairs = log["pairs"]
        row = f"| `{log['task']}` | {rules[log['task']]} | {pairs['pairs']:,} |"
        assert f"{row} {pairs['inside']:,} | {pairs['new']:,} |\n" in text
    assert two["pairs"] == one["pairs"]
    text_of = f"this rule is {one['pairs']['pairs']:,} pairs of candidates, of which"
    assert f"{text_of} {one['pairs']['new']:,} are in no rule of Sudoku." in flat
    text_of = f"never side by side: {side['pairs']['pairs']:,} pairs, none in a rule of"
    assert f"{text_of} Sudoku." in flat and side["pairs"]["inside"] == 0
    drawn = side["drawn"]
    text_of = f"{drawn['different']:,} of its 16,000 answers are different grids, and"
    assert f"{text_of} {drawn['test_seen']} of the 4,000 are among the 16,000." in flat
    assert f"{drawn['test_seen']} of its 4,000 answers of the test are among" in flat
    # The causes of each count are those of the answers of the lesson.
    lessons = {log["causes"]["answers"] for log in (one, two, side, plain)}
    assert lessons == {2000}
    assert "from 50 answers on (the causes are those of 2,000 answers at each count)." in flat
    text_of = "The causes are found once, in the 2,000 answers of a lesson (section 3), and each"
    assert f"{text_of} count takes out the pairs of these causes" in flat
    assert "the count of 50 answers is no search of 50 answers from start to end." in flat
    text_of = "each run ran again: the four measurements, the count of the puzzles and the"
    assert f"{text_of} training." in flat and len(MEASURES) == 4
    assert "it gives the lines of its first run but for the seconds" in flat
    assert "did not run again" not in flat
    # --- The causes ---
    titles = ("`knight`, seed 0", "`knight`, seed 1", "`consecutive`, seed 0", "`sudoku`, seed 0")
    order = (one, two, side, plain)
    # A title of a table is the task and the seed of its log.
    for title, log in zip(titles, order, strict=True):
        assert title == f"`{log['task']}`, seed {log['seed']}"
    assert text.count("| Run | Causes found | Of them rules of Sudoku |\n") == 1
    for title, log in zip(titles, order, strict=True):
        assert f"| {title} | {log['causes']['found']} | {log['causes']['named']} |\n" in text
    assert "it finds 324 causes, and each is a rule of Sudoku." in flat
    # --- The pairs by chance, and the answers of the test with one ---
    start = text.index("**The pairs by chance**, for a number of answers:")
    middle = text.index("**The answers of the test that a rule made from these pairs")
    end = text.index("- **Each pair that is no pair of the task is a pair by chance.**")
    assert start < middle < end
    for part, key in ((text[start:middle], "other"), (text[middle:end], "misfits")):
        # The columns of a table are the logs in this order, each under its task and seed.
        assert part.count("| Answers | " + " | ".join(titles) + " |\n") == 1
        for place, count in enumerate(COUNTS):
            row = " | ".join(f"{log['counts'][place][key]:,}" for log in order)
            assert f"| {count:,} | {row} |\n" in part, (key, count)
        assert part.count("\n| ") == len(COUNTS) + 2
    chance = [[log["counts"][place]["other"] for log in (one, two)] for place in range(9)]
    text_of = f"With 500 answers there are {chance[3][0]} and {chance[3][1]} of them (two seeds),"
    text_of = f"{text_of} with 1,000 answers {chance[4][0]} and {chance[4][1]}, with 2,000 answers"
    text_of = f"{text_of} {chance[5][0]} and {chance[5][1]}, with 4,000 answers {chance[6][0]} and"
    assert f"{text_of} {chance[6][1]}, and with 8,000 and with 16,000 answers none." in flat
    assert chance[7:] == [[0, 0], [0, 0]] and all(min(pair) > 0 for pair in chance[:7])
    gone = [
        next(count for count, line in zip(COUNTS, log["counts"], strict=True) if not line["other"])
        for log in (side, plain)
    ]
    text_of = f"For the task `consecutive` they are gone at {gone[0]:,} answers, and for the plain"
    assert f"{text_of} Sudoku at {gone[1]:,}." in flat
    misfits = [log["counts"][5]["misfits"] for log in (one, two)]
    text_of = f"It leaves {chance[5][0]} pairs by chance, and {misfits[0]} and {misfits[1]} of the"
    assert f"{text_of} 4,000 other answers have one. 8,000 answers leave none in these two" in flat
    decided = [[line["possible"] for line in log["counts"]] for log in order]
    assert decided == [[1, 1, 1, 1, 0, 0, 0, 0, 0]] + [[0] * 9] * 3
    text_of = "The search had to decide 1 pair, in the counts of 50 to 500 answers of the knight"
    assert f"{text_of} with the seed 0." in flat
    # --- The runs of the model of Sudoku ---
    knights = (one, two)
    head = "| Task | Clues | One answer by Sudoku | Right | Wrong | Guesses of a run |\n"
    assert text.count(head) == 1
    text_of = "The numbers of the knight are for the seeds 0 and 1, and the task `consecutive`"
    assert f"{text_of} has one seed." in flat
    assert [log["seed"] for log in (one, two, side)] == [0, 1, 0]
    # The fewest and the most clues of a puzzle of each set.
    spans = [
        [(line["fewest"], line["most"]) for line in log["sets"]] for log in (one, two, side, plain)
    ]
    exact = [(16, 16), (24, 24), (32, 32), (40, 40), (49, 49), (57, 57)]
    assert spans[0] == [(11, 16), (16, 17), *exact[1:]] and spans[1] == [(11, 16), *exact]
    assert spans[2] == exact
    text_of = "The puzzles of the first set of the knight have 11 to 16 clues, with each seed. In"
    text_of = f"{text_of} the set of 16 of the knight with the seed 0, the most clues of a puzzle"
    assert f"{text_of} are 17. Each puzzle of each other set of the table has the number of" in flat
    assert spans[3] == [(21, 28), (21, 28), (24, 28), *exact[2:]]
    assert [round(share * 81) for share in SHARES] == [0, 16, 24, 32, 40, 49, 57]
    text_of = "Its puzzles keep more clues than the first three sets ask for: 21 to 28, 21 to 28"
    assert f"{text_of} and 24 to 28, where the sets ask for 0, 16 and 24." in flat
    for place in range(7):
        clues = [log["sets"][place]["clues"] for log in knights]
        shown = cells_of(knights, place, "clues", "{:.2f}") if place == 0 else f"{clues[0]:.0f}"
        assert clues[0] == clues[1] and (place == 0 or clues[0] == round(clues[0]))
        row = [shown, *(cells_of(knights, place, key) for key in ("one_sudoku", "answer", "wrong"))]
        row.append(cells_of(knights, place, "guesses", "{:.2f}"))
        assert "| `knight` | " + " | ".join(row) + " |\n" in text, place
    for place in range(6):
        row = [f"{side['sets'][place]['clues']:.0f}"]
        row += [cells_of((side,), place, key) for key in ("one_sudoku", "answer", "wrong")]
        row.append(cells_of((side,), place, "guesses", "{:.2f}"))
        assert "| `consecutive` | " + " | ".join(row) + " |\n" in text, place
    wrong = [[log["sets"][place]["wrong"] for log in knights] for place in range(7)]
    text_of = f"as few clues as the search finds ({one['sets'][0]['clues']} on average),"
    assert f"{text_of} each of the 500 runs of the model of Sudoku ends" in flat
    assert wrong[:2] == [[500, 500], [500, 500]]
    text_of = f"With 24 clues it is so for {wrong[2][0]} and {wrong[2][1]} of 500, with 32 clues"
    text_of = f"{text_of} for {wrong[3][0]} and {wrong[3][1]}, with 40 clues for {wrong[4][0]} and"
    assert f"{text_of} {wrong[4][1]}, and with 57 clues, where most puzzles have one answer" in flat
    assert f"by the rules of Sudoku alone, still for {wrong[6][0]} and {wrong[6][1]}." in flat
    text_of = f"{side['sets'][0]['wrong']} of 500 wrong grids with 16 clues, and"
    assert f"{text_of} {side['sets'][5]['wrong']} with 57." in flat
    more = [500 - log["sets"][6]["one_sudoku"] for log in knights]
    text_of = f"With 57 of 81 clues, {more[0]} and {more[1]} of the 500 puzzles still have more"
    text_of = f"{text_of} than one answer by the rules of Sudoku, and the model gives a wrong grid"
    assert f"{text_of} for {wrong[6][0]} of them." in flat and wrong[6][0] == wrong[6][1]
    fewest = min(line["clues"] for line in plain["sets"])
    text_of = "right for 500 of 500 puzzles of each of the 7 sets, with"
    assert f"{text_of} {fewest} clues in the set with the fewest." in flat
    assert len(plain["sets"]) == 7 and all(line["answer"] == 500 for line in plain["sets"])
    # --- The training ---
    ((chains, runs),) = read_learn(FOLDER, "learn_knight", TRAINING).values()
    head = "| Chain | Solved | Trainings | Wrong of the 900,000 examples of the lesson | Wrong of"
    head = f"{head} the 180,000 examples of the check | The learned rule is that of the model of"
    assert text.count(f"{head} Sudoku |\n") == 1
    for name, line in chains.items():
        assert line["exact"] and line["reference_rule"]
        row = f"| `{name}` | yes | {line['trainings']} | {line['wrong_examples']} |"
        assert f"{row} {line['test_wrong_examples']} | yes |\n" in text
    assert f"The search finds {chains['writes']['causes']} causes in the lesson" in flat
    text_of = f"the knight with the seed 0 and {runs['clues']} clues. Each of the"
    assert f"{text_of} {runs['learned']['same_run']} runs of the learned model ends as" in flat
    assert runs["learned"]["answer"] == 0 and runs["learned"]["wrong"] == runs["puzzles"] == 500
    text_of = "The one training that ran, on puzzles of the knight with one seed, gives a model"
    text_of = f"{text_of} that is wrong for each of {runs['learned']['wrong']} puzzles with as few"
    assert f"{text_of} clues as the search finds, and no check of that training says so" in flat
    assert TRAINING.startswith("task=knight seeds=0 compare=500 share=0.0 ")
    text_of = "the hand-written model of Sudoku: no training ran for them."
    assert f"for more clues and for the task `consecutive`, are runs of {text_of}" in flat
    assert "has a pair of the knight: no run gives the answer of its puzzle." in flat
    # The check of a chain: a fifth as many states as the lesson has, of both kinds, and
    # the examples of the check that an example of the lesson has too.
    head = (FOLDER / "logs" / "learn_knight.log").read_text().splitlines()[1]
    assert "{'random': 300000, 'few': 600000}" in head
    text_of = f"has {300_000 // 5:,} states made from 400 other puzzles of the knight and their"
    assert f"{text_of} answers, and {600_000 // 5:,} states with few candidates" in flat
    seen = {name: line["test_seen"] for name, line in chains.items()}
    assert seen["conflict"] == seen["naked"] and len(seen) == 3
    assert all(line["check"]["answers"] == 400 for line in chains.values())
    text_of = f"examples, {seen['writes']:,} (`writes`) and {seen['naked']:,} (each other chain)"
    assert f"{text_of} have the same given values as an example of the lesson." in flat
    stopped = chains["writes"]["tried"][0]
    assert stopped == {"stopped": "the stage of writes", "fits": False}
    # The puzzles of the runs against the lesson and its check.
    new = read_overlap()
    text_of = f"Each of the {new['puzzles']} has {new['fewest']} to {new['most']} clues, and a"
    text_of = f"{text_of} puzzle of the lesson or of the check keeps {new['least']} clues or more"
    assert f"{text_of}: none of the {new['fewer']} is one of them." in flat
    assert new["answers_seen"] == 0 and new["different"][0] == new["puzzles"]
    text_of = f"None of the {new['different'][0]} answers is one of the {new['lesson']:,} answers"
    assert f"{text_of} of the lesson or of the {new['check']} of the check." in flat
    text_of = "The first training of `writes` ends with whole numbers that do not give each"
    assert f"{text_of} example, and a second one with other random numbers is solved." in flat
    # --- The times ---
    minutes = {}
    for name in (*MEASURES, "learn_knight"):
        lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[2:]
        minutes[name] = sum(json.loads(line).get("seconds", 0) for line in lines) / 60
    assert 50 < minutes["learn_knight"] < 65
    shown = [round(minutes[name]) for name in ("knight_0", "knight_1", "consecutive_0")]
    text_of = f"their seconds add up to {shown[0]} and {shown[1]} minutes for the knight and to"
    assert f"{text_of} {shown[2]} for `consecutive`." in flat
    # The first runs had the machine to themselves, and their logs are not in the folder.
    text_of = "a measurement of the knight took about 35 minutes and one of the task"
    assert f"{text_of} `consecutive` about 70, most of it for the 20,000 answers." in flat
    assert all(count > 35 for count in shown[:2]) and shown[2] > 70
    assert "The training needs a graphics card, and about an hour." in flat
    assert 4 < read_overlap()["seconds"] / 60 < 6
    assert "The count of `overlap.py` takes about 5 minutes." in flat
    for name in ("knight_0", "knight_1", "consecutive_0"):
        assert read_measure(name)["drawn"]["seconds"] / 60 > 0.75 * minutes[name]
    assert not [line for line in text.splitlines() if len(line) > 100 and not line.startswith("|")]
    assert "@@" not in text


def test_the_part_of_the_main_text():
    flat = " ".join((REPO_DIR / "README.md").read_text().split())
    one, two = read_measure("knight_0"), read_measure("knight_1")
    side = read_measure("consecutive_0")
    text_of = f"knight apart: {one['pairs']['new']:,} pairs of candidates that no rule of Sudoku"
    assert f"{text_of} has." in flat
    assert f"never side by side: {side['pairs']['pairs']:,} pairs." in flat
    found = {log["causes"]["found"] for log in (one, two, side)}
    assert found == {324} and "324 causes in 2,000 answers of each task." in flat
    ((chains, runs),) = read_learn(FOLDER, "learn_knight", TRAINING).values()
    assert all(line["exact"] and line["reference_rule"] for line in chains.values())
    assert f"as few clues as the search finds, {runs['clues']} on average, each run" in flat
    assert runs["sudoku"]["wrong"] == runs["learned"]["same_run"] == 500
    last = [log["sets"][6] for log in (one, two)]
    assert [line["clues"] for line in last] == [57.0, 57.0]
    assert len({line["wrong"] for line in last}) == 1
    text_of = f"With 57 of 81 clues, {last[0]['wrong']} of 500 runs still end so, with each of"
    text_of = f"{text_of} two seeds: these are runs of the hand-written model, and the learned"
    assert f"{text_of} model ran on the first set only." in flat
    assert "One training on puzzles of the knight, with one seed, is solved for each" in flat
    assert "outside the causes of 2,000 answers, have each pair of the task from 50" in flat
    chance = [[log["counts"][place]["other"] for log in (one, two)] for place in (5, 6, 7, 8)]
    assert all(pair[0] == pair[1] for pair in chance)
    text_of = f"{chance[0][0]} with 2,000 answers of the knight, {chance[1][0]} with 4,000, and"
    assert f"{text_of} none with 8,000 and with 16,000, with each of two seeds." in flat
    assert chance[2:] == [[0, 0], [0, 0]]
    text_of = "Six tests read the logs, the notes or the text of `experiments/never_both/`."
    assert text_of in flat
