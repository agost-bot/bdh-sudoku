"""Tests of the removal of candidates from a count of the answers: which two candidates
are never together in an answer (`answers.never_together`), the sum of the role `causes`
with this table, a lesson with the count, and the experiment `experiments/removal_rule`."""

import dataclasses
import importlib
import json
import sys

import numpy as np
import pytest

from bdh_sudoku.backtracking import answers, inner, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "removal_rule"
PAIRS = REPO_DIR / "experiments" / "never_both"
POOL = REPO_DIR / "experiments" / "spare_places"
OTHER = REPO_DIR / "experiments" / "other_regions"
SIZE = inner.SMALL_SIZES
SCRIPTS = ("regions", "layouts", "train", "pool", "fit", "tasks", "measure", "learn", "overlap")
SHORT = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
SHORT |= {"harden": 1500, "batch": 1024, "device": "cpu"}


@pytest.fixture(scope="module")
def scripts():
    """The scripts of `experiments/never_both`, and those of `experiments/other_regions`
    and of `experiments/spare_places`, which they read, as modules. They import each other
    by their names, so the three folders are on the path while the tests of this file run.
    A module that another test loaded with one of these names is set aside, and it comes
    back at the end."""
    kept = {name: sys.modules.pop(name) for name in SCRIPTS if name in sys.modules}
    folders = [str(PAIRS), str(POOL), str(OTHER)]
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
    """The hand-written model of the small sizes."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)


@pytest.fixture(scope="module")
def every(scripts):
    """Each answer of the small Sudoku (288), by a count that is no search of an
    experiment: the grids with each digit once in each row and column, which fit the
    boxes."""
    regions, layouts = scripts["regions"], scripts["layouts"]
    grids = layouts.latin(4)
    return grids[regions.fits(grids, regions.boxes(4))]


def shared_cause(side=4):
    """For each two candidates of the small Sudoku if a rule has both: the cell, or the
    digit in a row, a column or a box. Written out here, with no function of the module."""
    order = int(side**0.5)
    table = np.zeros((side**3, side**3), dtype=bool)
    for first in range(side**3):
        for second in range(side**3):
            if first == second:
                continue
            (cell, digit), (other, mark) = divmod(first, side), divmod(second, side)
            (row, column), (line, file) = divmod(cell, side), divmod(other, side)
            box = (row // order, column // order) == (line // order, file // order)
            same = digit == mark and (row == line or column == file or box)
            table[first, second] = cell == other or same
    return table


def test_the_candidates_that_are_never_together(every):
    """The count over each answer of the small Sudoku gives the pairs of the rules and no
    more. Fewer answers give pairs by chance, and other answers show them."""
    wanted = shared_cause()
    assert wanted.sum() == 64 * (3 + 7) and np.array_equal(wanted, wanted.T)
    never = answers.never_together(every, 2)
    assert never.dtype == bool and never.shape == (64, 64)
    assert np.array_equal(never, wanted) and not never.diagonal().any()
    # The same table by a loop over the answers.
    seen = np.zeros((64, 64), dtype=bool)
    for grid in every[:40]:
        has = [cell * 4 + digit - 1 for cell, digit in enumerate(grid)]
        seen[np.ix_(has, has)] = True
    few = answers.never_together(every[:40], 2)
    assert np.array_equal(few, ~seen & ~np.eye(64, dtype=bool))
    # 40 answers do not have each two candidates that an answer can have: the table has
    # the pairs of the rules and pairs by chance.
    assert not (wanted & ~few).any() and (few & ~wanted).sum() > 0
    # An answer of the count has no pair of its table. The other answers show the pairs
    # by chance: `both` counts the answers with a pair.
    assert answers.both(every[:40], few, 2) == 0 and answers.both(every, never, 2) == 0
    by_hand = 0
    for grid in every[40:]:
        has = [cell * 4 + digit - 1 for cell, digit in enumerate(grid)]
        by_hand += bool(few[np.ix_(has, has)].any())
    assert answers.both(every[40:], few, 2) == by_hand > 0
    # The parts of the count give the same number.
    assert answers.both(every[40:], few, 2, part=7) == by_hand
    # A candidate that no answer has is never together with any other candidate.
    one = answers.never_together(every[:1], 2)
    absent = [cell * 4 + digit for cell in range(16) for digit in range(4)
              if every[0][cell] != digit + 1]
    assert all(one[candidate].sum() == 63 for candidate in absent)
    # The answers of a Sudoku with one rule more: the first and the last cell never have
    # the same digit. The table has the 4 pairs of this rule, and 4 pairs that follow
    # from it and the rules of Sudoku.
    more = answers.never_together(every[every[:, 0] != every[:, 15]], 2)
    outside = np.argwhere(np.triu(more & ~wanted))
    assert len(every[every[:, 0] != every[:, 15]]) == 216 and len(outside) == 8
    rule = [[digit, 15 * 4 + digit] for digit in range(4)]
    assert [pair for pair in outside.tolist() if pair in rule] == rule
    # The pairs that follow: the same digit in the cells 6 and 9. A digit in both has one
    # cell left in the first box and one in the last box: the two corners.
    rest = [pair for pair in outside.tolist() if pair not in rule]
    assert rest == [[6 * 4 + digit, 9 * 4 + digit] for digit in range(4)]


def written(cand, recall, decide, causes):
    """Return for each candidate of one state how many times it is written: once for each
    cause in which it is the one candidate of the state, once if it is a clue, and once if
    it is the guess. A loop, with no table of the module."""
    count = np.zeros(len(cand), dtype=np.int64)
    for cause in causes:
        alive = [candidate for candidate in cause if cand[candidate]]
        if len(alive) == 1:
            count[alive[0]] += 1
    return count + recall + decide


def states(count, seed):
    """Random states of the small Sudoku with clues and a guess, as tables of 0 and 1."""
    rng = np.random.default_rng(seed)
    cand = rng.random((count, 64)) < rng.random((count, 1))
    recall = (rng.random((count, 64)) < 0.1) & (rng.random((count, 1)) < 0.5)
    decide = np.zeros((count, 64), dtype=bool)
    some = np.flatnonzero(rng.random(count) < 0.5)
    decide[some, rng.integers(64, size=len(some))] = True
    return cand, recall, decide


def test_a_written_candidate_removes_what_is_never_together_with_it(every):
    """The role `causes` with the table of the count: for each candidate, the number of
    times that the candidates which are never together with it are written."""
    causes = answers.known_causes(2)
    cand, recall, decide = states(300, 0)
    apart = answers.never_together(every[every[:, 0] != every[:, 15]], 2)
    for never in (answers.never_together(every, 2), apart):
        mine = answers.cause_roles(cand, recall, decide, causes, 2, never=never)
        for state in range(len(cand)):
            count = written(cand[state], recall[state], decide[state], causes)
            wanted = [int(count[never[candidate]].sum()) for candidate in range(64)]
            assert mine["causes"][state].tolist() == wanted
        # The other roles do not read the table, and the parts give the same sums.
        plain = answers.cause_roles(cand, recall, decide, causes, 2)
        assert all(np.array_equal(mine[name], plain[name]) for name in ("sound", "naked", "hidden"))
        parts = answers.cause_roles(cand, recall, decide, causes, 2, part=7, never=never)
        assert all(np.array_equal(mine[name], parts[name]) for name in mine)
    # With the pairs of the rules of Sudoku, the sum has each removal of the hand-written
    # sum and two kinds more: a candidate that is single in its cell also removes the other
    # digits of the cell, and a clue or a guess also removes its digit in the row, the
    # column and the box.
    never = answers.never_together(every, 2)
    mine = answers.cause_roles(cand, recall, decide, causes, 2, never=never)
    plain = answers.cause_roles(cand, recall, decide, causes, 2)
    cell = np.arange(64)[:, None] // 4 == np.arange(64)[None, :] // 4
    same_cell = (cell & never).astype(np.int64)
    near = (~cell & never).astype(np.int64)
    more = plain["naked"] @ same_cell + (recall.astype(np.int64) + decide) @ near
    assert np.array_equal(mine["causes"], plain["causes"] + more) and more.sum() > 0
    # With the pair of a rule more, the guess of a digit in the first cell removes the
    # digit in the last cell. The hand-written sum does not.
    cand = np.ones((1, 64), dtype=bool)
    none, guess = np.zeros((1, 64), dtype=bool), np.zeros((1, 64), dtype=bool)
    guess[0, 2] = True
    mine = answers.cause_roles(cand, none, guess, causes, 2, never=apart)["causes"][0]
    assert mine[15 * 4 + 2] == 1 and mine.sum() == apart[2].sum() == 3 + 7 + 1
    assert answers.cause_roles(cand, none, guess, causes, 2)["causes"][0, 15 * 4 + 2] == 0
    # A table of another form is an error.
    with pytest.raises(ValueError, match=r"has the form \(16, 16\), and not \(64, 64\)"):
        answers.cause_roles(cand, none, guess, causes, 2, never=np.zeros((16, 16), dtype=bool))


def record_of(draw, fresh, together, teacher=False):
    """The record of the problems of Sudoku with other puzzles and a count."""
    return dataclasses.replace(
        inner.PROBLEMS["sudoku"], draw=draw, fresh=fresh, teacher=teacher, together=together
    )


def test_a_lesson_with_the_count(scripts, every):
    """A lesson whose problems have `together`: the role `causes` of its states is the sum
    of the table of the count, and the facts have the count."""
    tasks, regions = scripts["tasks"], scripts["regions"]
    boxes, asked = regions.boxes(4), []

    def puzzles_of(kind):
        return lambda count, size, seed: tasks.puzzles(boxes, "sudoku", count, seed, kind)

    def together(size, seed):
        asked.append((size, seed))
        return tasks.puzzles(boxes, "sudoku", 250, seed, "count", 1.0, 1.0)[1]

    record = record_of(puzzles_of("training"), puzzles_of("test"), together)
    lesson = inner._answer_lesson(SIZE, 150, 600, 300, 3, problems=record)
    assert "failed" not in lesson and asked == [(SIZE, 3)]
    grids = np.concatenate([tasks.puzzles(boxes, "sudoku", 150, 3)[1], together(SIZE, 3)])
    never = answers.never_together(grids, 2)
    # 400 answers of the 288 have each two candidates that an answer can have.
    assert np.array_equal(never, shared_cause())
    facts = lesson["facts"]
    assert facts["together"] == {"answers": 400, "pairs": 320, "outside": 0}
    assert facts["check"]["together"] == 0 and facts["check"]["misfits"] == 0
    for roles, count in ((lesson["roles"], 900), (lesson["fresh"], 180)):
        cand, recall, decide = (np.asarray(roles[name]) for name in ("cand", "recall", "decide"))
        assert len(cand) == count
        wanted = answers.cause_roles(cand, recall, decide, lesson["causes"], 2, never=never)
        assert np.array_equal(np.asarray(roles["causes"]), wanted["causes"])
        plain = answers.cause_roles(cand, recall, decide, lesson["causes"], 2)
        assert (wanted["causes"] != plain["causes"]).any()
        assert np.array_equal(np.asarray(roles["naked"]), plain["naked"])
    # Without `together`, the lesson has the hand-written sum, and no fact of a count.
    record = record_of(puzzles_of("training"), puzzles_of("test"), None)
    lesson = inner._answer_lesson(SIZE, 150, 600, 300, 3, problems=record)
    roles = lesson["roles"]
    cand, recall, decide = (np.asarray(roles[name]) for name in ("cand", "recall", "decide"))
    plain = answers.cause_roles(cand, recall, decide, lesson["causes"], 2)
    assert np.array_equal(np.asarray(roles["causes"]), plain["causes"])
    assert "together" not in lesson["facts"] and "together" not in lesson["facts"]["check"]
    # The teacher gives the hand-written sum: problems with the count and with the teacher
    # are an error.
    record = record_of(puzzles_of("training"), puzzles_of("test"), together, teacher=True)
    with pytest.raises(ValueError, match="such problems have no check with the teacher"):
        inner._answer_lesson(SIZE, 150, 600, 300, 3, problems=record)


def test_a_count_with_too_few_answers(every):
    """A pair of the count that an answer of the puzzles of the test has both candidates
    of: the count has too few answers, and the lesson fails with the reason."""
    # The candidates of the digit 1 in the first cell and of the digit 2 in the cell 5
    # are in no cause together. The lesson has each answer but those with both.
    has = (every[:, 0] == 1) & (every[:, 5] == 2)
    assert 0 < has.sum() < len(every)
    rng = np.random.default_rng(0)

    def holes(grids):
        return np.where(rng.random(grids.shape) < 0.5, grids, 0), grids

    def draw(count, size, seed):
        return holes(every[~has])

    def fresh(count, size, seed):
        return holes(every[::3])

    def together(size, seed):
        return every[~has][:10]

    record = record_of(draw, fresh, together)
    lesson = inner._answer_lesson(SIZE, 5, 600, 300, 0, problems=record)
    count = int(has[::3].sum())
    assert count > 0
    text = f"{count} answers of the puzzles of the test have two candidates that are never"
    assert lesson == {"failed": f"{text} together in the answers of the count: the count "
                                "needs more answers."}
    # With each answer in the count, the lesson has its roles: the answers of a lesson
    # alone gave the pair by chance.
    record = record_of(draw, fresh, lambda size, seed: every)
    lesson = inner._answer_lesson(SIZE, 5, 600, 300, 0, problems=record)
    assert "failed" not in lesson
    assert lesson["facts"]["together"] == {
        "answers": int((~has).sum()) + 288, "pairs": 320, "outside": 0,
    }


def no_teacher(*given, **named):
    raise AssertionError("A training with no teacher asked the teacher.")


def test_the_chain_writes_learns_the_removal_of_the_count(scripts, model, monkeypatch):
    """The chain `writes` trained on the processor with the removal of the count, with no
    teacher, for a Sudoku in which the first and the last cell never have the same digit.
    The learned tables give each example of the lesson, they are not those of the
    hand-written model, and the model with them finds the answer of each puzzle of the
    task. The hand-written model of Sudoku gives a grid with the pair for some."""
    tasks, regions, train = scripts["tasks"], scripts["regions"], scripts["train"]
    learn, measure = scripts["learn"], scripts["measure"]
    for name in ("teacher", "_cause_sites", "states_of"):
        monkeypatch.setattr(inner, name, no_teacher)
    for name in ("sudoku_roles", "sudoku_steps", "search_states", "roles_of"):
        monkeypatch.setattr(trained, name, no_teacher)
    monkeypatch.setitem(tasks.PAIRS, "corners", corners)
    monkeypatch.setitem(tasks.NUMBERS, "corners", 3)
    boxes, chain = regions.boxes(4), train.CHAINS["writes"]
    given = {"sudoku": learn.problems_of("corners", boxes, 1, 400)}
    learned, (fact,) = inner.train(
        SIZE, model, ("sudoku",), {"sudoku": (chain,)}, problems=given, spare=4, seed=0,
        **SHORT,
    )
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["answers"]["causes"] == 64 and fact["answers"]["known"] is True
    # 4 pairs of the rule, and 4 that follow from it.
    assert fact["answers"]["together"] == {"answers": 700, "pairs": 328, "outside": 8}
    assert fact["answers"]["check"]["together"] == 0
    assert not [name for name in fact if name.startswith("teacher")]
    wired = inner.wire(model, learned, SIZE)
    assert train.rule_of(wired, chain) != train.rule_of(model, chain)
    pairs = corners(4)
    quiz, solved = tasks.puzzles(boxes, "corners", 60, 1000, "comparison", 0.0, 0.0)
    before, kept = measure.runs_of(model, quiz, solved, pairs, boxes, 2)
    after, _ = measure.runs_of(wired, quiz, solved, pairs, boxes, 2, kept)
    assert before["wrong"] > 0 and before["answer"] + before["wrong"] == 60
    assert (after["stopped"], after["answer"], after["wrong"]) == (60, 60, 0)


def corners(side):
    """The pairs of a made-up task: the first and the last cell never have the same
    digit."""
    last = side * side - 1
    return [(digit, last * side + digit) for digit in range(side)]


def run(script, monkeypatch, capsys, *arguments):
    """Run a script with arguments and return the lines of its output."""
    monkeypatch.setattr(sys, "argv", [f"{script.__name__}.py", *arguments])
    script.main()
    return capsys.readouterr().out.splitlines()


def test_the_argument_together_of_the_script(scripts, model, monkeypatch, capsys):
    """With `together`, the script gives a training the answers of a count: answers of
    the task of their own kind. The lines have the facts of the count."""
    tasks, regions = scripts["tasks"], scripts["regions"]
    train, learn = scripts["train"], scripts["learn"]
    boxes, calls = regions.boxes(4), []
    names = {chain.name: (*chain.inner, *chain.taught) for chain in train.CHAINS.values()}
    assert tasks.KINDS == ("training", "test", "comparison", "count")
    assert tasks.KINDS[:3] == regions.KINDS

    def made_up(size, given, tasks_of, chains, **options):
        calls.append(options["problems"]["sudoku"])
        learned, facts = {}, []
        for chain in chains["sudoku"]:
            for name in names[chain.name]:
                table = trained.hand(given, "sudoku", trained.block_of("sudoku", name))
                learned["sudoku", name] = table
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5, "exact": True}
            fact["answers"] = {"causes": 64, "known": True, "check": {"answers": 6, "together": 0}}
            if calls[-1].together is not None:
                fact["answers"]["together"] = {"answers": 37, "pairs": 320, "outside": 0}
            facts.append(fact)
        return learned, facts

    monkeypatch.setattr(inner, "train", made_up)
    arguments = ("size=small", "task=knight", "seeds=2", "lesson=30", "random=7", "few=5")
    lines = run(learn, monkeypatch, capsys, *arguments, "workers=1", "together=7")
    text = "small size, task knight, {'random': 7, 'few': 5}, device cpu, lesson 30"
    assert lines[0] == f"{text}, compare 0, share 0.3, chains writes,conflict,naked, together 7"
    lines = [json.loads(line) for line in lines[1:]]
    assert len(lines) == 3
    count = {"answers": 37, "pairs": 320, "outside": 0}
    assert all(line.get("together") == count for line in lines)
    assert all(line["check"]["together"] == 0 for line in lines)
    (record,) = calls
    assert record.teacher is False
    counted = record.together(SIZE, 2)
    wanted = tasks.puzzles(boxes, "knight", 7, 2, "count", 1.0, 1.0)[1]
    assert counted.shape == (7, 16) and np.array_equal(counted, wanted)
    assert tasks.broken(counted, tasks.knight(4), 4).tolist() == [0] * 7
    assert all(regions.fits(counted, boxes))
    # The answers of a count are not those of the lesson or of its test: the kind is one
    # of the numbers of a puzzle. Each grid of the knight comes 7 times in 7 * 24.
    lesson, test = (
        tasks.puzzles(boxes, "sudoku", 9, 2, kind, 1.0, 1.0)[1] for kind in ("training", "test")
    )
    mine = tasks.puzzles(boxes, "sudoku", 9, 2, "count", 1.0, 1.0)[1]
    assert not np.array_equal(mine, lesson) and not np.array_equal(mine, test)
    # Without the argument, the record has no count, the head has no `together`, and
    # the lines neither.
    calls.clear()
    lines = run(learn, monkeypatch, capsys, *arguments, "workers=1")
    assert lines[0] == f"{text}, compare 0, share 0.3, chains writes,conflict,naked"
    assert calls[0].together is None
    assert all("together" not in json.loads(line) for line in lines[1:])
    with pytest.raises(SystemExit, match="The argument `together` is 0 or more."):
        run(learn, monkeypatch, capsys, *arguments, "together=-1")


def test_the_count_of_the_puzzles_with_the_answers_of_a_count(scripts, monkeypatch, capsys):
    """With `together`, the count of `../never_both/overlap.py` has the answers of the
    count of a training too, as `learn.py` draws them: an answer of a puzzle of the runs
    that is one of them is an answer that the training saw."""
    tasks, learn, overlap = scripts["tasks"], scripts["learn"], scripts["overlap"]
    boxes = tasks.plain.boxes(4)

    def keys(grids):
        return {grid.tobytes() for grid in grids}

    plain = overlap.counts_of(boxes, "sudoku", 0, 20, 30, 0.0)
    line = overlap.counts_of(boxes, "sudoku", 0, 20, 30, 0.0, 1, 60)
    _, solved = tasks.puzzles(boxes, "sudoku", 30, 1000, "comparison", 0.0, 0.0)
    first = tasks.puzzles(boxes, "sudoku", 20, 0)[1]
    second = tasks.puzzles(boxes, "sudoku", 4, 0, "test")[1]
    counted = learn.problems_of("sudoku", boxes, 1, 60).together(SIZE, 0)
    assert counted.shape == (60, 16)
    seen = keys(first) | keys(second) | keys(counted)
    assert line == plain | {
        "answers_seen": sum(grid.tobytes() in seen for grid in solved),
        "different": [len(keys(some)) for some in (solved, first, second, counted)],
        "together": 60,
    }
    assert "together" not in plain and len(plain["different"]) == 3
    assert 0 < plain["answers_seen"] < line["answers_seen"] < 30
    # The answers of the count alone make the difference.
    alone = sum(grid.tobytes() in keys(counted) for grid in solved)
    assert 0 < alone < line["answers_seen"]
    # The script: the head of its output, and the argument.
    given = ("size=small", "task=sudoku", "lesson=20", "compare=30", "workers=1")
    head, last = run(overlap, monkeypatch, capsys, *given, "together=60")
    assert head == "small size, task sudoku, seed 0, lesson 20, compare 30, share 0.0, together 60"
    last = json.loads(last)
    assert last.pop("seconds") >= 0 and last == line
    head, last = run(overlap, monkeypatch, capsys, *given)
    assert head == "small size, task sudoku, seed 0, lesson 20, compare 30, share 0.0"
    last = json.loads(last)
    assert last.pop("seconds") >= 0 and last == plain
    # A number below 0 is an error of the script, before any count.
    calls = []
    monkeypatch.setattr(overlap, "counts_of", lambda *given: calls.append(given) or {})
    with pytest.raises(SystemExit) as stop:
        run(overlap, monkeypatch, capsys, *given, "together=-1")
    assert str(stop.value) == "The argument `together` is 0 or more." and not calls
    run(overlap, monkeypatch, capsys, *given, "together=7")
    assert [call[1:] for call in calls] == [("sudoku", 0, 20, 30, 0.0, 1, 7)]
