"""Tests of the removal of candidates from a count of the answers: which two candidates
are never together in an answer (`answers.never_together`), the sum of the role `causes`
with this table, a lesson with the count, and the experiment `experiments/removal_rule`."""

import dataclasses
import importlib
import json
import sys

import numpy as np
import pytest

from test_never_both import START, read_learn
from test_spare_places import read_notes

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


def test_the_count_at_the_full_size():
    """The count for 9 by 9 cells, on made-up grids: 8,000 grids of which exactly 256 have
    two given candidates together, so a sum in one byte would say that none has. The
    table is that of a count with whole numbers, and the guard counts as a loop does."""
    rng = np.random.default_rng(3)
    grids = rng.integers(1, 10, size=(8000, 81))
    # The candidates of the digit 1 in the cells 0 and 1: together in the first 256 grids,
    # and in no other one. The digit 2 is in no grid in the cell 80, and the digit 9 in
    # no grid in the cell 79.
    grids[:256, :2] = 1
    grids[256:4000, 0], grids[256:4000, 1] = 1, 2
    grids[4000:, 0], grids[4000:, 1] = 2, 1
    grids[:, 80] = np.where(grids[:, 80] == 2, 3, grids[:, 80])
    grids[:, 79] = np.where(grids[:, 79] == 9, 8, grids[:, 79])
    hot = np.zeros((8000, 729), dtype=np.float64)
    hot[np.arange(8000)[:, None], np.arange(81) * 9 + grids - 1] = 1
    # Sums of whole numbers up to 8,000: floats of 64 bits have them exactly.
    seen = (hot.T @ hot).astype(np.int64)
    assert seen[0, 9] == 256 and seen[0, 10] == 3744 and seen[9, 9] == 4256
    wanted = seen == 0
    np.fill_diagonal(wanted, False)
    never = answers.never_together(grids, 3)
    assert never.shape == (729, 729) and never.dtype == bool
    assert np.array_equal(never, wanted) and not never[0, 9] and never[0, 1] and never[1, 10]
    # A candidate that no grid has is never together with any other one.
    assert never[80 * 9 + 1].sum() == 728 and not never[80 * 9 + 1, 80 * 9 + 1]
    assert never[79 * 9 + 8].sum() == 728
    # The guard, for other grids: those with two candidates of the table.
    others = rng.integers(1, 10, size=(300, 81))
    others[:7, :2] = (2, 2)
    # Seven grids whose one candidate of the table is the digit 9 in the cell 79, and seven
    # with the digit 4 there and no candidate of the table: a guard that reads the digits
    # up to 4 only would not tell them apart.
    others[7:21, :2], others[7:21, 80] = (1, 2), 3
    others[7:14, 79], others[14:21, 79] = 9, 4
    assert answers.both(others[7:14], never, 3) == 7
    assert answers.both(others[14:21], never, 3) == 0
    by_hand = 0
    for grid in others:
        has = np.arange(81) * 9 + grid - 1
        by_hand += bool(never[np.ix_(has, has)].any())
    assert 14 <= by_hand <= 300 - 7
    assert answers.both(others, never, 3) == answers.both(others, never, 3, part=64) == by_hand
    assert answers.both(grids, never, 3) == 0


def test_what_a_chain_gets_of_a_state(scripts, model):
    """The given values of the three rule chains. The count `test_seen` of a training
    compares these, and not whole states: the candidates for `naked` and `conflict`, and
    for `writes` also the output of `naked`, the clues and the guess."""
    sizes = inner.sizes_of(model, "sudoku")
    given = {
        name: inner.Layout("sudoku", chain, sizes).given
        for name, chain in scripts["train"].CHAINS.items()
    }
    assert given == {
        "writes": ("cand", "naked", "recall", "decide"),
        "conflict": ("cand",),
        "naked": ("cand",),
    }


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


def test_the_answers_of_a_count_check_the_causes(every):
    """With too few puzzles, the search finds causes that are no rules, and the few answers
    of the test can fit them by chance. The answers more of a count show it: the lesson
    fails with the reason. The sum reads the causes for "single", so a table that is
    right does not make such a lesson right."""
    plain = inner.PROBLEMS["sudoku"]
    found = inner.found_of(plain, SIZE, 12, 650)
    # The causes of these 12 puzzles: some are no rules, and the test does not see it.
    assert "failed" not in found and found["check"]["misfits"] == 0
    assert sorted({len(cause) for cause in found["found"]}) == [3, 4, 5, 6, 7]
    unfit = answers.misfits(every, found["found"], 2)
    assert unfit > 0
    record = record_of(plain.draw, plain.fresh, lambda size, seed: every)
    lesson = inner._answer_lesson(SIZE, 12, 30, 10, 650, problems=record)
    text = f"{unfit} pairs of an answer of the count and a cause do not fit"
    assert lesson == {"failed": f"{text}: the search for the causes needs more answers."}
    # Answers more that fit each cause do not stop the lesson: those of its own puzzles.
    record = record_of(plain.draw, plain.fresh, lambda size, seed: found["answers"])
    assert answers.misfits(found["answers"], found["found"], 2) == 0
    lesson = inner._answer_lesson(SIZE, 12, 30, 10, 650, problems=record)
    assert "failed" not in lesson and lesson["facts"]["together"]["answers"] == 24
    assert lesson["facts"]["check"] == {"answers": 2, "misfits": 0, "together": 0, "states": 8}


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
    pairs = tasks.corners(4)
    assert pairs == [(digit, 60 + digit) for digit in range(4)]
    quiz, solved = tasks.puzzles(boxes, "corners", 60, 1000, "comparison", 0.0, 0.0)
    before, kept = measure.runs_of(model, quiz, solved, pairs, boxes, 2)
    after, _ = measure.runs_of(wired, quiz, solved, pairs, boxes, 2, kept)
    assert before["wrong"] > 0 and before["answer"] + before["wrong"] == 60
    assert (after["stopped"], after["answer"], after["wrong"]) == (60, 60, 0)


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
        # The answers of the test that the lesson or the count has: the guard of the table
        # of a lesson tests it with the other ones only.
        "check_seen": sum(grid.tobytes() in keys(first) | keys(counted) for grid in second),
    }
    assert "check_seen" not in plain and 0 <= line["check_seen"] <= len(second) == 4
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


LEARN = "../never_both/learn.py"
SMALL = "size=small task=sudoku compare=2000 share=0.0 device=cpu workers=4 threads=4"
FULL = "size=full task=sudoku compare=500 share=0.0 device=cuda workers=24 threads=12"
# The arguments of the run of each log, in the order of `runs.sh`.
RUNS = {
    "small_sums_0": f"{SMALL} seeds=0 notes=notes/small_sums_0.txt",
    **{
        f"small_count_{seed}": (
            f"{SMALL} seeds={seed} together=2000 notes=notes/small_count_{seed}.txt"
        )
        for seed in (0, 1, 2)
    },
    **{
        f"full_count_{seed}": f"{FULL} seeds={seed} together=6000 notes=notes/full_count_{seed}.txt"
        for seed in (0, 1)
    },
}
SMALL_COUNTS = ("small_count_0", "small_count_1", "small_count_2")
FULL_COUNTS = ("full_count_0", "full_count_1")
# The counts of the puzzles of the runs of the full size against their lessons.
OVERLAP = "../never_both/overlap.py"
OVERLAPS = {
    f"overlap_{seed}": f"task=sudoku seed={seed} compare=500 share=0.0 together=6000 workers=32"
    for seed in (0, 1)
}
# Where the first training of a chain of the full size stopped, if it has a second one.
FULL_STOPS = {
    ("full_count_0", "naked"): "the search",
    ("full_count_1", "writes"): "the stage of writes",
}
# The different puzzles of the 2,000 of a run of the small size, and the different answers
# of the 2,000 puzzles of its lesson, for each seed.
SMALL_PUZZLES = {0: (1962, 288), 1: (1951, 288), 2: (1958, 286)}
# The puzzles of the small size for which the run of the learned model is the run of the
# hand-written model: its last grid, its end, its guesses, guesses taken back and rounds.
MODELS = ("sudoku", "learned")
SAME_RUNS = {"small_sums_0": 2000, "small_count_0": 69, "small_count_1": 65, "small_count_2": 64}


def read_run(name):
    """Return the lines of the three chains of a log, by their names, and its line of the
    runs of the two models. A log has one seed: that of its name."""
    ((seed, found),) = read_learn(FOLDER, name, RUNS[name], LEARN).items()
    assert seed == int(name[-1])
    return found


def test_the_logs_are_the_runs_of_the_script():
    """The logs of the folder are the runs of `runs.sh`, each with its whole command and in
    the order of the script, and each training has its notes. The script takes away the
    files of notes of its trainings before them, and no other file."""
    text = (FOLDER / "runs.sh").read_text()
    lines = [" ".join(line.split()) for line in text.replace("\\\n", " ").splitlines()]
    names = {"learn": LEARN, "small": SMALL, "full": FULL}
    names["count"] = "compare=500 share=0.0 together=6000 workers=32"
    told = [f'{name}="{value}"' for name, value in names.items()]
    told[0] = f"learn={LEARN}"
    assert [line for line in lines if line.split("=")[0] in names] == told
    hidden = "CUDA_VISIBLE_DEVICES= "
    commands, unseen = [], []
    for line in lines:
        bare = line.removeprefix(hidden)
        if bare.startswith("./run.sh "):
            for name, value in names.items():
                bare = bare.replace(f"${name}", value)
            commands.append(bare)
            unseen.append(line.startswith(hidden))
    assert commands == [
        *(f"./run.sh {name} {LEARN} {given}" for name, given in RUNS.items()),
        *(f"./run.sh {name} {OVERLAP} {given}" for name, given in OVERLAPS.items()),
    ]
    # The trainings of the small size do not see the graphics card. The script sets
    # nothing for the other runs: they see the cards that the caller gave them.
    small = ("small_sums_0", *SMALL_COUNTS)
    assert unseen == [name in small for name in (*RUNS, *OVERLAPS)] and sum(unseen) == 4
    rest = [line for line in lines if line and not line.startswith(("#", "./run.sh ", hidden))]
    assert [line for line in rest if line.split("=")[0] not in names] == [
        "set -eu", 'cd "$(dirname "$0")"', "mkdir -p notes",
        "rm -f notes/small_sums_0.txt notes/small_count_0.txt notes/small_count_1.txt",
        "rm -f notes/small_count_2.txt notes/full_count_0.txt notes/full_count_1.txt",
    ]
    assert "*" not in text and lines[0] == "#!/usr/bin/env bash"
    assert "export" not in text and "unset" not in text
    assert text.count("CUDA_VISIBLE_DEVICES") == 4
    assert {path.stem for path in (FOLDER / "logs").glob("*.log")} == set(RUNS) | set(OVERLAPS)
    assert {path.stem for path in (FOLDER / "notes").glob("*.txt")} == set(RUNS)
    for name, given in RUNS.items():
        check_notes(FOLDER, name, given, read_run(name)[0])


def check_notes(folder, name, given, chains, more=()):
    """Check the notes of a run against the lines of the chains of its log, and return
    the facts of the notes. The notes have the facts of the three chains, and each fact
    that a line of the log has too is the same: the examples, those of the test, the
    count and its guard, and each fact of `more` that a chain has, which the lines of a
    run with other arguments have too. Each line of the notes is under the seed of the
    run, and a next training of a chain has the seed 1,000 more. The notes have the steps
    of each training of each chain too: as many trainings as the line of the log says,
    and the last one ends with whole numbers that give each state, for each table of
    weights."""
    (seed,) = [int(part[6:]) for part in given.split() if part.startswith("seeds=")]
    lines = [json.loads(line) for line in (folder / "notes" / f"{name}.txt").open()]
    assert {line["seed"] for line in lines} == {seed}
    facts = [line["fact"] for line in lines if "fact" in line]
    assert [fact["chain"] for fact in facts] == list(chains)
    for fact in facts:
        line = chains[fact["chain"]]
        both = sorted((set(fact) & set(line)) - {"tried"})
        assert both == sorted([
            "chain", "exact", "examples", "method", "seconds", "source", "test_examples",
            "test_seen", "test_wrong_examples", "weights", "wrong_examples",
            *(key for key in more if key in fact),
        ])
        assert [fact[key] for key in both] == [line[key] for key in both], (name, both)
        assert fact["exact"] is True
        tries = [{key: one[key] for key in one if key != "seed"} for one in fact["tried"]]
        assert tries == line["tried"] and len(tries) == line["trainings"]
        assert [one["seed"] for one in fact["tried"]] == [
            seed + 1000 * attempt for attempt in range(len(tries))
        ]
        told = fact["answers"]
        assert told["check"] == line["check"] and told["causes"] == line["causes"]
        assert told["known"] is line["known"]
        assert told.get("together") == line.get("together")
        assert ("together" in told) is ("together=" in given)
    trainings = read_notes(name, folder, (seed,))
    assert [one["chain"] for one in trainings if "fact" in one] == list(chains)
    for chain, line in chains.items():
        mine = [one for one in trainings if one["chain"] == chain]
        assert len(mine) == line["trainings"] and ["fact" in one for one in mine][-1]
        assert sum("fact" in one for one in mine) == 1
        for one in mine:
            steps = [state["step"] for state in one["states"]]
            assert steps == sorted(steps) and steps[0] == 250 and len(steps) > 20
        # The last pull to whole numbers of each table of weights, in the last training.
        last = {}
        for state in mine[-1]["states"]:
            if state["part"] == "round":
                for tables in state["weights"]:
                    last |= dict.fromkeys(tables.split("+"), state["mistakes"])
        assert last == dict.fromkeys(line["weights"], 0), (name, chain)
    return facts


def exact(line, states):
    """Check the line of a chain that its first training solved: whole numbers that are
    right in each state of the lesson and of its test, from the causes of the answers,
    with no fact of a teacher."""
    assert line["method"] == "shared" and line["source"] == "answers"
    assert line["exact"] is True and line["known"] is True
    assert (line["examples"], line["test_examples"]) == (states, states // 5)
    assert line["wrong_examples"] == line["test_wrong_examples"] == 0
    assert line["trainings"] == 1 and line["tried"] == [{"fits": True, "wrong": 0}]
    assert not [key for key in line if key.startswith("teacher")]


def test_the_runs_of_the_small_size():
    """The four runs of the small size: each chain is exact with its first training. With
    the count, the chain `writes` learns another rule than that of the hand-written model,
    and the learned model still gives the answer of each puzzle."""
    for name in ("small_sums_0", *SMALL_COUNTS):
        chains, runs = read_run(name)
        counted = name in SMALL_COUNTS
        for chain, line in chains.items():
            exact(line, 300_000)
            assert line["causes"] == 64
            # The count has each of the 288 answers of the size: 320 pairs, each with a
            # cause that has both candidates. No answer of the test has such a pair.
            assert ("together" in line) is counted
            assert line["check"] == {"answers": 400, "misfits": 0, "states": 60_000} | (
                {"together": 0} if counted else {}
            )
            if counted:
                assert line["together"] == {"answers": 4000, "pairs": 320, "outside": 0}
            assert line["reference_rule"] is (not (counted and chain == "writes"))
            # A part of the states of the test are states of the lesson too.
            assert 9000 < line["test_seen"] < 15_000
        assert (runs["puzzles"], runs["share"]) == (2000, 0.0)
        assert 4.3 <= runs["clues"] <= 4.32
        both = {"stopped": 2000, "grid": 2000, "answer": 2000, "wrong": 0, "guesses": 0.0}
        assert runs["sudoku"] == both
        assert runs["learned"] == both | {"same_run": SAME_RUNS[name]}


def test_the_puzzles_of_the_runs_of_the_small_size(scripts):
    """The 2,000 puzzles of a run of the small size are not 2,000 different puzzles, and
    nearly none is a puzzle of the lesson of the run. The lesson has each answer of the
    size, or nearly."""
    tasks = scripts["tasks"]
    boxes = tasks.plain.boxes(4)
    for seed, (different, grids) in SMALL_PUZZLES.items():
        quiz, _ = tasks.puzzles(boxes, "sudoku", 2000, seed + 1000, "comparison", 0.0, 0.0)
        lesson, solved = tasks.puzzles(boxes, "sudoku", 2000, seed, "training")
        _, runs = read_run(f"small_count_{seed}")
        assert round(float((quiz > 0).sum(axis=1).mean()), 2) == runs["clues"]
        mine = {tuple(row) for row in quiz.tolist()}
        assert len(mine) == different
        assert len(mine & {tuple(row) for row in lesson.tolist()}) <= 1
        assert len({tuple(row) for row in solved.tolist()}) == grids
        notes = (FOLDER / "notes" / f"small_count_{seed}.txt").read_text().splitlines()
        facts = [json.loads(line)["fact"] for line in notes if '"fact"' in line]
        assert {fact["answers"]["distinct"] for fact in facts} == {grids}
        # The count has each answer of the puzzles of the test: the guard of the table
        # reads no answer that the count did not get. The answers are those of
        # `learn.py`: of the kinds `test` and `count` of the seed.
        check = tasks.puzzles(boxes, "sudoku", 400, seed, "test", 1.0, 1.0)[1]
        more = tasks.puzzles(boxes, "sudoku", 2000, seed, "count", 1.0, 1.0)[1]
        counted = {tuple(row) for some in (solved, more) for row in some.tolist()}
        assert len(check) == 400 and len(more) == 2000
        assert all(tuple(row) in counted for row in check.tolist())
    flat = " ".join((FOLDER / "README.md").read_text().split())
    text_of = "At the small size they are none. The size has 288 answers, and the count of each"
    assert f"{text_of} of the three seeds has each answer of its test" in flat



def rounds_of(name, chain):
    """Return the trainings of a chain in the notes of a run: for each, the steps at which
    weights got whole numbers, and the wrong states after each."""
    lines = (FOLDER / "notes" / f"{name}.txt").read_text().splitlines()
    found, now, last = [], [], -1
    for line in map(json.loads, lines):
        if "fact" in line:
            if line["fact"]["chain"] == chain:
                return [*found, now]
            found, now, last = [], [], -1
        elif "state" in line:
            state = line["state"]
            if state["step"] < last:
                found.append(now)
                now = []
            last = state["step"]
            if state.get("part") == "round":
                now.append((state["step"], state["mistakes"]))
    raise AssertionError(f"The notes of {name} have no chain {chain}.")


def test_the_runs_of_the_full_size():
    """The two runs of the full size: each chain is exact, with its first training or its
    second one. The table of the count is the table of the candidates that share a cause.
    The chain `writes` learns another rule than that of the hand-written model, and the
    learned model gives the answer of each puzzle after as many guesses."""
    # The pairs of candidates of the Sudoku of 81 cells that share a cause: the 36 pairs of
    # each of 324 causes, less the pairs of a digit in a row or a column of a box, which
    # two causes have.
    pairs = 324 * 36 - 2 * 9 * 9 * 3 * 3
    assert pairs == 10_206
    for name in FULL_COUNTS:
        chains, runs = read_run(name)
        for chain, line in chains.items():
            tried = [{"fits": True, "wrong": 0}]
            if (name, chain) in FULL_STOPS:
                tried = [{"stopped": FULL_STOPS[name, chain], "fits": False}, *tried]
            assert line["tried"] == tried and line["trainings"] == len(tried)
            assert line["method"] == "shared" and line["source"] == "answers"
            assert line["exact"] is True and line["known"] is True
            assert (line["examples"], line["test_examples"]) == (900_000, 180_000)
            assert line["wrong_examples"] == line["test_wrong_examples"] == 0
            assert not [key for key in line if key.startswith("teacher")]
            assert line["causes"] == 324
            assert line["together"] == {"answers": 8000, "pairs": pairs, "outside": 0}
            assert line["check"] == {
                "answers": 400, "misfits": 0, "together": 0, "states": 180_000,
            }
            assert line["reference_rule"] is (chain != "writes")
            assert 9000 < line["test_seen"] < 15_000
            # The notes have each training of the chain, and the last one has no wrong
            # state after its whole numbers.
            trainings = rounds_of(name, chain)
            assert len(trainings) == len(tried) and trainings[-1][-1][1] == 0
        assert (runs["puzzles"], runs["share"]) == (500, 0.0)
        both = {"stopped": 500, "grid": 500, "answer": 500, "wrong": 0}
        hand, learned = runs["sudoku"], runs["learned"]
        assert {key: hand[key] for key in both} == both
        assert {key: learned[key] for key in both} == both
        assert hand["guesses"] == learned["guesses"] > 1 and 0 < learned["same_run"] <= 2
    # The first training of `writes` with the seed 1 has whole numbers in both blocks, and
    # they are wrong in most states. That of `naked` with the seed 0 stops before any.
    first = rounds_of("full_count_1", "writes")[0]
    assert [step for step, _ in first] == [37_000, 47_000] and first[-1][1] > 450_000
    assert rounds_of("full_count_0", "naked")[0] == []


def read_overlap(name):
    """Return the line of a log of the count of the puzzles of the runs of a training of
    the full size. Its arguments are those of the training."""
    command, head, line = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    assert command == f"{START}{OVERLAP} {OVERLAPS[name]}"
    seed = name[-1]
    text = f"full size, task sudoku, seed {seed}, lesson 2000, compare 500, share 0.0"
    assert head == f"{text}, together 6000"
    mine = dict(part.split("=") for part in OVERLAPS[name].split())
    training = dict(part.split("=") for part in RUNS[f"full_count_{seed}"].split())
    assert mine.pop("seed") == training["seeds"] == seed and mine.pop("workers") == "32"
    assert mine == {key: training[key] for key in ("task", "compare", "share", "together")}
    line = json.loads(line)
    assert sorted(line) == [
        "answers_seen", "check", "check_seen", "clues", "different", "fewer", "fewest", "least",
        "lesson", "most", "puzzles", "seconds", "together",
    ]
    return line


def test_the_puzzles_of_the_runs_of_the_full_size():
    """The 500 puzzles of a run of the full size are new for its training: none of their
    answers is an answer of the lesson, of its test or of the count."""
    for seed in (0, 1):
        line = read_overlap(f"overlap_{seed}")
        chains, runs = read_run(f"full_count_{seed}")
        assert (line["puzzles"], line["clues"]) == (runs["puzzles"], runs["clues"])
        assert line["answers_seen"] == 0 and line["different"] == [500, 2000, 400, 6000]
        counted = chains["writes"]["together"]["answers"]
        assert (line["lesson"], line["together"]) == (2000, 6000) and counted == 8000
        assert line["check"] == chains["writes"]["check"]["answers"] == 400
        assert line["fewest"] <= line["clues"] <= line["most"]


def test_the_numbers_of_the_text():
    """Each number of the tables and of the sentences of the text of the folder is a number
    of the logs or of the notes."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    # --- The small size ---
    seen, minutes, longest = {"writes": [], "other": []}, [], []
    for name in ("small_sums_0", *SMALL_COUNTS):
        chains, runs = read_run(name)
        counted = name in SMALL_COUNTS
        assert all(line["exact"] and line["trainings"] == 1 for line in chains.values())
        removal = "the count" if counted else "the hand-written sum"
        rule = "another" if counted else "that of the hand-written model"
        assert chains["writes"]["reference_rule"] is (not counted)
        assert f"| `{name}` | {removal} | 3 of 3 | 1 | {rule} |\n" in text
        hand, learned = runs["sudoku"], runs["learned"]
        row = f"| `{name}` | {hand['answer']:,} | {learned['answer']:,} | {learned['wrong']} |"
        assert f"{row} {learned['same_run']:,} |\n" in text
        assert round(runs["clues"], 1) == 4.3 and runs["puzzles"] == 2000
        seen["writes"].append(chains["writes"]["test_seen"])
        assert chains["conflict"]["test_seen"] == chains["naked"]["test_seen"]
        seen["other"].append(chains["naked"]["test_seen"])
        seconds = [line["seconds"] for line in chains.values()]
        minutes.append(sum(seconds) / 60)
        longest.append(chains["writes"]["seconds"] / 60)
    low, high = min(seen["writes"]), max(seen["writes"])
    text_of = f"of its 60,000 states, {low:,} to {high:,} for the chain `writes` and"
    low, high = min(seen["other"]), max(seen["other"])
    text_of = f"{text_of} {low:,} to {high:,} for the other two chains have the same given"
    assert f"{text_of} values as a state of the lesson. The given values are what the" in flat
    text_of = "the candidates for the chains `naked` and `conflict`, and for the chain `writes`"
    text_of = f"{text_of} also the candidates that are the last one of their cell, the clues"
    assert f"{text_of} and the guess." in flat
    assert "0 wrong states of the 300,000 of the lesson, and 0 of the 60,000 of the test." in flat
    assert "(4.3 clues of 16 as a mean)" in flat
    assert all(50 < one < 75 for one in minutes) and all(45 < one < 68 for one in longest)
    low, high = round(min(minutes)), round(max(minutes))
    text_of = f"A run takes {low} to {high} minutes with one thread of a processor, and"
    low, high = round(min(longest)), round(max(longest))
    text_of = f"{text_of} {low} to {high} of them are for the chain `writes`, with the count as"
    assert f"{text_of} with the sum. Other jobs ran on the machine at the time." in flat
    same = [read_run(name)[1]["learned"]["same_run"] for name in SMALL_COUNTS]
    assert all(60 <= one <= 70 for one in same)
    assert "With the count the answers are the same, and about 65 of 2,000 runs only" in flat
    # `same_run` is one number for the last grid, the end, the guesses, the guesses taken
    # back and the rounds of a run (`../other_regions/train.py`, `runs`): the text does
    # not read it as a count of the rounds alone.
    text_of = "ends as the run of the hand-written model does, with its last grid, and has its"
    assert f"{text_of} numbers of guesses, of guesses taken back and of rounds." in flat
    assert "a log does not say in which of them a run is another" in flat
    assert "the same rounds for" not in flat and "the same number of rounds" not in flat
    # The mean of the guesses has two decimals: 0.0 is fewer than 10 guesses in 2,000
    # runs, and not none.
    means = [read_run(name)[1][model]["guesses"] for name in SMALL_COUNTS for model in MODELS]
    assert means == [0.0] * 6 and 0.005 * 2000 == 10
    text_of = "The mean number of guesses of a puzzle is 0.0 for each model. A log has this"
    text_of = f"{text_of} mean with two decimals, so a model has fewer than 10 guesses in its"
    assert f"{text_of} 2,000 runs: the logs do not say that it has none." in flat
    assert "No model needs a guess" not in flat
    different, grids = zip(*SMALL_PUZZLES.values(), strict=True)
    text_of = f"are {different[0]:,}, {different[1]:,} and {different[2]:,} different puzzles"
    assert f"The 2,000 puzzles of a run {text_of}, for the seeds 0, 1 and 2" in flat
    text_of = f"the 2,000 answers of a lesson are {grids[0]}, {grids[1]} and {grids[2]} different"
    assert f"{text_of} ones, for the seeds 0, 1 and 2." in flat
    assert "320 pairs of candidates that are never together, and each of the 320 has" in flat
    # --- The full size ---
    seen, guesses, same = {"writes": [], "other": []}, [], []
    for name in FULL_COUNTS:
        chains, runs = read_run(name)
        for chain, line in chains.items():
            assert line["exact"] is True
            rule = "that of the hand-written model" if line["reference_rule"] else "another"
            assert f"| `{name}` | `{chain}` | yes | {line['trainings']} | {rule} |\n" in text
        hand, learned = runs["sudoku"], runs["learned"]
        row = f"| `{name}` | {runs['clues']} | {hand['answer']} | {learned['answer']} |"
        row = f"{row} {learned['wrong']} | {hand['guesses']} | {learned['guesses']} |"
        assert f"{row} {learned['same_run']} |\n" in text
        seen["writes"].append(chains["writes"]["test_seen"])
        assert chains["conflict"]["test_seen"] == chains["naked"]["test_seen"]
        seen["other"].append(chains["naked"]["test_seen"])
        guesses.append(learned["guesses"])
        assert hand["guesses"] == learned["guesses"]
        same.append(learned["same_run"])
    assert [chains["writes"]["trainings"] for chains, _ in map(read_run, FULL_COUNTS)] == [1, 2]
    text_of = "The chain `writes` takes one training with the seed 0 and two with the seed 1."
    assert text_of in flat
    assert "2,000 puzzles and their answers, and with the argument `together` 6,000 answers" in flat
    assert "10,206 pairs of candidates that are never together, and each of the 10,206 has" in flat
    assert "0 wrong states of the 900,000 of the lesson, and 0 of the 180,000 of the test." in flat
    text_of = f"{seen['writes'][0]:,} and {seen['writes'][1]:,} for the chain `writes`, and"
    text_of = f"{text_of} {seen['other'][0]:,} and {seen['other'][1]:,} for the other two chains,"
    assert f"{text_of} have the same given values as a state of the lesson" in flat
    first = rounds_of("full_count_1", "writes")[0]
    text_of = f"that are wrong in {first[-1][1]:,} of the 900,000 states of its lesson"
    assert text_of in flat
    assert all(round(one, 1) == 1.5 for one in guesses) and "about 1.5 for a puzzle" in flat
    text_of = "The two means of a run are the same with the two decimals of a log, which does"
    assert f"{text_of} not say that the two sums are the same." in flat
    text_of = "is the same run as that of the hand-written model, in the sense of section 4, for"
    assert f"{text_of} {same[0]} and {same[1]} of the 500 puzzles only" in flat
    lines = [read_overlap(name) for name in OVERLAPS]
    assert all(line["answers_seen"] == 0 for line in lines)
    assert all(line["different"] == [500, 2000, 400, 6000] for line in lines)
    # The guard of the table: no answer of the test is an answer of the count.
    assert all(line["check_seen"] == 0 and line["check"] == 400 for line in lines)
    text_of = "None of the 400 answers of the test is an answer of the lesson or of the count,"
    assert f"{text_of} with each seed (`check_seen` of the two logs is 0)." in flat
    text_of = "At the full size these are each of the 400, with each of the two seeds"
    assert f"{text_of} (`check_seen` of the logs `overlap_0` and `overlap_1` is 0)." in flat
    text_of = "The 500 puzzles of a run have 500 different answers, and none of them is one of"
    text_of = f"{text_of} the 2,000 answers of the lesson, of the 400 of the test or of the 6,000"
    assert f"{text_of} more of the count." in flat
    seconds = [read_run(name)[0]["writes"]["seconds"] for name in FULL_COUNTS]
    text_of = f"one training of `writes` takes {seconds[0]:,.0f} seconds, and the two of the seed"
    assert f"{text_of} 1 take {seconds[1]:,.0f}." in flat
    whole = [
        sum(line["seconds"] for line in read_run(name)[0].values()) / 60 for name in FULL_COUNTS
    ]
    assert 25 < whole[0] < 35 and 50 < whole[1] < 65
    text_of = "A run takes about half an hour with one graphics card if each chain has one"
    assert f"{text_of} training, and about an hour with a second training of `writes`" in flat
    # --- The short result ---
    assert "**The small size, 4 by 4 cells: 3 of 3 trainings give an exact model.**" in flat
    assert "gives the answer of 2,000 of 2,000 puzzles, with each of the three seeds." in flat
    assert "**The full size, 9 by 9 cells: 2 of 2 trainings give an exact model.**" in flat
    assert "gives the answer of 500 of 500 puzzles with as few clues as the search finds" in flat
    text_of = "Its mean number of guesses for a puzzle is that of the hand-written model, to two"
    assert f"{text_of} decimals." in flat
    # What the text does not claim: that the learned weights are the sentence in each
    # state, and that the pairs of a count are those of the causes for each task.
    text_of = "No check here shows that the learned weights are the sentence in each state"
    assert text_of in flat and "Its answers must be the same" not in flat
    assert "for a task whose rules are all causes, the table of enough answers is" not in flat
    assert "several causes can keep two candidates apart that no cause has both" in flat
    assert "so it must be in the answer" not in flat
    assert "knows that it is in the answer" not in flat
    # What `../never_both` counted for the plain Sudoku: the pairs by chance of one draw.
    lines = (PAIRS / "logs" / "sudoku_0.log").read_text().splitlines()[2:]
    chance = {
        line["count"]: line["other"] for line in map(json.loads, lines) if "count" in line
    }
    assert chance[1000] == 1 and all(chance[count] == 0 for count in chance if count >= 2000)
    text_of = "`../never_both` counted one draw: 1 such pair with 1,000 answers, and none from"
    assert f"{text_of} 2,000 on." in flat
    # Which code the runs had.
    text_of = "each run ran again: the four trainings of the small size on the processor, the two"
    text_of = f"{text_of} of the full size on the same graphics card as before, and the two counts"
    assert f"{text_of} of the puzzles." in flat and len(RUNS) == 6 and len(OVERLAPS) == 2
    assert "Each training gives the lines of its first run but for the seconds." in flat
    assert "did not run again" not in flat
    assert not [line for line in text.splitlines() if len(line) > 100 and not line.startswith("|")]
    assert "@@" not in text


def test_the_part_of_the_main_text():
    flat = " ".join((REPO_DIR / "README.md").read_text().split())
    for name in SMALL_COUNTS:
        chains, runs = read_run(name)
        assert all(line["exact"] and line["trainings"] == 1 for line in chains.values())
        assert runs["learned"]["answer"] == runs["puzzles"] == 2000
    for name in FULL_COUNTS:
        chains, runs = read_run(name)
        assert all(line["exact"] for line in chains.values())
        assert runs["learned"]["answer"] == runs["puzzles"] == 500
        assert chains["writes"]["together"]["answers"] == 8000
        assert not chains["writes"]["reference_rule"]
    assert all(read_overlap(name)["answers_seen"] == 0 for name in OVERLAPS)
    text_of = "**The small size:** 3 of 3 trainings give an exact model, each chain with its"
    text_of = f"{text_of} first training, and the learned model gives the answer of 2,000 of"
    assert f"{text_of} 2,000 puzzles." in flat
    text_of = "**The full size:** 2 of 2 trainings give an exact model, from 2,000 puzzles with"
    text_of = f"{text_of} their answers and 6,000 answers more for the count. The learned model"
    text_of = f"{text_of} gives the answer of 500 of 500 puzzles with as few clues as the search"
    assert f"{text_of} finds, none of them a puzzle of its lesson, with each seed." in flat
    text_of = "The answers of the puzzles of the runs are the same. No check shows that the"
    assert f"{text_of} learned weights are the sentence in each state." in flat
    text_of = "Seven tests read the logs, the notes or the text of `experiments/removal_rule/`."
    assert text_of in flat
