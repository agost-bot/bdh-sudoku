"""Tests of the experiment `experiments/targets_at_once`: the task `king`, the arguments
`marks` and `forced` of the training script of `experiments/never_both`, and a model with
blocks that learned from the marks of the states and from the count of the forced
candidates."""

import importlib
import itertools
import json
import re
import sys

import numpy as np
import pytest
from test_removal_rule import SHORT, SIZE, no_teacher, run

from bdh_sudoku.backtracking import answers, inner, sentences, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "targets_at_once"
PAIRS = REPO_DIR / "experiments" / "never_both"
POOL = REPO_DIR / "experiments" / "spare_places"
OTHER = REPO_DIR / "experiments" / "other_regions"
SCRIPTS = ("regions", "layouts", "train", "pool", "fit", "tasks", "measure", "learn")
SCRIPTS = (*SCRIPTS, "removal_count", "stop_count")


@pytest.fixture(scope="module")
def scripts():
    """The scripts of `experiments/never_both`, those of `experiments/other_regions` and
    of `experiments/spare_places`, which they read, and the counts of this experiment, as
    modules. They import each other by their names, so the four folders are on the path
    while the tests of this file run. A module that another test loaded with one of these
    names is set aside, and it comes back at the end."""
    kept = {name: sys.modules.pop(name) for name in SCRIPTS if name in sys.modules}
    folders = [str(PAIRS), str(POOL), str(OTHER), str(FOLDER)]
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


# The task.


def test_the_task_king(scripts):
    """The pairs of the task `king` are one digit in two cells that touch at a corner. A
    puzzle of the task has one answer with the rule, and the rule is needed for that."""
    tasks, regions = scripts["tasks"], scripts["regions"]
    pairs = tasks.king(9)
    # 8 rows have a row below, a cell has a step to each side but at the two edges, and
    # there are 9 digits. Each pair is there once.
    assert len(pairs) == len(set(pairs)) == 2 * 8 * 8 * 9 and pairs == sorted(pairs)
    cells = set()
    for first, second in pairs:
        assert first < second and first % 9 == second % 9
        (row, column), (below, beside) = divmod(first // 9, 9), divmod(second // 9, 9)
        assert below - row == 1 and abs(beside - column) == 1
        cells.add((first // 9, second // 9))
    assert len(cells) == 2 * 8 * 8
    # The first cell touches one cell at a corner, and a cell in the middle four.
    assert [pair for pair in pairs if pair[0] == 0] == [(0, 90)]
    middle = 4 * 9 + 4
    touched = {b // 9 for a, b in pairs if a // 9 == middle} | {
        a // 9 for a, b in pairs if b // 9 == middle
    }
    assert touched == {middle - 10, middle - 8, middle + 8, middle + 10}
    # 8 of the 128 pairs of cells are in each box: the rules of Sudoku keep their equal
    # digits apart already. The others are the 504 pairs that no rule of Sudoku has.
    boxes = regions.boxes(9)
    box_of = {cell: number for number, box in enumerate(boxes) for cell in box}
    outside = [pair for pair in pairs if box_of[pair[0] // 9] != box_of[pair[1] // 9]]
    assert len(outside) == (128 - 9 * 8) * 9 == 504
    assert tasks.PAIRS["king"] is tasks.king
    assert sorted(tasks.NUMBERS.values()) == list(range(5)) and tasks.NUMBERS["king"] == 4
    assert set(tasks.NUMBERS) == set(tasks.PAIRS)
    # The small grid has no answer with the rule, and the full grid has.
    assert len(tasks.king(4)) == 2 * 3 * 3 * 4
    assert not tasks.has_answer(regions.boxes(4), "king")
    assert tasks.has_answer(boxes, "king")
    quiz, solved = tasks.puzzles(boxes, "king", 6, 3, "comparison", 0.0, 0.0)
    assert all(regions.fits(solved, boxes)) and len({grid.tobytes() for grid in solved}) == 6
    assert tasks.broken(solved, pairs, 9).tolist() == [0] * 6
    assert [tasks.solutions(puzzle, boxes, pairs) for puzzle in quiz] == [1] * 6
    # With as few clues as the search finds, a puzzle has more grids without the rule.
    assert [tasks.solutions(puzzle, boxes, []) for puzzle in quiz] == [2] * 6
    # A grid of the plain Sudoku has pairs of the task, as a rule.
    _, others = tasks.puzzles(boxes, "sudoku", 6, 3, "training", 1.0, 1.0)
    assert (tasks.broken(others, pairs, 9) > 0).all()


# The script.


def test_the_arguments_marks_and_forced_of_the_script(scripts, model, monkeypatch, capsys):
    """With `marks` and `forced`, the script gives a training a record with the marks of
    the states and with the count of the forced candidates, and the chain `naked` with the
    cells as its sites. The lines have the facts of both."""
    train, learn = scripts["train"], scripts["learn"]
    calls = []

    def made_up(size, given, tasks_of, chains, **options):
        record = options["problems"]["sudoku"]
        calls.append((record, chains["sudoku"]))
        learned, facts = {}, []
        for chain in chains["sudoku"]:
            for name in (*chain.inner, *chain.taught):
                table = trained.hand(given, "sudoku", trained.block_of("sudoku", name))
                learned["sudoku", name] = table
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5, "exact": True}
            fact |= {"sites": {"writes": 4, "conflict": 64, "naked": 16}[chain.name]}
            fact |= {"made": 320} if chain.name == "conflict" and record.marks else {}
            told = {"causes": 64, "known": True, "check": {"answers": 6}}
            if record.marks:
                told |= {"marked": 12}
                told["check"] |= {"marked": 5}
            if record.forced:
                told |= {"forced": {"places": 16, "states": 256, "on": 64, "answers": 30}}
                told["check"] |= {"forced": {"places": 16, "states": 256, "on": 64, "answers": 6}}
            facts.append(fact | {"answers": told})
        return learned, facts

    monkeypatch.setattr(inner, "train", made_up)
    arguments = ("size=small", "task=sudoku", "seeds=2", "lesson=30", "random=7", "few=5")
    arguments = (*arguments, "workers=1")
    text = "small size, task sudoku, {'random': 7, 'few': 5}, device cpu, lesson 30"
    text = f"{text}, compare 0, share 0.3, chains writes,conflict,naked"
    lines = run(learn, monkeypatch, capsys, *arguments, "marks=1", "forced=1")
    assert lines[0] == f"{text}, marks 1, forced 1"
    writes, conflict, naked = (json.loads(line) for line in lines[1:])
    ((record, chains),) = calls
    assert record.marks is True and record.forced is True and record.alone is True
    assert record.teacher is False and record.together is None
    # The two other chains are those of the script, and `naked` has the cells as sites.
    assert chains == (train.CHAINS["writes"], train.CHAINS["conflict"], inner.PLACE_NAKED)
    assert inner.PLACE_NAKED.sites == "places" and train.CHAINS["naked"].sites == "one"
    assert (writes["sites"], conflict["sites"], naked["sites"]) == (4, 64, 16)
    # The marked states of the lesson and of its test, on the line of the chain that
    # learns `sound`, and the count on the line of the chain that learns `naked`.
    assert conflict["marked"] == [12, 5] and conflict["made"] == 320
    count = {"places": 16, "states": 256, "on": 64, "answers": 30}
    assert naked["count"] == count | {"check": count | {"answers": 6}}
    assert "marked" not in writes and "marked" not in naked and "made" not in naked
    assert "count" not in writes and "count" not in conflict
    # With the count of the pairs too, the head has the three, in this order.
    calls.clear()
    head = run(learn, monkeypatch, capsys, *arguments, "forced=1", "together=9", "marks=1")[0]
    assert head == f"{text}, together 9, marks 1, forced 1"
    ((record, _),) = calls
    assert record.marks and record.forced and record.together(SIZE, 2).shape == (9, 16)
    head = run(learn, monkeypatch, capsys, *arguments, "marks=1", "forced=1", "spread=0")[0]
    assert head == f"{text}, marks 1, forced 1"
    # One of the two alone.
    calls.clear()
    lines = run(learn, monkeypatch, capsys, *arguments, "marks=1")
    assert lines[0] == f"{text}, marks 1"
    ((record, chains),) = calls
    assert record.marks is True and record.forced is False
    assert chains[2] is train.CHAINS["naked"]
    lines = [json.loads(line) for line in lines[1:]]
    assert lines[1]["marked"] == [12, 5] and all("count" not in line for line in lines)
    calls.clear()
    lines = run(learn, monkeypatch, capsys, *arguments, "forced=1", "chains=naked")
    assert lines[0] == f"{text.replace('writes,conflict,naked', 'naked')}, forced 1"
    ((record, chains),) = calls
    assert record.marks is False and record.forced is True
    assert chains == (inner.PLACE_NAKED,)
    (line,) = (json.loads(line) for line in lines[1:])
    assert line["count"]["check"]["answers"] == 6 and "marked" not in line
    # Without the arguments, the record, the chains, the head and the lines are as before.
    calls.clear()
    lines = run(learn, monkeypatch, capsys, *arguments)
    assert lines[0] == text
    ((record, chains),) = calls
    assert record.marks is False and record.forced is False
    assert chains == tuple(train.CHAINS[name] for name in ("writes", "conflict", "naked"))
    for line in map(json.loads, lines[1:]):
        assert not {"marked", "count", "made", "sites"} & set(line)
    assert run(learn, monkeypatch, capsys, *arguments, "marks=0", "forced=0") == lines
    # The errors of the arguments, before any training.
    calls.clear()
    for given, reason in (
        (("marks=2",), "The argument `marks` is 0 or 1."),
        (("forced=yes",), "The argument `forced` is 0 or 1."),
        (("marks=1", "chains=writes,naked"), "The argument `marks` needs the chain `conflict`"),
        (("forced=1", "chains=writes,conflict"), "The argument `forced` needs the chain `naked`"),
    ):
        with pytest.raises(SystemExit) as error:
            run(learn, monkeypatch, capsys, *arguments, *given)
        assert reason in str(error.value)
    assert calls == []


def test_the_record_of_a_task_with_marks_and_the_count(scripts):
    """`problems_of` gives the two settings to the record of a lesson, and nothing else
    of the record changes with them."""
    learn, regions = scripts["learn"], scripts["regions"]
    boxes = regions.boxes(4)
    plain = learn.problems_of("sudoku", boxes)
    assert (plain.marks, plain.forced, plain.alone, plain.teacher) == (False, False, True, False)
    both = learn.problems_of("sudoku", boxes, 1, 0, True, True)
    assert (both.marks, both.forced, both.alone, both.teacher) == (True, True, True, False)
    assert both.together is None and both.find is plain.find and both.misfits is plain.misfits
    only = learn.problems_of("sudoku", boxes, marks=True)
    assert (only.marks, only.forced) == (True, False)
    only = learn.problems_of("sudoku", boxes, forced=True)
    assert (only.marks, only.forced) == (False, True)
    # The puzzles of a lesson do not depend on the two settings.
    for kind in ("draw", "fresh"):
        first, second = getattr(plain, kind)(5, SIZE, 3), getattr(both, kind)(5, SIZE, 3)
        assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_a_model_with_the_blocks_of_the_marks_and_of_the_count(scripts, model, monkeypatch):
    """The chains `conflict` and `naked` trained on the processor in one call, with the
    three new targets of the lesson and with no teacher: `sound` from the marks of the
    states, `naked` from the count of the forced candidates, and the table of the pairs
    that are never together. Both are solved, and the model with their learned blocks
    finds the answer of each puzzle, as the hand-written model does."""
    tasks, regions, train = scripts["tasks"], scripts["regions"], scripts["train"]
    learn, measure = scripts["learn"], scripts["measure"]
    for name in ("teacher", "_cause_sites", "states_of"):
        monkeypatch.setattr(inner, name, no_teacher)
    for name in ("sudoku_roles", "sudoku_steps", "search_states", "roles_of"):
        monkeypatch.setattr(trained, name, no_teacher)
    boxes = regions.boxes(4)
    chains = (train.CHAINS["conflict"], inner.PLACE_NAKED)
    given = {"sudoku": learn.problems_of("sudoku", boxes, 1, 400, True, True)}
    learned, facts = inner.train(
        SIZE, model, ("sudoku",), {"sudoku": chains}, problems=given, spare=4, seed=0, **SHORT
    )
    conflict, naked = facts
    assert (conflict["chain"], naked["chain"]) == ("conflict", "naked")
    for fact in facts:
        assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
        assert fact["answers"]["causes"] == 64 and fact["answers"]["known"] is True
        assert not [name for name in fact if name.startswith("teacher")]
        # The three counts of the lesson are in the facts of each chain.
        assert fact["answers"]["together"]["answers"] == 700
        assert fact["answers"]["check"]["together"] == 0
        assert fact["answers"]["marked"] > 0 and fact["answers"]["check"]["marked"] > 0
        assert fact["answers"]["forced"]["places"] == 16
    # The chain `conflict` has the states with a mark, and those of one cause alone. The
    # chain `naked` has the 16 subsets of each of the 16 cells, and nothing more.
    assert conflict["examples"] == conflict["answers"]["marked"] and conflict["made"] == 320
    assert conflict["sites"] == 64
    assert (naked["examples"], naked["test_examples"], naked["sites"]) == (256, 256, 16)
    assert naked["answers"]["forced"]["on"] == 64
    names = sorted(name for _, name in learned)
    assert names == ["empty_cell", "naked", "no_place", "sound"]
    wired = inner.wire(model, learned, SIZE)
    for chain in chains:
        assert train.rule_of(wired, chain) == train.rule_of(model, chain)
    quiz, solved = tasks.puzzles(boxes, "sudoku", 60, 1000, "comparison", 0.0, 0.0)
    before, kept = measure.runs_of(model, quiz, solved, [], boxes, 2)
    after, _ = measure.runs_of(wired, quiz, solved, [], boxes, 2, kept)
    assert (before["stopped"], before["answer"], before["wrong"]) == (60, 60, 0)
    assert (after["stopped"], after["answer"], after["wrong"]) == (60, 60, 0)
    assert after["same_run"] == 60 and before["guesses"] == 0
    # These 60 plain puzzles need no guess. Some puzzles of the task `corners` have more
    # than one grid for the rules of Sudoku: the models guess there and take a guess back,
    # and each run of the model with the learned blocks ends as the run of the hand-written
    # model does.
    pairs = tasks.corners(4)
    quiz, solved = tasks.puzzles(boxes, "corners", 60, 1000, "comparison", 0.0, 0.0)
    before, kept = measure.runs_of(model, quiz, solved, pairs, boxes, 2)
    after, _ = measure.runs_of(wired, quiz, solved, pairs, boxes, 2, kept)
    assert before["guesses"] > 0 and int(kept.pops.sum()) > 0 and before["wrong"] > 0
    assert after == before | {"same_run": 60}
    # Clues with no grid: the first row has two digits and the first column the two
    # others, so the first cell has no digit left. The learned block `sound` ends each
    # run as the hand-written one does: with no grid, and with no guess.
    dead = np.zeros((24, 16), dtype=np.int64)
    for number, digits in enumerate(itertools.permutations(range(1, 5))):
        dead[number, [2, 3, 8, 12]] = digits
    _, hand = train.runs(model, dead, boxes, 2)
    line, mine = train.runs(wired, dead, boxes, 2, hand)
    assert hand.failed.all() and mine.failed.all() and not mine.done.any()
    assert (line["stopped"], line["right"], line["same_run"]) == (24, 0, 24)
    assert line["guesses"] == 0


# The count for the sentence that is left.


def test_the_candidates_that_the_answers_rule_out(scripts):
    """A candidate is ruled out in a state if it is alive, an answer of the table is
    inside the state, and no answer inside has the candidate."""
    ruled_out = scripts["removal_count"].ruled_out
    # Three answers with two candidates each, of four candidates.
    used = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=bool)
    states = np.array(
        [
            [1, 1, 1, 1],  # Each answer is inside, and each candidate is in one.
            [1, 1, 1, 0],  # The two first answers are inside: they have each candidate left.
            [1, 0, 1, 1],  # The second answer alone is inside, and it does not have the last.
            [0, 1, 1, 1],  # The third answer alone is inside, and it does not have the third.
            [0, 0, 1, 1],  # No answer is inside: nothing is ruled out.
            [0, 0, 0, 0],
        ],
        dtype=bool,
    )
    wanted = np.zeros((6, 4), dtype=bool)
    wanted[2, 3] = wanted[3, 2] = True
    assert np.array_equal(ruled_out(states, used), wanted)
    # The states are counted some at a time, which changes no number.
    for part in (1, 2, 5, 100):
        assert np.array_equal(ruled_out(states, used, part), wanted)
    # Numbers in the place of truth values, and a table with no answer.
    assert np.array_equal(ruled_out(states.astype(np.float32), used.astype(np.int64)), wanted)
    assert not ruled_out(states, used[:0]).any()
    # No candidate is both forced and ruled out, and a candidate that is not alive is
    # neither. With one answer inside, each candidate left is one of the two.
    forced = sentences.forced(states, used)
    assert not (forced & wanted).any() and not (wanted & ~states).any()
    assert np.array_equal((forced | wanted)[2:4], states[2:4])


def test_the_count_against_the_sentence_at_the_small_size(scripts, monkeypatch, capsys):
    """In the states of one cause of the small Sudoku, the count rules out what the
    sentence removes, and more in 128 states: a digit with two places left in a row or a
    column, both in one box, or in a box, both in one row or one column. Each has two
    candidates more: that digit in the two other cells of the box or of the line."""
    removal, tasks, regions = scripts["removal_count"], scripts["tasks"], scripts["regions"]
    boxes = regions.boxes(4)
    grids = np.unique(tasks.puzzles(boxes, "sudoku", 3000, 0, "count", 1.0, 1.0)[1], axis=0)
    assert len(grids) == 288
    used = answers.one_hot(grids, 4).reshape(288, -1).astype(bool)
    never = answers.never_together(grids, 2)
    causes = answers.known_causes(2)
    lines = removal.lines_of(causes, used, never, 2)
    # The parts of a cause of 4 candidates: 1, 4, 6, 4 and 1 of them, for 64 causes.
    assert [line["part"] for line in lines] == [0, 1, 2, 3, 4, "all"]
    assert [line["states"] for line in lines] == [64, 256, 384, 256, 64, 1024]
    # 16 causes of each kind. A row or a column of a digit has 2 pairs of places in one
    # box, and a box of a digit has 2 pairs in one row and 2 in one column.
    more = 16 * 2 + 16 * 2 + 16 * 4
    assert [line["more"] for line in lines] == [0, 0, more, 0, 0, more]
    assert [line["candidates_more"] for line in lines] == [0, 0, 2 * more, 0, 0, 2 * more]
    assert all(line["other"] == 0 for line in lines)
    assert all(line["same"] + line["more"] == line["states"] for line in lines)
    assert lines[-1]["causes"] == 64 and lines[-1]["answers"] == 288
    # No cell is among them: the count says of a cell what the sentence says.
    assert lines[-1]["kinds"] == {"place": 0, "other": more}
    # One such state: the digit 1 has the two first cells of the first row left. The
    # sentence removes nothing, and the count rules the digit out in the two cells below.
    states = np.ones((1, 64), dtype=bool)
    states[0, [8, 12]] = False
    empty = np.zeros_like(states)
    said = answers.cause_roles(states, empty, empty, causes, 2, never=never, sound=False)
    assert not said["causes"].any()
    assert np.flatnonzero(removal.ruled_out(states, used)).tolist() == [16, 20]
    # With too few answers the two differ more, and in both directions. The 40 first
    # answers in the order of their digits have the same first digits, and 13 candidates
    # are in none of them. With such a candidate as the one left of a cause, no answer is
    # inside the state: the count rules out nothing, and the sentence removes what is
    # never together with the candidate, which is each other candidate. The candidate has
    # 4 causes.
    few = removal.lines_of(causes, used[:40], answers.never_together(grids[:40], 2), 2)
    absent = int((~used[:40].any(axis=0)).sum())
    assert absent == 13 and few[-1]["other"] == few[1]["other"] == 4 * absent
    assert few[-1]["more"] > more and few[-1]["answers"] == 40
    assert few[-1]["same"] + few[-1]["more"] + few[-1]["other"] == 1024
    # The script, with the answers of a lesson and of its count.
    given = ("size=small", "task=sudoku", "seed=3", "together=2000", "workers=1")
    head, *printed = run(removal, monkeypatch, capsys, *given)
    assert head == "small size, task sudoku, seed 3, lesson 2000, together 2000"
    printed = [json.loads(line) for line in printed]
    assert printed[-1].pop("seconds") >= 0 and printed == lines
    # The answers of the count are in the count of the script: a lesson of 100 puzzles has
    # 88 different answers, and with the 2,000 answers more the script counts 287.
    for more_answers, different in (("together=0", 88), ("together=2000", 287)):
        given = ("size=small", "task=sudoku", "seed=3", "lesson=100", more_answers, "workers=1")
        _, *printed = run(removal, monkeypatch, capsys, *given)
        assert json.loads(printed[-1])["answers"] == different
    for wrong, reason in (
        (("size=large",), "The argument `size` is small or full."),
        (("size=small", "task=queen"), "There is no task `queen`."),
        (("size=small", "task=king"), "The task `king` has no answer at the small size."),
        (("size=small", "seeds=3"), "The script has no argument `seeds`."),
        (("size=small", "together=-1"), "The arguments `seed` and `together` are 0 or more."),
        (("size=small", "lesson=0"), "The arguments `lesson` and `workers` are 1 or more."),
        (("size=small", "size=full"), "The argument `size` is there twice."),
    ):
        with pytest.raises(SystemExit) as error:
            run(removal, monkeypatch, capsys, "workers=1", *wrong)
        assert reason in str(error.value)


def test_the_rule_that_stops_the_draw_of_the_answers(scripts, monkeypatch, capsys):
    """The rule of `stop_count.py` stops the draw when the answers are `times` times the
    answers at the last change of the table of the pairs. An order that has a pair late
    stops with that pair by chance, and a larger `times` does not stop there."""
    stop, tasks, regions = scripts["stop_count"], scripts["tasks"], scripts["regions"]
    # Made-up answers with two of four candidates: the candidates 0 and 1, 2 and 3, 0 and 2.
    first, second, third = [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]
    table = stop.together([first, second])
    assert table.tolist() == [
        [True, True, False, False], [True, True, False, False],
        [False, False, True, True], [False, False, True, True],
    ]
    # The third answer comes as the seventh one. The table changes at the answers 1, 2
    # and 7. With `times` 2 the draw stops at 4 answers, and with 3 at 6: one pair is
    # there by chance. With 4, the stop would be at 8 answers, and the change at the
    # answer 7 moves it to 28: no stop.
    late = [first, second, first, first, first, first, third, first]
    assert stop.stops_of(late, (2, 3, 4), 1) == ({2: (4, 1), 3: (6, 1), 4: (None, None)}, 7)
    # The third answer comes as the third one: the last change. No pair is left.
    early = [first, second, third, first, first, first, first, first]
    assert stop.stops_of(early, (2, 3), 1) == ({2: (6, 0), 3: (None, None)}, 3)
    # A stop at the last answer is no stop: the table there is the table of all answers.
    assert stop.stops_of(early[:6], (2,), 1) == ({2: (None, None)}, 3)
    assert stop.stops_of(early[:7], (2,), 1) == ({2: (6, 0)}, 3)
    # The rule looks at the table after each `step` answers: with a step of 4, the last
    # change of the late order is at 8 answers.
    assert stop.stops_of(late + [first] * 9, (2,), 4) == ({2: (16, 0)}, 8)
    # The pairs that are left are pairs of two different candidates. With the answers 0
    # and 1, 0 and 1, 2 and 3, the rule stops at 2 answers with `times` 2, and the one
    # pair of the candidates 2 and 3 is left: the two candidates that no answer has yet
    # are no pairs with themselves.
    assert stop.stops_of([first, first, second], (2,), 1) == ({2: (2, 1)}, 3)
    # The last look comes after the last answer, also after fewer than `step` answers:
    # `last` is then the number of all the answers, and no multiple of `step`.
    assert stop.stops_of([first, first, second], (2,), 2) == ({2: (None, None)}, 3)
    # `last` is the number of answers at the look that finds the change, and not the
    # number of the answer with the new pair: the third answer of five, with a step of 5.
    assert stop.stops_of([first, first, second, first, first, first], (2,), 5)[1] == 5
    # The middle of an even number of stops can have a half.
    assert stop.middle([126, 247]) == 186.5 and stop.middle([378, 741]) == 559.5
    assert stop.middle([100, 150]) == 125 and isinstance(stop.middle([100, 150]), int)
    assert stop.middle([50, 100, 400]) == 100 and isinstance(stop.middle([50, 100, 400]), int)
    # The lines of the script for answers of the task `corners` of the small size.
    boxes = regions.boxes(4)
    grids = tasks.puzzles(boxes, "corners", 600, 0, "count", 1.0, 1.0)[1]
    causes, pairs = regions.rules(boxes), tasks.corners(4)
    lines = stop.lines_of(grids, causes, pairs, 4, 5, 10, 0)
    never = answers.never_together(grids, 2)
    # The rule of the task has 4 pairs, and 4 more follow from it and the rules of Sudoku.
    used = answers.one_hot(grids, 4).reshape(600, -1)
    in_order, last = stop.stops_of(used, stop.TIMES, 10)
    spread = lines[0].pop("last_orders")
    assert len(pairs) == 4 and lines[0] == {
        "answers": 600, "different": len(np.unique(grids, axis=0)),
        "pairs": int(never.sum()) // 2, "outside": 8, "task": 4, "last": last, "orders": 5,
    }
    # The table of these answers is right from the answer `last` on, in their order.
    assert 0 < last < 600 and last % 10 == 0
    assert int(answers.never_together(grids[:last], 2).sum()) // 2 == 328
    assert int(answers.never_together(grids[: last - 10], 2).sum()) // 2 > 328
    assert spread == sorted(spread) and 0 < spread[0] < spread[2] < 600
    # A candidate that no answer has is in no pair with itself: the count of the pairs is
    # that of `answers.never_together`. Three answers have 48 of the 64 candidates at most.
    few = stop.lines_of(grids[:3], causes, pairs, 4, 0, 1, 0)[0]
    assert few["pairs"] == int(answers.never_together(grids[:3], 2).sum()) // 2 > 328
    # The 600 answers are 192 of the 216 answers of the task, and their table is right.
    assert lines[0]["pairs"] == 328 and lines[0]["different"] == 192
    assert stop.TIMES == (2, 3, 4, 8) and [line["times"] for line in lines[1:]] == [2, 3, 4, 8]
    for line in lines[1:]:
        assert (line["stop"], line["left"]) == in_order[line["times"]]
        assert 0 <= line["stops"] <= 5
        if line["stops"]:
            assert line["least"] <= line["median"] <= line["most"] < 600
            assert line["least"] % 10 == 0 and line["wrong"] <= line["stops"]
            assert (line["wrong"] > 0) == (line["most_left"] > 0)
        else:
            assert set(line) == {"times", "stop", "left", "stops"}
    # The orders are other orders: for a rule, their stops are not all the same.
    assert any(line["stops"] and line["least"] < line["most"] for line in lines[1:])
    # A larger `times` stops later, and so with fewer pairs by chance or as many.
    stops = [line["stop"] for line in lines[1:] if line["stop"] is not None]
    assert stops == sorted(stops) and len(stops) >= 2
    # The script.
    given = ("size=small", "task=corners", "seed=0", "answers=600", "orders=5", "step=10")
    head, *printed = run(stop, monkeypatch, capsys, *given, "workers=1")
    assert head == "small size, task corners, seed 0, answers 600, orders 5, step 10"
    printed = [json.loads(line) for line in printed]
    assert printed[0].pop("draw_seconds") >= 0 and printed[-1].pop("seconds") >= 0
    assert printed == [lines[0] | {"last_orders": spread}, *lines[1:]]
    # With no random order, the first line has no `last_orders`, and no rule has a stop
    # of an order.
    none = stop.lines_of(grids, causes, pairs, 4, 0, 10, 0)
    assert none[0] == lines[0] | {"orders": 0}
    assert none[1:] == [
        {key: line[key] for key in ("times", "stop", "left")} | {"stops": 0}
        for line in lines[1:]
    ]
    for wrong, reason in (
        (("size=large",), "The argument `size` is small or full."),
        (("size=small", "task=queen"), "There is no task `queen`."),
        (("size=small", "task=king"), "The task `king` has no answer at the small size."),
        (("size=small", "seeds=3"), "There is no argument `seeds`."),
        (("size=small", "orders=-1"), "The argument `orders` is a whole number of 0 or more."),
        (("size=small", "step=0"), "The argument `step` is 1 or more."),
        (("size=small", "size=full"), "The argument `size` is there twice."),
        (("size",), "The argument `size` is not key=value."),
    ):
        with pytest.raises(SystemExit) as error:
            run(stop, monkeypatch, capsys, "workers=1", *wrong)
        assert reason in str(error.value)


def test_the_states_that_two_seeds_share():
    """The test of a lesson of Sudoku draws its states with the seed 5 more
    (`inner._answer_lesson`), and the states with few candidates need no puzzle: they come
    in parts of 50,000, each from its own random numbers. So the first 100,000 of the
    120,000 such states of the test of a seed are the first 100,000 of the lesson of the
    seed 5 more, state for state: one draw. The last 20,000 are another draw: they are
    not the next 20,000 of that lesson. The test does not say that none of them is a
    state of that lesson: two draws of states with few candidates can have a state in
    common. The text of the experiment says this of the seeds 200 and 205. The lessons
    here have the small size, and the numbers of the states with few candidates of a run
    of the full size: 600,000 for a lesson, of which a test has one for each five."""
    size, few = inner.SMALL_SIZES, 600_000
    test = inner._answer_lesson(size, 300, 30, few, 3)["fresh"]["cand"]
    lesson = inner._answer_lesson(size, 300, 30, few, 3 + 5)["roles"]["cand"]
    # The random states come first: 30 of the lesson and 6 of its test.
    assert len(test) == 6 + 120_000 and len(lesson) == 30 + few
    assert np.array_equal(test[6:100_006], lesson[30:100_030])
    assert not np.array_equal(test[100_006:], lesson[100_030:120_030])
    assert not np.array_equal(test[:6], lesson[:6])
    near = inner._answer_lesson(size, 300, 30, few, 3 + 4)["roles"]["cand"]
    assert not np.array_equal(test[6:50_006], near[30:50_030])


def test_no_code_of_a_training_names_the_task_king():
    """The text says that the code of the trainings got nothing for the task `king`: no
    file of `src/` and no line of the training script has the word. The task is in
    `tasks.py`, which the script reads by the name of its argument."""
    word = re.compile(r"\bking\b", re.IGNORECASE)
    files = sorted((REPO_DIR / "src").rglob("*.py"))
    assert len(files) > 20
    assert not [path.name for path in files if word.search(path.read_text())]
    assert not word.search((PAIRS / "learn.py").read_text())
    assert len(word.findall((PAIRS / "tasks.py").read_text())) > 3
