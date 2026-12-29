"""Tests of the count of the candidates that are ruled out (`sentences.ruled_out`), of its
sum over the causes of a state (`sentences.ruled_times`), of the lesson of Sudoku with this
sum as the target of the removal (`inner.Problems.ruled`), and of the arguments `ruled` and
`pool` of the training script of `experiments/never_both`."""

import dataclasses
import importlib
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from test_forced_count import cells_of, error_of, table_of
from test_removal_rule import SIZE, run
from test_targets_at_once import scripts  # noqa: F401

from bdh_sudoku.backtracking import answers, inner, sentences, shared, trained

ORDER, SIDE, WIDTH = 2, 4, 64
# A record with the count has no teacher: the teacher gives another sum.
RECORD = dataclasses.replace(inner.PROBLEMS["sudoku"], ruled=True, teacher=False)
FOLDER = Path(__file__).resolve().parent.parent / "experiments" / "removal_from_count"


@pytest.fixture(scope="module")
def harder(scripts):  # noqa: F811
    """The script `harder.py` of the experiment, as a module. It imports the training
    script by its name, so it is loaded while the folders of `scripts` are on the path."""
    kept = sys.modules.pop("harder", None)
    sys.path.insert(0, str(FOLDER))
    try:
        yield importlib.import_module("harder")
    finally:
        sys.path.remove(str(FOLDER))
        sys.modules.pop("harder", None)
        if kept is not None:
            sys.modules["harder"] = kept


@pytest.fixture(scope="module")
def settings(scripts):  # noqa: F811
    """The script `cost_and_steps.py` of the experiment, as a module, loaded as `harder`."""
    kept = sys.modules.pop("cost_and_steps", None)
    sys.path.insert(0, str(FOLDER))
    try:
        yield importlib.import_module("cost_and_steps")
    finally:
        sys.path.remove(str(FOLDER))
        sys.modules.pop("cost_and_steps", None)
        if kept is not None:
            sys.modules["cost_and_steps"] = kept


@pytest.fixture(scope="module")
def model():
    """The small model with the hand-written weights."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)


@pytest.fixture(scope="module")
def every():
    """Each answer of the Sudoku of 16 cells: the 288 grids."""
    rows = list(itertools.permutations(range(1, SIDE + 1)))

    def fits(grid):
        columns = all(len({line[column] for line in grid}) == SIDE for column in range(SIDE))
        boxes = all(
            len({grid[row][column] for row in (top, top + 1) for column in (left, left + 1)})
            == SIDE
            for top in (0, 2)
            for left in (0, 2)
        )
        return columns and boxes

    grids = [np.array(grid).reshape(-1) for grid in itertools.product(rows, repeat=SIDE)]
    grids = np.array([grid for grid in grids if fits(grid.reshape(SIDE, SIDE))])
    assert grids.shape == (288, 16)
    return grids


def number(row, column, digit):
    """Return the number of the candidate of a digit (1 to 4) in a cell."""
    return (row * SIDE + column) * SIDE + digit - 1


def no_sentence(*given, **named):
    raise AssertionError("A lesson of the count read a sentence.")


def said_of(states, recall, decide, grids):
    """Return the candidates that the two sentences remove in some states, and the largest
    number of times that they remove one (`answers.cause_roles` with the table)."""
    found = answers.known_causes(ORDER)
    never = answers.never_together(grids, ORDER)
    times = answers.cause_roles(states, recall, decide, found, ORDER, never=never, sound=False)
    return (times["causes"] > 0) & (np.asarray(states) > 0), int(times["causes"].max())


# The count.


def test_the_count_in_states_of_the_small_sudoku(every, monkeypatch):
    """The count rules out what no answer inside a state has. In a state with one place
    left for a digit in a row, it removes what the two sentences remove. With two places
    left in one box, the sentences remove nothing, and the count removes the digit from
    the two other cells of the box."""
    used = table_of(every, SIDE)
    full = np.ones(WIDTH, dtype=bool)
    none = np.zeros((1, WIDTH), dtype=bool)
    # The digit 1 has two places left in the first row, both in the first box.
    two = full.copy()
    two[[number(0, 2, 1), number(0, 3, 1)]] = False
    out = sentences.ruled_out(two[None], used)[0]
    assert np.flatnonzero(out).tolist() == [number(1, 0, 1), number(1, 1, 1)]
    said, _ = said_of(two[None], none, none, every)
    assert not said.any()
    inside = ~(used & ~two).any(axis=1)
    assert int(inside.sum()) == 144 and not used[inside][:, out].any()
    # One place left: the three other digits of the cell, and the digit in the three other
    # cells of the column and in the other cell of the box.
    one = two.copy()
    one[number(0, 1, 1)] = False
    out = sentences.ruled_out(one[None], used)[0]
    wanted = [number(0, 0, digit) for digit in (2, 3, 4)]
    wanted += [number(row, 0, 1) for row in (1, 2, 3)] + [number(1, 1, 1)]
    assert np.flatnonzero(out).tolist() == sorted(wanted)
    said, most = said_of(one[None], none, none, every)
    assert np.array_equal(said[0], out) and most == 1
    # No place left: no answer is inside, and the count says nothing. Each candidate
    # alive: each answer is inside, and each candidate is in one of them.
    dead = one.copy()
    dead[number(0, 0, 1)] = False
    assert not sentences.ruled_out(np.array([dead, full]), used).any()
    # A candidate that is not alive is not ruled out, and neither is one that each answer
    # inside has.
    assert not (sentences.ruled_out(one[None], used)[0] & ~one).any()
    assert not sentences.ruled_out(one[None], used)[0, number(0, 0, 1)]
    # A written candidate: an answer inside has it. So the count rules out the candidates
    # that are never together with it, as the second sentence does.
    never = answers.never_together(every, ORDER)
    written = np.zeros((1, WIDTH), dtype=bool)
    written[0, number(2, 1, 3)] = True
    out = sentences.ruled_out(full[None], used, written)[0]
    assert np.array_equal(out, never[number(2, 1, 3)]) and int(out.sum()) == 10
    said, most = said_of(full[None], written, none, every)
    assert np.array_equal(said[0], out) and most == 1
    assert np.array_equal(sentences.ruled_out(full[None], used, written.astype(np.int8))[0], out)
    # A written candidate that is not alive leaves no answer inside.
    gone = full.copy()
    gone[number(2, 1, 3)] = False
    assert not sentences.ruled_out(gone[None], used, written).any()
    # With a part of the answers, the count rules out more: a candidate of an answer that
    # the table does not have.
    few = sentences.ruled_out(two[None], used[:20])[0]
    whole = sentences.ruled_out(two[None], used)[0]
    assert (whole <= few).all() and int(few.sum()) > int(whole.sum())
    assert not sentences.ruled_out(two[None], used[:0]).any()
    # The states are counted a part at a time, which changes no number.
    states = np.array([two, one, dead, full])
    marks = np.zeros((4, WIDTH), dtype=bool)
    marks[3, number(2, 1, 3)] = True
    wanted = sentences.ruled_out(states, used, marks)
    for part in (1, 3, 100):
        assert np.array_equal(sentences.ruled_out(states, used, marks, part), wanted)
    # A part can be a whole number of NumPy with few bits: the end of the second part,
    # 64 + 64, is no number of 8 bits, and the count does not leave that part out.
    many, more = np.tile(states, (32, 1)), np.tile(marks, (32, 1))
    wanted = sentences.ruled_out(many, used, more)
    assert wanted[:64].any() and wanted[64:].any()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for part in (np.int8(64), np.uint8(100), np.int16(50)):
            assert np.array_equal(sentences.ruled_out(many, used, more, part), wanted)
    # The errors.
    text = "ValueError: The table of the written candidates has the form (1, 3), and not"
    assert error_of(sentences.ruled_out, states, used, np.zeros((1, 3))) == f"{text} (4, 64)."
    for part in (0, -1, 2.0, True):
        reached = error_of(sentences.ruled_out, states, used, None, part)
        assert reached.startswith("ValueError: A part of the states is a whole number of 1")
    monkeypatch.setattr(sentences, "FORCED_MOST", 288)
    reached = error_of(sentences.ruled_out, states, used)
    text = "ValueError: The count of the candidates that are ruled out is exact for fewer than"
    assert reached == f"{text} 288 answers: the table has 288."


def slow_ruled(alive, used, written):
    """The count as a loop over the states and the answers."""
    out = np.zeros(alive.shape, dtype=bool)
    for state, (some, marks) in enumerate(zip(alive, written, strict=True)):
        inside = [one for one in used if not (one & ~some).any() and not (marks & ~one).any()]
        if inside:
            out[state] = some & ~np.any(inside, axis=0)
    return out


@pytest.mark.parametrize("seed", range(3))
def test_the_count_is_its_loop(seed, every):
    """The count of the tables is the count of a loop, in random states with and without
    written candidates, with a part of the answers."""
    rng = np.random.default_rng(seed)
    used = table_of(every, SIDE)[rng.choice(len(every), 40, replace=False)]
    alive = rng.random((300, WIDTH)) < 0.6
    written = np.zeros((300, WIDTH), dtype=bool)
    # Two states of three have an answer of the table inside, and one of three a written
    # candidate: of that answer, or any candidate.
    chosen = rng.integers(0, len(used), 300)
    alive[::3] |= used[chosen[::3]]
    alive[1::3] |= used[chosen[1::3]]
    for state in range(0, 300, 3):
        written[state, rng.choice(np.flatnonzero(used[chosen[state]]))] = True
    written[2::30, rng.integers(0, WIDTH)] = True
    wanted = slow_ruled(alive, used, written)
    assert np.array_equal(sentences.ruled_out(alive, used, written), wanted)
    assert np.array_equal(sentences.ruled_out(alive, used, written, 7), wanted)
    plain = slow_ruled(alive, used, np.zeros_like(written))
    assert np.array_equal(sentences.ruled_out(alive, used), plain)
    assert wanted.any() and plain.any() and not np.array_equal(wanted, plain)
    assert not wanted[2::3].all(axis=1).any() and (~wanted.any(axis=1)).sum() > 50


def test_the_count_with_no_written_candidate_is_the_count_of_the_earlier_script(
    scripts, every  # noqa: F811
):
    """`experiments/targets_at_once/removal_count.py` has the count with no written
    candidate: in the states of one cause, both give the same table."""
    used = table_of(every, SIDE)[::3]
    states = answers.subset_states(answers.known_causes(ORDER), WIDTH)
    old = scripts["removal_count"].ruled_out(states, used)
    assert np.array_equal(sentences.ruled_out(states, used), old) and old.any()


# The sum of the count over the causes.


def causes_of():
    """The 64 causes of the Sudoku of 16 cells, each a sorted list of 4 candidates."""
    return [sorted(int(k) for k in cause) for cause in answers.known_causes(ORDER)]


def slow_times(alive, causes, used, written, each=False):
    """The sum as a loop: the count of each cause alone, and of each written candidate.
    With `each`, a cause counts once for each of its candidates that is alive."""
    out = np.zeros(alive.shape, dtype=int)
    none = np.zeros((1, WIDTH), dtype=bool)
    for state, (some, marks) in enumerate(zip(alive, written, strict=True)):
        for cause in causes:
            alone = np.ones((1, WIDTH), dtype=bool)
            alone[0, cause] = some[cause]
            times = int(some[cause].sum()) if each else 1
            out[state] += times * slow_ruled(alone, used, none)[0]
        for mark in np.flatnonzero(marks):
            one = np.zeros((1, WIDTH), dtype=bool)
            one[0, mark] = True
            full = np.ones((1, WIDTH), dtype=bool)
            out[state] += marks[mark] * slow_ruled(full, used, one)[0]
    return out


def test_the_sum_of_the_count_in_states_of_the_small_sudoku(every):
    """The number of times that a candidate is ruled out, in three states. With two places
    left for a digit in a row, both in one box, the row rules the digit out of the rest of
    that box, and so does the other box of the two rows: 2 times. No sentence removes it."""
    used, causes = table_of(every, SIDE), causes_of()
    full = np.ones(WIDTH, dtype=bool)
    none = np.zeros((1, WIDTH), dtype=bool)
    two = full.copy()
    two[[number(0, 2, 1), number(0, 3, 1)]] = False
    times = sentences.ruled_times(two[None], causes, used)[0]
    assert times.dtype == np.int16
    assert {int(k): int(times[k]) for k in np.flatnonzero(times)} == {
        number(1, 0, 1): 2, number(1, 1, 1): 2,
    }
    said, _ = said_of(two[None], none, none, every)
    assert not said.any()
    # With `each`, a cause counts once for each of its candidates that is alive: the row
    # has two, and so has the other box.
    times = sentences.ruled_times(two[None], causes, used, each=True)[0]
    assert {int(k): int(times[k]) for k in np.flatnonzero(times)} == {
        number(1, 0, 1): 4, number(1, 1, 1): 4,
    }
    # One place left: the row rules out the 7 candidates of the two sentences, and the box
    # next to it rules out two of them again.
    one = two.copy()
    one[number(0, 1, 1)] = False
    times = sentences.ruled_times(one[None], causes, used)[0]
    wanted = {number(0, 0, digit): 1 for digit in (2, 3, 4)}
    wanted |= {number(row, 0, 1): 1 for row in (2, 3)}
    wanted |= {number(1, 0, 1): 2, number(1, 1, 1): 2}
    assert {int(k): int(times[k]) for k in np.flatnonzero(times)} == wanted
    said, most = said_of(one[None], none, none, every)
    assert np.array_equal(said[0], times > 0) and most == 1
    # With `each`: the row has one candidate left, and the box next to it has two.
    more = sentences.ruled_times(one[None], causes, used, each=True)[0]
    assert {int(k): int(more[k]) for k in np.flatnonzero(more)} == wanted | {
        number(1, 0, 1): 3, number(1, 1, 1): 3,
    }
    # No place left in the row: the row has no answer and no count, and each of the two
    # boxes still has its count, for the other box. The count of the whole state says
    # nothing here.
    dead = one.copy()
    dead[number(0, 0, 1)] = False
    times = sentences.ruled_times(dead[None], causes, used)[0]
    assert {int(k): int(times[k]) for k in np.flatnonzero(times)} == {
        number(1, column, 1): 1 for column in range(4)
    }
    assert not sentences.ruled_out(dead[None], used).any()
    # Each candidate alive: no cause rules a candidate out. A clue adds the 10 candidates
    # that are never together with it, and a clue that is the guess too adds them twice.
    assert not sentences.ruled_times(full[None], causes, used).any()
    written = np.zeros((1, WIDTH), dtype=int)
    written[0, number(2, 1, 3)] = 1
    never = answers.never_together(every, ORDER)
    times = sentences.ruled_times(full[None], causes, used, written)[0]
    assert np.array_equal(times, never[number(2, 1, 3)].astype(int))
    twice = sentences.ruled_times(full[None], causes, used, 2 * written)[0]
    assert np.array_equal(twice, 2 * times)
    # A candidate that is not alive can have a number: the cell of the clue has one
    # candidate left, and the row of the digit rules out what the clue rules out.
    clue = full.copy()
    clue[[number(2, 1, digit) for digit in (1, 2, 4)]] = False
    clue[[number(2, column, 3) for column in (0, 2, 3)]] = False
    times = sentences.ruled_times(clue[None], causes, used, written)[0]
    assert times[number(2, 1, 1)] == 2 and not clue[number(2, 1, 1)]
    assert times[number(2, 1, 3)] == 0
    # No cause and no answer: no number. The order of the causes changes nothing.
    assert not sentences.ruled_times(two[None], [], used).any()
    assert not sentences.ruled_times(two[None], causes, used[:0]).any()
    states = np.array([two, one, dead, clue])
    wanted = sentences.ruled_times(states, causes, used)
    assert np.array_equal(sentences.ruled_times(states, causes[::-1], used), wanted)
    assert np.array_equal(sentences.ruled_times(states, causes, used, part=3), wanted)
    turned = [cause[::-1] for cause in causes]
    assert np.array_equal(sentences.ruled_times(states, turned, used), wanted)
    # `each` changes the numbers above 0, and not which candidates have one. It does not
    # change what a written candidate adds.
    more = sentences.ruled_times(states, causes, used, each=True)
    assert np.array_equal(more > 0, wanted > 0) and (more > wanted).any()
    clue_only = sentences.ruled_times(full[None], causes, used, written, each=True)[0]
    assert np.array_equal(clue_only, never[number(2, 1, 3)].astype(int))
    # The errors.
    text = "ValueError: The table of the written candidates has the form (1, 64), and not"
    assert error_of(sentences.ruled_times, states, causes, used, written) == f"{text} (4, 64)."
    text = "ValueError: A cause has 13 candidates: the counts of the subsets of a cause are"
    reached = error_of(sentences.ruled_times, states, [list(range(13))], used)
    assert reached == f"{text} for 12 at most."
    assert sentences.RULED_MOST == answers.SUBSET_MOST == 12


def test_the_sum_of_the_count_checks_its_causes_and_its_written_candidates(every):
    """A candidate of a cause that is no whole number of the table is an error, and so is
    a candidate that a cause has twice: a table would take -3 as a candidate from the end
    and 1.9 as 1, and a candidate that is there twice would count twice. A number of the
    table of the written candidates that is no whole number of 0 or more is an error."""
    used, causes = table_of(every, SIDE), causes_of()
    full = np.ones((1, WIDTH), dtype=bool)
    two = full.copy()
    two[0, [number(0, 2, 1), number(0, 3, 1)]] = False
    wanted = sentences.ruled_times(two, causes, used, each=True)
    assert wanted.max() == 4
    # Whole numbers of numpy are candidates, in any order and in any kind of list.
    turned = [np.array(cause[::-1], dtype=np.int32) for cause in causes]
    assert np.array_equal(sentences.ruled_times(two, turned, used, each=True), wanted)
    sets = [frozenset(cause) for cause in causes]
    assert np.array_equal(sentences.ruled_times(two, sets, used, each=True), wanted)
    cause = causes[0]
    text = "ValueError: The candidate {} of a cause is no whole number from 0 to 63."
    for bad in (-3, 1.9, 64, True, "1", None, np.float64(2.0)):
        reached = error_of(sentences.ruled_times, two, [[*cause[:3], bad]], used)
        assert reached == text.format(repr(bad)), bad
    twice = [cause[0], cause[1], cause[0]]
    reached = error_of(sentences.ruled_times, two, [twice], used)
    assert reached == f"ValueError: A cause has a candidate twice: {twice}."
    reached = error_of(sentences.ruled_times, two, [cause, []], used)
    assert reached == "ValueError: A cause has no candidate: []."
    # The table of the causes has the same check of a candidate.
    reached = error_of(sentences.members, [[0, 1.9]], WIDTH)
    assert reached == text.format("1.9")
    # The written candidates: a number of times is a whole number of 0 or more.
    written = np.zeros((1, WIDTH))
    written[0, number(2, 1, 3)] = 2.0
    marks = written.astype(int)
    wanted = sentences.ruled_times(full, causes, used, marks)
    assert wanted.sum() == 20
    assert np.array_equal(sentences.ruled_times(full, causes, used, written), wanted)
    assert np.array_equal(sentences.ruled_times(full, causes, used, marks.astype(np.uint8)), wanted)
    assert np.array_equal(sentences.ruled_times(full, causes, used, marks > 0), wanted // 2)
    text = "ValueError: A number of the table of the written candidates is no whole number"
    for bad in (-1, 0.5, np.nan, np.inf):
        wrong = written.copy()
        wrong[0, 5] = bad
        reached = error_of(sentences.ruled_times, full, causes, used, wrong)
        assert reached == f"{text} of 0 or more.", bad
    reached = error_of(sentences.ruled_times, full, causes, used, -marks)
    assert reached == f"{text} of 0 or more."
    reached = error_of(sentences.ruled_times, full, causes, used, written.astype(str))
    assert reached == f"{text} of 0 or more."


def test_the_bound_of_the_written_candidates_is_exact(every):
    """The bound of a number has the sum of the written candidates of a state with no
    rounding, and a table whose sum of a state can be 2^53 or more is an error: the
    product of the written candidates is one of real numbers, exact below that."""
    used = table_of(every, SIDE)
    full = np.ones((2, WIDTH), dtype=bool)
    full[1, [number(0, 2, 1), number(0, 3, 1)]] = False
    row = [number(0, column, 1) for column in range(4)]
    target, first, second = number(1, 0, 1), number(2, 0, 1), number(3, 0, 1)
    # Five times the cause of the row: 10 for the digit in the other cells of the box.
    five = sentences.ruled_times(full, [row] * 5, used, each=True)
    assert five[1, target] == 10 and five.max() == 10
    # Two written candidates of the column rule the target out too. Real numbers of 16
    # bits have 32,752 and 7, and their sum of 16 bits is 32,752.
    written = np.zeros((2, WIDTH), dtype=np.float16)
    written[1, [first, second]] = 32_752, 7
    assert float(written[1].sum()) == 32_752 and float(written[1].sum(dtype=np.int64)) == 32_759
    both = sentences.ruled_times(full, [row] * 5, used, written, each=True)
    assert both.dtype == np.int64 and both[1, target] == 32_769 and both.min() >= 0
    alone = sentences.ruled_times(full, [], used, written)
    assert alone.dtype == np.int16 and alone[1, target] == 32_759
    # A sum of a state below 2^53 is exact, and a table that can have more is an error.
    assert sentences.EXACT == 2**53
    large = np.zeros((2, WIDTH), dtype=np.int64)
    large[1, first] = (2**53 - 1) // WIDTH
    large[1, second] = 1
    exact = sentences.ruled_times(full, [], used, large)
    assert exact.dtype == np.int64 and int(exact[1, target]) == (2**53 - 1) // WIDTH + 1
    text = "A number of the table of the written candidates is too large"
    for top in (2**53 // WIDTH + 1, 2**53 + 1, int(np.iinfo(np.int64).max)):
        large[1, first] = top
        reached = error_of(sentences.ruled_times, full, [], used, large)
        assert reached == f"ValueError: {text}: the sum of a state can be 2^53 or more."


def test_the_sum_of_the_count_does_not_wrap_around(every, monkeypatch):
    """The numbers are whole numbers of 16 bits while they fit. A sum above 32,767 is
    one of whole numbers of 64 bits: with 16 bits, 32,768 would be -32,768, and a target
    above 0 would be one below 0."""
    used = table_of(every, SIDE)
    assert sentences.RULED_TOP == 32_767
    full = np.ones((2, WIDTH), dtype=bool)
    full[1, [number(0, 2, 1), number(0, 3, 1)]] = False
    cause = causes_of()[0]
    row = [number(0, column, 1) for column in range(4)]
    one = sentences.ruled_times(full, [row], used, each=True)
    assert one.dtype == np.int16 and one.max() == 2 and one[0].max() == 0
    # The same cause 16,383 times: 32,766 fits 16 bits.
    fits = sentences.ruled_times(full, [row] * 16_383, used, each=True)
    assert fits.dtype == np.int16 and np.array_equal(fits, 16_383 * one.astype(int))
    # One time more: 32,768 does not.
    wide = sentences.ruled_times(full, [row] * 16_384, used, each=True)
    assert wide.dtype == np.int64 and np.array_equal(wide, 16_384 * one.astype(int))
    assert wide.max() == 32_768 and wide.min() == 0
    # The bound of a number counts the largest number of each cause. A sum that stays
    # under the bound keeps its 16 bits: 4 times the 4 candidates of a cause that rules
    # nothing out in these states, and the row.
    monkeypatch.setattr(sentences, "RULED_TOP", 5)
    other = sentences.ruled_times(full, [cause], used, each=True)
    assert other.max() == 0
    low = sentences.ruled_times(full, [row, row, row, cause], used, each=True)
    assert low.dtype == np.int64 and np.array_equal(low, 3 * one.astype(int))
    monkeypatch.setattr(sentences, "RULED_TOP", 6)
    low = sentences.ruled_times(full, [row, row, row, cause], used, each=True)
    assert low.dtype == np.int16 and np.array_equal(low, 3 * one.astype(int))
    monkeypatch.setattr(sentences, "RULED_TOP", 32_767)
    # A candidate that is written 40,000 times.
    written = np.zeros((2, WIDTH), dtype=np.int64)
    written[0, number(2, 1, 3)] = 1
    once = sentences.ruled_times(full, [], used, written)
    assert once.dtype == np.int16 and once.sum() == 10
    wide = sentences.ruled_times(full, [], used, 40_000 * written)
    assert wide.dtype == np.int64 and np.array_equal(wide, 40_000 * once.astype(int))
    # The causes and the written candidates together: the bound is 32,800, each number
    # fits, and the result has 16 bits again.
    both = sentences.ruled_times(full, [row] * 16_000, used, 800 * written, each=True)
    wanted = 16_000 * one.astype(int) + 800 * once.astype(int)
    assert both.dtype == np.int16 and np.array_equal(both, wanted)
    assert wanted.max() == 32_000


@pytest.mark.parametrize("most", [100, 2**24])
def test_the_sum_of_the_written_candidates_is_a_product_of_whole_numbers(most, monkeypatch):
    """The sum of the written candidates is the product of their table and the table of
    what a written candidate rules out. The product of real numbers gives each number of
    the product of whole numbers, in parts of the states too. From `FORCED_MOST` on, the
    real numbers have 64 bits."""
    rng = np.random.default_rng(5)
    marks = rng.integers(0, 4, (700, 12)) * (rng.random((700, 12)) < 0.2)
    marks[3] = most // 12
    table = rng.random((12, 12)) < 0.4
    wanted = marks.astype(np.int64) @ table.astype(np.int64)
    assert wanted.max() > most // 2
    for cells in (2**26, 4 * 12 * 7, 4):
        monkeypatch.setattr(sentences, "INSIDE_CELLS", cells)
        out = np.ones(marks.shape, dtype=np.int64)
        sentences._add_written(out, marks, table, most)
        assert np.array_equal(out, wanted + 1)
    # Real numbers of 32 bits are not exact from `FORCED_MOST` on: the sum has 64 bits.
    assert sentences.FORCED_MOST == 2**24
    odd = np.array([[2**24 + 1, 0]])
    out = np.zeros((1, 2), dtype=np.int64)
    sentences._add_written(out, odd, np.eye(2, dtype=bool), 2**24 + 1)
    assert out.tolist() == [[2**24 + 1, 0]]
    assert int(np.float32(2**24 + 1)) == 2**24


def test_the_grid_of_the_text_of_the_experiment(every):
    """The example of `experiments/removal_from_count/README.md`: the clues 2 and 3 in the
    last two cells of the first row, after their removals. The 1 and the 4 of the first
    row are in the first box, so the count removes them from the two other cells of that
    box. The two sentences leave these four candidates, and remove no candidate here."""
    used, causes = table_of(every, SIDE), causes_of()
    alive = np.ones(WIDTH, dtype=bool)
    for row, column, digit in ((0, 2, 2), (0, 3, 3)):
        for line, place in itertools.product(range(SIDE), repeat=2):
            box = (line // 2, place // 2) == (row // 2, column // 2)
            if (line, place) == (row, column):
                others = [other for other in range(1, SIDE + 1) if other != digit]
                alive[[number(line, place, other) for other in others]] = False
            elif line == row or place == column or box:
                alive[number(line, place, digit)] = False
    none = np.zeros((1, WIDTH), dtype=bool)
    times = sentences.ruled_times(alive[None], causes, used, each=True)[0]
    said, _ = said_of(alive[None], none, none, every)
    assert not said.any()
    wanted = {number(1, column, digit) for column in (0, 1) for digit in (1, 4)}
    assert {int(k) for k in np.flatnonzero((times > 0) & alive)} == wanted
    # The row counts 2 times, once for each place that is left, and so does the box next
    # to it, which has the digit in its second row.
    assert {int(times[k]) for k in wanted} == {4}
    # Each of the four is in none of the 24 answers with these two clues.
    fits = (every[:, 2] == 2) & (every[:, 3] == 3)
    assert fits.sum() == 24
    assert not (used[fits][:, sorted(wanted)]).any()


@pytest.mark.parametrize("seed", range(2))
def test_the_sum_of_the_count_is_its_loop(seed, every):
    """The sum of the tables is the sum of a loop over the causes and the written
    candidates, in random states, with a part of the answers."""
    rng = np.random.default_rng(seed)
    used = table_of(every, SIDE)[rng.choice(len(every), 60, replace=False)]
    causes = causes_of()
    alive = rng.random((60, WIDTH)) < rng.choice([0.5, 0.75, 0.9], (60, 1))
    written = np.zeros((60, WIDTH), dtype=int)
    for state in range(0, 60, 2):
        written[state, rng.integers(0, WIDTH, 3)] += 1
    wanted = slow_times(alive, causes, used, written)
    assert np.array_equal(sentences.ruled_times(alive, causes, used, written), wanted)
    plain = slow_times(alive, causes, used, np.zeros_like(written))
    assert np.array_equal(sentences.ruled_times(alive, causes, used), plain)
    assert wanted.max() > 2 and plain.any() and not np.array_equal(wanted, plain)
    more = slow_times(alive, causes, used, written, each=True)
    assert np.array_equal(sentences.ruled_times(alive, causes, used, written, each=True), more)
    assert np.array_equal(more > 0, wanted > 0) and (more > wanted).any()


def whole_rule(each):
    """A rule of whole numbers for the sum of the count at 16 cells, as a check of the
    number of the places that it needs: for each inner neuron its weights from the
    candidates and its weights to the removals, then the weights from `naked` and from a
    written candidate. An inner neuron has no bias, and each weight to a removal is 1.

    A row has 6 neurons for a digit: one for each cell, the digit is single there, and
    one for each half, the digit has no place in the other half. So has a column. A box
    has 8: one for each cell, and one for each of its two rows and two columns.

    With `each`, the neuron of a half reads its two cells with 1 and the two other cells
    with -2: it gives the number of the places that are left. Without it, the neuron
    reads one of its two cells with 1 and the two other cells with -1, and the neuron
    of the digit that is single in the second cell gives the rest."""
    def number_of(row, column, digit):
        return (row * SIDE + column) * SIDE + digit

    def box_of(row, column):
        top, left = row // 2 * 2, column // 2 * 2
        return [(r, c) for r in (top, top + 1) for c in (left, left + 1)]

    reads, sends = [], []

    def neuron(ones, others, removed):
        weights, out = np.zeros(WIDTH), np.zeros(WIDTH)
        weights[ones], weights[others], out[removed] = 1, -len(ones), 1
        reads.append(weights)
        sends.append(out)

    peers = np.zeros((WIDTH, WIDTH))
    never = np.zeros((WIDTH, WIDTH))
    for row, column, digit in itertools.product(range(SIDE), repeat=3):
        me = number_of(row, column, digit)
        cell = [number_of(row, column, other) for other in range(SIDE) if other != digit]
        line = [number_of(row, c, digit) for c in range(SIDE) if c != column]
        down = [number_of(r, column, digit) for r in range(SIDE) if r != row]
        box = [number_of(r, c, digit) for r, c in box_of(row, column) if (r, c) != (row, column)]
        far_line = [number_of(row, c, digit) for c in range(SIDE) if c // 2 != column // 2]
        far_down = [number_of(r, column, digit) for r in range(SIDE) if r // 2 != row // 2]
        under = [number_of(r, c, digit) for r, c in box_of(row, column) if r != row]
        beside = [number_of(r, c, digit) for r, c in box_of(row, column) if c != column]
        # The second cell of a half gives what the neuron of the half does not, if that
        # neuron reads the first cell only.
        second = (not each and column % 2 == 1, not each and row % 2 == 1)
        first = [me] if not each else None
        in_line = first or [me, number_of(row, column ^ 1, digit)]
        in_down = first or [me, number_of(row ^ 1, column, digit)]
        # Single in its row, and for the first cell of a half: no place in the other half.
        neuron([me], line, cell + far_down + (under if second[0] else []))
        if column % 2 == 0:
            neuron(in_line, far_line, under)
        neuron([me], down, cell + far_line + (beside if second[1] else []))
        if row % 2 == 0:
            neuron(in_down, far_down, beside)
        # Single in its box, and for the first cell of a row or a column of the box: no
        # place in the other one.
        rest = (far_line if second[0] else []) + (far_down if second[1] else [])
        neuron([me], box, cell + rest)
        if column % 2 == 0:
            neuron(in_line, under, far_line)
        if row % 2 == 0:
            neuron(in_down, beside, far_down)
        peers[me, sorted(set(line + down + box))] = 1
        never[me, sorted(set(line + down + box + cell))] = 1
    return np.array(reads), np.array(sends), peers, never


@pytest.mark.parametrize("each", [False, True])
def test_a_rule_of_whole_numbers_with_320_inner_neurons_gives_the_sum(each, every):
    """The sum of the count is a rule that the block of the removal can hold: inner
    neurons with whole numbers and no bias, and a sum of them. The rule of this test has
    320 inner neurons. The hand-written model has places for 192, three for each
    candidate, so the rule needs 8 spare units of 16 places."""
    reads, sends, peers, never = whole_rule(each)
    assert reads.shape == sends.shape == (320, WIDTH)
    single = (reads == 1).sum(axis=1) == 1
    assert sorted(set(np.unique(reads).tolist())) == ([-2, -1, 0, 1] if each else [-1, 0, 1])
    assert int(single.sum()) == (192 if each else 320)
    rng = np.random.default_rng(3)
    used, causes = table_of(every, SIDE), causes_of()
    parts = answers.subset_states(causes, WIDTH) > 0
    alive = rng.random((4000, WIDTH)) < rng.choice([0.4, 0.6, 0.8, 0.95], (4000, 1))
    alive = np.concatenate([alive, parts])
    written = np.zeros(alive.shape, dtype=int)
    for state in range(0, 4000, 2):
        written[state, rng.integers(0, WIDTH, 2)] += 1
    target = sentences.ruled_times(alive, causes, used, written, each=each)
    cells = cells_of(answers.known_causes(ORDER), SIDE)
    naked = inner._place_singles(alive, cells, used)
    fire = np.maximum(alive @ reads.T, 0)
    given = fire @ sends + naked @ peers + written @ never
    assert np.array_equal(given, target) and target.max() > 5
    # Without the 128 neurons of the halves, the rule is not the sum: it removes less.
    whole = (reads < 0).sum(axis=1) == 3
    assert int(whole.sum()) == 192
    fewer = np.maximum(alive @ reads[whole].T, 0) @ sends[whole]
    fewer = fewer + naked @ peers + written @ never
    assert (fewer <= target).all() and ((fewer > 0) != (target > 0)).any()


# The lesson.


def test_what_the_answers_force_from_a_place_alone(every):
    """The role `naked` of a state of the lesson is a count: what the answers force from
    the place of a candidate alone. It is the first sentence for the causes that are a
    place, with enough answers, and it reads no other candidate."""
    used = table_of(every, SIDE)
    found = answers.known_causes(ORDER)
    places = cells_of(found, SIDE)
    rng = np.random.default_rng(0)
    states = rng.random((400, WIDTH)) < 0.5
    mine = inner._place_singles(states, places, used)
    table = sentences.members(places, WIDTH)
    assert np.array_equal(mine, sentences.single(states, table) > 0) and mine.any()
    # One state at a time, with each other candidate alive: the same.
    for state in states[:40]:
        for place in places[:4]:
            alone = np.ones(WIDTH, dtype=bool)
            alone[place] = state[place]
            wanted = sentences.forced(alone[None], used)[0, place]
            mine_alone = inner._place_singles(state[None], [place], used)[0, place]
            assert np.array_equal(mine_alone, wanted)
    # A candidate of no place of the list is not forced.
    part = inner._place_singles(states, places[:3], used)
    assert not np.delete(part, np.concatenate(places[:3]), axis=1).any()
    assert np.array_equal(part[:, places[0]], mine[:, places[0]])
    # With one answer, the place forces the candidate of the answer if it is alive.
    one = inner._place_singles(states, places, used[:1])
    assert np.array_equal(one, states & used[:1])


def lesson_states(count, seed):
    """Some states as a lesson of the task has them: `cand`, `recall` and `decide`."""
    rng = np.random.default_rng(seed)
    cand = rng.random((count, WIDTH)) < rng.choice([0.5, 0.8, 0.95], (count, 1))
    cand = cand.astype(np.int8)
    recall, decide = np.zeros_like(cand), np.zeros_like(cand)
    for state in range(count):
        recall[state, rng.choice(WIDTH, 3, replace=False)] = 1
        decide[state, rng.integers(0, WIDTH)] = state % 2
    return {"cand": cand, "recall": recall, "decide": decide}


def test_the_states_and_the_targets_of_the_lesson_of_the_count(every, monkeypatch):
    """The lesson of the count: the states of the lesson of the task and the states of
    the subsets of each cause, with the sum of the count of the answers of the lesson as
    the targets, and that of other answers for the test. No line of it reads a sentence
    or the table of the candidates that are never together."""
    found = answers.known_causes(ORDER)
    others = every[::2]
    lesson, test = lesson_states(300, 0), lesson_states(80, 1)
    monkeypatch.setattr(sentences, "single", no_sentence)
    monkeypatch.setattr(sentences, "removed", no_sentence)
    monkeypatch.setattr(sentences, "never_together", no_sentence)
    monkeypatch.setattr(answers, "never_together", no_sentence)
    monkeypatch.setattr(answers, "cause_roles", no_sentence)
    made = inner._ruled_states(ORDER, found, every, others, lesson, test)
    monkeypatch.undo()
    assert sorted(made) == ["facts", "fresh", "roles"]
    causes = causes_of()
    parts = answers.subset_states(causes, WIDTH)
    assert parts.shape == (64 * 16, WIDTH)
    cells = cells_of(found, SIDE)
    for name, some, given in (("roles", every, lesson), ("fresh", others, test)):
        roles, count = made[name], len(given["cand"])
        assert sorted(roles) == sorted(inner.RULED_ROLES)
        assert all(table.shape == (count + 1024, WIDTH) for table in roles.values())
        # The states of the lesson of the task come first, with their clues and guesses.
        for role in ("cand", "recall", "decide"):
            assert (roles[role][:count] == given[role]).all()
        # Then the states of the subsets of each cause, with no clue and no guess.
        assert (roles["cand"][count:] == parts).all()
        assert not roles["recall"][count:].any() and not roles["decide"][count:].any()
        used = table_of(some, SIDE)
        marks = np.asarray(roles["recall"] + roles["decide"]).astype(int)
        # A cause counts once for each of its candidates that is alive.
        wanted = sentences.ruled_times(roles["cand"], causes, used, marks, each=True)
        assert (roles["causes"] == wanted).all() and wanted.max() > 3
        once = sentences.ruled_times(roles["cand"], causes, used, marks)
        assert (wanted > once).any() and inner.RULED_EACH is True
        assert (roles["naked"] == inner._place_singles(roles["cand"], cells, used)).all()
    roles = made["roles"]
    # Against the two sentences, with each answer: the count removes each candidate that
    # the sentences remove, of those that are alive, and it removes more in some states.
    said, _ = said_of(roles["cand"], roles["recall"], roles["decide"], every)
    alive = roles["cand"] > 0
    target = (roles["causes"] > 0) & alive
    assert not (said & ~target).any()
    more = (target & ~said).any(axis=1)
    # Of the states of the subsets: the 128 with two places left in one box for a row, a
    # column or a box, and the 48 with no place left for one of them.
    assert 0 < int(more[:300].sum()) < 300 and int(more[300:].sum()) == 128 + 48
    # The role `naked`: the one candidate left of a cell.
    known = answers.cause_roles(roles["cand"], roles["recall"], roles["decide"], found, ORDER)
    assert (roles["naked"] == known["naked"]).all()
    first = {"causes": 64, "states": 1324, "made": 1024, "on": int((roles["causes"] > 0).sum())}
    first |= {"most": int(roles["causes"].max()), "naked": int(roles["naked"].sum())}
    assert made["facts"][0] == first | {"answers": 288}
    assert made["facts"][1]["answers"] == 144 and made["facts"][1]["states"] == 1104
    # The targets of the lesson and of its test come from their own answers.
    two = inner._ruled_states(ORDER, found, every[:1], every[1:2], lesson, lesson)
    assert (two["roles"]["causes"] != two["fresh"]["causes"]).any()
    assert (two["roles"]["cand"] == two["fresh"]["cand"]).all()
    assert [facts["answers"] for facts in two["facts"]] == [1, 1]
    # The causes in each order give the same lesson.
    mixed = [found[index] for index in np.random.default_rng(1).permutation(len(found))]
    again = inner._ruled_states(ORDER, mixed, every, others, lesson, test)
    assert (again["roles"]["causes"][:300] == roles["causes"][:300]).all()
    assert again["facts"][0] == made["facts"][0]
    # Causes with no place, and causes with too many candidates for the states.
    no_place = [cause for cause in found if sorted(cause) not in cells_of(found, SIDE)]
    reason = {"failed": "No cause of the answers is a place of an answer."}
    assert inner._ruled_states(ORDER, no_place, every, others, lesson, test) == reason
    monkeypatch.setattr(answers, "SUBSET_MOST", 3)
    failed = inner._ruled_states(ORDER, found, every, others, lesson, test)
    assert sorted(failed) == ["failed"]
    assert failed["failed"].startswith("A cause has 4 candidates")


def test_a_lesson_of_sudoku_with_the_count_of_the_removal(model, monkeypatch):
    """The lesson with the count of the problems: a chain that learns the removal gets the
    states of the lesson with the targets of the count, and each other chain the lesson
    of before."""
    plain = inner._answer_lesson(SIZE, 300, 900, 60, 2)
    whole = inner._answer_lesson(SIZE, 300, 900, 60, 2, problems=RECORD)
    assert "ruled" not in plain and "ruled" not in plain["facts"]
    assert sorted(whole) == sorted([*plain, "ruled"])
    told, check = whole["facts"]["ruled"], whole["facts"]["check"]["ruled"]
    assert {key: told[key] for key in ("causes", "states", "made", "answers")} == {
        "causes": 64, "states": 960 + 1024, "made": 1024, "answers": 93,
    }
    assert (check["states"], check["made"], check["answers"]) == (192 + 1024, 1024, 45)
    assert told["most"] > 3 and told["on"] > 0
    # The roles of the other states did not change.
    for name in ("roles", "fresh"):
        for role, values in plain[name].items():
            assert (whole[name][role] == values).all()
    sizes = inner.sizes_of(model, "sudoku")
    chains = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
    layout = inner.Layout("sudoku", chains["writes"], sizes, 4)
    cut = inner._lesson_of(whole, layout)
    assert cut["roles"] is whole["ruled"]["roles"] and cut["fresh"] is whole["ruled"]["fresh"]
    assert cut["causes"] == whole["causes"] and cut["facts"] == whole["facts"]
    # Its first states are the states of the lesson, with their clues and their guesses.
    for role in ("cand", "recall", "decide"):
        assert (cut["roles"][role][:960] == plain["roles"][role][:960]).all()
        assert (cut["fresh"][role][:192] == plain["fresh"][role][:192]).all()
    # The count removes each candidate that the hand-written sum of the plain lesson
    # removes, of those that are alive.
    alive = np.asarray(plain["roles"]["cand"][:960]) > 0
    said = (np.asarray(plain["roles"]["causes"][:960]) > 0) & alive
    assert said.any() and not (said & ~(np.asarray(cut["roles"]["causes"][:960]) > 0)).any()
    given, targets = inner.examples(layout, cut["roles"])
    assert len(given["cand"]) == 1984 and sorted(given) == ["cand", "decide", "naked", "recall"]
    # The block `writes` has two groups with a target, and both have the count.
    assert sorted(targets) == ["writes"] and targets["writes"].shape == (1984, 2 * WIDTH)
    assert (np.asarray(targets["writes"][:, :WIDTH]) == cut["roles"]["causes"]).all()
    assert (np.asarray(targets["writes"][:, WIDTH:]) == cut["roles"]["causes"]).all()
    # Without the count, the chain has the states of the lesson of before, and so has
    # each other chain with it.
    assert len(inner._lesson_of(plain, layout)["roles"]["cand"]) == 960
    for chain in (chains["conflict"], inner.ANSWER_NAKED):
        other = inner.Layout("sudoku", chain, sizes, 4 if chain.inner else 1)
        cut, old = inner._lesson_of(whole, other), inner._lesson_of(plain, other)
        assert len(cut["roles"]["cand"]) == 960
        assert all((cut["roles"][role] == old["roles"][role]).all() for role in old["roles"])
    # A chain that learns the removal and reads another role has no states of the count.
    odd = dataclasses.replace(chains["writes"], name="odd", inner=(), sites="one", wide=())
    odd = dataclasses.replace(odd, taught=("writes", "sound"), options=())
    text = "ValueError: The chain odd learns `causes` and has other roles than cand, causes,"
    reached = error_of(inner._lesson_of, whole, inner.Layout("sudoku", odd, sizes, 1))
    text = f"{text} decide, naked, recall: the states of the count of the answers"
    assert reached == f"{text} have none."
    # A lesson whose count has no states: the reason is that of the chain.
    failed = whole | {"ruled": {"failed": "made up"}}
    assert inner._lesson_of(failed, layout) == {"failed": "made up", "facts": whole["facts"]}
    other = inner.Layout("sudoku", chains["conflict"], sizes, 4)
    assert len(inner._lesson_of(failed, other)) > 2
    # The teacher gives the hand-written sum, which is not the count: a record with the
    # count and with the teacher is an error, as one with the table of the pairs.
    known = dataclasses.replace(RECORD, teacher=True)
    assert inner.PROBLEMS["sudoku"].teacher and not RECORD.teacher
    reached = error_of(inner._answer_lesson, SIZE, 300, 900, 60, 2, problems=known)
    text = "ValueError: The removal of candidates from a count of the answers is not the sum"
    assert reached == f"{text} of the teacher: such problems have no check with the teacher."
    # With the answers more of the table of the pairs, the count has them too.
    more = answers.puzzles_of(ORDER, 500, 9)[1]
    both = dataclasses.replace(RECORD, teacher=False, together=lambda size, seed: more)
    wide = inner._answer_lesson(SIZE, 300, 900, 60, 2, problems=both)
    grids = np.concatenate([inner.found_of(both, SIZE, 300, 2)["answers"], more])
    assert wide["facts"]["ruled"]["answers"] == len(np.unique(grids, axis=0)) > 93
    assert wide["facts"]["together"]["answers"] == 800
    # The record of a task: the field is the last one, and it is off.
    fields = [field.name for field in dataclasses.fields(inner.Problems)]
    assert fields[-4:] == ["marks", "alone", "forced", "ruled"] and len(fields) == 14
    assert all(not record.ruled for record in inner.PROBLEMS.values())


# The script.


def places_of(given):
    """Return the places of a model for the inner neurons of the chain `writes`."""
    chain = next(chain for chain in inner.ANSWER_CHAINS["sudoku"] if chain.name == "writes")
    layout = inner.Layout("sudoku", chain, inner.sizes_of(given, "sudoku"), 1)
    return sum(layout.places(pool) for pools in layout.pools.values() for pool in pools)


def test_the_arguments_ruled_and_pool_of_the_script(scripts, monkeypatch, capsys):  # noqa: F811
    """With `ruled`, the script gives a training a record with the count of the removal,
    and with `pool` a model with spare units. The line of the chain `writes` has the
    facts of the count."""
    learn = scripts["learn"]
    calls = []

    def made_up(size, given, tasks_of, chains, **options):
        record = options["problems"]["sudoku"]
        calls.append((record, given, chains["sudoku"]))
        learned, facts = {}, []
        for chain in chains["sudoku"]:
            for name in (*chain.inner, *chain.taught):
                table = trained.hand(given, "sudoku", trained.block_of("sudoku", name))
                learned["sudoku", name] = table
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5, "exact": True}
            fact |= {"in_use": {"hidden": 100}, "places": {"hidden": 320}}
            told = {"causes": 64, "known": True, "check": {"answers": 6}}
            if record.ruled:
                told |= {"ruled": {"causes": 64, "states": 1984, "on": 3328, "answers": 30}}
                told["check"] |= {"ruled": {"causes": 64, "states": 1216, "on": 3400, "answers": 6}}
            facts.append(fact | {"answers": told})
        return learned, facts

    monkeypatch.setattr(inner, "train", made_up)
    arguments = ("size=small", "task=sudoku", "seeds=2", "lesson=30", "random=7", "few=5")
    arguments = (*arguments, "workers=1")
    text = "small size, task sudoku, {'random': 7, 'few': 5}, device cpu, lesson 30"
    text = f"{text}, compare 0, share 0.3, chains writes,conflict,naked"
    lines = run(learn, monkeypatch, capsys, *arguments, "ruled=1", "pool=8")
    assert lines[0] == f"{text}, ruled 1, pool 8"
    writes, conflict, naked = (json.loads(line) for line in lines[1:])
    ((record, given, chains),) = calls
    assert record.ruled is True and record.marks is False and record.forced is False
    assert record.together is None and record.teacher is False
    # The chain `writes` of a lesson with the count: a higher cost and more steps, and
    # nothing else. The two other chains are those of the script without the argument.
    plain_writes = learn.other.CHAINS["writes"]
    assert chains == (inner.RULED_WRITES, learn.other.CHAINS["conflict"], inner.ANSWER_NAKED)
    assert (plain_writes.cost, plain_writes.steps) == (1e-4, 30_000)
    assert (inner.RULED_WRITES.cost, inner.RULED_WRITES.steps) == (1e-3, 120_000)
    same = dataclasses.replace(inner.RULED_WRITES, cost=1e-4, steps=30_000)
    assert same == plain_writes
    count = {"causes": 64, "states": 1984, "on": 3328, "answers": 30}
    check = count | {"states": 1216, "on": 3400, "answers": 6}
    assert writes["ruled"] == count | {"check": check}
    assert "ruled" not in conflict and "ruled" not in naked
    assert writes["in_use"] == {"hidden": 100} and writes["places"] == {"hidden": 320}
    # The model of the training has the spare units: 16 places more for each unit.
    plain = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)
    assert (places_of(plain), places_of(given)) == (192, 192 + 8 * 16)
    # With the three other arguments, the head has the four, and the pool comes last.
    calls.clear()
    given = ("ruled=1", "forced=1", "together=9", "marks=1")
    head = run(learn, monkeypatch, capsys, *arguments, *given)[0]
    assert head == f"{text}, together 9, marks 1, forced 1, ruled 1"
    ((record, given, chains),) = calls
    assert record.marks and record.forced and record.ruled
    assert record.together(SIZE, 2).shape == (9, 16)
    assert places_of(given) == 192
    assert chains == (inner.RULED_WRITES, learn.other.CHAINS["conflict"], inner.PLACE_NAKED)
    # With puzzles to compare, the runs of the two models have their mean number of
    # rounds. The learned tables are the hand-written ones here: each run is the same.
    calls.clear()
    last = run(learn, monkeypatch, capsys, *arguments, "ruled=1", "compare=6", "threads=1")[-1]
    last = json.loads(last)
    assert last["puzzles"] == 6 and last["learned"]["same_run"] == 6
    assert last["sudoku"]["rounds"] == last["learned"]["rounds"] > 1
    assert list(last["sudoku"]) == ["stopped", "grid", "answer", "wrong", "guesses", "rounds"]
    last = run(learn, monkeypatch, capsys, *arguments, "compare=6", "threads=1")[-1]
    assert "rounds" not in json.loads(last)["sudoku"] | json.loads(last)["learned"]
    # Without the arguments, the record, the model, the head and the lines are as before.
    calls.clear()
    lines = run(learn, monkeypatch, capsys, *arguments)
    assert lines[0] == text
    ((record, given, chains),) = calls
    assert record.ruled is False and places_of(given) == 192
    assert chains == tuple(learn.other.CHAINS[name] for name in ("writes", "conflict", "naked"))
    for line in map(json.loads, lines[1:]):
        assert not {"ruled", "in_use", "places"} & set(line)
    assert run(learn, monkeypatch, capsys, *arguments, "ruled=0", "pool=0") == lines
    # The errors of the arguments, before any training.
    calls.clear()
    for given, reason in (
        (("ruled=2",), "The argument `ruled` is 0 or 1."),
        (("pool=-1",), "The argument `pool` is 0 or more."),
        (("ruled=1", "chains=conflict,naked"), "The argument `ruled` needs the chain `writes`"),
    ):
        with pytest.raises(SystemExit) as error:
            run(learn, monkeypatch, capsys, *arguments, *given)
        assert reason in str(error.value)
    assert calls == []
    # `problems_of` gives the setting to the record, and nothing else changes with it.
    boxes = scripts["regions"].boxes(4)
    old, new = learn.problems_of("sudoku", boxes), learn.problems_of("sudoku", boxes, ruled=True)
    assert (old.ruled, new.ruled) == (False, True)
    same = dataclasses.replace(new, ruled=False, draw=old.draw, fresh=old.fresh, known=old.known)
    assert same == old


# The count of the states with more than the two sentences.


def test_the_states_in_which_the_count_removes_more_than_the_two_sentences(
    harder, scripts, every, monkeypatch, capsys  # noqa: F811
):
    """`harder.py` compares the count with the two sentences in each state of a lesson,
    for the candidates that are alive: the count removes each candidate that the
    sentences remove, and more in some states."""
    # Three states by hand, with each answer: two places left in one box, one place
    # left, and each candidate alive.
    causes = causes_of()
    used = table_of(every, SIDE)
    full = np.ones(WIDTH, dtype=bool)
    two, one = full.copy(), full.copy()
    two[[number(0, 2, 1), number(0, 3, 1)]] = False
    one[[number(0, column, 1) for column in (1, 2, 3)]] = False
    states = np.array([two, one, full])
    none = np.zeros(states.shape, dtype=int)
    roles = {"cand": states, "recall": none, "decide": none}
    roles["causes"] = sentences.ruled_times(states, causes, used, each=True)
    numbers, where = harder.compare(roles, causes, every, ORDER)
    assert numbers == {
        "alive": 3 * 64 - 5, "count": 2 + 7, "sentences": 7,
        "more": {"candidates": 2, "states": 1}, "less": {"candidates": 0, "states": 0},
    }
    assert where.tolist() == [True, False, False]
    # A target that leaves a candidate of the sentences: `less` has it.
    roles["causes"] = roles["causes"].copy()
    roles["causes"][1, number(0, 0, 2)] = 0
    numbers, _ = harder.compare(roles, causes, every, ORDER)
    assert numbers["less"] == {"candidates": 1, "states": 1} and numbers["count"] == 8
    # The lines of the script for a small lesson.
    arguments = ("size=small", "task=sudoku", "seed=3", "lesson=60", "random=200", "few=100")
    lines = run(harder, monkeypatch, capsys, *arguments, "workers=1")
    text = "small size, task sudoku, {'random': 200, 'few': 100}, lesson 60, seed 3"
    assert lines[0] == text and len(lines) == 3
    lesson, test = (json.loads(line) for line in lines[1:])
    record = scripts["learn"].problems_of("sudoku", scripts["regions"].boxes(4), 1, ruled=True)
    whole = inner._answer_lesson(SIZE, 60, 200, 100, 3, problems=record)
    for line, kind, name in ((lesson, "lesson", "roles"), (test, "test", "fresh")):
        made = whole["ruled"][name]
        alive = np.asarray(made["cand"]) > 0
        count = (np.asarray(made["causes"]) > 0) & alive
        assert (line["seed"], line["states_of"]) == (3, kind)
        assert (line["states"], line["made"]) == (len(alive), 1024)
        assert (line["alive"], line["count"]) == (int(alive.sum()), int(count.sum()))
        more, less = line["more"]["candidates"], line["less"]["candidates"]
        assert line["count"] - more == line["sentences"] - less
        assert line["more"]["states"] >= line["more"]["made"] >= 176
        assert line["more"]["states"] > line["more"]["made"]
    # Each candidate is in an answer of the lesson: the count removes each candidate that
    # the sentences remove. The test has 12 answers, and a candidate is in none of them:
    # the count says nothing in a state with only this candidate left of a cause, and the
    # sentences remove each candidate there.
    found = inner.found_of(record, SIZE, 60, 3)
    assert table_of(found["answers"], SIDE).any(axis=0).all()
    assert lesson["less"] == {"candidates": 0, "states": 0}
    assert len(found["fresh_answers"]) == 12
    assert not table_of(found["fresh_answers"], SIDE).any(axis=0).all()
    assert test["less"]["candidates"] > 0
    assert lesson["states"] == 300 + 1024 and test["states"] == 60 + 1024
    assert lesson["ruled"] == whole["facts"]["ruled"]
    assert test["ruled"] == whole["facts"]["check"]["ruled"]
    assert "seconds" in test and "seconds" not in lesson
    # The states of the test that the lesson has too, by their input values, and how many
    # of the states in which the count removes more are among them. A state that is made
    # for one cause has the same candidates in the lesson and in the test. One of its
    # inputs is a count of the answers, so not each one is a state of the lesson here.
    given = {
        name: {role: np.asarray(whole["ruled"][name][role]) for role in harder.GIVEN}
        for name in ("roles", "fresh")
    }
    assert sorted(whole["ruled"]["roles"]) == sorted((*harder.GIVEN, "causes"))
    rows = {
        name: [tuple(np.concatenate([some[role][state] for role in harder.GIVEN]).tolist())
               for state in range(len(some["cand"]))]
        for name, some in given.items()
    }
    known = set(rows["roles"])
    seen = np.array([row in known for row in rows["fresh"]])
    fresh = whole["ruled"]["fresh"]
    alive = np.asarray(fresh["cand"]) > 0
    count = (np.asarray(fresh["causes"]) > 0) & alive
    never = answers.never_together(np.asarray(found["fresh_answers"]), ORDER)
    said = answers.cause_roles(
        fresh["cand"], fresh["recall"], fresh["decide"], causes, ORDER, never=never, sound=False
    )
    where = (count & ~((np.asarray(said["causes"]) > 0) & alive)).any(axis=1)
    assert test["seen"] == {"states": int(seen.sum()), "made": int(seen[-1024:].sum())}
    assert 0 < test["seen"]["made"] <= 1024
    assert (fresh["cand"][-1024:] == whole["ruled"]["roles"]["cand"][-1024:]).all()
    assert test["more"]["seen"] == int((where & seen).sum()) > 0
    assert test["more"]["states"] == int(where.sum()) > test["more"]["seen"]
    assert "seen" not in lesson and "seen" not in lesson["more"]
    # With answers more of the count, the head says so and the count has them.
    lines = run(harder, monkeypatch, capsys, *arguments, "workers=1", "together=40")
    assert lines[0] == f"{text}, together 40"
    assert json.loads(lines[1])["ruled"]["answers"] >= lesson["ruled"]["answers"]
    # With the marks, the states of the lesson have other clues and guesses, as those of
    # a training with this argument: the facts of the count are those of its lesson.
    marked = run(harder, monkeypatch, capsys, *arguments, "workers=1", "marks=1", "forced=1")
    assert marked[0] == f"{text}, marks 1, forced 1"
    record = scripts["learn"].problems_of(
        "sudoku", scripts["regions"].boxes(4), 1, 0, True, True, ruled=True
    )
    whole = inner._answer_lesson(SIZE, 60, 200, 100, 3, problems=record)
    assert json.loads(marked[1])["ruled"] == whole["facts"]["ruled"] != lesson["ruled"]
    assert json.loads(marked[2])["ruled"] == whole["facts"]["check"]["ruled"]
    # The errors of the arguments.
    for given, reason in (
        (("marks=2",), "The argument `marks` is 0 or 1."),
        (("forced=yes",), "The argument `forced` is 0 or 1."),
        (("size=large",), "The argument `size` is small or full."),
        (("task=none",), "There is no task `none`."),
        (("pool=2",), "The script has no argument `pool`."),
        (("seed=-1",), "The argument `seed` is 0 or more."),
        (("few=-1",), "The argument `few` is 0 or more."),
        (("lesson=0",), "The arguments `lesson` and `workers` are 1 or more."),
        # What a training refuses: the script counts in no lesson that no training has.
        (
            ("seed=1000", "lesson=60", "random=200", "few=100", "workers=1"),
            "The argument `seed` is under 1000, as a seed of a training.",
        ),
        (
            ("seed=3", "lesson=60", "random=2", "few=100", "workers=1", "marks=1"),
            "The argument `marks` needs 3 random states or more (`random`).",
        ),
    ):
        with pytest.raises(SystemExit) as error:
            run(harder, monkeypatch, capsys, *given)
        assert str(error.value) == reason
    # The training script refuses both too: the seed by its arguments, and the random
    # states when the training of the chain `conflict` starts.
    learn = scripts["learn"]
    with pytest.raises(SystemExit) as error:
        run(learn, monkeypatch, capsys, "size=small", "task=sudoku", "seeds=1000")
    assert str(error.value) == "The argument `seeds` has numbers under 1000."
    given = ("size=small", "task=sudoku", "seeds=3", "lesson=60", "few=100", "workers=1")
    reached = error_of(run, learn, monkeypatch, capsys, *given, "marks=1", "random=2")
    text = "ValueError: The chain conflict of sudoku has the marks of the states for `sound`:"
    text = f"{text} only random states have a mark, and its lesson needs three of them or"
    assert reached == f"{text} more."
    assert capsys.readouterr().out.startswith("small size, task sudoku, {'random': 2, 'few': 100}")
    # With 3 random states, the script has its lines.
    given = ("size=small", "seed=999", "lesson=60", "random=3", "few=100", "workers=1")
    lines = run(harder, monkeypatch, capsys, *given, "marks=1")
    assert len(lines) == 3 and json.loads(lines[1])["seed"] == 999


def test_the_script_with_another_cost_and_other_steps(
    settings, scripts, monkeypatch, capsys  # noqa: F811
):
    """The script runs the training script with `ruled=1` and with the chain `writes` of
    its arguments `cost` and `steps`. Nothing else of the chain changes."""
    learn, calls = scripts["learn"], []
    assert settings.learn is learn

    def made_up(size, given, tasks_of, chains, **options):
        calls.append((options["problems"]["sudoku"], chains["sudoku"]))
        return {}, []

    monkeypatch.setattr(inner, "train", made_up)
    rest = ("size=small", "task=sudoku", "seeds=2", "lesson=30", "chains=writes", "workers=1")
    text = "small size, task sudoku, {'random': 200000, 'few': 100000}, device cpu, lesson 30"
    text = f"{text}, compare 0, share 0.3, chains writes, ruled 1"
    lines = run(settings, monkeypatch, capsys, "cost=1e-4", "steps=30000", *rest, "pool=8")
    assert lines == ["chain writes, cost 0.0001, steps 30000", f"{text}, pool 8"]
    ((record, chains),) = calls
    # These are the cost and the steps of the earlier experiments: the chain is theirs.
    assert record.ruled is True and chains == (learn.other.CHAINS["writes"],)
    # Without the two arguments, the chain is that of a lesson with the count.
    calls.clear()
    lines = run(settings, monkeypatch, capsys, *rest, "ruled=1")
    assert lines == ["chain writes, cost 0.001, steps 120000", text]
    assert calls[0][1] == (inner.RULED_WRITES,)
    # One of the two alone.
    calls.clear()
    assert run(settings, monkeypatch, capsys, "steps=7", *rest)[0] == (
        "chain writes, cost 0.001, steps 7"
    )
    assert calls[0][1] == (dataclasses.replace(inner.RULED_WRITES, steps=7),)
    # The training script alone takes no other chain: it has that of the count.
    calls.clear()
    run(learn, monkeypatch, capsys, *rest, "ruled=1")
    assert calls[0][1] == (inner.RULED_WRITES,)
    # Wrong arguments end the script with the reason, and train nothing.
    calls.clear()
    wrong = {
        ("cost=low",): "The argument `cost` is a number, and `steps` a whole number.",
        ("steps=1.5",): "The argument `cost` is a number, and `steps` a whole number.",
        ("cost=-1",): "The argument `cost` is 0 or more.",
        ("cost=nan",): "The argument `cost` is 0 or more.",
        ("steps=0",): "The argument `steps` is 1 or more.",
        ("ruled=0",): "The script is for a lesson with the count: `ruled` is 1.",
        ("cost=1", "cost=2"): "The argument `cost` is there twice.",
        ("depth=3",): "The script has no argument `depth`.",
    }
    for given, reason in wrong.items():
        with pytest.raises(SystemExit) as stopped:
            run(settings, monkeypatch, capsys, *given, *rest)
        assert str(stopped.value) == reason
    assert not calls
