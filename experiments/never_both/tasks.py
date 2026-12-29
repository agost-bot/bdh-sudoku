"""Sudoku with one more rule of the form "these two are never both in an answer", and a
plain search for its answers and its puzzles.

A **candidate** is a digit in a cell, with the number cell * side + digit. The rules of
Sudoku are sets of candidates of which an answer has exactly one: the digits of a cell,
and the places of a digit in a row, a column or a box. A **pair** is two candidates that
no answer has both, and that are in no such set together. Two tasks have pairs here:

- `knight`: equal digits are never a move of a chess knight apart. A pair is one digit in
  two such cells.
- `consecutive`: digits that differ by 1 are never side by side, in a row or in a
  column. A pair is two such digits in two such cells.

A third task, `corners`, is made up for the small grid of 4 by 4 cells
(`../never_both_learned`): the first and the last cell never have the same digit.

A fourth task, `king`, is for `../targets_at_once`: equal digits never touch at a corner,
as two cells a diagonal step of a chess king apart do. A pair is one digit in two such
cells. Equal digits side by side are against the rules of Sudoku already.

The search is that of `../other_regions/regions.py`, an exact cover of the rules of
Sudoku, with one step more: a candidate that goes into the grid takes each candidate out
that it has a pair with. No training reads this file: it makes the answers and the
puzzles of a measurement.
"""

import multiprocessing
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "other_regions"))

import regions as plain  # noqa: E402

# A search for a random answer starts again after this many steps: a search that goes
# wrong early takes very long, and most searches need far fewer steps.
STEPS = 500


def knight(side):
    """Return the pairs of the task `knight`: one digit in two cells a knight's move
    apart. Each pair once, with the smaller candidate first."""
    found = []
    for cell in range(side * side):
        row, column = divmod(cell, side)
        for down, right in ((1, 2), (2, 1), (1, -2), (2, -1)):
            if 0 <= row + down < side and 0 <= column + right < side:
                other = (row + down) * side + column + right
                found += [(cell * side + digit, other * side + digit) for digit in range(side)]
    return sorted(found)


def consecutive(side):
    """Return the pairs of the task `consecutive`: two digits that differ by 1 in two
    cells side by side. Each pair once, with the smaller candidate first."""
    found = []
    for cell in range(side * side):
        row, column = divmod(cell, side)
        for down, right in ((0, 1), (1, 0)):
            if row + down < side and column + right < side:
                other = (row + down) * side + column + right
                for digit in range(side - 1):
                    found.append((cell * side + digit, other * side + digit + 1))
                    found.append((cell * side + digit + 1, other * side + digit))
    return sorted(found)


def king(side):
    """Return the pairs of the task `king`: one digit in two cells that touch at a corner.
    Each pair once, with the smaller candidate first. Two such cells of one box are a pair
    too, as two cells of one box a knight's move apart are in the task `knight`: the
    rules of Sudoku keep these candidates apart already."""
    found = []
    for cell in range(side * side):
        row, column = divmod(cell, side)
        for right in (1, -1):
            if row + 1 < side and 0 <= column + right < side:
                other = (row + 1) * side + column + right
                found += [(cell * side + digit, other * side + digit) for digit in range(side)]
    return sorted(found)


def corners(side):
    """Return the pairs of the task `corners`: one digit in the first and in the last cell
    of the grid. A made-up rule for the small grid, where the task `knight` has 24 answers
    and the task `consecutive` none: this one leaves 216 of the 288 answers."""
    last = side * side - 1
    return [(digit, last * side + digit) for digit in range(side)]


# The pairs of each task. `sudoku` is the Sudoku with no rule more.
PAIRS = {"sudoku": lambda side: [], "knight": knight, "consecutive": consecutive}
PAIRS["corners"] = corners
PAIRS["king"] = king
# The number of each task in the random numbers of its puzzles. A new task gets a new
# number, so that the puzzles of these tasks stay as they are.
NUMBERS = {"consecutive": 0, "knight": 1, "sudoku": 2, "corners": 3, "king": 4}
# The kinds of the puzzles of a seed: those of `../other_regions/regions.py`, and `count`
# for the answers of a count (`learn.py`). No two kinds share an answer but by chance.
KINDS = (*plain.KINDS, "count")


def foes_of(pairs):
    """Return for each candidate of a pair the candidates that it has a pair with."""
    foes = {}
    for first, second in pairs:
        foes.setdefault(first, []).append(second)
        foes.setdefault(second, []).append(first)
    return foes


def _choose(fill, rules_of, foes, candidate):
    """Put a candidate in the grid: its rules leave, and so does each candidate that one
    of them had, and each candidate that it has a pair with. Return what left, for
    `_undo`."""
    gone = plain._choose(fill, rules_of, candidate)
    out = []
    for foe in foes.get(candidate, ()):
        # A candidate that left before is in no rule that is still there.
        mine = [rule for rule in rules_of[foe] if rule in fill and foe in fill[rule]]
        for rule in mine:
            fill[rule].remove(foe)
        out.append((foe, mine))
    return gone, out


def _undo(fill, rules_of, candidate, left):
    gone, out = left
    for foe, mine in reversed(out):
        for rule in mine:
            fill[rule].add(foe)
    plain._undo(fill, rules_of, candidate, gone)


def _search(fill, rules_of, foes, chosen, limit, rng=None, steps=None):
    """Count the ways to fill each rule that is left, and `limit` at most, as
    `regions._search` does, with the pairs of `foes`."""
    if not fill:
        return 1
    if steps is not None:
        steps[0] -= 1
        if steps[0] < 0:
            raise plain._TooLong
    rule = min(fill, key=lambda one: len(fill[one]))
    options = sorted(fill[rule])
    if rng is not None:
        options = [options[place] for place in rng.permutation(len(options))]
    total = 0
    for candidate in options:
        left = _choose(fill, rules_of, foes, candidate)
        chosen.append(candidate)
        total += _search(fill, rules_of, foes, chosen, limit - total, rng, steps)
        if total >= limit:
            return total
        chosen.pop()
        _undo(fill, rules_of, candidate, left)
    return total


def _given(puzzle, regions, foes):
    """Return the exact cover of a puzzle after its clues, or None if two clues break a
    rule or are a pair."""
    side = len(regions)
    if any(not 0 <= int(value) <= side or int(value) != value for value in puzzle):
        raise ValueError(f"A clue is a digit from 1 to {side}, or 0 for no clue.")
    fill, rules_of = plain._cover(regions)
    for cell, value in enumerate(puzzle):
        if value:
            candidate = cell * side + int(value) - 1
            if any(rule not in fill or candidate not in fill[rule] for rule in rules_of[candidate]):
                return None
            _choose(fill, rules_of, foes, candidate)
    return fill, rules_of


def solutions(puzzle, regions, pairs, limit=2, steps=None):
    """Return the number of grids that fit a puzzle and have no pair, and `limit` at most.
    With `steps`, a search of more steps than that is a `regions._TooLong`."""
    if limit < 1:
        raise ValueError("The limit of a count of answers is 1 or more.")
    foes = foes_of(pairs)
    given = _given(puzzle, regions, foes)
    if given is None:
        return 0
    return _search(*given, foes, [], limit, None, None if steps is None else [steps])


def _grid(regions, foes, rng):
    """Return a random answer (cells,): a search with the candidates of a rule in a random
    order, which starts again after `STEPS` steps. None if there is no answer."""
    side = len(regions)
    while True:
        chosen = []
        try:
            if not _search(*plain._cover(regions), foes, chosen, 1, rng, [STEPS]):
                return None
        except plain._TooLong:
            continue
        grid = np.zeros(side * side, dtype=np.int64)
        grid[np.array(chosen) // side] = np.array(chosen) % side + 1
        return grid


def with_both(first, second, regions, pairs, rng, tries=50):
    """Return an answer of the task that has two candidates, or None: a random search from
    the two candidates, which starts again after `STEPS` steps. The second value says if
    the result is sure: after `tries` searches that took too long it is None and not sure."""
    side, foes = len(regions), foes_of(pairs)
    puzzle = np.zeros(side * side, dtype=np.int64)
    for candidate in (first, second):
        if puzzle[candidate // side]:
            return None, True
        puzzle[candidate // side] = candidate % side + 1
    for _ in range(tries):
        given = _given(puzzle, regions, foes)
        if given is None:
            return None, True
        chosen = []
        try:
            if not _search(*given, foes, chosen, 1, rng, [STEPS]):
                return None, True
        except plain._TooLong:
            continue
        grid = puzzle.copy()
        grid[np.array(chosen) // side] = np.array(chosen) % side + 1
        return grid, True
    return None, False


def _dig(answer, regions, foes, keep, rng):
    """Return a puzzle of an answer: its cells lose their digits one by one, in a random
    order, if the puzzle keeps one answer with no pair, until `keep` cells have a clue or
    each cell had its turn."""
    puzzle = answer.copy()
    clues = len(puzzle)
    for cell in rng.permutation(len(puzzle)):
        if clues <= keep:
            break
        digit, puzzle[cell] = puzzle[cell], 0
        given = _given(puzzle, regions, foes)
        if _search(*given, foes, [], 2) == 1:
            clues -= 1
        else:
            puzzle[cell] = digit
    return puzzle


def _puzzle(job):
    """Return one puzzle and its answer. The random numbers are those of its task, its
    seed, its kind and its number."""
    regions, name, seed, kind, number, least, most = job
    foes = foes_of(PAIRS[name](len(regions)))
    rng = np.random.default_rng([seed, len(regions), kind, number, NUMBERS[name]])
    answer = _grid(regions, foes, rng)
    if answer is None:
        raise ValueError(f"The task `{name}` has no answer with these regions.")
    keep = int(round(float(rng.uniform(least, most)) * len(answer)))
    return _dig(answer, regions, foes, keep, rng), answer


def has_answer(regions, name):
    """Return if a task has an answer with these regions: one search for an answer."""
    foes = foes_of(PAIRS[name](len(regions)))
    return _grid(regions, foes, np.random.default_rng(0)) is not None


def puzzles(regions, name, count, seed, kind="training", least=0.3, most=0.6, workers=1):
    """Return `count` puzzles of a task with one answer each (count, cells), and their
    answers, as `regions.puzzles` does: the one answer is the one grid that fits the rules
    of Sudoku and has no pair of the task. With `least` and `most` 1.0, a puzzle is its
    answer. A task with no answer for these regions is a `ValueError`."""
    if name not in PAIRS:
        raise ValueError(f"There is no task `{name}`.")
    jobs = [
        (regions, name, seed, KINDS.index(kind), number, least, most)
        for number in range(count)
    ]
    if workers > 1 and count > 1:
        with multiprocessing.get_context("forkserver").Pool(workers) as pool:
            made = pool.map(_puzzle, jobs, chunksize=max(1, count // (8 * workers)))
    else:
        made = [_puzzle(job) for job in jobs]
    quiz, answers = zip(*made, strict=True)
    return np.stack(quiz), np.stack(answers)


def broken(grids, pairs, side, part=4_000_000):
    """Return for each grid (grids,) the number of the pairs that it has both candidates
    of. A cell with no digit (0) has no candidate. The count takes some grids at a time,
    so that its table of grids and pairs has `part` places at most: 4,000 grids and
    137,000 pairs at once would be a table of 4 GiB."""
    grids = np.asarray(grids)
    if not len(pairs):
        return np.zeros(len(grids), dtype=np.int64)
    first, second = np.array(pairs).T
    step = max(1, part // len(pairs))
    counts = [np.zeros(0, dtype=np.int64)]
    for begin in range(0, len(grids), step):
        some = grids[begin : begin + step]
        has = (some[:, first // side] == first % side + 1) & (
            some[:, second // side] == second % side + 1
        )
        counts.append(has.sum(axis=1))
    return np.concatenate(counts)
