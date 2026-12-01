"""Tests of the simple rules with a slow version and with known cases."""

from itertools import product

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku.grid import UNITS, clues_agree
from bdh_sudoku.propagation import _locked_in_rows, fill_cells
from bdh_sudoku.symmetry import apply_symmetries, random_symmetries

UNIT_SETS = [set(unit) for unit in UNITS.tolist()]


def fill_one(clues, locked_candidates):
    """Do one rule at a time for one puzzle. Return the grid."""
    grid = [int(digit) for digit in clues]
    candidates = [set() if digit else set(range(1, 10)) for digit in grid]

    def place(cell, digit):
        grid[cell] = digit
        candidates[cell] = set()
        for unit in UNIT_SETS:
            if cell in unit:
                for other in unit:
                    candidates[other].discard(digit)

    for cell, digit in enumerate(list(grid)):
        if digit:
            place(cell, digit)

    def one_rule():
        for cell in range(81):
            if len(candidates[cell]) == 1:
                place(cell, next(iter(candidates[cell])))
                return True
        for unit in UNIT_SETS:
            for digit in range(1, 10):
                cells = {cell for cell in unit if digit in candidates[cell]}
                if len(cells) == 1:
                    place(cells.pop(), digit)
                    return True
                if locked_candidates and cells:
                    for second in UNIT_SETS:
                        lose = {c for c in second - unit if digit in candidates[c]}
                        if second != unit and cells <= second and lose:
                            for other in lose:
                                candidates[other].remove(digit)
                            return True
        return False

    while one_rule():
        pass
    return grid


@pytest.mark.parametrize("locked_candidates", [False, True])
def test_fast_and_slow_versions_agree(locked_candidates):
    solutions = random_solutions(150, seed=20)
    clues = random_clues(solutions, seed=21)
    grids = fill_cells(clues, locked_candidates)
    expected = [fill_one(row, locked_candidates) for row in clues]
    np.testing.assert_array_equal(grids, expected)
    assert clues_agree(grids, solutions).all() and clues_agree(clues, grids).all()
    # Some puzzles are complete and some are not. Thus the test includes both cases.
    complete = (grids > 0).all(axis=1)
    assert 10 < complete.sum() < 140


def test_locked_candidates_fill_more_cells_than_singles():
    clues = random_clues(random_solutions(150, seed=20), seed=21)
    singles, locked = fill_cells(clues, False), fill_cells(clues, True)
    assert clues_agree(singles, locked).all()
    assert (locked > 0).sum() > (singles > 0).sum()


def test_symmetry_does_not_change_the_filled_cells():
    clues = random_clues(random_solutions(150, seed=22), seed=23)
    cells, digits = random_symmetries(len(clues), torch.Generator().manual_seed(24))

    def move(grids):
        return apply_symmetries(torch.from_numpy(grids), cells, digits).numpy().astype(np.uint8)

    np.testing.assert_array_equal(move(fill_cells(clues, True)), fill_cells(move(clues), True))


def test_hidden_single_fills_a_cell_with_many_candidates():
    # The digit 1 in four other places leaves only cell 8 for the digit 1 in row 0.
    clues = np.zeros((1, 81), dtype=np.uint8)
    clues[0, [9, 22, 33, 61]] = 1
    grid = fill_cells(clues, False)[0]
    assert grid[8] == 1
    assert (grid > 0).sum() == 5


def puzzle(rows):
    """Return clues (9, 9) from a dictionary of cells and digits."""
    clues = np.zeros((9, 9), dtype=np.uint8)
    for cell, digit in rows.items():
        clues[cell] = digit
    return clues


def test_locked_candidates_follow_the_definition():
    # The candidates are random, and the test compares each candidate that the rule removes.
    candidates = np.random.default_rng(25).random((200, 9, 9, 9)) < 0.15
    masks = (candidates << np.arange(9)).sum(axis=3).astype(np.int16)
    expected = np.zeros_like(candidates)
    rows = [{(r, c) for c in range(9)} for r in range(9)]
    boxes = [
        {(r, c) for r in range(9) for c in range(9) if 3 * (r // 3) + c // 3 == b}
        for b in range(9)
    ]
    for n, digit in np.ndindex(200, 9):
        found = {tuple(cell) for cell in np.argwhere(candidates[n, :, :, digit]).tolist()}
        for row, box in product(rows, boxes):
            for first, second in ((row, box), (box, row)):
                if found & first and found & first <= second:
                    for cell in second - first:
                        expected[n, *cell, digit] = True
    removed = _locked_in_rows(masks)
    np.testing.assert_array_equal(removed[..., None] >> np.arange(9) & 1, expected)
    assert 0.05 < expected.mean() < 0.95


def test_two_digits_for_one_cell_are_an_error():
    # Cell (0, 0) is the only cell for the digit 1 in row 0 and for the digit 2 in column 0.
    ones = {(1, 3): 1, (2, 6): 1, (3, 1): 1, (6, 2): 1}
    twos = {(4, 1): 2, (7, 2): 2, (1, 4): 2, (2, 7): 2}
    assert fill_cells(puzzle(ones).reshape(1, 81), False)[0, 0] == 1
    assert fill_cells(puzzle(twos).reshape(1, 81), False)[0, 0] == 2
    with pytest.raises(ValueError, match="no solution"):
        fill_cells(puzzle(ones | twos).reshape(1, 81), False)


def test_empty_input_is_possible():
    assert fill_cells(np.zeros((0, 81), dtype=np.uint8), True).shape == (0, 81)
