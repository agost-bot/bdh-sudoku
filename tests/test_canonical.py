"""Tests of the canonical form with a different search, and tests of the grid functions."""

from itertools import permutations, product

import numpy as np
import pytest
import torch
from made_up import SYMMETRIC_SOLUTION, random_solutions

from bdh_sudoku.canonical import canonical_forms, grid_numbers
from bdh_sudoku.grid import UNITS, clues_agree, grid_keys, is_valid_solution
from bdh_sudoku.symmetry import apply_symmetries, random_symmetries


def smallest_grid(solution):
    """Return the smallest grid of all 3,359,232 symmetries of the cells.

    For each of them, the digits get new names in the order of their first cells. This search does
    not use the C code or its properties of a solution.
    """
    blocks = list(permutations(range(3)))
    orders = np.array(
        [
            [3 * band[i // 3] + inside[i // 3][i % 3] for i in range(9)]
            for band, *inside in product(blocks, repeat=4)
        ]
    )
    assert orders.shape == (1296, 9)
    best = None
    for grid in (solution.reshape(9, 9), solution.reshape(9, 9).T):
        for rows in orders:
            # Each line of `new` is one order of the columns.
            new = grid[rows][:, orders].swapaxes(0, 1).reshape(1296, 81)
            first_cell = np.stack([(new == digit).argmax(axis=1) for digit in range(1, 10)], axis=1)
            names = first_cell.argsort(axis=1).argsort(axis=1) + 1
            new = np.take_along_axis(names, new.astype(np.int64) - 1, axis=1).astype(np.uint8)
            smallest = min(grid_keys(new))
            best = smallest if best is None else min(best, smallest)
    return np.frombuffer(best, dtype=np.uint8)


@pytest.mark.parametrize("solution", [SYMMETRIC_SOLUTION, *random_solutions(2, seed=10)])
def test_form_is_the_smallest_grid_of_all_symmetries(solution):
    assert is_valid_solution(solution[None]).all()
    np.testing.assert_array_equal(canonical_forms(solution[None])[0], smallest_grid(solution))


def test_form_is_a_valid_solution_and_its_own_form():
    forms = canonical_forms(random_solutions(50, seed=11))
    assert is_valid_solution(forms).all()
    np.testing.assert_array_equal(canonical_forms(forms), forms)


def test_grid_numbers_find_the_copies_and_follow_the_byte_order():
    solutions = random_solutions(60, seed=12)
    generator = torch.Generator().manual_seed(13)
    copies = [solutions]
    for _ in range(30):
        cells, digits = random_symmetries(len(solutions), generator)
        new = apply_symmetries(torch.from_numpy(solutions), cells, digits)
        copies.append(new.numpy().astype(np.uint8))
    # This is more than one batch of the C function.
    numbers = grid_numbers(np.concatenate(copies)).reshape(len(copies), len(solutions))
    assert (numbers == numbers[0]).all()
    forms = [form.tobytes() for form in canonical_forms(solutions)]
    assert len(set(forms)) == len(solutions)
    np.testing.assert_array_equal(numbers[0], [sorted(forms).index(form) for form in forms])


def test_canonical_form_needs_a_valid_solution():
    solutions = random_solutions(2, seed=14)
    solutions[1, [0, 1]] = solutions[1, [1, 0]]
    with pytest.raises(ValueError, match="not a valid solution"):
        canonical_forms(solutions)


@pytest.mark.parametrize("width", [80, 82])
def test_canonical_form_needs_81_cells(width):
    solutions = np.resize(random_solutions(3, seed=14), (3, width))
    for function in (canonical_forms, is_valid_solution):
        with pytest.raises(ValueError, match="shape"):
            function(solutions)
        with pytest.raises(ValueError, match="shape"):
            function(solutions[0])


def test_canonical_form_needs_whole_numbers_and_no_round_off_of_them():
    solutions = random_solutions(3, seed=14)
    np.testing.assert_array_equal(
        canonical_forms(solutions.astype(np.int64)), canonical_forms(solutions)
    )
    for function in (canonical_forms, is_valid_solution):
        with pytest.raises(ValueError, match="whole numbers"):
            function(solutions + 0.5)
    # In 8 bits, this number is the correct digit.
    too_large = solutions.astype(np.int64)
    too_large[1, 4] += 256
    with pytest.raises(ValueError, match="not a valid solution"):
        canonical_forms(too_large)


def test_units_are_the_rows_columns_and_boxes():
    cells = [divmod(cell, 9) for cell in range(81)]
    expected = [{9 * r + c for r, c in cells if r == i} for i in range(9)]
    expected += [{9 * r + c for r, c in cells if c == i} for i in range(9)]
    expected += [{9 * r + c for r, c in cells if 3 * (r // 3) + c // 3 == i} for i in range(9)]
    assert [set(unit) for unit in UNITS.tolist()] == expected


@pytest.mark.parametrize("value", [0, 10, 255])
def test_digit_out_of_range_is_not_valid(value):
    solutions = random_solutions(2, seed=15)
    solutions[0, 40] = value
    assert is_valid_solution(solutions).tolist() == [False, True]


def test_each_unit_must_have_all_digits():
    # The exchange of two cells in one row changes two columns. With two boxes, it changes them too.
    solution = random_solutions(1, seed=16)[0]
    for first, second in ((0, 1), (0, 8), (0, 9), (0, 72)):
        wrong = solution.copy()
        wrong[[first, second]] = wrong[[second, first]]
        assert not is_valid_solution(wrong[None])[0]
    # In each of these grids, one type of unit is wrong. The two other types are correct.
    rows, columns = np.divmod(np.arange(81), 9)
    only_boxes_wrong = (1 + (rows + columns) % 9).reshape(9, 9)
    only_columns_wrong = (1 + (rows % 3 + 3 * (columns % 3) + columns // 3) % 9).reshape(9, 9)
    for grid, wrong_type in (
        (only_columns_wrong.T, 0),
        (only_columns_wrong, 1),
        (only_boxes_wrong, 2),
    ):
        correct = [
            all(len(set(grid.reshape(81)[unit])) == 9 for unit in UNITS[9 * k : 9 * k + 9])
            for k in range(3)
        ]
        assert correct == [k != wrong_type for k in range(3)]
        assert not is_valid_solution(grid.reshape(1, 81))[0]


def test_clues_must_agree_with_the_solution():
    solutions = random_solutions(2, seed=17)
    clues = np.where(np.arange(81) < 30, solutions, 0).astype(np.uint8)
    clues[1, 5] = clues[1, 5] % 9 + 1
    assert clues_agree(clues, solutions).tolist() == [True, False]
