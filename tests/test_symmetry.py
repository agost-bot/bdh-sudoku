"""Tests of the Sudoku symmetries, and of their effect on the canonical form.

With many random symmetries, the tests find no difference from equal chances. They count the orders
of the rows and of the columns, and the pairs of two parts. They also count the different orders of
the digits, and the different combinations of the orders of the rows and of the columns.
"""

from itertools import combinations, permutations, product

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku.canonical import canonical_forms
from bdh_sudoku.grid import clues_agree, is_valid_solution
from bdh_sudoku.symmetry import (
    apply_symmetries,
    cell_symmetries,
    random_orders,
    random_symmetries,
)

SOLUTIONS = random_solutions(40, seed=1)
FORMS = canonical_forms(SOLUTIONS)
LINES = torch.arange(9)
DIGITS = torch.arange(10)


def exchange(order, first, second):
    order = order.clone()
    order[first], order[second] = order[second].clone(), order[first].clone()
    return order


# These operations together make each symmetry. They are the transpose and the exchange of two
# lines in a block, two blocks, or two digits.
LINE_ORDERS = [
    exchange(LINES, 3 * block + i, 3 * block + i + 1) for block in range(3) for i in range(2)
]
LINE_ORDERS += [LINES[[3, 4, 5, 0, 1, 2, 6, 7, 8]], LINES[[0, 1, 2, 6, 7, 8, 3, 4, 5]]]
OPERATIONS = {"transpose": (True, LINES, LINES, DIGITS)}
OPERATIONS |= {f"rows {o.tolist()}": (False, o, LINES, DIGITS) for o in LINE_ORDERS}
OPERATIONS |= {f"columns {o.tolist()}": (False, LINES, o, DIGITS) for o in LINE_ORDERS}
OPERATIONS |= {
    f"digits {d} and {d + 1}": (False, LINES, LINES, exchange(DIGITS, d, d + 1))
    for d in range(1, 9)
}


def orders_of(numbers):
    """Return the number of each order (n, 3) of the numbers 0, 1 and 2."""
    return (numbers * torch.tensor([9, 3, 1])).sum(dim=1)


def apply(grids, cells, digits):
    return apply_symmetries(torch.from_numpy(grids), cells, digits).numpy()


@pytest.mark.parametrize("name", OPERATIONS)
def test_each_operation_keeps_the_solution_valid_and_its_form(name):
    transpose, rows, columns, digits = OPERATIONS[name]
    n = len(SOLUTIONS)
    cells = cell_symmetries(
        torch.full((n,), transpose), rows.expand(n, 9), columns.expand(n, 9)
    )
    new = apply(SOLUTIONS, cells, digits.expand(n, 10))
    assert (new != SOLUTIONS).any(axis=1).all()
    assert is_valid_solution(new).all()
    np.testing.assert_array_equal(canonical_forms(new), FORMS)


def test_operations_have_the_correct_effect():
    grid = np.arange(81).reshape(9, 9)
    rows = torch.tensor([[4, 3, 5, 8, 6, 7, 0, 1, 2]])
    columns = torch.tensor([[1, 2, 0, 3, 5, 4, 6, 7, 8]])
    straight = cell_symmetries(torch.tensor([False]), rows, columns).reshape(9, 9).numpy()
    turned = cell_symmetries(torch.tensor([True]), rows, columns).reshape(9, 9).numpy()
    np.testing.assert_array_equal(straight, grid[rows[0]][:, columns[0]])
    np.testing.assert_array_equal(turned, grid.T[rows[0]][:, columns[0]])


def test_random_symmetries_keep_the_puzzle_and_the_form():
    generator = torch.Generator().manual_seed(2)
    clues = random_clues(SOLUTIONS, seed=3)
    for _ in range(25):
        cells, digits = random_symmetries(len(SOLUTIONS), generator)
        new_solutions, new_clues = apply(SOLUTIONS, cells, digits), apply(clues, cells, digits)
        assert is_valid_solution(new_solutions).all()
        assert clues_agree(new_clues, new_solutions).all()
        np.testing.assert_array_equal((new_clues > 0).sum(1), (clues > 0).sum(1))
        np.testing.assert_array_equal(canonical_forms(new_solutions), FORMS)


def test_random_symmetries_have_the_same_chance():
    # The test gets the parts of each symmetry from the tensor `cells`.
    n = 129_600
    cells, digits = random_symmetries(n, torch.Generator().manual_seed(4))
    grid = cells.reshape(n, 9, 9)
    transpose = grid[:, 0, 1] // 9 != grid[:, 0, 0] // 9
    grid = torch.where(transpose[:, None, None], grid.mT, grid)
    columns, rows = grid[:, 0, :] % 9, grid[:, :, 0] // 9
    rows, columns = (
        torch.where(transpose[:, None], columns, rows),
        torch.where(transpose[:, None], rows, columns),
    )
    assert (digits[:, 0] == 0).all()
    assert abs(transpose.float().mean() - 0.5) < 5 * (0.25 / n) ** 0.5

    blocks = list(permutations(range(3)))
    orders = {
        tuple(3 * band[i // 3] + inside[i // 3][i % 3] for i in range(9))
        for band, *inside in product(blocks, repeat=4)
    }
    for lines in (rows, columns):
        found, counts = torch.unique(lines, dim=0, return_counts=True)
        assert {tuple(order) for order in found.tolist()} == orders
        assert len(orders) == 1296
        # Each order has a mean of 100 uses. The standard deviation is almost 10.
        assert counts.min() > 50 and counts.max() < 150
    assert (digits[:, 1:].sort(dim=1).values == torch.arange(1, 10)).all()

    # Each pair of these parts has a table of its combinations. If two parts depend on each other,
    # a combination has too many or too few uses.
    parts = {"transpose": transpose.long()}
    for name, lines in (("rows", rows), ("columns", columns)):
        parts[f"{name}: order of the blocks"] = orders_of(lines[:, ::3] // 3)
        for block in range(3):
            inside = lines[:, 3 * block : 3 * block + 3] % 3
            parts[f"{name}: order in block {block}"] = orders_of(inside)
    parts |= {f"digit {digit}": digits[:, digit] for digit in range(1, 10)}
    # Number the values of each part from 0. No part has more than 9 values.
    numbers = {name: torch.unique(part, return_inverse=True) for name, part in parts.items()}
    for (first, (a_values, a)), (second, (b_values, b)) in combinations(numbers.items(), 2):
        counts = torch.bincount(9 * a + b)
        counts = counts[counts > 0]
        both_digits = first.startswith("digit") and second.startswith("digit")
        cases = 9 * 8 if both_digits else len(a_values) * len(b_values)
        assert len(counts) == cases, (first, second)
        limit = 5 * (n * (1 / cases) * (1 - 1 / cases)) ** 0.5
        assert (counts - n / cases).abs().max() < limit, (first, second)
    sizes = {len(values) for values, _ in numbers.values()}
    assert len(numbers) == 1 + 2 * 4 + 9 and sizes == {2, 6, 9}

    # If some orders are not possible, the number of different orders is too small. The mean
    # number of different orders in n draws from N orders is N · (1 - (1 - 1 / N)^n).
    line_orders = torch.cat([rows, columns], dim=1)
    for orders, cases in ((digits[:, 1:], 362_880), (line_orders, 1296**2)):
        expected = cases * (1 - (1 - 1 / cases) ** n)
        assert abs(len(orders.unique(dim=0)) - expected) < 600


@pytest.mark.parametrize("size", [2, 3, 4])
def test_equal_random_numbers_do_not_change_the_chances(monkeypatch, size):
    # These random numbers have only 5 values. Thus many orders have equal numbers at first.
    real, calls = torch.rand, []

    def few_values(*args, **kwargs):
        calls.append(args)
        return (5 * real(*args, **kwargs)).floor()

    monkeypatch.setattr(torch, "rand", few_values)
    n = 60_000
    orders = random_orders(n, size, torch.Generator().manual_seed(6))
    assert len(calls) > 1
    assert (orders.sort(dim=1).values == torch.arange(size)).all()
    counts = orders.unique(dim=0, return_counts=True)[1]
    cases = len(list(permutations(range(size))))
    assert len(counts) == cases
    limit = 5 * (n * (1 / cases) * (1 - 1 / cases)) ** 0.5
    assert (counts - n / cases).abs().max() < limit


def test_same_seed_gives_the_same_symmetries():
    first = random_symmetries(5, torch.Generator().manual_seed(5))
    second = random_symmetries(5, torch.Generator().manual_seed(5))
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
