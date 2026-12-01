"""The symmetries of Sudoku.

A symmetry can do these operations:

- It can transpose the grid.
- It can change the order of the bands, and the order of the rows in each band.
- It can change the order of the stacks, and the order of the columns in each stack.
- It can exchange the digits.

There are 2 · 6^8 = 3,359,232 symmetries of the cells and 9! = 362,880 of the digits. A symmetry
has two tensors, and n symmetries have the shapes (n, 81) and (n, 10):

- `cells`: cell `k` of the new grid gets its digit from cell `cells[k]` of the old grid.
- `digits`: the digit `d` becomes `digits[d]`. An empty cell (0) stays empty.
"""

import torch


def cell_symmetries(transpose, rows, columns):
    """Return the tensor `cells` (n, 81).

    If `transpose` (n) is True, the symmetry first transposes the grid. After that, row `i` of the
    new grid is row `rows[i]`, and column `j` is column `columns[j]`. `rows` and `columns` have the
    shape (n, 9). They must keep the bands and the stacks together.
    """
    straight = 9 * rows[:, :, None] + columns[:, None, :]
    turned = rows[:, :, None] + 9 * columns[:, None, :]
    return torch.where(transpose[:, None, None], turned, straight).flatten(1)


def random_orders(n, size, generator):
    """Return n random orders (n, size) of the numbers 0 to `size` - 1. Each has the same chance.

    The order comes from random numbers. Equal numbers change the chances. Thus the function draws
    new numbers for each order with equal numbers.
    """

    def random(rows):
        options = {"generator": generator, "device": generator.device}
        return torch.rand(rows, size, dtype=torch.float64, **options)

    numbers = random(n)
    while True:
        ordered, orders = numbers.sort(dim=1)
        equal = (ordered[:, 1:] == ordered[:, :-1]).any(dim=1)
        if not equal.any():
            return orders
        numbers[equal] = random(int(equal.sum()))


def random_symmetries(n, generator):
    """Return `cells` and `digits` of n random symmetries. Each symmetry has the same chance.

    The tensors are on the device of the `torch.Generator`.
    """

    def random_lines():
        blocks = random_orders(n, 3, generator)
        lines = random_orders(3 * n, 3, generator).reshape(n, 3, 3)
        return (3 * blocks[:, :, None] + lines).flatten(1)

    transpose = random_orders(n, 2, generator)[:, 0] == 1
    cells = cell_symmetries(transpose, random_lines(), random_lines())
    digits = torch.zeros(n, 10, dtype=torch.long, device=generator.device)
    digits[:, 1:] = random_orders(n, 9, generator) + 1
    return cells, digits


def apply_symmetries(grids, cells, digits):
    """Apply one symmetry to each grid of a tensor (n, 81). Return int64 grids."""
    return digits.gather(1, grids.long().gather(1, cells))
