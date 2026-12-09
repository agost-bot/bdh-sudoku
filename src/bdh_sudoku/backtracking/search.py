"""The same backtracking search as the model, as a normal program.

The tests use it to check the model. It has the same rules, the same choice of the guess and the
same order of the guesses. Thus it makes the same guesses and takes back the same guesses.

The search keeps one table `alive` (cells, side). An entry is True if the digit is still a
candidate of the cell.
"""

import numpy as np

from bdh_sudoku.backtracking.circuit import units


def _conflict(alive, unit_cells):
    """Return True if a cell has no candidate or a unit has no place for a digit."""
    return not alive.any(axis=1).all() or not alive[unit_cells].any(axis=1).all()


def _propagate(alive, unit_cells, peers):
    """Remove candidates with the two rules until nothing changes or a conflict shows."""
    while not _conflict(alive, unit_cells):
        placed = alive & (alive.sum(axis=1, keepdims=True) == 1)
        in_units = alive[unit_cells]  # (units, places, digits)
        only_place = in_units & (in_units.sum(axis=1, keepdims=True) == 1)
        unit, place, digit = np.nonzero(only_place)
        placed[unit_cells[unit, place], digit] = True
        new = alive.copy()
        for cell, digit in zip(*np.nonzero(placed), strict=True):
            new[peers[cell], digit] = False
            keep = new[cell, digit]
            new[cell] = False
            new[cell, digit] = keep
        if (new == alive).all():
            return
        alive[:] = new


def search(clues, order=3):
    """Return the solution (cells,), the number of guesses and the number taken back.

    The solution is None if the puzzle has no solution.
    """
    side = order * order
    cells = side * side
    unit_cells = units(order)
    peers = [
        np.setdiff1d(unit_cells[(unit_cells == cell).any(axis=1)].ravel(), [cell])
        for cell in range(cells)
    ]
    clues = np.asarray(clues).reshape(cells)
    alive = np.ones((cells, side), dtype=bool)
    given = np.flatnonzero(clues)
    alive[given] = False
    alive[given, clues[given] - 1] = True
    stack = []  # For each level: the table before the guess, and the guess.
    pushes = pops = 0
    _propagate(alive, unit_cells, peers)
    while True:
        if _conflict(alive, unit_cells):
            if not stack:
                return None, pushes, pops
            alive, (cell, digit) = stack.pop()
            pops += 1
            alive[cell, digit] = False
        else:
            counts = alive.sum(axis=1)
            if (counts == 1).all():
                return (alive.argmax(axis=1) + 1).astype(np.uint8), pushes, pops
            pairs = np.flatnonzero(counts == 2)
            cell = pairs[0] if len(pairs) else np.flatnonzero(counts > 1)[0]
            digit = alive[cell].argmax()
            stack.append((alive.copy(), (cell, digit)))
            pushes += 1
            alive[cell] = False
            alive[cell, digit] = True
        _propagate(alive, unit_cells, peers)
