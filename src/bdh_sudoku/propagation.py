"""The simple rules: singles and locked candidates.

A candidate of an empty cell is a digit that no filled cell in its units has. The rules are:

- Naked single: if a cell has one candidate, the cell gets this digit.
- Hidden single: if a digit has one candidate cell in a unit, this cell gets the digit.
- Locked candidates: in one unit, all candidate cells of a digit can also be in a second unit. If
  they are, the other cells of the second unit lose this candidate.

The result does not depend on the order of the rules.
"""

import numpy as np

from bdh_sudoku.grid import UNITS, UNITS_OF_CELL

# Bit `d - 1` of a candidate mask is the digit `d`. This table changes a mask of one bit to a digit.
_DIGITS = np.zeros(512, dtype=np.uint8)
_DIGITS[1 << np.arange(9)] = np.arange(1, 10)


def _singles(candidates):
    """Return a mask for each cell (n, 81) with the digits that the singles give."""
    once = np.zeros((len(candidates), len(UNITS)), dtype=np.int16)
    twice = np.zeros_like(once)
    for cells in UNITS.T:
        mask = candidates[:, cells]
        twice |= once & mask
        once |= mask
    hidden = np.bitwise_or.reduce((once & ~twice)[:, UNITS_OF_CELL], axis=2) & candidates
    naked = np.where(candidates & (candidates - 1), 0, candidates)
    return hidden | naked


def _other_two(masks, axis):
    """Return the union of the two other masks along an axis of length 3."""
    return np.roll(masks, 1, axis) | np.roll(masks, 2, axis)


def _locked_in_rows(candidates):
    """Return the candidates (n, 9, 9) that the pairs of a row and a box remove."""
    # A part has the 3 cells that a row and a box share. The axes are n, band, row and stack.
    parts = np.bitwise_or.reduce(candidates.reshape(-1, 3, 3, 3, 3), axis=4)
    only_row_of_box = parts & ~_other_two(parts, 2)
    only_box_of_row = parts & ~_other_two(parts, 3)
    removed = _other_two(only_row_of_box, 3) | _other_two(only_box_of_row, 2)
    return np.repeat(removed.reshape(-1, 9, 3), 3, axis=2)


def fill_cells(clues, locked_candidates):
    """Return the grids (n, 81) after the rules fill each cell that they can fill.

    If `locked_candidates` is False, the function uses only the singles. If it finds that a puzzle
    has no solution, it raises an error. It does not find each such puzzle.
    """
    grids = np.array(clues, dtype=np.uint8)
    masks = np.where(grids > 0, 1 << (np.maximum(grids, 1).astype(np.int16) - 1), 0)
    used = np.bitwise_or.reduce(masks[:, UNITS], axis=2)
    used = np.bitwise_or.reduce(used[:, UNITS_OF_CELL], axis=2)
    candidates = np.where(grids > 0, 0, 511 & ~used).astype(np.int16)

    active = np.arange(len(grids))
    while len(active):
        old = candidates[active]
        placed = _singles(old)
        if (placed & (placed - 1)).any():
            raise ValueError("A puzzle has no solution.")
        grids[active] += _DIGITS[placed]
        used = np.bitwise_or.reduce(placed[:, UNITS], axis=2)
        used = np.bitwise_or.reduce(used[:, UNITS_OF_CELL], axis=2)
        new = np.where(placed, 0, old & ~used)
        if locked_candidates:
            rows = new.reshape(-1, 9, 9)
            removed = _locked_in_rows(rows)
            removed |= _locked_in_rows(rows.swapaxes(1, 2)).swapaxes(1, 2)
            new &= ~removed.reshape(-1, 81)
        candidates[active] = new
        active = active[(new != old).any(axis=1)]
    return grids
