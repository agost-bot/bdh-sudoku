"""The cells and units of a Sudoku grid, and the tests of grids.

A grid has 81 digits in row order. The digit 0 is an empty cell. An array of grids has the shape
(n, 81).
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

_CELLS = np.arange(81).reshape(9, 9)
_BOXES = _CELLS.reshape(3, 3, 3, 3).swapaxes(1, 2).reshape(9, 9)

# The 27 units are the 9 rows, the 9 columns and the 9 boxes. Each line has the 9 cells of a unit.
UNITS = np.concatenate([_CELLS, _CELLS.T, _BOXES])

# Each line has the 3 units of a cell.
UNITS_OF_CELL = np.array([np.flatnonzero((UNITS == cell).any(axis=1)) for cell in range(81)])


def is_valid_solution(grids):
    """Return True for each grid that has each digit from 1 to 9 one time in each unit.

    If the grids are not whole numbers with the shape (n, 81), raise an error.
    """
    grids = np.asarray(grids)
    if grids.ndim != 2 or grids.shape[1] != 81 or grids.dtype.kind not in "iu":
        raise ValueError("The grids must be whole numbers with the shape (n, 81).")
    in_range = (grids >= 1) & (grids <= 9)
    bits = np.where(in_range, 1 << np.where(in_range, grids, 0).astype(np.int16), 0)
    units = np.bitwise_or.reduce(bits[:, UNITS], axis=2)
    return (units == 0b1111111110).all(axis=1)


def clues_agree(clues, solutions):
    """Return True for each puzzle whose clues are the same as the digits of its solution."""
    return ((clues == 0) | (clues == solutions)).all(axis=1)


def map_batches(function, *arrays, size=4096):
    """Return the joined results of a function that gets batches of the arrays, with threads."""
    starts = range(0, max(len(arrays[0]), 1), size)
    with ThreadPoolExecutor() as pool:
        parts = pool.map(lambda i: function(*(array[i : i + size] for array in arrays)), starts)
        return np.concatenate(list(parts))


def grid_keys(grids):
    """Return one string of 81 bytes for each grid. The order of the strings is the byte order."""
    grids = np.ascontiguousarray(grids, dtype=np.uint8)
    return grids.view("S81").reshape(len(grids))
