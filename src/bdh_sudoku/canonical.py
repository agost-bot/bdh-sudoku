"""The canonical form of a solution grid.

The canonical form is the smallest grid that the symmetries of `symmetry.py` can make from a
solution. If a symmetry makes one solution from a second solution, they have the same form. If not,
their forms are different. Solutions with the same form have the same solution grid.

The C code is in `minlex.c`. The module compiles it with `gcc` when a process first needs it.
"""

import ctypes
import functools
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from bdh_sudoku.grid import grid_keys, is_valid_solution, map_batches

SOURCE = Path(__file__).with_name("minlex.c")


@functools.cache
def _library():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "minlex.so"
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", path, SOURCE], check=True)
        library = ctypes.CDLL(str(path))
    grids = np.ctypeslib.ndpointer(np.uint8, ndim=2, flags="C_CONTIGUOUS")
    library.canonical_forms.argtypes = [ctypes.c_int64, grids, grids]
    library.canonical_forms.restype = None
    return library


def canonical_forms(solutions):
    """Return the canonical form of each solution (n, 81)."""
    library = _library()

    def work(part):
        # The C code reads and writes exactly 81 bytes for each grid. Thus the test of the shape
        # and of the values comes before the conversion and the C code.
        if not is_valid_solution(part).all():
            raise ValueError("A grid is not a valid solution. It has no canonical form.")
        part = np.ascontiguousarray(part, dtype=np.uint8)
        forms = np.empty_like(part)
        library.canonical_forms(len(part), part, forms)
        return forms

    # ctypes lets the other threads work during the C function.
    return map_batches(work, np.asarray(solutions), size=1024)


def grid_numbers(solutions):
    """Return the number of the solution grid of each solution.

    The numbers start at 0 and follow the byte order of the canonical forms. Do not compare the
    numbers of two calls. The same number can be a different grid.
    """
    return np.unique(grid_keys(canonical_forms(solutions)), return_inverse=True)[1]
