"""Made-up Sudoku data for the tests."""

import csv

import numpy as np
import torch

from bdh_sudoku.data import COLUMNS, Puzzles
from bdh_sudoku.symmetry import apply_symmetries, random_symmetries

SOURCE_NAMES = [
    "puzzles0_made_up",
    "puzzles3_forum_hardest_made_up",
    "puzzles5_forum_hardest_1905_11+",
    "puzzles6_forum_hardest_1106",
]

# This solution has 648 symmetries that do not change it.
_ROWS, _COLUMNS = np.divmod(np.arange(81), 9)
SYMMETRIC_SOLUTION = (
    1 + (_ROWS // 3 + _COLUMNS % 3) % 3 + 3 * ((_ROWS % 3 + _COLUMNS // 3) % 3)
).astype(np.uint8)


def random_solution(rng):
    """Return one random valid solution. The solutions do not all have the same chance."""
    cells = [0] * 81

    def fill(cell):
        if cell == 81:
            return True
        row, column = divmod(cell, 9)
        corner = 27 * (row // 3) + 3 * (column // 3)
        used = set(cells[9 * row : 9 * row + 9]) | set(cells[column::9])
        used |= {cells[corner + 9 * i + j] for i in range(3) for j in range(3)}
        for digit in rng.permutation(9) + 1:
            if digit not in used:
                cells[cell] = int(digit)
                if fill(cell + 1):
                    return True
        cells[cell] = 0
        return False

    fill(0)
    return np.array(cells, dtype=np.uint8)


def random_solutions(n, seed):
    """Return n random valid solutions (n, 81)."""
    rng = np.random.default_rng(seed)
    return np.stack([random_solution(rng) for _ in range(n)])


def random_clues(solutions, seed, smallest=22, largest=45):
    """Return puzzles with random clues of the solutions. A puzzle can have more solutions."""
    rng = np.random.default_rng(seed)
    order = rng.random(solutions.shape).argsort(axis=1).argsort(axis=1)
    counts = rng.integers(smallest, largest + 1, size=(len(solutions), 1))
    return np.where(order < counts, solutions, 0).astype(np.uint8)


def made_up_puzzles(n_grids, seed):
    """Return made-up puzzles and the true number of the grid of each puzzle.

    Each grid has 1 to 5 puzzles. Each puzzle has a random symmetry, a random source and random
    clues. The numbers of the grids have no relation to their canonical forms.
    """
    rng = np.random.default_rng(seed)
    true_grids = np.repeat(np.arange(n_grids), rng.integers(1, 6, n_grids))
    true_grids = rng.permutation(true_grids)
    solutions = torch.from_numpy(random_solutions(n_grids, seed)[true_grids])
    generator = torch.Generator().manual_seed(seed)
    cells, digits = random_symmetries(len(true_grids), generator)
    solutions = apply_symmetries(solutions, cells, digits).numpy().astype(np.uint8)
    puzzles = Puzzles(
        clues=random_clues(solutions, seed),
        solutions=solutions,
        ratings=rng.integers(0, 100, len(true_grids)),
        sources=rng.choice(len(SOURCE_NAMES), len(true_grids), p=[0.5, 0.3, 0.1, 0.1]),
        source_names=SOURCE_NAMES,
    )
    return puzzles, true_grids


def write_csv(path, puzzles, columns=COLUMNS):
    """Write puzzles in the form of the dataset files."""

    def text(grid):
        return "".join(str(digit) if digit else "." for digit in grid)

    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for i, source in enumerate(puzzles.sources):
            name = puzzles.source_names[source]
            clues, solution = text(puzzles.clues[i]), text(puzzles.solutions[i])
            writer.writerow([name, clues, solution, puzzles.ratings[i]])
