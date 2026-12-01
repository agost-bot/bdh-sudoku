"""The data exploration: the totals that the notebook shows.

The results have only totals, and no puzzle. A key of a histogram is a value, and its number is the
number of items with this value.
"""

import numpy as np

from bdh_sudoku.data import count_duplicates, count_wrong_solutions
from bdh_sudoku.grid import map_batches
from bdh_sudoku.propagation import fill_cells


def _histogram(values):
    values, counts = np.unique(values, return_counts=True)
    return {str(value): int(count) for value, count in zip(values, counts, strict=True)}


def rating_bins(ratings):
    """Return the first rating of the bin of each rating. The bins start at 0, 1, 2, 4, 8, ..."""
    starts = np.concatenate([[0], 1 << np.arange(63)])
    return starts[np.searchsorted(starts, ratings, side="right") - 1]


def before_split(puzzles, grids):
    """Return the totals of all puzzles. `grids` has the number of each puzzle's solution grid."""
    per_grid = np.bincount(grids)
    # Each pair of a source and a grid is in this array one time.
    pairs = np.unique(puzzles.sources * len(per_grid) + grids)
    pair_sources, pair_grids = np.divmod(pairs, len(per_grid))
    shared = np.bincount(pair_grids) > 1
    sources = {}
    for position, name in enumerate(puzzles.source_names):
        source_grids = pair_grids[pair_sources == position]
        sources[name] = {
            "puzzles": int((puzzles.sources == position).sum()),
            "grids": len(source_grids),
            "grids_also_in_other_sources": int(shared[source_grids].sum()),
        }
    return {
        "puzzles": len(grids),
        "grids": len(per_grid),
        "grids_in_more_than_one_source": int(shared.sum()),
        **count_wrong_solutions(puzzles),
        "duplicate_puzzles": count_duplicates(puzzles),
        "sources": sources,
        "puzzles_on_each_grid": _histogram(per_grid),
        "clue_counts": _histogram((puzzles.clues > 0).sum(axis=1)),
        "rating_bins": _histogram(rating_bins(puzzles.ratings)),
    }


def after_split(puzzles, rows):
    """Return the totals of the training puzzles, for each source and for all sources."""
    clues, sources = puzzles.clues[rows], puzzles.sources[rows]
    columns = {
        "clue_counts": (clues > 0).sum(axis=1),
        "rating_bins": rating_bins(puzzles.ratings[rows]),
    }
    solved = {
        name: map_batches(lambda part: (fill_cells(part, locked) > 0).all(axis=1), clues)
        for name, locked in (
            ("solved_by_singles", False),
            ("solved_by_singles_and_locked_candidates", True),
        )
    }

    def totals(mask):
        return {
            "puzzles": int(mask.sum()),
            **{name: _histogram(values[mask]) for name, values in columns.items()},
            **{name: int(values[mask].sum()) for name, values in solved.items()},
        }

    names = puzzles.source_names
    return {
        "all": totals(np.ones(len(rows), dtype=bool)),
        "sources": {name: totals(sources == i) for i, name in enumerate(names)},
    }
