"""The samples of the study. All samples are puzzles of the training set.

A sample is an array of rows of `train.csv`. The functions draw each sample with a fixed seed. Each
saved sample has its SHA-256 checksum in `samples.json`. Before a function saves a sample, it makes
sure that each row is in the training set of the project split.

The grid of a puzzle is the number of the canonical form of its solution (`arrays["grids"]` of the
split). Puzzles with the same grid number have the same solution grid after a symmetry. Each grid
gets the part A (0) or B (1) at random. All puzzles on a grid get the same part.

The samples:

- `main`: 20,000 puzzles, one puzzle on each grid: 10,000 of `forum_hardest`, 5,000 of `01_file1`
  and 5,000 of the other sources. Its rows make the subsets of `SUBSETS` by position.
- `pool`: 200,000 `forum_hardest` puzzles on grids that `main` does not use.
- `failures`: the pool puzzles that the model does not solve at the main step.
- `failures_one`: the failures with one puzzle on each grid, the first in the order of the pool.
- `late`: pool puzzles that the model solves at the main step but solves first after a late step.
- `causal_failures` and `causal_late`: random parts of `failures` and `late`.
"""

import hashlib
import json

import numpy as np

from bdh_sudoku import data, split

SEEDS = {
    "main": 72301,
    "parts": 72302,
    "pool": 72303,
    "late": 72304,
    "causal": 72305,
    "hints": 72306,
    "probes": 72307,
    "bootstrap": 72308,
    "synapses": 72309,
    "graph": 72310,
}
MAIN_COUNTS = (("forum_hardest", 10_000), ("01_file1", 5_000), ("other", 5_000))
GROUPS = tuple(name for name, _ in MAIN_COUNTS)
POOL_SIZE = 200_000
# The positions (start, stop) of the subsets in the main sample.
SUBSETS = {
    "causal_main": (0, 3_000),
    "probes": (0, 4_000),
    "synapses": (0, 8_000),
    "neurons": (8_000, 20_000),  # The choice of the synapse neurons uses only these puzzles.
    "long": (0, 10_000),
}
CAUSAL_SIZE = 3_000


def generator(name):
    """Return the random generator of one seed of `SEEDS`."""
    return np.random.Generator(np.random.PCG64(SEEDS[name]))


def checksum(rows):
    """Return the SHA-256 checksum of rows as int64."""
    return hashlib.sha256(np.asarray(rows, dtype=np.int64).tobytes()).hexdigest()


class Training:
    """The training puzzles of the project split, with the group and the grid of each row."""

    def __init__(self, train_path, split_path):
        self.puzzles = data.load_train(train_path)
        arrays, _, _ = split.load_split(split_path, split.PROJECT_SHA256)
        self.rows = np.sort(arrays["training"])
        self.grids = arrays["grids"]  # The grid number of each row of train.csv.
        self.held_out = np.concatenate([arrays["selection"], arrays["confirmation"]])
        names = self.puzzles.source_names
        kinds = [0 if "forum_hardest" in name else 1 if name == "01_file1" else 2 for name in names]
        self.groups = np.array(kinds, dtype=np.int8)[self.puzzles.sources]
        grid_count = int(self.grids.max()) + 1
        self.parts = generator("parts").integers(0, 2, size=grid_count, dtype=np.int8)

    def check(self, rows):
        """Raise an error if a row is not a training row, or if it is a held-out row."""
        rows = np.asarray(rows)
        if not np.isin(rows, self.rows).all() or np.isin(rows, self.held_out).any():
            raise ValueError("A sample has a row that is not in the training set.")

    def part(self, rows):
        """Return the grid part (0 for A, 1 for B) of each row."""
        return self.parts[self.grids[np.asarray(rows)]]

    def clues(self, rows):
        return self.puzzles.clues[np.asarray(rows)]

    def solutions(self, rows):
        return self.puzzles.solutions[np.asarray(rows)]


def first_of_each_grid(rows, grids):
    """Return the rows, in their order, without the rows on a grid of an earlier row."""
    _, first = np.unique(grids[rows], return_index=True)
    return rows[np.sort(first)]


def draw_main(training):
    """Return the main sample in its random order."""
    random = generator("main")
    used = np.zeros(int(training.grids.max()) + 1, dtype=bool)
    chosen = []
    for group, (_, count) in enumerate(MAIN_COUNTS):
        rows = training.rows[training.groups[training.rows] == group]
        rows = rows[~used[training.grids[rows]]]
        rows = first_of_each_grid(random.permutation(rows), training.grids)[:count]
        if len(rows) != count:
            raise ValueError("A group has too few grids for the main sample.")
        used[training.grids[rows]] = True
        chosen.append(rows)
    return random.permutation(np.concatenate(chosen))


def draw_pool(training, main):
    """Return the pool: random `forum_hardest` rows on grids that the main sample does not use."""
    rows = training.rows[training.groups[training.rows] == 0]
    rows = rows[~np.isin(training.grids[rows], training.grids[main])]
    return generator("pool").choice(rows, POOL_SIZE, replace=False)


def first_solved(correct):
    """Return the first step with 81 correct cells of each puzzle, or 0. `correct` is (steps, n)."""
    solved = np.asarray(correct) == 81
    return np.where(solved.any(axis=0), solved.argmax(axis=0) + 1, 0)


def draw_failures(pool, correct):
    """Return the failures, the late set, the late step and the two causal sets.

    `correct` (steps, n) has the correct cells of each pool puzzle at each step. The last step is
    the main step. The late set has the size of the failure set. Its puzzles are solved at the main
    step, and they are solved first after the late step T. T is the largest step with enough of
    these puzzles.
    """
    correct = np.asarray(correct)
    solved_end = correct[-1] == 81
    first = first_solved(correct)
    failures = pool[~solved_end]
    late_step = 0
    for step in range(correct.shape[0], 0, -1):
        if (solved_end & (first > step)).sum() >= len(failures):
            late_step = step
            break
    candidates = pool[solved_end & (first > late_step)]
    late = generator("late").choice(candidates, len(failures), replace=False)
    random = generator("causal")
    size = min(CAUSAL_SIZE, len(failures))
    causal_failures = random.choice(failures, size, replace=False)
    causal_late = random.choice(late, size, replace=False)
    return failures, late, late_step, causal_failures, causal_late


def save(folder, name, rows, training, extra=None):
    """Save a sample and its checksum. A saved sample does not change."""
    training.check(rows)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.npy"
    if path.exists():
        raise FileExistsError(f"The sample {name} exists. A saved sample does not change.")
    np.save(path, np.asarray(rows, dtype=np.int64))
    record_path = folder / "samples.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    record[name] = {"rows": len(rows), "sha256": checksum(rows), **(extra or {})}
    record_path.write_text(json.dumps(record, indent=1) + "\n")


def load(folder, name):
    """Return a saved sample. If its checksum is not the saved checksum, raise an error."""
    rows = np.load(folder / f"{name}.npy")
    record = json.loads((folder / "samples.json").read_text())[name]
    if checksum(rows) != record["sha256"]:
        raise ValueError(f"The sample {name} is different from its saved checksum.")
    return rows


def subset(main, name):
    """Return the rows of the main sample that make the subset `name`."""
    start, stop = SUBSETS[name]
    return main[start:stop]


def untrained_set(main):
    """Return the puzzles of the untrained model: the probe puzzles, then 4,000 neuron puzzles."""
    start = SUBSETS["neurons"][0]
    return np.concatenate([subset(main, "probes"), main[start : start + 4_000]])
