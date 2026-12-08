"""The conditions of the study: changes of the puzzles, of the batch size and of the layers.

A condition has a name and these parts:

- `change`: the change of the layers (`layers.Change`). With no change, the step is `model.step`.
- `copy`: if True, the step is the copy `layers.step` also with no change. Job J0 uses it to show
  that the copy gives the same answers as the model.
- `batch_size`: the number of puzzles in a batch.
- `puzzles`: the change of the puzzles. "plain" keeps them. "sym" gives each puzzle one random
  symmetry and digit exchange. "hint1_k" adds the solution digit in one random empty cell (draw k).
  "hint_conf" and "hint_low" add the solution digit in the wrong empty cell with the largest or the
  smallest confidence in the base run of the same set.
- `model`: "official" or "untrained".
- `steps`: the number of steps, or None for the steps of the job.
"""

import dataclasses
import functools

import numpy as np
import torch

from bdh_sudoku.interpretability import layers
from bdh_sudoku.interpretability.layers import Change
from bdh_sudoku.interpretability.samples import SEEDS
from bdh_sudoku.score import BATCH_SIZE
from bdh_sudoku.symmetry import apply_symmetries, random_symmetries

SYMMETRY_SEED = 7_230_610


@dataclasses.dataclass(frozen=True)
class Condition:
    """One condition of a job. The default is the unchanged official model."""

    name: str
    change: Change = Change()
    copy: bool = False
    batch_size: int = BATCH_SIZE
    puzzles: str = "plain"
    model: str = "official"
    steps: int | None = None


def step_function(model, condition, device):
    """Return the step of a condition, compiled on a graphics processing unit as in the scores."""
    if condition.change == Change() and not condition.copy:
        function = model.step
    else:
        function = functools.partial(layers.step, model, change=condition.change)
    if device.type == "cuda":
        function = torch.compile(function, dynamic=False)
    return function


def hint_one(clues, solutions, draw):
    """Return the clues with the solution digit in one random empty cell of each puzzle.

    The draw k uses the generator PCG64([hint seed, k]). Each empty cell of a puzzle has the same
    chance. A puzzle with no empty cell does not change.
    """
    clues = np.array(clues, copy=True)
    generator = np.random.Generator(np.random.PCG64([SEEDS["hints"], draw]))
    chances = generator.random(len(clues))
    empty = clues == 0
    counts = empty.sum(axis=1)
    place = np.minimum((chances * counts).astype(np.int64), np.maximum(counts - 1, 0))
    cells = np.argmax(np.cumsum(empty, axis=1) > place[:, None], axis=1)
    rows = np.flatnonzero(counts > 0)
    clues[rows, cells[rows]] = solutions[rows, cells[rows]]
    return clues


def hint_by_confidence(clues, solutions, answers, log_confidences, largest):
    """Return the clues with the solution digit in one wrong empty cell, and the changed puzzles.

    The cell is the wrong empty cell with the largest (or the smallest) log confidence of the base
    run.
    If two cells have the same confidence, the cell with the lower number gets the digit. A puzzle
    with no wrong empty cell does not change.
    """
    clues = np.array(clues, copy=True)
    wrong = (clues == 0) & (answers != solutions)
    values = np.asarray(log_confidences, dtype=np.float64)
    if largest:
        cells = np.argmax(np.where(wrong, values, -np.inf), axis=1)
    else:
        cells = np.argmin(np.where(wrong, values, np.inf), axis=1)
    changed = wrong.any(axis=1)
    rows = np.flatnonzero(changed)
    clues[rows, cells[rows]] = solutions[rows, cells[rows]]
    return clues, changed


def symmetric(clues, solutions):
    """Return the puzzles and solutions after one random symmetry of each puzzle."""
    generator = torch.Generator().manual_seed(SYMMETRY_SEED)
    cells, digits = random_symmetries(len(clues), generator)
    grids = (torch.from_numpy(np.asarray(g)) for g in (clues, solutions))
    new = [apply_symmetries(grid, cells, digits) for grid in grids]
    return tuple(grid.numpy().astype(np.asarray(clues).dtype) for grid in new)


def change_puzzles(condition, clues, solutions, base=None):
    """Return the clues and solutions of a condition, and the puzzles that the condition changed.

    `base` has the answers and log confidences of the base run at the last step. Only the hints by
    confidence need it.
    """
    kind = condition.puzzles
    if kind == "plain":
        return clues, solutions, np.zeros(len(clues), dtype=bool)
    if kind == "sym":
        new_clues, new_solutions = symmetric(clues, solutions)
        return new_clues, new_solutions, np.ones(len(clues), dtype=bool)
    if kind.startswith("hint1_"):
        new = hint_one(clues, solutions, int(kind.removeprefix("hint1_")))
        return new, solutions, (new != clues).any(axis=1)
    if kind in ("hint_conf", "hint_low"):
        new, changed = hint_by_confidence(
            clues, solutions, base["answers"], base["log_confidences"], kind == "hint_conf"
        )
        return new, solutions, changed
    raise ValueError(f"The puzzle change {kind} is not known.")
