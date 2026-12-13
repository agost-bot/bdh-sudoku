"""Train a chain with the method `shared` for the model of the comparison, put its weights
into the model, and compare the model with the programs.

    python module_check.py sudoku
    python module_check.py maze 16 16
    python module_check.py maze 31 31 500

The first argument is the task: sudoku (the chain `guess`) or maze (the chain `moves`). The
other blocks of the model have the weights of `trained.py` (`results/trained/weights.npz`):
this file has the weights of a maze of 16 by 16 and of 31 by 31 cells. A grid of another
size is an error before the training.

- sudoku: the next arguments are the share of the puzzles of `data/train.csv` (0.05) and the
  seed of the training (0). The puzzles are the random sample of the script of the module
  (`shared.sample`). The script does not read `data/test.csv`. The counts are those of
  `shared.compare_puzzles`: `same_guesses` is the number of puzzles, of the first 2,000, in
  which the model makes the guesses of the program.
- maze: the next arguments are the rows and the columns of the grid of the model, the
  largest number of mazes of a set (2000), and the seed of the training (0). The mazes are
  those of each set of `maze.SETS` that fits the grid. `same_moves` is the number of mazes in
  which the model makes the moves of the program.
"""

import sys
import time

import numpy as np

from bdh_sudoku.backtracking import circuit, inner, maze, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel
from bdh_sudoku.data import load_train
from bdh_sudoku.paths import REPO_DIR


def kernel_of(task, size, seed):
    """Train the chain of a task and return the kernel of the model with its weights."""
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    base = trained.load(REPO_DIR / trained.WEIGHTS_FILE)
    # Before the training: the other blocks of a model of these sizes need trained weights.
    trained.weights_of(base, size)
    training = dict(inner.TRAINING)
    training.pop("seed")
    learned, (fact,) = inner.train(
        size, model, (task,), inner.SHARED_CHAINS, seed=seed, **training
    )
    print(inner._line(fact), flush=True)
    for one in fact.get("tried", ()):
        print(f"    {one}", flush=True)
    if not learned:
        sys.exit("The chain is not solved: no weights for the model.")
    store = {trained.key(task, size): {block: table for (_, block), table in learned.items()}}
    return FastKernel(
        inner.inner_model(
            store, base, size.rows, size.columns, size.variables, size.clauses, size.order
        )
    )


def sudoku(arguments):
    share = float(arguments[0]) if arguments else 0.05
    seed = int(arguments[1]) if len(arguments) > 1 else 0
    kernel = kernel_of("sudoku", shared.Sizes(3, **shared.BASE), seed)
    puzzles = load_train(REPO_DIR / "data" / "train.csv")
    chosen = shared.sample(len(puzzles.clues), share, 0)
    alone = FastKernel(circuit.build())
    names = ("puzzles", "stopped", "solved", "same_as_alone", "compared_guesses", "same_guesses")
    counts = {name: 0 for name in names}
    for start in range(0, len(chosen), 65536):
        some = chosen[start : start + 65536]
        events = max(0, shared.EVENTS - start)
        part = shared.compare_puzzles(
            kernel, alone, puzzles.clues[some], puzzles.solutions[some], events, shared.ROUNDS
        )
        for name in names:
            counts[name] += part[name]
        print(f"puzzles of train.csv, a sample of {share}: {counts}", flush=True)


def mazes(arguments):
    rows, columns = int(arguments[0]), int(arguments[1])
    most = int(arguments[2]) if len(arguments) > 2 else 2000
    seed = int(arguments[3]) if len(arguments) > 3 else 0
    base = shared.BASE
    size = shared.Sizes(3, rows, columns, base["variables"], base["clauses"])
    kernel = kernel_of("maze", size, seed)
    for kind, set_rows, set_columns, count in maze.SETS:
        if set_rows > rows or set_columns > columns:
            continue
        make = maze.corridor_mazes if kind == "corridors" else maze.random_mazes
        # The first mazes of the set: a set makes one maze after the other.
        grids = make(min(count, most), set_rows, set_columns, maze.SEED)
        grids = np.stack([maze.fit(grid, rows, columns) for grid in grids])
        counts = shared.compare_mazes(kernel, grids, shared.ROUNDS)
        print(f"{set_rows} by {set_columns}, {kind}: {counts}", flush=True)


def main():
    start = time.monotonic()
    {"sudoku": sudoku, "maze": mazes}[sys.argv[1]](sys.argv[2:])
    print(f"{time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
