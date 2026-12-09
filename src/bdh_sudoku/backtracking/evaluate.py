"""Run the backtracking model on the puzzles of `train.csv` and save the results.

    python -m bdh_sudoku.backtracking.evaluate [--rounds N] [--puzzles N]

The model has no learned weights and it saw no puzzle. Thus all puzzles of `train.csv` are a test.
The script does not read `test.csv`.

The model gets a fixed number of rounds, `ROUNDS`. The fast kernel stops a run at the first round
that does not change the state. All later rounds would give the same state, thus the answer is the
answer after `ROUNDS` rounds. A puzzle that still changes after `ROUNDS` rounds is not solved.

The script writes two files. `runs/backtracking/train.npz` has one entry for each puzzle.
`results/backtracking/summary.json` has only values over sets of puzzles.
"""

import argparse
import dataclasses
import json
import time

import numpy as np

from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.backtracking.fast import FastKernel, solve
from bdh_sudoku.data import load_train
from bdh_sudoku.paths import REPO_DIR

# The number of rounds of the model. The longest run on `train.csv` is much shorter.
ROUNDS = 4_000_000

RUN_FILE = REPO_DIR / "runs" / "backtracking" / "train.npz"
SUMMARY_FILE = REPO_DIR / "results" / "backtracking" / "summary.json"

QUANTILES = (0.5, 0.9, 0.99, 0.999, 1.0)


def evaluate(fast, clues, solutions, rounds=ROUNDS, part=65536, report=print):
    """Return the arrays of the result: one entry for each puzzle."""
    parts = []
    start_time = time.monotonic()
    for start in range(0, len(clues), part):
        result = solve(fast, clues[start : start + part], rounds)
        arrays = dataclasses.asdict(result)
        del arrays["digits"]
        arrays["correct"] = (result.digits == solutions[start : start + part]).all(axis=1)
        parts.append(arrays)
        done = sum(len(arrays["correct"]) for arrays in parts)
        wrong = sum(int((~arrays["correct"]).sum()) for arrays in parts)
        report(f"{done} puzzles, {wrong} not solved, {time.monotonic() - start_time:.0f} s")
    return {name: np.concatenate([arrays[name] for arrays in parts]) for name in parts[0]}


def _spread(values):
    """Return the mean and some quantiles of the values."""
    quantiles = np.quantile(values, QUANTILES, method="higher")
    return {
        "mean": float(values.mean()),
        "quantiles": {str(q): float(value) for q, value in zip(QUANTILES, quantiles, strict=True)},
    }


def _set_summary(arrays, chosen):
    """Return the summary of the puzzles of the mask `chosen`."""
    rounds = arrays["rounds"][chosen]
    return {
        "puzzles": int(chosen.sum()),
        "solved": int(arrays["correct"][chosen].sum()),
        "no_stop": int((rounds < 0).sum()),
        "no_guess": int((arrays["pushes"][chosen] == 0).sum()),
        "rounds": _spread(rounds),
        "guesses": _spread(arrays["pushes"][chosen]),
        "taken_back": _spread(arrays["pops"][chosen]),
    }


def summarize(model, arrays, sources, source_names, rounds_limit):
    """Return the public summary of a run: values over sets of puzzles only."""
    everything = np.ones(len(sources), dtype=bool)
    edges = 10.0 ** np.arange(1, 7.01, 0.25)
    return {
        "rounds_limit": int(rounds_limit),
        "model": {
            "neurons": int(model.count),
            "gx_edges": len(model.gx_weight),
            "gy_edges": len(model.gy_weight),
            "gs_synapses": len(model.gs_value),
            "groups": {name: int(numbers.size) for name, numbers in model.groups.items()},
        },
        "all": _set_summary(arrays, everything),
        "sources": {
            name: _set_summary(arrays, sources == number)
            for number, name in enumerate(source_names)
        },
        "rounds_histogram": {
            "edges": edges.tolist(),
            "counts": np.histogram(arrays["rounds"], edges)[0].tolist(),
        },
        "x_active": _spread(arrays["x_active"]),
        "y_active": _spread(arrays["y_active"]),
        "largest_synapse": int(arrays["max_sigma"].max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--puzzles", type=int, help="Use only the first puzzles of the file.")
    parser.add_argument("--run-file", default=RUN_FILE)
    parser.add_argument("--summary-file", default=SUMMARY_FILE)
    arguments = parser.parse_args()
    puzzles = load_train(REPO_DIR / "data" / "train.csv")
    count = arguments.puzzles or len(puzzles.clues)
    fast = FastKernel(build())
    start_time = time.monotonic()
    arrays = evaluate(fast, puzzles.clues[:count], puzzles.solutions[:count], arguments.rounds)
    seconds = time.monotonic() - start_time
    summary = summarize(
        fast.model, arrays, puzzles.sources[:count], puzzles.source_names, arguments.rounds
    )
    summary["seconds"] = round(seconds)
    for file in (REPO_DIR / arguments.run_file, REPO_DIR / arguments.summary_file):
        file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(REPO_DIR / arguments.run_file, **arrays)
    (REPO_DIR / arguments.summary_file).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Solved {summary['all']['solved']} of {count} puzzles.")
    print(f"The longest run has {int(arrays['rounds'].max())} rounds.")


if __name__ == "__main__":
    main()
