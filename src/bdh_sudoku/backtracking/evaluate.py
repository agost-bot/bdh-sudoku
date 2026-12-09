"""Run the backtracking model on the puzzles of `train.csv` and save the results.

    python -m bdh_sudoku.backtracking.evaluate [--rounds N] [--puzzles N] [--summary-only]

The model has no learned weights and it saw no puzzle. Thus all puzzles of `train.csv` are a test.
The script does not read `test.csv`.

The model gets each puzzle as a sequence of tokens: the digit of each cell, one token in each
round. It has no limit of rounds: a run goes on until a round with no token changes nothing. This
script gives each run a limit, `--rounds`, so that the script ends in a known time. A puzzle
counts as solved only if its run stopped before the limit, the neuron `done` is active and the
answer is the solution of the file.

The script writes two files. `runs/backtracking/train.npz` has one entry for each puzzle.
`results/backtracking/summary.json` has only values over sets of puzzles. With `--summary-only`,
the script does not run the model. It makes the second file again from the first one.
"""

import argparse
import dataclasses
import json
import time

import numpy as np

from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.backtracking.fast import FastKernel, Solutions, solve
from bdh_sudoku.data import load_train
from bdh_sudoku.paths import REPO_DIR

# The limit of rounds for one puzzle in this script. The longest run on `train.csv` is much
# shorter. The model itself has no limit.
ROUNDS = 4_000_000

RUN_FILE = REPO_DIR / "runs" / "backtracking" / "train.npz"
SUMMARY_FILE = REPO_DIR / "results" / "backtracking" / "summary.json"

QUANTILES = (0.5, 0.9, 0.99, 0.999, 1.0)


def evaluate(fast, clues, solutions, rounds=ROUNDS, part=65536, report=print):
    """Return the arrays of the result: one entry for each puzzle."""
    names = [field.name for field in dataclasses.fields(Solutions) if field.name != "digits"]
    parts = []
    start_time = time.monotonic()
    for start in range(0, len(clues), part):
        result = solve(fast, clues[start : start + part], rounds)
        arrays = {name: getattr(result, name) for name in names}
        equal = (result.digits == solutions[start : start + part]).all(axis=1)
        arrays["correct"] = (result.rounds > 0) & result.done & equal
        parts.append(arrays)
        done = sum(len(arrays["correct"]) for arrays in parts)
        wrong = sum(int((~arrays["correct"]).sum()) for arrays in parts)
        report(f"{done} puzzles, {wrong} not solved, {time.monotonic() - start_time:.0f} s")
    if not parts:
        empty = solve(fast, clues[:0], rounds)
        return {name: getattr(empty, name) for name in names} | {"correct": np.zeros(0, bool)}
    return {name: np.concatenate([arrays[name] for arrays in parts]) for name in parts[0]}


def _spread(values):
    """Return the mean and some quantiles of the values, or None if there is no value."""
    if not len(values):
        return None
    quantiles = np.quantile(values, QUANTILES, method="higher")
    return {
        "mean": float(values.mean()),
        "quantiles": {str(q): float(value) for q, value in zip(QUANTILES, quantiles, strict=True)},
    }


def _set_summary(arrays, chosen):
    """Return the summary of the puzzles of the mask `chosen`.

    The numbers of rounds and of guesses are only from the runs that stopped before the limit.
    """
    stopped = chosen & (arrays["rounds"] > 0)
    return {
        "puzzles": int(chosen.sum()),
        "solved": int(arrays["correct"][chosen].sum()),
        "no_stop": int(chosen.sum() - stopped.sum()),
        "no_guess": int((arrays["pushes"][stopped] == 0).sum()),
        "rounds": _spread(arrays["rounds"][stopped]),
        "guesses": _spread(arrays["pushes"][stopped]),
        "taken_back": _spread(arrays["pops"][stopped]),
    }


def _after_reading(model, arrays, rounds_limit):
    """Return the mean shares of x > 0 and of y > 0 in the rounds after the reading.

    The result has one number for each puzzle whose run has a round after the reading. The
    arrays have the means of all rounds of a run. In each of the `cells` rounds of the reading,
    only the bias neuron has an input and no neuron has an output of its own: the gates are
    closed, and no edge of gx starts at a `clue` neuron or at the `start` neuron. Thus the sum of
    the rounds after the reading is the sum of all rounds minus `cells` for x, and the sum of all
    rounds for y.
    """
    rounds = np.where(arrays["rounds"] < 0, rounds_limit, arrays["rounds"])
    later = rounds - model.cells
    chosen = later > 0
    rounds, later = rounds[chosen], later[chosen]
    x_sum = arrays["x_active"][chosen] * rounds * model.count - model.cells
    return x_sum / later / model.count, arrays["y_active"][chosen] * rounds / later


def summarize(model, arrays, sources, source_names, rounds_limit):
    """Return the public summary of a run: values over sets of puzzles only.

    A source with no puzzle in the run is not in the summary.
    """
    everything = np.ones(len(sources), dtype=bool)
    x_search, y_search = _after_reading(model, arrays, rounds_limit)
    stopped = arrays["rounds"][arrays["rounds"] > 0]
    # Each step of the histogram is a quarter of a factor of 10. The last edge is not below the
    # longest run.
    top = max(7.0, np.ceil(4 * np.log10(stopped.max() + 1)) / 4) if len(stopped) else 7.0
    edges = 10.0 ** np.arange(0, top + 0.01, 0.25)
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
            if (sources == number).any()
        },
        "rounds_histogram": {
            "edges": edges.tolist(),
            "counts": np.histogram(stopped, edges)[0].tolist(),
        },
        "x_active": _spread(arrays["x_active"]),
        "y_active": _spread(arrays["y_active"]),
        "x_active_search": _spread(x_search),
        "y_active_search": _spread(y_search),
        "x_peak": float(arrays["x_peak"].max(initial=0.0)),
        "y_peak": float(arrays["y_peak"].max(initial=0.0)),
        "largest_synapse": int(arrays["max_sigma"].max(initial=0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="The limit for one puzzle.")
    parser.add_argument("--puzzles", type=int, help="Use only the first puzzles of the file.")
    parser.add_argument("--run-file", default=RUN_FILE)
    parser.add_argument("--summary-file", default=SUMMARY_FILE)
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Do not run the model: make the summary again from the run file.",
    )
    arguments = parser.parse_args()
    puzzles = load_train(REPO_DIR / "data" / "train.csv")
    count = len(puzzles.clues) if arguments.puzzles is None else arguments.puzzles
    if not 1 <= count <= len(puzzles.clues):
        parser.error(f"--puzzles must be from 1 to {len(puzzles.clues)}.")
    if arguments.rounds < 1:
        parser.error("--rounds must be 1 or more.")
    run_file, summary_file = REPO_DIR / arguments.run_file, REPO_DIR / arguments.summary_file
    model = build()
    if arguments.summary_only:
        # The time of the run and its limit of rounds are in the old summary.
        old = json.loads(summary_file.read_text())
        with np.load(run_file) as file:
            arrays = {name: file[name] for name in file.files}
        if len(arrays["rounds"]) != count:
            parser.error(f"The run file has {len(arrays['rounds'])} puzzles, not {count}.")
        seconds, rounds_limit = old["seconds"], old["rounds_limit"]
    else:
        fast = FastKernel(model)
        start_time = time.monotonic()
        arrays = evaluate(fast, puzzles.clues[:count], puzzles.solutions[:count], arguments.rounds)
        seconds, rounds_limit = time.monotonic() - start_time, arguments.rounds
    summary = summarize(model, arrays, puzzles.sources[:count], puzzles.source_names, rounds_limit)
    summary["seconds"] = round(seconds)
    for file in (run_file, summary_file):
        file.parent.mkdir(parents=True, exist_ok=True)
    if not arguments.summary_only:
        np.savez_compressed(run_file, **arrays)
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    everything = summary["all"]
    print(f"Solved {everything['solved']} of {everything['puzzles']} puzzles.")
    print(f"{everything['no_stop']} runs did not stop in {rounds_limit} rounds.")
    if everything["rounds"]:
        print(f"The longest run has {everything['rounds']['quantiles']['1.0']:.0f} rounds.")


if __name__ == "__main__":
    main()
