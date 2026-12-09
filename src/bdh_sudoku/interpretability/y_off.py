"""An exploratory test after the study: the y neurons that are silent or rare are off.

Question 5 found that most y neurons do not fire at the 12 statistics steps of job J1. This test
finds out if the model needs these neurons. The study added it on 2026-12-09, after its results.
It has no rule set in advance. Thus its result is only descriptive.

The two layers of a step have the same weights, but different neurons fire in each layer. Thus
each layer of the step has its own sets:

- silent: the y neuron has no activity in this layer at the 12 statistics steps of J1, on all
  cells of the main sample (20,000 puzzles).
- rare: the y neuron is active on fewer than 1 in 10,000 of these cells (`reads.RARE`). The
  silent neurons are also rare.

A condition sets y = 0 for the neurons of a set, only in their layer. The x of these neurons does
not change. Thus they still give read weights. Each condition does 2,048 steps on two sets of
3,000 training puzzles:

- `main`: the first 3,000 puzzles of the main sample, the puzzles of job J8. J1 found the neuron
  sets on the main sample.
- `new`: 3,000 new puzzles on grids that the main sample and the pool do not use, one puzzle on
  each grid, with the source mix of the main sample.

    python -m bdh_sudoku.interpretability.y_off run        # The GPU jobs, with the GPU monitor.
    python -m bdh_sudoku.interpretability.y_off summary    # results/interpretability/y_off.json

The job folders in `runs/interp_extra/y_off/` are private. They have a result for each puzzle.
"""

import argparse
import json
import signal
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bdh_sudoku import checkpoint, run_training, train
from bdh_sudoku.interpretability import jobs, layers, samples, trace
from bdh_sudoku.interpretability.reads import RARE
from bdh_sudoku.model import HEADS, D, layer_norm
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.records import write_json

NEW_SEED = 72_311  # Not one of the seeds of `samples.SEEDS`.
NEW_COUNTS = (1_500, 750, 750)  # forum_hardest, 01_file1 and the other sources, as in `main`.
SETS = ("main", "new")
CONDITIONS = ("base", "silent_off", "rare_off")
CHECK_STEPS = (16, 64, 256, 1_024, jobs.MAIN_STEP)
RESULT = REPO_DIR / "results" / "interpretability" / "y_off.json"


def folder():
    return run_training.RUNS / "interp_extra" / "y_off"


def code_sha256():
    return checkpoint.file_sha256(Path(__file__))


# ---- The neuron sets ----


def neuron_sets(y_counts, cells):
    """Return the silent and the rare y neurons, each (layers, HEADS, neurons) as bool.

    `y_counts` (layers, HEADS, neurons) has the number of cells with y > 0 of each neuron. `cells`
    is the number of cells of these counts.
    """
    y_counts = np.asarray(y_counts)
    return y_counts == 0, y_counts < RARE * cells


def j1_neuron_sets():
    """Return the silent and the rare y neurons of job J1, on all cells at the 12 steps."""
    path = jobs.folder() / "J1" / "official"
    counts = trace.load(path, "neuron_counts").sum(axis=0)  # (layers, HEADS, x or y, kind, n)
    with np.load(path / "puzzles.npz") as puzzles:
        cells = len(puzzles["rows"]) * 81 * len(jobs.POWERS)
    return neuron_sets(counts[:, :, 1, 1], cells)


def keep_mask(condition, silent, rare):
    """Return the mask (layers, HEADS, 1, 1, neurons) as float32. A neuron that is off has 0."""
    off = {"base": np.zeros_like(silent), "silent_off": silent, "rare_off": rare}[condition]
    return (~off).astype(np.float32)[:, :, None, None, :]


# ---- The step ----


def layer(model, v, position, keep):
    """Do one layer with no change, as `layers.layer`, then y = y * keep[position]."""
    n = len(v)
    x = F.relu(v.reshape(1, n * 81, D) @ model.D_x).view(HEADS, n, 81, -1)
    weights = layers.read_weights(x, layers.Change())
    y = F.relu(layer_norm(weights @ v).view(HEADS, n * 81, D) @ model.D_y).view_as(x) * x
    y = y * keep[position]
    changes = y.view(HEADS, n * 81, -1) @ model.E.view(HEADS, -1, D)
    return layer_norm(v + layer_norm(changes.sum(0).view_as(v)))


def step(model, keep, v, v0):
    """Do one step: each layer one time with its mask, then add v0 and normalize the sum."""
    for position in range(model.layers):
        v = layer(model, v, position, keep)
    return layer_norm(v + v0)


# ---- The puzzles and the jobs ----


def draw_new(training, used_rows, seed=NEW_SEED, counts=NEW_COUNTS):
    """Return new training rows, one on each grid, on grids that `used_rows` do not use.

    Group g gets counts[g] rows. The draw is the same as `samples.draw_main`, with a new seed.
    """
    used = np.zeros(int(training.grids.max()) + 1, dtype=bool)
    used[training.grids[np.asarray(used_rows, dtype=np.int64)]] = True
    random = np.random.Generator(np.random.PCG64(seed))
    chosen = []
    for group, count in enumerate(counts):
        rows = training.rows[training.groups[training.rows] == group]
        rows = rows[~used[training.grids[rows]]]
        rows = samples.first_of_each_grid(random.permutation(rows), training.grids)[:count]
        if len(rows) != count:
            raise ValueError("A group has too few new grids.")
        used[training.grids[rows]] = True
        chosen.append(rows)
    rows = random.permutation(np.concatenate(chosen))
    training.check(rows)
    return rows


def prepare(training):
    """Make the folder of each condition if it does not exist. Return the folders in order."""
    main = samples.load(jobs.samples_folder(), "main")
    new_path = folder() / "new_rows.npy"
    if not new_path.exists():
        pool = samples.load(jobs.samples_folder(), "pool")
        folder().mkdir(parents=True, exist_ok=True)
        np.save(new_path, draw_new(training, np.concatenate([main, pool])))
    rows_of = {"main": samples.subset(main, "causal_main"), "new": np.load(new_path)}
    silent, rare = j1_neuron_sets()
    paths = []
    for name in SETS:
        rows = rows_of[name]
        training.check(rows)
        for condition in CONDITIONS:
            path = folder() / f"{name}_{condition}"
            record = {"set": name, "condition": condition, "rows_sha256": samples.checksum(rows),
                      "model": jobs.OFFICIAL_SHA256, "code": code_sha256()}
            if (path / "job.json").exists():
                saved = json.loads((path / "job.json").read_text())
                if {k: saved[k] for k in record if k != "code"} != {
                        k: record[k] for k in record if k != "code"}:
                    raise RuntimeError(f"{path} has different settings. Use a new folder.")
            else:
                path.mkdir(parents=True)
                np.savez(path / "puzzles.npz", rows=rows, clues=training.clues(rows),
                         solutions=training.solutions(rows))
                np.save(path / "keep.npy", keep_mask(condition, silent, rare))
                write_json(path / "job.json", record)
            paths.append(path)
    return paths


def work(path):
    """Do one condition on the GPU, or continue it. Exit with the code 3 after a stop."""
    if not torch.cuda.is_available():
        raise RuntimeError("The test needs a graphics processing unit (GPU).")
    if json.loads((path / "job.json").read_text())["code"] != code_sha256():
        raise RuntimeError("The code is different from the code of the job. Use a new folder.")
    device = torch.device("cuda")
    model = jobs.load_model("official").to(device).requires_grad_(False)
    keep = torch.from_numpy(np.load(path / "keep.npy")).to(device)
    function = torch.compile(lambda v, v0: step(model, keep, v, v0), dynamic=False)
    with np.load(path / "puzzles.npz") as puzzles:
        clues = torch.from_numpy(puzzles["clues"]).to(device)
        solutions = torch.from_numpy(puzzles["solutions"]).to(device)
    spec = trace.Spec(steps=jobs.MAIN_STEP, answer_steps=(jobs.MAIN_STEP,))
    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stops.append(True))
    if not trace.run_set(path, model, function, clues, solutions, spec, layers.Change(),
                         lambda: bool(stops)):
        raise SystemExit(train.STOPPED)
    correct = trace.load(path, "correct")
    write_json(path / "complete.json", {"puzzles": correct.shape[1],
                                        "solved_at_end": int((correct[-1] == 81).sum())})


def run(parser):
    """Do each condition in its own process, with the lock and the GPU monitor of the project."""
    training = samples.Training(REPO_DIR / "data" / "train.csv", REPO_DIR / "data" / "split")
    paths = prepare(training)
    del training
    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda number, _: stops.append(signal.Signals(number).name))
    with run_training.open_report(parser) as (report, lock):
        for path in paths:
            name = f"interp_y_off_{path.name}"
            if (path / "complete.json").exists():
                report.message(f"{name}: The condition is complete. The script skips it.")
                continue
            code, killed = None, False
            reason = run_training.early_stop(report.status["hours"], stops)
            if reason is None:
                module = "bdh_sudoku.interpretability.y_off"
                command = [sys.executable, "-m", module, "--worker", str(path)]
                code, reason, killed = run_training.run_job(
                    name, command, report, lock, stops, log=path / "speed.jsonl",
                    death_signal="KILL")
            exit_code = run_training.end_job(name, code, reason, killed, report)
            if exit_code is not None:
                raise SystemExit(exit_code)
        report.message("interp_y_off: All conditions are complete.", state="complete")


# ---- The summary ----


def compare(base_correct, base_answers, correct, answers):
    """Return the counts of one condition against the base run of the same puzzles.

    `correct` (steps, n) has the number of correct cells of each puzzle at each step. `answers`
    (n, 81) has the answers at the last step. A puzzle is solved when all 81 cells are correct.
    """
    first, base_first = samples.first_solved(correct), samples.first_solved(base_correct)
    solved, base_solved = correct[-1] == 81, base_correct[-1] == 81
    both = (first > 0) & (base_first > 0)
    other = np.asarray(answers) != np.asarray(base_answers)
    return {
        "puzzles": int(correct.shape[1]),
        "solved": int(solved.sum()),
        "solved_at_step": {str(s): int((correct[s - 1] == 81).sum())
                           for s in CHECK_STEPS if s <= len(correct)},
        "lost": int((base_solved & ~solved).sum()),
        "gained": int((~base_solved & solved).sum()),
        "puzzles_with_other_answers": int(other.any(-1).sum()),
        "cells_with_other_answers": int(other.sum()),
        "first_solve_earlier": int((both & (first < base_first)).sum()),
        "first_solve_later": int((both & (first > base_first)).sum()),
    }


def summary():
    """Return the public summary: the neuron sets and the counts of each condition."""
    silent, rare = j1_neuron_sets()
    neurons = silent.shape[1] * silent.shape[2]
    out = {
        "added": "2026-12-09, after the results of the study (exploratory)",
        "new_seed": NEW_SEED,
        "neurons_per_layer": neurons,
        "silent": [int(s.sum()) for s in silent],
        "rare": [int(r.sum()) for r in rare],
        "silent_in_both_layers": int((silent[0] & silent[1]).sum()),
        "sets": {},
    }
    for name in SETS:
        base = folder() / f"{name}_base"
        base_correct = trace.load(base, "correct")
        base_answers = trace.load(base, "answers")[-1]
        found = {"rows_sha256": json.loads((base / "job.json").read_text())["rows_sha256"]}
        for condition in CONDITIONS:
            path = folder() / f"{name}_{condition}"
            record = json.loads((path / "job.json").read_text())
            found[condition] = compare(base_correct, base_answers, trace.load(path, "correct"),
                                       trace.load(path, "answers")[-1])
            found[condition]["code_sha256"] = record["code"]
        out["sets"][name] = found
    return out


def main():
    parser = argparse.ArgumentParser(description="Do the test with the silent or rare y off.")
    parser.add_argument("command", nargs="?", choices=("run", "summary"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        work(args.worker)
    elif args.command == "run":
        run(parser)
    elif args.command == "summary":
        write_json(RESULT, summary())
    else:
        parser.error("Give run or summary.")


if __name__ == "__main__":
    main()
