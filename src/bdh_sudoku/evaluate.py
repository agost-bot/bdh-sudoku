"""This module scores models and freezes the official model.

These commands score checkpoints. The default models are the three search models:

    python -m bdh_sudoku.evaluate selection
    python -m bdh_sudoku.evaluate selection final_2/named/update_00125000.pt
    python -m bdh_sudoku.evaluate training search_2/named/update_00062500.pt

The path of a checkpoint starts in `runs/`. The first command below freezes the model of a complete
selection score. Its argument is the name of the score. The other commands score the frozen model:

    python -m bdh_sudoku.evaluate freeze selection_search_2_62500_run1
    python -m bdh_sudoku.evaluate repeat
    python -m bdh_sudoku.evaluate confirmation
    python -m bdh_sudoku.evaluate test --approved "the date and the name"
    python -m bdh_sudoku.evaluate symmetry
    python -m bdh_sudoku.evaluate more_passes

- `selection` and `confirmation` use all puzzles of these sets.
- `training` uses 5,000 fixed training puzzles.
- `test` is the official test. It uses all puzzles of `test.csv` in one fixed random order. It needs
  the approval of the project owner. `--approved` records it. The result also has the checksum of
  the file, and the number of its solution grids that are also in the training set.
- `repeat` scores the first 10,000 puzzles of the frozen selection score again. At each saved
  point, it counts the puzzles with a different answer.
- `symmetry` gives a new random symmetry to each random selection puzzle, and it uses 4,096 passes.
  It counts the puzzles that the model solves only before or only after the symmetry.
- `more_passes` uses the random selection puzzles with a wrong answer at 4,096 passes that changed
  after 3,968 passes. It starts again at the first pass and saves the answers at 4,096 and 8,192
  passes. Its counts are not a score.

All scores except `symmetry` and `more_passes` use the 37 saved points of
`bdh_sudoku.score.saved_passes`. The results of `selection`, `training`, `confirmation` and `test`
have the solved puzzles of these groups. The group `overall` has the main score. `bdh_sudoku.split`
describes it and the groups `forum_hardest`, `forum_hardest_alone` and `hardest_lists`. The group
`first_10000` has the first 10,000 puzzles in the order of the score. Only `hardest_lists` and
`first_10000` can have puzzles that are not random.

The script uses the lock, the total time, the status and the exit codes of the training script
(`bdh_sudoku.run_training`). It also uses its monitor of the graphics processing unit (GPU). Thus,
if the training script is active, the evaluator cannot start. If the training runs are in a
different folder, use `--runs`. The evaluator then also uses the lock, the total time and the scores
in that folder.

Each score runs in its own process. Before its first batch, this process makes sure that the score
code and the versions are the same as in its job. After SIGTERM, it completes its current batch. If
this takes more than 3 minutes, the script kills it. If the script dies, the kernel kills this
process immediately. If a process did not save its batch, the next process scores it again.

If a command stops before its end, use the same command again. It skips its complete scores. It
continues its stopped score at the first batch with no saved file. The first text of `--approved`
stays in the jobs. If a setting, the score code, the test file or a version is different, the
command starts new scores. After the end of a command, the same command starts new scores. Before
the end of a score, the script shows no result.

Each score has its own folder in `runs/scores/`. The script makes all folders of a command before
the first score. These files are private:

- `job.json` has the settings, the versions and the checksums. The checksums are for the model, the
  checkpoint, the score code and the test file.
- `batches/` has the answers and the confidences of each complete batch at all saved points.
- `speed.jsonl` has the number and the time of each complete batch for the GPU monitor.
- `result.json` has only totals. If this file exists, the score is complete.

Until a command is complete, a file `runs/scores/command_*.json` has the names of its folders.

`runs/scores/ledger.jsonl` has a line for the start of each score, with its job. After a stop, it
has a line for the new start. At the end, it has one line with the result. `runs/frozen/` has the
weights of the official model (`official.safetensors`) and `frozen.json`. Only a model from the end
of a complete training run can become the official model. `frozen.json` has the checksums of the
weights, their checkpoint, the score code and the locked packages. If one of these files changed,
the commands for the frozen model stop.
"""

import argparse
import dataclasses
import json
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from bdh_sudoku import checkpoint, data, run_training, split, train, weights
from bdh_sudoku.canonical import canonical_forms
from bdh_sudoku.grid import grid_keys
from bdh_sudoku.model import LAYER_COUNTS
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.records import versions, write_json
from bdh_sudoku.score import (
    BATCH_SIZE,
    batch_answers,
    passes_to_steps,
    puzzle_batches,
    saved_passes,
    solved,
)
from bdh_sudoku.symmetry import apply_symmetries, random_symmetries

TEST_ORDER_SEED = 71003
TRAINING_PUZZLES_SEED = 71006
SYMMETRY_SEED = 71008
TRAINING_PUZZLES = 5_000
FIRST_PUZZLES = 10_000  # The puzzles of the repeat test and of the quick check.

# The freeze saves the checksums of these files. Each job also has a checksum of all of them.
SCORE_CODE = (
    "canonical.py",
    "checkpoint.py",
    "data.py",
    "evaluate.py",
    "grid.py",
    "minlex.c",
    "model.py",
    "score.py",
    "split.py",
    "symmetry.py",
    "train.py",  # It has the device. The device sets the number format.
    "weights.py",
)

SEARCH_MODELS = [f"search_{layers}/named/update_00062500.pt" for layers in LAYER_COUNTS]
FROZEN_WEIGHTS = "frozen/official.safetensors"  # In `runs/`.

SETS = ("selection", "training", "confirmation", "test")
COMPARISONS = ("repeat", "symmetry", "more_passes")


def scores_folder():
    """Return the folder of all scores."""
    return run_training.RUNS / "scores"


def read_json(path):
    """Return the value in a JSON file."""
    return json.loads(path.read_text())


# ---- The puzzles of a score ----


@dataclasses.dataclass(frozen=True)
class PuzzleSet:
    """The puzzles of a score in their order. `groups` has the mask of each group of puzzles."""

    clues: np.ndarray
    solutions: np.ndarray
    groups: dict[str, np.ndarray]

    def select(self, positions):
        """Return the puzzles at these positions."""
        groups = {name: mask[positions] for name, mask in self.groups.items()}
        return PuzzleSet(self.clues[positions], self.solutions[positions], groups)


def make_set(puzzles, grids, rows, random):
    """Return the puzzles of these rows. `random` is True for each random puzzle.

    `grids` has the number of the solution grid of each puzzle in the file of these puzzles.
    """
    masks = split.group_masks(puzzles, grids)
    groups = {
        name: mask[rows] & (random | (name == "hardest_lists")) for name, mask in masks.items()
    }
    groups["first_10000"] = np.arange(len(rows)) < FIRST_PUZZLES
    return PuzzleSet(puzzles.clues[rows], puzzles.solutions[rows], groups)


def training_rows(arrays):
    """Return the rows of the 5,000 fixed training puzzles."""
    generator = np.random.Generator(np.random.PCG64(TRAINING_PUZZLES_SEED))
    return generator.choice(np.sort(arrays["training"]), TRAINING_PUZZLES, replace=False)


def load_set(name, args, test_sha256=None):
    """Return the puzzles of a set, and a function that gives more values for its result.

    `test_sha256` is the checksum of the test file in the job. If it is different, raise an error.
    """
    arrays, _, _ = split.load_split(args.split, split.PROJECT_SHA256)
    puzzles = data.load_train(args.train)
    if name != "test":
        rows = training_rows(arrays) if name == "training" else arrays[name]
        random = arrays.get(f"{name}_random", np.ones(len(rows), dtype=bool))
        return make_set(puzzles, arrays["grids"], rows, random), dict

    test, checksum = data.load_test(args.test)
    if checksum != test_sha256:
        raise ValueError("The test file is different from the test file of the job.")
    keys, grids = np.unique(grid_keys(canonical_forms(test.solutions)), return_inverse=True)
    order = np.random.Generator(np.random.PCG64(TEST_ORDER_SEED)).permutation(len(test.clues))
    # One solution of each training grid is sufficient. The test does not keep the other puzzles.
    training = arrays["training"]
    _, first = np.unique(arrays["grids"][training], return_index=True)
    training_solutions = puzzles.solutions[training[first]]

    def shared_grids():
        shared = np.isin(keys, grid_keys(canonical_forms(training_solutions)))
        return {
            "test_sha256": checksum,
            "grids": len(keys),
            "training_grids": int(shared.sum()),
        }

    return make_set(test, grids, order, np.ones(len(order), dtype=bool)), shared_grids


# ---- The answers ----


def save_batch(path, **values):
    """Save a complete batch. A file with its final name is complete and on the disk."""
    new = path.with_suffix(".tmp")
    with open(new, "wb") as file:
        np.savez(file, **values)
        file.flush()
        os.fsync(file.fileno())
    new.replace(path)


def score_batches(folder, model, clues, passes, should_stop):
    """Save the answers and the confidences of each batch.

    Do not score a saved batch again. Return True if all batches are complete. If `should_stop`
    returns True before a batch, return False.
    """
    steps = [passes_to_steps(count, model.layers) for count in passes]
    (folder / "batches").mkdir(exist_ok=True)
    for first, count, batch in puzzle_batches(clues, BATCH_SIZE):
        path = folder / "batches" / f"{first:07d}.npz"
        if path.exists():
            continue
        if should_stop():
            return False
        start = time.monotonic()
        answers, confidences = batch_answers(model, batch, steps)
        # Only these puzzles are in the set. Empty puzzles can fill the batch.
        save_batch(
            path,
            answers=answers[:, :count].cpu().numpy(),
            confidences=confidences[:, :count].cpu().numpy(),
        )
        line = {"update": first // BATCH_SIZE + 1, "seconds": time.monotonic() - start}
        with open(folder / "speed.jsonl", "a") as file:
            file.write(json.dumps(line) + "\n")
    return True


def load_answers(folder, passes, count):
    """Return the answers (saved points, puzzles, 81) of the first puzzles of a score."""
    answers = np.empty((len(passes), count, 81), dtype=np.uint8)
    for first in range(0, count, BATCH_SIZE):
        with np.load(folder / "batches" / f"{first:07d}.npz") as batch:
            part = batch["answers"][:, : count - first]
        answers[:, first : first + part.shape[1]] = part
    return answers


def group_counts(answers, puzzles):
    """Return the puzzles of each group and its solved puzzles at each saved point."""
    correct = solved(answers, puzzles.solutions)
    return {
        name: {"puzzles": int(mask.sum()), "solved": correct[:, mask].sum(axis=1).tolist()}
        for name, mask in puzzles.groups.items()
    }


# ---- The jobs ----


def prepare(job, args):
    """Return the puzzles of a job, and the function that makes the result from its answers."""
    kind = job["kind"]
    if kind in SETS:
        puzzles, more = load_set(kind, args, job.get("test_sha256"))
        return puzzles, lambda answers: {"groups": group_counts(answers, puzzles)} | more()

    # The comparisons use the selection score of the frozen model.
    folder = scores_folder() / job["compare"]
    passes = read_json(folder / "job.json")["passes"]
    puzzles, _ = load_set("selection", args)
    if kind == "repeat":
        puzzles = puzzles.select(slice(0, FIRST_PUZZLES))
        saved = load_answers(folder, passes, len(puzzles.clues))

        def result(answers):
            different = (answers != saved).any(axis=-1).sum(axis=1)
            return {"puzzles": len(puzzles.clues), "different_answers": different.tolist()}

        return puzzles, result

    # These comparisons are only for the random puzzles.
    saved = load_answers(folder, passes, len(puzzles.clues))
    final = saved[passes.index(4_096)]
    solved_before = solved(final, puzzles.solutions)
    if kind == "symmetry":
        positions = np.flatnonzero(puzzles.groups["overall"])
        solved_before = solved_before[positions]
        chosen = puzzles.select(positions)
        generator = torch.Generator().manual_seed(SYMMETRY_SEED)
        cells, digits = random_symmetries(len(positions), generator)
        clues, solutions = (
            apply_symmetries(torch.from_numpy(grids), cells, digits).numpy().astype(np.uint8)
            for grids in (chosen.clues, chosen.solutions)
        )

        def result(answers):
            after = solved(answers[0], solutions)
            return {
                "puzzles": len(positions),
                "solved_before": int(solved_before.sum()),
                "solved_after": int(after.sum()),
                "becomes_solved": int((after & ~solved_before).sum()),
                "becomes_unsolved": int((solved_before & ~after).sum()),
            }

        return dataclasses.replace(chosen, clues=clues, solutions=solutions), result

    earlier = saved[passes.index(3_968)]
    not_settled = ~solved_before & (final != earlier).any(axis=-1)
    positions = np.flatnonzero(puzzles.groups["overall"] & not_settled)
    chosen = puzzles.select(positions)

    def result(answers):
        at_4096, at_8192 = (solved(answer, chosen.solutions) for answer in answers)
        return {
            "puzzles": len(positions),
            "different_answers_at_4096": int((answers[0] != final[positions]).any(-1).sum()),
            "wrong_at_4096_and_correct_at_8192": int((~at_4096 & at_8192).sum()),
        }

    return chosen, result


def load_model(job):
    """Return the model of a job. If its file has a different checksum, raise an error."""
    path = run_training.RUNS / job["model"]
    if checkpoint.file_sha256(path) != job["model_sha256"]:
        raise ValueError(f"{path.name} is different from the model of the job.")
    return weights.load(path) if path.suffix == ".safetensors" else checkpoint.load_ema(path)


def in_ledger(event, folder):
    """Return True if the ledger has this event of a score."""
    path = scores_folder() / "ledger.jsonl"
    lines = path.read_text().splitlines() if path.exists() else []
    return any(
        (line["event"], line["score"]) == (event, folder.name) for line in map(json.loads, lines)
    )


def add_to_ledger(event, folder, **values):
    """Add a line for a score to the ledger."""
    line = {"time": run_training.utc_time(), "event": event, "score": folder.name}
    line |= {"job": read_json(folder / "job.json")} | values
    with open(scores_folder() / "ledger.jsonl", "a") as file:
        file.write(json.dumps(line) + "\n")
        file.flush()
        os.fsync(file.fileno())


def score_code_sha256():
    """Return one checksum for all files of the score code."""
    return data.sha256(json.dumps(code_checksums(), sort_keys=True).encode())


def work(folder, args):
    """Do one score in this process, or continue it."""
    if train.DEVICE.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The evaluator needs a graphics processing unit (GPU).")
    job = read_json(folder / "job.json")
    if (versions(), score_code_sha256()) != (job["versions"], job["score_code_sha256"]):
        raise RuntimeError("The code or a version is different from the job. Start a new command.")
    puzzles, make_result = prepare(job, args)
    model = load_model(job).to(train.DEVICE).requires_grad_(False)
    if train.DEVICE.type == "cuda":
        model.step = torch.compile(model.step, dynamic=False)
    clues = torch.from_numpy(puzzles.clues).to(train.DEVICE)
    # Before this point, a signal ends the process immediately. It has nothing new to save.
    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stops.append(True))
    if not score_batches(folder, model, clues, job["passes"], lambda: bool(stops)):
        raise SystemExit(train.STOPPED)
    answers = load_answers(folder, job["passes"], len(puzzles.clues))
    write_json(folder / "result.json", {"passes": job["passes"]} | make_result(answers))


def new_folder_name(job):
    """Return the name of a new folder for a job."""
    name = "official"
    if job["model"] != FROZEN_WEIGHTS:
        path = Path(job["model"])
        name = f"{path.parts[0]}_{checkpoint.number_of_updates(path)}"
    prefix = f"{job['kind']}_{name}_run"
    numbers = [int(p.name.removeprefix(prefix)) for p in scores_folder().glob(f"{prefix}*")]
    return f"{prefix}{max(numbers, default=0) + 1}"


def command_folders(jobs):
    """Return the folder of each job of a command, and the file that has their names.

    The file exists until all jobs are complete. If it exists at the start, the same command stopped
    before its end. It then uses the same folders. The text of an approval is not a part of the
    comparison. The function makes all new folders. Thus no other command can use them.
    """
    key_jobs = [{name: job[name] for name in job if name != "approved"} for job in jobs]
    key = data.sha256(json.dumps(key_jobs, sort_keys=True).encode())[:16]
    names = scores_folder() / f"command_{key}.json"
    if not names.exists():
        scores_folder().mkdir(parents=True, exist_ok=True)
        folders = []
        for job in jobs:
            folder = scores_folder() / new_folder_name(job)
            folder.mkdir()
            write_json(folder / "job.json", job)
            folders.append(folder.name)
        write_json(names, folders)
    return [scores_folder() / name for name in read_json(names)], names


def record_ends():
    """Add the end of each complete score to the ledger, if the ledger does not have it."""
    for path in sorted(scores_folder().glob("*/result.json")):
        if not in_ledger("end", path.parent):
            add_to_ledger("end", path.parent, result=read_json(path))


def run_scores(jobs, args, report, lock, stops):
    """Do each score in its own process. Return the exit code of the script."""
    folders, names = command_folders(jobs)
    record_ends()  # The script can die after a score is complete, also in a different command.
    for folder in folders:
        if (folder / "result.json").exists():
            report.message(f"{folder.name}: The score is complete. The script skips it.")
            continue
        code, reason, killed = None, run_training.early_stop(report.status["hours"], stops), False
        if reason is None:
            add_to_ledger("continue" if in_ledger("start", folder) else "start", folder)
            command = [sys.executable, "-m", "bdh_sudoku.evaluate", "--worker", str(folder)]
            for name in ("train", "split", "test", "runs"):
                command += [f"--{name}", str(getattr(args, name))]
            # If this script dies, the kernel kills the score. The next start of the score does
            # only its current batch again.
            code, reason, killed = run_training.run_job(
                folder.name,
                command,
                report,
                lock,
                stops,
                log=folder / "speed.jsonl",
                death_signal="KILL",
            )
            record_ends()  # A score can also be complete after a stop signal.
        exit_code = run_training.end_job(folder.name, code, reason, killed, report)
        if exit_code is not None:
            return exit_code
        result = read_json(folder / "result.json")
        if "groups" in result:
            overall = result["groups"]["overall"]
            solved_puzzles, count = overall["solved"][-1], overall["puzzles"]
            text = f"The model solved {solved_puzzles} of {count} random puzzles"
            report.message(f"{folder.name}: {text} at {result['passes'][-1]} passes.")
    names.unlink()
    report.message("All scores are complete.", state="complete")
    return 0


# ---- The frozen model ----


def code_checksums():
    """Return the checksum of each file of the score code and of the locked packages."""
    names = [f"src/bdh_sudoku/{name}" for name in SCORE_CODE] + ["requirements.lock"]
    return {name: checkpoint.file_sha256(REPO_DIR / name) for name in names}


def freeze(name, should_stop):
    """Export the weights of the model in a complete selection score, and save all checksums.

    The model must be the last checkpoint of a complete training run. If `should_stop` returns True
    before the end, return None and save nothing.
    """
    folder = run_training.RUNS / "frozen"
    if folder.exists():
        raise FileExistsError(f"{folder} exists. A frozen model does not change.")
    job = read_json(scores_folder() / name / "job.json")
    if job["kind"] != "selection" or not (scores_folder() / name / "result.json").exists():
        raise ValueError(f"{name} is not a complete selection score.")
    model = load_model(job)
    if not run_training.is_complete(run_training.RUNS / job["model"]):
        raise ValueError(f"{job['model']} is not the last checkpoint of a complete run.")
    new = Path(tempfile.mkdtemp(prefix="frozen-", dir=run_training.RUNS))
    try:
        path = new / Path(FROZEN_WEIGHTS).name
        weights.export(model, path)
        exported = weights.load(path)
        values, exported_values = model.state_dict(), exported.state_dict()
        same = all(torch.equal(values[key], exported_values[key]) for key in values)
        if exported.layers != model.layers or not same:
            raise ValueError("The exported weights are different from the weights of the model.")
        record = {
            "score": name,
            "checkpoint": job["model"],
            "checkpoint_sha256": job["model_sha256"],
            "weights_sha256": checkpoint.file_sha256(path),
            "time": run_training.utc_time(),
            "versions": versions(),
            "code": code_checksums(),
        }
        write_json(new / "frozen.json", record)
        if should_stop():
            return None
        new.chmod(0o755)  # mkdtemp gives access only to the owner of the folder.
        new.rename(folder)
        return record
    finally:
        # If the freeze is complete, this folder has its new name.
        shutil.rmtree(new, ignore_errors=True)


def load_frozen():
    """Return the record of the frozen model. If one of its files changed, raise an error."""
    folder = run_training.RUNS / "frozen"
    if not folder.exists():
        raise FileNotFoundError("There is no frozen model. Use the command `freeze` first.")
    record = read_json(folder / "frozen.json")
    for name, key in ((FROZEN_WEIGHTS, "weights"), (record["checkpoint"], "checkpoint")):
        if checkpoint.file_sha256(run_training.RUNS / name) != record[f"{key}_sha256"]:
            raise ValueError(f"The {key} of the frozen model changed.")
    if code_checksums() != record["code"]:
        raise ValueError("The score code or the locked packages changed after the freeze.")
    return record


# ---- The command ----


def make_jobs(kind, names, args):
    """Return the settings of each score of a command."""
    frozen = None if kind in ("selection", "training") else load_frozen()
    if frozen is None:
        models = [(name, checkpoint.file_sha256(run_training.RUNS / name)) for name in names]
    else:
        models = [(FROZEN_WEIGHTS, frozen["weights_sha256"])]
    if kind in COMPARISONS:
        # The name of a score is not sufficient. Its answers must be from the frozen model.
        folder = scores_folder() / frozen["score"]
        job = read_json(folder / "job.json")
        same = job["checkpoint_sha256"] == frozen["checkpoint_sha256"]
        if not (job["kind"] == "selection" and same and (folder / "result.json").exists()):
            raise ValueError(f"{folder.name} is not a complete score of the frozen model.")
    values = {
        "batch_size": BATCH_SIZE,
        "compare": frozen["score"] if kind in COMPARISONS else None,
        "approved": args.approved,
        "test_sha256": data.sha256(args.test.read_bytes()) if kind == "test" else None,
        "versions": versions(),
        "score_code_sha256": score_code_sha256(),
    }
    jobs = []
    for name, checksum in models:
        layers = load_model({"model": name, "model_sha256": checksum}).layers
        passes = {"symmetry": [4_096], "more_passes": [4_096, 8_192]}.get(kind)
        jobs.append(
            {
                "kind": kind,
                "model": name,
                "model_sha256": checksum,
                "checkpoint_sha256": frozen["checkpoint_sha256"] if frozen else checksum,
                "passes": passes or saved_passes(layers),
                **values,
            }
        )
    return jobs


def main():
    parser = argparse.ArgumentParser(description="Score models and freeze the official model.")
    parser.add_argument("kind", nargs="?", choices=(*SETS, *COMPARISONS, "freeze"))
    parser.add_argument(
        "names",
        nargs="*",
        help="checkpoints (selection or training) or the name of a score (freeze)",
    )
    parser.add_argument("--approved", help="the date and the person of the test approval")
    parser.add_argument("--train", type=Path, default=REPO_DIR / "data" / "train.csv")
    parser.add_argument("--split", type=Path, default=REPO_DIR / "data" / "split")
    parser.add_argument("--test", type=Path, default=REPO_DIR / "data" / "test.csv")
    parser.add_argument(
        "--runs",
        type=Path,
        default=run_training.RUNS,
        help="the folder of the training runs, with the lock, the total time and the scores",
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run_training.RUNS = args.runs.resolve()  # The functions of the training script also use it.
    if args.worker is not None:
        work(args.worker, args)
        return
    if args.kind is None:
        parser.error("Give the kind of the score.")
    names = args.names or (SEARCH_MODELS if args.kind == "selection" else [])
    counts = {"selection": len(names), "training": max(len(names), 1), "freeze": 1}
    if len(names) != counts.get(args.kind, 0):
        parser.error("The number of names is not correct for this kind.")
    if (args.kind == "test") != bool(args.approved):
        parser.error("Only the official test needs --approved. The project owner must approve it.")

    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda number, _: stops.append(signal.Signals(number).name))
    with run_training.open_report(parser) as (report, lock):
        if args.kind != "freeze":
            code = run_scores(make_jobs(args.kind, names, args), args, report, lock, stops)
        elif record := freeze(names[0], lambda: bool(stops)):
            text = f"The frozen weights have the checksum {record['weights_sha256']}."
            report.message(text, state="complete")
            code = 0
        else:
            report.message("The freeze stopped before its end.", state="stopped")
            code = train.STOPPED
    raise SystemExit(code)


if __name__ == "__main__":
    main()
