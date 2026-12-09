"""Trace job runner and fixed training-set sample for the rule-based copy study.

    python -m bdh_sudoku.rule_copy.jobs                  # Auto device (CUDA monitor on GPU).
    python -m bdh_sudoku.rule_copy.jobs --device cpu     # Run on CPU when no CUDA GPU is present.

On a CUDA host, the script runs the worker process through `bdh_sudoku.run_training.run_job`,
sharing the project lock, GPU temperature monitor and total GPU hour limit. On a CPU-only host,
it acquires the same lock file and records the exact CPU device and float32 dtype in
`versions.json`.

All puzzles come exclusively from the final training set (`arrays["training"]` of the project
split). Private trace files are written under `runs/rule_copy/`.
"""

import argparse
import fcntl
import json
import signal
import sys
from pathlib import Path

import numpy as np
import torch

from bdh_sudoku import checkpoint, data, evaluate, run_training, train, weights
from bdh_sudoku.interpretability import jobs as interp_jobs
from bdh_sudoku.interpretability import samples
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.records import nvidia_smi, write_json
from bdh_sudoku.rule_copy import trace

OFFICIAL_SHA256 = interp_jobs.OFFICIAL_SHA256
PLAN_PATH = REPO_DIR / "docs" / "rule_copy_plan.md"

SEEDS = {
    "main": samples.SEEDS["main"],
    "parts": samples.SEEDS["parts"],
    "hard_part": 72401,
    "tree_sample": 72407,
    "bootstrap": 72408,
}

MAIN_COUNT = 384
HARD_COUNT = 384
HARD_CLUE_MIN = 18
HARD_CLUE_MAX = 21

MAIN_STEP = 2_048
BATCH_SIZE = 256
EARLY_STEPS = tuple(range(1, 33))
LATE_WINDOWS = {
    "window_128": tuple(range(121, 129)),
    "window_512": tuple(range(505, 513)),
    "window_2048": tuple(range(2_041, 2_049)),
}
RECORDED_STEPS = EARLY_STEPS + tuple(
    step for window in LATE_WINDOWS.values() for step in window
)

JOB_CODE = ("jobs.py", "trace.py")


def folder():
    return run_training.RUNS / "rule_copy"


def samples_folder():
    return folder() / "samples"


def condition_folder():
    return folder() / "official"


def draw_sample(training, main_count=None, hard_count=None):
    """Draw the fixed training sample: `main_count` from `draw_main` + `hard_count` few-clue hard.

    Returns `(rows, sample_part)` where `sample_part` is 0 for `main_part` and 1 for `hard_part`.
    Every row is verified to belong to the final training set.
    """
    main_count = MAIN_COUNT if main_count is None else main_count
    hard_count = HARD_COUNT if hard_count is None else hard_count
    main_all = samples.draw_main(training)
    if len(main_all) < main_count:
        raise ValueError(f"Main sample has {len(main_all)} puzzles, need {main_count}.")
    main_part = main_all[:main_count]

    fh_rows = training.rows[training.groups[training.rows] == 0]
    clue_counts = (training.clues(fh_rows) > 0).sum(axis=1)
    few_clues = (clue_counts >= HARD_CLUE_MIN) & (clue_counts <= HARD_CLUE_MAX)
    candidates = fh_rows[few_clues]
    candidates = candidates[~np.isin(training.grids[candidates], training.grids[main_part])]
    if len(candidates) < hard_count:
        raise ValueError(f"Hard pool has {len(candidates)} puzzles, need {hard_count}.")
    rng = np.random.Generator(np.random.PCG64(SEEDS["hard_part"]))
    hard_part = rng.choice(candidates, hard_count, replace=False)

    rows = np.concatenate([main_part, hard_part]).astype(np.int64)
    sample_part = np.concatenate(
        [np.zeros(main_count, dtype=np.int8), np.ones(hard_count, dtype=np.int8)]
    )
    training.check(rows)
    return rows, sample_part


def _atomic_save_npy(path, array):
    """Write a NumPy `.npy` file via a sibling temporary file and atomic replace."""
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, array)
    tmp.replace(path)


def _atomic_save_npz(path, **arrays):
    """Write a NumPy `.npz` archive via a sibling temporary file and atomic replace."""
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **arrays)
    tmp.replace(path)


def save_sample(training):
    """Draw and save the fixed sample under `runs/rule_copy/samples/`, resumable if interrupted."""
    out = samples_folder()
    rows_path = out / "rule_copy.npy"
    part_path = out / "sample_part.npy"
    meta_path = out / "samples.json"

    have_all = rows_path.exists() and part_path.exists() and meta_path.exists()
    if have_all:
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            meta = {}
        if "rule_copy" in meta:
            rows = samples.load(out, "rule_copy")
            sample_part = np.load(part_path)
            if len(sample_part) != len(rows):
                raise ValueError(
                    f"sample_part.npy length ({len(sample_part)}) != rule_copy.npy ({len(rows)})."
                )
            training.check(rows)
            return rows, sample_part

    # Detect and cleanly rebuild an incomplete sample only if no trace job has started yet.
    if rows_path.exists() or part_path.exists() or meta_path.exists():
        if (condition_folder() / "job.json").exists():
            raise RuntimeError(
                f"Sample files in {out} are incomplete after {condition_folder() / 'job.json'} was prepared."
            )
        for partial in (rows_path, part_path):
            if partial.exists():
                partial.unlink()

    rows, sample_part = draw_sample(training)
    out.mkdir(parents=True, exist_ok=True)
    _atomic_save_npy(rows_path, np.asarray(rows, dtype=np.int64))
    _atomic_save_npy(part_path, np.asarray(sample_part, dtype=np.int8))
    record = {}
    if meta_path.exists():
        try:
            record = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            record = {}
    record["rule_copy"] = {
        "rows": int(len(rows)),
        "sha256": samples.checksum(rows),
        "main_count": int((sample_part == 0).sum()),
        "hard_count": int((sample_part == 1).sum()),
        "distinct_grids": int(len(np.unique(training.grids[rows]))),
    }
    # Commit samples.json last via atomic write_json so partial writes remain resumable.
    write_json(meta_path, record)
    return rows, sample_part


def code_checksums():
    """Return checksums of the score code, locked packages, measurement plan and job code."""
    names = [
        *(f"src/bdh_sudoku/rule_copy/{name}" for name in JOB_CODE),
        "src/bdh_sudoku/interpretability/samples.py",
    ]
    own = {name: checkpoint.file_sha256(REPO_DIR / name) for name in names}
    if PLAN_PATH.exists():
        own["docs/rule_copy_plan.md"] = checkpoint.file_sha256(PLAN_PATH)
    return evaluate.code_checksums() | own


def puzzle_checksum(clues, solutions):
    content = np.ascontiguousarray(clues).tobytes() + np.ascontiguousarray(solutions).tobytes()
    return data.sha256(content)


def resolve_device(choice):
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(choice)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no GPU is available.")
    return device


def versions(device):
    """Return runtime device, dtype, GPU/driver and PyTorch version metadata."""
    if device.type == "cuda":
        gpu, driver = nvidia_smi("name", "driver_version")
        dtype = "bfloat16"
    else:
        gpu, driver = "cpu", ""
        dtype = "float32"
    return {
        "device": device.type,
        "dtype": dtype,
        "gpu": gpu,
        "driver": driver,
        "pytorch": torch.__version__,
        "weights_sha256": OFFICIAL_SHA256,
    }


def load_official_model():
    """Load the official frozen model and verify its SHA-256 checksum."""
    path = run_training.RUNS / evaluate.FROZEN_WEIGHTS
    if not path.exists():
        raise FileNotFoundError(
            f"Official weights not found at {path}. Freeze the official model or place "
            "official.safetensors in runs/frozen/."
        )
    if (path.parent / "frozen.json").exists():
        record = evaluate.load_frozen()
        if record["weights_sha256"] != OFFICIAL_SHA256:
            raise ValueError("The frozen weights are not the official model of the study.")
    elif checkpoint.file_sha256(path) != OFFICIAL_SHA256:
        raise ValueError(f"{path} does not match the official model SHA-256.")
    return weights.load(path)


def prepare(training, steps=MAIN_STEP, recorded_steps=RECORDED_STEPS, batch_size=BATCH_SIZE):
    """Create `runs/rule_copy/official/` with puzzles and job metadata, or verify existing."""
    path = condition_folder()
    rows, sample_part = save_sample(training)
    clues, solutions = training.clues(rows), training.solutions(rows)
    record = {
        "steps": int(steps),
        "recorded_steps": [int(s) for s in recorded_steps],
        "batch_size": int(batch_size),
        "rows_sha256": samples.checksum(rows),
        "puzzles_sha256": puzzle_checksum(clues, solutions),
        "model_sha256": OFFICIAL_SHA256,
        "code": code_checksums(),
    }
    if (path / "job.json").exists():
        saved = json.loads((path / "job.json").read_text())
        keys = [k for k in record if k != "code"]
        if [saved[k] for k in keys] != [record[k] for k in keys]:
            raise RuntimeError(f"{path} has different settings. Use a new folder.")
        return path
    path.mkdir(parents=True, exist_ok=True)
    _atomic_save_npz(
        path / "puzzles.npz",
        rows=rows,
        clues=clues,
        solutions=solutions,
        groups=training.groups[rows],
        grids=training.grids[rows],
        parts=training.part(rows),
        sample_part=sample_part,
    )
    write_json(path / "job.json", record)
    return path


def work(path, device):
    """Run or resume the trace worker in this process."""
    record = json.loads((path / "job.json").read_text())
    if record["code"] != code_checksums():
        raise RuntimeError("The code changed after the job folder was prepared.")
    with np.load(path / "puzzles.npz") as puzzles:
        clues, solutions = puzzles["clues"], puzzles["solutions"]
    if puzzle_checksum(clues, solutions) != record["puzzles_sha256"]:
        raise ValueError(f"The puzzles in {path} changed.")

    ver = versions(device)
    if not (path / "versions.json").exists():
        write_json(path / "versions.json", ver)
    elif json.loads((path / "versions.json").read_text()) != ver:
        raise RuntimeError(f"Runtime versions differ from the first start of {path}.")

    model = load_official_model().to(device).requires_grad_(False)
    step_fn = torch.compile(model.step, dynamic=False) if device.type == "cuda" else model.step
    clues_t = torch.from_numpy(clues).to(device)
    solutions_t = torch.from_numpy(solutions).to(device)

    stops = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stops.append(True))

    done = trace.run_set(
        path,
        model,
        step_fn,
        clues_t,
        solutions_t,
        record["steps"],
        tuple(record["recorded_steps"]),
        record["batch_size"],
        lambda: bool(stops),
    )
    if not done:
        raise SystemExit(train.STOPPED)

    correct = trace.load(path, "correct")
    end = {
        "puzzles": int(correct.shape[1]),
        "steps": int(correct.shape[0]),
        "solved_at_end": int((correct[-1] == 81).sum()),
    }
    write_json(path / "complete.json", end)


def run_job_command(args):
    """Acquire the project lock, prepare the trace folder and run the worker."""
    device = resolve_device(args.device)

    if device.type == "cuda":
        stops = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda num, _: stops.append(signal.Signals(num).name))
        parser = argparse.ArgumentParser()
        with run_training.open_report(parser) as (report, lock):
            training = samples.Training(args.train, args.split)
            path = prepare(training)
            if (path / "complete.json").exists():
                print("rule_copy_official: The trace is complete. Skipping.", flush=True)
                return 0
            reason = run_training.early_stop(report.status["hours"], stops)
            code, killed = None, False
            if reason is None:
                command = [
                    sys.executable, "-m", "bdh_sudoku.rule_copy.jobs",
                    "--worker", str(path), "--device", "cuda",
                ]
                code, reason, killed = run_training.run_job(
                    "rule_copy_official", command, report, lock, stops,
                    log=path / "speed.jsonl", death_signal="KILL",
                )
            exit_code = run_training.end_job("rule_copy_official", code, reason, killed, report)
            if exit_code is not None:
                return exit_code
            report.message("Rule-copy trace job is complete.", state="complete")
        return 0

    # CPU fallback: acquire the same lock file before preparing shared sample/trace files.
    (run_training.RUNS / "monitor").mkdir(parents=True, exist_ok=True)
    with open(run_training.RUNS / "monitor" / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another training, evaluation or study job holds the lock.") from None
        training = samples.Training(args.train, args.split)
        path = prepare(training)
        if (path / "complete.json").exists():
            print("rule_copy_official: The trace is complete. Skipping.", flush=True)
            return 0
        work(path, device)
    print("rule_copy_official: Complete on CPU.", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Record official model traces for rule-copy study.")
    parser.add_argument("--train", type=Path, default=REPO_DIR / "data" / "train.csv")
    parser.add_argument("--split", type=Path, default=REPO_DIR / "data" / "split")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        work(args.worker, resolve_device(args.device))
        return
    raise SystemExit(run_job_command(args))


if __name__ == "__main__":
    main()
