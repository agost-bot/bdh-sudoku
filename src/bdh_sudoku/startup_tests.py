"""This module does the startup tests on the graphics processing unit (GPU).

These short tests come before the real training. They start no real run. This command does them:

    python -m bdh_sudoku.startup_tests

The script does these parts in this order. The times are from one run on an NVIDIA GeForce RTX 5070
Ti. They include the time to read the data.

    part             updates  work after the updates                            minutes
    speed_1          300      a checkpoint and the scores                       8.8
    speed_2          300      the same work                                     8.7
    speed_4          300      the same work                                     8.7
    repeatability    300      the comparisons                                   4.3
    branch           210      the comparisons                                   3.1

The total time of this run was 34 minutes.

- The number in the name of a speed part is the number of layers. The part measures the first
  update separately, because `torch.compile` compiles the model in it. If the compiler has saved
  results on the disk, the first update takes less time. Each time includes all work on the GPU.
  After the updates, the part saves one checkpoint. After that, it measures the answers for a
  warm-up batch of 1,000 puzzles at 16 passes. This time includes the compile time. The part then
  measures 10,000 puzzles at 512 passes and 1,000 puzzles at 4,096 passes. The last measurement has
  all 37 saved points. The part does not compare the answers with the solutions. The memory of the
  scores includes the training data and the state of the trainer.
- The part `repeatability` does two runs with no stop, and one run that stops and continues. Each
  run has 2 layers and the short final schedule. After the stop and after the resume, the part
  compares the state with the checkpoint. It also gives the differences of the final weights.
- The part `branch` has 2 layers. It does a control run with the short final schedule (100 updates)
  and a run with the short search schedule (50 updates). A branch starts from the checkpoint before
  the decay of the search run (update 40). It uses the short final schedule (60 updates). The part
  compares the restored state with the checkpoint. It compares the learning rate of each update with
  the control. For each puzzle group, it compares the rows, the symmetries and the number of steps
  with no gradient. It also gives the differences of the final weights.

If a restored state is different, the trainer does no updates with it. The part saves a result that
did not pass.

All updates and all measurements use only training puzzles, and all runs use the training seed. A
run of these tests is too short for a progress score. If a loss or a gradient norm is not finite, or
if the GPU has no more memory, the part ends with an error.

Each part has its own process. Each 15 seconds, the script saves the time and uses the monitor of
`bdh_sudoku.run_training`. The GPU limits of this monitor also stop a part. The script saves each
GPU reading and each new warning. A warning that ends and starts again is a new warning. A part has
no training log. Thus there are no warnings about the work speed or about the time with no new log
line. The signals SIGTERM and SIGINT also stop the script and its part.

The script does not change the total time of the training script. For the first start of the
training script, include the value `total_hours` of `summary.json` in its option `--used-hours`.

After a part that is not complete, the script stops. The same command starts again at this part. A
result belongs to one commit. After a change of the commit, the script does all parts again. Before
each part, the script compares the commit, the versions and the state of the work tree (clean or not
clean) with their first values. If one of them is different, the script stops. To do one complete
part again with the same commit, delete its file. If all parts are complete and no necessary
comparison found a difference, the exit code is 0. If not, it is not 0. Only differences of the
final weights are permitted.

The output folder has these files:

- `summary.json` has the results of the complete parts and all tries. It also has the total time of
  all tries, also of failed and stopped tries. If the largest difference between weights is 0, they
  are equal. All times are in seconds, except `total_hours`. The memory is in bytes.
- `tries.json` has all tries. The script saves it each 15 seconds. If something kills the script,
  `summary.json` can be old. The next start of the script writes it again.
- `gpu.jsonl` has all GPU readings, with their times and parts. The summary does not have them.
- Each complete part has one file with its result. A new result replaces the old one.
- `runs/` has one new folder for each try, with its runs and checkpoints. The script deletes no
  folder.
"""

import argparse
import contextlib
import dataclasses
import functools
import gc
import json
import math
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

from bdh_sudoku import checkpoint, data, run_training, split, train
from bdh_sudoku.model import LAYER_COUNTS
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.score import (
    BATCH_SIZE,
    batch_answers,
    passes_to_steps,
    puzzle_batches,
    saved_passes,
)

SPEED_UPDATES = 300
FULL_SCORE_PUZZLES = 1_000  # The number of puzzles with all saved points.

# The short schedules have the same form as the schedules of the search runs and the final runs.
SEARCH = {"layers": 2, "updates": 50, "decay_start": 40, "warmup": 10}
FINAL_CHANGES = {"updates": 100, "decay_start": 80}
RESUME_UPDATE = 50  # The run with a stop in the repeatability test stops after this update.

# `ema` has the averaged weights. `draws` has the data position and the random states.
RESTORED = ("updates", "model", "ema", "optimizer", "draws")

STOP_SECONDS = 60  # A part has this time to end after SIGTERM.

# The process of a part gives these exit codes for these errors. Other errors give the exit code 1.
NOT_FINITE, NO_MEMORY = 4, 5
ERRORS = {
    NOT_FINITE: "A loss or a gradient norm is not finite.",
    NO_MEMORY: "The GPU has no more memory.",
}


# ---- The comparisons ----


def differences(first, second, name):
    """Return the names of the parts that are not the same in two values.

    The types, the keys and the lengths must also be the same.
    """
    if type(first) is not type(second):
        return [name]
    if isinstance(first, dict):
        # The keys 0 and 0.0 are equal. Thus also compare their types.
        if {(type(key), key) for key in first} != {(type(key), key) for key in second}:
            return [name]
        parts = [(key, first[key], second[key]) for key in first]
    elif isinstance(first, (list, tuple)):
        if len(first) != len(second):
            return [name]
        parts = zip(range(len(first)), first, second, strict=True)
    elif isinstance(first, torch.Tensor):
        same = first.dtype == second.dtype and torch.equal(first.cpu(), second.cpu())
        return [] if same else [name]
    else:
        return [] if first == second else [name]
    return [change for key, a, b in parts for change in differences(a, b, f"{name}.{key}")]


def restored_differences(saved, trainer):
    """Return the names of the values that are not the same in a checkpoint and in the trainer."""
    state = trainer.state()
    return [name for key in RESTORED for name in differences(saved[key], state[key], key)]


def weight_differences(first, second):
    """Compare two checkpoints. Return the largest absolute difference of the weights.

    Also return it for the averaged weights (exponential moving average, EMA).
    """
    return {
        key: max((first[key][name] - second[key][name]).abs().max().item() for name in first[key])
        for key in ("model", "ema")
    }


def record_updates(trainer):
    """Return a list. Each update adds its learning rate and the draws of its groups to it."""
    updates, groups = [], []
    real_update, real_next_group = trainer.update, trainer.draws.next_group

    def next_group():
        chosen, cells, digits, free_steps = real_next_group()
        rows = torch.from_numpy(trainer.data.rows[chosen.numpy()])
        groups.append({"rows": rows, "symmetries": (cells, digits), "free_steps": free_steps})
        return chosen, cells, digits, free_steps

    def update():
        groups.clear()
        real_update()
        rate = trainer.optimizer.param_groups[0]["lr"]
        updates.append({"rate": rate, "groups": list(groups)})

    trainer.update, trainer.draws.next_group = update, next_group
    return updates


def count_differences(control, other):
    """Compare the records of two runs. Return the number of differences of each type."""
    counts = dict.fromkeys(("rate", "rows", "symmetries", "free_steps"), 0)
    for first, second in zip(control, other, strict=True):
        counts["rate"] += first["rate"] != second["rate"]
        for one, two in zip(first["groups"], second["groups"], strict=True):
            for key in ("rows", "symmetries", "free_steps"):
                counts[key] += bool(differences(one[key], two[key], key))
    return counts


# ---- The parts. `open_run(config, resume=False)` returns a trainer and the folder of its run. ----


def peak_memory(device):
    """Return the largest GPU memory since the last call in bytes, and start a new measurement."""
    if device.type != "cuda":
        return None
    peak = {
        "allocated": torch.cuda.max_memory_allocated(),
        "reserved": torch.cuda.max_memory_reserved(),
    }
    torch.cuda.reset_peak_memory_stats()
    return peak


def timed(device, function):
    """Call a function. Return its result and its time in seconds, with all its work on the GPU."""

    def wait():
        if device.type == "cuda":
            torch.cuda.synchronize()

    wait()
    start = time.monotonic()
    result = function()
    wait()
    return result, time.monotonic() - start


def score_speed(model, clues, passes):
    """Measure the answers of a model at these pass counts. Do not compare them with solutions."""
    steps = [passes_to_steps(count, model.layers) for count in passes]

    def answer_all():
        for _, _, batch in puzzle_batches(clues, BATCH_SIZE):
            for result in batch_answers(model, batch, steps):
                result.cpu()

    peak_memory(clues.device)
    _, seconds = timed(clues.device, answer_all)
    return {
        "puzzles": len(clues),
        "batch_size": BATCH_SIZE,
        "passes": max(passes),
        "saved_points": len(passes),
        "seconds": seconds,
        "puzzles_per_second": len(clues) / seconds,
        "memory": peak_memory(clues.device),
    }


def speed_test(layers, open_run):
    """Measure the updates, a checkpoint and the scores for one layer count."""
    trainer, folder = open_run({"name": "speed", "layers": layers})
    peak_memory(trainer.device)
    first, *seconds = [timed(trainer.device, trainer.update)[1] for _ in range(SPEED_UPDATES)]
    memory = peak_memory(trainer.device)
    path, checkpoint_seconds = timed(
        trainer.device, lambda: checkpoint.save(folder, trainer.state(), named=False)
    )
    settings, clues = trainer.settings, trainer.data.clues  # These are only training puzzles.
    return {
        "passed": True,
        "settings": dataclasses.asdict(settings),
        "first_update_seconds": first,
        "update_seconds": {
            "updates": len(seconds),
            "mean": statistics.fmean(seconds),
            "standard_deviation": statistics.stdev(seconds),
            "smallest": min(seconds),
            "largest": max(seconds),
        },
        "update_memory": memory,
        "checkpoint_seconds": checkpoint_seconds,
        "checkpoint_bytes": path.stat().st_size,
        "warm_up_score": score_speed(trainer.ema, clues[-BATCH_SIZE:], [16]),
        "progress_score": score_speed(
            trainer.ema, clues[: settings.progress_puzzles], [settings.progress_passes]
        ),
        "full_score": score_speed(trainer.ema, clues[:FULL_SCORE_PUZZLES], saved_passes(layers)),
    }


def finish(trainer, folder):
    """Train to the end of the run. Return its last checkpoint."""
    train.train(trainer, folder)
    return checkpoint.load(checkpoint.latest(folder))


def recorded_run(open_run, config):
    """Do a run with no stop. Return the record of its updates and its last checkpoint."""
    trainer, folder = open_run(config)
    updates = record_updates(trainer)
    return updates, finish(trainer, folder)


def repeatability_test(open_run):
    """Compare two runs with no stop and one run that stops and continues."""
    final = SEARCH | FINAL_CHANGES
    first = finish(*open_run({"name": "first"} | final))
    second = finish(*open_run({"name": "second"} | final))

    config = {"name": "resumed"} | final
    trainer, folder = open_run(config)
    if train.train(trainer, folder, lambda: trainer.updates == RESUME_UPDATE):
        raise RuntimeError("The run did not stop.")
    saved = checkpoint.load(checkpoint.latest(folder))
    stopped_differences = restored_differences(saved, trainer)
    del trainer
    trainer, folder = open_run(config, resume=True)
    resumed_differences = restored_differences(saved, trainer)
    result = {
        "passed": saved["updates"] == RESUME_UPDATE
        and not stopped_differences + resumed_differences,
        "settings": first["settings"],
        "resume_update": saved["updates"],
        "stopped_state_differences": stopped_differences,
        "resumed_state_differences": resumed_differences,
        "weights_of_two_runs_with_no_stop": weight_differences(first, second),
    }
    if result["passed"]:  # A trainer with a wrong state does no updates.
        resumed = finish(trainer, folder)
        result["weights_of_first_and_resumed_run"] = weight_differences(first, resumed)
    return result


def branch_test(open_run):
    """Compare a branch with a control that uses the final schedule from its start."""
    final = SEARCH | FINAL_CHANGES
    control_updates, control = recorded_run(open_run, {"name": "control"} | final)
    search_updates, search = recorded_run(open_run, {"name": "search"} | SEARCH)

    start = f"search/named/update_{SEARCH['decay_start']:08d}.pt"
    trainer, folder = open_run({"name": "branch", "start": start, "changes": FINAL_CHANGES})
    state_differences = restored_differences(checkpoint.load(folder.parent / start), trainer)
    if state_differences:  # A trainer with a wrong state does no updates.
        return {"passed": False, "branch_state_differences": state_differences}
    start_update = trainer.updates
    branch_updates = record_updates(trainer)
    branch = finish(trainer, folder)

    # The updates of the search run before the start of the branch also belong to the branch.
    updates = search_updates[:start_update] + branch_updates
    counts = count_differences(control_updates, updates)
    return {
        "passed": not any(counts.values()),
        "search_settings": search["settings"],
        "control_settings": control["settings"],
        "branch_settings": branch["settings"],
        "start_update": start_update,
        "branch_state_differences": state_differences,
        "compared_updates": len(updates),
        "compared_groups": sum(len(update["groups"]) for update in updates),
        "differences": counts,
        "weights_of_control_and_branch": weight_differences(control, branch),
    }


PARTS = {f"speed_{n}": functools.partial(speed_test, n) for n in LAYER_COUNTS}
PARTS |= {"repeatability": repeatability_test, "branch": branch_test}


# ---- The processes, the GPU monitor and the summary ----


def write_json(path, value):
    """Replace a file. Other programs can read the old or the new file, but not a part."""
    new = path.with_suffix(".tmp")
    new.write_text(json.dumps(value, indent=1) + "\n")
    new.replace(path)


def do_part(part, args):
    """Do one part in this process and save its result."""
    arrays, _, _ = split.load_split(args.split, split.PROJECT_SHA256)
    puzzles = data.load_train(args.train)
    (args.out / "runs").mkdir(exist_ok=True)
    runs = Path(tempfile.mkdtemp(prefix=f"{part}_", dir=args.out / "runs"))

    def open_run(config, resume=False):
        gc.collect()  # This removes the last trainer from the GPU.
        torch.compiler.reset()  # Each run compiles the model again, as in a new process.
        return train.open_run(config, runs, puzzles, arrays, train.DEVICE, resume)

    try:
        result = PARTS[part](open_run)
    except (FloatingPointError, torch.OutOfMemoryError) as error:
        traceback.print_exc()
        raise SystemExit(
            NOT_FINITE if isinstance(error, FloatingPointError) else NO_MEMORY
        ) from error
    write_json(args.out / f"{part}.json", result)


def nvidia_smi(*names):
    """Return the values of `nvidia-smi` for the first GPU as texts."""
    query = "--query-gpu=" + ",".join(names)
    command = ["nvidia-smi", "--id=0", query, "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    return [text.strip() for text in result.stdout.split(",")]


def versions():
    """Return the commit, the state of the work tree, and the GPU, driver and PyTorch versions."""

    def git(*arguments):
        command = ["git", "--no-optional-locks", *arguments]
        result = subprocess.run(
            command, cwd=REPO_DIR, stdout=subprocess.PIPE, text=True, check=True
        )
        return result.stdout.strip()

    gpu, driver = nvidia_smi("name", "driver_version")
    return {
        "commit": git("rev-parse", "HEAD"),
        "clean_tree": git("status", "--porcelain") == "",
        "gpu": gpu,
        "driver": driver,
        "pytorch": torch.__version__,
    }


def load_tries(out):
    """Return the saved tries of all parts."""
    path = out / "tries.json"
    return json.loads(path.read_text()) if path.exists() else []


def run_part(part, command, out, code):
    """Do a part in a new process and monitor the GPU. Return True if the part is complete.

    `code` has the values of `versions`.
    """
    tries, temperatures, active = load_tries(out), [], []
    record = {"part": part} | code
    record |= {"seconds": 0.0, "exit_code": None, "stop": None, "warnings": []}
    tries.append(record)
    start = time.monotonic()
    # A part has no log. With an infinite time, there is no warning about new log lines.
    monitor = run_training.Monitor(out / "no_log", 0, math.inf)

    def save(**changes):
        highest = max(temperatures, default=None)
        record.update(changes, seconds=time.monotonic() - start, highest_temperature=highest)
        write_json(out / "tries.json", tries)

    # If this process dies, the kernel sends SIGTERM to the process of the part.
    process = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", *command])
    try:
        while process.poll() is None:
            values, warnings, reason = monitor.read(time.monotonic())
            if "error" not in values:
                temperatures.append(int(values["temperature"]))
            with open(out / "gpu.jsonl", "a") as file:
                line = {"time": run_training.utc_time(), "part": part} | values
                file.write(json.dumps(line) + "\n")
            for warning in warnings:
                if warning not in active:
                    record["warnings"].append(warning)
                    print(f"{part}: Warning: {warning}", flush=True)
            active = warnings
            save(stop=reason)
            if reason is not None:
                break
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(run_training.INTERVAL)
    except BaseException as error:
        # A second signal must not stop the code below. `timeout` can send two signals.
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, signal.SIG_IGN)
        record["stop"] = f"The script stopped: {type(error).__name__}."
        raise
    finally:
        process.terminate()
        try:
            process.wait(STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.returncode != 0 and record["stop"] is None:
            record["stop"] = ERRORS.get(process.returncode, "The part has an error.")
        save(exit_code=process.returncode)
    print(f"{part}: The exit code is {process.returncode}. {record['stop'] or ''}", flush=True)
    return process.returncode == 0


def complete_results(out, commit):
    """Return the result of each part that is complete with this commit."""
    tries = load_tries(out)
    commits = {record["part"]: record["commit"] for record in tries if record["exit_code"] == 0}
    return {
        part: json.loads((out / f"{part}.json").read_text())
        for part in PARTS
        if commits.get(part) == commit and (out / f"{part}.json").exists()
    }


def write_summary(out, commit):
    """Write the summary. Return True if all parts are complete and passed."""
    results, tries = complete_results(out, commit), load_tries(out)
    passed = len(results) == len(PARTS) and all(result["passed"] for result in results.values())
    summary = {
        "passed": passed,
        "commit": commit,
        "seed": train.SEED,
        "total_hours": sum(record["seconds"] for record in tries) / 3600,
        "parts": results,
        "tries": tries,
    }
    write_json(out / "summary.json", summary)
    return passed


def run_parts(out, command):
    """Do each part that is not complete. Stop after a part that does not complete.

    `command` gives the command of a part. Return True if all parts are complete and passed.
    """
    out.mkdir(parents=True, exist_ok=True)
    code = versions()
    commit = code["commit"]
    for part in PARTS:
        if part in complete_results(out, commit):
            print(f"{part}: The part is complete. The script skips it.", flush=True)
            continue
        if versions() != code:
            print("The commit, a version or the state of the work tree changed.", flush=True)
            break
        try:
            complete = run_part(part, command(part), out, code)
        finally:
            write_summary(out, commit)
        if not complete:
            break
    return write_summary(out, commit)


def main():
    parser = argparse.ArgumentParser(description="Do the startup tests on the GPU.")
    parser.add_argument("--train", type=Path, default=REPO_DIR / "data" / "train.csv")
    parser.add_argument("--split", type=Path, default=REPO_DIR / "data" / "split")
    parser.add_argument("--out", type=Path, default=REPO_DIR / "startup_tests")
    parser.add_argument("--part", choices=PARTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.part is not None:
        do_part(args.part, args)
        return

    # A stop signal ends this process with an exception. Thus it first stops the part.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    command = [sys.executable, "-m", "bdh_sudoku.startup_tests"]
    for name in ("train", "split", "out"):
        command += [f"--{name}", str(getattr(args, name))]
    if not run_parts(args.out, lambda part: [*command, "--part", part]):
        raise SystemExit("The startup tests are not complete, or a comparison found a difference.")


if __name__ == "__main__":
    main()
