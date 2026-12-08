"""The jobs of the interpretability study on the graphics processing unit (GPU), and their checks.

    python -m bdh_sudoku.interpretability.jobs J0 J3 J4

The script does the jobs in the given order. Each condition of a job is one process. The GPU
monitor of the training script watches it (`run_training.run_job`): the lock, the temperature
limits, the stop signals and the limit of the total time. Each condition has its folder
`runs/interp/<job>/<condition>/` with these files:

- `job.json`: the settings, the checksums of the puzzles, of the model and of the code, and the
  versions.
- `puzzles.npz`: the rows, the clues and the solutions of the condition.
- `extra.npz`: the synapse neurons (only job J10).
- `batches/`: one file for each batch (see `trace.run_set`). A new start skips the saved batches.
- `speed.jsonl` and, at the end, `complete.json`.

Before the first job, the script draws the main sample and the pool if they are not saved. Before
the first job that needs them, it draws the failure sets from the result of job J3. After each job,
it does the checks of the job and saves them in `runs/interp/<job>/checks.json`. If job J0 shows
that the copy of the layer gives different answers, the script stops with an error.

The folder `runs/interp/` is private. It has a result for each puzzle.
"""

import argparse
import dataclasses
import json
import signal
import sys
from pathlib import Path

import numpy as np
import torch

from bdh_sudoku import checkpoint, data, evaluate, run_training, split, train, weights
from bdh_sudoku.interpretability import conditions, samples, trace
from bdh_sudoku.interpretability.conditions import Condition
from bdh_sudoku.interpretability.layers import Change
from bdh_sudoku.model import BDH, HEADS
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.records import nvidia_smi, write_json
from bdh_sudoku.score import passes_to_steps, saved_passes, solved

OFFICIAL_SHA256 = "e30f666d880b6b7c6a1ada22913af2a5e847e30fd2c9a1f1b8a102d1487707b6"
TRAINING_SCORE = "training_final_2_125000_run1"  # The saved score of the 5,000 fixed puzzles.
MAIN_STEP = 2_048  # 4,096 passes.
LONG_STEP = 8_192  # 16,384 passes.
POWERS = tuple(2**k for k in range(12))  # The statistics steps 1, 2, 4, ..., 2,048.
WINDOW = 64  # The steps of an end window.
SYNAPSE_NEURONS = 128
JOBS = ("J0", "J3", "J4", "J5", "J7", "J6", "J1", "J2", "J8", "J10", "J9")
DEVICE = train.DEVICE
# The study code of the jobs. A job continues only with the same code. The analysis is not in it.
JOB_CODE = ("conditions.py", "jobs.py", "layers.py", "samples.py", "trace.py")


def folder():
    return run_training.RUNS / "interp"


def samples_folder():
    return folder() / "samples"


@dataclasses.dataclass(frozen=True)
class Item:
    """One condition of a job, with its puzzles (rows of `train.csv`) and its trace."""

    condition: Condition
    rows: np.ndarray
    spec: trace.Spec
    base: str | None = None  # The condition folder with the answers for the hints by confidence.
    extra: dict | None = None  # The synapse neurons.


def every(step, last, first=None):
    """Return the steps first, first + step, ... up to last. By default, first is step."""
    return tuple(range(first or step, last + 1, step))


def window(end):
    """Return the 64 steps of the window that ends at `end`, from step 1 on."""
    return tuple(range(max(1, end - WINDOW + 1), end + 1))


def steps_of(*groups):
    return tuple(sorted(set().union(*map(set, groups))))


def make_spec(condition, steps, **values):
    return trace.Spec(steps=condition.steps or steps, batch_size=condition.batch_size, **values)


# ---- The samples ----


def load_training(args):
    return samples.Training(args.train, args.split)


def draw_samples(training):
    """Draw and save the main sample and the pool, if they are not saved."""
    if not (samples_folder() / "main.npy").exists():
        samples.save(samples_folder(), "main", samples.draw_main(training), training)
    if not (samples_folder() / "pool.npy").exists():
        main = samples.load(samples_folder(), "main")
        samples.save(samples_folder(), "pool", samples.draw_pool(training, main), training)


def draw_failure_sets(training):
    """Draw and save the failure sets from the result of job J3, if they are not saved."""
    if (samples_folder() / "failures.npy").exists():
        return
    result = folder() / "J3" / "official"
    if not (result / "complete.json").exists():
        raise RuntimeError("The failure sets need the complete job J3.")
    pool = samples.load(samples_folder(), "pool")
    correct = trace.load(result, "correct")
    failures, late, late_step, causal_failures, causal_late = samples.draw_failures(pool, correct)
    late_extra = {"late_step": int(late_step)}
    samples.save(samples_folder(), "failures", failures, training)
    one = samples.first_of_each_grid(failures, training.grids)
    samples.save(samples_folder(), "failures_one", one, training)
    samples.save(samples_folder(), "late", late, training, late_extra)
    samples.save(samples_folder(), "causal_failures", causal_failures, training)
    samples.save(samples_folder(), "causal_late", causal_late, training)


def late_step():
    record = json.loads((samples_folder() / "samples.json").read_text())
    return record["late"]["late_step"]


# ---- The jobs ----


def job_items(job, args):
    """Return the conditions of a job in their order."""
    load = lambda name: samples.load(samples_folder(), name)  # noqa: E731
    if job == "J0":
        arrays, _, _ = split.load_split(args.split, split.PROJECT_SHA256)
        rows = evaluate.training_rows(arrays)
        points = tuple(passes_to_steps(p, 2) for p in saved_passes(2))
        items = []
        found = (Condition("a"), Condition("b", copy=True), Condition("c", batch_size=250))
        for condition in found:
            stats = (8, MAIN_STEP) if condition.name == "a" else ()
            spec = make_spec(condition, MAIN_STEP, answer_steps=points, stats_steps=stats)
            items.append(Item(condition, rows, spec))
        return items
    if job == "J3":
        spec = trace.Spec(steps=MAIN_STEP, answer_steps=(MAIN_STEP,))
        return [Item(Condition("official"), load("pool"), spec)]
    if job == "J4":
        end = late_step()
        answer_steps = steps_of(
            window(end), window(MAIN_STEP), window(LONG_STEP), every(64, LONG_STEP)
        )
        rows = load("failures")
        spec = trace.Spec(
            steps=LONG_STEP,
            answer_steps=answer_steps,
            state_steps=(MAIN_STEP, LONG_STEP),
            state_rows=len(rows),
            conflicts=True,
            state_change=True,
        )
        return [Item(Condition("official"), rows, spec)]
    if job == "J5":
        answer_steps = steps_of(window(late_step()), every(64, MAIN_STEP))
        spec = trace.Spec(steps=MAIN_STEP, answer_steps=answer_steps, conflicts=True)
        return [Item(Condition("official"), load("late"), spec)]
    if job == "J7":
        items = []
        for prefix, name, kinds in (
            ("CF", "causal_failures", ("hint1_1", "hint1_2", "hint1_3", "hint_conf", "hint_low")),
            ("CL", "causal_late", ("hint1_1",)),
        ):
            rows = load(name)
            plain = [
                Condition(f"{prefix}_base"),
                Condition(f"{prefix}_batch250", batch_size=250),
                Condition(f"{prefix}_sym", puzzles="sym"),
            ]
            changed = [Condition(f"{prefix}_{kind}", puzzles=kind) for kind in kinds]
            for condition in plain + changed:
                spec = make_spec(condition, MAIN_STEP, answer_steps=(MAIN_STEP,))
                items.append(Item(condition, rows, spec, base=f"{prefix}_base"))
        return items
    if job == "J6":
        spec = trace.Spec(
            steps=LONG_STEP, answer_steps=every(64, LONG_STEP), conflicts=True, state_change=True
        )
        return [Item(Condition("official"), samples.subset(load("main"), "long"), spec)]
    if job in ("J1", "J2"):
        main = load("main")
        rows = main if job == "J1" else samples.untrained_set(main)
        model = "official" if job == "J1" else "untrained"
        spec = trace.Spec(
            steps=MAIN_STEP,
            answer_steps=steps_of(POWERS, every(64, MAIN_STEP)),
            state_steps=POWERS,
            state_rows=samples.SUBSETS["probes"][1],
            stats_steps=POWERS,
            conflicts=True,
        )
        return [Item(Condition(model, model=model), rows, spec)]
    if job == "J8":
        names = {
            "base": Change(),
            "read0": Change(read="zero"),
            "readswap": Change(swap=True),
            "peers": Change(read="peers"),
            "nonpeers": Change(read="nonpeers"),
        } | {f"head{h}": Change(heads_off=(h,)) for h in range(HEADS)}
        rows = samples.subset(load("main"), "causal_main")
        items = []
        for condition in [Condition(n, change=c) for n, c in names.items()]:
            spec = make_spec(condition, MAIN_STEP, answer_steps=(MAIN_STEP,))
            items.append(Item(condition, rows, spec))
            if condition.name == "base":
                batch250 = Condition("batch250", batch_size=250)
                spec = make_spec(batch250, MAIN_STEP, answer_steps=(MAIN_STEP,))
                items.append(Item(batch250, rows, spec))
        return items
    if job == "J9":
        rows = samples.subset(load("main"), "causal_main")
        layer_steps = {1: 4_096, 3: 1_365, 4: 1_024}
        found = [
            Condition(f"K{k}", change=Change(layers=k), steps=steps)
            for k, steps in layer_steps.items()
        ]
        for layer, head in [(layer, head) for layer in range(2) for head in range(HEADS)]:
            change = Change(layer_heads_off=((layer, head),))
            found.append(Condition(f"layer{layer + 1}_head{head}", change=change))
        items = []
        for condition in found:
            last = condition.steps or MAIN_STEP
            spec = make_spec(condition, MAIN_STEP, answer_steps=(last,))
            items.append(Item(condition, rows, spec))
        return items
    if job == "J10":
        rows = samples.subset(load("main"), "synapses")
        items = []
        for model in ("official", "untrained"):
            spec = trace.Spec(steps=MAIN_STEP, synapse_step=MAIN_STEP)
            extra = synapse_neurons(model)
            items.append(Item(Condition(model, model=model), rows, spec, extra=extra))
        return items
    raise ValueError(f"The job {job} is not known.")


def synapse_neurons(model):
    """Return the y and x neurons of the synapse test (layers, HEADS, 128).

    The choice uses only the 4,000 neuron puzzles (main sample rows 8,001 to 12,000): the counts of
    job J1 for the official model and of job J2 for the untrained model, at step 2,048, on all
    cells, for each layer apart. "top" has the 128 x neurons with the most active cells. "random"
    has 128 random x neurons with an active cell.
    """
    if model == "official":
        start = samples.SUBSETS["neurons"][0]  # The position in the main sample (job J1).
        result = folder() / "J1" / "official"
    else:
        start = samples.SUBSETS["probes"][1]  # The position in the untrained set (job J2).
        result = folder() / "J2" / "untrained"
    counts = trace.load(result, "neuron_counts", (start, start + 4_000))[POWERS.index(MAIN_STEP)]
    activity = counts[:, :, :, 1]  # (layers, HEADS, 2 for x and y, neurons)
    random = samples.generator("synapses")
    y_index = np.argsort(-activity[:, :, 1], axis=-1, kind="stable")[..., :SYNAPSE_NEURONS]
    top = np.argsort(-activity[:, :, 0], axis=-1, kind="stable")[..., :SYNAPSE_NEURONS]
    chosen = [
        [
            np.sort(random.choice(np.flatnonzero(row > 0), SYNAPSE_NEURONS, replace=False))
            for row in heads
        ]
        for heads in activity[:, :, 0]
    ]
    return {"y_index": y_index, "x_index": {"top": top, "random": np.array(chosen)}}


# ---- The records of a job ----


def code_checksums():
    """Return the checksums of the score code, the locked packages and the job code of the study."""
    names = [f"src/bdh_sudoku/interpretability/{name}" for name in JOB_CODE]
    study = {name: checkpoint.file_sha256(REPO_DIR / name) for name in names}
    return evaluate.code_checksums() | study


def as_tuples(value):
    """Return the value with each list changed to a tuple, also in lists of lists."""
    return tuple(map(as_tuples, value)) if isinstance(value, list) else value


def condition_of(record):
    """Return the condition of a saved `job.json`."""
    values = record["condition"]
    change = Change(**{name: as_tuples(value) for name, value in values["change"].items()})
    return Condition(**(values | {"change": change}))


def spec_of(record):
    """Return the trace settings of a saved `job.json`."""
    return trace.Spec(**{name: as_tuples(value) for name, value in record["spec"].items()})


def versions():
    """Return the GPU, driver and PyTorch versions. The study code has its checksums in the job."""
    gpu, driver = nvidia_smi("name", "driver_version") if DEVICE.type == "cuda" else ("cpu", "")
    return {"gpu": gpu, "driver": driver, "pytorch": torch.__version__,
            "weights_sha256": OFFICIAL_SHA256}


def puzzle_checksum(clues, solutions):
    content = np.ascontiguousarray(clues).tobytes() + np.ascontiguousarray(solutions).tobytes()
    return data.sha256(content)


def neuron_checksum(extra):
    """Return the checksum of the synapse neurons of a condition, or None."""
    if extra is None:
        return None
    return data.sha256(json.dumps(extra, default=np.ndarray.tolist, sort_keys=True).encode())


def prepare(job, item, training):
    """Make the folder of a condition. If it exists, make sure that it has the same settings."""
    path = folder() / job / item.condition.name
    training.check(item.rows)
    clues, solutions = training.clues(item.rows), training.solutions(item.rows)
    base = None
    if item.condition.puzzles in ("hint_conf", "hint_low"):
        base_folder = folder() / job / item.base
        base = {
            name: trace.load(base_folder, name)[-1] for name in ("answers", "log_confidences")
        }
    clues, solutions, changed = conditions.change_puzzles(item.condition, clues, solutions, base)
    record = {
        "job": job,
        "condition": dataclasses.asdict(item.condition),
        "spec": dataclasses.asdict(item.spec),
        "rows_sha256": samples.checksum(item.rows),
        "puzzles_sha256": puzzle_checksum(clues, solutions),
        "changed_puzzles": int(changed.sum()),
        "model": OFFICIAL_SHA256 if item.condition.model == "official" else "untrained",
        "synapse_neurons_sha256": neuron_checksum(item.extra),
        "code": code_checksums(),
    }
    if (path / "job.json").exists():
        # The worker makes sure that a job continues only with the same code.
        saved = json.loads((path / "job.json").read_text())
        keys = [key for key in record if key != "code"]
        if [saved[key] for key in keys] != json.loads(json.dumps([record[key] for key in keys])):
            raise RuntimeError(f"{path} has different settings. Use a new folder.")
        return path
    path.mkdir(parents=True)
    values = {"rows": item.rows, "clues": clues, "solutions": solutions, "changed": changed,
              "groups": training.groups[np.asarray(item.rows)]}
    np.savez(path / "puzzles.npz", **values)
    if item.extra is not None:
        np.savez(path / "extra.npz", y_index=item.extra["y_index"],
                 **{f"x_{name}": index for name, index in item.extra["x_index"].items()})
    write_json(path / "job.json", record)
    return path


# ---- One condition in its own process ----


def load_model(kind):
    """Return the official model (checked frozen weights) or the untrained model."""
    record = evaluate.load_frozen()
    if record["weights_sha256"] != OFFICIAL_SHA256:
        raise ValueError("The frozen weights are not the official model of the study.")
    if kind == "official":
        return weights.load(run_training.RUNS / evaluate.FROZEN_WEIGHTS)
    return BDH(2, train.torch_generator(train.WEIGHTS))


def work(path):
    """Do one condition, or continue it. Exit with the code 3 after a stop."""
    if DEVICE.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The study jobs need a graphics processing unit (GPU).")
    record = json.loads((path / "job.json").read_text())
    if record["code"] != code_checksums():
        raise RuntimeError("The code is different from the code of the job. Start a new command.")
    condition, spec = condition_of(record), spec_of(record)
    with np.load(path / "puzzles.npz") as puzzles:
        clues, solutions = puzzles["clues"], puzzles["solutions"]
    if puzzle_checksum(clues, solutions) != record["puzzles_sha256"]:
        raise ValueError(f"The puzzles of {path} changed.")
    extra = None
    if (path / "extra.npz").exists():
        with np.load(path / "extra.npz") as values:
            x_index = {k.removeprefix("x_"): values[k] for k in values.files if k.startswith("x_")}
            extra = {"y_index": values["y_index"], "x_index": x_index}
    model = load_model(condition.model).to(DEVICE).requires_grad_(False)
    step_function = conditions.step_function(model, condition, DEVICE)
    clues = torch.from_numpy(clues).to(DEVICE)
    solutions = torch.from_numpy(solutions).to(DEVICE)
    # All batches of a condition use the same versions.
    if not (path / "versions.json").exists():
        write_json(path / "versions.json", versions())
    elif json.loads((path / "versions.json").read_text()) != versions():
        raise RuntimeError(f"The versions are different from the first start of {path}.")
    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stops.append(True))
    should_stop = lambda: bool(stops)  # noqa: E731
    if not trace.run_set(
        path, model, step_function, clues, solutions, spec, condition.change, should_stop, extra
    ):
        raise SystemExit(train.STOPPED)
    correct = trace.load(path, "correct")
    solved_puzzles = int((correct[-1] == 81).sum())
    end = {"puzzles": correct.shape[1], "solved_at_end": solved_puzzles}
    write_json(path / "complete.json", end)


# ---- The checks ----


def answers_at(path, step):
    """Return the answers (puzzles, 81) of a condition at a step."""
    spec = json.loads((path / "job.json").read_text())["spec"]
    return trace.load(path, "answers")[spec["answer_steps"].index(step)]


def solved_at(path, step):
    """Return True for each puzzle of a condition that is solved at a step."""
    with np.load(path / "puzzles.npz") as puzzles:
        solutions = puzzles["solutions"]
    return solved(answers_at(path, step), solutions)


def positions_of(rows, of):
    """Return the position of each row in the array `of`."""
    order = np.argsort(of)
    return order[np.searchsorted(of, rows, sorter=order)]


def different(first, second):
    """Return the number of puzzles with a different answer in one cell or more."""
    return int((first != second).any(axis=-1).sum())


# The checks of the base answers at step 2,048: (job, condition, sample, reference job, condition).
REFERENCES = [
    ("J4", "official", "pool", "J3", "official"),
    ("J5", "official", "pool", "J3", "official"),
    ("J7", "CF_base", "pool", "J3", "official"),
    ("J7", "CL_base", "pool", "J3", "official"),
    ("J6", "official", "main", "J1", "official"),
    ("J8", "base", "main", "J1", "official"),
]
J0_AGREEMENT = 0.999  # The smallest share of cells with the same eager and compiled answers.


def complete(path):
    return (path / "complete.json").exists()


def j0_passes(found):
    """Return True if the checks of job J0 permit the other jobs."""
    agreement = min(found["eager_cell_agreement"].values())
    return found["a_against_saved_score"] == 0 and found["b_against_a"] == 0 and (
        agreement >= J0_AGREEMENT
    )


def checks(job):
    """Return the checks of a job (plan section 2).

    A check against a different job needs both jobs. Thus the checks of a job also do the checks
    of earlier jobs that need this job.
    """
    base = folder() / job
    if job == "J0":
        passes = saved_passes(2)
        score = run_training.RUNS / "scores" / TRAINING_SCORE
        saved = evaluate.load_answers(score, passes, evaluate.TRAINING_PUZZLES)
        found = {name: trace.load(base / name, "answers") for name in ("a", "b", "c")}
        eager = trace.load(base / "a", "step_answers")
        points = [passes_to_steps(p, 2) for p in passes]
        agreement = {
            str(step): float((eager[place] == found["a"][points.index(step)]).mean())
            for place, step in enumerate((8, MAIN_STEP))
        }
        end = points.index(MAIN_STEP)
        turnover = solved_at(base / "c", MAIN_STEP) != solved_at(base / "a", MAIN_STEP)
        return {
            "a_against_saved_score": different(found["a"], saved),
            "b_against_a": different(found["b"], found["a"]),
            "c_against_a_at_main_step": different(found["c"][end], found["a"][end]),
            "c_turnover_at_main_step": int(turnover.sum()),
            "eager_cell_agreement": agreement,
        }
    out = {}
    for own_job, name, sample, reference, reference_name in REFERENCES:
        own, other = folder() / own_job / name, folder() / reference / reference_name
        if job not in (own_job, reference) or not (complete(own) and complete(other)):
            continue
        with np.load(own / "puzzles.npz") as puzzles:
            rows, solutions = puzzles["rows"], puzzles["solutions"]
        places = positions_of(rows, samples.load(samples_folder(), sample))
        own_answers = answers_at(own, MAIN_STEP)
        other_answers = answers_at(other, MAIN_STEP)[places]
        own_solved, other_solved = solved(own_answers, solutions), solved(other_answers, solutions)
        out[f"{own_job}_{name}_against_{reference}"] = {
            "different_answers": different(own_answers, other_answers),
            "solved_only_here": int((own_solved & ~other_solved).sum()),
            "solved_only_in_reference": int((~own_solved & other_solved).sum()),
        }
    return out


# ---- The command ----


def run_jobs(jobs, args, report, lock, stops):
    """Do the conditions of each job in their own processes. Return the exit code of the script."""
    training = load_training(args)
    draw_samples(training)
    for job in jobs:
        if job in ("J4", "J5", "J7"):
            draw_failure_sets(training)
        for item in job_items(job, args):
            path = prepare(job, item, training)
            name = f"interp_{job}_{item.condition.name}"
            if complete(path):
                report.message(f"{name}: The condition is complete. The script skips it.")
                saved = json.loads((path / "job.json").read_text())["code"]
                if saved != code_checksums() and job == "J0":
                    # J0 makes sure that the job code gives the answers of the score.
                    text = f"{name}: The condition used different job code. Do J0 again."
                    report.message(text, state="failed")
                    return run_training.FAILED
                if saved != code_checksums():
                    report.message(f"{name}: Warning: The condition used different job code.")
                continue
            code, killed = None, False
            reason = run_training.early_stop(report.status["hours"], stops)
            if reason is None:
                module = "bdh_sudoku.interpretability.jobs"
                command = [sys.executable, "-m", module, "--worker", str(path)]
                log = path / "speed.jsonl"
                code, reason, killed = run_training.run_job(
                    name, command, report, lock, stops, log=log, death_signal="KILL"
                )
            exit_code = run_training.end_job(name, code, reason, killed, report)
            if exit_code is not None:
                return exit_code
        found = checks(job)
        write_json(folder() / job / "checks.json", found)
        report.message(f"interp_{job}: The checks: {json.dumps(found)}")
        if job == "J0" and not j0_passes(found):
            text = "interp_J0: The answers are not the answers of the score. Find the cause."
            report.message(text, state="failed")
            return run_training.FAILED
    report.message("All study jobs are complete.", state="complete")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Do the GPU jobs of the interpretability study.")
    parser.add_argument("jobs", nargs="*", choices=JOBS)
    parser.add_argument("--train", type=Path, default=REPO_DIR / "data" / "train.csv")
    parser.add_argument("--split", type=Path, default=REPO_DIR / "data" / "split")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        work(args.worker)
        return
    if not args.jobs:
        parser.error("Give one or more jobs.")
    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda number, _: stops.append(signal.Signals(number).name))
    with run_training.open_report(parser) as (report, lock):
        code = run_jobs(args.jobs, args, report, lock, stops)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
