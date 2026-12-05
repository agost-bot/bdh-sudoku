"""These tests cover the evaluator. They use made-up puzzles and a small model on the central
processing unit (CPU).

If one of two puzzles has one wrong cell, the score is exactly 1/2. The set of each score has only
its own puzzles in the correct order, and each group has the correct puzzles. A score that stops
continues at the first batch with no saved file and gives the same answers. One test does this with
the full command, its own process for each score, and the termination signal (SIGTERM). A command
that stops skips its complete scores at the next start. No other command can use its folders. After
a complete command, the same command starts new scores. The ledger has each start, and one end for
each complete score, also after a stop or the death of the script. If a version or the score code
changed, a new command starts new scores. If one of them changed after the job, the score stops
before its first batch.

The repeat test, the symmetry test and the test with more passes give known counts for made-up
answers. The count of the shared solution grids also finds grids with a symmetry. The official test
needs an approval. Its job and result have the checksum of the test file. A different test file is
an error. A different text of the approval continues the same score. If a different script has the
lock, the evaluator does not start. The evaluator loads the checkpoints of the trainer.

The tests of the export and the freeze need the package `safetensors`. The exported weights give the
same answers as the averaged weights in the checkpoint. Only the end of a complete run can become
the frozen model. If the freeze stops before its end, it saves nothing. A changed checkpoint,
weights file or score code is an error. The jobs of the frozen model have the planned numbers of
passes. The comparisons need the complete selection score of the frozen model.
"""

import argparse
import ast
import fcntl
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from made_up import made_up_puzzles, write_csv

from bdh_sudoku import checkpoint, data, evaluate, model, run_training, score, train
from bdh_sudoku.canonical import canonical_forms, grid_numbers
from bdh_sudoku.grid import clues_agree, is_valid_solution
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.symmetry import apply_symmetries, random_symmetries

PUZZLES, GRIDS = made_up_puzzles(24, seed=100)
ROWS = np.random.default_rng(101).permutation(len(PUZZLES.clues)).astype(np.int32)
ARRAYS = {
    "grids": GRIDS.astype(np.int32),
    "training": np.sort(ROWS[:20]),
    "selection": ROWS[20:34],
    "selection_random": np.arange(14) % 3 != 0,
    "confirmation": np.sort(ROWS[34:]),
    "confirmation_random": np.arange(len(ROWS) - 34) % 2 == 0,
}
ARGS = argparse.Namespace(train=None, split=None, test=None, runs=None, approved=None)
VERSIONS = {"commit": "c", "clean_tree": True, "gpu": "g", "driver": "d", "pytorch": "p"}
MODEL = "search_2/named/update_00000002.pt"  # This is the end of the run.
SMALL = {"p_max": 3, "r_steps": 2, "k_group": 1, "groups": 2, "group_size": 3}
SMALL |= {"updates": 2, "decay_start": 1, "warmup": 1, "progress_puzzles": 5}


def changes(runs):
    """Return the changes for the tests: a runs folder, made-up data and small numbers."""
    return (
        (run_training, "RUNS", runs),
        (train, "DEVICE", torch.device("cpu")),
        (model, "NEURONS", 64),
        (evaluate.split, "load_split", lambda *_: (ARRAYS, None, None)),
        (evaluate.data, "load_train", lambda _: PUZZLES),
        (evaluate, "versions", lambda: dict(VERSIONS)),
        (evaluate, "BATCH_SIZE", 4),
        (evaluate, "TRAINING_PUZZLES", 6),
        (evaluate, "FIRST_PUZZLES", 5),
        (evaluate, "saved_passes", lambda layers: [4, 8]),
    )


# The test of the full command uses this script for the process of a score. In its second batch,
# the process makes one file and waits for a different file. The test sends the stop signal after
# the first file exists. It makes the second file after the script sent SIGTERM to the process.
WORKER = """
import sys, time
sys.path.insert(0, {tests!r})
import test_evaluation
from pathlib import Path
from bdh_sudoku import evaluate

assert sys.argv[1:3] == ["-m", "bdh_sudoku.evaluate"]
for owner, name, value in test_evaluation.changes(Path({runs!r})):
    setattr(owner, name, value)
real, calls = evaluate.batch_answers, []

def batch_answers(*arguments):
    calls.append(arguments)
    if len(calls) == 2:
        Path({ready!r}).touch()
        for _ in range(600):
            if Path({stopped!r}).exists():
                return real(*arguments)
            time.sleep(0.1)
        raise AssertionError("The test did not stop the process.")
    return real(*arguments)

evaluate.batch_answers = batch_answers
sys.argv = ["evaluate", *sys.argv[3:]]
evaluate.main()
"""


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch):
    """Use a new runs folder, made-up data and small numbers. Restore the signal handlers."""
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    runs = tmp_path / "runs"
    runs.mkdir()
    for owner, name, value in changes(runs):
        monkeypatch.setattr(owner, name, value)
    yield runs
    for number, handler in handlers.items():
        signal.signal(number, handler)


def save_model(runs, layers=2, updates=2):
    """Use the real trainer, and save a named checkpoint. Two updates are a complete run."""
    trainer = train.Trainer(train.make_settings(layers, **SMALL), PUZZLES, ARRAYS, train.DEVICE)
    for _ in range(updates):
        trainer.update()
    path = checkpoint.save(runs / f"search_{layers}", trainer.state(), named=True)
    assert path == runs / f"search_{layers}" / "named" / f"update_{updates:08d}.pt"
    return trainer


@pytest.fixture
def scores(runs, monkeypatch):
    """Do scores in this process. The returned function starts them and returns the exit code."""

    def run_job(name, command, report, lock, stops, start_update=0, log=None, death_signal="TERM"):
        # If the script dies, the kernel kills the score immediately.
        assert (log, death_signal) == (runs / "scores" / name / "speed.jsonl", "KILL")
        try:
            evaluate.work(runs / "scores" / name, ARGS)
        except SystemExit as error:
            return error.code, None, False
        return 0, None, False

    monkeypatch.setattr(run_training, "run_job", run_job)

    def run(kind="selection", names=(MODEL,), args=ARGS):
        report = run_training.Report(0)
        (runs / "monitor").mkdir(exist_ok=True)
        jobs = evaluate.make_jobs(kind, names, args)
        return evaluate.run_scores(jobs, args, report, None, [])

    return run


def ledger(runs):
    lines = (runs / "scores" / "ledger.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def result(runs, name):
    return json.loads((runs / "scores" / name / "result.json").read_text())


class FixedModel:
    """This model gives a fixed answer for each puzzle, after each step."""

    layers = 2

    def __init__(self, clues, answers):
        self.answers = {
            puzzle.tobytes(): answer for puzzle, answer in zip(clues, answers, strict=True)
        }

    def embed(self, clues):
        empty = np.ones(81, dtype=np.uint8)
        rows = [self.answers.get(puzzle.numpy().tobytes(), empty) for puzzle in clues.cpu()]
        return torch.from_numpy(np.stack(rows))

    def step(self, v, v0):
        return v

    def logits(self, v):
        return F.one_hot(v.long() - 1, 9).float()


# ---- The scores and the sets ----


def test_one_wrong_cell_gives_a_score_of_exactly_one_half(tmp_path):
    clues, solutions = PUZZLES.clues[:2], PUZZLES.solutions[:2]
    answers = solutions.copy()
    answers[1, 5] = answers[1, 5] % 9 + 1
    made_up = evaluate.PuzzleSet(clues, solutions, {"overall": np.full(2, True)})
    fixed = FixedModel(clues, answers)
    assert evaluate.score_batches(
        tmp_path, fixed, torch.from_numpy(clues), [2, 4], lambda: False
    )
    saved = evaluate.load_answers(tmp_path, [2, 4], 2)
    assert np.array_equal(saved, np.stack([answers, answers]))
    counts = evaluate.group_counts(saved, made_up)
    assert counts == {"overall": {"puzzles": 2, "solved": [1, 1]}}
    assert counts["overall"]["solved"][0] / counts["overall"]["puzzles"] == 1 / 2


def test_each_set_has_its_own_puzzles_and_groups(monkeypatch):
    # The order of these rows must not change the 5,000 training puzzles.
    monkeypatch.setitem(ARRAYS, "training", ARRAYS["training"][::-1])
    masks = evaluate.split.group_masks(PUZZLES, GRIDS)
    rows = {name: ARRAYS[name] for name in ("selection", "confirmation")}
    rows["training"] = evaluate.training_rows(ARRAYS)
    for name, set_rows in rows.items():
        random = ARRAYS.get(f"{name}_random", np.full(len(set_rows), True))
        puzzles, more = evaluate.load_set(name, ARGS)
        assert more() == {}
        assert np.array_equal(puzzles.clues, PUZZLES.clues[set_rows])
        assert np.array_equal(puzzles.solutions, PUZZLES.solutions[set_rows])
        for group, mask in masks.items():
            expected = mask[set_rows] & (random | (group == "hardest_lists"))
            assert np.array_equal(puzzles.groups[group], expected)
        assert puzzles.groups["first_10000"].tolist() == [i < 5 for i in range(len(set_rows))]
    assert ARRAYS["selection_random"].sum() not in (0, 14)


def test_training_puzzles_are_fixed_training_rows():
    expected = np.random.Generator(np.random.PCG64(71006)).choice(
        np.sort(ARRAYS["training"]), 6, replace=False
    )
    for rows in (ARRAYS["training"], ARRAYS["training"][::-1]):
        assert evaluate.training_rows({"training": rows}).tolist() == expected.tolist()
    assert len(set(expected.tolist())) == 6


def test_planned_numbers(monkeypatch):
    monkeypatch.undo()
    seeds = (evaluate.TEST_ORDER_SEED, evaluate.TRAINING_PUZZLES_SEED, evaluate.SYMMETRY_SEED)
    assert seeds == (71003, 71006, 71008)
    assert (evaluate.TRAINING_PUZZLES, evaluate.FIRST_PUZZLES) == (5_000, 10_000)
    assert (data.TEST_PUZZLES, evaluate.BATCH_SIZE) == (422_786, score.BATCH_SIZE)
    assert evaluate.FIRST_PUZZLES % evaluate.BATCH_SIZE == 0
    assert evaluate.SEARCH_MODELS == [
        f"search_{layers}/named/update_00062500.pt" for layers in (1, 2, 4)
    ]


def test_official_test_uses_the_test_file_in_its_fixed_order(tmp_path, monkeypatch):
    test, test_grids = made_up_puzzles(8, seed=110)
    # Two test grids are symmetries of training grids. They have the same canonical form.
    training = ARRAYS["training"][:2]
    generator = torch.Generator().manual_seed(111)
    cells, digits = random_symmetries(2, generator)
    test.solutions[:2] = apply_symmetries(
        torch.from_numpy(PUZZLES.solutions[training]), cells, digits
    ).numpy()
    test.clues[:2] = np.where(test.clues[:2] > 0, test.solutions[:2], 0)
    path = tmp_path / "test.csv"
    write_csv(path, test)
    with pytest.raises(ValueError, match="not 422786"):
        data.load_test(path)
    monkeypatch.setattr(data, "TEST_PUZZLES", len(test.clues))
    args = argparse.Namespace(train=None, split=None, test=path)
    checksum = data.sha256(path.read_bytes())
    calls = []

    def forms(grids):
        calls.append(len(grids))
        return canonical_forms(grids)

    monkeypatch.setattr(evaluate, "canonical_forms", forms)
    with pytest.raises(ValueError, match="different from the test file"):
        evaluate.load_set("test", args, "other")
    puzzles, more = evaluate.load_set("test", args, checksum)
    # The code calculates the canonical form of each test solution one time.
    assert calls == [len(test.clues)]
    more = more()
    order = np.random.Generator(np.random.PCG64(71003)).permutation(len(test.clues))
    assert np.array_equal(puzzles.solutions, test.solutions[order])
    assert np.array_equal(puzzles.clues, test.clues[order])
    masks = evaluate.split.group_masks(test, grid_numbers(test.solutions))
    for group, mask in masks.items():
        assert np.array_equal(puzzles.groups[group], mask[order])
    grids = grid_numbers(np.concatenate([test.solutions, PUZZLES.solutions[ARRAYS["training"]]]))
    test_numbers, train_numbers = set(grids[: len(order)]), set(grids[len(order) :])
    assert more == {
        "test_sha256": checksum,
        "grids": len(test_numbers),
        "training_grids": len(test_numbers & train_numbers),
    }
    assert more["training_grids"] >= 2


# ---- The jobs, the stop and the ledger ----


def test_second_score_of_a_set_is_permitted_and_in_the_ledger(runs, scores):
    save_model(runs)
    assert scores() == 0
    assert scores() == 0
    assert [(line["event"], line["score"]) for line in ledger(runs)] == [
        ("start", "selection_search_2_2_run1"),
        ("end", "selection_search_2_2_run1"),
        ("start", "selection_search_2_2_run2"),
        ("end", "selection_search_2_2_run2"),
    ]
    end = ledger(runs)[1]
    checksum = checkpoint.file_sha256(runs / MODEL)
    assert end["job"]["model_sha256"] == end["job"]["checkpoint_sha256"] == checksum
    assert end["job"]["versions"] == VERSIONS and end["job"]["passes"] == [4, 8]
    assert end["job"]["score_code_sha256"] == evaluate.score_code_sha256()
    assert end["result"] == result(runs, "selection_search_2_2_run1")
    assert end["result"]["groups"]["overall"]["puzzles"] == ARRAYS["selection_random"].sum()
    first, second = (result(runs, f"selection_search_2_2_run{number}") for number in (1, 2))
    assert first == second


@pytest.mark.parametrize("name", ["versions", "score_code_sha256"])
def test_score_stops_if_its_code_or_a_version_is_different(name, runs, scores, monkeypatch):
    save_model(runs)
    real = evaluate.work

    def work(folder, args):
        # The change comes after the script made the job, for example during an earlier score.
        monkeypatch.setattr(evaluate, name, lambda: "other")
        with pytest.raises(RuntimeError, match="The code or a version is different"):
            real(folder, args)
        raise SystemExit(run_training.FAILED)

    monkeypatch.setattr(evaluate, "work", work)
    assert scores() == run_training.FAILED
    folder = runs / "scores" / "selection_search_2_2_run1"
    assert not (folder / "batches").exists() and not (folder / "result.json").exists()


def test_other_command_cannot_use_the_folders_of_a_stopped_command(runs, scores, monkeypatch):
    for layers in (2, 1):
        save_model(runs, layers)
    other = MODEL.replace("search_2", "search_1")
    real, stop = evaluate.work, [True]

    def work(folder, args):
        if stop:
            stop.clear()
            raise SystemExit(train.STOPPED)
        real(folder, args)

    monkeypatch.setattr(evaluate, "work", work)
    assert scores(names=(MODEL, other)) == train.STOPPED
    assert scores(names=(other,)) == 0
    assert result(runs, "selection_search_1_2_run2")
    assert not (runs / "scores" / "selection_search_1_2_run1" / "result.json").exists()
    assert scores(names=(MODEL, other)) == 0
    assert result(runs, "selection_search_1_2_run1") == result(runs, "selection_search_1_2_run2")


def test_missing_end_line_is_added_one_time_by_any_command(runs, scores, monkeypatch):
    save_model(runs)
    jobs = evaluate.make_jobs("selection", [MODEL], ARGS)
    (folder,), _ = evaluate.command_folders(jobs)
    evaluate.add_to_ledger("start", folder)
    evaluate.work(folder, ARGS)  # The script died before it wrote the end of the score.
    assert [line["event"] for line in ledger(runs)] == ["start"]
    # The code changed. Thus the next command does not have the folder of the first command.
    monkeypatch.setattr(evaluate, "versions", lambda: VERSIONS | {"commit": "other"})
    assert scores() == 0
    events = [(line["event"], line["score"][-1]) for line in ledger(runs)]
    assert events == [("start", "1"), ("end", "1"), ("start", "2"), ("end", "2")]
    assert ledger(runs)[1]["result"] == result(runs, folder.name)
    assert scores() == 0
    assert [line["event"] for line in ledger(runs)].count("end") == 3


def test_complete_score_gets_its_end_line_also_after_a_stop(runs, scores, monkeypatch):
    save_model(runs)
    run_job = run_training.run_job

    def stopped_run_job(*arguments, **options):
        assert run_job(*arguments, **options) == (0, None, False)
        return 0, "The script got the signal SIGTERM.", False  # It came in the last batch.

    monkeypatch.setattr(run_training, "run_job", stopped_run_job)
    assert scores() == train.STOPPED
    assert [line["event"] for line in ledger(runs)] == ["start", "end"]


def test_other_text_of_the_approval_continues_the_same_score(runs, monkeypatch):
    save_model(runs)
    first, second = (
        evaluate.make_jobs("selection", [MODEL], argparse.Namespace(approved=text))
        for text in ("first", "second")
    )
    folders, names = evaluate.command_folders(first)
    assert evaluate.command_folders(second) == (folders, names)
    assert json.loads((folders[0] / "job.json").read_text())["approved"] == "first"


@pytest.mark.parametrize("change", [{}, {"commit": "other"}])
def test_stopped_score_continues_only_with_the_same_job(change, runs, scores, monkeypatch):
    save_model(runs)
    assert scores() == 0
    real, calls = evaluate.batch_answers, []

    def batch_answers(*arguments):
        calls.append(arguments[1])
        if len(calls) == 1:
            os.kill(os.getpid(), signal.SIGTERM)  # The score must save this batch and stop.
        return real(*arguments)

    monkeypatch.setattr(evaluate, "batch_answers", batch_answers)
    assert scores() == train.STOPPED
    folder = runs / "scores" / "selection_search_2_2_run2"
    assert [path.name for path in (folder / "batches").iterdir()] == ["0000000.npz"]
    assert not (folder / "result.json").exists()

    monkeypatch.setattr(evaluate, "versions", lambda: VERSIONS | change)
    assert scores() == 0
    number = 3 if change else 2
    events = [(line["event"], line["score"][-1]) for line in ledger(runs)]
    assert events[2:] == [
        ("start", "2"),
        ("start" if change else "continue", str(number)),
        ("end", str(number)),
    ]
    # The second process does not score the first batch again. A new score scores all 4 batches.
    assert len(calls) == 1 + (4 if change else 3)
    name = f"selection_search_2_2_run{number}"
    assert result(runs, name) == result(runs, "selection_search_2_2_run1")
    lines = (runs / "scores" / name / "speed.jsonl").read_text().splitlines()
    assert [json.loads(line)["update"] for line in lines] == [1, 2, 3, 4]


def test_full_command_stops_after_a_signal_and_continues(runs, tmp_path, monkeypatch, capfd):
    """Do the real command. Each score has its own process, with the real monitor and lock."""
    save_model(runs)
    python, script = sys.executable, tmp_path / "python"
    worker, ready, stopped = (tmp_path / name for name in ("worker.py", "ready", "stopped"))
    values = {"tests": str(Path(__file__).parent), "runs": str(runs)}
    worker.write_text(WORKER.format(**values, ready=str(ready), stopped=str(stopped)))
    script.write_text(f"#!/bin/sh\nexec '{python}' -B '{worker}' \"$@\"\n")
    script.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(script))
    reading = {"temperature": "40"}
    reading |= dict.fromkeys(("software_thermal", "hardware_thermal"), "Not Active")
    monkeypatch.setattr(run_training, "read_gpu", lambda: dict(reading))
    monkeypatch.setattr(run_training, "INTERVAL", 0.1)
    monkeypatch.setattr("sys.argv", ["evaluate", "selection", MODEL])
    folder = runs / "scores" / "selection_search_2_2_run1"
    messages = runs / "monitor" / "messages.log"

    def stop():
        while not ready.exists():  # The process is now in its second batch.
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)
        while "The script stops the job." not in messages.read_text():
            time.sleep(0.05)
        stopped.touch()  # The script sent SIGTERM. Thus the process can continue and stop.

    threading.Thread(target=stop, daemon=True).start()
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == train.STOPPED
    # The process saved its first two batches.
    names = sorted(path.name for path in folder.glob("batches/*"))
    assert names == ["0000000.npz", "0000004.npz"] and not (folder / "result.json").exists()
    status = json.loads((runs / "monitor" / "status.json").read_text())
    assert status["state"] == "stopped" and "SIGTERM" in status["message"]
    assert f"The exit code of the job is {train.STOPPED}." in status["message"]

    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == 0
    assert [line["event"] for line in ledger(runs)] == ["start", "continue", "end"]
    # The second process does not score the saved batches again.
    lines = (folder / "speed.jsonl").read_text().splitlines()
    assert [json.loads(line)["update"] for line in lines] == [1, 2, 3, 4]
    overall = result(runs, folder.name)["groups"]["overall"]
    text = f"The model solved {overall['solved'][-1]} of {overall['puzzles']} random puzzles"
    assert text in capfd.readouterr().out
    status = json.loads((runs / "monitor" / "status.json").read_text())
    total = json.loads((runs / "total_hours.json").read_text())["hours"]
    assert status["state"] == "complete" and total == status["hours"] > 0
    readings = (runs / "monitor" / "gpu.jsonl").read_text().splitlines()
    assert {json.loads(line)["run"] for line in readings} == {folder.name}


def test_restart_of_a_command_skips_its_complete_scores(runs, scores, monkeypatch, capsys):
    for layers in (2, 1):
        save_model(runs, layers)
    names = [MODEL, MODEL.replace("search_2", "search_1")]
    real_work, stop = evaluate.work, [True]

    def work(folder, args):
        if folder.name == "selection_search_1_2_run1" and stop:
            stop.clear()
            raise SystemExit(train.STOPPED)
        real_work(folder, args)

    monkeypatch.setattr(evaluate, "work", work)
    assert scores(names=names) == train.STOPPED
    assert scores(names=names) == 0
    assert "selection_search_2_2_run1: The score is complete." in capsys.readouterr().out
    events = [(line["event"], line["score"]) for line in ledger(runs)]
    first, second = "selection_search_2_2_run1", "selection_search_1_2_run1"
    assert events == [
        ("start", first),
        ("end", first),
        ("start", second),
        ("continue", second),
        ("end", second),
    ]
    assert not list((runs / "scores").glob("command_*"))
    # The command is complete. Thus the next command starts new scores.
    assert scores(names=names) == 0
    new = [line["score"] for line in ledger(runs)[5:] if line["event"] == "start"]
    assert new == ["selection_search_2_2_run2", "selection_search_1_2_run2"]


def test_scores_stop_before_a_new_job_at_the_time_limit(runs, scores):
    save_model(runs)
    report = run_training.Report(run_training.LIMIT_HOURS)
    (runs / "monitor").mkdir()
    jobs = evaluate.make_jobs("selection", [MODEL], ARGS)
    assert evaluate.run_scores(jobs, ARGS, report, None, []) == train.STOPPED
    assert "of 168 hours" in report.status["message"]
    assert not (runs / "scores" / "ledger.jsonl").exists()


def test_checkpoint_of_the_trainer_gives_the_averaged_weights(runs):
    trainer = save_model(runs)
    checksum = checkpoint.file_sha256(runs / MODEL)
    loaded = evaluate.load_model({"model": MODEL, "model_sha256": checksum})
    assert loaded.layers == 2
    for name, value in trainer.ema.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)
    with pytest.raises(ValueError, match="different from the model"):
        evaluate.load_model({"model": MODEL, "model_sha256": "0"})


def test_lock_of_the_training_script_stops_the_evaluator(runs, monkeypatch, capsys):
    (runs / "monitor").mkdir()
    monkeypatch.setattr("sys.argv", ["evaluate", "selection", MODEL])
    with open(runs / "monitor" / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit) as error:
            evaluate.main()
    assert error.value.code == 2
    error = capsys.readouterr().err
    assert "The training script, the evaluation script or their job is active." in error
    assert not (runs / "scores").exists()


def test_runs_option_changes_the_lock_the_models_and_the_scores(runs, tmp_path, monkeypatch):
    other, used = tmp_path / "other", []

    def make_jobs(kind, names, args):
        used.extend([run_training.RUNS, evaluate.scores_folder()])
        return []

    monkeypatch.setattr(evaluate, "make_jobs", make_jobs)
    monkeypatch.setattr("sys.argv", ["evaluate", "selection", "--runs", str(other)])
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == 0 and used == [other, other / "scores"]
    assert (other / "monitor" / "lock").exists() and (other / "total_hours.json").exists()
    assert not (runs / "monitor").exists()


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["test"],
        ["selection", "--approved", "me"],
        ["training"],
        ["freeze"],
        ["repeat", "a"],
        ["confirmation", "a"],
    ],
)
def test_wrong_commands_are_errors(arguments, runs, monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate", *arguments])
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == 2 and not (runs / "monitor").exists()


def test_approved_test_needs_the_frozen_model(runs, monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate", "test", "--approved", "a date"])
    with pytest.raises(FileNotFoundError, match="no frozen model"):
        evaluate.main()


def test_training_set_uses_the_given_model(runs, scores):
    save_model(runs)
    assert scores("training") == 0
    assert result(runs, "training_search_2_2_run1")["groups"]["overall"]["puzzles"] == 6


def test_default_is_the_three_search_models(runs, monkeypatch):
    commands = []
    monkeypatch.setattr(
        evaluate, "make_jobs", lambda kind, names, args: commands.append((kind, names)) or []
    )
    monkeypatch.setattr("sys.argv", ["evaluate", "selection"])
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == 0 and commands == [("selection", evaluate.SEARCH_MODELS)]


# ---- The comparisons ----


def save_score(runs, passes, answers):
    """Save a made-up complete score of the selection set. Return its name."""
    folder = runs / "scores" / "selection_search_2_2_run1"
    (folder / "batches").mkdir(parents=True)
    job = {"kind": "selection", "model": MODEL, "model_sha256": "x", "passes": passes}
    evaluate.write_json(folder / "job.json", job)
    for first in range(0, answers.shape[1], evaluate.BATCH_SIZE):
        part = answers[:, first : first + evaluate.BATCH_SIZE]
        confidences = np.ones(part.shape[:2])
        evaluate.save_batch(
            folder / "batches" / f"{first:07d}.npz", answers=part, confidences=confidences
        )
    evaluate.write_json(folder / "result.json", {})
    return folder.name


def wrong(solutions):
    """Return answers with one wrong cell."""
    answers = solutions.copy()
    answers[..., 0] = answers[..., 0] % 9 + 1
    return answers


def prepare(kind, name):
    return evaluate.prepare({"kind": kind, "compare": name}, ARGS)


def test_repeat_counts_the_different_answers_of_the_first_puzzles(runs):
    solutions = PUZZLES.solutions[ARRAYS["selection"]]
    name = save_score(runs, [4, 8], np.stack([solutions, solutions]))
    puzzles, make_result = prepare("repeat", name)
    assert np.array_equal(puzzles.clues, PUZZLES.clues[ARRAYS["selection"][:5]])
    answers = np.stack([solutions[:5], solutions[:5]])
    assert make_result(answers) == {"puzzles": 5, "different_answers": [0, 0]}
    answers[0, [1, 3], 7] = 0
    answers[1, 4, 80] = 0
    assert make_result(answers) == {"puzzles": 5, "different_answers": [2, 1]}


def test_symmetry_counts_the_changed_results_of_the_random_puzzles(runs):
    rows = ARRAYS["selection"]
    random = np.flatnonzero(ARRAYS["selection_random"])
    saved = PUZZLES.solutions[rows].copy()
    saved[random[:3]] = wrong(saved[random[:3]])
    name = save_score(runs, [3_968, 4_096], np.stack([np.ones_like(saved), saved]))
    puzzles, make_result = prepare("symmetry", name)
    # Each puzzle has a new valid symmetry. Its clues agree with its solution.
    original = PUZZLES.solutions[rows[random]]
    assert is_valid_solution(puzzles.solutions).all()
    assert clues_agree(puzzles.clues, puzzles.solutions).all()
    assert (puzzles.solutions != original).any(-1).all()
    generator = torch.Generator().manual_seed(71008)
    cells, digits = random_symmetries(len(random), generator)
    expected = apply_symmetries(torch.from_numpy(original), cells, digits)
    assert np.array_equal(puzzles.solutions, expected.numpy())

    # The model now solves puzzle 0, and it does not solve puzzle 5.
    answers = puzzles.solutions.copy()
    answers[[1, 2, 5]] = wrong(answers[[1, 2, 5]])
    assert make_result(answers[None]) == {
        "puzzles": len(random),
        "solved_before": len(random) - 3,
        "solved_after": len(random) - 3,
        "becomes_solved": 1,
        "becomes_unsolved": 1,
    }


def test_more_passes_uses_the_random_puzzles_that_are_not_settled(runs):
    rows = ARRAYS["selection"]
    solutions = PUZZLES.solutions[rows]
    random = np.flatnonzero(ARRAYS["selection_random"])
    not_random = np.flatnonzero(~ARRAYS["selection_random"])
    earlier, final = wrong(solutions), solutions.copy()
    final[random[:4]] = np.roll(wrong(solutions[random[:4]]), 1, axis=1)  # Not settled.
    final[random[4]] = earlier[random[4]]  # Wrong, but settled.
    final[not_random[0]] = np.roll(wrong(solutions[not_random[0]]), 1)  # Not a random puzzle.
    name = save_score(runs, [3_968, 4_096], np.stack([earlier, final]))
    puzzles, make_result = prepare("more_passes", name)
    chosen = random[:4]
    assert np.array_equal(puzzles.clues, PUZZLES.clues[rows[chosen]])
    at_4096, at_8192 = final[chosen].copy(), solutions[chosen].copy()
    at_4096[1] = solutions[chosen[1]]  # This answer changed, and it is now correct.
    at_8192[2] = wrong(at_8192[2])
    assert make_result(np.stack([at_4096, at_8192])) == {
        "puzzles": 4,
        "different_answers_at_4096": 1,
        "wrong_at_4096_and_correct_at_8192": 2,
    }


def test_comparison_with_no_puzzles_gives_zero(runs):
    solutions = PUZZLES.solutions[ARRAYS["selection"]]
    name = save_score(runs, [3_968, 4_096], np.stack([solutions, solutions]))
    puzzles, make_result = prepare("more_passes", name)
    folder = runs / "scores" / "more_passes_official_run1"
    folder.mkdir()
    fixed = FixedModel(solutions, solutions)
    clues = torch.from_numpy(puzzles.clues)
    assert evaluate.score_batches(folder, fixed, clues, [4_096, 8_192], lambda: False)
    answers = evaluate.load_answers(folder, [4_096, 8_192], 0)
    assert make_result(answers) == {
        "puzzles": 0,
        "different_answers_at_4096": 0,
        "wrong_at_4096_and_correct_at_8192": 0,
    }


# ---- The export and the freeze ----


def test_exported_weights_give_the_same_answers_as_the_averaged_weights(runs):
    pytest.importorskip("safetensors")
    for layers in model.LAYER_COUNTS:
        trainer = save_model(runs, layers)
        path = runs / f"{layers}.safetensors"
        evaluate.weights.export(trainer.ema, path)
        exported = evaluate.weights.load(path)
        assert exported.layers == layers
        clues = torch.from_numpy(PUZZLES.clues[:6])
        expected = score.batch_answers(trainer.ema, clues, [1, 3])
        answers = score.batch_answers(exported, clues, [1, 3])
        assert all(torch.equal(*values) for values in zip(expected, answers, strict=True))


@pytest.fixture
def frozen(runs, scores, monkeypatch):
    """Freeze the model of a complete selection score. Return the name of this score."""
    pytest.importorskip("safetensors")
    save_model(runs)
    assert scores() == 0
    name = "selection_search_2_2_run1"
    assert evaluate.freeze(name, lambda: False)
    return name


def test_freeze_command_gives_the_checksum(runs, scores, monkeypatch, capsys):
    pytest.importorskip("safetensors")
    save_model(runs)
    assert scores() == 0
    monkeypatch.setattr("sys.argv", ["evaluate", "freeze", "selection_search_2_2_run1"])
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == 0
    assert evaluate.load_frozen()["weights_sha256"] in capsys.readouterr().out
    status = json.loads((runs / "monitor" / "status.json").read_text())
    assert status["state"] == "complete"


def test_freeze_saves_the_checksums(runs, frozen):
    record = evaluate.load_frozen()
    assert record["score"] == frozen and record["checkpoint"] == MODEL
    assert record["checkpoint_sha256"] == checkpoint.file_sha256(runs / MODEL)
    weights = runs / evaluate.FROZEN_WEIGHTS
    assert record["weights_sha256"] == checkpoint.file_sha256(weights)
    assert record["versions"] == VERSIONS
    names = [f"src/bdh_sudoku/{name}" for name in evaluate.SCORE_CODE] + ["requirements.lock"]
    assert list(record["code"]) == names
    assert all(len(checksum) == 64 for checksum in record["code"].values())
    # A different run folder does not have these files. Thus nothing else belongs to the freeze.
    assert sorted(path.name for path in (runs / "frozen").iterdir()) == [
        "frozen.json",
        "official.safetensors",
    ]
    with pytest.raises(FileExistsError):
        evaluate.freeze(frozen, lambda: False)


def test_score_code_has_each_module_that_the_scores_import():
    """Find the imports of the score code. Each one must be in the list, or a known exception."""
    other = {"paths", "records", "run_training", "explore", "propagation"}
    package = REPO_DIR / "src" / "bdh_sudoku"
    modules = {path.stem for path in package.glob("*.py")}
    found = set()
    for name in evaluate.SCORE_CODE:
        if name.endswith(".py"):
            for node in ast.walk(ast.parse((package / name).read_text())):
                if isinstance(node, ast.ImportFrom) and node.module == "bdh_sudoku":
                    found |= {alias.name for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    found.add(node.module.removeprefix("bdh_sudoku."))
    missing = (found & modules) - {name.removesuffix(".py") for name in evaluate.SCORE_CODE}
    assert missing <= other


def test_freeze_stops_before_it_saves_the_model(runs, scores, monkeypatch):
    pytest.importorskip("safetensors")
    save_model(runs)
    assert scores() == 0
    name = "selection_search_2_2_run1"
    assert evaluate.freeze(name, lambda: True) is None
    assert not (runs / "frozen").exists() and not list(runs.glob("frozen-*"))
    monkeypatch.setattr(evaluate, "freeze", lambda name, should_stop: None)
    monkeypatch.setattr("sys.argv", ["evaluate", "freeze", name])
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    status = json.loads((runs / "monitor" / "status.json").read_text())
    assert (error.value.code, status["state"]) == (train.STOPPED, "stopped")


def test_jobs_of_the_frozen_model_have_the_planned_settings(runs, frozen, tmp_path):
    test_file = tmp_path / "test.csv"
    test_file.write_bytes(b"made-up test file")
    record = evaluate.load_frozen()
    values = {"approved": "the owner", "test": test_file}
    args = argparse.Namespace(**(vars(ARGS) | values))
    for kind in (*evaluate.SETS[2:], *evaluate.COMPARISONS):
        (job,) = evaluate.make_jobs(kind, [], args)
        passes = {"symmetry": [4_096], "more_passes": [4_096, 8_192]}.get(kind, [4, 8])
        assert (job["kind"], job["passes"], job["approved"]) == (kind, passes, "the owner")
        assert job["model"] == evaluate.FROZEN_WEIGHTS
        assert job["model_sha256"] == record["weights_sha256"]
        assert job["checkpoint_sha256"] == checkpoint.file_sha256(runs / MODEL)
        assert job["compare"] == (frozen if kind in evaluate.COMPARISONS else None)
        checksum = data.sha256(b"made-up test file") if kind == "test" else None
        assert job["test_sha256"] == checksum


@pytest.mark.parametrize("change", [{"kind": "training"}, {"checkpoint_sha256": "other"}, None])
def test_comparison_needs_the_complete_score_of_the_frozen_model(change, runs, frozen):
    folder = runs / "scores" / frozen
    if change is None:
        (folder / "result.json").unlink()
    else:
        job = json.loads((folder / "job.json").read_text())
        evaluate.write_json(folder / "job.json", job | change)
    for kind in evaluate.COMPARISONS:
        with pytest.raises(ValueError, match="not a complete score of the frozen model"):
            evaluate.make_jobs(kind, [], ARGS)
    assert evaluate.make_jobs("confirmation", [], ARGS)


def test_repeat_of_the_frozen_model_finds_no_difference(runs, scores, frozen):
    assert scores("repeat", ()) == 0
    assert result(runs, "repeat_official_run1") == {
        "passes": [4, 8],
        "puzzles": 5,
        "different_answers": [0, 0],
    }
    assert scores("confirmation", ()) == 0
    assert ledger(runs)[-1]["score"] == "confirmation_official_run1"


def test_changed_frozen_files_are_errors(runs, frozen, monkeypatch):
    real = evaluate.code_checksums()
    with monkeypatch.context() as context:
        context.setattr(evaluate, "code_checksums", lambda: real | {"new": "x"})
        with pytest.raises(ValueError, match="changed after the freeze"):
            evaluate.make_jobs("confirmation", [], ARGS)
    for path, name in ((runs / evaluate.FROZEN_WEIGHTS, "weights"), (runs / MODEL, "checkpoint")):
        content = path.read_bytes()
        path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        with pytest.raises(ValueError, match=f"The {name} of the frozen model changed"):
            evaluate.load_frozen()
        path.write_bytes(content)
    assert evaluate.load_frozen()


def test_freeze_needs_a_complete_score_of_a_complete_run(runs, scores):
    pytest.importorskip("safetensors")

    def freeze(name):
        return evaluate.freeze(name, lambda: False)

    save_model(runs)
    assert scores("training") == 0
    with pytest.raises(ValueError, match="not a complete selection score"):
        freeze("training_search_2_2_run1")
    assert scores() == 0
    (runs / "scores" / "selection_search_2_2_run1" / "result.json").unlink()
    with pytest.raises(ValueError, match="not a complete selection score"):
        freeze("selection_search_2_2_run1")

    # One of the two updates of the run is not a complete run.
    save_model(runs, updates=1)
    assert scores(names=["search_2/named/update_00000001.pt"]) == 0
    with pytest.raises(ValueError, match="not the last checkpoint of a complete run"):
        freeze("selection_search_2_1_run1")
    assert not (runs / "frozen").exists() and not list(runs.glob("frozen-*"))
