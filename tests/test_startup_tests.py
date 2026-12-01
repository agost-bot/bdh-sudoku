"""These tests cover the startup tests of the graphics processing unit (GPU).

They use made-up puzzles, small settings and the central processing unit (CPU).

Each measured batch has the expected training puzzles. The comparisons find one changed learning
rate, row, symmetry or number of steps with no gradient. After a resume or a branch, they find a
changed update number, weight, averaged weight, optimizer value, data position or random state. In
that case, the trainer does no updates with the wrong state. On the CPU, the repeatability part and
the branch part find no difference. With the real short schedules, the trainer makes named
checkpoints only at the start of the decay and at the end.

After a stop, the script starts again at the part that is not complete. Before each part, it tests
if the commit or the state of the work tree (clean or not clean) changed. If one of them changed, it
stops. After a change of the commit, it does all parts again. The script saves the time and the exit
code of each try, the GPU readings and each new warning. It saves a specific reason for a value that
is not finite and for no more GPU memory. The GPU limits and the termination signal (SIGTERM) stop a
part.
"""

import argparse
import dataclasses
import json
import signal
import socket
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
from made_up import made_up_puzzles

from bdh_sudoku import checkpoint, model, run_training, score, startup_tests, train

PUZZLES = made_up_puzzles(16, seed=90)[0]
ROWS = np.random.default_rng(91).permutation(len(PUZZLES.clues)).astype(np.int32)
ARRAYS = {
    "training": np.sort(ROWS[:20]),
    "selection": ROWS[20:30],
    "selection_random": np.full(10, True),
    "confirmation": ROWS[30:],
}
SMALL = {"p_max": 3, "r_steps": 2, "k_group": 1, "groups": 2, "group_size": 3}
SMALL |= {"progress_puzzles": 6, "progress_passes": 8}


def reading(temperature="40", software="Not Active", hardware="Not Active"):
    """Return a made-up GPU reading."""
    return {
        "temperature": temperature,
        "software_thermal": software,
        "hardware_thermal": hardware,
    }


GOOD = reading()


@pytest.fixture(autouse=True)
def small_numbers(monkeypatch):
    def no_score(*_):
        raise AssertionError("A progress score uses the selection set.")

    monkeypatch.setattr(train.Trainer, "score_progress", no_score)
    monkeypatch.setattr(train, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(model, "NEURONS", 64)
    for name, value in {
        "BATCH_SIZE": 2,
        "SPEED_UPDATES": 4,
        "FULL_SCORE_PUZZLES": 4,
        "SEARCH": {"layers": 2, "updates": 5, "decay_start": 4, "warmup": 2},
        "FINAL_CHANGES": {"updates": 8, "decay_start": 6},
        "RESUME_UPDATE": 5,
        "saved_passes": lambda layers: [4, 8, 16],
    }.items():
        monkeypatch.setattr(startup_tests, name, value)
    monkeypatch.setattr(run_training, "INTERVAL", 0.05)


def run_test(part, runs, change=lambda trainer, config, resume: None):
    """Do a part on the CPU. `change` can change each trainer after the code opens its run."""

    def open_run(config, resume=False):
        small = config if "start" in config else config | SMALL
        trainer, folder = train.open_run(small, runs, PUZZLES, ARRAYS, train.DEVICE, resume)
        change(trainer, config, resume)
        return trainer, folder

    return startup_tests.PARTS[part](open_run)


def assert_named_checkpoints(folder, updates):
    """Make sure that a run has exactly these named checkpoints."""
    names = sorted(path.name for path in (folder / "named").iterdir())
    assert names == [f"update_{number:08d}.pt" for number in updates]


# ---- The parts ----


@pytest.mark.parametrize("layers", model.LAYER_COUNTS)
def test_speed_part_measures_only_training_puzzles(layers, tmp_path, monkeypatch):
    calls = []

    def batch_answers(used_model, clues, steps):
        calls.append((clues, [layers * step for step in steps]))
        return score.batch_answers(used_model, clues, steps)

    monkeypatch.setattr(startup_tests, "batch_answers", batch_answers)
    result = run_test(f"speed_{layers}", tmp_path)
    assert [passes for _, passes in calls] == [[16]] + 3 * [[8]] + 2 * [[4, 8, 16]]
    # The last two training puzzles are the warm-up batch. All batches are complete.
    training = torch.from_numpy(PUZZLES.clues[ARRAYS["training"]])
    batches = [training[18:], *training[:6].split(2), *training[:4].split(2)]
    for (clues, _), expected in zip(calls, batches, strict=True):
        assert torch.equal(clues, expected)

    assert result["passed"] and result["settings"]["layers"] == layers
    assert result["update_seconds"]["updates"] == 3 and result["first_update_seconds"] > 0
    assert result["checkpoint_bytes"] > 0
    measurements = (("warm_up_score", 2, 1), ("progress_score", 6, 1), ("full_score", 4, 3))
    for name, puzzles, points in measurements:
        measured = result[name]
        assert (measured["puzzles"], measured["saved_points"]) == (puzzles, points)
        assert measured["puzzles_per_second"] == puzzles / measured["seconds"]
    assert "solved" not in json.dumps(result)


def test_repeatability_part_finds_no_difference_on_the_cpu(tmp_path):
    result = run_test("repeatability", tmp_path)
    assert result["passed"] and result["resume_update"] == 5
    assert result["stopped_state_differences"] == result["resumed_state_differences"] == []
    for name in ("weights_of_two_runs_with_no_stop", "weights_of_first_and_resumed_run"):
        assert result[name] == {"model": 0, "ema": 0}
    for run in ("first", "second", "resumed"):
        assert_named_checkpoints(tmp_path / run, [6, 8])


def change_update_number(trainer):
    trainer.updates += 1


def change_weight(trainer):
    trainer.model.E.data[0, 0] += 1e-6


def change_ema(trainer):
    trainer.ema.readout.data[0, 0] += 1e-6


def change_optimizer(trainer):
    trainer.optimizer.state[trainer.model.E]["exp_avg"][0, 0] += 1e-6


def change_position(trainer):
    trainer.draws.position += 1


def change_symmetry_generator(trainer):
    torch.rand(1, generator=trainer.draws.symmetries)


def change_free_steps_generator(trainer):
    trainer.draws.free_steps.integers(10)


@pytest.mark.parametrize(
    "change, name",
    [
        (change_update_number, "updates"),
        (change_weight, "model.E"),
        (change_ema, "ema.readout"),
        (change_optimizer, "optimizer.state."),
        (change_position, "draws.position"),
        (change_symmetry_generator, "draws.symmetries"),
        (change_free_steps_generator, "draws.free_steps."),
    ],
)
def test_comparison_finds_each_changed_value(change, name, tmp_path):
    config = {"name": "run"} | startup_tests.SEARCH | SMALL
    trainer, folder = train.open_run(config, tmp_path, PUZZLES, ARRAYS, train.DEVICE)
    trainer.update()
    saved = checkpoint.load(checkpoint.save(folder, trainer.state(), named=False))
    assert startup_tests.restored_differences(saved, trainer) == []
    change(trainer)
    differences = startup_tests.restored_differences(saved, trainer)
    assert differences and all(difference.startswith(name) for difference in differences)


def test_comparison_includes_the_structure():
    different = startup_tests.differences
    assert different({0: 1, 1: (2.0, {})}, {0: 1, 1: (2.0, {})}, "state") == []
    assert different({0: 1}, {"0": 1}, "state") == ["state"]
    assert different({0: 1}, {0.0: 1}, "state") == ["state"]
    assert different({0: 1, 1: 2}, {1: 2, 0: 1}, "state") == []
    assert different({0: {}, 1: 1}, {1: 1}, "state") == ["state"]
    assert different([1], [1, 2], "state") == ["state"]
    assert different({"a": [1, (1,)]}, {"a": [1, [1]]}, "state") == ["state.a.1"]
    assert different(torch.zeros(1), torch.zeros(1).double(), "state") == ["state"]


def test_different_restored_value_fails_the_part_before_the_next_update(tmp_path):
    def change(trainer, config, resume):
        if resume or "start" in config:
            change_ema(trainer)

    for part, key, updates in (("repeatability", "resumed", 5), ("branch", "branch", None)):
        result = run_test(part, tmp_path / part, change)
        assert result[f"{key}_state_differences"] == ["ema.readout"] and not result["passed"]
        latest = checkpoint.latest(tmp_path / part / key)
        assert updates == (latest and checkpoint.number_of_updates(latest))


def test_different_value_at_the_stop_fails_the_repeatability_part(tmp_path, monkeypatch):
    real_train = train.train

    def train_and_change(trainer, folder, *should_stop):
        complete = real_train(trainer, folder, *should_stop)
        if should_stop:
            change_ema(trainer)
        return complete

    monkeypatch.setattr(train, "train", train_and_change)
    result = run_test("repeatability", tmp_path)
    assert result["stopped_state_differences"] == ["ema.readout"] and not result["passed"]
    assert result["resumed_state_differences"] == []


def test_run_that_does_not_stop_is_an_error(tmp_path, monkeypatch):
    real_train = train.train
    monkeypatch.setattr(train, "train", lambda trainer, folder, *_: real_train(trainer, folder))
    with pytest.raises(RuntimeError, match="did not stop"):
        run_test("repeatability", tmp_path)


def test_different_weights_do_not_fail_the_repeatability_part(tmp_path):
    def change(trainer, config, resume):
        if config["name"] == "second":
            change_weight(trainer)

    result = run_test("repeatability", tmp_path, change)
    assert result["passed"]
    assert min(result["weights_of_two_runs_with_no_stop"].values()) > 0
    assert result["weights_of_first_and_resumed_run"] == {"model": 0, "ema": 0}


def test_branch_part_agrees_with_the_control_on_the_cpu(tmp_path):
    result = run_test("branch", tmp_path)
    assert result["passed"] and result["branch_state_differences"] == []
    assert result["start_update"] == 4
    assert (result["compared_updates"], result["compared_groups"]) == (8, 16)
    assert result["differences"] == {"rate": 0, "rows": 0, "symmetries": 0, "free_steps": 0}
    assert result["weights_of_control_and_branch"] == {"model": 0, "ema": 0}
    assert result["branch_settings"] == result["control_settings"]
    assert result["search_settings"]["decay_start"] == 4
    for run, updates in (("control", [6, 8]), ("search", [4, 5]), ("branch", [6, 8])):
        assert_named_checkpoints(tmp_path / run, updates)


@pytest.mark.parametrize("kind", ["rate", "rows", "cells", "digits", "free_steps"])
def test_branch_part_finds_one_changed_draw_or_rate(kind, tmp_path, monkeypatch):
    real_rate, real_record = train.learning_rate, startup_tests.record_updates
    branch = []

    def record_updates(trainer):
        """Change one draw of the branch before the code records it."""
        next_group, numbers = trainer.draws.next_group, iter(range(100))

        def changed_group():
            chosen, cells, digits, free_steps = next_group()
            if trainer in branch and next(numbers) == 3:
                if kind == "rows":
                    chosen[0] = (chosen[0] + 1) % len(trainer.data.rows)
                elif kind == "cells":
                    cells[0] = cells[0].roll(1)
                elif kind == "digits":
                    digits[0, 1:] = digits[0, 1:].roll(1)
                elif kind == "free_steps":
                    free_steps += 1
            return chosen, cells, digits, free_steps

        trainer.draws.next_group = changed_group
        return real_record(trainer)

    def learning_rate(update, settings):
        change = kind == "rate" and bool(branch) and update == 8  # The last update.
        return real_rate(update, settings) * (1 + 1e-12 * change)

    monkeypatch.setattr(startup_tests, "record_updates", record_updates)
    monkeypatch.setattr(train, "learning_rate", learning_rate)

    def find_branch(trainer, config, resume):
        if "start" in config:
            branch.append(trainer)

    result = run_test("branch", tmp_path, find_branch)
    expected = dict.fromkeys(("rate", "rows", "symmetries", "free_steps"), 0)
    expected["symmetries" if kind in ("cells", "digits") else kind] = 1
    assert result["differences"] == expected
    assert result["branch_state_differences"] == [] and not result["passed"]


def test_weight_differences_gives_the_largest_difference():
    states = [
        {"model": {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([3.0])}} for _ in range(2)
    ]
    for state in states:
        state["ema"] = {name: value.clone() for name, value in state["model"].items()}
    states[1]["model"]["a"][1] = 1.5
    states[1]["ema"]["b"][0] = 5.0
    assert startup_tests.weight_differences(*states) == {"model": 0.5, "ema": 2.0}


# ---- The processes, the GPU monitor and the summary ----


@pytest.fixture
def fake_parts(monkeypatch):
    """Use three made-up parts and normal versions. Return the list of the answers to the GPU."""
    versions = {"commit": "c", "clean_tree": True, "gpu": "g", "driver": "d", "pytorch": "p"}
    monkeypatch.setattr(startup_tests, "versions", lambda: versions)
    monkeypatch.setattr(startup_tests, "PARTS", dict.fromkeys(("one", "two", "three")))
    answers = []
    monkeypatch.setattr(
        run_training, "read_gpu", lambda: dict(answers.pop(0) if answers else GOOD)
    )
    return answers


def part_command(out, code="", passed=True):
    """Return a function that gives the command of a part. Part two first does `code`."""

    def command(part):
        result = json.dumps({"passed": passed or part != "two"})
        first = code if part == "two" else ""
        text = f"{first}\nopen({str(out / part)!r} + '.json', 'w').write({result!r})"
        return [sys.executable, "-c", "import time\ntime.sleep(0.2)\n" + text]

    return command


def read(path):
    return json.loads(path.read_text())


def test_restart_starts_at_the_stopped_part_and_keeps_all_times(fake_parts, tmp_path):
    out = tmp_path / "out"
    assert not startup_tests.run_parts(out, part_command(out, "raise SystemExit(1)"))
    first = read(out / "summary.json")
    assert list(first["parts"]) == ["one"] and not first["passed"]
    assert [(t["part"], t["exit_code"]) for t in first["tries"]] == [("one", 0), ("two", 1)]
    result = (out / "one.json").stat().st_mtime_ns

    assert startup_tests.run_parts(out, part_command(out))
    summary = read(out / "summary.json")
    assert list(summary["parts"]) == ["one", "two", "three"] and summary["passed"]
    assert (out / "one.json").stat().st_mtime_ns == result
    assert summary["tries"][:2] == first["tries"]
    assert [t["part"] for t in summary["tries"]] == ["one", "two", "two", "three"]
    seconds = [record["seconds"] for record in summary["tries"]]
    assert min(seconds) >= 0.2 and summary["total_hours"] == sum(seconds) / 3600
    assert all(record["commit"] == "c" and record["clean_tree"] for record in summary["tries"])

    # All parts are complete. Thus the script starts no process.
    assert startup_tests.run_parts(out, None)
    assert read(out / "summary.json") == summary and summary["commit"] == "c"
    for private in (str(tmp_path), socket.gethostname()):
        assert private not in (out / "summary.json").read_text()


def test_new_commit_does_all_parts_again(fake_parts, tmp_path, monkeypatch):
    assert startup_tests.run_parts(tmp_path, part_command(tmp_path))
    first = read(tmp_path / "summary.json")
    new = startup_tests.versions() | {"commit": "new"}
    monkeypatch.setattr(startup_tests, "versions", lambda: new)
    assert not startup_tests.run_parts(
        tmp_path, part_command(tmp_path, "raise SystemExit(1)")
    )
    second = read(tmp_path / "summary.json")
    assert list(second["parts"]) == ["one"] and second["commit"] == "new"
    assert not second["passed"] and second["total_hours"] > first["total_hours"]
    assert [record["commit"] for record in second["tries"]] == ["c"] * 3 + ["new"] * 2


@pytest.mark.parametrize(
    "change, parts",
    [({"commit": "new"}, ["one", "two", "three"]), ({"clean_tree": False}, ["two", "three"])],
)
def test_change_during_a_part_stops_the_command_before_the_next_part(
    change, parts, fake_parts, tmp_path, monkeypatch
):
    versions, first_result = startup_tests.versions(), tmp_path / "one.json"
    monkeypatch.setattr(
        startup_tests, "versions", lambda: versions | (change if first_result.exists() else {})
    )
    assert not startup_tests.run_parts(tmp_path, part_command(tmp_path))
    summary = read(tmp_path / "summary.json")
    assert [record["part"] for record in summary["tries"]] == ["one"]
    assert list(summary["parts"]) == ["one"] and not summary["passed"]
    assert summary["commit"] == summary["tries"][0]["commit"] == "c"

    # The next command does all parts of the new commit. The time of the first try stays.
    assert startup_tests.run_parts(tmp_path, part_command(tmp_path))
    tries = read(tmp_path / "summary.json")["tries"]
    assert tries[0] == summary["tries"][0]
    assert [record["part"] for record in tries[1:]] == parts
    assert all(record.items() >= change.items() for record in tries[1:])


@pytest.mark.parametrize(
    "exit_code, reason",
    [(1, "has an error"), (4, "not finite"), (5, "no more memory")],
)
def test_failed_part_has_a_reason(exit_code, reason, fake_parts, tmp_path):
    command = part_command(tmp_path, f"raise SystemExit({exit_code})")
    assert not startup_tests.run_parts(tmp_path, command)
    record = read(tmp_path / "summary.json")["tries"][-1]
    assert record["exit_code"] == exit_code and reason in record["stop"]


def test_failed_comparison_does_not_stop_the_other_parts(fake_parts, tmp_path):
    for _ in range(2):  # The second time, all parts are complete.
        assert not startup_tests.run_parts(tmp_path, part_command(tmp_path, passed=False))
        summary = read(tmp_path / "summary.json")
        assert list(summary["parts"]) == ["one", "two", "three"] and not summary["passed"]
        assert len(summary["tries"]) == 3


@pytest.mark.parametrize(
    "answers, reason",
    [
        ([GOOD] + 1000 * [reading("85")], "85 °C or more for 0.3 seconds"),
        ([GOOD, reading("60", hardware="Active")], "hardware thermal throttling"),
        ([GOOD] + 4 * [reading("60", "[N/A]")], "failed 4 times"),
    ],
)
def test_gpu_problem_stops_the_part_and_keeps_its_time(
    answers, reason, fake_parts, tmp_path, monkeypatch
):
    monkeypatch.setattr(run_training, "HOT_SECONDS", 0.3)
    monkeypatch.setattr(startup_tests, "PARTS", dict.fromkeys(("two", "three")))
    fake_parts += answers
    assert not startup_tests.run_parts(tmp_path, part_command(tmp_path, "time.sleep(60)"))
    (record,) = read(tmp_path / "summary.json")["tries"]
    assert reason in record["stop"] and record["exit_code"] == -signal.SIGTERM
    assert 0 < record["seconds"] < 30
    assert not (tmp_path / "two.json").exists()


def test_gpu_readings_and_new_warnings_are_saved_and_do_not_stop_the_part(
    fake_parts, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(run_training, "WARM_SECONDS", 0)
    monkeypatch.setattr(run_training, "QUIET_SECONDS", 0)  # A part has no log.
    monkeypatch.setattr(startup_tests, "PARTS", dict.fromkeys(("two", "three")))
    software = reading("79", software="Active") | {"power": "250.10"}
    answers = [reading("78"), software, GOOD, software, reading("92", "?")]
    made_up, used = list(answers), tmp_path / "used"

    def read_gpu():
        if answers:
            return dict(answers.pop(0))
        used.touch()
        return dict(GOOD)

    # Part two ends only after the monitor used all made-up readings.
    monkeypatch.setattr(run_training, "read_gpu", read_gpu)
    wait = f"import pathlib\nwhile not pathlib.Path({str(used)!r}).exists(): time.sleep(0.01)"
    assert startup_tests.run_parts(tmp_path, part_command(tmp_path, wait))

    first, second = read(tmp_path / "summary.json")["tries"]
    warm = "The GPU is at 78 °C or more for 0 seconds."
    throttling = "The GPU reports software thermal throttling."
    failed = "The command nvidia-smi failed."
    assert first["warnings"] == [warm, throttling, warm, throttling, failed]
    assert (first["stop"], first["highest_temperature"]) == (None, 79)
    assert (second["warnings"], second["highest_temperature"]) == ([], 40)
    assert capsys.readouterr().out.count("two: Warning: ") == 5

    lines = [json.loads(line) for line in (tmp_path / "gpu.jsonl").read_text().splitlines()]
    assert [line["part"] for line in lines[:5]] == ["two"] * 5 and lines[-1]["part"] == "three"
    for line, values in zip(lines, made_up, strict=False):
        assert line.items() >= values.items() and "time" in line
    assert "error" in lines[4] and "power" not in (tmp_path / "summary.json").read_text()


def test_stop_signals_stop_the_part_and_keep_its_time(tmp_path):
    """Send two signals to a process with a slow part. The part ends 1 second after SIGTERM."""
    part = """
import signal, sys, time
def stop(*_):
    time.sleep(1)
    sys.exit(7)
signal.signal(signal.SIGTERM, stop)
print("ready", flush=True)
time.sleep(60)
"""
    code = f"""
import sys
from bdh_sudoku import startup_tests
startup_tests.versions = lambda: dict(commit="c")
startup_tests.run_training.read_gpu = lambda: {GOOD!r}
real = startup_tests.run_parts
slow = [sys.executable, "-c", {part!r}]
startup_tests.run_parts = lambda out, command: real(out, lambda part: slow)
sys.argv = ["startup_tests", "--out", {str(tmp_path)!r}]
startup_tests.main()
"""
    command = [sys.executable, "-B", "-c", code]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline() == "ready\n"
    process.terminate()
    time.sleep(0.5)
    process.terminate()
    assert process.wait(30) == 128 + signal.SIGTERM
    (record,) = read(tmp_path / "summary.json")["tries"]
    assert record["part"] == "speed_1" and record["exit_code"] == 7
    assert record["stop"] == "The script stopped: SystemExit." and record["seconds"] > 0


@pytest.mark.parametrize("passed", [True, False])
def test_exit_code_of_the_command(passed, tmp_path, monkeypatch):
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(startup_tests, "run_parts", lambda out, command: passed)
    monkeypatch.setattr(sys, "argv", ["startup_tests", "--out", str(tmp_path)])
    try:
        startup_tests.main()
        exit_code = 0
    except SystemExit as error:
        exit_code = error.code or 0  # `None` also gives the exit code 0.
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)
    assert (exit_code == 0) == passed


@pytest.mark.parametrize(
    "error, exit_code", [(FloatingPointError, 4), (torch.OutOfMemoryError, 5)]
)
def test_each_try_has_a_new_folder(error, exit_code, tmp_path, monkeypatch):
    """Do a part two times. The first try stops after its first run."""
    monkeypatch.setattr(startup_tests.split, "load_split", lambda *_: (ARRAYS, None, None))
    monkeypatch.setattr(startup_tests.data, "load_train", lambda _: PUZZLES)

    def part(open_run):
        startup_tests.finish(*open_run({"name": "run"} | startup_tests.SEARCH | SMALL))
        if len(list((tmp_path / "runs").iterdir())) == 1:
            raise error
        return {"passed": True}

    monkeypatch.setattr(startup_tests, "PARTS", {"part": part})
    args = argparse.Namespace(train=None, split=None, out=tmp_path)
    with pytest.raises(SystemExit) as stop:
        startup_tests.do_part("part", args)
    assert stop.value.code == exit_code and not (tmp_path / "part.json").exists()
    (first,) = (tmp_path / "runs").iterdir()
    files = {path: path.stat().st_mtime_ns for path in first.rglob("*")}
    startup_tests.do_part("part", args)
    assert read(tmp_path / "part.json") == {"passed": True}
    assert len(list((tmp_path / "runs").iterdir())) == 2
    assert {path: path.stat().st_mtime_ns for path in first.rglob("*")} == files


def test_loss_that_is_not_finite_ends_the_part(tmp_path):
    def change(trainer, config, resume):
        trainer.model.E.data[0, 0] = float("nan")

    with pytest.raises(FloatingPointError):
        run_test("speed_2", tmp_path, change)


def test_versions_show_a_changed_work_tree(tmp_path, monkeypatch):
    for name in ("GIT_DIR", "GIT_WORK_TREE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(startup_tests, "REPO_DIR", tmp_path)
    monkeypatch.setattr(startup_tests, "nvidia_smi", lambda *_: ["GPU", "1.2"])
    user = ["-c", "user.name=test", "-c", "user.email=test"]

    def git(*arguments):
        command = ["git", *user, *arguments]
        return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)

    git("init")
    git("commit", "--allow-empty", "-m", "test")
    versions = startup_tests.versions()
    assert versions["commit"] == git("rev-parse", "HEAD").stdout.strip() and versions["clean_tree"]
    assert (versions["gpu"], versions["driver"]) == ("GPU", "1.2")
    (tmp_path / "new").touch()
    assert not startup_tests.versions()["clean_tree"]


def test_short_schedules_have_the_form_of_the_planned_schedules(monkeypatch):
    monkeypatch.undo()  # Use the real values.
    planned = train.make_settings(2)
    search = train.make_settings(**startup_tests.SEARCH)
    final = dataclasses.replace(search, **startup_tests.FINAL_CHANGES)
    assert search.decay_start / search.updates == planned.decay_start / planned.updates == 0.8
    assert final.decay_start / final.updates == 0.8
    assert (final.updates, final.decay_start) == (2 * search.updates, 2 * search.decay_start)
    assert search.warmup < startup_tests.RESUME_UPDATE < final.updates
    assert startup_tests.SPEED_UPDATES < planned.progress_every
    # Each run has no progress score, and named checkpoints only at the start of its decay and at
    # its end. The trainer also makes this decision before the first update.
    for settings, start in ((search, 0), (final, 0), (final, search.decay_start)):
        assert settings.updates < settings.progress_every
        updates = range(start, settings.updates + 1)
        named = [update for update in updates if train.is_named(update, start, settings)]
        assert named == [settings.decay_start, settings.updates]
    # All measured batches are complete.
    for puzzles in (planned.progress_puzzles, startup_tests.FULL_SCORE_PUZZLES):
        assert puzzles % startup_tests.BATCH_SIZE == 0
