"""These tests cover the training script. They use made-up jobs and a made-up `nvidia-smi`.

Each job makes sure that it starts with the normal handlers of the interrupt signal (SIGINT) and the
termination signal (SIGTERM). The tests of the monitor use made-up times and work speeds. If a
progress score is due at the end of a run and is absent, the run is not complete.
"""

import json
import re
import signal
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

from bdh_sudoku import checkpoint, run_training
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.run_training import Monitor

TRAINER = run_training.TRAINER

# This job writes its name and options to a file. After that, it does the act of its config.
JOB = """
import json, os, signal, sys, time
from pathlib import Path

folder = Path(sys.argv[1]).parent
config = json.loads(Path(sys.argv[1]).read_text())
act = config["act"]
assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
stops = []
signal.signal(signal.SIGTERM, lambda *_: stops.append(True))
with open(folder / "calls", "a") as file:
    file.write(" ".join([config["name"], *sys.argv[2:]]) + "\\n")
if "jump" in config:
    new = folder / "clock.new"
    new.write_text(str(float((folder / "clock").read_text()) + config["jump"]))
    new.replace(folder / "clock")
if isinstance(act, int):
    sys.exit(act)
if act == "hot":
    (folder / "gpu").write_text("85, 3, 99, 300.00, 0x0, Not Active, Not Active\\n")
if act == "kill":
    os.kill(os.getpid(), signal.SIGKILL)
if act in ("SIGINT", "SIGTERM"):
    os.kill(os.getppid(), getattr(signal, act))
for _ in range(600):
    if stops and act != "ignore":
        time.sleep(config.get("stop_time", 0))
        (folder / "saved").touch()
        while act == "hold" and not (folder / "release").exists():
            time.sleep(0.02)
        if config.get("stop_code") == -9:
            os.kill(os.getpid(), signal.SIGKILL)
        sys.exit(config.get("stop_code", 3))
    time.sleep(0.05)
"""

# This script does the command of the tests in a different process.
SCRIPT = """
import sys
from pathlib import Path
from bdh_sudoku import run_training

folder = Path(sys.argv[1])
run_training.RUNS = folder / "runs"
run_training.TRAINER = [sys.executable, str(folder / "job.py")]
run_training.INTERVAL = 0.1
sys.argv = ["run_training", *sys.argv[2:]]
run_training.main()
"""


def gpu_text(temperature=40, software="Not Active", hardware="Not Active"):
    return f"{temperature}, 48, 30, 250.12, 0x0000000000000000, {software}, {hardware}\n"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Return a folder with a made-up trainer and a made-up `nvidia-smi`."""
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    (tmp_path / "job.py").write_text(JOB)
    (tmp_path / "gpu").write_text(gpu_text())
    command = tmp_path / "bin" / "nvidia-smi"
    command.parent.mkdir()
    command.write_text(f"#!/bin/sh\nexec cat '{tmp_path}/gpu'\n")
    command.chmod(0o755)
    monkeypatch.setenv("PATH", f"{command.parent}:/usr/bin:/bin")
    monkeypatch.setattr(run_training, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(run_training, "TRAINER", [sys.executable, str(tmp_path / "job.py")])
    monkeypatch.setattr(run_training, "INTERVAL", 0.1)
    yield tmp_path
    for number, handler in handlers.items():
        signal.signal(number, handler)


def configs(folder, more=None, **acts):
    """Write a config for each job. `more` has other values of some jobs. Return the paths."""
    paths = [folder / f"{name}.json" for name in acts]
    for path, (name, act) in zip(paths, acts.items(), strict=True):
        path.write_text(json.dumps({"name": name, "act": act} | (more or {}).get(name, {})))
    return [str(path) for path in paths]


@pytest.fixture
def clock(folder, monkeypatch):
    """Let the clock of the script go forward. A job can add a known number of seconds to it."""
    (folder / "clock").write_text("0")
    real = time.monotonic
    later = lambda: real() + float((folder / "clock").read_text())
    monkeypatch.setattr(run_training.time, "monotonic", later)


def command(monkeypatch, *arguments):
    """Do the command of the script. Return its exit code."""
    monkeypatch.setattr("sys.argv", ["run_training", *arguments])
    with pytest.raises(SystemExit) as error:
        run_training.main()
    return error.value.code


def calls(folder):
    path = folder / "calls"
    return path.read_text().splitlines() if path.exists() else []


def status(folder):
    return json.loads((folder / "runs" / "monitor" / "status.json").read_text())


def saved_hours(folder):
    return json.loads((folder / "runs" / "total_hours.json").read_text())["hours"]


def wait_for(condition):
    for _ in range(600):
        if condition():
            return
        time.sleep(0.05)
    raise AssertionError("The condition did not become true.")


def save_checkpoint(folder, name, updates, scores, every=5):
    state = {
        "updates": updates,
        "settings": {"updates": 10, "progress_every": every},
        "progress": dict.fromkeys(scores),
    }
    checkpoint.save(folder / "runs" / name, state, named=updates == 10)


def write_log(path, seconds):
    """Write a trainer log. Each line has 50 updates and one of the given times."""
    lines = [{"update": 50 * (i + 1), "seconds": value} for i, value in enumerate(seconds)]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


# ---- The jobs ----


def test_defaults_are_the_search_configs_and_the_trainer():
    names = [path.relative_to(REPO_DIR).as_posix() for path in run_training.CONFIGS]
    assert names == [f"configs/search_{layers}.json" for layers in (1, 2, 4)]
    assert run_training.RUNS == REPO_DIR / "runs"
    result = subprocess.run([*TRAINER, "--help"], capture_output=True, text=True, check=True)
    assert "config" in result.stdout and "--resume" in result.stdout


def test_jobs_run_in_order_and_resume_and_complete_runs_do_not_start(folder, monkeypatch):
    save_checkpoint(folder, "complete", 10, scores=[5, 10])
    save_checkpoint(folder, "no_last_score", 10, scores=[4, 8], every=4)  # No score is due here.
    save_checkpoint(folder, "stopped", 7, scores=[5])
    save_checkpoint(folder, "no_score", 10, scores=[5])  # The last score is not complete.
    paths = configs(folder, new=0, complete=0, no_last_score=0, stopped=0, no_score=0)
    assert command(monkeypatch, *paths) == 0
    assert calls(folder) == ["new", "stopped --resume", "no_score --resume"]
    assert status(folder)["state"] == "complete"


def test_final_config_starts_the_monitor_at_the_start_of_its_branch(folder, monkeypatch):
    starts = []

    def run_job(name, command, report, lock, stops, start):
        starts.append((name, start))
        return 0, None, False

    monkeypatch.setattr(run_training, "run_job", run_job)
    paths = [str(REPO_DIR / "configs" / f"{name}.json") for name in ("search_2", "final_2")]
    assert command(monkeypatch, *paths) == 0
    assert starts == [("search_2", 0), ("final_2", 50_000)]


@pytest.mark.parametrize(
    ("job_code", "code", "state"),
    [
        (1, run_training.FAILED, "failed"),
        (-signal.SIGKILL, run_training.FAILED, "failed"),
        (run_training.STOPPED, run_training.STOPPED, "stopped"),  # A different stop of the trainer.
    ],
)
def test_job_that_ends_early_stops_the_script(folder, monkeypatch, job_code, code, state):
    act = "kill" if job_code < 0 else job_code
    assert command(monkeypatch, *configs(folder, first=act, second=0)) == code
    assert calls(folder) == ["first"]
    assert status(folder)["state"] == state
    assert f"The exit code of the job is {job_code}." in status(folder)["message"]
    assert (run_training.FAILED, run_training.STOPPED) == (1, 3)


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM"])
def test_signal_stops_the_job_and_the_script(folder, monkeypatch, name):
    # A shell can start a background job with ignored signals. The job must get normal handlers.
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, signal.SIG_IGN)
    monkeypatch.setattr(run_training, "INTERVAL", 60)  # The script must not wait for a reading.
    start = time.monotonic()
    paths = configs(folder, {"first": {"stop_time": 0.5}}, first=name, second=0)
    assert command(monkeypatch, *paths) == run_training.STOPPED
    assert time.monotonic() - start < 20
    assert calls(folder) == ["first"]
    assert (folder / "saved").exists()
    assert status(folder)["state"] == "stopped"
    assert f"The script got the signal {name}. The exit code of the job is 3." in (
        status(folder)["message"]
    )


def test_hot_gpu_stops_a_slow_job(folder, monkeypatch):
    monkeypatch.setattr(run_training, "HOT_SECONDS", 0.3)
    assert command(monkeypatch, *configs(folder, first="hot", second=0)) == run_training.STOPPED
    assert calls(folder) == ["first"]
    assert (folder / "saved").exists()
    messages = (folder / "runs" / "monitor" / "messages.log").read_text()
    assert "first: The script stops the job. The GPU is at 85 °C" in messages
    assert "The exit code of the job is 3." in status(folder)["message"]
    readings = (folder / "runs" / "monitor" / "gpu.jsonl").read_text().splitlines()
    reading = json.loads(readings[-1])
    assert (reading["run"], reading["temperature"]) == ("first", "85")


@pytest.mark.parametrize("code", [1, -signal.SIGKILL])
def test_job_that_fails_during_a_stop_is_a_failed_job(folder, monkeypatch, code):
    # In the second case, the script does not send SIGKILL.
    monkeypatch.setattr(run_training, "HOT_SECONDS", 0.3)
    paths = configs(folder, {"first": {"stop_code": code}}, first="hot", second=0)
    assert command(monkeypatch, *paths) == run_training.FAILED
    assert calls(folder) == ["first"]
    assert status(folder)["state"] == "failed"
    assert "The GPU is at 85 °C" in status(folder)["message"]
    assert f"The exit code of the job is {code}." in status(folder)["message"]


def test_gpu_readings_continue_until_a_slow_job_stops(folder, monkeypatch):
    paths = configs(folder, {"first": {"stop_time": 1}}, first="SIGTERM")
    assert command(monkeypatch, *paths) == run_training.STOPPED
    messages = (folder / "runs" / "monitor" / "messages.log").read_text().splitlines()
    stop = next(line.split()[0] for line in messages if "The script stops the job." in line)
    readings = (folder / "runs" / "monitor" / "gpu.jsonl").read_text().splitlines()
    assert sum(json.loads(line)["time"] >= stop for line in readings) >= 3


def test_job_that_does_not_end_after_sigkill_is_an_error():
    job, report = Mock(), Mock()
    job.poll.return_value = None
    job.wait.side_effect = subprocess.TimeoutExpired("job", 1)
    with pytest.raises(RuntimeError, match="did not end after SIGKILL"):
        run_training.stop_job("first", job, report, None)
    assert job.terminate.called and job.kill.called
    assert [call.args[0] > 0 for call in job.wait.call_args_list] == [True, True]


def test_error_of_the_script_stops_the_job(folder, monkeypatch):
    def read(monitor, now):
        wait_for(lambda: calls(folder))
        raise OSError("A made-up error.")

    monkeypatch.setattr(Monitor, "read", read)
    monkeypatch.setattr("sys.argv", ["run_training", *configs(folder, first="wait", second=0)])
    with pytest.raises(OSError, match="A made-up error."):
        run_training.main()
    assert calls(folder) == ["first"]
    assert (folder / "saved").exists()
    assert status(folder)["state"] == "failed"
    assert "A made-up error." in status(folder)["message"]
    assert saved_hours(folder) == status(folder)["hours"] > 0


def test_job_that_does_not_stop_is_killed(folder, monkeypatch):
    monkeypatch.setattr(run_training, "STOP_SECONDS", 0.5)

    def early_stop(hours, stops):
        return "A reason." if calls(folder) else None

    monkeypatch.setattr(run_training, "early_stop", early_stop)
    assert command(monkeypatch, *configs(folder, first="ignore")) == run_training.STOPPED
    assert not (folder / "saved").exists()
    messages = (folder / "runs" / "monitor" / "messages.log").read_text()
    assert messages.count("The script killed it.") == 1
    assert f"The exit code of the job is {-signal.SIGKILL}." in status(folder)["message"]


@pytest.mark.parametrize(
    ("options", "name"), [({}, "TERM"), ({"death_signal": "KILL"}, "KILL")]
)
def test_job_gets_this_signal_if_the_script_dies(folder, monkeypatch, options, name):
    (folder / "runs" / "monitor").mkdir(parents=True)
    commands = []

    def popen(command, **_):
        commands.append(command)
        return Mock(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(run_training.subprocess, "Popen", popen)
    report = run_training.Report(0)
    lock = Mock(fileno=lambda: 0)
    assert run_training.run_job("job", ["a"], report, lock, [], **options) == (0, None, False)
    assert commands == [["setpriv", "--pdeathsig", name, "a"]]


def test_second_copy_cannot_start_until_the_job_ends(folder, monkeypatch, capsys):
    """Kill the script. The job must save, and it must block a new copy until it ends."""
    path, *_ = configs(folder, first="hold")
    script = subprocess.Popen([sys.executable, "-B", "-c", SCRIPT, str(folder), path])
    try:
        wait_for(lambda: calls(folder) and saved_hours(folder) > 0)
        before = saved_hours(folder)
        wait_for(lambda: saved_hours(folder) > before)
        assert command(monkeypatch, path) == 2
        error = capsys.readouterr().err
        assert "The training script, the evaluation script or their job is active." in error
        script.kill()
        script.wait()
        wait_for((folder / "saved").exists)
        # The total also has the time for the stop of the job. It can be one reading newer than
        # the status, because the script saves the total first.
        reserve = run_training.RESERVE_SECONDS / 3600
        assert saved_hours(folder) == pytest.approx(status(folder)["hours"] + reserve, abs=0.001)
        assert command(monkeypatch, path) == 2
    finally:
        script.kill()
        (folder / "release").touch()
    total = saved_hours(folder)
    configs(folder, first=0)
    wait_for(lambda: command(monkeypatch, path) == 0)
    assert calls(folder) == ["first", "first"]
    assert saved_hours(folder) > total


# ---- The time limit ----


def test_time_limit_stops_a_job_and_stays_after_a_restart(folder, monkeypatch, capsys, clock):
    paths = configs(folder, {"first": {"jump": 1800}}, first="wait", second=0)
    assert command(monkeypatch, "--used-hours", "167.45", *paths) == run_training.STOPPED
    assert calls(folder) == ["first"]
    assert (folder / "saved").exists()
    total = saved_hours(folder)
    assert 167.9 <= total < 168 and status(folder)["hours"] == total
    message = status(folder)["message"]
    assert re.search(r"The jobs used 167\.9\d of 168 hours\. The exit code .* is 3\.", message)

    assert command(monkeypatch, *paths) == run_training.STOPPED
    assert calls(folder) == ["first"]
    assert "There was no job." in status(folder)["message"]
    assert saved_hours(folder) == total
    assert command(monkeypatch, "--used-hours", "1", *paths) == 2
    assert "Do not use --used-hours." in capsys.readouterr().err
    assert saved_hours(folder) == total


@pytest.mark.parametrize(
    "text",
    ["", "{}", '{"hours": null}', '{"hours": false}', '{"hours": "NaN"}', '{"hours": NaN}']
    + ['{"hours": -1}'],
)
def test_damaged_total_stops_the_script(folder, monkeypatch, capsys, text):
    path = folder / "runs" / "total_hours.json"
    path.parent.mkdir()
    path.write_text(text)
    assert command(monkeypatch, *configs(folder, first=0)) == 2
    assert "The script cannot read the total time" in capsys.readouterr().err
    assert calls(folder) == [] and path.read_text() == text


def test_total_is_the_sum_of_all_jobs_also_of_failed_jobs(folder, monkeypatch, clock):
    more = {"first": {"jump": 3600}, "second": {"jump": 7200}, "failed": {"jump": 1800}}
    paths = configs(folder, more, first=0, second=0, failed=1)
    assert command(monkeypatch, "--used-hours", "2", *paths) == run_training.FAILED
    assert saved_hours(folder) == pytest.approx(2 + 1 + 2 + 0.5, abs=0.02)
    assert command(monkeypatch, *paths) == run_training.FAILED
    assert saved_hours(folder) == pytest.approx(2 + 2 * (1 + 2 + 0.5), abs=0.04)
    assert saved_hours(folder) == status(folder)["hours"]


# ---- The monitor ----


@pytest.fixture
def read(folder):
    """Return a function that gives the warnings and the stop reason of a made-up reading."""
    monitor = Monitor(folder / "train.jsonl", 0, 1000)

    def read(now, text):
        (folder / "gpu").write_text(text)
        _, warnings, reason = monitor.read(now)
        return warnings, reason

    return read


def test_high_temperature_gives_a_warning_after_five_minutes(read):
    warning = ["The GPU is at 78 °C or more for 300 seconds."]
    assert read(1000, gpu_text(78)) == ([], None)
    assert read(1299, gpu_text(84)) == ([], None)
    assert read(1300, gpu_text(78)) == (warning, None)
    assert read(1315, gpu_text(77)) == ([], None)
    assert read(1330, gpu_text(78)) == ([], None)
    assert read(1629, gpu_text(78)) == ([], None)
    assert read(1630, gpu_text(78)) == (warning, None)


def test_very_high_temperature_stops_the_job_after_60_seconds(read):
    reason = "The GPU is at 85 °C or more for 60 seconds."
    assert read(1000, gpu_text(85)) == ([], None)
    assert read(1059, gpu_text(85)) == ([], None)
    assert read(1075, gpu_text(84)) == ([], None)
    assert read(1090, gpu_text(85)) == ([], None)
    read(1105, "")  # A failure of `nvidia-smi` does not start the time again.
    assert read(1149, gpu_text(90)) == ([], None)
    assert read(1150, gpu_text(85)) == ([], reason)


def test_thermal_throttling_gives_a_warning_or_stops_the_job(read):
    software = "The GPU reports software thermal throttling."
    hardware = "The GPU reports hardware thermal throttling."
    assert read(1000, gpu_text(software="Active")) == ([software], None)
    assert read(1015, gpu_text(hardware="Active")) == ([], hardware)
    # A wrong value must not hide the throttling.
    failed = ["The command nvidia-smi failed."]
    assert read(1030, gpu_text("[N/A]", "[N/A]", "Active")) == (failed, hardware)


def test_four_failures_of_nvidia_smi_stop_the_job(folder, read):
    warning = ["The command nvidia-smi failed."]
    bad = ["", gpu_text("[N/A]"), gpu_text(hardware="[N/A]")]
    for _ in range(2):
        assert [read(1000, text) for text in bad] == 3 * [(warning, None)]
        assert read(1000, gpu_text()) == ([], None)
    for text in bad:
        read(1000, text)
    (folder / "bin" / "nvidia-smi").write_text("#!/bin/sh\nexit 9\n")
    assert read(1000, gpu_text()) == (warning, "The command nvidia-smi failed 4 times.")


@pytest.mark.parametrize(
    ("seconds", "slow"),
    [
        (9 * [120], False),  # There are not enough lines after the first hour.
        (10 * [103], False),
        (10 * [104], True),
        (40 * [104], True),
        ([160] + 9 * [100], False),  # The first line after a start includes the compile time.
        (10 * [120] + 10 * [100], False),
    ],
)
def test_low_work_speed_gives_a_warning(folder, read, seconds, slow):
    # The first hour has 35 lines. Its first line includes the compile time.
    write_log(folder / "train.jsonl", [160] + 34 * [100] + seconds)
    with open(folder / "train.jsonl", "a") as file:
        file.write('{"update": 99')  # The trainer did not complete this line.
    warning = ["The work speed is more than 3% below the first hour."]
    assert read(1000, gpu_text()) == (warning if slow else [], None)


def test_speed_of_a_branch_uses_only_lines_after_its_start(folder):
    (folder / "gpu").write_text(gpu_text())
    log = folder / "train.jsonl"
    # The branch starts at update 2,000. The lines before its start are slow.
    monitor = Monitor(log, 2000, 1000)
    write_log(log, 40 * [150] + 36 * [100] + 9 * [104])
    assert monitor.read(1000)[1] == []
    write_log(log, 40 * [150] + 36 * [100] + 10 * [104])
    assert monitor.read(1000)[1] == ["The work speed is more than 3% below the first hour."]


def test_lines_before_the_job_are_not_the_current_speed(folder):
    (folder / "gpu").write_text(gpu_text())
    log = folder / "train.jsonl"
    write_log(log, 100 * [100] + 10 * [200])
    monitor = Monitor(log, 0, 1000)
    values, warnings, _ = monitor.read(1000)
    assert values["updates_per_hour"] is None and warnings == []
    # The trainer starts from a checkpoint with 90 lines. After that, it adds new lines.
    write_log(log, 90 * [100])
    assert monitor.read(1000)[1] == []
    write_log(log, 90 * [100] + 9 * [104])
    assert monitor.read(1000)[1] == []
    write_log(log, 90 * [100] + 10 * [104])
    values, warnings, _ = monitor.read(1000)
    assert values["updates_per_hour"] == pytest.approx(3600 * 50 / 104)
    assert warnings == ["The work speed is more than 3% below the first hour."]


def test_first_line_can_be_longer_than_one_hour(folder, read):
    write_log(folder / "train.jsonl", [3601] + 20 * [100])
    assert read(1000, gpu_text()) == ([], None)


def test_quiet_trainer_gives_a_warning_after_30_minutes(folder, read):
    warning = ["The job added no log line for 1800 seconds."]
    assert read(2799, gpu_text()) == ([], None)
    assert read(2800, gpu_text()) == (warning, None)
    write_log(folder / "train.jsonl", [100])
    assert read(2815, gpu_text()) == ([], None)
    assert read(4614, gpu_text()) == ([], None)
    assert read(4615, gpu_text()) == (warning, None)


def test_each_new_warning_gives_one_message(folder):
    (folder / "runs" / "monitor").mkdir(parents=True)
    report = run_training.Report(1.5)
    for warnings in (["A"], ["A", "B"], ["A", "B"], [], ["A"]):
        report.reading("run", {"temperature": 40}, warnings)
    lines = (folder / "runs" / "monitor" / "messages.log").read_text().splitlines()
    assert [line.split(" ", 1)[1] for line in lines] == [f"run: Warning: {w}" for w in "ABA"]
    assert status(folder)["warnings"] == ["A"]
    assert status(folder)["message"] == lines[-1]
    assert status(folder)["gpu"]["temperature"] == 40
