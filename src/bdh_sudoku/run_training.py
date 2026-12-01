"""This module does training runs one after another and monitors the graphics processing unit (GPU).

The first command does the three search runs. The second command does one final run:

    python -m bdh_sudoku.run_training
    python -m bdh_sudoku.run_training configs/final_2.json

For each config, the script starts the trainer (`bdh_sudoku.train`). If the run has a checkpoint,
the script uses `--resume`. It skips a complete run. If the exit code of the trainer is not 0, the
script stops and starts no other run. Only one copy of the script can run at a time.

Each 15 seconds, the script reads `nvidia-smi` and the log of the trainer. It gives a warning in
these cases:

- The GPU is at 78 °C or more for 5 minutes.
- The GPU reports software thermal throttling.
- The work speed is more than 3% below the speed in the first hour of the run.
- The trainer adds no line to its log for 30 minutes.
- `nvidia-smi` fails.

The script stops the trainer in these cases:

- The GPU is at 85 °C or more for 60 seconds.
- The GPU reports hardware thermal throttling.
- `nvidia-smi` fails four times, one after the other.
- The total time of all jobs is 167.9 hours or more. The limit is 168 hours.
- The script gets the signal SIGTERM or SIGINT.

To stop the trainer, the script sends SIGTERM and waits. The trainer completes its update and saves
a checkpoint. During this time, the script continues to read the GPU. If the trainer does not stop
in 3 minutes, the script kills it. If the trainer does not end in one more minute, the script ends
with an error. If the script has an error, it also stops the trainer.

If all runs are complete, the exit code is 0. After a stop, it is 3. After an error or a failed
job, it is 1. If a copy is active, an option is wrong, or the script cannot read the saved total
time, it is 2. If the trainer fails during a stop, for example during the save of its checkpoint,
the job failed.

The script writes these files:

- `runs/total_hours.json` has the total time of all jobs, for example `{"hours": 1.5}`. The script
  saves this time with each GPU reading and continues from it after a restart. During a job, the
  total also has a reserve of 195 seconds. At the end of the job, the total is exact. If the script
  dies during a job, the total can be up to about 195 seconds too high. If the trainer also does
  not stop in 180 seconds, the total can be too low.
- `runs/monitor/status.json` has the state (running, complete, stopped or failed) and the run. It
  also has the exact total hours, the active warnings and the last GPU reading. The last message
  and the time of the file are also there.
- `runs/monitor/messages.log` has a message for each start, warning, stop and end.
- `runs/monitor/gpu.jsonl` has all GPU readings and the work speed in updates per hour.
- `runs/monitor/lock` stops a second copy of the script.

The script `bdh_sudoku.evaluate` uses the same lock, monitor, total time and files. Thus only one of
these scripts can run at a time.
"""

import argparse
import contextlib
import fcntl
import itertools
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from bdh_sudoku import checkpoint
from bdh_sudoku.model import LAYER_COUNTS
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.train import STOPPED, write_lines

RUNS = REPO_DIR / "runs"  # The trainer uses this folder by default.
CONFIGS = [REPO_DIR / "configs" / f"search_{layers}.json" for layers in LAYER_COUNTS]
TRAINER = [sys.executable, "-m", "bdh_sudoku.train"]
FAILED = 1  # The exit code after an error. The exit code after a stop is `STOPPED`.

INTERVAL = 15  # The number of seconds between two GPU readings.
STOP_SECONDS = 180  # A job has this time to stop after SIGTERM.
KILL_SECONDS = 60  # A job has this time to end after SIGKILL.
LIMIT_HOURS = 168  # The largest total time of all jobs.
MARGIN_HOURS = 0.1  # A job stops this time before the limit. This is more than STOP_SECONDS.
RESERVE_SECONDS = INTERVAL + STOP_SECONDS  # The time until a job ends if the script dies.

# The temperatures are in °C. They are for the GPU of this project. Its limit is 88 °C.
WARM, WARM_SECONDS = 78, 300
HOT, HOT_SECONDS = 85, 60
FAILURES = 4  # This number of failures of `nvidia-smi`, one after the other, stops a job.
SLOWER = 0.03  # A larger decrease of the work speed gives a warning.
SPEED_LINES = 10  # The current work speed uses this number of log lines.
QUIET_SECONDS = 1800  # If the trainer adds no log line in this time, there is a warning.

GPU_VALUES = {
    "temperature": "temperature.gpu",
    "limit_distance": "temperature.gpu.tlimit",  # The distance to the limit of the GPU in °C.
    "fan": "fan.speed",
    "power": "power.draw",
    "throttle": "clocks_event_reasons.active",
    "software_thermal": "clocks_event_reasons.sw_thermal_slowdown",
    "hardware_thermal": "clocks_event_reasons.hw_thermal_slowdown",
}


def utc_time():
    """Return the current date and time in Coordinated Universal Time (UTC)."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_gpu():
    """Return the texts of `nvidia-smi` for the first GPU. Some GPUs do not have all values."""
    query = "--query-gpu=" + ",".join(GPU_VALUES.values())
    command = ["nvidia-smi", "--id=0", query, "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    texts = [text.strip() for text in result.stdout.split(",")]
    return dict(zip(GPU_VALUES, texts, strict=True))


def work_speeds(log, start):
    """Return the work speed of each log line after a start, and the number of lines in hour 1.

    A speed is a number of updates per hour. The times in the log do not include the progress
    scores. `start` is the number of updates at the start of the run. The log of a branch also has
    the lines before its start.
    """
    if not log.exists():
        return [], 0
    # The trainer can write a line at this time. Thus use only complete lines.
    lines = [json.loads(line) for line in log.read_text().split("\n")[:-1]]
    lines = [line for line in lines if line["update"] > start]
    updates = itertools.pairwise([start] + [line["update"] for line in lines])
    seconds = [line["seconds"] for line in lines]
    speeds = [3600 * (b - a) / s for (a, b), s in zip(updates, seconds, strict=True)]
    return speeds, sum(total <= 3600 for total in itertools.accumulate(seconds))


class Monitor:
    """This class compares the GPU and the work speed of one job with their limits.

    All times are in seconds. `start` is the number of updates at the start of the run.
    """

    def __init__(self, log, start, now):
        self.log, self.start = log, start
        self.warm_start = self.hot_start = None  # The start of the warm or hot time.
        self.failures = 0
        self.first_lines = len(work_speeds(log, start)[0])  # The lines before this job.
        self.lines, self.line_time = self.first_lines, now  # The line count and its last change.

    def read(self, now):
        """Return the current values, the warnings, and the reason for a stop or None."""
        warnings, reason, values = [], None, {}
        try:
            values = read_gpu()
            if values["hardware_thermal"] == "Active":  # A different wrong value must not hide it.
                reason = "The GPU reports hardware thermal throttling."
            temperature = int(values["temperature"])
            if {values["software_thermal"], values["hardware_thermal"]} - {"Active", "Not Active"}:
                raise ValueError("A throttle state is not known.")
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            values |= {"error": f"{error!r} {getattr(error, 'stderr', None) or ''}".strip()}
            warnings.append("The command nvidia-smi failed.")
            self.failures += 1
            if self.failures >= FAILURES and reason is None:
                reason = f"The command nvidia-smi failed {FAILURES} times."
        else:
            self.failures = 0
            warm, hot = (temperature >= limit for limit in (WARM, HOT))
            self.warm_start = (self.warm_start or now) if warm else None
            self.hot_start = (self.hot_start or now) if hot else None
            if warm and now - self.warm_start >= WARM_SECONDS:
                warnings.append(f"The GPU is at {WARM} °C or more for {WARM_SECONDS} seconds.")
            if values["software_thermal"] == "Active":
                warnings.append("The GPU reports software thermal throttling.")
            if hot and now - self.hot_start >= HOT_SECONDS and reason is None:
                reason = f"The GPU is at {HOT} °C or more for {HOT_SECONDS} seconds."

        # The first line after a start includes the compile time. Thus use the median of the lines.
        # The current speed uses only new lines of this job. A resume can remove some old lines.
        speeds, first_hour = work_speeds(self.log, self.start)
        self.first_lines = min(self.first_lines, len(speeds))
        new = speeds[self.first_lines :][-SPEED_LINES:]
        speed = statistics.median(new) if len(new) == SPEED_LINES else None
        if speed and first_hour and len(speeds) >= first_hour + SPEED_LINES:
            if speed < (1 - SLOWER) * statistics.median(speeds[:first_hour]):
                warnings.append(f"The work speed is more than {SLOWER:.0%} below the first hour.")
        if len(speeds) != self.lines:
            self.lines, self.line_time = len(speeds), now
        if now - self.line_time >= QUIET_SECONDS:
            warnings.append(f"The job added no log line for {QUIET_SECONDS} seconds.")
        return values | {"updates_per_hour": speed}, warnings, reason


def save_total(hours):
    """Save the total time. After a power failure, the old or the new file is complete."""
    new = RUNS / "total_hours.tmp"
    with open(new, "w") as file:
        file.write(json.dumps({"hours": hours}) + "\n")
        file.flush()
        os.fsync(file.fileno())
    new.replace(RUNS / "total_hours.json")
    # The reserve does not cover a lost first file, or an older file from the end of a job.
    folder = os.open(RUNS, os.O_RDONLY)
    os.fsync(folder)
    os.close(folder)


class Report:
    """This class saves the total time, the status, the messages and the GPU readings."""

    def __init__(self, hours):
        self.folder = RUNS / "monitor"
        self.reserve = 0  # The saved total also has this number of seconds.
        self.status = {"state": "running", "run": None, "hours": hours, "warnings": []}

    def save(self, **changes):
        """Change values of the status. Save the total time and the status."""
        self.status |= changes | {"time": utc_time()}
        save_total(self.status["hours"] + self.reserve / 3600)
        write_lines(self.folder / "status.json", [self.status])

    def message(self, text, **changes):
        """Print a message, add it to the messages and save it in the status."""
        line = f"{utc_time()} {text}"
        print(line, flush=True)
        with open(self.folder / "messages.log", "a") as file:
            file.write(line + "\n")
        self.save(message=line, **changes)

    def reading(self, name, values, warnings):
        """Save a GPU reading. Give a message for each new warning."""
        values = {"time": utc_time(), "run": name} | values
        with open(self.folder / "gpu.jsonl", "a") as file:
            file.write(json.dumps(values) + "\n")
        new = [warning for warning in warnings if warning not in self.status["warnings"]]
        self.save(gpu=values, warnings=warnings)
        for warning in new:
            self.message(f"{name}: Warning: {warning}")


def early_stop(hours, stops):
    """Return the reason to stop because of a signal or the time limit, or None."""
    if stops:
        return f"The script got the signal {stops[0]}."
    if hours >= LIMIT_HOURS - MARGIN_HOURS:
        return f"The jobs used {hours:.2f} of {LIMIT_HOURS} hours."
    return None


def stop_job(name, job, report, kill_time):
    """Make sure that a job ended. Return True if the script killed it.

    If `kill_time` is None, send SIGTERM now. After `kill_time`, kill the job.
    """
    if job.poll() is not None:
        return False
    if kill_time is None:
        job.terminate()
        kill_time = time.monotonic() + STOP_SECONDS
    try:
        job.wait(max(0, kill_time - time.monotonic()))
        return False
    except subprocess.TimeoutExpired:
        job.kill()
    try:
        job.wait(KILL_SECONDS)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{name}: The job {job.pid} did not end after SIGKILL.") from None
    report.message(f"{name}: The job did not stop in time. The script killed it.")
    return True


def run_job(
    name, command, report, lock, stops, start_update=0, log=None, death_signal="TERM"
):
    """Do a command and monitor the GPU.

    Return the exit code, the reason for a stop or None, and True if the script killed the job.
    `lock` is the open lock file. The signal handlers of the script add names to `stops`.
    `start_update` is the number of updates at the start of the run. `log` has the work speed of the
    job. By default, it is the log of the trainer. If the script dies, the job gets `death_signal`.
    """
    report.message(f"{name}: The job starts.", state="running", run=name, warnings=[])
    # If the script dies, the kernel sends this signal to the job. The job also has the lock until
    # it ends. Thus a new copy of the script cannot start a second job at the same time.
    command = ["setpriv", "--pdeathsig", death_signal, *command]
    hours, start = report.status["hours"], time.monotonic()
    job = subprocess.Popen(command, pass_fds=[lock.fileno()])
    reason, kill_time, report.reserve = None, None, RESERVE_SECONDS
    try:
        monitor = Monitor(log or RUNS / name / "train.jsonl", start_update, start)
        # After SIGTERM, the script continues to read the GPU until the job ends.
        while job.poll() is None and (kill_time is None or time.monotonic() < kill_time):
            now = time.monotonic()
            report.save(hours=hours + (now - start) / 3600)
            values, warnings, problem = monitor.read(now)
            report.reading(name, values, warnings)
            if reason is None:
                reason = problem or early_stop(report.status["hours"], stops)
                if reason is not None:
                    job.terminate()
                    kill_time = time.monotonic() + STOP_SECONDS
                    report.message(f"{name}: The script stops the job. {reason}")
            # Wait for the next reading, the end of the job, its kill time or a first signal.
            end = min(time.monotonic() + INTERVAL, kill_time or math.inf)
            while job.poll() is None and time.monotonic() < end and (reason or not stops):
                time.sleep(0.1)
    finally:
        # An error above also stops the job. The saved total has a reserve for the stop.
        killed = stop_job(name, job, report, kill_time)
        report.status["hours"] = hours + (time.monotonic() - start) / 3600
        report.reserve = 0
    report.save(warnings=[])
    return job.returncode, reason or early_stop(report.status["hours"], stops), killed


def end_job(name, code, reason, killed, report):
    """Write the message at the end of a job.

    `code` is None if the job did not start. The other values come from `run_job`. Return None if
    the job is complete. If not, return the exit code of the script.
    """
    if code == 0 and reason is None:
        report.message(f"{name}: The job is complete.")
        return None
    # SIGTERM can end a job before its work. Only a kill of the script has the last code.
    end = "There was no job." if code is None else f"The exit code of the job is {code}."
    end = " ".join(filter(None, (reason, end)))
    clean = [None, 0, -signal.SIGINT, -signal.SIGTERM] + [-signal.SIGKILL] * killed
    if code == STOPPED or (reason is not None and code in clean):
        report.message(f"{name}: The script stopped. {end}", state="stopped")
        return STOPPED
    report.message(f"{name}: The job failed. {end}", state="failed")
    return FAILED


def is_complete(path):
    """Return True if a checkpoint has all updates of its run and the last progress score."""
    state = checkpoint.load(path)
    updates, settings = state["updates"], state["settings"]
    due = updates % settings["progress_every"] == 0
    return updates == settings["updates"] and (not due or updates in state["progress"])


def run_configs(paths, report, lock, stops):
    """Do the run of each config file. Return the exit code of the script."""
    for path, config in paths:
        name = config["name"]
        latest = checkpoint.latest(RUNS / name)
        if latest is not None and is_complete(latest):
            report.message(f"{name}: The run is complete. The script skips it.")
            continue
        code, reason, killed = None, early_stop(report.status["hours"], stops), False
        if reason is None:
            command = [*TRAINER, str(path)] + ([] if latest is None else ["--resume"])
            start = checkpoint.number_of_updates(Path(config["start"])) if "start" in config else 0
            code, reason, killed = run_job(name, command, report, lock, stops, start)
        exit_code = end_job(name, code, reason, killed, report)
        if exit_code is not None:
            return exit_code
    report.message("All runs are complete.", state="complete")
    return 0


@contextlib.contextmanager
def open_report(parser, used_hours=None):
    """Get the lock and the total time. Give the report and the open lock file.

    If a different script or job has the lock, or if the total time is not correct, end with an
    error of the parser. `used_hours` is the GPU time before the first job.
    """
    (RUNS / "monitor").mkdir(parents=True, exist_ok=True)
    with open(RUNS / "monitor" / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("The training script, the evaluation script or their job is active.")
        saved, hours = RUNS / "total_hours.json", used_hours or 0
        if saved.exists():
            if used_hours is not None:
                parser.error(f"{saved} has the total time. Do not use --used-hours.")
            try:
                hours = json.loads(saved.read_text())["hours"]
                if type(hours) not in (int, float) or not 0 <= hours < math.inf:
                    raise ValueError(f"{hours!r} is not a valid number of hours.")
            except (OSError, ValueError, KeyError, TypeError) as error:
                parser.error(f"The script cannot read the total time in {saved}: {error!r}")
        report = Report(hours)
        try:
            yield report, lock
        except Exception as error:
            report.message(f"The script has an error: {error!r}", state="failed")
            raise


def main():
    parser = argparse.ArgumentParser(description="Do training runs and monitor the GPU.")
    parser.add_argument(
        "configs",
        nargs="*",
        type=Path,
        default=CONFIGS,
        help="the config files of the runs (default: the three search runs)",
    )
    parser.add_argument(
        "--used-hours",
        type=float,
        help="the GPU hours before the first run (only if there is no saved total)",
    )
    args = parser.parse_args()
    paths = [(path, json.loads(path.read_text())) for path in args.configs]

    # A job gets the normal handlers, because the script does not ignore these signals.
    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda number, _: stops.append(signal.Signals(number).name))

    with open_report(parser, args.used_hours) as (report, lock):
        code = run_configs(paths, report, lock, stops)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
