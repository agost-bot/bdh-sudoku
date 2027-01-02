"""Tests of the counter of the comparison of `experiments/fine_unit` (`compare.py`), of
its two launch scripts, of the logs of the trainings and of the numbers of the text. And
of the counter of the runs of the full size (`full.py`), with its two launch scripts."""

import datetime
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).parents[1] / "experiments" / "fine_unit"
LOGS = FOLDER / "logs"


@pytest.fixture(scope="module")
def compare():
    spec = importlib.util.spec_from_file_location("fine_unit_compare", FOLDER / "compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up(compare, folder, passes=None, status=None, fine_only=None):
    """Write the logs of the comparison with made-up lines, and return the function that
    counts them. `passes(task, rest, seed)` gives `export.passes` of a seed, or None for a
    seed with no line of a training. `status(job)` gives the status of a job, or None for
    a job with no status. `fine_only` is `fine_only.passes` of each line: without it, that
    of `export`."""
    plan = compare.PLANS["comparison"]
    folder.mkdir()
    ends = []
    for task, jobs in plan["jobs"].items():
        for rest in plan["rests"]:
            for name, seeds in jobs.items():
                texts = [f"task {task}, chain x, unit 65536, rest {rest}, tries 1"]
                for seed in seeds:
                    texts.append(json.dumps({"seed": seed, "model": "hand", "passes": True}))
                    good = True if passes is None else passes(task, rest, seed)
                    if good is None:
                        continue
                    part = {"model": "fine", "passes": good}
                    other = part if fine_only is None else {"model": None, "passes": fine_only}
                    line = {"seed": seed, "whole": {"exact": False, "passes": False}}
                    line |= {"fine": {"fits": True, "passes": good}, "simple": None}
                    line |= {"rounded": {"passes": False}, "export": part, "fine_only": other}
                    texts.append(json.dumps(line))
                (folder / f"{task}_{rest}_{name}.log").write_text("\n".join(texts) + "\n")
                key = f"{task} {rest} {name}"
                text = "exit 0" if status is None else status(key)
                if text is not None:
                    ends.append(f"{key}: {text}")
    (folder / plan["end"]).write_text("\n".join(ends) + "\nThu Dec 31 12:00:00 UTC 2026\n")
    return lambda: compare.counted(folder, plan)


def test_the_counter_follows_the_rule_of_the_comparison(compare, tmp_path):
    count = made_up(compare, tmp_path / "all")
    result = count()
    # A plan with a rule has a result.
    assert set(result) == {"cells", "serves", "result"}
    assert result["serves"] == {"0.0": True, "0.02": True} and result["result"] == "0.0"
    cell = result["cells"]["0.02"]["maze"]
    assert cell["seeds"] == cell["export"] == cell["fine_only"] == cell["fine"] == 12
    assert cell["whole"] == cell["simple"] == cell["rounded"] == 0
    assert cell["models"] == {"fine": 12} and cell["failed"] == [] and len(cell["lines"]) == 12
    # Two Sudoku seeds and three maze seeds can be not passed.
    few = {("sudoku", 600), ("sudoku", 820), ("maze", 1200), ("maze", 1220), ("maze", 1240)}
    result = made_up(compare, tmp_path / "few", lambda task, rest, seed: (task, seed) not in few)()
    assert result["result"] == "0.0"
    assert [result["cells"]["0.0"][task]["export"] for task in ("sudoku", "maze")] == [10, 9]
    # One seed more of one task at the share 0.0: the result is the other share.
    for one in (("sudoku", 700), ("maze", 1420)):
        bad = few | {one}
        folder = tmp_path / f"more_{one[0]}"
        passes = lambda task, rest, seed, bad=bad: rest == "0.02" or (task, seed) not in bad
        result = made_up(compare, folder, passes)()
        assert result["serves"] == {"0.0": False, "0.02": True} and result["result"] == "0.02"
    # No share serves both tasks.
    result = made_up(compare, tmp_path / "none", lambda task, rest, seed: (task, seed) not in bad)()
    assert result["serves"] == {"0.0": False, "0.02": False} and result["result"] is None
    # `passes` must be the value true.
    result = made_up(compare, tmp_path / "text", lambda task, rest, seed: rest == "0.02" or "yes")()
    assert result["result"] == "0.02" and result["cells"]["0.0"]["sudoku"]["export"] == 0
    # The rule counts the part `export`, and not the part `fine_only`.
    for number, (both, own) in enumerate(((True, False), (False, True))):
        folder = tmp_path / f"parts_{number}"
        result = made_up(compare, folder, lambda task, rest, seed: both, fine_only=own)()
        cell = result["cells"]["0.0"]["maze"]
        assert (cell["export"], cell["fine_only"]) == (12 * both, 12 * own)
        assert result["result"] == ("0.0" if both else None)


def test_a_failed_job_has_no_passed_seed(compare, tmp_path):
    # A job with another status, and a job with no status.
    for number, value in enumerate(("exit 1", None)):
        status = lambda key, value=value: value if key == "maze 0.0 c" else "exit 0"
        result = made_up(compare, tmp_path / f"status_{number}", status=status)()
        cell = result["cells"]["0.0"]["maze"]
        assert cell["export"] == 0 and cell["lines"] == {} and len(cell["failed"]) == 1
        assert "its statuses are" in cell["failed"][0] and result["result"] == "0.02"
        assert result["cells"]["0.0"]["sudoku"]["export"] == 12
    # Two statuses for one job.
    count = made_up(compare, tmp_path / "twice")
    with open(tmp_path / "twice" / "compare.end", "a") as file:
        file.write("sudoku 0.0 a: exit 0\n")
    result = count()
    assert result["cells"]["0.0"]["sudoku"]["export"] == 6 and result["result"] == "0.02"
    # No file of the statuses.
    count = made_up(compare, tmp_path / "end")
    (tmp_path / "end" / "compare.end").unlink()
    result = count()
    assert result["result"] is None
    assert all(cell["export"] == 0 for tasks in result["cells"].values() for cell in tasks.values())
    # No log.
    count = made_up(compare, tmp_path / "log")
    (tmp_path / "log" / "maze_0.0_c.log").unlink()
    result = count()
    assert result["cells"]["0.0"]["maze"]["failed"] == ["the job c: it has no log"]
    assert result["result"] == "0.02"
    # A first line for another share, and for another task.
    heads = (("rest 0.0,", "rest 0.02,"), ("task sudoku,", "task maze,"))
    for number, (old, new) in enumerate(heads):
        count = made_up(compare, tmp_path / f"head_{number}")
        path = tmp_path / f"head_{number}" / "sudoku_0.0_b.log"
        path.write_text(path.read_text().replace(old, new))
        result = count()
        cell = result["cells"]["0.0"]["sudoku"]
        assert cell["export"] == 6 and "the first line of its log" in cell["failed"][0]
        assert sorted(cell["lines"]) == compare.PLANS["comparison"]["jobs"]["sudoku"]["a"]
    # A line of a seed that is not a seed of the job, also after the lines of its seeds.
    count = made_up(compare, tmp_path / "seed")
    path = tmp_path / "seed" / "sudoku_0.0_b.log"
    path.write_text(path.read_text() + json.dumps({"seed": 600, "model": "hand"}) + "\n")
    result = count()
    cell = result["cells"]["0.0"]["sudoku"]
    assert cell["export"] == 6 and cell["failed"] == ["the job b: its log has the seed 600"]
    assert result["result"] == "0.02"


def test_a_seed_is_passed_with_exactly_one_line_of_a_training(compare, tmp_path):
    gone = {("0.0", 600), ("0.0", 620), ("0.0", 640)}
    passes = lambda task, rest, seed: None if (rest, seed) in gone else True
    result = made_up(compare, tmp_path / "gone", passes)()
    cell = result["cells"]["0.0"]["sudoku"]
    assert cell["export"] == 9 and len(cell["lines"]) == 9 and cell["failed"] == []
    assert result["result"] == "0.02"
    # Four seeds of the maze have their line twice.
    count = made_up(compare, tmp_path / "twice")
    path = tmp_path / "twice" / "maze_0.0_c.log"
    texts = path.read_text().splitlines()
    again = [text for text in texts if '"whole"' in text][:4]
    path.write_text("\n".join(texts + again) + "\n")
    result = count()
    cell = result["cells"]["0.0"]["maze"]
    assert cell["export"] == 8 and len(cell["lines"]) == 8 and result["result"] == "0.02"


def lanes_of(path):
    """Return the shares and the jobs of a launch script: the list of its loop, and the
    task, the seeds and the name of each call of `lane`."""
    text = path.read_text()
    rests = re.findall(r"^    for rest in ([0-9. ]+); do$", text, re.MULTILINE)
    assert len(rests) == 1
    jobs = {}
    for cores, task, seeds, name in re.findall(
        r"^lane ([0-9-]+) (\w+) ([0-9,]+) (\w+) ", text, re.MULTILINE
    ):
        assert name not in jobs.setdefault(task, {})
        jobs[task][name] = [int(seed) for seed in seeds.split(",")]
    return tuple(rests[0].split()), jobs


def test_the_launch_scripts_have_the_jobs_of_the_counter(compare):
    for name, script in (("comparison", "compare.sh"), ("earlier", "earlier.sh")):
        plan = compare.PLANS[name]
        assert lanes_of(FOLDER / script) == (plan["rests"], plan["jobs"])
    plan = compare.PLANS["comparison"]
    seeds = [seed for jobs in plan["jobs"].values() for some in jobs.values() for seed in some]
    assert len(seeds) == len(set(seeds)) == 24
    # No two seeds of a task are 5 or 10 apart: a lesson of the maze makes its test with
    # its seed plus 5.
    for jobs in plan["jobs"].values():
        some = sorted(seed for part in jobs.values() for seed in part)
        assert len(some) == 12 and all(b - a == 20 for a, b in zip(some, some[1:]))
    # The text of the rule at the head of the script.
    text = " ".join(
        line.lstrip("# ") for line in (FOLDER / "compare.sh").read_text().splitlines()
    )
    need = plan["need"]
    assert (
        f"{need['sudoku']} or more of the 12 Sudoku seeds and {need['maze']} or more of the "
        "12 maze seeds are passed"
    ) in text
    assert "If both shares serve both parts, the result is the share 0.0" in text
    assert plan["rests"][0] == "0.0"


@pytest.mark.parametrize("name", ["comparison", "earlier"])
def test_a_launch_script_runs_its_jobs_into_a_new_folder(compare, tmp_path, name):
    """The launch script with a program in the place of `taskset`, which writes its
    arguments to a file: the script starts no training here."""
    plan = compare.PLANS[name]
    script = FOLDER / {"comparison": "compare.sh", "earlier": "earlier.sh"}[name]
    programs, record = tmp_path / "programs", tmp_path / "record"
    programs.mkdir()
    stub = programs / "taskset"
    stub.write_text(
        '#!/usr/bin/env bash\necho "$*" >> "$RECORD"\necho "a log"\nsleep "$WAIT"\nexit "$STATUS"\n'
    )
    stub.chmod(0o755)
    # A program in the place of `mkdir` that waits first: with it, two starts at the same
    # time both look for the folder before one of them makes it.
    slow = programs / "mkdir"
    slow.write_text(f'#!/usr/bin/env bash\nsleep "$WAIT"\nexec {shutil.which("mkdir")} "$@"\n')
    slow.chmod(0o755)

    def begin(*arguments, status="0", wait="0"):
        more = {"PATH": f"{programs}:{os.environ['PATH']}", "RECORD": str(record)}
        return subprocess.Popen(
            ["bash", str(script), *arguments],
            cwd=tmp_path,
            env=os.environ | more | {"STATUS": status, "WAIT": wait},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def run(*arguments, **more):
        done = begin(*arguments, **more)
        done.stdout, done.stderr = done.communicate(timeout=60)
        return done

    # No folder, and two folders: no job starts.
    for arguments in ((), ("one", "two")):
        done = run(*arguments)
        assert done.returncode == 1 and "<folder of the new logs>" in done.stderr
    assert not record.exists() and not (tmp_path / "one").exists()
    # A new folder, from the folder of the call.
    done = run("new/logs")
    assert done.returncode == 0, done.stderr
    logs = tmp_path / "new" / "logs"
    jobs = [
        (task, rest, job, seeds)
        for task, some in plan["jobs"].items()
        for job, seeds in some.items()
        for rest in plan["rests"]
    ]
    cores = {"a": "0-15", "b": "16-31", "c": "32-47"}
    calls = sorted(record.read_text().splitlines())
    assert calls == sorted(
        f"-c {cores[job]} python -u experiments/fine_unit/trainings.py task={task} "
        f"seeds={','.join(str(seed) for seed in seeds)} rest={rest} device=cuda threads=8 "
        + ("workers=8 " if task == "sudoku" else "")
        + f"copies={logs}/copies_{task}_{rest}"
        for task, rest, job, seeds in jobs
    )
    start = plan["end"].replace(".end", ".start")
    files = [f"{task}_{rest}_{job}.log" for task, rest, job, _ in jobs]
    assert sorted(path.name for path in logs.iterdir()) == sorted([plan["end"], start, *files])
    ends = (logs / plan["end"]).read_text().splitlines()
    statuses = sorted(f"{task} {rest} {job}: exit 0" for task, rest, job, _ in jobs)
    assert sorted(ends[:-1]) == statuses
    assert "UTC" in ends[-1] and "UTC" in (logs / start).read_text()
    assert all((logs / file).read_text() == "a log\n" for file in files)
    # A second start does not write into the logs of the first one. The script takes no
    # folder that is there: one with files, an empty one, or one that it cannot read.
    (tmp_path / "empty").mkdir()
    (tmp_path / "closed").mkdir()
    (tmp_path / "closed" / "a.log").write_text("the log of a run\n")
    (tmp_path / "closed").chmod(0o300)
    before = record.read_text()
    for folder in ("new/logs", "new/logs/", "empty", "closed", "."):
        done = run(folder)
        assert done.returncode == 1 and f"The folder {folder} is there" in done.stderr
    (tmp_path / "closed").chmod(0o700)
    assert (tmp_path / "closed" / "a.log").read_text() == "the log of a run\n"
    assert record.read_text() == before and not list((tmp_path / "empty").iterdir())
    # The folders of the repository have the logs of the runs: the script takes none.
    assert (LOGS / name / plan["end"]).is_file()
    # Two starts at the same time: one of them runs the jobs, and the other one stops.
    both = [begin("at_once/run=2", wait="0.3") for _ in range(2)]
    ends = [(one.communicate(timeout=60), one.returncode)[1] for one in both]
    assert sorted(ends) == [0, 1]
    lines = (tmp_path / "at_once" / "run=2" / plan["end"]).read_text().splitlines()
    assert sorted(lines[:-1]) == statuses and len(record.read_text().splitlines()) == 2 * len(jobs)
    # The name of a folder can have the sign `=`: the job gets it in one argument.
    assert f"copies={tmp_path}/at_once/run=2/copies_" in record.read_text().splitlines()[-1]
    # The exit status of a job that fails is in the file of the statuses, and the counter
    # then has no passed seed of this job.
    done = run(str(tmp_path / "failed"), status="3")
    assert done.returncode == 0
    ends = (tmp_path / "failed" / plan["end"]).read_text().splitlines()
    assert len(ends) == len(jobs) + 1 and all(line.endswith(": exit 3") for line in ends[:-1])
    result = compare.counted(tmp_path / "failed", plan)
    for tasks in result["cells"].values():
        for cell in tasks.values():
            assert cell["export"] == 0 and cell["lines"] == {}
            assert cell["failed"]
            assert all("its statuses are ['exit 3']" in text for text in cell["failed"])


def test_the_counter_reads_the_folder_of_its_argument(compare, tmp_path, monkeypatch, capsys):
    count = made_up(compare, tmp_path / "all", lambda task, rest, seed: rest == "0.02")
    assert count()["result"] == "0.02"

    def run(*arguments):
        monkeypatch.setattr("sys.argv", ["compare.py", *arguments])
        compare.main()
        return capsys.readouterr().out

    out = run("comparison", str(tmp_path / "all"))
    assert "share 0.0, sudoku: 0 of 12 seeds passed (the rule asks for 10)" in out
    assert "share 0.02, maze: 12 of 12 seeds passed (the rule asks for 9)" in out
    assert out.endswith("result: the share 0.02\n")
    # With no folder: the logs of the repository.
    out = run("comparison")
    assert "share 0.02, maze: 9 of 12 seeds passed (the rule asks for 9)" in out
    assert "share 0.0, maze: 5 of 12 seeds passed (the rule asks for 9)" in out
    assert out.endswith("result: the share 0.02\n")
    assert "share 0.1, sudoku: 0 of 6 seeds passed\n" in run("earlier")
    for arguments, text in (
        ((), "The arguments"),
        (("other",), "The arguments"),
        (("comparison", "one", "two"), "The arguments"),
        (("comparison", str(tmp_path)), "has no file compare.end"),
        (("earlier", str(tmp_path / "all")), "has no file earlier.end"),
    ):
        with pytest.raises(SystemExit, match=text):
            run(*arguments)


def test_the_logs_of_the_comparison(compare):
    plan = compare.PLANS["comparison"]
    result = compare.counted(LOGS / "comparison", plan)
    assert result["serves"] == {"0.0": False, "0.02": True} and result["result"] == "0.02"
    counts = {
        (rest, task): [cell[part] for part in compare.PARTS]
        for rest, tasks in result["cells"].items()
        for task, cell in tasks.items()
    }
    # The parts: export, fine_only, whole, fine, simple, rounded.
    assert counts == {
        ("0.0", "sudoku"): [11, 11, 5, 11, 0, 5],
        ("0.0", "maze"): [5, 5, 2, 2, 3, 2],
        ("0.02", "sudoku"): [12, 12, 4, 12, 0, 4],
        ("0.02", "maze"): [9, 9, 8, 4, 5, 8],
    }
    cells = [cell for tasks in result["cells"].values() for cell in tasks.values()]
    assert all(cell["failed"] == [] and len(cell["lines"]) == 12 for cell in cells)
    models = {
        (rest, task): cell["models"]
        for rest, tasks in result["cells"].items()
        for task, cell in tasks.items()
    }
    assert models == {
        ("0.0", "sudoku"): {"fine": 7, "whole": 5},
        ("0.0", "maze"): {"simple": 8, "None": 2, "whole": 2},
        ("0.02", "sudoku"): {"fine": 8, "whole": 4},
        ("0.02", "maze"): {"whole": 8, "None": 3, "simple": 1},
    }
    # The first line of each log has the settings of its job.
    for task, jobs in plan["jobs"].items():
        chain = {"sudoku": "writes", "maze": "moves"}[task]
        for rest in plan["rests"]:
            for name in jobs:
                head = (LOGS / "comparison" / f"{task}_{rest}_{name}.log").read_text()
                head = head.splitlines()[0]
                assert head.startswith(
                    f"task {task}, chain {chain}, unit 65536, rest {rest}, tries 1, "
                    "problems 300, "
                )
                assert head.endswith(", device cuda")


def text_of(name="README.md"):
    """The text of a file of the experiment, with one space for each run of white space."""
    return " ".join((FOLDER / name).read_text().split())


def number(value):
    return f"{value:,}"


def test_the_text_has_the_counts_of_the_comparison(compare):
    plan = compare.PLANS["comparison"]
    cells = compare.counted(LOGS / "comparison", plan)["cells"]
    text, raw = text_of(), (FOLDER / "README.md").read_text()
    names = {"sudoku": "Sudoku", "maze": "maze"}
    for rest, tasks in cells.items():
        serves = all(tasks[task]["export"] >= plan["need"][task] for task in tasks)
        row = f"| {rest} | {tasks['sudoku']['export']} | {tasks['maze']['export']} | "
        assert row + ("yes" if serves else "no") + " |\n" in raw
        for task, cell in tasks.items():
            parts = ("whole", "fine", "simple", "rounded", "fine_only", "export")
            row = " | ".join(str(cell[part]) for part in parts)
            assert f"| {rest} | {names[task]} | {row} |\n" in raw
    assert (
        f"if {plan['need']['sudoku']} or more of the 12 trainings of the Sudoku and "
        f"{plan['need']['maze']} or more of the 12 trainings of the maze are passed"
    ) in text
    # The Sudoku: the trainings that stopped in the last stage, and their models.
    lines = {rest: list(cells[rest]["sudoku"]["lines"].values()) for rest in cells}
    stopped = {
        rest: [line for line in some if line["fine"].get("stopped") == "the stage of writes"]
        for rest, some in lines.items()
    }
    counts = [len(stopped[rest]) for rest in ("0.0", "0.02")]
    assert (
        f"{sum(counts)} of its 24 trainings stopped in the last stage, {counts[0]} with no "
        f"resting and {counts[1]} with the share 0.02: they gave no whole numbers"
    ) in text
    every = lines["0.0"] + lines["0.02"]
    assert all(not line["whole"]["exact"] for some in stopped.values() for line in some)
    assert sum(not line["whole"]["exact"] for line in every) == sum(counts)
    fits = [line["fine"] for line in every if line["fine"]["fits"]]
    right = [one for one in fits if one["lesson"]["wrong"] == one["test"]["wrong"] == 0]
    passed = sum(line["fine"]["passes"] for line in every)
    assert len(fits) == len(right) == 24
    assert (
        "The model `fine` of each of the 24 trainings fits and is right in each example, and "
        f"{passed} pass."
    ) in text
    wrong = [line["rounded"]["lesson"]["wrong"] for some in stopped.values() for line in some]
    examples = {line["rounded"]["lesson"]["examples"] for line in every}
    assert len(examples) == 1
    assert (
        f"is wrong in {number(min(wrong))} to {number(max(wrong))} of the "
        f"{number(examples.pop())} examples of its lesson"
    ) in text
    # The one Sudoku training that is not passed.
    (one,) = [line for line in every if not line["export"]["passes"]]
    assert one["seed"] == 780 and one["fine"]["problems"]["right"] == 300
    assert one["fine"]["script"]["good"] and one["fine"]["dense"]["good"]
    assert round(one["fine"]["lesson"]["largest"], 2) == 0.43
    assert "Its largest error of a sum is 0.43 of the unit, and the limit is 0.4." in text
    # The models `rounded` of the Sudoku trainings that stopped: their runs.
    good = {
        rest: sum(
            line["rounded"]["problems"]["right"] == line["rounded"]["problems"]["problems"]
            and line["rounded"]["script"]["good"]
            and line["rounded"]["dense"]["good"]
            for line in some
        )
        for rest, some in stopped.items()
    }
    assert all(not line["rounded"]["passes"] for some in stopped.values() for line in some)
    assert (
        f"{sum(good.values())} of these {sum(counts)} models `rounded` are right in each run "
        f"of the checks 4 to 6: the {good['0.02']} with the share 0.02, and {good['0.0']} of "
        f"the {counts[0]} with no resting."
    ) in text
    assert good["0.02"] == counts[1]
    # The maze: the whole numbers alone, and what the fine steps add.
    maze = {rest: cells[rest]["maze"] for rest in cells}
    assert (
        f"With whole numbers alone, {maze['0.0']['whole']} trainings pass with no resting and "
        f"{maze['0.02']['whole']} with the share 0.02."
    ) in text
    more = {rest: maze[rest]["export"] - maze[rest]["whole"] for rest in maze}
    assert (
        f"**The fine steps with `fine.simpler` add {sum(more.values())} trainings of the "
        f"maze**, {more['0.0']} with no resting and {more['0.02']} with the share 0.02: each "
        f"of the {sum(more.values())} passes with the model `simple`."
    ) in text
    added = {
        (rest, seed): line["rounded"]
        for rest in maze
        for seed, line in maze[rest]["lines"].items()
        if line["export"]["passes"] and not line["whole"]["passes"]
    }
    assert sorted(added) == [("0.0", 1200), ("0.0", 1220), ("0.0", 1260), ("0.02", 1340)]
    for rest in maze:
        for seed, line in maze[rest]["lines"].items():
            if (rest, seed) in added:
                assert line["export"]["model"] == "simple"
    wrong = {key: one["lesson"]["wrong"] / one["lesson"]["examples"] for key, one in added.items()}
    fits = {key: one["fits"] for key, one in added.items()}
    assert (
        "For the seeds 1220 and 1340 the model `rounded` fits and is wrong in most examples "
        "of its lesson. For the seeds 1200 and 1260 it is right in each example and each "
        "input, and it does not fit"
    ) in text
    for key in (("0.0", 1220), ("0.02", 1340)):
        assert fits[key] and wrong[key] > 0.5
    for key in (("0.0", 1200), ("0.0", 1260)):
        one = added[key]
        assert not fits[key]
        assert one["lesson"]["wrong"] == one["test"]["wrong"] == one["inputs"]["wrong"] == 0
    models = cells["0.02"]["sudoku"]["models"], cells["0.02"]["maze"]["models"]
    assert (
        f"for the Sudoku `whole` in {models[0]['whole']} trainings and `fine` in "
        f"{models[0]['fine']}; for the maze `whole` in {models[1]['whole']}, `simple` in "
        f"{models[1]['simple']} and no model in {models[1]['None']}"
    ) in text
    # The trainings of the maze that are not passed.
    lines = {rest: maze[rest]["lines"] for rest in maze}
    lost = {rest: sorted(s for s, line in some.items() if not line["export"]["passes"])
            for rest, some in lines.items()}
    assert lost["0.02"] == [1220, 1280, 1360] and len(lost["0.0"]) == 7
    assert lines["0.02"][1220]["fine"]["stopped"] == "the stage of can_move, enters"
    assert lines["0.0"][1240]["fine"]["stopped"] == "the stage of option"
    pools = [lines["0.02"][seed]["simple"]["simpler"]["pools"]["option"] for seed in (1280, 1360)]
    assert [(pool["in_use"], pool["left"]) for pool in pools] == [(73, 54), (95, 53)]
    assert "have 73 and 95 neurons of the kind `option` in use for 48 places, and 54 and 53" in text
    assert lines["0.02"][1360]["whole"]["wrong_examples"] == 20171
    assert "in 20,171 examples of the lesson" in text
    assert lines["0.0"][1420]["simple"]["simpler"]["pools"]["option"]["left"] == 50
    places = [
        line["fine"]["places"]
        for some in lines.values()
        for line in some.values()
        if "places" in line["fine"]
    ]
    assert len(places) == 22 and all(one == {"option": 48, "move": 48} for one in places)


def test_the_logs_of_the_earlier_seeds(compare):
    plan = compare.PLANS["earlier"]
    result = compare.counted(LOGS / "earlier", plan)
    # These logs have no rule.
    assert "serves" not in result and "result" not in result
    counts = {
        (rest, task): [cell[part] for part in compare.PARTS]
        for rest, tasks in result["cells"].items()
        for task, cell in tasks.items()
    }
    # The parts: export, fine_only, whole, fine, simple, rounded.
    assert counts == {
        ("0.0", "sudoku"): [6, 6, 1, 6, 0, 1],
        ("0.0", "maze"): [3, 3, 0, 0, 3, 0],
        ("0.02", "sudoku"): [6, 6, 3, 6, 0, 3],
        ("0.02", "maze"): [4, 3, 2, 2, 1, 2],
        ("0.05", "sudoku"): [0, 0, 0, 0, 0, 0],
        ("0.05", "maze"): [4, 4, 3, 2, 2, 3],
        ("0.1", "sudoku"): [0, 0, 0, 0, 0, 0],
        ("0.1", "maze"): [3, 3, 3, 0, 3, 3],
    }
    for tasks in result["cells"].values():
        for task, cell in tasks.items():
            assert cell["failed"] == [] and len(cell["lines"]) == {"sudoku": 6, "maze": 4}[task]
    ends = (LOGS / "earlier" / plan["end"]).read_text().splitlines()
    assert len(ends) == 13 and all(line.endswith(": exit 0") for line in ends[:12])
    for task, jobs in plan["jobs"].items():
        chain = {"sudoku": "writes", "maze": "moves"}[task]
        for rest in plan["rests"]:
            for name in jobs:
                head = (LOGS / "earlier" / f"{task}_{rest}_{name}.log").read_text()
                head = head.splitlines()[0]
                assert head.startswith(
                    f"task {task}, chain {chain}, unit 65536, rest {rest}, tries 1, "
                    "problems 300, "
                )
                assert head.endswith(", device cuda")


def test_the_text_has_the_counts_of_the_earlier_seeds(compare):
    cells = compare.counted(LOGS / "earlier", compare.PLANS["earlier"])["cells"]
    text, raw = text_of(), (FOLDER / "README.md").read_text()
    names = {"sudoku": "Sudoku", "maze": "maze"}
    for rest, tasks in cells.items():
        for task, cell in tasks.items():
            parts = ("whole", "fine", "simple", "rounded", "fine_only", "export")
            row = " | ".join(str(cell[part]) for part in parts)
            assert f"| {rest} | {names[task]} | {len(cell['lines'])} | {row} |\n" in raw
    assert "four shares of resting: 40 trainings, each run one time" in text
    assert sum(len(cell["lines"]) for tasks in cells.values() for cell in tasks.values()) == 40
    # The Sudoku: the trainings with the shares 0.05 and 0.1 stop in their first part.
    sudoku = {rest: list(cells[rest]["sudoku"]["lines"].values()) for rest in cells}
    late = sudoku["0.05"] + sudoku["0.1"]
    assert len(late) == 12
    for line in late:
        assert line["fine"]["stopped"] == "the search" and line["fine"]["stages"] == []
        assert line["export"]["model"] is None
    assert (
        "Each of these 12 trainings stops in its first part, before the first stage: it has "
        "no model."
    ) in text
    first = sudoku["0.0"] + sudoku["0.02"]
    stopped = sum(line["fine"].get("stopped") == "the stage of writes" for line in first)
    assert len(first) == 12 and all(line["export"]["passes"] for line in first)
    assert (
        "With the shares 0.0 and 0.02, each of the 12 trainings is passed. "
        f"{stopped} of them stopped in the last stage."
    ) in text
    # The maze.
    maze = {rest: cells[rest]["maze"] for rest in cells}
    assert maze["0.0"]["whole"] == 0
    assert "the whole numbers of the maze pass in none of its 4 trainings" in text
    lost = {
        (rest, seed): line["fine"]["stopped"]
        for rest in maze
        for seed, line in maze[rest]["lines"].items()
        if not line["export"]["passes"]
    }
    stage = "the stage of can_move, enters"
    assert lost == {("0.0", 30): stage, ("0.1", 32): stage}
    assert (
        "the seed 30 with no resting and the seed 32 with the share 0.1, stopped in the "
        "second of their three stages"
    ) in text
    # The one share with each training of both chains passed.
    full = [
        rest
        for rest, tasks in cells.items()
        if all(cell["export"] == len(cell["lines"]) for cell in tasks.values())
    ]
    assert full == ["0.02"]
    assert "it is the only share with each training of both chains passed" in text
    # The simple models.
    simple = {
        (rest, seed): line["simple"]
        for rest in maze
        for seed, line in maze[rest]["lines"].items()
        if line["simple"] is not None
    }
    tight = [
        key for key, line in maze_lines(maze).items() if line["fine"].get("fits") is False
    ]
    assert sorted(tight) == sorted(simple) and len(simple) == 10
    assert all(one["fits"] and one["inputs"]["wrong"] == 0 for one in simple.values())
    spare = [
        key
        for key, one in simple.items()
        if sum(pool["spare"] for pool in one["simpler"]["pools"].values())
    ]
    passed = [key for key, one in simple.items() if one["passes"]]
    assert (
        f"{len(simple)} models of the maze in fine steps did not fit, and `fine.simpler` made "
        f"each of them fit. Each of the {len(simple)} is right in each input of the check 3, "
        f"also the {len(spare)} with spare neurons."
    ) in text
    count = f"{len(passed)} of the {len(simple)} pass."
    assert f"{count} The tenth, the seed 30 with the share 0.02" in text
    ((key, one),) = [(key, one) for key, one in simple.items() if not one["passes"]]
    assert key == ("0.02", 30)
    wrong = [one[part]["wrong"] for part in ("lesson", "test", "inputs")]
    assert wrong == [0, 0, 0] and one["problems"]["right"] == one["problems"]["problems"] == 300
    assert one["script"]["good"]
    near = {one[part]["nearest"] for part in ("lesson", "test", "inputs")}
    assert len(near) == 1 and round(near.pop(), 2) == 0.07
    assert "one sum comes to 0.07 of the unit from its threshold, and the limit is 0.1" in text
    line = maze["0.02"]["lines"][30]
    assert line["export"] == {"model": "whole", "passes": True}
    assert "The rule gives the model `whole` of this training, which passes." in text
    assert (
        f"The {len(spare)} simple models with spare neurons of the earlier seeds are right in "
        "each input, and 5 of the 8 of the comparison are wrong."
    ) in text


def maze_lines(maze):
    """The lines of the trainings of the maze, by share and seed."""
    return {(rest, seed): line for rest in maze for seed, line in maze[rest]["lines"].items()}


def test_the_text_has_the_runs_of_one_count_alone_at_the_small_size():
    """The small log has the group `three_up` alone as a pair two times: in the runs of the
    Sudoku, and in its runs with each output set to 0 at each rest."""
    lines = (LOGS / "outputs_small.log").read_text().splitlines()
    heads = [number for number, line in enumerate(lines) if line.startswith("sudoku")]
    assert len(heads) == 2 and ":" in lines[heads[0]].split(",")[0]
    assert lines[heads[1]].startswith("sudoku, with each output set to 0 at each rest:")
    found = []
    for begin, end in ((heads[0], heads[1]), (heads[1], len(lines))):
        part = lines[begin:end]
        at = [number for number, line in enumerate(part) if line.startswith("  three_up (")]
        said = next(line for line in part[at[0] :] if line.startswith("    as pairs:"))
        found.append([int(word) for word in re.findall(r"(\d+) with ", said)])
        assert said.startswith("    as pairs: 0 of 300 runs the same (")
        assert "with a number that does not fit into 64 bits" in said and sum(found[-1]) == 300
    (large, other), (large_reset, other_reset) = found
    assert (
        f"Of the runs with `three_up` alone, {large} have a number that does not fit into 64 "
        f"bits and {other} have other neurons. With each output set to 0 at each rest, these "
        f"counts are {large_reset} and {other_reset}."
    ) in text_of()
    assert (large, other) != (large_reset, other_reset)


def test_the_text_has_the_share_of_a_test_that_its_lesson_has():
    """A line of a chain in a log has `test_seen`: the examples of the test whose inputs
    an example of the lesson has."""
    shares = {"writes": [], "moves": []}
    for path in sorted((LOGS / "comparison").glob("*.log")):
        for line in path.read_text().splitlines():
            if line.startswith("{"):
                line = json.loads(line)
                if line.get("chain") in shares and "test_seen" in line:
                    shares[line["chain"]].append(line["test_seen"] / line["test_examples"])
                    answers = (line.get("together") or {}).get("answers")
                    assert answers == (4000 if line["chain"] == "writes" else None)
    assert (len(shares["writes"]), len(shares["moves"])) == (9, 11)
    assert 0.16 < min(shares["writes"]) < max(shares["writes"]) < 0.17
    assert 0.97 < min(shares["moves"]) < max(shares["moves"]) < 0.98
    text = text_of()
    assert (
        "16% to 17% of the examples of a test of the Sudoku have the inputs of an example of "
        "the lesson, and 97% to 98% of those of the maze"
    ) in text
    assert "also reads the answers of 2,000 more puzzles" in text
    heads = {
        path.name.split("_")[0]: path.read_text().splitlines()[1]
        for path in sorted((LOGS / "comparison").glob("*.log"))
    }
    assert "{'random': 200000, 'few': 100000}" in heads["sudoku"]
    assert "lesson 2000" in heads["sudoku"] and "together 2000" in heads["sudoku"]
    assert heads["maze"].startswith("small size, random 300000, ")
    assert "lesson 2000" in heads["maze"]
    assert (
        "For the Sudoku they are 200,000 random states, 100,000 states with few candidates "
        "and 1,024 made states. For the maze they are the states of the ways of its 2,000 "
        "mazes and 300,000 random states."
    ) in text


def test_the_root_text_has_the_counts_of_the_comparison(compare):
    plan = compare.PLANS["comparison"]
    cells = compare.counted(LOGS / "comparison", plan)["cells"]
    text = " ".join((FOLDER.parents[1] / "README.md").read_text().split())
    sudoku = {rest: cells[rest]["sudoku"] for rest in cells}
    maze = {rest: cells[rest]["maze"] for rest in cells}
    need = plan["need"]
    assert (
        f"a share serves both chains if {need['sudoku']} of the 12 trainings of the Sudoku and "
        f"{need['maze']} of the 12 of the maze give a model that passes each check. The share "
        f"0.02 serves both, with {sudoku['0.02']['export']} and {maze['0.02']['export']}: the "
        "maze is at the limit of the rule. With no resting the counts are "
        f"{sudoku['0.0']['export']} and {maze['0.0']['export']}. The whole numbers of the same "
        f"trainings alone pass in {sudoku['0.02']['whole']} and {maze['0.02']['whole']} "
        f"trainings with the share 0.02, and in {sudoku['0.0']['whole']} and "
        f"{maze['0.0']['whole']} with no resting"
    ) in text
    assert maze["0.02"]["export"] == need["maze"]
    lines = [line for rest in sudoku for line in sudoku[rest]["lines"].values()]
    stopped = [line for line in lines if line["fine"].get("stopped") == "the stage of writes"]
    good = sum(
        line["rounded"]["problems"]["right"] == 300
        and line["rounded"]["script"]["good"]
        and line["rounded"]["dense"]["good"]
        for line in stopped
    )
    assert (
        f"For the Sudoku, {len(stopped)} of the {len(lines)} trainings gave no whole numbers"
    ) in text
    assert f"{good} of these {len(stopped)} controls are right in each puzzle" in text
    assert all(line["rounded"]["lesson"]["wrong"] > 150_000 for line in stopped)
    more = sum(maze[rest]["export"] - maze[rest]["whole"] for rest in maze)
    assert f"For the maze, the fine steps add {more} passed trainings" in text
    simple = simple_models(compare)
    fit = [one for one in simple.values() if one["fits"]]
    wrong = [one for one in fit if one["inputs"]["wrong"]]
    assert (
        f"It made {len(fit)} of {len(simple)} such models fit. {len(wrong)} of the {len(fit)} "
        "were then wrong for the inputs with no position of the search"
    ) in text


def simple_models(compare):
    """The simple models of the maze of the comparison, by share and seed."""
    cells = compare.counted(LOGS / "comparison", compare.PLANS["comparison"])["cells"]
    return {
        (rest, seed): line["simple"]
        for rest in cells
        for seed, line in cells[rest]["maze"]["lines"].items()
        if line["simple"] is not None
    }


def test_the_text_has_the_counts_of_the_simple_models(compare):
    text = text_of()
    simple = simple_models(compare)
    made = [sum(rest == share for rest, _ in simple) for share in ("0.0", "0.02")]
    fits = {key: one for key, one in simple.items() if one["fits"]}
    passes = {key: one for key, one in fits.items() if one["passes"]}
    assert (
        f"{sum(made)} models of the maze in fine steps did not fit: {made[0]} with no resting "
        f"and {made[1]} with the share 0.02. `fine.simpler` made {len(fits)} of them fit."
    ) in text
    assert f"{len(passes)} of them pass each check. The {len(fits) - len(passes)} others" in text
    # Each simple model that fits gives the outputs of its model `fine` in its lesson, and is
    # right in each example of its lesson and of its test.
    for one in fits.values():
        assert one["simpler"]["outputs"] == 0 and one["simpler"]["change"] == 0
        assert one["lesson"]["wrong"] == one["test"]["wrong"] == 0
    wrong = {key: one for key, one in fits.items() if not one["passes"]}
    assert sorted(wrong) == [("0.0", seed) for seed in (1280, 1320, 1340, 1360, 1400)]
    assert {one["inputs"]["wrong"] for one in wrong.values()} == {3072, 4096}
    assert {one["inputs"]["examples"] for one in fits.values()} == {53248}
    assert all(one["inputs"]["wrong"] == 0 for one in passes.values())
    assert "are wrong in 3,072 or 4,096 of the 53,248 inputs of the check 3" in text
    failed = "OverflowError: A number of the run does not fit into 64 bits."
    runs = [one["script"].get("failed") == failed for one in wrong.values()]
    assert sum(runs) == 4 and "For 4 of them a number of a run does not fit into 64 bits" in text
    (fifth,) = [one for one in wrong.values() if "failed" not in one["script"]]
    assert fifth["problems"]["right"] == 300 and fifth["script"]["ways"] == 185
    assert fifth["script"]["mazes"] == 200
    assert "finds a way in 185 of the 200 mazes of the check 5" in text
    # The neurons that each change takes.
    spare = {key: one["simpler"]["pools"]["option"]["spare"] for key, one in fits.items()}
    assert all(one["simpler"]["pools"]["move"]["spare"] == 0 for one in simple.values())
    none = [key for key in fits if spare[key] == 0]
    some = [key for key in fits if spare[key] > 0]
    assert all(key in passes for key in none) and set(wrong) <= set(some)
    assert (
        f"The {len(none)} simple models with no spare neuron pass. Of the {len(some)} with spare "
        f"neurons, {sum(key in passes for key in some)} pass."
    ) in text
    weak = {
        key: sum(pool["weak"] for pool in one["simpler"]["pools"].values())
        for key, one in simple.items()
    }
    took = sorted(key for key, count in weak.items() if count)
    assert took == [("0.0", 1420), ("0.02", 1200), ("0.02", 1360)]
    assert [key in fits for key in took] == [False, True, False] and ("0.02", 1200) in passes
    assert "The change 3 took neurons out of 3 models. Two of them still do not fit." in text
    cells = compare.counted(LOGS / "comparison", compare.PLANS["comparison"])["cells"]
    line = cells["0.02"]["maze"]["lines"][1200]
    assert line["export"]["model"] == "whole" and line["fine_only"] == {
        "model": "simple",
        "passes": True,
    }
    assert cells["0.02"]["maze"]["fine_only"] == 9
    assert "it changes the count of the fine steps only, from 8 to 9" in text


def test_the_script_of_the_inputs_takes_a_folder_with_the_sign_of_an_argument(
    outside, tmp_path, monkeypatch, capsys
):
    """A log with no line has no simple model: the script prints its head and no seed."""
    logs = tmp_path / "run=2"
    logs.mkdir()
    (logs / "maze_0.02_c.log").write_text("")
    monkeypatch.setattr("sys.argv", ["outside.py", "share=0.02", f"logs={logs}"])
    outside.main()
    assert capsys.readouterr().out == "share 0.02, seeds [], unit 65536, device cpu\n"
    monkeypatch.setattr("sys.argv", ["outside.py", "share=0.02", f"logs={logs}", "seeds=7"])
    with pytest.raises(SystemExit, match="no simple model that fits for a seed"):
        outside.main()
    monkeypatch.setattr("sys.argv", ["outside.py", "folder=some"])
    with pytest.raises(SystemExit, match="no argument `folder`"):
        outside.main()


def test_the_logs_of_the_inputs_outside_a_lesson(compare):
    text = text_of()
    simple = simple_models(compare)
    found = {}
    for share in ("0.0", "0.02"):
        texts = (LOGS / f"outside_{share}.log").read_text().splitlines()
        lines = [json.loads(line) for line in texts[1:]]
        fits = sorted(seed for (rest, seed), one in simple.items() if rest == share and one["fits"])
        assert texts[0] == f"share {share}, seeds {fits}, unit 65536, device cpu"
        assert [line["seed"] for line in lines] == fits
        found |= {(share, line["seed"]): line for line in lines}
    assert len(found) == 13 and "runs each of the 13 models on each input of the chain" in text
    for key, line in found.items():
        # The numbers of `fine.simpler` are those of the training, and the inputs with
        # another output are the wrong inputs of the check of each input.
        assert line["pools"] == simple[key]["simpler"]["pools"] and line["inputs"] == 53248
        assert line["simple"]["inputs"] == simple[key]["inputs"]["wrong"]
        assert line["simple"]["no_position"] == line["simple"]["inputs"]
        assert line["silent"] == {"inputs": 0, "no_position": 0}
        assert line["lesson"]["no_position"] == 0
        assert line["lesson"]["examples"] == simple[key]["lesson"]["examples"]
        assert 45_500 <= line["lesson"]["different"] <= 46_500
    assert sum(line["simple"]["inputs"] > 0 for line in found.values()) == 5
    assert "a lesson has about 46,000 different inputs of the 53,248" in text
    assert "differs from the model `fine` in no input, for each of the 13" in text


@pytest.fixture(scope="module")
def outside():
    spec = importlib.util.spec_from_file_location("fine_unit_outside", FOLDER / "outside.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_counts_the_inputs_with_another_move(outside, monkeypatch):
    from bdh_sudoku.backtracking import fine, inner
    from test_fine import chain_of

    model, size = fine.hand_model("small"), inner.SMALL_SIZES
    layout, _, tables = chain_of(model, "maze", inner.ANSWER_MAZE[0])
    # 12 more options, each with the search in one cell, and one that is on for each input:
    # it has a weight for the threshold only. One more move reads this option, and one
    # reads the 12. With a position, the option is the sum of the 12. With no position it
    # is on, and the 12 are off.
    assert tables["option"].shape == (96, 25) and not tables["option"][48:].any()
    tables["option"][48 + np.arange(12), np.arange(12)] = 1
    tables["option"][60, 24] = 1
    tables["move"][70, 60] = 1
    tables["move"][71, 48:60] = 1
    # A third move reads the option with half a unit: its sum is at the threshold.
    tables["move"][72, 60] = 0.5
    # A lesson with each input that has a position, and with none that has no position.
    every = outside.script().maze_inputs(size)
    count = len(every["here"])
    placed = every["here"].any(axis=1)
    roles = {
        name: value[placed] if len(value) == count else value for name, value in every.items()
    }
    seeds = []
    monkeypatch.setattr(
        inner, "_maze_lesson", lambda *some: seeds.append(some[-1]) or {"roles": roles}
    )
    wide = fine.stepped(layout, tables, outside.UNIT, outside.PAIRS)
    lesson = inner.examples(layout, roles)[0]
    said = fine.simpler(layout, wide, outside.UNIT, lesson, outside.PAIRS, "cpu", 0.1)[1]
    assert said["pools"]["option"]["spare"] == 1 and said["outputs"] == 0
    calls, real = [], fine.simpler
    monkeypatch.setattr(fine, "simpler", lambda *some: calls.append(some[2:]) or real(*some))
    line = outside.outside(layout, size, tables, 7, "cpu", said)
    assert seeds == [7 + outside.PLUS]
    # The call of `fine.simpler` is that of the script of the trainings.
    (call,) = calls
    assert call[0] == 65536 and call[2:] == (("move",), "cpu", outside.script().NEAR)
    assert call[1] is not None and outside.script().NEAR == 0.1
    assert line["seed"] == 7 and line["pools"] == said["pools"] and line["inputs"] == 13 * 4096
    assert line["lesson"] == {"examples": 12 * 4096, "no_position": 0, "different": 12 * 4096}
    # The move of the new option is on for each input, and off after the change for the
    # inputs with no position.
    assert line["simple"] == {"inputs": 4096, "no_position": 4096}
    assert line["silent"] == {"inputs": 0, "no_position": 0}
    first = outside.moves_of(layout, wide, {"here": every["here"], "free": every["free"]}, "cpu")
    assert first.shape == (13 * 4096, 96) and first[:, 70].all() and first[:, 72].all()
    assert np.array_equal(first[:, 71], placed)
    # Other numbers of `fine.simpler` in the log: the lesson or the copy is another one.
    other = {**said, "outputs": 1}
    with pytest.raises(SystemExit, match="the log has other numbers of `fine.simpler`"):
        outside.outside(layout, size, tables, 7, "cpu", other)
    # A count of the silent neurons that is not that of `fine.simpler`.
    pools = {name: dict(pool) for name, pool in said["pools"].items()}
    pools["move"]["silent"] += 1
    monkeypatch.setattr(fine, "simpler", lambda *some: (real(*some)[0], said | {"pools": pools}))
    with pytest.raises(SystemExit, match="`fine.simpler` has other silent neurons"):
        outside.outside(layout, size, tables, 7, "cpu", said | {"pools": pools})
    monkeypatch.setattr(fine, "simpler", real)
    # The second change can make each input weight of a neuron 0. Such a neuron is not
    # silent. The first option has a large output with the search in the cell 0, and the
    # second one has the output 1 there: it is spare. A move reads the second one with
    # half a unit, and it is on there. Its new weight for the first option is a sixth of
    # a step, which is rounded to 0: the move is off for each input after the change.
    _, _, tables = chain_of(model, "maze", inner.ANSWER_MAZE[0])
    tables["option"][48, 0], tables["option"][49, 0] = 3 * outside.UNIT, 1
    tables["move"][70, 49], tables["move"][71, 48] = 0.5, 1
    wide = fine.stepped(layout, tables, outside.UNIT, outside.PAIRS)
    result, said = fine.simpler(layout, wide, outside.UNIT, lesson, outside.PAIRS, "cpu", 0.1)
    assert wide["move"][70].any() and not result["move"][70].any()
    assert said["pools"]["option"]["spare"] == 1 and said["outputs"] == 4096
    assert [pool["silent"] for pool in said["pools"].values()] == [0, 0]
    # The four new neurons have an output in an example of the lesson, and a neuron with
    # no input weight has none.
    masks = outside.silent_of(layout, wide, lesson, "cpu")
    assert sorted(masks) == ["move", "option"]
    # The same from a lesson in many pieces: a neuron is silent if it is so in each piece.
    whole = outside.PIECE
    assert len(lesson["here"]) < whole
    monkeypatch.setattr(outside, "PIECE", 1000)
    pieces = outside.silent_of(layout, wide, lesson, "cpu")
    assert all(np.array_equal(pieces[name], masks[name]) for name in masks)
    monkeypatch.setattr(outside, "PIECE", whole)
    assert not masks["option"][[48, 49]].any() and not masks["move"][[70, 71]].any()
    assert masks["option"][50:].all() and masks["move"][72:].all()
    line = outside.outside(layout, size, tables, 7, "cpu", said)
    assert line["silent"] == {"inputs": 0, "no_position": 0}
    assert line["simple"] == {"inputs": 4096, "no_position": 0}
    # The simple models that fit, from a log.
    said = outside.logged(LOGS / "comparison" / "maze_0.0_c.log")
    assert sorted(said) == [1200, 1220, 1260, 1280, 1320, 1340, 1360, 1400]
    assert said[1280]["pools"]["option"]["spare"] == 18


@pytest.fixture(scope="module")
def full():
    spec = importlib.util.spec_from_file_location("fine_unit_full", FOLDER / "full.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAZE_HEAD = "task maze, chain moves, unit 65536, rest 0.02, tries 1, problems 300, compare 200"
SUDOKU_HEAD = "task sudoku, chain writes, unit 65536, rest {}, tries 1, problems 300, compare 500"
WRAPPER = "no stop check: options (('excite', False), ('give_up', 0.0))"


def training_line(seed, good, model="whole"):
    """Return a made-up line of a training: each model passes, or none."""
    part = {"passes": good}
    line = {"seed": seed, "training": seed, "whole": {"exact": good} | part}
    line |= {"fine": {"stopped": None} | part, "rounded": part, "simple": None}
    return line | {"export": {"model": model if good else None} | part, "fine_only": part}


def log_text(head, seed, good):
    hand = {"seed": seed, "model": "hand", "passes": True}
    return "\n".join([head, json.dumps(hand), json.dumps(training_line(seed, good))]) + "\n"


def made_up_maze(full, folder, good=lambda seed: True, small=lambda seed: True):
    """Write made-up logs of the maze of the full size, and a log of the small size next
    to them. Return the function that counts them."""
    folder.mkdir(parents=True)
    ends = []
    for seed in full.MAZE_SEEDS:
        text = log_text(f"{MAZE_HEAD}, size full, device cuda", seed, good(seed))
        (folder / f"maze_full_0.02_{seed}.log").write_text(text)
        text = f"seed {seed}: exit 0, passed at 16 by 16 and at the small size: 1 1, 5 s"
        ends.append(f"{text}, 2027-01-02T08:40:11Z")
    (folder / "maze.end").write_text("\n".join(ends) + "\nSat Jan  2 09:00:00 UTC 2027\n")
    before = [f"{MAZE_HEAD}, device cuda"]
    before += [json.dumps(training_line(seed, small(seed))) for seed in full.MAZE_SEEDS]
    (folder / "small.log").write_text("\n".join(before) + "\n")
    return lambda: full.maze(folder, folder / "small.log")


def test_the_counter_of_the_full_size_follows_the_rule_of_the_maze(full, tmp_path):
    assert full.MAZE_SEEDS == tuple(range(1200, 1440, 20)) and full.NEED["maze"] == 9
    result = made_up_maze(full, tmp_path / "all")()
    assert result["passed"] == 12 and result["serves"]
    assert all(one["passed"] and one["reason"] is None for one in result["seeds"].values())
    assert all(result["parts"][part] == list(full.MAZE_SEEDS) for part in ("export", "whole"))
    assert result["parts"]["simple"] == [] and result["parts"] == result["small_parts"]
    # 9 passed seeds serve, and 8 do not. A seed needs its model at both sizes.
    for large, small, count in (
        ({1200, 1220, 1240}, set(), 9),
        ({1200, 1220}, {1240}, 9),
        (set(), {1200, 1220, 1240}, 9),
        ({1200, 1220, 1240}, {1240, 1260}, 8),
        ({1200, 1220, 1240, 1260}, set(), 8),
        (set(full.MAZE_SEEDS), set(), 0),
    ):
        name = f"case_{len(large)}_{len(small)}"
        result = made_up_maze(
            full, tmp_path / name, lambda seed: seed not in large, lambda seed: seed not in small
        )()
        assert result["passed"] == count and result["serves"] == (count >= 9)
        for seed, one in result["seeds"].items():
            assert one["large"] == (seed not in large) and one["small"] == (seed not in small)
            assert one["passed"] == (seed not in large | small)
            assert one["model"] == (None if seed in large else "whole")
        assert result["parts"]["fine"] == [s for s in full.MAZE_SEEDS if s not in large]
        assert result["small_parts"]["fine"] == [s for s in full.MAZE_SEEDS if s not in small]
    # A seed with no line of the small size, or with two of them, is not passed.
    count = made_up_maze(full, tmp_path / "small")
    log = tmp_path / "small" / "small.log"
    lines = log.read_text().splitlines()
    log.write_text("\n".join([*lines[:1], *lines[2:], lines[2]]) + "\n")
    result = count()
    assert result["passed"] == 10
    assert [seed for seed, one in result["seeds"].items() if not one["small"]] == [1200, 1220]
    assert result["small_parts"]["whole"] == list(full.MAZE_SEEDS[2:])


def test_a_seed_of_the_full_size_with_a_failed_job_is_not_passed(full, tmp_path):
    count = made_up_maze(full, tmp_path / "logs")
    folder = tmp_path / "logs"
    end = folder / "maze.end"
    ends = end.read_text().splitlines()
    good = log_text(f"{MAZE_HEAD}, size full, device cuda", 1300, True)

    def log(seed):
        return folder / f"maze_full_0.02_{seed}.log"

    # The statuses: another status, two statuses, and no status.
    ends[0] = ends[0].replace("exit 0", "exit 3")
    ends.append(ends[1])
    del ends[2]
    end.write_text("\n".join(ends) + "\n")
    # The logs: none, the head of another task, share or size, a stop check of another
    # share, a line of another seed, and no line or two lines of a training.
    log(1260).unlink()
    log(1280).write_text(log(1280).read_text().replace("task maze", "task sudoku"))
    log(1300).write_text(good.replace("rest 0.02", "rest 0.0"))
    log(1320).write_text(log(1320).read_text().replace(", size full", ""))
    log(1340).write_text(log(1340).read_text().replace(", device", ", give_up 0.5, device"))
    log(1360).write_text(log(1360).read_text() + json.dumps({"seed": 1380, "kept": "a"}) + "\n")
    lines = log(1380).read_text().splitlines()
    log(1380).write_text("\n".join(lines[:2]) + "\n")
    log(1400).write_text("\n".join([*lines, lines[2].replace("1380", "1400")]) + "\n")
    result = count()
    reasons = {seed: one["reason"] for seed, one in result["seeds"].items()}
    heads = {
        1280: MAZE_HEAD.replace("maze", "sudoku", 1),
        1300: MAZE_HEAD.replace("0.02", "0.0"),
        1320: f"{MAZE_HEAD}, device cuda",
    }
    for seed, head in heads.items():
        assert reasons.pop(seed) == f"the head of its log is: {head}, size full, device cuda"[:114]
    assert reasons == {
        1200: "its statuses are ['3']",
        1220: "its statuses are ['0', '0']",
        1240: "its statuses are []",
        1260: "it has no log",
        1340: "its log does not say what its stop check is",
        1360: "its log has a line of another seed",
        1380: "its log has not exactly one line of a training",
        1400: "its log has a line of another seed",
        1420: None,
    }
    assert result["passed"] == 1 and not result["serves"]
    failed = [one for one in result["seeds"].values() if one["reason"]]
    assert len(failed) == 11
    assert all(one["line"] is None and not one["large"] for one in failed)
    # Two lines of a training of the seed of the log.
    log(1400).write_text("\n".join([*lines, lines[2]]).replace("1380", "1400") + "\n")
    assert count()["seeds"][1400]["reason"] == "its log has not exactly one line of a training"
    # A log of the maze with no stop check, in one of the two ways.
    passed = log(1420).read_text()
    for text in (passed.replace(", device", ", give_up 0.0, device"), f"{WRAPPER}\n{passed}"):
        log(1420).write_text(text)
        result = count()
        assert result["seeds"][1420]["reason"] == "its log has no stop check"
        assert result["passed"] == 0
    log(1420).write_text(passed)
    assert count()["passed"] == 1
    assert full.ends(end)[1220] == ["0", "0"] and 1240 not in full.ends(end)
    assert full.ends(folder / "no.end") == {}


def made_up_sudoku(folder, rest, head, good, ran=(400, 401, 402, 403), first=None):
    """Write made-up logs of a set of the Sudoku of the full size. `head` is the text of
    the head of a log after its share of resting, and `first` a line before the head."""
    folder.mkdir(parents=True)
    ends = []
    for seed in ran:
        text = log_text(SUDOKU_HEAD.format(rest) + head, seed, good(seed))
        text = text if first is None else f"{first}\n{text}"
        (folder / f"sudoku_full_{rest}_{seed}.log").write_text(text)
        ends.append(f"seed {seed}: exit 0, passed {int(good(seed))}, 2027-01-01T12:49:33Z")
    if len(ran) < 4:
        ends.append("stopped: 2 seeds are not passed")
    (folder / "sudoku.end").write_text("\n".join(ends) + "\nFri Jan  1 20:46:15 UTC 2027\n")


def test_the_counter_of_the_full_size_follows_the_rule_of_the_sudoku(full, tmp_path):
    assert full.SUDOKU_SEEDS == (400, 401, 402, 403) and full.NEED["sudoku"] == 3
    assert full.SETS == {
        "sudoku_stop_0.02": ("0.02", True),
        "sudoku_stop_0.00155": ("0.00155", True),
        "sudoku_0.00155": ("0.00155", False),
        "sudoku_0.02": ("0.02", False),
    }
    plain, off = ", size full, device cuda", ", size full, give_up 0.0, device cuda"
    # 3 passed seeds of 4 serve, and 2 do not.
    for number, bad in enumerate(((), (401,), (400, 403), (400, 401, 402, 403))):
        folder = tmp_path / f"passed_{number}"
        made_up_sudoku(folder, "0.02", off, lambda seed: seed not in bad)
        result = full.sudoku(folder, "sudoku_0.02")
        assert (result["rest"], result["stop"], result["ran"]) == ("0.02", False, 4)
        assert result["passed"] == 4 - len(bad) and result["serves"] == (len(bad) < 2)
        for seed, one in result["seeds"].items():
            assert one["passed"] == (seed not in bad) and one["reason"] is None
            assert one["model"] == (None if seed in bad else "whole") and one["stopped"] is None
    # A seed that did not run is not passed: the launch script stops after the second
    # seed that is not passed.
    made_up_sudoku(tmp_path / "two", "0.00155", plain, lambda seed: False, ran=(400, 401))
    result = full.sudoku(tmp_path / "two", "sudoku_stop_0.00155")
    assert (result["ran"], result["passed"], result["serves"]) == (2, 0, False)
    assert list(result["seeds"]) == [400, 401]
    made_up_sudoku(tmp_path / "half", "0.02", plain, lambda seed: True, ran=(400, 401))
    result = full.sudoku(tmp_path / "half", "sudoku_stop_0.02")
    assert (result["ran"], result["passed"], result["serves"]) == (2, 2, False)
    # A log says in one of two ways that its chain has no stop check.
    made_up_sudoku(tmp_path / "wrapper", "0.02", plain, lambda seed: True, first=WRAPPER)
    assert full.sudoku(tmp_path / "wrapper", "sudoku_0.02")["passed"] == 4
    # A set with the stop check takes no log with none, and the other way round.
    for folder, name, reason in (
        ("wrapper", "sudoku_stop_0.02", "its log has no stop check"),
        ("passed_0", "sudoku_stop_0.02", "its log has no stop check"),
        ("half", "sudoku_0.02", "its log has a stop check"),
    ):
        result = full.sudoku(tmp_path / folder, name)
        assert result["passed"] == 0 and not result["serves"]
        assert all(one["reason"] == reason for one in result["seeds"].values())
    # The share of the set is in the head of its logs and in their names.
    result = full.sudoku(tmp_path / "two", "sudoku_stop_0.02")
    assert all(one["reason"] == "it has no log" for one in result["seeds"].values())
    shutil.copytree(tmp_path / "two", tmp_path / "named")
    for seed in (400, 401):
        old = tmp_path / "named" / f"sudoku_full_0.00155_{seed}.log"
        old.rename(tmp_path / "named" / f"sudoku_full_0.02_{seed}.log")
    result = full.sudoku(tmp_path / "named", "sudoku_stop_0.02")
    head = f"the head of its log is: {SUDOKU_HEAD.format('0.00155')}"
    assert all(one["reason"].startswith(head) for one in result["seeds"].values())
    # A log that does not say what its stop check is, is of no set: a head with another
    # share, a line of a wrapper with no share 0, and a head with a share and such a line.
    for number, (head, first) in enumerate(
        (
            (", size full, give_up 0.5, device cuda", None),
            (", size full, give_up 0.5, device cuda", WRAPPER),
            (plain, "no stop check: options (('excite', False),)"),
            (plain, WRAPPER.replace("0.0", "0.5")),
            (off, WRAPPER),
        )
    ):
        folder = tmp_path / f"other_{number}"
        made_up_sudoku(folder, "0.02", head, lambda seed: True, first=first)
        for name in ("sudoku_0.02", "sudoku_stop_0.02"):
            result = full.sudoku(folder, name)
            assert result["passed"] == 0 and result["ran"] == 4
            assert all(
                one["reason"] == "its log does not say what its stop check is"
                for one in result["seeds"].values()
            )


def test_the_counter_of_the_full_size_counts_a_set_with_parts_missing(full, tmp_path):
    """A model whose checks failed with an error, and the notes of a job that was stopped
    in the middle of a line: the script counts each seed, and it says what is not there."""
    folder = tmp_path / "sudoku_0.02"
    made_up_sudoku(folder, "0.02", ", size full, give_up 0.0, device cuda", lambda seed: True)
    rows = [(250, "grow", 900), (71_750, "grow", 7), (72_000, "grow", 100), (120_000, "calm", 0)]
    whole = notes_text(rows, {"chain": "writes", "examples": 1005})
    for seed in (400, 401):
        (folder / f"notes_{seed}.txt").write_text(whole)
    # The seed 400: the checks of `fine` failed after the check of the places.
    log = folder / "sudoku_full_0.02_400.log"
    head, hand, line = log.read_text().splitlines()
    line = json.loads(line)
    line["fine"] = {"fits": True, "failed": "OverflowError: a sum", "passes": False}
    line["rounded"] = {"fits": True, "passes": False}
    log.write_text("\n".join([head, hand, json.dumps(line)]) + "\n")
    # The seed 401: the control has an error and no check of the places.
    other = folder / "sudoku_full_0.02_401.log"
    texts = other.read_text().splitlines()
    second = json.loads(texts[2])
    second["rounded"] = {"failed": "ValueError: a weight", "passes": False}
    other.write_text("\n".join([*texts[:2], json.dumps(second)]) + "\n")
    # The seed 402: the job failed, and its notes end in the middle of a line.
    end = folder / "sudoku.end"
    end.write_text(end.read_text().replace("seed 402: exit 0", "seed 402: exit 137"))
    broken = notes_text(rows[:2]) + whole.splitlines()[2][:40]
    (folder / "notes_402.txt").write_text(broken)
    assert full.checks(folder / "notes_402.txt") == (
        [(250, "grow", 900, 1.5), (71_750, "grow", 7, 1.5)],
        None,
    )
    # A line that is JSON and no note ends the notes too.
    (tmp_path / "list.txt").write_text(notes_text(rows[:1]) + "[1, 2]\n" + whole)
    assert full.checks(tmp_path / "list.txt") == ([(250, "grow", 900, 1.5)], None)
    result = full.sudoku(folder, "sudoku_0.02")
    assert (result["ran"], result["passed"], result["serves"]) == (4, 3, True)
    seeds = result["seeds"]
    assert seeds[402]["reason"] == "its statuses are ['137']" and "examples" not in seeds[402]
    assert seeds[400]["examples"] == seeds[401]["examples"] == 1005 and "examples" not in seeds[403]
    first = full.sudoku_row(400, seeds[400])
    assert "; fine: fits True, passes False, its checks failed: OverflowError: a sum" in first[0]
    assert "; rounded: fits True, passes False" in first[0] and "largest error" not in first[0]
    assert len(first) == 4 and "the stop check at the step 72000: 100 of 1005" in first[1]
    text = "; rounded: fits None, passes False, its checks failed: ValueError: a weight"
    assert full.sudoku_row(401, seeds[401])[0].endswith(text)
    assert full.sudoku_row(402, seeds[402]) == [
        "    402: not passed: its statuses are ['137']",
        full.NO_NOTES,
    ]
    assert full.sudoku_row(403, seeds[403])[1:] == [full.NO_NOTES]
    assert "its notes have no facts of a training" in full.NO_NOTES
    # A second run of the set: the log of the seed 400 is the same, the log of the seed
    # 401 ends in the middle of its last line, and the notes of the seed 400 have another
    # count in one of their 4 checks.
    again = tmp_path / "again" / "sudoku_0.02_trained"
    again.mkdir(parents=True)
    (again / log.name).write_text(log.read_text())
    (again / other.name).write_text(other.read_text()[:-40])
    assert full.read(again / other.name)[1] == full.read(other)[1][:1]
    assert len(full.read(again / other.name)[0]) == 2
    assert full.again(tmp_path, "sudoku_0.02_trained") == {log.name: True, other.name: False}
    assert whole.count('"mistakes": 7}') == 1
    (again / "notes_400.txt").write_text(whole.replace('"mistakes": 7}', '"mistakes": 8}'))
    # The script itself, with the folder of these logs.
    done = subprocess.run(
        [sys.executable, str(FOLDER / "full.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines[0].startswith("sudoku_0.02, share 0.02, no stop check: 3 of 4 seeds passed")
    assert lines.count(full.NO_NOTES) == 2 and first[0] in lines
    assert "    402: not passed: its statuses are ['137']" in lines
    assert lines[-3:] == [
        "again, sudoku_0.02_trained: 1 of 2 logs have the lines of the first run",
        f"    {other.name}: other lines",
        "    notes_400.txt: the training of the first run has 4 checks, this one 4: 3 the same",
    ]
    # A log with the same number of lines and another number: the script names the part.
    (again / other.name).write_text(other.read_text().replace('"passes": true', '"passes": 1', 1))
    done = subprocess.run(
        [sys.executable, str(FOLDER / "full.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    place = full.differ(other, again / other.name)
    assert len(place) == 1 and place[0].endswith("passes")
    assert done.stdout.splitlines()[-2] == f"    {other.name}: other lines: {place[0]}"


def notes_text(rows, fact=None, seed=400):
    """Return the text of made-up notes of a seed: a line for each check (its step, part
    and wrong examples), and the line of the facts of the training."""
    lines = []
    for step, part, wrong in rows:
        state = {"step": step, "part": part, "loss": 1.5}
        state |= {} if wrong is None else {"mistakes": wrong}
        lines.append({"seed": seed, "time": "03:44:28", "state": state})
    lines += [] if fact is None else [{"seed": seed, "fact": fact}]
    return "".join(json.dumps(line) + "\n" for line in lines)


def test_the_counter_of_the_full_size_reads_the_checks_of_the_notes(full, tmp_path):
    assert (full.STOP, full.GIVE_UP) == (72_000, 0.1)
    notes = tmp_path / "notes_400.txt"
    # A training to its end: 1,005 examples, so the limit is 100 wrong examples.
    rows = [(250, "grow", 900), (500, "grow", 101), (750, "grow", 100), (1000, "grow", 0)]
    rows += [(71_750, "grow", 7), (72_000, "grow", 100), (72_250, "grow", 0)]
    rows += [(120_000, "calm", 0), (122_000, "harden", 300), (127_000, "round", 0)]
    fact = {"chain": "writes", "examples": 1005}
    # The lines after the facts are those of the next chains of the seed.
    more = notes_text([(250, "grow", 1005), (72_000, "grow", 1005)], {"examples": 50})
    notes.write_text(notes_text(rows, fact) + more)
    found, first = full.checks(notes)
    assert first == fact and [row[:3] for row in found] == rows
    assert all(row[3] == 1.5 for row in found)
    series = full.series(notes)
    assert series == {
        "examples": 1005,
        "limit": 100,
        "at_check": 100,
        "would_stop": False,
        "before": 5,
        "above": 2,
        "right": 1,
        "lowest": 0,
        "highest": 900,
        "grow": 7,
        "grow_right": 2,
        "grow_lowest": 0,
        "last": rows[-3:],
    }
    # One wrong example more at the step of the stop check is above the limit.
    rows[5] = (72_000, "grow", 101)
    notes.write_text(notes_text(rows, fact))
    series = full.series(notes)
    assert (series["at_check"], series["would_stop"]) == (101, True)
    # A check with no count, as the first line of a part, is no check of the series.
    notes.write_text(notes_text([(0, "grow", None), *rows], fact))
    assert full.series(notes) == series
    # A training that stopped at the stop check: the count is in its facts, and the notes
    # end before that step.
    stopped = {"examples": 1005, "stopped": "the search", "mistakes": 350}
    notes.write_text(notes_text(rows[:5], stopped))
    series = full.series(notes)
    assert (series["at_check"], series["would_stop"], series["before"]) == (350, True, 5)
    assert (series["grow"], series["grow_right"], series["last"]) == (5, 1, rows[2:5])
    # A training that stopped in another place has no count of the stop check.
    notes.write_text(notes_text(rows[:5], stopped | {"stopped": "the stage of writes"}))
    series = full.series(notes)
    assert series["at_check"] is None and series["would_stop"] is None
    # No notes, notes with no facts, and facts with no examples: no numbers.
    assert full.series(tmp_path / "none.txt") == {}
    notes.write_text(notes_text(rows))
    assert full.series(notes) == {} and full.checks(notes) == (full.checks(notes)[0], None)
    notes.write_text(notes_text(rows, {"chain": "writes"}))
    assert full.series(notes) == {}


def test_the_counter_of_the_full_size_compares_two_trainings_of_a_seed(full, tmp_path):
    rows = [(250, "grow", 900), (500, "grow", 101), (71_750, "grow", 7)]
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_text(notes_text(rows, {"examples": 1005, "stopped": "the search"}))
    later = [(72_000, "grow", 120), (120_000, "calm", 0)]
    second.write_text(notes_text(rows + later, {"examples": 1005}))
    assert full.twins(first, second) == (3, 3, 3)
    # Each check of the two notes, and the checks before another step.
    assert full.twins(first, second, None) == (3, 5, 3)
    assert full.twins(second, second, None) == (5, 5, 5)
    assert full.twins(first, second, 500) == (1, 1, 1)
    # Another count, another part, and another loss of a check.
    for old, new in (
        ('"mistakes": 101', '"mistakes": 102'),
        ('"grow", "loss": 1.5, "mistakes": 7', '"calm", "loss": 1.5, "mistakes": 7'),
        ('"loss": 1.5, "mistakes": 900', '"loss": 1.25, "mistakes": 900'),
    ):
        assert second.read_text().count(old) == 1
        other = tmp_path / "other.txt"
        other.write_text(second.read_text().replace(old, new))
        assert full.twins(first, other) == (3, 3, 2)
    # A check less in one of the two notes: the checks are compared one after the other.
    second.write_text(notes_text(rows[1:] + later, {"examples": 1005}))
    assert full.twins(first, second) == (3, 2, 0)
    assert full.twins(first, tmp_path / "none.txt") == (3, 0, 0)
    assert full.TWINS == {
        "sudoku_0.00155": "sudoku_stop_0.00155",
        "sudoku_0.02": "sudoku_stop_0.02",
    }


def test_two_logs_of_a_seed_have_the_same_lines(full, tmp_path):
    hand = {"seed": 400, "model": "hand", "summary": "300 problems", "passes": True}
    training = training_line(400, True) | {"fine": {"passes": True, "seconds": 3.5}}
    fact = {"seed": 400, "chain": "writes", "exact": True, "seconds": 8705.8}
    fact |= {"tried": [{"fits": True, "seconds": 2.0}]}
    first, second = tmp_path / "first.log", tmp_path / "second.log"

    def write(path, lines, head="task sudoku, chain writes"):
        path.write_text("\n".join([head, *(json.dumps(line) for line in lines)]) + "\n")

    write(first, [hand, training, fact])
    write(second, [hand, training, fact])
    assert full.same(first, second)
    # Other seconds in each place, a line of a kept training, the rounds of the
    # hand-written model, and another head: the same lines.
    kept = {"seed": 400, "kept": "sudoku_400_0123456789abcdef.pickle"}
    other = training | {"fine": {"passes": True, "seconds": 9.0}}
    write(
        second,
        [
            kept,
            hand | {"longest": 4079, "limit": 81580},
            other,
            fact | {"seconds": 1.0, "tried": [{"fits": True, "seconds": 7.0}]},
        ],
        head="no stop check\ntask sudoku, chain writes, give_up 0.0",
    )
    assert full.same(first, second)
    assert full.LATER == {"hand": ("longest", "limit")}
    # The rounds are left out only if the first run did not print them: a second run
    # with none of them, or with another number, has other lines.
    assert not full.same(second, first)
    rounds = {"longest": 4079, "limit": 81580}
    write(first, [hand | rounds, training, fact])
    assert full.same(first, second)
    for other_rounds in ({"longest": 4079, "limit": 1}, {"longest": 4080, "limit": 81580}):
        write(second, [hand | other_rounds, training, fact])
        assert not full.same(first, second)
    write(second, [hand | {"longest": 4079}, training, fact])
    assert not full.same(first, second)
    write(first, [hand, training, fact])
    # Another value, a line more, another order, and a part `limit` in another line.
    for lines in (
        [hand, training | {"export": {"model": "fine", "passes": True}}, fact],
        [hand, training, fact | {"exact": False}],
        [hand, training, fact, fact],
        [hand, fact, training],
        [hand, training | {"limit": 5}, fact],
        [hand, training, fact | {"tried": [{"fits": False, "seconds": 2.0}]}],
        [hand | {"passes": False}, training, fact],
    ):
        write(second, lines)
        assert not full.same(first, second)
    # The parts in which two logs with the same number of lines differ: the names on the
    # way to each, with the seconds and the other parts of `same` left out.
    assert full.differ(first, first) == []
    write(second, [hand, training | {"limit": 5}, fact | {"exact": False, "seconds": 1.0}])
    assert full.differ(first, second) == ["limit", "exact"]
    changed = fact | {"tried": [{"fits": False, "seconds": 7.0}]}
    write(second, [kept, hand | rounds, training | {"fine": {"passes": False}}, changed])
    assert full.differ(first, second) == ["fine.passes", "tried.0.fits"]
    assert full.differ(second, first) == ["limit", "longest", "fine.passes", "tried.0.fits"]
    write(second, [hand, fact, training])
    assert len(full.differ(first, second)) > 4
    write(second, [hand, training, fact, fact])
    assert full.differ(first, second) is None
    assert full.places({"a": [1, {"b": 2}], "c": 1}, {"a": [1, {"b": 3}], "c": 1}) == ["a.1.b"]
    assert full.places({"a": [1, 2]}, {"a": [1]}) == ["a"] and full.places([1], [2]) == ["0"]
    assert full.places({"a": 1}, {"b": 1}) == ["a", "b"] and full.places(1.5, 1.5) == []
    # Two values of other types differ.
    assert full.places({"a": True, "b": 1}, {"a": 1, "b": 1.0}) == ["a", "b"]
    assert full.places({"a": None}, {"a": 0}) == ["a"]
    assert full.places({"a": {}}, {"a": []}) == ["a"]
    # A log with no line, and no log.
    write(second, [])
    assert not full.same(second, second) and not full.same(first, tmp_path / "none.log")
    assert full.differ(second, second) is None
    # The folders of `again`, each with the set of its first run.
    assert full.AGAIN == {name: name for name in ("maze", *full.SETS)} | {
        "sudoku_0.02_trained": "sudoku_0.02",
        "after_review/maze": "maze",
        "after_review/sudoku_0.02": "sudoku_0.02",
    }
    for name in ("sudoku_0.02", "again/sudoku_0.02", "again/sudoku_0.02_trained"):
        (tmp_path / "logs" / name).mkdir(parents=True)
    assert full.again(tmp_path / "logs", "maze") is None
    assert full.again(tmp_path / "logs", "sudoku_0.02") == {}
    write(tmp_path / "logs" / "sudoku_0.02" / "sudoku_full_0.02_400.log", [hand, training, fact])
    write(tmp_path / "logs" / "sudoku_0.02" / "sudoku_full_0.02_401.log", [hand, training, fact])
    for name, lines in (
        ("sudoku_0.02", [kept, hand, training, fact]),
        ("sudoku_0.02_trained", [hand, training, fact | {"exact": False}]),
    ):
        for seed in (400, 401, 402):
            path = tmp_path / "logs" / "again" / name / f"sudoku_full_0.02_{seed}.log"
            write(path, lines)
    good = {"sudoku_full_0.02_400.log": True, "sudoku_full_0.02_401.log": True}
    assert full.again(tmp_path / "logs", "sudoku_0.02") == good | {
        "sudoku_full_0.02_402.log": False
    }
    assert full.again(tmp_path / "logs", "sudoku_0.02_trained") == {
        f"sudoku_full_0.02_{seed}.log": False for seed in (400, 401, 402)
    }


# A program in the place of `taskset` for the launch scripts of the full size. It writes
# its arguments to a file, and prints the head of a log and a line of a training: each
# model of a seed of GOOD passes.
STAND_IN = """
import json, os, sys

words = sys.argv[1:]
with open(os.environ["RECORD"], "a") as file:
    file.write(" ".join(words) + "\\n")
options = dict(word.split("=", 1) for word in words if "=" in word)
seed = int(options["seeds"])
chain = {"sudoku": "writes", "maze": "moves"}[options["task"]]
head = f"task {options['task']}, chain {chain}, unit 65536, rest {options['rest']}, tries 1"
head += f", problems 300, compare 500, size {options['size']}"
if "give_up" in options:
    head += f", give_up {float(options['give_up'])}"
print(head + ", device cuda")
part = {"passes": str(seed) in os.environ["GOOD"].split(",")}
line = {"seed": seed, "training": seed, "whole": part, "fine": part, "rounded": part}
line |= {"simple": None, "export": {"model": "whole"} | part, "fine_only": part}
print(json.dumps(line))
sys.exit(int(os.environ["STATUS"]))
"""


def launcher(tmp_path, script):
    """Return a function that runs a launch script of the full size with the program
    `STAND_IN` in the place of `taskset`, and the file of its calls: the script starts no
    training here."""
    programs, record = tmp_path / "programs", tmp_path / "record"
    programs.mkdir()
    (programs / "taskset").write_text(f"#!{sys.executable}\n{STAND_IN}")
    # The scripts count a log with `python`: the program of the tests.
    (programs / "python").write_text(f'#!/usr/bin/env bash\nexec {sys.executable} "$@"\n')
    for program in programs.iterdir():
        program.chmod(0o755)

    def run(*arguments, good="", status="0", kept=None, **others):
        more = {"PATH": f"{programs}:{os.environ['PATH']}", "RECORD": str(record)}
        more |= {"GOOD": good, "STATUS": status} | ({} if kept is None else {"KEPT": kept})
        env = {key: value for key, value in os.environ.items() if key != "KEPT"} | more | others
        return subprocess.run(
            ["bash", str(FOLDER / script), *arguments],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    return run, record


def test_the_launch_script_of_the_sudoku_of_the_full_size(full, tmp_path):
    run, record = launcher(tmp_path, "full_sudoku.sh")
    # Too few arguments, and a stop check that is not `on` or `off`: no job starts.
    for arguments in ((), ("a",), ("a", "0.02", "off"), ("a", "0.02", "no", "400")):
        done = run(*arguments)
        assert done.returncode == 1 and "<folder of the new logs>" in done.stderr
    assert not record.exists() and not (tmp_path / "a").exists()
    # No stop check, four seeds, one of them not passed.
    done = run("new/logs", "0.02", "off", "400", "401", "402", "403", good="400,402,403")
    assert done.returncode == 0, done.stderr
    logs = tmp_path / "new" / "logs"

    def call(seed, share="0.02", more="give_up=0 ", folder=logs, keep=None):
        keep = f"{folder}/keep" if keep is None else f"{keep} train=no"
        return (
            "-c 0-23 python -u experiments/fine_unit/trainings.py task=sudoku size=full "
            f"seeds={seed} rest={share} {more}device=cuda threads=12 workers=24 "
            f"copies={folder}/copies keep={keep} notes={folder}/notes_{seed}.txt"
        )

    assert record.read_text().splitlines() == [call(seed) for seed in (400, 401, 402, 403)]
    files = [f"sudoku_full_0.02_{seed}.log" for seed in (400, 401, 402, 403)]
    assert sorted(path.name for path in logs.iterdir()) == sorted(
        ["sudoku.start", "sudoku.end", *files]
    )
    ends = (logs / "sudoku.end").read_text().splitlines()
    assert [text.rsplit(", ", 1)[0] for text in ends[:-1]] == [
        f"seed {seed}: exit 0, passed {int(seed != 401)}" for seed in (400, 401, 402, 403)
    ]
    assert "UTC" in ends[-1] and "UTC" in (logs / "sudoku.start").read_text()
    # The counter has the passed seeds of the script.
    result = full.sudoku(logs, "sudoku_0.02")
    assert (result["ran"], result["passed"], result["serves"]) == (4, 3, True)
    assert [seed for seed, one in result["seeds"].items() if not one["passed"]] == [401]
    assert all(one["reason"] is None for one in result["seeds"].values())
    # The logs of a run with no stop check are of no set with it.
    assert full.sudoku(logs, "sudoku_stop_0.02")["passed"] == 0
    # With the stop check, the script gives no argument `give_up`, and it stops after the
    # second seed that is not passed.
    record.unlink()
    done = run("with", "0.00155", "on", "400", "401", "402", "403", good="400,403")
    assert done.returncode == 0, done.stderr
    logs = tmp_path / "with"
    assert record.read_text().splitlines() == [
        call(seed, "0.00155", "", logs) for seed in (400, 401, 402)
    ]
    ends = (logs / "sudoku.end").read_text().splitlines()
    assert [text.rsplit(", ", 1)[0] for text in ends[:3]] == [
        "seed 400: exit 0, passed 1",
        "seed 401: exit 0, passed 0",
        "seed 402: exit 0, passed 0",
    ]
    assert ends[3] == "stopped: 2 seeds are not passed" and len(ends) == 5
    result = full.sudoku(logs, "sudoku_stop_0.00155")
    assert (result["ran"], result["passed"], result["serves"]) == (3, 1, False)
    assert full.sudoku(logs, "sudoku_0.00155")["passed"] == 0
    # A job that fails is not passed, also with a line of a training that passes.
    record.unlink()
    done = run("failed", "0.02", "off", "400", "401", "402", good="400,401,402", status="3")
    assert done.returncode == 0
    ends = (tmp_path / "failed" / "sudoku.end").read_text().splitlines()
    assert [text.rsplit(", ", 1)[0] for text in ends[:2]] == [
        "seed 400: exit 3, passed 1",
        "seed 401: exit 3, passed 1",
    ]
    assert ends[2] == "stopped: 2 seeds are not passed" and len(ends) == 4
    result = full.sudoku(tmp_path / "failed", "sudoku_0.02")
    assert (result["ran"], result["passed"]) == (2, 0)
    assert all(one["reason"] == "its statuses are ['3']" for one in result["seeds"].values())
    # With the variable KEPT, the trainings of that folder are only read (`train=no`),
    # and no folder `keep` of the logs is an argument. The folder is read from the folder
    # of the call, and its name can have the sign `=`.
    record.unlink()
    (tmp_path / "kept" / "of a run=1").mkdir(parents=True)
    done = run("again/run=2", "0.02", "off", "403", good="403", kept="kept/of a run=1")
    assert done.returncode == 0, done.stderr
    logs = tmp_path / "again" / "run=2"
    kept = tmp_path / "kept" / "of a run=1"
    assert record.read_text().splitlines() == [call(403, folder=logs, keep=kept)]
    assert not list(kept.iterdir())
    # A variable CDPATH of the caller does not change the folders: a folder with the name
    # of KEPT and one with the name of the logs are in a folder of CDPATH too.
    for name in ("kept/of a run=1", "again/run=3"):
        (tmp_path / "other" / name).mkdir(parents=True)
    done = run(
        "again/run=3", "0.02", "off", "403", good="403", kept="kept/of a run=1",
        CDPATH=str(tmp_path / "other"),
    )
    assert done.returncode == 0, done.stderr
    logs = tmp_path / "again" / "run=3"
    assert record.read_text().splitlines()[1:] == [call(403, folder=logs, keep=kept)]
    assert not list((tmp_path / "other" / "again" / "run=3").iterdir())
    # A folder of KEPT that is not there, a file, and a variable with no value: no job
    # starts, and no folder of logs is made.
    (tmp_path / "kept" / "file").write_text("")
    for folder in ("kept/of no run", "kept/file", ""):
        done = run("none", "0.02", "off", "403", good="403", kept=folder)
        assert done.returncode == 1
        assert done.stderr == f"The folder '{folder}' of the kept trainings is not there.\n"
    assert not (tmp_path / "none").exists()
    # The share is written as the logs have it: the counter reads the logs by their names.
    # Python reads the sign ٢ as the digit 2, and the name of a log would have the sign.
    assert float("0.0٢") == 0.02
    locales = subprocess.run(["locale", "-a"], capture_output=True, text=True).stdout.split()
    wide = [{"LC_ALL": name} for name in ("C.utf8", "en_US.utf8") if name in locales]
    assert wide
    bad = (".02", "0.020", "0.00001", "2e-2", "1", "0", "half", "", "0.0٢", "0.1234567890123")
    for share in bad:
        for more in ({}, *wide):
            done = run("none", share, "off", "403", good="403", **more)
            assert done.returncode == 1, (share, more)
            assert "The share of resting is written as 0.02" in done.stderr
    assert not (tmp_path / "none").exists()
    assert len(record.read_text().splitlines()) == 2
    # The check of the share has each digit, and no range of digits: the locales of the
    # test machine do not show what a range takes in another locale.
    script = (FOLDER / "full_sudoku.sh").read_text()
    assert "digit='[0123456789]'" in script and "some='[123456789]'" in script
    assert "0-9" not in script and "1-9" not in script and "[:digit:]" not in script
    for number, share in enumerate(("0.0", "0.5", "0.0001", "0.00155", "0.123456789012")):
        done = run(f"share_{number}", share, "on", "400", good="400")
        assert done.returncode == 0, done.stderr
        assert (tmp_path / f"share_{number}" / f"sudoku_full_{share}_400.log").is_file()
    assert len(record.read_text().splitlines()) == 7
    # The script takes no folder that is there.
    before = record.read_text()
    (tmp_path / "empty").mkdir()
    for folder in ("new/logs", "with", "empty", "."):
        done = run(folder, "0.02", "off", "400")
        assert done.returncode == 1 and f"The folder {folder} is there" in done.stderr
    assert record.read_text() == before and not list((tmp_path / "empty").iterdir())
    # The text of the rule at the head of the script.
    text = " ".join(
        line.lstrip("# ") for line in (FOLDER / "full_sudoku.sh").read_text().splitlines()
    )
    assert (
        "a seed is passed if its job ends with the exit status 0, its log has exactly one "
        "line of a training, and `export.passes` of this line is true. A setting serves "
        f"the Sudoku of 81 cells with {full.NEED['sudoku']} or more of "
        f"{len(full.SUDOKU_SEEDS)} seeds passed."
    ) in text
    assert "They are runs of a changed method on seeds that were read before" in text


def test_the_launch_script_of_the_maze_of_the_full_size(full, tmp_path):
    run, record = launcher(tmp_path, "full_maze.sh")
    for arguments in ((), ("one", "two")):
        done = run(*arguments)
        assert done.returncode == 1 and "<folder of the new logs>" in done.stderr
    assert not record.exists() and not (tmp_path / "one").exists()
    # The models of two seeds do not pass here. Three seeds have no model that passes in
    # the log of the comparison at the small size, which the script reads.
    bad = (1240, 1360)
    good = ",".join(str(seed) for seed in full.MAZE_SEEDS if seed not in bad)
    done = run("new/maze", good=good)
    assert done.returncode == 0, done.stderr
    logs = tmp_path / "new" / "maze"
    assert record.read_text().splitlines() == [
        "-c 0-23 python -u experiments/fine_unit/trainings.py task=maze size=full "
        f"seeds={seed} rest=0.02 device=cuda threads=12 copies={logs}/copies keep={logs}/keep"
        for seed in full.MAZE_SEEDS
    ]
    files = [f"maze_full_0.02_{seed}.log" for seed in full.MAZE_SEEDS]
    assert sorted(path.name for path in logs.iterdir()) == sorted(
        ["maze.start", "maze.end", *files]
    )
    small = [1220, 1280, 1360]
    ends = (logs / "maze.end").read_text().splitlines()
    assert [text.split(", ")[:2] for text in ends[:-1]] == [
        [
            f"seed {seed}: exit 0",
            "passed at 16 by 16 and at the small size: "
            f"{int(seed not in bad)} {int(seed not in small)}",
        ]
        for seed in full.MAZE_SEEDS
    ]
    assert "UTC" in ends[-1] and "UTC" in (logs / "maze.start").read_text()
    # The counter has the passed seeds of the script: 12 less 2 and less 2 of the 3.
    result = full.maze(logs)
    assert result["passed"] == 8 and not result["serves"]
    for seed, one in result["seeds"].items():
        assert (one["large"], one["small"]) == (seed not in bad, seed not in small)
        assert one["passed"] == (seed not in (*bad, *small)) and one["reason"] is None
    # A job that fails, and a folder that is there.
    done = run("failed", good=good, status="2")
    assert done.returncode == 0
    result = full.maze(tmp_path / "failed")
    assert result["passed"] == 0
    assert all(one["reason"] == "its statuses are ['2']" for one in result["seeds"].values())
    before = record.read_text()
    for folder in ("new/maze", "failed", "."):
        done = run(folder, good=good)
        assert done.returncode == 1 and f"The folder {folder} is there" in done.stderr
    assert record.read_text() == before
    # A variable CDPATH of the caller does not change the folder of the logs.
    (tmp_path / "other" / "new" / "second").mkdir(parents=True)
    done = run("new/second", good=good, CDPATH=str(tmp_path / "other"))
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "new" / "second" / "maze.end").is_file()
    assert not list((tmp_path / "other" / "new" / "second").iterdir())
    assert f"copies={tmp_path}/new/second/copies" in record.read_text().splitlines()[-1]
    # The text of the rule at the head of the script.
    text = " ".join(
        line.lstrip("# ") for line in (FOLDER / "full_maze.sh").read_text().splitlines()
    )
    assert (
        "Each seed trains again, and its weights are put into the grid of 16 by 16 cells "
        "and checked there"
    ) in text
    assert "The script does not read the weights of the comparison." in text
    assert (
        "`export.passes` of this line is true, and `export.passes` of the line of the same "
        "seed in the log of the comparison at the small size "
        "(`logs/comparison/maze_0.02_c.log`) is true too. The share serves the maze of 16 "
        f"by 16 cells with {full.NEED['maze']} or more of the {len(full.MAZE_SEEDS)} seeds "
        "passed."
    ) in text
    assert full.SMALL == LOGS / "comparison" / "maze_0.02_c.log"


FULL = LOGS / "full"
# The parts of a line of a training, with the names of the columns of the text.
COLUMNS = ("whole", "fine", "simple", "rounded", "fine_only", "export")


def facts_by_seed(full, path, chain):
    """Return the line of the facts of a chain for each seed of a log."""
    lines = [line for line in full.read(path)[1] if line.get("chain") == chain]
    lines = [line for line in lines if "method" in line]
    found = {line["seed"]: line for line in lines}
    assert len(found) == len(lines)
    return found


def facts_of(full, path, chain):
    """Return the line of the facts of a chain in a log of one seed."""
    (line,) = facts_by_seed(full, path, chain).values()
    return line


def test_the_logs_of_the_maze_of_the_full_size(full, compare):
    result = full.maze(FULL / "maze")
    assert result["passed"] == 9 == full.NEED["maze"] and result["serves"]
    assert all(one["reason"] is None for one in result["seeds"].values())
    none = [seed for seed, one in result["seeds"].items() if not one["passed"]]
    assert none == [1220, 1280, 1360]
    # No model of these three seeds passes at one of the two sizes.
    assert all(not result["seeds"][seed][size] for seed in none for size in ("large", "small"))
    # Each model has the result of the small size, for each seed.
    counts = {part: len(seeds) for part, seeds in result["parts"].items()}
    assert counts == dict(zip(COLUMNS, (8, 4, 5, 8, 9, 9)))
    assert result["parts"] == result["small_parts"]
    cells = compare.counted(LOGS / "comparison", compare.PLANS["comparison"])["cells"]
    assert {part: cells["0.02"]["maze"][part] for part in COLUMNS} == counts
    models = {seed: one["model"] for seed, one in result["seeds"].items()}
    assert [seed for seed, model in models.items() if model == "simple"] == [1340]
    assert sorted(seed for seed, model in models.items() if model is None) == none
    assert sum(model == "whole" for model in models.values()) == 8
    # The training of a seed is that of the comparison: its model of the rule, the number
    # of the examples of its lesson, and how it ended.
    small = facts_by_seed(full, LOGS / "comparison" / "maze_0.02_c.log", "moves")
    assert sorted(small) == list(full.MAZE_SEEDS)
    copies = []
    for seed, one in result["seeds"].items():
        line, before = one["line"], one["before"]
        assert line["export"] == before["export"] and line["fine_only"] == before["fine_only"]
        large = facts_of(full, FULL / "maze" / f"maze_full_0.02_{seed}.log", "moves")
        assert large["small_examples"] == small[seed]["examples"] < large["examples"]
        ends = [
            [one.get("stopped") for one in facts["tried"]] for facts in (large, small[seed])
        ]
        assert ends[0] == ends[1]
        # The wrong examples of the copies of the stages, on the lesson of the training.
        for part in ("fine", "rounded"):
            counts = [(one.get(part) or {}).get("copy_mistakes") for one in (line, before)]
            assert counts[0] == counts[1]
            stopped = [(one.get(part) or {}).get("stopped") for one in (line, before)]
            assert stopped[0] == stopped[1]
        copies.append((line.get("rounded") or {}).get("copy_mistakes"))
    # These counts are not all 0: they can tell two trainings from each other. One seed
    # has no copy: its training stopped before its last stage.
    with_copies = sum(one is not None for one in copies)
    assert with_copies == 11 and len({one["last"] for one in copies if one}) == 4
    (none,) = [seed for seed, one in zip(result["seeds"], copies) if one is None]
    stage = facts_of(full, FULL / "maze" / f"maze_full_0.02_{none}.log", "moves")["tried"]
    assert none == 1220 and [one.get("stopped") for one in stage] == [
        "the stage of can_move, enters"
    ]
    assert (
        "Two are the same in the two logs for each of the 12 seeds: the number of the "
        "examples of the lesson, and where the training stopped. The third is the same for "
        f"the {with_copies} seeds that have it: the wrong examples of the copies of the "
        f"stages on the lesson. The training of the seed {none} stopped before its last "
        "stage, and it has no copy."
    ) in text_of()
    # The heads of the logs, and the statuses.
    for seed in full.MAZE_SEEDS:
        head = (FULL / "maze" / f"maze_full_0.02_{seed}.log").read_text().splitlines()[0]
        assert head == f"{MAZE_HEAD}, size full, device cuda"
    assert full.ends(FULL / "maze" / "maze.end") == {seed: ["0"] for seed in full.MAZE_SEEDS}


def test_the_text_has_the_counts_of_the_maze_of_the_full_size(full):
    result = full.maze(FULL / "maze")
    text, raw = text_of(), (FOLDER / "README.md").read_text()
    need, seeds = full.NEED["maze"], len(full.MAZE_SEEDS)
    assert (
        f"**{result['passed']} of the {seeds} seeds are passed, and the rule asks for {need}.**"
    ) in text
    rows = (("3 by 4 cells (the comparison)", "small_parts"), ("16 by 16 cells", "parts"))
    for size, name in rows:
        counts = " | ".join(str(len(result[name][part])) for part in COLUMNS)
        assert f"| {size} | {counts} |\n" in raw
    lines = {seed: one["line"] for seed, one in result["seeds"].items()}
    passed = {seed: one for seed, one in result["seeds"].items() if one["passed"]}
    models = [one["model"] for one in passed.values()]
    none = [seed for seed, one in result["seeds"].items() if one["model"] is None]
    simple = [seed for seed, one in passed.items() if one["model"] == "simple"]
    assert (
        f"The model of the rule is `whole` for {models.count('whole')} seeds and `simple` "
        f"for the seed {simple[0]}, as at the small size. The seeds {none[0]}, {none[1]} and "
        f"{none[2]} have no model at each of the two sizes."
    ) in text
    assert len(simple) == 1 and len(none) == 3 and len(passed) == 9
    # The short result.
    assert (
        f"{len(passed)} of {seeds} give a model that passes, the count of the small size, "
        f"and the rule asks for {need}."
    ) in text
    assert result["parts"]["export"] == result["small_parts"]["export"] == list(passed)
    assert "with 9 of 12 trainings, at both sizes" in text
    made = []
    for seed, one in passed.items():
        model = lines[seed][one["model"]]
        facts = facts_of(full, FULL / "maze" / f"maze_full_0.02_{seed}.log", "moves")
        if one["model"] == "whole":
            assert model["exact"] and facts["wrong_examples"] == 0
            assert facts["test_wrong_examples"] == 0
        else:
            assert model["lesson"]["wrong"] == 0 and model["test"]["wrong"] == 0
        assert model["problems"]["right"] == model["problems"]["problems"] == 300
        script = model["script"]
        assert script["good"] and script["ways"] == script["mazes"] == 200
        assert script["made_up_ways"] == script["made_up"]
        made.append(script["made_up"])
    assert (
        f"Each of the {len(passed)} models is right in each example of the lesson and of "
        "the test of the larger model, in each of 300 made-up mazes, and in each maze of "
        f"the check of the script: 200 mazes, and the {min(made)} to {max(made)} made-up "
        "mazes with a way."
    ) in text
    # The places, the lesson and the test of the larger model.
    places = {tuple(sorted(line["whole"]["places"].items())) for line in lines.values()}
    assert places == {(("move", 1024), ("option", 1024))}
    assert "its 1,024 places for each of the two kinds of inner neurons" in text
    sizes, seen = [], []
    for seed in full.MAZE_SEEDS:
        facts = facts_of(full, FULL / "maze" / f"maze_full_0.02_{seed}.log", "moves")
        sizes.append(facts["examples"])
        if "test_seen" in facts:
            seen.append((facts["test_seen"], facts["test_examples"]))
    assert all(round(size, -3) in (343_000, 344_000, 345_000) for size in sizes)
    assert round(sum(sizes) / len(sizes), -3) == 344_000
    assert round(sum(count for _, count in seen) / len(seen), -3) == 69_000
    assert "a lesson of about 344,000 examples and a test of about 69,000 examples" in text
    low, high = min(count for count, _ in seen), max(count for count, _ in seen)
    assert (
        f"In the {len(seen)} trainings whose log has this count, {low} to {high} of the "
        "about 69,000 examples of a test have the inputs of an example of the lesson."
    ) in text
    assert len(seen) == 8
    # The limit of rounds of a run: the number of the script, in each log with such runs.
    source = (FOLDER / "trainings.py").read_text()
    (longer,) = re.findall(r"^LONGER = (\d+)$", source, re.MULTILINE)
    assert (
        f"a run of a learned model ends at a limit: {longer} times the rounds of the "
        "longest run of the hand-written model on the 300 made-up problems of the seed."
    ) in text
    hands = []
    for path in sorted(FULL.glob("*/*_full_*.log")):
        hands += [line for line in full.read(path)[1] if line.get("model") == "hand"]
    limits = [line for line in hands if "limit" in line]
    assert len(hands) == 12 + 2 + 2 + 4 + 4 and len(limits) == 12 + 4 + 4
    assert all(line["limit"] == int(longer) * line["longest"] for line in limits)
    assert all(line["problems"]["problems"] == 300 for line in hands)
    # No maze of the full size has the check of each input.
    assert all("inputs" not in (line[part] or {}) for line in lines.values() for part in COLUMNS)
    assert "**No check has each input.** The check 3 is for a maze of 16 cells or fewer." in text


def sudoku_sets(full):
    return {name: full.sudoku(FULL / name, name) for name in full.SETS}


def test_the_logs_of_the_sudoku_of_the_full_size(full):
    sets = sudoku_sets(full)
    assert {name: (one["ran"], one["passed"], one["serves"]) for name, one in sets.items()} == {
        "sudoku_stop_0.02": (2, 0, False),
        "sudoku_stop_0.00155": (2, 0, False),
        "sudoku_0.00155": (4, 4, True),
        "sudoku_0.02": (4, 4, True),
    }
    for name, result in sets.items():
        rest, stop = full.SETS[name]
        assert all(one["reason"] is None for one in result["seeds"].values())
        for seed, one in result["seeds"].items():
            texts = (FULL / name / f"sudoku_full_{rest}_{seed}.log").read_text().splitlines()
            head = f"{SUDOKU_HEAD.format(rest)}, size full, device cuda"
            # The logs with no stop check are those of the wrapper.
            assert texts[: 1 if stop else 2] == ([head] if stop else [WRAPPER, head])
            assert one["examples"] == 765_888 and one["limit"] == 76_588
            assert one["before"] == 287
            facts = facts_of(full, FULL / name / f"sudoku_full_{rest}_{seed}.log", "writes")
            assert facts["ruled"]["states"] == 765_888 and facts["ruled"]["answers"] == 15_000
            assert facts["ruled"]["check"]["states"] == 285_888
            assert facts["ruled"]["check"]["answers"] == 3_000
            places = one["line"]["whole"]["places"]
            assert places == {"hidden_row+hidden_column+hidden_box": 4131}
            if stop:
                # The training stopped at the stop check, and it has no model. About 1
                # hour 20 minutes for such a training.
                assert one["stopped"] == "the search" and one["would_stop"]
                assert one["model"] is None and one["grow"] == 287
                assert 4600 < facts["seconds"] < 5000
            else:
                assert one["stopped"] is None and one["grow"] == 479
                assert one["last"][-1][1] == "round"
                # About 2 hours 30 minutes for a training.
                assert 8700 < facts["seconds"] < 9120
    # The models of the 8 trainings with no stop check.
    free = [one for name in full.TWINS for one in sets[name]["seeds"].values()]
    models = [one["model"] for one in free]
    assert (models.count("whole"), models.count("fine")) == (7, 1)
    assert sets["sudoku_0.02"]["seeds"][403]["model"] == "fine"
    for one in free:
        line = one["line"]
        assert line["fine"]["fits"] and line["fine"]["passes"] and line["simple"] is None
        for part in ("fine", "rounded") + (("whole",) if line["whole"]["exact"] else ()):
            problems, script = line[part]["problems"], line[part]["script"]
            assert problems["right"] == problems["problems"] == 300
            assert script["good"] and script["answer"] == script["puzzles"] == 500
        for part in ("lesson", "test"):
            assert line["fine"][part]["wrong"] == 0 and line["fine"][part]["largest"] < 0.08
        assert line["whole"]["passes"] == line["whole"]["exact"] == line["rounded"]["passes"]
    # The training of a seed with no stop check is its training that stopped, to the
    # step of the stop check.
    for name, other in full.TWINS.items():
        for seed in sets[other]["seeds"]:
            notes = [FULL / folder / f"notes_{seed}.txt" for folder in (other, name)]
            assert full.twins(*notes) == (287, 287, 287)
            both = [sets[folder]["seeds"][seed] for folder in (other, name)]
            assert both[0]["at_check"] == both[1]["at_check"]
            assert both[0]["above"] == both[1]["above"]
    # The lessons of the earlier trainings with no resting are the lessons of these seeds.
    old = FOLDER.parent / "removal_at_81" / "logs"
    for seed in full.SUDOKU_SEEDS:
        ruled = [
            facts_of(full, path, "writes")["ruled"]
            for path in (
                old / f"plain_{seed}.log",
                FULL / "sudoku_0.02" / f"sudoku_full_0.02_{seed}.log",
                FULL / "sudoku_0.00155" / f"sudoku_full_0.00155_{seed}.log",
            )
        ]
        assert ruled[0] == ruled[1] == ruled[2]


def percent(count, examples=765_888):
    return f"{100 * count / examples:.1f}%"


def days_of(folder):
    """Return the days of a set of runs, from the two files of its launch script."""
    texts = [(folder / "sudoku.start").read_text().strip()]
    texts.append((folder / "sudoku.end").read_text().splitlines()[-1])
    days = [datetime.datetime.strptime(text, "%a %b %d %H:%M:%S %Z %Y").date() for text in texts]
    if days[0] == days[1]:
        return str(days[0])
    assert days[1] - days[0] == datetime.timedelta(days=1) and days[0].month == days[1].month
    return f"{days[0]} and {days[1].day:02d}"


def test_the_text_has_the_counts_of_the_sudoku_of_the_full_size(full):
    from bdh_sudoku.backtracking import inner

    sets, text, raw = sudoku_sets(full), text_of(), (FOLDER / "README.md").read_text()
    # The words of the part.
    facts = facts_of(full, FULL / "sudoku_0.02" / "sudoku_full_0.02_400.log", "writes")
    ruled, places = facts["ruled"], facts["places"]["hidden_row+hidden_column+hidden_box"]
    neurons = inner.TRAINING["spare"] * places
    assert inner.TRAINING["spare"] == inner.SMALL_TRAINING["spare"] == 4
    assert (
        f"The lesson of the chain `writes` has {number(ruled['states'])} states, from "
        f"{number(ruled['answers'])} puzzles and their answers. Its test has "
        f"{number(ruled['check']['states'])} states, from {number(ruled['check']['answers'])} "
        f"other puzzles. The model has {number(places)} places for the inner neurons of the "
        f"chain, and a training has four neurons for each place: {number(neurons)}."
    ) in text
    assert inner.RULED_WRITES.steps == 120_000
    assert "A training has 120,000 steps in its first part." in text
    assert f"the first stop check is at the step {number(full.STOP)}" in text
    small = compare_places()
    assert (
        f"With the share 0.02, about {round(0.02 * small)} of the {number(small)} neurons of "
        "a training of the small Sudoku rest in an example. At 81 cells the same share is "
        f"about {round(0.02 * neurons)} of {number(neurons)} neurons. The share 0.00155 is "
        f"about {round(0.00155 * neurons)} of {number(neurons)}: the number of the small size."
    ) in text
    assert round(0.02 * small) == round(0.00155 * neurons) == 26
    # The table of the sets.
    for name, result in sets.items():
        seeds = list(result["seeds"])
        ran = "400, 401" if seeds == [400, 401] else "400 to 403"
        assert seeds in ([400, 401], [400, 401, 402, 403])
        stop, serves = ("on" if result["stop"] else "off"), "does not serve"
        serves = "serves" if result["serves"] else serves
        row = f"| {result['rest']} | {stop} | {days_of(FULL / name)} | {ran} "
        assert f"{row}| {result['passed']} | {serves} |\n" in raw
    # The trainings with the stop check.
    stopped = {
        rest: [percent(one["at_check"]) for one in sets[f"sudoku_stop_{rest}"]["seeds"].values()]
        for rest in ("0.02", "0.00155")
    }
    count = sum(len(shares) for shares in stopped.values())
    assert (
        f"Each of the {count} trainings stopped at the step {number(full.STOP)}, with "
        f"{stopped['0.02'][0]} and {stopped['0.02'][1]} of its examples wrong for the share "
        f"0.02, and {stopped['0.00155'][0]} and {stopped['0.00155'][1]} for the share 0.00155."
    ) in text
    # The trainings with no stop check.
    free = {
        (name, seed): one for name in full.TWINS for seed, one in sets[name]["seeds"].items()
    }
    whole = [key for key, one in free.items() if one["line"]["whole"]["exact"]]
    assert all(one["passed"] for one in free.values())
    assert (
        f"**With no stop check, each of the {len(free)} trainings gives a model that "
        f"passes.** {len(whole)} of them end with whole numbers that are right in each state "
        "of the lesson and of the test."
    ) in text
    for key in whole:
        line = free[key]["line"]["whole"]
        assert line["wrong_examples"] == 0 and line["test_wrong_examples"] == 0
    ((name, seed),) = [key for key in free if key not in whole]
    assert (name, seed) == ("sudoku_0.02", 403)
    line = free[name, seed]["line"]
    wrong, test = line["whole"]["wrong_examples"], line["whole"]["test_wrong_examples"]
    largest = max(line["fine"][part]["largest"] for part in ("lesson", "test"))
    assert (
        f"With the share 0.02, the whole numbers of the seed {seed} are wrong in "
        f"{number(wrong)} of the {number(ruled['states'])} states of the lesson and in "
        f"{number(test)} states of the test. The check of the notes before the last rounding "
        "has no wrong state. The rule gives the model `fine` of this training. It fits, it "
        "is right in each state of the lesson and of the test with a largest error of "
        f"{largest:.3f} of the unit, and it passes each check. The control `rounded` of the "
        f"seed is wrong in {number(line['rounded']['lesson']['wrong'])} states of the lesson "
        "too, and it is right in each run: 300 of 300 made-up puzzles and 500 of 500 puzzles."
    ) in text
    last = free[name, seed]["last"]
    assert [row[1:] for row in last[-2:]] == [("harden", 0), ("round", wrong)]
    assert line["fine"]["fits"] and line["fine"]["passes"] and not line["rounded"]["passes"]
    assert line["rounded"]["problems"]["right"] == 300 and line["rounded"]["script"]["good"]
    # The table of the count at the step of the stop check.
    rows = {"none": full.earlier()} | {
        rest: sets[f"sudoku_{rest}"]["seeds"] for rest in ("0.00155", "0.02")
    }
    above = {}
    for rest, seeds in rows.items():
        assert list(seeds) == list(full.SUDOKU_SEEDS)
        shares = " | ".join(percent(one["at_check"]) for one in seeds.values())
        above[rest] = sum(one["would_stop"] for one in seeds.values())
        assert f"| {rest} | {shares} | {above[rest]} of 4 |\n" in raw
        counts = ", ".join(str(one["above"]) for one in seeds.values())
        right = ", ".join(str(one["right"]) for one in seeds.values())
        assert f"| {rest} | {counts} | {right} |\n" in raw
        assert all(one["before"] == 287 for one in seeds.values())
    assert above == {"none": 0, "0.00155": 3, "0.02": 3}
    over = [key for key, one in free.items() if one["would_stop"]]
    ran = [key for key in over if key[1] in sets[full.TWINS[key[0]]]["seeds"]]
    assert (
        f"{len(over)} of these {len(free)} have a count above the limit at the step "
        f"{number(full.STOP)}. {len(ran)} of the {len(over)} are the seeds 400 and 401, whose "
        f"trainings with the stop check stopped there. The {len(over) - len(ran)} others did "
        "not run with the stop check."
    ) in text
    assert sorted({seed for _, seed in ran}) == [400, 401]
    # The earlier trainings gave right whole numbers.
    old = FOLDER.parent / "removal_at_81" / "logs"
    for seed in full.SUDOKU_SEEDS:
        assert facts_of(full, old / f"plain_{seed}.log", "writes")["exact"] is True
    # The counts before the stop check.
    every = [one for seeds in rows.values() for one in seeds.values()]
    counts = [one["above"] for one in every]
    assert len(every) == 12 and min(counts) > 287 / 2
    assert (
        f"In each of the {len(every)} trainings, more than half of the counts before the "
        f"stop check are above the limit: {min(counts)} to {max(counts)} of 287. With no "
        "resting or with the share 0.00155, the same training also has counts with no wrong "
        "example."
    ) in text
    assert all(one["right"] > 0 for rest in ("none", "0.00155") for one in rows[rest].values())
    rested = list(rows["0.02"].values())
    lowest = [one["grow_lowest"] for one in rested]
    assert all(one["grow_right"] == 0 and one["grow"] == 479 for one in rested)
    assert (
        "With the share 0.02, no count of the first part has no wrong example: the lowest of "
        f"the 479 counts of a training is {number(min(lowest))} to {number(max(lowest))} "
        "examples. The first count with no wrong example is in the first stage"
    ) in text
    for seed in full.SUDOKU_SEEDS:
        found = full.checks(FULL / "sudoku_0.02" / f"notes_{seed}.txt")[0]
        first = next(row for row in found if row[2] == 0)
        # The first stage has the first steps of the part `harden`.
        assert first[1] == "harden" and first[0] < 127_000
    pairs = [(name, seed) for name, other in full.TWINS.items() for seed in sets[other]["seeds"]]
    assert sorted(pairs) == [(name, seed) for name in sorted(full.TWINS) for seed in (400, 401)]
    assert (
        "For the seeds 400 and 401 and both shares, the 287 counts and losses before the step "
        "72,000 are the same in the two notes."
    ) in text
    # The short result and the limits.
    assert (
        "With the stop check off, each of 4 trainings gives a model that passes, with each "
        f"of the two shares. {len(whole)} of these {len(free)} trainings end with right "
        "whole numbers, and one needs the fine steps for its examples. The count that the "
        "stop check reads is above its limit in more than half of the 287 checks before it, "
        f"in each of {len(every)} trainings that end right."
    ) in text
    assert f"They show that these {len(free)} trainings give a model that passes." in text
    ran = [one for result in sets.values() for one in result["seeds"].values()]
    ended = [one for one in ran if one["stopped"] is None]
    halted = [one for one in ran if one["stopped"] == "the search"]
    assert len(ended) == len(free) and len(ran) == len(ended) + len(halted) == 12
    # A run that stopped has the seed, the share and the checks of a run that ran to its
    # end: the test of the logs compares the checks of their notes.
    pairs = {(result["rest"], seed) for result in sets.values() for seed in result["seeds"]}
    assert len(pairs) == len(ended) == 8
    assert (
        f"The Sudoku at the full size has {len(ran)} runs of a training, of 4 seeds that "
        f"were read before: {len(halted)} stopped at the stop check, and {len(ended)} ran to "
        f"their end. They are {len(pairs)} different trainings: each run that stopped has the "
        "seed and the share of a run with no stop check, and the same checks to the step of "
        "the stop."
    ) in text
    exact = [one["line"]["whole"]["exact"] for one in rows["0.02"].values()]
    assert exact == [True, True, True, False]
    assert (
        "With the share 0.02, three of them do, and the fourth has its model in fine steps."
    ) in text


def compare_places():
    """Return the number of the neurons of a training of `writes` at the small size: four
    for each place of the model of the comparison."""
    for line in (LOGS / "comparison" / "sudoku_0.02_a.log").read_text().splitlines():
        if line.startswith("{") and '"training"' in line:
            (places,) = json.loads(line)["fine"]["places"].values()
            return 4 * places


def test_the_root_text_has_the_counts_of_the_full_size(full):
    text = " ".join((FOLDER.parents[1] / "README.md").read_text().split())
    maze, sets = full.maze(FULL / "maze"), sudoku_sets(full)
    assert (
        f"{maze['passed']} of {len(full.MAZE_SEEDS)} give a model that passes, as at the "
        f"small size, and the rule asks for {full.NEED['maze']}."
    ) in text
    assert maze["parts"]["export"] == maze["small_parts"]["export"]
    # The first two trainings of the Sudoku stopped, with the share 0.02.
    first = sets["sudoku_stop_0.02"]["seeds"]
    assert list(first) == [400, 401]
    assert all(one["stopped"] == "the search" for one in first.values())
    assert "The Sudoku of 81 cells failed its rule. Its first two trainings stopped" in text
    free = sets["sudoku_0.02"]["seeds"]
    models = [one["model"] for one in free.values()]
    above = [one["above"] for one in free.values()]
    assert all(one["passed"] and one["before"] == 287 for one in free.values())
    assert (
        f"With this check off, each of {len(free)} trainings gives a model that passes: "
        f"{models.count('whole')} with right whole numbers, and {models.count('fine')} with "
        f"its model in fine steps. In these {len(free)} trainings, the count of the check is "
        f"above its limit in {min(above)} to {max(above)} of the 287 checks before that step."
    ) in text
    assert len(models) == models.count("whole") + models.count("fine") == 4
    assert (
        f"and {len(free)} trainings of the Sudoku at 81 cells show less. The stop check is "
        "off for that chain, and it is not repaired"
    ) in text
    # The tests of this file.
    names = [name for name in globals() if name.startswith("test_")]
    assert len(names) == 35
    assert (
        "Thirty-five tests are for `experiments/fine_unit/`: its two counting scripts, its "
        "four launch scripts, its logs and its text."
    ) in text


def test_the_second_runs_of_the_sudoku_of_the_full_size_have_the_lines_of_the_first(full):
    """`logs/full/again` has the checks of each training of the Sudoku again, from the
    file that its first run kept."""
    count = later = 0
    for name, (share, stop) in full.SETS.items():
        logs = full.again(FULL, name)
        seeds = (400, 401) if stop else full.SUDOKU_SEEDS
        assert sorted(logs) == [f"sudoku_full_{share}_{seed}.log" for seed in seeds]
        assert all(logs.values())
        count += len(logs)
        first, second = full.sudoku(FULL / name, name), full.sudoku(FULL / "again" / name, name)
        assert second["passed"] == first["passed"] == (0 if stop else 4)
        assert second["serves"] == first["serves"] == (not stop)
        ends = (FULL / "again" / name / "sudoku.end").read_text().splitlines()
        assert len(ends) == len(seeds) + 1 + stop and " Jan  2 " in ends[-1]
        assert not stop or ends[-2] == "stopped: 2 seeds are not passed"
        for text, seed in zip(ends, seeds):
            assert text.startswith(f"seed {seed}: exit 0, passed {int(not stop)}, 2027-01-02T")
            # The second run read the training of `writes` from a file, and the first run
            # made it. The first runs with the stop check did not print the rounds of the
            # hand-written model.
            lines = [
                full.read(FULL / folder / f"sudoku_full_{share}_{seed}.log")[1]
                for folder in (name, f"again/{name}")
            ]
            kept = [[line for line in some if "kept" in line] for some in lines]
            assert kept[0] == [] and len(kept[1]) == 1 and kept[1][0]["seed"] == seed
            assert re.fullmatch(rf"sudoku_{seed}_[0-9a-f]{{16}}\.pickle", kept[1][0]["kept"])
            hands = [[line for line in some if line.get("model") == "hand"] for some in lines]
            assert len(hands[0]) == len(hands[1]) == 1
            assert {"longest", "limit"} <= set(hands[1][0])
            assert ("longest" in hands[0][0]) == ("limit" in hands[0][0]) == (not stop)
            later += stop
    assert (count, later) == (12, 4)
    text = text_of()
    assert (
        "`sudoku_stop_0.02`, `sudoku_stop_0.00155`, `sudoku_0.00155` and `sudoku_0.02`: the "
        f"checks of the {count} trainings of the Sudoku again. No training of `writes` ran: "
        "the script read each one from the file that its first run kept (`KEPT`). Each of "
        f"the {count} logs has the lines of its first run, but for the numbers of seconds "
        f"and a line with the name of the kept file. The {later} logs of the two sets with "
        "the stop check also have the rounds of the hand-written model, which the code of "
        "their first runs did not print."
    ) in text
    assert "A second run of a seed is no new draw." in text


def test_the_second_training_of_a_seed_of_the_sudoku_of_the_full_size(full):
    """`logs/full/again/sudoku_0.02_trained` has the seed 403 of the set with no stop
    check and the share 0.02 again, with a new training of `writes`. The second training
    has the results of the first one, and not each of its numbers."""
    folder = FULL / "again" / "sudoku_0.02_trained"
    name = "sudoku_full_0.02_403.log"
    assert full.again(FULL, "sudoku_0.02_trained") == {name: False}
    # The log is of the launch script itself: its head has the argument `give_up`, and
    # the first run had the line of the wrapper. No line names a kept file: the chain
    # trained.
    texts, lines = full.read(folder / name)
    assert texts[0] == f"{SUDOKU_HEAD.format('0.02')}, size full, give_up 0.0, device cuda"
    assert not [line for line in lines if "kept" in line]
    assert full.read(FULL / "sudoku_0.02" / name)[0][0] == WRAPPER
    # Five numbers of the model in fine steps are not those of the first run.
    other = full.differ(FULL / "sudoku_0.02" / name, folder / name)
    assert other == [
        "fine.closest.elim.off",
        "fine.closest.elim.on",
        "fine.closest.trail.off",
        "fine.lesson.largest",
        "fine.test.largest",
    ]
    result = full.sudoku(folder, "sudoku_0.02")
    before = full.sudoku(FULL / "sudoku_0.02", "sudoku_0.02")
    assert (result["ran"], result["passed"]) == (1, 1)
    one, first = result["seeds"][403], before["seeds"][403]
    assert one["model"] == first["model"] == "fine" and one["stopped"] is None
    for key in ("examples", "at_check", "above", "right", "grow", "last"):
        assert one[key] == first[key]
    line, old = one["line"], first["line"]
    for part in ("whole", "rounded", "export", "fine_only", "simple"):
        assert full.places(full.plain(old[part]), full.plain(line[part])) == []
    assert line["whole"]["wrong_examples"] == 387_148 and not line["whole"]["exact"]
    largest = [
        [some["fine"][part]["largest"] for part in ("lesson", "test")] for some in (old, line)
    ]
    assert largest == [[0.048157, 0.048706], [0.050537, 0.05101]]
    assert line["fine"]["lesson"]["wrong"] == line["fine"]["test"]["wrong"] == 0
    ends = (folder / "sudoku.end").read_text().splitlines()
    assert len(ends) == 2 and ends[0].startswith("seed 403: exit 0, passed 1, 2027-01-02T")
    # The checks of the notes: each count of wrong examples is that of the first
    # training. The loss is the same to the step 122,000, and it differs in some of the
    # checks after it.
    notes = [FULL / name / "notes_403.txt" for name in ("sudoku_0.02", "again/sudoku_0.02_trained")]
    rows = [full.checks(path)[0] for path in notes]
    count = len(rows[0])
    both = sum(one == two for one, two in zip(*rows))
    assert full.twins(*notes, None) == (count, count, both) == (529, 529, 515)
    assert [row[:3] for row in rows[0]] == [row[:3] for row in rows[1]]
    apart = [place for place, (one, two) in enumerate(zip(*rows)) if one != two]
    assert len(apart) == count - both == 14
    assert rows[0][apart[0] - 1][0] == 122_000 and rows[0][apart[0]][0] == 122_250
    assert full.twins(*notes, 122_250) == (apart[0], apart[0], apart[0]) == (488, 488, 488)
    text = text_of()
    assert (
        "`sudoku_0.02_trained`: the seed 403 with the share 0.02 and no stop check again, "
        "with a new training of `writes`. The second training has the results of the first "
        "one, and not each of its numbers."
    ) in text
    assert (
        f"Each of its {count} checks has the count of wrong examples of the first training. "
        f"The loss is the same in the {apart[0]} checks to the step 122,000. The "
        f"{count - apart[0]} checks after it are checks of the two stages of the whole numbers, "
        f"and the loss differs in {len(apart)} of them."
    ) in text
    # The checks after the step 122,000 are of the parts of the whole numbers, and each
    # check that differs is one of them.
    assert {row[1] for row in rows[0][: apart[0] - 1]} == {"grow", "calm"}
    assert {row[1] for row in rows[0][apart[0] - 1 :]} == {"harden", "round"}
    assert [row[1] for row in rows[0]].count("round") == 2
    assert (
        f"{len(other)} numbers of the model in fine steps differ. Its largest error is "
        "0.051 and not 0.048 in the lesson, and 0.051 and not 0.049 in the test. Three of "
        "its four numbers `closest`, which say how near a sum comes to its threshold in the "
        "runs, differ by 1 to 11 steps."
    ) in text
    sides = [(block, side) for block in ("elim", "trail") for side in ("on", "off")]
    closest = [
        [some["fine"]["closest"][block][side] for block, side in sides] for some in (old, line)
    ]
    gaps = sorted(abs(one - two) for one, two in zip(*closest))
    assert gaps == [0, 1, 2, 11]
    # The two trainings had the same chain, options, examples and targets: the name of
    # the kept file of the first run, which has their digest, is in the text.
    kept = full.read(FULL / "again" / "sudoku_0.02" / name)[1][0]["kept"]
    assert kept == "sudoku_403_c5e3313d79f74512.pickle" and f"`{kept}`" in text
    assert "The 11 other runs of a training of the Sudoku did not run again." in text
    assert "No file of `src` changed between the code of the two runs:" in text
    assert "Each training of the maze gave each line again, in each of its runs." in text
    maze = [full.again(FULL, name) for name in ("maze", "after_review/maze")]
    assert all(len(logs) == 12 and all(logs.values()) for logs in maze)
    # The text on the seed has the largest error of both trainings.
    assert "with a largest error of 0.049 of the unit" in text
    assert (
        "A second training of this seed, on 2027-01-02, has the same results and a largest "
        "error of 0.051 of the unit"
    ) in text
    assert [round(max(pair), 3) for pair in largest] == [0.049, 0.051]


def test_the_runs_of_the_full_size_with_the_code_after_the_review(full):
    """`logs/full/again/after_review` has the maze again, and the checks of one seed of
    the Sudoku from its kept training, with the code after the first review."""
    folder = FULL / "again" / "after_review"
    logs = full.again(FULL, "after_review/maze")
    assert sorted(logs) == [f"maze_full_0.02_{seed}.log" for seed in full.MAZE_SEEDS]
    assert all(logs.values())
    first, second = full.maze(FULL / "maze"), full.maze(folder / "maze")
    assert second["passed"] == first["passed"] == 9 and second["parts"] == first["parts"]
    assert all(one["reason"] is None for one in second["seeds"].values())
    ends = (folder / "maze" / "maze.end").read_text().splitlines()
    assert len(ends) == 13 and " Jan  2 " in ends[-1] and ends[-1].endswith("UTC 2027")
    # The memory of the process of each seed, in GiB: a loop next to the run read it each
    # 2 seconds. The search for the weak neurons starts for a seed with a model `simple`
    # whose pool `option` has more neurons in use than places after the spare neurons
    # left.
    def memory_of(path):
        found = {}
        for words in (line.replace(":", "").split() for line in path.read_text().splitlines()):
            if words[:1] == ["seed"]:
                assert words[3] == "kB" and int(words[1]) not in found
                found[int(words[1])] = int(words[2]) / 2**20
        return found

    memory = memory_of(folder / "maze" / "memory.txt")
    assert sorted(memory) == list(full.MAZE_SEEDS)
    searched = []
    for seed, one in second["seeds"].items():
        simple = one["line"]["simple"]
        if simple is not None:
            pool = simple["simpler"]["pools"]["option"]
            assert pool["in_use"] - pool["spare"] >= pool["left"] + pool["weak"]
            if pool["left"] + pool["weak"] > 1024:
                searched.append(seed)
    assert searched == [1200, 1280, 1340, 1360]
    high = [memory[seed] for seed in searched]
    low = [value for seed, value in memory.items() if seed not in searched]
    assert [f"{value:.1f}" for value in (min(high), max(high), min(low), max(low))] == [
        "12.1", "14.0", "5.4", "5.6"
    ]
    # The same measure with the code before the review, for two of these seeds.
    before = memory_of(folder / "maze" / "memory_before.txt")
    assert sorted(before) == [1200, 1340]
    assert all(before[seed] > memory[seed] for seed in before)
    text = text_of()
    assert (
        "`maze`: the 12 trainings of the maze again. Each of the "
        f"{sum(logs.values())} logs has the lines of its first run, but for the numbers of "
        "seconds. `memory.txt` has the largest memory of the process of each seed, read "
        f"each 2 seconds by a loop next to the run: {min(high):.1f} to {max(high):.1f} GiB "
        f"for the {len(high)} seeds in which the search for the weak neurons starts, and "
        f"{min(low):.1f} to {max(low):.1f} GiB for the {len(low)} others. With the code of "
        f"`d32e3bd`, the same measure gave {before[1200]:.1f} GiB for the seed 1200 and "
        f"{before[1340]:.1f} GiB for the seed 1340 (`memory_before.txt`)."
    ) in text
    assert f"and about {max(high) + 1:.0f} GiB of memory" in text
    # The Sudoku: the checks of the seed 403 from the file that its first run kept.
    logs = full.again(FULL, "after_review/sudoku_0.02")
    assert logs == {"sudoku_full_0.02_403.log": True}
    texts, lines = full.read(folder / "sudoku_0.02" / "sudoku_full_0.02_403.log")
    assert texts[0] == f"{SUDOKU_HEAD.format('0.02')}, size full, give_up 0.0, device cuda"
    kept = [line for line in lines if "kept" in line]
    other = full.read(FULL / "again" / "sudoku_0.02" / "sudoku_full_0.02_403.log")[1]
    assert len(kept) == 1 and kept == [line for line in other if "kept" in line]
    result = full.sudoku(folder / "sudoku_0.02", "sudoku_0.02")
    assert (result["ran"], result["passed"]) == (1, 1)
    assert result["seeds"][403]["model"] == "fine"
    ends = (folder / "sudoku_0.02" / "sudoku.end").read_text().splitlines()
    assert len(ends) == 2 and ends[0].startswith("seed 403: exit 0, passed 1, 2027-01-02T")
    assert (
        "`sudoku_0.02`: the checks of the seed 403 with the share 0.02 and no stop check "
        "again, from the file that its first run kept. Its log has the lines of its first "
        "run, but for the numbers of seconds and the line with the name of the kept file."
    ) in text
    # The commit of the code of these runs is in the branch of the text.
    assert "`logs/full/again/after_review` has runs with the code of the commit `fb66b62`" in text


def test_the_second_run_of_the_maze_of_the_full_size_has_the_lines_of_the_first(full):
    """`logs/full/again/maze` has the run of `full_maze.sh` itself."""
    logs = full.again(FULL, "maze")
    assert sorted(logs) == [f"maze_full_0.02_{seed}.log" for seed in full.MAZE_SEEDS]
    assert all(logs.values())
    first, second = full.maze(FULL / "maze"), full.maze(FULL / "again" / "maze")
    assert second["passed"] == first["passed"] == 9 and second["parts"] == first["parts"]
    assert all(one["reason"] is None for one in second["seeds"].values())
    # The file of the ends is that of the script: the two sizes of each seed.
    ends = (FULL / "again" / "maze" / "maze.end").read_text().splitlines()
    assert len(ends) == 13 and ends[-1] == "Sat Jan  2 09:18:47 UTC 2027"
    for text, (seed, one) in zip(ends, second["seeds"].items()):
        passed = f"{int(one['large'])} {int(one['small'])}"
        assert text.startswith(
            f"seed {seed}: exit 0, passed at 16 by 16 and at the small size: {passed}, "
        )
    assert (
        "`maze`: the 12 trainings of the maze again, on 2027-01-02. Each of the "
        f"{sum(logs.values())} logs has the lines of its first run, but for the numbers of "
        "seconds."
    ) in text_of()
    # The seconds are not the same: the logs are of two runs.
    texts = [
        (FULL / folder / "maze_full_0.02_1200.log").read_text() for folder in ("maze", "again/maze")
    ]
    assert texts[0] != texts[1]
