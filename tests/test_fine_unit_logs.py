"""Tests of the counter of the comparison of `experiments/fine_unit` (`compare.py`), of
its two launch scripts, of the logs of the trainings and of the numbers of the text."""

import importlib.util
import json
import os
import re
import shutil
import subprocess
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
