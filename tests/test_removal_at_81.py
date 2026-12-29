"""Tests of `experiments/removal_at_81`: the script that trains the removal of candidates
from the count with other options of its training, the script of the runs, and what the
text says of the logs and of the notes."""

import dataclasses
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_forced_count_logs import flat_of, number, part_of, span, table_under
from test_removal_rule import run
from test_targets_at_once import scripts  # noqa: F401

from bdh_sudoku.backtracking import inner

FOLDER = Path(__file__).resolve().parent.parent / "experiments" / "removal_at_81"
START = "$ OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
START = f"{START} PYTHONPATH=../../src python "
SCRIPT = "training_options.py"
HARDER = "../removal_from_count/harder.py"
FULL = "size=full task=sudoku lesson=15000 random=200000 few=400000 marks=1 forced=1"
CARD = "pool=24 compare=500 share=0.0 device=cuda workers=24 threads=12"
HEAD = "full size, task sudoku, {'random': 200000, 'few': 400000}"
# The seeds of the runs `plain`. The seed 400 chose the settings. The three others ran
# after it, and chose nothing.
PLAIN_SEEDS = (400, 401, 402, 403)
# The options of the chain `writes` in each training, as the first line of its output
# has them, and the arguments that give them.
OPTIONS = {
    "run_400": ("returns=8 rate=0.005", "options {'excite': False, 'returns': 8, 'rate': 0.005}"),
    "cost_400": ("cost=1e-4 rate=0.005", "cost 0.0001, options {'excite': False, 'rate': 0.005}"),
    "plain_400": ("", "options {'excite': False}"),
    # The run `plain_400` with three other seeds, after it.
    **{f"plain_{seed}": ("", "options {'excite': False}") for seed in PLAIN_SEEDS[1:]},
}
# The seeds of the counts of the group `harder`: one for each seed of a run `plain`.
HARDER_SEEDS = PLAIN_SEEDS
# The runs of each group of `runs.sh`, in the order of the script: the script and the
# arguments.
GROUPS = {
    **{
        name: {
            name: (
                SCRIPT,
                f"{given} tries=1 {FULL} {CARD} seeds={name[-3:]} notes=notes/{name}.txt".strip(),
            )
        }
        for name, (given, _) in OPTIONS.items()
    },
    "harder": {
        f"harder_{seed}": (HARDER, f"{FULL} seed={seed} workers=16") for seed in HARDER_SEEDS
    },
}
RUNS = {name: found for group in GROUPS.values() for name, found in group.items()}
# The states of a lesson and of a test of a run, and those that are not drawn.
LESSON, TEST, MADE = 765_888, 285_888, 165_888


@pytest.fixture(scope="module")
def options(scripts):  # noqa: F811
    """The script `training_options.py` of the experiment, as a module. It imports the
    training script by its name, so it is loaded while the folders of `scripts` are on
    the path."""
    kept = sys.modules.pop("training_options", None)
    sys.path.insert(0, str(FOLDER))
    try:
        yield importlib.import_module("training_options")
    finally:
        sys.path.remove(str(FOLDER))
        sys.modules.pop("training_options", None)
        if kept is not None:
            sys.modules["training_options"] = kept


def test_the_script_with_other_options_of_the_training(
    options, scripts, monkeypatch, capsys  # noqa: F811
):
    """The script runs the training script with `ruled=1` and with the chain `writes` of
    its arguments `returns`, `rate`, `eps`, `cost` and `tries`. Nothing else of the chain
    changes."""
    learn, calls = scripts["learn"], []
    assert options.learn is learn
    # The example of the text of the script has the task of the runs: the training script
    # has another task if the arguments name none.
    (example,) = [line.split() for line in options.__doc__.splitlines() if "python " in line]
    assert example[:2] == ["python", SCRIPT] and "task=sudoku" in example
    assert "task=sudoku" in FULL.split()

    def made_up(size, given, tasks_of, chains, **named):
        calls.append((named["problems"]["sudoku"], chains["sudoku"]))
        return {}, []

    monkeypatch.setattr(inner, "train", made_up)
    rest = ("size=small", "task=sudoku", "seeds=2", "lesson=30", "chains=writes", "workers=1")
    text = "small size, task sudoku, {'random': 200000, 'few': 100000}, device cpu, lesson 30"
    text = f"{text}, compare 0, share 0.3, chains writes, ruled 1"
    kept = dict(inner.RULED_WRITES.options)
    new = {"returns", "rate", "eps"}
    assert kept and not new & set(kept) and inner.RULED_WRITES.tries is None
    given = ("returns=8", "rate=0.005", "eps=1e-3", "tries=1")
    lines = run(options, monkeypatch, capsys, *given, *rest)
    mine = kept | {"returns": 8, "rate": 0.005, "eps": 0.001}
    assert lines == [f"chain writes, options {mine}, trainings 1", text]
    ((record, chains),) = calls
    assert record.ruled is True
    assert chains == (
        dataclasses.replace(inner.RULED_WRITES, tries=1, options=tuple(mine.items())),
    )
    # The options go to the training of the chain: the function has them.
    assert new <= set(inspect.signature(inner.learn).parameters)
    # Without the four arguments, the chain is that of a lesson with the count, with
    # the trainings of its method.
    calls.clear()
    lines = run(options, monkeypatch, capsys, *rest, "ruled=1")
    assert lines == [f"chain writes, options {kept}, trainings {inner.SHARED['tries']}", text]
    assert calls[0][1] == (inner.RULED_WRITES,)
    # Another cost of the size of a weight: the first line has it, and the chain.
    calls.clear()
    assert inner.RULED_WRITES.cost == 1e-3
    lines = run(options, monkeypatch, capsys, "cost=1e-4", "returns=8", "tries=1", *rest)
    some = kept | {"returns": 8}
    assert lines[0] == f"chain writes, cost 0.0001, options {some}, trainings 1"
    assert calls[0][1] == (
        dataclasses.replace(inner.RULED_WRITES, tries=1, cost=1e-4, options=tuple(some.items())),
    )
    calls.clear()
    assert run(options, monkeypatch, capsys, "cost=1e-3", *rest)[0] == (
        f"chain writes, options {kept}, trainings {inner.SHARED['tries']}"
    )
    assert calls[0][1] == (inner.RULED_WRITES,)
    # One of the four alone.
    calls.clear()
    assert run(options, monkeypatch, capsys, "returns=0", *rest)[0] == (
        f"chain writes, options {kept | {'returns': 0}}, trainings {inner.SHARED['tries']}"
    )
    one = tuple((kept | {"returns": 0}).items())
    assert calls[0][1] == (dataclasses.replace(inner.RULED_WRITES, options=one),)
    # Wrong arguments end the script with the reason, and train nothing.
    calls.clear()
    numbers = "The arguments `returns` and `tries` are whole numbers"
    numbers = f"{numbers}, and `rate`, `eps` and `cost` are numbers."
    wrong = {
        ("returns=1.5",): numbers,
        ("tries=two",): numbers,
        ("rate=fast",): numbers,
        ("returns=-1",): "The argument `returns` is 0 or more.",
        ("rate=0",): "The argument `rate` is above 0.",
        ("rate=nan",): "The argument `rate` is above 0.",
        ("rate=inf",): "The argument `rate` is above 0.",
        ("eps=small",): numbers,
        ("eps=0",): "The argument `eps` is above 0.",
        ("eps=-1e-3",): "The argument `eps` is above 0.",
        ("eps=nan",): "The argument `eps` is above 0.",
        ("cost=low",): numbers,
        ("cost=-1e-4",): "The argument `cost` is 0 or more.",
        ("cost=nan",): "The argument `cost` is 0 or more.",
        ("cost=inf",): "The argument `cost` is 0 or more.",
        ("tries=0",): "The argument `tries` is 1 or more.",
        ("ruled=0",): "The script is for a lesson with the count: `ruled` is 1.",
        ("rate=1", "rate=2"): "The argument `rate` is there twice.",
        ("depth=3",): "The script has no argument `depth`.",
    }
    for given, reason in wrong.items():
        with pytest.raises(SystemExit) as stopped:
            run(options, monkeypatch, capsys, *given, *rest)
        assert str(stopped.value) == reason
    assert not calls


def calls_of(tmp_path, *groups):
    """Run `runs.sh` as bash runs it, from another folder, with a made-up `run.sh` beside
    it and with the graphics card 0. Return how it ends and its calls: for each one, the
    graphics cards that it sees and its arguments."""
    shutil.copy(FOLDER / "runs.sh", tmp_path / "runs.sh")
    stub = tmp_path / "run.sh"
    line = 'echo "${CUDA_VISIBLE_DEVICES-none}|$*" >> "$(dirname "$0")/calls.txt"'
    stub.write_text(f"#!/usr/bin/env bash\n{line}\n")
    stub.chmod(0o755)
    calls = tmp_path / "calls.txt"
    calls.unlink(missing_ok=True)
    done = subprocess.run(
        ["bash", str(tmp_path / "runs.sh"), *groups],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        cwd="/", capture_output=True, text=True, check=False,
    )
    found = calls.read_text().splitlines() if calls.exists() else []
    return (done.returncode, done.stdout, done.stderr), found


def test_the_script_of_the_runs_calls_each_run(tmp_path):
    """`runs.sh` calls each run of the logs once, in the order of its groups, with its
    whole command. A training sees the graphics card, and a count does not. The script
    takes away the file of notes of a training before it, and no other file. With the
    names of groups, it calls the runs of these groups only."""
    notes = tmp_path / "notes"
    wanted = {
        group: [
            f"{'' if group == 'harder' else '0'}|{name} {script} {given}"
            for name, (script, given) in runs.items()
        ]
        for group, runs in GROUPS.items()
    }
    names = [f"{name}.txt" for name in OPTIONS]
    for group in ([], *([name] for name in GROUPS), ["harder", *OPTIONS]):
        shutil.rmtree(notes, ignore_errors=True)
        notes.mkdir()
        for name in (*names, "harder_400.txt", "other.txt"):
            (notes / name).write_text("before\n")
        end, calls = calls_of(tmp_path, *group)
        assert end == (0, "", "")
        assert calls == [line for name in group or GROUPS for line in wanted[name]]
        gone = {f"{name}.txt" for name in group or GROUPS} & set(names)
        assert sorted(path.name for path in notes.iterdir()) == sorted(
            {*names, "harder_400.txt", "other.txt"} - gone
        )
        assert sorted(item.name for item in tmp_path.iterdir()) == [
            "calls.txt", "notes", "run.sh", "runs.sh",
        ]
    assert len(RUNS) == len(OPTIONS) + len(HARDER_SEEDS) == 10
    # A name that is no group ends the script before a run.
    for name in ("run_401", "cost_401", "plain_399", "plain_404", "plain_4000", "full"):
        end, calls = calls_of(tmp_path, "harder", name)
        assert end == (1, "", f"There is no group {name}.\n") and calls == []
    # The run script is that of the earlier experiments, with one more setting: the
    # memory of the card in segments that can grow.
    mine = (FOLDER / "run.sh").read_text()
    theirs = (FOLDER.parent / "forced_count" / "run.sh").read_text()
    setting = "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    assert f"export {setting}\n" in mine and "PYTORCH" not in theirs
    command = [line for line in mine.splitlines() if 'python "$script"' in line]
    assert command == [line for line in theirs.splitlines() if 'python "$script"' in line]
    assert len(command) == 1


def read(name):
    """Return the lines of a log after its head, as dictionaries. The first line is the
    command of the run. A training then has the options of its chain `writes`. The head
    has the arguments."""
    script, given = RUNS[name]
    command, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    assert command == f"{START}{script} {given}"
    seed = int(name[-3:])
    if script == SCRIPT:
        assert lines.pop(0) == f"chain writes, {OPTIONS[name][1]}, trainings 1"
        told = f"{HEAD}, device cuda, lesson 15000, compare 500, share 0.0"
        told = f"{told}, chains writes,conflict,naked, marks 1, forced 1, ruled 1, pool 24"
    else:
        told = f"{HEAD}, lesson 15000, seed {seed}, marks 1, forced 1"
    assert lines.pop(0) == told
    lines = [json.loads(line) for line in lines]
    assert all(line["seed"] == seed for line in lines)
    return lines


def checks_of(name):
    """The checks of the first chain of a training, from its notes: the step, the part of
    the training and the number of wrong states of the lesson of each. The first chain is
    `writes`. Its checks end at the first line of the notes that is no check."""
    found = []
    for line in (FOLDER / "notes" / f"{name}.txt").read_text().splitlines():
        line = json.loads(line)
        assert line["seed"] == int(name[-3:])
        if "state" not in line:
            break
        state = line["state"]
        found.append((state["step"], state["part"], state["mistakes"]))
    return found


def jumps_of(checks, last=None):
    """The steps of the jumps of the main part of a training, up to a last step. A jump
    is a check with more than a tenth of the states of the lesson wrong, when one of the
    two checks before it had fewer than 1,000. Jumps that are 500 steps apart or less are
    one."""
    main = [(step, wrong) for step, part, wrong in checks if part == "grow"]
    main = [(step, wrong) for step, wrong in main if last is None or step <= last]
    found = []
    for place in range(1, len(main)):
        step, wrong = main[place]
        before = min(wrong for _, wrong in main[max(0, place - 2) : place])
        if 10 * wrong > LESSON and before < 1000 and not (found and step - found[-1] <= 500):
            found.append(step)
    return found


def cost_at(step):
    """The share of the cost of the size of a weight at a step of the main part of the
    chain `writes`: none in the first share `late` of the steps, then a line up to the
    whole cost at two times that share."""
    first = inner.SHARED["late"] * inner.RULED_WRITES.steps
    return min(1.0, max(0.0, step / first - 1))


def test_a_jump_is_a_check_far_above_a_low_one():
    """The rule of a jump on made-up checks: the check before or the one before that is
    under 1,000, the check is above a tenth of the lesson, and two jumps that are 500
    steps apart or less are one."""
    tenth = LESSON // 10 + 1

    def of(*wrong, part="grow"):
        return [(250 * (place + 1), part, count) for place, count in enumerate(wrong)]

    assert jumps_of(of(999, tenth)) == [500]
    assert jumps_of(of(1000, tenth)) == [] and jumps_of(of(999, tenth - 1)) == []
    assert jumps_of(of(tenth)) == []
    assert jumps_of(of(0, 5000, tenth)) == [750] and jumps_of(of(0, 5000, 5000, tenth)) == []
    assert jumps_of(of(0, tenth, 0, tenth)) == [500]
    assert jumps_of(of(0, tenth, 0, 0, tenth)) == [500, 1250]
    assert jumps_of(of(0, tenth, 0, 0, tenth), last=1000) == [500]
    assert jumps_of(of(0, tenth, part="calm")) == []
    assert (cost_at(36_000), cost_at(54_000), cost_at(72_000), cost_at(99_000)) == (0, 0.5, 1, 1)


def test_the_first_run_was_stopped_when_its_wrong_states_rose_with_the_cost():
    """What the text says of the run `run_400`, from its log and its notes: its checks
    and its jumps up to the step 40,000, the last check with no wrong state, and the
    checks before the stop."""
    assert read("run_400") == []
    checks = checks_of("run_400")
    assert [step for step, _, _ in checks] == list(range(250, 45_001, 250))
    assert {part for _, part, _ in checks} == {"grow"}
    wrong = {step: count for step, _, count in checks}
    early = [count for step, count in wrong.items() if step <= 40_000]
    assert (len(early), early.count(0)) == (160, 68)
    jumps = jumps_of(checks, 40_000)
    assert jumps == jumps_of(checks) == [9250, 16750, 23750, 27250, 32000]
    # The checks with more than 1,000 wrong states from a jump to the next check under it.
    above = []
    for jump in jumps:
        steps = range(jump, 45_001, 250)
        above.append(next(place for place, step in enumerate(steps) if wrong[step] < 1000))
    assert above == [15, 2, 1, 1, 2]
    assert max(step for step, count in wrong.items() if count == 0) == 40_500
    assert cost_at(40_500) == 1 / 8 and cost_at(36_000) == 0
    late = [count for step, count in wrong.items() if step >= 42_750]
    assert (len(late), min(late), max(late)) == (10, 12_290, 24_374)
    assert (round(cost_at(42_750), 2), cost_at(45_000)) == (0.19, 0.25)
    text = flat_of(FOLDER / "README.md")
    for sentence in (
        "The run `run_400` (the seed 400, `returns=8 rate=0.005`) was stopped by hand at its"
        " step 45,000.",
        "Up to the step 40,000, 68 of its 160 checks had no wrong state, and it had 5 jumps.",
        "After the first jump, at the step 9,250, 15 checks had more than 1,000 wrong states."
        " After each of the other four, one or two had.",
        "The last check with no wrong state was at the step 40,500, where the cost was an"
        " eighth of its whole size.",
        "The 10 checks from the step 42,750 to the stop had 12,290 to 24,374 wrong states, at"
        " 0.19 to 0.25 of the cost.",
    ):
        assert sentence in text, sentence


def others_are_solved(conflict, naked):
    """The chains `conflict` and `naked` of a run are solved by their first training: no
    wrong state in the lesson and in the test of each."""
    for line, count in ((conflict, 133_333), (naked, 41_472)):
        assert line["exact"] is True and line["tried"] == [{"fits": True, "wrong": 0}]
        assert (line["examples"], line["wrong_examples"]) == (count, 0)
        assert line["test_examples"] > 0 and line["test_wrong_examples"] == 0


def plain_run(seed):
    """The numbers of a run `plain` that the texts have, from its log and its notes, with
    the checks that they are what the bars ask for."""
    writes, conflict, naked, puzzles = read(f"plain_{seed}")
    assert [line["chain"] for line in (writes, conflict, naked)] == ["writes", "conflict", "naked"]
    # The first bar: one training, and no wrong state in the lesson and in the test.
    assert writes["exact"] is True and writes["trainings"] == 1
    assert writes["tried"] == [{"fits": True, "wrong": 0}]
    assert (writes["examples"], writes["wrong_examples"]) == (LESSON, 0)
    assert (writes["test_examples"], writes["test_wrong_examples"]) == (TEST, 0)
    _, test = read(f"harder_{seed}")
    assert test["seen"]["states"] == writes["test_seen"] and test["states"] == TEST
    # The second bar, and the third: an answer for each puzzle, and no wrong one.
    others_are_solved(conflict, naked)
    learned, by_hand = puzzles["learned"], puzzles["sudoku"]
    for model in (learned, by_hand):
        assert (model["stopped"], model["grid"], model["answer"], model["wrong"]) == (
            puzzles["puzzles"], puzzles["puzzles"], puzzles["puzzles"], 0,
        )
    ((block, places),), ((same, in_use),) = writes["places"].items(), writes["in_use"].items()
    assert block == same == "hidden_row+hidden_column+hidden_box"
    hours, minutes = divmod(round(writes["seconds"] / 60), 60)
    return {
        "seen": writes["test_seen"], "new": TEST - writes["test_seen"],
        "more": test["more"]["states"] - test["more"]["seen"],
        "puzzles": puzzles["puzzles"], "learned": learned, "by_hand": by_hand,
        "places": places, "in_use": in_use, "time": f"{hours} hours {minutes} minutes",
    }


def third_run():
    """The numbers of the run `plain_400` that the texts have."""
    return plain_run(400)


def parts_of(name):
    """The checks of the training of `writes` of a run that ran to its end, by the parts of
    the training: the main part by its steps, the calm part, and the two stages of the
    rounding. A stage has the 20 checks of its pull to whole numbers, the wrong states of
    its whole numbers, and the 20 checks of its repair if it has one. A repair starts
    with the wrong states of the whole numbers, and the weights after the last stage have
    no repair."""
    checks = checks_of(name)
    groups = []
    for step, part, count in checks:
        if not groups or groups[-1][0] != part or part == "round":
            groups.append((part, []))
        groups[-1][1].append((step, count))

    def counts_of(group, steps):
        """The wrong states of the checks of a part, which has each of its steps one
        time and in their order."""
        assert [step for step, _ in group] == list(steps)
        return [count for _, count in group]

    (grow, main), (calm, calmed), *rest = groups
    assert (grow, calm) == ("grow", "calm")
    main = dict(zip(range(250, 120_000, 250), counts_of(main, range(250, 120_000, 250))))
    calmed = counts_of(calmed, range(120_000, 122_000, 250))
    stages, begin = [], 122_000
    while rest:
        (harden, pulled), (rounded, whole), *rest = rest
        assert (harden, rounded) == ("harden", "round")
        pulled = counts_of(pulled, range(begin, begin + 5000, 250))
        (whole,) = counts_of(whole, [begin + 5000])
        stage = {"pull": pulled, "whole": whole, "repair": None}
        begin += 5000
        if rest and rest[0][0] == "adapt":
            stage["repair"] = counts_of(rest.pop(0)[1], range(begin, begin + 5000, 250))
            assert stage["repair"][0] == stage["whole"] > 0
            begin += 5000
        stages.append(stage)
    # The first stage is for the weights of the inner neurons, the second for the output
    # weights: the notes say which weights a stage makes whole numbers.
    assert rounded_of(name) == [["hidden"], ["writes"]]
    assert len(stages) == 2 and stages[1]["repair"] is None
    return {"main": main, "calm": calmed, "stages": stages}


def rounded_of(name):
    """The weights that each stage of the rounding of the first chain of a training makes
    whole numbers, from its notes, in the order of the stages."""
    found = []
    for line in (FOLDER / "notes" / f"{name}.txt").read_text().splitlines():
        line = json.loads(line)
        if "state" not in line:
            break
        if line["state"]["part"] == "round":
            found.append(line["state"]["weights"])
    return found


def test_the_third_run_meets_the_three_bars():
    """What the text says of the run `plain_400`, from its log and its notes: the three
    bars, the checks of each part of its training of `writes`, and what the text says of
    the first run with these settings."""
    found = third_run()
    assert (found["seen"], found["new"], found["more"]) == (172_503, 113_385, 20_956)
    assert (found["puzzles"], found["places"], found["in_use"]) == (500, 4131, 3159)
    assert (found["learned"]["guesses"], found["learned"]["rounds"]) == (1.12, 272.6)
    assert (found["by_hand"]["guesses"], found["by_hand"]["rounds"]) == (1.67, 309.76)
    assert found["time"] == "2 hours 21 minutes"
    checks = checks_of("plain_400")
    parts = [part for place, (_, part, _) in enumerate(checks) if checks[place - 1][1] != part]
    assert parts == ["grow", "calm", "harden", "round", "harden", "round"]
    main = {step: count for step, part, count in checks if part == "grow"}
    assert list(main) == list(range(250, 120_000, 250))
    none = [step for step, count in main.items() if count == 0]
    assert (len(main), len(none), none[-1]) == (479, 10, 60_000)
    assert len(jumps_of(checks)) == 22 and len(jumps_of(checks, 40_000)) == 8
    after = [count for step, count in main.items() if step > 60_000]
    assert (len(after), min(after), max(after)) == (239, 267, 172_809)
    assert sum(10 * count > LESSON for count in after) == 98
    # From the step 60,000 on: the checks with few wrong states, and the check after each.
    steps = [step for step, count in main.items() if step >= 60_000 and count < 3000]
    assert len(steps) == 27 and all(step + 250 in main for step in steps)
    assert sum(10 * main[step + 250] > LESSON for step in steps) == 25
    calm = [count for _, part, count in checks if part == "calm"]
    assert (len(calm), min(calm), max(calm)) == (8, 5506, 156_484)
    place = [place for place, (_, part, _) in enumerate(checks) if part == "round"]
    assert len(place) == 2 and place[1] == len(checks) - 1
    first = [count for _, part, count in checks[: place[0]] if part == "harden"]
    second = [count for _, _, count in checks[place[0] + 1 : place[1]]]
    assert first == [10_817] + 19 * [0] and second == 20 * [0]
    assert {part for _, part, _ in checks[place[0] + 1 : place[1]]} == {"harden"}
    assert [checks[at][2] for at in place] == [0, 0]
    text = flat_of(FOLDER / "README.md")
    for sentence in (
        "The first is the run `plain_400`: the seed 400 and the settings of 16 cells. It"
        " meets the three bars of section 2.",
        "113,385 states of the test are not in the lesson. In 20,956 of them the count"
        " removes more than the two sentences.",
        "The learned model gives the answer of each of its 500 puzzles, with a mean of 1.12"
        " guesses. The hand-written model has a mean of 1.67 guesses on these puzzles.",
        "10 of its 479 checks had no wrong state, the last of them at the step 60,000, and it"
        " had 22 jumps. Of the 239 checks after the step 60,000, 98 had more than 10% wrong"
        " states.",
        "Its 8 checks had 5,506 to 156,484 wrong states.",
        "The first check of its 5,000 steps had 10,817 wrong states, and the 19 others had"
        " none.",
        "Each of the 20 checks of its 5,000 steps had no wrong state. The whole-number weights"
        " then had no wrong state in the 765,888 states of the lesson (the first bar, the"
        " lesson).",
        "No state of the 285,888 states of the test is wrong (the first bar, the test)."
        " 172,503 of them are in the lesson, and 113,385 are not. In 20,956 of the states that"
        " are not in the lesson, the count removes more than the two sentences",
        "It gives the answer of each of the 500 puzzles (the third bar), with a mean of 1.12"
        " guesses and 272.6 rounds. The hand-written model, with the two sentences, has a mean"
        " of 1.67 guesses and 309.76 rounds on these puzzles.",
        "3,159 of the 4,131 places of the inner neurons of `writes` are in use.",
        "The training of `writes` took 2 hours 21 minutes.",
        "In the two stages of the rounding the cost is off, and 39 of their 40 checks had no"
        " wrong state.",
        # The first run of the text, with these settings: its main part is this one.
        "10 of the 479 checks of the main part had no wrong state, the last of them at the"
        " step 60,000. Each check after it had 267 to 172,809 wrong states.",
        "The first 40,000 steps had 8 jumps.",
        "From the step 60,000 on, 27 checks had fewer than 3,000 wrong states. 25 of them had"
        " a check with more than 10% wrong states right after them.",
    ):
        assert sentence in text, sentence
    assert first.count(0) + second.count(0) == 39 and len(first) + len(second) == 40
    # The trainings at 16 cells that did not give right whole numbers.
    logs = FOLDER.parent / "removal_from_count" / "logs"
    tried = []
    for pool in (8, 16):
        for seed in range(400, 406):
            lines = (logs / f"pool{pool}_{seed}.log").read_text().splitlines()
            tried += [json.loads(line) for line in lines if line.startswith("{")][0]["tried"]
    assert (len(tried), sum(not one["fits"] for one in tried)) == (21, 9)
    assert "At 16 cells, 9 of the 21 trainings of `../removal_from_count` did not give" in text
    the_runs_with_three_other_seeds()


def training_row(seed):
    """The row of a run `plain` in the table of the trainings of `writes`, from its notes
    and its log."""
    name = f"plain_{seed}"
    parts, checks, found = parts_of(name), checks_of(name), plain_run(seed)
    main = parts["main"]
    none = [step for step, count in main.items() if count == 0]
    after = [count for step, count in main.items() if step > 60_000]
    above = sum(10 * count > LESSON for count in after)
    inner_stage, output_stage = parts["stages"]
    pulled = inner_stage["pull"] + output_stage["pull"]
    wrong = [number(count) for count in pulled if count]
    assert len(pulled) == 40 and wrong and output_stage["whole"] == 0
    repair = "none"
    if inner_stage["repair"]:
        # A repair ends with no wrong state: each of its checks after the first has none.
        assert inner_stage["repair"][1:] == 19 * [0]
        repair = f"{number(250 * len(inner_stage['repair']))} steps"
    else:
        assert inner_stage["whole"] == 0
    return (
        f"| `{name}` | {len(none)} of {len(main)} | {number(none[-1])} "
        f"| {len(jumps_of(checks))} | {above} of {len(after)} | {span(parts['calm'])} "
        f"| {len(wrong)} of {len(pulled)}: {' and '.join(wrong)} "
        f"| {number(inner_stage['whole'])} | {repair} "
        f"| {number(found['in_use'])} of {number(found['places'])} | {found['time']} |"
    )


def bars_row(seed):
    """The row of a run `plain` in the table of the bars. `plain_run` checks the bars."""
    found = plain_run(seed)
    learned, by_hand = found["learned"], found["by_hand"]
    return (
        f"| `plain_{seed}` | 0 of {number(LESSON)} | 0 of {number(TEST)} "
        f"| {number(found['new'])} | {number(found['more'])} | solved "
        f"| {found['puzzles']} of {found['puzzles']} | {learned['guesses']} "
        f"| {by_hand['guesses']} | {learned['rounds']} | {by_hand['rounds']} |"
    )


TRAININGS = (
    "| Run | Checks of the main part with no wrong state | The last of them, at the step "
    "| Jumps | Checks after the step 60,000 with more than 10% wrong states "
    "| Wrong states at a check of the calm part | Checks of the rounding with a wrong "
    "state, and their wrong states | Wrong states of the whole-number weights of the inner "
    "neurons | Repair | Places in use | Time of the training |"
)
BARS = (
    "| Run | Wrong states, lesson | Wrong states, test | States of the test that are not "
    "in the lesson | Of them, the count removes more | `conflict`, `naked` "
    "| Answers of the learned model | Guesses, learned | Guesses, hand-written "
    "| Rounds, learned | Rounds, hand-written |"
)


def the_runs_with_three_other_seeds():
    """What the text says of the three runs after `plain_400`, which have its settings and
    the seeds 401, 402 and 403: the two tables, and the sentences on the four runs. Each
    run meets the three bars (`plain_run`)."""
    text = (FOLDER / "README.md").read_text()
    flat = flat_of(FOLDER / "README.md")
    table = table_under(text, "### The training of `writes` in each run")
    assert table == [TRAININGS, "|" + " --- |" * 11, *map(training_row, PLAIN_SEEDS)]
    table = table_under(text, "### The three bars in each run")
    assert table == [BARS, "|" + " --- |" * 11, *map(bars_row, PLAIN_SEEDS)]
    later = PLAIN_SEEDS[1:]
    assert later == (401, 402, 403)
    found = {seed: plain_run(seed) for seed in PLAIN_SEEDS}
    parts = {seed: parts_of(f"plain_{seed}") for seed in PLAIN_SEEDS}
    above, clean, most, repaired = [], [], [], []
    for seed in PLAIN_SEEDS:
        after = [count for step, count in parts[seed]["main"].items() if step > 60_000]
        assert len(after) == 239
        above.append(sum(10 * count > LESSON for count in after))
        inner_stage, output_stage = parts[seed]["stages"]
        pulled = inner_stage["pull"] + output_stage["pull"]
        assert pulled[0] > 0 and len(pulled) == 40
        clean.append(pulled.count(0))
        most.append(pulled[0])
        if inner_stage["repair"]:
            repaired.append((seed, inner_stage["whole"]))
    # One run has a repair: `training_row` checks that it ends with no wrong state.
    assert repaired == [(402, 3)]
    learned = [found[seed]["learned"]["guesses"] for seed in PLAIN_SEEDS]
    by_hand = [found[seed]["by_hand"]["guesses"] for seed in PLAIN_SEEDS]
    rounds = [found[seed]["learned"]["rounds"] for seed in PLAIN_SEEDS]
    hand_rounds = [found[seed]["by_hand"]["rounds"] for seed in PLAIN_SEEDS]
    assert all(one < other for one, other in zip(learned, by_hand, strict=True))
    assert all(one < other for one, other in zip(rounds, hand_rounds, strict=True))
    assert {found[seed]["puzzles"] for seed in PLAIN_SEEDS} == {500}
    new = [found[seed]["more"] for seed in later]
    # The short result and this section say the result.
    assert flat.count("Each of the three runs meets the three bars.") == 2
    for sentence in (
        "with the seeds 401, 402 and 403.",
        f"In {span(new)} states of a test that are not in the lesson, the count removes more"
        " than the two sentences, and the whole-number weights give each target there.",
        f"In each of the four runs, {min(above)} to {max(above)} of the 239 checks after the"
        " step 60,000 had more than 10% wrong states.",
        f"In each of the four runs, {min(clean)} or {max(clean)} of the 40 checks of the two"
        " stages of the rounding had no wrong state. The first check of the rounding had"
        f" {span(most)} wrong states.",
        "The whole-number weights of the inner neurons of `plain_402` were wrong in 3 states"
        " of its lesson. The 5,000 steps of the repair came then, and each of their checks"
        " after the first had no wrong state. The three other runs had no repair.",
        f"The learned models have a mean of {min(learned)} to {max(learned)} guesses, and the"
        f" hand-written model has a mean of {min(by_hand)} to {max(by_hand)} on the same"
        " puzzles. Each learned model has fewer guesses and fewer rounds in the mean than"
        " the hand-written model on its puzzles.",
    ):
        assert sentence in flat, sentence


MAIN = "### The count of the removal at 81 cells"


def test_the_main_text_of_the_removal_at_81_cells():
    """The section of the main text has the numbers of the logs and of the notes, the
    list of the tests of the main text has the tests of this file, and a line of the
    section has 100 characters at most."""
    path = FOLDER.parent.parent / "README.md"
    part, found = part_of(path, MAIN), third_run()
    learned, by_hand = found["learned"], found["by_hand"]
    lost = json.loads((FOLDER / "notes" / "cost_400.txt").read_text().splitlines()[528])
    assert lost["state"]["part"] == "round" and lost["state"]["mistakes"] == 303_530
    for sentence in (
        f"give each target of the {number(LESSON)} states of its lesson and of the"
        f" {number(TEST)} states of its test. {number(found['new'])} states of the test are"
        f" not in the lesson. In {number(found['more'])} of them the count removes more than"
        " the two sentences.",
        f"It gives the answer of each of {found['puzzles']} puzzles, with a mean of"
        f" {learned['guesses']} guesses and {learned['rounds']} rounds. The hand-written"
        f" model, with the two sentences, has a mean of {by_hand['guesses']} guesses and"
        f" {by_hand['rounds']} rounds on these puzzles.",
        "98 of the 239 checks after the step 60,000 had more than 10% wrong states. With the"
        " cost off, in the rounding, 39 of 40 checks had none.",
        f"its whole-number output weights were wrong in {number(lost['state']['mistakes'])}"
        " states.",
        "at 16 cells, 9 of 21 trainings did not.",
        "Each run has one training of the chain that removes candidates. The seed 400 chose"
        " the settings. Three runs with the seeds 401, 402 and 403 came after it, with no"
        " change.",
        "`experiments/removal_at_81/README.md` has the runs.",
    ):
        assert part.count(sentence) == 1, sentence
    later = [plain_run(seed) for seed in PLAIN_SEEDS[1:]]
    guesses = [one["learned"]["guesses"] for one in later]
    by_hand = [one["by_hand"]["guesses"] for one in later]
    told = "**Three more seeds give it too.** With the seeds 401, 402 and 403 and no other"
    told = f"{told} change, each training gives whole-number weights with no wrong state in"
    told = f"{told} its lesson and in its test. Each learned model gives the answer of each"
    told = f"{told} of its 500 puzzles, with a mean of {min(guesses)} to {max(guesses)}"
    told = f"{told} guesses. The hand-written model has {min(by_hand)} to {max(by_hand)}."
    assert part.count(told) == 1, told
    names = [name for name in globals() if name.startswith("test_")]
    assert len(names) == 10
    told = "Ten tests are for `experiments/removal_at_81/`: its scripts, its logs, its"
    assert flat_of(path).count(f"{told} notes and its text.") == 1
    lines = path.read_text().splitlines()
    first, last = lines.index(MAIN), lines.index("## Tests")
    assert first < last and not [line for line in lines[first:last] if len(line) > 100]


def test_the_second_run_fails_at_the_rounding_of_the_output_weights():
    """What the text says of the run `cost_400`, from its log and its notes: the checks of
    each part of its training of `writes`, the two roundings, the two other chains, and
    the puzzles."""
    writes, conflict, naked, puzzles = read("cost_400")
    assert [line["chain"] for line in (writes, conflict, naked)] == ["writes", "conflict", "naked"]
    assert writes["exact"] is False and writes["trainings"] == 1
    assert writes["tried"] == [{"stopped": "the stage of writes", "fits": False}]
    assert writes["examples"] == LESSON and "test_examples" not in writes
    checks = checks_of("cost_400")
    parts = [part for place, (_, part, _) in enumerate(checks) if checks[place - 1][1] != part]
    assert parts == ["grow", "calm", "harden", "round", "harden", "round"]
    main = {step: count for step, part, count in checks if part == "grow"}
    # The check of the step 120,000 is the first one of the calm part.
    assert list(main) == list(range(250, 120_000, 250))
    jumps = jumps_of(checks)
    assert jumps == [24_000, 30_000, 37_500, 40_500, 53_750]
    with_cost = [count for step, count in main.items() if 36_250 <= step <= 70_500]
    assert (len(with_cost), with_cost.count(0)) == (138, 127)
    assert round(cost_at(70_500), 2) == 0.96 and main[70_500] == 0
    after = [count for step, count in main.items() if step > 70_500]
    assert (len(after), min(after), max(after)) == (197, 1, 15_322)
    assert sum(count < 1000 for count in after) == 150
    calm = [count for _, part, count in checks if part == "calm"]
    assert (len(calm), min(calm), max(calm)) == (8, 36, 10_339)
    # The two stages of the rounding: the checks of the pull, then the whole numbers.
    place = [place for place, (_, part, _) in enumerate(checks) if part == "round"]
    assert len(place) == 2 and place[1] == len(checks) - 1
    first = [count for _, part, count in checks[: place[0]] if part == "harden"]
    second = [count for _, part, count in checks[place[0] + 1 : place[1]]]
    assert (len(first), first.count(0), max(first)) == (20, 16, 5)
    assert (len(second), second.count(0), sorted(second)[-1]) == (20, 19, 7428)
    assert {part for _, part, _ in checks[place[0] + 1 : place[1]]} == {"harden"}
    assert [checks[at][2] for at in place] == [0, 303_530]
    assert round(100 * 303_530 / LESSON) == 40 and 303_530 > inner.SHARED["give_up"] * LESSON
    assert [checks[at][0] - checks[at - 20][0] for at in place] == [5000, 5000]
    others_are_solved(conflict, naked)
    assert "learned" not in puzzles and puzzles["puzzles"] == 500
    assert puzzles["sudoku"] == {
        "stopped": 500, "grid": 500, "answer": 500, "wrong": 0, "guesses": 1.67,
        "rounds": puzzles["sudoku"]["rounds"],
    }
    hours, minutes = divmod(round(writes["seconds"] / 60), 60)
    assert (hours, minutes) == (2, 18)
    text = flat_of(FOLDER / "README.md")
    for sentence in (
        "The third run meets the three bars. The first two runs do not.",
        "It had 5 jumps, the last at the step 53,750.",
        "From the step 36,250 to the step 70,500 the cost grew to 0.96 of its whole size, and"
        " 127 of the 138 checks had no wrong state.",
        "Of the 197 checks after them, up to the end of the main part at the step 120,000,"
        " none had no wrong state: they had 1 to 15,322 wrong states, and 150 of them had"
        " fewer than 1,000.",
        "Its 8 checks had 36 to 10,339 wrong states.",
        "In the 5,000 steps before it, 16 of 20 checks had no wrong state, and the others had"
        " 5 at the most.",
        "The whole-number weights of the inner neurons then had no wrong state in the"
        " 765,888 states of the lesson.",
        "In the 5,000 steps before it, 19 of 20 checks had no wrong state, and one had 7,428."
        " The whole-number weights then were wrong in 303,530 states, 40% of the lesson,"
        " and the training stopped.",
        "`conflict` and `naked` are solved, each by its first training: no wrong state in the"
        " lesson and in the test of each (the second bar).",
        "The hand-written model gives the answer of each of the 500 puzzles, with a mean of"
        " 1.67 guesses.",
        "The training of `writes` took 2 hours 18 minutes.",
    ):
        assert sentence in text, sentence


def test_the_first_training_of_a_run_at_16_cells():
    """The count of the text in the logs of `../removal_from_count`, which have the cost
    of 1e-3: in how many of the 6 runs with 8 and with 16 spare units the first training
    of `writes` gave right whole numbers, and where each other first training stopped."""
    logs = FOLDER.parent / "removal_from_count" / "logs"
    assert inner.RULED_WRITES.cost == 1e-3
    fits = {}
    for pool in (8, 16):
        first = []
        for seed in range(400, 406):
            command, *lines = (logs / f"pool{pool}_{seed}.log").read_text().splitlines()
            assert f" seeds={seed} pool={pool} " in command and "cost=" not in command
            writes = [json.loads(line) for line in lines if line.startswith("{")][0]
            assert writes["chain"] == "writes" and writes["seed"] == seed
            first.append(writes["tried"][0])
        assert all(
            tried == {"fits": True, "wrong": 0}
            or tried == {"stopped": "the stage of writes", "fits": False}
            for tried in first
        )
        fits[pool] = sum(tried["fits"] for tried in first)
    assert fits == {8: 1, 16: 5}
    text = flat_of(FOLDER / "README.md")
    for sentence in (
        "With 8 spare units, the first training of a run gave right whole numbers in 1 of 6"
        " runs. With 16 spare units, it did in 5 of 6 runs.",
        "Each other first training failed in the rounding of the output weights.",
    ):
        assert sentence in text, sentence


def test_the_logs_are_the_runs_of_the_script():
    """The folder has the log of each run of the script and no other, and the notes of
    each training. Each log of another folder that names one of the three seeds that came
    after `plain_400` is a log of the small size."""
    assert sorted(path.name for path in (FOLDER / "logs").iterdir()) == sorted(
        f"{name}.log" for name in RUNS
    )
    assert sorted(path.name for path in (FOLDER / "notes").iterdir()) == sorted(
        f"{name}.txt" for name in OPTIONS
    )
    for name in RUNS:
        read(name)
    the_forms_of_a_seed_in_a_log()
    later, others = set(PLAIN_SEEDS[1:]), set()
    for path in sorted(FOLDER.parent.glob("*/logs/*.log")):
        text = path.read_text()
        if path.parent.parent != FOLDER and later & seeds_of(path, text):
            head = "\n".join(text.splitlines()[:4])
            assert "small size" in head and "full size" not in head, path
            others.add(f"{path.parent.parent.name}/{path.name}")
    # The search finds the logs at 16 cells that have these seeds.
    assert {f"removal_from_count/{name}_402.log" for name in ("earlier", "harder", "pool8")} <= (
        others
    )
    text = flat_of(FOLDER / "README.md")
    told = "In the other folders of this repository, each log that names one of the three"
    assert f"{told} seeds is a log of the small size." in text
    assert "(`other_regions/layouts.py`, `spare_places/fit.py`: the seeds 0 to N - 1)" in text
    assert sorted(COUNTED.items()) == [("other_regions", "layouts.py"), ("spare_places", "fit.py")]


# A seed in a log: after the word `seed` or `seeds`, one number or a list of numbers. A
# layout of regions has a seed too: `layout=133:20` is the layout of the seed 133.
SEED = re.compile(
    r"""seeds?['"]?[:= _]?\s*[\[(]?['"]?\d+(?:['"]?[,_]\s*['"]?\d+)*|layout=\d+"""
)
# The scripts that read `seeds=N` as the seeds 0 to N - 1, by their folder. The second
# line of a log of them says how many seeds it has: "full size: 150 seeds, trades ...".
COUNTED = {"other_regions": "layouts.py", "spare_places": "fit.py"}
COUNT = re.compile(r"size: (\d+) seeds\b")


def seeds_in(text):
    """The seeds that a text names, in the forms of the search."""
    return {int(seed) for found in SEED.findall(text) for seed in re.findall(r"\d+", found)}


def seeds_of(path, text):
    """The seeds of a log, from its name and its text. A log of a script that takes a
    number of seeds has the seeds 0 to that number less 1."""
    script = COUNTED.get(path.parent.parent.name)
    if script and f" {script} " in f"{text.splitlines()[0]} ":
        return {seed for count in COUNT.findall(text) for seed in range(int(count))}
    return seeds_in(f"{path.name}\n{text}")


def the_forms_of_a_seed_in_a_log():
    """The search for the seeds of a log reads each form that the logs of the repository
    have: a line of JSON, a Python dictionary, a list, an argument, a flag, plain words
    and the name of a file. Another number of a line is no seed."""
    for text, seeds in (
        ('{"seed": 401, "chain": "writes", "examples": 402}', {401}),
        ("{'seed': 402, 'steps': 403}", {402}),
        ("{'seed': '403', 'task': 'sudoku'}", {403}),
        ('{"lesson": {"seeds": [400, 401, 402], "states": 403}}', {400, 401, 402}),
        ('{"seeds": 401}', {401}),
        ("learn.py size=full seeds=400,401 lesson=403", {400, 401}),
        ("harder.py size=full seed=402 workers=16", {402}),
        ("python -m bdh_sudoku.backtracking.inner --shared --train --seed 403", {403}),
        ("cost=1e-3,ramp=0.3 | seed 401", {401}),
        ("sizes 8,4,4,1 seed 402, steps 403", {402}),
        ("seeds 400,401,402", {400, 401, 402}),
        ("module_check_writes_seed403.log", {403}),
        ("rate_guess_small_seeds_401_402.log", {401, 402}),
        ("cells.py size=full layout=401:20 seeds=0 chains=writes", {401, 0}),
        ("full size, 401 states, 403 examples", set()),
    ):
        assert seeds_in(text) == seeds, text
    # A script that takes a number of seeds: 404 seeds have the three seeds, and 401
    # seeds end at the seed 400.
    later = set(PLAIN_SEEDS[1:])
    for folder, script in COUNTED.items():
        path = FOLDER.parent / folder / "logs" / "made_up.log"
        for count, found in ((404, later), (401, set()), (150, set())):
            text = f"$ PYTHONPATH=../../src python {script} size=full seeds={count} workers=4"
            text = f"{text}\nfull size: {count} seeds, trades 4, 120 answers, limit 200\n"
            assert seeds_of(path, text) == set(range(count)), text
            assert seeds_of(path, text) & later == found, text
        # The same words in a log of another script are one seed.
        other = FOLDER.parent / "removal_from_count" / "logs" / "made_up.log"
        assert seeds_of(other, "$ python learn.py size=full seeds=404\n") == {404}


def test_the_states_of_a_test_that_are_not_in_the_lesson():
    """The four counts with no training: the lesson and the test of a run, the states in
    which the count removes more than the two sentences, and how many of those of the
    test the lesson does not have."""
    new = {}
    for seed in HARDER_SEEDS:
        lesson, test = read(f"harder_{seed}")
        assert (lesson["states_of"], test["states_of"]) == ("lesson", "test")
        assert (lesson["states"], lesson["made"]) == (LESSON, MADE)
        assert (test["states"], test["made"]) == (TEST, MADE)
        assert lesson["ruled"]["answers"] == 15_000 and test["ruled"]["answers"] == 3000
        for line in (lesson, test):
            assert line["less"] == {"candidates": 0, "states": 0}
            assert line["count"] - line["sentences"] == line["more"]["candidates"] > 0
            assert line["ruled"]["states"] == line["states"]
        assert set(test["more"]) == {"candidates", "states", "made", "seen"}
        new[seed] = test["more"]["states"] - test["more"]["seen"]
    assert new == {400: 20_956, 401: 20_970, 402: 20_938, 403: 21_040}
    text = flat_of(FOLDER / "README.md")
    told = ", ".join(number(count) for count in list(new.values())[:-1])
    told = f"The seeds 400 to 403 have {told} and {number(new[403])} such states."
    assert told in text, told
    assert f"each target of the {number(LESSON)} states of its lesson" in text
    assert f"of the {number(TEST)} states of its test" in text
