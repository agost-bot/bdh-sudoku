"""Tests of `experiments/removal_at_81`: the script that trains the removal of candidates
from the count with other options of its training, the script of the runs, and what the
text says of the logs and of the notes."""

import dataclasses
import importlib
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_forced_count_logs import flat_of, number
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
# The options of the chain `writes` in each training, as the first line of its output
# has them, and the arguments that give them.
OPTIONS = {
    "run_400": ("returns=8 rate=0.005", "options {'excite': False, 'returns': 8, 'rate': 0.005}"),
    "cost_400": ("cost=1e-4 rate=0.005", "cost 0.0001, options {'excite': False, 'rate': 0.005}"),
    "plain_400": ("", "options {'excite': False}"),
}
# The runs that have no log yet.
PLANNED = {"plain_400"}
# The runs of each group of `runs.sh`, in the order of the script: the script and the
# arguments.
GROUPS = {
    **{
        name: {
            name: (
                SCRIPT,
                f"{given} tries=1 {FULL} {CARD} seeds=400 notes=notes/{name}.txt".strip(),
            )
        }
        for name, (given, _) in OPTIONS.items()
    },
    "harder": {
        f"harder_{seed}": (HARDER, f"{FULL} seed={seed} workers=16") for seed in (400, 401)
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
    assert len(RUNS) == len(OPTIONS) + 2
    # A name that is no group ends the script before a run.
    for name in ("run_401", "cost_401", "plain_401", "full"):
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
    assert [checks[at][0] - checks[at - 20][0] for at in place] == [5000, 5000]
    for line, count in ((conflict, 133_333), (naked, 41_472)):
        assert line["exact"] is True and line["tried"] == [{"fits": True, "wrong": 0}]
        assert (line["examples"], line["wrong_examples"]) == (count, 0)
        assert line["test_examples"] > 0 and line["test_wrong_examples"] == 0
    assert "learned" not in puzzles and puzzles["puzzles"] == 500
    assert puzzles["sudoku"] == {
        "stopped": 500, "grid": 500, "answer": 500, "wrong": 0, "guesses": 1.67,
        "rounds": puzzles["sudoku"]["rounds"],
    }
    hours, minutes = divmod(round(writes["seconds"] / 60), 60)
    assert (hours, minutes) == (2, 18)
    text = flat_of(FOLDER / "README.md")
    for sentence in (
        "No run meets the first bar: at 81 cells no training of these runs gave the chain"
        " `writes` whole-number weights that are right.",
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
        " The whole-number weights then were wrong in 303,530 states.",
        "`conflict` and `naked` are solved, each by its first training: no wrong state in the"
        " lesson and in the test of each (the second bar).",
        "The hand-written model gives the answer of each of the 500 puzzles, with a mean of"
        " 1.67 guesses.",
        "The training of `writes` took 2 hours 18 minutes.",
    ):
        assert sentence in text, sentence


def test_the_logs_are_the_runs_of_the_script():
    """The folder has the log of each run of the script and no other, and the notes of
    each training."""
    assert sorted(path.name for path in (FOLDER / "logs").iterdir()) == sorted(
        f"{name}.log" for name in RUNS if name not in PLANNED
    )
    assert sorted(path.name for path in (FOLDER / "notes").iterdir()) == sorted(
        f"{name}.txt" for name in OPTIONS if name not in PLANNED
    )
    for name in RUNS:
        if name not in PLANNED:
            read(name)


def test_the_states_of_a_test_that_are_not_in_the_lesson():
    """The two counts with no training: the lesson and the test of a run, the states in
    which the count removes more than the two sentences, and how many of those of the
    test the lesson does not have."""
    new = {}
    for seed in (400, 401):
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
    assert new == {400: 20_956, 401: 20_970}
    text = flat_of(FOLDER / "README.md")
    assert f"The seed 400 has {number(new[400])} such states and the seed 401 has" in text
    assert f"the seed 401 has {number(new[401])}." in text
    assert f"each target of the {number(LESSON)} states of its lesson" in text
    assert f"of the {number(TEST)} states of its test" in text
