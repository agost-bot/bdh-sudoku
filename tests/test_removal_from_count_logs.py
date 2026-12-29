"""Tests of the logs and of the text of the experiment `experiments/removal_from_count`:
the runs with the count of the removal of candidates at the small size."""

import json
import os
import shutil
import subprocess

import numpy as np
import pytest
from test_forced_count_logs import flat_of, number, part_of, table_under
from test_never_both import START
from test_removal_from_count import ORDER, SIDE, WIDTH, causes_of, every, whole_rule  # noqa: F401
from test_removal_rule import SIZE, check_notes
from test_targets_at_once import scripts  # noqa: F401

from bdh_sudoku.backtracking import answers, inner, shared
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "removal_from_count"
LEARN = "../never_both/learn.py"
SETTINGS = "cost_and_steps.py"
HARDER = "harder.py"
SEEDS = (400, 401, 402, 403, 404, 405)
SMALL = "size=small task=sudoku compare=2000 share=0.0 device=cuda workers=4 threads=4"
SMALL = f"{SMALL} marks=1 forced=1 together=2000 ruled=1"
# The runs of each group, in the order of the script: the script and the arguments.
GROUPS = {
    "pool8": {
        f"pool8_{seed}": (LEARN, f"{SMALL} seeds={seed} pool=8 notes=notes/pool8_{seed}.txt")
        for seed in SEEDS
    },
    "pool16": {
        f"pool16_{seed}": (LEARN, f"{SMALL} seeds={seed} pool=16 notes=notes/pool16_{seed}.txt")
        for seed in SEEDS
    },
    "earlier": {
        f"earlier_{seed}": (
            SETTINGS,
            f"cost=1e-4 steps=30000 {SMALL} seeds={seed} pool=8 notes=notes/earlier_{seed}.txt",
        )
        for seed in SEEDS
    },
    "pool0": {
        f"pool0_{seed}": (LEARN, f"{SMALL} seeds={seed} notes=notes/pool0_{seed}.txt")
        for seed in SEEDS[:2]
    },
    "harder": {
        f"harder_{seed}": (
            HARDER,
            f"size=small task=sudoku seed={seed} together=2000 marks=1 forced=1 workers=4",
        )
        for seed in SEEDS
    },
    "full": {
        "harder_full_400": (
            HARDER,
            "size=full task=sudoku seed=400 together=6000 marks=1 forced=1 workers=16",
        )
    },
}
RUNS = {name: run for group in GROUPS.values() for name, run in group.items()}
TRAININGS = [name for name in RUNS if not name.startswith("harder")]
HEAD = "small size, task sudoku, {'random': 200000, 'few': 100000}"
FULL_HEAD = "full size, task sudoku, {'random': 300000, 'few': 600000}"
PLACES = "hidden_row+hidden_column+hidden_box"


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
    notes.mkdir()
    for name in ("pool8_400.txt", "pool0_401.txt", "harder_400.txt", "other.txt"):
        (notes / name).write_text("before\n")
    wanted = {
        group: [
            f"{'' if group in ('harder', 'full') else '0'}|{name} {script} {given}"
            for name, (script, given) in runs.items()
        ]
        for group, runs in GROUPS.items()
    }
    end, calls = calls_of(tmp_path)
    assert end == (0, "", "")
    assert calls == [line for group in GROUPS for line in wanted[group]]
    assert len(calls) == 6 + 6 + 6 + 2 + 6 + 1
    assert sorted(path.name for path in notes.iterdir()) == ["harder_400.txt", "other.txt"]
    assert sorted(item.name for item in tmp_path.iterdir()) == [
        "calls.txt", "notes", "run.sh", "runs.sh",
    ]
    # Some groups, in the order of the arguments.
    end, calls = calls_of(tmp_path, "pool0", "pool16")
    assert end == (0, "", "") and calls == wanted["pool0"] + wanted["pool16"]
    end, calls = calls_of(tmp_path, "harder")
    assert end == (0, "", "") and calls == wanted["harder"]
    end, calls = calls_of(tmp_path, "full")
    assert end == (0, "", "") and calls == wanted["full"]
    # A name that is no group ends the script before a run.
    end, calls = calls_of(tmp_path, "pool8", "pool9")
    assert end == (1, "", "There is no group pool9.\n") and calls == []


def read(name):
    """Return the lines of a log after its first two, as dictionaries. The first line is
    the command of the run, and the head has its arguments."""
    script, given = RUNS[name]
    command, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    assert command == f"{START}{script} {given}"
    seed = int(name[-3:])
    if script == SETTINGS:
        assert lines.pop(0) == "chain writes, cost 0.0001, steps 30000"
    head = lines.pop(0)
    if name == "harder_full_400":
        assert head == f"{FULL_HEAD}, lesson 2000, seed 400, together 6000, marks 1, forced 1"
    elif script == HARDER:
        assert head == f"{HEAD}, lesson 2000, seed {seed}, together 2000, marks 1, forced 1"
    else:
        told = f"{HEAD}, device cuda, lesson 2000, compare 2000, share 0.0"
        told = f"{told}, chains writes,conflict,naked, together 2000, marks 1, forced 1, ruled 1"
        pool = dict(part.split("=") for part in given.split()).get("pool")
        assert head == (f"{told}, pool {pool}" if pool else told)
    lines = [json.loads(line) for line in lines]
    assert all(line["seed"] == seed for line in lines)
    return lines


def test_the_logs_are_the_runs_of_the_script():
    """The folder has the log of each run of the script and no other, and the notes of
    each training. The script of a run is that of the earlier experiments."""
    assert {path.stem for path in (FOLDER / "logs").glob("*.log")} == set(RUNS)
    assert {path.stem for path in (FOLDER / "notes").glob("*.txt")} == set(TRAININGS)
    assert sorted(path.name for path in (FOLDER / "logs").iterdir()) == sorted(
        f"{name}.log" for name in RUNS
    )
    for name in RUNS:
        assert read(name)
    assert (FOLDER / "run.sh").read_text() == (
        REPO_DIR / "experiments" / "forced_count" / "run.sh"
    ).read_text()


def chains_of(name):
    """The lines of the three chains of a training log, by their names, and its line of
    the runs of the two models."""
    writes, conflict, naked, runs = read(name)
    chains = {"writes": writes, "conflict": conflict, "naked": naked}
    assert all(line["chain"] == chain for chain, line in chains.items())
    for line in chains.values():
        assert (line["method"], line["source"]) == ("shared", "answers")
        assert (line["causes"], line["known"]) == (64, True)
        assert line["exact"] is True or line["exact"] is False
        assert line["trainings"] == len(line["tried"]) >= 1
        assert not [key for key in line if key.startswith("teacher")]
        # Each count had the 288 answers of the small Sudoku, and no pair with no cause.
        assert line["together"] == {"answers": 4000, "pairs": 320, "outside": 0}
    assert (runs["puzzles"], runs["share"]) == (2000, 0.0)
    return chains, runs


def solved(line):
    """A chain is solved: whole numbers that give each target of its lesson and each
    target of the test of its lesson. Its last training is the one that fits."""
    if not line["exact"]:
        assert "test_wrong_examples" not in line and line["trainings"] == 8
        assert all(one["fits"] is False for one in line["tried"])
        return False
    assert line["wrong_examples"] == 0 and line["tried"][-1] == {"fits": True, "wrong": 0}
    assert all(one["fits"] is False for one in line["tried"][:-1])
    return line["test_wrong_examples"] == 0


def tries_of(name):
    """The trainings of the chain `writes` in the notes of a run. For each one: the wrong
    states of the lesson at its last look before its first rounding, and the wrong states
    after the rounding of the inner weights and after that of the output weights. A
    training that stops after its first rounding has no second number. `ahead` has the
    wrong states at the last look before each rounding: a look of the steps that pull the
    weights to whole numbers, 250 steps before the rounding."""
    found, now = [], None
    for line in (FOLDER / "notes" / f"{name}.txt").open():
        line = json.loads(line)
        if "fact" in line:
            assert line["fact"]["chain"] == "writes"
            break
        state = line["state"]
        if (state["part"], state["step"]) == ("grow", 250):
            now = {"before": None, "rounds": {}, "last": None, "ahead": {}, "part": None}
            found.append(now)
        if state["part"] == "harden" and now["part"] != "harden":
            now["first"] = state["step"]
        if state["part"] == "round":
            (table,) = state["weights"]
            assert table not in now["rounds"]
            if not now["rounds"]:
                now["before"] = now["last"]
            # The steps that pull the weights to whole numbers: 5,000, with a look at
            # the first one and then each 250 steps. The rounding is 250 steps after the
            # last look.
            assert (now["part"], state["step"] - now["step"]) == ("harden", 250)
            assert state["step"] - now["first"] == 5_000
            now["ahead"][table] = now["last"]
            now["rounds"][table] = state["mistakes"]
        now["last"], now["part"], now["step"] = state["mistakes"], state["part"], state["step"]
    assert all(list(one["rounds"])[0] == "hidden" for one in found)
    return found


BARS = [name for group in ("pool8", "pool16") for name in GROUPS[group]]
STATES = {"writes": (301_024, 61_024), "conflict": (133_333, 26_667), "naked": (256, 256)}


def facts_of(name):
    """What the text has for a training run: the trainings that its chain `writes`
    needed (None if no training of 8 solved it), its places in use, and the runs of the
    two models on its puzzles."""
    chains, runs = chains_of(name)
    writes = chains["writes"]
    for chain, line in chains.items():
        assert line["examples"] == STATES[chain][0]
        if line["exact"]:
            assert line["test_examples"] == STATES[chain][1]
    # The two other chains are solved in their first training.
    for chain in ("conflict", "naked"):
        assert solved(chains[chain]) and chains[chain]["trainings"] == 1
    # The line of a model with spare units has its places. A model with none has 192.
    pool = int(dict(part.split("=") for part in RUNS[name][1].split()).get("pool", 0))
    if pool:
        assert writes["places"] == {PLACES: 192 + 16 * pool}
    else:
        assert "places" not in writes and "in_use" not in writes
    hand = runs["sudoku"]
    assert (hand["stopped"], hand["grid"], hand["answer"], hand["wrong"]) == (2000, 2000, 2000, 0)
    assert hand["guesses"] == 0.0
    found = {"trainings": None, "in_use": None, "hand": hand["rounds"], "learned": None}
    if solved(writes):
        # A run with three solved chains compares each one with the hand-written rule:
        # the learned rule of the removal is another one, and the two others are the same.
        rules = [chains[chain]["reference_rule"] for chain in chains]
        assert rules == [False, True, True]
        found |= {"trainings": writes["trainings"], "in_use": writes["in_use"][PLACES]}
        found["learned"] = runs["learned"]
    else:
        assert not any("reference_rule" in line for line in chains.values())
        assert "learned" not in runs and writes.get("in_use", {}) == {}
        # Whole numbers that are right can have more inner neurons in use than the model
        # has places: the trainings with no number of wrong states stopped before that.
        right = sum(one.get("wrong") == 0 for one in writes["tried"])
        assert all(one.get("wrong", 0) == 0 for one in writes["tried"])
        told = "None of 8 trainings gave whole numbers that are right in each example"
        more = f" and that fit the places: {right} gave whole numbers that are right"
        assert writes["failed"] == f"{told}{more if right else ''}."
        found["right"] = right
    return found


TEXT = FOLDER / "README.md"
TABLE = (
    "| Run | Trainings of `writes` | Places in use | Answers of the learned model "
    "| Rounds, hand-written | Rounds, learned |"
)


def span(counts, form=number):
    """The smallest and the largest of some numbers, as the texts write them."""
    return f"{form(min(counts))} to {form(max(counts))}"


def two(value):
    """A mean with two places, as the texts write it."""
    return f"{value:.2f}"


def test_the_runs_of_the_two_bars(scripts):  # noqa: F811
    """The 12 runs of the two bars, and what the text says of them. Bar 1: each chain of
    each run is solved. Bar 2: each learned model gives the answer of each puzzle. The
    puzzles of a seed are a new draw: some of them are the same puzzle, and a few are a
    puzzle of the lesson."""
    text, facts = flat_of(TEXT), {}
    rows = [TABLE, "| --- | --- | --- | --- | --- | --- |"]
    for name in BARS:
        chains, runs = chains_of(name)
        # Bar 1.
        assert all(solved(line) for line in chains.values()), name
        found = facts[name] = facts_of(name)
        learned = found["learned"]
        # Bar 2: the model stops on each puzzle, with a full grid that is the answer.
        assert (learned["stopped"], learned["grid"], learned["answer"]) == (2000, 2000, 2000)
        assert learned["wrong"] == 0 and learned["guesses"] == 0.0
        places = chains["writes"]["places"][PLACES]
        rows.append(
            f"| `{name}` | {found['trainings']} | {found['in_use']} of {places} "
            f"| 2,000 of 2,000 | {two(found['hand'])} | {two(learned['rounds'])} |"
        )
        notes = check_notes(
            FOLDER, name, RUNS[name][1], chains, more=("made", "sites", "in_use", "places")
        )
        assert len(notes) == 3
    assert table_under(TEXT.read_text(), "### The 12 runs of the two bars") == rows
    assert "- **12 of 12 runs meet both bars.**" in text
    assert "36 of 36 chains are solved, and the 12 learned models give 24,000 of 24,000" in text
    # The places in use, the rounds and the clues of the text.
    in_use = [found["in_use"] for found in facts.values()]
    assert (in_use.count(256), in_use.count(260)) == (11, 1)
    assert "256 inner neurons in use in 11 runs and 260 in one" in text
    learned = [found["learned"]["rounds"] for found in facts.values()]
    hand = [found["hand"] for found in facts.values()]
    assert max(learned) < min(hand)
    told = f"a mean of {span(learned, two)} rounds, and the hand-written model after"
    assert f"{told} {span(hand, two)}." in text
    same = [found["learned"]["same_run"] for found in facts.values()]
    assert f"and {span(same)} of its 2,000 runs end as the run of the hand-written" in text
    # The mean number of guesses of a log has two decimals: 0.0 is 9 guesses at most.
    assert round(9 / 2000, 2) == 0.0 < round(10 / 2000, 2)
    assert "For each learned model it is 0.0, which is 9 guesses at most in 2,000 runs." in text
    clues = [chains_of(name)[1]["clues"] for name in BARS]
    assert f"The puzzles have a mean of {span(clues, two)} clues." in text
    # The two runs of a seed have the same puzzles, and their learned models the same runs.
    for seed in SEEDS:
        assert facts[f"pool8_{seed}"]["learned"] == facts[f"pool16_{seed}"]["learned"]
        assert facts[f"pool8_{seed}"]["hand"] == facts[f"pool16_{seed}"]["hand"]
    assert "The two learned models of one seed have the same numbers in the log." in text
    # The puzzles of a seed, drawn as `learn.py` draws them, against those of its lesson.
    tasks = scripts["tasks"]
    boxes = tasks.plain.boxes(SIDE)
    different, repeated, drawn = [], [], set()
    for seed in SEEDS:
        quiz, _ = tasks.puzzles(boxes, "sudoku", 2000, seed + 1000, "comparison", 0.0, 0.0)
        lesson, _ = tasks.puzzles(boxes, "sudoku", 2000, seed, "training")
        clues = round(float((quiz > 0).sum(axis=1).mean()), 2)
        assert clues == chains_of(f"pool8_{seed}")[1]["clues"]
        mine = [tuple(row) for row in quiz.tolist()]
        theirs = {tuple(row) for row in lesson.tolist()}
        different.append(len(set(mine)))
        repeated.append(sum(one in theirs for one in mine))
        drawn |= set(mine)
    assert (sum(repeated), len(drawn)) == (5, 10_509)
    assert "They are a new draw for the seed, and the draw does not read the lesson." in text
    told = f"Of the 2,000 puzzles of a seed, {span(different)} are different, and"
    assert f"{told} {span(repeated, str)} are a puzzle of the lesson." in text
    told = f"The 12,000 puzzles of the 6 seeds are {number(len(drawn))} different puzzles,"
    told = f"{told} and {sum(repeated)} of the 12,000 are a puzzle of the lesson of their"
    assert f"{told} seed." in text
    main = flat_of(REPO_DIR / "README.md")
    assert main.count("runs the model on 2,000 puzzles of a new draw.") == 1
    told = f"{sum(repeated)} of the 12,000 puzzles of the 6 seeds are a puzzle of the lesson"
    told = f"{told} of their seed, and the 12,000 are {number(len(drawn))} different"
    assert main.count(f"The draw does not read the lesson: {told} puzzles.") == 1


def test_the_trainings_of_the_removal():
    """What the text says of the trainings of the chain `writes` of the 12 runs, from
    their notes: the wrong states before the first rounding and after each rounding."""
    text = flat_of(TEXT)
    tries = {name: tries_of(name) for name in BARS}
    for name, mine in tries.items():
        line = chains_of(name)[0]["writes"]
        assert len(mine) == line["trainings"] <= 4
        assert [list(one["rounds"]) for one in mine] == [["hidden", "writes"]] * len(mine)
        # A training that has wrong states after its last rounding stops there.
        assert [one["rounds"]["writes"] == 0 for one in mine] == [
            one["fits"] for one in line["tried"]
        ]
    every = [one for mine in tries.values() for one in mine]
    failed = [one["rounds"]["writes"] for one in every if one["rounds"]["writes"]]
    assert (len(every), len(failed)) == (21, 9)
    assert all(one["before"] == 0 for one in every)
    assert sorted(one["rounds"]["hidden"] for one in every) == [0] * 20 + [8]
    assert "each of the 21 trainings had no wrong state of the 301,024 of its lesson" in text
    assert "20 had no wrong state and one had 8." in text
    assert f"12 had no wrong state, and 9 had {span(failed)}: these 9 stopped" in text
    assert f"9 of the 21 then had {span(failed)} wrong states of 301,024" in text
    # The last look before the rounding of the output weights: 8 of the 9 trainings that
    # stopped had wrong states there, so the notes do not set the rounding apart.
    assert all(one["before"] == one["ahead"]["hidden"] for one in every)
    ahead = sorted(one["ahead"]["writes"] for one in every if one["rounds"]["writes"])
    assert ahead[0] == 0 < ahead[1] and len(ahead) == 9
    assert {one["ahead"]["writes"] for one in every if not one["rounds"]["writes"]} == {0}
    told = f"In 8 of the 9, the last check before that rounding had {span(ahead[1:])} wrong"
    assert f"{told} states already" in text
    told = f"250 steps before it, 8 of these 9 had {span(ahead[1:])} wrong states, and one"
    assert f"{told} had none. Each of the 12 others had none there." in text
    assert "The 5,000 steps before a rounding pull the weights to whole numbers." in text
    assert "the notes do not show what the rounding alone does." in text
    by_pool = {
        pool: [one for name, mine in tries.items() if name.startswith(pool) for one in mine]
        for pool in ("pool8_", "pool16_")
    }
    counts = {
        pool: (sum(one["rounds"]["writes"] > 0 for one in mine), len(mine))
        for pool, mine in by_pool.items()
    }
    assert counts == {"pool8_": (8, 14), "pool16_": (1, 7)}
    assert "8 of 14 trainings with 8 spare units, and 1 of 7 with 16." in text
    assert max(len(mine) for mine in tries.values()) == 4
    assert "No chain needed more than 4 of its 8 trainings." in text
    seconds = [chains_of(name)[0]["writes"]["seconds"] for name in BARS]
    told = f"took {number(round(min(seconds)))} to {number(round(max(seconds)))} seconds"
    assert f"The trainings of the chain `writes` of a run {told} together" in text


def test_the_cost_and_the_steps_of_the_earlier_experiments():
    """With the cost of the weights and the steps of the earlier experiments, no run
    solves the chain `writes`, and the text says so."""
    text, every = flat_of(TEXT), []
    for name in GROUPS["earlier"]:
        found = facts_of(name)
        assert found["trainings"] is None and found["learned"] is None
        assert found["right"] == 0
        mine = tries_of(name)
        assert len(mine) == 8
        assert [list(one["rounds"]) for one in mine] == [["hidden", "writes"]] * 8
        every += mine
    after = [one["rounds"]["writes"] for one in every]
    before = [one["before"] for one in every if one["before"]]
    assert len(every) == 48 and min(after) > 0
    told = "0 of 6 runs solve the chain `writes`: each of the 48 trainings had"
    assert f"{told} {span(after)} wrong states after the rounding of the output" in text
    told = f"{48 - len(before)} of the 48 had no wrong state before the first rounding"
    assert f"{told}, and {len(before)} had {span(before)}." in text
    assert "0 of 6 runs solve the chain: 48 of 48 trainings fail at the rounding." in text
    assert "with the earlier ones, 0 of 6 runs solve the chain" in text


def test_a_model_with_no_spare_unit():
    """With no spare unit, no run solves the chain `writes`. Some trainings give whole
    numbers that are right in each state of the lesson: these have more inner neurons in
    use than the model has places. The text says so."""
    text, right, after = flat_of(TEXT), {}, []
    for name in GROUPS["pool0"]:
        found = facts_of(name)
        assert found["trainings"] is None and found["learned"] is None
        right[name] = found["right"]
        line, mine = chains_of(name)[0]["writes"], tries_of(name)
        assert [list(one["rounds"]) for one in mine] == [["hidden", "writes"]] * 8
        # The trainings with right whole numbers are those with no wrong state after the
        # last rounding. No one fits the places.
        assert [one["rounds"]["writes"] == 0 for one in mine] == [
            one.get("wrong") == 0 for one in line["tried"]
        ]
        after += [one["rounds"]["writes"] for one in mine if one["rounds"]["writes"]]
    assert right == {"pool0_400": 3, "pool0_401": 2} and len(after) == 16 - 5 == 11
    told = "0 of 2 runs solve the chain `writes`. 5 of the 16 trainings gave whole numbers"
    told = f"{told} with no wrong state of the lesson: 3 with the seed 400 and 2 with the"
    assert f"{told} seed 401." in text
    assert f"The 11 other trainings had {span(after)} wrong states after the rounding" in text
    assert "With no spare unit, 0 of 2 runs solve it: 5 of 16 trainings give whole" in text
    assert "8 or 16: with none, 0 of 2 runs solve the chain;" in text
    in_use = {facts_of(name)["in_use"] - 192 for name in BARS}
    assert in_use == {64, 68}
    assert "A solved chain has 64 or 68 inner neurons more in use than the 192" in text


HARDER_TABLE = (
    "| Seed | States of the lesson | Candidates more | States of the test | Candidates more "
    "| Of these states, new |"
)


def test_the_states_in_which_the_count_removes_more():
    """The counts of `harder.py` in the lessons of the runs, and what the text says of
    them. The lesson of a count is the lesson of each run of its seed."""
    text, lines, new = flat_of(TEXT), {}, {}
    rows = [HARDER_TABLE, "| --- | --- | --- | --- | --- | --- |"]
    for seed in SEEDS:
        lesson, test = lines[seed] = read(f"harder_{seed}")
        assert (lesson["states_of"], test["states_of"]) == ("lesson", "test")
        assert (lesson["states"], test["states"]) == (301_024, 61_024)
        for line in (lesson, test):
            assert line["less"] == {"candidates": 0, "states": 0}
            assert line["count"] - line["sentences"] == line["more"]["candidates"]
            assert (line["made"], line["more"]["made"]) == (1024, 176)
        assert lesson["ruled"]["answers"] == 288
        # The states of the test that the lesson has too: each state that is made for one
        # cause, and the states in which the count removes more that are among them.
        assert "seen" not in lesson and test["seen"]["made"] == 1024
        more = [lesson["more"], test["more"]]
        new[seed] = more[1]["states"] - more[1]["seen"]
        assert more[1]["seen"] >= more[1]["made"]
        rows.append(
            f"| {seed} | {number(more[0]['states'])} of 301,024 "
            f"| {number(more[0]['candidates'])} | {number(more[1]['states'])} of 61,024 "
            f"| {number(more[1]['candidates'])} | {number(new[seed])} |"
        )
        # The lesson of the count is the lesson of the chain `writes` of each run, and
        # the count of the states of the test that the lesson has is that of a solved one.
        for name in TRAININGS:
            if name.endswith(str(seed)):
                line = chains_of(name)[0]["writes"]
                ruled = dict(line["ruled"])
                assert ruled.pop("check") == test["ruled"] and ruled == lesson["ruled"], name
                assert line.get("test_seen", test["seen"]["states"]) == test["seen"]["states"]
        assert chains_of(f"pool8_{seed}")[0]["writes"]["test_seen"] == test["seen"]["states"]
    heading = "### The states in which the count removes more"
    assert table_under(TEXT.read_text(), heading) == rows
    tests = [test for _, test in lines.values()]
    told = f"the count removes {span([test['more']['candidates'] for test in tests])}"
    told = f"{told} candidates that the two sentences leave, in"
    assert f"{told} {span([test['more']['states'] for test in tests])} of 61,024 states" in text
    answers = [test["ruled"]["answers"] for test in tests]
    assert f"the puzzles of the test, {span(answers)} different ones." in text
    told = f"{span(new.values())} of these states are no states of the lesson."
    assert told in text
    seen = [chains_of(name)[0]["writes"]["test_seen"] for name in BARS]
    old = [test["more"]["seen"] for test in tests]
    told = f"{span(seen)} of the 61,024 states of a test are states of its lesson, and"
    assert f"{told} {span(old)} of them are states in which the count removes more." in text
    assert f"**The states of a test are in part those of its lesson**: {span(seen)} of" in text
    told = f"which the count removes more, {span(new.values())} are new, and {span(old)} are"
    assert f"{told} not." in text
    drawn = [(lesson["more"]["states"] - 176) / 300_000 for lesson, _ in lines.values()]
    assert f"against {min(drawn):.1%} to {max(drawn):.1%} at 16 cells" in text


def test_the_count_in_a_lesson_of_the_full_size():
    """The count of `harder.py` in a lesson of 81 cells, and what the text says of it."""
    text = flat_of(TEXT)
    lesson, test = read("harder_full_400")
    assert (lesson["states"], lesson["made"]) == (1_065_888, 165_888)
    assert lesson["less"] == {"candidates": 0, "states": 0}
    assert (lesson["ruled"]["answers"], test["ruled"]["answers"]) == (8000, 400)
    more = lesson["more"]
    told = f"the count removes {number(more['candidates'])} candidates that the two sentences"
    assert f"{told} leave, in {number(more['states'])} of 1,065,888 states." in text
    drawn = more["states"] - more["made"]
    told = f"{number(more['made'])} of these states are among the 165,888 that are made"
    assert f"{told} for one cause, and {number(drawn)} are among the 900,000 other" in text
    # The other states are of two kinds, and only the random states are states of puzzles.
    head = (FOLDER / "logs" / "harder_full_400.log").read_text().splitlines()[1]
    assert head.startswith(FULL_HEAD) and lesson["states"] - lesson["made"] == 900_000
    told = "Of these, 300,000 are random states of the puzzles of the lesson, and 600,000"
    assert f"{told} are states with few candidates, which no puzzle goes into" in text
    told = f"in {drawn / 900_000:.0%} of the states of a lesson that are not made for one"
    assert f"{told} cause, against" in text
    assert HEAD.endswith("{'random': 200000, 'few': 100000}")
    told = "300,000 of 900,000 are random states at 81 cells, and 200,000 of 300,000 at 16"
    assert f"{told} cells. No log counts the two kinds apart." in text


# The rounds of the two rules.


@pytest.fixture(scope="module")
def models(every):  # noqa: F811
    """Three models of the small size with 8 spare units: the hand-written one, and two
    with a rule of whole numbers in the place of the learned rule of the removal, one for
    the two sentences and one for the count (`whole_rule` of the tests of the count). The
    rule of the two sentences has the 192 inner neurons of a candidate that is single in a
    cause, and each one sends the line of its candidate in the table of the candidates
    that are never together. A candidate that is single in its cell, a clue and a guess
    send this line too. The block of the removal reads the candidates that are single in
    their cell, the inner neurons, the clues and the guesses, in this order, and its two
    groups have the same weights."""
    reads, sends, peers, never = whole_rule(True)
    single = (reads == -1).sum(axis=1) == 3
    assert reads.shape == (320, WIDTH) and int(single.sum()) == 192
    old_reads = np.where(single[:, None], reads, 0)
    old_sends = np.zeros_like(sends)
    old_sends[single] = never[reads[single].argmax(axis=1)]
    # The rule of the two sentences gives their sum, in random states with clues and
    # guesses and in the states that are made for one cause.
    rng = np.random.default_rng(3)
    alive = rng.random((4000, WIDTH)) < rng.choice([0.4, 0.6, 0.8, 0.95], (4000, 1))
    alive = np.concatenate([alive, answers.subset_states(causes_of(), WIDTH) > 0])
    recall, decide = np.zeros(alive.shape, dtype=int), np.zeros(alive.shape, dtype=int)
    for state in range(0, 4000, 2):
        recall[state, rng.integers(0, WIDTH, 2)] += 1
        decide[state + 1, rng.integers(0, WIDTH)] += 1
    table = answers.never_together(every, ORDER)
    assert np.array_equal(table, never > 0)
    found = answers.known_causes(ORDER)
    said = answers.cause_roles(alive, recall, decide, found, ORDER, never=table, sound=False)
    written = np.asarray(said["naked"]) + recall + decide
    given = np.maximum(alive @ old_reads.T, 0) @ old_sends + written @ never
    assert np.array_equal(given, np.asarray(said["causes"])) and given.max() > 5
    hand = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order, pool=8)

    def wired(ins, outs, first):
        weights = np.concatenate([first, outs, never, never]).T
        tables = {("sudoku", "hidden"): ins.astype(int)}
        tables["sudoku", "writes"] = np.tile(weights, (2, 1)).astype(int)
        return inner.wire(hand, tables, SIZE)

    return {
        "hand": hand,
        "sentences": wired(old_reads, old_sends, never),
        "count": wired(reads, sends, peers),
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_the_two_sentences_save_the_rounds_of_the_count(seed, models, scripts):  # noqa: F811
    """The 2,000 puzzles of the comparison of a seed again, with the three models. The
    hand-written model has the numbers of the log, and it guesses on no puzzle. The model
    with the rule of the count has each number that the log has for the learned models
    of the seed. The model with the rule of the two sentences stops after the same number
    of rounds, with the same grid, on each puzzle: the stronger rule saves no round here.
    The logs do not keep the learned weights, so a rule of whole numbers is in their place."""
    tasks, measure, regions = scripts["tasks"], scripts["measure"], scripts["regions"]
    boxes, pairs = regions.boxes(SIDE), tasks.PAIRS["sudoku"](SIDE)
    quiz, solved = tasks.puzzles(boxes, "sudoku", 2000, seed + 1000, "comparison", 0.0, 0.0, 1)
    logged = [chains_of(f"{group}_{seed}")[1] for group in ("pool8", "pool16")]
    assert all(line["puzzles"] == 2000 and line["share"] == 0.0 for line in logged)
    clues = round(float((quiz > 0).sum(axis=1).mean()), 2)
    assert all(line["clues"] == clues for line in logged)
    facts, hand = measure.runs_of(models["hand"], quiz, solved, pairs, boxes, 1, rounds=True)
    assert all(line["sudoku"] == facts for line in logged)
    assert int(hand.pushes.sum()) == 0
    runs = {}
    for name in ("sentences", "count"):
        facts, runs[name] = measure.runs_of(
            models[name], quiz, solved, pairs, boxes, 1, hand, rounds=True
        )
        assert all(line["learned"] == facts for line in logged), name
        assert int(runs[name].pushes.sum()) == 0
    assert np.array_equal(runs["sentences"].rounds, runs["count"].rounds)
    assert np.array_equal(runs["sentences"].digits, runs["count"].digits)
    saved = hand.rounds - runs["count"].rounds
    assert sorted(set(saved.tolist())) == [0, 4]
    assert int((saved == 0).sum()) == logged[0]["learned"]["same_run"]
    text = flat_of(TEXT)
    told = "The model with the rule of the two sentences stops after the same number of"
    told = f"{told} rounds, with the same grid, on each of the"
    assert f"{told} {number(2000 * len(SEEDS))} puzzles." in text
    assert "A run of the hand-written model has 4 rounds more, or the same number." in text
    assert "The hand-written model guesses on none of the 12,000 puzzles" in text
    told = "rule of whole numbers for them stops after the same number of rounds as one for the"
    assert f"{told} count, on each of the 12,000 puzzles (section 3)." in text


MAIN = "### A count in the place of the two sentences of the removal, at 16 cells"


def test_the_main_text_of_the_removal_from_a_count():
    """The section of the main text has the numbers of the logs, the list of the tests of
    the main text has the tests of this file, and a line of the section has 100
    characters at most."""
    path = REPO_DIR / "README.md"
    part, said = part_of(path, MAIN), []
    facts = {name: facts_of(name) for name in BARS}
    solved_chains = sum(solved(line) for name in BARS for line in chains_of(name)[0].values())
    answers = sum(found["learned"]["answer"] for found in facts.values())
    assert (solved_chains, answers) == (36, 24_000)
    told = "12 of 12 runs meet both bars: 36 of 36 chains are solved, and the 12 learned"
    said.append(f"{told} models give 24,000 of 24,000 answers.")
    tests = [read(f"harder_{seed}")[1]["more"] for seed in SEEDS]
    more = [test["candidates"] for test in tests]
    said.append(f"the count removes {span(more)} candidates that the two sentences leave.")
    new = [test["states"] - test["seen"] for test in tests]
    said.append(f"{span(new)} of the states with such a candidate are no states of the lesson")
    every = [one["rounds"]["writes"] for name in BARS for one in tries_of(name)]
    failed = [wrong for wrong in every if wrong]
    assert (len(every), len(failed)) == (21, 9)
    told = f"9 of the 21 had {span(failed)} wrong states of 301,024"
    said.append(f"{told} after the last rounding")
    ahead = [one["ahead"]["writes"] for name in BARS for one in tries_of(name)]
    ahead = sorted(wrong for wrong, after in zip(ahead, every, strict=True) if after)
    assert ahead[0] == 0 < ahead[1] and len(ahead) == 9
    told = f"8 of these 9 had {span(ahead[1:])} wrong states already at the last check"
    said.append(f"{told} before that rounding")
    assert [facts_of(name)["trainings"] for name in GROUPS["earlier"]] == [None] * 6
    said.append("With the earlier ones, 0 of 6 runs solve the chain.")
    right = [facts_of(name)["right"] for name in GROUPS["pool0"]]
    assert sum(right) == 5
    said.append("0 of 2 runs solve it: 5 of 16 trainings give whole numbers that are right")
    learned = [found["learned"]["rounds"] for found in facts.values()]
    hand = [found["hand"] for found in facts.values()]
    told = f"a mean of {span(learned, two)} rounds, and the hand-written model after"
    said.append(f"{told} {span(hand, two)}.")
    told = "a learned model has 9 guesses at most in its 2,000 runs: a mean of 0.0 in its"
    said.append(f"{told} log.")
    told = "a rule of whole numbers for the two sentences stops after the same number of rounds"
    said.append(f"{told} as one for the count, on each of the 12,000 puzzles.")
    full = read("harder_full_400")[0]
    told = f"in {number(full['more']['states'])} of {number(full['states'])} states."
    said.append(f"the count removes more than the sentences {told}")
    said.append("`experiments/removal_from_count/README.md` has the runs.")
    for sentence in said:
        assert part.count(sentence) == 1, sentence
    names = [name for name in globals() if name.startswith("test_")]
    assert len(names) == 10
    told = "Ten tests read the logs, the notes, the script of the runs or the text of"
    assert flat_of(path).count(f"{told} `experiments/removal_from_count/`.") == 1
    lines = path.read_text().splitlines()
    first, last = lines.index(MAIN), lines.index("## Tests")
    assert first < last and not [line for line in lines[first:last] if len(line) > 100]
