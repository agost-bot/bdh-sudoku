"""Tests of the experiment `experiments/formula_guess`: the scripts, and the numbers of its
text against its logs."""

import dataclasses
import importlib.util
import json
import sys

import pytest

from bdh_sudoku.backtracking import sat, sat_costed
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "formula_guess"
# The arguments of a tiny training.
TINY = ("lesson=120,40", "check=30", "searched=100", "states=150", "tried=4", "steps=200")


def load(name):
    spec = importlib.util.spec_from_file_location(f"formula_guess_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def train():
    return load("train")


@pytest.fixture(scope="module")
def searches():
    return load("searches")


def run(script, monkeypatch, capsys, *arguments):
    """Run a script with arguments and return the lines of its output."""
    monkeypatch.setattr(sys, "argv", [f"{script.__name__}.py", *arguments])
    script.main()
    return capsys.readouterr().out.splitlines()


@pytest.fixture(scope="module")
def tiny(train):
    """The lines of a tiny training of two seeds and two kinds."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["train.py", "seeds=0,3", "kinds=both,own", *TINY])
        lines = []
        patch.setattr("builtins.print", lambda *given, **named: lines.append(given[0]))
        train.main()
    return lines


def test_the_formulas_of_a_seed(train):
    assert train.LESSON == (("3 literals", 20, 60, 110), ("mixed", 12, 0, 40))
    assert train.CHECK == (*train.LESSON, ("3 literals", 30, 100, 150))
    # The sets are sets of the script of `sat.py`, without their numbers of formulas.
    assert all(one in [given[:4] for given in sat.SETS] for one in train.CHECK)
    lesson = train.lesson_of(5, (30, 20))
    assert [variables for _, variables in lesson] == [20] * 30 + [12] * 20
    assert all(60 <= len(formula) <= 110 for formula, _ in lesson[:30])
    assert all(len(clause) == 3 for formula, _ in lesson[:30] for clause in formula)
    assert all(len(formula) <= 40 for formula, _ in lesson[30:])
    assert {len(clause) for formula, _ in lesson[30:] for clause in formula} <= {0, 1, 2, 3, 4}
    assert lesson == train.lesson_of(5, (30, 20)) and lesson != train.lesson_of(6, (30, 20))
    assert lesson[:30] == train.formulas_of(train.LESSON[0], 30, [5, 1, 0])
    assert lesson[:30] == [(f, 20) for f in sat.random_formulas(30, 20, 60, 110, [5, 1, 0])]
    assert lesson[30:] == [(f, 12) for f in sat.mixed_formulas(20, 12, 0, 40, [5, 1, 1])]
    # The check is another draw, and its third set has more variables.
    check = train.check_of(5, 30)
    assert [one for one, _ in check] == list(train.CHECK)
    assert [len(formulas) for _, formulas in check] == [30, 30, 30]
    assert check[0][1] == train.formulas_of(train.CHECK[0], 30, [5, 2, 0]) != lesson[:30]
    assert {variables for _, variables in check[2][1]} == {30}
    keys = {train.key_of(formula) for formula in lesson}
    assert not any(train.key_of(formula) in keys for formula in check[0][1])
    assert train.key_of(([[1, -2], []], 3)) == (((1, -2), ()), 3)
    # A mixed formula with no clause is in a lesson and in a check of many formulas.
    empty = (((), 12))
    assert empty in {train.key_of(one) for one in train.lesson_of(0, (0, 400))}
    assert empty in {train.key_of(one) for one in train.check_of(0, 400)[1][1]}


def test_the_lines_of_the_training(train, tiny):
    head, *lines = tiny
    numbers = sat_costed.NUMBERS | {"searched": 100, "states": 150, "tried": 4, "steps": 200}
    assert head == f"lesson 120,40, check 30, kinds both,own, {numbers}"
    lines = [json.loads(line) for line in lines]
    assert [line["seed"] for line in lines] == [0] * 6 + [3] * 6
    assert [line["rule"] for line in lines[:6]] == ["present", "hand"] + ["turn"] * 4
    assert [(line["kind"], line["turn"]) for line in lines[2:6]] == [
        ("both", 0), ("both", 1), ("own", 0), ("own", 1)
    ]
    for seed, mine in ((0, lines[:6]), (3, lines[6:])):
        formulas = train.lesson_of(seed, (120, 40))
        known = {train.key_of(formula) for formula in formulas}
        quiz = train.check_of(seed, 30)
        for line in mine:
            assert [one["set"] for one in line["check"]] == [list(one) for one in train.CHECK]
            for one, (_, given) in zip(line["check"], quiz, strict=True):
                assert one["formulas"] == 30 and one["capped"] == one["wrong"] == 0
                assert one["new"] == sum(train.key_of(formula) not in known for formula in given)
                assert set(one) == {
                    "set", "formulas", "guesses", "backs", "answers", "capped", "wrong", "new"
                }
        # Each rule is a search that finds an answer if there is one.
        assert len({tuple(one["answers"] for one in line["check"]) for line in mine}) == 1
        present, hand, *turns = mine
        for (_, given), one in zip(quiz, present["check"], strict=True):
            runs = sat_costed.searches(given, None, rule=sat_costed.first_rule)
            facts_of = sat_costed.facts_of(given, runs)
            assert one == {"set": one["set"]} | facts_of | {"new": one["new"]}
        for (_, given), one in zip(quiz, hand["check"], strict=True):
            runs = sat_costed.searches(given, None, rule=sat_costed.short_rule)
            assert one["guesses"] == sum(run.guesses for run in runs)
        # The facts of a turn, and the score of the line: the searches of the check have it.
        again = {
            kind: sat_costed.learned_score(formulas, seed, kind=kind, **numbers)
            for kind in ("both", "own")
        }
        for line in turns:
            _, scores, facts = again[line["kind"]]
            fact = facts[line["turn"]]
            assert {key: line[key] for key in fact} == fact
            assert line["score"] == scores[line["turn"]].lists()
            assert line["score"]["kind"] == line["kind"]
            score = sat_costed.Score.of(line["score"])
            for (_, given), one in zip(quiz, line["check"], strict=True):
                facts_of = sat_costed.facts_of(given, sat_costed.searches(given, score))
                assert {key: one[key] for key in facts_of} == facts_of
        assert turns[0]["seconds"] == turns[1]["seconds"]
    # A learned score of the kind `both` makes fewer guesses than the present rule in the
    # set of the larger formulas, even after this tiny training.
    for mine in (lines[:6], lines[6:]):
        assert mine[2]["check"][2]["guesses"] < 0.7 * mine[0]["check"][2]["guesses"]


def test_the_arguments_of_the_training(train, monkeypatch, capsys):
    monkeypatch.setattr(sat_costed, "learned_score", None)
    wrong = {
        ("seeds=1,1",): "A seed or a kind is there twice.",
        ("kinds=both,both",): "A seed or a kind is there twice.",
        ("kinds=all",): "A score has no kind `all`.",
        ("lesson=10",): "The argument `lesson` has 2 numbers.",
        ("lesson=10,-1",): "The argument `lesson` is 0 or more.",
        ("seeds=-1",): "The argument `seeds` is 0 or more.",
        ("check=0",): "The argument `check` is 1 or more.",
        ("workers=0",): "The argument `workers` is 1 or more.",
        ("turns=0",): "The argument `turns` is 1 or more.",
        ("puzzles=3",): "The script has no argument `puzzles`.",
        ("check=3", "check=4"): "The argument `check` is there twice.",
    }
    for arguments, text in wrong.items():
        with pytest.raises(SystemExit) as failure:
            run(train, monkeypatch, capsys, *arguments)
        assert str(failure.value) == text, arguments
    assert capsys.readouterr().out == ""


def test_the_searches_of_formulas_that_no_training_read(
    train, searches, tiny, tmp_path, monkeypatch, capsys
):
    assert searches.SETS == tuple(one[:4] for one in sat.SETS)
    (tmp_path / "tiny.log").write_text("$ a command\n" + "\n".join(tiny) + "\n")
    monkeypatch.setattr(searches, "LOGS", tmp_path)
    lesson, check, seeds, turns = searches.read(tmp_path / "tiny.log")
    assert (lesson, check, seeds) == ([120, 40], 30, [0, 3]) and len(turns) == 8
    known = searches.known_of(lesson, check, seeds)
    for seed in seeds:
        assert {train.key_of(one) for one in train.lesson_of(seed, lesson)} <= known
        for _, formulas in train.check_of(seed, check):
            assert {train.key_of(one) for one in formulas} <= known
    head, *lines = run(searches, monkeypatch, capsys, "logs=tiny", "formulas=40", "seed=2")
    assert head == "formulas 40, seed 2, turns all, limit 20000, logs tiny"
    lines = [json.loads(line) for line in lines]
    assert [line["rule"] for line in lines] == ["present", "random", "hand"] + ["turn"] * 8
    mine = [(line["seed"], line["kind"], line["turn"]) for line in lines[3:]]
    assert mine == [
        (seed, kind, turn) for seed in (0, 3) for kind in ("both", "own") for turn in (0, 1)
    ]
    assert all(line["log"] == "tiny" for line in lines[3:])
    quiz = [
        (one, train.formulas_of(one, 40, [2, 3, number]))
        for number, one in enumerate(searches.SETS)
    ]
    # The formulas are another draw than those of the lessons and of the checks.
    assert quiz[1][1] != train.formulas_of(searches.SETS[1], 40, [2, 1, 0])
    assert quiz[1][1] != train.formulas_of(searches.SETS[1], 40, [2, 2, 0])
    for line in lines:
        assert [one["set"] for one in line["sets"]] == [list(one) for one in searches.SETS]
        for one, (_, formulas) in zip(line["sets"], quiz, strict=True):
            assert one["formulas"] == 40 and one["wrong"] == one["capped"] == 0
            assert one["new"] == sum(train.key_of(formula) not in known for formula in formulas)
            # Each search says the same as that of the present rule: an answer, or none.
            assert line["rule"] == "present" or one["same"] == 40
    assert "same" not in lines[0]["sets"][0]
    rules = {"present": sat_costed.first_rule, "hand": sat_costed.short_rule}
    for line in lines[:3]:
        for one, (_, formulas) in zip(line["sets"], quiz, strict=True):
            if line["rule"] == "random":
                runs = sat_costed.searches(formulas, None, seed=2)
            else:
                runs = sat_costed.searches(formulas, None, rule=rules[line["rule"]])
            facts = sat_costed.facts_of(formulas, runs)
            assert {key: one[key] for key in facts} == facts
    # The searches of each set have the score of the line: the later sets too.
    for line, given in zip(lines[3:], turns, strict=True):
        assert (line["seed"], line["kind"], line["turn"]) == (
            given["seed"], given["kind"], given["turn"]
        )
        score = sat_costed.Score.of(given["score"])
        for one, (_, formulas) in zip(line["sets"], quiz, strict=True):
            facts = sat_costed.facts_of(formulas, sat_costed.searches(formulas, score))
            assert {key: one[key] for key in facts} == facts
    # The sets of the larger formulas: a score of the kind `both` makes fewer guesses
    # than the present rule, and the random guesses do not.
    for number in (2, 3):
        present = lines[0]["sets"][number]["guesses"]
        assert lines[1]["sets"][number]["guesses"] > 0.7 * present
        assert all(
            line["sets"][number]["guesses"] < 0.7 * present
            for line in lines[3:]
            if line["kind"] == "both"
        )
    # `same` counts the formulas of which two searches say the same: an answer, or none.
    mixed = quiz[4:]
    (base,) = [sat_costed.searches(mixed[0][1], None, rule=sat_costed.first_rule)]
    solved = [number for number, one in enumerate(base) if one.values is not None]
    without = [number for number, one in enumerate(base) if one.values is None]
    assert solved and without
    other = list(base)
    other[solved[0]] = dataclasses.replace(base[solved[0]], values=None)
    (line,), _ = searches.facts_of(mixed, known, [other], rule=sat_costed.first_rule)
    assert line["same"] == 39
    other[without[0]] = dataclasses.replace(base[without[0]], values=base[solved[0]].values)
    (line,), _ = searches.facts_of(mixed, known, [other], rule=sat_costed.first_rule)
    assert line["same"] == 38
    # The last turn of each training only.
    arguments = ("logs=tiny", "formulas=40", "seed=2", "turns=last")
    _, *last = run(searches, monkeypatch, capsys, *arguments)
    last = [json.loads(line) for line in last]
    assert [line for line in last if line["rule"] != "turn"] == [
        line | {"seconds": other["seconds"]} for line, other in zip(lines[:3], last[:3])
    ]
    assert [(line["seed"], line["kind"], line["turn"]) for line in last[3:]] == [
        (seed, kind, 1) for seed in (0, 3) for kind in ("both", "own")
    ]
    for line in last[3:]:
        (same,) = [
            one for one in lines[3:]
            if (one["seed"], one["kind"], one["turn"]) == (line["seed"], line["kind"], 1)
        ]
        assert line["sets"] == same["sets"]
    # The arguments.
    wrong = {
        ("logs=none",): "There is no log `none`.",
        ("logs=tiny,tiny",): "A log is there twice.",
        ("turns=first",): "The argument `turns` is all or last.",
        ("formulas=0",): "The argument `formulas` is 1 or more.",
        ("limit=0",): "The argument `limit` is 1 or more.",
        ("workers=0",): "The argument `workers` is 1 or more.",
        ("seed=-1",): "The argument `seed` is 0 or more.",
        ("puzzles=3",): "The script has no argument `puzzles`.",
        ("seed=3", "seed=4"): "The argument `seed` is there twice.",
    }
    for arguments, text in wrong.items():
        with pytest.raises(SystemExit) as failure:
            run(searches, monkeypatch, capsys, *arguments)
        assert str(failure.value) == text, arguments


def read(name):
    lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    return lines, [json.loads(line) for line in lines if line.startswith("{")]


def test_the_logs_and_the_numbers_of_the_text(train, searches):
    """The logs of the folder are the runs of `runs.sh`, and each number of the tables and
    of the short result of the text is a number of the logs."""
    runs = (FOLDER / "runs.sh").read_text()
    head, found = read("train")
    command = "train.py seeds=0,1,2,3,4,5 kinds=both,own,opposite workers=20"
    assert head[0] == f"$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python {command}"
    assert f"./run.sh train {command}\n" in runs
    assert head[1] == f"lesson 3000,1000, check 1000, kinds both,own,opposite, {sat_costed.NUMBERS}"
    assert [line["seed"] for line in found] == [seed for seed in range(6) for _ in range(8)]
    for seed in range(6):
        mine = found[8 * seed : 8 * seed + 8]
        assert [line["rule"] for line in mine] == ["present", "hand"] + ["turn"] * 6
        assert [(line["kind"], line["turn"]) for line in mine[2:]] == [
            (kind, turn) for kind in ("both", "own", "opposite") for turn in (0, 1)
        ]
        # The first turn of each kind has the same searches and costs: random guesses.
        first = [line for line in mine[2:] if line["turn"] == 0]
        assert len({(line["guesses"], line["first_guesses"], line["flat"]) for line in first}) == 1
        for line in mine:
            assert [one["set"] for one in line["check"]] == [list(one) for one in train.CHECK]
            assert all(one["capped"] == one["wrong"] == 0 for one in line["check"])
            assert all(one["formulas"] == 1000 for one in line["check"])
        assert len({tuple(one["answers"] for one in line["check"]) for line in mine}) == 1
        for line in mine[2:]:
            assert line["capped"] == 0 and line["states"] == 4000 and line["formulas"] == 2000
            assert line["loss"] < line["flat"] and line["score"]["kind"] == line["kind"]
            width = len(sat_costed.KINDS[line["kind"]])
            shapes = [(len(weights), len(weights[0])) for weights, _ in line["score"]["layers"]]
            assert shapes == [(width, 16), (16, 16), (16, 1)]
    lines, fresh = read("fresh")
    command = "searches.py logs=train formulas=2000 turns=all workers=20"
    assert lines[0] == f"$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python {command}"
    assert f"./run.sh fresh {command}\n" in runs
    assert lines[1] == "formulas 2000, seed 0, turns all, limit 20000, logs train"
    assert [line["rule"] for line in fresh] == ["present", "random", "hand"] + ["turn"] * 36
    turns = [line for line in found if line["rule"] == "turn"]
    assert [(line["seed"], line["kind"], line["turn"]) for line in fresh[3:]] == [
        (line["seed"], line["kind"], line["turn"]) for line in turns
    ]
    for line in fresh:
        assert [one["set"] for one in line["sets"]] == [list(one) for one in searches.SETS]
        assert all(one["formulas"] == 2000 for one in line["sets"])
        assert all(one["capped"] == one["wrong"] == 0 for one in line["sets"])
        assert [one["new"] for one in line["sets"]] == [2000, 2000, 2000, 2000, 1938]
        assert line["rule"] == "present" or all(one["same"] == 2000 for one in line["sets"])
    # A line of the log is the searches of its score: one score, with the set of 10 variables.
    line, given = fresh[3], turns[0]
    formulas = train.formulas_of(searches.SETS[0], 2000, [0, 3, 0])
    score = sat_costed.Score.of(given["score"])
    facts = sat_costed.facts_of(formulas[:300], sat_costed.searches(formulas[:300], score))
    assert facts["wrong"] == 0 and facts["guesses"] < line["sets"][0]["guesses"]
    whole = sat_costed.facts_of(formulas, sat_costed.searches(formulas, score))
    assert {key: line["sets"][0][key] for key in whole} == whole

    # The text.
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())

    def mean(line, number, key, where="sets"):
        return line[where][number][key] / line[where][number]["formulas"]

    def cell(lines, number, key):
        values = [mean(line, number, key) for line in lines]
        if len(values) == 1:
            return f"{values[0]:.2f}"
        return f"{min(values):.2f} to {max(values):.2f}"

    def of(rule, kind=None, turn=None):
        return [
            line
            for line in fresh
            if line["rule"] == rule
            and (kind is None or (line["kind"], line["turn"]) == (kind, turn))
        ]

    names = {
        "the present model: the first variable is true": of("present"),
        "random": of("random"),
        "written by a person": of("hand"),
        "**learned, reads both: first turn**": of("turn", "both", 0),
        "learned, reads both: second turn": of("turn", "both", 1),
        "learned, reads the literal only: first turn": of("turn", "own", 0),
        "learned, reads the literal only: second turn": of("turn", "own", 1),
        "learned, reads the opposite only: first turn": of("turn", "opposite", 0),
        "learned, reads the opposite only: second turn": of("turn", "opposite", 1),
    }
    rows = [line for line in text.splitlines() if line.startswith("| ") and "Rule" not in line]
    assert len(rows) == 2 * len(names)
    for start, key in ((0, "guesses"), (len(names), "backs")):
        for row, (name, lines) in zip(rows[start : start + len(names)], names.items()):
            assert len(lines) == (6 if name.lstrip("*").startswith("learned") else 1)
            cells = " | ".join(cell(lines, number, key) for number in range(5))
            assert row == f"| {name} | {cells} |"
    (present,), (hand,), both = of("present"), of("hand"), of("turn", "both", 0)
    ratios = [mean(present, 3, "guesses") / mean(line, 3, "guesses") for line in both]
    text_of = f"the six learned scores make {cell(both, 3, 'guesses')} guesses for a formula. The"
    text_of = f"{text_of} present rule makes {cell([present], 3, 'guesses')}, which is"
    text_of = f"{text_of} {min(ratios):.1f} to {max(ratios):.1f} times as many, and a rule that a"
    assert f"{text_of} person wrote makes {cell([hand], 3, 'guesses')}." in flat
    assert cell(both, 3, "guesses") == "22.55 to 24.91"
    assert cell([present], 3, "guesses") == "240.20"
    backs = [mean(present, 3, "backs") / mean(line, 3, "backs") for line in both]
    text_of = f"the present rule makes {min(ratios):.1f} to {max(ratios):.1f} times as many guesses"
    text_of = f"{text_of} as a learned score, and takes back {min(backs):.1f} to {max(backs):.1f}"
    assert f"{text_of} times as many." in flat
    fewer = [100 * (1 - mean(line, 3, "guesses") / mean(hand, 3, "guesses")) for line in both]
    less = [100 * (1 - mean(line, 3, "backs") / mean(hand, 3, "backs")) for line in both]
    text_of = f"a learned score makes {min(fewer):.0f}% to {max(fewer):.0f}% fewer guesses, and"
    assert f"{text_of} takes back {min(less):.0f}% to {max(less):.0f}% fewer." in flat
    # The second turn: its score makes more guesses in each training, with 50 variables,
    # and in the check of each training with 30 variables.
    second = of("turn", "both", 1)
    assert sum(mean(a, 3, "guesses") < mean(b, 3, "guesses") for a, b in zip(both, second)) == 6
    checks = {
        turn: [line for line in turns if (line["kind"], line["turn"]) == ("both", turn)]
        for turn in (0, 1)
    }
    better = sum(
        mean(a, 2, "guesses", "check") < mean(b, 2, "guesses", "check")
        for a, b in zip(checks[0], checks[1], strict=True)
    )
    text_of = "makes fewer guesses than that of the second turn in 6 of 6 trainings, and in the"
    text_of = f"{text_of} checks of the trainings (formulas with 30 variables) in {better} of 6."
    assert text_of in flat
    assert "2,000, 2,000, 2,000, 2,000 and 1,938 are in no lesson and in no check" in flat
    assert "can come twice, and 62 of them do." in flat
    seconds = sorted({line["seconds"] for line in turns})
    assert f"A training takes {seconds[0]:.0f} to {seconds[-1]:.0f} seconds with 20" in flat
    assert "That is 18 trainings of 2 turns." in flat and len(turns) == 36
    assert "**What this is not.** No model has the learned guess." in flat
    assert not [line for line in text.splitlines() if len(line) > 100 and not line.startswith("|")]


def test_the_part_of_the_main_text():
    flat = " ".join((REPO_DIR / "README.md").read_text().split())
    _, fresh = read("fresh")
    (present,) = [line for line in fresh if line["rule"] == "present"]
    (hand,) = [line for line in fresh if line["rule"] == "hand"]
    both = [line for line in fresh if line["rule"] == "turn" and line.get("kind") == "both"]
    both = [line for line in both if line["turn"] == 0]
    values = [line["sets"][3]["guesses"] / 2000 for line in both]
    text_of = f"the six learned scores make {min(values):.2f} to {max(values):.2f} guesses for a"
    text_of = f"{text_of} formula, the present rule {present['sets'][3]['guesses'] / 2000:.2f},"
    text_of = f"{text_of} and a rule that a person wrote {hand['sets'][3]['guesses'] / 2000:.2f}."
    assert text_of in flat
    assert "No model has the learned guess: each search of the experiment is a plain" in flat
    for kind, low, high in (("own", "36.27", "44.69"), ("opposite", "38.51", "42.14")):
        mine = [line for line in fresh if line["rule"] == "turn" and line.get("kind") == kind]
        values = [line["sets"][3]["guesses"] / 2000 for line in mine if line["turn"] == 0]
        assert (f"{min(values):.2f}", f"{max(values):.2f}") == (low, high) and len(values) == 6
    text_of = "The six scores that read the counts of the literal only make 36.27 to 44.69, and"
    assert f"{text_of} those that read the counts of its opposite only 38.51 to 42.14" in flat
    text_of = "Two tests read the logs in `experiments/formula_guess/logs/`, and one of them reads"
    assert f"{text_of} the text of its folder." in flat
