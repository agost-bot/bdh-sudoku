"""Tests of the experiment `experiments/formula_marks`: its script, and the numbers of its
text against its logs."""

import importlib.util
import json
import re
import sys

import numpy as np
import pytest

from bdh_sudoku.backtracking import sat, sat_costed, sat_marked
from bdh_sudoku.backtracking.fast import FastKernel
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "formula_marks"
GUESS = REPO_DIR / "experiments" / "formula_guess"
# The arguments of a tiny training.
TINY = ("lesson=120,40", "formulas=12", "searched=100", "states=150", "tried=4", "steps=200")
FACTS = {"formulas", "guesses", "backs", "answers", "capped", "wrong"}


@pytest.fixture(scope="module")
def learn():
    spec = importlib.util.spec_from_file_location("formula_marks_learn", FOLDER / "learn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def inside():
    spec = importlib.util.spec_from_file_location("formula_marks_inside", FOLDER / "inside.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(script, monkeypatch, capsys, *arguments):
    """Run a script with arguments and return the lines of its output."""
    monkeypatch.setattr(sys, "argv", [f"{script.__name__}.py", *arguments])
    script.main()
    return capsys.readouterr().out.splitlines()


def test_the_lines_of_the_script(learn, monkeypatch, capsys):
    """A tiny run of two seeds and two forms: the head, the lines of the two rules with no
    training, and a line for each turn of each training, with its score."""
    given = ("seeds=0,3", "forms=3:4,5:2", "draw=2", *TINY)
    head, first, hand, known, *lines = run(learn, monkeypatch, capsys, *given)
    told = sat_marked.NUMBERS | {"searched": 100, "states": 150, "tried": 4, "steps": 200}
    told = {key: told[key] for key in told if key not in ("marks", "classes")}
    assert head == f"lesson 120,40, formulas 12, draw 2, forms 3:4,5:2, {told}"
    first, hand, known = json.loads(first), json.loads(hand), json.loads(known)
    lines = [json.loads(line) for line in lines]
    sets = [list(one) for one in learn.SEARCHES.SETS]
    # The formulas of the searches are those of `../formula_guess/searches.py` with the
    # seed of the draw.
    quiz = [
        learn.TRAIN.formulas_of(one, 12, [2, 3, number])
        for number, one in enumerate(learn.SEARCHES.SETS)
    ]
    assert learn.TRAIN.formulas_of(sets[0], 12, [0, 3, 0]) != quiz[0]
    for line, name, rule in (
        (first, "present", sat_costed.first_rule), (hand, "hand", sat_costed.short_rule),
        (known, "open", sat_costed.open_rule),
    ):
        assert set(line) == {"rule", "sets", "seconds"} and line["rule"] == name
        assert [one["set"] for one in line["sets"]] == sets
        for one, formulas in zip(line["sets"], quiz, strict=True):
            runs = sat_costed.searches(formulas, None, rule=rule)
            facts = {"set": one["set"]} | sat_costed.facts_of(formulas, runs) | {"new": 12}
            assert one == facts | ({} if name == "present" else {"same": 12})
    assert hand["sets"][3]["guesses"] < first["sets"][3]["guesses"]
    assert known["sets"][3]["guesses"] not in (hand["sets"][3]["guesses"], 0)
    # A line for each form, each seed and each turn, in this order.
    assert [(line["form"], line["seed"], line["turn"]) for line in lines] == [
        (form, seed, turn) for form in ([3, 4], [5, 2]) for seed in (0, 3) for turn in (0, 1)
    ]
    for line in lines:
        marks, classes = line["form"]
        assert set(line) == {
            "rule", "form", "seed", "turn", "formulas", "guesses", "backs", "kept", "states",
            "first_guesses", "capped", "loss", "flat", "whole", "marks", "classes", "lost",
            "most", "sets", "score", "seconds",
        }
        assert line["rule"] == "turn" and line["formulas"] == 100 and line["states"] == 150
        assert 1 <= line["marks"] <= marks and 1 <= line["classes"] <= classes
        score = sat_marked.Marked.of(line["score"])
        assert (len(score.bias), len(score.levels) + 1) == (line["marks"], line["classes"])
        assert [one["set"] for one in line["sets"]] == sets
        for one, formulas, base in zip(line["sets"], quiz, first["sets"], strict=True):
            assert set(one) == FACTS | {"set", "new", "same"}
            # The searches of the line are those of its score, and each says what the
            # search of the present rule says.
            runs = sat_costed.searches(formulas, score)
            assert {key: one[key] for key in FACTS} == sat_costed.facts_of(formulas, runs)
            assert one["same"] == 12 and one["answers"] == base["answers"]
            assert one["wrong"] == one["capped"] == 0 and one["new"] == 12
    # The trainings of a seed are those of `learned_marks` with its lesson.
    mine = [line for line in lines if (line["form"], line["seed"]) == ([5, 2], 3)]
    numbers = {"searched": 100, "states": 150, "tried": 4, "steps": 200, "marks": 5, "classes": 2}
    _, scores, facts = sat_marked.learned_marks(learn.TRAIN.lesson_of(3, [120, 40]), 3, **numbers)
    for line, score, fact in zip(mine, scores, facts, strict=True):
        assert line["score"] == score.lists()
        assert {key: line[key] for key in fact} == fact


def test_the_arguments_of_the_script(learn, monkeypatch, capsys):
    def never(*given, **named):
        raise AssertionError("A script with a wrong argument trains.")

    monkeypatch.setattr(sat_marked, "learned_marks", never)
    wrong = {
        ("seeds=1,1",): "A seed is there twice.",
        ("forms=8",): "The argument `forms` has pairs as 8:16, with commas.",
        ("forms=8:x",): "The argument `forms` has pairs as 8:16, with commas.",
        ("forms=8:16:2",): "The argument `forms` has pairs as 8:16, with commas.",
        ("forms=0:16",): "A form has 1 mark or more, and 1 class or more.",
        ("forms=8:0",): "A form has 1 mark or more, and 1 class or more.",
        ("forms=8:16,8:16",): "A form is there twice.",
        ("lesson=10",): "The argument `lesson` has 2 numbers.",
        ("lesson=10,-1",): "The argument `lesson` is 0 or more.",
        ("seeds=-1",): "The argument `seeds` is 0 or more.",
        ("draw=-1",): "The argument `draw` is 0 or more.",
        ("nets=none",): "There is no log `none` of `../formula_guess`.",
        ("formulas=0",): "The argument `formulas` is 1 or more.",
        ("limit=0",): "The argument `limit` is 1 or more.",
        ("workers=0",): "The argument `workers` is 1 or more.",
        ("turns=0",): "The argument `turns` is 1 or more.",
        ("turns=4",): "The argument `turns` is 3 at most.",
        ("seeds=3,1000",): "The argument `seeds` has numbers under 1000.",
        ("top=0",): "The argument `top` is 1 or more.",
        ("marks=3",): "The script has no argument `marks`.",
        ("classes=3",): "The script has no argument `classes`.",
        ("formulas=3", "formulas=4"): "The argument `formulas` is there twice.",
        ("tried=1", "lesson=2,2", "formulas=2"): (
            "The argument `tried` is 2 or more: a fit compares guesses of a state."
        ),
    }
    for arguments, text in wrong.items():
        with pytest.raises(SystemExit) as failure:
            run(learn, monkeypatch, capsys, *arguments)
        assert str(failure.value) == text, arguments
    assert capsys.readouterr().out == ""
    # The limit of the searches is that of the trainings and of each search of the script.
    seen, given = [], []

    def searched(quiz, known, base, **how):
        seen.append(how)
        return [], []

    def learned(formulas, seed, workers=1, **numbers):
        given.append((seed, workers, numbers))
        none = {"marks": [], "bias": [], "out": [], "levels": []}
        return None, [sat_marked.Marked.of(none)], [{}]

    monkeypatch.setattr(learn.SEARCHES, "facts_of", searched)
    monkeypatch.setattr(sat_marked, "learned_marks", learned)
    lines = run(learn, monkeypatch, capsys, "limit=7", "lesson=2,2", "formulas=2", "workers=3")
    assert [(how.get("rule"), how["limit"], how["workers"]) for how in seen] == [
        (sat_costed.first_rule, 7, 3), (sat_costed.short_rule, 7, 3),
        (sat_costed.open_rule, 7, 3), (None, 7, 3),
    ]
    assert given == [(0, 3, sat_marked.NUMBERS | {"limit": 7})]
    assert len(lines) == 5 and json.loads(lines[4])["form"] == [8, 16]
    assert lines[0].startswith("lesson 2,2, formulas 2, draw 0, forms 8:16, ")
    # With `nets`, the scores of a log of the nets with a point are searched too: each
    # score of the kind that reads the counts of the literal and of its opposite.
    seen.clear()
    lines = run(learn, monkeypatch, capsys, "nets=train", "lesson=2,2", "formulas=2")
    assert lines[0].startswith("lesson 2,2, formulas 2, draw 0, nets train, forms 8:16, ")
    nets = [json.loads(line) for line in lines[4:-1]]
    assert [(line["rule"], line["seed"], line["turn"]) for line in nets] == [
        ("net", seed, turn) for seed in range(6) for turn in (0, 1)
    ]
    scores = [how["score"] for how in seen[3:-1]]
    assert len(scores) == 12 and all(isinstance(score, sat_costed.Score) for score in scores)
    assert all(score.kind == "both" for score in scores)
    logged = learn.SEARCHES.read(GUESS / "logs" / "train.log")[3]
    assert [score.lists() for score in scores] == [
        line["score"] for line in logged if line["kind"] == "both"
    ]
    assert len(logged) == 36


def test_the_lines_of_the_model_with_the_guess(learn, inside, monkeypatch, capsys, tmp_path):
    """A tiny log of the training, and the model with each of its scores: the model makes
    the guesses of the plain search for each formula."""
    given = ("seeds=0,3", "forms=3:4,5:2", "draw=2", *TINY)
    log = run(learn, monkeypatch, capsys, *given)
    (tmp_path / "tiny.log").write_text("\n".join(["$ the command", *log]) + "\n")
    monkeypatch.setattr(inside, "LOGS", tmp_path)
    head, *lines = run(inside, monkeypatch, capsys, "log=tiny", "events=all", "threads=2")
    assert head == (
        "log tiny, formulas 12, draw 2, forms 3:4,5:2, turns last, events all, "
        "limit 5000000, guesses 20000"
    )
    lines = [json.loads(line) for line in lines]
    sets = [list(one) for one in learn.SEARCHES.SETS]
    logged = [json.loads(line) for line in log[1:]]
    assert [line["rule"] for line in logged[:3]] == ["present", "hand", "open"]
    # The model with no score, for each set.
    present = lines[:5]
    assert [line["set"] for line in present] == sets
    for number, line in enumerate(present):
        assert set(line) == {
            "rule", "set", "neurons", "formulas", "stopped", "guesses", "backs", "rounds",
            "plain", "seconds",
        }
        assert line["rule"] == "present" and line["formulas"] == line["stopped"] == 12
        assert line["neurons"] == sat.build(sets[number][1], sets[number][3]).count
        assert line["guesses"] == line["plain"] == logged[0]["sets"][number]["guesses"]
        assert line["backs"] == logged[0]["sets"][number]["backs"]
    # The model with the score of the last turn of each training, for each set.
    turns = [line for line in logged if line["rule"] == "turn" and line["turn"] == 1]
    assert [(line["form"], line["seed"], line["turn"], line["set"]) for line in lines[5:]] == [
        (one["form"], one["seed"], 1, kind) for one in turns for kind in sets
    ]
    assert len(lines) == 5 + 4 * 5
    for place, line in enumerate(lines[5:]):
        one, number = turns[place // 5], place % 5
        assert set(line) == {
            "rule", "form", "seed", "turn", "set", "neurons", "formulas", "most", "solvable",
            "stopped", "same_answer", "satisfied", "same_counts", "events", "same_guesses",
            "guesses", "backs", "rounds", "rounds_max", "max_sigma", "x_active", "y_active",
            "plain", "seconds",
        }
        score = sat_marked.Marked.of(one["score"])
        model = sat.build(sets[number][1], sets[number][3], guess=score)
        assert line["neurons"] == model.count > present[number]["neurons"]
        # The bound of the sums of the score, for the formulas of the set and this model.
        formulas = learn.TRAIN.formulas_of(learn.SEARCHES.SETS[number], 12, [2, 3, number])
        assert line["most"] == score.most(sat_marked.most_read(formulas), 2 * sets[number][1])
        for key in ("formulas", "stopped", "same_answer", "same_counts", "events"):
            assert line[key] == 12, key
        assert line["same_guesses"] == 12 and line["satisfied"] == line["solvable"]
        assert line["solvable"] == one["sets"][number]["answers"]
        # The guesses are those of the plain searches of the log.
        assert line["plain"] == [line["guesses"], line["backs"]]
        assert line["plain"] == [one["sets"][number][key] for key in ("guesses", "backs")]
    # With `turns=all` each turn has its lines, and with `forms` only the named forms.
    given = ("log=tiny", "forms=5:2", "turns=all", "events=3", "threads=2")
    head, *lines = run(inside, monkeypatch, capsys, *given)
    assert head == (
        "log tiny, formulas 12, draw 2, forms 5:2, turns all, events 3, "
        "limit 5000000, guesses 20000"
    )
    lines = [json.loads(line) for line in lines[5:]]
    assert [(line["form"], line["seed"], line["turn"]) for line in lines[::5]] == [
        ([5, 2], seed, turn) for seed in (0, 3) for turn in (0, 1)
    ]
    assert all(line["events"] == 3 == line["same_guesses"] for line in lines)
    # The plain searches have the limit of guesses of the log. With a log that says 3, a
    # search with more guesses is cut, and it counts for no agreement.
    cut = ["$ the command", log[0].replace("'limit': 20000", "'limit': 3"), *log[1:]]
    assert cut[1] != log[0]
    (tmp_path / "cut.log").write_text("\n".join(cut) + "\n")
    head, *lines = run(inside, monkeypatch, capsys, "log=cut", "forms=5:2", "threads=2")
    assert head.endswith(", events 200, limit 5000000, guesses 3")
    lines = [json.loads(line) for line in lines[5:]]
    whole = []
    for place, line in enumerate(lines):
        number = place % 5
        score = sat_marked.Marked.of(turns[2 + place // 5]["score"])
        formulas = learn.TRAIN.formulas_of(learn.SEARCHES.SETS[number], 12, [2, 3, number])
        runs = sat_costed.searches(formulas, score, limit=3)
        whole.append(sum(not one.capped for one in runs))
        assert line["stopped"] == 12 and line["same_answer"] <= whole[-1]
        assert line["same_counts"] == line["same_guesses"] == whole[-1]
    assert len(lines) == 10 and min(whole) == 0 and 3 < max(whole) < 12
    # A run that the limit of rounds ended counts with the rounds of the limit.
    given = ("log=tiny", "forms=5:2", "limit=50", "threads=2")
    head, *lines = run(inside, monkeypatch, capsys, *given)
    assert head.endswith(", events 200, limit 50, guesses 20000") and len(lines) == 15
    for line in map(json.loads, lines):
        assert line["stopped"] == 0 and line["rounds"] == 12 * 50
    wrong = {
        ("log=none",): "There is no log `none`.",
        ("log=tiny", "turns=first"): "The argument `turns` is all or last.",
        ("log=tiny", "events=some"): "The argument `events` is a number, or all.",
        ("log=tiny", "forms=8:16"): "The log has no form 8:16.",
        ("log=tiny", "limit=0"): "The argument `limit` is 1 or more.",
        ("log=tiny", "workers=0"): "The argument `workers` is 1 or more.",
        ("log=tiny", "threads=0"): "The argument `threads` is 1 or more.",
        ("log=tiny", "seeds=0"): "The script has no argument `seeds`.",
    }
    for arguments, text in wrong.items():
        with pytest.raises(SystemExit) as failure:
            run(inside, monkeypatch, capsys, *arguments)
        assert str(failure.value) == text, arguments
    assert capsys.readouterr().out == ""


# ---- The logs of the folder and the numbers of its text ---------------------------------------

FORMS = ((4, 16), (8, 16), (16, 16), (8, 8), (8, 32))
SETS = ("3 literals, 10 variables", "3 literals, 20 variables", "3 literals, 30 variables")
SETS += ("3 literals, 50 variables", "mixed, 12 variables")


def read(name, folder=FOLDER):
    lines = (folder / "logs" / f"{name}.log").read_text().splitlines()
    return lines, [json.loads(line) for line in lines if line.startswith("{")]


def mean(line, number, key="guesses"):
    return line["sets"][number][key] / line["sets"][number]["formulas"]


def spread(lines, number):
    """Return the lowest and the highest mean of the guesses of some lines, as in the text."""
    values = [mean(line, number) for line in lines]
    return f"{min(values):.2f} to {max(values):.2f}"


def turns_of(lines, rule, turn, form=None):
    return [
        line for line in lines
        if line["rule"] == rule and line["turn"] == turn
        and (form is None or tuple(line["form"]) == form)
    ]


def test_the_logs_and_the_numbers_of_the_text(learn):
    """The logs of the folder are the runs of `runs.sh`, and each number of the tables and
    of the short result of the text is a number of the logs."""
    runs = (FOLDER / "runs.sh").read_text()
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    told = {key: sat_marked.NUMBERS[key] for key in sat_marked.NUMBERS}
    told = {key: told[key] for key in told if key not in ("marks", "classes")}
    sets = [list(one) for one in learn.SEARCHES.SETS]

    # --- The run of the forms, on the formulas of the earlier experiment ---
    lines, sizes = read("sizes")
    command = "learn.py seeds=0,1,2,3,4,5 forms=4:16,8:16,16:16,8:8,8:32 workers=20"
    assert lines[0] == f"$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python {command}"
    assert f"./run.sh sizes {command}\n" in runs
    forms = "4:16,8:16,16:16,8:8,8:32"
    assert lines[1] == f"lesson 3000,1000, formulas 2000, draw 0, forms {forms}, {told}"
    assert [line["rule"] for line in sizes] == ["present", "hand", "open"] + ["turn"] * 60
    assert [(tuple(line["form"]), line["seed"], line["turn"]) for line in sizes[3:]] == [
        (form, seed, turn) for form in FORMS for seed in range(6) for turn in (0, 1)
    ]
    for form in FORMS:
        first, second = (turns_of(sizes, "turn", turn, form) for turn in (0, 1))
        assert len(first) == len(second) == 6
        assert f"| {form[0]}:{form[1]} | {spread(first, 3)} | {spread(second, 3)} |\n" in text
    # A score has the classes of its form, and it can have fewer marks than its net.
    assert all(line["classes"] == line["form"][1] for line in sizes[3:])
    fewer = [(line["marks"], line["form"][0]) for line in sizes[3:]]
    fewer = sorted(pair for pair in fewer if pair[0] != pair[1])
    assert fewer == [(7, 8), (7, 8), (14, 16), (15, 16)]
    text_of = "Four of the 60 scores have fewer marks than their net: 14 and 15 of 16, and twice"
    assert f"{text_of} 7 of 8." in flat
    # The lines of the rules with no training are those of the log of the earlier
    # experiment: the formulas are the same.
    _, old = read("fresh", GUESS)
    for line in sizes[:3]:
        (same,) = [one for one in old if one["rule"] == line["rule"]]
        assert line["sets"] == same["sets"]
    nets = [line for line in old if line["rule"] == "turn" and line["kind"] == "both"]
    text_of = f"The present rule makes {mean(sizes[0], 3):.2f} there, the rule of Jeroslow and"
    text_of = f"{text_of} Wang {mean(sizes[2], 3):.2f}, and the nets of `../formula_guess`"
    text_of = f"{text_of} {spread([line for line in nets if line['turn'] == 0], 3)} (first turn)"
    assert f"{text_of} and {spread([line for line in nets if line['turn'] == 1], 3)}" in flat

    # --- The run of the form of the default, on the formulas of a second draw ---
    lines, fresh = read("fresh")
    command = "learn.py seeds=0,1,2,3,4,5 forms=8:16 draw=1 nets=train workers=20"
    assert lines[0] == f"$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python {command}"
    assert f"./run.sh fresh {command}\n" in runs
    assert lines[1] == f"lesson 3000,1000, formulas 2000, draw 1, nets train, forms 8:16, {told}"
    rules = ["present", "hand", "open"] + ["net"] * 12 + ["turn"] * 12
    assert [line["rule"] for line in fresh] == rules
    assert [(line["seed"], line["turn"]) for line in fresh[3:15]] == [
        (seed, turn) for seed in range(6) for turn in (0, 1)
    ]
    assert [(line["form"], line["seed"], line["turn"]) for line in fresh[15:]] == [
        ([8, 16], seed, turn) for seed in range(6) for turn in (0, 1)
    ]
    for line in sizes + fresh:
        assert [one["set"] for one in line["sets"]] == sets
        assert all(one["formulas"] == 2000 for one in line["sets"])
        assert all(one["capped"] == one["wrong"] == 0 for one in line["sets"])
        assert line["rule"] == "present" or all(one["same"] == 2000 for one in line["sets"])
    for found, new in ((sizes, 1938), (fresh, 1945)):
        for line in found:
            assert [one["new"] for one in line["sets"]] == [2000, 2000, 2000, 2000, new]
            assert [one["answers"] for one in line["sets"]] == [
                one["answers"] for one in found[0]["sets"]
            ]
    # The formulas of the two draws are others, but for short mixed formulas: a count of
    # the formulas of the draw 1 that are also in a lesson of a training, or in the draw 0.
    lessons = [learn.TRAIN.lesson_of(seed, [3000, 1000]) for seed in range(6)]
    known = {str(formula) for lesson in lessons for formula, _ in lesson}
    shared, quiz = [], []
    for number, one in enumerate(learn.SEARCHES.SETS):
        quiz.append(learn.TRAIN.formulas_of(one, 2000, [1, 3, number]))
        old = learn.TRAIN.formulas_of(one, 2000, [0, 3, number])
        first, second = ([str(formula) for formula, _ in found] for found in (old, quiz[-1]))
        first = set(first)
        shared.append((sum(text in known for text in second), sum(
            text in known and text in first for text in second
        )))
        assert not [text for text in second if text in first and text not in known]
        # A formula that comes again has one clause or none.
        assert all(text.count("[") <= 2 for text in second if text in known)
        assert fresh[0]["sets"][number]["new"] == 2000 - shared[-1][0]
    assert shared == [(0, 0)] * 4 + [(55, 51)]
    text_of = "Of its 8,000 formulas with 3 literals in a clause, none is in a lesson of the six"
    text_of = f"{text_of} trainings or in the draw 0. Of its 2,000 mixed formulas, 55 are also in"
    text_of = f"{text_of} a lesson and 51 of these also in the draw 0: formulas with one clause or"
    assert f"{text_of} none, which a draw makes again." in flat
    text_of = "of a second draw, which are in no lesson and not among the formulas that I chose"
    assert f"{text_of} the form with, the six scores make" in flat
    assert all(a != b for a, b in zip(sizes[0]["sets"], fresh[0]["sets"], strict=True))
    present, hand, known = fresh[:3]
    columns = [turns_of(fresh, rule, turn) for rule in ("net", "turn") for turn in (0, 1)]
    assert [len(column) for column in columns] == [6, 6, 6, 6]
    for number, name in enumerate(SETS):
        row = f"| {name} | {mean(present, number):.2f} | {mean(known, number):.2f}"
        row = f"{row} | {mean(hand, number):.2f} | "
        assert row + " | ".join(spread(column, number) for column in columns) + " |\n" in text
    last = columns[3]
    for line in turns_of(fresh, "turn", 0) + last:
        assert (line["marks"], line["classes"]) == (8, 16) and line["capped"] == 0
        assert line["states"] == 4000 and line["formulas"] == 2000
        assert line["whole"] < line["flat"] and line["loss"] < line["flat"]
        score = sat_marked.Marked.of(line["score"])
        assert np.abs(score.marks).max() == 32 and len(score.levels) == 15
    # The weights of the edges that a score gives a model, and the bound of its sums: for
    # the most places of a literal in a formula of its lesson, and for 40 literals.
    weight = 0
    read_most = [sat_marked.most_read(lesson) for lesson in lessons]
    assert all(max(variables for _, variables in lesson) == 20 for lesson in lessons)
    for line in turns_of(fresh, "turn", 0) + last:
        score = sat_marked.Marked.of(line["score"])
        tables = [score.marks, score.bias, score.out, score.levels, score.levels + 1]
        weight = max(weight, *(int(np.abs(table).max()) for table in tables))
        assert line["most"] == score.most(read_most[line["seed"]], 40) < 2**31
    text_of = f"No weight of an edge that a score of the run gives a model is above {weight:,} in"
    assert f"{text_of} size: an edge of the fast kernel has 32 bits." in flat and weight < 2**16
    # What the step to whole numbers costs in the fit of a turn, and what the runs say of
    # its cost in guesses.
    both = turns_of(fresh, "turn", 0) + last
    worse = sorted(round(line["whole"] - line["loss"], 5) for line in both)
    better = sorted(round(line["flat"] - line["loss"], 5) for line in both)
    assert len(both) == 12 and worse[0] > 0
    text_of = f"its loss is {worse[0]:.5f} to {worse[-1]:.5f} above that of the net, where the"
    text_of = f"{text_of} net is {better[0]:.5f} to {better[-1]:.5f} below one number for each"
    assert f"{text_of} literal." in flat
    assert all(line["whole"] > line["loss"] for line in sizes[3:])
    # The scores of the second turn with more guesses than the net of their seed, by set.
    assert [line["seed"] for line in last] == [line["seed"] for line in columns[1]]
    for number, more in enumerate((5, 4, 2, 2, 6)):
        pairs = zip(last, columns[1], strict=True)
        assert more == sum(
            mine["sets"][number]["guesses"] > net["sets"][number]["guesses"] for mine, net in pairs
        )
    text_of = "For the mixed formulas, each of the six scores of the second turn makes more"
    text_of = f"{text_of} guesses than the net with the same seed: {spread(last, 4)} against"
    assert f"{text_of} {spread(columns[1], 4)}." in flat
    assert "so no run says what the step costs in guesses." in flat
    # The sentences of the short result and of what the runs say.
    text_of = f"the six scores make {spread(last, 3)} guesses for a formula. The present rule"
    text_of = f"{text_of} makes {mean(present, 3):.2f}, the rule of Jeroslow and Wang, a known"
    text_of = f"{text_of} rule that a person wrote, makes {mean(known, 3):.2f}, and the six nets"
    assert f"{text_of} of `../formula_guess` make {spread(columns[1], 3)}." in flat
    text_of = f"the second turn make {spread(last, 3)} guesses for a formula with 50 variables,"
    text_of = f"{text_of} and the nets with numbers with a point {spread(columns[0], 3)} and"
    assert f"{text_of} {spread(columns[1], 3)} in their two turns." in flat
    assert f"The scores of the first turn have a wider range, {spread(columns[2], 3)}." in flat
    # Each score of the second turn against the rules with no training, set by set.
    for number in range(5):
        worst = max(line["sets"][number]["guesses"] for line in last)
        others = [line["sets"][number]["guesses"] for line in (hand, known)]
        assert worst < min(present["sets"][number]["guesses"], *others)
        assert (min(others) > present["sets"][number]["guesses"]) == (number == 4)
    text_of = "For each of the five sets, also those with 30 and with 50 variables, each of the"
    text_of = f"{text_of} six scores of the second turn makes fewer guesses than the present rule"
    assert f"{text_of} and than each of the two rules of a person." in flat
    text_of = "For the mixed formulas, the two rules of a person make more guesses than the"
    assert f"{text_of} present rule." in flat
    seconds = sorted(line["seconds"] for line in last)
    assert "It takes under 10 seconds with 20 processes" in flat
    assert 3 < seconds[0] and seconds[-1] < 10
    # The example of a score is the score of the last turn of the seed 0.
    score = last[0]["score"]
    assert last[0]["seed"] == 0
    for number, words in enumerate((("marks", "bias", "weight in the number"), ("", "", ""))):
        row = [words[0], re.escape(str(score["marks"][number])), words[1]]
        row += [str(score["bias"][number]), words[2], str(score["out"][number])]
        # A row of the example: these parts in this order, with spaces between them.
        row = "[ ]+".join(part for part in row if part)
        assert re.search(f"^[ ]*{row}$", text, re.M), row
    assert f"        ... {len(score['bias']) - 2} marks more\n" in text
    assert "levels  " + ", ".join(str(level) for level in score["levels"]) + "\n" in text
    # A line of the log is the searches of its score: one score, with the set of 10 variables.
    formulas = learn.TRAIN.formulas_of(learn.SEARCHES.SETS[0], 2000, [1, 3, 0])
    marked = sat_marked.Marked.of(score)
    whole = sat_costed.facts_of(formulas, sat_costed.searches(formulas, marked))
    assert {key: last[0]["sets"][0][key] for key in whole} == whole
    # Each score of the log is another one.
    scores = [json.dumps(line["score"]) for line in sizes + fresh if line["rule"] == "turn"]
    assert len(set(scores)) == 60 + 12 - 12
    # The form 8:16 of the two runs has the same trainings: a draw changes the formulas of
    # the searches only.
    assert scores[-12:] == [
        json.dumps(line["score"]) for line in sizes if line.get("form") == [8, 16]
    ]

    # --- The run of the model with each score of the second turn ---
    lines, inside = read("inside")
    command = "inside.py log=fresh events=all threads=12 workers=20"
    assert lines[0] == f"$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python {command}"
    assert f"./run.sh inside {command}\n" in runs
    head = "log fresh, formulas 2000, draw 1, forms 8:16, turns last, events all, limit 5000000"
    assert lines[1] == f"{head}, guesses 20000"
    assert "has the limit of 20,000 guesses of `fresh`, and no search reaches it." in flat
    assert [line["rule"] for line in inside] == ["present"] * 5 + ["turn"] * 30
    assert [line["set"] for line in inside[:5]] == sets
    assert [(line["form"], line["seed"], line["turn"], line["set"]) for line in inside[5:]] == [
        ([8, 16], seed, 1, one) for seed in range(6) for one in sets
    ]
    for number, line in enumerate(inside[:5]):
        assert line["formulas"] == line["stopped"] == 2000
        assert line["guesses"] == line["plain"] == present["sets"][number]["guesses"]
        assert line["backs"] == present["sets"][number]["backs"]
    runs_of = solvable = 0
    places = [sat_marked.most_read(formulas) for formulas in quiz]
    assert places[0] < places[3] < 40
    for place, line in enumerate(inside[5:]):
        logged = last[place // 5]["sets"][place % 5]
        # The bound of the sums of the score in this model, for the formulas of the set.
        score = sat_marked.Marked.of(last[place // 5]["score"])
        assert line["most"] == score.most(places[place % 5], 2 * sets[place % 5][1]) < 2**31
        for key in ("formulas", "stopped", "same_answer", "same_counts", "events"):
            assert line[key] == 2000, key
        assert line["same_guesses"] == 2000
        assert line["satisfied"] == line["solvable"] == logged["answers"]
        assert line["plain"] == [line["guesses"], line["backs"]]
        assert line["plain"] == [logged["guesses"], logged["backs"]]
        runs_of += line["formulas"]
        solvable += line["solvable"]
    assert f"That is {runs_of:,} runs. {solvable:,} of them have an answer" in flat
    assert "10,000 formulas, the model makes the guesses of the plain search" in flat
    assert f"same answer: {runs_of:,} runs, and none differs." in flat
    ratios = []
    for number, name in enumerate(SETS):
        none = inside[number]
        mine = [line for line in inside[5:] if line["set"] == none["set"]]
        assert len({line["neurons"] for line in mine}) == 1 and len(mine) == 6
        rounds = [line["rounds"] / 2000 for line in mine]
        row = f"| {name} | {none['neurons']:,} | {mine[0]['neurons']:,} |"
        row = f"{row} {none['rounds'] / 2000:,.1f} | {min(rounds):,.1f} to {max(rounds):,.1f} |\n"
        assert row in text
        ratios.append(
            (none["rounds"] / 2000 / max(rounds), none["rounds"] / 2000 / min(rounds),
             mine[0]["neurons"] / none["neurons"])
        )
    fifty, mixed = inside[3], inside[4]
    with_guess = [line for line in inside[5:] if line["set"] == fifty["set"]][0]["neurons"]
    text_of = f"The model for 50 variables has {with_guess:,} neurons with the guess and"
    assert f"{text_of} {fifty['neurons']:,} without." in flat
    text_of = f"still take {ratios[3][0]:.1f} to {ratios[3][1]:.1f} times fewer rounds than those"
    assert text_of in flat
    more = [100 / ratios[4][1] - 100, 100 / ratios[4][0] - 100]
    assert f"they take {more[0]:.1f}% to {more[1]:.1f}% more rounds." in flat
    low, high = min(ratio[2] for ratio in ratios), max(ratio[2] for ratio in ratios)
    assert f"A model with a score has {low:.1f} to {high:.1f} times the neurons" in flat
    rounds = sorted(line["rounds"] / 2000 for line in inside[5:] if line["set"] == fifty["set"])
    text_of = f"a run takes a mean of {rounds[0]:,.0f} to {rounds[-1]:,.0f} rounds, where a run"
    assert f"{text_of} of the present model takes a mean of {fifty['rounds'] / 2000:,.0f}." in flat
    rounds = sorted(line["rounds"] / 2000 for line in inside[5:] if line["set"] == mixed["set"])
    text_of = f"more rounds than the present model: {rounds[0]:.1f} to {rounds[-1]:.1f} against"
    assert f"{text_of} {mixed['rounds'] / 2000:.1f}." in flat
    text_of = "For the model with no score, only sums are compared: for each set it makes as"
    text_of = f"{text_of} many guesses as the plain searches with the present rule, and takes as"
    text_of = f"{text_of} many back. That is {fifty['guesses']:,} guesses for the 2,000 formulas"
    assert f"{text_of} with 50 variables." in flat
    bound = max(line["most"] for line in inside[5:])
    assert f"The largest bound of the 30 lines of the log is {bound:,}." in flat
    # A line of the log is the comparison of its model: one score, with the mixed formulas.
    formulas = learn.TRAIN.formulas_of(learn.SEARCHES.SETS[4], 2000, [1, 3, 4])
    fast = FastKernel(sat.build(12, 40, guess=marked))
    counts = sat_marked.agreement(fast, marked, formulas, max_rounds=5_000_000)
    assert inside[9]["seed"] == 0 and inside[9]["neurons"] == fast.model.count
    assert {key: inside[9][key] for key in counts} == counts
    # The window of the search and the rounds of the text.
    assert sat.GUESS_WINDOW == 8 and sat.WINDOW == 5
    assert "So the search waits for 8 rounds with no write before a guess, and not for 5" in flat
    # The formulas of the test of the wait (`test_sat_guess.py`).
    assert "A test has its parts for 183 small formulas" in flat
    assert "With a wait of 7 rounds, the 183 formulas of the test still end as the" in flat
    assert "**What this is not.** The training does not run inside the model." in flat
    assert not [line for line in text.splitlines() if len(line) > 100 and not line.startswith("|")]


def test_the_part_of_the_main_text():
    flat = " ".join((REPO_DIR / "README.md").read_text().split())
    _, fresh = read("fresh")
    _, inside = read("inside")
    present, _, known = fresh[:3]
    last, nets = turns_of(fresh, "turn", 1), turns_of(fresh, "net", 1)
    assert len(last) == len(nets) == 6
    text_of = f"the six scores make {spread(last, 3)} guesses for a formula, the present rule"
    text_of = f"{text_of} {mean(present, 3):.2f}, the rule of Jeroslow and Wang"
    text_of = f"{text_of} {mean(known, 3):.2f}, and the six nets of `experiments/formula_guess`"
    assert f"{text_of} {spread(nets, 3)}." in flat
    runs = sum(line["same_guesses"] for line in inside[5:])
    assert runs == sum(line["same_answer"] for line in inside[5:]) == 60_000
    assert f"ends with the same answer: {runs:,} runs, and none differs." in flat
    fifty, mixed = inside[3], inside[4]
    mine = [line for line in inside[5:] if line["set"] == fifty["set"]]
    text_of = f"The model for 50 variables has {mine[0]['neurons']:,} neurons with the guess and"
    text_of = f"{text_of} {fifty['neurons']:,} without, and its search waits {sat.GUESS_WINDOW}"
    assert f"{text_of} rounds before a guess and not {sat.WINDOW}." in flat
    ratios = sorted(fifty["rounds"] / line["rounds"] for line in mine)
    assert f"still take {ratios[0]:.1f} to {ratios[-1]:.1f} times fewer rounds." in flat
    mine = [line for line in inside[5:] if line["set"] == mixed["set"]]
    more = sorted(100 * line["rounds"] / mixed["rounds"] - 100 for line in mine)
    assert f"they take {more[0]:.1f}% to {more[-1]:.1f}% more." in flat
    text_of = "Two tests read the logs in `experiments/formula_marks/logs/` or the text of its"
    assert f"{text_of} folder." in flat
    text_of = "of a second draw, which are in no lesson and not among the formulas that the form"
    assert f"{text_of} of the score was chosen with, the six scores make" in flat
    text_of = "No search ran with the net of a training before its whole numbers: what this step"
    assert f"{text_of} costs in guesses is not measured." in flat

