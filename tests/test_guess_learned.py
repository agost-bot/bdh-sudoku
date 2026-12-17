"""Tests of the experiment `experiments/guess_learned`: the scripts, and the texts against
the logs of the runs."""

import importlib.util
import json
import types

import numpy as np
import pytest
from test_guess_turns import made_up_file, run

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, choice, learned, patterns, scored, trained
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "guess_learned"
BEFORE = "$ CUDA_VISIBLE_DEVICES= PYTHONPATH=../../src python"
# Small numbers for a training of the tests, as arguments of the script and as numbers.
FEW = {"puzzles": 150, "states": 300, "tried": 3, "least": 10, "turns": 2}
FEW |= {"marks": 12, "steps": 1500, "classes": 6}
SMALL = ("lesson=300", "check=80", *(f"{name}={number}" for name, number in FEW.items()))


@pytest.fixture(scope="module")
def scripts():
    """The three scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("train", "searches", "model"):
        path = FOLDER / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"guess_learned_{name}", path)
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


def read(name):
    """Return the command of a log, its first line of text, and its other lines as facts."""
    command, head, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    return command, head, [json.loads(line) for line in lines]


def made_up_score(order, seed, levels=3):
    """Return a made-up score with 4 marks: random whole numbers, and levels that are costs
    of patterns."""
    side = order * order
    rng = np.random.default_rng(seed)
    marks = rng.integers(-3, 4, size=(4, 2 * (side - 1)))
    bias, out = rng.integers(-2, 3, size=4), rng.integers(1, 5, size=4)
    form = patterns.Form(answers.known_causes(order), side, side)
    counts = learned.counts_of(form, [form.code(name) for name in form.names()])
    costs = scored.Score(side, marks, bias, out, []).costs(counts[:, 0], counts[:, 1:])
    distinct = np.unique(costs)
    assert len(distinct) > levels
    chosen = distinct[np.linspace(0, len(distinct) - 2, levels).astype(int)]
    return scored.Score(side, marks, bias, out, np.unique(chosen))


def made_up_log(folder, name, size, turns):
    """Write a made-up log of `train.py`: `turns` has (seed, turn) and a score or None."""
    head = f"{size} size, made up, lesson 150, check 40"
    lines = ["$ a command", head, json.dumps({"rule": "present", "seed": 0})]
    for (seed, turn), score in turns.items():
        fact = {"rule": "turn", "seed": seed, "turn": turn}
        lines.append(json.dumps(fact | {"score": None if score is None else score.lists()}))
    (folder / f"{name}.log").write_text("\n".join(lines) + "\n")


def test_the_script_of_the_training(scripts, monkeypatch, capsys):
    train = scripts["train"]
    head, *lines = run(train, monkeypatch, capsys, "size=small", "seeds=0,4", *SMALL)
    assert head == f"small size, {learned.NUMBERS | FEW}, lesson 300, check 80"
    lines = [json.loads(line) for line in lines]
    # The lines of a seed: the two rules that are given, and the turns of the training.
    assert [(line["seed"], line["rule"]) for line in lines] == [
        (seed, rule) for seed in (0, 4) for rule in ("present", "hand", "turn", "turn")
    ]
    for seed, mine in ((0, lines[:4]), (4, lines[4:])):
        quiz, grids = answers.puzzles_of(2, 300, seed)
        found, _ = answers.causes(grids, 2)
        form = patterns.Form(found, 4, 4)
        # The puzzles of the check have few clues, and random numbers of their own.
        fresh = answers.puzzles_of(2, 80, seed, fresh=True)[1]
        rng = np.random.default_rng([seed + 1000, 23])
        check = answers.few_clues(np.asarray(fresh), rng, *answers.CHOICE["clues"])
        assert np.array_equal(train.check_puzzles(2, 80, seed), check)

        def searched(classes):
            return patterns.searches(check, found, 2, classes, 4)

        present, hand, *turns = mine
        assert all(line["causes"] == 64 and line["known"] for line in mine)
        assert present["check"] == searched(patterns.present_classes(form))
        assert hand["check"] == searched(patterns.hand_classes(form))
        assert present["check"]["solved"] == 80 and present["check"]["guesses"] > 80
        score, facts = learned.learned_score(quiz, grids, found, 2, seed, **FEW)
        assert facts["few_clues"] and len(facts["turns"]) == 2
        for line, turn in zip(turns, facts["turns"], strict=True):
            assert {name: line[name] for name in turn} == turn
            assert line["few_clues"] and line["seconds"] >= 0
            # The check of a turn: searches with the rule of its score.
            rule = scored.Score.of(4, turn["score"]).classes(form)
            assert line["check"] == searched(rule) and line["check"]["solved"] == 80
        assert turns[-1]["score"] == score.lists()
    assert lines[2]["score"] != lines[6]["score"]
    # The numbers of the weights of the loss are arguments too, and give another score.
    wide = run(train, monkeypatch, capsys, "size=small", "width=0.5", "near=4", *SMALL)
    numbers = learned.NUMBERS | FEW | {"width": 0.5, "near": 4.0}
    assert wide[0] == f"small size, {numbers}, lesson 300, check 80" and len(wide) == 5
    assert json.loads(wide[3])["score"] != lines[2]["score"]
    # A training that says nothing has no searches of a check.
    lines = run(train, monkeypatch, capsys, "size=small", *SMALL, "puzzles=3", "least=500")[1:]
    assert len(lines) == 3 and json.loads(lines[2])["score"] is None
    assert "check" not in json.loads(lines[2])
    with pytest.raises(SystemExit, match="no argument `order`"):
        run(train, monkeypatch, capsys, "size=small", "order=2")
    for seeds in ("seeds=0,1000", "seeds=-1"):
        with pytest.raises(SystemExit, match="A seed is from 0 to 999"):
            run(train, monkeypatch, capsys, "size=small", seeds, *SMALL)
    # For 81 cells, the puzzles of a check are puzzles of the second half of the file.
    clues = made_up_file(monkeypatch, 400)
    check = train.check_puzzles(3, 50, 1)
    assert np.array_equal(check, answers.puzzles_of(3, 50, 1, fresh=True)[0])
    assert np.array_equal(check, clues[answers.dataset_lines(50, 1, 200, 400)])


def test_the_script_of_the_searches(scripts, monkeypatch, capsys, tmp_path):
    searches = scripts["searches"]
    clues = made_up_file(monkeypatch, 400)
    monkeypatch.setattr(searches, "LOGS", tmp_path)
    # A made-up log of a training: two seeds, and a turn that says nothing.
    rules = {(0, 0): made_up_score(3, 1), (0, 1): made_up_score(3, 2, 5)}
    rules[5, 0] = made_up_score(3, 3)
    made_up_log(tmp_path, "made_up", "full", rules | {(5, 1): None})
    assert [(one["seed"], one["turn"]) for one in searches.turns_of("made_up")] == list(rules)

    # What the script reads and searches: the puzzles of each seed, the causes that their
    # answers give, and the causes of each run of searches.
    asked, given, used = [], [], []
    puzzles_of, causes, searched_with = answers.puzzles_of, answers.causes, patterns.searches

    def noted_puzzles(*arguments, **more):
        asked.append((arguments, more))
        return puzzles_of(*arguments, **more)

    def noted_causes(grids, order):
        given.append((np.asarray(grids).copy(), causes(grids, order)))
        return given[-1][1]

    def noted_searches(puzzles, found, *rest):
        used.append(found)
        return searched_with(puzzles, found, *rest)

    monkeypatch.setattr(answers, "puzzles_of", noted_puzzles)
    monkeypatch.setattr(answers, "causes", noted_causes)
    monkeypatch.setattr(patterns, "searches", noted_searches)
    few = ("log=made_up", "puzzles=60", "limit=5000")
    head, *lines = run(searches, monkeypatch, capsys, *few)
    for name, real in (("puzzles_of", puzzles_of), ("causes", causes)):
        monkeypatch.setattr(answers, name, real)
    monkeypatch.setattr(patterns, "searches", searched_with)
    # The puzzles of a seed are the 150 puzzles of its training, of the first half of the
    # file, and the searches of a seed have the causes of the answers of this seed.
    assert asked == [((3, 150, 0), {}), ((3, 150, 5), {})]
    for (grids, _), seed in zip(given, (0, 5), strict=True):
        assert np.array_equal(grids, answers.dataset_puzzles(150, seed, 0, 200)[1])
    mine = {0: given[0][1][0], 5: given[1][1][0]}
    assert mine[0] is not mine[5]
    assert [found is mine[0] for found in used] == [True, True, True, True, False]
    assert used[4] is mine[5]
    puzzles, out = searches.TURNS.unread_puzzles(60, 0, (0, 5), 40)
    assert head == f"log made_up, {60 - out} puzzles, {out} left out, seed 0" and out > 0
    lines = [json.loads(line) for line in lines]
    assert [line["rule"] for line in lines] == ["present", "hand", "turn", "turn", "turn"]
    # The causes of a seed are those of the answers of its puzzles of the training.
    found = {}
    for seed in (0, 5):
        found[seed], _ = answers.causes(answers.puzzles_of(3, 150, seed)[1], 3)
        assert sorted(found[seed]) == answers.known_causes(3)

    def searched(classes, seed):
        return patterns.searches(puzzles, found[seed], 3, classes, 9, 5000)

    form = patterns.Form(found[0], 9, 9)
    assert lines[0]["check"] == searched(patterns.present_classes(form), 0)
    assert lines[1]["check"] == searched(patterns.hand_classes(form), 0)
    for line, ((seed, turn), score) in zip(lines[2:], rules.items(), strict=True):
        assert (line["seed"], line["turn"]) == (seed, turn)
        assert (line["marks"], line["levels"]) == (4, len(score.levels))
        # The rule of a score: its classes of the patterns with numbers up to 9.
        rule = score.classes(patterns.Form(found[seed], 9, 9))
        assert line["check"] == searched(rule, seed)
    checks = [line["check"] for line in lines]
    assert all(check["solved"] == check["puzzles"] == 60 - out for check in checks)
    assert len({check["guesses"] for check in checks}) > 2
    # The last turn of each seed alone, and another choice of the puzzles.
    last = run(searches, monkeypatch, capsys, *few, "turns=last")[1:]
    assert [json.loads(line) for line in last] == [lines[0], lines[1], lines[3], lines[4]]
    head, *other = run(searches, monkeypatch, capsys, *few, "seed=1")
    assert head.endswith("seed 1") and json.loads(other[0]) != lines[0]
    # The puzzles are of the second half of the file.
    assert {tuple(one) for one in puzzles} <= {tuple(one) for one in clues[200:]}
    with pytest.raises(SystemExit, match="no argument `cap`"):
        run(searches, monkeypatch, capsys, *few, "cap=4")
    with pytest.raises(SystemExit, match="no argument `check`"):
        run(searches, monkeypatch, capsys, *few, "check=40")
    with pytest.raises(SystemExit, match="No puzzle is left"):
        run(searches, monkeypatch, capsys, "log=made_up", "puzzles=40", "skip=1000")
    made_up_log(tmp_path, "empty", "full", {(0, 0): None})
    with pytest.raises(SystemExit, match="The log `empty` has no turn with a score"):
        run(searches, monkeypatch, capsys, "log=empty")
    # A log of a training for 16 cells is refused: its seeds have no puzzles of the file.
    made_up_log(tmp_path, "little", "small", {(0, 0): made_up_score(2, 1)})
    with pytest.raises(SystemExit, match="`little` is not of a training for 81 cells"):
        run(searches, monkeypatch, capsys, "log=little", "puzzles=60")
    # More seeds to leave out, one of them with a check of another number of puzzles.
    wide = run(searches, monkeypatch, capsys, *few, "skip=7,8:150")[0]
    _, more = searches.TURNS.unread_puzzles(60, 0, [0, 5, 7, (8, 150)], 40)
    assert wide == f"log made_up, {60 - more} puzzles, {more} left out, seed 0" and more > out


def test_the_script_of_the_model(scripts, monkeypatch, capsys, tmp_path):
    model = scripts["model"]
    monkeypatch.setattr(model, "LOGS", tmp_path)
    # A made-up log of a training at 16 cells: the score of a seed is that of its last turn
    # with a score.
    scores = {0: made_up_score(2, 1), 4: made_up_score(2, 2, 5)}
    turns = {(0, 0): made_up_score(2, 9), (4, 1): scores[4], (0, 1): scores[0], (4, 2): None}
    made_up_log(tmp_path, "made_up", "small", turns)
    order, last = model.scores_of("made_up")
    assert order == 2 and list(last) == [0, 4]
    assert all(last[seed].lists() == scores[seed].lists() for seed in scores)

    arguments = ("log=made_up", "puzzles=60", "seed=3", "compare=25", "threads=2")
    head, *lines = run(model, monkeypatch, capsys, *arguments)
    assert head == "log made_up, small size, 60 puzzles, 0 left out, seed 3, limit 4000000"
    present, hand, first, second = (json.loads(line) for line in lines)
    assert (present["rule"], hand["rule"]) == ("present", "hand")
    for line in (present, hand, first, second):
        assert line["puzzles"] == line["stopped"] == line["right"] == 60
        assert line["guesses"] >= line["backs"] >= 0 and line["rounds"] > 60 * 16
        assert 0 < line["y_active"] < line["x_active"] < 1
    assert present["same_answer"] == 60 and "compared" not in hand
    assert (present["neurons"], hand["neurons"]) == (
        build(2).count,
        build(2, classes=choice.CLASSES).count,
    )
    for line, (seed, score) in zip((first, second), scores.items(), strict=True):
        assert (line["rule"], line["seed"]) == ("score", seed)
        assert (line["marks"], line["levels"]) == (4, len(score.levels))
        mine = build(2, score=score)
        assert (line["neurons"], line["weights"]) == (mine.count, len(mine.gx_weight))
        # Guess by guess, the model makes the guesses of the plain search with the score.
        assert line["compared"] == line["same_guesses"] == 25
    assert first["neurons"] != second["neurons"]
    assert (first["guesses"], first["rounds"]) != (second["guesses"], second["rounds"])
    # The score of one seed alone.
    lines = run(model, monkeypatch, capsys, "log=made_up", "puzzles=20", "seeds=4")[1:]
    assert [json.loads(line).get("seed") for line in lines] == [None, None, 4]
    # A limit of rounds that no run reaches the end with: no run stopped, and none is right.
    head, *lines = run(model, monkeypatch, capsys, "log=made_up", "puzzles=10", "limit=20")
    assert head.endswith("limit 20") and len(lines) == 4
    for line in map(json.loads, lines):
        assert line["stopped"] == line["right"] == 0 and line["rounds"] == 200
    with pytest.raises(SystemExit, match="no argument `classes`"):
        run(model, monkeypatch, capsys, "log=made_up", "classes=all")
    made_up_log(tmp_path, "empty", "small", {(0, 0): None})
    with pytest.raises(SystemExit, match="The log `empty` has no score"):
        run(model, monkeypatch, capsys, "log=empty")
    # Each puzzle of the file, with a made-up file and a made-up log for 81 cells.
    made_up_log(tmp_path, "wide", "full", {(2, 0): made_up_score(3, 4)})
    table = trained.sudoku_puzzles(9, 3, 0)[0]
    monkeypatch.setattr(data, "load_train", lambda file: types.SimpleNamespace(clues=table))
    head, *lines = run(model, monkeypatch, capsys, "log=wide", "puzzles=all", "limit=300")
    assert head == "log wide, full size, 9 puzzles: the whole file, limit 300"
    assert [json.loads(line)["puzzles"] for line in lines] == [9, 9, 9]
    assert json.loads(lines[2])["neurons"] == build(3, score=made_up_score(3, 4)).count


def test_the_texts_of_the_experiment_and_the_logs():
    flat = " ".join((FOLDER / "README.md").read_text().split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    rows = (FOLDER / "README.md").read_text().splitlines()
    # Each run of `runs.sh` has a log, and each log is of such a run.
    commands = {}
    for line in (FOLDER / "runs.sh").read_text().splitlines():
        if line.startswith("./run.sh"):
            _, name, *words = line.split()
            commands[name] = " ".join(words)
    assert sorted(commands) == sorted(path.stem for path in (FOLDER / "logs").glob("*.log"))
    logs = {name: read(name) for name in commands}
    for name, (command, _, _) in logs.items():
        assert command == f"{BEFORE} {commands[name]}", name

    def against(new, old):
        return f"{100 * (new / old - 1):+.1f}%"

    def less(values, old):
        shares = sorted(100 * (1 - one / old) for one in values)
        assert shares[0] > 0
        return f"{shares[0]:.1f}% to {shares[-1]:.1f}%"

    def more(values, old):
        shares = sorted(100 * (one / old - 1) for one in values)
        assert shares[0] > 0
        return f"{shares[0]:.1f}% to {shares[-1]:.1f}%"

    def many(values):
        return ", ".join(f"{one:,}" for one in values[:-1]) + f" and {values[-1]:,}"

    def signed(values, old):
        shares = [against(one, old) for one in values]
        return ", ".join(shares[:-1]) + f" and {shares[-1]}"

    # The trainings at 81 cells, and the puzzles of the checks.
    seeds = range(3)
    _, head, train = logs["train_full"]
    assert head == f"full size, {learned.NUMBERS}, lesson 2000, check 2000"
    assert learned.NUMBERS["near"] == 0 and learned.NUMBERS["marks"] == 48
    by = {(line["seed"], line["rule"], line.get("turn")): line for line in train}
    assert sorted(by, key=str) == sorted(
        [
            (seed, *rule)
            for seed in seeds
            for rule in (("present", None), ("hand", None), *(("turn", turn) for turn in range(3)))
        ],
        key=str,
    )
    for line in train:
        assert line["causes"] == 324 and line["known"]
        assert line["check"]["solved"] == line["check"]["puzzles"] == 2000
        assert line["check"]["capped"] == 0
    turns = [line for line in train if line["rule"] == "turn"]
    for line in turns:
        assert (line["few_clues"], line["states"], line["puzzles"]) == (False, 8000, 1000)
        assert line["capped"] == line["capped_puzzles"] == 0
        score = scored.Score.of(9, line["score"])
        assert line["classes"] == 16 and len(score.levels) == 15
        assert 0 < len(score.bias) <= 48 and np.abs(score.marks).max() == 256
    for seed in seeds:
        base = by[seed, "hand", None]["check"]["backs"]
        old = by[seed, "present", None]["check"]["backs"]
        assert f"| {seed} | present model | | {old:,} | {against(old, base)} |" in rows
        assert f"| {seed} | four classes | | {base:,} | |" in rows
        for turn in range(3):
            line = by[seed, "turn", turn]
            backs, marks = line["check"]["backs"], len(line["score"]["bias"])
            row = f"| {seed} | turn {turn} | {marks} | {backs:,} | {against(backs, base)} |"
            assert row in rows
    kept = [line["kept"] for line in turns if line["turn"] == 0]
    later = [line["kept"] for line in turns if line["turn"] > 0]
    words = f"the first turn keeps {min(kept):,} to {max(kept):,} states, and a later turn"
    assert f"{words} {min(later):,} to {max(later):,}." in flat and max(later) < min(kept)
    seen = [line["patterns"] for line in turns]
    assert f"The states of a turn have {min(seen)} to {max(seen)} of the 960 patterns." in flat
    assert len(patterns.Form(answers.known_causes(3), 9, 9).names()) == 960
    searches = sum(line["first_guesses"] for line in turns)
    assert f"The turns ran {searches:,} searches of a first guess." in flat
    none, fit = ([line["loss"][name] for line in turns] for name in ("none", "fit"))
    whole = [line["loss"]["whole"] for line in turns]
    words = f"The loss is {min(none):.3f} to {max(none):.3f} for a net that gives each pattern"
    words += f" one cost, {max(fit):.5f} at most after the fit, and {max(whole):.5f} at most with"
    assert f"{words} whole numbers." in flat and max(whole) < 0.05 * min(none)
    marks = [len(line["score"]["bias"]) for line in turns]
    assert f"{min(marks)} to {max(marks)} of the 48 marks are left." in flat
    lost = max(line["lost"] for line in turns)
    assert f"the 16 classes lose {lost:.5f} at most for a state" in flat

    # The puzzles that no training read: those of the count in turns.
    _, head, unread = logs["searches_full"]
    puzzles = unread[0]["check"]["puzzles"]
    assert head == f"log train_full, {puzzles} puzzles, {20000 - puzzles} left out, seed 0"
    assert [line["rule"] for line in unread[:2]] == ["present", "hand"]
    present, hand = (line["check"]["backs"] for line in unread[:2])
    free = {(line["seed"], line["turn"]): line for line in unread[2:]}
    assert sorted(free) == [(seed, turn) for seed in seeds for turn in range(3)]
    for (seed, turn), line in free.items():
        score = by[seed, "turn", turn]["score"]
        assert (line["marks"], line["levels"]) == (len(score["bias"]), len(score["levels"]))
    counted = (REPO_DIR / "experiments" / "guess_turns" / "logs" / "searches_full.log")
    counted = [json.loads(line) for line in counted.read_text().splitlines()[2:]]
    assert [line["check"] for line in counted[:2]] == [line["check"] for line in unread[:2]]
    count_last = [line["check"]["backs"] for line in counted[2:] if line["turn"] == 3]

    def cells(values):
        return " | ".join(f"{one:,} ({against(one, hand)})" for one in values)

    by_turn = [[free[seed, turn]["check"]["backs"] for seed in seeds] for turn in range(3)]
    first, middle, last = by_turn
    for turn, values in enumerate(by_turn):
        assert f"| Turn {turn} | {cells(values)} |" in rows
    assert f"| Counted classes, cap 4 (`guess_turns`) | {cells(count_last)} |" in rows
    words = f"`searches.py` searches {puzzles:,} other puzzles of the second half of the file"
    assert words in flat and f"less the {20000 - puzzles} that are also puzzles of a check" in flat
    words = f"The rule of the present model takes back {present:,} guesses, and the four classes"
    assert f"{words} {hand:,}." in flat
    # The short result, and the same numbers in the main text.
    words = f"a plain search with the score of the last turn takes back {many(last)} guesses:"
    assert f"{words} three trainings, each with other puzzles." in flat
    words = f"So the learned scores take back {less(last, hand)} fewer guesses than the four"
    words += f" classes, and {less(last, present)} fewer than the rule of the present model."
    assert f"{words} Each of the three trainings is ahead of the four classes." in flat
    words = f"`experiments/guess_turns` take back {more(count_last, hand)} more than the four"
    assert f"{words} classes." in flat
    assert max(last) < hand and "which no training and no check of this experiment read" in flat
    assert "`experiments/guess_causes/logs/model_all.log` has a run of each puzzle" in flat
    # Three more trainings, with other puzzles: the puzzles of their checks are left out too.
    _, head, train_more = logs["train_more"]
    assert head == f"full size, {learned.NUMBERS}, lesson 2000, check 2000"
    more_by = {(line["seed"], line.get("turn")): line for line in train_more}
    assert sorted(more_by, key=str) == sorted(
        [(seed, turn) for seed in (3, 4, 5) for turn in (None, 0, 1, 2)], key=str
    )
    for line in train_more:
        assert line["causes"] == 324 and line["known"]
        assert line["check"]["solved"] == 2000 and line["check"]["capped"] == 0
        if line["rule"] == "turn":
            assert (line["few_clues"], line["states"], line["classes"]) == (False, 8000, 16)
            assert line["capped"] == line["capped_puzzles"] == 0
    _, head, unread_more = logs["searches_more"]
    fewer = unread_more[0]["check"]["puzzles"]
    assert head == f"log train_more, {fewer} puzzles, {20000 - fewer} left out, seed 0"
    assert fewer < puzzles and [line["rule"] for line in unread_more[:2]] == ["present", "hand"]
    present_more, hand_more = (line["check"]["backs"] for line in unread_more[:2])
    assert [(line["seed"], line["turn"]) for line in unread_more[2:]] == [(3, 2), (4, 2), (5, 2)]
    for line in unread_more:
        assert line["check"]["solved"] == fewer and line["check"]["capped"] == 0
    for line in unread_more[2:]:
        assert line["marks"] == len(more_by[line["seed"], 2]["score"]["bias"])
    more_last = [line["check"]["backs"] for line in unread_more[2:]]
    ahead = sum(one < hand for one in last) + sum(one < hand_more for one in more_last)
    words = f"are measured on {fewer:,} of these puzzles: {signed(more_last, hand_more)} against"
    count_of = "each of the 6 trainings is" if ahead == 6 else f"{ahead} of the 6 trainings are"
    assert f"{words} the four classes. So {count_of} ahead of the four classes." in flat
    words = f"The puzzles are the {puzzles:,} less the {puzzles - fewer} that are puzzles of a"
    assert f"{words} check of these seeds: {fewer:,} puzzles." in flat
    words = f"The rule of the present model takes back {present_more:,} guesses of them, and the"
    assert f"{words} four classes {hand_more:,}." in flat
    row = " | ".join(f"{one:,} ({against(one, hand_more)})" for one in more_last)
    assert f"| Turn 2 | {row} |" in rows
    words = f"**With the learned score, {count_of} ahead of the four classes.**"
    words += f" The three trainings of the first table take back {less(last, hand)} fewer"
    words += " guesses with their last score. The three of the second table:"
    assert f"{words} {signed(more_last, hand_more)} against the four classes." in flat
    words = f"and it takes back {more(first, hand)} more guesses than the four classes."
    assert words in flat
    better = sum(two < one for one, two in zip(middle, last, strict=True))
    assert f"In {better} of the 3 trainings the turn 2 takes back fewer guesses than" in flat
    spread = 100 * (max(last) / min(last) - 1)
    assert f"The score of one seed takes back {spread:.1f}% more guesses than that of" in flat
    words = f"And in {3 - better} of them the last turn is no better than the turn before it."
    assert words in flat and spread > 3
    words = f"plain searches with the scores of three trainings take back {less(last, hand)} fewer"
    assert f"{words} guesses than the four classes" in main
    words = f"On {puzzles:,} puzzles of the second half of `train.csv` that no training and no"
    assert f"{words} check of this part read" in main
    words = f"Three more trainings, measured on {fewer:,} of these puzzles, give"
    assert f"{words} {signed(more_last, hand_more)} against the four classes" in main

    # The control: the states near the best pattern count more.
    _, head, near = logs["train_full_near"]
    assert head == f"full size, {learned.NUMBERS | {'near': 50.0}}, lesson 2000, check 2000"
    _, head, near_free = logs["searches_full_near"]
    assert head == f"log train_full_near, {puzzles} puzzles, {20000 - puzzles} left out, seed 0"
    assert [line["check"] for line in near_free[:2]] == [line["check"] for line in unread[:2]]
    assert [(line["seed"], line["turn"]) for line in near_free[2:]] == [(seed, 2) for seed in seeds]
    near_by = {(line["seed"], line.get("turn")): line for line in near if line["rule"] == "turn"}
    for line in near_free[2:]:
        assert line["check"]["solved"] == puzzles and line["check"]["capped"] == 0
        assert line["marks"] == len(near_by[line["seed"], 2]["score"]["bias"])
    near_last = [line["check"]["backs"] for line in near_free[2:]]
    assert f"| Each state counts the same (`near=0`) | {cells(last)} |" in rows
    assert f"| States near the best pattern count more (`near=50`) | {cells(near_last)} |" in rows
    worse = sum(one > two for one, two in zip(near_last, last, strict=True))
    behind = sum(one > hand for one in near_last)
    words = f"In {worse} of the 3 trainings the form with `near=50` takes back more guesses than"
    words += f" the simple form, and {behind} of its 3 trainings are behind the four classes."
    assert words in flat and worse >= 2

    # The model with a learned score.
    _, head, model = logs["model_full"]
    count = model[0]["puzzles"]
    words = f"log train_full, full size, {count} puzzles, {200000 - count} left out, seed 0"
    assert head == f"{words}, limit 4000000"
    assert [(line["rule"], line.get("seed")) for line in model] == [
        ("present", None),
        ("hand", None),
        *(("score", seed) for seed in seeds),
    ]
    old, four, *mine = model
    for line in model:
        assert line["stopped"] == line["right"] == line["puzzles"] == count
        name = {"present": "present", "hand": "four classes"}.get(line["rule"])
        name = name or f"score of the seed {line['seed']}"
        words = f"| {name} | {line['neurons']:,} | {line['weights']:,} | {line['backs']:,} |"
        assert f"{words} {line['rounds']:,} | {100 * line['y_active']:.2f}% |" in rows
    assert (old["neurons"], four["neurons"]) == (12178, 17204) and old["same_answer"] == count
    for line in mine:
        score = by[line["seed"], "turn", 2]["score"]
        assert (line["marks"], line["levels"]) == (len(score["bias"]), len(score["levels"]))
        assert line["compared"] == line["same_guesses"] == 2000
        assert line["same_answer"] == count
    backs, rounds = ([line[name] for line in mine] for name in ("backs", "rounds"))
    neurons = [line["neurons"] for line in mine]
    words = f"The model with a learned score has {many(neurons)} neurons for the three scores."
    assert words in flat
    words = f"takes back {less(backs, four['backs'])} fewer guesses than the model with the four"
    assert f"{words} classes, and it needs {less(rounds, four['rounds'])} fewer rounds." in flat
    words = f"{less(backs, four['backs'])} fewer guesses taken back, and"
    words += f" {less(rounds, four['rounds'])} fewer rounds. Against the present model:"
    assert f"{words} {less(backs, old['backs'])} fewer guesses taken back." in flat
    ratio = [one / four["neurons"] for one in neurons]
    assert f"The model has {min(ratio):.1f} to {max(ratio):.1f} times the neurons" in flat
    words = f"On {count:,} puzzles that no training read, each run of each model ends with a"
    assert words in flat
    words = f"The model with a learned score has {min(neurons):,} to {max(neurons):,} neurons."
    assert words in main
    words = f"it takes back {less(backs, four['backs'])} fewer guesses than the model with the"
    assert f"{words} four classes." in main
    assert f"On {count:,} puzzles that no training read, each of its runs ends" in main

    # 16 cells.
    _, head, small = logs["train_small"]
    assert head == f"small size, {learned.NUMBERS}, lesson 2000, check 2000"
    tiny = {(line["seed"], line["rule"], line.get("turn")): line for line in small}
    each = []
    for seed in seeds:
        row = [tiny[seed, "present", None], tiny[seed, "hand", None]]
        row += [tiny[seed, "turn", turn] for turn in range(3)]
        for line in row:
            assert line["causes"] == 64 and line["known"]
            assert line["check"]["solved"] == 2000 and line["check"]["capped"] == 0
            assert line["rule"] != "turn" or line["few_clues"]
            assert line["check"]["backs"] < 0.05 * line["check"]["guesses"]
        assert (row[2]["guesses_before"], row[2]["capped_before"]) == (0, 0)
        guesses = [line["check"]["guesses"] for line in row]
        assert f"| {seed} | " + " | ".join(f"{one:,}" for one in guesses) + " |" in rows
        each += [1 - one / guesses[1] for one in guesses[2:]]
    gains = each[2::3]
    words = f"the learned scores need {100 * min(gains):.1f}% to {100 * max(gains):.1f}% fewer"
    assert f"{words} guesses than the four classes." in flat
    words = f"The learned scores need {100 * min(each):.1f}% to {100 * max(each):.1f}% fewer"
    assert f"{words} guesses than the four classes, from the first turn on." in flat
    _, head, little = logs["model_small"]
    assert head == "log train_small, small size, 2000 puzzles, 0 left out, seed 0, limit 4000000"
    for line in little:
        assert line["stopped"] == line["right"] == line["puzzles"] == 2000
    assert all(line["compared"] == line["same_guesses"] == 2000 for line in little[2:])
    gain = [1 - line["guesses"] / little[1]["guesses"] for line in little[2:]]
    words = f"It needs {100 * min(gain):.1f}% to {100 * max(gain):.1f}% fewer guesses than the"
    assert f"{words} model with the four classes." in flat and min(gain) > 0
    words = f"{many([line['neurons'] for line in little[2:]])} neurons for the three scores, and"
    assert f"{words} the model with the four classes {little[1]['neurons']:,}." in flat
    assert "One test reads the logs in `experiments/guess_learned/logs/`." in main
