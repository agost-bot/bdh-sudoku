"""Tests of the experiment `experiments/never_both_learned`: the logs of its trainings on
tasks with a rule that is no cause, with the removal of the count
(`answers.never_together`), and its text."""

import importlib
import json
import sys
import types

import numpy as np
import pytest
from test_never_both import START, read_learn, read_measure
from test_removal_rule import check_notes, exact, run, shared_cause

from bdh_sudoku.backtracking import inner, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "never_both_learned"
PAIRS = REPO_DIR / "experiments" / "never_both"
REMOVAL = REPO_DIR / "experiments" / "removal_rule"
POOL = REPO_DIR / "experiments" / "spare_places"
OTHER = REPO_DIR / "experiments" / "other_regions"
SCRIPTS = ("regions", "layouts", "train", "pool", "fit", "tasks", "measure", "learn")
# The limit of rounds of a run of a model on a puzzle, in the scripts (`shared.ROUNDS`).
ROUNDS = 4_000_000
LEARN = "../never_both/learn.py"
SMALL = "size=small task=corners compare=2000 share=0.0 device=cpu workers=4 threads=4"
CARD = "device=cuda workers=24 threads=12"
# The arguments of the run of each log, in the order of `runs.sh`.
RUNS = {
    "small_sums_0": f"{SMALL} seeds=0 notes=notes/small_sums_0.txt",
    **{
        f"small_count_{seed}": (
            f"{SMALL} seeds={seed} together=2000 notes=notes/small_count_{seed}.txt"
        )
        for seed in (0, 1, 2)
    },
    "knight_count_0": (
        f"size=full task=knight compare=500 share=0.0 {CARD} seeds=0 together=16000 "
        "spread=1 notes=notes/knight_count_0.txt"
    ),
    "consecutive_count_0": (
        f"size=full task=consecutive compare=500 share=0.2 {CARD} seeds=0 together=8000 "
        "spread=1 notes=notes/consecutive_count_0.txt"
    ),
}
SMALL_COUNTS = ("small_count_0", "small_count_1", "small_count_2")
# The counts of the puzzles of the runs of the full size against their lessons.
OVERLAP = "../never_both/overlap.py"
OVERLAPS = {
    "overlap_knight": "task=knight seed=0 compare=500 share=0.0 together=16000 workers=32",
    "overlap_consecutive": (
        "task=consecutive seed=0 compare=500 share=0.2 together=8000 workers=32"
    ),
}
# The runs of the full size: the answers more of the count; the pairs of the task that no
# rule of Sudoku has; the log of the measurement of `experiments/never_both` whose first
# set has the puzzles of the runs; and the runs of the learned model: those that stop, the
# answers, the wrong grids and the mean number of guesses.
FULL = {
    "knight_count_0": (16_000, 1368, "knight_0", (499, 499, 0, 1034.03)),
    "consecutive_count_0": (8000, 2304, "consecutive_0", (500, 500, 0, 4.77)),
}
# How the guesses of these runs spread over the puzzles (`learn.spread_of`), for the model
# of Sudoku and for the learned model.
SPREADS = {
    "knight_count_0": (
        {"half": 26, "nine_of_ten": 29, "most": 43, "not_stopped": []},
        {"half": 281, "nine_of_ten": 2203, "most": 69_682, "not_stopped": [69_682]},
    ),
    "consecutive_count_0": (
        {"half": 22, "nine_of_ten": 26, "most": 122, "not_stopped": []},
        {"half": 3, "nine_of_ten": 10, "most": 96, "not_stopped": []},
    ),
}
# The counts of the puzzles of these runs: the different answers of the puzzles of the
# runs, of the lesson, of its test and of the answers more of the count; the answers of
# the runs that are an answer of the lesson, of its test or of the count; and the answers
# of the test that the count has.
SEEN = {
    "knight_count_0": ([500, 2000, 400, 16_000], 0, 0),
    "consecutive_count_0": ([499, 1998, 400, 7942], 7, 8),
}
# The runs of the small size: the answers and the wrong grids of the model of Sudoku, the
# mean number of its guesses, and the same for the learned model, with the puzzles whose
# run has the rounds of the run of the model of Sudoku.
SMALL_RUNS = {
    "small_sums_0": ((1605, 395, 0.44), (1605, 395, 0.44, 2000)),
    "small_count_0": ((1605, 395, 0.44), (2000, 0, 0.0, 30)),
    "small_count_1": ((1607, 393, 0.45), (2000, 0, 0.0, 38)),
    "small_count_2": ((1600, 400, 0.45), (2000, 0, 0.01, 20)),
}


@pytest.fixture(scope="module")
def scripts():
    """The scripts of `experiments/never_both`, and those of `experiments/other_regions`
    and of `experiments/spare_places`, which they read, as modules. They import each other
    by their names, so the three folders are on the path while the tests of this file run.
    A module that another test loaded with one of these names is set aside, and it comes
    back at the end."""
    kept = {name: sys.modules.pop(name) for name in SCRIPTS if name in sys.modules}
    folders = [str(PAIRS), str(POOL), str(OTHER)]
    sys.path[:0] = folders
    try:
        yield {name: importlib.import_module(name) for name in SCRIPTS}
    finally:
        for folder in folders:
            while folder in sys.path:
                sys.path.remove(folder)
        for name in SCRIPTS:
            sys.modules.pop(name, None)
        sys.modules.update(kept)


@pytest.fixture(scope="module")
def model():
    """The small model with the hand-written weights."""
    size = inner.SMALL_SIZES
    return shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)


def test_the_spread_of_the_guesses(scripts, model, monkeypatch, capsys):
    """With `spread=1`, the line of the runs of the training script has how the guesses of
    the runs of each model spread over the puzzles: the smallest numbers that half of the
    runs, 9 of 10 of them and each of them stay at or under, and the guesses of each run
    that does not stop."""
    learn, train, tasks = scripts["learn"], scripts["train"], scripts["tasks"]

    def made_up(pushes, rounds):
        return types.SimpleNamespace(pushes=np.array(pushes), rounds=np.array(rounds))

    # Ten runs in no order: 5 of them have 2 guesses or fewer, and 9 have 13 or fewer. The
    # two runs with no round of their own did not stop.
    result = made_up([400, 0, 1, 13, 2, 3, 0, 5, 8, 1], [-1, 5, 7, 90, 9, 0, 5, 30, 50, 7])
    assert learn.spread_of(result) == {
        "half": 2, "nine_of_ten": 13, "most": 400, "not_stopped": [3, 400],
    }
    # A number of runs that 2 and 10 do not divide: 2 of 3 runs are the half, and each
    # run is 9 of 10.
    assert learn.spread_of(made_up([5, 1, 9], [4, 4, 4])) == {
        "half": 5, "nine_of_ten": 9, "most": 9, "not_stopped": [],
    }
    assert learn.spread_of(made_up([7], [3])) == {
        "half": 7, "nine_of_ten": 7, "most": 7, "not_stopped": [],
    }
    # With 500 runs, the half is the run 250 and 9 of 10 the run 450, in the order of
    # their guesses.
    many = made_up(list(range(500, 0, -1)), [1] * 500)
    assert learn.spread_of(many) == {
        "half": 250, "nine_of_ten": 450, "most": 500, "not_stopped": [],
    }

    # The script: a made-up training that gives the hand-written weights.
    names = {chain.name: (*chain.inner, *chain.taught) for chain in train.CHAINS.values()}

    def hand_written(size, given, tasks_of, chains, **options):
        learned, facts = {}, []
        for chain in chains["sudoku"]:
            for name in names[chain.name]:
                table = trained.hand(given, "sudoku", trained.block_of("sudoku", name))
                learned["sudoku", name] = table
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5, "exact": True}
            fact["answers"] = {"causes": 64, "known": True, "check": {"answers": 6}}
            facts.append(fact)
        return learned, facts

    monkeypatch.setattr(inner, "train", hand_written)
    # The runs that the script makes, and those that it gives the count of the spread.
    made, counted = [], []
    runs_of, spread_of = learn.measure.runs_of, learn.spread_of

    def watched_runs(*given, **more):
        line, result = runs_of(*given, **more)
        if len(given) == 7:
            # The runs of the learned model: made-up ones with 7 guesses more each, and
            # the first of them does not stop. So the two spreads are not the same.
            rounds = result.rounds.copy()
            rounds[0] = -1
            result = types.SimpleNamespace(pushes=result.pushes + 7, rounds=rounds)
        made.append((line, result))
        return made[-1]

    def watched_spread(result):
        counted.append(result)
        return spread_of(result)

    monkeypatch.setattr(learn.measure, "runs_of", watched_runs)
    monkeypatch.setattr(learn, "spread_of", watched_spread)
    given = ("size=small", "task=corners", "seeds=2", "lesson=30", "random=7", "few=5")
    given = (*given, "workers=1", "threads=2", "compare=60", "share=0.0")
    lines = run(learn, monkeypatch, capsys, *given, "spread=1")
    # The spread under `sudoku` is that of the runs of the model of Sudoku, and the one
    # under `learned` that of the runs of the learned model.
    assert len(made) == len(counted) == 2 and made[0][1] is not made[1][1]
    assert counted[0] is made[0][1] and counted[1] is made[1][1]
    text = "small size, task corners, {'random': 7, 'few': 5}, device cpu, lesson 30"
    assert lines[0] == f"{text}, compare 60, share 0.0, chains writes,conflict,naked, spread 1"
    line = json.loads(lines[-1])
    boxes = tasks.plain.boxes(4)
    quiz, _ = tasks.puzzles(boxes, "corners", 60, 1002, "comparison", 0.0, 0.0)
    _, result = train.runs(model, quiz, boxes, 2)
    guesses = sorted(result.pushes.tolist())
    wanted = {"half": guesses[29], "nine_of_ten": guesses[53], "most": guesses[59]}
    # These puzzles need guesses, and not each run as many.
    assert 0 < wanted["half"] + wanted["nine_of_ten"] and wanted["half"] < wanted["most"]
    assert line["sudoku"]["spread"] == wanted | {"not_stopped": []}
    later = {key: number + 7 for key, number in wanted.items()}
    assert line["learned"]["spread"] == later | {"not_stopped": [int(result.pushes[0]) + 7]}
    assert line["sudoku"]["guesses"] == round(sum(guesses) / 60, 2)
    # Without the argument, the head and the line are as before, and nothing counts a
    # spread.
    counted.clear()
    before = run(learn, monkeypatch, capsys, *given)
    assert counted == []
    assert before[0] == f"{text}, compare 60, share 0.0, chains writes,conflict,naked"
    bare = json.loads(before[-1])
    assert "spread" not in bare["sudoku"] and "spread" not in bare["learned"]
    for model_name in ("sudoku", "learned"):
        del line[model_name]["spread"]
    assert {key: line[key] for key in line if key != "seconds"} == {
        key: bare[key] for key in bare if key != "seconds"
    }
    assert run(learn, monkeypatch, capsys, *given, "spread=0")[0] == before[0]
    # With the count too, the head has both, as the two logs of the full size do.
    both = run(learn, monkeypatch, capsys, *given, "together=40", "spread=1")
    assert both[0] == f"{before[0]}, together 40, spread 1"
    assert "spread" in json.loads(both[-1])["learned"]
    with pytest.raises(SystemExit, match="The argument `spread` is 0 or 1."):
        run(learn, monkeypatch, capsys, *given, "spread=2")
    with pytest.raises(SystemExit, match="The argument `spread` needs `compare`"):
        run(learn, monkeypatch, capsys, *given[:-2], "spread=1")


def read_run(name):
    """Return the lines of the three chains of a log, by their names, and its line of the
    runs of the two models. A log has one seed: that of its name."""
    ((seed, found),) = read_learn(FOLDER, name, RUNS[name], LEARN).items()
    assert seed == int(name[-1])
    return found


def facts_of(name):
    """The facts of the three chains of the notes of a run."""
    lines = (FOLDER / "notes" / f"{name}.txt").read_text().splitlines()
    return [json.loads(line)["fact"] for line in lines if '"fact"' in line]


def test_the_logs_are_the_runs_of_the_script():
    """The logs of the folder are the runs of `runs.sh`, each with its whole command and in
    the order of the script, and each training has its notes. The script takes away the
    files of notes of its trainings before them, and no other file."""
    text = (FOLDER / "runs.sh").read_text()
    lines = [" ".join(line.split()) for line in text.replace("\\\n", " ").splitlines()]
    names = {"learn": LEARN, "small": SMALL, "card": CARD}
    told = [f"learn={LEARN}", f'small="{SMALL}"', f'card="{CARD}"']
    assert [line for line in lines if line.split("=")[0] in names] == told
    hidden = "CUDA_VISIBLE_DEVICES= "
    commands, unseen = [], []
    for line in lines:
        bare = line.removeprefix(hidden)
        if bare.startswith("./run.sh "):
            for name, value in names.items():
                bare = bare.replace(f"${name}", value)
            commands.append(bare)
            unseen.append(line.startswith(hidden))
    assert commands == [
        *(f"./run.sh {name} {LEARN} {given}" for name, given in RUNS.items()),
        *(f"./run.sh {name} {OVERLAP} {given}" for name, given in OVERLAPS.items()),
    ]
    # The trainings of the small size do not see the graphics card. The script sets
    # nothing for the other runs: they see the cards that the caller gave them.
    small = ("small_sums_0", *SMALL_COUNTS)
    assert unseen == [name in small for name in (*RUNS, *OVERLAPS)] and sum(unseen) == 4
    rest = [line for line in lines if line and not line.startswith(("#", "./run.sh ", hidden))]
    assert [line for line in rest if line.split("=")[0] not in names] == [
        "set -eu", 'cd "$(dirname "$0")"', "mkdir -p notes",
        "rm -f notes/small_sums_0.txt notes/small_count_0.txt notes/small_count_1.txt",
        "rm -f notes/small_count_2.txt notes/knight_count_0.txt notes/consecutive_count_0.txt",
    ]
    assert "*" not in text and lines[0] == "#!/usr/bin/env bash"
    assert "export" not in text and "unset" not in text
    assert text.count("CUDA_VISIBLE_DEVICES") == 4
    # The order: the files of notes go before the first run, and a name has its value
    # before the first line that reads it.
    first = min(number for number, line in enumerate(lines) if "./run.sh " in line)
    body = [line for line in lines[:first] if line and not line.startswith("#")]
    assert body[:5] == [line for line in rest if line.split("=")[0] not in names]
    for name, value in zip(names, told, strict=True):
        reads = [number for number, line in enumerate(lines) if f"${name}" in line]
        assert reads and lines.index(value) < min(reads)
    assert {path.stem for path in (FOLDER / "logs").glob("*.log")} == set(RUNS) | set(OVERLAPS)
    assert {path.stem for path in (FOLDER / "notes").glob("*.txt")} == set(RUNS)
    # The notes of a run have the facts of its three chains, and each fact that a line of
    # the log has too is the same.
    for name, given in RUNS.items():
        check_notes(FOLDER, name, given, read_run(name)[0])


def test_the_runs_of_the_small_size():
    """The four runs of the task `corners`: each chain is exact with its first training.
    Without the count the learned model is the model of Sudoku, with its wrong grids. With
    the count it gives the answer of each puzzle."""
    for name, (hand, mine) in SMALL_RUNS.items():
        chains, runs = read_run(name)
        counted = name in SMALL_COUNTS
        for chain, line in chains.items():
            exact(line, 300_000)
            # The causes are those of Sudoku: the rule more of the task gives none.
            assert line["causes"] == 64
            assert ("together" in line) is counted
            assert line["check"] == {"answers": 400, "misfits": 0, "states": 60_000} | (
                {"together": 0} if counted else {}
            )
            if counted:
                # The 4 pairs of the rule and the 4 that follow from it have no cause.
                assert line["together"] == {"answers": 4000, "pairs": 328, "outside": 8}
            assert line["reference_rule"] is (not (counted and chain == "writes"))
            assert 9000 < line["test_seen"] < 16_000
        assert (runs["puzzles"], runs["share"]) == (2000, 0.0)
        assert 4.08 <= runs["clues"] <= 4.09
        told = {"stopped": 2000, "grid": 2000}
        assert runs["sudoku"] == told | dict(
            zip(("answer", "wrong", "guesses"), hand, strict=True)
        )
        assert runs["learned"] == told | dict(
            zip(("answer", "wrong", "guesses", "same_run"), mine, strict=True)
        )
        assert hand[0] + hand[1] == mine[0] + mine[1] == 2000


def test_the_puzzles_of_the_runs_of_the_small_size(scripts):
    """The 2,000 puzzles of a run of the small size are not 2,000 different puzzles, and
    nearly none is a puzzle of the lesson of the run. The lesson has nearly each of the
    216 answers of the task: few puzzles of a run have an answer that no puzzle of the
    lesson has, and none has an answer that is in none of the lesson, its test and the
    count."""
    tasks = scripts["tasks"]
    boxes = tasks.plain.boxes(4)
    text = " ".join((FOLDER / "README.md").read_text().split())
    new = []
    for seed, different, grids in ((0, 1920, 215), (1, 1925, 216), (2, 1901, 216)):
        quiz, answers = tasks.puzzles(boxes, "corners", 2000, seed + 1000, "comparison", 0.0, 0.0)
        lesson, solved = tasks.puzzles(boxes, "corners", 2000, seed, "training")
        _, runs = read_run(f"small_count_{seed}")
        assert round(float((quiz > 0).sum(axis=1).mean()), 2) == runs["clues"]
        mine = {tuple(row) for row in quiz.tolist()}
        assert len(mine) == different
        assert len(mine & {tuple(row) for row in lesson.tolist()}) <= 1
        assert len({tuple(row) for row in solved.tolist()}) == grids
        assert {fact["answers"]["distinct"] for fact in facts_of(f"small_count_{seed}")} == {grids}
        # The count has each answer of the puzzles of the test: the guard of the table
        # reads no answer that the count did not get. The answers are those of
        # `learn.py`: of the kinds `test` and `count` of the seed.
        check = tasks.puzzles(boxes, "corners", 400, seed, "test", 1.0, 1.0)[1]
        more = tasks.puzzles(boxes, "corners", 2000, seed, "count", 1.0, 1.0)[1]
        counted = {tuple(row) for some in (solved, more) for row in some.tolist()}
        assert len(check) == 400 and len(more) == 2000
        assert all(tuple(row) in counted for row in check.tolist())
        # The answers of the puzzles of the run: those that no puzzle of the lesson has,
        # and those that the count does not have either.
        seen = {tuple(row) for row in solved.tolist()}
        mine = [tuple(row) for row in answers.tolist()]
        new.append(sum(one not in seen for one in mine))
        assert all(one in counted for one in mine)
    assert new == [11, 0, 0]
    text_of = "Of the 2,000 puzzles of a run, 11, 0 and 0 have an answer that no puzzle of the"
    text_of = f"{text_of} lesson has, and none has an answer that is in none of the three: the"
    assert f"{text_of} lesson, its test and the count." in text


def test_the_runs_of_the_full_size(scripts):
    """The runs of the full size: each chain is exact with its first training. The table of
    the count has the pairs of candidates that share a cause, and as many more as the task
    has pairs that no rule of Sudoku has. The model of Sudoku gives a wrong grid for each
    puzzle, and the learned model for none."""
    tasks, measure = scripts["tasks"], scripts["measure"]
    rules = [sorted(rule) for rule in tasks.plain.rules(tasks.plain.boxes(9))]
    # The pairs of candidates of the Sudoku of 81 cells that share a cause
    # (`test_removal_rule`).
    shared_cause = 324 * 36 - 2 * 9 * 9 * 3 * 3
    assert shared_cause == 10_206
    for name, (more, outside, log, mine) in FULL.items():
        task = name.split("_")[0]
        chains, runs = read_run(name)
        # The spread of the guesses: a run that does not stop has its guesses there.
        spread = {key: runs[key].pop("spread") for key in ("sudoku", "learned")}
        assert (spread["sudoku"], spread["learned"]) == SPREADS[name]
        for key, one in spread.items():
            assert 0 <= one["half"] <= one["nine_of_ten"] <= one["most"]
            assert len(one["not_stopped"]) == 500 - runs[key]["stopped"]
            assert all(some <= one["most"] for some in one["not_stopped"])
            # The mean is at most the largest number. More than half of the runs have
            # `half` guesses or more, so the mean is more than half of it.
            assert one["half"] / 2 <= runs[key]["guesses"] <= one["most"]
        # Each of these pairs is in the table, since no answer of the task has both of its
        # candidates. The table has as many pairs with no cause, so it has no other one.
        assert len(measure.new_pairs(tasks.PAIRS[task](9), rules)) == outside
        table = {"answers": 2000 + more, "pairs": shared_cause + outside, "outside": outside}
        for chain, line in chains.items():
            assert line["tried"] == [{"fits": True, "wrong": 0}] and line["trainings"] == 1
            assert line["method"] == "shared" and line["source"] == "answers"
            assert line["exact"] is True and line["known"] is True
            assert (line["examples"], line["test_examples"]) == (900_000, 180_000)
            assert line["wrong_examples"] == line["test_wrong_examples"] == 0
            assert not [key for key in line if key.startswith("teacher")]
            assert line["causes"] == 324 and line["together"] == table
            assert line["check"] == {
                "answers": 400, "misfits": 0, "together": 0, "states": 180_000,
            }
            assert line["reference_rule"] is (chain != "writes")
            assert 9000 < line["test_seen"] < 15_000
        # The puzzles of the runs are those of the first set of the measurement: the model
        # of Sudoku has the same counts in both logs, a wrong grid for each puzzle.
        first = read_measure(log)["sets"][0]
        hand = {key: first[key] for key in ("stopped", "grid", "answer", "wrong", "guesses")}
        assert hand == {"stopped": 500, "grid": 500, "answer": 0, "wrong": 500} | {
            "guesses": first["guesses"]
        }
        told = {key: runs[key] for key in ("seed", "puzzles", "share", "clues")}
        assert told == {"seed": 0, "puzzles": 500} | {
            key: first[key] for key in ("share", "clues")
        }
        assert runs["sudoku"] == hand
        stopped, right, wrong, guesses = mine
        # A run that stops ends with a grid, and no run ends as that of the model of
        # Sudoku does.
        assert runs["learned"] == {
            "stopped": stopped, "grid": stopped, "answer": right, "wrong": wrong,
            "guesses": guesses, "same_run": 0,
        }
        assert right + wrong == stopped <= 500
    # A run that does not stop has reached the limit of rounds of the scripts.
    assert scripts["train"].shared.ROUNDS == ROUNDS


def read_overlap(name):
    """Return the line of a log of the count of the puzzles of the runs of a training of
    the full size. Its arguments are those of the training."""
    command, head, line = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    assert command == f"{START}{OVERLAP} {OVERLAPS[name]}"
    task = name.removeprefix("overlap_")
    mine = dict(part.split("=") for part in OVERLAPS[name].split())
    training = dict(part.split("=") for part in RUNS[f"{task}_count_0"].split())
    assert mine.pop("seed") == training["seeds"] == "0" and mine.pop("workers") == "32"
    assert mine == {key: training[key] for key in ("task", "compare", "share", "together")}
    text = f"full size, task {task}, seed 0, lesson 2000, compare 500, share {mine['share']}"
    assert head == f"{text}, together {mine['together']}"
    line = json.loads(line)
    assert sorted(line) == [
        "answers_seen", "check", "check_seen", "clues", "different", "fewer", "fewest", "least",
        "lesson", "most", "puzzles", "seconds", "together",
    ]
    return line


def test_the_puzzles_of_the_runs_of_the_full_size():
    """The 500 puzzles of a run are no puzzles of its lesson or of the test of the lesson:
    each has fewer clues than each of those. For the knight, none of their answers is an
    answer of the lesson, of its test or of the count, and no answer that the guard of the
    table reads is an answer of the count. For the task `consecutive` some are: the
    answers of this task repeat in a draw."""
    assert {f"overlap_{name.split('_')[0]}" for name in FULL} == set(OVERLAPS)
    assert list(SEEN) == list(FULL)
    for name, (more, *_) in FULL.items():
        line = read_overlap(f"overlap_{name.split('_')[0]}")
        chains, runs = read_run(name)
        different, seen, guard = SEEN[name]
        assert (line["puzzles"], line["clues"]) == (runs["puzzles"], runs["clues"])
        assert (line["answers_seen"], line["check_seen"]) == (seen, guard)
        assert line["different"] == different
        # The answers of the lesson that differ are those of the notes of the training.
        assert {fact["answers"]["distinct"] for fact in facts_of(name)} == {different[1]}
        assert (line["lesson"], line["together"]) == (2000, more)
        assert chains["writes"]["together"]["answers"] == 2000 + more
        assert line["check"] == chains["writes"]["check"]["answers"] == 400
        assert line["fewest"] <= line["clues"] <= line["most"] == 16
        # A puzzle of the lesson or of its test keeps 24 clues or more.
        assert line["least"] == 24 and line["fewer"] == line["puzzles"] == 500


def test_the_numbers_of_the_text(scripts):
    """Each number of the tables and of the sentences of the text of the folder is a number
    of the logs, of the notes or of the tasks."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    tasks, measure = scripts["tasks"], scripts["measure"]
    # --- The tasks ---
    small, full = tasks.plain.boxes(4), tasks.plain.boxes(9)
    rules = {
        side: [sorted(rule) for rule in tasks.plain.rules(boxes)]
        for side, boxes in ((4, small), (9, full))
    }
    pairs = {
        name: len(measure.new_pairs(tasks.PAIRS[name](side), rules[side]))
        for name, side in (("corners", 4), ("knight", 9), ("consecutive", 9))
    }
    assert pairs == {"corners": 4, "knight": 1368, "consecutive": 2304}
    # The count of the small size finds 8: the 4 of the rule and 4 that follow from it.
    row = "| `corners` | the first and the last cell never have the same digit | 4 by 4 |"
    assert f"{row} 8 |\n" in text
    assert f"| 9 by 9 | {pairs['knight']:,} |\n" in text
    assert f"| 9 by 9 | {pairs['consecutive']:,} |\n" in text
    assert "Its rule names 4 pairs, one for each digit. The count finds 8" in flat
    # Each answer of the small Sudoku, by a count that is no search of an experiment: what
    # each task leaves of them, and the pairs of the answers that `corners` leaves.
    regions = scripts["regions"]
    grids = scripts["layouts"].latin(4)
    grids = grids[regions.fits(grids, regions.boxes(4))]
    left = {
        name: grids[tasks.broken(grids, tasks.PAIRS[name](4), 4) == 0]
        for name in ("corners", "knight", "consecutive")
    }
    assert len(grids) == 288
    assert {name: len(some) for name, some in left.items()} == {
        "corners": 216, "knight": 24, "consecutive": 0,
    }
    text_of = "where the knight leaves 24 answers and `consecutive` none: it leaves 216 of the"
    assert f"{text_of} 288 answers of the size." in flat
    hot = np.zeros((216, 64), dtype=np.int64)
    hot[np.arange(216)[:, None], np.arange(16) * 4 + left["corners"] - 1] = 1
    apart = ((hot.T @ hot) == 0) & ~shared_cause() & ~np.eye(64, dtype=bool)
    found = {(int(one), int(two)) for one, two in np.argwhere(apart) if one < two}
    # The cell 6 is the third cell of the second row, and the cell 9 the second cell of
    # the third row.
    assert found == {(digit, 60 + digit) for digit in range(4)} | {
        (6 * 4 + digit, 9 * 4 + digit) for digit in range(4)
    }
    text_of = "the third cell of the second row and the second cell of the third row never have"
    assert f"{text_of} the same digit either, and that gives 4 pairs more." in flat
    # --- The small size ---
    seen, wrong = {"writes": [], "other": []}, []
    for name, (hand, mine) in SMALL_RUNS.items():
        chains, runs = read_run(name)
        counted = name in SMALL_COUNTS
        assert all(line["exact"] and line["trainings"] == 1 for line in chains.values())
        removal = "the count" if counted else "the hand-written sum"
        rule = "another" if counted else "that of the model of Sudoku"
        assert f"| `{name}` | {removal} | 3 of 3 | 1 | {rule} |\n" in text
        row = f"| `{name}` | {hand[0]:,} | {hand[1]} | {mine[0]:,} | {mine[1]} |\n"
        assert row in text
        seen["writes"].append(chains["writes"]["test_seen"])
        assert chains["conflict"]["test_seen"] == chains["naked"]["test_seen"]
        seen["other"].append(chains["naked"]["test_seen"])
        wrong.append(hand[1])
        assert round(runs["clues"], 1) == 4.1
    low, high = min(seen["writes"]), max(seen["writes"])
    text_of = f"of its 60,000 states, {low:,} to {high:,} for the chain `writes` and"
    low, high = min(seen["other"]), max(seen["other"])
    text_of = f"{text_of} {low:,} to {high:,} for the other two chains have the same given"
    assert f"{text_of} values as a state of the lesson." in flat
    assert "0 wrong states of the 300,000 of the lesson, and 0 of the 60,000 of the test." in flat
    assert "(4.1 clues of 16 as a mean)" in flat
    assert "328 pairs of candidates that are never together, and 8 of them with no cause" in flat
    low, high = min(wrong[1:]), max(wrong[1:])
    text_of = f"The model of Sudoku gives a wrong grid for {low} to {high} of the same puzzles,"
    text_of = f"{text_of} and so does the model that the training gives without the count"
    assert f"{text_of} ({SMALL_RUNS['small_sums_0'][1][1]} of 2,000, one seed)." in flat
    assert SMALL_RUNS["small_sums_0"][1][3] == 2000
    text_of = "each of the 2,000 runs ends with the grid of the run of this model after as many"
    text_of = f"{text_of} guesses, guesses taken back and rounds, with its"
    assert f"{text_of} {SMALL_RUNS['small_sums_0'][1][1]} wrong grids." in flat
    mine = [SMALL_RUNS[name][1][2] for name in SMALL_COUNTS]
    hand = sorted({SMALL_RUNS[name][0][2] for name in SMALL_COUNTS})
    text_of = f"guesses for a puzzle is {mine[0]}, {mine[1]} and {mine[2]}, with the two decimals"
    assert f"{text_of} of a log, and that of the model of Sudoku {hand[0]} to {hand[1]}." in flat
    text_of = "the learned model gives the answer of 2,000 of 2,000 puzzles, for 3 of 3 seeds."
    assert text_of in flat
    assert "The 2,000 answers of a lesson are 215, 216 and 216 different ones" in flat
    assert "are 1,920, 1,925 and 1,901 different puzzles, for the seeds 0, 1 and 2." in flat
    assert "At this size that check says nothing: the count of each run has each answer" in flat
    # --- The full size ---
    for name, (more, outside, _, mine) in FULL.items():
        chains, runs = read_run(name)
        table = chains["writes"]["together"]
        row = f"| `{name}` | {table['answers']:,} | {table['pairs']:,} | {table['outside']:,} |"
        assert f"{row} {outside:,} |\n" in text
        assert table["pairs"] - table["outside"] == 10_206
        hand, learned = runs["sudoku"], runs["learned"]
        clues = read_overlap(f"overlap_{name.split('_')[0]}")
        told = f"{clues['fewest']} to {clues['most']}, {clues['clues']} as a mean"
        told = "16" if clues["fewest"] == clues["most"] == clues["clues"] == 16 else told
        row = f"| `{name}` | {told} | {hand['wrong']} | {learned['answer']} |"
        assert f"{row} {learned['wrong']} | {500 - learned['stopped']} |\n" in text
        assert text.count(f"| `{name}` |") == 4
    assert "10,206 pairs of candidates that share a cause" in flat
    apart = [facts_of(name)[0]["answers"]["pairs_apart"] for name in FULL]
    tables = [read_run(name)[0]["writes"]["together"]["pairs"] for name in FULL]
    assert [one - two for one, two in zip(apart, tables, strict=True)] == [4, 1]
    text_of = "the table of the knight would have 4 such pairs, and that of `consecutive` 1"
    assert f"{text_of} (`pairs_apart` of the notes: {apart[0]:,} and {apart[1]:,})." in flat
    knight, consecutive = (read_run(name) for name in FULL)
    clues = read_overlap("overlap_knight")
    assert (clues["fewest"], clues["most"], clues["clues"]) == (11, 16, 13.39)
    assert "| `knight_count_0` | 11 to 16, 13.39 as a mean | 500 | 499 | 0 | 1 |\n" in text
    assert "| `consecutive_count_0` | 16 | 500 | 500 | 0 | 0 |\n" in text
    seen = [knight[0]["writes"]["test_seen"], consecutive[0]["writes"]["test_seen"]]
    other = [knight[0]["naked"]["test_seen"], consecutive[0]["naked"]["test_seen"]]
    assert seen[0] == seen[1] and other[0] != other[1]
    assert knight[0]["conflict"]["test_seen"] == other[0]
    assert consecutive[0]["conflict"]["test_seen"] == other[1]
    text_of = f"{seen[0]:,} for the chain `writes` and {other[0]:,} or {other[1]:,} for the two"
    assert f"{text_of} other chains have the same given values as a state of the lesson" in flat
    right = knight[1]["learned"]["answer"] + consecutive[1]["learned"]["answer"]
    late = 1000 - knight[1]["learned"]["stopped"] - consecutive[1]["learned"]["stopped"]
    assert late == 1 == 1000 - right
    text_of = "Each task has its own training, and so its own model. Together the two give the"
    assert f"{text_of} answer of {right} of their 1,000 puzzles, and one run has no end." in flat
    # The runs of the learned models with the count: no wrong grid.
    counted = [read_run(name)[1] for name in (*SMALL_COUNTS, *FULL)]
    assert sum(runs["puzzles"] for runs in counted) == 7000
    assert all(runs["learned"]["wrong"] == 0 for runs in counted)
    text_of = "no wrong grid in the 7,000 runs of the learned models with the count, 6,000 of"
    assert f"{text_of} the small size and 1,000 of the full size." in flat
    text_of = f"The script gives a run {ROUNDS:,} rounds (`shared.ROUNDS`), and the model"
    assert f"{text_of} itself has no limit." in flat
    different, got, guard = SEEN["consecutive_count_0"]
    seen = read_overlap("overlap_consecutive")
    text_of = f"Each of the 500 puzzles has {seen['most']} clues, and each puzzle of the lesson"
    text_of = f"{text_of} and of its test has {seen['least']} or more, so none of the 500 is one"
    text_of = f"{text_of} of them. {got} of the 500 answers are an answer of the lesson, of its"
    text_of = f"{text_of} test or of the count: the log `overlap_consecutive` does not say of"
    text_of = f"{text_of} which. The answers of this task repeat in a draw: the 500 puzzles have"
    text_of = f"{text_of} {different[0]} different answers, and the 8,000 answers more of the"
    assert f"{text_of} count are {different[3]:,} different ones." in flat
    text_of = f"For `consecutive` {guard} of them are (`check_seen` of the log"
    text_of = f"{text_of} `overlap_consecutive`): there the guard reads {400 - guard} answers"
    assert f"{text_of} that the count did not get." in flat
    assert SEEN["knight_count_0"] == ([500, 2000, 400, 16_000], 0, 0)
    text_of = "none of the 500 answers is one of the 2,000 answers of the lesson, of the 400 of"
    assert f"{text_of} its test or of the 16,000 more of the count" in flat
    # --- The guesses ---
    for name in FULL:
        _, runs = read_run(name)
        for key, model in (("sudoku", "of Sudoku"), ("learned", "learned")):
            one = runs[key]["spread"]
            row = f"| `{name}` | {model} | {runs[key]['guesses']:,} | {one['half']:,} |"
            assert f"{row} {one['nine_of_ten']:,} | {one['most']:,} |\n" in text
    spread = knight[1]["learned"]["spread"]
    (late,) = spread["not_stopped"]
    assert late == spread["most"] and round(late / 500) == 139
    assert round(knight[1]["learned"]["guesses"]) == 1034
    text_of = f"Half of its runs have {spread['half']} guesses or fewer, and 9 of 10 have"
    text_of = f"{text_of} {spread['nine_of_ten']:,} or fewer. The run with no end has {late:,}"
    text_of = f"{text_of} guesses in its {ROUNDS:,} rounds. It is in the mean with them: they"
    assert f"{text_of} are 139 of the 1,034." in flat
    text_of = f"half of its 500 runs have {spread['half']} guesses or fewer, and 9 of 10 have"
    text_of = f"{text_of} {spread['nine_of_ten']:,} or fewer. Section 4 has two possible"
    assert f"{text_of} reasons, and no run here tests either." in flat
    assert round(knight[1]["clues"]) == 13
    assert "The puzzles of the knight have few clues, about 13 of 81." in flat
    # The plain Sudoku, for the comparison: the logs of `experiments/removal_rule`.
    plain = [
        json.loads((REMOVAL / "logs" / f"full_count_{seed}.log").read_text().splitlines()[-1])
        for seed in (0, 1)
    ]
    assert all(round(one["clues"]) == 24 for one in plain)
    assert all(round(one["learned"]["guesses"], 1) == 1.5 for one in plain)
    text_of = "The puzzles of the plain Sudoku with as few clues as the search finds have about"
    text_of = f"{text_of} 24, and a model needs about 1.5 guesses for one as a mean"
    assert f"{text_of} (`../removal_rule`)." in flat
    spread, hand = (consecutive[1][key]["spread"] for key in ("learned", "sudoku"))
    assert spread["nine_of_ten"] < hand["half"] and spread["not_stopped"] == []
    text_of = "**The learned model of `consecutive` guesses less than the model of Sudoku"
    text_of = f"{text_of} does** before its wrong grid: half of its runs have {spread['half']}"
    assert f"{text_of} guesses or fewer, and 9 of 10 have {spread['nine_of_ten']} or fewer." in flat
    text_of = f"For `consecutive`, half of the runs have {spread['half']} or fewer."
    assert text_of in flat
    # Some puzzles of the knight have 16 clues: what no run has is puzzles of the knight
    # that are made with 16 clues each.
    clues = read_overlap("overlap_knight")
    assert consecutive[1]["clues"] == 16 and clues["fewest"] < 16 == clues["most"]
    text_of = "those of the knight with as few as the search finds, 11 to 16. No run has puzzles"
    assert f"{text_of} of the knight that are made with 16 clues each." in flat
    # The tie of the weights: a difference of 8 has one pair of digits only.
    assert inner.SHARED_CHAINS["sudoku"][1].name == "writes"
    assert inner.SHARED_CHAINS["sudoku"][1].reach is None
    assert inner.SHARED_CHAINS["sudoku"][1].wide == ("writes",)
    block = trained.block_of("sudoku", "writes")
    assert block.targets == ("elim", "trail")
    by_difference = {}
    for one in range(1, 10):
        for two in range(1, 10):
            by_difference.setdefault(two - one, []).append((one, two))
    alone = [pairs for pairs in by_difference.values() if len(pairs) == 1]
    assert alone == [[(1, 9)], [(9, 1)]] and len(by_difference[2]) == 7
    text_of = "One difference has one pair of digits only, that of 1 and 9: by the tie, a rule"
    assert f"{text_of} for these two digits alone would fit." in flat
    text_of = "The block has two groups of neurons that read, and the weights of the one are"
    assert f"{text_of} not tied to those of the other." in flat
    text_of = "Three targets are made from the causes alone, with the count as without it"
    assert f"{text_of} (`answers.cause_roles`):" in flat
    # A puzzle with more than one answer by the rules of Sudoku alone can end with the
    # answer of the task: a line of the measurement has more answers than puzzles with one
    # answer of Sudoku.
    measured = (PAIRS / "logs" / "knight_0.log").read_text().splitlines()
    lines = [json.loads(line) for line in measured if '"one_sudoku"' in line]
    assert any(0 < line["one_sudoku"] < line["answer"] < line["puzzles"] for line in lines)
    text_of = "The model of Sudoku can give one when the puzzle has more than one answer by the"
    assert f"{text_of} rules of Sudoku alone:" in flat
    # --- Which code the runs had ---
    text_of = "Each training ran twice: first with the code before the argument `spread`, and"
    assert f"{text_of} then with the code of this branch. The log is of the second run." in flat
    assert "The two counts of the puzzles ran once" in flat
    assert "**Which code the runs of the logs had.** This paragraph is a report of how" in flat
    # The first line of a log is not the whole setting of its run.
    wrapper = (FOLDER / "run.sh").read_text()
    assert "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n" in wrapper
    assert 'echo "\\$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python $script $*"' in wrapper
    text_of = "`run.sh` also gives each library of numbers one thread, and `runs.sh` hides the"
    text_of = f"{text_of} graphics card from the four runs of the small size. So run a log again"
    assert f"{text_of} with `runs.sh`, and not with its first line alone." in flat
    # --- The short result ---
    learned = knight[1]["learned"]
    text_of = f"13.39 of 81 as a mean, the learned model gives the answer of {learned['answer']}"
    text_of = f"{text_of} and a wrong grid for none. One run does not end in the {ROUNDS:,}"
    assert f"{text_of} rounds that the script gives a run." in flat
    assert knight[1]["clues"] == 13.39 and learned["wrong"] == 0 and learned["stopped"] == 499
    learned = consecutive[1]["learned"]
    text_of = "On 500 puzzles with 16 clues the learned model gives the answer of"
    text_of = f"{text_of} {learned['answer']}, and the model of Sudoku a wrong grid for each."
    text_of = f"{text_of} None of the 500 is a puzzle of the lesson, and {got} of their answers"
    assert f"{text_of} are answers of the lesson, of its test or of the count." in flat
    assert not [line for line in text.splitlines() if len(line) > 100 and not line.startswith("|")]
    assert "@@" not in text


def test_the_part_of_the_main_text():
    """The part of the main text on this experiment has the numbers of the logs."""
    flat = " ".join((REPO_DIR / "README.md").read_text().split())
    wrong = []
    for name, (hand, mine) in SMALL_RUNS.items():
        chains, runs = read_run(name)
        assert all(line["exact"] and line["trainings"] == 1 for line in chains.values())
        assert runs["puzzles"] == 2000
        if name in SMALL_COUNTS:
            assert runs["learned"]["answer"] == 2000
            wrong.append(runs["sudoku"]["wrong"])
    text_of = "3 of 3 trainings give an exact model, and the learned model gives the answer of"
    text_of = f"{text_of} 2,000 of 2,000 puzzles. The model of Sudoku gives a wrong grid for"
    text_of = f"{text_of} {min(wrong)} to {max(wrong)} of them, and so does the model that the"
    sums = read_run("small_sums_0")[1]["learned"]
    assert sums["same_run"] == 2000
    assert f"{text_of} training gives without the count ({sums['wrong']}, one seed)." in flat
    knight, consecutive = (read_run(name)[1] for name in FULL)
    chains = [read_run(name)[0] for name in FULL]
    assert all(line["exact"] and line["trainings"] == 1 for one in chains for line in one.values())
    assert [one["writes"]["together"]["answers"] for one in chains] == [18_000, 10_000]
    learned = knight["learned"]
    text_of = "one training, from 2,000 puzzles with their answers and 16,000 answers more for"
    text_of = f"{text_of} the count. On 500 puzzles with as few clues as the search finds, none"
    text_of = f"{text_of} of them with an answer of the lesson, of its test or of the count,"
    text_of = f"{text_of} the learned model gives"
    text_of = f"{text_of} the answer of {learned['answer']} and a wrong grid for none. One run"
    text_of = f"{text_of} does not end in the {ROUNDS:,} rounds of the script. The model of"
    assert f"{text_of} Sudoku gives a wrong grid for each of the 500." in flat
    assert (learned["stopped"], learned["wrong"], knight["sudoku"]["wrong"]) == (499, 0, 500)
    assert SEEN["knight_count_0"][1] == 0
    learned = consecutive["learned"]
    text_of = "one training, with 8,000 answers more. On 500 puzzles with 16 clues the learned"
    text_of = f"{text_of} model gives the answer of {learned['answer']}, and the model of Sudoku"
    text_of = f"{text_of} a wrong grid for each. None of the 500 is a puzzle of the lesson, and"
    text_of = f"{text_of} {SEEN['consecutive_count_0'][1]} of their answers are answers of the"
    assert f"{text_of} lesson, of its test or of the count." in flat
    assert (learned["wrong"], consecutive["sudoku"]["wrong"], consecutive["clues"]) == (0, 500, 16)
    spread = knight["learned"]["spread"]
    text_of = f"Half of its 500 runs have {spread['half']} guesses or fewer, and 9 of 10 have"
    text_of = f"{text_of} {spread['nine_of_ten']:,} or fewer. Two possible reasons, and no run"
    text_of = f"{text_of} tests either: its puzzles have about {round(knight['clues'])} clues,"
    assert f"{text_of} and no target teaches the model to reason with a pair." in flat
    spread = consecutive["learned"]["spread"]
    text_of = f"For digits that differ by 1, half of the runs have {spread['half']} guesses or"
    assert f"{text_of} fewer." in flat
    text_of = "Seven tests read the logs, the notes or the text of"
    assert f"{text_of} `experiments/never_both_learned/`." in flat
