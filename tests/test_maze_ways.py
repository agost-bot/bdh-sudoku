"""Tests of the experiment `experiments/maze_ways`: the scripts, and the texts against the
logs of the runs."""

import importlib.util
import json

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import inner, maze, maze_answers, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "maze_ways"
SIZE = inner.SMALL_SIZES
FULL = shared.Sizes(3, **shared.BASE)
BLOCKS = {"moves": ("option", "move", "can_move", "enters"), "arrived": ("arrived",)}


@pytest.fixture(scope="module")
def scripts():
    """The scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("train", "links"):
        path = FOLDER / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"maze_ways_{name}", path)
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


@pytest.fixture(scope="module")
def model():
    """The small model with the net of the module, with the hand-written weights."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, inner.NET_FORM)


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def test_the_sets_of_the_comparison(scripts):
    train = scripts["train"]
    assert len(maze.SETS) == 4 and maze.SETS[3][1:3] == (31, 31)
    # The full model has the sets with 16 rows and columns at most.
    assert train.sets_of(FULL) == maze.SETS[:3]
    assert [one[:3] for one in maze.SETS[:3]] == [
        ("random walls", 8, 8),
        ("random walls", 16, 16),
        ("corridors", 15, 15),
    ]
    assert train.sets_of(shared.Sizes(3, 15, 16, 50, 240)) == (maze.SETS[0], maze.SETS[2])
    assert train.sets_of(shared.Sizes(3, 16, 9, 50, 240)) == (maze.SETS[0],)
    assert train.sets_of(shared.Sizes(3, 31, 31, 50, 240)) == maze.SETS
    # No set fits the small model: mazes with random walls in its grid.
    assert train.sets_of(SIZE) == (("random walls", 3, 4, 100_000),)
    assert train.RANDOM == 300_000


def test_the_comparison_of_a_model_with_the_program_of_each_order(scripts, model, monkeypatch):
    """`compare`: the program has the order of the directions of the kind of the model, and
    then the other order. The hand-written model makes the moves of the program with its
    own order, and not always those of the program with the order of the cells."""
    train = scripts["train"]
    assert train.ORDERS == {
        "hand": (maze.DIRECTIONS, maze.CELL_ORDER),
        "learned": (maze.CELL_ORDER, maze.DIRECTIONS),
    }
    real, calls = shared.compare_mazes, []

    def spied(fast, mazes, max_rounds=None, threads=None, directions=maze.DIRECTIONS):
        calls.append((np.array(mazes), max_rounds, threads, directions))
        return real(fast, mazes, max_rounds, threads, directions)

    monkeypatch.setattr(shared, "compare_mazes", spied)
    (hand,) = train.compare(model, 60, 2, "hand")
    assert list(hand) == [
        *("kind", "rows", "columns", "mazes", "way_out", "stopped", "same_answer"),
        *("same_moves", "other_answer", "other_moves", "rounds_mean"),
    ]
    assert (hand["kind"], hand["rows"], hand["columns"]) == ("random walls", 3, 4)
    assert hand["mazes"] == hand["stopped"] == hand["same_answer"] == hand["same_moves"] == 60
    assert 40 < hand["way_out"] < 60 and hand["rounds_mean"] > 20
    # The program with the order of the cells makes other moves in some mazes, and finds
    # another way in fewer of them.
    assert 20 < hand["other_moves"] < 60 and hand["other_moves"] <= hand["other_answer"] < 60
    # The mazes are the first ones of the set, and a run has the limit of the module.
    some = maze.random_mazes(60, 3, 4, maze.SEED)
    assert [(call[1], call[2]) for call in calls] == [(shared.ROUNDS, 2)] * 2
    assert all((call[0] == some).all() for call in calls)
    assert [call[3] for call in calls] == [maze.DIRECTIONS, maze.CELL_ORDER]
    whole = real(train.FastKernel(model), some, None, 2)
    assert whole["same_moves"] == 60 and round(whole["rounds_mean"], 1) == hand["rounds_mean"]
    # The other kind of model: the same runs, with the two programs the other way round.
    calls.clear()
    (learned,) = train.compare(model, 60, 3, "learned")
    assert [call[3] for call in calls] == [maze.CELL_ORDER, maze.DIRECTIONS]
    assert [call[2] for call in calls] == [3, 3]
    assert (learned["same_moves"], learned["other_moves"]) == (hand["other_moves"], 60)
    assert (learned["same_answer"], learned["other_answer"]) == (hand["other_answer"], 60)
    # With a limit below the rounds of a search, the run counts as not stopped.
    monkeypatch.setattr(shared, "ROUNDS", 3)
    (short,) = train.compare(model, 7, 2, "hand")
    assert calls[-1][1] == 3 and short["mazes"] == 7 and short["stopped"] < 7
    monkeypatch.undo()
    # `compare` is the largest number of the mazes of a set: a set with fewer mazes has
    # each of them. A smaller maze is in the corner of the grid of the model.
    monkeypatch.setattr(train, "sets_of", lambda size: (("random walls", 2, 3, 12),))
    (capped,) = train.compare(model, 40, 2, "hand")
    assert capped["mazes"] == capped["same_moves"] == 12 and capped["rows"] == 2
    (fewer,) = train.compare(model, 5, 2, "hand")
    assert fewer["mazes"] == 5
    monkeypatch.setattr(train, "sets_of", lambda size: (("corridors", 3, 5, 9),))
    with pytest.raises(ValueError, match="not larger than the rows and columns"):
        train.compare(model, 5, 2, "hand")


def test_the_lines_of_the_script_of_the_training(scripts, model, monkeypatch, capsys):
    """Trainings that are made up: a table that is not the hand-written one, a chain that
    is not solved, a chain of the sizes of a smaller model, and the arguments."""
    train = scripts["train"]
    hands = {
        ("maze", name): trained.hand(model, "maze", trained.block_of("maze", name))
        for names in BLOCKS.values()
        for name in names
    }
    calls, compared = [], []

    def facts_of(solved):
        facts = []
        for chain in inner.ANSWER_MAZE:
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5}
            fact |= {"exact": chain.name in solved}
            if chain.name in solved:
                tried = [{"seed": 0, "fits": False, "stopped": "the stage of move"}]
                tried += [{"seed": 1000, "fits": False, "wrong": 0}]
                tried += [{"seed": 2000, "fits": True, "wrong": 3}]
                fact |= {"tried": tried + [{"seed": 3000, "fits": True, "wrong": 0}]}
                fact |= {"answers": {"links": 34, "known": False}, "examples": 7}
                fact |= {"small_examples": 9, "small": {"rows": 3}}
                fact |= {"teacher_examples": 11, "teacher_seen": 4, "teacher_test_seen": 0}
                fact |= {"test_examples": 3, "test_seen": 2}
            else:
                fact |= {"failed": "made up"}
            facts.append(fact)
        return facts

    def made_up(size, model, tasks, chains, **options):
        calls.append((size, tasks, chains, options))
        solved = list(BLOCKS) if options["seed"] == 0 else ["arrived"]
        learned = {("maze", name): hands["maze", name] for one in solved for name in BLOCKS[one]}
        if options["seed"] == 0:
            table = np.array(learned["maze", "enters"])
            row, column = np.argwhere(table != 0)[0]
            table[row, column] += 1
            learned["maze", "enters"] = table
        return learned, facts_of(solved)

    def stub(model, count, threads, kind):
        compared.append((model, count, threads, kind))
        return [{"kind": "made up"}]

    monkeypatch.setattr(inner, "train", made_up)
    monkeypatch.setattr(train, "compare", stub)
    arguments = ("seeds=0,3", "lesson=30", "random=7", "device=cuda")
    head, *lines = run(train, monkeypatch, capsys, *arguments, "compare=5", "threads=3")
    assert head == "small size, random 7, device cuda, lesson 30, compare 5"
    # The two chains of the maze, with no state with few causes.
    for (size, tasks, chains, options), seed in zip(calls, (0, 3), strict=True):
        assert size == SIZE and tasks == ("maze",) and chains == {"maze": inner.ANSWER_MAZE}
        assert options == {"searches": 30, "random": 7, "few": 0, "seed": seed, "device": "cuda"}
    lines = [json.loads(line) for line in lines]
    assert len(lines) == 1 + 2 * 3
    assert lines[0] == {"model": "hand", "mazes": [{"kind": "made up"}]} | {
        "seconds": lines[0]["seconds"]
    }
    # The seed 0: each chain is solved, and the table of `enters` is not the hand-written one.
    moves, arrived, run_of = lines[1:4]
    assert moves == {"seed": 0, "chain": "moves", "method": "shared", "source": "answers"} | {
        "links": 34,
        "known": False,
        "exact": True,
        "examples": 7,
        "test_examples": 3,
        "test_seen": 2,
        "small_examples": 9,
        "teacher_examples": 11,
        "teacher_seen": 4,
        "teacher_test_seen": 0,
        "trainings": 4,
        "tried": [
            {"stopped": "the stage of move", "fits": False},
            {"fits": False, "wrong": 0},
            {"fits": True, "wrong": 3},
            {"fits": True, "wrong": 0},
        ],
        "weights": {
            name: int(np.count_nonzero(hands["maze", name])) for name in BLOCKS["moves"]
        },
        "hand": {"option": True, "move": True, "can_move": True, "enters": False},
        "seconds": 1.5,
    }
    assert arrived["hand"] == {"arrived": True} and arrived["weights"] == {"arrived": 12}
    assert run_of == {"seed": 0, "model": "learned", "solved": 2, "blocks": 5} | {
        "hand_edges": False,
        "mazes": [{"kind": "made up"}],
        "seconds": run_of["seconds"],
    }
    # The model of the run of the seed has the table of the training, and that of the
    # first run is the hand-written model. Each has the program of its kind.
    assert [one[1:] for one in compared] == [(5, 3, "hand"), (5, 3, "learned")]
    block = trained.block_of("maze", "enters")
    assert (trained.hand(compared[0][0], "maze", block) == hands["maze", "enters"]).all()
    changed = trained.hand(compared[1][0], "maze", block) - hands["maze", "enters"]
    assert changed.sum() == 1 and np.count_nonzero(changed) == 1
    assert train.same_edges(compared[0][0], model) and not train.same_edges(compared[1][0], model)
    # The seed 3: a chain is not solved. It has no table, and the seed has no run.
    moves, arrived, run_of = lines[4:]
    assert arrived["exact"] and arrived["hand"] == {"arrived": True}
    assert moves == {"seed": 3, "chain": "moves", "method": "shared", "source": "answers"} | {
        "exact": False,
        "failed": "made up",
        "trainings": 0,
        "tried": [],
        "weights": None,
        "hand": None,
        "seconds": 1.5,
    }
    assert run_of == {"seed": 3, "model": "learned", "solved": 1, "blocks": 1} | {
        "seconds": run_of["seconds"]
    }
    # With no comparison, no model runs.
    head, *lines = run(train, monkeypatch, capsys, "seeds=3")
    assert head == "small size, random 300000, device cpu, lesson 2000, compare 0"
    assert len(lines) == 2 and len(compared) == 2 and calls[-1][3]["searches"] == 2000
    assert all("chain" in json.loads(line) for line in lines)
    # No random state: the states of the ways are the lesson.
    run(train, monkeypatch, capsys, "random=0")
    assert calls[-1][3]["random"] == 0
    # The full size.
    built = []
    monkeypatch.setattr(shared, "build", lambda *sizes: built.append(sizes) or model)
    head, *lines = run(train, monkeypatch, capsys, "size=full")
    assert head.startswith("full size, ") and built == [(16, 16, 50, 240, 3, inner.NET_FORM)]
    assert calls[-1][0] == FULL
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(train, monkeypatch, capsys, "size=Full")
    for name in ("few", "chains", "rounds"):
        with pytest.raises(SystemExit, match=f"The script has no argument `{name}`"):
            run(train, monkeypatch, capsys, f"{name}=3")
    count = len(calls)
    compared.clear()
    for name in ("lesson", "threads"):
        for number in (0, -1):
            with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
                run(train, monkeypatch, capsys, f"{name}={number}", "compare=5")
    for name in ("seeds", "random", "compare"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 0 or more"):
            run(train, monkeypatch, capsys, f"{name}=-1")
    assert len(calls) == count and not compared


def test_the_script_of_the_links(scripts, monkeypatch, capsys):
    """`links.py`: how often the ways of some mazes give each link of the grid. No training
    runs, and no teacher."""
    links = scripts["links"]
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(trained, "maze_steps", no_teacher)
    monkeypatch.setattr(maze, "escape", no_teacher)
    monkeypatch.setattr(inner, "train", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    drawn, real = [], inner.maze_links

    def spied(size, mazes, seed):
        drawn.append((size, mazes, seed))
        return real(size, mazes, seed)

    monkeypatch.setattr(inner, "maze_links", spied)
    head, *lines = run(links, monkeypatch, capsys, "counts=2,10,300", "draws=30")
    assert head == "small size, 3 rows, 4 columns, draws 30"
    assert drawn == [(SIZE, count, seed) for count in (2, 10, 300) for seed in range(30)]
    lines = [json.loads(line) for line in lines]
    names = ["mazes", "draws", "known", "misfits", "other", "links_least", "links_grid", "seconds"]
    assert all(list(line) == names for line in lines)
    assert [line["mazes"] for line in lines] == [2, 10, 300]
    for line in lines:
        assert line["draws"] == 30 == line["known"] + line["misfits"] + line["other"]
        assert line["links_grid"] == 34 and 0 < line["links_least"] <= 34
    # With 2 mazes the ways are too few, and with 300 they give each link in each draw.
    assert lines[0]["known"] == 0 and lines[0]["links_least"] < 10
    assert lines[2] == lines[2] | {"known": 30, "misfits": 0, "other": 0, "links_least": 34}
    assert lines[0]["links_least"] < lines[1]["links_least"] <= 34
    # Each count is the count of the lessons of its kind.
    for line in lines:
        found = [real(SIZE, line["mazes"], seed) for seed in range(30)]
        assert line["misfits"] == sum("failed" in one for one in found)
        assert line["known"] == sum("failed" not in one and one["facts"]["known"] for one in found)
        least = []
        for seed in range(30):
            ways = maze_answers.planted(line["mazes"], SIZE, seed)[1]
            least.append(int(maze_answers.links(ways, 12).sum()))
        assert line["links_least"] == min(least)
    # The defaults, and the full size.
    monkeypatch.setattr(inner, "maze_links", lambda size, mazes, seed: real(SIZE, 300, seed))
    drawn.clear()
    head, *lines = run(links, monkeypatch, capsys, "draws=1")
    assert [json.loads(line)["mazes"] for line in lines] == [250, 500, 1000, 2000]
    head, *lines = run(links, monkeypatch, capsys, "size=full", "counts=3", "draws=2")
    assert head == "full size, 16 rows, 16 columns, draws 2"
    assert json.loads(lines[0])["links_grid"] == 960 == 2 * 2 * 16 * 15
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(links, monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="The script has no argument `seeds`"):
        run(links, monkeypatch, capsys, "seeds=3")
    for name in ("counts", "draws"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
            run(links, monkeypatch, capsys, f"{name}=0")
