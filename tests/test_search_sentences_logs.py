"""Tests of the logs and of the texts of the experiment `experiments/search_sentences`:
the logs are the runs of its script, and the texts have the numbers of the logs."""

import json
import os
import shutil
import subprocess

import pytest

from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "search_sentences"
BEFORE = {"formulas": "formula_answers", "maze": "maze_ways"}
SEEDS = "seeds=0,1,2,3,4,5"
FORMULAS = f"../formula_answers/train.py {SEEDS} device=cuda compare=200 threads=16 together=2000"
MAZE = f"../maze_ways/train.py {SEEDS} device=cuda compare=2000 threads=16 marks=1"
FRESH = "../maze_ways/train.py seeds=100,101,102,103,104,105 device=cuda compare=2000"
# The runs of `runs.sh` in their order: the name of the log and the arguments of `run.sh`.
RUNS = {
    "formulas_small": f"{FORMULAS} size=small",
    "formulas_full": f"{FORMULAS} size=full",
    "maze_small": f"{MAZE} cells=1 size=small",
    "maze_full": f"{MAZE} cells=1 size=full",
    "maze_one_small": f"{MAZE} size=small",
    "maze_one_full": f"{MAZE} size=full",
    "maze_before_small": f"{MAZE.removesuffix(' marks=1')} size=small",
    "maze_fresh_small": f"{FRESH} threads=16 marks=1 cells=1 size=small",
    "maze_fresh_full": f"{FRESH} threads=16 marks=1 cells=1 size=full",
    "marks_small": f"marks.py size=small {SEEDS} device=cuda",
    "marks_full": f"marks.py size=full {SEEDS} device=cuda",
    "sentence_small": "marks.py size=small seeds=0 device=cuda marks=0",
    "sentence_full": "marks.py size=full seeds=0 device=cuda marks=0",
    "puzzles_small": "marks.py size=small seeds=0,1 device=cuda alone=0",
    "puzzles_full": "marks.py size=full seeds=0 device=cuda alone=0",
}
FORMULA_HEAD = "{'random': 300000, 'few': 600000}, device cuda, lesson 2000, compare 200"
MAZE_HEAD = "random 300000, device cuda, lesson 2000, compare 2000, marks"
SUDOKU_HEAD = {
    "small": "small size, {'random': 200000, 'few': 100000}, device cuda, lesson 2000",
    "full": "full size, {'random': 300000, 'few': 600000}, device cuda, lesson 2000",
}
# The earlier log with the same seeds, and if the chain `arrived` has the cells as its sites.
MAZES = {
    "maze_small": ("train_small", True),
    "maze_full": ("train_full", True),
    "maze_one_small": ("train_small", False),
    "maze_one_full": ("train_full", False),
    "maze_fresh_small": ("fresh_small", True),
    "maze_fresh_full": ("fresh_full", True),
}
CELLS = {"small": 12, "full": 256}


def head_of(name):
    """The second line of a log, from the arguments of its run."""
    kind, size = name.split("_")[0], name.split("_")[-1]
    if kind == "formulas":
        return f"{size} size, {FORMULA_HEAD}, together 2000"
    if name == "maze_before_small":
        return f"{size} size, {MAZE_HEAD.removesuffix(', marks')}"
    if kind == "maze":
        return f"{size} size, {MAZE_HEAD}" + ("" if "one" in name else ", cells")
    given = {"marks": ("marks 1", "alone 1"), "sentence": ("marks 0", "alone 1")}
    return ", ".join((SUDOKU_HEAD[size], *given.get(kind, ("marks 1", "alone 0"))))


def lines_of(path):
    """The first two lines of a log, and its other lines as dictionaries."""
    command, head, *rest = path.read_text().splitlines()
    return command, head, [json.loads(line) for line in rest]


def read(name):
    """The lines of a log of the experiment. Its first two lines are checked here."""
    command, head, lines = lines_of(FOLDER / "logs" / f"{name}.log")
    assert command == f"$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python {RUNS[name]}"
    assert head == head_of(name)
    return lines


def before(task, name):
    """The lines of a log of the earlier experiment of a task."""
    return lines_of(REPO_DIR / "experiments" / BEFORE[task] / "logs" / f"{name}.log")[2]


def but(line, *names):
    """A line without some of its keys. Each of the keys is in the line."""
    assert set(names) <= set(line)
    return {key: value for key, value in line.items() if key not in names}


def test_the_first_line_of_a_log_is_the_command_that_ran(tmp_path):
    """`run.sh` with a made-up `python`: the program runs with the arguments, the folder
    and the two variables of the first line of the log, and its output is the rest."""
    shutil.copy(FOLDER / "run.sh", tmp_path / "run.sh")
    stub = tmp_path / "bin" / "python"
    stub.parent.mkdir()
    lines = (
        "#!/usr/bin/env bash",
        'echo "ran: OMP_NUM_THREADS=$OMP_NUM_THREADS PYTHONPATH=$PYTHONPATH python $*"',
        'echo "in: $(basename "$PWD") with $# arguments"',
        "echo failed >&2",
        "exit 3",
    )
    stub.write_text("\n".join(lines) + "\n")
    stub.chmod(0o755)
    path = f"{stub.parent}{os.pathsep}{os.environ['PATH']}"
    given = ["../other/train.py", "size=small", "seeds=0,1", "marks=1"]
    done = subprocess.run(
        ["bash", str(tmp_path / "run.sh"), "trial", *given],
        env={**os.environ, "PATH": path, "OMP_NUM_THREADS": "7", "PYTHONPATH": "elsewhere"},
        cwd="/", capture_output=True, text=True, check=False,
    )
    assert (done.returncode, done.stdout, done.stderr) == (3, "", "")
    command = "OMP_NUM_THREADS=1 PYTHONPATH=../../src python " + " ".join(given)
    assert (tmp_path / "logs" / "trial.log").read_text().splitlines() == [
        f"$ {command}", f"ran: {command}", f"in: {tmp_path.name} with 4 arguments", "failed",
    ]
    assert [path.name for path in (tmp_path / "logs").iterdir()] == ["trial.log"]


def test_the_logs_are_the_runs_of_the_script():
    """The logs of the folder are the runs of `runs.sh`, each with its whole command and in
    the order of the script. The script sets no variable of the environment."""
    text = (FOLDER / "runs.sh").read_text()
    lines = [" ".join(line.split()) for line in text.replace("\\\n", " ").splitlines()]
    names = {
        "seeds": SEEDS,
        "formulas": FORMULAS.replace(SEEDS, "$seeds"),
        "maze": MAZE.replace(SEEDS, "$seeds"),
        "fresh": FRESH,
    }
    told = [f'{name}="{value}"' for name, value in names.items()]
    told[0] = f"seeds={SEEDS}"
    assert [line for line in lines if line.split("=")[0] in names] == told
    commands = []
    for line in lines:
        if line.startswith("./run.sh "):
            # A name can have another name in its value: `$seeds` goes last.
            for name in ("formulas", "maze", "fresh", "seeds"):
                line = line.replace(f"${name}", names[name])
            commands.append(line)
    assert commands == [f"./run.sh {name} {given}" for name, given in RUNS.items()]
    rest = [line for line in lines if line and not line.startswith(("#", "./run.sh "))]
    assert [line for line in rest if line.split("=")[0] not in names] == [
        "set -eu", 'cd "$(dirname "$0")"',
    ]
    assert lines[0] == "#!/usr/bin/env bash" and "*" not in text
    assert "export" not in text and "CUDA_VISIBLE_DEVICES" not in text
    # A name has its value before the first line that reads it.
    for name, value in zip(names, told, strict=True):
        reads = [number for number, line in enumerate(lines) if f"${name}" in line]
        assert reads and lines.index(value) < min(reads)
    assert {path.stem for path in (FOLDER / "logs").glob("*.log")} == set(RUNS)
    assert sorted(path.name for path in (FOLDER / "logs").iterdir()) == sorted(
        f"{name}.log" for name in RUNS
    )
    for name in RUNS:
        assert read(name)


@pytest.mark.parametrize("size, variables", [("small", 5), ("full", 50)])
def test_the_formulas_with_the_count_are_the_trainings_of_before(size, variables):
    """A line of a log of the formulas with the count is the line of the log of
    `experiments/formula_answers` with the same seed, but for its seconds and for the
    facts of the count. The count has the two literals of each variable as its pairs,
    and no other pair. No answer of the test of a seed has two literals of a pair."""
    lines, old = read(f"formulas_{size}"), before("formulas", f"train_{size}")
    assert len(lines) == len(old) == 31
    chains = []
    for mine, other in zip(lines, old, strict=True):
        assert "together" not in other and "check_together" not in other
        if "chain" in mine:
            chains.append((mine["seed"], mine["chain"]))
            assert mine["together"] == {"answers": 4000, "pairs": variables, "outside": 0}
            assert mine["check_together"] == 0
            assert mine["exact"] and mine["trainings"] == other["trainings"]
            assert mine["wrong_examples"] == mine["teacher_wrong_examples"] == 0
            assert all(mine["hand"].values())
            mine = but(mine, "together", "check_together")
        assert but(mine, "seconds") == but(other, "seconds")
    names = ("values", "conflict", "writes", "can_branch")
    assert chains == [(seed, name) for seed in range(6) for name in names]
    models = [line for line in lines if line.get("model") == "learned"]
    assert [line["seed"] for line in models] == list(range(6))
    assert all(line["solved"] == 4 for line in models)


# The states of a lesson of the chain `conflict` of Sudoku: those with a mark, those of the
# lesson with the sentence, those of the test with a mark, and the made-up states of the
# sites for each cause (5 at the small size and 10 at the full size).
STATES = {"small": (133_333, 300_000, 26_667, 64, 5), "full": (200_000, 900_000, 40_000, 324, 10)}
ZERO = ("wrong_examples", "test_wrong_examples", "teacher_wrong_examples")
ZERO += ("teacher_test_wrong_examples",)
TEACHER = ("teacher_examples", "teacher_test_examples")
KINDS = ("cell", "row", "column", "box")
FAILED = "None of 8 trainings gave whole numbers that are right in each example."


def all_three(kinds):
    """The smallest number of the dead states of a line in which a row, a column and a box
    have no candidate at once, from the number of each kind: a state that lacks one kind
    is counted once at most."""
    return sum(kinds[kind]["some"] for kind in KINDS[1:]) - 2 * kinds["dead"]


def sudoku(name):
    """The lines of a log of the chain `conflict` of Sudoku, with the things that each
    such line has."""
    lines, size = read(name), name.split("_")[-1]
    _, _, _, causes, each = STATES[size]
    for line in lines:
        assert (line["chain"], line["method"], line["source"]) == ("conflict", "shared", "answers")
        assert (line["causes"], line["known"], line["sites"]) == (causes, True, causes)
        assert line["check"]["answers"] == 400 and line["check"]["misfits"] == 0
    return lines, size, causes * each


@pytest.mark.parametrize("name", ["marks_small", "marks_full"])
def test_the_dead_state_of_sudoku_from_marks(name):
    """The chain `conflict` of Sudoku with marks: each of 6 seeds gives the rule of the
    hand-written model in its first training, and the teacher finds no wrong state."""
    lines, size, made = sudoku(name)
    marked, _, test, _, _ = STATES[size]
    assert [line["seed"] for line in lines] == list(range(6))
    for line in lines:
        assert line["exact"] and line["trainings"] == 1 and line["reference_rule"]
        assert line["tried"] == [{"fits": True, "wrong": 0}]
        assert line["examples"] == line["marked"] == marked and line["made"] == made
        assert line["test_examples"] == line["check"]["marked"] == test
        assert all(line[key] == 0 for key in ZERO)
        assert all(line[key] > 0 for key in TEACHER)
        # The dead states with a mark are half of the states with a mark. In nearly each
        # of them, causes of three kinds or more have no candidate.
        kinds = line["alone_kinds"]
        assert kinds["dead"] == marked // 2 and set(kinds) == {"dead", *KINDS}
        assert all(kinds[kind]["only"] <= kinds[kind]["some"] <= kinds["dead"] for kind in KINDS)
        assert kinds["cell"]["only"] == kinds["box"]["only"] == 0
        assert 0.99 * kinds["dead"] < all_three(kinds) <= kinds["dead"]
    # The teacher of a seed is the same for the lesson with the sentence.
    (other,) = read(f"sentence_{size}")
    assert all(lines[0][key] == other[key] for key in TEACHER)


@pytest.mark.parametrize("size", ["small", "full"])
def test_the_dead_state_of_sudoku_from_the_sentence(size):
    """The control: the chain with the sentence as its target, as the earlier lessons. It
    has each random state of the lesson, and no mark."""
    (line,), size, made = sudoku(f"sentence_{size}")
    _, states, _, _, _ = STATES[size]
    assert line["seed"] == 0 and "marked" not in line and "alone_kinds" not in line
    assert "marked" not in line["check"] and line["check"]["states"] == states // 5
    assert line["exact"] and line["trainings"] == 1 and line["reference_rule"]
    assert (line["examples"], line["test_examples"], line["made"]) == (states, states // 5, made)
    assert all(line[key] == 0 for key in ZERO)


def maze(name):
    """The lines of a log of the maze with marks, and those of the earlier log with the
    same seeds: the line of the hand-written model, and for each seed the lines of the
    chain `moves`, of the chain `arrived` and of the learned model."""
    earlier, _ = MAZES[name]
    lines, old = read(name), before("maze", earlier)
    assert len(lines) == len(old) == 19
    assert lines[0]["model"] == "hand" and but(lines[0], "seconds") == but(old[0], "seconds")
    seeds = range(100, 106) if "fresh" in name else range(6)
    found = {}
    for number, seed in enumerate(seeds):
        mine, other = lines[1 + 3 * number : 4 + 3 * number], old[1 + 3 * number : 4 + 3 * number]
        for one in (mine, other):
            assert [line["seed"] for line in one] == [seed] * 3
            assert [line.get("chain", line.get("model")) for line in one] == [
                "moves", "arrived", "learned",
            ]
        found[seed] = tuple(zip(mine, other, strict=True))
    return found


@pytest.mark.parametrize("name", MAZES)
def test_the_arrival_of_the_maze_from_the_ends_of_the_ways(name):
    """The chain `arrived` with the mark of the end of a way. Its lesson has the states of
    the ways only: the 300,000 random states of the earlier lesson, and their 60,000 of
    the test, have no mark. The chain `moves` does not read the marks: its line is the
    line of `experiments/maze_ways` but for its seconds. With the cells as its sites, the
    table of `arrived` is the hand-written one for each seed."""
    size, cells = name.split("_")[-1], MAZES[name][1]
    for seed, (moves, arrived, learned) in maze(name).items():
        mine, other = moves
        assert but(mine, "seconds", "marked") == but(other, "seconds")
        # The states of a check that are no new states, for each chain and each check.
        for line in (moves[0], arrived[0]):
            for kind in ("test", "teacher", "teacher_test"):
                assert 0 <= line[f"{kind}_seen"] <= line[f"{kind}_examples"], (seed, kind)
                assert line[f"{kind}_examples"] > 0
        mine, other = arrived
        new = [mine[f"{kind}_examples"] - mine[f"{kind}_seen"] for kind in ("test", "teacher")]
        assert (size == "small" and new == [0, 0]) or (size == "full" and new[1] > 0)
        assert mine["marked"] == moves[0]["marked"] == mine["examples"]
        assert mine["examples"] == other["examples"] - 300_000
        assert mine["test_examples"] == other["test_examples"] - 60_000
        assert mine["exact"] and mine["trainings"] == 1 and mine["wrong_examples"] == 0
        assert mine["tried"] == [{"fits": True, "wrong": 0}]
        same = ("method", "source", "links", "known", *TEACHER)
        assert all(mine[key] == other[key] for key in same)
        assert other["hand"] == {"arrived": True} and all(other[key] == 0 for key in ZERO)
        if cells or size == "small":
            assert mine["hand"] == {"arrived": True}
            assert mine["weights"] == {"arrived": CELLS[size]}
            assert all(mine[key] == 0 for key in ZERO)
            # The model with the learned tables runs as that of the earlier log.
            assert but(learned[0], "seconds") == but(learned[1], "seconds")
            assert learned[0]["solved"] == 2 and learned[0]["blocks"] == 5
        else:
            # A weight for each cell at the full size: a cell that is the end of no state of
            # the lesson keeps the weight 0. The chain is then wrong in each state of a
            # check that is new, and in no other: the search is in the goal in such a cell.
            assert mine["hand"] == {"arrived": False}
            assert 2 <= CELLS[size] - mine["weights"]["arrived"] <= 10
            for kind in ("test", "teacher", "teacher_test"):
                new = mine[f"{kind}_examples"] - mine[f"{kind}_seen"]
                assert mine[f"{kind}_wrong_examples"] == new
            assert mine["teacher_wrong_examples"] > 0 and mine["teacher_test_wrong_examples"] > 0
            # The model with this table: it stops for each maze, and it gives another way
            # than the program for some mazes of the largest grid.
            assert learned[0]["solved"] == 2 and learned[0]["blocks"] == 5
            assert [grid["rows"] for grid in learned[0]["mazes"]] == [8, 16, 15]
            large, before_large = learned[0]["mazes"][1], learned[1]["mazes"][1]
            assert large["stopped"] == large["mazes"] == 2000
            assert 1900 < large["same_answer"] == large["same_moves"] < 2000
            assert before_large["same_answer"] == before_large["same_moves"] == 2000
            assert large["way_out"] == before_large["way_out"] == 1571


@pytest.mark.parametrize("name, seeds", [("puzzles_small", [0, 1]), ("puzzles_full", [0])])
def test_the_dead_state_of_sudoku_needs_the_states_of_the_sites(name, seeds):
    """With marks and with no made-up state of the sites, no training of these runs ends
    with whole numbers: each of the 8 trainings of a seed is stopped at the check after
    the stage of the inner neurons. The lesson of a seed has the states with a mark of the
    lesson of `marks_*`: the counts of the kinds of its dead causes are the same."""
    lines, size, _ = sudoku(name)
    marked, _, test, _, _ = STATES[size]
    assert [line["seed"] for line in lines] == seeds
    with_sites = {line["seed"]: line for line in read(f"marks_{size}")}
    for line in lines:
        assert line["alone_kinds"] == with_sites[line["seed"]]["alone_kinds"]
        assert all_three(line["alone_kinds"]) > 0.99 * line["alone_kinds"]["dead"]
        assert line["exact"] is False and line["trainings"] == 8 and line["made"] == 0
        assert line["failed"] == FAILED
        assert line["tried"] == [{"stopped": "the stage of empty_cell+no_place", "fits": False}] * 8
        assert (line["examples"], line["marked"], line["check"]["marked"]) == (marked, marked, test)
        assert line["weights"] == line["reference"] == {} and "reference_rule" not in line
        assert not any(key in line for key in (*ZERO, *TEACHER))


def test_a_run_of_the_maze_with_no_new_argument_is_the_run_of_before():
    """The script of the maze with the arguments of `experiments/maze_ways/runs.sh`, and
    with the code of this experiment: each line is the line of the earlier log but for
    its seconds. A line has no key of the marks."""
    lines, old = read("maze_before_small"), before("maze", "train_small")
    assert len(lines) == len(old) == 19
    for mine, other in zip(lines, old, strict=True):
        assert "marked" not in mine and but(mine, "seconds") == but(other, "seconds")


def flat_of(path):
    """A text as one line, with one space between two words."""
    return " ".join(path.read_text().split())


def number(count):
    """A number as the texts write it."""
    return f"{count:,}"


def teacher_of(lines):
    """The states of the teacher of some lines, of its lesson and of its test, and the
    number of them that are wrong."""
    wrong = sum(line[key] for line in lines for key in ZERO[2:])
    return wrong, sum(line[key] for line in lines for key in TEACHER)


def formula_rows():
    """The rows of the table of the formulas, from the logs."""
    rows = []
    for size, variables in (("small", 5), ("full", 50)):
        lines, old = read(f"formulas_{size}"), before("formulas", f"train_{size}")
        chains = [line for line in lines if "chain" in line]
        same = sum(
            but(mine, "seconds", *(("together", "check_together") if "chain" in mine else ()))
            == but(other, "seconds")
            for mine, other in zip(lines, old, strict=True)
        )
        counts = {json.dumps(line["together"], sort_keys=True) for line in chains}
        assert len(counts) == 1
        count = json.loads(counts.pop())
        solved = f"{sum(line['exact'] for line in chains)} of {len(chains)}"
        rows.append(
            f"| {size} | {len({line['seed'] for line in chains})} | {solved} "
            f"| {number(count['answers'])} | {count['pairs']} | {count['outside']} "
            f"| {same} of {len(lines)} |"
        )
    return rows


SUDOKU_TARGETS = {"marks": "marks", "sentence": "sentence 2", "puzzles": "marks"}


def sudoku_rows():
    """The rows of the table of Sudoku, from the logs."""
    rows = []
    for name in RUNS:
        kind, size = name.split("_")[0], name.split("_")[-1]
        if kind not in SUDOKU_TARGETS:
            continue
        lines = read(name)
        same = [{line[key] for line in lines} for key in ("trainings", "examples", "made")]
        assert [len(one) for one in same] == [1, 1, 1]
        trainings, states, made = (one.pop() for one in same)
        check = "no check"
        if all(line["exact"] for line in lines):
            wrong, states_of = teacher_of(lines)
            check = f"{wrong} of {number(states_of)}"
        rows.append(
            f"| `{name}` | {SUDOKU_TARGETS[kind]} | {size} | {len(lines)} "
            f"| {sum(line['exact'] for line in lines)} | {trainings} | {number(states)} "
            f"| {number(made)} | {check} |"
        )
    return rows


MAZE_WEIGHTS = {True: "one for all cells", False: "one for each cell"}


def span(counts):
    """The smallest and the largest of some numbers, as the texts write them."""
    return f"{number(min(counts))} to {number(max(counts))}"


def maze_rows():
    """The rows of the table of the maze, from the logs, and for each log the lines of the
    chain `arrived`."""
    rows, found = [], {}
    for name, (_, cells) in MAZES.items():
        lines = [arrived[0] for _, arrived, _ in maze(name).values()]
        found[name] = lines
        seeds = "100 to 105" if "fresh" in name else "0 to 5"
        wrong, states = teacher_of(lines)
        test = sum(line["test_wrong_examples"] for line in lines)
        solved, marked = sum(line["exact"] for line in lines), [line["marked"] for line in lines]
        rows.append(
            f"| `{name}` | {MAZE_WEIGHTS[cells]} | {name.split('_')[-1]} | {seeds} "
            f"| {solved} | {span(marked)} "
            f"| {sum(line['hand']['arrived'] for line in lines)} of {len(lines)} "
            f"| {number(test)} of {number(sum(line['test_examples'] for line in lines))} "
            f"| {number(wrong)} of {number(states)} |"
        )
    return rows, found


def new_states(lines, kinds=("teacher", "teacher_test")):
    """The number of the states of a check of some lines that are new: no state of the
    lesson of the seed has the same values of the neurons that the chain reads."""
    return sum(
        line[f"{kind}_examples"] - line[f"{kind}_seen"] for line in lines for kind in kinds
    )


HEADS = {
    "### 4.1 The formulas: the removal from a count": "| Size | Seeds | Chains solved "
    "| Answers of the count | Pairs | Pairs outside the causes "
    "| Lines that are those of `../formula_answers` |",
    "### 4.2 The maze: the arrival from the end of a way": "| Log | Weights of `arrived` "
    "| Size | Seeds | Solved | States of a lesson | Hand-written table "
    "| Wrong in the test of the lesson | Wrong for the teacher |",
    "### 4.3 Sudoku: a dead state from marks": "| Log | Target of a dead state | Size "
    "| Seeds | Solved | Trainings of a seed | States with a target | Made-up states "
    "| Wrong for the teacher |",
}


def table_under(text, heading):
    """The lines of the one table of a text between a heading and the next one."""
    lines = text.splitlines()
    assert lines.count(heading) == 1
    begin = lines.index(heading) + 1
    end = next(
        number for number in range(begin, len(lines) + 1)
        if number == len(lines) or lines[number].startswith("#")
    )
    table = [number for number in range(begin, end) if lines[number].startswith("|")]
    assert table == list(range(table[0], table[-1] + 1))
    return [lines[number] for number in table]


def test_the_numbers_of_the_text():
    """The text of the experiment has the numbers of the logs: its three tables of runs,
    each under its heading and with its rows in the order of the logs, and the numbers of
    its sentences."""
    text = (FOLDER / "README.md").read_text()
    flat = flat_of(FOLDER / "README.md")
    rows = [line for line in text.splitlines() if "|" in line]
    mazes, found = maze_rows()
    for row in (*formula_rows(), *mazes, *sudoku_rows()):
        assert rows.count(row) == 1, row
    assert len(formula_rows()) == 2 and len(mazes) == 6 and len(sudoku_rows()) == 6
    made = (formula_rows(), mazes, sudoku_rows())
    for (heading, head), some in zip(HEADS.items(), made, strict=True):
        columns = head.count("|") - 1
        table = table_under(text, heading)
        assert table == [head, "|" + "---|" * columns, *some], heading
    # The formulas: each line of the two logs is the earlier line.
    lines = sum(len(read(f"formulas_{size}")) for size in ("small", "full"))
    counted = sum(
        "together" in line for size in ("small", "full") for line in read(f"formulas_{size}")
    )
    text_of = f"Each of the {lines} lines of the two logs is the line of the earlier log but"
    text_of = f"{text_of} for its seconds and for the two facts of the count, which {counted}"
    assert f"{text_of} of the lines have." in flat and (lines, counted) == (62, 48)
    assert all(row.endswith("| 31 of 31 |") for row in formula_rows())
    assert "The formulas: 12 of 12 runs, the same trainings as before." in flat
    assert "These are 6 seeds at each of two sizes. The table of the count has the pairs" in flat
    text_of = "for the two facts of the count (`together` and `check_together`), which the"
    assert f"{text_of} {counted // 2} lines of the chains of a log have" in flat
    text_of = "The 12 runs are those of `../formula_answers`: the seeds 0 to 5 at each of two"
    assert f"{text_of} sizes, on the same device, with the same targets." in flat
    # The maze with one weight for all cells.
    shared = [line for name, some in found.items() if MAZES[name][1] for line in some]
    wrong, states = teacher_of(shared)
    hand = sum(line["hand"]["arrived"] for line in shared)
    assert (hand, len(shared), wrong) == (24, 24, 0)
    assert f"The teacher finds 0 wrong of {number(states)} states." in flat
    assert flat.count(f"0 wrong of {number(states)} states") == 2
    assert "the table of the chain is the hand-written one in 24 of 24 runs" in flat
    assert "The maze: 24 of 24 runs with the marks, if one weight is shared over the" in flat
    # The maze with a weight for each cell, at the full size.
    one = found["maze_one_full"]
    assert sum(line["hand"]["arrived"] for line in one) == 0 and len(one) == 6
    assert "the full size fails for 6 of 6 seeds" in flat
    none = [CELLS["full"] - line["weights"]["arrived"] for line in one]
    assert f"Over the six seeds, {min(none)} to {max(none)} cells are the end of none." in flat
    # `test_search_sentences.py` counts these cells in the lesson of each seed.
    assert none == [8, 7, 2, 6, 10, 8]
    # The seed 0: `test_search_sentences.py` counts the ways and the cells of its lesson.
    assert CELLS["full"] - one[0]["weights"]["arrived"] == 8 and one[0]["seed"] == 0
    text_of = "For the seed 0 at the full size, 1,938 of the 2,000 ways have their end among"
    assert f"{text_of} these states, and 8 of the 256 cells are the end of none." in flat
    text_of = f"{min(none)} to {max(none)} of the 256 cells are the end of no state of a"
    assert f"{text_of} lesson, and the weight of such a cell gets no example" in flat
    wrong, states = teacher_of(one)
    assert wrong == new_states(one) == new_states(found["maze_full"])
    test = sum(line["test_wrong_examples"] for line in one)
    assert test == new_states(one, ("test",))
    text_of = f"{number(wrong)} of the {number(states)} states of the teacher are new for the"
    text_of = f"{text_of} seeds 0 to 5, and {test} of the"
    tests = sum(line["test_examples"] for line in one)
    assert f"{text_of} {number(tests)} states of the test of the lesson" in flat
    fresh = new_states(found["maze_fresh_full"])
    assert f"and in the {number(fresh)} new states of the teacher for the seeds 100 to 105" in flat
    small = [line for name, some in found.items() if name.endswith("small") for line in some]
    assert new_states(small, ("test", "teacher", "teacher_test")) == 0
    assert "At the small size no state of a check is new." in flat
    full = [*found["maze_full"], *found["maze_fresh_full"]]
    text_of = f"{number(new_states(full))} of {number(teacher_of(full)[1])} states of the"
    assert f"{text_of} teacher are new at the full size" in flat
    models = [
        learned[0]["mazes"][1]["same_answer"] for _, _, learned in maze("maze_one_full").values()
    ]
    ways = {learned[0]["mazes"][1]["way_out"] for _, _, learned in maze("maze_one_full").values()}
    text_of = f"has 2,000 mazes of 16 by 16 cells, of which {number(ways.pop())} have a way."
    assert text_of in flat and not ways
    text_of = f"for {number(min(models))} to {number(max(models))} of the 2,000: the same cells"
    assert f"gives the answer of the program {text_of} of the way, or no way." in flat
    # The new states of the chain `arrived`, of which a model of 256 cells has few.
    text_of = f"has {CELLS['full'] + 1} different inputs of this chain at most. The"
    text_of = f"{text_of} {number(new_states(full))} new states are counted one by one."
    assert text_of in flat
    text_of = "in a cell that is the end of no state of the lesson: a seed has"
    assert f"{text_of} {min(none)} to {max(none)} such cells." in flat
    assert "each of the 24 lines of a model is the earlier line but for its seconds" in flat
    assert "19 of 19 lines are the same but for their seconds" in flat
    assert "gives 19 of 19 lines of the earlier log again, but for their seconds" in flat
    # Sudoku with marks.
    marks = [line for size in ("small", "full") for line in read(f"marks_{size}")]
    wrong, states = teacher_of(marks)
    assert (len(marks), wrong) == (12, 0) and "Sudoku: 12 of 12 runs with the marks" in flat
    assert [line["seed"] for line in marks] == [*range(6), *range(6)]
    assert f"The teacher finds 0 wrong of {number(states)} states of its own." in flat
    failed = [line for size in ("small", "full") for line in read(f"puzzles_{size}")]
    assert len(failed) == 3 and not any(line["exact"] for line in failed)
    assert [line["seed"] for line in read("puzzles_small")] == [0, 1]
    assert [line["seed"] for line in read("puzzles_full")] == [0]
    text_of = "With the marks and without these states, none of 3 runs is solved, with 8"
    text_of = f"{text_of} trainings each: the seeds 0 and 1 at the small size, and the seed 0"
    assert f"{text_of} at the full size" in flat
    stage = {line["tried"][0]["stopped"] for line in failed}
    assert stage == {"the stage of empty_cell+no_place"}
    text_of = "Each of the 8 trainings of each of the 3 runs is stopped at the check after the"
    assert f"{text_of} stage of `empty_cell+no_place`, which makes whole numbers" in flat
    least = {
        size: min(all_three(line["alone_kinds"]) for line in read(f"marks_{size}"))
        for size in ("small", "full")
    }
    text_of = f"this is so in {number(least['small'])} or more of the 66,666 dead states of a"
    text_of = f"{text_of} seed at the small size, and in {number(least['full'])} or more of"
    assert f"{text_of} the 100,000 at the full size." in flat
    for size, share in (("small", "4 of 9"), ("full", "2 of 9")):
        with_marks, with_sentence, _, _, _ = STATES[size]
        assert f"{share[0]} of 9" == share and with_marks * 9 // int(share[0]) in (
            with_sentence - 1, with_sentence, with_sentence + 1,
        )
    text_of = "The lesson has 4 of 9 as many states as the lesson with the sentence at the small"
    assert f"{text_of} size, and 2 of 9 at the full size." in flat
    only = [
        sum(line["alone_kinds"][kind]["only"] for kind in KINDS) for line in read("marks_full")
    ]
    dead = {line["alone_kinds"]["dead"] for line in read("marks_full")}
    text_of = f"in at most {max(only)} of the {number(dead.pop())} dead states of a seed the"
    assert f"{text_of} causes with no candidate are of one kind only" in flat and not dead
    assert f"`logs/`: the {len(RUNS)} logs." in flat
    assert f"`runs.sh`: the commands that make the {len(RUNS)} logs again." in flat


def test_the_part_of_the_main_text():
    """The part of the main text on this experiment has the numbers of the logs."""
    flat = flat_of(REPO_DIR / "README.md")
    _, found = maze_rows()
    shared = [line for name, some in found.items() if MAZES[name][1] for line in some]
    wrong, states = teacher_of(shared)
    hand = sum(line["hand"]["arrived"] for line in shared)
    text_of = f"the table is the hand-written one in {hand} of {len(shared)} runs, 12 seeds at"
    text_of = f"{text_of} each of two sizes, and the teacher finds {wrong} wrong of"
    assert f"{text_of} {number(states)} states." in flat
    one = found["maze_one_full"]
    none = [CELLS["full"] - line["weights"]["arrived"] for line in one]
    text_of = f"{len(one) - sum(line['hand']['arrived'] for line in one)} of {len(one)} seeds are"
    text_of = f"{text_of} wrong at the full size: {min(none)} to {max(none)} of the 256 cells"
    assert f"{text_of} are the end of no state of a lesson." in flat
    lines = [line for size in ("small", "full") for line in read(f"formulas_{size}")]
    chains = [line for line in read("formulas_full") if "chain" in line]
    assert all(line["together"] == {"answers": 4000, "pairs": 50, "outside": 0} for line in chains)
    text_of = "is a count over 4,000 answers. At the full size the count finds the two literals"
    text_of = f"{text_of} of each of the 50 variables and no other pair. Each of the"
    assert f"{text_of} {len(lines)} lines of the two logs is the line of" in flat
    marks = [line for size in ("small", "full") for line in read(f"marks_{size}")]
    wrong, states = teacher_of(marks)
    solved = sum(line["exact"] and line["trainings"] == 1 for line in marks)
    text_of = f"{solved} of {len(marks)} runs, 6 seeds at each of two sizes, learn the rule of"
    text_of = f"{text_of} the hand-written model in the first training, and the teacher finds"
    text_of = f"{text_of} {wrong} wrong of"
    assert f"{text_of} {number(states)} states." in flat
    failed = [line for size in ("small", "full") for line in read(f"puzzles_{size}")]
    solved = sum(line["exact"] for line in failed)
    text_of = f"With the marks and without the made-up states, none of {len(failed)} runs is"
    assert solved == 0 and f"{text_of} solved." in flat
    assert "Ten tests read the logs or the text of `experiments/search_sentences/`." in flat
    names = [name for name in globals() if name.startswith("test_")]
    assert len(names) == 10
