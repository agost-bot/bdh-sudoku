"""Tests of the logs and of the texts of the experiment `experiments/forced_count`: the
logs are the runs of its script, and the texts have the numbers of the logs."""

import json
import os
import shutil
import subprocess

import pytest

from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "forced_count"
BEFORE = REPO_DIR / "experiments" / "guess_inside" / "logs"
SEEDS = "seeds=0,1,2,3,4,5"
FRESH = "seeds=100,101,102,103,104,105"
RUNS = {
    "forced_small": f"train.py size=small {SEEDS} device=cuda",
    "forced_full": f"train.py size=full {SEEDS} device=cuda",
    "one_small": f"train.py size=small {SEEDS} device=cuda sites=one",
    "one_full": f"train.py size=full {SEEDS} device=cuda sites=one",
    "sentence_small": f"train.py size=small {SEEDS} device=cuda forced=0",
    "sentence_full": f"train.py size=full {SEEDS} device=cuda forced=0",
    "before_small": f"../guess_inside/naked.py size=small {SEEDS} device=cuda",
    "fresh_small": f"train.py size=small {FRESH} device=cuda",
    "fresh_full": f"train.py size=full {FRESH} device=cuda",
}
HEAD = "{'random': 300000, 'few': 600000}, device cuda, lesson 2000"
# The cells of a grid and its digits.
GRID = {"small": (16, 4), "full": (81, 9)}
ZERO = ("wrong_examples", "test_wrong_examples", "teacher_wrong_examples")
ZERO += ("teacher_test_wrong_examples",)
TEACHER = ("teacher_examples", "teacher_test_examples")
FAILED = "None of 8 trainings gave whole numbers that are right in each example."


def head_of(name):
    """The second line of a log: the arguments of its run."""
    kind, size = name.split("_")
    if kind == "before":
        return f"{size} size, {HEAD}"
    forced, sites = int(kind != "sentence"), "one" if kind == "one" else "places"
    return f"{size} size, {HEAD}, forced {forced}, sites {sites}"


def lines_of(path):
    """The first two lines of a log, and its other lines as dictionaries."""
    command, head, *rest = path.read_text().splitlines()
    return command, head, [json.loads(line) for line in rest]


def read(name):
    """The lines of a log of the experiment. Its first two lines are checked here, and
    the things that each line of the chain has."""
    command, head, lines = lines_of(FOLDER / "logs" / f"{name}.log")
    assert command == f"$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python {RUNS[name]}"
    assert head == head_of(name)
    cells, side = GRID[name.split("_")[1]]
    seeds = range(100, 106) if name.startswith("fresh") else range(6)
    assert [line["seed"] for line in lines] == list(seeds)
    for line in lines:
        assert (line["chain"], line["method"], line["source"]) == ("naked", "shared", "answers")
        assert (line["causes"], line["known"]) == (4 * cells, True)
    return lines


def before(size):
    """The lines of the log of `experiments/guess_inside` for a size: the sentence as the
    target, and one site."""
    command, head, lines = lines_of(BEFORE / f"naked_{size}.log")
    assert command.endswith(f"python naked.py size={size} {SEEDS} device=cuda")
    assert head == f"{size} size, {HEAD}"
    return lines


def but(line, *names):
    """A line without some of its keys. Each of the keys is in the line."""
    assert set(names) <= set(line)
    return {key: value for key, value in line.items() if key not in names}


@pytest.mark.parametrize("folder", ["forced_count"])
def test_the_first_line_of_a_log_is_the_command_that_ran(folder, tmp_path):
    """`run.sh` with a made-up `python`: the program runs with the arguments, the folder
    and the two variables of the first line of the log, and its output is the rest."""
    shutil.copy(REPO_DIR / "experiments" / folder / "run.sh", tmp_path / "run.sh")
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
    given = ["train.py", "size=small", "seeds=0,1", "sites=one"]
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
    names = {"seeds": SEEDS, "fresh": FRESH}
    told = [f"{name}={value}" for name, value in names.items()]
    assert [line for line in lines if line.split("=")[0] in names] == told
    commands = []
    for line in lines:
        if line.startswith("./run.sh "):
            for name, value in names.items():
                line = line.replace(f"${name}", value)
            commands.append(line)
    assert commands == [f"./run.sh {name} {given}" for name, given in RUNS.items()]
    rest = [line for line in lines if line and not line.startswith(("#", "./run.sh "))]
    assert [line for line in rest if line.split("=")[0] not in names] == [
        "set -eu", 'cd "$(dirname "$0")"',
    ]
    assert lines[0] == "#!/usr/bin/env bash" and "*" not in text
    assert "export" not in text and "CUDA_VISIBLE_DEVICES" not in text
    for name, value in zip(names, told, strict=True):
        reads = [number for number, line in enumerate(lines) if f"${name}" in line]
        assert reads and lines.index(value) < min(reads)
    assert sorted(path.name for path in (FOLDER / "logs").iterdir()) == sorted(
        f"{name}.log" for name in RUNS
    )
    for name in RUNS:
        assert read(name)
    assert (FOLDER / "run.sh").read_text() == (
        REPO_DIR / "experiments" / "search_sentences" / "run.sh"
    ).read_text()


def count_of(line, size):
    """The facts of the count of a line, which are those of its size, and the number of
    the different answers of the count: of its lesson, and of its test."""
    cells, side = GRID[size]
    count = line["count"]
    shape = {"places": cells, "states": cells * 2**side, "on": cells * side}
    assert but(count, "check", "other", "answers") == shape
    assert but(count["check"], "answers") == shape
    assert count["other"] == 0
    return count["answers"], count["check"]["answers"]


@pytest.mark.parametrize("name", ["forced_small", "forced_full", "fresh_small", "fresh_full"])
def test_the_count_with_the_cells_as_the_sites(name):
    """The count as the target and the cells as the sites: the first training of each
    seed gives the hand-written table, and the teacher finds no wrong state. The lesson
    has the states of the recipe only, and its test has the same states."""
    size = name.split("_")[1]
    cells, side = GRID[size]
    for line in read(name):
        answers, others = count_of(line, size)
        assert (answers, others) == (2000, 400) if size == "full" else 90 < others <= answers < 100
        assert line["exact"] and line["trainings"] == 1 and line["tried"] == [{"wrong": 0}]
        assert line["examples"] == line["test_examples"] == cells * 2**side
        assert line["hand"] is True and line["weights"] == cells * side * side
        assert line["sites"] == cells
        assert all(line[key] == 0 for key in ZERO)
        # Nearly each state of the teacher is no state of the lesson.
        for key, new in zip(TEACHER, line["teacher_new"], strict=True):
            assert 0.99 * line[key] < new < line[key]


@pytest.mark.parametrize("name", ["one_small", "one_full"])
def test_the_count_with_one_site(name):
    """The count as the target and one site: no two weights are tied. A training that
    fails is stopped in the search, or it ends with whole numbers that are wrong in 729
    states: only at the full size, where 729 states have a target of 1. A seed that is not
    solved has 8 such trainings. Its line has a check only if the last training ended with
    whole numbers, and the check is then the check of these wrong numbers. A seed that is
    solved has the hand-written table, and the teacher finds no wrong state."""
    size = name.split("_")[1]
    cells, side = GRID[size]
    lost = [{"stopped": "the search"}] + [{"wrong": cells * side}] * (size == "full")
    for line in read(name):
        count_of(line, size)
        assert line["sites"] == 1 and line["examples"] == cells * 2**side
        if line["exact"]:
            assert 1 <= line["trainings"] <= 8 and line["tried"][-1] == {"wrong": 0}
            assert all(trial in lost for trial in line["tried"][:-1])
            assert len(line["tried"]) == line["trainings"]
            assert line["hand"] is True and line["weights"] == cells * side * side
            assert all(line[key] == 0 for key in ZERO)
            continue
        assert line["failed"] == FAILED and line["trainings"] == len(line["tried"]) == 8
        assert all(trial in lost for trial in line["tried"])
        assert line["hand"] is None and line["weights"] is None
        checked = "wrong" in line["tried"][-1]
        for key in (*ZERO, *TEACHER, "teacher_new"):
            assert (key in line) == checked
        if checked:
            assert line["wrong_examples"] == line["test_wrong_examples"] == cells * side
            for wrong, examples in zip(ZERO[2:], TEACHER, strict=True):
                assert 0.9 * line[examples] < line[wrong] < line[examples]


@pytest.mark.parametrize("size", ["small", "full"])
def test_the_sentence_with_the_cells_as_the_sites(size):
    """The control: the sentence of the earlier lessons as the target, with the cells as
    the sites. The lesson has the 900,000 states of the earlier lessons, and no count."""
    cells, side = GRID[size]
    for line in read(f"sentence_{size}"):
        assert "count" not in line and "teacher_new" not in line
        assert (line["examples"], line["test_examples"]) == (900_000, 180_000)
        assert line["exact"] and line["trainings"] == 1 and line["tried"] == [{"wrong": 0}]
        assert line["hand"] is True and line["weights"] == cells * side * side
        assert line["sites"] == cells and all(line[key] == 0 for key in ZERO)


def test_the_script_of_before_gives_the_lines_of_before():
    """The script of `experiments/guess_inside` with the code of this experiment: each
    line is the line of the earlier log but for its seconds."""
    lines, old = read("before_small"), before("small")
    assert len(lines) == len(old) == 6
    for mine, other in zip(lines, old, strict=True):
        assert "count" not in mine and "sites" not in mine
        assert but(mine, "seconds") == but(other, "seconds")


@pytest.mark.parametrize("size", ["small", "full"])
def test_the_check_has_the_states_of_the_earlier_runs(size):
    """The teacher of a seed has the states of the check of `experiments/guess_inside`:
    the same numbers of them, for each run of the seed that has a check. The earlier
    runs, with the sentence and one site, are solved for each seed."""
    old = {line["seed"]: line for line in before(size)}
    assert sorted(old) == list(range(6))
    assert all(line["exact"] and line["hand"] is True for line in old.values())
    assert all(line["examples"] == 900_000 for line in old.values())
    checked = 0
    for kind in ("forced", "one", "sentence"):
        for line in read(f"{kind}_{size}"):
            if line["exact"]:
                checked += 1
                assert all(line[key] == old[line["seed"]][key] for key in TEACHER)
    assert checked >= 12
    fresh = [line[key] for line in read(f"fresh_{size}") for key in TEACHER]
    assert not set(fresh) & {line[key] for line in old.values() for key in TEACHER}


def flat_of(path):
    """A text as one line, with one space between two words."""
    return " ".join(path.read_text().split())


def number(count):
    """A number as the texts write it."""
    return f"{count:,}"


def span(counts):
    """One number, or the smallest and the largest of some numbers, as the texts write
    them."""
    low, high = min(counts), max(counts)
    return number(low) if low == high else f"{number(low)} to {number(high)}"


def teacher_of(lines):
    """The states of the teacher of some lines, of its lesson and of its test, and the
    number of them that are wrong."""
    wrong = sum(line[key] for line in lines for key in ZERO[2:])
    return wrong, sum(line[key] for line in lines for key in TEACHER)


TARGETS = {"forced": "count", "one": "count", "sentence": "sentence 1", "fresh": "count"}
HEADING = "## 4. The runs"
TABLE = (
    "| Log | Target | Sites | Size | Seeds | Solved | Trainings of a seed "
    "| States of a lesson | Hand-written table | Wrong for the teacher, solved seeds |"
)


def rows():
    """The rows of the table of the runs, from the logs."""
    made = []
    for name in RUNS:
        kind, size = name.split("_")
        if kind == "before":
            continue
        lines = read(name)
        solved = [line for line in lines if line["exact"]]
        (states,) = {line["examples"] for line in lines}
        check = "no seed solved"
        if solved:
            wrong, checked = teacher_of(solved)
            check = f"{wrong} of {number(checked)}"
        made.append(
            f"| `{name}` | {TARGETS[kind]} | {'one' if kind == 'one' else 'the cells'} "
            f"| {size} | {'100 to 105' if kind == 'fresh' else '0 to 5'} | {len(solved)} "
            f"| {span([line['trainings'] for line in lines])} | {number(states)} "
            f"| {sum(line['hand'] is True for line in lines)} of {len(lines)} | {check} |"
        )
    return made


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


def sentences_of_the_text():
    """The sentences of the text of the experiment that have numbers of the logs."""
    said = []
    with_sites = [line for name in RUNS if name.split("_")[0] in ("forced", "fresh")
                  for line in read(name)]
    first = sum(
        line["exact"] and line["trainings"] == 1 and line["hand"] is True for line in with_sites
    )
    wrong, states = teacher_of(with_sites)
    said.append(f"**Result: {first} of {len(with_sites)} runs.** For 12 seeds at each of two")
    said.append(f"the teacher finds {wrong} wrong of {number(states)} states of its own.")
    one = {size: sum(line["exact"] for line in read(f"one_{size}")) for size in GRID}
    said.append(
        f"as the target solves {one['small']} of 6 seeds at the small size and "
        f"{one['full']} of 6 at the full size."
    )
    for size, (cells, side) in GRID.items():
        said.append(f"{number(cells * 2**side)} states for {cells} cells")
    new = sum(sum(line["teacher_new"]) for line in with_sites)
    said.append(f"{number(new)} of the {number(states)} states of the runs with the cells")
    small = [line["count"]["answers"] for name in ("forced_small", "fresh_small")
             for line in read(name)]
    said.append(f"these are {span(small)} different answers of a seed")
    said.append(f"`logs/`: the {len(RUNS)} logs.")
    return said


def one_site():
    """The sentences of the text on the runs with one site: the seeds that are solved
    with the training that solved each, how the other trainings end, and the lines with
    a check of wrong whole numbers."""
    said = []
    for size, (cells, side) in GRID.items():
        lines = read(f"one_{size}")
        solved = [line for line in lines if line["exact"]]
        lost = [trial for line in lines for trial in line["tried"] if trial != {"wrong": 0}]
        stopped = sum("stopped" in trial for trial in lost)
        if solved:
            seeds = ", ".join(str(line["seed"]) for line in solved)
            trainings = ", ".join(str(line["trainings"]) for line in solved)
            said.append(f"At the {size} size, the seeds {seeds} are solved, in their trainings")
            said[-1] += f" {trainings}."
        else:
            said.append(f"At the {size} size no seed is solved.")
        if stopped == len(lost):
            said.append(f"Each of the {len(lost)} other trainings of the {size} size is stopped")
        else:
            said.append(f"{len(lost) - stopped} of the {len(lost)} trainings of the {size} size")
            said[-1] += f" end with whole numbers that are wrong in {cells * side} states of the"
            said[-1] += f" lesson, and the module stopped {stopped}."
        checked = [line for line in lines if not line["exact"] and "teacher_examples" in line]
        if checked:
            wrong, states = teacher_of(checked)
            said.append(f"{len(checked)} lines of the {size} size have one, and the teacher finds")
            said[-1] += f" {number(wrong)} of their {number(states)} states wrong."
    return said


def test_the_numbers_of_the_text():
    """The text of the experiment has the numbers of the logs: the table of its runs,
    under its heading and with its rows in the order of the script, and the numbers of
    its sentences."""
    text = (FOLDER / "README.md").read_text()
    flat = flat_of(FOLDER / "README.md")
    made = rows()
    assert len(made) == 8
    assert table_under(text, HEADING) == [TABLE, "|" + "---|" * 10, *made]
    for sentence in sentences_of_the_text():
        assert flat.count(sentence) == 1, sentence
    for sentence in one_site():
        assert flat.count(sentence) == 1, sentence
    # The weights of a training with the cells as the sites: one for each pair of digits.
    small, full = (side * side for _, side in GRID.values())
    text_of = f"one weight for each pair of digits: {small} at the small size and {full} at"
    assert f"{text_of} the full size." in flat
    assert f"and a training has {small} or {full} weights." in flat
    # The control with the sentence, and the same lesson with one site in the earlier log.
    control = [line for size in GRID for line in read(f"sentence_{size}")]
    first = sum(line["exact"] and line["trainings"] == 1 and line["hand"] for line in control)
    assert first == len(control)
    assert f"Each of the {first} runs is solved in its first training, with the" in flat
    earlier = span([line["trainings"] for line in before("full")])
    assert f"the same lesson took {earlier} trainings of a seed at the full size" in flat
    text_of = "`logs/before_small.log` is that script with the code of this experiment:"
    assert f"{text_of} 6 of 6 lines are the lines of the earlier log but for their seconds." in flat


def test_the_part_of_the_main_text():
    """The part of the main text on this experiment has the numbers of the logs."""
    flat = flat_of(REPO_DIR / "README.md")
    with_sites = [line for name in RUNS if name.split("_")[0] in ("forced", "fresh")
                  for line in read(name)]
    first = sum(
        line["exact"] and line["trainings"] == 1 and line["hand"] is True for line in with_sites
    )
    wrong, states = teacher_of(with_sites)
    text_of = f"{first} of {len(with_sites)} runs, 12 seeds at each of two sizes, give the"
    text_of = f"{text_of} hand-written table in the first training, and the teacher finds"
    assert f"{text_of} {wrong} wrong of {number(states)} states." in flat
    one = {size: sum(line["exact"] for line in read(f"one_{size}")) for size in GRID}
    text_of = f"the count solves {one['small']} of 6 seeds at the small size and"
    assert f"{text_of} {one['full']} of 6 at the full size." in flat
    names = [name for name in globals() if name.startswith("test_")]
    assert len(names) == 9
    assert "Nine tests read the logs or the text of `experiments/forced_count/`." in flat
