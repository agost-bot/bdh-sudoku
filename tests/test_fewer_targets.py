"""Tests of the experiment `experiments/fewer_targets`: the scripts, and the texts against
the logs of the runs."""

import dataclasses
import importlib.util
import json

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import inner, maze, maze_answers, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "fewer_targets"
SIZE = inner.SMALL_SIZES
FULL = shared.Sizes(3, **shared.BASE)


@pytest.fixture(scope="module")
def scripts():
    """The scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("readers", "steps"):
        path = FOLDER / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"fewer_targets_{name}", path)
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


@pytest.fixture(scope="module")
def model():
    """The small model with the net of the module, with the hand-written weights."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, inner.NET_FORM)


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def taught_groups():
    """Each group of neurons with a target of the chains of the model with the net."""
    return [
        (task, chain.name, name, target)
        for task, chains in inner.COST_CHAINS.items()
        for chain in chains
        for name in chain.taught
        for target in trained.block_of(task, name).targets
    ]


def test_the_readers_of_the_groups_with_a_target(scripts, model, monkeypatch, capsys):
    readers = scripts["readers"]
    head, *lines = run(readers, monkeypatch, capsys)
    assert head == f"small size, {model.count} neurons"
    *groups, last = [json.loads(line) for line in lines]
    assert last == {"groups": 17, "inner": 1, "names": ["sat.force"]}
    names = ["task", "chain", "block", "group", "neurons", "hand", "learned", "inner"]
    assert all(list(line) == names for line in groups)
    # Each group with a target of each chain, one time.
    expected = taught_groups()
    assert len(set(expected)) == len(expected) == 17
    assert [tuple(line[name] for name in names[:4]) for line in groups] == expected
    by_name = {f"{line['task']}.{line['group']}": line for line in groups}
    for name, line in by_name.items():
        assert line["neurons"] == np.asarray(model.groups[name]).size
        assert line["inner"] == (not line["hand"])
        assert all(way in ("input", "gate", "memory") for way, _ in line["hand"])
        assert all(way == "input" for way, _ in line["learned"])
    # The one group that no hand-written neuron reads: the learned block `writes` of SAT
    # reads it, and nothing else does.
    force = by_name["sat.force"]
    assert force["hand"] == [] and force["inner"]
    assert force["learned"] == [["input", "sat.false"], ["input", "sat.trail"]]
    group = np.asarray(model.groups["sat.force"]).ravel()
    out = np.isin(model.gx_source, group)
    targets, sources = trained.neurons(model, "sat", trained.block_of("sat", "writes"))
    assert out.any() and np.isin(model.gx_target[out], targets).all()
    assert np.isin(group, sources).all()
    for edges in (model.gy_value, model.gs_key, model.gs_value):
        assert not np.isin(edges, group).any()
    # A hand-written neuron reads each other group. By an input weight: the neurons of
    # the control read `can_move` of the maze.
    assert by_name["maze.can_move"]["hand"] == [
        ["input", "failed"],
        ["input", "pop"],
        ["input", "push"],
    ]
    # By a gate and by the memory of the synapses: `visit` of the maze.
    visit = by_name["maze.visit"]["hand"]
    assert ["gate", "maze.free"] in visit and ["memory", "synapses"] in visit
    # A group with a learned reader and a hand-written one needs its target too.
    naked = by_name["sudoku.naked"]
    assert naked["hand"] == [["input", "sudoku.answer"]] and not naked["inner"]
    assert naked["learned"] == [["input", "sudoku.elim"], ["input", "sudoku.trail"]]
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(readers, monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="The script has no argument `seeds`"):
        run(readers, monkeypatch, capsys, "seeds=3")
    with pytest.raises(SystemExit, match="The argument `size` is there twice"):
        run(readers, monkeypatch, capsys, "size=large", "size=small")


def test_a_new_reader_by_hand_ends_the_one_group(scripts, model):
    """The count follows the edges of the model: with one more edge from a neuron of
    `force` of SAT to a hand-written neuron, no group is left."""
    readers = scripts["readers"]
    lines = readers.readers(model)
    assert [line["group"] for line in lines if line["inner"]] == ["force"]
    force = int(np.asarray(model.groups["sat.force"]).ravel()[0])
    push = int(np.asarray(model.groups["push"]).ravel()[0])
    # An input weight, a gate, and a synapse of the memory: each one is a reader by hand.
    more = {
        "input": {"gx_source": force, "gx_target": push, "gx_weight": 1.0},
        "gate": {"gy_value": force, "gy_target": push, "gy_weight": 1.0},
        "memory": {"gs_key": force, "gs_value": push},
    }
    for way, edges in more.items():
        changed = dataclasses.replace(
            model, **{name: np.append(getattr(model, name), value) for name, value in edges.items()}
        )
        again = {f"{line['task']}.{line['group']}": line for line in readers.readers(changed)}
        assert not again["sat.force"]["inner"], way
        reader = "synapses" if way == "memory" else "push"
        assert again["sat.force"]["hand"] == [[way, reader]]
        assert not any(line["inner"] for line in again.values())
        # Each other line is as it was.
        for line in lines:
            name = f"{line['task']}.{line['group']}"
            assert name == "sat.force" or again[name] == line
    # An edge of a table of a chain is a learned reader, and no other edge is: an input
    # weight from `force` to a neuron of the block `pick`, which does not read `force`.
    pick = int(np.asarray(model.groups["sat.pick"]).ravel()[0])
    edges = {"gx_source": force, "gx_target": pick, "gx_weight": 1.0}
    changed = dataclasses.replace(
        model, **{name: np.append(getattr(model, name), value) for name, value in edges.items()}
    )
    again = {f"{line['task']}.{line['group']}": line for line in readers.readers(changed)}
    assert again["sat.force"]["hand"] == [["input", "sat.pick"]] and not again["sat.force"]["inner"]


def test_the_count_of_the_steps(scripts, monkeypatch, capsys):
    """The script of the count: how often the steps of the ways have the rule of the grid
    in common, with no teacher and no training."""
    steps = scripts["steps"]
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(trained, "maze_steps", no_teacher)
    monkeypatch.setattr(maze, "escape", no_teacher)
    monkeypatch.setattr(inner, "train", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    monkeypatch.setattr(inner, "_maze_roles", no_teacher)
    drawn, real = [], inner.maze_moves

    def spied(size, mazes, seed):
        drawn.append((size, mazes, seed))
        return real(size, mazes, seed)

    monkeypatch.setattr(inner, "maze_moves", spied)
    head, *lines = run(steps, monkeypatch, capsys, "counts=2,50,300", "draws=30")
    assert head == "small size, 3 rows, 4 columns, draws 30"
    assert drawn == [(SIZE, count, seed) for count in (2, 50, 300) for seed in range(30)]
    lines = [json.loads(line) for line in lines]
    kinds = ["rule", "no_links", "strays", "other"]
    names = ["mazes", "draws", *kinds, "needs_most", "needs_grid", "seconds"]
    assert all(list(line) == names for line in lines)
    assert [line["mazes"] for line in lines] == [2, 50, 300]
    for line in lines:
        assert line["draws"] == 30 == sum(line[kind] for kind in kinds)
        assert line["needs_grid"] == 12 <= line["needs_most"]
    # With 2 mazes the ways are too few. With 50, some lessons have each link and a step
    # of the test that strays. With 300, each lesson has the rule of the grid.
    assert lines[0]["rule"] == 0 and lines[0]["no_links"] > 20 and lines[0]["needs_most"] > 50
    assert min(lines[1][kind] for kind in ("rule", "no_links", "strays")) >= 1
    assert lines[2] == lines[2] | {"rule": 30, "no_links": 0, "strays": 0, "other": 0}
    assert lines[2]["needs_most"] == 12 < lines[1]["needs_most"] < lines[0]["needs_most"]
    # Each count is the count of the lessons of its kind.
    grid = maze_answers.known_moves(3, 4)
    for line in lines:
        counts, most = dict.fromkeys(kinds, 0), 0
        for seed in range(30):
            quiz, ways = maze_answers.planted(line["mazes"], SIZE, seed)
            found = maze_answers.moves(quiz, ways)
            most = max(most, int(found["always"]["here"].sum() + found["always"]["free"].sum()))
            others = maze_answers.planted(max(1, line["mazes"] // 5), SIZE, seed + 5)
            if maze_answers.misfits(others[1], maze_answers.links(ways, 12)):
                counts["no_links"] += 1
            elif maze_answers.misfit_steps(*others, found):
                counts["strays"] += 1
            else:
                counts["rule" if maze_answers.same_moves(found, grid) else "other"] += 1
        assert {kind: line[kind] for kind in kinds} == counts
        assert line["needs_most"] == most
    # The defaults, and the full size.
    monkeypatch.setattr(inner, "maze_moves", lambda size, mazes, seed: real(SIZE, 300, seed))
    head, *lines = run(steps, monkeypatch, capsys, "draws=1")
    assert [json.loads(line)["mazes"] for line in lines] == [250, 500, 1000, 2000]
    head, *lines = run(steps, monkeypatch, capsys, "size=full", "counts=3", "draws=2")
    assert head == "full size, 16 rows, 16 columns, draws 2"
    assert json.loads(lines[0])["needs_grid"] == 256
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(steps, monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="The script has no argument `seeds`"):
        run(steps, monkeypatch, capsys, "seeds=3")
    # An argument that is there twice is an error: the first one would have no effect.
    with pytest.raises(SystemExit, match="The argument `draws` is there twice"):
        run(steps, monkeypatch, capsys, "draws=0", "counts=5", "draws=2")
    for name in ("counts", "draws"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
            run(steps, monkeypatch, capsys, f"{name}=0")


WAYS = REPO_DIR / "experiments" / "maze_ways"
TRAININGS = ("train_small", "train_full", "fresh_small", "fresh_full")
COUNTS = {"small": "5,10,20,50,100,300,2000", "full": "100,250,500,1000,2000,4000"}
START = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python "
TASKS = {"sudoku": "Sudoku", "maze": "maze", "sat": "SAT"}


def read(folder, name):
    """Return the command of a log, its first line of text, and its other lines as facts."""
    command, head, *lines = (folder / "logs" / f"{name}.log").read_text().splitlines()
    return command, head, [json.loads(line) for line in lines]


def plain(value):
    """Return a line of a log without its seconds."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items() if "seconds" not in key}
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value


def table_after(rows, start):
    """Return the lines of the first table after the line that starts with `start`,
    without its two lines of heads. There is one such line."""
    (place,) = [number for number, row in enumerate(rows) if row.startswith(start)]
    first = next(number for number in range(place, len(rows)) if rows[number].startswith("|"))
    assert not [row for row in rows[place + 1 : first] if row.startswith("#")]
    last = first
    while last < len(rows) and rows[last].startswith("|"):
        last += 1
    return rows[first + 2 : last]


def test_the_logs_of_the_trainings_are_those_of_the_maze():
    """The four logs of the trainings: each line is the line of the log of
    `experiments/maze_ways` but for its seconds, and each chain is solved."""
    whole = 0
    for name in TRAININGS:
        command, head, lines = read(FOLDER, name)
        old_command, old_head, old = read(WAYS, name)
        assert command == old_command.replace("python train.py", "python ../maze_ways/train.py")
        assert command != old_command and head == old_head
        assert len(lines) == len(old) == 1 + 6 * 3
        for new, before in zip(lines, old, strict=True):
            assert "seconds" in new and plain(new) == plain(before)
        chains = [line for line in lines if "chain" in line]
        assert len(chains) == 12 and all(line["exact"] for line in chains)
        whole += len(lines)
    assert whole == 76
    text = " ".join((FOLDER / "README.md").read_text().split())
    assert f"and each of the {whole} lines is the line of the log there but for its seconds" in text
    assert f"Each of the {whole} lines is the line of the log there but for its seconds." in text
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    assert f"each of the {whole} lines is the line there but for its seconds." in main


def test_the_texts_of_the_experiment_and_the_logs():
    """The numbers of `README.md` of the experiment, and of the part of the main README, are
    those of the logs."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    rows = text.splitlines()
    # Each log is a run of `runs.sh`, with its command.
    runs_text = " ".join((FOLDER / "runs.sh").read_text().replace("\\\n", " ").split())
    names = ("readers_small", "readers_full", "steps_small", "steps_full", *TRAININGS)
    for name in names:
        command = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0]
        assert command.startswith(START)
        assert f"./run.sh {name} {command[len(START):]}" in runs_text
        assert f"`logs/{name}.log`" in flat
    assert runs_text.count("./run.sh ") == len(names) == 8

    # The count of the readers: the groups are the same at both sizes.
    groups, neurons = {}, {}
    for size in ("small", "full"):
        command, head, lines = read(FOLDER, f"readers_{size}")
        assert command == f"{START}readers.py size={size}"
        *groups[size], last = lines
        assert last == {"groups": 17, "inner": 1, "names": ["sat.force"]}
        neurons[size] = int(head.split(", ")[1].split()[0])
        assert head == f"{size} size, {neurons[size]} neurons"
    assert len(groups["small"]) == 17
    by_hand = [line for line in groups["small"] if line["hand"]]
    assert len(by_hand) == 16
    (alone,) = [line for line in groups["small"] if not line["hand"]]
    assert (alone["task"], alone["chain"], alone["group"]) == ("sat", "values", "force")
    assert [name.split(".")[-1] for _, name in alone["learned"]] == ["false", "trail"]
    sizes = f"{neurons['small']:,} neurons at the small size and {neurons['full']:,} at the full"
    assert f"The model has {sizes} size." in flat
    expected = []
    for one, other in zip(groups["small"], groups["full"], strict=True):
        assert plain({**one, "neurons": 0}) == plain({**other, "neurons": 0})
        hand = {}
        for way, name in one["hand"]:
            hand.setdefault(name, []).append(way)
        hand_text = ", ".join(
            "the memory of the synapses"
            if name == "synapses"
            else f"`{name.split('.')[-1]}` ({', '.join(ways)})"
            for name, ways in hand.items()
        )
        learned = ", ".join(f"`{name.split('.')[-1]}`" for _, name in one["learned"])
        expected.append(
            f"| {TASKS[one['task']]} | `{one['chain']}` | `{one['group']}` | "
            f"{one['neurons']:,} and {other['neurons']:,} | {hand_text or 'none'} | "
            f"{learned or 'none'} |"
        )
    assert table_after(rows, "readers are the same at both sizes") == expected
    assert "17 groups of neurons have a target in the chains of the model. A hand-written" in flat
    assert "A hand-written neuron reads 16 of them: these groups need their target" in flat
    assert "would end one target of 17, and the rule of this target would stay" in flat
    assert "**It ends one target of 17.** Each other group keeps its target." in flat
    assert "They read 16 of the 17 groups with a target" in flat
    text_of = "17 groups of neurons have a target in its chains, and a hand-written neuron reads 16"
    assert f"{text_of} of them" in main
    assert "`force` of the formulas, would end one target of 17" in main

    # The count of the steps, next to the count of the links of `experiments/maze_ways`.
    steps = {}
    heads = {
        "small": "The small size, 3 rows and 4 columns (`logs/steps_small.log`):",
        "full": "The full size, 16 rows and 16 columns (`logs/steps_full.log`):",
    }
    for size, numbers in COUNTS.items():
        command, head, lines = read(FOLDER, f"steps_{size}")
        assert command == f"{START}steps.py size={size} counts={numbers} draws=40"
        old_command, old_head, links = read(WAYS, f"links_{size}")
        assert old_command == f"{START}links.py size={size} counts={numbers} draws=40"
        assert head == old_head
        expected = []
        for line, link in zip(lines, links, strict=True):
            assert line["mazes"] == link["mazes"] and line["draws"] == link["draws"] == 40
            kinds = [line[kind] for kind in ("rule", "no_links", "strays", "other")]
            assert sum(kinds) == 40
            # The check of the links is the same check: the same lessons fail it.
            assert line["no_links"] == link["misfits"] and line["rule"] <= link["known"]
            expected.append(
                f"| {line['mazes']:,} | {line['rule']} of 40 | {line['no_links']} | "
                f"{line['strays']} | {line['other']} | {line['needs_most']:,} | "
                f"{link['known']} of 40 |"
            )
        assert rows.count(heads[size]) == 1 and table_after(rows, heads[size]) == expected
        steps[size] = (lines, links)
    enough = {}
    for size, (lines, _) in steps.items():
        fine = [line["mazes"] for line in lines if line["rule"] == 40]
        assert all(line["rule"] == 40 for line in lines if line["mazes"] >= fine[0])
        enough[size] = fine[0]
        (lesson,) = [line for line in lines if line["mazes"] == 2000]
        assert lesson["rule"] == 40 and lesson["needs_most"] == lesson["needs_grid"]
    assert enough == {"small": 300, "full": 1000}
    text_of = f"From {enough['small']:,} mazes at the small size and from {enough['full']:,} at the"
    assert f"{text_of} full size, each of 40 draws gives the rule of the grid and nothing" in flat
    assert "each of 40 draws at each size gives these two things and nothing more." in flat
    assert "each of 40 draws at each size gives two things and nothing more" in main
    fifty = steps["small"][0][3]
    assert fifty["mazes"] == 50 and steps["small"][1][3]["known"] == 30
    text_of = "With 50 mazes at the small size, 30 of 40 draws give each link, and"
    assert f"{text_of} {fifty['rule']} give the whole rule." in flat
    # The lessons that pass both checks with a wrong rule.
    passed = {
        size: {line["mazes"]: line["other"] for line in lines if line["other"]}
        for size, (lines, _) in steps.items()
    }
    assert passed == {"small": {5: 1, 10: 2, 20: 4, 50: 5}, "full": {500: 3}}
    most = max(count for found in passed.values() for count in found.values())
    assert most == passed["small"][50] == 5
    text_of = f"up to {most} of 40 lessons pass with a wrong rule: with 50 mazes or fewer at the"
    assert f"{text_of} small size, and with 500 at the full size. None passed with the" in flat
    assert f"With few mazes, up to {most} of 40 lessons passed both checks with other" in flat
    text_of = f"up to {most} of 40 passed it, with 50 mazes at the small size, and none with the"
    assert f"{text_of} 2,000 mazes of a lesson." in main

    # The example of the text is the one of `tests/test_maze_answers.py`.
    grid = [[3, 1, 0, 1], [0, 0, 2, 0], [0, 0, 1, 0]]
    for line in grid:
        assert "    " + " ".join(".#SG"[token] for token in line) in rows
    given, chosen = maze_answers.steps(np.array([grid]), [[6, 5, 4, 0]])
    assert chosen.tolist() == [5, 4, 0] and np.flatnonzero(given["here"][0]).tolist() == [6]
    assert np.flatnonzero(given["free"][0]).tolist() == [0, 2, 4, 5, 7, 8, 9, 11]
    assert "One way is 6, 5, 4, 0. Its first step enters the cell 5: the search is in the" in flat
    assert "cell 6, and the cells 0, 2, 4, 5, 7, 8, 9 and 11 are free." in flat
    near = np.flatnonzero(maze_answers.known_links(3, 4)[:, 5]).tolist()
    assert near == [1, 4, 6, 9]
    assert "was never in a cell other than 1, 4, 6 and 9: the four neighbors of the cell 5" in flat
    # No line of the text is longer than 100 characters, but a line of a table.
    assert not [row for row in rows if len(row) > 100 and not row.startswith("|")]
