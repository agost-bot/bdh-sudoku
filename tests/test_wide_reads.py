"""Tests of the rule that gives what a block reads (`inner.given_groups`,
`inner.wide_blocks`) and of the script of `experiments/wide_reads`."""

import dataclasses
import importlib.util
import json
import types

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import inner, maze, maze_answers, sat_answers, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "wide_reads"
SIZE = inner.SMALL_SIZES
SUDOKU = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
# The chains of each task that train from answers.
CHAINS = {
    "sat": inner.ANSWER_FORMULAS,
    "maze": inner.ANSWER_MAZE,
    "sudoku": (inner.RULED_WRITES, SUDOKU["conflict"], inner.PLACE_NAKED),
}
# What the rule gives, written out: the given groups of each task, and the groups more of
# each block.
GIVEN = {
    "sat": ("alive", "tight", "force", "decide", "undecide", "pick"),
    "maze": ("here", "free", "arrive"),
    "sudoku": ("cand", "naked", "recall", "decide"),
}
MORE = {
    "sat": {
        "free": ("tight", "decide", "undecide"),
        "force": ("alive", "tight", "decide", "undecide"),
        "pick": ("alive", "tight", "decide", "undecide"),
        "empty": ("alive", "force", "decide", "undecide", "pick"),
        "sound": ("alive", "tight", "force", "decide", "undecide", "pick"),
        "writes": ("alive", "tight", "pick"),
        "can_branch": ("alive", "tight", "force", "decide", "undecide"),
    },
    "maze": {
        "option": ("arrive",),
        "move": ("here", "free", "arrive"),
        "can_move": ("here", "free", "arrive"),
        "enters": ("here", "free", "arrive"),
        "arrived": ("here", "free"),
    },
    "sudoku": {
        "hidden": ("naked", "recall", "decide"),
        # Without `cand`: the hand-written model has weights from it to these neurons.
        "writes": (),
        "empty_cell": ("naked", "recall", "decide"),
        "no_place": ("naked", "recall", "decide"),
        "sound": ("cand", "naked", "recall", "decide"),
        "naked": ("recall", "decide"),
    },
}


@pytest.fixture(scope="module")
def models():
    """The hand-written models of the small sizes: with the net of the module, and for
    Sudoku with 8 spare units, as in the runs of the removal from the count."""
    sizes = (SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)
    net = shared.build(*sizes, inner.NET_FORM)
    return {"sat": net, "maze": net, "sudoku": shared.build(*sizes, pool=8)}


@pytest.fixture(scope="module")
def script():
    """The script `train.py` of the experiment as a module."""
    spec = importlib.util.spec_from_file_location("wide_reads_train", FOLDER / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def names_of(chain):
    """The blocks of a chain: the inner ones, then those with a target."""
    return (*chain.inner, *chain.taught)


@pytest.mark.parametrize("task", ["sat", "maze", "sudoku"])
def test_the_given_groups_of_a_task(task, models):
    """A given group is a source of a block of a chain that no inner block of the same
    chain makes. The target of one chain can be a given group of another one."""
    given = inner.given_groups(task, CHAINS[task])
    assert given == GIVEN[task]
    assert all(f"{task}.{name}" in models[task].groups for name in given)
    by_name = {block.name: block for block in trained.BLOCKS[task]}
    for chain in CHAINS[task]:
        made = {name for one in chain.inner for name in by_name[one].targets}
        for name in names_of(chain):
            assert set(by_name[name].sources) <= set(given) | made
        # The groups of one chain alone are among those of each chain together.
        assert set(inner.given_groups(task, (chain,))) <= set(given)
    assert inner.given_groups(task, ()) == ()
    # `force` and `pick` of the formulas: targets of the chain `values`, and given groups
    # of the chains `writes` and `can_branch`.
    if task == "sat":
        values = by_name["force"].targets + by_name["pick"].targets
        assert values == ("force", "pick") and set(values) <= set(given)
        assert "free" not in given
    # `can_move` and `arrived` of the maze: targets that no list names as a source. A lesson
    # has values for them, and they are no given groups.
    if task == "maze":
        targets = by_name["can_move"].targets + by_name["arrived"].targets
        assert targets == ("can_move", "arrived") and not set(targets) & set(given)
        assert not any(set(targets) & set(block.sources) for block in by_name.values())


@pytest.mark.parametrize("task", ["sat", "maze", "sudoku"])
def test_what_each_block_reads_by_the_rule(task, models):
    """Each block of the chains reads its own sources first, and then each given group
    that is no target of a block of its own chain. Nothing else of a block changes, and
    the table of the module stays."""
    before = tuple(trained.BLOCKS[task])
    blocks, more = inner.wide_blocks(models[task], task, CHAINS[task])
    assert more == MORE[task] and tuple(trained.BLOCKS[task]) == before
    # The chains can come from something that gives them one time only.
    assert inner.wide_blocks(models[task], task, iter(CHAINS[task])) == (blocks, more)
    assert inner.given_groups(task, iter(CHAINS[task])) == GIVEN[task]
    assert [block.name for block in blocks] == [block.name for block in before]
    given = inner.given_groups(task, CHAINS[task])
    by_name = {block.name: block for block in before}
    in_chains = [name for chain in CHAINS[task] for name in names_of(chain)]
    assert sorted(more) == sorted(in_chains) and len(set(in_chains)) == len(in_chains)
    for wide, own in zip(blocks, before, strict=True):
        assert dataclasses.replace(wide, sources=own.sources) == own
        assert wide.sources == own.sources + more.get(own.name, ())
        assert len(set(wide.sources)) == len(wide.sources)
        if own.name not in more:
            assert wide == own
    left_out = []
    for chain in CHAINS[task]:
        targets = {name for one in names_of(chain) for name in by_name[one].targets}
        for name in names_of(chain):
            rule = tuple(
                g for g in given if g not in by_name[name].sources and g not in targets
            )
            left_out += [(name, group) for group in rule if group not in more[name]]
            assert tuple(group for group in rule if group in more[name]) == more[name]
    # One group of one block is left out, in the three tasks: see the next test.
    assert left_out == ([("writes", "cand")] if task == "sudoku" else [])


def test_a_group_with_hand_written_weights_to_a_block_is_no_group_more(models):
    """The hand-written model of Sudoku has weights from the candidates to the neurons of
    the block `writes`. They are no part of the block: a training leaves them, and a
    learned table of a block that reads the candidates would take their place."""
    model = models["sudoku"]
    block = trained.block_of("sudoku", "writes")
    assert "cand" not in block.sources and trained.other_inputs(model, "sudoku", block) >= 128
    wide = dataclasses.replace(block, sources=(*block.sources, "cand"))
    table = trained.hand(model, "sudoku", wide)
    sizes = inner.sizes_of(model, "sudoku")
    own = sum(sizes[name] for name in block.sources)
    assert int(np.count_nonzero(table[:, own : own + sizes["cand"]])) == 128
    assert np.array_equal(table[:, :own], trained.hand(model, "sudoku", block)[:, :own])
    # The model with the table of the wide block, and no weight from the candidates: the
    # 128 hand-written weights are gone.
    gone = np.array(table)
    gone[:, own : own + sizes["cand"]] = 0
    blocks = tuple(wide if one.name == "writes" else one for one in trained.BLOCKS["sudoku"])
    kept = trained.BLOCKS
    try:
        trained.BLOCKS = dict(kept) | {"sudoku": blocks}
        wired = trained.wire(model, {("sudoku", "writes"): gone})
        same = trained.wire(model, {("sudoku", "writes"): table})
    finally:
        trained.BLOCKS = kept
    assert len(model.gx_weight) - len(wired.gx_weight) == 128
    assert len(same.gx_weight) == len(model.gx_weight)


def test_the_way_that_the_moves_of_a_run_make(script):
    """A move adds a cell, and a move back leaves the last cell. Each other list of moves
    makes no way. A move into a wall or by a step that is no link makes no way, also if
    the run takes the move back."""
    cells = 10
    open_links = np.ones((cells, cells), dtype=bool)

    def way_of(events, start, walls=(), links=open_links):
        return script.way_of(events, start, np.isin(np.arange(cells), walls), links)

    assert way_of([], 3) == [3]
    assert way_of([("move", 4), ("move", 5)], 3) == [3, 4, 5]
    assert way_of([("move", 4), ("back", 4), ("move", 7)], 3) == [3, 7]
    assert way_of([("move", 4), ("move", 5), ("back", 5), ("back", 4)], 3) == [3]
    # A cell two times, a move back from a cell that is not the last one, a move back
    # from the start, and an error of the run.
    assert way_of([("move", 4), ("move", 3)], 3) is None
    assert way_of([("move", 4), ("move", 4)], 3) is None
    assert way_of([("move", 4), ("move", 5), ("back", 4)], 3) is None
    assert way_of([("back", 3)], 3) is None
    assert way_of([("move", 4), ("error", 9)], 3) is None
    assert way_of([("error", 0), ("move", 4)], 3) is None
    # A cell that the run left can be in the way again.
    assert way_of([("move", 4), ("back", 4), ("move", 4)], 3) == [3, 4]
    # A wall: in the way, and in a move that the run takes back. Another wall is no error.
    assert way_of([("move", 4), ("move", 5)], 3, walls=[5]) is None
    assert way_of([("move", 4), ("back", 4), ("move", 7)], 3, walls=[4]) is None
    assert way_of([("move", 4), ("back", 4), ("move", 7)], 3, walls=[5, 8]) == [3, 7]
    # A step that is no link: in the way, and in a move that the run takes back. A link
    # has a direction, and a move back needs no link.
    links = maze_answers.links([[3, 4, 5], [3, 7]], cells)
    assert way_of([("move", 4), ("move", 5)], 3, links=links) == [3, 4, 5]
    assert way_of([("move", 4), ("back", 4), ("move", 7)], 3, links=links) == [3, 7]
    assert way_of([("move", 7), ("move", 4)], 3, links=links) is None
    assert way_of([("move", 5), ("back", 5), ("move", 7)], 3, links=links) is None
    assert way_of([("move", 4), ("move", 5)], 3, links=links.T) is None


@pytest.mark.parametrize("task", ["sat", "maze"])
def test_each_run_of_the_hand_written_model_is_good(task, script, models):
    """The problems of the acceptance have an answer each, and the hand-written model
    finds one in each of them: an acceptance that it failed would reject right trainings.
    The problems of two seeds are not the same ones."""
    model = models[task]
    assert script.problems_of(task, SIZE, 40, 2000, 3)(model, 2) == 40
    assert script.problems_of(task, SIZE, 25, 2000, 4)(model, 2) == 25
    assert script.ACCEPT == 500_000 and script.STRIDE == 10_000
    if task == "maze":
        # The links are those of the ways of the made-up mazes. With few mazes, some
        # steps of the grid are in no way, and a right run with such a step is not good.
        assert script.problems_of(task, SIZE, 25, 10, 4)(model, 2) < 25


def test_the_problems_of_the_acceptance_have_a_seed_of_their_own(script, monkeypatch):
    """The problems of the acceptance of the seed s have the seed 500000 + s. The next test
    has the seeds of the problems of a lesson."""
    seen = []

    def formulas(count, size, seed):
        seen.append(("sat", count, size, seed))
        return [[[1]]] * count, None

    def mazes(count, size, seed):
        seen.append(("maze", count, size, seed))
        return np.zeros((count, size.rows, size.columns), dtype=np.uint8), [[0, 1]] * count

    monkeypatch.setattr(sat_answers, "planted", formulas)
    monkeypatch.setattr(maze_answers, "planted", mazes)
    for task, count, lesson in (("sat", 7, 50), ("maze", 7, 50), ("maze", 70, 50)):
        script.problems_of(task, SIZE, count, lesson, 4)
    assert seen == [
        ("sat", 7, SIZE, 500_004),
        # The mazes of the links: those of a lesson, or those of the runs if they are more.
        ("maze", 50, SIZE, 500_004),
        ("maze", 70, SIZE, 500_004),
    ]
    drawn = inner.PROBLEMS["sat"]
    seen.clear()
    drawn.draw(3, SIZE, 11), drawn.fresh(3, SIZE, 11)
    assert [seed for *_, seed in seen] == [11, 16]


def test_the_test_mazes_of_a_seed_are_lesson_mazes_of_the_seed_5_higher():
    """The test of a lesson has the problems of the seed u + 5, a fifth as many as the
    lesson. For the maze, these are the first lesson mazes of the training with the seed
    5 higher, with their ways. For the formulas they are another list of formulas."""
    place, mazes = trained.TASKS.index("maze"), inner.PROBLEMS["maze"]
    for low in (30, 35, 40):
        grids, ways = mazes.fresh(400, SIZE, low + 10 * place)
        lesson, lesson_ways = mazes.draw(2000, SIZE, low + 5 + 10 * place)
        assert np.array_equal(np.asarray(grids), np.asarray(lesson)[:400])
        assert len(ways) == 400 and len(lesson_ways) == 2000
        assert all(np.array_equal(one, other) for one, other in zip(ways, lesson_ways))
        # The lesson of the same seed is another draw.
        own = mazes.draw(2000, SIZE, low + 10 * place)[0]
        assert not np.array_equal(np.asarray(grids), np.asarray(own)[:400])
    place, formulas = trained.TASKS.index("sat"), inner.PROBLEMS["sat"]
    for low in (30, 35, 40):
        test = [_clauses(one) for one in formulas.fresh(400, SIZE, low + 10 * place)[0]]
        lesson = formulas.draw(2000, SIZE, low + 5 + 10 * place)[0]
        assert len(test) == 400 and len(lesson) == 2000
        assert test != [_clauses(one) for one in lesson[:400]]


def _clauses(formula):
    """Return a formula as a tuple of tuples of whole numbers."""
    return tuple(tuple(int(literal) for literal in clause) for clause in formula)


@pytest.mark.parametrize("task", ["sat", "maze"])
def test_no_lesson_has_the_seed_of_an_acceptance(task, script, models, monkeypatch):
    """The lesson of a training with the seed t has the problems of the seeds u and u + 5,
    where u is t + 10 n and n is the place of the task in `trained.TASKS`. For the largest
    t that the arguments of the script allow, u + 5 is under the seeds of the acceptance.
    The training is that of the module: it ends here when it asks for its second set."""
    module = {"sat": sat_answers, "maze": maze_answers}[task]
    planted, seen, counts = module.planted, [], []

    class Seen(Exception):
        pass

    def recorded(count, size, seed):
        seen.append(seed)
        counts.append(count)
        if len(seen) == 2:
            raise Seen
        return planted(count, size, seed)

    monkeypatch.setattr(module, "planted", recorded)
    # The largest seed and the largest number of trainings that the script takes.
    most_seed, most_tries = script.STRIDE - 1, script.ACCEPT // script.STRIDE - 1
    assert (most_seed, most_tries) == (9_999, 49)
    most = most_seed + script.STRIDE * (most_tries - 1)
    states = {"random": 50, "few": 50 if task == "sat" else 0}
    with pytest.raises(Seen):
        inner.train(
            SIZE, models[task], (task,), {task: CHAINS[task]}, searches=200, seed=most,
            device="cpu", **states,
        )  # fmt: skip
    place = trained.TASKS.index(task)
    assert place > 0 and seen == [most + 10 * place, most + 10 * place + 5]
    assert seen[1] < script.ACCEPT <= seen[1] + script.STRIDE
    # The second set is that of the test of the lesson: a fifth as many problems.
    assert counts == [200, 40]
    # The same for the task with the last place, which has the largest seeds.
    assert most + 10 * (len(trained.TASKS) - 1) + 5 < script.ACCEPT


def test_the_good_runs_on_formulas(script, models, monkeypatch):
    """A run is good if it stops with a value for each variable, and if the values make
    each clause true."""
    formulas = [[[1, 2], [-1, 2]]] * 6
    values = np.zeros((6, SIZE.variables), dtype=bool)
    values[:, 1] = True
    # The second run has values that leave a clause false.
    values[1, 1] = False
    result = types.SimpleNamespace(
        values=values,
        rounds=np.array([9, 9, -1, 9, 9, 9]),
        done=np.array([True, True, True, True, False, True]),
        failed=np.array([False, False, False, True, True, False]),
        complete=np.array([True, True, True, True, False, False]),
        silent=np.array([False, False, False, False, True, False]),
    )
    seen = []

    def answer(fast, some, max_rounds, threads):
        seen.append((fast.model, some, max_rounds, threads))
        return result

    monkeypatch.setattr(shared, "answer", answer)
    # Good, a false clause, no stop, `failed` with `done`, no answer, and an answer with
    # no value for a variable.
    assert script.good_formulas(models["sat"], formulas, 3) == 1
    assert seen == [(models["sat"], formulas, shared.ROUNDS, 3)]
    result.values[1, 1] = True
    assert script.good_formulas(models["sat"], formulas, 3) == 2


def test_the_good_runs_in_mazes(script, models, monkeypatch):
    """A run is good if it stops with `done` and without `failed`, and if its moves make
    a way from the start to the goal with no wall, whose steps are links, and whose cells
    are the cells that the model marks. A move that the run takes back is a move too: it
    goes to no wall, and by a link. Each case but the first two lacks one of these."""
    assert (SIZE.rows, SIZE.columns) == (3, 4)
    grid = np.full((3, 4), maze.WALL, dtype=np.uint8)
    grid[0, :3] = maze.START, maze.FREE, maze.GOAL
    grid[1, 1] = maze.FREE
    cells = grid.size
    # The links of three made-up ways. The last one goes through the wall of the cell 4.
    linked = maze_answers.links([[0, 1, 2], [1, 5, 1], [0, 4, 5]], cells)
    way = [("move", 1), ("move", 2)]
    back = [("move", 1), ("move", 5), ("back", 5), ("move", 2)]
    wall = [("move", 4), ("move", 5), ("move", 1), ("move", 2)]
    # Moves that the run takes back: into the wall of the cell 4, by a link, and to the
    # cell 5, which is no wall, by a step that is no link.
    wall_back = [("move", 4), ("back", 4), ("move", 1), ("move", 2)]
    step_back = [("move", 5), ("back", 5), ("move", 1), ("move", 2)]
    # Each case: the moves, the cells that the model marks, `done` and `failed`, and if
    # the run is good. The run of the case k stops in the round 30 + k: the third case
    # has no stop.
    cases = [
        (way, [0, 1, 2], True, False, True),
        (back, [0, 1, 2], True, False, True),
        (way, [0, 1, 2], True, False, False),
        (way, [0, 1, 2], False, False, False),
        (way, [0, 1, 2], True, True, False),
        # The way ends before the goal, and the moves make no way.
        ([("move", 1)], [0, 1], True, False, False),
        ([("move", 1), ("back", 2)], [0, 1], True, False, False),
        # A wall in the way, and a step that is no link: from the start to the goal.
        (wall, [0, 4, 5, 1, 2], True, False, False),
        ([("move", 2)], [0, 2], True, False, False),
        # The model marks one cell more, and one cell less.
        (way, [0, 1, 2, 5], True, False, False),
        (way, [0, 2], True, False, False),
        # A wall and a step that is no link, in a move that the run takes back.
        (wall_back, [0, 1, 2], True, False, False),
        (step_back, [0, 1, 2], True, False, False),
    ]
    assert linked[0, 4] and grid.ravel()[4] == maze.WALL
    assert not linked[0, 5] and grid.ravel()[5] == maze.FREE
    rounds = np.array([-1 if number == 2 else 30 + number for number in range(len(cases))])
    marks = np.zeros((len(cases), cells), dtype=bool)
    for number, case in enumerate(cases):
        marks[number, case[1]] = True
    grids = np.stack([grid] * len(cases))
    result = types.SimpleNamespace(
        path=marks,
        rounds=rounds,
        done=np.array([case[2] for case in cases]),
        failed=np.array([case[3] for case in cases]),
    )
    asked = []

    def walk(fast, some, max_rounds, threads):
        assert some is grids and (max_rounds, threads) == (shared.ROUNDS, 2)
        return result

    def events_of(fast, one, stopped):
        asked.append(stopped)
        return cases[int(np.flatnonzero(rounds == stopped)[0])][0]

    monkeypatch.setattr(shared, "walk", walk)
    monkeypatch.setattr(shared, "maze_events", events_of)
    assert script.good_mazes(models["maze"], grids, linked, 2) == 2
    assert sum(case[4] for case in cases) == 2
    # The function reads the moves of the runs that stop with `done` and without `failed`.
    assert asked == [30, 31, 35, 36, 37, 38, 39, 40, 41, 42]
    # Each case alone, and the two cases of the links with other links.
    for number, case in enumerate(cases):
        one = types.SimpleNamespace(
            path=marks[[number]],
            rounds=rounds[[number]],
            done=result.done[[number]],
            failed=result.failed[[number]],
        )
        monkeypatch.setattr(shared, "walk", lambda fast, some, max_rounds, threads, one=one: one)
        assert script.good_mazes(models["maze"], grids[:1], linked, 2) == case[4], number
        if number in (0, 8):
            other = maze_answers.links([[0, 2]], cells)
            assert script.good_mazes(models["maze"], grids[:1], other, 2) == (number == 8)
        if number == 12:
            # With the link from the start to the cell 5, the run is good.
            other = maze_answers.links([[0, 1, 2], [0, 5]], cells)
            assert script.good_mazes(models["maze"], grids[:1], other, 2) == 1


def test_the_comparison_of_a_task(script):
    """The comparison of the maze gets the kind of the model: the program has the order
    of the directions of this kind. That of the formulas has no kind."""
    seen = []
    module = types.SimpleNamespace(compare=lambda *given: seen.append(given) or "counts")
    assert script.compare_of("sat", module, 5, 3)("a model", "learned") == "counts"
    assert script.compare_of("maze", module, 6, 4)("a model", "learned") == "counts"
    assert script.compare_of("maze", module, 6, 4)("a model", "hand") == "counts"
    assert seen == [("a model", 5, 3), ("a model", 6, 4, "learned"), ("a model", 6, 4, "hand")]


# The model with the learned tables of a made-up training.
WIRED = types.SimpleNamespace(name="the model with the learned tables")


def facts_of(chains, solved=True):
    """The facts of a training that is made up, for each chain."""
    facts = []
    for chain in chains:
        fact = {"chain": chain.name, "method": "shared", "source": "answers"}
        fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5}
        fact |= {"exact": solved or chain.name != chains[0].name}
        fact |= {"answers": {"causes": 5, "links": 34, "known": True}}
        fact |= {"tried": [{"seed": 0, "fits": True, "wrong": 0}]}
        facts.append(fact)
    return facts


@pytest.mark.parametrize("task", ["sat", "maze"])
def test_the_lines_of_the_script(task, script, models, monkeypatch, capsys):
    """Trainings that are made up: the seeds of the trainings of a seed, the blocks that
    a training has, the acceptance, and the lines."""
    model, chains = models[task], CHAINS[task]
    key = {"sat": "formulas", "maze": "mazes"}[task]
    own = tuple(trained.BLOCKS[task])
    wide, more = inner.wide_blocks(model, task, chains)
    calls, counted, asked = [], [], {"compare": 5}
    # The good runs of each count: the hand-written model of a seed, then its trainings.
    goods = {5: [9, 7, 9], 6: [9, 9], 7: [9, 0, 8]}

    def made_up(size, given, tasks, some, **options):
        calls.append((tuple(trained.BLOCKS[task]), tasks, some, options))
        # The second training of the seed 7 has a chain that is not solved.
        solved = options["seed"] != 7 + script.STRIDE
        learned = {
            (task, block.name): trained.hand(given, task, block)
            for block in trained.BLOCKS[task]
            if solved or block.name not in names_of(chains[0])
        }
        return learned, facts_of(chains, solved)

    def problems_of(name, size, count, lesson, seed):
        assert (name, size, count, lesson) == (task, SIZE, 9, 30)

        def good(one, threads):
            counted.append((seed, one is not WIRED, threads))
            # A count more than the test has: a number that no run gives.
            return goods[seed].pop(0) if goods[seed] else -1

        return good

    def compare_of(name, module, count, threads):
        assert (name, count, threads) == (task, asked["compare"], 3)
        assert module.__name__ == f"wide_reads_{task}"
        return lambda one, kind: [{"kind": kind, "hand": one is not WIRED}]

    def wire(given, learned, size):
        # The script builds its own hand-written model, and the tables are for it.
        assert given.count == model.count and size == SIZE and len(learned) == len(own)
        return WIRED

    # The script gives the task other blocks for its trainings, and the module has its own
    # table again after them: this test does not put it back between two runs.
    module = trained.BLOCKS
    monkeypatch.setattr(trained, "BLOCKS", module)
    monkeypatch.setattr(inner, "train", made_up)
    monkeypatch.setattr(inner, "wire", wire)
    monkeypatch.setattr(script, "problems_of", problems_of)
    monkeypatch.setattr(script, "compare_of", compare_of)
    given = (f"task={task}", "seeds=5,6,7", "tries=3", "runs=9", "lesson=30", "device=cuda")
    head, reads, hand, *lines = run(script, monkeypatch, capsys, *given, "compare=5", "threads=3")
    assert head == (
        f"task {task}, small size, reads wide, tries 3, runs 9, device cuda, lesson 30, compare 5"
    )
    by_name = {block.name: block for block in own}
    assert json.loads(reads) == {
        "reads": {
            name: {"own": list(by_name[name].sources), "more": list(groups)}
            for name, groups in more.items()
        }
    }
    hand = json.loads(hand)
    assert hand == {"model": "hand", key: [{"kind": "hand", "hand": True}]} | {
        "seconds": hand["seconds"]
    }
    # The trainings: the seed 5 has two, the seed 6 one, and the seed 7 three. Each one
    # has the blocks with the wider reads, the chains of the task, and its own seed.
    seeds = [5, 5 + script.STRIDE, 6, 7, 7 + script.STRIDE, 7 + 2 * script.STRIDE]
    assert [call[3]["seed"] for call in calls] == seeds
    states = {"random": 300_000, "few": 600_000 if task == "sat" else 0}
    for blocks, tasks, some, options in calls:
        assert blocks == wide and blocks != own
        assert tasks == (task,) and some == {task: chains}
        assert options == {"searches": 30, "device": "cuda", "seed": options["seed"]} | states
    assert trained.BLOCKS is module and tuple(trained.BLOCKS[task]) == own
    lines = [json.loads(line) for line in lines]
    count = len(chains)
    # A seed: the line of the hand-written model, then each training, then the result.
    expected = {5: (2, 2), 6: (1, 1), 7: (3, None)}
    for seed, (trainings, accepted) in expected.items():
        first = lines.pop(0)
        assert first == {"seed": seed, "model": "hand", "runs": 9, "good": 9}
        for training in range(1, trainings + 1):
            for chain in chains:
                line = lines.pop(0)
                assert (line["seed"], line["chain"]) == (seed, chain.name)
                assert line["training"] == training and line["trainings"] == 1
            line = lines.pop(0)
            assert line.pop("seconds") >= 0
            start = {"seed": seed, "training": training, "model": "learned"}
            if (seed, training) == (7, 2):
                blocks = len(own) - len(names_of(chains[0]))
                assert line == start | {"solved": count - 1, "blocks": blocks, "accepted": False}
                continue
            good = 9 if training == accepted else {5: 7, 7: (0, None, 8)[training - 1]}[seed]
            assert line == start | {
                "solved": count,
                "blocks": len(own),
                "accepted": training == accepted,
                "more": {},
                "runs": 9,
                "good": good,
                key: [{"kind": "learned", "hand": False}],
            }
        assert lines.pop(0) == {"seed": seed, "accepted": accepted}
    assert not lines and all(not left for left in goods.values())
    # The counts of the good runs: the hand-written model, then the model of each solved
    # training.
    assert counted == [
        (5, True, 3), (5, False, 3), (5, False, 3),
        (6, True, 3), (6, False, 3),
        (7, True, 3), (7, False, 3), (7, False, 3),
    ]  # fmt: skip
    # With the lists of the module, each training has the blocks of the module.
    calls.clear()
    counted.clear()
    goods |= {6: [9, 9]}
    asked["compare"] = 0
    head, reads, *lines = run(
        script, monkeypatch, capsys, f"task={task}", "seeds=6", "reads=own", "runs=9",
        "lesson=30", "threads=3",
    )  # fmt: skip
    assert head == (
        f"task {task}, small size, reads own, tries 8, runs 9, device cpu, lesson 30, compare 0"
    )
    assert json.loads(reads) == {
        "reads": {name: {"own": list(by_name[name].sources), "more": []} for name in more}
    }
    assert [call[0] for call in calls] == [own] and trained.BLOCKS is module
    assert len(lines) == 1 + count + 2 and key not in json.loads(lines[-2])
    assert json.loads(lines[-1]) == {"seed": 6, "accepted": 1}
    # An error in a training: the module has its own table after it too.
    calls.clear()

    def broken(*given, **named):
        calls.append(tuple(trained.BLOCKS[task]))
        raise RuntimeError("A training with an error.")

    monkeypatch.setattr(inner, "train", broken)
    goods |= {6: [9]}
    with pytest.raises(RuntimeError, match="A training with an error."):
        run(
            script, monkeypatch, capsys, f"task={task}", "seeds=6", "runs=9", "lesson=30",
            "threads=3",
        )  # fmt: skip
    assert calls == [wide] and trained.BLOCKS is module


def test_the_weights_from_the_groups_more(script, models, monkeypatch):
    """The line of a model has the weights that are not 0 from a group more, for each
    block that has one."""
    model, task = models["sat"], "sat"
    blocks, more = inner.wide_blocks(model, task, CHAINS[task])
    monkeypatch.setattr(trained, "BLOCKS", dict(trained.BLOCKS) | {task: blocks})
    learned = {(task, block.name): np.array(trained.hand(model, task, block)) for block in blocks}
    assert script.weights_more(model, task, learned, more) == {}
    sizes = inner.sizes_of(model, task)
    force = learned[task, "force"]
    assert trained.block_of(task, "force").sources[:2] == ("free", "alive")
    force[0, sizes["free"]] = 2
    force[3, sizes["free"] + 1] = -1
    pick = learned[task, "pick"]
    pick[1, sizes["free"] + sizes["alive"] + sizes["tight"]] = 1
    # A weight from an own source counts for no group more.
    learned[task, "free"][0, 0] += 1
    found = script.weights_more(model, task, learned, more)
    assert found == {"force": {"alive": 2}, "pick": {"decide": 1}}
    # A block with no table has no line.
    del learned[task, "force"]
    assert script.weights_more(model, task, learned, more) == {"pick": {"decide": 1}}


def test_the_wrong_arguments_of_the_script(script, monkeypatch, capsys):
    """A wrong argument ends the script with the reason, before a training."""
    monkeypatch.setattr(inner, "train", lambda *given, **named: pytest.fail("A training ran."))
    wrong = {
        ("task=sudoku",): "The argument `task` is sat or maze.",
        ("size=large",): "The argument `size` is small or full.",
        ("reads=all",): "The argument `reads` is wide or own.",
        ("device=gpu",): "The argument `device` is cpu or cuda.",
        ("seeds=-1",): "The argument `seeds` is 0 or more.",
        ("compare=-1",): "The argument `compare` is 0 or more.",
        ("tries=0",): "The argument `tries` is 1 or more.",
        ("runs=0",): "The argument `runs` is 1 or more.",
        ("lesson=0",): "The argument `lesson` is 1 or more.",
        ("threads=0",): "The argument `threads` is 1 or more.",
        ("seeds=3,3",): "The argument `seeds` has numbers under 10000, each one time.",
        ("seeds=10000",): "The argument `seeds` has numbers under 10000, each one time.",
        ("tries=50",): "The argument `tries` is 49 at most.",
        ("runs=5", "runs=6"): "The argument `runs` is there twice.",
        ("depth=3",): "The script has no argument `depth`.",
    }
    for given, reason in wrong.items():
        with pytest.raises(SystemExit) as stopped:
            run(script, monkeypatch, capsys, *given)
        assert str(stopped.value) == reason
