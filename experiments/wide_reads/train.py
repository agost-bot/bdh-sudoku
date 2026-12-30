"""Train the rule chains of a task with no list of what a block reads, and let runs of the
model accept a training.

    python train.py task=sat size=full seeds=30,31,32,33,34,35 device=cuda compare=2000 threads=4

**The question.** The module has a list of what each block of a chain reads
(`trained.BLOCKS`), and each list is written by hand. Can one rule that knows no task
give what a block reads?

**The rule** (`inner.wide_blocks`). A given group is a group that a lesson gives to a block
of a chain. Each block reads, after its own sources, each given group of the chains of
the task that is no target of a block of its own chain. The trainings are those of
`../formula_answers/train.py` and of `../maze_ways/train.py`: problems and their answers,
and no teacher.

**The acceptance.** A lesson has single states, and a model runs in rounds: an inner
neuron gives its output one round after the groups that it reads. With the wider reads, a
training can find whole numbers that are right in each state of its lesson and wrong in a
run. So runs of the model accept a training: the model with the learned tables runs on
problems that have an answer each, and the training is accepted if each run is good. The
problems are drawn as those of a lesson, with a seed that no lesson has. The same problem
can be in a lesson and in the acceptance: at the small size, there are few different
problems. No search program and no teacher gets a question:

- A run on a formula is good if it stops with a value for each variable, and these values
  make each clause of the formula true.
- A run in a maze is good if it stops, and its moves make a way from the start to the
  goal: no wall, no cell two times, each step a step of a way of the made-up mazes, and
  the cells that the model marks are the cells of this way. A move that the run takes
  back has the same check: no wall, and a step of a way of the made-up mazes.

A seed has `tries` trainings at most. The training k of the seed s has the seed
s + 10000 (k - 1): another lesson and other first weights. The first accepted training
ends the seed.

The arguments are key=value: `task` (sat or maze: sat), `size` (small or full: small),
`seeds` (0), `reads` (wide, or own for the lists of the module: wide), `tries` (8, as
many as a chain has trainings: `inner.SHARED`), `runs` (the problems of the acceptance:
200), `lesson` (the problems of a lesson: 2000), `device` (cpu, or cuda for the graphics
card), `compare` (the largest number of the problems of each set of a comparison: 0, no
comparison) and `threads` (those of the runs: each processor). A seed is from 0 to 9999,
`compare` is 0 or more, `tries` is from 1 to 49, and `runs`, `lesson` and `threads` are 1
or more. An argument that is there twice is an error.

The links of a maze are those of the ways of the made-up mazes of the acceptance: `lesson`
of them, or `runs` if this is more. So the acceptance of the maze reads the answers of
more mazes than it runs: with the numbers of the logs, the ways of 2000 mazes, of which
200 are run. With few mazes, some steps of the grid are in no way, and a right run with
such a step is not good. The line of the hand-written model shows it: the acceptance is
too strict if this model has a run that is not good.

The first line of the output has the arguments. The second line has what each block
reads: its own sources, and its groups more. With `compare`, a line with the comparison
of the hand-written model follows (`"model": "hand"`, and no seed). Then, for each seed:
a line with the good runs of the hand-written model on the problems of the acceptance
(`"model": "hand"`), and
for each training the line of each chain, as in the training script of the task, and a
line of the model (`"model": "learned"`): `solved` (the solved chains), `more` (the
weights that are not 0 from a group more, for each block that has one), `runs` and `good`,
and `accepted`. With `compare`, the line of a model with each chain solved also has the
comparison of the training script with the normal search program. No acceptance reads
this comparison. The last line of a seed has `accepted`: the number of its accepted
training, or null.
"""

import contextlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from bdh_sudoku.backtracking import inner, maze, maze_answers, sat, sat_answers, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel

HERE = Path(__file__).resolve().parent
# The training script of each task, the chains that it trains, and the name of its
# comparison in a line.
TASKS = {
    "sat": ("formula_answers", inner.ANSWER_FORMULAS, "formulas"),
    "maze": ("maze_ways", inner.ANSWER_MAZE, "mazes"),
}
# The training k of a seed s has the seed s + STRIDE * (k - 1). `inner.train` gives the
# trainings of one chain the seeds s, s + 1000, s + 2000 and so on, for the first weights.
STRIDE = 10_000
# The problems of the acceptance of a seed s have the seed ACCEPT + s. No lesson has it:
# the lesson of a training with the seed t has the problems of the seeds u and u + 5
# (`inner.PROBLEMS`), where u is t + 10 n and n is the place of the task in
# `trained.TASKS` (`inner.train`). u + 5 is under ACCEPT for each seed and each training
# that the arguments allow.
ACCEPT = 500_000


def script_of(task):
    """Return the training script of a task as a module, under a name of its own."""
    path = HERE.parent / TASKS[task][0] / "train.py"
    spec = importlib.util.spec_from_file_location(f"wide_reads_{task}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def good_formulas(model, formulas, threads):
    """Return the number of the good runs of a model on some formulas: the run stops with
    a value for each variable, and the values make each clause true."""
    result = shared.answer(FastKernel(model), formulas, shared.ROUNDS, threads)
    return sum(
        sat.end_of(result, number) == "solution"
        and bool(sat.satisfied(formula, result.values[number]))
        for number, formula in enumerate(formulas)
    )


def way_of(events, start, walls, linked):
    """Return the way that the moves of a run make, as a list of cells, or None if the
    moves make none. `events` has the moves and the moves that the run takes back, in the
    form of `maze.escape`. Each move goes from the last cell of the way to a cell that is
    no wall (`walls`, for each cell), by a link of `linked`: a move that the run takes
    back later too. A move back must leave the last cell of the way, and no cell is in the
    way two times."""
    way = [start]
    for kind, cell in events:
        if kind == "move" and cell not in way and not walls[cell] and linked[way[-1], cell]:
            way.append(cell)
        elif kind == "back" and len(way) > 1 and way[-1] == cell:
            way.pop()
        else:
            return None
    return way


def good_mazes(model, grids, linked, threads):
    """Return the number of the good runs of a model in some mazes (mazes, rows, columns).

    A run is good if it stops with `done` and without `failed`, if each of its moves goes
    to a cell that is no wall by a link of `linked` (`maze_answers.links`), if the moves
    make a way from the start to the goal (`way_of`), and if the cells that the model
    marks are the cells of this way. A move that the run takes back is a move too.
    """
    fast = FastKernel(model)
    result = shared.walk(fast, grids, shared.ROUNDS, threads)
    good = 0
    for number, grid in enumerate(grids):
        if result.rounds[number] <= 0 or not result.done[number] or result.failed[number]:
            continue
        tokens = np.asarray(grid).ravel()
        start = int(np.flatnonzero(tokens == maze.START)[0])
        events = shared.maze_events(fast, grid, int(result.rounds[number]))
        way = way_of(events, start, tokens == maze.WALL, linked)
        if way is None or tokens[way[-1]] != maze.GOAL:
            continue
        marked = np.zeros(len(tokens), dtype=bool)
        marked[way] = True
        good += bool(np.array_equal(np.asarray(result.path[number], dtype=bool), marked))
    return good


def problems_of(task, size, count, lesson, seed):
    """Return the function that counts the good runs of a model on the `count` problems of
    the acceptance of a seed. The problems are made up with an answer each, as those of a
    lesson. For the maze, the links are those of the ways of `lesson` such mazes, or of
    `count` if this is more: the mazes of the runs are the first of them."""
    if task == "sat":
        formulas = sat_answers.planted(count, size, ACCEPT + seed)[0]
        return lambda model, threads: good_formulas(model, formulas, threads)
    grids, ways = maze_answers.planted(max(count, lesson), size, ACCEPT + seed)
    linked = maze_answers.links(ways, size.rows * size.columns)
    return lambda model, threads: good_mazes(model, grids[:count], linked, threads)


def weights_more(model, task, learned, more):
    """Return, for each block with a learned table, its weights that are not 0 from each
    of its groups more: a dictionary with the blocks and the groups that have one."""
    sizes, found = inner.sizes_of(model, task), {}
    for name, extra in more.items():
        if (task, name) not in learned:
            continue
        table, begin = np.asarray(learned[task, name]), 0
        for group in trained.block_of(task, name).sources:
            count = int(np.count_nonzero(table[:, begin : begin + sizes[group]]))
            if group in extra and count:
                found.setdefault(name, {})[group] = count
            begin += sizes[group]
    return found


def compare_of(task, script, count, threads):
    """Return the comparison of the training script of a task with the normal search
    program, as a function of a model and of its kind: "hand" or "learned". The program of
    the maze has the order of the directions of this kind of model, and then the other
    order (`../maze_ways/train.py`). The formulas have no such kind."""
    if task == "sat":
        return lambda model, kind: script.compare(model, count, threads)
    return lambda model, kind: script.compare(model, count, threads, kind)


@contextlib.contextmanager
def blocks_of(task, blocks):
    """Give a task other blocks for the time of a `with`: the trainings, the learned
    tables and the model with them read `trained.BLOCKS`. After the `with`, the module has
    its own blocks again, after an error too."""
    kept = trained.BLOCKS
    trained.BLOCKS = dict(kept) | {task: tuple(blocks)}
    try:
        yield
    finally:
        trained.BLOCKS = kept


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    task, size_name = options.pop("task", "sat"), options.pop("size", "small")
    reads, device = options.pop("reads", "wide"), options.pop("device", "cpu")
    for name, value, known in (
        ("task", task, tuple(TASKS)),
        ("size", size_name, ("small", "full")),
        ("reads", reads, ("wide", "own")),
        ("device", device, ("cpu", "cuda")),
    ):
        if value not in known:
            raise SystemExit(f"The argument `{name}` is {' or '.join(known)}.")
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    tries = int(options.pop("tries", inner.SHARED["tries"]))
    runs = int(options.pop("runs", "200"))
    lesson, count = int(options.pop("lesson", "2000")), int(options.pop("compare", "0"))
    threads = int(options.pop("threads", os.cpu_count()))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in {"seeds": min(seeds), "compare": count}.items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    least = {"tries": tries, "runs": runs, "lesson": lesson, "threads": threads}
    for name, number in least.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    if len(set(seeds)) != len(seeds) or max(seeds) >= STRIDE:
        raise SystemExit(f"The argument `seeds` has numbers under {STRIDE}, each one time.")
    if tries >= ACCEPT // STRIDE:
        raise SystemExit(f"The argument `tries` is {ACCEPT // STRIDE - 1} at most.")
    script, (_, chains, key) = script_of(task), TASKS[task]
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    names = [name for chain in chains for name in (*chain.inner, *chain.taught)]
    own = {name: trained.block_of(task, name).sources for name in names}
    blocks, more = trained.BLOCKS[task], {name: () for name in names}
    if reads == "wide":
        blocks, more = inner.wide_blocks(model, task, chains)
    given = (task, size, size_name, model, chains, key, script, own, more)
    numbers = (reads, seeds, tries, runs, lesson, count, device, threads)
    # In the `with`, the task has the blocks with the wider reads.
    with blocks_of(task, blocks):
        seeds_of(*given, *numbers)


def seeds_of(
    task, size, size_name, model, chains, key, script, own, more,
    reads, seeds, tries, runs, lesson, count, device, threads,
):
    """Print the lines of the output: the head, and the trainings of each seed (the text at
    the head of the file). `own` and `more` have the own sources and the groups more of
    each block, and `key` is the name of the comparison in a line."""
    head = f"task {task}, {size_name} size, reads {reads}, tries {tries}, runs {runs}"
    print(f"{head}, device {device}, lesson {lesson}, compare {count}", flush=True)
    told = {name: {"own": list(own[name]), "more": list(more[name])} for name in own}
    print(json.dumps({"reads": told}), flush=True)
    # The numbers of the states of a lesson: those of the training script of the task.
    states = dict(script.STATES) if task == "sat" else {"random": script.RANDOM, "few": 0}
    compare = compare_of(task, script, count, threads)
    if count:
        start = time.perf_counter()
        line = {"model": "hand", key: compare(model, "hand")}
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
    for seed in seeds:
        good_runs = problems_of(task, size, runs, lesson, seed)
        line = {"seed": seed, "model": "hand", "runs": runs, "good": good_runs(model, threads)}
        print(json.dumps(line), flush=True)
        accepted = None
        for training in range(1, tries + 1):
            start = time.perf_counter()
            learned, facts = inner.train(
                size, model, (task,), {task: chains}, searches=lesson,
                seed=seed + STRIDE * (training - 1), device=device, **states,
            )
            for fact in facts:
                line = script.line_of(seed, fact, learned, model)
                print(json.dumps(line | {"training": training}), flush=True)
            line = {"seed": seed, "training": training, "model": "learned"}
            line |= {"solved": sum(fact["exact"] for fact in facts), "blocks": len(learned)}
            line["accepted"] = False
            if all(fact["exact"] for fact in facts):
                wired = inner.wire(model, learned, size)
                line["more"] = weights_more(model, task, learned, more)
                line |= {"runs": runs, "good": good_runs(wired, threads)}
                line["accepted"] = line["good"] == runs
                if count:
                    line[key] = compare(wired, "learned")
            line["seconds"] = round(time.perf_counter() - start, 1)
            print(json.dumps(line), flush=True)
            if line["accepted"]:
                accepted = training
                break
        print(json.dumps({"seed": seed, "accepted": accepted}), flush=True)


if __name__ == "__main__":
    main()
