"""Train a chain with whole numbers, and make a second model of the same training with the
weights of its last stage in fine steps.

    python trainings.py task=sudoku seeds=400,401,402 device=cuda threads=4
    python trainings.py task=maze seeds=30,31 rest=0.0 device=cuda threads=4
    python trainings.py task=maze size=full seeds=1200 rest=0.02 device=cuda threads=12

**The question.** A training of a chain ends with whole numbers: one set of weights after
the other is pulled to whole numbers and rounded (`stages` of `inner.learn`). The training
stops if the model is wrong in more than one tenth of the examples of its lesson after a
stage (`give_up`). A training that ends can be wrong in some examples: its whole numbers
are then not exact. In the logs of `../removal_from_count`, 9 of 21 trainings of the chain
`writes` of the Sudoku stopped in the last stage. If the weights of
the last stage stay fractions, in steps of 1/65,536, and each neuron of the blocks of this
stage is a pair (`fine.paired`), is such a training a right model?

**The last stage** of the two chains of the script (`LAST`):

- `writes` of the Sudoku: the weights of the block `writes`. Its neurons have the targets:
  they write the candidates that leave, and the copies for a step back.
- `moves` of the maze: the input weights of the inner block `move`. The blocks with a
  target read `move`, and their weights are whole numbers one stage before.

**What the script does.** It runs the training script of the task as it is, with one
training for the chain (`tries` 1): `../never_both/learn.py` with the arguments of the
small runs of `../removal_from_count` for the Sudoku, and `../maze_ways/train.py` for the
maze. A training calls a function before each stage (`keep` of `inner.learn`), with a copy
of its weights. The script keeps the copy of the last stage: each other weight of the chain
is a whole number there, and the weights of the last stage are not yet pulled. From this
copy it makes these models (`fine.placed`, `fine.wire`), each with a pair for each neuron of
the last stage:

- `fine`: the weights of the last stage in steps of 1/unit.
- `rounded`: the copy with each weight of the last stage as the nearest whole number,
  and then the same steps as for `fine`. It is a control for the fractions. The rounding
  is before `fine.stepped` joins the inner neurons that are the same: two such neurons
  with 0.375 each for a reader give 0 here, and the nearest whole number of their joined
  weight, 0.75, is 1. So it is not the model `fine` with rounded weights. It is also not
  the model of the training: a training pulls the weights before it rounds them, its
  neurons are no pairs, and it joins fewer neurons.
- `simple`, only if the model `fine` does not fit into the places of the model (the check
  1): the model `fine` with fewer inner neurons in use (`fine.simpler`). An inner neuron
  that gives 0 in each example of the lesson gets input weights of 0. An inner neuron
  whose output is a sum of the outputs of other neurons of its pool, in each example of
  the lesson, gives its output weights to these neurons. If a pool that only pairs read
  then still has more neurons than places, the neuron with the smallest part in the
  sums of the pairs loses its output weights, one neuron at a time: this needs that
  each pair keeps its output in each example of the lesson, with its sum 0.1 of the
  unit or more from its threshold. All of this reads the inputs of the lesson and no
  target. The part `simpler` of the line has what changed: for each pool the neurons in
  use before (`in_use`) and after (`left`), the silent ones, the spare ones and the weak
  ones; `outputs`, the outputs in the lesson that are not the same: those of the inner
  neurons, and the steps of the pairs with a target; and `change`, the largest change of
  a sum of a neuron with a target, as a share of the unit. A model with `outputs` above 0
  does not pass. For an input that is not in the lesson, this model can differ from
  `fine`.

Each other learned chain of the task has its whole numbers in these models if its training
is solved, and its hand-written weights if not.

**The checks of these models**, each with its numbers in its part of the line of a seed:

1. `fits`: the inner neurons in use fit into the places of the model, by the count of
   `inner._narrow`. The count can have a neuron that never fires, so a model that does not
   fit by it can need fewer places. Such a model has the checks 2 and 3 only, with the
   neurons of the training. There, `nearest` counts a pair with no reader too.
2. `lesson`, `test`: the examples of the training and of its test (`fine.example_errors`),
   with the outputs of the pairs. `wrong` counts the examples with an error of a sum of
   half a unit or more, and `largest` is the largest error, as a share of the unit.
   `nearest` is for the maze, whose pairs are inner neurons with no target: how near a
   sum of a pair comes to its threshold, as a share of the unit.
3. `inputs`, for the maze of 16 cells or fewer: the same numbers for each input of the
   chain. The search is in no cell or in one cell, with each set of free cells: 53,248
   inputs for 12 cells. The targets are those of the links of the grid
   (`maze_answers.link_roles`). No search reaches some of these inputs: in 24,576 of them
   the cell of the search is free. The random states of a lesson have such inputs too.
4. `problems`: the model runs on made-up problems (`fine.texts`), some with no answer.
   `right` counts the runs that stop with the verdict of the hand-written model: an answer
   or none. For the Sudoku, a grid must also fit the rules and the clues. The Sudoku of
   16 cells takes no guess back in these problems, and the maze does.
5. `closest`: in the runs of the check 4 only, how near the sum of a pair comes to its
   threshold on each side, as a number of steps (`fine.closest`), or None for a side with
   no round. The checks 6 and 7 ask for right ends, and not for a distance.
6. `script`: the check by runs of the training script of the task, on problems with an
   answer each. For the Sudoku: the puzzles of its comparison. For the maze: the mazes of
   the acceptance of `../wide_reads/train.py`, and the made-up mazes of the check 4 that
   have a way, with the same rule for a good run.
7. `dense`, for the Sudoku of 16 cells: each of the 288 full grids, and each of them with
   one empty cell, 4,896 puzzles. A run is good if it stops with the full grid. Many clues
   act at one time here, which the puzzles of the other checks do not have.

`passes` is true with each of these: the model fits; no example of the lesson, of the test
and of the inputs is wrong, with one example or more in each set, a largest error below
0.4 and a nearest sum of 0.1 or more; each problem is right; each sum of a pair in the runs
of the check 4 stays 0.1 of the unit or more from its threshold; and each run of the checks
6 and 7 is good. The model `simple` also needs `outputs` of 0. The numbers are compared
before they are rounded for the line. A check that cannot give its numbers is in the line
as `failed`, and the model does not pass. These limits were fixed before the first run of
the result.

**The model that a training gives.** The part `export` of the line names one model for
the training, by a rule that reads the lesson only: no example of a test, no input that
the lesson does not have, and no run.

1. `whole`, if the training ends with whole numbers that fit and that are right in each
   example of its lesson (`exact`).
2. If not, `fine`, if it fits.
3. If not, `simple`, if it fits.
4. If not, no model.

`export.passes` is `passes` of this model, and false with no model. The part `fine_only`
is the same rule from its step 2: the model in fine steps of a training, with no use of
its whole numbers of the last stage.

**What a pass does not show.** The checks are examples and runs: they are no proof. A
Sudoku model can pass each check and give a wrong verdict for a puzzle that no check has: a
review built one by hand, with weights that are wrong for one set of 12 clues. A model can
also fail the examples and be right in each run: a neuron of `writes` gives the number of
the causes of a removal, and the search often needs only that there is one. So the examples
show that a model gives the numbers that the lesson asks for, and the runs show its search
on these problems.

The part `whole` of the line has the checks 3, 4, 6 and 7 for the model with the whole
numbers of the training, if the training gave some. It passes with these checks and with
no wrong example of the test of the training.

With the argument `copies`, the script writes the copy of the last stage of each training
to this folder, as `<task>_<seed>_<training>.npz` with a table for each block. It also
writes the tables that the training script gave for the blocks of the task of a seed, as
`<task>_<seed>_learned.npz`: the whole numbers of the model `whole`, and the tables of
the other blocks that each model of the seed has.

**The full size** (the argument `size=full`). The model of the run is the Sudoku of 81
cells, or the maze of 16 by 16 cells. The head of the log then has `size full`.

- The Sudoku has the arguments of the runs `plain` of `../removal_at_81` (`SUDOKU`), and
  500 puzzles in the check of the script.
- The chain `moves` of the maze trains with the sizes of a smaller model (`Chain.small`):
  the training is that of the small size. The script puts its tables in fine steps into
  the layout of the model of the run (`Study.wider`): each weight gets the value of its
  class (`inner.widen`), and then the inner neurons of a pool with the same input weights
  become one neuron (`fine.joined`). The checks 1, 2, 4, 5 and 6 are those of the model
  of the run: its places, its lesson and its test, and runs on its problems. The copies
  of the training are counted on the lesson of the training (`copy_mistakes`).
- The checks 3 and 7 are for the small sizes only.
- A run of a learned model has a limit of rounds: `LONGER` times the rounds of the
  longest run of the hand-written model on the made-up problems of the seed. The line of
  the hand-written model has these rounds as `longest`, and the limit as `limit`. A
  wrong model can search for a long time, and a round of the full model is slow. A run
  that reaches the limit does not stop: it is not right (the check 4) and not good (the
  check 6).

**The folder of the trainings** (the argument `keep`). The script writes each training of
the chain of the question to this folder, as `<task>_<seed>_<digest>.pickle`: its tables,
its facts and the copies of its stages. The digest is of the chain, of the options of
the training that are numbers or texts, and of the examples and the targets. The function
that writes the notes is no such option: a training has the same file with notes and
without them. A later run with this folder reads the file of a training with the same
digest, prints a line `kept` with the name of the file, and does not train: only the
checks run. A training with another chain, option or example has another file, and the
script trains it. With the argument `train=no`, the script does not train the chain of
the question: it stops if the folder has no file for a training. The format `pickle` can
run code when a file is read: give the script only a folder that it wrote.

**The stop check** (the argument `give_up`). A training stops if more than this share of
the examples of its lesson is wrong at one of its checks (`give_up` of `inner.learn`),
and 0 is a training with no such check. Without the argument, the chain of the question
has the share of the method, one tenth (`inner.SHARED`). The argument is for the chain
of the question only, and the head of the log has `give_up` only with the argument.

The arguments are key=value: `task` (sudoku or maze: sudoku), `seeds` (0), `device` (cpu,
or cuda for the graphics card), `unit` (65536), `rest` (the share of the examples in which
an inner neuron rests in the first part of the training, 0 or more and below 1: that of
the chain without the argument), `give_up` (the share of the stop check, from 0 to 1:
that of the method without the argument), `size` (small or full: small), `problems`
(300), `compare` (the puzzles or mazes of the check of the script: 2000 for the Sudoku of
the small size and 500 for that of the full size, 200 for the maze), `threads` (4),
`workers` (4, for the puzzles of the Sudoku), `copies` (a folder for the copies of the
last stage: none), `keep` (a folder of the trainings: none), `train` (yes, or no for a
run that only reads the trainings of the folder `keep`) and `notes` (for the Sudoku, a
file for the notes of the training script, with the wrong examples of a training each
250 steps: none).
"""

import dataclasses
import hashlib
import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from bdh_sudoku.backtracking import fast, fine, inner, maze, maze_answers, shared, trained

HERE = Path(__file__).resolve().parent
# The chain of the question of each task, and the training script.
CHAINS = {"sudoku": "writes", "maze": "moves"}
SCRIPTS = {"sudoku": "never_both/learn.py", "maze": "maze_ways/train.py"}
# The blocks of the last stage of the whole numbers of each chain: their neurons are the
# pairs of the second model.
LAST = {"sudoku": ("writes",), "maze": ("move",)}
# The arguments of the Sudoku of each size, without the seed: those of the small runs of
# `../removal_from_count`, and those of the runs `plain` of `../removal_at_81`.
SUDOKU = {
    "small": "size=small task=sudoku share=0.0 marks=1 forced=1 together=2000 ruled=1 pool=8",
    "full": "size=full task=sudoku lesson=15000 random=200000 few=400000 share=0.0 marks=1"
    " forced=1 ruled=1 pool=24",
}
# The puzzles or mazes of the check of the script, without the argument `compare`.
COMPARE = {("sudoku", "small"): 2000, ("sudoku", "full"): 500}
COMPARE |= {("maze", "small"): 200, ("maze", "full"): 200}
# The limits of the check `passes`, as shares of the unit: the largest error of an example
# is below LARGEST, and a sum of a pair stays NEAR or more from its threshold.
LARGEST, NEAR = 0.4, 0.1
# The seed of the made-up problems of a seed s is PROBLEMS + s.
PROBLEMS = fine.SEED + 100
# The largest number of cells of a maze with the check of each input.
INPUT_CELLS = 16
# At the full size, a run of a learned model has this many times the rounds of the longest
# run of the hand-written model on the made-up problems of its seed, at most. A wrong
# model can search up to the limit of the module, and a round of the full model is slow.
LONGER = 20


def module_of(path, name):
    """Return a script as a module, under a name of its own. Its folder stays on the path
    of the imports: the processes that make puzzles import the modules of the folder."""
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def grids_of(runs, side):
    """Return the grid of each run of a Sudoku (runs, cells), from the answer neurons at
    the end of the run: the digit of a cell, or 0 if not exactly one of its neurons is on."""
    answer = np.asarray(runs.active[:, :-2]).reshape(len(runs.active), -1, side)
    digit = answer.argmax(axis=2) + 1
    return np.where(answer.sum(axis=2) == 1, digit, 0)


def fits(grids, clues, order):
    """Return for each grid if it has each digit one time in each row, column and box, and
    each clue of its puzzle."""
    side = order * order
    square = grids.reshape(len(grids), side, side)
    whole = np.arange(1, side + 1)
    good = (np.sort(square, axis=2) == whole).all(axis=(1, 2))
    good &= (np.sort(square, axis=1) == whole[:, None]).all(axis=(1, 2))
    boxes = square.reshape(len(grids), order, order, order, order).transpose(0, 1, 3, 2, 4)
    good &= (np.sort(boxes.reshape(len(grids), side, side), axis=2) == whole).all(axis=(1, 2))
    return good & ((clues == 0) | (clues == grids)).all(axis=1)


def clues_of(texts):
    """Return the clues of the texts of some Sudoku puzzles (`shared.sudoku_text`)."""
    return np.array([[0 if word == "." else int(word) for word in text.split()] for text in texts])


def full_grids(order):
    """Return each full grid of a Sudoku of 16 cells (grids, cells): 288 grids. A larger
    Sudoku has too many."""
    if order != 2:
        raise ValueError("The full grids are for a Sudoku of 16 cells.")
    side, grids, grid = order * order, [], [0] * order**4

    def free(cell, digit):
        row, column = divmod(cell, side)
        top, left = row - row % order, column - column % order
        same = [row * side + other for other in range(column)]
        same += [other * side + column for other in range(row)]
        same += [r * side + c for r in range(top, row) for c in range(left, left + order)]
        return all(grid[other] != digit for other in same)

    def fill(cell):
        if cell == len(grid):
            grids.append(list(grid))
            return
        for digit in range(1, side + 1):
            if free(cell, digit):
                grid[cell] = digit
                fill(cell + 1)
        grid[cell] = 0

    fill(0)
    return np.array(grids)


def dense_puzzles(order):
    """Return the dense puzzles of a Sudoku of 16 cells and their answers: each full grid,
    and each full grid with one empty cell."""
    full = full_grids(order)
    cells = full.shape[1]
    answers = np.repeat(full, cells, axis=0)
    one = answers.copy()
    one[np.arange(len(one)), np.tile(np.arange(cells), len(full))] = 0
    return np.concatenate([full, one]), np.concatenate([full, answers])


def dense_of(kernel, order, threads):
    """Return the check of a model by the dense puzzles: the runs that stop with the
    answer of the puzzle."""
    quiz, answers = dense_puzzles(order)
    result = shared.solve(kernel, quiz, shared.ROUNDS, threads)
    good = (result.rounds > 0) & result.done & ~result.failed
    good &= (result.digits == answers).all(axis=1)
    return {"puzzles": len(quiz), "answer": int(good.sum()), "good": bool(good.all())}


def maze_inputs(size):
    """Return each input of the chain `moves` of a maze, as roles for `inner.examples`: the
    search is in no cell or in one cell (`here`), with each set of free cells (`free`). The
    targets are those of the links of the grid: the first free cell that a link from the
    place of the search enters (`maze_answers.link_roles`), and none with no place."""
    cells = size.rows * size.columns
    if cells > INPUT_CELLS:
        raise ValueError(f"The check of each input is for a maze of {INPUT_CELLS} cells or fewer.")
    free = ((np.arange(2**cells)[:, None] >> np.arange(cells)) & 1).astype(bool)
    here = np.concatenate([np.zeros((1, cells), dtype=bool), np.eye(cells, dtype=bool)])
    here, free = np.repeat(here, len(free), axis=0), np.tile(free, (cells + 1, 1))
    linked = maze_answers.known_links(size.rows, size.columns)
    roles = maze_answers.link_roles(here, free, np.zeros_like(here), linked)
    return {"here": here, "free": free} | roles


def problems_of(task, size, hand, kernel, texts, threads):
    """Return the check of a model by its runs on made-up problems: `right`, the runs that
    stop with the verdict of the hand-written model (`hand`, its runs), and for the Sudoku
    with a grid that fits; and the runs. A number of a run that does not fit into 64 bits
    ends the check: no run is right then."""
    read = kernel.model.groups[fine.READ[task]]
    try:
        runs = shared.run(kernel, texts, read, shared.ROUNDS, threads)
    except OverflowError:
        return {"problems": len(texts), "overflow": True, "right": 0}, None
    stopped = runs.rounds > 0
    right = stopped & (runs.active[:, -2:] == hand.active[:, -2:]).all(axis=1)
    line = {"problems": len(texts), "stopped": int(stopped.sum())}
    line |= {"verdict": int(right.sum())}
    if task == "sudoku":
        good = fits(grids_of(runs, size.order**2), clues_of(texts), size.order)
        right &= good | ~runs.active[:, -2]
    line |= {"right": int(right.sum()), "guesses": int(runs.watched[:, 0].sum())}
    return line | {"backs": int(runs.watched[:, 1].sum())}, runs


def closest_of(task, kernel, texts, runs, names, threads):
    """Return how near the sums of the pairs of some groups come to their thresholds in
    some runs, in steps of the unit of the pairs (`fine.closest`): the smallest number of
    each side for each group, or None if no round is of the side."""
    groups = kernel.model.groups
    on = int(np.ravel(groups[f"{task}.on"])[0])
    near = fine.closest(kernel, texts, runs.rounds, on, threads)
    line, low = {}, list(kernel.model.low)
    for name in names:
        part = near[[low.index(neuron) for neuron in np.ravel(groups[f"{task}.{name}"])]]
        line[name] = {
            side: int(part[part[:, column] >= 0, column].min())
            if (part[:, column] >= 0).any()
            else None
            for column, side in enumerate(("on", "off"))
        }
    return line


class Study:
    """The trainings of the chain of the question of one run of `inner.train`."""

    def __init__(
        self, task, unit, device, count, threads, copies=None, keep=None, cap=False, only=False
    ):
        self.task, self.unit, self.device = task, unit, device
        # With `cap`, the runs of a learned model have the limit of rounds of `LONGER`.
        self.cap, self.limit = cap, None
        self.count, self.threads, self.copies, self.keep = count, threads, copies, keep
        # With `only`, a training of the chain of the question is only read from the
        # folder `keep`: the study does not train this chain.
        self.only = only
        self.trainings, self.examples = [], []
        # The layout of each set of `examples`, and the calls of `inner.sites_of` for the
        # chain of a maze: a chain that trains with the sizes of a smaller model needs them.
        self.layouts, self.sited = [], []
        self.learn, self.train, self.made = inner.learn, inner.train, inner.examples
        self.sites_of = inner.sites_of
        self.script = None

    def patch(self):
        inner.learn, inner.train, inner.examples = self.learned, self.trained, self.given
        inner.sites_of = self.found

    def found(self, task, size, layout, *rest, **more):
        """Keep the arguments of a search for the sites of the chain of a maze."""
        if self.task == "maze" and self.mine(layout):
            self.sited.append((task, size, layout, rest, more))
        return self.sites_of(task, size, layout, *rest, **more)

    def mine(self, layout):
        return (layout.task, layout.chain.name) == (self.task, CHAINS[self.task])

    def given(self, layout, roles):
        """Keep the examples of the chain. `inner.train` makes those of the lesson first
        and those of its test second. A chain that learns from problems and their answers
        can have two more sets after these: the states of the teacher, as a check of a
        training that gave tables."""
        made = self.made(layout, roles)
        if self.mine(layout):
            self.examples.append(made)
            self.layouts.append(layout)
        return made

    def learned(self, layout, given, targets, **options):
        """Run a training, and keep the copies of its stages."""
        if not self.mine(layout):
            return self.learn(layout, given, targets, **options)
        copies, outer = [], options.pop("keep", None)

        def keep(names, tables):
            copies.append((list(names), tables))
            if outer is not None:
                outer(names, tables)

        kept = self.kept(layout, given, targets, options)
        if kept is not None and kept.exists():
            # The training of an earlier run with this folder: no new training.
            with open(kept, "rb") as file:
                tables, facts, stages = pickle.load(file)
            for names, some in stages:
                keep(names, some)
            print(json.dumps({"seed": options.get("seed"), "kept": kept.name}), flush=True)
        elif self.only:
            text = f"The folder {self.keep} has no training {kept.name}"
            raise SystemExit(f"{text}: with `train=no`, the script does not train it.")
        else:
            tables, facts = self.learn(layout, given, targets, keep=keep, **options)
            if kept is not None:
                kept.parent.mkdir(parents=True, exist_ok=True)
                part = kept.with_name(f"{kept.name}.part{os.getpid()}")
                with open(part, "wb") as file:
                    pickle.dump((tables, facts, copies), file)
                os.replace(part, kept)
        one = {"layout": layout, "given": given, "targets": targets, "copies": copies}
        one |= {"seed": options.get("seed"), "facts": facts, "fits": tables is not None}
        one |= {"sites": options.get("sites")}
        self.trainings.append(one)
        return tables, facts

    def kept(self, layout, given, targets, options):
        """Return the file of the folder `keep` for a training, or None with no folder. Its
        name has a digest of the examples and of the options of the training that are
        numbers or texts: a training with other examples or options has another file. The
        option `report` is left out: it is None with no notes and a function with notes,
        and it changes no training."""
        if self.keep is None:
            return None
        digest = hashlib.sha256()
        plain = {
            name: value
            for name, value in options.items()
            if name != "report" and (value is None or isinstance(value, (bool, int, float, str)))
        }
        digest.update(repr((layout.task, layout.chain, sorted(plain.items()))).encode())
        for some in (given, targets):
            for name in sorted(some):
                table = np.ascontiguousarray(np.asarray(some[name]))
                digest.update(repr((name, table.dtype.str, table.shape)).encode())
                digest.update(table.tobytes())
        name = f"{self.task}_{options.get('seed')}_{digest.hexdigest()[:16]}.pickle"
        return Path(self.keep) / name

    def trained(self, size, model, tasks, chains, **options):
        """Run the trainings of a seed, and print the lines of the models."""
        for kept in (self.trainings, self.examples, self.layouts, self.sited):
            kept.clear()
        learned, facts = self.train(size, model, tasks, chains, **options)
        seed = options["seed"]
        mine = {name: table for (task, name), table in learned.items() if task == self.task}
        if self.copies is not None and mine:
            folder = Path(self.copies)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(folder / f"{self.task}_{seed}_learned.npz", **mine)
        texts = fine.texts(self.task, size, self.count, PROBLEMS + seed)
        read = model.groups[fine.READ[self.task]]
        hand = shared.run(fast.FastKernel(model), texts, read, shared.ROUNDS, self.threads)
        line = {"seed": seed, "model": "hand", "summary": fine.summary(texts, hand)}
        self.limit = None
        more, good = self.runs(size, model, fast.FastKernel, texts, hand, seed)
        if self.cap:
            self.limit = LONGER * int(hand.rounds.max())
            line |= {"longest": int(hand.rounds.max()), "limit": self.limit}
        print(json.dumps(line | more | {"passes": good}), flush=True)
        solved = {fact["chain"]: fact["exact"] for fact in facts}
        if not self.trainings:
            line = {"seed": seed, "chain": CHAINS[self.task], "solved": solved}
            line["failed"] = "The training script made no training of the chain."
            print(json.dumps(line), flush=True)
        for one in self.trainings:
            line = {"seed": seed, "training": one["seed"], "chain": CHAINS[self.task]}
            line |= {"solved": solved}
            line["whole"] = self.whole(size, model, learned, facts, one, texts, hand, seed)
            for name in ("fine", "rounded"):
                line[name] = self.second(
                    size, model, learned, one, texts, hand, seed, name == "rounded"
                )
            line["simple"] = None
            if line["fine"].get("fits") is False:
                line["simple"] = self.second(
                    size, model, learned, one, texts, hand, seed, simple=True
                )
            line |= exports(line)
            print(json.dumps(line), flush=True)
        for kept in (self.trainings, self.examples, self.layouts, self.sited):
            kept.clear()
        return learned, facts

    def errors(self, layout, tables, unit, pairs, given, goals):
        """Return the numbers of the examples of a model for a line, and if they pass."""
        device = trained._device(self.device)
        count, wrong, largest, nearest = fine.example_errors(
            layout, tables, unit, given, goals, device, pairs
        )
        line = {"examples": count, "wrong": wrong, "largest": round(largest, 6)}
        line["nearest"] = None if nearest is None else round(nearest, 6)
        good = count > 0 and wrong == 0 and largest < LARGEST
        return line, bool(good and (nearest is None or nearest >= NEAR))

    def inputs(self, layout, tables, unit, pairs, size):
        """Return the check of each input of the chain of the maze."""
        given, goals = self.made(layout, maze_inputs(size))
        return self.errors(layout, tables, unit, pairs, given, goals)

    def runs(self, size, model, kernel, texts, hand, seed, groups=()):
        """Return the checks by runs of a model, and if each of them passes. With a limit
        of the study, each run of these checks has it: the functions of the checks read
        the limit of the module `shared` when they run."""
        module_limit = shared.ROUNDS
        if self.limit is not None:
            shared.ROUNDS = self.limit
        try:
            return self.run_checks(size, model, kernel, texts, hand, seed, groups)
        finally:
            shared.ROUNDS = module_limit

    def run_checks(self, size, model, kernel, texts, hand, seed, groups=()):
        """Return the checks of `runs`."""
        built = kernel(model)
        line = {}
        line["problems"], runs = problems_of(self.task, size, hand, built, texts, self.threads)
        good = runs is not None and line["problems"]["right"] == len(texts)
        if groups and runs is not None:
            line["closest"] = closest_of(self.task, built, texts, runs, groups, self.threads)
            near = [steps for both in line["closest"].values() for steps in both.values()]
            good = good and all(steps is None or steps >= NEAR * self.unit for steps in near)
        checks = [("script", lambda: self.script(model, kernel, seed, size))]
        if self.task == "sudoku" and size.order == 2:
            checks.append(("dense", lambda: dense_of(built, size.order, self.threads)))
        for name, check in checks:
            try:
                line[name] = check()
            except (OverflowError, ValueError) as error:
                line[name] = {"failed": f"{type(error).__name__}: {error}", "good": False}
            good = good and line[name]["good"]
        return line, bool(good)

    def whole(self, size, model, learned, facts, one, texts, hand, seed):
        """Return the checks of the model with the whole numbers of the training."""
        chain = next(fact for fact in facts if fact["chain"] == CHAINS[self.task])
        keys = ("in_use", "places", "wrong_examples", "test_wrong_examples")
        line = {"exact": chain["exact"], "tried": chain.get("tried")}
        line |= {key: chain[key] for key in keys if key in chain}
        if not chain["exact"]:
            return line | {"passes": False}
        try:
            good = chain.get("test_wrong_examples") == 0
            if self.task == "maze" and size.rows * size.columns <= INPUT_CELLS:
                narrow = one["layout"].narrow()
                tables = {block.name: learned[self.task, block.name] for block in narrow.blocks}
                line["inputs"], passed = self.inputs(narrow, tables, 1, (), size)
                good = good and passed
            more, passed = self.runs(
                size, inner.wire(model, learned, size), fine.Kernel, texts, hand, seed
            )
        except (OverflowError, ValueError) as error:
            return line | {"failed": f"{type(error).__name__}: {error}", "passes": False}
        return line | more | {"passes": bool(good and passed)}

    def wider(self, one, tables):
        """Return the tables of `fine.stepped` of a training with the sizes of a smaller
        model in the layout of the model of the run, with its spare neurons: each weight
        gets the value of its class (`inner.widen`), and then the inner neurons of a pool
        with the same input weights become one neuron (`fine.joined`)."""
        full = self.layouts[0]
        if "places" not in one:
            # The sites of the layout of the model with its spare neurons, from the
            # arguments of the search of the training for the sites of the model.
            task, size, _, rest, more = self.sited[0]
            one["places"] = self.sites_of(task, size, full, *rest, **more)[0]
        if one["places"] is None:
            raise ValueError("The layout of the model has no sites.")
        wide = inner.widen(one["layout"], one["sites"], tables, full, one["places"])
        if wide is None:
            raise ValueError("The layout of the model has too few neurons in a site.")
        return fine.joined(full, wide)

    def second(
        self, size, model, learned, one, texts, hand, seed, rounded=False, simple=False
    ):
        """Return the checks of the model with the weights of the last stage of a training
        in fine steps: with `rounded` as the nearest whole numbers, and with `simple` with
        fewer inner neurons in use (the text at the head of the file)."""
        import torch

        layout, facts, pairs = one["layout"], one["facts"], LAST[self.task]
        line = {"unit": self.unit, "stages": [names for names, _ in one["copies"]]}
        line |= {"stopped": facts.get("stopped"), "wrong_after_cycles": facts.get("rounds")}
        last = [tables for names, tables in one["copies"] if names == sorted(pairs)]
        if not last:
            return line | {"failed": "The training has no copy of its last stage.", "passes": False}
        if len(self.examples) < 2:
            text = "The training has no examples of a test."
            return line | {"failed": text, "passes": False}
        copy = last[-1]
        if self.copies is not None and not rounded and not simple:
            folder = Path(self.copies)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(folder / f"{self.task}_{seed}_{one['seed']}.npz", **copy)
        if rounded:
            copy = copy | {name: np.rint(copy[name]) for name in pairs}
        try:
            device = trained._device(self.device)
            # The examples of the lesson that the copies get wrong as a training counts
            # them: with the relu of each inner neuron, and by the limit of a training.
            line["copy_mistakes"] = {}
            for name, tables in (("first", one["copies"][0][1]), ("last", copy)):
                used = {key: torch.as_tensor(table, device=device) for key, table in tables.items()}
                given = {key: torch.as_tensor(v, device=device) for key, v in one["given"].items()}
                goals = {
                    key: torch.as_tensor(v, device=device) for key, v in one["targets"].items()
                }
                far = inner._mistakes(
                    layout, used, given, goals, inner.FAR, torch.float32, inner._part(used)
                )
                line["copy_mistakes"][name] = int(far.sum())
                del used, given, goals, far
            # A chain that trains with the sizes of a smaller model (`Chain.small`): the
            # layout, the lesson and the test of the checks below are those of the model.
            small = layout is not self.layouts[0]
            lesson = (one["given"], one["targets"])
            if small:
                layout, lesson = self.layouts[0], self.examples[0]
                wide = self.wider(one, fine.stepped(one["layout"], copy, self.unit, pairs, False))
            else:
                wide = fine.stepped(layout, copy, self.unit, pairs)
            same = True
            if simple:
                # The inputs of the lesson, and no target.
                wide, line["simpler"] = fine.simpler(
                    layout, wide, self.unit, lesson[0], pairs, device, NEAR
                )
                same = line["simpler"]["outputs"] == 0
            tables, line["in_use"] = fine.fitted(layout, wide)
            narrow = layout.narrow()
            pools = [pool for pools in narrow.pools.values() for pool in pools]
            line["places"] = {"+".join(pool): narrow.places(pool) for pool in pools}
            line["fits"] = tables is not None
            good = line["fits"] and same
            # A model that does not fit has the checks of its examples with the neurons of
            # the training.
            form = (narrow, tables) if line["fits"] else (layout, wide)
            sets = (("lesson", lesson), ("test", self.examples[1]))
            for name, (given, goals) in sets:
                line[name], passed = self.errors(*form, self.unit, pairs, given, goals)
                good = good and passed
            if self.task == "maze" and size.rows * size.columns <= INPUT_CELLS:
                line["inputs"], passed = self.inputs(*form, self.unit, pairs, size)
                good = good and passed
            if not line["fits"]:
                return line | {"passes": False}
            whole = {name: table for (task, name), table in learned.items() if task == self.task}
            whole |= narrow.split(tables)
            groups = [
                group for name in pairs for group in trained.block_of(self.task, name).targets
            ]
            wired = fine.wire(model, self.task, whole, self.unit, pairs)
            more, passed = self.runs(size, wired, fine.Kernel, texts, hand, seed, groups)
        except (OverflowError, ValueError) as error:
            return line | {"failed": f"{type(error).__name__}: {error}", "passes": False}
        return line | more | {"passes": bool(good and passed)}


def exports(line):
    """Return the parts `export` and `fine_only` of the line of a training: the model that
    the training gives, by a rule that reads the lesson only (the text at the head of the
    file), and if this model passes."""

    def chosen(names):
        for name in names:
            part = line.get(name) or {}
            if part.get("exact" if name == "whole" else "fits"):
                return {"model": name, "passes": bool(part.get("passes"))}
        return {"model": None, "passes": False}

    return {
        "export": chosen(("whole", "fine", "simple")),
        "fine_only": chosen(("fine", "simple")),
    }


def sudoku_script(learn, count, threads, workers):
    """Return the check by runs of the Sudoku: the puzzles of the comparison of
    `../never_both/learn.py` for a seed, each with one answer. A run is good if it stops
    with the answer."""
    cache = {}

    def check(model, kernel, seed, size):
        side = size.order**2
        boxes = learn.plain.boxes(side)
        if seed not in cache:
            cache.clear()
            cache[seed] = learn.tasks.puzzles(
                boxes, "sudoku", count, seed + 1000, "comparison", 0.0, 0.0, workers
            )
        quiz, answers = cache[seed]
        result = shared.solve(kernel(model), quiz, shared.ROUNDS, threads)
        good = (result.rounds > 0) & result.done & ~result.failed
        good &= (result.digits == answers).all(axis=1)
        line = {"puzzles": len(quiz), "answer": int(good.sum())}
        line |= {"guesses": int(result.pushes.sum()), "good": bool(good.all())}
        return line

    return check


def maze_script(wide, count, lesson, problems, threads):
    """Return the check by runs of the maze: the acceptance of `../wide_reads/train.py`
    for a seed, on mazes with a way each, and the same rule for the made-up mazes of a seed
    that have a way. A run is good if it stops with a way from the start to the goal: by
    links of the ways of the mazes of the acceptance for these, and by links of the grid
    for the made-up mazes. The function of that script reads the moves of a run, so it
    gets the kernel of the model."""

    def check(model, kernel, seed, size):
        good_runs = wide.problems_of("maze", size, count, lesson, seed)
        drawn = np.array(trained.problems("maze", size, problems, PROBLEMS + seed))
        grids = maze.checked_mazes(drawn, size.rows, size.columns)
        grids = grids.reshape(-1, size.rows, size.columns)
        grids = grids[[maze.escape(grid) is not None for grid in grids]]
        linked = maze_answers.known_links(size.rows, size.columns)
        kept, wide.FastKernel = wide.FastKernel, kernel
        try:
            good = good_runs(model, threads)
            made = wide.good_mazes(model, grids, linked, threads)
        finally:
            wide.FastKernel = kept
        line = {"mazes": count, "ways": good, "made_up": len(grids), "made_up_ways": made}
        return line | {"good": good == count and made == len(grids)}

    return check


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        raise SystemExit("An argument is there twice.")
    # The name of a folder can have the sign `=`.
    options = dict(item.split("=", 1) for item in sys.argv[1:])
    task, device = options.pop("task", "sudoku"), options.pop("device", "cpu")
    if task not in CHAINS:
        raise SystemExit("The argument `task` is sudoku or maze.")
    if device not in ("cpu", "cuda"):
        raise SystemExit("The argument `device` is cpu or cuda.")
    seeds, unit = options.pop("seeds", "0"), int(options.pop("unit", "65536"))
    rest, give_up = options.pop("rest", None), options.pop("give_up", None)
    count = int(options.pop("problems", "300"))
    size = options.pop("size", "small")
    if size not in SUDOKU:
        raise SystemExit("The argument `size` is small or full.")
    compare = int(options.pop("compare", str(COMPARE[task, size])))
    threads, workers = int(options.pop("threads", "4")), int(options.pop("workers", "4"))
    copies, keep = options.pop("copies", None), options.pop("keep", None)
    notes, train = options.pop("notes", None), options.pop("train", "yes")
    if train not in ("yes", "no"):
        raise SystemExit("The argument `train` is yes or no.")
    if train == "no" and keep is None:
        raise SystemExit("The argument `train=no` needs the folder of the argument `keep`.")
    if notes is not None and task != "sudoku":
        raise SystemExit("The argument `notes` is for the Sudoku.")
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if min(unit, count, compare, threads, workers) < 1:
        raise SystemExit("The numbers of the arguments are 1 or more.")
    if rest is not None:
        try:
            rest = float(rest)
        except ValueError:
            rest = float("nan")
        # A share that is no number, below 0, or 1 or more is no share of the examples.
        if not 0.0 <= rest < 1.0:
            raise SystemExit("The argument `rest` is a share: 0 or more, and below 1.")
    if give_up is not None:
        try:
            give_up = float(give_up)
        except ValueError:
            give_up = float("nan")
        if not 0.0 <= give_up <= 1.0:
            raise SystemExit("The argument `give_up` is a share: from 0 to 1.")
    own = {"tries": 1} | ({} if rest is None else {"rest": rest})
    chain = inner.RULED_WRITES if task == "sudoku" else inner.ANSWER_MAZE[0]
    if chain.name != CHAINS[task]:
        raise SystemExit(f"The chain of the task {task} is not `{CHAINS[task]}`.")
    chain = dataclasses.replace(chain, **own)
    if give_up is not None:
        # The share is an option of the chain of the question. Each other chain of the
        # task keeps the share of the method (`inner.SHARED`).
        others = tuple(item for item in chain.options if item[0] != "give_up")
        chain = dataclasses.replace(chain, options=(*others, ("give_up", give_up)))
    study = Study(task, unit, device, count, threads, copies, keep, size == "full", train == "no")
    script = module_of(HERE.parent / SCRIPTS[task], f"fine_unit_{task}")
    # A chain with no share of its own has that of the method (`inner.SHARED`).
    resting = inner.SHARED["rest"] if chain.rest is None else chain.rest
    head = f"task {task}, chain {chain.name}, unit {unit}, rest {resting}"
    head = f"{head}, tries {chain.tries}, problems {count}, compare {compare}"
    # The lines of the small size are those of the logs before the argument `size`.
    head = head if size == "small" else f"{head}, size {size}"
    # The head has the share of the stop check only with the argument `give_up`.
    head = head if give_up is None else f"{head}, give_up {give_up}"
    print(f"{head}, device {device}", flush=True)
    if task == "sudoku":
        study.script = sudoku_script(script, compare, threads, workers)
        sys.argv[1:] = SUDOKU[size].split() + [f"seeds={seeds}", f"device={device}"]
        sys.argv += ["compare=0", f"threads={threads}", f"workers={workers}"]
        sys.argv += [] if notes is None else [f"notes={notes}"]
        study.patch()
        script.main(writes=chain)
    else:
        inner.ANSWER_MAZE = (chain, *inner.ANSWER_MAZE[1:])
        wide = module_of(HERE.parent / "wide_reads" / "train.py", "fine_unit_wide_reads")
        study.script = maze_script(wide, compare, 2000, count, threads)
        sys.argv[1:] = [f"size={size}", f"seeds={seeds}", f"device={device}", "compare=0"]
        sys.argv += [f"threads={threads}"]
        study.patch()
        script.main()


if __name__ == "__main__":
    main()
