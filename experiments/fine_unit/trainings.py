"""Train a chain with whole numbers, and make a second model of the same training with the
weights of its last stage in fine steps.

    python trainings.py task=sudoku seeds=400,401,402 device=cuda threads=4
    python trainings.py task=maze seeds=30,31 rest=0.0 device=cuda threads=4

**The question.** A training of a chain ends with whole numbers: one set of weights after
the other is pulled to whole numbers and rounded (`stages` of `inner.learn`). The training
stops if the model is wrong after a stage. In the logs of `../removal_from_count`, 9 of 21
trainings of the chain `writes` of the Sudoku stopped in the last stage. If the weights of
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
copy it makes the second model (`fine.placed`, `fine.wire`). Each other learned chain of
the task has its whole numbers in the second model if its training is solved, and its
hand-written weights if not.

**The checks of the second model**, each with its number in the part `fine` of the line of
a seed:

1. `fits`: its inner neurons in use fit into the places of the model. A second model
   that does not fit has the check 2 only, with the neurons of the training: this says if
   the places are all that it lacks.
2. `lesson`, `test`: the examples of the training and of its test (`fine.example_errors`),
   with the outputs of the pairs. `wrong` counts the examples with an error of a sum of
   half a unit or more, and `largest` is the largest error, as a share of the unit.
   `nearest` is for the maze, whose pairs are inner neurons with no target: how near a
   sum of a pair comes to its threshold, as a share of the unit.
3. `problems`: the model runs on made-up problems (`fine.texts`), some with no answer.
   `right` counts the runs that stop with the verdict of the hand-written model: an answer
   or none. For the Sudoku, a grid must also fit the rules and the clues. The Sudoku of
   16 cells takes no guess back in these problems, and the maze does.
4. `closest`: in these runs, how near the sum of a pair comes to its threshold, as a share
   of the unit (`fine.closest`): `on` for the rounds with the step, `off` for the others.
5. `script`: the check by runs of the training script of the task, on problems with an
   answer each. For the Sudoku: the puzzles of its comparison. For the maze: the mazes of
   the acceptance of `../wide_reads/train.py`.

`passes` is true with each of these: the model fits; no example of the lesson or of the
test is wrong, with a largest error below 0.4 and a nearest sum of 0.1 or more; each
problem is right; each sum of a pair in the runs stays 0.1 of the unit or more from its
threshold; and each run of the check of the script is good. These numbers were fixed
before the first run.

The part `whole` of the line has the checks 3 and 5 for the model with the whole numbers
of the same training, if the training gave some.

The arguments are key=value: `task` (sudoku or maze: sudoku), `seeds` (0), `device` (cpu,
or cuda for the graphics card), `unit` (65536), `rest` (the share of the examples in which
an inner neuron rests in the first part of the training: that of the chain without the
argument), `problems` (300), `compare` (the puzzles or mazes of the check of the script:
2000 for the Sudoku, 200 for the maze), `threads` (4) and `workers` (4, for the puzzles of
the Sudoku).
"""

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from bdh_sudoku.backtracking import fast, fine, inner, shared, trained

HERE = Path(__file__).resolve().parent
# The chain of the question of each task, and the training script.
CHAINS = {"sudoku": "writes", "maze": "moves"}
# The blocks of the last stage of the whole numbers of each chain: their neurons are the
# pairs of the second model.
LAST = {"sudoku": ("writes",), "maze": ("move",)}
SCRIPTS = {"sudoku": "never_both/learn.py", "maze": "maze_ways/train.py"}
# The arguments of the small runs of `../removal_from_count`, without the seed.
SUDOKU = "size=small task=sudoku share=0.0 marks=1 forced=1 together=2000 ruled=1 pool=8"
# The limits of the check `passes`.
LARGEST, NEAR = 0.4, 0.1
# The seed of the made-up problems of a seed s is PROBLEMS + s.
PROBLEMS = fine.SEED + 100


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


def closest_of(model, task, kernel, unit, texts, runs, names, threads):
    """Return how near the sums of the pairs of some groups come to their thresholds in
    some runs, as shares of the unit of the pairs (`fine.closest`): the smallest of each
    kind for each group, or None if no round is of the kind."""
    on = int(np.ravel(model.groups[f"{task}.on"])[0])
    near = fine.closest(kernel, texts, runs.rounds, on, threads)
    line, low = {}, list(kernel.model.low)
    for name in names:
        places = [low.index(neuron) for neuron in np.ravel(model.groups[f"{task}.{name}"])]
        part = near[places]
        line[name] = {
            kind: None if not (part[:, column] >= 0).any()
            else round(float(part[part[:, column] >= 0, column].min()) / unit, 4)
            for column, kind in enumerate(("on", "off"))
        }
    return line


class Study:
    """The trainings of the chain of the question of one run of `inner.train`."""

    def __init__(self, task, unit, device, count, compare, threads, workers):
        self.task, self.unit, self.device = task, unit, device
        self.count, self.compare, self.threads, self.workers = count, compare, threads, workers
        self.trainings, self.examples = [], []
        self.learn, self.train, self.made = inner.learn, inner.train, inner.examples
        self.script = None

    def patch(self):
        inner.learn, inner.train, inner.examples = self.learned, self.trained, self.given

    def mine(self, layout):
        return (layout.task, layout.chain.name) == (self.task, CHAINS[self.task])

    def given(self, layout, roles):
        """Keep the examples of the chain: `inner.train` makes those of the lesson and then
        those of its test, before the training."""
        made = self.made(layout, roles)
        if self.mine(layout):
            self.examples.append(made)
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

        tables, facts = self.learn(layout, given, targets, keep=keep, **options)
        one = {"layout": layout, "given": given, "targets": targets, "copies": copies}
        one |= {"seed": options.get("seed"), "facts": facts, "fits": tables is not None}
        self.trainings.append(one)
        return tables, facts

    def trained(self, size, model, tasks, chains, **options):
        """Run the trainings of a seed, and print the lines of the second model."""
        self.trainings.clear()
        self.examples.clear()
        learned, facts = self.train(size, model, tasks, chains, **options)
        seed = options["seed"]
        texts = fine.texts(self.task, size, self.count, PROBLEMS + seed)
        read = model.groups[fine.READ[self.task]]
        hand = shared.run(fast.FastKernel(model), texts, read, shared.ROUNDS, self.threads)
        line = {"seed": seed, "model": "hand", "summary": fine.summary(texts, hand)}
        line["script"] = self.script(model, fast.FastKernel, seed, size)
        print(json.dumps(line), flush=True)
        solved = {fact["chain"]: fact["exact"] for fact in facts}
        for one in self.trainings:
            line = {"seed": seed, "training": one["seed"], "chain": CHAINS[self.task]}
            line |= {"solved": solved}
            line["whole"] = self.whole(size, model, learned, facts, texts, hand, seed)
            line["fine"] = self.second(size, model, learned, one, texts, hand, seed)
            print(json.dumps(line), flush=True)
        self.trainings.clear()
        self.examples.clear()
        return learned, facts

    def whole(self, size, model, learned, facts, texts, hand, seed):
        """Return the checks of the model with the whole numbers of the training."""
        chain = next(fact for fact in facts if fact["chain"] == CHAINS[self.task])
        line = {"exact": chain["exact"], "tried": chain.get("tried")}
        line |= {key: chain[key] for key in ("in_use", "places") if key in chain}
        if not chain["exact"]:
            return line | {"passes": False}
        wired = inner.wire(model, learned, size)
        kernel = fine.Kernel(wired)
        line["problems"], _ = problems_of(self.task, size, hand, kernel, texts, self.threads)
        line["script"] = self.script(wired, fine.Kernel, seed, size)
        good = line["problems"]["right"] == len(texts) and line["script"]["good"]
        return line | {"passes": bool(good)}

    def second(self, size, model, learned, one, texts, hand, seed):
        """Return the checks of the model with the weights of the last stage of a training
        in fine steps (the text at the head of the file)."""
        import torch

        layout, facts, pairs = one["layout"], one["facts"], LAST[self.task]
        line = {"unit": self.unit, "stages": [names for names, _ in one["copies"]]}
        line |= {"stopped": facts.get("stopped"), "rounds": facts.get("rounds")}
        last = [tables for names, tables in one["copies"] if names == sorted(pairs)]
        if not last:
            return line | {"failed": "The training has no copy of its last stage.", "passes": False}
        device = trained._device(self.device)
        # The examples of the lesson that the copies get wrong, by the limit of a training.
        line["copy_mistakes"] = {}
        for name, copy in (("first", one["copies"][0][1]), ("last", last[-1])):
            used = {key: torch.as_tensor(table, device=device) for key, table in copy.items()}
            given = {key: torch.as_tensor(v, device=device) for key, v in one["given"].items()}
            goals = {key: torch.as_tensor(v, device=device) for key, v in one["targets"].items()}
            far = inner._mistakes(
                layout, used, given, goals, inner.FAR, torch.float32, inner._part(used)
            )
            line["copy_mistakes"][name] = int(far.sum())
            del used, given, goals, far
        try:
            wide = fine.stepped(layout, last[-1], self.unit, pairs)
            tables, line["in_use"] = fine.placed(layout, last[-1], self.unit, pairs)
        except ValueError as error:
            return line | {"failed": str(error), "passes": False}
        narrow = layout.narrow()
        line["places"] = {"+".join(pool): narrow.places(pool) for pools in narrow.pools.values()
                          for pool in pools}
        line["fits"] = tables is not None
        sets = [("lesson", (one["given"], one["targets"]))]
        if len(self.examples) >= 2:
            sets.append(("test", self.examples[1]))
        good = True
        for name, (given, goals) in sets:
            # A model that does not fit has the check of its examples with the neurons of
            # the training: this says if the places are all that it lacks.
            form = (narrow, tables) if line["fits"] else (layout, wide)
            count, wrong, largest, nearest = fine.example_errors(
                *form, self.unit, given, goals, device, pairs
            )
            line[name] = {"examples": count, "wrong": wrong, "largest": round(largest, 4)}
            line[name]["nearest"] = None if nearest is None else round(nearest, 4)
            good = good and wrong == 0 and largest < LARGEST
            good = good and (nearest is None or nearest >= NEAR)
        if not line["fits"]:
            return line | {"passes": False}
        whole = {name: table for (task, name), table in learned.items() if task == self.task}
        whole |= narrow.split(tables)
        groups = [group for name in pairs for group in trained.block_of(self.task, name).targets]
        try:
            wired = fine.wire(model, self.task, whole, self.unit, pairs)
            kernel = fine.Kernel(wired)
        except (OverflowError, ValueError) as error:
            return line | {"failed": str(error), "passes": False}
        line["problems"], runs = problems_of(self.task, size, hand, kernel, texts, self.threads)
        if runs is not None:
            line["closest"] = closest_of(
                model, self.task, kernel, self.unit, texts, runs, groups, self.threads
            )
        line["script"] = self.script(wired, fine.Kernel, seed, size)
        near = [value for both in line.get("closest", {}).values() for value in both.values()]
        good = good and line["problems"]["right"] == len(texts) and line["script"]["good"]
        good = good and runs is not None and all(v is None or v >= NEAR for v in near)
        return line | {"passes": bool(good)}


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


def maze_script(wide, count, lesson, threads):
    """Return the check by runs of the maze: the acceptance of `../wide_reads/train.py`
    for a seed, on mazes with a way each. A run is good if it stops with a way from the
    start to the goal, by links of the ways of the mazes of the acceptance. The function
    of that script reads the moves of a run, so it gets the kernel of the model."""

    def check(model, kernel, seed, size):
        good_runs = wide.problems_of("maze", size, count, lesson, seed)
        kept, wide.FastKernel = wide.FastKernel, kernel
        try:
            good = good_runs(model, threads)
        finally:
            wide.FastKernel = kept
        return {"mazes": count, "ways": good, "good": good == count}

    return check


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        raise SystemExit("An argument is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    task, device = options.pop("task", "sudoku"), options.pop("device", "cpu")
    if task not in CHAINS:
        raise SystemExit("The argument `task` is sudoku or maze.")
    if device not in ("cpu", "cuda"):
        raise SystemExit("The argument `device` is cpu or cuda.")
    seeds, unit = options.pop("seeds", "0"), int(options.pop("unit", "65536"))
    rest = options.pop("rest", None)
    count = int(options.pop("problems", "300"))
    compare = int(options.pop("compare", "2000" if task == "sudoku" else "200"))
    threads, workers = int(options.pop("threads", "4")), int(options.pop("workers", "4"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if min(unit, count, compare, threads, workers) < 1:
        raise SystemExit("The numbers of the arguments are 1 or more.")
    own = {"tries": 1} | ({} if rest is None else {"rest": float(rest)})
    chain = inner.RULED_WRITES if task == "sudoku" else inner.ANSWER_MAZE[0]
    if chain.name != CHAINS[task]:
        raise SystemExit(f"The chain of the task {task} is not `{CHAINS[task]}`.")
    chain = dataclasses.replace(chain, **own)
    study = Study(task, unit, device, count, compare, threads, workers)
    script = module_of(HERE.parent / SCRIPTS[task], f"fine_unit_{task}")
    head = f"task {task}, chain {chain.name}, unit {unit}, rest {chain.rest}"
    head = f"{head}, tries {chain.tries}, problems {count}, compare {compare}"
    print(f"{head}, device {device}", flush=True)
    if task == "sudoku":
        study.script = sudoku_script(script, compare, threads, workers)
        sys.argv[1:] = SUDOKU.split() + [f"seeds={seeds}", f"device={device}", "compare=0"]
        sys.argv += [f"threads={threads}", f"workers={workers}"]
        study.patch()
        script.main(writes=chain)
    else:
        inner.ANSWER_MAZE = (chain, *inner.ANSWER_MAZE[1:])
        wide = module_of(HERE.parent / "wide_reads" / "train.py", "fine_unit_wide_reads")
        study.script = maze_script(wide, compare, 2000, threads)
        sys.argv[1:] = ["size=small", f"seeds={seeds}", f"device={device}", "compare=0"]
        sys.argv += [f"threads={threads}"]
        study.patch()
        script.main()


if __name__ == "__main__":
    main()
