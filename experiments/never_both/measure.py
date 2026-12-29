"""Measure what the model does with a rule of the form "these two are never both in an
answer", and if such rules can be read from answers.

    python measure.py task=knight
    python measure.py task=consecutive shares=0.2,0.3,0.4,0.5

**The question.** A training of this project reads the rules of a task from answers as
**causes**: sets of candidates of which each answer has exactly one (`answers.causes`).
The digits of a cell are a cause, and so are the places of a digit in a row. A rule of the
form "these two candidates are never both in an answer" is no cause, if the two are in no
such set together: a training makes no target from it. The model itself could hold such a
rule: its block that removes candidates has a weight from each written candidate to each
other candidate. The tasks of `tasks.py` are Sudoku with such a rule: a **pair** is two
such candidates. This script counts three things.

1. **The causes** that the search finds in answers of the task, next to those of the
   rules of Sudoku.
2. **The pairs that answers show**: two candidates that no answer of a count has both,
   and that are in no found cause together (`read_pairs`). Some of them are pairs of the
   task: a rule of the task names them. Each other one is of one of two kinds. It follows
   from the rules of the task, and no answer has both: a count cannot tell it from a pair
   of the task. Or it is there by chance: the answers of the count did not have both yet.
   A pair by chance is a wrong rule, and an answer with both its candidates would have no
   place under it: `misfits` counts such answers among other answers of the task. Only an
   answer with both candidates says that a pair is one by chance (`in_test`, `possible`).
   The causes are found once, in the answers of `lesson`, and each count has these causes.
3. **The runs of the model of Sudoku** on puzzles of the task with one answer. The model
   is the hand-written model with the rules of Sudoku (`shared.build`), which is what the
   causes of the answers give if the search finds the causes of Sudoku and no more. It
   knows no pair: a grid that it ends with fits the rules of Sudoku, and can have a pair.

The arguments are key=value: `size` (small, 4 by 4 cells, or full, 9 by 9: full), `task`
(a task of `tasks.PAIRS`: knight), `seed` (0), `answers` (the answers of the largest
count: 16000), `counts` (the counts of answers, with commas: `COUNTS`), `lesson` (the
answers of the search for the causes, and of the pairs for the puzzles: 2000), `test`
(the other answers for `misfits`: 4000), `puzzles` (the puzzles of each set: 500),
`shares` (the sets of puzzles, each with a share of the cells that keep a clue if the
puzzle has one answer with fewer: 0 is as few clues as the search finds;
0,0.2,0.3,0.4,0.5,0.6,0.7), `workers` and `threads`.

The lines of the output:

- `pairs`: the pairs of the task, `inside` (those that are in a cause of Sudoku together:
  a rule of Sudoku has them already) and `new` (the others).
- `causes`: the answers of the search, the causes that it finds, and how many of them
  the rules of Sudoku name.
- a line for each count: `found` (the pairs that the answers show), `task` (those that
  are pairs of the task), `other` (the others), `misfits` (the answers of the test with
  both candidates of a found pair) and `in_test` (the other pairs that an answer of the
  test has both candidates of: these are pairs by chance). If 200 of the other pairs or
  fewer are left then, a search says what each of them is (`tasks.with_both`):
  `possible` (it finds an answer of the task with both candidates: a pair by chance),
  `never` (it ends with none: no answer of the task has both, so the pair is a rule that
  follows from the rules of the task) and `unsure` (it took too long).
- a line for each set of puzzles: `clues` (the mean number), `fewest` and `most` (the
  smallest and the largest number of clues of a puzzle), `one_sudoku` (the puzzles
  with one answer by the rules of Sudoku alone), the runs of the model (`stopped`,
  `grid`: the runs that end with a grid that fits the rules of Sudoku and the clues;
  `answer`: those of them that are the answer of the puzzle; `wrong`: those of them with
  a pair of the task; `guesses`: the mean number of guesses), and `cut`: the puzzles
  whose answer has both candidates of a pair that the answers of the lesson show.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "other_regions"))

import tasks  # noqa: E402
import train as other  # noqa: E402

from bdh_sudoku.backtracking import answers, inner, shared  # noqa: E402

plain = tasks.plain
# The largest number of pairs that get a search for an answer with both, and the largest
# number of searches of a pair (`tasks.with_both`).
CHECKED = 200
TRIES = 200
# The counts of answers of a run without the argument `counts`.
COUNTS = "50,100,200,500,1000,2000,4000,8000,16000"


def read_pairs(grids, causes, side):
    """Return the pairs of candidates that no grid has both, and that are in no cause
    together: each pair once, with the smaller candidate first, in their order. A
    candidate that no grid has is in a pair with each candidate outside its causes."""
    hot = answers.one_hot(grids, side).reshape(len(grids), -1).astype(np.float32)
    free = (hot.T @ hot) == 0
    for cause in causes:
        index = np.array(sorted(cause))
        free[np.ix_(index, index)] = False
    first, second = np.nonzero(np.triu(free, 1))
    return list(zip(first.tolist(), second.tolist(), strict=True))


def new_pairs(pairs, rules):
    """Return the pairs of a task that are in no rule of Sudoku together, in their order:
    a rule that has both candidates of a pair says already that an answer has one of them
    at most."""
    together = {
        (first, second) for rule in rules for first in rule for second in rule if first < second
    }
    return [pair for pair in pairs if pair not in together]


def runs_of(model, quiz, solved, pairs, boxes, threads, before=None, rounds=False):
    """Return the counts of the runs of a model on puzzles of a task, and the runs
    (`train.runs`): `stopped`; `grid`, the runs that end with a grid that fits the rules
    of Sudoku and the clues; `answer`, those of them that are the answer of the puzzle;
    `wrong`, those of them with a pair of the task; and `guesses`, the mean number of
    guesses. With `before`, the runs of another model, also `same_run`: the runs that end
    as its run does, with its numbers of guesses and of rounds. With `rounds`, also
    `rounds`: the mean number of rounds of a run (`train.runs`)."""
    facts, result = other.runs(model, quiz, boxes, threads, before)
    grid = (result.rounds > 0) & result.done & ~result.failed
    grid &= plain.fits(result.digits, boxes, quiz)
    same = grid & (result.digits == solved).all(axis=1)
    wrong = grid & (tasks.broken(result.digits, pairs, len(boxes)) > 0)
    line = {"stopped": facts["stopped"], "grid": int(grid.sum()), "answer": int(same.sum())}
    line |= {"wrong": int(wrong.sum()), "guesses": facts["guesses"]}
    if before is not None:
        line["same_run"] = facts["same_run"]
    if rounds:
        line["rounds"] = facts["rounds"]
    return line, result


def main():
    options = other.options_of(sys.argv[1:])
    size_name = options.pop("size", "full")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    name, seed = options.pop("task", "knight"), int(options.pop("seed", "0"))
    if name not in tasks.PAIRS:
        raise SystemExit(f"There is no task `{name}`.")
    most = int(options.pop("answers", "16000"))
    counts = options.pop("counts", COUNTS).split(",")
    counts = [int(number) for number in counts]
    lesson, test = int(options.pop("lesson", "2000")), int(options.pop("test", "4000"))
    count = int(options.pop("puzzles", "500"))
    shares = options.pop("shares", "0,0.2,0.3,0.4,0.5,0.6,0.7").split(",")
    shares = [float(share) for share in shares]
    workers = int(options.pop("workers", os.cpu_count()))
    threads = int(options.pop("threads", os.cpu_count()))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    numbers = {"answers": most, "lesson": lesson, "test": test, "puzzles": count}
    for key, number in (numbers | {"workers": workers, "threads": threads}).items():
        if number < 1:
            raise SystemExit(f"The argument `{key}` is 1 or more.")
    if seed < 0 or seed >= 1000:
        raise SystemExit("The argument `seed` is 0 or more, and under 1000.")
    if min(counts) < 1 or max(counts) > most or lesson > most:
        raise SystemExit("A count and the lesson have 1 answer or more, and `answers` at most.")
    if sorted(set(counts)) != counts or len(set(shares)) < len(shares):
        raise SystemExit("The counts go up, and no share is there twice.")
    if min(shares) < 0 or max(shares) > 1:
        raise SystemExit("A share of `shares` is from 0 to 1.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    side, boxes = size.order**2, plain.boxes(size.order**2)
    if not tasks.has_answer(boxes, name):
        raise SystemExit(f"The task `{name}` has no answer at the {size_name} size.")
    head = f"{size_name} size, task {name}, seed {seed}, answers {most}, lesson {lesson}"
    head = f"{head}, test {test}"
    print(f"{head}, puzzles {count}, shares {','.join(map(str, shares))}", flush=True)
    pairs = tasks.PAIRS[name](side)
    rules = [sorted(rule) for rule in plain.rules(boxes)]
    named = {tuple(rule) for rule in rules}
    new = new_pairs(pairs, rules)
    line = {"pairs": len(pairs), "inside": len(pairs) - len(new), "new": len(new)}
    print(json.dumps(line), flush=True)
    start = time.perf_counter()
    grids = tasks.puzzles(boxes, name, most, seed, "training", 1.0, 1.0, workers)[1]
    others = tasks.puzzles(boxes, name, test, seed, "test", 1.0, 1.0, workers)[1]
    seen = {grid.tobytes() for grid in grids}
    line = {"answers": most, "different": len(seen), "test": test}
    line["test_seen"] = sum(grid.tobytes() in seen for grid in others)
    print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
    try:
        found, _ = answers.causes(grids[:lesson], size.order, limit=2000)
        found = [sorted(cause) for cause in found]
        line = {"causes": {"answers": lesson, "found": len(found)}}
        line["causes"]["named"] = sum(tuple(cause) in named for cause in found)
    except answers.TooFew as error:
        found, line = None, {"causes": {"answers": lesson, "found": None, "reason": str(error)}}
    print(json.dumps(line), flush=True)
    if found is None:
        raise SystemExit("The search for the causes needs more answers.")
    true, rng = set(new), np.random.default_rng([seed, 77])
    hot = answers.one_hot(others, side).reshape(len(others), -1).astype(np.float32)
    in_test = (hot.T @ hot) > 0
    for number in counts:
        start = time.perf_counter()
        mine = read_pairs(grids[:number], found, side)
        chance = [pair for pair in mine if pair not in true]
        line = {"count": number, "found": len(mine), "task": len(mine) - len(chance)}
        line |= {"other": len(chance)}
        line["misfits"] = int((tasks.broken(others, mine, side) > 0).sum())
        rest = [pair for pair in chance if not in_test[pair]]
        line["in_test"] = len(chance) - len(rest)
        if len(rest) <= CHECKED:
            checks = [tasks.with_both(*pair, boxes, pairs, rng, TRIES) for pair in rest]
            line["possible"] = sum(grid is not None for grid, _ in checks)
            line["never"] = sum(grid is None and sure for grid, sure in checks)
            line["unsure"] = sum(not sure for _, sure in checks)
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
    learned = read_pairs(grids[:lesson], found, side)
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    for place, share in enumerate(shares):
        start = time.perf_counter()
        quiz, solved = tasks.puzzles(
            boxes, name, count, seed + 1000 * (place + 1), "comparison", share, share, workers
        )
        clues = (quiz > 0).sum(axis=1)
        line = {"share": share, "puzzles": count, "clues": round(float(clues.mean()), 2)}
        line |= {"fewest": int(clues.min()), "most": int(clues.max())}
        line["one_sudoku"] = sum(plain.solutions(puzzle, boxes) == 1 for puzzle in quiz)
        line |= runs_of(model, quiz, solved, pairs, boxes, threads)[0]
        line["cut"] = int((tasks.broken(solved, learned, side) > 0).sum())
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
