"""Count where a rule stops the draw of the answers of the count of the pairs.

    python stop_count.py size=full task=knight seed=0 answers=20000 orders=100

**The question.** With `together`, a lesson gets a number of answers more for its count of
the candidates that are never together (`../never_both/learn.py`). This number is set
by hand for each task: 2,000 at the small size, 6,000 for the plain Sudoku of the full
size, 16,000 for the task `knight` and 8,000 for the task `consecutive`. The runs of the
task `king` took the number of `knight`. With too few answers the table has pairs by
chance: two candidates that an answer can have both, and that no answer of the count has.
This script counts what a rule that reads only the answers gives in the place of the
number. It trains nothing, and no training reads it.

**The rule.** The answers come one after the other, and the script looks at the table after
each `step` answers. The last look comes after the last answer: after fewer than `step`
answers, if `step` does not divide their number. A look finds a change if one of its
answers has two candidates that no answer before these answers has both. `last` is the
number of answers at the last look that finds a change: it is not the number of the answer
with the new pair, which can be up to `step` - 1 smaller. The draw stops at the first look
at which the number of answers is `times` * `last` or more. So `last` and a stop are
multiples of `step`, or the number of all the answers. `step` is a number set by hand, as
`times` is: with a larger `step`, `last` is as large or larger, and so is a stop.

**The count.** The script draws `answers` answers of the kind `count` of the seed
(`tasks.puzzles`): the first of them are the answers more of a lesson of that seed. A
lesson also counts the answers of its own puzzles, and this script does not draw them. The
first line of the output has the table of all the answers of the script:

- `answers` and `different`: the answers, and how many of them are different.
- `pairs`: the pairs of candidates that no answer has both, and `outside`: those of them
  with no cause of Sudoku that has both. These are `pairs` and `outside` of a line of
  `learn.py`.
- `task`: the pairs of the rule of the task with no cause that has both (`tasks.PAIRS`).
  No answer has both candidates of such a pair, so `outside` is this number or more. If the
  two are the same, the table has the pairs of the rules of the task and no other pair.
  The script reads the rules for this one number.
- `last`: the number of answers at the last change of the table, for the answers in the
  order of the draw. From this answer on, the table is the table of all the answers.
- `orders`: the random orders of the same answers that the script tries, and
  `last_orders`: the smallest, the middle and the largest `last` of these orders.

Then one line for each value of `times` (`TIMES`):

- `stop`: the number of answers at which the rule stops, for the answers in the order of
  the draw, and `left`: the pairs of the table at the stop that the table of all the
  answers does not have. These are pairs by chance, of two different candidates. Without a
  stop before the last answer, both are null. A stop at the last answer does not count: the
  table there is the table of all the answers for sure, so such a stop says nothing of the
  rule. An order with no stop is thus an order that does not stop before the last answer.
- `stops`: the random orders in which the rule stops before the last answer. `least`,
  `median` and `most` are the smallest, the middle and the largest stop of these, `wrong`
  is how many of them stop with one pair left or more, and `most_left` is the most pairs
  that one of them has left. The middle of an even number of stops is the mean of the two
  middle ones (`middle`).

The random orders say how much a stop depends on the order of the answers. They are
orders of one set of answers, and not other draws.

The arguments are key=value: `size` (small or full: full), `task` (a task of
`tasks.PAIRS`: sudoku), `seed` (0), `answers` (20000), `orders` (100), `step` (50) and
`workers`.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "never_both"))
import tasks  # noqa: E402

from bdh_sudoku.backtracking import answers  # noqa: E402

plain = tasks.plain
SIDES = {"small": 4, "full": 9}
# The values of `times` of the rule that the script counts.
TIMES = (2, 3, 4, 8)


def together(used):
    """Return for each two candidates if an answer has both (candidates, candidates).
    `used` has the candidates of each answer (answers, candidates), as 0 and 1."""
    used = np.asarray(used, dtype=np.float32)
    return (used.T @ used) > 0


def middle(numbers):
    """Return the middle one of some numbers (`np.median`): a whole number as an int, and
    a number with a half as it is."""
    value = float(np.median(numbers))
    return int(value) if value.is_integer() else value


def stops_of(used, times, step):
    """Return where the rule stops for each value of `times`, for the answers `used` in
    their order: the number of answers at the stop, and the pairs of two different
    candidates that no answer up to the stop has both and an answer after it has. A value
    with no stop before the last answer has (None, None). Return also the number of answers
    at the last look that finds a change of the table."""
    used = np.asarray(used, dtype=np.float32)
    every = together(used)
    seen = np.zeros_like(every)
    last, open_ones, found = 0, sorted(times), {}
    for begin in range(0, len(used), step):
        part = used[begin : begin + step]
        new = seen | together(part)
        count = begin + len(part)
        if (new != seen).any():
            last = count
        seen = new
        for value in list(open_ones):
            if count >= value * last and count < len(used):
                # A candidate that no answer has yet is no pair with itself.
                found[value] = (count, int(np.triu(seen != every, 1).sum()))
                open_ones.remove(value)
    return {value: found.get(value, (None, None)) for value in times}, last


def lines_of(grids, causes, pairs, side, orders, step, seed):
    """Return the lines of the output for the answers `grids` (answers, cells): the line of
    the table of all of them, and one line for each value of `TIMES`. `causes` are the
    causes of Sudoku, and `pairs` the pairs of the rule of the task: both are read for
    `outside` and `task` only."""
    used = answers.one_hot(grids, side).reshape(len(grids), -1).astype(np.float32)
    never = ~together(used)
    np.fill_diagonal(never, False)
    inside = np.zeros_like(never)
    for cause in causes:
        inside[np.ix_(cause, cause)] = True
    apart = sum(not inside[first, second] for first, second in pairs)
    first, last = stops_of(used, TIMES, step)
    rng = np.random.default_rng(seed)
    tried = [stops_of(used[rng.permutation(len(used))], TIMES, step) for _ in range(orders)]
    lasts = np.array([one[1] for one in tried])
    lines = [
        {
            "answers": len(grids), "different": len(np.unique(grids, axis=0)),
            "pairs": int(never.sum()) // 2, "outside": int((never & ~inside).sum()) // 2,
            "task": int(apart), "last": last, "orders": orders,
        }
    ]
    if orders:
        lines[0]["last_orders"] = [int(lasts.min()), middle(lasts), int(lasts.max())]
    for value in TIMES:
        ended = [one[0][value] for one in tried if one[0][value][0] is not None]
        stops = np.array([stop for stop, _ in ended])
        line = {"times": value, "stop": first[value][0], "left": first[value][1]}
        line |= {"stops": len(ended)}
        if ended:
            line |= {
                "least": int(stops.min()), "median": middle(stops),
                "most": int(stops.max()), "wrong": sum(left > 0 for _, left in ended),
                "most_left": max(left for _, left in ended),
            }
        lines.append(line)
    return lines


def main():
    options = {}
    for argument in sys.argv[1:]:
        key, mark, value = argument.partition("=")
        if not mark or not key or not value:
            raise SystemExit(f"The argument `{argument}` is not key=value.")
        if key in options:
            raise SystemExit(f"The argument `{key}` is there twice.")
        options[key] = value
    size = options.pop("size", "full")
    if size not in SIDES:
        raise SystemExit("The argument `size` is small or full.")
    name = options.pop("task", "sudoku")
    if name not in tasks.PAIRS:
        raise SystemExit(f"There is no task `{name}`.")
    numbers = {"seed": 0, "answers": 20_000, "orders": 100, "step": 50}
    numbers["workers"] = min(8, os.cpu_count() or 1)
    for key in numbers:
        text = options.pop(key, str(numbers[key]))
        if not text.isdigit():
            raise SystemExit(f"The argument `{key}` is a whole number of 0 or more.")
        numbers[key] = int(text)
    if options:
        raise SystemExit(f"There is no argument `{sorted(options)[0]}`.")
    for key in ("answers", "step", "workers"):
        if numbers[key] < 1:
            raise SystemExit(f"The argument `{key}` is 1 or more.")
    side, seed, count = SIDES[size], numbers["seed"], numbers["answers"]
    boxes = plain.boxes(side)
    if not tasks.has_answer(boxes, name):
        raise SystemExit(f"The task `{name}` has no answer at the {size} size.")
    text = f"{size} size, task {name}, seed {seed}, answers {count}"
    print(f"{text}, orders {numbers['orders']}, step {numbers['step']}", flush=True)
    start = time.perf_counter()
    grids = tasks.puzzles(boxes, name, count, seed, "count", 1.0, 1.0, numbers["workers"])[1]
    drawn = time.perf_counter() - start
    lines = lines_of(
        grids, plain.rules(boxes), tasks.PAIRS[name](side), side, numbers["orders"],
        numbers["step"], seed,
    )
    lines[0]["draw_seconds"] = round(drawn, 1)
    lines[-1]["seconds"] = round(time.perf_counter() - start, 1)
    for line in lines:
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
