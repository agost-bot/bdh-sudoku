"""Count if the puzzles of the runs of `learn.py` are new for its training.

    python overlap.py task=knight seed=0 compare=500 share=0.0

`learn.py` trains the chains of the rules on the puzzles of a lesson and checks them with
a fifth as many other puzzles. Then it runs the learned model on `compare` puzzles more.
This script makes the puzzles of these runs again, and the answers of the puzzles of the
lesson and of the check, and it counts how many of the first are among the others. No
training reads it.

The answer of a puzzle does not depend on its clues: `tasks.puzzles` draws the grid of a
puzzle first, from the random numbers of its seed, its kind and its number, and takes the
clues out after. So the answers of a lesson are those of the same draw with each cell as
a clue, which needs no search for the clues. A puzzle of a lesson keeps a share of 0.3 to
0.6 of its cells as clues (`tasks.puzzles`): `least` is the fewest clues that this gives.

A training with the argument `together` of `learn.py` also counts this number of answers
of the kind `count`. With the argument `together` here, these answers count too.

The arguments are key=value: `size` (small or full: full), `task` (knight), `seed` (0),
`lesson` (2000), `compare` (500), `share` (0.0), `together` (0) and `workers`. The line of
the output:

- `puzzles`, and `clues`, `fewest` and `most`: the mean, the smallest and the largest
  number of clues of the puzzles of the runs.
- `lesson` and `check`: the puzzles of the lesson and of its check, and `least`: the
  fewest clues that a puzzle of them keeps.
- `fewer`: the puzzles of the runs with fewer clues than `least`. Such a puzzle is no
  puzzle of the lesson or of the check.
- `answers_seen`: the puzzles of the runs whose answer is the answer of a puzzle of the
  lesson or of the check, or an answer of the count. A puzzle has one answer, so a puzzle
  of the runs with another answer is no puzzle of the lesson or of the check.
- `different`: the different answers of the puzzles of the runs, of the lesson and of
  the check, and with `together` those of the count.
- `together`, with the argument: the answers of the count, and `check_seen`: the answers
  of the puzzles of the check that are answers of the lesson or of the count. The guard of
  a lesson reads the answers of the check: it tests the table of the count with those of
  them that the count did not get.
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "other_regions"))

import tasks  # noqa: E402
import train as other  # noqa: E402

from bdh_sudoku.backtracking import inner, shared  # noqa: E402

plain = tasks.plain
# The smallest share of the cells of a puzzle of a lesson that keep a clue: the `least`
# of `tasks.puzzles` without the argument.
LEAST = 0.3


def counts_of(layout, name, seed, lesson, count, share, workers=1, together=0):
    """Return the line of the script for a layout of regions (see the module)."""
    cells = len(layout) ** 2
    runs = (count, seed + 1000, "comparison", share, share, workers)
    quiz, solved = tasks.puzzles(layout, name, *runs)
    check = max(1, lesson // 5)
    first = tasks.puzzles(layout, name, lesson, seed, "training", 1.0, 1.0, workers)[1]
    second = tasks.puzzles(layout, name, check, seed, "test", 1.0, 1.0, workers)[1]
    groups = [first, second]
    if together:
        # The answers of the count of `learn.py`: those of the kind `count` of the seed.
        groups.append(tasks.puzzles(layout, name, together, seed, "count", 1.0, 1.0, workers)[1])
    seen = {grid.tobytes() for some in groups for grid in some}
    more = {}
    if together:
        counted = {grid.tobytes() for some in (first, groups[2]) for grid in some}
        more = {"together": together}
        more["check_seen"] = sum(grid.tobytes() in counted for grid in second)
    clues = (quiz > 0).sum(axis=1)
    least = int(round(LEAST * cells))
    return {
        "puzzles": count, "clues": round(float(clues.mean()), 2),
        "fewest": int(clues.min()), "most": int(clues.max()),
        "lesson": lesson, "check": check, "least": least,
        "fewer": int((clues < least).sum()),
        "answers_seen": sum(grid.tobytes() in seen for grid in solved),
        "different": [len({grid.tobytes() for grid in some}) for some in (solved, *groups)],
    } | more


def main():
    options = other.options_of(sys.argv[1:])
    size_name, name = options.pop("size", "full"), options.pop("task", "knight")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    if name not in tasks.PAIRS:
        raise SystemExit(f"There is no task `{name}`.")
    seed, lesson = int(options.pop("seed", "0")), int(options.pop("lesson", "2000"))
    count, share = int(options.pop("compare", "500")), float(options.pop("share", "0.0"))
    workers, together = int(options.pop("workers", os.cpu_count())), options.pop("together", "0")
    together = int(together)
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if not 0 <= seed < 1000:
        raise SystemExit("The argument `seed` is 0 or more, and under 1000.")
    if together < 0:
        raise SystemExit("The argument `together` is 0 or more.")
    for key, number in {"lesson": lesson, "compare": count, "workers": workers}.items():
        if number < 1:
            raise SystemExit(f"The argument `{key}` is 1 or more.")
    if not 0 <= share <= 1:
        raise SystemExit("The argument `share` is from 0 to 1.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    boxes = plain.boxes(size.order**2)
    if not tasks.has_answer(boxes, name):
        raise SystemExit(f"The task `{name}` has no answer at the {size_name} size.")
    head = f"{size_name} size, task {name}, seed {seed}, lesson {lesson}, compare {count}"
    head = f"{head}, share {share}"
    print(f"{head}, together {together}" if together else head, flush=True)
    start = time.perf_counter()
    line = counts_of(boxes, name, seed, lesson, count, share, workers, together)
    print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
