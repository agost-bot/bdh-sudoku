"""Count what a count of the answers gives as the target of the removal of candidates, in
the states that are made for one cause at a time. No training reads this script.

    python removal_count.py size=full task=sudoku seed=200 together=6000

**The question.** With the three arguments of `README.md`, two sentences that a person
wrote are left in the targets of the rule chains of Sudoku: a candidate is written if it is
the one candidate left of a cause (`sentences.single`), and what is written removes each
candidate that is never together with it (`sentences.removed`). Can a count of the answers
take the place of both, as it does for the chain `naked` (`../forced_count`)?

**The count.** A candidate is **ruled out** in a state if it is alive, an answer of the
table is inside the state, and no answer inside has the candidate (`ruled_out`). This
names no cause and no written candidate.

**The states** are those of the lesson of the count of the forced candidates, for each
cause and not only for the cells: for each cause and each part of its candidates, the
state with this part of the cause and each candidate that is not of the cause
(`answers.subset_states`). The answers are those of a lesson of `../never_both/learn.py`
with the seed: the answers of its puzzles and the answers of its count (`together`).

**The comparison.** In each state, the candidates that the count rules out against the
candidates that the sentences remove one time or more (`answers.cause_roles` with the
table of the candidates that are never together). The target of a training is the number
of times, which this script does not compare. No state has a clue or a guess.

The arguments are key=value: `size` (small or full: full), `task` (a task of
`tasks.PAIRS`: sudoku), `seed` (200), `lesson` (2000), `together` (6000) and `workers`.
The output has the head, one line for each number of candidates of the part of a cause,
and one line for all states. A line has:

- `part`: the number of candidates of the part, or "all".
- `states`: the states, and `same`: those in which the count and the sentence give the
  same candidates.
- `more`: the states in which the count rules out each candidate of the sentence and
  others, and `candidates_more`: the number of these others.
- `other`: the states in which the sentence removes a candidate that the count keeps.

The last line also has `causes`, `answers`, and `kinds`: the states with `more` by the
kind of their cause, "place" for a cause that is a place of an answer
(`sentences.one_place`) and "other" for each other cause.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for folder in ("spare_places", "other_regions", "never_both"):
    sys.path.insert(0, str(HERE.parent / folder))

import learn  # noqa: E402
import train as other  # noqa: E402

from bdh_sudoku.backtracking import answers, inner, sentences, shared  # noqa: E402

plain = learn.plain
# The most numbers of a table (states, answers) of one part of the count.
CELLS = 2**28


def ruled_out(alive, used, part=None):
    """Return for each candidate of each state if the answers of the table `used` (answers,
    candidates) rule it out (states, candidates): the candidate is alive, an answer of the
    table is inside the state, and no answer inside has the candidate. This is a count of
    answers: no cause goes into it. In a state with no answer of the table inside, no
    candidate is ruled out. The states are counted `part` at a time, which changes no
    number."""
    used = np.asarray(used, dtype=np.float32)
    alive = np.asarray(alive) > 0
    out = np.zeros(alive.shape, dtype=bool)
    if part is None:
        part = max(1, CELLS // max(1, len(used)))
    for begin in range(0, len(alive), part):
        some = alive[begin : begin + part]
        within = (((~some).astype(np.float32) @ used.T) == 0).astype(np.float32)
        count = within.sum(axis=1, keepdims=True)
        out[begin : begin + part] = some & (count > 0) & ((within @ used) == 0)
    return out


def lines_of(causes, used, never, order):
    """Return the lines of the comparison for the causes of a lesson: `used` is the table
    of its answers (answers, candidates), and `never` the table of the candidates that are
    never together in them."""
    side = order * order
    width = side**3
    states = answers.subset_states(causes, width)
    empty = np.zeros_like(states)
    roles = answers.cause_roles(states, empty, empty, causes, order, never=never, sound=False)
    said = (roles["causes"] > 0) & states
    counted = ruled_out(states, used)
    size = (~states).sum(axis=1)
    # The candidates of the part: those of the cause that are alive.
    size = len(causes[0]) - size
    more = (counted & ~said).sum(axis=1)
    fewer = (said & ~counted).sum(axis=1)
    place = sentences.one_place(causes, np.arange(width) // side)
    of_place = np.repeat(np.asarray(place, dtype=bool), len(states) // len(causes))

    def line(name, some):
        result = {"part": name, "states": int(some.sum())}
        result["same"] = int((some & (more == 0) & (fewer == 0)).sum())
        result["more"] = int((some & (more > 0) & (fewer == 0)).sum())
        result["candidates_more"] = int(more[some & (fewer == 0)].sum())
        return result | {"other": int((some & (fewer > 0)).sum())}

    lines = [line(number, size == number) for number in range(len(causes[0]) + 1)]
    last = line("all", np.ones(len(states), dtype=bool))
    last |= {"causes": len(causes), "answers": int(len(np.unique(used, axis=0)))}
    extra = (more > 0) & (fewer == 0)
    last["kinds"] = {"place": int((extra & of_place).sum()), "other": int((extra & ~of_place).sum())}
    return [*lines, last]


def main():
    options = other.options_of(sys.argv[1:])
    size_name, name = options.pop("size", "full"), options.pop("task", "sudoku")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    if name not in learn.tasks.PAIRS:
        raise SystemExit(f"There is no task `{name}`.")
    seed, lesson = int(options.pop("seed", "200")), int(options.pop("lesson", "2000"))
    together = int(options.pop("together", "6000"))
    workers = int(options.pop("workers", os.cpu_count()))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if seed < 0 or together < 0:
        raise SystemExit("The arguments `seed` and `together` are 0 or more.")
    if lesson < 1 or workers < 1:
        raise SystemExit("The arguments `lesson` and `workers` are 1 or more.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    order = size.order
    side = order * order
    boxes = plain.boxes(side)
    if not learn.tasks.has_answer(boxes, name):
        raise SystemExit(f"The task `{name}` has no answer at the {size_name} size.")
    print(
        f"{size_name} size, task {name}, seed {seed}, lesson {lesson}, together {together}",
        flush=True,
    )
    start = time.perf_counter()
    record = learn.problems_of(name, boxes, workers, together)
    found = inner.found_of(record, size, lesson, seed)
    if "failed" in found:
        raise SystemExit(f"The lesson fails: {found['failed']}")
    grids = np.asarray(found["answers"])
    if together:
        grids = np.concatenate([grids, np.asarray(record.together(size, seed))])
    used = answers.one_hot(grids, side).reshape(len(grids), -1).astype(bool)
    never = answers.never_together(grids, order)
    causes = [sorted(int(k) for k in cause) for cause in found["found"]]
    lines = lines_of(causes, used, never, order)
    lines[-1]["seconds"] = round(time.perf_counter() - start, 1)
    for line in lines:
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
