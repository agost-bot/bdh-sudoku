"""Count the states of a lesson in which the count of the removal takes a candidate that
the two hand-written sentences leave.

    python harder.py size=small task=sudoku seed=400 workers=4

With `ruled=1`, the target of the chain `writes` is a count of the answers
(`sentences.ruled_times`, `../never_both/learn.py`). Before, it was two hand-written
sentences: a candidate is written if it is the one left of a cause, and a written candidate
removes each candidate that is never together with it (`answers.cause_roles` with the table
of the candidates that are never together). The count removes more: a candidate that is
never together with any of two or more candidates that are left of a cause. Players of
Sudoku call the first rule "singles" and a case of the second "locked candidates".

The script makes the lesson of a seed as the training script does, and compares the two
targets in each state of the lesson and of its test, for the candidates that are alive.
It trains nothing. Its lines, one for the lesson and one for the test:

- `states`, and `made`: the states of the subsets of each cause, which come last.
- `alive`: the candidates that are alive, in all states.
- `count` and `sentences`: the alive candidates that each target removes.
- `more`: the alive candidates that only the count removes, the `states` with one or
  more of them, and how many of these states are among `made`.
- `seen`, in the line of the test: the `states` of the test whose input values a state
  of the lesson has too, and how many of them are among `made`. The first number is the
  `test_seen` of the chain `writes` of a training. `more` then has `seen` too: how many
  of its states are among these.
- `less`: the alive candidates that only the sentences remove. If each candidate is in
  an answer of the count, this number is 0: the count of a cause with one candidate left
  is then the table of the sentences. A candidate that is in no answer of the count has
  no answer inside its state. The count says nothing there, and the sentences remove
  each candidate: too few answers show as a number above 0 here.
- `ruled`: the facts of the lesson of the count, as the line of the chain `writes` of
  a training has them.

The arguments are key=value: `size` (small or full), `task` (a task of `tasks.PAIRS`),
`seed`, `lesson`, `random`, `few`, `together`, `marks`, `forced` and `workers`, as those
of the training script. `marks=1` changes the clues and the guesses of the states of a
lesson, so a count for a training with this argument needs it too: the `ruled` of a line
is then the `ruled` of the line of the chain `writes` of that training. The script
refuses what a training refuses: a seed of 1000 or more, and `marks=1` with fewer than 3
random states (`random`). So it counts in no lesson that a training cannot have.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "never_both"))

import learn  # noqa: E402

from bdh_sudoku.backtracking import answers, inner, shared  # noqa: E402

other, plain = learn.other, learn.plain


def compare(roles, causes, grids, order):
    """Return the numbers of a line for some states with the roles of the count: `roles`
    of the lesson of the count (`inner._ruled_states`), the causes, and the answers of
    the count. The sentences get the table of the candidates that are never together in
    the same answers."""
    alive = np.asarray(roles["cand"]) > 0
    never = answers.never_together(np.asarray(grids), order)
    said = answers.cause_roles(
        roles["cand"], roles["recall"], roles["decide"], causes, order, never=never, sound=False
    )
    said = (np.asarray(said["causes"]) > 0) & alive
    count = (np.asarray(roles["causes"]) > 0) & alive
    more, less = count & ~said, said & ~count
    return {
        "alive": int(alive.sum()),
        "count": int(count.sum()),
        "sentences": int(said.sum()),
        "more": {"candidates": int(more.sum()), "states": int(more.any(axis=1).sum())},
        "less": {"candidates": int(less.sum()), "states": int(less.any(axis=1).sum())},
    }, more.any(axis=1)


# The roles of the lesson of the count that a training gives to the chain `writes`. The
# role `causes` is its target.
GIVEN = ("cand", "recall", "decide", "naked")


def lines_of(size, record, lesson, random, few, seed):
    """Return the two lines of a seed: the lesson and its test."""
    whole = inner._answer_lesson(size, lesson, random, few, seed, problems=record)
    if "failed" in whole:
        raise SystemExit(f"The lesson fails: {whole['failed']}")
    if "failed" in whole["ruled"]:
        raise SystemExit(f"The lesson of the count fails: {whole['ruled']['failed']}")
    found = inner.found_of(record, size, lesson, seed)
    grids = np.asarray(found["answers"])
    if record.together is not None:
        grids = np.concatenate([grids, np.asarray(record.together(size, seed))])
    causes = [sorted(int(k) for k in cause) for cause in whole["causes"]]
    facts = whole["facts"]["ruled"], whole["facts"]["check"]["ruled"]
    kinds = ("lesson", "roles", grids), ("test", "fresh", np.asarray(found["fresh_answers"]))
    lines, known = [], None
    for (kind, name, some), told in zip(kinds, facts, strict=True):
        roles = whole["ruled"][name]
        if sorted(roles) != sorted((*GIVEN, "causes")):
            raise SystemExit("The lesson of the count has other roles than this script.")
        numbers, where = compare(roles, causes, some, size.order)
        numbers["more"]["made"] = int(where[len(where) - told["made"] :].sum())
        keys = inner._keys({role: roles[role] for role in GIVEN})
        if known is None:
            known = set(keys)
        else:
            seen = np.array([key in known for key in keys])
            made = int(seen[len(seen) - told["made"] :].sum())
            numbers["seen"] = {"states": int(seen.sum()), "made": made}
            numbers["more"]["seen"] = int((where & seen).sum())
        head = {"seed": seed, "states_of": kind, "states": told["states"], "made": told["made"]}
        lines.append(head | numbers | {"ruled": told})
    return lines


def main():
    options = other.options_of(sys.argv[1:])
    size_name, name = options.pop("size", "small"), options.pop("task", "sudoku")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    if name not in learn.tasks.PAIRS:
        raise SystemExit(f"There is no task `{name}`.")
    seed, lesson = int(options.pop("seed", "400")), int(options.pop("lesson", "2000"))
    numbers = inner.SMALL_TRAINING if size_name == "small" else inner.TRAINING
    states = {key: int(options.pop(key, numbers[key])) for key in ("random", "few")}
    together = int(options.pop("together", "0"))
    marks, forced = options.pop("marks", "0"), options.pop("forced", "0")
    workers = int(options.pop("workers", os.cpu_count()))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for key, value in {"marks": marks, "forced": forced}.items():
        if value not in ("0", "1"):
            raise SystemExit(f"The argument `{key}` is 0 or 1.")
    marks, forced = marks == "1", forced == "1"
    for key, number in ({"seed": seed, "together": together} | states).items():
        if number < 0:
            raise SystemExit(f"The argument `{key}` is 0 or more.")
    if seed >= 1000:
        raise SystemExit("The argument `seed` is under 1000, as a seed of a training.")
    if lesson < 1 or workers < 1:
        raise SystemExit("The arguments `lesson` and `workers` are 1 or more.")
    if marks and states["random"] < 3:
        # The error of `inner.train` for a chain that reads the marks, before a lesson.
        raise SystemExit("The argument `marks` needs 3 random states or more (`random`).")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    boxes = plain.boxes(size.order**2)
    if not learn.tasks.has_answer(boxes, name):
        raise SystemExit(f"The task `{name}` has no answer at the {size_name} size.")
    head = f"{size_name} size, task {name}, {states}, lesson {lesson}, seed {seed}"
    head = f"{head}, together {together}" if together else head
    head = f"{head}, marks 1" if marks else head
    print(f"{head}, forced 1" if forced else head, flush=True)
    start = time.perf_counter()
    record = learn.problems_of(name, boxes, workers, together, marks, forced, ruled=True)
    lines = lines_of(size, record, lesson, states["random"], states["few"], seed)
    lines[-1]["seconds"] = round(time.perf_counter() - start, 1)
    for line in lines:
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
