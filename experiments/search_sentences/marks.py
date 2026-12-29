"""Train the chain `conflict` of Sudoku with marks as its target, and check the learned
rule with the states of searches.

    python marks.py size=full seeds=0,1,2 device=cuda marks=1 alone=1

The chain `conflict` learns when a state of a search is dead: the neuron `sound` is 0
then. In the lessons of the earlier experiments its target is a sentence that reads the
causes (`sentences.dead`): a state is dead if a cause has no candidate that is alive. A
cause is a set of candidates of which each answer has exactly one: a search over the
answers of the lesson finds these sets (`answers.causes`).

With `marks=1`, no target of the lesson is that sentence. A state has a **mark**, which
says how the state was made (`answers.kinds`):

- A random state with the answer of its puzzle inside is sound.
- An end inside a puzzle that is not its answer is dead: each cell has one digit or none,
  each clue is there, and the puzzle has one answer.

No other random state has a mark, and no state with few candidates has one: the chain
does not get them. The chain has the causes as its sites: each inner neuron reads the
candidates of one cause. The states that the sites add have one cause alone
(`answers.alone_states`): each candidate of the cause is 0 and each other candidate is 1,
and the same with one candidate of the cause at 1. Their target is a count with marks: 1
if an answer of the lesson is inside the state (`sentences.inside`). With `alone=0`, the
lesson has no such state.

The check after a training is the teacher (`trained.sudoku_roles`), the rule function of
a normal search program: `teacher_examples` are states of searches and states with few
candidates, and `teacher_wrong_examples` is the number of those for which the learned
blocks give another `sound` than the teacher. No training reads the teacher.

The arguments are key=value: `size` (small or full: small), `seeds` (0), `lesson` (the
number of the puzzles of a seed: 2000), `random` and `few` (the numbers of the states:
those of the module for the size), `device` (cpu or cuda: cpu), `marks` (1 or 0: 1) and
`alone` (1 or 0: 1). `marks=0` is the lesson of the earlier experiments, and `alone=0`
needs `marks=1`. An argument that is there twice is an error.

The first line has the arguments. A line of a seed has the facts of the training, as a
line of `../other_regions/train.py` has them: `exact` (the whole numbers of the training
give each target of each example), the counts of the examples of the lesson, of its test
and of the teacher, `marked` (the number of the states with a mark, with `marks=1`),
`made` (the number of the states that the sites add), and `reference_rule`, for a solved
chain: its blocks have the rule of the hand-written model of Sudoku, whatever the places
of its inner neurons. `alone_kinds` is a count of the dead states with a mark, by the
kinds of the causes with no candidate, with the names of Sudoku for them (cell, row,
column, box): `some` is the number of the states in which a cause of this kind has none,
and `only` the number of those in which no cause of another kind has none. No training
reads this count.
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "other_regions"))

import train as other  # noqa: E402

from bdh_sudoku.backtracking import answers, inner, sentences, shared  # noqa: E402

CHAIN = other.CHAINS["conflict"]
KINDS = ("cell", "row", "column", "box")


def kind_of(cause, side):
    """Return the name that Sudoku has for a cause of its rules: the candidates of a cell,
    or those of a digit in a row, in a column or in a box. A candidate has the number
    cell * side + digit, and a cell the number row * side + column."""
    cells = sorted({candidate // side for candidate in cause})
    if len(cells) == 1:
        return "cell"
    if len({cell // side for cell in cells}) == 1:
        return "row"
    return "column" if len({cell % side for cell in cells}) == 1 else "box"


def alone_kinds(size, lesson, random, seed):
    """Return, for each kind of cause of Sudoku, the number of the dead states with a mark
    of the lesson of a seed in which only causes of this kind have no candidate (`only`)
    and in which one such cause or more has none (`some`), and the number of these states
    (`dead`). The states are those of `inner._answer_lesson`, and the causes those of the
    rules of Sudoku (`answers.known_causes`)."""
    order = size.order
    side = order * order
    quiz, grids = answers.puzzles_of(order, lesson, seed)
    alive, _ = answers.random_states(quiz, grids, order, random, seed + 1)
    ends = alive[answers.kinds(len(alive)) == 2].reshape(-1, side**3).astype(np.float32)
    found = answers.known_causes(order)
    kind = np.array([KINDS.index(kind_of(cause, side)) for cause in found])
    empty = (ends @ sentences.members(found, side**3).T) == 0
    counts = {"dead": len(ends)}
    for number, name in enumerate(KINDS):
        mine = empty[:, kind == number].any(axis=1)
        rest = empty[:, kind != number].any(axis=1)
        counts[name] = {"some": int(mine.sum()), "only": int((mine & ~rest).sum())}
    return counts


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, device = int(options.pop("lesson", "2000")), options.pop("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise SystemExit("The argument `device` is cpu or cuda.")
    numbers = inner.SMALL_TRAINING if size_name == "small" else inner.TRAINING
    states = {key: int(options.pop(key, numbers[key])) for key in ("random", "few")}
    marks, alone = options.pop("marks", "1"), options.pop("alone", "1")
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if marks not in ("0", "1") or alone not in ("0", "1"):
        raise SystemExit("The arguments `marks` and `alone` are 0 or 1.")
    if marks == "0" and alone == "0":
        raise SystemExit("The argument `alone=0` needs `marks=1`.")
    if min(seeds) < 0 or lesson < 1 or min(states.values()) < 0:
        raise SystemExit("A seed and a number of states are 0 or more, and `lesson` is 1 or more.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    head = f"{size_name} size, {states}, device {device}, lesson {lesson}"
    print(f"{head}, marks {marks}, alone {alone}", flush=True)
    problems = None
    if marks == "1":
        record = dataclasses.replace(inner.PROBLEMS["sudoku"], marks=True, alone=alone == "1")
        problems = {"sudoku": record}
    for seed in seeds:
        learned, facts = inner.train(
            size, model, ("sudoku",), {"sudoku": (CHAIN,)}, searches=lesson, seed=seed,
            device=device, problems=problems, **states,
        )
        (fact,) = facts
        wired = inner.wire(model, learned, size) if fact["exact"] else None
        line = other.line_of(seed, fact, learned, {"reference": model}, wired)
        line |= {name: fact[name] for name in ("made", "sites") if name in fact}
        if "marked" in fact.get("answers", {}):
            line["marked"] = fact["answers"]["marked"]
            line["alone_kinds"] = alone_kinds(size, lesson, states["random"], seed)
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
