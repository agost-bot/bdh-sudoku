"""Train the block `naked` of Sudoku with a count of the answers as its target, and check
the learned rule with the states of searches.

    python train.py size=full seeds=0,1,2,3,4,5 device=cuda

A neuron of `naked` says that a candidate is the only one of its cell: the search then
writes the digit. In the lessons of the earlier experiments its target is a sentence that
reads the causes (`sentences.single`): the candidate is alive, and no other candidate of
the cause of its cell is. A cause is a set of candidates of which each answer has exactly
one: a search over the answers of the lesson finds these sets (`answers.causes`).

With `forced=1`, no target of the lesson is that sentence. The target is a count of the
answers of the lesson (`sentences.forced`): the candidate is alive, an answer is inside
the state, and each answer inside has the candidate. The states of the lesson are made
for the places of an answer (`inner._forced_states`): for each cause that is a place and
each subset of its candidates, the state with this subset and each candidate that is not
of the cause. An answer is a text of one digit for each cell, and a cause is a place if
its candidates are in one place of the text. No state is made from a puzzle or by a
search.

With `sites=places`, the causes that are a place are the sites of the chain
(`inner.PLACE_NAKED`): the weights of each place are the same ones. With `sites=one`, no
two weights are shared, as in the earlier experiments (`inner.ANSWER_NAKED`).
`forced=0 sites=one` is the lesson of `../guess_inside/naked.py`, which has the logs of it.

The check after a training is the teacher (`trained.sudoku_roles`), the rule function of
a normal search program: `teacher_examples` are states of searches, random states and
states with few candidates, and `teacher_wrong_examples` is the number of those for which
the learned block gives another `naked` than the teacher. No training reads the teacher.

The arguments are key=value: `size` (small or full: small), `seeds` (0), `lesson` (the
number of the puzzles of a seed: 2000), `random` and `few` (the numbers of the random
states and of the states with few candidates: 300000 and 600000, those of
`../guess_inside/naked.py`), `device` (cpu or cuda: cpu), `forced` (1 or 0: 1) and
`sites` (places or one: places). A seed, `random` and `few` are 0 or more, `random` and
`few` are not both 0, and `lesson` is 1 or more. An argument that is not key=value, a
number that is no whole number and an argument that is there twice are errors.

`inner.train` makes the lesson of the sentence for each run: `random` random states and
`few` states with few candidates. With `forced=1` no training reads it: the chain gets
the states of the count. The check of the teacher has `random` and `few` of its own
states, and the states of the searches of the `lesson` puzzles.

The first line has the arguments. A line of a seed has the facts of the training, as a
line of `../guess_inside/naked.py` has them: `exact` (the whole numbers of the training
give each target of each example), the counts of the examples of the lesson, of its test
and of the teacher, `trainings`, `weights` (the weights of the block that are not 0) and
`hand` (the learned table is the table of the hand-written model). A line also has
`sites` (the number of the sites) and, with `forced=1`, two counts that no training reads:

- `count` (with `forced=1`): `places`, `states`, `on` and `answers` of the lesson and of
  its test (`inner._forced_states`), and `other`: the number of the targets of the lesson
  that are not the number of the sentence for the cells of Sudoku (`sentences.single`).
  The script makes the states and the count again for `other`, from the puzzles of the
  seed and with the functions of the lesson: it does not read the tables of the training.
- `teacher_new`: the number of the states of the teacher, of its two checks, that are no
  state of the lesson of the count: more than one cell lacks a candidate. The script
  makes the states of the teacher again for it (`inner.states_of`), and it counts each
  state, also one that comes twice.
"""

import dataclasses
import json
import sys

import numpy as np

from bdh_sudoku.backtracking import answers, inner, sentences, shared, trained

# The numbers of the states: those of `../guess_inside/naked.py`.
STATES = {"random": 300_000, "few": 600_000}
CHAINS = {"places": inner.PLACE_NAKED, "one": inner.ANSWER_NAKED}


def cells_of(order):
    """Return the causes of the rules of Sudoku that are a cell: the candidates of each
    cell, in the order of the cells (`answers.known_causes`, `sentences.one_place`)."""
    side = order * order
    found = answers.known_causes(order)
    place = sentences.one_place(found, np.arange(side**3) // side)
    return sorted(sorted(cause) for cause, here in zip(found, place, strict=True) if here)


def other_targets(size, lesson, seed):
    """Return the number of the targets of the lesson of the count of a seed that are not
    the number of the first sentence for the cells of Sudoku. The states are those of
    `inner._forced_states` for the cells, the count has the answers of the puzzles of the
    lesson (`answers.puzzles_of`), and the sentence reads the cells (`sentences.single`).
    No training reads this number."""
    order = size.order
    side = order * order
    cells = cells_of(order)
    _, grids = answers.puzzles_of(order, lesson, seed)
    used = answers.one_hot(np.asarray(grids), side).reshape(len(grids), -1).astype(bool)
    states = answers.subset_states(cells, side**3)
    counted = sentences.forced(states, used)
    said = sentences.single(states, sentences.members(cells, side**3)) > 0
    return int((counted != said).sum())


def new_states(size, lesson, states, seed):
    """Return the number of the states of the teacher of a seed that are no state of the
    lesson of the count, for its check and for the check of its test: a state of that
    lesson has each candidate of each cell but one. The states are those of `inner.train`
    for the check with the teacher (`inner.states_of`)."""
    side = size.order**2
    counts = []
    for searches, share, start in ((lesson, 1, seed), (max(1, lesson // 5), 5, seed + 5)):
        numbers = (states["random"] // share, states["few"] // share)
        roles = inner.states_of("sudoku", size, searches, *numbers, start)
        cand = np.asarray(roles["cand"]).reshape(len(roles["cand"]), side * side, side) > 0
        counts.append(int(((~cand.all(axis=2)).sum(axis=1) > 1).sum()))
    return counts


def whole(name, text):
    """Return the whole number of an argument, or stop with the name of the argument."""
    try:
        return int(text)
    except ValueError:
        raise SystemExit(f"The argument `{name}` is a whole number, not `{text}`.") from None


def main():
    for item in sys.argv[1:]:
        if item.count("=") != 1:
            raise SystemExit(f"The argument `{item}` is not key=value.")
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    seeds = [whole("seeds", seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, device = whole("lesson", options.pop("lesson", "2000")), options.pop("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise SystemExit("The argument `device` is cpu or cuda.")
    states = {name: whole(name, options.pop(name, count)) for name, count in STATES.items()}
    forced, sites = options.pop("forced", "1"), options.pop("sites", "places")
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if forced not in ("0", "1"):
        raise SystemExit("The argument `forced` is 0 or 1.")
    if sites not in CHAINS:
        raise SystemExit("The argument `sites` is places or one.")
    for name, number in ({"seeds": min(seeds)} | states).items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    if lesson < 1:
        raise SystemExit("The argument `lesson` is 1 or more.")
    if not sum(states.values()):
        # `inner.train` makes the states of the lesson of the sentence for each run.
        raise SystemExit("The arguments `random` and `few` are not both 0.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    hand = trained.hand(model, "sudoku", trained.block_of("sudoku", "naked"))
    head = f"{size_name} size, {states}, device {device}, lesson {lesson}"
    print(f"{head}, forced {forced}, sites {sites}", flush=True)
    problems = None
    if forced == "1":
        problems = {"sudoku": dataclasses.replace(inner.PROBLEMS["sudoku"], forced=True)}
    for seed in seeds:
        learned, (fact,) = inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": (CHAINS[sites],)},
            searches=lesson,
            seed=seed,
            device=device,
            problems=problems,
            **states,
        )
        line = {"seed": seed, "chain": fact["chain"], "method": fact["method"]}
        line |= {"source": fact["source"]}
        if "answers" in fact:
            line |= {"causes": fact["answers"]["causes"], "known": fact["answers"]["known"]}
        line["exact"] = fact["exact"]
        names = ("examples", "wrong_examples", "test_examples", "test_wrong_examples")
        every = (*names, *(f"teacher_{name}" for name in names), "failed")
        line |= {name: fact[name] for name in every if name in fact}
        tried = fact.get("tried", ())
        line |= {"trainings": len(tried)}
        line["tried"] = [
            {name: one[name] for name in ("stopped", "wrong") if name in one} for one in tried
        ]
        table = learned.get(("sudoku", "naked"))
        line["weights"] = None if table is None else int(np.count_nonzero(table))
        line["hand"] = None if table is None else bool(np.array_equal(table, hand))
        line |= {"sites": fact["sites"]} if "sites" in fact else {}
        if "forced" in fact.get("answers", {}):
            count = dict(fact["answers"]["forced"])
            count |= {"check": fact["answers"]["check"]["forced"]}
            line["count"] = count | {"other": other_targets(size, lesson, seed)}
            if "teacher_examples" in fact:
                line["teacher_new"] = new_states(size, lesson, states, seed)
        print(json.dumps(line | {"seconds": fact["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
