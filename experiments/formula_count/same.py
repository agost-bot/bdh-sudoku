"""Count the targets of the removal of a literal that the count of Sudoku changes.

    python same.py size=full seeds=0,1,2,3,4,5 answers=2000,10,20,40,80

**The question.** The removal of candidates of Sudoku can come from a count of the answers
with no sentence (`sentences.ruled_times`, `../removal_from_count`), and the count removes
more there than the hand-written sentences. Is the same count another target than the
hand-written sum for the removal of a literal of a formula?

The arguments are key=value: `size` (small or full: small), `seeds` (0), `lesson` (the
number of the formulas of a lesson: 2000), `random` and `few` (the numbers of the states:
300000 and 600000, those of the script of the module), and `answers` (the numbers of the
answers of the count, with commas: the number of the formulas of the lesson). A seed and
`few` are 0 or more, `lesson` and `random` are 1 or more, and a number of `answers` is
from 1 to `lesson`. An argument that is there twice is an error, and so is one that the
script does not have.

No training runs here. A seed has the lesson that `../formula_answers/train.py` has with
this seed: its made-up formulas with an answer each (`sat_answers.planted`), the causes of
its answers, which the search finds from each answer of the lesson
(`inner.formula_causes`), and the states of the training (`inner._formula_roles`). A
training gives each task seeds of its own (`inner.train`), and `LESSON_SEED` has those of
the formulas. A count with a number of `answers` reads the first so many answers of the
lesson. The states and the causes are those of the whole lesson.

The removal of a literal has three forms here, each a number for each literal of each
state (`sat_answers.cause_roles`). What writes a literal is the same in the three, and by
hand: a clause that forces it, a guess, and a guess that the search takes back.

- The **sum**: the hand-written sum over the two literals of each cause.
- The **sentence**: a written literal removes each literal that is never together with it,
  with a table that a count of the answers fills (`sentences.removed`,
  `sat_answers.never_together`).
- The **count**: the count of the lessons of Sudoku (`sentences.ruled_times`). No sentence
  and no table of pairs goes into it. A cause rules a literal out alone in a state if
  three things hold in the state that has the literals of the cause as the given state has
  them, and each other literal alive: the literal is alive, an answer of the count fits
  the state, and no answer that fits has the literal. A written literal rules a literal
  out if an answer of the count has the written one, and no such answer has the other
  one. The number of a literal is a sum. Each cause that rules it out alone adds the
  number of its literals that are alive, as in the lesson of Sudoku (`inner.RULED_EACH`).
  Each literal that rules it out adds the number of times that it is written.

A line has the numbers of one seed and one number of answers:

- `answers`, `different`: the answers of the count, and how many of them differ.
  `absent`: the literals that no answer of the count has. Such a literal rules nothing
  out when it is written: the count says nothing with no answer inside.
- `states`, `targets`: the states of the lesson, and the targets of the removal (one for
  each literal of each state). `on`: the targets of the sum above 0.
- `alone`: the targets of the count to which a cause adds with no written literal.
- `pairs`, `outside`: the pairs of literals of which one, when it is written, rules the
  other one out (`sat_answers.written_pairs`), and those of them with no cause that has
  both literals.
- `most`: the largest target of the count.
- `differ`: the targets of the count that are not those of the sum. `above` and `below`:
  those that are larger, and those that are smaller.
- `sentence`: the targets of the sentence that are not those of the sum.
- `apart`: the targets of the count that are not those of the sentence.
"""

import json
import sys
import time

import numpy as np

from bdh_sudoku.backtracking import inner, sat_answers, sentences, shared

# The numbers of the states: those of the script of the module.
STATES = {name: inner.TRAINING[name] for name in ("random", "few")}
# What a training adds to its seed for the lesson of the formulas (`inner.train`).
LESSON_SEED = 10 * shared.TASKS.index("sat")


def numbers_of(states, causes, values):
    """Return the numbers of a line for the states of a lesson (`inner._formula_roles`
    with no count: its `falsify` is the hand-written sum), its causes, and the answers of
    a count (answers, variables)."""
    names = ("alive", "force", "decide", "undecide")
    given = [np.asarray(states[name]) for name in names]
    used = sat_answers.true_literals(values)
    summed = np.asarray(states["falsify"])
    never = sat_answers.never_together(values)
    sentence = sat_answers.cause_roles(*given, causes, never=never)["falsify"]
    count = sat_answers.cause_roles(*given, causes, used=used, each=inner.RULED_EACH)["falsify"]
    alone = sentences.ruled_times(given[0], causes, used)
    pairs = sat_answers.written_pairs(used)
    pairs = pairs | pairs.T
    inside = np.zeros_like(pairs)
    for cause in causes:
        inside[np.ix_(cause, cause)] = True
    line = {"answers": len(values), "different": len(np.unique(used, axis=0))}
    line |= {"absent": int((~used.any(axis=0)).sum())}
    line |= {"states": len(summed), "targets": int(summed.size), "on": int((summed > 0).sum())}
    line |= {"alone": int((alone > 0).sum()), "pairs": int(pairs.sum()) // 2}
    line |= {"outside": int((pairs & ~inside).sum()) // 2, "most": int(count.max(initial=0))}
    line |= {"differ": int((count != summed).sum()), "above": int((count > summed).sum())}
    line |= {"below": int((count < summed).sum()), "sentence": int((sentence != summed).sum())}
    return line | {"apart": int((count != sentence).sum())}


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=", 1) for item in sys.argv[1:] if "=" in item)
    if len(options) != len(sys.argv) - 1:
        raise SystemExit("An argument is key=value.")
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    try:
        seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
        lesson = int(options.pop("lesson", "2000"))
        states = {name: int(options.pop(name, count)) for name, count in STATES.items()}
        counts = [int(count) for count in options.pop("answers", str(lesson)).split(",")]
    except ValueError:
        raise SystemExit("A number of an argument is a whole number.") from None
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in {"seeds": min(seeds), "few": states["few"]}.items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    for name, number in {"lesson": lesson, "random": states["random"]}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    if min(counts) < 1 or max(counts) > lesson:
        raise SystemExit("A number of the argument `answers` is from 1 to `lesson`.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    print(f"{size_name} size, {size.variables} variables, {states}, lesson {lesson}", flush=True)
    for seed in seeds:
        start = seed + LESSON_SEED
        found = inner.formula_causes(size, lesson, start)
        if "failed" in found:
            print(json.dumps({"seed": seed, "failed": found["failed"]}), flush=True)
            continue
        places = size, found["quiz"], found["values"], found["causes"]
        roles = inner._formula_roles(*places, states["random"], states["few"], start)
        values = np.asarray(found["values"], dtype=bool)
        for count in counts:
            start = time.perf_counter()
            line = {"seed": seed} | numbers_of(roles, found["causes"], values[:count])
            seconds = round(time.perf_counter() - start, 1)
            print(json.dumps(line | {"seconds": seconds}), flush=True)


if __name__ == "__main__":
    main()
