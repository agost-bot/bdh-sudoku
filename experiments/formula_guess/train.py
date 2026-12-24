"""Learn a score for the guess of the search of a formula from the cost of a first guess,
in plain searches, and count the guesses of searches with it on other formulas.

    python train.py seeds=0,1,2,3,4,5 kinds=both,own,opposite workers=20

The terms are those of `bdh_sudoku.backtracking.sat_costed`: a guess makes a literal of a
variable with no value true, the cost of a first guess in a state of a search is the
number of the guesses of a search from there, and a score gives each literal a number
from six counts of the clauses that have it or its opposite. No script of this folder
changes a model or runs one: the searches are plain programs.

The arguments are key=value: `seeds` (0), `kinds` (what a score reads, names of
`sat_costed.KINDS`: both), `lesson` (the formulas of the two sets of a lesson: 3000,1000),
`check` (the formulas of each set of a check: 1000), `workers` (1), and the numbers of
`sat_costed.NUMBERS`.

**The formulas of a seed.** The lesson has random formulas of two sets (`LESSON`):
formulas with 3 literals in a clause, 20 variables and 60 to 110 clauses, and mixed
formulas with 12 variables and up to 40 clauses of 0 to 4 literals. The check has other
formulas of these two sets, and formulas with 3 literals, 30 variables and 100 to 150
clauses: more variables than a formula of the lesson has. A line says how many formulas
of a check are in no lesson of its seed (`new`): a short mixed formula can come twice.

**The lines.** For each seed: the searches of its check with the guess of the present
model (`rule` "present": the first variable with no value is true), with a rule that a
person wrote (`rule` "hand": `sat_costed.short_rule`), and for each kind and each turn of
its training the facts of the turn (`sat_costed.learned_score`), the searches of the check
with the score of the turn, and the score itself: `searches.py` reads it from the log.
`check` has the facts of the searches of each set (`sat_costed.facts_of`), and `seconds`
of a turn is the time of the whole training of its kind.
"""

import json
import sys
import time

from bdh_sudoku.backtracking import sat, sat_costed

# The sets of the formulas: the kind, the variables, and the least and the most clauses.
# Those of `sat.SETS` with these numbers of variables.
LESSON = (("3 literals", 20, 60, 110), ("mixed", 12, 0, 40))
CHECK = (*LESSON, ("3 literals", 30, 100, 150))


def formulas_of(one, count, seed):
    """Return `count` random formulas of a set as a list of (formula, variables). `seed`
    is a list of numbers."""
    kind, variables, least, most = one
    make = sat.random_formulas if kind == "3 literals" else sat.mixed_formulas
    return [(formula, variables) for formula in make(count, variables, least, most, seed)]


def lesson_of(seed, counts):
    """Return the formulas of the lesson of a seed: `counts` has their number for each set
    of `LESSON`."""
    found = []
    for number, (one, count) in enumerate(zip(LESSON, counts, strict=True)):
        found += formulas_of(one, count, [seed, 1, number])
    return found


def check_of(seed, count):
    """Return the formulas of the check of a seed: a list of (set, formulas) with each set
    of `CHECK`."""
    return [(one, formulas_of(one, count, [seed, 2, number])) for number, one in enumerate(CHECK)]


def key_of(formula):
    return tuple(tuple(clause) for clause in formula[0]), formula[1]


def checked(quiz, known, score=None, rule=None, limit=sat_costed.NUMBERS["limit"], workers=1):
    """Return the facts of the searches of the formulas of each set of `quiz`, a list of
    (set, formulas), with a score or with a rule. `known` has the keys of formulas that a
    training read: `new` counts the formulas that are not among them."""
    lines = []
    for one, formulas in quiz:
        runs = sat_costed.searches(formulas, score, limit=limit, workers=workers, rule=rule)
        line = {"set": list(one)} | sat_costed.facts_of(formulas, runs)
        lines.append(line | {"new": sum(key_of(formula) not in known for formula in formulas)})
    return lines


def options_of(arguments):
    keys = [item.split("=")[0] for item in arguments]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    return dict(item.split("=", 1) for item in arguments)


def main():
    options = options_of(sys.argv[1:])
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    kinds = options.pop("kinds", "both").split(",")
    lesson = [int(count) for count in options.pop("lesson", "3000,1000").split(",")]
    check, workers = int(options.pop("check", "1000")), int(options.pop("workers", "1"))
    numbers = {key: int(options.pop(key)) for key in list(options) if key in sat_costed.NUMBERS}
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if set(kinds) - set(sat_costed.KINDS):
        raise SystemExit(f"A score has no kind `{sorted(set(kinds) - set(sat_costed.KINDS))[0]}`.")
    if len(set(seeds)) < len(seeds) or len(set(kinds)) < len(kinds):
        raise SystemExit("A seed or a kind is there twice.")
    if len(lesson) != len(LESSON):
        raise SystemExit(f"The argument `lesson` has {len(LESSON)} numbers.")
    least = {"seeds": min(seeds), "lesson": min(lesson)}
    for key, number in least.items():
        if number < 0:
            raise SystemExit(f"The argument `{key}` is 0 or more.")
    for key, number in ({"check": check, "workers": workers} | numbers).items():
        if number < 1:
            raise SystemExit(f"The argument `{key}` is 1 or more.")
    numbers = sat_costed.NUMBERS | numbers
    if numbers["tried"] < 2:
        raise SystemExit("The argument `tried` is 2 or more: a fit compares guesses of a state.")
    head = f"lesson {','.join(map(str, lesson))}, check {check}, kinds {','.join(kinds)}"
    print(f"{head}, {numbers}", flush=True)
    for seed in seeds:
        formulas = lesson_of(seed, lesson)
        quiz = check_of(seed, check)
        known = {key_of(formula) for formula in formulas}
        for name, rule in (("present", sat_costed.first_rule), ("hand", sat_costed.short_rule)):
            start = time.perf_counter()
            found = checked(quiz, known, rule=rule, limit=numbers["limit"])
            line = {"seed": seed, "rule": name, "check": found}
            print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
        for kind in kinds:
            start = time.perf_counter()
            _, scores, facts = sat_costed.learned_score(
                formulas, seed, workers=workers, kind=kind, **numbers
            )
            spent = round(time.perf_counter() - start, 1)
            for score, fact in zip(scores, facts, strict=True):
                line = {"seed": seed, "rule": "turn", "kind": kind} | fact
                line["check"] = checked(
                    quiz, known, score=score, limit=numbers["limit"], workers=workers
                )
                print(json.dumps(line | {"score": score.lists(), "seconds": spent}), flush=True)


if __name__ == "__main__":
    main()
