"""Search another draw of formulas than those of the trainings of a log, with its scores.

    python searches.py logs=train formulas=2000 turns=all workers=20

The arguments are key=value: `logs` (names of logs of `train.py` of this folder: train),
`formulas` (the formulas of each set: 2000), `seed` (that of the draw of the formulas: 0),
`turns` (`all`, or `last` for the last turn of each training only: all), `limit` (the
most guesses of a search: 20000) and `workers` (1).

**The formulas.** Random formulas of the sets of `SETS`: formulas with 3 literals in a
clause and 10, 20, 30 and 50 variables, with about 3 to 5.5 clauses for each variable, and
mixed formulas with 12 variables. These are the sets of the script of `sat.py`. A lesson
has formulas with 20 and with 12 variables only. The formulas are another draw than those
of the lessons and the checks of the logs. A line says how many formulas of a set are in
no lesson and in no check of a seed of the logs (`new`): a short formula can come twice.

**The lines.** The searches with the guess of the present model (`rule` "present": the
first variable with no value is true), with random guesses (`rule` "random"), with two
rules that a person wrote (`rule` "hand": `sat_costed.short_rule`, which reads what a
score reads, and `rule` "open": `sat_costed.open_rule`, the rule of Jeroslow and Wang,
which leaves out the clauses that are already true), and with the score of each turn of
each training of the logs (`rule` "turn"). `sets` has the facts of the searches of each
set (`sat_costed.facts_of`), and `same` is the number of the formulas for which the
search says the same as the search of the present rule: that there is an answer, or that
there is none. A search that ended at its limit says neither. Each search of this script
is a plain program, and not a run of a model.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

from bdh_sudoku.backtracking import sat_costed

HERE = Path(__file__).parent
LOGS = HERE / "logs"
# The sets of the formulas: the kind, the variables, and the least and the most clauses.
SETS = (
    ("3 literals", 10, 30, 55),
    ("3 literals", 20, 60, 110),
    ("3 literals", 30, 100, 150),
    ("3 literals", 50, 170, 240),
    ("mixed", 12, 0, 40),
)


def sibling(name):
    """Return a script of this folder as a module."""
    path = HERE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"formula_guess_{name}_for_searches", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAIN = sibling("train")


def read(path):
    """Return what a log of `train.py` says: the numbers of the formulas of its lessons and
    of its checks, its seeds, and its lines with a score."""
    lines = path.read_text().splitlines()
    head = next(line for line in lines if line.startswith("lesson "))
    lesson = [int(count) for count in head.split(", ")[0].split(" ")[1].split(",")]
    check = int(head.split(", ")[1].split(" ")[1])
    found = [json.loads(line) for line in lines if line.startswith("{")]
    seeds = sorted({line["seed"] for line in found})
    return lesson, check, seeds, [line for line in found if line["rule"] == "turn"]


def known_of(lesson, check, seeds):
    """Return the keys of the formulas of the lessons and of the checks of some seeds."""
    known = set()
    for seed in seeds:
        known |= {TRAIN.key_of(formula) for formula in TRAIN.lesson_of(seed, lesson)}
        for _, formulas in TRAIN.check_of(seed, check):
            known |= {TRAIN.key_of(formula) for formula in formulas}
    return known


def facts_of(quiz, known, base, score=None, **how):
    """Return the facts of the searches of each set of `quiz`, and the runs. The searches
    have the guesses of `score`, or with none those of `how` (`sat_costed.searches`).
    `base` has the runs of the present rule, or None."""
    lines, kept = [], []
    for number, (one, formulas) in enumerate(quiz):
        runs = sat_costed.searches(formulas, score, **how)
        line = {"set": list(one)} | sat_costed.facts_of(formulas, runs)
        line["new"] = sum(TRAIN.key_of(formula) not in known for formula in formulas)
        if base is not None:
            line["same"] = sum(
                not mine.capped
                and not other.capped
                and (mine.values is None) == (other.values is None)
                for mine, other in zip(runs, base[number], strict=True)
            )
        lines.append(line)
        kept.append(runs)
    return lines, kept


def main():
    options = TRAIN.options_of(sys.argv[1:])
    names = options.pop("logs", "train").split(",")
    count, seed = int(options.pop("formulas", "2000")), int(options.pop("seed", "0"))
    turns, limit = options.pop("turns", "all"), int(options.pop("limit", "20000"))
    workers = int(options.pop("workers", "1"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if turns not in ("all", "last"):
        raise SystemExit("The argument `turns` is all or last.")
    for key, number in {"formulas": count, "limit": limit, "workers": workers}.items():
        if number < 1:
            raise SystemExit(f"The argument `{key}` is 1 or more.")
    if seed < 0:
        raise SystemExit("The argument `seed` is 0 or more.")
    if len(set(names)) < len(names):
        raise SystemExit("A log is there twice.")
    logs, known = {}, set()
    for name in names:
        path = LOGS / f"{name}.log"
        if not path.is_file():
            raise SystemExit(f"There is no log `{name}`.")
        lesson, check, seeds, lines = read(path)
        known |= known_of(lesson, check, seeds)
        last = {}
        for line in lines:
            mine = last.setdefault((line["seed"], line["kind"]), line["turn"])
            last[line["seed"], line["kind"]] = max(mine, line["turn"])
        if turns == "last":
            lines = [line for line in lines if line["turn"] == last[line["seed"], line["kind"]]]
        logs[name] = lines
    print(f"formulas {count}, seed {seed}, turns {turns}, limit {limit}, logs {','.join(names)}")
    quiz = [
        (one, TRAIN.formulas_of(one, count, [seed, 3, number])) for number, one in enumerate(SETS)
    ]
    base = None
    rules = {"present": sat_costed.first_rule, "random": None, "hand": sat_costed.short_rule}
    rules |= {"open": sat_costed.open_rule}
    for name, rule in rules.items():
        start = time.perf_counter()
        how = {"limit": limit, "workers": workers, "seed": seed}
        lines, runs = facts_of(quiz, known, base, **how | ({"rule": rule} if rule else {}))
        base = runs if base is None else base
        line = {"rule": name, "sets": lines, "seconds": round(time.perf_counter() - start, 1)}
        print(json.dumps(line), flush=True)
    for name, lines in logs.items():
        for one in lines:
            start = time.perf_counter()
            score = sat_costed.Score.of(one["score"])
            found, _ = facts_of(quiz, known, base, score=score, limit=limit, workers=workers)
            line = {"rule": "turn", "log": name, "seed": one["seed"], "kind": one["kind"]}
            line |= {"turn": one["turn"], "sets": found}
            print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
