"""Learn a guess for formulas with whole numbers, in a form that neurons can compute, and
count the guesses of searches with it on formulas of another draw.

    python learn.py seeds=0,1,2,3,4,5 forms=4:16,8:16,16:16 workers=20

The terms are those of `bdh_sudoku.backtracking.sat_marked`: a literal reads six counts of
the clauses that have it or its opposite, a mark is a sum of them with a threshold at 0,
the number of a literal is a sum of its marks, and the class of a literal says how many
levels its number is above. The guess is the first literal of a free variable in the best
class. Each weight and each level is a whole number. The trainings and the searches of
this script are plain programs: no model runs here. `inside.py` runs the model that has a
score of a log of this script.

The arguments are key=value: `seeds` (0), `forms` (pairs of the marks and the most
classes of a score, as marks:classes: 8:16), `lesson` (the formulas of the two sets of a
lesson: 3000,1000), `formulas` (the formulas of each set of the searches: 2000), `draw`
(the seed of the formulas of the searches: 0), `nets` (a log of
`../formula_guess/train.py` whose scores are searched too: none), `limit` (the most
guesses of a search: 20000), `workers` (1), and the numbers of `sat_marked.NUMBERS` but
`marks` and `classes`. A seed is under 1000 and a training has 3 turns at most: the draws
of two trainings, and of a training and of the formulas of the searches, are then others.

**The formulas.** A lesson of a seed is that of `../formula_guess/train.py`: formulas with
3 literals in a clause and 20 variables, and mixed formulas with 12 variables. The
searches have formulas of the five sets of `../formula_guess/searches.py`, with 10 to 50
variables, and `draw` is the seed of that script. With the draw 0, a line of this script
and a line of `../formula_guess/logs/fresh.log` count the guesses for the same formulas.
`new` says how many formulas of a set are in no lesson of a seed of the run: a short mixed
formula can come again. A draw has other random numbers than another draw, and nothing
here checks that its formulas are others.

**The lines.** First the searches with the guess of the present model (`rule` "present":
the first variable with no value is true) and with two rules that a person wrote: `rule`
"hand" is `sat_costed.short_rule`, on what a score reads, and `rule` "open" is
`sat_costed.open_rule`, the rule of Jeroslow and Wang, which also reads which clauses are
already true. With `nets`, then the searches with each score of the
log that reads the counts of a literal and of its opposite (`rule` "net": the kind
"both", a net with numbers with a point), with its seed and its turn. Then, for each
form, each seed and each turn of its training (`rule` "turn"): the facts of the turn
(`sat_marked.learned_marks`), the searches with the score of the turn, and the score
itself. `sets` has the facts of the searches of each set (`sat_costed.facts_of`), and
`same` is the number of the formulas for which the search says the same as the search of
the present rule: that there is an answer, or that there is none. `seconds` of a turn is
the time of the whole training.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

from bdh_sudoku.backtracking import sat_costed, sat_marked

HERE = Path(__file__).parent


def sibling(name):
    """Return a script of `../formula_guess` as a module."""
    path = HERE.parent / "formula_guess" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"formula_guess_{name}_for_marks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAIN = sibling("train")
SEARCHES = sibling("searches")


def forms_of(text):
    """Return the forms of the argument `forms`: a list of (marks, classes)."""
    found = []
    for part in text.split(","):
        numbers = part.split(":")
        if len(numbers) != 2 or not all(number.isdigit() for number in numbers):
            raise SystemExit("The argument `forms` has pairs as 8:16, with commas.")
        marks, classes = int(numbers[0]), int(numbers[1])
        if marks < 1 or classes < 1:
            raise SystemExit("A form has 1 mark or more, and 1 class or more.")
        found.append((marks, classes))
    if len(set(found)) < len(found):
        raise SystemExit("A form is there twice.")
    return found


def main():
    options = TRAIN.options_of(sys.argv[1:])
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    forms = forms_of(options.pop("forms", "8:16"))
    lesson = [int(count) for count in options.pop("lesson", "3000,1000").split(",")]
    count, limit = int(options.pop("formulas", "2000")), int(options.pop("limit", "20000"))
    workers, draw = int(options.pop("workers", "1")), int(options.pop("draw", "0"))
    nets = options.pop("nets", None)
    free = set(sat_marked.NUMBERS) - {"marks", "classes", "limit"}
    numbers = {key: int(options.pop(key)) for key in list(options) if key in free}
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if len(set(seeds)) < len(seeds):
        raise SystemExit("A seed is there twice.")
    if len(lesson) != len(TRAIN.LESSON):
        raise SystemExit(f"The argument `lesson` has {len(TRAIN.LESSON)} numbers.")
    for key, number in {"seeds": min(seeds), "lesson": min(lesson), "draw": draw}.items():
        if number < 0:
            raise SystemExit(f"The argument `{key}` is 0 or more.")
    least = {"formulas": count, "limit": limit, "workers": workers} | numbers
    for key, number in least.items():
        if number < 1:
            raise SystemExit(f"The argument `{key}` is 1 or more.")
    numbers = sat_marked.NUMBERS | numbers | {"limit": limit}
    if numbers["tried"] < 2:
        raise SystemExit("The argument `tried` is 2 or more: a fit compares guesses of a state.")
    # A fit of the turn t has the seed of the training and 1000 t, and a turn 3 would draw
    # its states with the seed of a set of the formulas of the searches.
    if max(seeds) >= 1000:
        raise SystemExit("The argument `seeds` has numbers under 1000.")
    if numbers["turns"] > 3:
        raise SystemExit("The argument `turns` is 3 at most.")
    scores = []
    if nets is not None:
        path = HERE.parent / "formula_guess" / "logs" / f"{nets}.log"
        if not path.is_file():
            raise SystemExit(f"There is no log `{nets}` of `../formula_guess`.")
        scores = [line for line in SEARCHES.read(path)[3] if line["kind"] == "both"]
    told = {key: numbers[key] for key in numbers if key not in ("marks", "classes")}
    head = f"lesson {','.join(map(str, lesson))}, formulas {count}, draw {draw}"
    head = head if nets is None else f"{head}, nets {nets}"
    print(f"{head}, forms {','.join(f'{m}:{c}' for m, c in forms)}, {told}", flush=True)
    lessons = {seed: TRAIN.lesson_of(seed, lesson) for seed in seeds}
    known = {TRAIN.key_of(formula) for formulas in lessons.values() for formula in formulas}
    quiz = [
        (one, TRAIN.formulas_of(one, count, [draw, 3, number]))
        for number, one in enumerate(SEARCHES.SETS)
    ]
    base = None
    rules = {"present": sat_costed.first_rule, "hand": sat_costed.short_rule}
    for name, rule in (rules | {"open": sat_costed.open_rule}).items():
        start = time.perf_counter()
        how = {"limit": limit, "workers": workers, "seed": 0, "rule": rule}
        lines, runs = SEARCHES.facts_of(quiz, known, base, **how)
        base = runs if base is None else base
        line = {"rule": name, "sets": lines}
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
    for one in scores:
        start = time.perf_counter()
        score = sat_costed.Score.of(one["score"])
        found, _ = SEARCHES.facts_of(quiz, known, base, score=score, limit=limit, workers=workers)
        line = {"rule": "net", "seed": one["seed"], "turn": one["turn"], "sets": found}
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
    for marks, classes in forms:
        for seed in seeds:
            start = time.perf_counter()
            mine = numbers | {"marks": marks, "classes": classes}
            _, scores, facts = sat_marked.learned_marks(
                lessons[seed], seed, workers=workers, **mine
            )
            spent = round(time.perf_counter() - start, 1)
            for score, fact in zip(scores, facts, strict=True):
                found, _ = SEARCHES.facts_of(
                    quiz, known, base, score=score, limit=limit, workers=workers
                )
                line = {"rule": "turn", "form": [marks, classes], "seed": seed} | fact
                line |= {"sets": found, "score": score.lists(), "seconds": spent}
                print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
