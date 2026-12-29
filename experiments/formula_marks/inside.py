"""Run the model for formulas with a learned guess in its neurons, and compare each run
with the plain search that has the same score.

    python inside.py log=fresh threads=12 workers=20

`learn.py` learns scores with whole numbers and counts the guesses of plain searches with
them. This script gives a score of its log to the model (`sat.build` with `guess`): the
model then counts the clauses of each literal, makes the marks, the number and the class
of each literal, and guesses, with neurons and synapses alone. The plain search is the
check: for each formula, the model must make its guesses and take the same guesses back.
The terms are those of `learn.py` and of `bdh_sudoku.backtracking.sat_marked`.

The arguments are key=value: `log` (a log of `learn.py`: fresh), `forms` (forms of the
log, as 8:16 with commas: each form of the log), `turns` (`last`: the score of the last
turn of each training, or `all`: last), `events` (the formulas of each set whose guesses
are compared one by one, a number or `all`: 200), `limit` (the most rounds of a run:
5000000), `threads` (the threads of the runs of the models: those of the machine), and
`workers` (the processes of the plain searches: 1).

**The formulas** are those of the log: its sets, its number of formulas and its draw. A
model is built for the variables of a set and for its largest number of clauses. The plain
searches have the limit of guesses of the log. A run of a model that the limit of rounds
ended counts with the rounds of the limit.

**The lines.** For each set, the model with no score (`rule` "present"): its neurons, its
guesses, the guesses that it takes back and its rounds, and the guesses of the plain
search with this rule in the log (`plain`). These are sums of the set: the runs of this
model are not compared one by one. Then, for each chosen score and each set
(`rule` "turn"): the form, the seed and the turn of the score, the neurons of the model,
the counts of `sat_marked.agreement`, and the guesses and the guesses taken back of the
plain searches of the log (`plain`), which are other runs of the same searches.
"""

import ast
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

from bdh_sudoku.backtracking import sat, sat_costed, sat_marked
from bdh_sudoku.backtracking.fast import FastKernel

HERE = Path(__file__).parent
LOGS = HERE / "logs"


def sibling(name):
    """Return a script of this folder as a module."""
    path = HERE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"formula_marks_{name}_for_inside", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LEARN = sibling("learn")


def read(path):
    """Return what a log of `learn.py` says: the number of the formulas of a set, the draw,
    the most guesses of a search, the line of the present rule, and its lines with a
    score."""
    lines = path.read_text().splitlines()
    head = next(line for line in lines if line.startswith("lesson "))
    parts = head.split(", ")
    count, draw = int(parts[1].split(" ")[1]), int(parts[2].split(" ")[1])
    guesses = int(ast.literal_eval(head[head.index("{") :])["limit"])
    found = [json.loads(line) for line in lines if line.startswith("{")]
    present = next(line for line in found if line["rule"] == "present")
    return count, draw, guesses, present, [line for line in found if line["rule"] == "turn"]


def main():
    options = LEARN.TRAIN.options_of(sys.argv[1:])
    name, turns = options.pop("log", "fresh"), options.pop("turns", "last")
    forms, events = options.pop("forms", None), options.pop("events", "200")
    limit, workers = int(options.pop("limit", "5000000")), int(options.pop("workers", "1"))
    threads = options.pop("threads", None)
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if turns not in ("all", "last"):
        raise SystemExit("The argument `turns` is all or last.")
    if events != "all" and not events.isdigit():
        raise SystemExit("The argument `events` is a number, or all.")
    events = None if events == "all" else int(events)
    threads = None if threads is None else int(threads)
    for key, number in {"limit": limit, "workers": workers, "threads": threads}.items():
        if number is not None and number < 1:
            raise SystemExit(f"The argument `{key}` is 1 or more.")
    path = LOGS / f"{name}.log"
    if not path.is_file():
        raise SystemExit(f"There is no log `{name}`.")
    count, draw, guesses, present, lines = read(path)
    there = sorted({tuple(line["form"]) for line in lines})
    chosen = there if forms is None else LEARN.forms_of(forms)
    for form in chosen:
        if form not in there:
            raise SystemExit(f"The log has no form {form[0]}:{form[1]}.")
    lines = [line for line in lines if tuple(line["form"]) in chosen]
    if turns == "last":
        last = {}
        for line in lines:
            key = (tuple(line["form"]), line["seed"])
            last[key] = max(last.get(key, 0), line["turn"])
        lines = [
            line for line in lines if line["turn"] == last[tuple(line["form"]), line["seed"]]
        ]
    told = ",".join(f"{marks}:{classes}" for marks, classes in chosen)
    shown = "all" if events is None else events
    print(
        f"log {name}, formulas {count}, draw {draw}, forms {told}, turns {turns}, "
        f"events {shown}, limit {limit}, guesses {guesses}",
        flush=True,
    )
    sets = LEARN.SEARCHES.SETS
    quiz = [
        LEARN.TRAIN.formulas_of(one, count, [draw, 3, number]) for number, one in enumerate(sets)
    ]
    for number, (one, formulas) in enumerate(zip(sets, quiz, strict=True)):
        start = time.perf_counter()
        fast = FastKernel(sat.build(one[1], one[3]))
        result = sat.solve(fast, [formula for formula, _ in formulas], limit, threads)
        line = {"rule": "present", "set": list(one), "neurons": fast.model.count}
        line |= {"formulas": len(formulas), "stopped": int((result.rounds > 0).sum())}
        line |= {"guesses": int(result.guesses.sum()), "backs": int(result.backs.sum())}
        # A run that the limit ended counts with the rounds of the limit, as in
        # `sat_marked.agreement`.
        rounds = np.where(result.rounds < 0, limit, result.rounds)
        line |= {"rounds": int(rounds.sum()), "plain": present["sets"][number]["guesses"]}
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
    for one in lines:
        score = sat_marked.Marked.of(one["score"])
        for number, (kind, formulas) in enumerate(zip(sets, quiz, strict=True)):
            start = time.perf_counter()
            fast = FastKernel(sat.build(kind[1], kind[3], guess=score))
            # The plain searches have the limit of guesses of the searches of the log.
            runs = sat_costed.searches(formulas, score, limit=guesses, workers=workers)
            line = {"rule": "turn", "form": one["form"], "seed": one["seed"], "turn": one["turn"]}
            line |= {"set": list(kind), "neurons": fast.model.count}
            line |= sat_marked.agreement(fast, score, formulas, runs, events, limit, threads)
            logged = one["sets"][number]
            line["plain"] = [logged["guesses"], logged["backs"]]
            line["seconds"] = round(time.perf_counter() - start, 1)
            print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
