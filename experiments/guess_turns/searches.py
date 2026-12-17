"""Search puzzles that no count read with the rules of a log of `count.py`.

    python searches.py log=count_full puzzles=20000 workers=40

The arguments are key=value: `log` (the name of a log of `count.py` for 81 cells), `puzzles`
(20000), `seed` (that of the choice of the puzzles: 0), `lesson` and `check` (the numbers of
the puzzles of a seed of the log and of its check: 2000 and 2000), `skip` (seeds whose
puzzles of a check are left out: 0,1,2), `turns` (`all`, or `last` for the last turn of each
seed only: all), `limit` (the most guesses of a search: 20000) and `workers` (1).

The puzzles are puzzles of the second half of `data/train.csv`: no count reads them. The
puzzles of the checks of `count.py` with the seeds `skip` are left out: the choices of this
experiment were made with searches of those puzzles. So a run has some puzzles fewer than
`puzzles`. No run reads `data/test.csv`, and none reads the teacher.

The lines: the searches with the rule of the present model and with the four classes of
`choice.py` (`rule` "present" and "hand"), and for each turn of each seed of the log the
searches with its classes (`rule` "turn"). `check` has the facts of the searches
(`patterns.searches`). The causes of the searches of a seed are those that the answers of
its puzzles give, as in `count.py`.
"""

import json
import sys
from pathlib import Path

import numpy as np

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, patterns

LOGS = Path(__file__).parent / "logs"


def unread_puzzles(count, seed, skip, check):
    """Return puzzles of the second half of `data/train.csv` (puzzles, cells), and the number
    of the puzzles that are left out: `count` puzzles, chosen at random with the seed, less
    those that are puzzles of a check of `count.py` (`check` puzzles) with a seed of `skip`."""
    half, end = answers.most_puzzles(3), data.TRAIN_PUZZLES
    lines = answers.dataset_lines(count, 1000 + seed, half, end)
    tried = [answers.dataset_lines(check, one, half, end) for one in skip]
    keep = ~np.isin(lines, np.concatenate(tried)) if tried else np.ones(len(lines), dtype=bool)
    clues = np.asarray(data.load_train(answers.TRAIN_FILE).clues)
    clues = clues.reshape(len(clues), -1)
    return clues[lines[keep]], int((~keep).sum())


def turns_of(name):
    """Return the lines of the turns of a log of `count.py` that have classes."""
    lines = (LOGS / f"{name}.log").read_text().splitlines()
    facts = [json.loads(line) for line in lines if line.startswith("{")]
    return [fact for fact in facts if fact["rule"] == "turn" and fact["classes"] is not None]


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    log, count = options.pop("log", "count_full"), int(options.pop("puzzles", "20000"))
    seed, lesson = int(options.pop("seed", "0")), int(options.pop("lesson", "2000"))
    check = int(options.pop("check", "2000"))
    skip = [int(one) for one in options.pop("skip", "0,1,2").split(",") if one]
    last = options.pop("turns", "all") == "last"
    limit = int(options.pop("limit", answers.CHOICE["limit"]))
    workers = int(options.pop("workers", "1"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    turns = turns_of(log)
    if not turns:
        raise SystemExit(f"The log `{log}` has no turn with classes.")
    puzzles, left_out = unread_puzzles(count, seed, skip, check)
    if not len(puzzles):
        raise SystemExit("No puzzle is left for the run: each one is a puzzle of a check.")
    cap = turns[0]["cap"]
    print(f"log {log}, {len(puzzles)} puzzles, {left_out} left out, seed {seed}", flush=True)
    found = {}
    for one in sorted({turn["seed"] for turn in turns}):
        found[one], _ = answers.causes(answers.puzzles_of(3, lesson, one)[1], 3)

    def searched(classes, causes):
        return patterns.searches(puzzles, causes, 3, classes, cap, limit, workers)

    first = found[min(found)]
    form = patterns.Form(first, 9, cap)
    for rule in ("present", "hand"):
        classes = getattr(patterns, f"{rule}_classes")(form)
        print(json.dumps({"rule": rule, "check": searched(classes, first)}), flush=True)
    for turn in turns:
        final = turn["turn"] == max(one["turn"] for one in turns if one["seed"] == turn["seed"])
        if last and not final:
            continue
        line = {"rule": "turn", "seed": turn["seed"], "turn": turn["turn"], "cap": cap}
        line |= {"classes": len(turn["classes"])}
        line |= {"check": searched(turn["classes"], found[turn["seed"]])}
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
