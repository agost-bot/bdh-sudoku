"""Count what a first guess costs in each of the four classes of a candidate, and print the
order of the classes that the count gives (`answers.choice_costs`).

    python count.py size=full seeds=0,1,2 workers=36

The arguments are key=value: `size` (small or full), `seeds` (0), `lesson` (the number of
the puzzles of a seed: 2000), `workers` (the number of the processes: 1), and each number of
`answers.CHOICE`: `puzzles`, `states`, `tried`, `limit`, `least` and `clear`.

For each seed, the puzzles of a training and their answers give the causes
(`answers.causes`), and the count runs two times with these causes: for these puzzles, and
for as many puzzles of a check, which no line before it read (`fresh`). For 81 cells the
puzzles are those of the first half of `data/train.csv`, and those of the check are of the
second half. For 16 cells they are made up. No run reads `data/test.csv`, and none reads a
rule of the search program.

A line has the facts of one count (`answers.choice_costs`), and:

- `seed`, `fresh`, and `seconds`,
- `causes`: the number of the causes that the answers give, and `known`: if they are the
  causes of the rules of Sudoku.
"""

import json
import sys
import time

from bdh_sudoku.backtracking import answers

WHOLE = ("puzzles", "states", "tried", "limit", "least")


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    order = 3 if options.pop("size", "small") == "full" else 2
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, workers = int(options.pop("lesson", "2000")), int(options.pop("workers", "1"))
    numbers = {name: int(options.pop(name)) for name in WHOLE if name in options}
    numbers |= {"clear": float(options.pop("clear"))} if "clear" in options else {}
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    print(f"{'full' if order == 3 else 'small'} size, {answers.CHOICE | numbers}", flush=True)
    for seed in seeds:
        quiz, grids = answers.puzzles_of(order, lesson, seed)
        found, _ = answers.causes(grids, order)
        known = sorted(found) == answers.known_causes(order)
        for fresh in (False, True):
            if fresh:
                quiz, grids = answers.puzzles_of(order, lesson, seed, fresh=True)
            begun = time.monotonic()
            _, facts = answers.choice_costs(quiz, grids, found, order, seed, workers, **numbers)
            line = {"seed": seed, "fresh": fresh, "causes": len(found), "known": known}
            line |= facts | {"seconds": round(time.monotonic() - begun, 1)}
            print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
