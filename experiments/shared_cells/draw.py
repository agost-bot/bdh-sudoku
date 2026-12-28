"""Draw layouts of the full size at random from those that the pool adds, for trainings
whose layout was not chosen by hand.

    python draw.py
    python draw.py count=12 seed=0

The count of `../spare_places/fit.py` has 1,050 random layouts of the full size
(`../spare_places/logs/fit_full.log`). A layout has the name seed:trades: the walk of
the seed after so many trades. The log has a line for a layout whose answers give units
and no other set. The lines of the class `units` with no more units than the pool has
places are the layouts that the pool adds to the model: their answers give the sets of
their rules and of 1 to 5 units more. A layout with no unit more has the class `rules`:
it needs no pool, and this script leaves it out. The trainings of `../spare_places` had
the first 4 lines that the pool adds, because they are the first.
This script draws `count` of the other lines with the random numbers of `seed`, each
line with the same chance, and no line twice.

The draw is one of lines, and it does not read the regions. Two lines can have the same
9 regions: of the 99 lines that the pool adds, 57:6 and 57:8 do, and no other two. A
draw can have both, and these regions have two chances where each other layout has one.

The arguments are key=value: `count` (12), `seed` (0), and `skip`, the layouts that the
draw leaves out, as seed:trades with commas (those of `../spare_places`:
2:30,3:30,4:4,5:30). A line has the name of a layout for `../spare_places/pool.py`
(seed:trades), the number of its units more, and `shared`, the largest number of cells
that one of these units has in common with another unit. The first line has the numbers
of the draw: the lines that the pool adds, how many the draw leaves out, and how many
it has to choose from.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spare_places"))

import pool  # noqa: E402

LOG = Path(__file__).resolve().parent.parent / "spare_places" / "logs" / "fit_full.log"
# The layouts of the trainings of `../spare_places`.
SKIP = "2:30,3:30,4:4,5:30"


def fitting(lines, places):
    """Return the layouts of the lines of a log of `fit.py` that a pool of `places` units
    adds: the lines of the class `units` with no more units than that, in their order."""
    found = []
    for line in lines:
        if not line.startswith('{"seed"'):
            continue
        fact = json.loads(line)
        if fact["class"] == "units" and fact["units"] <= places:
            found.append(fact)
    return found


def drawn(layouts, count, seed, skip=()):
    """Return `count` of the layouts at random, in the order of the draw: none of `skip`
    (names seed:trades), and none twice. Fewer layouts than `count` are a `ValueError`.
    Two layouts of the list with the same regions are two layouts here."""
    left = [one for one in layouts if f"{one['seed']}:{one['trades']}" not in skip]
    if count > len(left):
        raise ValueError(f"The draw has {len(left)} layouts to choose from, and not {count}.")
    order = np.random.default_rng(seed).permutation(len(left))[:count]
    return [left[number] for number in order]


def main():
    bare = [item for item in sys.argv[1:] if "=" not in item]
    if bare:
        raise SystemExit(f"The argument `{bare[0]}` is not of the form key=value.")
    options = pool.other.options_of(sys.argv[1:])
    numbers = [options.pop("count", "12"), options.pop("seed", "0")]
    # A whole number in plain digits: `int` would take " 12", "+12" and "1_2" too.
    if not all(re.fullmatch("-?[0-9]+", number) for number in numbers):
        raise SystemExit("The arguments `count` and `seed` are whole numbers.")
    count, seed = (int(number) for number in numbers)
    skip = [name for name in options.pop("skip", SKIP).split(",") if name]
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if count < 1 or seed < 0:
        raise SystemExit("The argument `count` is 1 or more, and `seed` is 0 or more.")
    if len(set(skip)) != len(skip):
        twice = sorted(name for name in set(skip) if skip.count(name) > 1)[0]
        raise SystemExit(f"The layout {twice} is twice in the argument `skip`.")
    layouts = fitting(LOG.read_text().splitlines(), pool.POOL["full"])
    names = [f"{one['seed']}:{one['trades']}" for one in layouts]
    if set(skip) - set(names):
        other = sorted(set(skip) - set(names))[0]
        raise SystemExit(f"The layout {other} is no layout that the pool adds.")
    try:
        mine = drawn(layouts, count, seed, skip)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    head = {"fit": len(layouts), "skipped": len(skip), "from": len(layouts) - len(skip)}
    print(json.dumps(head | {"count": count, "seed": seed}))
    for one in mine:
        line = {"layout": f"{one['seed']}:{one['trades']}", "units": one["units"]}
        print(json.dumps(line | {"shared": one["shared"]}))


if __name__ == "__main__":
    main()
