"""Count the layouts whose answers fit a model with a pool of spare rule neurons.

    python fit.py size=small
    python fit.py size=full workers=16

The layouts and their answers are those of `../other_regions/layouts.py`: each way to cut
the small grid into 4 regions of one piece, with each answer, and for the full grid the
layouts of 150 random walks after 4, 6, 8, 10, 14, 20 and 30 trades, with 120 answers each
(480 if none of the 120 has one of the candidates). The search for the sets of candidates
of which each answer has exactly one is that of a lesson (`answers.causes`).

A layout is of one of these classes (`pool.more_units`):

- `rules`: the answers give the sets of the rules and no more.
- `units`: they give more sets, each of one digit. Such sets are units: `side` cells
  with each digit once, as a row has them. `fits` of the totals counts those with no
  more such units than the pool has places.
- `mixed`: they give a set with candidates of more than one digit.
- `partial`: they give more sets, each of one digit, and these are no whole units: a set
  of cells comes with some of the digits only. With few answers, a set can have one
  candidate in each answer by chance.
- `over`: the search finds more sets than its limit.

A line has a layout of the first two classes: its number (small) or its seed and its
trades (full), the number of its sets, the number of the units that its rules do not
name, and `shared`: the largest number of cells that one of these units has in common
with another unit of the layout (`shared`). The last line has the totals, with the
layouts of `units` by the number of these units, and those of `fits` by `shared`.

The arguments are key=value: `size` (small or full: small), `pool` (the spare units of
the model: that of `pool.py` for the size), `limit` (the largest number of sets of a
search: 2000), and for the full size `seeds` (150), `trades` (4,6,8,10,14,20,30),
`answers` (120) and `workers` (the number of the processors).
"""

import collections
import json
import multiprocessing
import os
import sys

import numpy as np

import pool as pooled

import layouts
import regions


def shared(layout, more):
    """Return the largest number of cells that a unit of `more` has in common with another
    unit of a layout: a row, a column, a region, or another unit of `more`. With no unit
    in `more`, 0."""
    side = len(layout)
    rows = [range(row * side, (row + 1) * side) for row in range(side)]
    columns = [range(column, side * side, side) for column in range(side)]
    extra = {frozenset(unit) for unit in more}
    units = {frozenset(unit) for unit in (*rows, *columns, *layout)} | extra
    return max((len(one & other) for one in extra for other in units if one != other), default=0)


def class_of(layout, grids, limit):
    """Return the class of a layout for the answers `grids`, and the facts of the count
    (`pool.more_units`), with `shared` for a layout of whole units."""
    units, facts = pooled.more_units(layout, grids, limit)
    if facts["sets"] is None:
        return "over", facts
    if facts["mixed"]:
        return "mixed", facts
    if units is None:
        return "partial", facts
    return ("units" if units else "rules"), facts | {"shared": shared(layout, units)}


def _seen(layout, grids):
    """Return if each candidate is in one of the answers: the search needs it."""
    side = len(layout)
    seen = np.zeros((side * side, side), dtype=bool)
    seen[np.arange(side * side), np.asarray(grids) - 1] = True
    return bool(seen.all())


def _full(job):
    seed, trades, count, limit = job
    layout = regions.layout(9, seed, trades)
    grids = regions.grids(layout, count, 0)
    if not _seen(layout, grids):
        # None of the answers has one of the candidates: more answers, once.
        grids = regions.grids(layout, 4 * count, 0)
    if not _seen(layout, grids):
        return {"seed": seed, "trades": trades}, "never", {}
    return {"seed": seed, "trades": trades}, *class_of(layout, grids, limit)


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=", 1) for item in sys.argv[1:])
    size = options.pop("size", "small")
    if size not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    if size == "small" and set(options) - {"limit", "pool"}:
        name = sorted(set(options) - {"limit", "pool"})[0]
        raise SystemExit(f"The size small has no argument `{name}`.")
    spare = int(options.pop("pool", pooled.POOL[size]))
    seeds, count = int(options.pop("seeds", "150")), int(options.pop("answers", "120"))
    trades = [int(number) for number in options.pop("trades", "4,6,8,10,14,20,30").split(",")]
    limit, workers = int(options.pop("limit", "2000")), int(options.pop("workers", os.cpu_count()))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    numbers = {"seeds": seeds, "answers": count, "limit": limit, "workers": workers}
    for name, number in (numbers | {"trades": min(trades)}).items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    if spare < 0:
        raise SystemExit("The argument `pool` is 0 or more.")
    if len(set(trades)) < len(trades):
        raise SystemExit("A number of trades is there twice.")
    if size == "small":
        print(f"small size: each layout of 4 regions, with each of its answers, pool {spare}")
        found = []
        for number, layout in enumerate(layouts.cuts(4)):
            grids = pooled.check_grids(layout, 0, 0)
            if len(grids) < 2:
                found.append(({"layout": number}, "no_answer", {}))
            else:
                found.append(({"layout": number}, *class_of(layout, grids, limit)))
    else:
        head = f"full size: {seeds} seeds, trades {','.join(map(str, trades))}, {count} answers"
        print(f"{head}, limit {limit}, pool {spare}", flush=True)
        jobs = [(seed, number, count, limit) for seed in range(seeds) for number in trades]
        if workers > 1:
            with multiprocessing.get_context("forkserver").Pool(workers) as group:
                found = group.map(_full, jobs)
        else:
            found = [_full(job) for job in jobs]
    totals = collections.Counter({"layouts": len(found)})
    by_units, by_sets = collections.Counter(), collections.Counter()
    by_shared = collections.Counter()
    for where, kind, facts in found:
        totals[kind] += 1
        if kind in ("rules", "units"):
            more = len(facts["more"])
            fits = kind == "units" and more <= spare
            totals["fits"] += fits
            by_units[more] += kind == "units"
            by_shared[facts["shared"]] += fits
            line = where | {"class": kind, "sets": facts["sets"], "units": more}
            print(json.dumps(line | {"shared": facts["shared"]}), flush=True)
        elif kind == "mixed":
            by_sets[facts["sets"]] += 1
    result = dict(totals) | {"units_by_number": {str(k): by_units[k] for k in sorted(by_units)}}
    result |= {"mixed_by_sets": {str(k): by_sets[k] for k in sorted(by_sets)}}
    result |= {"fits_by_shared": {str(k): by_shared[k] for k in sorted(by_shared) if by_shared[k]}}
    print(f"totals {json.dumps(result)}", flush=True)


if __name__ == "__main__":
    main()
