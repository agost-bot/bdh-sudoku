"""Train the rule chains of the Sudoku of a model with a pool of spare rule neurons, for
regions whose answers give more sets than their rules name, and run the model with the
learned tables on other puzzles.

    python pool.py layout=3 seeds=0,1,2 compare=2000
    python pool.py size=full layout=0:4 seeds=0 device=cuda compare=2000

**The task.** As in `../other_regions`: a grid has rows, columns and regions of the same
size, and an answer has each digit once in each of them. There the regions were chosen so
that the answers give the sets of the rules and no more. Here they are not: the answers of
most regions give more sets of candidates of which each answer has exactly one. A set of
one digit is a **unit**: `side` cells that have each digit once, as a row does. The rules
name the rows, the columns and the regions, and the answers can give more units.

**The pool.** The model is `shared.build` with `pool` spare units: places for rule neurons
that no hand-written rule uses (`circuit.rules`). Each cause of the answers gets as many
neurons of a training as each inner group has for it (`inner.Sites.rest`), and the learned
neurons go to the places of the model, those of the pool too. `spare` is the factor of the
neurons of a training (`inner.train`).

**The checks.** No teacher, as in `../other_regions`. The hand-written model of the check
has the rows, the columns and the regions, and the units that a count of other answers
gives, in the places of its pool (`more_units`, `reference`): the rule of each chain is
compared with its rule, and the runs with its runs. The model `rules` has the rows, the
columns and the regions only, and the model `boxes` is the model before the training. If
the count gives a set of more than one digit, there is no model with the units of the
answers: the runs are then compared with those of the model `rules`.

The arguments are key=value. `size` (small or full: small), `layout` (small: the number of
a way to cut the grid, in the order of `layouts.cuts`; full: seed:trades of
`regions.layout`; or `task`, the regions of `../other_regions`, or `boxes`), `pool` and
`spare` (those of the size: `POOL`, `SPARE`), `answers` (the answers of the count of the
check at the full size: 1000; the small size takes each answer), and those of
`../other_regions/train.py`: `seeds`, `lesson`, `random`, `few`, `device`, `compare`,
`chains`, `workers`, `threads`. `tries` is the largest number of trainings of a chain
(that of the chain: `inner.SHARED`): one number for each chain of the run, or a number for
some chains only, as `writes:1` or `writes:1,naked:4` (`tries_of`). `sites` is `digits` or
`units` (digits): with `units`, each inner neuron of the chain `writes` reads the
candidates of one unit of the answers (`inner.UNIT_SITES`, `../shared_cells`). `notes` is a
file that gets a line from time to time while a chain trains, and a line with the facts of
each chain when it is ready: a training of the full size prints nothing for half an hour
or more. For each training of the chain
`writes`, the file also gets a line `kinds`: which rule neurons of the units the training
has before whole numbers come of its weights (`kinds_of`).

The lines of a seed are those of `../other_regions/train.py`. The line before them has
the count of the check: `answers`, `sets` (None over the limit of the search), `named`
(the different sets of the rules), `more` (the units that the rules do not name, or None)
and `mixed` (the sets of more than one digit). `known` of a chain says if the causes of
its lesson are the sets of the rules and of these units.
"""

import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "other_regions"))

import layouts  # noqa: E402
import regions  # noqa: E402
import train as other  # noqa: E402

from bdh_sudoku.backtracking import answers, inner, shared  # noqa: E402

# The spare units of the model of each size, and the factor of the neurons of a training.
# The factor is that of each other training (`inner.TRAINING`). The pool of the full size
# is the largest one whose training of the chain `writes` was run in the 16 GiB of the
# graphics card of the runs: it peaks near 15 GiB.
POOL = {"small": 4, "full": 5}
SPARE = {"small": 4, "full": 4}
# For `kinds_of`, with the largest weight of an inner neuron as the measure: a weight is
# small if its size is under this share of it, and a weight below 0 is as large if its size
# is 1 minus this share of it, or more.
SHARE = 0.3
# The largest number of sets of the count of the check.
LIMIT = 2000
# More lines of the notes for each training of the chain `writes`, by the key of the line:
# a function of the table of the input weights of its inner neurons, of the units and of
# the side, as `kinds_of` is one. `../shared_cells/cells.py` adds one.
LOOKS = {}


def layout_of(size_name, name):
    """Return the regions with a name: `task` and `boxes` are those of `../other_regions`.
    Another name of the small size is the number of a way to cut the grid into regions of
    one piece (`layouts.cuts`), and of the full size the seed and the trades of
    `regions.layout`, with a colon between them."""
    side = 4 if size_name == "small" else 9
    if name == "boxes":
        return regions.boxes(side)
    if name == "task":
        return regions.SMALL if size_name == "small" else regions.FULL
    if size_name == "small":
        found = list(layouts.cuts(side))
        if not name.isdigit() or int(name) >= len(found):
            raise SystemExit(f"A layout of the small size is a number under {len(found)}.")
        return found[int(name)]
    seed, _, trades = name.partition(":")
    if not (seed.isdigit() and trades.isdigit() and int(trades)):
        raise SystemExit("A layout of the full size is seed:trades, with 1 trade or more.")
    return regions.layout(side, int(seed), int(trades))


def check_grids(layout, count, seed, workers=1):
    """Return the answers of the count of the check: each answer of a small grid, and
    else `count` random answers with the random numbers of no lesson and of no comparison
    (the seed 2000 more: the seeds of a run are under 1000)."""
    side = len(layout)
    if side == 4:
        grids = layouts.latin(side)
        return grids[regions.fits(grids, layout)]
    return regions.puzzles(
        layout, count, seed + 2000, "comparison", least=1.0, most=1.0, workers=workers
    )[1]


def more_units(layout, grids, limit=LIMIT):
    """Return what the answers `grids` give more than the rules of a layout: the units
    that the rules do not name (lists of cells), and the facts of the count. The units are
    None if the search finds more than `limit` sets, if a set has candidates of more than
    one digit, or if a unit does not come with each digit: there is then no hand-written
    model with these sets. A layout with no answer ends the script with the reason. No
    training reads this function."""
    side = len(layout)
    if not len(grids):
        raise SystemExit("The layout has no answer: there is no count and no lesson for it.")
    named = {tuple(rule) for rule in regions.rules(layout)}
    facts = {"answers": len(grids), "sets": None, "named": len(named), "more": None, "mixed": 0}
    try:
        found, _ = answers.causes(grids, int(round(side**0.5)), limit=limit)
    except answers.TooFew:
        return None, facts
    rest = [cause for cause in found if tuple(cause) not in named]
    one_digit = [cause for cause in rest if len({candidate % side for candidate in cause}) == 1]
    units = sorted({tuple(candidate // side for candidate in cause) for cause in one_digit})
    facts |= {"sets": len(found), "mixed": len(rest) - len(one_digit)}
    if facts["mixed"] or len(one_digit) != side * len(units):
        return None, facts
    if len(found) != len(named) + len(rest):
        # A set of the rules that the answers do not give.
        return None, facts
    return units, facts | {"more": [list(unit) for unit in units]}


def causes_of(layout, units):
    """Return the sets of the rules of a layout and of more units, as `regions.rules`."""
    side = len(layout)
    found = {tuple(rule) for rule in regions.rules(layout)}
    for unit in units:
        found |= {tuple(sorted(cell * side + digit for cell in unit)) for digit in range(side)}
    return sorted(list(rule) for rule in found)


def problems_of(layout, units, workers=1, drawn=None):
    """Return what the task gives a lesson: that of `../other_regions`, and `known` says
    if the causes are the sets of the rules and of the units `units`."""
    expected = causes_of(layout, units or ())
    return dataclasses.replace(
        other.problems_of(layout, workers, drawn),
        known=lambda found, size: sorted(sorted(cause) for cause in found) == expected,
    )


def units_of(layout, more=()):
    """Return the units of a layout, as tuples of cells: the rows, the columns, the regions
    that are no row and no column, and the units `more`."""
    side = len(layout)
    rows = [tuple(range(row * side, (row + 1) * side)) for row in range(side)]
    columns = [tuple(range(column, side * side, side)) for column in range(side)]
    found = dict.fromkeys(tuple(sorted(unit)) for unit in (*rows, *columns, *layout, *more))
    return list(found)


def rules_of(table, units, side):
    """Return the neurons in use of a table of the input weights of the inner neurons of
    the chain `writes` (neurons, candidates), and for each of them the rule neuron that it
    is: the number of its unit, its cell and its digit, or None for a neuron of another
    form. No training reads this function.

    The rule neuron of a unit, a cell and a digit says that the cell is the only place of
    the digit in the unit. Its largest weight is above 0: that of the digit in the cell.
    Its weight of the digit in each other cell of the unit is below 0 and as large, so the
    neuron gives 0 if the digit has another place in the unit. Each other weight is small
    (`SHARE`). A neuron with no weight is not in use."""
    table = np.asarray(table, dtype=np.float64)
    wanted = {}
    for number, unit in enumerate(units):
        for cell in unit:
            for digit in range(side):
                rest = frozenset(other * side + digit for other in unit if other != cell)
                wanted[cell * side + digit, rest] = [number, cell, digit]
    used = np.flatnonzero(np.abs(table).max(axis=1) > 0)
    forms = []
    for neuron in used:
        weights = table[neuron]
        top = int(weights.argmax())
        large = weights <= -(1 - SHARE) * weights[top]
        small = np.abs(weights) < SHARE * weights[top]
        small[top] = True
        key = (top, frozenset(np.flatnonzero(large).tolist()))
        forms.append(wanted.get(key) if (large | small).all() else None)
    return used, forms


def kinds_of(table, units, side):
    """Return which rule neurons of some units a table of weights has: the input weights
    of the inner neurons of the chain `writes` (neurons, candidates), before whole numbers
    come of them (`keep` of `inner.learn`). `rules_of` says which neuron is which rule
    neuron. No training reads this function.

    The facts: `in_use`, the neurons in use; `of`, the rule neurons of the units, `side`
    times `side` for each unit; `found`, how many of them the table has; `twice`, the
    neurons in use that are a second neuron of one of them; `other`, the neurons in use of
    another form; and `missing`, the rule neurons that the table does not have, each as
    the number of its unit, its cell and its digit."""
    used, forms = rules_of(table, units, side)
    found, twice, other = set(), 0, 0
    for form in forms:
        if form is None:
            other += 1
        elif tuple(form) in found:
            twice += 1
        else:
            found.add(tuple(form))
    wanted = [
        [number, cell, digit]
        for number, unit in enumerate(units)
        for cell in unit
        for digit in range(side)
    ]
    missing = sorted(place for place in wanted if tuple(place) not in found)
    facts = {"in_use": len(used), "of": len(wanted), "found": len(found)}
    return facts | {"twice": twice, "other": other, "missing": missing}


def notes_of(path, seed, units=(), whole=True):
    """Return the options of `inner.train` that write to the file `path` while the chains
    of `seed` train: a line for the state of a training from time to time, a line for
    the facts of each chain when they are ready, and for each training of the chain
    `writes` a line with the rule neurons of the units `units` that it has before whole
    numbers come of the weights of its inner neurons (`kinds_of`), and a line for each
    function of `LOOKS`. `whole` says that `units` are each unit of the answers. If they
    are not, a function of `LOOKS` has no count, and its line has None: a count of pairs
    of units with some units left out would take a rule neuron of such a unit for a
    neuron of another form."""

    def write(kind, fact):
        line = {"seed": seed, "time": time.strftime("%H:%M:%S"), kind: fact}
        with open(path, "a") as file:
            file.write(json.dumps(line, default=str) + "\n")

    def keep(names, tables):
        # The stage of the inner neurons of `writes`: the block of the three groups.
        if names == ["hidden"]:
            side = len(units[0])
            write("kinds", kinds_of(tables["hidden"], units, side))
            for key, look in LOOKS.items():
                write(key, look(tables["hidden"], units, side) if whole else None)

    return {
        "report": lambda fact: write("fact", fact),
        "progress": lambda state: write("state", state),
        "keep": keep,
    }


def reference(size, layout, pool, units=()):
    """Return the hand-written model of the regions with a pool, and with the units
    `units` in its first places."""
    with other.units_of(layout):
        return shared.build(
            size.rows, size.columns, size.variables, size.clauses, size.order, pool=pool, more=units
        )


def tries_of(text, names):
    """Return the largest number of trainings of the chains `names` that the argument
    `tries` gives: a dictionary from the name of a chain to a number. `text` is one number,
    for each chain, or pairs of a chain and a number with commas, for these chains only:
    a training of `writes` of the full size takes half an hour, and one of `naked` some
    seconds. A wrong argument ends the script with the reason."""
    if ":" not in text:
        pairs = [(name, text) for name in names]
    else:
        pairs = [tuple(part.split(":", 1)) for part in text.split(",")]
        if any(len(pair) != 2 for pair in pairs):
            raise SystemExit("The argument `tries` is a number, or pairs as writes:1,naked:4.")
    found = {}
    for name, number in pairs:
        if name not in names:
            raise SystemExit(f"The argument `tries` has the chain `{name}`: the run has none.")
        if name in found:
            raise SystemExit(f"The argument `tries` has the chain `{name}` twice.")
        if not number.isdigit() or int(number) < 1:
            raise SystemExit("The argument `tries` is 1 or more.")
        found[name] = int(number)
    return found


def main():
    options = other.options_of(sys.argv[1:])
    size_name, name = options.pop("size", "small"), options.pop("layout", "task")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, device = int(options.pop("lesson", "2000")), options.pop("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise SystemExit("The argument `device` is cpu or cuda.")
    numbers = inner.SMALL_TRAINING if size_name == "small" else inner.TRAINING
    states = {key: int(options.pop(key, numbers[key])) for key in ("random", "few")}
    count = int(options.pop("compare", "0"))
    names = options.pop("chains", ",".join(other.CHAINS)).split(",")
    pool = int(options.pop("pool", POOL[size_name]))
    spare = int(options.pop("spare", SPARE[size_name]))
    sample = int(options.pop("answers", "1000"))
    workers = int(options.pop("workers", os.cpu_count()))
    threads = int(options.pop("threads", os.cpu_count()))
    notes, tries = options.pop("notes", None), options.pop("tries", None)
    kind = options.pop("sites", "digits")
    if kind not in ("digits", "units"):
        raise SystemExit("The argument `sites` is digits or units.")
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    least = {"seeds": min(seeds), "compare": count, "pool": pool} | states
    for key, number in least.items():
        if number < 0:
            raise SystemExit(f"The argument `{key}` is 0 or more.")
    if max(seeds) >= 1000:
        raise SystemExit("The argument `seeds` has numbers under 1000.")
    most = {"lesson": lesson, "workers": workers, "threads": threads, "spare": spare}
    for key, number in (most | {"answers": sample}).items():
        if number < 1:
            raise SystemExit(f"The argument `{key}` is 1 or more.")
    if len(set(seeds)) < len(seeds) or len(set(names)) < len(names):
        raise SystemExit("A seed or a chain is there twice.")
    if set(names) - set(other.CHAINS):
        raise SystemExit(f"There is no chain `{sorted(set(names) - set(other.CHAINS))[0]}`.")
    chains = tuple(other.CHAINS[chain] for chain in names)
    if tries is not None:
        most = tries_of(tries, names)
        chains = tuple(
            dataclasses.replace(chain, tries=most.get(chain.name, chain.tries))
            for chain in chains
        )
    if kind == "units":
        # Each inner neuron of `writes` reads the cells of one unit (`inner.UNIT_SITES`).
        chains = tuple(
            dataclasses.replace(chain, sites=inner.UNIT_SITES.get(chain.name, chain.sites))
            for chain in chains
        )
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    layout = layout_of(size_name, name)
    head = f"{size_name} size, layout {name}, pool {pool}, spare {spare}, {states}"
    head = f"{head}, device {device}, lesson {lesson}, compare {count}"
    head = f"{head}, chains {','.join(names)}"
    head = head if tries is None else f"{head}, tries {tries}"
    print(head if kind == "digits" else f"{head}, sites {kind}", flush=True)
    print(json.dumps({"regions": [list(region) for region in layout]}), flush=True)
    units, facts = more_units(layout, check_grids(layout, sample, 0, workers))
    print(json.dumps({"check": facts}), flush=True)
    # The units for the notes: each unit of the answers, with or without a place in the
    # pool. If the answers give sets that are no whole units, the units that the rules
    # name, and the notes say that these are not all (`notes_of`).
    told = units_of(layout, units or ())
    whole = units is not None
    if units is not None and len(units) > pool:
        # The pool has no places for the units: no hand-written model has them.
        units = None
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, pool=pool
    )
    models = {"rules": reference(size, layout, pool), "boxes": model}
    if units is not None:
        models = {"reference": reference(size, layout, pool, units)} | models
    best = next(iter(models))
    for seed in seeds:
        drawn = []
        learned, found = inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": chains},
            searches=lesson,
            seed=seed,
            device=device,
            spare=spare,
            problems={"sudoku": problems_of(layout, units, workers, drawn)},
            **states,
            **({} if notes is None else notes_of(notes, seed, told, whole)),
        )
        solved = all(fact["exact"] for fact in found)
        wired = inner.wire(model, learned, size) if solved else None
        for fact in found:
            line = other.line_of(seed, fact, learned, models, wired)
            if "in_use" in fact:
                line |= {"in_use": fact["in_use"], "places": fact["places"]}
            print(json.dumps(line), flush=True)
        if not count:
            continue
        quiz = other.sets_of(layout, count, seed, workers)
        print(json.dumps({"seed": seed} | other.repeats(drawn, quiz)), flush=True)
        results = {}
        for kind, one in models.items():
            start = time.perf_counter()
            runs = {key: other.runs(one, clues, layout, threads) for key, clues in quiz.items()}
            results[kind] = {key: result for key, (_, result) in runs.items()}
            line = {"seed": seed, "model": kind}
            line["sets"] = [{"kind": key} | counts for key, (counts, _) in runs.items()]
            print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
        start = time.perf_counter()
        line = {"seed": seed, "model": "learned", "compared": best}
        line |= {"solved": sum(fact["exact"] for fact in found), "blocks": len(learned)}
        if solved:
            line["sets"] = [
                {"kind": key} | other.runs(wired, clues, layout, threads, results[best][key])[0]
                for key, clues in quiz.items()
            ]
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
