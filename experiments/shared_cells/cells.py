"""Train the chain `writes` of a Sudoku with other regions as `../spare_places/pool.py`
does, and say what the training has in the cells that two units have in common.

    python cells.py size=full layout=2:30 seeds=0 chains=writes tries=1 notes=notes/a.txt
    python cells.py size=full layout=2:30 seeds=0 chains=writes tries=1 notes=notes/b.txt \\
        sites=units

**The question.** A **unit** is a set of cells that has each digit once in each answer: a
row, a column, a region, or a set that the answers give and no rule names
(`../spare_places`). The chain `writes` learns the rule of a digit with one place left: the
**rule neuron** of a unit, a cell and a digit is on if the digit is a candidate of the
cell and of no other cell of the unit. In `../spare_places`, no training of `writes` gave
whole numbers for regions with two units that have 7 of their 9 cells in common, and the
rule neurons that a training did not have were in such cells. This script says what a
training has there in their place.

**What it counts.** The script is `../spare_places/pool.py` with one more line in the
notes of a training of `writes`: the line `shared`, next to the line `kinds`, from the
table of the input weights of the inner neurons before whole numbers come of them
(`shared_of`). A **place** is a pair of units, a cell that both have and a digit. The two
units have a rule neuron each for it. A neuron is **between** the two rules of a place if
its weights have the common part of the two rules and it is no rule neuron: its largest
weight is above 0 and is that of the candidate of the place, its weight of the digit in
each other common cell of the two units is below 0 and half as large or more, and it is
the rule neuron of no unit (`pool.rules_of`). This is a count of weights: no run of a
neuron says what it does in a state.

The arguments and the lines of the output are those of `../spare_places/pool.py`. Without
the argument `notes`, the script is `pool.py`.
"""

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spare_places"))

import pool  # noqa: E402

# For a neuron between two rules, with its largest weight as the measure: its weight of the
# digit in each other common cell is below 0, and its size is this share of it or more.
HALF = 0.5
# Such a neuron reads both units of a pair if, for a cell that only the first unit has and
# for a cell that only the second unit has, its weight of the digit has this share of its
# largest weight or more in size.
TENTH = 0.1


def pairs_of(units):
    """Return each pair of units with 2 cells or more in common: the numbers of the two
    units, and their common cells. A row and a column have 1 cell in common, and their
    two rule neurons of it read no other common cell."""
    found = []
    for first, second in itertools.combinations(range(len(units)), 2):
        both = sorted(set(units[first]) & set(units[second]))
        if len(both) >= 2:
            found.append((first, second, both))
    return found


def reads_both(weights, top, first, second, side):
    """Return if a line of weights reads cells of both of two units outside their common
    cells: for the digit of its largest weight `top`, a weight of `TENTH` of the largest
    weight or more in size for a cell that only the first unit has, and one for a cell
    that only the second unit has."""
    digit, least = top % side, TENTH * weights[top]
    for mine, other in ((first, second), (second, first)):
        cells = np.array(sorted(set(mine) - set(other)), dtype=np.int64)
        if not (np.abs(weights[cells * side + digit]) >= least).any():
            return False
    return True


def shared_of(table, units, side):
    """Return what a table of the input weights of the inner neurons of `writes` (neurons,
    candidates) has in the cells that two units have in common. No training reads this
    function.

    The result has a dictionary for each number of common cells of a pair of units, from 2
    on, with the number as a text:

    - `pairs`, the pairs of units with so many common cells, and `places`, their places:
      a pair, a common cell and a digit.
    - `both`, `one` and `none`: the places for which the table has the rule neuron of both
      units, of one, and of neither (`pool.rules_of`). A rule neuron that the table does
      not have counts in each pair of its unit with the cell.
    - `between`: the places with one neuron or more between the two rules;
      `none_between`: those of them for which the table has the rule neuron of neither
      unit; `neurons`: the neurons between the two rules of these places, each one once;
      and `two_units`: those of these neurons that read both units of such a pair
      outside its common cells (`reads_both`).

    A neuron is between the two rules of a place if its largest weight is above 0 and is
    that of the candidate of the place, if its weight of the digit in each other common
    cell of the two units is below 0 and at least `HALF` of the largest weight in size,
    and if it is the rule neuron of no unit. The count reads weights only, and no run of
    a neuron: it does not show what a neuron with these weights gives in each state.

    A neuron with these weights for a pair has them too for each pair of units whose
    common cells are among these cells and have the cell of the place. So a neuron counts
    only for the pairs with the most common cells among the pairs that it has the weights
    for, and for each of them if they are more than one: the lines of the pairs with
    fewer common cells do not have it."""
    table = np.asarray(table, dtype=np.float64)
    used, forms = pool.rules_of(table, units, side)
    have = {tuple(form) for form in forms if form is not None}
    by_top = {}
    for neuron, form in zip(used.tolist(), forms, strict=True):
        # A neuron with no weight above 0 has no candidate that turns it on: it is
        # between no rules.
        if form is None and table[neuron].max() > 0:
            by_top.setdefault(int(table[neuron].argmax()), []).append(neuron)
    keys = ("pairs", "places", "both", "one", "none", "between", "none_between", "neurons")
    keys += ("two_units",)
    facts, most, lacking = {}, {}, set()
    pairs = pairs_of(units)
    for number, (first, second, both) in enumerate(pairs):
        mine = facts.setdefault(str(len(both)), dict.fromkeys(keys, 0))
        mine["pairs"] += 1
        for cell in both:
            rest = np.array([one for one in both if one != cell])
            for digit in range(side):
                mine["places"] += 1
                there = sum((one, cell, digit) in have for one in (first, second))
                mine[("none", "one", "both")[there]] += 1
                if not there:
                    lacking.add((number, cell * side + digit))
                for neuron in by_top.get(cell * side + digit, ()):
                    weights = table[neuron]
                    least = -HALF * weights[cell * side + digit]
                    if (weights[rest * side + digit] <= least).all():
                        most.setdefault(neuron, []).append((len(both), number))
    places, neurons, wide = set(), {}, {}
    for neuron, found in most.items():
        common = max(count for count, _ in found)
        neurons.setdefault(common, set()).add(neuron)
        top = int(table[neuron].argmax())
        mine = [number for count, number in found if count == common]
        places |= {(number, top) for number in mine}
        for number in mine:
            first, second, _ = pairs[number]
            if reads_both(table[neuron], top, units[first], units[second], side):
                wide.setdefault(common, set()).add(neuron)
    for common, mine in neurons.items():
        facts[str(common)]["neurons"] = len(mine)
        facts[str(common)]["two_units"] = len(wide.get(common, ()))
    for number, candidate in places:
        mine = facts[str(len(pairs[number][2]))]
        mine["between"] += 1
        mine["none_between"] += (number, candidate) in lacking
    return facts


def main():
    # The line is there for this run only: the script of the pool has none after it.
    before = dict(pool.LOOKS)
    pool.LOOKS["shared"] = shared_of
    try:
        pool.main()
    finally:
        pool.LOOKS.clear()
        pool.LOOKS.update(before)


if __name__ == "__main__":
    main()
