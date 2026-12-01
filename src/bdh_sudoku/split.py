"""The split rule, the draw and the tests of the split.

The split has three sets: a training set, a selection set and a confirmation set. The unit of the
split is the solution grid. The puzzles on one grid are never in two sets.

- The base of a held-out set is a random part of all grids. The puzzles on these grids are the
  random puzzles.
- The extra part is a random part of the other grids with a puzzle of the hardest lists. On these
  grids, only the puzzles of the hardest lists get a score. The other puzzles are in no set.

The rule selects the two fractions from fixed options. From the options inside the limits, it
selects the option that meets each target and removes the fewest puzzles. If no option meets each
target, it selects the option with the smallest worst miss. The worst miss is the largest ratio of a
margin to its target. If two options are equal, the rule selects the option that removes fewer
puzzles. After that, it selects the smaller base and then the smaller extra part.

The margins are estimates. The accuracy, the disagreement and the two correlations are assumptions
of the project. The rule compares the limits, the targets and the misses with no round-off.

This command makes the split and the totals of the data exploration:
`python -m bdh_sudoku.split`
"""

import argparse
import dataclasses
import functools
import io
import itertools
import json
import math
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np

from bdh_sudoku import data
from bdh_sudoku.canonical import grid_numbers
from bdh_sudoku.environment import REPO_DIR
from bdh_sudoku.explore import after_split, before_split
from bdh_sudoku.grid import grid_keys

DRAW_SEED = 71002
SELECTION_ORDER_SEED = 71004

HARDEST_LISTS = ("puzzles5_forum_hardest_1905_11+", "puzzles6_forum_hardest_1106")

# The options of the rule. A fraction is a number of parts, and one part is 1/400 of the grids.
PARTS = 400
BASES = (4, 5, 6, 8, 12, 20)  # 1, 1.25, 1.5, 2, 3 and 5%
EXTRAS = tuple(range(0, 41, 2))  # 0 to 10% in steps of 0.5%

# The limits: the largest part of all puzzles, and of each reported group, that leaves training.
MOST_REMOVED = Fraction(3, 100)
MOST_REMOVED_FROM_GROUP = Fraction(10, 100)

# The largest margins in points. "pair" is the difference of the overall scores of two models.
TARGETS = {
    "forum_hardest": Fraction(1),
    "forum_hardest_alone": Fraction(1),
    "hardest_lists": Fraction(1),
    "pair": Fraction(1, 2),
}
REPORTED_GROUPS = ("forum_hardest", "forum_hardest_alone", "hardest_lists")

ACCURACY = Fraction("0.95")
DISAGREEMENT = Fraction("0.089")
SCORE_CORRELATION = Fraction("0.1")
PAIR_CORRELATION = Fraction("0.005")
POINTS = 196  # 1.96 standard deviations of a normal distribution, in points: a 95% margin.
LOWER_BOUND = Fraction("1.645")  # The standard deviations from the mean to the lower 5% bound.

# The number of each set in the draw. Each grid starts in the training set.
TRAINING, SELECTION, CONFIRMATION = 0, 1, 2
HELD_OUT = {"selection": SELECTION, "confirmation": CONFIRMATION}


@dataclasses.dataclass(frozen=True)
class Group:
    """The numbers of one group. A value `v` is its number of puzzles on one grid."""

    puzzles: int  # V, the sum of all v.
    squares: int  # Q, the sum of all v².
    with_hardest: int  # H, its number of puzzles on grids with a hardest-list puzzle.


def group_numbers(counts, hardest_grids):
    """Return the `Group` for the number of its puzzles on each grid."""
    return Group(int(counts.sum()), int((counts**2).sum()), int(counts[hardest_grids].sum()))


def sign(number, plus, minus):
    """Return the sign of number + sqrt(plus) - sqrt(minus): -1, 0 or 1. It has no round-off.

    The arguments are fractions. The sign of x + y is the sign of x · |x| + y · |y|.
    """

    def sign_of(value):
        return (value > 0) - (value < 0)

    # If x = number + sqrt(plus) is negative, the result is -1. If not, x² - minus has its sign.
    if sign_of(number * abs(number) + plus) < 0:
        return -1
    a, b = number**2 + plus - minus, 2 * number  # x² - minus = a + b · sqrt(plus)
    return sign_of(a * abs(a) + b * abs(b) * plus)


class Number(NamedTuple):
    """The number of puzzles with a score, `mean - sqrt(square)`, with no round-off."""

    mean: Fraction
    square: Fraction = Fraction(0)

    def is_positive(self):
        return sign(self.mean, 0, self.square) > 0

    def value(self):
        """Return the number for a report. If it is whole and has no square root, it is exact."""
        if self.square == 0 and self.mean.denominator == 1:
            return int(self.mean)
        root = math.sqrt(self.square)
        if self.mean <= 0:
            return float(self.mean) - root
        # If the two parts are almost equal, their difference has a large round-off. This form does
        # not have it, because the subtraction is exact.
        return float(self.mean**2 - self.square) / (float(self.mean) + root)


class Miss(NamedTuple):
    """The ratio of a margin to its target. Its square is `needed / number`.

    If there are exactly `needed` puzzles, the margin is the same as the target. If the number is
    not positive, the ratio has no limit.
    """

    needed: Fraction
    number: Number

    def ratio(self):
        """Return the ratio for a report."""
        number = self.number.value()
        return math.sqrt(self.needed / number) if number > 0 else math.inf


def compare_misses(first, second):
    """Return -1, 0 or 1 if the first miss is smaller than, equal to or larger than the second."""
    limited = [miss.number.is_positive() for miss in (first, second)]
    if not all(limited):
        return limited[1] - limited[0]
    # Compare a / (b - sqrt(c)) with d / (e - sqrt(f)). Both numbers are positive.
    (a, (b, c)), (d, (e, f)) = first, second
    return sign(a * e - d * b, d**2 * c, a**2 * f)


by_miss = functools.cmp_to_key(compare_misses)
ON_TARGET = Miss(Fraction(1), Number(Fraction(1)))


@dataclasses.dataclass(frozen=True)
class Outcome:
    """The result of one option, from the estimates or from the real draw."""

    shares: dict[str, Fraction]  # The share of each group that leaves the training set.
    numbers: dict[str, dict[str, Number]]  # For each set and group: the puzzles with a score.
    margins: dict[str, dict[str, float]]  # For each set: the margins in points, for the report.
    misses: list[Miss]  # One miss for each target in each set.

    @property
    def inside_limits(self):
        groups = (self.shares[name] for name in REPORTED_GROUPS)
        return self.shares["overall"] <= MOST_REMOVED and max(groups) <= MOST_REMOVED_FROM_GROUP

    @property
    def worst_miss(self):
        return max(self.misses, key=by_miss)

    @property
    def meets_targets(self):
        return compare_misses(self.worst_miss, ON_TARGET) <= 0


def group_masks(puzzles, grids):
    """Return a mask of the puzzles of each group. The source of a puzzle gives its group."""
    names = puzzles.source_names
    forum_hardest = np.array(["forum_hardest" in name for name in names])[puzzles.sources]
    alone = np.bincount(grids)[grids] == 1
    return {
        "overall": np.ones(len(grids), dtype=bool),
        "forum_hardest": forum_hardest,
        "forum_hardest_alone": forum_hardest & alone,
        "hardest_lists": np.array([name in HARDEST_LISTS for name in names])[puzzles.sources],
    }


def spread(groups, name):
    """Return the value `a` of a margin. For n puzzles, the margin is sqrt(a / n) points.

    The margin of one score is 196 · sqrt(0.95 · 0.05 · f / n), with c = 0.10. The margin of "pair"
    is 196 · sqrt(0.089 · f / n), with c = 0.005. The factor f = 1 + (Q / V - 1) · c is for the
    puzzles on the same grid.
    """
    if name == "pair":
        group, variance, correlation = groups["overall"], DISAGREEMENT, PAIR_CORRELATION
    else:
        group, variance = groups[name], ACCURACY * (1 - ACCURACY)
        correlation = SCORE_CORRELATION
    factor = 1 + (Fraction(group.squares, group.puzzles) - 1) * correlation
    return POINTS**2 * variance * factor


def make_outcome(groups, shares, numbers):
    """Return the `Outcome` for the `Number` of each group in each set.

    Only the confirmation set has no margin for "pair". If a number is not positive, its margin has
    no limit.
    """
    margins, misses = {}, []
    for set_name, values in numbers.items():
        margins[set_name] = {}
        for name in groups if set_name == "confirmation" else (*groups, "pair"):
            number = values["overall" if name == "pair" else name]
            # The margin is sqrt(a / n). Thus its ratio to 1 point is the miss for a target of 1.
            margin = Miss(spread(groups, name), number)
            margins[set_name][name] = margin.ratio()
            if name in TARGETS:
                misses.append(Miss(margin.needed / TARGETS[name] ** 2, number))
    return Outcome(shares, numbers, margins, misses)


def estimate(groups, base, extra):
    """Return the estimated `Outcome` of one option. The two sets have the same estimates.

    A grid is in the base of one set with the chance b. A grid with a hardest-list puzzle is in one
    set with the chance e = b + (1 - 2 · b) · h. The share of a group that leaves the training set
    is 2 · (b · (V - H) + e · H) / V. The estimate n of its number of puzzles with a score is a
    lower 5% bound. It is r · V - 1.645 · sqrt(r · (1 - r) · Q). For the hardest lists, r is e. For
    the other groups, r is b.
    """
    b, h = Fraction(base, PARTS), Fraction(extra, PARTS)
    e = b + (1 - 2 * b) * h
    shares, numbers = {}, {}
    for name, group in groups.items():
        others = group.puzzles - group.with_hardest
        shares[name] = 2 * (b * others + e * group.with_hardest) / group.puzzles
        r = e if name == "hardest_lists" else b
        numbers[name] = Number(r * group.puzzles, LOWER_BOUND**2 * r * (1 - r) * group.squares)
    return make_outcome(groups, shares, {"each set": numbers})


def choose_option(outcomes):
    """Return the option (base, extra) that the rule selects from the estimated outcomes."""
    inside = {option: outcome for option, outcome in outcomes.items() if outcome.inside_limits}
    if not inside:
        raise RuntimeError("No option is inside the limits.")
    good = [option for option, outcome in inside.items() if outcome.meets_targets]
    if good:
        return min(good, key=lambda option: (inside[option].shares["overall"], *option))
    return min(
        inside,
        key=lambda option: (
            by_miss(inside[option].worst_miss),
            inside[option].shares["overall"],
            *option,
        ),
    )


def draw_grids(per_grid, hardest_grids, base, extra):
    """Draw the set of each grid.

    `per_grid` has the number of puzzles on each grid. The order of its grids is the byte order of
    their canonical forms. `hardest_grids` is True for a grid with a puzzle of the hardest lists.

    Return the set of each grid, and a mask of the grids in the base of a held-out set.
    """
    generator = np.random.Generator(np.random.PCG64(DRAW_SEED))
    base_start = int(generator.integers(0, PARTS))
    extra_start = int(generator.integers(0, PARTS))
    sets = np.full(len(per_grid), TRAINING, dtype=np.int8)

    def draw(grids, k, start):
        x = (np.arange(len(grids)) * k + start) % PARTS
        sets[grids[x < k]] = SELECTION
        sets[grids[(x >= k) & (x < 2 * k)]] = CONFIRMATION

    # A stable sort keeps the byte order of the grids with the same number of puzzles.
    order = np.argsort(per_grid, kind="stable")
    draw(order, base, base_start)
    in_base = sets != TRAINING
    draw(order[hardest_grids[order] & ~in_base[order]], extra, extra_start)
    return sets, in_base


def real_outcome(groups, counts, sets, in_base):
    """Return the `Outcome` of a draw. `counts` has the puzzles of each group on each grid."""
    shares = {
        name: Fraction(int(values[sets != TRAINING].sum()), groups[name].puzzles)
        for name, values in counts.items()
    }
    numbers = {}
    for set_name, number in HELD_OUT.items():
        in_set = sets == number
        numbers[set_name] = {
            # Only the group of the hardest lists also uses the extra grids.
            name: Number(
                Fraction(
                    int(values[in_set if name == "hardest_lists" else in_set & in_base].sum())
                )
            )
            for name, values in counts.items()
        }
    return make_outcome(groups, shares, numbers)


def rule_settings():
    """Return the values that the rule uses, for the saved settings."""
    return {
        "parts": PARTS,
        "bases": [base / PARTS for base in BASES],
        "extras": [extra / PARTS for extra in EXTRAS],
        "hardest_lists": HARDEST_LISTS,
        "most_removed": float(MOST_REMOVED),
        "most_removed_from_group": float(MOST_REMOVED_FROM_GROUP),
        "targets": {name: float(target) for name, target in TARGETS.items()},
        "accuracy": float(ACCURACY),
        "disagreement": float(DISAGREEMENT),
        "score_correlation": float(SCORE_CORRELATION),
        "pair_correlation": float(PAIR_CORRELATION),
        "points": POINTS,
        "lower_bound": float(LOWER_BOUND),
    }


def _report(option, outcome):
    """Return the values of an option for a file of JavaScript Object Notation (JSON).

    A value with no limit is None.
    """

    def finite(value):
        return value if math.isfinite(value) else None

    return {
        "base_parts": option[0],
        "extra_parts": option[1],
        "base": option[0] / PARTS,
        "extra": option[1] / PARTS,
        "shares": {name: float(share) for name, share in outcome.shares.items()},
        "numbers": {
            set_name: {name: number.value() for name, number in numbers.items()}
            for set_name, numbers in outcome.numbers.items()
        },
        "margins": {
            set_name: {name: finite(margin) for name, margin in margins.items()}
            for set_name, margins in outcome.margins.items()
        },
        "worst_miss": finite(outcome.worst_miss.ratio()),
        "inside_limits": outcome.inside_limits,
        "meets_targets": outcome.meets_targets,
    }


def count_puzzles(masks, grids):
    """Return the number of puzzles of each group on each grid."""
    return {
        name: np.bincount(grids[mask], minlength=int(grids.max()) + 1)
        for name, mask in masks.items()
    }


def make_arrays(masks, grids, sets, in_base):
    """Return the arrays of the split for the set of each grid (see `draw_grids`)."""
    random = in_base[grids]
    scored = random | masks["hardest_lists"]
    rows = {name: np.flatnonzero((sets[grids] == n) & scored) for name, n in HELD_OUT.items()}
    order = np.random.Generator(np.random.PCG64(SELECTION_ORDER_SEED))
    rows["selection"] = order.permutation(rows["selection"])
    arrays = {
        "grids": grids.astype(np.int32),
        "training": np.flatnonzero(sets[grids] == TRAINING).astype(np.int32),
    }
    for name, values in rows.items():
        arrays[name] = values.astype(np.int32)
        arrays[f"{name}_random"] = random[values]
    return arrays


def make_split(puzzles, grids):
    """Select an option, draw the sets, and return the arrays and the settings of the split.

    `grids` has the number of the solution grid of each puzzle (see `canonical.grid_numbers`).
    """
    masks = group_masks(puzzles, grids)
    counts = count_puzzles(masks, grids)
    hardest_grids = counts["hardest_lists"] > 0
    groups = {name: group_numbers(values, hardest_grids) for name, values in counts.items()}

    outcomes = {option: estimate(groups, *option) for option in itertools.product(BASES, EXTRAS)}
    rejected = {}
    while True:
        option = choose_option({o: x for o, x in outcomes.items() if o not in rejected})
        sets, in_base = draw_grids(counts["overall"], hardest_grids, *option)
        drawn = real_outcome(groups, counts, sets, in_base)
        if drawn.inside_limits:
            break
        rejected[option] = drawn

    settings = {
        "seeds": {"draw": DRAW_SEED, "selection_order": SELECTION_ORDER_SEED},
        "rule": rule_settings(),
        "groups": {name: dataclasses.asdict(group) for name, group in groups.items()},
        "options": [_report(o, outcome) for o, outcome in outcomes.items()],
        "rejected_draws": [_report(o, outcome) for o, outcome in rejected.items()],
        "selected": _report(option, outcomes[option]),
        "draw": _report(option, drawn),
    }
    return make_arrays(masks, grids, sets, in_base), settings


def audit(puzzles, grids, arrays):
    """Return the numbers of puzzles and grids of each set, and what each pair of sets shares.

    `grids` has the number of each solution grid from `grid_numbers`, not from the saved array.
    """
    names = ("training", "selection", "confirmation")
    keys = grid_keys(puzzles.clues)
    sets = {name: (grids[arrays[name]], keys[arrays[name]]) for name in names}
    table = {
        name: {
            "puzzles": len(set_grids),
            "grids": len(np.unique(set_grids)),
            "random_puzzles": int(arrays.get(f"{name}_random", np.zeros(0)).sum()),
        }
        for name, (set_grids, _) in sets.items()
    }
    shared = {
        f"{first} and {second}": {
            "grids": len(np.intersect1d(sets[first][0], sets[second][0])),
            "puzzles": len(np.intersect1d(sets[first][1], sets[second][1])),
        }
        for first, second in itertools.combinations(names, 2)
    }
    return {"sets": table, "shared": shared}


def check_split(puzzles, grids, arrays, settings):
    """Do the data tests and the leak tests. If one fails, raise an error. Return the audit.

    `grids` must come from `grid_numbers`, because the saved grid numbers can be wrong. After the
    leak tests, the function does the draw for the selected option again. The values and the types
    of the arrays must be the same as in this draw.
    """
    data.check_solutions(puzzles)
    table = audit(puzzles, grids, arrays)
    if any(number for pair in table["shared"].values() for number in pair.values()):
        raise RuntimeError(f"A leak test failed. Two sets share data: {table['shared']}.")
    held_out = np.concatenate([grids[arrays[name]] for name in HELD_OUT])
    if not np.array_equal(arrays["training"], np.flatnonzero(~np.isin(grids, held_out))):
        raise RuntimeError("The training set must have each puzzle that is not on a held-out grid.")

    masks = group_masks(puzzles, grids)
    counts = count_puzzles(masks, grids)
    option = settings["selected"]["base_parts"], settings["selected"]["extra_parts"]
    drawn = draw_grids(counts["overall"], counts["hardest_lists"] > 0, *option)
    for name, expected in make_arrays(masks, grids, *drawn).items():
        array = arrays[name]
        if array.dtype != expected.dtype or not np.array_equal(array, expected):
            raise RuntimeError(f"The array {name} is not the same as in the draw.")
    return table


ARRAYS = ("grids", "training", "selection", "confirmation")
ARRAYS += ("selection_random", "confirmation_random")
CHECKSUMS = "checksums.json"

# The checksums of the files in the split of this project. `settings.json` is not in this list. The
# last digits of the numbers in its report are not part of the split.
PROJECT_SHA256 = {
    "confirmation.npy": "adaa5ef19d4d38700457dd067c8f28be6d1e61b1503d7d1277b15a25dfc0f0b8",
    "confirmation_random.npy": "c3789990a15ccb6272842b585ae35c506aab43aea8a98ef1c0c1d70f494a99af",
    "exploration.json": "b1b7ac59f68c3e56dacf069bfb81c4be0da6e90a95abce00590aa4b20373d633",
    "grids.npy": "837cfd0c16bf379def1526c13e8c2b12012159779c2082fc252a7ce274a19a60",
    "selection.npy": "3a9e8987844c92891b8124207f622975e81eea872274a5c543e5951b62efbee9",
    "selection_random.npy": "7a12cc4cbe0d77e90e3e77a40ed11ec8df7db0ff6a6f800f45d11dd7fa9d84e9",
    "training.npy": "a081da3ae6cbfda4ccb48c3bdeb7fbf79fb2020cf8e5fdd88c77cfa40ce80815",
}


def save_split(folder, puzzles, grids, arrays, settings, exploration):
    """Save the split in a new folder, with the row counts and the checksum of each other file.

    The function saves the files in a temporary folder. It loads them and does all tests of
    `check_split`. Only after that, it gives the folder its final name. Thus a folder with the final
    name is complete and correct.
    """
    if folder.exists():
        raise FileExistsError(f"The folder {folder} exists. A saved split does not change.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    new = Path(tempfile.mkdtemp(prefix=f"{folder.name}-", dir=folder.parent))

    def save_json(name, values):
        (new / name).write_text(json.dumps(values, indent=1, allow_nan=False) + "\n")

    for name in ARRAYS:
        np.save(new / f"{name}.npy", arrays[name])
    save_json("settings.json", settings | {"rows": {name: len(arrays[name]) for name in ARRAYS}})
    save_json("exploration.json", exploration)
    files = sorted(new.iterdir())
    save_json(CHECKSUMS, {path.name: data.sha256(path.read_bytes()) for path in files})
    saved_arrays, saved_settings, _ = load_split(new)
    check_split(puzzles, grids, saved_arrays, saved_settings)
    new.chmod(0o755)  # mkdtemp gives access only to the owner.
    new.rename(folder)


def load_split(folder, expected=None):
    """Return the arrays, the settings and the exploration totals of a saved split.

    The function tests the files and the row counts. All results come from the content that has the
    correct checksums. `expected` can give the checksums of files, for example `PROJECT_SHA256`.
    """
    checksums = json.loads((folder / CHECKSUMS).read_bytes())
    files = {f"{name}.npy" for name in ARRAYS} | {"settings.json", "exploration.json"}
    if checksums.keys() != files:
        raise ValueError(f"{CHECKSUMS} does not have the correct files.")
    contents = {name: (folder / name).read_bytes() for name in checksums}
    for name, content in contents.items():
        if data.sha256(content) != checksums[name]:
            raise ValueError(f"The checksum of {name} is not the saved checksum.")
        if expected and checksums[name] != expected.get(name, checksums[name]):
            raise ValueError(f"The checksum of {name} is not the expected checksum.")
    settings = json.loads(contents["settings.json"])
    arrays = {name: np.load(io.BytesIO(contents[f"{name}.npy"])) for name in ARRAYS}
    if settings["rows"] != {name: len(array) for name, array in arrays.items()}:
        raise ValueError("The row counts are not the saved row counts.")
    return arrays, settings, json.loads(contents["exploration.json"])


def main():
    parser = argparse.ArgumentParser(description="Make the split and explore the data.")
    parser.add_argument("--train", type=Path, default=REPO_DIR / "data" / "train.csv")
    parser.add_argument("--out", type=Path, default=REPO_DIR / "data" / "split")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"The folder {args.out} exists. A saved split does not change.")

    puzzles = data.load_train(args.train)
    grids = grid_numbers(puzzles.solutions)
    exploration = {"before_split": before_split(puzzles, grids)}
    arrays, settings = make_split(puzzles, grids)
    table = check_split(puzzles, grids, arrays, settings)
    exploration["after_split"] = after_split(puzzles, arrays["training"])
    source = {
        "dataset": data.DATASET,
        "revision": data.REVISION,
        "train_sha256": data.TRAIN_SHA256,
    }
    all_settings = source | settings | {"audit": table}
    save_split(args.out, puzzles, grids, arrays, all_settings, exploration)
    print(json.dumps({"draw": settings["draw"], "audit": table}, indent=1))


if __name__ == "__main__":
    main()
