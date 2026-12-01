"""Tests of the split rule, the draw, the leak tests and the saved split.

For each option of the rule, the draw agrees with a slow version that draws one grid at a time. The
test of the split compares each array with a new draw.
"""

import dataclasses
import decimal
import itertools
import json
import math
from fractions import Fraction

import numpy as np
import pytest
from made_up import SOURCE_NAMES, made_up_puzzles, write_csv

from bdh_sudoku import data, split
from bdh_sudoku.canonical import grid_numbers
from bdh_sudoku.split import Group, Miss, Number, Outcome, compare_misses, sign

PUZZLES, TRUE_GRIDS = made_up_puzzles(600, seed=40)
GRIDS = grid_numbers(PUZZLES.solutions)
OPTIONS = list(itertools.product(split.BASES, split.EXTRAS))
# These are the numbers of the NumPy version in requirements.lock.
FIRST_NUMBERS = [288, 85]


# The rule


def test_options_are_the_fractions_of_the_rule():
    assert [100 * base / 400 for base in split.BASES] == [1, 1.25, 1.5, 2, 3, 5]
    assert [100 * extra / 400 for extra in split.EXTRAS] == [i / 2 for i in range(21)]


def test_groups_use_the_source_and_the_number_of_puzzles_on_the_grid():
    masks = split.group_masks(PUZZLES, GRIDS)
    counts = {grid: (TRUE_GRIDS == grid).sum() for grid in range(600)}
    for i, (source, grid) in enumerate(zip(PUZZLES.sources, TRUE_GRIDS, strict=True)):
        expected = {
            "overall": True,
            "forum_hardest": source in (1, 2, 3),
            "forum_hardest_alone": source in (1, 2, 3) and counts[grid] == 1,
            "hardest_lists": source in (2, 3),
        }
        assert {name: mask[i] for name, mask in masks.items()} == expected
    assert all(mask.any() for mask in masks.values())
    assert [SOURCE_NAMES[i] for i in (2, 3)] == list(split.HARDEST_LISTS)


def test_group_numbers():
    counts, hardest_grids = np.array([3, 0, 2, 1]), np.array([True, True, False, False])
    assert split.group_numbers(counts, hardest_grids) == Group(6, squares=14, with_hardest=3)


def test_estimates_follow_the_formulas():
    groups = {
        "overall": Group(puzzles=100_000, squares=1_500_000, with_hardest=20_000),
        "forum_hardest": Group(puzzles=40_000, squares=90_000, with_hardest=15_000),
        "forum_hardest_alone": Group(puzzles=30_000, squares=30_000, with_hardest=5_000),
        "hardest_lists": Group(puzzles=5_000, squares=8_000, with_hardest=5_000),
    }
    # The base is 1% and the extra part is 4%. Thus e = 0.01 + 0.98 · 0.04 = 0.0492.
    outcome = split.estimate(groups, 4, 16)
    assert outcome.shares == {
        "overall": 2 * (Fraction(80_000, 100) + 20_000 * Fraction("0.0492")) / 100_000,
        "forum_hardest": 2 * (Fraction(25_000, 100) + 15_000 * Fraction("0.0492")) / 40_000,
        "forum_hardest_alone": 2 * (Fraction(25_000, 100) + 5_000 * Fraction("0.0492")) / 30_000,
        "hardest_lists": Fraction("0.0984"),
    }
    numbers = {name: number.value() for name, number in outcome.numbers["each set"].items()}
    assert numbers == pytest.approx(
        {
            "overall": 1000 - 1.645 * math.sqrt(0.0099 * 1_500_000),
            "forum_hardest": 400 - 1.645 * math.sqrt(0.0099 * 90_000),
            "forum_hardest_alone": 300 - 1.645 * math.sqrt(0.0099 * 30_000),
            "hardest_lists": 246 - 1.645 * math.sqrt(0.0492 * 0.9508 * 8_000),
        }
    )
    assert outcome.margins["each set"] == pytest.approx(
        {
            "overall": 196 * math.sqrt(0.0475 * (1 + 14 * 0.1) / numbers["overall"]),
            "forum_hardest": 196 * math.sqrt(0.0475 * 1.125 / numbers["forum_hardest"]),
            "forum_hardest_alone": 196 * math.sqrt(0.0475 / numbers["forum_hardest_alone"]),
            "hardest_lists": 196 * math.sqrt(0.0475 * 1.06 / numbers["hardest_lists"]),
            "pair": 196 * math.sqrt(0.089 * (1 + 14 * 0.005) / numbers["overall"]),
        }
    )


def test_margin_with_no_puzzles_has_no_limit():
    groups = {name: Group(10, 10, 10) for name in ("overall", *split.REPORTED_GROUPS)}
    outcome = split.estimate(groups, 4, 0)
    assert not any(number.is_positive() for number in outcome.numbers["each set"].values())
    assert outcome.worst_miss.ratio() == math.inf
    assert not outcome.meets_targets
    report = split._report((4, 0), outcome)
    assert report["worst_miss"] is None
    assert report["meets_targets"] is False


def outcome(overall="0.02", group="0.05", miss=1.0):
    shares = dict.fromkeys(split.REPORTED_GROUPS, Fraction(group)) | {"overall": Fraction(overall)}
    misses = [Miss(Fraction(str(miss)) ** 2, Number(Fraction(1)))]
    return Outcome(shares, numbers={}, margins={}, misses=misses)


def test_options_exactly_at_the_limits_are_inside():
    groups = {name: Group(1000, 1000, 1000) for name in ("overall", *split.REPORTED_GROUPS)}
    assert split.estimate(groups, 6, 0).shares["overall"] == Fraction(3, 100)
    assert split.estimate(groups, 6, 0).inside_limits
    assert not split.estimate(groups, 6, 2).inside_limits
    assert outcome("0.03", "0.1").inside_limits
    assert not outcome("0.03000000000000000001", "0.1").inside_limits
    for name in split.REPORTED_GROUPS:
        one_group = outcome("0.03", "0.1")
        one_group.shares[name] = Fraction("0.10000000000000000001")
        assert not one_group.inside_limits


def test_sign_agrees_with_many_digits_and_has_no_round_off():
    rng = np.random.default_rng(42)

    def decimal_of(fraction):
        return decimal.Decimal(fraction.numerator) / decimal.Decimal(fraction.denominator)

    with decimal.localcontext(prec=200):
        for _ in range(3000):
            number = Fraction(int(rng.integers(-60, 61)), int(rng.integers(1, 9)))
            plus, minus = (
                Fraction(int(rng.integers(0, 900)), int(rng.integers(1, 9))) for _ in range(2)
            )
            value = decimal_of(number) + decimal_of(plus).sqrt() - decimal_of(minus).sqrt()
            # This difference is much smaller than each possible result that is not zero.
            expected = 0 if abs(value) < decimal.Decimal("1e-100") else int(value.compare(0))
            assert sign(number, plus, minus) == expected
    tiny = Fraction(1, 10**60)
    # The exact value is zero: 1 + 2 - 3, 3 + 0 - 3, -3 + 5 - 2, 0, and 0 + sqrt(2) - sqrt(2).
    for number, plus, minus in ((1, 4, 9), (3, 0, 9), (-3, 25, 4), (0, 0, 0), (0, 2, 2)):
        number, plus, minus = Fraction(number), Fraction(plus), Fraction(minus)
        assert sign(number, plus, minus) == 0
        assert sign(number + tiny, plus, minus) == 1
        assert sign(number - tiny, plus, minus) == -1
        assert sign(number, plus, minus + tiny) == -1


def test_misses_have_an_exact_order():
    def miss(needed, mean, square=0):
        return Miss(Fraction(needed), Number(Fraction(mean), Fraction(square)))

    # The squares of these ratios are 2 / 4, 2 / (5 - 1), 3 / (7 - 1) and 1 / (9 - 7).
    same = [miss(2, 4), miss(2, 5, 1), miss(3, 7, 1), miss(1, 9, 49)]
    tiny = Fraction(1, 10**60)
    for first, second in itertools.product(same, repeat=2):
        assert compare_misses(first, second) == 0
        larger = Miss(second.needed + tiny, second.number)
        assert compare_misses(first, larger) == -1
        assert compare_misses(larger, first) == 1
    # A ratio with no limit is larger than each other ratio. Two of them are equal.
    no_limit = [miss(1, 0), miss(5, 3, 9), miss(9, -1), miss(9, 1, 2)]
    for first in no_limit:
        assert first.ratio() == math.inf
        assert compare_misses(first, miss(10**9, 1)) == 1
        assert compare_misses(miss(10**9, 1), first) == -1
        assert all(compare_misses(first, second) == 0 for second in no_limit)
    assert miss(2, 5, 1).ratio() == pytest.approx(0.5**0.5)


def outcome_of(miss, overall="0.02"):
    return dataclasses.replace(outcome(overall), misses=[miss])


def test_rule_uses_the_exact_misses_and_not_their_floats():
    # These two misses are equal, but their floats are different.
    misses = []
    for a, b, k in itertools.product(range(5, 60), range(1, 5), (3, 7, 11)):
        first = Miss(Fraction(a), Number(Fraction(b)))
        second = Miss(Fraction(a, k), Number(Fraction(b, k)))
        if first.ratio() < second.ratio() and first.ratio() > 1:
            misses = [first, second]
    assert misses and compare_misses(*misses) == 0
    # The second option removes fewer puzzles. With floats, the rule selects the first option.
    outcomes = {(4, 0): outcome_of(misses[0]), (5, 0): outcome_of(misses[1], "0.01")}
    assert split.choose_option(outcomes) == (5, 0)

    # This margin is larger than its target by a very small part. Its float is the target.
    missed = outcome_of(Miss(1 + Fraction(1, 10**30), Number(Fraction(1))), "0.01")
    assert missed.worst_miss.ratio() == 1
    assert not missed.meets_targets
    assert split._report((4, 0), missed)["meets_targets"] is False
    assert split.choose_option({(4, 0): missed, (5, 0): outcome("0.02")}) == (5, 0)


def test_report_keeps_a_very_small_number():
    # With floats, the mean and the square root of this group are equal. Their difference is not 0.
    group = Group(puzzles=3_706_713, squares=51_287_428_341, with_hardest=3_706_713)
    groups = dict.fromkeys(("overall", *split.REPORTED_GROUPS), group)
    result = split.estimate(groups, 4, 0)
    number = result.numbers["each set"]["hardest_lists"]
    assert float(number.mean) == math.sqrt(number.square)
    assert number.is_positive()
    assert number.value() == pytest.approx(2.73153e-12, rel=1e-5)
    report = split._report((4, 0), result)
    assert report["worst_miss"] == pytest.approx(result.worst_miss.ratio())
    assert report["margins"]["each set"]["hardest_lists"] is not None
    # For other numbers, the two forms agree. In the last case, mean + sqrt(square) is zero.
    for mean, square in ((7, 5), (Fraction(1, 3), Fraction(1, 81)), (3, 10), (0, 4), (-2, 4)):
        number = Number(Fraction(mean), Fraction(square))
        assert number.value() == pytest.approx(float(mean) - math.sqrt(square))


def test_a_number_of_exactly_zero_has_no_limit():
    # In this example, each option inside the limits has a miss with no limit. With floats, the
    # estimate of one option is 2.84e-14 and not zero. Then the rule selects that option.
    groups = {
        "overall": Group(60_000, 692_762, 7_238),
        "forum_hardest": Group(12_238, 645_000, 7_238),
        "forum_hardest_alone": Group(11_392, 11_392, 6_392),
        "hardest_lists": Group(7_238, 640_000, 7_238),
    }
    outcomes = {option: split.estimate(groups, *option) for option in OPTIONS}
    number = outcomes[5, 8].numbers["each set"]["hardest_lists"]
    assert float(number.mean) - math.sqrt(number.square) > 0
    assert sign(number.mean, 0, number.square) == 0
    inside = [option for option in OPTIONS if outcomes[option].inside_limits]
    assert all(outcomes[option].worst_miss.ratio() == math.inf for option in inside)
    assert len(inside) == 15
    assert split.choose_option(outcomes) == (4, 0)


def needed_number(groups, name):
    return split.spread(groups, name) / split.TARGETS[name] ** 2


# With 2,000 puzzles, the margin of this group is exactly 1 point. A float gives a larger value.
EXACT = Group(puzzles=45_619, squares=89_429, with_hardest=45_619)


def test_margin_exactly_at_its_target_meets_it():
    groups = dict.fromkeys(("overall", *split.REPORTED_GROUPS), EXACT)
    assert split.spread(groups, "hardest_lists") == 2000
    many = dict.fromkeys(groups, Number(Fraction(10**9)))
    at_target = many | {"hardest_lists": Number(Fraction(2000))}
    result = split.make_outcome(groups, {}, {"selection": at_target})
    # With floats, this formula gives a value that is larger than the target.
    margin = result.margins["selection"]["hardest_lists"]
    assert 1 < 196 * math.sqrt(0.95 * (1 - 0.95) * (1 + (89_429 / 45_619 - 1) * 0.1) / 2000)
    assert margin == pytest.approx(1, abs=1e-15)
    assert result.meets_targets
    # The rule and the report use the exact result.
    shares = outcome("0.02").shares
    exact = dataclasses.replace(result, shares=shares)
    assert split.choose_option({(4, 0): exact, (5, 0): outcome("0.03", miss=0.5)}) == (4, 0)
    assert split._report((4, 0), exact)["meets_targets"] is True
    missed = many | {"hardest_lists": Number(Fraction(1999))}
    assert not split.make_outcome(groups, {}, {"selection": missed}).meets_targets


@pytest.mark.parametrize("name", split.TARGETS)
def test_worst_miss_is_the_ratio_of_a_margin_to_its_target(name):
    groups = {
        group: Group(puzzles=1000 + i, squares=3001 + i, with_hardest=10)
        for i, group in enumerate(("overall", *split.REPORTED_GROUPS))
    }
    numbers = dict.fromkeys(groups, Number(Fraction(10**9)))
    # This margin is 1.5 times its target. All other margins are very small.
    number = Number(needed_number(groups, name) / Fraction("2.25"))
    result = split.make_outcome(
        groups, {}, {"selection": numbers | {"overall" if name == "pair" else name: number}}
    )
    assert result.worst_miss.ratio() == pytest.approx(1.5)
    assert result.margins["selection"][name] == pytest.approx(1.5 * float(split.TARGETS[name]))
    # A pair margin of 0.65 is 1.3 times its target. It is a larger miss than a group margin of 1.2.
    in_pair = Number(needed_number(groups, "pair") / Fraction("1.69"))
    in_group = Number(needed_number(groups, "forum_hardest") / Fraction("1.44"))
    pair, group = (
        split.make_outcome(groups, {}, {"selection": numbers | changed})
        for changed in ({"overall": in_pair}, {"forum_hardest": in_group})
    )
    assert pair.margins["selection"]["pair"] < group.margins["selection"]["forum_hardest"]
    assert compare_misses(pair.worst_miss, group.worst_miss) == 1


@pytest.mark.parametrize("set_name", ["each set", "selection", "confirmation"])
@pytest.mark.parametrize("name", split.TARGETS)
def test_each_target_counts_with_no_round_off(set_name, name):
    groups = {
        group: Group(puzzles=1000 + i, squares=3001 + i, with_hardest=10)
        for i, group in enumerate(("overall", *split.REPORTED_GROUPS))
    }
    many = dict.fromkeys(groups, Number(Fraction(10**9)))
    group = "overall" if name == "pair" else name
    needed = needed_number(groups, name)
    for change, expected in ((0, True), (Fraction(1, 10**40), False)):
        numbers = many | {group: Number(needed - change + 5, Fraction(25))}
        result = split.make_outcome(groups, {}, {set_name: numbers})
        # The confirmation set has no target for a pair of models.
        no_target = set_name == "confirmation" and name == "pair"
        assert result.meets_targets == (expected or no_target)
        assert ("pair" in result.margins[set_name]) == (set_name != "confirmation")


MISSED = {"miss": 2}
RULE_CASES = [
    # Two options meet each target. The rule selects the option that removes fewer puzzles.
    ({(4, 0): outcome(miss=1.01), (5, 0): outcome("0.02"), (6, 0): outcome("0.03")}, (5, 0)),
    ({(4, 40): outcome("0.025", miss=0.5), (5, 0): outcome("0.02")}, (5, 0)),
    # An option outside a limit is not possible.
    ({(4, 0): outcome("0.031"), (5, 0): outcome(group="0.11"), (6, 0): outcome(miss=3)}, (6, 0)),
    # No option meets each target. The rule selects the smallest worst miss.
    ({(4, 0): outcome("0.01", miss=1.2), (5, 0): outcome("0.03", miss=1.1)}, (5, 0)),
    # With the same worst miss: fewer puzzles, the smaller base, and the smaller extra part.
    ({(4, 0): outcome("0.02", **MISSED), (5, 0): outcome("0.01", **MISSED)}, (5, 0)),
    ({(5, 0): outcome(**MISSED), (4, 8): outcome(**MISSED)}, (4, 8)),
    ({(4, 8): outcome(**MISSED), (4, 6): outcome(**MISSED)}, (4, 6)),
    # With the same number of removed puzzles: the smaller base, and the smaller extra part.
    ({(5, 0): outcome(), (4, 8): outcome(miss=0.9)}, (4, 8)),
    ({(4, 8): outcome(miss=0.5), (4, 6): outcome()}, (4, 6)),
]


@pytest.mark.parametrize(("outcomes", "expected"), RULE_CASES)
def test_rule_selects_the_option(outcomes, expected):
    assert split.choose_option(outcomes) == expected
    assert split.choose_option(dict(reversed(outcomes.items()))) == expected


def test_no_option_inside_the_limits_is_an_error():
    with pytest.raises(RuntimeError, match="No option"):
        split.choose_option({(4, 0): outcome("0.031")})


# The draw


def slow_draw(per_grid, hardest_grids, base, extra):
    """Draw one grid at a time. Return the set and the part of each held-out grid."""
    generator = np.random.Generator(np.random.PCG64(71002))
    starts = [generator.integers(0, 400), generator.integers(0, 400)]
    ranked = sorted(range(len(per_grid)), key=lambda grid: (per_grid[grid], grid))
    drawn = {}
    for part, k, start in (("base", base, starts[0]), ("extra", extra, starts[1])):
        if part == "extra":
            ranked = [grid for grid in ranked if hardest_grids[grid] and grid not in drawn]
        new = {}
        for j, grid in enumerate(ranked):
            x = (j * k + start) % 400
            if x < k:
                new[grid] = ("selection", part)
            elif k <= x < 2 * k:
                new[grid] = ("confirmation", part)
        drawn |= new
    return drawn


def fast_draw(per_grid, hardest_grids, base, extra):
    sets, in_base = split.draw_grids(per_grid, hardest_grids, base, extra)
    names = {number: name for name, number in split.HELD_OUT.items()}
    return {
        int(grid): (names[sets[grid]], "base" if in_base[grid] else "extra")
        for grid in np.flatnonzero(sets)
    }


def test_draw_agrees_with_the_slow_draw_for_each_option():
    rng = np.random.default_rng(41)
    per_grid, hardest_grids = rng.integers(1, 9, 3001), rng.random(3001) < 0.4
    for option in OPTIONS:
        drawn = fast_draw(per_grid, hardest_grids, *option)
        assert drawn == slow_draw(per_grid.tolist(), hardest_grids, *option)


def test_base_has_the_correct_number_of_grids_of_each_size():
    # The draw uses each 400th part of the order. Thus the number of grids is almost exact.
    per_grid = np.repeat(np.arange(1, 6), 4000)
    for base in split.BASES:
        sets, in_base = split.draw_grids(per_grid, np.zeros(20_000, dtype=bool), base, 40)
        for size, number in itertools.product(range(1, 6), split.HELD_OUT.values()):
            assert abs((in_base & (sets == number) & (per_grid == size)).sum() - 10 * base) <= 1


def test_first_random_numbers_of_the_draw():
    generator = np.random.Generator(np.random.PCG64(split.DRAW_SEED))
    assert [int(generator.integers(0, 400)) for _ in range(2)] == FIRST_NUMBERS


# The split of made-up puzzles


@pytest.fixture
def large_option(monkeypatch):
    """Use an option with many grids for the small number of made-up puzzles."""
    monkeypatch.setattr(split, "BASES", (20,))
    monkeypatch.setattr(split, "EXTRAS", (40,))
    monkeypatch.setattr(split, "MOST_REMOVED", Fraction(1))
    monkeypatch.setattr(split, "MOST_REMOVED_FROM_GROUP", Fraction(1))


def test_split_has_the_correct_rows(large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    # The slow draw uses the true grids in the order of their canonical forms.
    number_of = dict(zip(TRUE_GRIDS.tolist(), GRIDS.tolist(), strict=True))
    assert len(number_of) == len(set(number_of.values())) == 600
    per_grid, hardest = [0] * 600, [False] * 600
    for grid, source in zip(TRUE_GRIDS.tolist(), PUZZLES.sources, strict=True):
        per_grid[number_of[grid]] += 1
        hardest[number_of[grid]] |= bool(source in (2, 3))
    drawn = slow_draw(per_grid, hardest, 20, 40)
    expected = {"training": [], "selection": [], "confirmation": []}
    random = {"selection": [], "confirmation": []}
    for row, grid in enumerate(TRUE_GRIDS.tolist()):
        if number_of[grid] not in drawn:
            expected["training"].append(row)
            continue
        set_name, part = drawn[number_of[grid]]
        if part == "base" or PUZZLES.sources[row] in (2, 3):
            expected[set_name].append(row)
            random[set_name].append(part == "base")
    for name, rows in expected.items():
        order = np.argsort(arrays[name])
        np.testing.assert_array_equal(arrays[name][order], rows)
        if name != "training":
            np.testing.assert_array_equal(arrays[f"{name}_random"][order], random[name])
            assert 0 < sum(random[name]) < len(random[name])
    fixed_order = np.random.Generator(np.random.PCG64(71004)).permutation(expected["selection"])
    np.testing.assert_array_equal(arrays["selection"], fixed_order)

    # The numbers in the settings agree with the rows. Only one group uses the extra grids.
    assert all(
        isinstance(number, int)
        for numbers in settings["draw"]["numbers"].values()
        for number in numbers.values()
    )
    masks = split.group_masks(PUZZLES, GRIDS)
    for name in ("selection", "confirmation"):
        rows, is_random = arrays[name], arrays[f"{name}_random"]
        numbers = settings["draw"]["numbers"][name]
        assert numbers == {
            group: int(mask[rows][is_random | (group == "hardest_lists")].sum())
            for group, mask in masks.items()
        }
        assert ("pair" in settings["draw"]["margins"][name]) == (name == "selection")
    # The selected option has the estimates, and the draw has the real numbers.
    assert settings["selected"]["numbers"].keys() == {"each set"}
    in_sets = sum(len(rows) for rows in expected.values())
    assert in_sets < len(TRUE_GRIDS), "The test needs puzzles with no score on the extra grids."
    kept = {group: int(mask[arrays["training"]].sum()) for group, mask in masks.items()}
    shares = {group: 1 - kept[group] / int(mask.sum()) for group, mask in masks.items()}
    assert settings["draw"]["shares"] == pytest.approx(shares)


def test_sets_share_no_true_grid(large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    sets = [set(TRUE_GRIDS[arrays[name]]) for name in ("training", "selection", "confirmation")]
    for first, second in itertools.combinations(sets, 2):
        assert first and second and not first & second
    table = split.check_split(PUZZLES, GRIDS, arrays, settings)
    names = ("training", "selection", "confirmation")
    for name, grids in zip(names, sets, strict=True):
        assert table["sets"][name]["grids"] == len(grids)
        assert table["sets"][name]["puzzles"] == len(arrays[name])
    assert all(pair == {"grids": 0, "puzzles": 0} for pair in table["shared"].values())


def test_draw_that_breaks_a_limit_removes_the_option(monkeypatch):
    monkeypatch.setattr(split, "MOST_REMOVED_FROM_GROUP", Fraction(1))
    real, draws = split.real_outcome, []

    def break_three_draws(groups, counts, sets, in_base):
        draws.append((groups, sets))
        drawn = real(groups, counts, sets, in_base)
        if len(draws) <= 3:
            drawn.shares["overall"] = Fraction("0.0300001")
        return drawn

    monkeypatch.setattr(split, "real_outcome", break_three_draws)
    _, settings = split.make_split(PUZZLES, GRIDS)
    # After each rejected draw, the rule selects the best of all other options.
    groups = draws[0][0]
    outcomes = {option: split.estimate(groups, *option) for option in OPTIONS}
    expected = []
    for _ in range(4):
        expected.append(split.choose_option(outcomes))
        del outcomes[expected[-1]]
    reports = [*settings["rejected_draws"], settings["selected"]]
    assert [(o["base"], o["extra"]) for o in reports] == [(b / 400, e / 400) for b, e in expected]
    assert len(draws) == 4
    assert all(not o["inside_limits"] for o in settings["rejected_draws"])
    assert settings["draw"]["inside_limits"]
    # The settings have each option, also the rejected options.
    options = [(o["base"], o["extra"]) for o in settings["options"]]
    assert options == [(base / 400, extra / 400) for base, extra in OPTIONS]


# The leak tests


@pytest.mark.parametrize(
    ("first", "second"),
    [("training", "selection"), ("training", "confirmation"), ("selection", "confirmation")],
)
def test_leak_test_finds_different_puzzles_on_one_grid(large_option, first, second):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    # Move one puzzle to the other set. Other puzzles on its grid stay in the second set.
    grids = TRUE_GRIDS[arrays[second]]
    position = next(i for i, grid in enumerate(grids) if (grids == grid).sum() > 1)
    row = arrays[second][position]
    wrong = arrays | {
        first: np.append(arrays[first], row),
        second: np.delete(arrays[second], position),
        f"{second}_random": np.delete(arrays[f"{second}_random"], position),
    }
    shared = split.audit(PUZZLES, GRIDS, wrong)["shared"]
    assert shared.pop(f"{first} and {second}") == {"grids": 1, "puzzles": 0}
    assert all(pair == {"grids": 0, "puzzles": 0} for pair in shared.values())
    with pytest.raises(RuntimeError, match="A leak test failed"):
        split.check_split(PUZZLES, GRIDS, wrong, settings)


def test_leak_test_finds_a_shared_puzzle_with_different_grids(large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    # Two different grids can have the same clues, if the clues are cells with equal digits.
    clues, solutions = PUZZLES.clues.copy(), PUZZLES.solutions
    held_out, training = arrays["confirmation"][0], arrays["training"][0]
    equal = solutions[held_out] == solutions[training]
    assert GRIDS[held_out] != GRIDS[training] and equal.any()
    clues[[held_out, training]] = np.where(equal, solutions[held_out], 0)
    copied = dataclasses.replace(PUZZLES, clues=clues)
    data.check_solutions(copied)
    assert split.audit(copied, GRIDS, arrays)["shared"]["training and confirmation"] == {
        "grids": 0,
        "puzzles": 1,
    }
    with pytest.raises(RuntimeError, match="A leak test failed"):
        split.check_split(copied, GRIDS, arrays, settings)


def test_training_set_must_have_each_other_puzzle(large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    for rows in (arrays["training"][1:], np.append(arrays["training"], arrays["training"][-1])):
        with pytest.raises(RuntimeError, match="must have each puzzle"):
            split.check_split(PUZZLES, GRIDS, arrays | {"training": rows}, settings)


def change_set(arrays, rows, random, name="selection"):
    """Change the values of a set, but not its types. Thus a wrong type cannot cause the error."""
    random_name = f"{name}_random"
    return arrays | {
        name: np.array(rows, dtype=arrays[name].dtype),
        random_name: np.array(random, dtype=arrays[random_name].dtype),
    }


@pytest.mark.parametrize("name", ["selection", "confirmation"])
def test_held_out_sets_must_have_the_correct_puzzles_and_flags(large_option, name):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    rows, random = arrays[name].tolist(), arrays[f"{name}_random"].tolist()
    grids = TRUE_GRIDS[rows].tolist()
    split.check_split(PUZZLES, GRIDS, arrays, settings)
    for is_random in (True, False):
        # Each of these puzzles has another puzzle with a score on its grid.
        i = next(
            i for i, grid in enumerate(grids) if random[i] == is_random and grids.count(grid) > 1
        )
        flags = f"{name}_random"
        changes = [
            ("duplicate row", name, [*rows, rows[i]], [*random, random[i]]),
            ("absent row", name, rows[:i] + rows[i + 1 :], random[:i] + random[i + 1 :]),
            ("wrong flag", flags, rows, [*random[:i], not random[i], *random[i + 1 :]]),
            ("absent flag", flags, rows, random[:-1]),
        ]
        # With no change, the test passes.
        split.check_split(PUZZLES, GRIDS, change_set(arrays, rows, random, name), settings)
        for _, wrong_name, wrong_rows, wrong_random in changes:
            wrong = change_set(arrays, wrong_rows, wrong_random, name)
            with pytest.raises(RuntimeError, match=f"array {wrong_name} is not the same"):
                split.check_split(PUZZLES, GRIDS, wrong, settings)


@pytest.mark.parametrize("name", ["selection", "confirmation"])
def test_duplicate_puzzle_cannot_replace_a_puzzle_with_the_same_flag(large_option, name):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    order = np.argsort(arrays[name])
    rows, random = arrays[name][order], arrays[f"{name}_random"][order]
    grids = TRUE_GRIDS[rows]
    i = next(
        i for i in range(len(rows) - 1)
        if random[i] and random[i + 1] and (grids == grids[i]).sum() > 1
    )
    # Only the value of one row changes. The order, the flags and the number of rows stay the same.
    wrong = arrays[name].copy()
    wrong[order[i]] = rows[i + 1]
    with pytest.raises(RuntimeError, match=f"array {name} is not the same"):
        split.check_split(PUZZLES, GRIDS, arrays | {name: wrong}, settings)


@pytest.mark.parametrize("name", ["selection", "confirmation"])
def test_flag_of_a_grid_with_only_hardest_list_puzzles_must_agree_with_the_draw(
    large_option, name
):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    rows, random = arrays[name], arrays[f"{name}_random"]
    others = {grid for grid, source in zip(GRIDS, PUZZLES.sources, strict=True) if source < 2}
    # These grids have no puzzle that shows if they are base grids or extra grids.
    changed = {grid for grid in GRIDS[rows].tolist() if grid not in others}
    for grid in changed:
        wrong = random ^ (GRIDS[rows] == grid)
        with pytest.raises(RuntimeError, match=f"array {name}_random is not the same"):
            split.check_split(PUZZLES, GRIDS, arrays | {f"{name}_random": wrong}, settings)
    assert len(changed) >= 2


def test_leak_test_does_not_use_the_saved_grid_numbers(large_option):
    # With a different wrong number for each puzzle, two sets share true grids.
    arrays, settings = split.make_split(PUZZLES, np.arange(len(GRIDS)))
    with pytest.raises(RuntimeError, match="A leak test failed"):
        split.check_split(PUZZLES, GRIDS, arrays, settings)
    # The saved numbers must also be correct.
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    wrong = arrays["grids"].copy()
    wrong[0] = (wrong[0] + 1) % 600
    with pytest.raises(RuntimeError, match="array grids is not the same"):
        split.check_split(PUZZLES, GRIDS, arrays | {"grids": wrong}, settings)


def test_arrays_must_have_the_correct_type(large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    for name, array in arrays.items():
        other = array.astype(np.uint8 if array.dtype == bool else np.int64)
        np.testing.assert_array_equal(other, array)
        with pytest.raises(RuntimeError, match=f"array {name} is not the same"):
            split.check_split(PUZZLES, GRIDS, arrays | {name: other}, settings)


def test_split_must_be_the_draw_of_the_selected_option(large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    for key in ("base_parts", "extra_parts"):
        other = settings | {"selected": settings["selected"] | {key: 8}}
        with pytest.raises(RuntimeError, match="is not the same as in the draw"):
            split.check_split(PUZZLES, GRIDS, arrays, other)
    wrong_order = arrays | {"selection": np.sort(arrays["selection"])}
    with pytest.raises(RuntimeError, match="array selection is not the same"):
        split.check_split(PUZZLES, GRIDS, wrong_order, settings)


def test_puzzle_with_no_score_cannot_be_in_a_held_out_set(large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    used = np.concatenate([arrays[name] for name in ("training", "selection", "confirmation")])
    no_score = np.setdiff1d(np.arange(len(GRIDS)), used)
    in_selection = np.isin(GRIDS[no_score], GRIDS[arrays["selection"]])
    row = no_score[in_selection][0]
    wrong = change_set(
        arrays, [*arrays["selection"], row], [*arrays["selection_random"], False]
    )
    with pytest.raises(RuntimeError, match="is not the same as in the draw"):
        split.check_split(PUZZLES, GRIDS, wrong, settings)


def test_wrong_solution_stops_the_split_test(large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    clues = PUZZLES.clues.copy()
    clues[7, 3] = PUZZLES.solutions[7, 3] % 9 + 1
    with pytest.raises(ValueError, match="data test failed"):
        split.check_split(dataclasses.replace(PUZZLES, clues=clues), GRIDS, arrays, settings)


# The command and the saved files


def run_command(monkeypatch, folder, out):
    train = folder / "train.csv"
    monkeypatch.setattr(data, "TRAIN_SHA256", data.sha256(train.read_bytes()))
    monkeypatch.setattr(data, "TRAIN_PUZZLES", len(PUZZLES.clues))
    monkeypatch.setattr("sys.argv", ["split", "--train", str(train), "--out", str(out)])
    split.main()


def checksums(folder):
    return {path.name: data.sha256(path.read_bytes()) for path in folder.iterdir()}


def test_second_run_gives_the_same_files(tmp_path, monkeypatch, large_option):
    write_csv(tmp_path / "train.csv", PUZZLES)
    folders = tmp_path / "first", tmp_path / "second"
    for folder in folders:
        run_command(monkeypatch, tmp_path, folder)
    assert checksums(folders[0]) == checksums(folders[1])
    arrays, settings, exploration = split.load_split(folders[0])
    expected, _ = split.make_split(PUZZLES, GRIDS)
    assert arrays.keys() == expected.keys() == settings["rows"].keys()
    for name, array in expected.items():
        np.testing.assert_array_equal(arrays[name], array)
        assert arrays[name].dtype == array.dtype
    assert exploration == json.loads((folders[0] / "exploration.json").read_text())
    assert exploration["before_split"]["puzzles"] == len(PUZZLES.clues)
    assert exploration["after_split"]["all"]["puzzles"] == len(arrays["training"])
    assert settings["train_sha256"] == data.sha256((tmp_path / "train.csv").read_bytes())
    assert settings["audit"] == split.audit(PUZZLES, GRIDS, expected)
    # The settings have the values that the rule used in this test.
    assert settings["rule"]["bases"] == [0.05] and settings["rule"]["extras"] == [0.1]
    assert settings["rule"]["most_removed"] == settings["rule"]["most_removed_from_group"] == 1

    # A saved split does not change.
    with pytest.raises(SystemExit):
        run_command(monkeypatch, tmp_path, folders[0])
    with pytest.raises(FileExistsError):
        split.save_split(folders[0], PUZZLES, GRIDS, arrays, settings, {})
    assert checksums(folders[0]) == checksums(folders[1])


def test_settings_have_the_values_of_the_rule():
    rule = split.rule_settings()
    assert rule == {
        "parts": 400,
        "bases": [0.01, 0.0125, 0.015, 0.02, 0.03, 0.05],
        "extras": [i / 200 for i in range(21)],
        "hardest_lists": ("puzzles5_forum_hardest_1905_11+", "puzzles6_forum_hardest_1106"),
        "most_removed": 0.03,
        "most_removed_from_group": 0.1,
        "targets": {
            "forum_hardest": 1,
            "forum_hardest_alone": 1,
            "hardest_lists": 1,
            "pair": 0.5,
        },
        "accuracy": 0.95,
        "disagreement": 0.089,
        "score_correlation": 0.1,
        "pair_correlation": 0.005,
        "points": 196,
        "lower_bound": 1.645,
    }


def test_leak_stops_the_command_before_it_saves_the_split(tmp_path, monkeypatch, large_option):
    write_csv(tmp_path / "train.csv", PUZZLES)
    real = split.make_split

    def leak(puzzles, grids):
        arrays, settings = real(puzzles, grids)
        arrays["training"] = np.append(arrays["training"], arrays["selection"][0])
        return arrays, settings

    monkeypatch.setattr(split, "make_split", leak)
    with pytest.raises(RuntimeError, match="A leak test failed"):
        run_command(monkeypatch, tmp_path, tmp_path / "split")
    # The command also makes no temporary folder.
    assert [path.name for path in tmp_path.iterdir()] == ["train.csv"]


@pytest.mark.parametrize(
    "name, message",
    [
        ("training", "must have each puzzle"),
        ("grids", "array grids is not the same"),
        ("settings", "is not the same as in the draw"),
    ],
)
def test_command_tests_the_saved_files_before_they_get_their_final_name(
    tmp_path, monkeypatch, large_option, name, message
):
    write_csv(tmp_path / "train.csv", PUZZLES)
    real, folder = split.load_split, tmp_path / "split"

    def load_wrong_split(path):
        arrays, settings, exploration = real(path)
        if name == "training":
            arrays["training"] = arrays["training"][1:]
        elif name == "grids":
            arrays["grids"] = np.roll(arrays["grids"], 1)
        else:
            settings["selected"]["base_parts"] += 1
        return arrays, settings, exploration

    monkeypatch.setattr(split, "load_split", load_wrong_split)
    with pytest.raises(RuntimeError, match=message):
        run_command(monkeypatch, tmp_path, folder)
    assert not folder.exists()
    # The stopped command does not prevent the next command.
    monkeypatch.setattr(split, "load_split", real)
    run_command(monkeypatch, tmp_path, folder)
    split.load_split(folder)


@pytest.fixture
def saved_split(tmp_path, large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    folder = tmp_path / "split"
    split.save_split(folder, PUZZLES, GRIDS, arrays, settings, {"total": 1})
    split.load_split(folder)
    return folder


FILES = ("settings.json", "exploration.json", *(f"{name}.npy" for name in split.ARRAYS))


@pytest.mark.parametrize("name", FILES)
def test_each_changed_or_absent_file_is_an_error(saved_split, name):
    path = saved_split / name
    content = path.read_bytes()
    path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    with pytest.raises(ValueError, match=f"The checksum of {name}"):
        split.load_split(saved_split)
    path.rename(saved_split / "moved")
    with pytest.raises(FileNotFoundError):
        split.load_split(saved_split)


@pytest.mark.parametrize("name", FILES)
def test_list_of_checksums_must_have_each_file(saved_split, name):
    path = saved_split / split.CHECKSUMS
    saved = json.loads(path.read_text())
    assert saved.keys() == set(FILES)
    path.write_text(json.dumps({key: value for key, value in saved.items() if key != name}))
    with pytest.raises(ValueError, match="does not have the correct files"):
        split.load_split(saved_split)
    path.write_text(json.dumps(saved | {"other.npy": ""}))
    with pytest.raises(ValueError, match="does not have the correct files"):
        split.load_split(saved_split)


def test_loader_can_test_the_checksums_of_the_project_split(saved_split):
    assert split.PROJECT_SHA256.keys() == {*FILES} - {"settings.json"}
    found = {name: checksums(saved_split)[name] for name in split.PROJECT_SHA256}
    split.load_split(saved_split, found)
    for name, checksum in split.PROJECT_SHA256.items():
        assert len(checksum) == 64
        with pytest.raises(ValueError, match=f"{name} is not the expected checksum"):
            split.load_split(saved_split, found | {name: checksum})


@pytest.mark.parametrize("name", FILES)
def test_loader_uses_the_content_with_the_correct_checksum(saved_split, monkeypatch, name):
    expected, settings, exploration = split.load_split(saved_split)
    real = data.sha256

    def change_after_the_checksum(content):
        (saved_split / name).write_bytes(b"changed")
        return real(content)

    monkeypatch.setattr(data, "sha256", change_after_the_checksum)
    arrays, new_settings, new_exploration = split.load_split(saved_split)
    assert new_settings == settings
    assert new_exploration == exploration == {"total": 1}
    for array_name, array in expected.items():
        np.testing.assert_array_equal(arrays[array_name], array)


def test_other_users_can_read_the_saved_split(saved_split):
    assert saved_split.stat().st_mode & 0o777 == 0o755


def test_row_counts_must_agree(saved_split):
    path = saved_split / "settings.json"
    settings = json.loads(path.read_text())
    settings["rows"]["selection"] += 1
    path.write_text(json.dumps(settings))
    saved = json.loads((saved_split / split.CHECKSUMS).read_text())
    saved["settings.json"] = data.sha256(path.read_bytes())
    (saved_split / split.CHECKSUMS).write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="row counts"):
        split.load_split(saved_split)


def test_stopped_save_leaves_no_folder_with_the_final_name(tmp_path, monkeypatch, large_option):
    arrays, settings = split.make_split(PUZZLES, GRIDS)
    folder, real = tmp_path / "new" / "split", split.json.dumps

    def stop(values, **kwargs):
        raise OSError("The disk is full.")

    monkeypatch.setattr(split.json, "dumps", stop)
    with pytest.raises(OSError, match="disk is full"):
        split.save_split(folder, PUZZLES, GRIDS, arrays, settings, {})
    assert not folder.exists()
    # The stopped save does not prevent the next save.
    monkeypatch.setattr(split.json, "dumps", real)
    split.save_split(folder, PUZZLES, GRIDS, arrays, settings, {})
    split.load_split(folder)
    assert {path.name for path in folder.iterdir()} == {*FILES, split.CHECKSUMS}


def test_split_with_no_list_of_checksums_is_not_complete(saved_split):
    (saved_split / split.CHECKSUMS).rename(saved_split / "moved")
    with pytest.raises(FileNotFoundError):
        split.load_split(saved_split)
