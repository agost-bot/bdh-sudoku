"""These tests cover the statistics of the interpretability study."""

import itertools
import math

import numpy as np
import pytest

from bdh_sudoku.interpretability import stats


def test_ratio_draws_with_one_puzzle_per_grid():
    rng = np.random.default_rng(0)
    values = rng.random(50)
    draws = stats.ratio_draws(values, np.ones(50), np.arange(50), seed=1, resamples=2_000)
    assert draws.shape == (2_000,)
    assert abs(draws.mean() - values.mean()) < 0.01
    expected = values.std() / math.sqrt(50)
    assert abs(draws.std() - expected) / expected < 0.1


def test_ratio_draws_keep_a_grid_together():
    # Two grids with 10 puzzles each. Each resample has 0, 10 or 20 puzzles of the first grid.
    values = np.r_[np.ones(10), np.zeros(10)]
    grids = np.r_[np.zeros(10), np.ones(10)]
    draws = stats.ratio_draws(values, np.ones(20), grids, seed=2, resamples=500)
    assert set(np.round(draws, 6)) <= {0.0, 0.5, 1.0}


def test_ratio_draws_with_columns_are_paired():
    rng = np.random.default_rng(3)
    a = rng.random(30)
    numerators = np.stack([a, a + 1], axis=1)
    draws = stats.ratio_draws(numerators, np.ones((30, 2)), np.arange(30), seed=4, resamples=300)
    assert np.allclose(draws[:, 1] - draws[:, 0], 1.0)


def test_weights_have_the_grid_count_as_their_sum():
    for weights in stats.weight_chunks(7, 600, seed=5):
        assert (weights.sum(axis=1) == 7).all()


def test_interval_level():
    draws = np.arange(1, 10_001, dtype=float)
    low, high = stats.interval(draws, tests=1)
    assert abs(low - 250) < 2 and abs(high - 9_750) < 2
    low, high = stats.interval(draws, tests=10)
    assert abs(low - 25) < 2 and abs(high - 9_975) < 2


def test_weighted_median():
    values = np.array([5.0, 1.0, 3.0, 2.0])
    assert stats.weighted_median(values) == 2.0
    draws = stats.weighted_median_draws(values, np.arange(4), seed=6, resamples=200)
    assert set(draws) <= set(values)
    # With one grid, each resample has the same weights, so the median does not change.
    assert set(stats.weighted_median_draws(values, np.zeros(4), seed=6, resamples=50)) == {2.0}


def test_auc_against_pairs():
    rng = np.random.default_rng(7)
    scores = rng.integers(0, 5, 40).astype(float)
    labels = rng.random(40) < 0.4
    weights = rng.random(40)
    total = wins = 0.0
    for i, j in itertools.product(range(40), range(40)):
        if labels[i] and not labels[j]:
            pair = weights[i] * weights[j]
            total += pair
            score = 1.0 if scores[i] > scores[j] else 0.5 if scores[i] == scores[j] else 0.0
            wins += pair * score
    assert stats.auc(scores, labels, weights) == pytest.approx(wins / total)


def test_auc_draws():
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])
    labels = np.array([False, True, False, True, False, True])
    draws = stats.auc_draws(scores, labels, np.array([0, 0, 1, 1, 2, 2]), np.arange(3), seed=8,
                            resamples=50)
    assert np.allclose(draws, 1.0)


def test_normal_quantile():
    assert stats.normal_quantile(0.975) == pytest.approx(1.959964, abs=1e-5)
    assert stats.normal_quantile(0.5) == pytest.approx(0.0, abs=1e-9)
    assert stats.upper_tail(1.959964) == pytest.approx(0.025, abs=1e-6)


def slow_u(first, second):
    return sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in first for b in second)


def test_mann_whitney_against_a_loop():
    rng = np.random.default_rng(9)
    first = rng.integers(0, 6, 30).astype(float)
    second = rng.integers(0, 6, 40).astype(float)
    u, p = stats.mann_whitney(first, second, "greater")
    assert u == slow_u(first, second)
    # The normal form with the tie correction, from its definition.
    n1, n2 = 30, 40
    _, counts = np.unique(np.r_[first, second], return_counts=True)
    variance = n1 * n2 / 12 * ((n1 + n2 + 1) - (counts**3 - counts).sum() / (70 * 69))
    z = (u - n1 * n2 / 2 - 0.5) / math.sqrt(variance)
    assert p == pytest.approx(0.5 * math.erfc(z / math.sqrt(2)))
    _, p_less = stats.mann_whitney(first, second, "less")
    assert p_less == pytest.approx(stats.upper_tail((n1 * n2 / 2 - u - 0.5) / math.sqrt(variance)))


def test_mann_whitney_finds_a_shift():
    rng = np.random.default_rng(10)
    _, p = stats.mann_whitney(rng.normal(1, 1, 200), rng.normal(0, 1, 200), "greater")
    assert p < 1e-6
    _, p = stats.mann_whitney(rng.normal(1, 1, 200), rng.normal(0, 1, 200), "less")
    assert p > 0.99


def test_binomial_cdf_against_a_sum():
    n, p = 30, 0.2
    for k in (0, 5, 29, 30):
        expected = sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1))
        assert stats.binomial_cdf(k, n, p) == pytest.approx(expected, rel=1e-9)


def test_clopper_pearson():
    # Known values: 0 of 10 gives the upper bound 1 - 0.025^(1/10). 5 of 10 gives 0.1871 to 0.8129.
    assert stats.clopper_pearson(0, 10) == pytest.approx((0.0, 1 - 0.025 ** 0.1), abs=1e-9)
    assert stats.clopper_pearson(5, 10) == pytest.approx((0.18709, 0.81291), abs=1e-5)
    assert stats.clopper_pearson(10, 10)[1] == 1.0
    # At the bounds, the tail chances are the half of 1 - level.
    low, high = stats.clopper_pearson(37, 5_000, tests=5)
    assert 1 - stats.binomial_cdf(36, 5_000, low) == pytest.approx(0.005, rel=1e-6)
    assert stats.binomial_cdf(37, 5_000, high) == pytest.approx(0.005, rel=1e-6)


def test_mcnemar():
    assert stats.mcnemar(6, 0) == stats.clopper_pearson(6, 6)
    # With 6 gains and no loss, the two-sided exact test at 95% shows more gains.
    assert stats.mcnemar(6, 0)[0] > 0.5
    # At 99%, it does not: the exact two-sided p is 2 / 2^6 = 0.03125.
    assert stats.mcnemar(6, 0, level=0.99)[0] < 0.5


def test_hoeffding_p_is_a_bound():
    assert stats.hoeffding_p(0.5, 100, 4_000) == 1.0
    assert stats.hoeffding_p(0.4, 100, 4_000) == 1.0
    assert stats.hoeffding_p(0.75, 100, 4_000) == pytest.approx(math.exp(-12.5))
    # A permutation check: under the null hypothesis, the chance of a large AUC is below the bound.
    rng = np.random.default_rng(11)
    values = (rng.random(400) < 0.05) * rng.random(400)  # Sparse values with many ties.
    labels = np.zeros(400, dtype=bool)
    labels[:40] = True
    found = [stats.auc(values, rng.permutation(labels)) for _ in range(2_000)]
    tail = np.mean(np.array(found) >= 0.6)
    assert tail <= stats.hoeffding_p(0.6, 40, 360)


def test_ratio_draws_with_one_numerator_and_two_denominators():
    draws = stats.ratio_draws(np.ones(10), np.stack([np.ones(10), 2 * np.ones(10)], axis=1),
                              np.arange(10), seed=12, resamples=20)
    assert draws.shape == (20, 2) and np.allclose(draws, [1.0, 0.5])


def test_auc_draws_agree_with_the_weighted_auc():
    rng = np.random.default_rng(13)
    scores = rng.integers(0, 4, 60).astype(float)
    labels = rng.random(60) < 0.5
    puzzles = np.arange(60) // 3
    grids = np.arange(20) // 2
    draws = stats.auc_draws(scores, labels, puzzles, grids, seed=14, resamples=5)
    index, count = stats.grid_index(grids)
    for row, draw in zip(next(stats.weight_chunks(count, 5, 14)), draws, strict=True):
        assert draw == pytest.approx(stats.auc(scores, labels, row[index[puzzles]]))


def test_shared_grid_index_gives_the_same_weights():
    rng = np.random.default_rng(21)
    first_grids, second_grids = np.array([1, 2, 3, 5]), np.array([2, 5, 8])
    every = np.r_[first_grids, second_grids]
    first = stats.weighted_median_draws(rng.random(4), first_grids, 3, 50, all_grids=every)
    second = stats.weighted_median_draws(np.ones(3), second_grids, 3, 50, all_grids=every)
    assert first.shape == second.shape == (50,)
    # The weight of a grid comes from its place in the list of all grids.
    index, count = stats.grid_index(second_grids, every)
    assert count == 5 and index.tolist() == [1, 3, 4]
