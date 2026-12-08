"""The statistics of the study: the grid bootstrap, exact binomial intervals, the weighted AUC and
the Mann-Whitney test.

The project has no SciPy. Thus this module uses numpy and the standard library only.

The bootstrap resamples whole grids. All puzzles on one solution grid get the same weight in a
resample: the number of times that the resample drew the grid. Most statistics of the study are
ratios of sums over puzzles, for example a solved share or a mean number of cells. For a ratio, the
function `ratio_draws` adds the values of each grid first. After that, one matrix product gives
all resamples.
"""

import math

import numpy as np

RESAMPLES = 100_000
AUC_RESAMPLES = 1_000
CHUNK = 500  # The resamples in one matrix product.


def grid_index(grids, all_grids=None):
    """Return the position of each puzzle's grid in the list of different grids, and their count.

    With `all_grids`, the list has the different grids of `all_grids`. Two calls with the same
    `all_grids` and seed then give the same weight to the same grid.
    """
    if all_grids is not None:
        unique = np.unique(np.asarray(all_grids))
        return np.searchsorted(unique, np.asarray(grids)).ravel(), len(unique)
    _, index = np.unique(np.asarray(grids), return_inverse=True)
    return index.ravel(), int(index.max()) + 1 if len(index) else 0


def weight_chunks(grid_count, resamples, seed):
    """Give the grid weights (chunk, grid_count) of the resamples, one chunk at a time."""
    generator = np.random.Generator(np.random.PCG64(seed))
    for first in range(0, resamples, CHUNK):
        count = min(CHUNK, resamples - first)
        draws = generator.integers(0, grid_count, size=(count, grid_count))
        places = (np.arange(count)[:, None] * grid_count + draws).ravel()
        weights = np.bincount(places, minlength=count * grid_count).reshape(count, grid_count)
        yield weights.astype(np.float64)


def ratio_draws(numerators, denominators, grids, seed, resamples=RESAMPLES):
    """Return the ratios (resamples, k) of the weighted sums of numerators and denominators.

    `numerators` and `denominators` have the shape (puzzles, k) or (puzzles). A ratio with a sum
    of 0 in its denominator is NaN.
    """
    numerators, denominators = np.asarray(numerators, float), np.asarray(denominators, float)
    flat = numerators.ndim == 1 and denominators.ndim == 1
    numerators, denominators = np.atleast_2d(numerators.T).T, np.atleast_2d(denominators.T).T
    index, count = grid_index(grids)
    sums_n = np.zeros((count, numerators.shape[1]))
    sums_d = np.zeros((count, denominators.shape[1]))
    np.add.at(sums_n, index, numerators)
    np.add.at(sums_d, index, denominators)
    parts = []
    for weights in weight_chunks(count, resamples, seed):
        with np.errstate(invalid="ignore", divide="ignore"):
            parts.append((weights @ sums_n) / (weights @ sums_d))
    draws = np.concatenate(parts)
    return draws[:, 0] if flat else draws


def ratio(numerators, denominators):
    """Return the ratio of the sums, the value with no resample."""
    total = np.sum(np.asarray(denominators, float), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sum(np.asarray(numerators, float), axis=0) / total


def interval(draws, tests=1, level=0.95):
    """Return the percentile interval of the draws at the level 1 - (1 - level) / tests.

    `tests` is the Bonferroni number of the question. The draws have the resamples on axis 0.
    """
    tail = (1 - level) / tests / 2
    low, high = np.nanquantile(draws, [tail, 1 - tail], axis=0)
    return low, high


def normal_interval(value, draws, tests=1, level=0.95):
    """Return value -/+ z times the standard deviation of the draws, at the corrected level."""
    z = normal_quantile(1 - (1 - level) / tests / 2)
    spread = np.nanstd(draws, axis=0, ddof=1)
    return value - z * spread, value + z * spread


def log_factorials(n):
    """Return log(k!) for k = 0 to n."""
    return np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])


def binomial_cdf(k, n, p):
    """Return the chance of k or fewer events in n tries, each with the chance p."""
    if k < 0:
        return 0.0
    if k >= n or p <= 0:
        return 1.0
    if p >= 1:
        return 0.0
    counts = np.arange(k + 1)
    logs = log_factorials(n)
    terms = logs[n] - logs[counts] - logs[n - counts] + counts * math.log(p)
    terms += (n - counts) * math.log1p(-p)
    return float(min(1.0, np.exp(terms).sum()))


def bisect(function, target, rising):
    """Return the p in 0 to 1 where a monotone function of p has the target value."""
    low, high = 0.0, 1.0
    for _ in range(100):
        middle = (low + high) / 2
        if (function(middle) < target) == rising:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def clopper_pearson(events, tries, tests=1, level=0.95):
    """Return the exact (Clopper-Pearson) interval of a share at the level 1 - (1 - level) / tests.

    Use it for the share of events in a set with one puzzle on each grid.
    """
    tail = (1 - level) / tests / 2
    low = 0.0
    if events > 0:
        low = bisect(lambda p: 1 - binomial_cdf(events - 1, tries, p), tail, rising=True)
    high = 1.0
    if events < tries:
        high = bisect(lambda p: binomial_cdf(events, tries, p), tail, rising=False)
    return low, high


def mcnemar(gains, losses, tests=1, level=0.95):
    """Return the exact McNemar interval: the Clopper-Pearson interval of gains / (gains + losses).

    A lower bound above 0.5 shows more gains than losses. An upper bound below 0.5 shows fewer.
    """
    return clopper_pearson(gains, gains + losses, tests, level)


def hoeffding_p(auc_value, first_count, second_count):
    """Return the one-sided Hoeffding bound on the p-value of a two-sample U statistic.

    `auc_value` is U / (n1 n2) in the tested direction. Under the null hypothesis (one distribution
    for both samples), P(AUC - 1/2 >= t) <= exp(-2 k t^2) with k = min(n1, n2). The bound is valid
    with ties and in the far tail. It is conservative.
    """
    gap = max(0.0, auc_value - 0.5)
    return math.exp(-2 * min(first_count, second_count) * gap**2)


def weighted_median_draws(values, grids, seed, resamples=RESAMPLES, all_grids=None):
    """Return the weighted median of the values (puzzles) in each resample of the grids.

    The weighted median is the smallest value where the sum of the weights up to it is at least
    half of all weights. `all_grids` is as in `grid_index`.
    """
    values = np.asarray(values, float)
    order = np.argsort(values, kind="stable")
    index, count = grid_index(np.asarray(grids)[order], all_grids)
    parts = []
    for weights in weight_chunks(count, resamples, seed):
        puzzle_weights = weights[:, index]
        cumulative = np.cumsum(puzzle_weights, axis=1)
        place = np.argmax(cumulative >= cumulative[:, -1:] / 2, axis=1)
        parts.append(values[order][place])
    return np.concatenate(parts)


def weighted_median(values):
    """Return the median as `weighted_median_draws` defines it, with all weights 1."""
    values = np.sort(np.asarray(values, float))
    return values[math.ceil(len(values) / 2) - 1]


def auc(scores, labels, weights=None):
    """Return the area under the ROC curve: the chance that a positive has a larger score.

    A tie counts one half. `weights` gives a weight to each item. The labels are True or False.
    """
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    weights = np.ones(len(scores)) if weights is None else np.asarray(weights, float)
    values, inverse = np.unique(scores, return_inverse=True)
    positive = np.bincount(inverse, weights * labels, minlength=len(values))
    negative = np.bincount(inverse, weights * ~labels, minlength=len(values))
    below = np.cumsum(negative) - negative  # The negative weight with a smaller score.
    total = positive.sum() * negative.sum()
    return float((positive * (below + negative / 2)).sum() / total) if total else math.nan


def auc_draws(scores, labels, puzzles, grids, seed, resamples=AUC_RESAMPLES, all_grids=None):
    """Return the AUC in each resample. `puzzles` gives the puzzle of each item.

    `grids` gives the grid of each puzzle. The items of a puzzle keep the weight of its grid.
    `all_grids` is as in `grid_index`.
    """
    index, count = grid_index(grids, all_grids)
    item_grid = index[np.asarray(puzzles)]
    labels = np.asarray(labels, bool)
    _, inverse = np.unique(np.asarray(scores, float), return_inverse=True)
    inverse = inverse.ravel()
    size = int(inverse.max()) + 1 if len(inverse) else 0
    draws = []
    for weights in weight_chunks(count, resamples, seed):
        for row in weights:
            item = row[item_grid]
            positive = np.bincount(inverse, item * labels, minlength=size)
            negative = np.bincount(inverse, item * ~labels, minlength=size)
            below = np.cumsum(negative) - negative
            total = positive.sum() * negative.sum()
            draws.append((positive * (below + negative / 2)).sum() / total if total else math.nan)
    return np.array(draws)


def normal_quantile(p):
    """Return the quantile of the standard normal distribution, by bisection on `math.erf`."""
    low, high = -40.0, 40.0
    for _ in range(200):
        middle = (low + high) / 2
        if 0.5 * (1 + math.erf(middle / math.sqrt(2))) < p:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def upper_tail(z):
    """Return the chance that a standard normal value is larger than z."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def mann_whitney(first, second, alternative):
    """Return U of the first sample and the one-sided p-value of the Mann-Whitney U test.

    `alternative` is "greater" (the first sample has larger values) or "less". The p-value uses
    the normal form with the correction for ties and the continuity correction of 0.5.
    """
    first, second = np.asarray(first, float), np.asarray(second, float)
    n1, n2 = len(first), len(second)
    joined = np.concatenate([first, second])
    _, inverse, counts = np.unique(joined, return_inverse=True, return_counts=True)
    # The rank of a value is the mean of the places of its ties, from 1.
    ends = np.cumsum(counts)
    ranks = (ends - (counts - 1) / 2)[inverse]
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    n = n1 + n2
    ties = (counts**3 - counts).sum()
    variance = n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1)))
    if variance <= 0:
        return float(u), 1.0
    mean = n1 * n2 / 2
    if alternative == "greater":
        z = (u - mean - 0.5) / math.sqrt(variance)
    elif alternative == "less":
        z = (mean - u - 0.5) / math.sqrt(variance)
    else:
        raise ValueError(f"The alternative {alternative} is not known.")
    return float(u), upper_tail(z)
