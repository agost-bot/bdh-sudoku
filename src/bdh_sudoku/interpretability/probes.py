"""Linear probes of the state: question 4 and the failure probe of question 1 (plan 3.4, M1.6).

A probe is a logistic regression on the 256 state values of a cell. The values are standardized
with the mean and the standard deviation of the training cells. The fit uses float64, all training
cells at a time, and L-BFGS with at most 400 iterations. The loss is the mean cross-entropy plus
|W|^2 / (2 n), with n training cells. The bias has no penalty. This is the objective of
scikit-learn `LogisticRegression(C=1)`.

The probes train on the cells of grid part A and give results on the cells of grid part B. The
margins keep the probe fixed and resample the grids of part B.
"""

import numpy as np
import torch

from bdh_sudoku.interpretability import dynamics, jobs, samples, stats
from bdh_sudoku.interpretability.layers import PEERS

ITERATIONS = 400
TESTS_4 = 24
DIGITS = 9


def fit(features, labels, classes):
    """Return the weights (features + 1, outputs) of a probe. `labels` has values 0 to classes - 1.

    With 2 classes, the probe has one output (the logit of class 1).
    """
    x = torch.as_tensor(features, dtype=torch.float64)
    x = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], dim=1)
    y = torch.as_tensor(labels, dtype=torch.long)
    outputs = 1 if classes == 2 else classes
    weights = torch.zeros(x.shape[1], outputs, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights], max_iter=ITERATIONS, tolerance_grad=1e-6, tolerance_change=1e-12,
        history_size=10, line_search_fn="strong_wolfe",
    )
    count = len(x)

    def loss_function():
        optimizer.zero_grad()
        logits = x @ weights
        if outputs == 1:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y.double())
        else:
            loss = torch.nn.functional.cross_entropy(logits, y)
        loss = loss + (weights[:-1] ** 2).sum() / (2 * count)
        loss.backward()
        return loss

    optimizer.step(loss_function)
    return weights.detach().numpy()


def scores(features, weights):
    """Return the logits (cells, outputs) of a probe."""
    return np.concatenate([features, np.ones((len(features), 1))], axis=1) @ weights


def standardize(train, *others):
    """Return the features standardized with the mean and the standard deviation of `train`."""
    mean, spread = train.mean(axis=0), train.std(axis=0)
    spread = np.where(spread > 0, spread, 1.0)
    return [(values - mean) / spread for values in (train, *others)]


def clue_candidates(clues):
    """Return True (n, 81, 9) for each digit that no clue peer of the cell shows."""
    clues = np.asarray(clues)
    shown = np.zeros((len(clues), 81, DIGITS + 1), dtype=bool)
    peer_clues = clues[:, PEERS]  # (n, 81, 20)
    rows = np.arange(len(clues))[:, None, None]
    cells = np.arange(81)[None, :, None]
    shown[rows, cells, peer_clues] = True
    return ~shown[:, :, 1:]


def accuracy_columns(correct, cells):
    """Return the correct cells and all cells of each puzzle (n), for a ratio of sums."""
    return (correct & cells).sum(axis=1).astype(float), cells.sum(axis=1).astype(float)


def paired_differences(columns, denominators, grids, tests, seed, pairs):
    """Return the ratios and the paired differences (first - second) with margins."""
    numerators = np.stack(columns, axis=1)
    denominators = np.stack(denominators, axis=1)
    draws = stats.ratio_draws(numerators, denominators, grids, seed)
    values = stats.ratio(numerators, denominators)
    out = {}
    for first, second in pairs:
        low, high = stats.interval(draws[:, first] - draws[:, second], tests)
        out[(first, second)] = dynamics.summary(values[first] - values[second], low, high)
    return values, out


def auc_draws_many(score_sets, labels, puzzles, grids, seed, resamples=stats.AUC_RESAMPLES):
    """Return the AUC of each score set in each resample (resamples, sets), with shared weights."""
    index, count = stats.grid_index(grids)
    item_grid = index[np.asarray(puzzles)]
    prepared = []
    for values in score_sets:
        _, inverse = np.unique(values, return_inverse=True)
        prepared.append(inverse.ravel())
    draws = []
    for weights in stats.weight_chunks(count, resamples, seed):
        for row in weights:
            item = row[item_grid]
            found = []
            for inverse in prepared:
                size = inverse.max() + 1
                positive = np.bincount(inverse, item * labels, minlength=size)
                negative = np.bincount(inverse, item * ~labels, minlength=size)
                below = np.cumsum(negative) - negative
                total = positive.sum() * negative.sum()
                found.append((positive * (below + negative / 2)).sum() / total if total else np.nan)
            draws.append(found)
    return np.array(draws)


def candidate_probes(train_states, test_states, train_cells, test_cells, train_labels,
                     test_labels):
    """Fit one binary probe per digit. Return the test scores (cells, 9) of the probes."""
    train_x, test_x = standardize(train_states[train_cells], test_states[test_cells])
    found = []
    for digit in range(DIGITS):
        weights = fit(train_x, train_labels[train_cells][:, digit].astype(int), 2)
        found.append(scores(test_x, weights)[:, 0])
    return np.stack(found, axis=1)


def question_4(index, first_states):
    """Return the summary of question 4.

    `index` is a `samples.GridIndex`. `first_states` has the first states s0 (n, 81, 256) of the
    official model on the probe puzzles (`model.embed`).
    """
    seed, tests = samples.SEEDS["bootstrap"], TESTS_4
    found = {model: dynamics.Condition(job, model)
             for job, model in (("J1", "official"), ("J2", "untrained"))}
    count = samples.SUBSETS["probes"][1]
    rows = found["official"].rows[:count]
    clues = found["official"].clues[:count]
    solutions = found["official"].solutions[:count]
    grids, parts = index(rows), index.part(rows)
    empty = clues == 0
    train = empty & (parts == 0)[:, None]
    test = empty & (parts == 1)[:, None]
    test_grids = grids[parts == 1]
    # The number of each part B puzzle in the list of part B puzzles, for the AUC resamples.
    test_puzzles = np.cumsum(parts == 1)[:, None] - 1 + np.zeros((1, 81), dtype=np.int64)
    candidates = clue_candidates(clues)
    out = {"puzzles": int(count), "train_puzzles": int((parts == 0).sum()),
           "test_puzzles": int((parts == 1).sum()), "steps": {}}

    def candidate_auc(states):
        return candidate_probes(states, states, train, test, candidates, candidates)

    rules = {}
    zero = candidate_auc(np.asarray(first_states, dtype=np.float64))
    for place, step in enumerate(jobs.POWERS):
        result = {}
        auc_scores = {}
        for model, condition in found.items():
            states = condition["states"][place][:count].astype(np.float64)
            train_x, test_x = standardize(states[train], states[test])
            weights = fit(train_x, solutions[train] - 1, DIGITS)
            predicted = np.zeros_like(solutions)
            predicted[test] = scores(test_x, weights).argmax(axis=1) + 1
            answers = condition.at("answers", [step])[0][:count]
            probe_columns = accuracy_columns(predicted == solutions, test)
            readout_columns = accuracy_columns(answers == solutions, test)
            keep = parts == 1
            values, differences = paired_differences(
                [probe_columns[0][keep], readout_columns[0][keep]],
                [probe_columns[1][keep], readout_columns[1][keep]],
                test_grids, tests, seed, [(0, 1)],
            )
            result[model] = {
                "probe_accuracy": float(values[0]),
                "readout_accuracy": float(values[1]),
                "probe_minus_readout": differences[(0, 1)],
            }
            auc_scores[model] = candidate_auc(states)
        labels = candidates[test]
        puzzles = test_puzzles[test]
        sets = [auc_scores["official"][:, d] for d in range(DIGITS)]
        sets += [auc_scores["untrained"][:, d] for d in range(DIGITS)]
        sets += [zero[:, d] for d in range(DIGITS)]
        values = [stats.auc(s, labels[:, d % DIGITS]) for d, s in enumerate(sets)]
        draws = np.concatenate([
            auc_draws_many(sets[d::DIGITS], labels[:, d], puzzles, test_grids, seed)
            for d in range(DIGITS)
        ], axis=1)
        # Columns of draws: digit 0 (official, untrained, s0), digit 1 (...), and so on.
        mean_draws = draws.reshape(len(draws), DIGITS, 3).mean(axis=1)
        means = np.array(values).reshape(3, DIGITS).mean(axis=1)
        official_auc = stats.normal_interval(means[0], mean_draws[:, 0], tests)
        difference = stats.normal_interval(
            means[0] - means[1], mean_draws[:, 0] - mean_draws[:, 1], tests
        )
        result["candidates"] = {
            "official_auc": dynamics.summary(means[0], *official_auc),
            "untrained_auc": dynamics.summary(
                means[1], *stats.normal_interval(means[1], mean_draws[:, 1], tests)
            ),
            "s0_auc": dynamics.summary(
                means[2], *stats.normal_interval(means[2], mean_draws[:, 2], tests)
            ),
            "official_minus_untrained": dynamics.summary(means[0] - means[1], *difference),
        }
        gap = result["official"]["probe_minus_readout"]
        rules[f"T_step{step}_a"] = (
            "the probe finds more than the answer" if gap["low"] > 0.01 else
            "about the same" if -0.01 <= gap["low"] and gap["high"] <= 0.01 else
            "the probe finds less" if gap["high"] < -0.01 else "unclear"
        )
        rules[f"T_step{step}_b"] = bool(official_auc[0] >= 0.90 and difference[0] >= 0.05)
        out["steps"][str(step)] = result
    out["rules"] = rules
    return out


def failure_probe(index, tests=dynamics.TESTS_1):
    """Return the failure probe M1.6 and the rules T13 and T14 of question 1."""
    seed = samples.SEEDS["bootstrap"]
    failures = dynamics.Condition("J4", "official")
    grids, parts = index(failures.rows), index.part(failures.rows)
    clues, solutions = failures.clues, failures.solutions
    candidates = clue_candidates(clues)
    out = {}
    for place, step in enumerate((jobs.MAIN_STEP, jobs.LONG_STEP)):
        states = failures["states"][place].astype(np.float64)
        answers = failures.at("answers", [step])[0]
        runner_up = failures.at("runners_up", [step])[0]
        unsolved = ~failures.solved(step)
        wrong = (clues == 0) & (answers != solutions) & unsolved[:, None]
        train = wrong & (parts == 0)[:, None]
        test = wrong & (parts == 1)[:, None]
        train_x, test_x = standardize(states[train], states[test])
        weights = fit(train_x, solutions[train] - 1, DIGITS)
        predicted = np.zeros_like(solutions)
        predicted[test] = scores(test_x, weights).argmax(axis=1) + 1
        # The clue guess: a uniform guess among the digits that the clues permit, without the
        # answer digit. The solution digit is one of them, so the expected accuracy is 1 / k.
        permitted = candidates & (np.arange(1, DIGITS + 1) != answers[..., None])
        guess = np.where(test, 1.0 / np.maximum(permitted.sum(axis=2), 1), 0.0)
        keep = test.any(axis=1)
        probe = accuracy_columns(predicted == solutions, test)
        runner = accuracy_columns(runner_up == solutions, test)
        values, differences = paired_differences(
            [probe[0][keep], runner[0][keep], guess.sum(axis=1)[keep]],
            [probe[1][keep]] * 3,
            grids[keep], tests, seed, [(0, 1), (0, 2)],
        )
        out[str(step)] = {
            "train_cells": int(train.sum()), "test_cells": int(test.sum()),
            "test_puzzles": int(keep.sum()),
            "probe_accuracy": float(values[0]), "runner_up_accuracy": float(values[1]),
            "clue_guess_accuracy": float(values[2]), "one_in_eight": 1 / 8,
            "probe_minus_runner_up": differences[(0, 1)],
            "probe_minus_clue_guess": differences[(0, 2)],
        }
    main = out[str(jobs.MAIN_STEP)]
    lows = [main[key]["low"] for key in ("probe_minus_runner_up", "probe_minus_clue_guess")]
    highs = [main[key]["high"] for key in ("probe_minus_runner_up", "probe_minus_clue_guess")]
    answer = ("a linear probe finds more of the solution" if min(lows) > 0 else
              "the fitted probe finds no more" if max(highs) <= 0 else "inconclusive")
    return {"M1_6_failure_probe": out, "T13_T14_probe_at_main_step": answer}
