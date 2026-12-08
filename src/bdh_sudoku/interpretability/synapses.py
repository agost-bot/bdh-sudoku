"""The synapses that follow concepts: the third claim of question 5 (plan 3.5, M5.4, T4).

Job J10 saves sigma for each puzzle of the synapse set at step 2,048: for each layer and head, the
sum over the 81 cells of y x^T for 128 y neurons and 128 x neurons ("top" and "random" x neurons).

A concept is a property of a puzzle: `clue_c` (cell c has a clue), `clue_c_d` (cell c has the clue
d) or `solution_c_d` (the solution of cell c is d). A clue of cell c is also its solution. Thus a
`solution_c_d` concept uses only the puzzles where cell c is empty. Else a synapse that reads only
the clue can pass it. The study tests a concept only if part A and part B each have 100 or more of
these puzzles with it and 100 or more without it.

For each concept, layer and choice of x neurons, part A selects the synapse with the largest
|Pearson r| and its sign. Part B tests it: the AUC of the synapse values in the direction of the
sign, and the Hoeffding bound on its p-value. A test passes at the level 0.05 / (the number of
tests of the model). The selectivity ratio on part B is the largest |r| of the synapse with a
concept of a different cell, divided by its |r| with its own concept. Below 0.5 is selective. A
label shuffle of part A gives a random selection to compare.
"""

import numpy as np

from bdh_sudoku.interpretability import jobs, samples, stats, trace

SMALLEST_COUNT = 100
SELECTIVE = 0.5
KINDS = ("clue_c", "clue_c_d", "solution_c_d")


def concepts(clues, solutions):
    """Return the labels (n, concepts), the puzzles of each concept, the kind and the cell.

    The puzzles of a concept (n, concepts) are True where the label counts. For `solution_c_d`,
    these are the puzzles where cell c is empty.
    """
    clues, solutions = np.asarray(clues), np.asarray(solutions)
    digits = np.arange(1, 10)
    labels = [clues > 0]
    labels.append((clues[:, :, None] == digits).reshape(len(clues), -1))
    labels.append((solutions[:, :, None] == digits).reshape(len(clues), -1))
    kinds = np.repeat(np.arange(3), [81, 729, 729])
    by_digit = np.repeat(np.arange(81), 9)
    cells = np.concatenate([np.arange(81), by_digit, by_digit])
    valid = np.ones((len(clues), len(kinds)), dtype=bool)
    valid[:, kinds == 2] = (clues == 0)[:, cells[kinds == 2]]
    return np.concatenate(labels, axis=1), valid, kinds, cells


def correlations(features, labels, valid=None):
    """Return the Pearson r (features, labels) of each column pair.

    With `valid` (n, labels), the r of a label uses only its valid puzzles. The function uses the
    sums over the valid puzzles. A column with no variation gets r = 0.
    """
    features, labels = features.astype(np.float64), labels.astype(np.float64)
    if valid is None:
        valid = np.ones(labels.shape, dtype=bool)
    valid = valid.astype(np.float64)
    count = valid.sum(axis=0)
    label_sum = (labels * valid).sum(axis=0)
    label_variation = (labels**2 * valid).sum(axis=0) - label_sum**2 / count
    feature_sum = features.T @ valid
    feature_square = (features**2).T @ valid
    covariance = features.T @ (labels * valid) - feature_sum * label_sum / count
    feature_variation = feature_square - feature_sum**2 / count
    # A very small variation comes from the float error of the sums. It counts as 0.
    feature_variation[feature_variation <= 1e-12 * feature_square] = 0.0
    product = feature_variation * np.maximum(label_variation, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(product > 0, covariance / np.sqrt(product), 0.0)


def select(features, labels, valid=None):
    """Return the synapse with the largest |r| for each concept, and the sign of its r."""
    r = correlations(features, labels, valid)
    best = np.abs(r).argmax(axis=0)
    return best, np.sign(r[best, np.arange(r.shape[1])])


def test_synapses(features, labels, chosen, signs, tests, cells, valid=None):
    """Return the AUC, the Hoeffding p, the normal-form p and the selectivity ratio on part B."""
    if valid is None:
        valid = np.ones(labels.shape, dtype=bool)
    out = []
    values = features[:, chosen].astype(np.float64)
    r = correlations(values, labels, valid)  # (concepts, concepts): synapse of a, concept b.
    for concept in range(labels.shape[1]):
        mask = valid[:, concept]
        own = labels[mask, concept]
        scores = signs[concept] * values[mask, concept]
        auc_value = stats.auc(scores, own)
        positives, negatives = int(own.sum()), int((~own).sum())
        p = stats.hoeffding_p(auc_value, positives, negatives)
        _, normal_p = stats.mann_whitney(scores[own], scores[~own], "greater")
        other = np.abs(r[concept][cells != cells[concept]]).max()
        mine = abs(r[concept, concept])
        out.append({
            "auc": auc_value, "p": p, "normal_p": normal_p,
            "passed": p <= 0.05 / tests, "ratio": other / mine if mine > 0 else np.inf,
        })
    return out


def model_summary(path, rows, index):
    """Return M5.4 of one model of job J10."""
    with np.load(path / "puzzles.npz") as puzzles:
        clues, solutions = puzzles["clues"], puzzles["solutions"]
    parts = index.part(rows)
    labels, valid, kinds, cells = concepts(clues, solutions)
    counts = [((labels & valid)[parts == part].sum(0), (~labels & valid)[parts == part].sum(0))
              for part in (0, 1)]
    tested = np.all([np.minimum(*c) >= SMALLEST_COUNT for c in counts], axis=0)
    labels, valid, kinds, cells = labels[:, tested], valid[:, tested], kinds[tested], cells[tested]
    choices = ("top", "random")
    tests = int(tested.sum()) * 2 * len(choices)
    shuffle = samples.generator("synapses").permutation(int((parts == 0).sum()))
    out = {"tested_concepts": int(tested.sum()), "tests": tests, "results": {}}
    for choice in choices:
        sigma = trace.load(path, f"sigma_{choice}")  # (n, layers, HEADS, k, k)
        for layer in range(sigma.shape[1]):
            features = sigma[:, layer].reshape(len(sigma), -1)
            train, test = features[parts == 0], features[parts == 1]
            found = {}
            train_valid, test_valid = valid[parts == 0], valid[parts == 1]
            for name, order in (("real", slice(None)), ("shuffle", shuffle)):
                # The shuffle moves the labels and their puzzles together, so the counts stay.
                chosen, signs = select(train, labels[parts == 0][order], train_valid[order])
                results = test_synapses(
                    test, labels[parts == 1], chosen, signs, tests, cells, test_valid
                )
                found[name] = (chosen, results)
            for kind_number, kind in enumerate(KINDS):
                keep = kinds == kind_number
                chosen, results = found["real"]
                passed = np.array([r["passed"] for r in results])[keep]
                normal = np.array([r["normal_p"] <= 0.05 / tests for r in results])[keep]
                ratios = np.array([r["ratio"] for r in results])[keep]
                selective = passed & (ratios < SELECTIVE)
                shuffle_passed = np.array([r["passed"] for r in found["shuffle"][1]])[keep]
                out["results"][f"{kind}_layer{layer + 1}_{choice}"] = {
                    "tested": int(keep.sum()),
                    "passed": int(passed.sum()),
                    "passed_with_normal_form_p": int(normal.sum()),
                    "passed_and_selective": int(selective.sum()),
                    "distinct_synapses_passed": int(len(np.unique(chosen[keep][passed]))),
                    "median_ratio": float(np.median(ratios)) if keep.any() else None,
                    "shuffle_passed": int(shuffle_passed.sum()),
                }
    return out


def question_5_synapses(index):
    """Return the synapse part of question 5, with the descriptive rule T4."""
    models = {}
    for model in ("official", "untrained"):
        path = jobs.folder() / "J10" / model
        with np.load(path / "puzzles.npz") as puzzles:
            rows = puzzles["rows"]
        models[model] = model_summary(path, rows, index)
    rules = {}
    for kind in KINDS:
        holds = []
        for key, found in models["official"]["results"].items():
            if not key.startswith(f"{kind}_layer"):
                continue
            untrained = models["untrained"]["results"][key]["passed"]
            share = found["passed"] / found["tested"] if found["tested"] else 0.0
            holds.append(share >= 0.01 and found["passed"] >= 3 * untrained)
        rules[f"T4_{kind}_descriptive"] = bool(any(holds))
    return {"models": models, "rules": rules,
            "headline": "T4 for solution_c_d; the clue kinds are a weaker test"}
