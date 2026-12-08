"""Small CART decision tree in pure NumPy for the learned upper reference.

The project has no SciPy or scikit-learn. This module implements a deterministic binary CART
decision tree using Gini impurity and histogrammed quantile thresholds (`MAX_BINS = 64`), so it
fits in seconds on hundreds of thousands of `(cell, digit)` examples using NumPy only.
"""

import dataclasses

import numpy as np

from bdh_sudoku.rule_copy.copies import FEATURE_NAMES, extract_features

MAX_DEPTH = 6
MIN_SAMPLES_LEAF = 100
MAX_BINS = 64


@dataclasses.dataclass
class Node:
    """One node of a binary CART decision tree."""

    samples: int
    positive: int
    prob: float
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None

    def is_leaf(self):
        return self.feature is None

    def to_dict(self, feature_names=FEATURE_NAMES):
        out = {
            "samples": int(self.samples),
            "positive": int(self.positive),
            "prob": float(self.prob),
        }
        if not self.is_leaf():
            out["feature"] = feature_names[self.feature]
            out["feature_index"] = int(self.feature)
            out["threshold"] = float(self.threshold)
            out["left"] = self.left.to_dict(feature_names)
            out["right"] = self.right.to_dict(feature_names)
        return out


def _feature_thresholds(values, max_bins=MAX_BINS):
    """Return sorted candidate split thresholds (float32) for one 1D feature column."""
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return np.empty(0, dtype=np.float32)
    unique = np.unique(finite)
    if len(unique) <= 1:
        return np.empty(0, dtype=np.float32)
    if len(unique) <= max_bins + 1:
        return ((unique[:-1].astype(np.float64) + unique[1:].astype(np.float64)) / 2.0).astype(
            np.float32
        )
    quantiles = np.linspace(0.0, 1.0, max_bins + 2)[1:-1]
    cuts = np.unique(np.quantile(finite, quantiles)).astype(np.float32)
    # Remove any cut at or above the maximum so the right child can be non-empty.
    return cuts[cuts < unique[-1]]


def _best_split(binned, targets, indices, thresholds, min_samples_leaf):
    """Return `(gain, feature, threshold)` of the best Gini split on `indices`, or None."""
    n = len(indices)
    if n < 2 * min_samples_leaf:
        return None
    y = targets[indices]
    total_pos = int(y.sum())
    if total_pos == 0 or total_pos == n:
        return None
    parent_gini = 1.0 - (total_pos / n) ** 2 - ((n - total_pos) / n) ** 2

    best_gain = 1e-12
    best = None
    for feat, cuts in enumerate(thresholds):
        if len(cuts) == 0:
            continue
        bins = binned[indices, feat]
        num_bins = len(cuts) + 1
        counts = np.bincount(bins, minlength=num_bins)
        pos = np.bincount(bins, weights=y, minlength=num_bins)
        left_n = np.cumsum(counts[:-1])
        right_n = n - left_n
        valid = (left_n >= min_samples_leaf) & (right_n >= min_samples_leaf)
        if not valid.any():
            continue
        left_pos = np.cumsum(pos[:-1])
        right_pos = total_pos - left_pos
        with np.errstate(divide="ignore", invalid="ignore"):
            p_l = left_pos / left_n
            p_r = right_pos / right_n
            gini_l = 1.0 - p_l**2 - (1.0 - p_l) ** 2
            gini_r = 1.0 - p_r**2 - (1.0 - p_r) ** 2
            weighted = (left_n * gini_l + right_n * gini_r) / n
        gains = np.where(valid, parent_gini - weighted, -1.0)
        place = int(np.argmax(gains))
        if gains[place] > best_gain:
            best_gain = float(gains[place])
            best = (best_gain, feat, float(cuts[place]))
    return best


class DecisionTree:
    """Binary CART decision tree for scoring `(cell, digit)` rule features."""

    def __init__(self, max_depth=MAX_DEPTH, min_samples_leaf=MIN_SAMPLES_LEAF, max_bins=MAX_BINS):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.root = None
        self.feature_importances_ = None

    def fit(self, features, targets):
        """Fit the tree on `features` `(m, f)` and binary `targets` `(m,)`."""
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(targets, dtype=np.int8)
        if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
            raise ValueError("features must be (m, f) with m > 0 matching targets.")
        num_features = x.shape[1]
        thresholds = [_feature_thresholds(x[:, j], self.max_bins) for j in range(num_features)]
        binned = np.empty((len(x), num_features), dtype=np.int16)
        for j, cuts in enumerate(thresholds):
            if len(cuts):
                binned[:, j] = np.searchsorted(cuts, x[:, j], side="right")
            else:
                binned[:, j] = 0

        importances = np.zeros(num_features, dtype=np.float64)

        def build(indices, depth):
            n = len(indices)
            pos = int(y[indices].sum())
            prob = pos / n
            if depth >= self.max_depth or pos == 0 or pos == n or n < 2 * self.min_samples_leaf:
                return Node(samples=n, positive=pos, prob=prob)
            split = _best_split(binned, y, indices, thresholds, self.min_samples_leaf)
            if split is None:
                return Node(samples=n, positive=pos, prob=prob)
            gain, feat, thresh = split
            importances[feat] += n * gain
            go_left = x[indices, feat] <= thresh
            left_idx = indices[go_left]
            right_idx = indices[~go_left]
            if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
                return Node(samples=n, positive=pos, prob=prob)
            return Node(
                samples=n,
                positive=pos,
                prob=prob,
                feature=feat,
                threshold=thresh,
                left=build(left_idx, depth + 1),
                right=build(right_idx, depth + 1),
            )

        self.root = build(np.arange(len(x), dtype=np.int64), 0)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict_proba(self, features):
        """Return predicted positive probability `(m,)` for each row of `features`."""
        if self.root is None:
            raise RuntimeError("The decision tree has not been fit yet.")
        x = np.asarray(features, dtype=np.float32)
        out = np.empty(len(x), dtype=np.float32)

        def walk(node, indices):
            if len(indices) == 0:
                return
            if node.is_leaf():
                out[indices] = node.prob
                return
            go_left = x[indices, node.feature] <= node.threshold
            walk(node.left, indices[go_left])
            walk(node.right, indices[~go_left])

        walk(self.root, np.arange(len(x), dtype=np.int64))
        return out

    def predict_grid(self, clues, answers, confidences):
        """Predict next answer grids `(n, 81)` in `1..9`.

        Clue cells keep their clue. Empty cells choose the digit with the highest tree probability,
        breaking ties by highest current confidence, then lowest digit.
        """
        clues = np.asarray(clues, dtype=np.uint8)
        confidences = np.asarray(confidences, dtype=np.float32)
        feats = extract_features(clues, answers, confidences)  # (n, 81, 9, f)
        probs = self.predict_proba(feats.reshape(-1, feats.shape[-1])).reshape(len(clues), 81, 9)
        # Deterministic tie-break: primary key tree probability (float64), tiny secondary key conf.
        combined = probs.astype(np.float64) + 1e-9 * confidences.astype(np.float64)
        pred = (combined.argmax(axis=-1) + 1).astype(np.uint8)
        return np.where(clues > 0, clues, pred).astype(np.uint8)

    def leaf_count(self):
        """Return the number of leaves in the fitted tree."""
        if self.root is None:
            return 0

        def count(node):
            return 1 if node.is_leaf() else count(node.left) + count(node.right)

        return count(self.root)

    def depth(self):
        """Return the actual depth of the fitted tree (0 for a single leaf)."""
        if self.root is None:
            return 0

        def height(node):
            return 0 if node.is_leaf() else 1 + max(height(node.left), height(node.right))

        return height(self.root)

    def summary(self, feature_names=FEATURE_NAMES):
        """Return a JSON-serializable summary of the fitted tree."""
        if self.root is None:
            raise RuntimeError("The decision tree has not been fit yet.")
        importances = {
            name: float(value)
            for name, value in zip(feature_names, self.feature_importances_, strict=True)
        }
        return {
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "depth": self.depth(),
            "leaves": self.leaf_count(),
            "train_rows": int(self.root.samples),
            "feature_importances": importances,
            "root_feature": None if self.root.is_leaf() else feature_names[self.root.feature],
            "root_threshold": None if self.root.is_leaf() else float(self.root.threshold),
            "tree": self.root.to_dict(feature_names),
        }
