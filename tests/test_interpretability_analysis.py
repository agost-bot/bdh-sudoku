"""These tests cover the probes, reads, graph and synapses of the study with made-up data."""

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku.interpretability import dynamics, graph, layers, probes, reads, synapses
from bdh_sudoku.interpretability.layers import PEERS
from bdh_sudoku.model import BDH


def test_probe_recovers_a_planted_label():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(3_000, 20))
    labels = (features[:, 3] - features[:, 7] > 0).astype(int)
    train_x, test_x = probes.standardize(features[:2_000], features[2_000:])
    weights = probes.fit(train_x, labels[:2_000], 2)
    accuracy = ((probes.scores(test_x, weights)[:, 0] > 0) == labels[2_000:]).mean()
    assert accuracy > 0.97
    classes = np.digitize(features[:, 0], [-0.5, 0.5])  # Three classes from one feature.
    weights = probes.fit(train_x, classes[:2_000], 3)
    accuracy = (probes.scores(test_x, weights).argmax(axis=1) == classes[2_000:]).mean()
    assert accuracy > 0.95


def test_probe_objective_has_the_penalty_of_c_one():
    # With one feature and no signal, the penalty keeps the weight near 0.
    rng = np.random.default_rng(1)
    features = rng.normal(size=(50, 1))
    labels = rng.integers(0, 2, 50)
    weights = probes.fit(features, labels, 2)
    x = torch.as_tensor(np.c_[features, np.ones(50)])
    w = torch.as_tensor(weights, dtype=torch.float64).requires_grad_(True)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        (x @ w)[:, 0], torch.as_tensor(labels, dtype=torch.float64)
    ) + (w[:-1] ** 2).sum() / (2 * 50)
    loss.backward()
    assert w.grad.abs().max() < 1e-5  # The fit is at the minimum of this objective.


def test_clue_candidates_against_a_loop():
    solutions = random_solutions(3, seed=2)
    clues = random_clues(solutions, seed=3)
    found = probes.clue_candidates(clues)
    for puzzle in range(3):
        for cell in range(81):
            shown = {int(clues[puzzle, p]) for p in PEERS[cell]} - {0}
            expected = [digit not in shown for digit in range(1, 10)]
            assert found[puzzle, cell].tolist() == expected


def test_auc_draws_many_agrees_with_one_auc():
    rng = np.random.default_rng(4)
    scores = [rng.normal(size=200), rng.normal(size=200)]
    labels = rng.random(200) < 0.3
    puzzles = np.arange(200) // 4
    grids = np.arange(50)
    draws = probes.auc_draws_many(scores, labels, puzzles, grids, seed=5, resamples=10)
    from bdh_sudoku.interpretability import stats

    for column in range(2):
        expected = stats.auc_draws(scores[column], labels, puzzles, grids, seed=5, resamples=10)
        assert np.allclose(draws[:, column], expected)


def test_peer_answer():
    assert reads.peer_answer(0.6, 0.7) == "reads mostly from peers"
    assert reads.peer_answer(0.05, 0.1) == "avoids peers"
    assert reads.peer_answer(0.2, 0.3) == "near uniform"
    assert reads.peer_answer(0.4, 0.45) == "between"
    assert reads.peer_answer(0.3, 0.45) == "unclear"



def test_read_map_agrees_with_the_layer():
    model = BDH(2, torch.Generator().manual_seed(5)).requires_grad_(False)
    clues = random_clues(random_solutions(6, seed=5), seed=6)
    clues[:4, reads.MAP_CELL] = 0
    clues[4:, reads.MAP_CELL] = 1
    share, readers = reads.read_map(model, clues, step=2)
    assert share.shape == (2, 4, 81)
    assert np.allclose(share.sum(-1), 1)
    assert np.all(share[..., reads.MAP_CELL] == 0)
    assert np.all(readers == 4)  # Only the puzzles with the cell empty.
    # The same mean from one direct pass of the second step.
    with torch.no_grad():
        v0 = model.embed(torch.from_numpy(clues[:4]))
        v = model.step(v0, v0)
        record = {}
        layers.layer(model, v, 0, record=record)
    weights = record["weights"][:, :, reads.MAP_CELL].double()
    expected = (weights / weights.sum(-1, keepdim=True)).mean(1).numpy()
    assert np.allclose(share[0], expected)

def test_causal_rule():
    rng = np.random.default_rng(6)
    base = rng.random(2_000) < 0.9
    null = base ^ (rng.random(2_000) < 0.005)
    changed = base & (rng.random(2_000) > 0.2)  # The change loses 20% of the solved puzzles.
    found = reads.causal_rule(base, changed, null, reads.pair_clusters(2_000), tests=24, seed=7)
    assert found["needed"] and found["net_loss_share"] > 0.15
    same = reads.causal_rule(base, null, null, reads.pair_clusters(2_000), tests=24, seed=7)
    assert not same["needed"]


def test_graph_edges_and_relabel():
    rng = np.random.default_rng(8)
    matrix = rng.normal(size=(50, 50))
    rows, columns = graph.top_edges(matrix, 100)
    assert len(rows) == 100 and (rows != columns).all()
    off = matrix[~np.eye(50, dtype=bool)]
    assert matrix[rows, columns].min() >= np.sort(off)[-100]
    new = graph.relabel(50, rows, columns, rng)
    # The relabel makes no self-loop, as top_edges.
    assert (new != rows).all()
    assert np.array_equal(np.sort(np.bincount(new, minlength=50)) > 0,
                          np.sort(np.bincount(columns, minlength=50)) > 0)
    # The relabel keeps the out-edges of each writer and changes readers only inside a bin.
    before = np.sort(np.bincount(columns, minlength=50))
    after = np.sort(np.bincount(new, minlength=50))
    assert np.array_equal(before, after)
    rows, columns = graph.random_edges(30, 200, rng)
    assert len(set(zip(rows.tolist(), columns.tolist()))) == 200 and (rows != columns).all()
    # In a bin with all edges between its neurons, only the old labels make no self-loop.
    rows, columns = np.nonzero(~np.eye(graph.STRATUM, dtype=bool))
    assert np.array_equal(graph.relabel(graph.STRATUM, rows, columns, rng), columns)


def test_exact_margin_of_a_share_at_one():
    # 50 grids with 2 puzzles each. All puzzles have the type, so the bootstrap gives no margin.
    grids = np.repeat(np.arange(50), 2)
    units = np.ones(100)
    found = dynamics.ratio_summary(units, units, grids, tests=1, seed=3)
    assert found["low"] == found["high"] == 1.0
    exact = dynamics.exact_margin(found, units, grids, tests=1)
    assert exact["exact_margin_grids"] == 50
    assert exact["low"] == pytest.approx(0.025 ** (1 / 50), rel=1e-6) and exact["high"] == 1.0
    # A share between 0 and 1 keeps its bootstrap margin.
    half = dynamics.ratio_summary(units * (grids % 2), units, grids, tests=1, seed=3)
    assert dynamics.exact_margin(half, units, grids, tests=1) == half


def test_modularity_of_two_groups():
    # Two groups of 10 neurons with all edges inside each group.
    edges = [(i, j) for group in (range(10), range(10, 20)) for i in group for j in group if i != j]
    rows, columns = map(np.array, zip(*edges))
    q, communities = graph.modularity(20, rows, columns, [1, 2])
    assert communities == 2 and q == pytest.approx(0.5, abs=1e-6)


def test_graph_of_a_head_uses_its_neurons():
    model = BDH(2, torch.Generator().manual_seed(9))
    weights = graph.weights_of(model)
    matrix = graph.head_matrix(weights, "y", 2)
    d_x, d_y, e = weights
    assert matrix.shape == (2_048, 2_048)
    assert matrix[5, 7] == pytest.approx(e[2 * 2_048 + 5] @ d_y[2][:, 7])


def test_concepts():
    solutions = random_solutions(4, seed=10)
    clues = random_clues(solutions, seed=11)
    labels, valid, kinds, cells = synapses.concepts(clues, solutions)
    assert labels.shape == (4, 1_539) and np.bincount(kinds).tolist() == [81, 729, 729]
    # A solution concept of cell c uses only the puzzles where cell c is empty.
    assert np.array_equal(valid[:, 810 + 9 * 7 + 2], clues[:, 7] == 0)
    assert valid[:, :810].all()
    assert np.array_equal(labels[:, :81], clues > 0)
    assert labels[0, 81 + 9 * 5 + int(clues[0, 5]) - 1] == (clues[0, 5] > 0)
    assert labels[1, 810 + 9 * 7 + int(solutions[1, 7]) - 1]
    assert cells[81 + 9 * 5 + 3] == 5 and cells[810 + 9 * 7 + 2] == 7


def test_synapse_selection_and_test():
    rng = np.random.default_rng(12)
    count = 2_000
    labels = rng.random((count, 3)) < 0.3
    features = rng.normal(size=(count, 40))
    features[:, 11] -= 2.0 * labels[:, 1]  # Synapse 11 follows concept 1 with a negative sign.
    chosen, signs = synapses.select(features[:1_000], labels[:1_000])
    assert chosen[1] == 11 and signs[1] == -1
    cells = np.array([0, 1, 2])
    results = synapses.test_synapses(features[1_000:], labels[1_000:], chosen, signs, 9, cells)
    assert results[1]["passed"] and results[1]["auc"] > 0.8 and results[1]["ratio"] < 0.5
    assert not results[0]["passed"]


def test_masked_correlations_against_numpy():
    rng = np.random.default_rng(13)
    features = rng.normal(size=(300, 5))
    labels = rng.random((300, 3)) < 0.4
    valid = rng.random((300, 3)) < 0.7
    found = synapses.correlations(features, labels, valid)
    for label in range(3):
        mask = valid[:, label]
        for feature in range(5):
            expected = np.corrcoef(features[mask, feature], labels[mask, label])[0, 1]
            assert found[feature, label] == pytest.approx(expected, abs=1e-10)
    constant = np.c_[np.full(300, 3.0), features[:, :1]]
    assert synapses.correlations(constant, labels)[0].tolist() == [0.0, 0.0, 0.0]


def test_a_clue_synapse_does_not_pass_a_solution_concept():
    # Synapse 0 follows only the clue of cell 0. Its solution concept uses only empty cells.
    rng = np.random.default_rng(14)
    count = 2_000
    solutions = np.tile(random_solutions(1, seed=15), (count, 1))
    solutions[:, 0] = rng.integers(1, 10, count)  # The digit of cell 0 changes.
    clues = np.where(rng.random((count, 81)) < 0.5, solutions, 0).astype(np.uint8)
    labels, valid, kinds, cells = synapses.concepts(clues, solutions)
    concept = 810 + int(solutions[0, 0]) - 1
    # The clue concept, the solution concept and clue_c of cell 1 (a concept of another cell).
    keep = np.array([81 + int(solutions[0, 0]) - 1, concept, 1])
    features = np.c_[(clues[:, 0] == solutions[0, 0]) * 1.0, rng.normal(size=(count, 3))]
    chosen, signs = synapses.select(features, labels[:, keep], valid[:, keep])
    results = synapses.test_synapses(
        features, labels[:, keep], chosen, signs, 6, cells[keep], valid[:, keep]
    )
    assert results[0]["passed"]  # The clue concept passes.
    assert not results[1]["passed"]  # The solution concept with cell 0 empty does not.
