"""CPU unit tests for the rule-based copy study (`bdh_sudoku.rule_copy`)."""

import json

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku import checkpoint
from bdh_sudoku import evaluate as score_eval
from bdh_sudoku import propagation
from bdh_sudoku import report as base_report
from bdh_sudoku import run_training, weights
from bdh_sudoku.grid import UNITS, UNITS_OF_CELL
from bdh_sudoku.interpretability import samples
from bdh_sudoku.interpretability.layers import PEERS
from bdh_sudoku.model import BDH
from bdh_sudoku.rule_copy import copies, evaluate, jobs, mechanistic, probabilistic, report, summary, trace
from bdh_sudoku.rule_copy.tree import DecisionTree
from bdh_sudoku.symmetry import apply_symmetries, random_symmetries


def _random_confidences(n, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 81, 9))
    logits -= logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    probs = (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)
    answers = (probs.argmax(axis=-1) + 1).astype(np.uint8)
    return answers, probs


# ---- Vectorized rule signals against brute-force reference loops ----


def test_rule_signals_match_brute_force_loop():
    solutions = random_solutions(3, seed=101)
    clues = random_clues(solutions, seed=102)
    answers, confs = _random_confidences(3, seed=103)
    sig = copies.compute_rule_signals(clues, answers, confs)

    for p in range(3):
        shown = np.where(clues[p] > 0, clues[p], answers[p])
        eff = np.where(
            (clues[p] > 0)[:, None],
            (clues[p][:, None] == np.arange(1, 10)).astype(np.float32),
            confs[p],
        )
        for c in range(81):
            peers = PEERS[c]
            clue_peers = [int(clues[p, q]) for q in peers if clues[p, q] > 0]
            shown_peers = [int(shown[q]) for q in peers]
            for d in range(1, 10):
                assert sig["clue_conflict"][p, c, d - 1] == (d in clue_peers)
                assert sig["peer_answer_conflicts"][p, c, d - 1] == shown_peers.count(d)
                e_vals = [float(confs[p, q, d - 1]) for q in peers if clues[p, q] == 0]
                assert sig["empty_peer_conf_sum"][p, c, d - 1] == pytest.approx(sum(e_vals), abs=1e-5)
                assert sig["empty_peer_conf_max"][p, c, d - 1] == pytest.approx(
                    max(e_vals, default=0.0), abs=1e-6
                )
                unit_maxes = []
                for u in UNITS_OF_CELL[c]:
                    other_vals = [float(eff[q, d - 1]) for q in UNITS[u] if q != c]
                    unit_maxes.append(max(other_vals))
                assert sig["unit_other_max_conf"][p, c, d - 1] == pytest.approx(
                    min(unit_maxes), abs=1e-6
                )

        # Verify hidden singles against brute force for peer_allowed.
        for c in range(81):
            for d in range(1, 10):
                is_hs = False
                if clues[p, c] == 0 and sig["peer_allowed"][p, c, d - 1]:
                    for u in UNITS_OF_CELL[c]:
                        if any(clues[p, q] == d for q in UNITS[u]):
                            continue
                        allowed_cells = [
                            q for q in UNITS[u] if clues[p, q] == 0 and sig["peer_allowed"][p, q, d - 1]
                        ]
                        if allowed_cells == [c]:
                            is_hs = True
                            break
                assert sig["peer_hidden"][p, c, d - 1] == is_hs


# ---- Baselines and hard/soft copies ----


def test_baselines_keep_current_and_second_choice():
    clues = np.zeros((2, 81), dtype=np.uint8)
    answers, confs = _random_confidences(2, seed=104)
    assert np.array_equal(copies.keep_current(clues, answers, confs), answers)
    sec = copies.second_choice(clues, answers, confs)
    assert (sec != answers).all()
    for p in range(2):
        for c in range(81):
            order = np.argsort(-confs[p, c], kind="stable")
            assert sec[p, c] == order[1] + 1


def test_hard_copy_explicit_rules():
    # Construct a single valid solution and test each rule of hard_copy in isolation.
    sol = random_solutions(1, seed=201)[0]

    # 1. Clue cell keeps its clue even if current answer disagrees.
    clues = sol.copy()[None]
    answers = ((sol % 9) + 1)[None].astype(np.uint8)
    confs = np.full((1, 81, 9), 1.0 / 9.0, dtype=np.float32)
    assert np.array_equal(copies.hard_copy(clues, answers, confs), sol[None])

    # 2. Naked single: leave cell 0 empty; all 20 peers have clues covering 8 digits.
    clues = sol.copy()[None]
    clues[0, 0] = 0
    wrong = (sol[0] % 9) + 1
    answers = sol.copy()[None]
    answers[0, 0] = wrong
    confs = np.full((1, 81, 9), 0.05, dtype=np.float32)
    confs[0, 0, wrong - 1] = 0.6
    pred = copies.hard_copy(clues, answers, confs)
    assert pred[0, 0] == sol[0]

    # 3. Hidden single: empty cell 0 and cell 1 in row 0, and block sol[0] in cell 1 via a peer clue.
    # Cell 0 has 2 candidates (not a naked single), so hidden single must fire for sol[0].
    clues = np.zeros((1, 81), dtype=np.uint8)
    # Place clues in row 0 for columns 2..8 (7 digits), leaving cells 0 and 1 empty.
    for col in range(2, 9):
        clues[0, col] = sol[col]
    # Also place sol[0] as a clue in column 1 (row 3) so cell 1 cannot take sol[0], while cell 0
    # still has 2 allowed digits (sol[0] and sol[1]). Wait: with row 0 having 7 clues, only 2
    # digits remain for cells 0 and 1: sol[0] and sol[1]. Blocking sol[0] in cell 1 makes cell 1 a
    # naked single for sol[1], and makes cell 0 a hidden single for sol[0] in row 0!
    clues[0, 3 * 9 + 1] = sol[0]
    answers = np.full((1, 81), sol[1], dtype=np.uint8)
    confs = np.full((1, 81, 9), 0.05, dtype=np.float32)
    confs[0, 0, sol[1] - 1] = 0.6  # Current answer is sol[1], not sol[0].
    pred = copies.hard_copy(clues, answers, confs)
    assert pred[0, 0] == sol[0]
    assert pred[0, 1] == sol[1]

    # 4. Clue-conflict repair: cell 0 is empty with many allowed digits, current answer conflicts
    # with a clue in cell 1, and digit `best` is highest-confidence conflict-free digit.
    clues = np.zeros((1, 81), dtype=np.uint8)
    clues[0, 1] = 5  # Peer clue in row 0.
    answers = np.full((1, 81), 3, dtype=np.uint8)
    answers[0, 0] = 5  # Conflicts with clue peer cell 1.
    confs = np.full((1, 81, 9), 0.01, dtype=np.float32)
    confs[0, 0, 4] = 0.50  # digit 5 (conflicts with clue!)
    confs[0, 0, 2] = 0.30  # digit 3 (conflicts with empty peers showing 3)
    confs[0, 0, 7] = 0.15  # digit 8 (zero peer conflict!)
    pred = copies.hard_copy(clues, answers, confs)
    assert pred[0, 0] == 8

    # 5. Otherwise keep current answer.
    answers[0, 0] = 8
    pred = copies.hard_copy(clues, answers, confs)
    assert pred[0, 0] == 8


def test_soft_copy_penalizes_clue_and_peer_conflicts():
    clues = np.zeros((1, 81), dtype=np.uint8)
    clues[0, 1] = 4  # Clue peer of cell 0 has digit 4.
    answers = np.full((1, 81), 9, dtype=np.uint8)
    answers[0, 0] = 4
    confs = np.full((1, 81, 9), 0.01, dtype=np.float32)
    # Cell 0 prefers digit 4 slightly over digit 7, but clue peer forbids 4.
    confs[0, 0, 3] = 0.60
    confs[0, 0, 6] = 0.32
    pred = copies.soft_copy(clues, answers, confs)
    assert pred[0, 0] == 7
    assert pred[0, 1] == 4  # Clue kept.

    # Empty peer inhibition: peer cell 2 strongly believes digit 7; cell 0 slightly favors 7 over 2.
    clues[0, 1] = 0
    confs = np.full((1, 81, 9), 0.01, dtype=np.float32)
    confs[0, 0, 6] = 0.50  # digit 7
    confs[0, 0, 1] = 0.42  # digit 2
    confs[0, 2, 6] = 0.95  # peer strongly has digit 7
    answers = (confs.argmax(axis=-1) + 1).astype(np.uint8)
    pred = copies.soft_copy(clues, answers, confs)
    assert pred[0, 0] == 2


def test_copies_and_features_are_sudoku_symmetry_equivariant():
    solutions = random_solutions(4, seed=301)
    clues = random_clues(solutions, seed=302)
    answers, confs = _random_confidences(4, seed=303)
    gen = torch.Generator().manual_seed(304)
    cells, digits = random_symmetries(4, gen)

    sym_clues = apply_symmetries(torch.from_numpy(clues), cells, digits).numpy().astype(np.uint8)
    sym_answers = apply_symmetries(torch.from_numpy(answers), cells, digits).numpy().astype(np.uint8)
    # Permute confidence channels and cell positions using the exact same symmetry.
    sym_confs = np.empty_like(confs)
    for i in range(4):
        c_perm = cells[i].numpy()
        d_map = digits[i].numpy()[1:] - 1  # digit k (0..8) maps to d_map[k]
        # Grid cell c gets old cell c_perm[c]; new digit d_map[k] gets old prob of digit k.
        reordered = confs[i, c_perm]
        sym_confs[i, :, d_map] = reordered.T

    for fn in (copies.keep_current, copies.second_choice, copies.hard_copy, copies.soft_copy):
        base_pred = fn(clues, answers, confs)
        expected = apply_symmetries(torch.from_numpy(base_pred), cells, digits).numpy().astype(np.uint8)
        actual = fn(sym_clues, sym_answers, sym_confs)
        assert np.array_equal(actual, expected), f"{fn.__name__} broke symmetry equivariance"


# ---- Decision tree upper reference ----


def test_decision_tree_recovers_planted_rule_and_respects_bounds():
    rng = np.random.default_rng(401)
    m = 4_000
    x = rng.uniform(0, 1, size=(m, len(copies.FEATURE_NAMES))).astype(np.float32)
    y = (((x[:, 0] > 0.6) & (x[:, 5] < 0.5)) | (x[:, 9] > 0.8)).astype(np.int8)
    tree = DecisionTree(max_depth=4, min_samples_leaf=20).fit(x[:3_000], y[:3_000])
    assert tree.depth() <= 4
    assert tree.leaf_count() <= 16
    probs = tree.predict_proba(x[3_000:])
    acc = ((probs >= 0.5) == y[3_000:]).mean()
    assert acc > 0.96
    info = tree.summary()
    assert sum(info["feature_importances"].values()) == pytest.approx(1.0)
    json.dumps(info)  # Must be JSON-serializable.


# ---- Trace and job runner ----


class TinyTraining(samples.Training):
    """Twelve made-up training puzzles with known grids and groups."""

    def __init__(self, clues, solutions, grids, parts):
        self.puzzles = type("Puzzles", (), {"clues": clues, "solutions": solutions})()
        self.rows = np.arange(len(clues), dtype=np.int64)
        self.held_out = np.array([], dtype=np.int64)
        self.grids = grids
        self.groups = np.zeros(len(clues), dtype=np.int8)
        self.parts = parts


@torch.no_grad()
def test_trace_and_jobs_end_to_end_on_cpu(tmp_path, monkeypatch):
    solutions = random_solutions(12, seed=501)
    clues = random_clues(solutions, seed=502)
    # Give puzzles 6..11 18..21 clues so draw_sample's hard_part selects from them.
    for i in range(6, 12):
        keep = np.zeros(81, dtype=bool)
        keep[:20] = True
        clues[i] = np.where(keep, solutions[i], 0)
    grids = np.arange(12, dtype=np.int64)
    parts = np.array([0, 1] * 6, dtype=np.int8)
    training = TinyTraining(clues, solutions, grids, parts)

    monkeypatch.setattr(samples, "MAIN_COUNTS", (("forum_hardest", 6),))
    rows, sample_part = jobs.draw_sample(training, main_count=6, hard_count=4)
    assert len(rows) == 10
    assert (sample_part == 0).sum() == 6 and (sample_part == 1).sum() == 4
    assert len(np.intersect1d(grids[rows[sample_part == 0]], grids[rows[sample_part == 1]])) == 0

    model = BDH(2, torch.Generator().manual_seed(503)).requires_grad_(False)
    monkeypatch.setattr(run_training, "RUNS", tmp_path)
    monkeypatch.setattr(jobs, "MAIN_COUNT", 6)
    monkeypatch.setattr(jobs, "HARD_COUNT", 4)
    monkeypatch.setattr(jobs, "load_official_model", lambda: model)
    monkeypatch.setattr(jobs.signal, "signal", lambda *args: None)

    # Save weights so load_official_model test can also verify checksum mismatch if needed.
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    weights.export(model, frozen / "official.safetensors")

    recorded = (1, 2, 3, 5, 6)
    path = jobs.prepare(training, steps=6, recorded_steps=recorded, batch_size=4)
    jobs.work(path, torch.device("cpu"))
    assert (path / "complete.json").exists()

    answers = trace.load(path, "answers")
    confs = trace.load(path, "confidences")
    correct = trace.load(path, "correct")
    assert answers.shape == (len(recorded), 10, 81)
    assert confs.shape == (len(recorded), 10, 81, 9)
    assert correct.shape == (6, 10)
    assert np.allclose(confs.sum(axis=-1), 1.0, atol=1e-5)

    # Verify step 6 matches direct model execution.
    with np.load(path / "puzzles.npz") as saved:
        saved_clues = saved["clues"]
    v = v0 = model.embed(torch.from_numpy(saved_clues))
    for _ in range(6):
        v = model.step(v, v0)
    logits = model.logits(v)
    expected_ans = (logits.argmax(-1) + 1).numpy().astype(np.uint8)
    expected_prob = logits.float().softmax(-1).numpy()
    assert np.array_equal(answers[-1], expected_ans)
    assert np.allclose(confs[-1], expected_prob, atol=1e-5)


# ---- Evaluation, answer rule, privacy and report rendering ----


def test_evaluate_enforces_grid_disjoint_split_and_zero_keep_on_changed():
    n = 40
    solutions = random_solutions(n, seed=601)
    clues = random_clues(solutions, seed=602)
    recorded = (1, 2, 3, 4, 121, 122, 123)
    rng = np.random.default_rng(603)
    answers = np.empty((len(recorded), n, 81), dtype=np.uint8)
    confs = np.empty((len(recorded), n, 81, 9), dtype=np.float32)
    for idx in range(len(recorded)):
        a, c = _random_confidences(n, seed=700 + idx)
        answers[idx] = np.where(clues > 0, clues, a)
        confs[idx] = c
    correct = np.zeros((123, n), dtype=np.uint8)
    correct[-1, :20] = 81  # Half solved, half unsolved.
    grids = np.arange(n, dtype=np.int64)
    parts = np.array([0] * 20 + [1] * 20, dtype=np.int8)

    # Shared grid between Part A and Part B must raise ValueError.
    bad_grids = grids.copy()
    bad_grids[20] = bad_grids[0]
    with pytest.raises(ValueError, match="share at least one canonical solution grid"):
        evaluate.analyze_trace(
            clues, solutions, answers, confs, correct, recorded, bad_grids, parts, resamples=200
        )

    out, tree_info = evaluate.analyze_trace(
        clues, solutions, answers, confs, correct, recorded, grids, parts,
        resamples=200, max_tree_cells=5_000,
    )
    assert out["counts"]["shared_grids_between_a_and_b"] == 0
    # On changed cells, keep_current must be identically 0.0.
    for reg in ("early", "late"):
        kc = out["part_b"][reg]["all"]["changed_empty"]["shares"]["keep_current"]
        assert kc is not None and kc["value"] == 0.0
    assert out["answer_rule"]["overall_answer"] in (
        "rules_explain_steps",
        "partial",
        "rules_do_not_explain_steps",
        "unclear",
    )
    assert tree_info["leaves"] >= 1


def test_answer_rule_verdicts():
    def block(low_keep, high_keep, low_sec, high_sec):
        return {
            "contrasts": {
                "hard_copy": {
                    "minus_keep_current": {"value": 0.0, "low": low_keep, "high": high_keep},
                    "minus_second_choice": {"value": 0.0, "low": low_sec, "high": high_sec},
                },
                "soft_copy": {
                    "minus_keep_current": {"value": -0.05, "low": -0.06, "high": -0.04},
                    "minus_second_choice": {"value": -0.05, "low": -0.06, "high": -0.04},
                },
                "tree_copy": {
                    "minus_keep_current": {"value": 0.05, "low": 0.03, "high": 0.07},
                    "minus_second_choice": {"value": 0.05, "low": 0.03, "high": 0.07},
                },
            }
        }

    # Case 1: hard_copy clears +2 pts on both all_empty and changed_empty in early -> rules_explain_steps.
    primary = {
        "early": {"all_empty": block(0.03, 0.05, 0.20, 0.25), "changed_empty": block(0.30, 0.35, 0.04, 0.08)},
        "late": {"all_empty": block(-0.02, 0.01, 0.10, 0.15), "changed_empty": block(0.20, 0.25, -0.02, 0.01)},
    }
    ans = evaluate.apply_answer_rule(primary)
    assert ans["overall_answer"] == "rules_explain_steps"

    # Case 2: hard_copy clears +2 pts on changed_empty only -> partial.
    primary["early"]["all_empty"] = block(-0.01, 0.01, 0.20, 0.25)
    ans = evaluate.apply_answer_rule(primary)
    assert ans["overall_answer"] == "partial"

    # Case 3: both fixed copies at or below +2 pts everywhere -> rules_do_not_explain_steps.
    primary["early"]["changed_empty"] = block(0.20, 0.25, -0.01, 0.01)
    ans = evaluate.apply_answer_rule(primary)
    assert ans["overall_answer"] == "rules_do_not_explain_steps"
    assert len(ans["tree_above_threshold_cells"]) == 4


def test_report_renders_markdown_and_svg(tmp_path):
    n = 40
    solutions = random_solutions(n, seed=801)
    clues = random_clues(solutions, seed=802)
    recorded = (1, 2, 3, 121, 122, 505, 506, 2041, 2042)
    answers = np.empty((len(recorded), n, 81), dtype=np.uint8)
    confs = np.empty((len(recorded), n, 81, 9), dtype=np.float32)
    for idx in range(len(recorded)):
        a, c = _random_confidences(n, seed=810 + idx)
        answers[idx] = np.where(clues > 0, clues, a)
        confs[idx] = c
    correct = np.zeros((2042, n), dtype=np.uint8)
    correct[-1, :20] = 81
    grids = np.arange(n, dtype=np.int64)
    parts = np.array([0] * 20 + [1] * 20, dtype=np.int8)
    sample_part = np.array([0] * 20 + [1] * 20, dtype=np.int8)

    sum_dict, tree_info = evaluate.analyze_trace(
        clues, solutions, answers, confs, correct, recorded, grids, parts,
        sample_part=sample_part, resamples=200, max_tree_cells=5_000,
    )
    study_dict = {
        "model_sha256": jobs.OFFICIAL_SHA256,
        "plan_sha256": "0" * 64,
        "seeds": jobs.SEEDS,
        "samples": {"rule_copy": {"rows": n, "sha256": "0" * 64}},
        "steps": 2042,
        "recorded_steps": list(recorded),
        "versions": {"device": "cpu", "dtype": "float32", "gpu": "cpu", "pytorch": torch.__version__},
        "tree": tree_info,
    }
    (tmp_path / "study.json").write_text(json.dumps(study_dict))
    (tmp_path / "summary.json").write_text(json.dumps(sum_dict))

    loaded = report.load(tmp_path)
    assert "Part B" in report.setup_text(loaded)
    assert "Overall pre-registered answer" in report.answer_summary_text(loaded)
    assert "Keep current" in report.shares_table(loaded)
    assert "window 128" in report.late_windows_table(loaded)
    assert "Gini importance" in report.tree_summary_text(loaded)

    for fn in (report.comparison_figure, report.outcome_figure, report.early_curve_figure):
        fig, caption = fn(loaded)
        svg_text = base_report.svg(fig)
        assert "<svg" in svg_text and len(caption) > 10


def test_public_summary_has_no_per_puzzle_data():
    """Verify no list or dict in the real results (when present) has one entry per puzzle."""
    if not (summary.RESULTS / "summary.json").exists():
        pytest.skip("Public rule_copy summaries have not been generated yet.")
    loaded = report.load(summary.RESULTS)
    puzzles = loaded["summary"]["counts"]["total_puzzles"]

    def max_len(obj):
        if isinstance(obj, dict):
            return max([len(obj), *(max_len(v) for v in obj.values())]) if obj else 0
        if isinstance(obj, list):
            return max([len(obj), *(max_len(v) for v in obj)]) if obj else 0
        return 0

    assert max_len(loaded["summary"]) < puzzles
    assert max_len(loaded["study"]) < puzzles


def test_small_group_returns_none_shares():
    # Fewer than SMALLEST_GROUP (10) active puzzles must return None shares.
    n = 24
    solutions = random_solutions(n, seed=901)
    clues = random_clues(solutions, seed=902)
    recorded = (1, 2)
    a0, c0 = _random_confidences(n, seed=903)
    a1 = a0.copy()
    # Only 5 puzzles have any changed empty cell.
    for i in range(5):
        empty = np.flatnonzero(clues[i] == 0)
        a1[i, empty[0]] = (a0[i, empty[0]] % 9) + 1
    answers = np.stack([a0, a1], axis=0)
    confs = np.stack([c0, c0], axis=0)
    eval_data = evaluate.evaluate_transitions(clues, answers, confs, recorded)
    grids = np.arange(n, dtype=np.int64)
    res = evaluate.summarize_slice(
        eval_data, np.array([True]), np.ones(n, dtype=bool), grids, resamples=200
    )
    assert res["all_empty"]["active_puzzles"] == n
    assert res["all_empty"]["shares"]["keep_current"] is not None
    assert res["changed_empty"]["active_puzzles"] == 5
    assert all(v is None for v in res["changed_empty"]["shares"].values())
    assert res["changed_empty"]["contrasts"] == {}


def test_grid_clustered_bootstrap_accounts_for_shared_grids():
    # Two identical puzzles per grid vs one puzzle per grid: cluster resampling should give wider
    # margins when multiple puzzles share the same grid and outcome.
    n = 40
    solutions = random_solutions(n, seed=911)
    clues = random_clues(solutions, seed=912)
    recorded = (1, 2)
    a0, c0 = _random_confidences(n, seed=913)
    a1 = a0.copy()
    # Half the puzzles match keep_current completely, half change every empty cell.
    for i in range(n // 2, n):
        a1[i] = (a0[i] % 9) + 1
    answers = np.stack([a0, a1], axis=0)
    confs = np.stack([c0, c0], axis=0)
    eval_data = evaluate.evaluate_transitions(clues, answers, confs, recorded)

    distinct_grids = np.arange(n, dtype=np.int64)
    clustered_grids = np.repeat(np.arange(n // 4, dtype=np.int64), 4)
    # Assign clusters so each cluster of 4 puzzles lies cleanly in either the 0% or 100% half.
    r_distinct = evaluate.summarize_slice(
        eval_data, np.array([True]), np.ones(n, dtype=bool), distinct_grids, resamples=2_000
    )
    r_clustered = evaluate.summarize_slice(
        eval_data, np.array([True]), np.ones(n, dtype=bool), clustered_grids, resamples=2_000
    )
    w_distinct = (
        r_distinct["all_empty"]["shares"]["keep_current"]["high"]
        - r_distinct["all_empty"]["shares"]["keep_current"]["low"]
    )
    w_clustered = (
        r_clustered["all_empty"]["shares"]["keep_current"]["high"]
        - r_clustered["all_empty"]["shares"]["keep_current"]["low"]
    )
    assert w_clustered > w_distinct * 1.4


def test_summary_make_summaries_end_to_end(tmp_path, monkeypatch):
    # Exercise summary.make_summaries end-to-end on a tiny completed synthetic trace folder.
    n = 30
    solutions = random_solutions(n, seed=921)
    clues = random_clues(solutions, seed=922)
    recorded = (1, 2, 3, 121, 122, 505, 506, 2041, 2042)
    answers = np.empty((len(recorded), n, 81), dtype=np.uint8)
    confs = np.empty((len(recorded), n, 81, 9), dtype=np.float32)
    for idx in range(len(recorded)):
        a, c = _random_confidences(n, seed=930 + idx)
        answers[idx] = np.where(clues > 0, clues, a)
        confs[idx] = c
    correct = np.zeros((2042, n), dtype=np.uint8)
    correct[-1, :15] = 81
    grids = np.arange(n, dtype=np.int64)
    parts = np.array([0] * 15 + [1] * 15, dtype=np.int8)
    sample_part = np.array([0] * 15 + [1] * 15, dtype=np.int8)

    monkeypatch.setattr(run_training, "RUNS", tmp_path)
    monkeypatch.setattr(summary.evaluate.stats, "RESAMPLES", 200)
    monkeypatch.setattr(evaluate, "MAX_TREE_CELLS", 3_000)
    monkeypatch.setattr(
        evaluate,
        "evaluate_probabilistic_copy",
        lambda *a, _orig=evaluate.evaluate_probabilistic_copy, **kw: _orig(
            *a, **(kw | {"resamples": 200, "standalone_steps": 16})
        ),
    )

    s_dir = jobs.samples_folder()
    s_dir.mkdir(parents=True)
    (s_dir / "samples.json").write_text(json.dumps({"rule_copy": {"rows": n, "sha256": "0" * 64}}))

    c_dir = jobs.condition_folder()
    (c_dir / "batches").mkdir(parents=True)
    np.savez(
        c_dir / "puzzles.npz",
        rows=np.arange(n, dtype=np.int64),
        clues=clues,
        solutions=solutions,
        groups=np.zeros(n, dtype=np.int8),
        grids=grids,
        parts=parts,
        sample_part=sample_part,
    )
    plan_hash = checkpoint.file_sha256(jobs.PLAN_PATH)
    (c_dir / "job.json").write_text(
        json.dumps(
            {
                "steps": 2042,
                "recorded_steps": list(recorded),
                "batch_size": n,
                "code": {"docs/rule_copy_plan.md": plan_hash},
            }
        )
    )
    (c_dir / "versions.json").write_text(
        json.dumps({"device": "cpu", "dtype": "float32", "gpu": "cpu", "pytorch": torch.__version__})
    )
    (c_dir / "complete.json").write_text(
        json.dumps({"puzzles": n, "steps": 2042, "solved_at_end": 15})
    )
    trace.save_batch(
        c_dir / "batches" / "0000000.npz",
        {"correct": correct, "answers": answers, "confidences": confs},
    )

    out_dir = tmp_path / "out_results"
    study_d, summary_d = summary.make_summaries(out_dir=out_dir)
    assert (out_dir / "study.json").exists() and (out_dir / "summary.json").exists()
    assert study_d["trace_complete"]["solved_at_end"] == 15
    assert summary_d["counts"]["part_a_puzzles"] == 15
    assert summary_d["counts"]["part_b_puzzles"] == 15
    assert "exploratory_probabilistic_copy" in summary_d


def test_probabilistic_bp_validity_and_symmetry_equivariance():
    solutions = random_solutions(4, seed=941)
    clues = random_clues(solutions, seed=942)
    answers, confs = _random_confidences(4, seed=943)
    _, prev_confs = _random_confidences(4, seed=945)

    # clue_anchor matches exact propagation.fill_cells on valid puzzles.
    assert np.array_equal(
        probabilistic.clue_anchor(clues), propagation.fill_cells(clues, locked_candidates=True)
    )

    for prev in (None, prev_confs):
        pred, cond_next, probs = probabilistic.probabilistic_bp_predict(
            clues, answers, confs, prev_confidences=prev
        )
        assert probs.shape == (4, 81, 9)
        assert np.all(probs >= 0.0)
        assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)
        assert np.array_equal(pred[clues > 0], clues[clues > 0])
        assert (cond_next[clues == 0] != answers[clues == 0]).all()

        # Check Sudoku symmetry equivariance (both Markov and stateful with prev_confidences).
        gen = torch.Generator().manual_seed(944)
        cells, digits = random_symmetries(4, gen)
        sym_clues = apply_symmetries(torch.from_numpy(clues), cells, digits).numpy().astype(np.uint8)
        sym_answers = apply_symmetries(torch.from_numpy(answers), cells, digits).numpy().astype(np.uint8)
        sym_confs = np.empty_like(confs)
        sym_prev = np.empty_like(prev_confs) if prev is not None else None
        for i in range(4):
            c_perm = cells[i].numpy()
            d_map = digits[i].numpy()[1:] - 1
            sym_confs[i, :, d_map] = confs[i, c_perm].T
            if sym_prev is not None:
                sym_prev[i, :, d_map] = prev_confs[i, c_perm].T
        sym_pred, _, sym_probs = probabilistic.probabilistic_bp_predict(
            sym_clues, sym_answers, sym_confs, prev_confidences=sym_prev
        )
        expected_pred = apply_symmetries(torch.from_numpy(pred), cells, digits).numpy().astype(np.uint8)
        assert np.array_equal(sym_pred, expected_pred)
        for i in range(4):
            c_perm = cells[i].numpy()
            d_map = digits[i].numpy()[1:] - 1
            expected_p = np.empty_like(probs[i])
            expected_p[:, d_map] = probs[i, c_perm]
            assert np.allclose(sym_probs[i], expected_p, atol=1e-5)


def test_probabilistic_standalone_solves_puzzles_with_zero_regressions():
    solutions = random_solutions(6, seed=951)
    # Give ~34 clues so puzzles are valid and cleanly solvable within 64 steps.
    rng = np.random.default_rng(952)
    clues = np.zeros_like(solutions)
    for i in range(6):
        keep = rng.choice(81, size=34, replace=False)
        clues[i, keep] = solutions[i, keep]
    out = probabilistic.solve_standalone(clues, steps=64, seed=72409)
    assert out["final_answers"].shape == (6, 81)
    assert out["solved_at_step"].shape == (64, 6)
    # Must be deterministic for fixed seed.
    again = probabilistic.solve_standalone(clues, steps=64, seed=72409)
    assert np.array_equal(out["final_answers"], again["final_answers"])
    assert np.array_equal(out["first_solved"], again["first_solved"])
    # Every solved puzzle must be a valid Sudoku matching clues, with 0 regressions.
    solved_mask = out["first_solved"] > 0
    assert solved_mask.sum() >= 5
    for i in np.flatnonzero(solved_mask):
        grid = out["final_answers"][i]
        assert np.array_equal(grid[clues[i] > 0], clues[i, clues[i] > 0])
        for unit in UNITS:
            assert sorted(grid[unit].tolist()) == list(range(1, 10))
    ever = np.maximum.accumulate(out["solved_at_step"], axis=0)
    assert not (ever & ~out["solved_at_step"]).any()


def test_parallel_dr_validity_locking_and_window_recording():
    solutions = random_solutions(4, seed=955)
    rng = np.random.default_rng(956)
    clues = np.zeros_like(solutions)
    for i in range(4):
        keep = rng.choice(81, size=45, replace=False)
        clues[i, keep] = solutions[i, keep]
    out = probabilistic.solve_parallel_dr(clues, steps=64, seed=72409, record_window=(10, 15))
    assert out["final_answers"].shape == (4, 81)
    assert out["solved_at_step"].shape == (64, 4)
    assert out["window_answers"].shape == (6, 4, 81)
    assert out["window_confidences"].shape == (6, 4, 81, 9)
    assert np.allclose(out["window_confidences"].sum(axis=-1), 1.0, atol=1e-5)
    # Must be deterministic for fixed seed.
    again = probabilistic.solve_parallel_dr(clues, steps=64, seed=72409)
    assert np.array_equal(out["final_answers"], again["final_answers"])
    assert np.array_equal(out["first_solved"], again["first_solved"])
    # Zero regressions after first solve (global lock).
    ever = np.maximum.accumulate(out["solved_at_step"], axis=0)
    assert not (ever & ~out["solved_at_step"]).any()
    for i in np.flatnonzero(out["first_solved"] > 0):
        grid = out["final_answers"][i]
        assert np.array_equal(grid[clues[i] > 0], clues[i, clues[i] > 0])
        for unit in UNITS:
            assert sorted(grid[unit].tolist()) == list(range(1, 10))


def test_exploratory_probabilistic_evaluation_and_report(tmp_path):
    n = 30
    solutions = random_solutions(n, seed=961)
    clues = random_clues(solutions, seed=962)
    recorded = (1, 2, 3, 4, 121, 122)
    answers = np.empty((len(recorded), n, 81), dtype=np.uint8)
    confs = np.empty((len(recorded), n, 81, 9), dtype=np.float32)
    for idx in range(len(recorded)):
        a, c = _random_confidences(n, seed=970 + idx)
        answers[idx] = np.where(clues > 0, clues, a)
        confs[idx] = c
    correct = np.zeros((16, n), dtype=np.uint8)
    correct[-1, :15] = 81
    grids = np.arange(n, dtype=np.int64)
    parts = np.array([0] * 15 + [1] * 15, dtype=np.int8)
    sample_part = np.array([0] * 5 + [1] * 10 + [0] * 5 + [1] * 10, dtype=np.int8)

    exp = evaluate.evaluate_probabilistic_copy(
        clues, solutions, answers, confs, correct, recorded, grids, parts,
        sample_part=sample_part, resamples=200, standalone_steps=16,
    )
    assert exp["exploratory"] is True
    assert "early" in exp["one_step_part_b"]
    assert "early_hard" in exp["one_step_part_b"]
    assert "early" in exp["one_step_markov_part_b"]
    assert exp["standalone_part_b"]["puzzles"] == 15
    assert exp["standalone_part_b"]["hard_subset"]["puzzles"] == 10
    assert exp["parallel_dr_part_b"]["puzzles"] == 15
    assert exp["parallel_dr_part_b"]["unsolved_dynamics_dr"] is not None
    data = {"study": {}, "summary": {"exploratory_probabilistic_copy": exp}}
    assert "Prob BP" in report.exploratory_prob_one_step_table(data)
    assert "Hard 18–21 clue" in report.exploratory_standalone_text(data)
    assert "Standalone solved rate" in report.exploratory_standalone_text(data)
    assert "Moves per step" in report.exploratory_dynamics_table(data)
    fig, caption = report.exploratory_standalone_figure(data)
    assert "<svg" in base_report.svg(fig) and len(caption) > 10


def test_probabilistic_cli_single_and_file(tmp_path, capsys):
    from bdh_sudoku.interpretability import layers as interp_layers

    # Pure-NumPy peer tables match the reference tables in interpretability.layers.
    assert np.array_equal(probabilistic.PEER_MASK, interp_layers.PEER_MASK)
    assert np.array_equal(probabilistic.PEERS, interp_layers.PEERS)

    solutions = random_solutions(2, seed=981)
    rng = np.random.default_rng(982)
    clues = np.zeros_like(solutions)
    for i in range(2):
        keep = rng.choice(81, size=36, replace=False)
        clues[i, keep] = solutions[i, keep]
    p0 = "".join("." if d == 0 else str(int(d)) for d in clues[0])
    p1 = "".join(str(int(d)) for d in clues[1])

    # Single puzzle -> pretty 9x9 grid.
    probabilistic.main([p0, "--steps", "64", "--seed", "72409"])
    out_single = capsys.readouterr().out
    assert "# Puzzle 1 (standalone," in out_single
    assert "------+-------+------" in out_single

    # CSV file input -> line format + summary.
    csv_path = tmp_path / "puzzles.csv"
    csv_path.write_text(f"source,question,answer\nsrc,{p0},unused\nsrc,{p1},unused\n")
    probabilistic.main(["--file", str(csv_path), "--steps", "64", "--seed", "72409"])
    out_csv = capsys.readouterr().out
    assert "# Summary (standalone): solved 2/2 (100.0%)" in out_csv

    # Plain-text file with parallel_dr mode.
    txt_path = tmp_path / "puzzles.txt"
    txt_path.write_text(f"# comment\n{p0}\n")
    probabilistic.main(
        ["--file", str(txt_path), "--mode", "parallel_dr", "--steps", "16", "--format", "line"]
    )
    out_dr = capsys.readouterr().out.strip()
    assert out_dr
    assert len(out_dr.split("\t")[0]) == 81


# ---- Regression tests for Codex PR review findings ----


def test_decision_tree_consistent_threshold_equality_with_repeated_values():
    # Quantile cuts can equal observed values; binning must use x <= threshold just like build/predict.
    x = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    y_a = np.array([0, 0, 1, 1, 1], dtype=np.int8)
    y_b = np.array([0, 0, 0, 1, 1], dtype=np.int8)
    for y in (y_a, y_b):
        tree = DecisionTree(max_depth=1, min_samples_leaf=2, max_bins=1).fit(x, y)
        root = tree.root
        assert not root.is_leaf()
        go_left = x[:, 0] <= root.threshold
        assert root.left.samples == int(go_left.sum())
        assert root.right.samples == int((~go_left).sum())
        assert root.left.positive == int(y[go_left].sum())
        assert root.right.positive == int(y[~go_left].sum())
        preds = tree.predict_proba(x)
        assert np.allclose(preds[go_left], root.left.prob)
        assert np.allclose(preds[~go_left], root.right.prob)

    # Repeated ties right on the median cut must yield pure leaves under x <= threshold.
    x_tie = np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]], dtype=np.float32)
    y_tie = np.array([0, 0, 0, 1, 1, 1], dtype=np.int8)
    t_tie = DecisionTree(max_depth=1, min_samples_leaf=2, max_bins=1).fit(x_tie, y_tie)
    assert not t_tie.root.is_leaf()
    assert np.allclose(t_tie.predict_proba(x_tie), y_tie.astype(np.float32))


def test_small_group_suppresses_change_rate_and_early_curve():
    # Fewer than SMALLEST_GROUP (10) puzzles in a slice must suppress change_rate too.
    n = 9
    solutions = random_solutions(n, seed=1001)
    clues = random_clues(solutions, seed=1002)
    recorded = (1, 2, 3)
    a0, c0 = _random_confidences(n, seed=1003)
    a1, c1 = _random_confidences(n, seed=1004)
    a2, c2 = _random_confidences(n, seed=1005)
    answers = np.stack([a0, a1, a2], axis=0)
    confs = np.stack([c0, c1, c2], axis=0)
    eval_data = evaluate.evaluate_transitions(clues, answers, confs, recorded)
    grids = np.arange(n, dtype=np.int64)
    res = evaluate.summarize_slice(
        eval_data, np.array([True, True]), np.ones(n, dtype=bool), grids, resamples=100
    )
    assert res["cell_steps"]["change_rate"] is None
    assert all(v is None for v in res["all_empty"]["shares"].values())

    # early_step_curve must also suppress steps with fewer than SMALLEST_GROUP active puzzles.
    curve = evaluate.early_step_curve(eval_data, np.ones(n, dtype=bool))
    assert all(v is None for v in curve["change_rate"])
    assert all(v is None for v in curve["all_empty"]["keep_current"])
    assert all(v is None for v in curve["changed_empty"]["second_choice"])


def test_window_dynamics_excludes_current_digit_on_probability_ties():
    # Undersized cohort (< SMALLEST_GROUP) must be suppressed.
    clues_small = np.zeros((3, 81), dtype=np.uint8)
    pw_small = np.full((4, 3, 81, 9), 1.0 / 9.0, dtype=np.float32)
    aw_small = np.ones((4, 3, 81), dtype=np.uint8)
    dyn_small = evaluate._window_dynamics(aw_small, pw_small, clues_small, np.ones(3, dtype=bool))
    assert dyn_small["puzzles"] == 3
    assert dyn_small["moves_per_step"] is None
    assert dyn_small["flip_to_second_share"] is None

    # Full cohort (>= 10): two digits tied at 0.50; current answer is digit 2 (argsort puts digit 1
    # at idx 0, digit 2 at idx 1!). Masking current digit must yield 100% runner-up flips.
    n = 10
    clues = np.zeros((n, 81), dtype=np.uint8)
    pw = np.zeros((4, n, 81, 9), dtype=np.float32)
    pw[:, :, :, 0] = 0.5
    pw[:, :, :, 1] = 0.5
    aw = np.full((4, n, 81), 2, dtype=np.uint8)
    aw[1::2] = 1  # Alternates 2 -> 1 -> 2 -> 1 every step (period 2 <= 4 // 2 -> full 2-period cycle!).
    dyn = evaluate._window_dynamics(aw, pw, clues, np.ones(n, dtype=bool))
    assert dyn["flip_to_second_share"] == pytest.approx(1.0)
    assert dyn["window_length"] == 4
    assert dyn["max_observable_revisit_period"] == 3
    assert dyn["max_observable_repeated_cycle_period"] == 2
    assert dyn["end_type_repeated_cycle_share"] == pytest.approx(1.0)
    assert dyn["end_type_revisit_share"] == pytest.approx(1.0)

    # Single period-7 revisit in an 8-step window (step 0 == step 7 only) is a revisit, NOT a 2-period cycle.
    aw8 = np.zeros((8, n, 81), dtype=np.uint8)
    for t in range(7):
        aw8[t] = (t % 9) + 1
    aw8[7] = aw8[0]
    pw8 = np.full((8, n, 81, 9), 1.0 / 9.0, dtype=np.float32)
    dyn8 = evaluate._window_dynamics(aw8, pw8, clues, np.ones(n, dtype=bool))
    assert dyn8["end_type_revisit_share"] == pytest.approx(1.0)
    assert dyn8["end_type_repeated_cycle_share"] == pytest.approx(0.0)


def test_solve_standalone_skips_propagation_once_solved(monkeypatch):
    solutions = random_solutions(1, seed=1011)
    # 75 clues: solved immediately on step 1.
    clues = solutions.copy()
    clues[0, :6] = 0
    calls = {"n": 0}
    orig = probabilistic.propagate_partial

    def counted(grids):
        calls["n"] += 1
        return orig(grids)

    monkeypatch.setattr(probabilistic, "propagate_partial", counted)
    out = probabilistic.solve_standalone(clues, steps=64, seed=72409)
    assert out["first_solved"][0] == 1
    assert out["solved_at_step"].all()
    assert calls["n"] <= 3


def test_parallel_dr_fixed_init_noise_paired_control_and_subwindow_auc():
    n = 24
    solutions = random_solutions(n, seed=1021)
    clues = random_clues(solutions, seed=1022)
    # Ensure subset with fixed init_noise reproduces base run bit-for-bit.
    base = probabilistic.solve_parallel_dr(clues[:6], steps=12, seed=72409)
    sub_idx = np.array([1, 3, 5])
    paired = probabilistic.solve_parallel_dr(
        clues[sub_idx], steps=12, seed=72409, init_noise=base["init_noise"][:, sub_idx]
    )
    assert np.array_equal(paired["final_answers"], base["final_answers"][sub_idx])
    assert np.array_equal(paired["first_solved"], base["first_solved"][sub_idx])

    # Verify early subwindow AUCs and late_unsolved slice are populated in evaluate_probabilistic_copy.
    recorded = (1, 2, 3, 4, 121, 122, 123)
    answers = np.empty((len(recorded), n, 81), dtype=np.uint8)
    confs = np.empty((len(recorded), n, 81, 9), dtype=np.float32)
    for idx in range(len(recorded)):
        a, c = _random_confidences(n, seed=1030 + idx)
        answers[idx] = np.where(clues > 0, clues, a)
        confs[idx] = c
    correct = np.zeros((128, n), dtype=np.uint8)
    correct[119:, :12] = 81  # Part A solved; Part B (12 puzzles) stays unsolved through step 128.
    grids = np.arange(n, dtype=np.int64)
    parts = np.array([0] * 12 + [1] * 12, dtype=np.int8)
    exp = evaluate.evaluate_probabilistic_copy(
        clues, solutions, answers, confs, correct, recorded, grids, parts,
        resamples=100, run_standalone=False,
    )
    one = exp["one_step_part_b"]
    assert one["step_1_to_2"]["change_detection_auc"]["prob_bp"] is not None
    assert one["steps_2_to_8"]["change_detection_auc"]["prob_bp"] is not None
    assert "late_unsolved" in one
    assert one["late_unsolved"]["change_detection_auc"]["prob_bp"] is not None


def test_jobs_resumable_partial_sample_and_lock_before_prepare(tmp_path, monkeypatch):
    import fcntl
    import types

    solutions = random_solutions(12, seed=1041)
    clues = random_clues(solutions, seed=1042)
    for i in range(6, 12):
        keep = np.zeros(81, dtype=bool)
        keep[:20] = True
        clues[i] = np.where(keep, solutions[i], 0)
    grids = np.arange(12, dtype=np.int64)
    parts = np.array([0, 1] * 6, dtype=np.int8)
    training = TinyTraining(clues, solutions, grids, parts)

    monkeypatch.setattr(run_training, "RUNS", tmp_path)
    monkeypatch.setattr(samples, "MAIN_COUNTS", (("forum_hardest", 6),))
    monkeypatch.setattr(jobs, "MAIN_COUNT", 6)
    monkeypatch.setattr(jobs, "HARD_COUNT", 4)

    # Simulate an interrupted save_sample leaving only rule_copy.npy behind (no samples.json / sample_part.npy).
    s_dir = jobs.samples_folder()
    s_dir.mkdir(parents=True)
    np.save(s_dir / "rule_copy.npy", np.array([0, 1], dtype=np.int64))
    rows, sample_part = jobs.save_sample(training)
    assert len(rows) == 10 and len(sample_part) == 10
    assert (s_dir / "samples.json").exists() and (s_dir / "sample_part.npy").exists()

    # Hold the monitor lock and verify run_job_command refuses before preparing shared files.
    tmp_runs2 = tmp_path / "runs2"
    monkeypatch.setattr(run_training, "RUNS", tmp_runs2)
    mon = tmp_runs2 / "monitor"
    mon.mkdir(parents=True)
    args = types.SimpleNamespace(device="cpu", train=tmp_path / "missing.csv", split=tmp_path / "missing")
    with open(mon / "lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="holds the lock"):
            jobs.run_job_command(args)
    assert not jobs.samples_folder().exists()


def test_summary_rejects_plan_mismatch_and_hashes_shared_deps(tmp_path, monkeypatch):
    hashes = summary.analysis_code_checksums()
    assert "src/bdh_sudoku/propagation.py" in hashes
    assert "src/bdh_sudoku/interpretability/stats.py" in hashes
    assert "src/bdh_sudoku/interpretability/samples.py" in hashes
    assert "src/bdh_sudoku/interpretability/layers.py" in hashes
    assert "src/bdh_sudoku/rule_copy/evaluate.py" in hashes
    assert "src/bdh_sudoku/interpretability/samples.py" in jobs.code_checksums()

    # Build a minimal completed trace whose recorded plan hash mismatches current PLAN_PATH.
    n = 24
    solutions = random_solutions(n, seed=1051)
    clues = random_clues(solutions, seed=1052)
    recorded = (1, 2, 121, 122)
    answers = np.empty((len(recorded), n, 81), dtype=np.uint8)
    confs = np.empty((len(recorded), n, 81, 9), dtype=np.float32)
    for idx in range(len(recorded)):
        a, c = _random_confidences(n, seed=1060 + idx)
        answers[idx] = np.where(clues > 0, clues, a)
        confs[idx] = c
    correct = np.zeros((122, n), dtype=np.uint8)
    correct[-1, :12] = 81
    grids = np.arange(n, dtype=np.int64)
    parts = np.array([0] * 12 + [1] * 12, dtype=np.int8)

    monkeypatch.setattr(run_training, "RUNS", tmp_path)
    monkeypatch.setattr(summary.evaluate.stats, "RESAMPLES", 100)
    monkeypatch.setattr(evaluate, "MAX_TREE_CELLS", 2_000)
    monkeypatch.setattr(
        evaluate,
        "evaluate_probabilistic_copy",
        lambda *a, _orig=evaluate.evaluate_probabilistic_copy, **kw: _orig(
            *a, **(kw | {"resamples": 100, "run_standalone": False})
        ),
    )

    s_dir = jobs.samples_folder()
    s_dir.mkdir(parents=True)
    (s_dir / "samples.json").write_text(json.dumps({"rule_copy": {"rows": n, "sha256": "0" * 64}}))
    c_dir = jobs.condition_folder()
    (c_dir / "batches").mkdir(parents=True)
    np.savez(
        c_dir / "puzzles.npz",
        rows=np.arange(n, dtype=np.int64),
        clues=clues,
        solutions=solutions,
        groups=np.zeros(n, dtype=np.int8),
        grids=grids,
        parts=parts,
        sample_part=np.zeros(n, dtype=np.int8),
    )
    old_plan_hash = "a" * 64
    (c_dir / "job.json").write_text(
        json.dumps(
            {
                "steps": 122,
                "recorded_steps": list(recorded),
                "batch_size": n,
                "code": {"docs/rule_copy_plan.md": old_plan_hash},
            }
        )
    )
    (c_dir / "versions.json").write_text(
        json.dumps({"device": "cpu", "dtype": "float32", "gpu": "cpu", "pytorch": torch.__version__})
    )
    (c_dir / "complete.json").write_text(json.dumps({"puzzles": n, "steps": 122, "solved_at_end": 12}))
    trace.save_batch(
        c_dir / "batches" / "0000000.npz",
        {"correct": correct, "answers": answers, "confidences": confs},
    )

    with pytest.raises(RuntimeError, match="rule_copy_plan.md changed"):
        summary.make_summaries(out_dir=tmp_path / "out1", run_mechanistic=False)

    study_d, _ = summary.make_summaries(
        out_dir=tmp_path / "out2", allow_plan_mismatch=True, run_mechanistic=False
    )
    assert study_d["plan_sha256"] == old_plan_hash
    assert study_d["plan_matches_trace"] is False

    # Missing plan checksum in job.json must also fail closed unless overridden, and keep plan_sha256=None.
    (c_dir / "job.json").write_text(
        json.dumps({"steps": 122, "recorded_steps": list(recorded), "batch_size": n, "code": {}})
    )
    with pytest.raises(RuntimeError, match="Cannot verify docs/rule_copy_plan.md"):
        summary.make_summaries(out_dir=tmp_path / "out3", run_mechanistic=False)
    study_missing, _ = summary.make_summaries(
        out_dir=tmp_path / "out4", allow_plan_mismatch=True, run_mechanistic=False
    )
    assert study_missing["plan_sha256"] is None
    assert study_missing["plan_matches_trace"] is False


@torch.no_grad()
def test_mechanistic_part_a_audit_runs_on_tiny_bdh():
    n = 12
    solutions = random_solutions(n, seed=1071)
    clues = random_clues(solutions, seed=1072)
    parts = np.array([0] * 8 + [1] * 4, dtype=np.int8)
    model = BDH(2, torch.Generator().manual_seed(1073)).requires_grad_(False)
    out = mechanistic.run_part_a_audit(
        clues, solutions, parts, model=model, disc_per_group=2, check_per_group=2, causal_steps=4
    )
    assert out["part_a_only"] is True
    assert out["discovery_puzzles"] == 4 and out["causal_check_puzzles"] == 4
    assert "l2_h1_solved_lock" in out["neuron_families"]
    assert "baseline" in out["causal_ablations"]
    # Random tiny BDH solves 0 puzzles in 4 steps -> solved_mean_confidence must be None, not 0.0.
    if out["causal_ablations"]["baseline"]["solved_end"] == 0:
        assert out["causal_ablations"]["baseline"]["solved_mean_confidence"] is None
    json.dumps(out)
    md = report.exploratory_mechanistic_text({"study": {}, "summary": {"exploratory_mechanistic_part_a": out}})
    assert "Solved-Lock" in md



