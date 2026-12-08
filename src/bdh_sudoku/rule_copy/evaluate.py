"""Measurements, grid-clustered bootstrap margins and pre-registered answer rule.

All measurements follow `docs/rule_copy_plan.md`:
- `all_empty`: share of empty cell-steps where the predictor matches the model's next digit.
- `changed_empty`: share of changed empty cell-steps (`answers_{t+1} != answers_t`) where the
  predictor matches the model's next digit.
- Margins resample whole canonical solution grids (`stats.ratio_draws`, 100,000 resamples).
- Paired contrasts `(copy - baseline)` are computed inside each grid resample.
- Primary confirmatory family: `m = 12` tests on Part B grids (Bonferroni level 99.58%),
  with pre-registered threshold `DELTA = 0.02` (+2.0 percentage points above both baselines).
"""

import numpy as np

from bdh_sudoku.interpretability import dynamics, stats
from bdh_sudoku.rule_copy import copies, jobs
from bdh_sudoku.rule_copy.tree import MAX_DEPTH, MIN_SAMPLES_LEAF, DecisionTree

BASELINES = ("keep_current", "second_choice")
COPIES = ("hard_copy", "soft_copy", "tree_copy")
PREDICTORS = (*BASELINES, *COPIES)
METRICS = ("all_empty", "changed_empty")

TESTS = 12  # 3 copies x 2 metrics x 2 regimes (early, late) on Part B.
DELTA = 0.02  # +2.0 percentage points pre-registered threshold.
SMALLEST_GROUP = dynamics.SMALLEST_GROUP  # 10 puzzles minimum for publishing a slice summary.
MAX_TREE_CELLS = 200_000  # Up to 200,000 empty cell-steps (1.8M digit rows) from Part A.


def transition_pairs(recorded_steps):
    """Return list of `(idx_t, idx_next, step_t)` for all consecutive recorded steps `t -> t+1`."""
    pairs = []
    for idx in range(len(recorded_steps) - 1):
        if recorded_steps[idx + 1] == recorded_steps[idx] + 1:
            pairs.append((idx, idx + 1, int(recorded_steps[idx])))
    return pairs


def regime_of(step_t):
    """Return the step regime (`early` or `late`) and window name of transition `step_t -> step_t+1`."""
    if step_t in jobs.EARLY_STEPS[:-1]:
        return "early", "early"
    for name, window in jobs.LATE_WINDOWS.items():
        if step_t in window[:-1]:
            return "late", name
    return "other", "other"


def fit_tree_on_part_a(clues, answers, confidences, recorded_steps, part_a_mask,
                       max_cells=MAX_TREE_CELLS, max_depth=MAX_DEPTH,
                       min_samples_leaf=MIN_SAMPLES_LEAF, seed=jobs.SEEDS["tree_sample"]):
    """Fit the small CART decision tree on Part A grids only (zero grids shared with Part B)."""
    idx_a = np.flatnonzero(part_a_mask)
    if len(idx_a) == 0:
        raise ValueError("Part A has no puzzles to fit the decision tree.")
    clues_a = clues[idx_a]
    empty_a = clues_a == 0
    empty_per_transition = int(empty_a.sum())
    pairs = transition_pairs(recorded_steps)
    total_cell_steps = len(pairs) * empty_per_transition
    if total_cell_steps == 0:
        raise ValueError("Part A has no empty cell-steps.")

    rng = np.random.Generator(np.random.PCG64(seed))
    chosen_global = (
        np.arange(total_cell_steps, dtype=np.int64)
        if total_cell_steps <= max_cells
        else np.sort(rng.choice(total_cell_steps, size=max_cells, replace=False))
    )

    x_parts, y_parts = [], []
    empty_flat = np.flatnonzero(empty_a.ravel())
    for trans_idx, (i_t, i_next, _) in enumerate(pairs):
        lo = trans_idx * empty_per_transition
        hi = lo + empty_per_transition
        sel = chosen_global[(chosen_global >= lo) & (chosen_global < hi)] - lo
        if len(sel) == 0:
            continue
        feats = copies.extract_features(
            clues_a, answers[i_t, idx_a], confidences[i_t, idx_a]
        )  # (n_a, 81, 9, f)
        flat_feats = feats.reshape(-1, 9, feats.shape[-1])[empty_flat[sel]]  # (k, 9, f)
        next_ans = answers[i_next, idx_a].ravel()[empty_flat[sel]]  # (k,)
        targets = (next_ans[:, None] == np.arange(1, 10, dtype=np.uint8)[None, :]).astype(np.int8)
        x_parts.append(flat_feats.reshape(-1, feats.shape[-1]))
        y_parts.append(targets.reshape(-1))

    train_x = np.concatenate(x_parts, axis=0)
    train_y = np.concatenate(y_parts, axis=0)
    tree = DecisionTree(max_depth=max_depth, min_samples_leaf=min_samples_leaf)
    tree.fit(train_x, train_y)
    return tree


def evaluate_transitions(clues, answers, confidences, recorded_steps, tree=None):
    """Evaluate all predictors on every consecutive transition `t -> t + 1`.

    Returns a dict with:
    - `steps`: list of `step_t` for each transition
    - `regimes`: list of regime name (`early` or `late`)
    - `windows`: list of window name (`early`, `window_128`, `window_512`, `window_2048`)
    - `empty_den`: `(transitions, n)` count of empty cells per puzzle
    - `changed_den`: `(transitions, n)` count of changed empty cells per puzzle
    - `all_num`: `{predictor: (transitions, n)}` matches on all empty cells
    - `changed_num`: `{predictor: (transitions, n)}` matches on changed empty cells
    """
    pairs = transition_pairs(recorded_steps)
    n = len(clues)
    t_count = len(pairs)
    empty = clues == 0
    predictors = {
        "keep_current": copies.keep_current,
        "second_choice": copies.second_choice,
        "hard_copy": copies.hard_copy,
        "soft_copy": copies.soft_copy,
    }
    if tree is not None:
        predictors["tree_copy"] = tree.predict_grid

    steps, regimes, windows = [], [], []
    empty_den = np.zeros((t_count, n), dtype=np.int64)
    changed_den = np.zeros((t_count, n), dtype=np.int64)
    all_num = {name: np.zeros((t_count, n), dtype=np.int64) for name in predictors}
    changed_num = {name: np.zeros((t_count, n), dtype=np.int64) for name in predictors}

    for pos, (i_t, i_next, step_t) in enumerate(pairs):
        reg, win = regime_of(step_t)
        steps.append(step_t)
        regimes.append(reg)
        windows.append(win)
        cur = answers[i_t]
        nxt = answers[i_next]
        conf = confidences[i_t]
        changed = empty & (nxt != cur)
        empty_den[pos] = empty.sum(axis=1)
        changed_den[pos] = changed.sum(axis=1)
        for name, fn in predictors.items():
            pred = fn(clues, cur, conf)
            match = pred == nxt
            all_num[name][pos] = (match & empty).sum(axis=1)
            changed_num[name][pos] = (match & changed).sum(axis=1)

    return {
        "steps": steps,
        "regimes": regimes,
        "windows": windows,
        "empty_den": empty_den,
        "changed_den": changed_den,
        "all_num": all_num,
        "changed_num": changed_num,
    }


def _slice_totals(eval_data, trans_mask, puzzle_mask):
    """Sum per-puzzle numerators and denominators over selected transitions and puzzles."""
    empty_den = eval_data["empty_den"][trans_mask][:, puzzle_mask].sum(axis=0).astype(float)
    changed_den = eval_data["changed_den"][trans_mask][:, puzzle_mask].sum(axis=0).astype(float)
    names = list(eval_data["all_num"].keys())
    all_num = {
        name: eval_data["all_num"][name][trans_mask][:, puzzle_mask].sum(axis=0).astype(float)
        for name in names
    }
    changed_num = {
        name: eval_data["changed_num"][name][trans_mask][:, puzzle_mask].sum(axis=0).astype(float)
        for name in names
    }
    return {
        "all_empty": (all_num, empty_den),
        "changed_empty": (changed_num, changed_den),
    }


def summarize_slice(eval_data, trans_mask, puzzle_mask, grids, tests=TESTS,
                    seed=jobs.SEEDS["bootstrap"], resamples=stats.RESAMPLES):
    """Compute shares, grid-bootstrapped margins and paired contrasts for one slice."""
    puzzles = int(puzzle_mask.sum())
    slice_grids = grids[puzzle_mask]
    distinct_grids = int(len(np.unique(slice_grids))) if puzzles else 0
    totals = _slice_totals(eval_data, trans_mask, puzzle_mask)
    names = list(eval_data["all_num"].keys())
    out = {
        "puzzles": puzzles,
        "distinct_grids": distinct_grids,
        "transitions": int(np.sum(trans_mask)),
    }

    empty_den = totals["all_empty"][1]
    changed_den = totals["changed_empty"][1]
    out["cell_steps"] = {
        "all_empty": int(empty_den.sum()),
        "changed_empty": int(changed_den.sum()),
        "change_rate": float(changed_den.sum() / empty_den.sum()) if empty_den.sum() > 0 else None,
    }

    for metric in METRICS:
        nums_dict, den = totals[metric]
        active_puzzles = int((den > 0).sum())
        active_grids = int(len(np.unique(slice_grids[den > 0]))) if active_puzzles else 0
        if active_puzzles < SMALLEST_GROUP:
            out[metric] = {
                "active_puzzles": active_puzzles,
                "active_grids": active_grids,
                "cell_steps": int(den.sum()),
                "shares": {name: None for name in names},
                "contrasts": {},
            }
            continue

        numerators = np.stack([nums_dict[name] for name in names], axis=1)
        denominators = np.repeat(den[:, None], len(names), axis=1)
        draws = stats.ratio_draws(numerators, denominators, slice_grids, seed, resamples=resamples)
        values = stats.ratio(numerators, denominators)
        lows, highs = stats.interval(draws, tests=tests)

        shares = {}
        for idx, name in enumerate(names):
            item = dynamics.summary(values[idx], lows[idx], highs[idx])
            item = dynamics.exact_margin(item, den, slice_grids, tests)
            shares[name] = item

        contrasts = {}
        for copy_name in COPIES:
            if copy_name not in names:
                continue
            c_idx = names.index(copy_name)
            vs = {}
            for base_name in BASELINES:
                b_idx = names.index(base_name)
                diff_draws = draws[:, c_idx] - draws[:, b_idx]
                diff_val = float(values[c_idx] - values[b_idx])
                d_low, d_high = stats.interval(diff_draws, tests=tests)
                if d_low == d_high and (shares[copy_name]["value"] in (0.0, 1.0)
                                        or shares[base_name]["value"] in (0.0, 1.0)):
                    d_low = shares[copy_name]["low"] - shares[base_name]["high"]
                    d_high = shares[copy_name]["high"] - shares[base_name]["low"]
                vs[f"minus_{base_name}"] = dynamics.summary(diff_val, d_low, d_high)
            contrasts[copy_name] = vs

        out[metric] = {
            "active_puzzles": active_puzzles,
            "active_grids": active_grids,
            "cell_steps": int(den.sum()),
            "shares": shares,
            "contrasts": contrasts,
        }
    return out


def cell_verdict(contrasts_for_copy, delta=DELTA):
    """Apply the pre-registered per-cell verdict rule for one copy against both baselines."""
    lows = [contrasts_for_copy[f"minus_{b}"]["low"] for b in BASELINES]
    highs = [contrasts_for_copy[f"minus_{b}"]["high"] for b in BASELINES]
    conservative_low = min(lows)
    conservative_high = min(highs)
    if conservative_low > delta:
        verdict = "above_threshold"
    elif conservative_high <= delta:
        verdict = "at_or_below_threshold"
    else:
        verdict = "unclear"
    return {
        "conservative_low": float(conservative_low),
        "conservative_high": float(conservative_high),
        "threshold": float(delta),
        "verdict": verdict,
    }


def apply_answer_rule(primary_slices, delta=DELTA):
    """Apply the pre-registered answer rule (docs/rule_copy_plan.md section 7) on Part B."""
    cells = {}
    for copy_name in COPIES:
        cells[copy_name] = {}
        for regime in ("early", "late"):
            cells[copy_name][regime] = {}
            for metric in METRICS:
                block = primary_slices[regime][metric]
                if not block["contrasts"] or copy_name not in block["contrasts"]:
                    cells[copy_name][regime][metric] = {
                        "conservative_low": None,
                        "conservative_high": None,
                        "threshold": float(delta),
                        "verdict": "too_few_puzzles",
                    }
                else:
                    cells[copy_name][regime][metric] = cell_verdict(
                        block["contrasts"][copy_name], delta=delta
                    )

    # Overall answer for simple rules (hard_copy and soft_copy).
    rule_copies = ("hard_copy", "soft_copy")
    both_in_some_regime = any(
        all(cells[c][reg][m]["verdict"] == "above_threshold" for m in METRICS)
        for c in rule_copies
        for reg in ("early", "late")
    )
    any_above = any(
        cells[c][reg][m]["verdict"] == "above_threshold"
        for c in rule_copies
        for reg in ("early", "late")
        for m in METRICS
    )
    all_at_or_below = all(
        cells[c][reg][m]["verdict"] == "at_or_below_threshold"
        for c in rule_copies
        for reg in ("early", "late")
        for m in METRICS
    )
    if both_in_some_regime:
        overall = "rules_explain_steps"
    elif any_above:
        overall = "partial"
    elif all_at_or_below:
        overall = "rules_do_not_explain_steps"
    else:
        overall = "unclear"

    tree_above = [
        f"{reg}_{m}"
        for reg in ("early", "late")
        for m in METRICS
        if cells["tree_copy"][reg][m]["verdict"] == "above_threshold"
    ]
    return {
        "threshold": float(delta),
        "tests": TESTS,
        "bonferroni_level": float(1.0 - 0.05 / TESTS),
        "cells": cells,
        "overall_answer": overall,
        "tree_above_threshold_cells": tree_above,
    }


def early_step_curve(eval_data, puzzle_mask):
    """Return step-by-step agreement shares on early transitions `1 -> 2` through `31 -> 32`."""
    regimes = np.array(eval_data["regimes"])
    early_idx = np.flatnonzero(regimes == "early")
    names = list(eval_data["all_num"].keys())
    steps = [int(eval_data["steps"][i]) for i in early_idx]
    all_den = eval_data["empty_den"][early_idx][:, puzzle_mask].sum(axis=1)
    chg_den = eval_data["changed_den"][early_idx][:, puzzle_mask].sum(axis=1)
    change_rate = [
        float(c / a) if a > 0 else None for c, a in zip(chg_den, all_den, strict=True)
    ]
    all_empty = {}
    changed_empty = {}
    for name in names:
        a_num = eval_data["all_num"][name][early_idx][:, puzzle_mask].sum(axis=1)
        c_num = eval_data["changed_num"][name][early_idx][:, puzzle_mask].sum(axis=1)
        all_empty[name] = [
            float(n / d) if d > 0 else None for n, d in zip(a_num, all_den, strict=True)
        ]
        changed_empty[name] = [
            float(n / d) if d > 0 else None for n, d in zip(c_num, chg_den, strict=True)
        ]
    return {
        "steps": steps,
        "change_rate": change_rate,
        "all_empty": all_empty,
        "changed_empty": changed_empty,
    }


def analyze_trace(clues, solutions, answers, confidences, correct, recorded_steps, grids, parts,
                  sample_part=None, resamples=stats.RESAMPLES, max_tree_cells=MAX_TREE_CELLS):
    """Run the full rule-copy evaluation and return `(summary_dict, tree_summary_dict)`."""
    part_a = parts == 0
    part_b = parts == 1
    # Verify zero grids shared between Part A and Part B (invariant under Sudoku symmetries).
    if len(np.intersect1d(grids[part_a], grids[part_b])) > 0:
        raise ValueError("Part A and Part B share at least one canonical solution grid.")

    solved_end = correct[-1] == 81
    tree = fit_tree_on_part_a(
        clues, answers, confidences, recorded_steps, part_a, max_cells=max_tree_cells
    )
    eval_data = evaluate_transitions(clues, answers, confidences, recorded_steps, tree=tree)
    regimes = np.array(eval_data["regimes"])
    windows = np.array(eval_data["windows"])

    trans_masks = {
        "early": regimes == "early",
        "late": regimes == "late",
        "all": np.ones(len(regimes), dtype=bool),
        **{name: windows == name for name in jobs.LATE_WINDOWS},
    }

    def outcome_masks(base_mask):
        return {
            "all": base_mask,
            "solved": base_mask & solved_end,
            "unsolved": base_mask & ~solved_end,
        }

    # Primary evaluation on Part B (held-out grids, all 5 predictors).
    part_b_slices = {}
    for t_name, t_mask in trans_masks.items():
        part_b_slices[t_name] = {}
        for o_name, p_mask in outcome_masks(part_b).items():
            part_b_slices[t_name][o_name] = summarize_slice(
                eval_data, t_mask, p_mask, grids, resamples=resamples
            )

    primary = {reg: part_b_slices[reg]["all"] for reg in ("early", "late")}
    answer = apply_answer_rule(primary)

    # Secondary evaluation on the full sample (fixed copies and baselines only; drop tree_copy).
    fixed_eval = {
        **eval_data,
        "all_num": {k: v for k, v in eval_data["all_num"].items() if k != "tree_copy"},
        "changed_num": {k: v for k, v in eval_data["changed_num"].items() if k != "tree_copy"},
    }
    all_puzzles = np.ones(len(clues), dtype=bool)
    full_slices = {}
    for t_name in ("early", "late", "all", *jobs.LATE_WINDOWS):
        full_slices[t_name] = {}
        for o_name, p_mask in outcome_masks(all_puzzles).items():
            full_slices[t_name][o_name] = summarize_slice(
                fixed_eval, trans_masks[t_name], p_mask, grids, resamples=resamples
            )

    counts = {
        "total_puzzles": int(len(clues)),
        "total_grids": int(len(np.unique(grids))),
        "part_a_puzzles": int(part_a.sum()),
        "part_a_grids": int(len(np.unique(grids[part_a]))),
        "part_b_puzzles": int(part_b.sum()),
        "part_b_grids": int(len(np.unique(grids[part_b]))),
        "shared_grids_between_a_and_b": 0,
        "solved_total": int(solved_end.sum()),
        "unsolved_total": int((~solved_end).sum()),
        "solved_part_a": int((part_a & solved_end).sum()),
        "unsolved_part_a": int((part_a & ~solved_end).sum()),
        "solved_part_b": int((part_b & solved_end).sum()),
        "unsolved_part_b": int((part_b & ~solved_end).sum()),
    }
    if sample_part is not None:
        counts["main_part_puzzles"] = int((sample_part == 0).sum())
        counts["main_part_solved"] = int(((sample_part == 0) & solved_end).sum())
        counts["hard_part_puzzles"] = int((sample_part == 1).sum())
        counts["hard_part_solved"] = int(((sample_part == 1) & solved_end).sum())

    summary_dict = {
        "counts": counts,
        "answer_rule": answer,
        "part_b": part_b_slices,
        "full_sample_fixed": full_slices,
        "early_curve_part_b": early_step_curve(eval_data, part_b),
        "early_curve_full_fixed": early_step_curve(fixed_eval, all_puzzles),
    }
    return summary_dict, tree.summary()
