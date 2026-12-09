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
from bdh_sudoku.rule_copy import copies, jobs, probabilistic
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
    active_empty = int((empty_den > 0).sum())
    out["cell_steps"] = {
        "all_empty": int(empty_den.sum()),
        "changed_empty": int(changed_den.sum()),
        "change_rate": (
            float(changed_den.sum() / empty_den.sum())
            if active_empty >= SMALLEST_GROUP and empty_den.sum() > 0
            else None
        ),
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
    all_sub = eval_data["empty_den"][early_idx][:, puzzle_mask]
    chg_sub = eval_data["changed_den"][early_idx][:, puzzle_mask]
    all_den = all_sub.sum(axis=1)
    chg_den = chg_sub.sum(axis=1)
    all_active = (all_sub > 0).sum(axis=1)
    chg_active = (chg_sub > 0).sum(axis=1)
    change_rate = [
        float(c / a) if (act >= SMALLEST_GROUP and a > 0) else None
        for c, a, act in zip(chg_den, all_den, all_active, strict=True)
    ]
    all_empty = {}
    changed_empty = {}
    for name in names:
        a_num = eval_data["all_num"][name][early_idx][:, puzzle_mask].sum(axis=1)
        c_num = eval_data["changed_num"][name][early_idx][:, puzzle_mask].sum(axis=1)
        all_empty[name] = [
            float(n / d) if (act >= SMALLEST_GROUP and d > 0) else None
            for n, d, act in zip(a_num, all_den, all_active, strict=True)
        ]
        changed_empty[name] = [
            float(n / d) if (act >= SMALLEST_GROUP and d > 0) else None
            for n, d, act in zip(c_num, chg_den, chg_active, strict=True)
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


# ---- Exploratory: readable probabilistic 2-layer Sudoku BP copy & standalone solver ----


def _paired_ratio_summary(num_a, num_b, den, grids, tests=TESTS, seed=jobs.SEEDS["bootstrap"],
                          resamples=stats.RESAMPLES):
    """Return `(summary_a, summary_b, summary_a_minus_b)` with shared grid-bootstrap weights."""
    active = int((den > 0).sum())
    if active < SMALLEST_GROUP:
        return None, None, None
    numerators = np.stack([num_a, num_b], axis=1).astype(float)
    denominators = np.repeat(den[:, None].astype(float), 2, axis=1)
    draws = stats.ratio_draws(numerators, denominators, grids, seed, resamples=resamples)
    values = stats.ratio(numerators, denominators)
    lows, highs = stats.interval(draws, tests=tests)
    sa = dynamics.exact_margin(dynamics.summary(values[0], lows[0], highs[0]), den, grids, tests)
    sb = dynamics.exact_margin(dynamics.summary(values[1], lows[1], highs[1]), den, grids, tests)
    diff_draws = draws[:, 0] - draws[:, 1]
    d_low, d_high = stats.interval(diff_draws, tests=tests)
    sdiff = dynamics.summary(float(values[0] - values[1]), d_low, d_high)
    return sa, sb, sdiff


def _window_dynamics(win_answers, win_confidences, clues, puzzle_mask, min_puzzles=SMALLEST_GROUP):
    """Summarize wandering dynamics on a contiguous `(w, n, 81)` window for `puzzle_mask`."""
    idx = np.flatnonzero(puzzle_mask)
    w_len = int(len(win_answers))
    max_revisit = max(0, w_len - 1)
    max_full_cycle = w_len // 2
    if len(idx) < min_puzzles or w_len < 3:
        return {
            "puzzles": int(len(idx)),
            "window_length": w_len,
            "max_observable_revisit_period": max_revisit,
            "max_observable_repeated_cycle_period": max_full_cycle,
            "end_type_fixed_share": None,
            "end_type_revisit_share": None,
            "end_type_repeated_cycle_share": None,
            "end_type_wander_share": None,
            "moves_per_step": None,
            "conflicts_mean": None,
            "mean_confidence_empty": None,
            "flip_to_second_share": None,
            "dp_autocorr": None,
        }
    aw = win_answers[:, idx]
    pw = win_confidences[:, idx]
    em = clues[idx] == 0

    kinds, _ = dynamics.end_types(aw)
    # In a window of length w, dynamics.end_types detects any revisit with period < w;
    # confirming a full repeated cycle (at least two full repetitions) requires period <= w // 2.
    ids = dynamics.answer_ids(aw)
    repeated_cycle = np.zeros(ids.shape[1], dtype=bool)
    for period in dynamics.WINDOW_PERIODS:
        if period <= max_full_cycle:
            repeated_cycle |= (ids[period:] == ids[:-period]).all(axis=0)
    is_fixed = kinds == 0
    is_revisit = kinds == 1
    is_repeated_cycle = is_revisit & repeated_cycle
    mv = ((aw[1:] != aw[:-1]) & em[None]).sum(axis=(0, 2)) / float(w_len - 1)
    peer_conf = (aw[:, :, copies.PEERS] == aw[:, :, :, None]).any(axis=3)
    conf_mean = float(peer_conf.sum(axis=2).mean())
    mean_conf = float(pw.max(axis=-1)[:, em].mean())

    # Runner-up definition matching copies.second_choice_digits: mask current digit before argmax.
    no_cur = pw[:-1].copy()
    np.put_along_axis(no_cur, (aw[:-1] - 1)[..., None], -np.inf, axis=-1)
    sec = (no_cur.argmax(axis=-1) + 1).astype(np.uint8)
    chg = (aw[1:] != aw[:-1]) & em[None]
    flip_active = int(chg.any(axis=(0, 2)).sum())
    flip_second = (
        float(((aw[1:] == sec) & chg).sum() / chg.sum())
        if flip_active >= min_puzzles and chg.any()
        else None
    )

    dp = (pw[1:] - pw[:-1])[:, em]
    dp_ac = (
        float(np.corrcoef(dp[:-1].ravel(), dp[1:].ravel())[0, 1])
        if len(dp) >= 2 and dp[:-1].std() > 0 and dp[1:].std() > 0
        else None
    )
    return {
        "puzzles": int(len(idx)),
        "window_length": w_len,
        "max_observable_revisit_period": max_revisit,
        "max_observable_repeated_cycle_period": max_full_cycle,
        "end_type_fixed_share": float(is_fixed.mean()),
        "end_type_revisit_share": float(is_revisit.mean()),
        "end_type_repeated_cycle_share": float(is_repeated_cycle.mean()),
        "end_type_wander_share": float((kinds == 2).mean()),
        "moves_per_step": float(mv.mean()),
        "conflicts_mean": conf_mean,
        "mean_confidence_empty": mean_conf,
        "flip_to_second_share": flip_second,
        "dp_autocorr": dp_ac,
    }


def _summarize_standalone_block(roll, bdh_solved_seq, sol, grids, mask, checkpoints, resamples):
    """Aggregate standalone solve curve, overlap, stability and log-step correlation on `mask`."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return None
    copy_solved_seq = roll["solved_at_step"][:, idx]
    bdh_seq = bdh_solved_seq[:, idx]
    copy_valid = (roll["final_answers"][idx] == sol[idx]).all(axis=1)
    bdh_end = bdh_seq[-1]
    copy_end = copy_solved_seq[-1] & copy_valid
    g_sub = grids[idx]
    ones = np.ones(len(idx), dtype=float)

    curve = []
    for s in checkpoints:
        c_s = (copy_solved_seq[s - 1] & copy_valid).astype(float)
        b_s = bdh_seq[s - 1].astype(float)
        cs_sum, bs_sum, diff_s = _paired_ratio_summary(c_s, b_s, ones, g_sub, resamples=resamples)
        curve.append(
            {
                "step": int(s),
                "prob_copy_solved": int(c_s.sum()),
                "bdh_solved": int(b_s.sum()),
                "prob_copy_share": cs_sum,
                "bdh_share": bs_sum,
                "prob_copy_minus_bdh": diff_s,
            }
        )

    bdh_first = np.where(bdh_seq.any(axis=0), bdh_seq.argmax(axis=0) + 1, 0)
    copy_first = np.where(copy_valid, roll["first_solved"][idx], 0)
    both = (bdh_first > 0) & (copy_first > 0)
    log_corr = None
    if both.sum() >= SMALLEST_GROUP:
        lb = np.log(bdh_first[both].astype(float))
        lc = np.log(copy_first[both].astype(float))
        if lb.std() > 0 and lc.std() > 0:
            log_corr = float(np.corrcoef(lb, lc)[0, 1])

    copy_ever = np.maximum.accumulate(copy_solved_seq, axis=0)
    copy_regressions = int((copy_ever & ~copy_solved_seq).any(axis=0).sum())
    bdh_ever = np.maximum.accumulate(bdh_seq, axis=0)
    bdh_regressions = int((bdh_ever & ~bdh_seq).any(axis=0).sum())

    return {
        "puzzles": int(len(idx)),
        "distinct_grids": int(len(np.unique(g_sub))),
        "prob_copy_solved_at_end": int(copy_end.sum()),
        "bdh_solved_at_end": int(bdh_end.sum()),
        "solved_by_both": int((copy_end & bdh_end).sum()),
        "solved_by_prob_copy_only": int((copy_end & ~bdh_end).sum()),
        "solved_by_bdh_only": int((~copy_end & bdh_end).sum()),
        "solved_by_neither": int((~copy_end & ~bdh_end).sum()),
        "prob_copy_regressions": copy_regressions,
        "bdh_regressions": bdh_regressions,
        "log_solve_step_correlation": log_corr,
        "curve": curve,
    }


def evaluate_probabilistic_copy(clues, solutions, answers, confidences, correct, recorded_steps,
                                grids, parts, sample_part=None, resamples=stats.RESAMPLES,
                                run_standalone=True, standalone_steps=None, standalone_seed=72409):
    """Exploratory evaluation of the readable probabilistic rule copy on held-out Part B grids.

    All design choices and hyperparameters of `probabilistic.py` were selected strictly on
    Part A (`parts == 0`). This function evaluates ONLY on Part B (`parts == 1`) with
    whole-grid bootstrap margins.
    """
    part_b = parts == 1
    if len(np.intersect1d(grids[parts == 0], grids[part_b])) > 0:
        raise ValueError("Part A and Part B share at least one canonical solution grid.")

    cl_b = clues[part_b]
    sol_b = solutions[part_b]
    grids_b = grids[part_b]
    em_b = cl_b == 0
    n_b = len(cl_b)
    hard_b = (sample_part[part_b] == 1) if sample_part is not None else np.zeros(n_b, dtype=bool)
    all_b = np.ones(n_b, dtype=bool)
    forced_b = probabilistic.clue_anchor(cl_b)

    pairs = transition_pairs(recorded_steps)
    t_count = len(pairs)
    steps_arr = np.array([p[2] for p in pairs], dtype=np.int64)
    regimes_arr = np.array([regime_of(p[2])[0] for p in pairs])
    uns_at_t = np.zeros((t_count, n_b), dtype=bool)
    for pos, (_, _, step_t) in enumerate(pairs):
        if 0 <= step_t - 1 < len(correct):
            uns_at_t[pos] = correct[step_t - 1, part_b] < 81

    def _run_transition_eval(use_history):
        empty_den = np.zeros((t_count, n_b), dtype=np.int64)
        changed_den = np.zeros((t_count, n_b), dtype=np.int64)
        bp_all_num = np.zeros((t_count, n_b), dtype=np.int64)
        kc_all_num = np.zeros((t_count, n_b), dtype=np.int64)
        bp_chg_num = np.zeros((t_count, n_b), dtype=np.int64)
        bp_cond_num = np.zeros((t_count, n_b), dtype=np.int64)
        sec_chg_num = np.zeros((t_count, n_b), dtype=np.int64)
        kl_bp = np.zeros((t_count, n_b), dtype=np.float64)
        kl_keep = np.zeros((t_count, n_b), dtype=np.float64)
        brier_bp = np.zeros((t_count, n_b), dtype=np.float64)
        brier_keep = np.zeros((t_count, n_b), dtype=np.float64)
        ce_bp = np.zeros((t_count, n_b), dtype=np.float64)
        ce_keep = np.zeros((t_count, n_b), dtype=np.float64)

        chg_scores_bp = np.zeros((t_count, n_b, 81), dtype=np.float32)
        chg_scores_keep = np.zeros((t_count, n_b, 81), dtype=np.float32)
        chg_labels = np.zeros((t_count, n_b, 81), dtype=bool)

        rows = np.arange(n_b)[:, None]
        cells = np.arange(81)[None, :]
        prev_cf = None
        prev_step = -999
        for pos, (i_t, i_next, step_t) in enumerate(pairs):
            cur = answers[i_t, part_b]
            nxt = answers[i_next, part_b]
            cf = confidences[i_t, part_b]
            cf_n = confidences[i_next, part_b]
            if step_t != prev_step + 1:
                prev_cf = None
            pred, cond_pred, p_hat = probabilistic.probabilistic_bp_predict(
                cl_b, cur, cf, forced=forced_b, prev_confidences=(prev_cf if use_history else None)
            )
            prev_cf = cf
            prev_step = step_t

            sec = copies.second_choice(cl_b, cur, cf)
            chg = em_b & (nxt != cur)

            empty_den[pos] = em_b.sum(axis=1)
            changed_den[pos] = chg.sum(axis=1)
            bp_all_num[pos] = ((pred == nxt) & em_b).sum(axis=1)
            kc_all_num[pos] = ((cur == nxt) & em_b).sum(axis=1)
            bp_chg_num[pos] = ((pred == nxt) & chg).sum(axis=1)
            bp_cond_num[pos] = ((cond_pred == nxt) & chg).sum(axis=1)
            sec_chg_num[pos] = ((sec == nxt) & chg).sum(axis=1)

            ni = nxt - 1
            ce_bp[pos] = (-np.log(np.maximum(p_hat[rows, cells, ni], 1e-7)) * em_b).sum(axis=1)
            ce_keep[pos] = (-np.log(np.maximum(cf[rows, cells, ni], 1e-7)) * em_b).sum(axis=1)
            ent_n = (cf_n * np.log(np.maximum(cf_n, 1e-7))).sum(axis=-1)
            kl_bp[pos] = ((ent_n - (cf_n * np.log(np.maximum(p_hat, 1e-7))).sum(axis=-1)) * em_b).sum(
                axis=1
            )
            kl_keep[pos] = ((ent_n - (cf_n * np.log(np.maximum(cf, 1e-7))).sum(axis=-1)) * em_b).sum(
                axis=1
            )
            brier_bp[pos] = (((p_hat - cf_n) ** 2).sum(axis=-1) * em_b).sum(axis=1)
            brier_keep[pos] = (((cf - cf_n) ** 2).sum(axis=-1) * em_b).sum(axis=1)

            chg_scores_bp[pos] = 1.0 - p_hat[rows, cells, cur - 1]
            chg_scores_keep[pos] = 1.0 - cf[rows, cells, cur - 1]
            chg_labels[pos] = nxt != cur

        late_mask = regimes_arr == "late"
        slice_specs = [
            ("step_1_to_2", (steps_arr == 1)[:, None] & all_b[None, :]),
            ("steps_2_to_8", ((steps_arr >= 2) & (steps_arr <= 8))[:, None] & all_b[None, :]),
            ("steps_9_to_31", ((steps_arr >= 9) & (steps_arr <= 31))[:, None] & all_b[None, :]),
            ("early", (regimes_arr == "early")[:, None] & all_b[None, :]),
            ("late", late_mask[:, None] & all_b[None, :]),
            ("late_unsolved", late_mask[:, None] & uns_at_t),
        ]
        if hard_b.sum() >= SMALLEST_GROUP:
            slice_specs.extend(
                [
                    ("early_hard", (regimes_arr == "early")[:, None] & hard_b[None, :]),
                    ("late_hard", late_mask[:, None] & hard_b[None, :]),
                    ("late_unsolved_hard", late_mask[:, None] & uns_at_t & hard_b[None, :]),
                ]
            )

        out = {}
        for name, cell_mask in slice_specs:
            if not cell_mask.any():
                continue
            p_active = cell_mask.any(axis=0)
            t_active = cell_mask.any(axis=1)
            g_sub = grids_b[p_active]
            cm_sub = cell_mask[:, p_active]
            e_den = np.where(cm_sub, empty_den[:, p_active], 0).sum(axis=0)
            c_den = np.where(cm_sub, changed_den[:, p_active], 0).sum(axis=0)
            bp_all, kc_all, all_diff = _paired_ratio_summary(
                np.where(cm_sub, bp_all_num[:, p_active], 0).sum(axis=0),
                np.where(cm_sub, kc_all_num[:, p_active], 0).sum(axis=0),
                e_den,
                g_sub,
                resamples=resamples,
            )
            bp_cond, sec_s, cond_diff = _paired_ratio_summary(
                np.where(cm_sub, bp_cond_num[:, p_active], 0).sum(axis=0),
                np.where(cm_sub, sec_chg_num[:, p_active], 0).sum(axis=0),
                c_den,
                g_sub,
                resamples=resamples,
            )
            bp_chg_s, _, _ = _paired_ratio_summary(
                np.where(cm_sub, bp_chg_num[:, p_active], 0).sum(axis=0),
                np.zeros_like(c_den),
                c_den,
                g_sub,
                resamples=resamples,
            )
            kl_b, kl_k, kl_diff = _paired_ratio_summary(
                np.where(cm_sub, kl_bp[:, p_active], 0.0).sum(axis=0),
                np.where(cm_sub, kl_keep[:, p_active], 0.0).sum(axis=0),
                e_den,
                g_sub,
                resamples=resamples,
            )
            br_b, br_k, br_diff = _paired_ratio_summary(
                np.where(cm_sub, brier_bp[:, p_active], 0.0).sum(axis=0),
                np.where(cm_sub, brier_keep[:, p_active], 0.0).sum(axis=0),
                e_den,
                g_sub,
                resamples=resamples,
            )
            ce_b, ce_k, ce_diff = _paired_ratio_summary(
                np.where(cm_sub, ce_bp[:, p_active], 0.0).sum(axis=0),
                np.where(cm_sub, ce_keep[:, p_active], 0.0).sum(axis=0),
                e_den,
                g_sub,
                resamples=resamples,
            )
            auc_bp = auc_keep = None
            if int((e_den > 0).sum()) >= SMALLEST_GROUP:
                em_sel = cell_mask[:, :, None] & em_b[None, :, :]
                y_lbl = chg_labels[em_sel]
                if y_lbl.any() and (~y_lbl).any():
                    auc_bp = float(stats.auc(chg_scores_bp[em_sel], y_lbl))
                    auc_keep = float(stats.auc(chg_scores_keep[em_sel], y_lbl))
            out[name] = {
                "puzzles": int(p_active.sum()),
                "active_puzzles": int((e_den > 0).sum()),
                "transitions": int(t_active.sum()),
                "all_empty_cell_steps": int(e_den.sum()),
                "changed_empty_cell_steps": int(c_den.sum()),
                "all_empty": {
                    "prob_bp": bp_all,
                    "keep_current": kc_all,
                    "prob_bp_minus_keep_current": all_diff,
                },
                "changed_empty_unconditional": {"prob_bp": bp_chg_s},
                "changed_empty_conditional": {
                    "prob_bp_excluding_current": bp_cond,
                    "second_choice": sec_s,
                    "prob_bp_minus_second_choice": cond_diff,
                },
                "kl_divergence": {
                    "prob_bp": kl_b,
                    "keep_probs": kl_k,
                    "prob_bp_minus_keep_probs": kl_diff,
                },
                "brier_score": {
                    "prob_bp": br_b,
                    "keep_probs": br_k,
                    "prob_bp_minus_keep_probs": br_diff,
                },
                "cross_entropy": {
                    "prob_bp": ce_b,
                    "keep_probs": ce_k,
                    "prob_bp_minus_keep_probs": ce_diff,
                },
                "change_detection_auc": {"prob_bp": auc_bp, "keep_probs": auc_keep},
            }
        return out

    one_step_stateful = _run_transition_eval(use_history=True)
    one_step_markov = _run_transition_eval(use_history=False)

    standalone_out = None
    parallel_dr_out = None
    if run_standalone:
        total_steps = int(correct.shape[0]) if standalone_steps is None else int(standalone_steps)
        bdh_solved_seq = correct[:total_steps, part_b] == 81
        checkpoints = [
            s for s in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1_024, 2_048) if s <= total_steps
        ]
        if total_steps not in checkpoints:
            checkpoints.append(total_steps)

        # 1. Dual-memory probabilistic rule solver (BP-Reflect).
        roll = probabilistic.solve_standalone(cl_b, steps=total_steps, seed=standalone_seed)
        st_all = _summarize_standalone_block(
            roll, bdh_solved_seq, sol_b, grids_b, all_b, checkpoints, resamples
        )
        st_hard = (
            _summarize_standalone_block(
                roll, bdh_solved_seq, sol_b, grids_b, hard_b, checkpoints, resamples
            )
            if hard_b.sum() >= SMALLEST_GROUP
            else None
        )
        standalone_out = {
            **st_all,
            "steps": total_steps,
            "seed": int(standalone_seed),
            "params": probabilistic.STANDALONE_PARAMS,
            "hard_subset": st_hard,
        }

        # 2. Purely parallel continuous 4-constraint Douglas-Rachford + global lock.
        # Record an 8-step window matching BDH's window_128 (steps 121..128) for equal-length
        # cycle/wandering comparisons.
        dyn_end = min(total_steps, 128)
        dyn_start = max(1, dyn_end - 7)
        dr_roll = probabilistic.solve_parallel_dr(
            cl_b,
            steps=total_steps,
            seed=standalone_seed,
            record_window=(dyn_start, dyn_end) if total_steps >= 8 else None,
        )
        dr_all = _summarize_standalone_block(
            dr_roll, bdh_solved_seq, sol_b, grids_b, all_b, checkpoints, resamples
        )
        dr_hard = (
            _summarize_standalone_block(
                dr_roll, bdh_solved_seq, sol_b, grids_b, hard_b, checkpoints, resamples
            )
            if hard_b.sum() >= SMALLEST_GROUP
            else None
        )

        # Dynamical signatures on unsolved puzzles (DR vs BDH on equal 8-step window).
        dr_uns_dyn = None
        bdh_uns_dyn = None
        if "window_answers" in dr_roll:
            dr_uns_mask = (dr_roll["first_solved"] == 0) | (dr_roll["first_solved"] > dyn_end)
            dr_uns_dyn = _window_dynamics(
                dr_roll["window_answers"], dr_roll["window_confidences"], cl_b, dr_uns_mask
            )
            dr_uns_dyn["window_steps"] = [int(dyn_start), int(dyn_end)]
            # Match BDH's late-window dynamics on Part B puzzles still unsolved at step 128.
            win_128 = [i for i, s in enumerate(recorded_steps) if s in jobs.LATE_WINDOWS["window_128"]]
            if len(win_128) >= 3 and total_steps >= 128:
                bdh_uns_128 = ~bdh_solved_seq[127]
                bdh_uns_dyn = _window_dynamics(
                    answers[win_128][:, part_b],
                    confidences[win_128][:, part_b],
                    cl_b,
                    bdh_uns_128,
                )
                bdh_uns_dyn["window_steps"] = [
                    int(jobs.LATE_WINDOWS["window_128"][0]),
                    int(jobs.LATE_WINDOWS["window_128"][-1]),
                ]

        # 1-hint release test on DR unsolved puzzles holding per-puzzle init_noise fixed,
        # verified with a paired no-hint control using the exact same initialization.
        dr_uns_end = np.flatnonzero(dr_roll["first_solved"] == 0)
        hint_release = None
        if len(dr_uns_end) >= SMALLEST_GROUP:
            noise_sub = dr_roll["init_noise"][:, dr_uns_end]
            ctrl_roll = probabilistic.solve_parallel_dr(
                cl_b[dr_uns_end], steps=total_steps, seed=standalone_seed, init_noise=noise_sub
            )
            ctrl_valid = (ctrl_roll["final_answers"] == sol_b[dr_uns_end]).all(axis=1)
            ctrl_solved = int((ctrl_roll["solved_at_step"][-1] & ctrl_valid).sum())

            rng_h = np.random.Generator(np.random.PCG64(standalone_seed + 1))
            cl_hint = cl_b[dr_uns_end].copy()
            for row_i, p_idx in enumerate(dr_uns_end):
                empty_cells = np.flatnonzero(cl_hint[row_i] == 0)
                if len(empty_cells) > 0:
                    hc = int(rng_h.choice(empty_cells))
                    cl_hint[row_i, hc] = sol_b[p_idx, hc]
            hint_roll = probabilistic.solve_parallel_dr(
                cl_hint, steps=total_steps, seed=standalone_seed, init_noise=noise_sub
            )
            hint_valid = (hint_roll["final_answers"] == sol_b[dr_uns_end]).all(axis=1)
            released = int((hint_roll["solved_at_step"][-1] & hint_valid).sum())
            hint_release = {
                "tested_unsolved_puzzles": int(len(dr_uns_end)),
                "init_noise_held_fixed": True,
                "paired_no_hint_control_solved": ctrl_solved,
                "solved_with_one_hint": released,
                "release_share": float(released / len(dr_uns_end)),
            }

        parallel_dr_out = {
            **dr_all,
            "steps": total_steps,
            "seed": int(standalone_seed),
            "params": probabilistic.DR_PARAMS,
            "hard_subset": dr_hard,
            "unsolved_dynamics_dr": dr_uns_dyn,
            "unsolved_dynamics_bdh_window128": bdh_uns_dyn,
            "one_hint_release": hint_release,
        }

    return {
        "exploratory": True,
        "note": (
            "Added after docs/rule_copy_plan.md was finalized. All mechanistic findings, "
            "design choices and hyperparameters were selected strictly on Part A grids "
            "(grid-disjoint from Part B). Disclosure: an earlier exploratory prototype "
            "(commit b145419) was previously evaluated on these same 398 Part B grids before "
            "this revised prototype was evaluated on them, so this is a repeated-look exploratory "
            "evaluation rather than a single unseen validation."
        ),
        "bp_params": probabilistic.BP_PARAMS,
        "one_step_part_b": one_step_stateful,
        "one_step_markov_part_b": one_step_markov,
        "standalone_part_b": standalone_out,
        "parallel_dr_part_b": parallel_dr_out,
    }
