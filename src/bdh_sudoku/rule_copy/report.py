"""Tables, figures and text for the rule-based copy notebook (`notebooks/rule_copy.ipynb`).

Every function takes the public summaries loaded by `load(folder)` (keys `"study"` and `"summary"`)
and returns Markdown text or a `(figure, caption)` pair for `bdh_sudoku.report.show`.
"""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from bdh_sudoku.report import bullets, table
from bdh_sudoku.rule_copy.evaluate import BASELINES, COPIES, PREDICTORS

LABELS = {
    "keep_current": "Keep current",
    "second_choice": "Second choice",
    "hard_copy": "Hard copy",
    "soft_copy": "Soft copy",
    "tree_copy": "Decision tree (upper ref.)",
}

COLORS = {
    "keep_current": "#6c757d",
    "second_choice": "#e09f3e",
    "hard_copy": "#1b6ca8",
    "soft_copy": "#2a9d8f",
    "tree_copy": "#d1495b",
}

VERDICT_LABELS = {
    "above_threshold": "above +2.0 pts",
    "at_or_below_threshold": "at or below +2.0 pts",
    "unclear": "unclear",
    "too_few_puzzles": "too few puzzles",
}

OVERALL_LABELS = {
    "rules_explain_steps": "Simple rules explain step transitions beyond baselines.",
    "partial": "Simple rules help only partially (above threshold in some cells, not both metrics in one regime).",
    "rules_do_not_explain_steps": "Simple rules do not explain step transitions beyond baselines.",
    "unclear": "Inconclusive against the pre-registered threshold.",
}


def load(folder):
    """Load `study.json` and `summary.json` from `folder`."""
    folder = Path(folder)
    return {
        "study": json.loads((folder / "study.json").read_text()),
        "summary": json.loads((folder / "summary.json").read_text()),
    }


def pct(value, sign=False):
    if value is None:
        return "no value"
    return f"{100 * value:{'+' if sign else ''}.1f}%"


def with_margin(item, sign=False):
    if item is None:
        return "no value (too few puzzles)"
    val = pct(item["value"], sign=sign)
    lo = pct(item["low"], sign=sign)
    hi = pct(item["high"], sign=sign)
    if item["low"] == item["high"]:
        return f"{val} (no margin)"
    return f"{val} [{lo}, {hi}]"


def new_figure(name, columns=1, rows=1, width=9.5, height=3.6):
    figure = Figure(figsize=(width, height * rows), layout="constrained")
    figure.set_label(name)
    return figure, figure.subplots(rows, columns, squeeze=False).ravel()


def setup_text(data):
    """Return Markdown bullets describing the model, sample, runtime and grid-disjoint split."""
    study, summary = data["study"], data["summary"]
    counts = summary["counts"]
    ver = study["versions"]
    ans = summary["answer_rule"]
    lines = [
        f"Model: frozen official 2-layer BDH (`final_2`, update 125,000), SHA-256 "
        f"`{study['model_sha256'][:16]}...`.",
        f"Measurement plan: `docs/rule_copy_plan.md`, SHA-256 `{(study.get('plan_sha256') or '')[:16]}...`.",
        f"Runtime: device `{ver['device']}` (`{ver['gpu']}`), precision `{ver['dtype']}`, "
        f"PyTorch `{ver['pytorch']}`.",
        f"Sample (final training set only): {counts['total_puzzles']:,} puzzles on "
        f"{counts['total_grids']:,} canonical solution grids "
        f"({counts.get('main_part_puzzles', 0):,} main, {counts.get('hard_part_puzzles', 0):,} "
        f"few-clue `forum_hardest`).",
        f"Grid-disjoint split: Part A (fit) has {counts['part_a_puzzles']:,} puzzles "
        f"({counts['part_a_grids']:,} grids, {counts['solved_part_a']:,} solved, "
        f"{counts['unsolved_part_a']:,} unsolved at step 2,048); Part B (held-out test) has "
        f"{counts['part_b_puzzles']:,} puzzles ({counts['part_b_grids']:,} grids, "
        f"{counts['solved_part_b']:,} solved, {counts['unsolved_part_b']:,} unsolved). "
        f"Shared grids between Part A and Part B (even after Sudoku symmetries): "
        f"{counts['shared_grids_between_a_and_b']}.",
        f"Recorded transitions: 31 early transitions (steps 1 to 32) and 21 late transitions "
        f"(windows ending at steps 128, 512 and 2,048).",
        f"Margins: whole-grid bootstrap (100,000 resamples) at the Bonferroni level "
        f"{100 * ans['bonferroni_level']:.2f}% (m = {ans['tests']} primary tests, family-wise 95%).",
    ]
    if ver["device"] != "cuda":
        lines.append(
            "Note on precision: this published run executed on CPU in `float32` rather than on a "
            "CUDA GPU in `bfloat16`. The job runner supports GPU execution with the shared lock "
            "and GPU monitor inside the dev container."
        )
    return bullets(lines)


def answer_summary_text(data):
    """Return the pre-registered answer rule table and overall verdict."""
    ans = data["summary"]["answer_rule"]
    part_b = data["summary"]["part_b"]
    rows = []
    for copy_name in COPIES:
        for regime in ("early", "late"):
            for metric in ("all_empty", "changed_empty"):
                verdict = ans["cells"][copy_name][regime][metric]
                contrasts = part_b[regime]["all"][metric]["contrasts"].get(copy_name, {})
                vs_keep = with_margin(contrasts.get("minus_keep_current"), sign=True)
                vs_sec = with_margin(contrasts.get("minus_second_choice"), sign=True)
                rows.append(
                    (
                        LABELS[copy_name],
                        regime,
                        "all empty" if metric == "all_empty" else "changed empty",
                        vs_keep,
                        vs_sec,
                        f"**{VERDICT_LABELS[verdict['verdict']]}**",
                    )
                )
    header = (
        "Copy",
        "Regime",
        "Cells",
        "Copy - Keep current",
        "Copy - Second choice",
        f"Rule (both > +{100 * ans['threshold']:.1f} pts)",
    )
    overall = OVERALL_LABELS[ans["overall_answer"]]
    tree_cells = ans["tree_above_threshold_cells"]
    tree_note = (
        f"Upper reference (`tree_copy`) clears +{100 * ans['threshold']:.1f} pts on: "
        + (", ".join(tree_cells) if tree_cells else "none of the 4 primary cells")
        + "."
    )
    return (
        f"**Overall pre-registered answer (simple rules):** {overall}\n\n"
        + f"{tree_note}\n\n"
        + table(header, rows)
    )


def shares_table(data, section="part_b", regimes=("early", "late"), outcomes=("all", "solved", "unsolved")):
    """Return a Markdown table of agreement shares and margins across regimes and outcomes."""
    slices = data["summary"][section]
    predictors = PREDICTORS if section == "part_b" else (*BASELINES, "hard_copy", "soft_copy")
    rows = []
    for regime in regimes:
        for outcome in outcomes:
            block = slices[regime][outcome]
            puzzles = block["puzzles"]
            chg_rate = block["cell_steps"]["change_rate"]
            for metric_key, metric_label in (("all_empty", "all empty"), ("changed_empty", "changed")):
                m = block[metric_key]
                cells_txt = f"{m['cell_steps']:,}"
                if metric_key == "all_empty" and chg_rate is not None:
                    cells_txt += f" ({pct(chg_rate)} chg)"
                rows.append(
                    (
                        regime.replace("_", " "),
                        outcome,
                        metric_label,
                        f"{m['active_puzzles']:,} / {puzzles:,}",
                        cells_txt,
                        *(with_margin(m["shares"].get(p)) for p in predictors),
                    )
                )
    header = (
        "Steps",
        "Outcome",
        "Cells",
        "Active / puzzles",
        "Cell-steps",
        *(LABELS[p] for p in predictors),
    )
    return table(header, rows)


def late_windows_table(data, section="part_b"):
    """Return per-window breakdown for the three late windows (`128`, `512`, `2,048`)."""
    return shares_table(
        data,
        section=section,
        regimes=("window_128", "window_512", "window_2048"),
        outcomes=("all", "unsolved"),
    )


def comparison_figure(data):
    """Bar chart comparing all five predictors on Part B (early vs late, all vs changed cells)."""
    part_b = data["summary"]["part_b"]
    figure, axes = new_figure("rule-copy-primary", columns=2, rows=1, width=10.5, height=4.0)
    x = np.arange(2)
    width = 0.15
    offsets = (np.arange(len(PREDICTORS)) - (len(PREDICTORS) - 1) / 2) * width

    for ax, (metric, title) in zip(
        axes,
        (("all_empty", "All empty cells"), ("changed_empty", "Changed empty cells only")),
        strict=True,
    ):
        for idx, name in enumerate(PREDICTORS):
            vals, lo_err, hi_err = [], [], []
            for regime in ("early", "late"):
                item = part_b[regime]["all"][metric]["shares"].get(name)
                if item is None:
                    vals.append(0.0)
                    lo_err.append(0.0)
                    hi_err.append(0.0)
                else:
                    vals.append(100 * item["value"])
                    lo_err.append(100 * max(0.0, item["value"] - item["low"]))
                    hi_err.append(100 * max(0.0, item["high"] - item["value"]))
            ax.bar(
                x + offsets[idx],
                vals,
                width=width * 0.92,
                color=COLORS[name],
                label=LABELS[name],
                yerr=[lo_err, hi_err],
                capsize=2.5,
                error_kw={"linewidth": 0.9},
            )
        ax.set_xticks(x)
        ax.set_xticklabels(["Early steps (1–32)", "Late windows (128, 512, 2048)"])
        ax.set_ylabel("Agreement with model next digit (%)")
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    axes[0].legend(fontsize=8, loc="lower right")
    caption = (
        "Next-step agreement on held-out Part B grids (all puzzles), with Bonferroni-corrected "
        "grid-bootstrap margins. On changed cells, Keep current is identically 0%."
    )
    return figure, caption


def outcome_figure(data):
    """Compare solved vs unsolved puzzles on Part B across early and late steps."""
    part_b = data["summary"]["part_b"]
    figure, axes = new_figure("rule-copy-outcomes", columns=2, rows=1, width=10.5, height=4.0)
    groups = [
        ("early", "solved", "Early\nsolved"),
        ("early", "unsolved", "Early\nunsolved"),
        ("late", "solved", "Late\nsolved"),
        ("late", "unsolved", "Late\nunsolved"),
    ]
    x = np.arange(len(groups))
    width = 0.15
    offsets = (np.arange(len(PREDICTORS)) - (len(PREDICTORS) - 1) / 2) * width

    for ax, (metric, title) in zip(
        axes,
        (("all_empty", "All empty cells"), ("changed_empty", "Changed empty cells only")),
        strict=True,
    ):
        for idx, name in enumerate(PREDICTORS):
            vals, lo_err, hi_err = [], [], []
            for regime, outcome, _ in groups:
                item = part_b[regime][outcome][metric]["shares"].get(name)
                if item is None:
                    vals.append(np.nan)
                    lo_err.append(0.0)
                    hi_err.append(0.0)
                else:
                    vals.append(100 * item["value"])
                    lo_err.append(100 * max(0.0, item["value"] - item["low"]))
                    hi_err.append(100 * max(0.0, item["high"] - item["value"]))
            ax.bar(
                x + offsets[idx],
                np.nan_to_num(vals, nan=0.0),
                width=width * 0.92,
                color=COLORS[name],
                label=LABELS[name],
                yerr=[lo_err, hi_err],
                capsize=2.0,
                error_kw={"linewidth": 0.8},
            )
        ax.set_xticks(x)
        ax.set_xticklabels([g[2] for g in groups])
        ax.set_ylabel("Agreement with model next digit (%)")
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    axes[0].legend(fontsize=8, loc="lower right")
    caption = (
        "Next-step agreement on Part B split by whether the official model solves the puzzle at "
        "step 2,048. Bars with no data indicate fewer than 10 active puzzles (for example, solved "
        "puzzles rarely change cells in late windows)."
    )
    return figure, caption


def early_curve_figure(data):
    """Plot step-by-step agreement on Part B over early transitions 1 -> 2 through 31 -> 32."""
    curve = data["summary"]["early_curve_part_b"]
    steps = curve["steps"]
    figure, axes = new_figure("rule-copy-early-curve", columns=2, rows=1, width=10.5, height=3.8)

    for ax, (metric, title) in zip(
        axes,
        (("all_empty", "All empty cells (steps 1 -> 2 to 31 -> 32)"),
         ("changed_empty", "Changed empty cells only (steps 1 -> 2 to 31 -> 32)")),
        strict=True,
    ):
        for name in PREDICTORS:
            vals = [None if v is None else 100 * v for v in curve[metric][name]]
            ax.plot(
                steps,
                vals,
                marker=".",
                linewidth=1.5,
                color=COLORS[name],
                label=LABELS[name],
            )
        ax.set(xlabel="Current step t (predicting step t + 1)", ylabel="Agreement (%)", ylim=(0, 103))
        ax.set_title(title)
        ax.grid(alpha=0.3)

    axes[1].legend(fontsize=8, loc="best")
    caption = (
        "Step-by-step next-digit agreement during early steps on Part B. As puzzles converge, "
        "most cells stay fixed (Keep current rises toward 100%), while changed-cell agreement "
        "isolates the cells whose digit actually changes at step t + 1."
    )
    return figure, caption


def tree_summary_text(data):
    """Return a Markdown summary of the fitted Part A decision tree (feature importances & size)."""
    tree = data["study"]["tree"]
    imp = sorted(tree["feature_importances"].items(), key=lambda kv: -kv[1])
    rows = [(name, pct(val)) for name, val in imp]
    info = bullets(
        [
            f"Fitted on Part A only: {tree['train_rows']:,} `(cell, digit)` rows "
            f"({tree['train_rows'] // 9:,} empty cell-steps).",
            f"Tree size: depth {tree['depth']} (limit {tree['max_depth']}), "
            f"{tree['leaves']} leaves (min {tree['min_samples_leaf']} rows per leaf).",
            f"Root split: `{tree['root_feature']} <= {tree['root_threshold']:.4f}`.",
        ]
    )
    return info + "\n\n" + table(("Feature", "Gini importance share"), rows)


def _metric_num(item, digits=4, sign=False):
    if item is None:
        return "no value"
    fmt = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{fmt.format(item['value'])} [{fmt.format(item['low'])}, {fmt.format(item['high'])}]"


def exploratory_prob_one_step_table(data):
    """Return Markdown table for the exploratory 2-layer probabilistic Sudoku BP 1-step copy."""
    exp = data["summary"].get("exploratory_probabilistic_copy")
    if not exp:
        return "No exploratory probabilistic copy results."
    one = exp["one_step_part_b"]
    labels = {
        "step_1_to_2": "Step 1 -> 2",
        "steps_2_to_8": "Steps 2 to 8",
        "early": "All early (1 to 31)",
        "late": "Late windows",
    }
    rows = []
    for key in ("step_1_to_2", "steps_2_to_8", "early", "late"):
        if key not in one:
            continue
        b = one[key]
        auc = b["change_detection_auc"]
        auc_txt = (
            f"{auc['prob_bp']:.3f} vs {auc['keep_probs']:.3f}"
            if auc["prob_bp"] is not None
            else "—"
        )
        rows.append(
            (
                labels[key],
                with_margin(b["all_empty"]["prob_bp"]),
                with_margin(b["all_empty"]["prob_bp_minus_keep_current"], sign=True),
                with_margin(b["changed_empty_conditional"]["prob_bp_excluding_current"]),
                with_margin(b["changed_empty_conditional"]["prob_bp_minus_second_choice"], sign=True),
                _metric_num(b["kl_divergence"]["prob_bp_minus_keep_probs"], 4, sign=True),
                _metric_num(b["brier_score"]["prob_bp_minus_keep_probs"], 4, sign=True),
                auc_txt,
            )
        )
    header = (
        "Slice (Part B, exploratory)",
        "All empty (Prob BP)",
        "vs Keep current",
        "Changed digit (excl. cur.)",
        "vs Second choice",
        "KL diff (neg. better)",
        "Brier diff (neg. better)",
        "Change AUC (BP vs P_t)",
    )
    return table(header, rows)


def exploratory_standalone_figure(data):
    """Plot standalone solve curve of the probabilistic rule engine vs official BDH on Part B."""
    exp = data["summary"].get("exploratory_probabilistic_copy")
    st = exp["standalone_part_b"]
    curve = st["curve"]
    steps = [pt["step"] for pt in curve]
    bp_vals = [100 * pt["prob_copy_share"]["value"] for pt in curve]
    bp_lo = [100 * pt["prob_copy_share"]["low"] for pt in curve]
    bp_hi = [100 * pt["prob_copy_share"]["high"] for pt in curve]
    bdh_vals = [100 * pt["bdh_share"]["value"] for pt in curve]
    bdh_lo = [100 * pt["bdh_share"]["low"] for pt in curve]
    bdh_hi = [100 * pt["bdh_share"]["high"] for pt in curve]

    figure, (ax,) = new_figure("rule-copy-standalone", columns=1, rows=1, width=9.0, height=3.8)
    ax.plot(steps, bdh_vals, marker="o", color="#1b6ca8", label="Official BDH model (2 layers/step)")
    ax.fill_between(steps, bdh_lo, bdh_hi, color="#1b6ca8", alpha=0.15)
    ax.plot(
        steps,
        bp_vals,
        marker="s",
        color="#2a9d8f",
        label="Independent probabilistic rule copy (zero weights, zero recursion)",
    )
    ax.fill_between(steps, bp_lo, bp_hi, color="#2a9d8f", alpha=0.15)
    ax.set(
        xscale="log",
        xlabel="Steps (2 layers per step)",
        ylabel="Solved Part B puzzles (%)",
        ylim=(0, 105),
        title="Exploratory: Standalone probabilistic rule copy vs Official BDH (Part B)",
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    caption = (
        f"Exploratory standalone evaluation on all {st['puzzles']:,} held-out Part B puzzles "
        f"({st['distinct_grids']:,} canonical grids). At step {st['steps']:,}, the independent "
        f"probabilistic rule engine solves {st['prob_copy_solved_at_end']:,} / {st['puzzles']:,} "
        f"({100 * st['prob_copy_solved_at_end'] / st['puzzles']:.1f}%) vs BDH's "
        f"{st['bdh_solved_at_end']:,} / {st['puzzles']:,} "
        f"({100 * st['bdh_solved_at_end'] / st['puzzles']:.1f}%), with "
        f"{st['prob_copy_regressions']} regressions."
    )
    return figure, caption


def exploratory_standalone_text(data):
    """Return Markdown summary of the standalone probabilistic rule copy vs official BDH."""
    exp = data["summary"].get("exploratory_probabilistic_copy")
    st = exp["standalone_part_b"]
    end_pt = st["curve"][-1]
    lines = [
        f"**Standalone solved rate at step {st['steps']:,} (Part B, {st['puzzles']:,} grids):** "
        f"Probabilistic rule copy solves **{st['prob_copy_solved_at_end']:,} / {st['puzzles']:,}** "
        f"({with_margin(end_pt['prob_copy_share'])}) vs Official BDH "
        f"**{st['bdh_solved_at_end']:,} / {st['puzzles']:,}** ({with_margin(end_pt['bdh_share'])}); "
        f"difference {with_margin(end_pt['prob_copy_minus_bdh'], sign=True)}.",
        f"**Overlap at step {st['steps']:,}:** both solved {st['solved_by_both']:,}, "
        f"probabilistic rule copy only {st['solved_by_prob_copy_only']:,}, "
        f"BDH only {st['solved_by_bdh_only']:,}, neither {st['solved_by_neither']:,}.",
        f"**Stability (regressions after first solve):** probabilistic rule copy "
        f"{st['prob_copy_regressions']}, official BDH {st['bdh_regressions']}.",
        f"**Difficulty correlation:** Pearson correlation of `log(first_solved_step)` across "
        f"mutually solved puzzles is "
        + (
            f"**{st['log_solve_step_correlation']:+.3f}**."
            if st["log_solve_step_correlation"] is not None
            else "unavailable."
        ),
    ]
    return bullets(lines)
