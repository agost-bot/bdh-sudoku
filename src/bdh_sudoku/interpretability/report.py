"""The tables, the figures and the texts of the interpretability notebook.

Each function gets the public summaries of `bdh_sudoku.interpretability.summary` as one dict: the
key "study" has `study.json`, and the keys 1 to 6 have the summaries of the questions. A function
returns Markdown text, or a figure with its caption. The function `bdh_sudoku.report.show` shows
them.

A share is a number of puzzles or cells divided by a number of puzzles or cells. A margin is the
interval of the study at the level of its question (plan section 4). The text gives a margin in
brackets after its value.
"""

import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from bdh_sudoku.interpretability import graph, jobs
from bdh_sudoku.interpretability.layers import PEERS
from bdh_sudoku.model import HEADS
from bdh_sudoku.report import bullets, table

TESTS = {1: 14, 2: 5, 3: 24, 4: 24, 5: 3, 6: 23}
KINDS = ("empty", "clue")
TYPE_NAMES = ("fixed", "cycle", "wander")
COLORS = {"official": "#1b6ca8", "untrained": "#9a9a9a", "s0": "#2a9d8f", "late": "#d1495b"}
# One hue from light to dark, for magnitudes such as the read share of a cell.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
)


# ---- Numbers ----


def load(folder):
    """Return the summaries in a folder. A question with no file has no key.

    The key "y_off" has the summary of the exploratory test `y_off`, if it exists.
    """
    folder = Path(folder)
    summaries = {"study": json.loads((folder / "study.json").read_text())}
    for number in TESTS:
        path = folder / f"question_{number}.json"
        if path.exists():
            summaries[number] = json.loads(path.read_text())
    if (folder / "y_off.json").exists():
        summaries["y_off"] = json.loads((folder / "y_off.json").read_text())
    return summaries


def level(question):
    """Return the level of the margins of a question, as text."""
    return f"{100 * (1 - 0.05 / TESTS[question]):.2f}%"


def number(value, digits=2, percent=False, sign=False):
    """Return a value as text. A share in percent has one digit after the point."""
    if value is None:
        return "no value"
    if percent:
        return f"{100 * value:{'+' if sign else ''}.1f}%"
    return f"{value:{'+' if sign else ''},.{digits}f}"


def with_margin(found, digits=2, percent=False, sign=False):
    """Return "value [low, high]" of a summary with a margin."""
    if found is None:
        return "no value (too few puzzles)"
    parts = (number(found[key], digits, percent, sign) for key in ("value", "low", "high"))
    value, low, high = parts
    if found["low"] == found["high"]:
        return f"{value} (no margin)"
    return f"{value} [{low}, {high}]"


def yes_no(value):
    return "yes" if value else "no"


def new_figure(name, columns=1, rows=1, width=9.0, height=3.4):
    """Return a figure and its axes. `name` is unique for each figure of the notebook."""
    figure = Figure(figsize=(width, height * rows), layout="constrained")
    figure.set_label(name)
    return figure, figure.subplots(rows, columns, squeeze=False).ravel()


# ---- The study ----


def setup_text(summaries):
    """Return the model, the samples and the checks of the GPU jobs."""
    study = summaries["study"]
    samples = study["samples"]
    lines = [
        f"Model: the official model, SHA-256 `{study['model_sha256'][:16]}...`. The untrained "
        "model has the same design and the weights of the start of training.",
        "Samples (rows of the final training set only): "
        + ", ".join(f"{name} {record['rows']:,}" for name, record in samples.items()) + ".",
        f"Job code versions: {len(study['job_code'])}. Conditions: "
        f"{len(study['job_code_of_each_condition'])}.",
    ]
    checks = study.get("job_checks", {})
    rows = []
    j0 = checks.get("J0")
    if j0:
        rows.append(("J0 (a) against the saved training score, 37 points",
                     j0["a_against_saved_score"], "0"))
        rows.append(("J0 (b) layer copy against (a)", j0["b_against_a"], "0"))
        rows.append(("J0 (c) batches of 250: solved turnover at step 2,048",
                     j0["c_turnover_at_main_step"], "reported"))
        for step, value in j0["eager_cell_agreement"].items():
            rows.append((f"J0 (a) eager pass at step {step}: cells with the same answer",
                         f"{100 * value:.3f}%", "99.9% or more"))
    for job, found in checks.items():
        if job == "J0":
            continue
        for name, values in found.items():
            rows.append((f"{name.replace('_', ' ')}: different answers at step 2,048",
                         values["different_answers"], "0 (else a third noise null)"))
    text = bullets(lines)
    if rows:
        text += "\n\n" + table(("Check", "Value", "Expected"), rows)
    return text


# ---- Question 1 ----


def q1_end_type_table(summaries):
    """Return the end types (M1.1) of F and L."""
    found = summaries[1]
    places = (
        ("F at step T", found["at_late_step"]["failures"]),
        ("L at step T", found["at_late_step"]["late"]),
        ("F at step 2,048", found["at_main_step"]),
        ("F at step 8,192", found["at_long_step"]),
    )
    rows = []
    for name, values in places:
        rows.append((name, values["end_type_puzzles"],
                     *(with_margin(values[f"end_type_{t}"], percent=True) for t in TYPE_NAMES),
                     with_margin(values["final_run_median"], 0)))
    header = ("Set", "Unsolved puzzles", "Fixed", "Cycle", "Wander", "Final run (median steps)")
    note = (f"Step T is step {found['late_step']:,}. Margins at the level {level(1)}. Each window "
            "has 64 steps and ends at the step of the row. At a share of 0% or 100%, each grid "
            "resample gives the same share. There, the margin is the exact Clopper-Pearson "
            "interval with each grid as one try.")
    return table(header, rows) + "\n\n" + note


WINDOW_MEASURES = (
    ("correct_empty_at_end", "Correct empty cells (mean)", 2, False),
    ("moves_per_step", "Moves per step (mean)", 3, False),
    ("moves_from_right_share", "Moves away from a right answer", 1, True),
    ("moves_to_right_share", "Moves to a right answer", 1, True),
    ("net_gain_per_step", "Net gain of right cells per step", 3, False),
    ("conflicts_mean", "Conflicts (mean)", 2, False),
    ("confidence_right_empty", "Confidence of right empty cells", 1, True),
    ("confidence_wrong_empty", "Confidence of wrong empty cells", 1, True),
    ("auc_low_confidence_for_wrong", "AUC of low confidence for wrong cells", 3, False),
    ("wrong_empty_median", "Wrong empty cells (median)", 0, False),
)


def q1_window_table(summaries):
    """Return the measurements M1.2 to M1.5 in each window, and F - L at step T."""
    found = summaries[1]
    columns = (
        ("F at T", found["at_late_step"]["failures"], False),
        ("L at T", found["at_late_step"]["late"], False),
        ("F - L at T", found["at_late_step"]["failures_minus_late"], True),
        ("F at 2,048", found["at_main_step"], False),
        ("All F at 8,192", found["at_long_step"], False),
        ("F unsolved at 8,192", found["at_long_step_unsolved"], False),
    )
    rows = []
    for key, name, digits, percent in WINDOW_MEASURES:
        rows.append((name, *(with_margin(values.get(key), digits, percent, sign)
                             for _, values, sign in columns)))
    note = ("At step 8,192, the column \"All F\" includes the puzzles that the model solves after "
            "step 2,048. The last column has only the puzzles that are unsolved at step 8,192 "
            "(descriptive).")
    return table(("Measure", *(name for name, _, _ in columns)), rows) + "\n\n" + note


def q1_curve_figure(summaries):
    """Return the mean correct empty cells and conflicts of F and L at each 64-step point."""
    curves = summaries[1]["curves"]
    figure, axes = new_figure("q1-curves", columns=2)
    for place, (kind, label) in enumerate((("correct_empty", "Correct empty cells (mean)"),
                                            ("conflicts", "Conflicts (mean)"))):
        for name, color in (("failures", COLORS["official"]), ("late", COLORS["late"])):
            curve = curves[f"{name}_{kind}"]
            axes[place].plot(np.multiply(curve["steps"], 2), curve["mean"], color=color,
                             label="F (failures)" if name == "failures" else "L (late solves)")
        axes[place].axvline(2 * jobs.MAIN_STEP, color="#3d3d3d", linewidth=0.8, linestyle=":")
        axes[place].xaxis.set_major_locator(MaxNLocator(5))
        axes[place].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axes[place].set(xlabel="Layer passes", ylabel=label)
        axes[place].grid(alpha=0.3)
    axes[0].legend()
    caption = ("The mean of all puzzles of F and of L at each 64-step point. F is unsolved at "
               "step 2,048 (4,096 passes) by its selection. The dotted line is at 4,096 passes.")
    return figure, caption


def q1_rules_text(summaries):
    """Return the answers of the rules T1 to T14 of question 1."""
    rules = summaries[1]["rules"]
    progress = rules["T4_progress_after_4096_passes"]
    selection = rules["T5_change_from_late_step_to_main_step"]
    lines = [
        f"T1-T3, end type of F at step 2,048: **{rules['T1_T3_end_type_at_main_step']}**.",
        f"T4, progress after 4,096 passes: change of correct empty cells "
        f"{with_margin(progress['change'], sign=True)}, answer **{progress['answer']}**. Share of "
        "F solved at 16,384 passes: "
        f"{with_margin(progress['solved_at_16384_passes'], percent=True)}. Change of the "
        f"{progress['never_solved']:,} puzzles never solved: "
        f"{number(progress['change_of_never_solved'], sign=True)} (descriptive).",
        f"T5 (descriptive check of the selection), change from step T to step 2,048: "
        f"{with_margin(selection['change'], sign=True)}, answer {selection['answer']}.",
        f"Puzzles of CF with a different result in its base run and in J3: "
        f"{rules['cross_job_differences_of_the_failure_set']:,} (the third noise null).",
    ]
    rows = []
    for key in ("T6_T7_hint1", "T8_T9_hint_conf", "T10_T11_hint_low"):
        found = rules[f"{key}_releases_failures"]
        name = key.split("_", 2)[2]
        first = found["against_batch250"]
        rows.append((name, number(first["share"], percent=True),
                     *(with_margin(found[f"against_{null}"]["contrast"], percent=True, sign=True)
                       for null in ("batch250", "sym", "cross_job")),
                     f"**{yes_no(found['answer'])}**"))
    hints = table(("Hint", "Gained share", "Against batch250", "Against sym",
                   "Against the cross-job null", "Releases failures"), rows)
    placement = rules["T12_placement_matters"]
    lines_2 = [
        f"T12, placement matters (hint_conf - hint_low, solved share): "
        f"{with_margin(placement['difference'], percent=True, sign=True)}, answer "
        f"**{yes_no(placement['answer'])}**.",
    ]
    late = rules["late_set_losses_descriptive"]
    lines_2.append(
        "CL, lost share under hint1 against the nulls (descriptive): " + ", ".join(
            f"{name.replace('against_', '')} "
            f"{with_margin(value['contrast'], percent=True, sign=True)}"
            for name, value in late.items()
        ) + "."
    )
    return bullets(lines) + "\n\n" + hints + "\n\n" + bullets(lines_2)


def q1_probe_table(summaries):
    """Return the failure probe M1.6 and the answer of T13 and T14."""
    rules = summaries[1]["rules"]
    rows = []
    for step, found in rules["M1_6_failure_probe"].items():
        rows.append((
            f"{int(step):,}" + ("" if int(step) == jobs.MAIN_STEP else " (descriptive)"),
            f"{found['test_cells']:,} ({found['test_puzzles']:,})",
            number(found["probe_accuracy"], percent=True),
            number(found["runner_up_accuracy"], percent=True),
            number(found["clue_guess_accuracy"], percent=True),
            with_margin(found["probe_minus_runner_up"], percent=True, sign=True),
            with_margin(found["probe_minus_clue_guess"], percent=True, sign=True),
        ))
    header = ("Step", "Test cells (puzzles)", "Probe", "Runner-up", "Clue guess",
              "Probe - runner-up", "Probe - clue guess")
    answer = f"T13-T14 at step 2,048: **{rules['T13_T14_probe_at_main_step']}**."
    return table(header, rows) + "\n\n" + answer


# ---- Question 2 ----


def q2_curve_figure(summaries):
    """Return the solved share at each step of LONG and F1."""
    found = summaries[2]
    figure, (axes,) = new_figure("q2-solved", height=3.6)
    for name, label, color in (("long", "LONG", COLORS["official"]),
                               ("failures_one", "F1", COLORS["late"])):
        counts = np.array(found["solved_counts"][name])
        passes = 2 * np.arange(1, len(counts) + 1)
        axes.plot(passes, 100 * counts / found[name], color=color, label=label)
    axes.axvline(2 * jobs.MAIN_STEP, color="#3d3d3d", linewidth=0.8, linestyle=":")
    axes.set(xlabel="Layer passes", ylabel="Solved puzzles (%)", xscale="log")
    axes.grid(alpha=0.3)
    axes.legend()
    caption = (f"The solved share at each step. LONG has {found['long']:,} puzzles and F1 has "
               f"{found['failures_one']:,}, each with one puzzle on each grid. F1 is unsolved at "
               "4,096 passes (the dotted line) by its selection.")
    return figure, caption


def q2_block_figure(summaries):
    """Return the gain and loss rates of each 512-pass block."""
    found = summaries[2]
    figure, axes = new_figure("q2-blocks", columns=2)
    for name, label, color in (("long", "LONG", COLORS["official"]),
                               ("failures_one", "F1", COLORS["late"])):
        blocks = found[f"{name}_blocks"]
        ends = np.array(blocks["start_passes"]) + 512
        with np.errstate(invalid="ignore", divide="ignore"):
            gains = np.divide(blocks["gains"], blocks["at_risk"])
            losses = np.divide(blocks["losses"], blocks["solved_at_start"])
        axes[0].plot(ends, 100 * gains, marker=".", color=color, label=label)
        axes[1].plot(ends, 100 * losses, marker=".", color=color, label=label)
    axes[0].set(ylabel="Gain rate of the block (%)")
    axes[1].set(ylabel="Loss rate of the block (%)")
    for item in axes:
        item.set(xlabel="Layer passes at the block end", xscale="log")
        item.grid(alpha=0.3)
    axes[0].legend()
    caption = ("The rates of each block of 512 passes (M2.2). The gain rate is the share of the "
               "puzzles unsolved at the block start that are solved at its end. The loss rate is "
               "the share of the puzzles solved at the block start that are unsolved at its end.")
    return figure, caption


def q2_rules_text(summaries):
    """Return the answers of the rules T1 to T5 of question 2 and the groups."""
    found = summaries[2]
    rules = found["rules"]
    more = rules["T1_more_passes_add_solved_puzzles"]
    end = rules["T2_gains_continue_at_the_end"]
    shrink = rules["T3_gains_shrink"]
    stable = rules["T4_solved_answers_are_stable"]
    speed = rules["T5_speed_of_a_solve"]
    low, high = more["interval_of_gain_share"]
    lines = [
        f"T1, more passes add solved puzzles (LONG, 4,096 to 16,384 passes): {more['gains']:,} "
        f"gains and {more['losses']:,} losses. Share of gains [{number(low, percent=True)}, "
        f"{number(high, percent=True)}]. Answer **{more['answer']}**. Net change "
        f"{number(more['net_change_share'], percent=True, sign=True)} of LONG.",
        f"T2, gains continue at the end (F1, 12,288 to 16,384 passes): {end['gains']['events']:,} "
        f"of {end['gains']['tries']:,}, {with_margin(end['gains'], percent=True)}. Answer "
        f"**{end['answer']}**. Losses in the same window: {end['losses']:,}.",
        f"T3, gains shrink (block rate of passes 513-1,024 - block rate of passes 3,585-4,096): "
        f"{with_margin(shrink['difference'], percent=True, sign=True)}. Answer "
        f"**{yes_no(shrink['answer'])}**.",
        f"T4, solved answers are stable: regressions {stable['regressions']['events']:,} of "
        f"{stable['regressions']['tries']:,} ever solved, "
        f"{with_margin(stable['regressions'], percent=True)}. Answer **{stable['answer']}**. "
        "Losses that last (solved at a step, unsolved at 16,384 passes): "
        f"{with_margin(stable['lasting_losses'], percent=True)}.",
        f"T5, speed of a solve: {speed['with_d']:,} of "
        f"{speed['puzzles_first_solved_after_512_passes']:,} puzzles first solved after 512 passes "
        f"have a D. Median D in passes: {with_margin(speed['median_d_passes'], 0)}. Answer "
        f"**{speed['answer']}**.",
    ]
    names = {
        "first_solved_by_512_passes": "at 512 passes or before",
        "first_solved_513_to_4096_passes": "513 to 4,096 passes",
        "first_solved_4097_to_16384_passes": "4,097 to 16,384 passes",
        "never_solved": "never",
    }
    groups = table(
        ("First solved", "Puzzles", "Solved at 16,384 passes"),
        [(names[name], values["puzzles"], values["solved_at_16384_passes"])
         for name, values in found["m2_6_groups"].items()],
    )
    sources = table(
        ("Source group of LONG", "Puzzles", "Solved at 4,096 passes", "Solved at 16,384 passes"),
        [(name.replace("_", " "), values["puzzles"], values["solved_at_4096_passes"],
          values["solved_at_16384_passes"]) for name, values in found["source_groups"].items()],
    )
    return bullets(lines) + "\n\n" + groups + "\n\n" + sources


def q2_unsolved_figure(summaries):
    """Return the changes of the unsolved puzzles (M2.5, descriptive)."""
    found = summaries[2]["m2_5_unsolved"]
    figure, axes = new_figure("q2-unsolved", columns=3, width=11)
    names = (("answer_change_share", "Answer differs from 128 passes before (%)", 100),
             ("mean_confidence_empty", "Confidence of empty cells (%)", 100),
             ("mean_state_change_per_step", "State change per step (mean)", 1))
    for name, label, color in (("long", "LONG", COLORS["official"]),
                               ("failures_one", "F1", COLORS["late"])):
        values = found[name]
        for place, (key, title, scale) in enumerate(names):
            points = [(p, scale * v) for p, v in zip(values["passes"], values[key], strict=True)
                      if v is not None]
            if points:
                axes[place].plot(*zip(*points, strict=True), color=color, label=label)
            axes[place].set(xlabel="Layer passes", ylabel=title, xscale="log")
            axes[place].grid(alpha=0.3)
    axes[0].legend()
    caption = ("Descriptive. The puzzles that are unsolved at the end of each 128-pass interval. "
               "A point with fewer than 10 such puzzles is not shown.")
    return figure, caption


# ---- Question 3 ----


def q3_peer_figure(summaries):
    """Return the peer share of the empty cells at each statistics step."""
    table_values = summaries[3]["table"]
    figure, axes = new_figure("q3-peers", columns=2, rows=1)
    steps = table_values["official_main"]["steps"]
    for layer in range(2):
        for head in range(HEADS):
            values = np.array(table_values["official_main"]["peer_share"]["value"])
            untrained = np.array(table_values["untrained_probe_set"]["peer_share"]["value"])
            line = axes[layer].plot(steps, values[:, layer, head, 0], marker=".",
                                    label=f"head {head}")
            axes[layer].plot(steps, untrained[:, layer, head, 0], linestyle="--",
                             color=line[0].get_color(), alpha=0.5)
        axes[layer].axhline(0.25, color="#3d3d3d", linewidth=0.8, linestyle=":")
        axes[layer].set(title=f"Layer {layer + 1}", xlabel="Step", ylabel="Peer share",
                        xscale="log", ylim=(0, 1))
        axes[layer].grid(alpha=0.3)
    axes[0].legend()
    caption = ("The peer share of the reads of the empty cells, official model on S1 (solid) and "
               "untrained model on P4 (dashed). A uniform read gives 0.25 (dotted line).")
    return figure, caption



def q3_read_map_figure(summaries):
    """Return the mean read share of one empty cell on each cell of the grid, for each head."""
    found = summaries[3]["read_map_descriptive"]
    share = np.array(found["share"])
    peers = PEERS[found["cell"]]
    row, column = divmod(found["cell"], 9)
    figure, axes = new_figure("q3-read-map", columns=HEADS, rows=2, height=2.6)
    for layer in range(2):
        for head in range(HEADS):
            item = axes[layer * HEADS + head]
            image = item.imshow(share[layer, head].reshape(9, 9), cmap=SEQUENTIAL, vmin=0,
                                vmax=share.max())
            for line in (2.5, 5.5):
                item.axhline(line, color="#3d3d3d", linewidth=0.8)
                item.axvline(line, color="#3d3d3d", linewidth=0.8)
            item.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1, fill=False,
                                     edgecolor="#f47230", linewidth=2))
            peer_share = share[layer, head, peers].sum()
            item.set(xticks=[], yticks=[],
                     title=f"Layer {layer + 1}, head {head}: peers {peer_share:.2f}")
            item.title.set_fontsize(9)
    figure.colorbar(image, ax=list(axes), shrink=0.8, label="Share of the read weight")
    caption = (f"Where cell r{row + 1}c{column + 1} (orange square) reads at step {found['step']}. "
               "Each square is one cell of the grid. A darker cell gets a larger share of the "
               f"read weight. The mean uses the {found['readers'][0][0]:,} puzzles of P4 where "
               f"r{row + 1}c{column + 1} is empty. The lines show the boxes. A uniform read gives "
               "each cell 1/80 = 0.0125. The untrained model reads about uniformly.")
    return figure, caption

def q3_rules_table(summaries):
    """Return the answers of the peer-share rules T1 to T16."""
    rows = []
    for key, found in summaries[3]["rules"].items():
        if not key.startswith("step"):
            continue
        step, layer, head = key.split("_")
        rows.append((step.replace("step", ""), layer.replace("layer", ""),
                     head.replace("head", ""), with_margin(found["peer_share"], 3),
                     number(found["untrained_peer_share"], 3), f"**{found['answer']}**"))
    return table(("Step", "Layer", "Head", "Peer share", "Untrained", "Answer"), rows)


def causal_rows(rules, names):
    """Return the table rows of the causal rules.

    `names` has the triples (key of the rule, name, removed input). An empty removed input uses
    the text of the rule.
    """
    rows = []
    for key, name, removed in names:
        found = rules[key]
        rows.append((
            name,
            removed or found.get("removed_input", ""),
            found["lost"], found["gained"],
            number(found["net_loss_share"], percent=True, sign=True),
            with_margin(found["contrast_with_batch250"], percent=True, sign=True),
            with_margin(found["contrast_with_cross_job"], percent=True, sign=True),
            f"**{yes_no(found['needed'])}**",
        ))
    return rows


CAUSAL_HEADER = ("Condition", "Removed input", "Lost", "Gained", "Net loss",
                 "Net loss - batch250 turnover", "Net loss - cross-job turnover", "Needed")


def q3_conditions_table(summaries):
    """Return the causal conditions T17 to T24 on CM."""
    found = summaries[3]
    names = [(key, key.replace("condition_", ""), "") for key in found["rules"]
             if key.startswith("condition_")]
    rows = causal_rows(found["rules"], names)
    note = (f"CM base runs with a different result in J8 and J1: {found['cross_job_differences']:,}"
            ". A condition is needed if both contrasts have a lower margin above 0 and the net "
            "loss is 1% or more.")
    return table(CAUSAL_HEADER, rows) + "\n\n" + note


# ---- Question 4 ----


def q4_figure(summaries):
    """Return the probe and readout accuracy and the candidate AUC at each step."""
    steps_found = summaries[4]["steps"]
    steps = [int(step) for step in steps_found]
    figure, axes = new_figure("q4-probes", columns=2)
    for model in ("official", "untrained"):
        probe = [steps_found[str(s)][model]["probe_accuracy"] for s in steps]
        readout = [steps_found[str(s)][model]["readout_accuracy"] for s in steps]
        axes[0].plot(steps, np.multiply(probe, 100), marker=".", color=COLORS[model],
                     label=f"{model} probe")
        axes[0].plot(steps, np.multiply(readout, 100), marker=".", linestyle="--",
                     color=COLORS[model], label=f"{model} readout")
    for key, label, color in (("official_auc", "official", COLORS["official"]),
                              ("untrained_auc", "untrained", COLORS["untrained"]),
                              ("s0_auc", "s0 (official)", COLORS["s0"])):
        values = [steps_found[str(s)]["candidates"][key] for s in steps]
        axes[1].plot(steps, [v["value"] for v in values], marker=".", color=color, label=label)
        axes[1].fill_between(steps, [v["low"] for v in values], [v["high"] for v in values],
                             color=color, alpha=0.15)
    axes[0].set(ylabel="Accuracy on empty test cells (%)")
    axes[1].set(ylabel="Mean AUC of the candidate probes")
    for item in axes:
        item.set(xlabel="Step", xscale="log")
        item.grid(alpha=0.3)
        item.legend(fontsize=8)
    caption = ("Left: the solution probe and the model's readout on the same empty cells of part "
               "B. Right: the probes of the clue candidates, with the margin band.")
    return figure, caption


def q4_rules_text(summaries):
    """Return the steps where each answer of question 4 holds."""
    found = summaries[4]
    rules = found["rules"]
    steps = [int(step) for step in found["steps"]]
    answers = {}
    for step in steps:
        answers.setdefault(rules[f"T_step{step}_a"], []).append(f"{step:,}")
    holds = [f"{step:,}" for step in steps if rules[f"T_step{step}_b"]]
    rows = []
    for step in steps:
        values = found["steps"][str(step)]
        rows.append((f"{step:,}", with_margin(values["official"]["probe_minus_readout"],
                                              percent=True, sign=True),
                     rules[f"T_step{step}_a"],
                     with_margin(values["candidates"]["official_auc"], 3),
                     with_margin(values["candidates"]["official_minus_untrained"], 3, sign=True),
                     yes_no(rules[f"T_step{step}_b"])))
    lines = [f"{answer.capitalize()}: steps {', '.join(values)}." for answer, values in
             answers.items()]
    lines.append("The state holds the clue candidates: "
                 + (f"steps {', '.join(holds)}." if holds else "at no step."))
    flat = [f"{step:,}" for step in steps
            if len({found["steps"][str(step)]["candidates"]["official_auc"][key]
                    for key in ("low", "high")}) == 1]
    if flat:
        where = f"step{'s' if len(flat) > 1 else ''} {', '.join(flat)}"
        lines.append(f"At {where}, each test pair is in the right order in each resample. Thus the "
                     "bootstrap gives no margin, and T(s, b) uses the value.")
    header = ("Step", "Probe - readout", "T(s, a)", "Candidate AUC", "AUC - untrained", "T(s, b)")
    sizes = (f"Probe puzzles: {found['puzzles']:,} ({found['train_puzzles']:,} in part A for "
             f"training, {found['test_puzzles']:,} in part B for the test).")
    return sizes + "\n\n" + table(header, rows) + "\n\n" + bullets(lines)


# ---- Question 5 ----


def q5_activity_table(summaries):
    """Return the shares of x > 0 and y > 0 of the empty cells, and the rule T1."""
    found = summaries[5]["sparse_activity"]
    rows = []
    for name, values in found["shares"].items():
        steps = values["steps"]
        shares = values["active_share"]
        for step in (8, jobs.MAIN_STEP):
            place = steps.index(step)
            for layer in range(2):
                rows.append((name.replace("_", " "), f"{step:,}", layer + 1, *(
                    f"{number(shares['value'][place][layer][0][k], percent=True)} "
                    f"[{number(shares['low'][place][layer][0][k], percent=True)}, "
                    f"{number(shares['high'][place][layer][0][k], percent=True)}]"
                    for k in (0, 1))))
    text = table(("Set", "Step", "Layer", "x > 0", "y > 0"), rows)
    rule = found["rules"]["T1_sparse_against_the_untrained_model"]
    lines = [
        f"Step {int(step):,}: official y share {number(v['official_y_share'], percent=True)}, "
        f"untrained {number(v['untrained_y_share'], percent=True)}, official - untrained / 5 "
        f"{with_margin(v['official_minus_untrained_over_5'], percent=True, sign=True)}."
        for step, v in rule["steps"].items()
    ]
    lines.append(f"T1, sparse compared with the untrained model: **{yes_no(rule['answer'])}**. "
                 f"The paper gives {found['paper_value']}.")
    return text + "\n\n" + bullets(lines)


def q5_neuron_table(summaries):
    """Return the silent, rare and top neurons (M5.2)."""
    rows = []
    for name, values in summaries[5]["sparse_activity"]["neurons"].items():
        for key, found in values.items():
            rows.append((name.replace("_", " "), key.replace("_", " "), f"{found['neurons']:,}",
                         f"{found['silent']:,}", f"{found['rare']:,}",
                         number(found["top_1_percent_share"], percent=True),
                         number(found["top_10_percent_share"], percent=True)))
    header = ("Set", "Neurons", "Count", "Silent", "Rare", "Activity of the top 1%",
              "Activity of the top 10%")
    return table(header, rows)


Y_OFF_SETS = {"main": "CM (the first 3,000 of S1)", "new": "3,000 new puzzles"}
Y_OFF_CONDITIONS = {"base": "none", "silent_off": "silent", "rare_off": "silent and rare"}


def q5_y_off_text(summaries):
    """Return the exploratory test with the silent or rare y neurons off (module `y_off`)."""
    if "y_off" not in summaries:
        return "There is no file `y_off.json`. Make it with `make interpretability-y-off-summary`."
    found = summaries["y_off"]
    rows = []
    for name, values in found["sets"].items():
        for condition, label in Y_OFF_CONDITIONS.items():
            c = values[condition]
            changes = ("", "", "", "", "") if condition == "base" else (
                f"{c['lost']:,}", f"{c['gained']:,}", f"{c['puzzles_with_other_answers']:,}",
                f"{c['first_solve_earlier']:,}", f"{c['first_solve_later']:,}")
            rows.append((Y_OFF_SETS[name], label, f"{c['solved']:,} of {c['puzzles']:,}",
                         *changes))
    header = ("Set", "y neurons off", "Solved at step 2,048", "Lost", "Gained",
              "Puzzles with other answers", "First solve earlier", "First solve later")
    count, silent, rare = found["neurons_per_layer"], found["silent"], found["rare"]
    used = [count - r for r in rare]
    shares = summaries[5]["sparse_activity"]["shares"]["official_main"]
    used_share = {
        step: [number(shares["active_share"]["value"][shares["steps"].index(step)][layer][0][1]
                      * count / used[layer], percent=True) for layer in range(2)]
        for step in (8, jobs.MAIN_STEP)
    }
    lines = [
        f"Silent y neurons: {silent[0]:,} in layer 1 and {silent[1]:,} in layer 2. Silent or "
        f"rare: {rare[0]:,} and {rare[1]:,}. Silent in both layers: "
        f"{found['silent_in_both_layers']:,} of {count:,}.",
        f"Neurons in use (not rare): {used[0]:,} in layer 1 and {used[1]:,} in layer 2. On the "
        f"empty cells of S1, the mean share of them with y > 0 is {used_share[8][0]} and "
        f"{used_share[8][1]} at step 8, and {used_share[jobs.MAIN_STEP][0]} and "
        f"{used_share[jobs.MAIN_STEP][1]} at step 2,048.",
        f"This share is the y share of all neurons times {count:,} / (neurons in use). It also "
        "counts the few activations of the rare neurons. Thus it can be slightly too high.",
        "The columns on the first solve count only the puzzles that both runs solve at some step.",
    ]
    return table(header, rows) + "\n\n" + bullets(lines)


def q5_graph_text(summaries):
    """Return the graph part of question 5 (M5.3, T2 and T3) and the secondary graph."""
    found = summaries[5]["modular_graph"]
    baselines = found["random_baselines"]
    rows = []
    for kind in ("x", "y"):
        for head, values in enumerate(found["heads"][kind]):
            rows.append((kind, head, number(values["q"], 3), values["communities"],
                         f"{values['neurons_with_edges']:,}",
                         number(values["untrained_q"], 3),
                         f"{number(values['relabel']['mean'], 3)} ± "
                         f"{number(values['relabel']['sd'], 3)}",
                         number(values["relabel_p"], 4),
                         yes_no(values["modular_descriptive"])))
    header = ("Kind", "Head", "Q", "Communities", "Neurons with edges", "Untrained Q",
              "Relabel Q (mean ± SD)", "Relabel p", "Modular (descriptive)")
    lines = [
        f"Random baselines with {found['edges']:,} edges on {found['neurons_per_head']:,} neurons: "
        f"G(n, m) Q {number(baselines['gnm']['mean'], 3)} ± {number(baselines['gnm']['sd'], 3)}, "
        f"thresholded Gaussian product Q {number(baselines['product']['mean'], 3)} ± "
        f"{number(baselines['product']['sd'], 3)}. Their edges touch "
        f"{baselines['gnm']['neurons_with_edges_mean']:,.0f} and "
        f"{baselines['product']['neurons_with_edges_mean']:,.0f} neurons (mean).",
    ]
    for key, rule in found["rules"].items():
        lines.append(f"{key.split('_')[0]} ({key.split('_')[1]} graphs), a neuron-level part in "
                     f"at least 3 of the 4 heads: partial-conjunction p "
                     f"{number(rule['partial_conjunction_p'], 4)} at the level "
                     f"{number(rule['level'], 4)}. Answer **{yes_no(rule['answer'])}**.")
    secondary = summaries[5]["secondary_graph_descriptive"]
    lines.append("Secondary, descriptive (all 8,192 neurons, cosine form): " + "; ".join(
        f"{kind} Q {number(v['q'], 3)} with {v['communities']} communities, relabel Q "
        f"{number(v['relabel']['mean'], 3)} ± {number(v['relabel']['sd'], 3)}"
        for kind, v in secondary.items()) + ".")
    note = (f"The paper's form, {graph.EDGES_PER_HEAD:,} edges for each head graph, Louvain best "
            f"of {graph.LOUVAIN_SEEDS} seeds, {graph.RELABELS} relabel draws for each head. A "
            "neuron with no edge is a community of one neuron.")
    return table(header, rows) + "\n\n" + bullets(lines) + "\n\n" + note


def q5_synapse_text(summaries):
    """Return the synapse part of question 5 (M5.4 and T4)."""
    found = summaries[5]["synapses"]
    rows = []
    for model, values in found["models"].items():
        for key, result in values["results"].items():
            rows.append((model, key.replace("_layer", " layer ").replace("_", " "),
                         result["tested"], result["passed"], result["passed_with_normal_form_p"],
                         result["passed_and_selective"], result["distinct_synapses_passed"],
                         number(result["median_ratio"]), result["shuffle_passed"]))
    header = ("Model", "Concept kind, layer, x neurons", "Tested", "Passed",
              "Passed (normal-form p)", "Passed and selective", "Different synapses",
              "Median ratio", "Shuffle passed")
    tests = {model: values["tests"] for model, values in found["models"].items()}
    lines = [f"Tests of the {model} model: {count:,} (Bonferroni over all of them)."
             for model, count in tests.items()]
    for key, value in found["rules"].items():
        lines.append(f"{key.replace('_', ' ')}: **{yes_no(value)}**.")
    return table(header, rows) + "\n\n" + bullets(lines)


# ---- Question 6 ----


def layers_text(count):
    """Return the name of the condition with `count` layers in each step."""
    return f"{count} layer{'' if count == 1 else 's'} in each step"


def q6_layer_figure(summaries):
    """Return the solved share with 1 to 4 layers in each step."""
    curves = summaries[6]["layer_count_curves"]
    figure, (axes,) = new_figure("q6-layers", height=3.6)
    for name in sorted(curves):
        curve = curves[name]
        axes.plot(curve["passes"], np.multiply(curve["solved_share"], 100), marker=".",
                  label=layers_text(int(name[1:])))
    axes.set(xlabel="Layer passes", ylabel="Solved puzzles of CM (%)")
    axes.grid(alpha=0.3)
    axes.legend()
    caption = ("The model was trained with 2 layers in each step. Each point is a complete step. "
               "The last point of each curve is its end, at about 4,096 passes.")
    return figure, caption


def q6_rules_text(summaries):
    """Return the causal rules, the readout after layer 1 and the layer differences."""
    found = summaries[6]
    rules = found["rules"]
    names = [(f"T_layers_per_step_{k}", layers_text(k), layers_text(2)) for k in (1, 3, 4)]
    names += [(f"T_layer{layer}_head{head}_off", f"head {head} off in layer {layer}",
               f"the reads and writes of head {head} in layer {layer}")
              for layer in (1, 2) for head in range(HEADS)]
    causal = table(CAUSAL_HEADER, causal_rows(rules, names))
    rows = []
    for head in range(HEADS):
        result = rules[f"T_head{head}_layer1_against_layer2"]
        rows.append((head, with_margin(result["difference"], percent=True, sign=True),
                     with_margin(result["against_batch250"], percent=True, sign=True),
                     with_margin(result["against_cross_job"], percent=True, sign=True),
                     f"**{yes_no(result['answer'])}**"))
    heads = table(("Head", "Solved share: off in layer 1 - off in layer 2",
                   "Sign x difference - batch250 turnover",
                   "Sign x difference - cross-job turnover", "Different use"), rows)
    rows = []
    for key, result in rules.items():
        if "peer_share_layer1_minus_layer2" in key:
            step, head = key.split("_")[1:3]
            rows.append((step.replace("step", ""), head.replace("head", ""),
                         with_margin(result["difference"], 3, sign=True),
                         f"**{yes_no(result['answer'])}**"))
    peers = table(("Step", "Head", "Peer share: layer 1 - layer 2", "Outside -0.10 to +0.10"),
                  rows)
    lens = found["readout_after_layer_1"]
    rows = []
    for place, step in enumerate(lens["steps"]):
        rows.append((f"{step:,}", *(
            f"{number(lens['shares']['value'][place][k], percent=True)} "
            f"[{number(lens['shares']['low'][place][k], percent=True)}, "
            f"{number(lens['shares']['high'][place][k], percent=True)}]" for k in range(3))))
    readout = table(("Step", "Right after layer 1", "Same as the step answer",
                     "Right after the step"), rows)
    different = yes_no(found["layers_do_different_jobs"])
    lines = [f"Layers do different jobs (any of T12-T23): **{different}**."]
    if "layer_count_answer" in found:
        lines.append(f"Layers per step: **{found['layer_count_answer']}**.")
    note = f"CM base runs with a different result in J8 and J1: {found['cross_job_differences']:,}."
    return "\n\n".join((causal, note, heads, peers, "Readout after layer 1 (descriptive), empty "
                        "cells of S1:", readout, bullets(lines)))
