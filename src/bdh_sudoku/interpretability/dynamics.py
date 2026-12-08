"""The answers over the steps: questions 1 and 2 of the study (plan sections 3.1 and 3.2).

The functions with arrays do the measurements. The functions `question_1` and `question_2` load the
traces of the jobs, do the measurements and apply the answer rules. They return summaries over sets
of puzzles only.
"""

import numpy as np

from bdh_sudoku.interpretability import jobs, samples, stats, trace

WINDOW_PERIODS = range(2, 33)  # The periods of a cycle.
WRONG_LIMIT = 10  # A solve starts after the last step with this many wrong empty cells or more.
TESTS_1 = 14
TESTS_2 = 5
SMALLEST_GROUP = 10  # A public mean of a group of puzzles needs this many puzzles or more.


# ---- Measurements on arrays ----


def answer_ids(answers):
    """Return a number for each answer grid (steps, n, 81). Equal grids get one number."""
    steps, count = answers.shape[:2]
    ids = np.empty((steps, count), dtype=np.int64)
    for puzzle in range(count):
        _, ids[:, puzzle] = np.unique(answers[:, puzzle], axis=0, return_inverse=True)
    return ids


def end_types(answers):
    """Return the end type (0 fixed, 1 cycle, 2 wander) and the final run of each puzzle.

    `answers` (steps, n, 81) has the answers of a window of steps. Fixed: one answer grid in the
    window. Cycle: two or more grids, and a period p in 2 to 32 with answer(t) = answer(t - p) for
    each t of the window. Wander: neither. The final run is the number of steps at the end of the
    window with the same answer grid.
    """
    ids = answer_ids(answers)
    distinct = np.array([len(np.unique(column)) for column in ids.T])
    cycle = np.zeros(ids.shape[1], dtype=bool)
    for period in WINDOW_PERIODS:
        if period < len(ids):
            cycle |= (ids[period:] == ids[:-period]).all(axis=0)
    kinds = np.where(distinct == 1, 0, np.where(cycle, 1, 2))
    same = ids == ids[-1]
    final_run = np.where(same.all(axis=0), len(ids), np.argmin(same[::-1], axis=0))
    return kinds, final_run


def moves(answers, clues, solutions):
    """Return the moves of each puzzle in a window of answers (steps, n, 81).

    A move is an empty cell whose answer changes from one step to the next. The values: the moves
    per step, the moves from a right answer, the moves to a right answer (sums over the window),
    and the net gain of right cells per step.
    """
    empty = clues == 0
    before, after = answers[:-1], answers[1:]
    moved = (before != after) & empty
    from_right = (moved & (before == solutions)).sum(axis=(0, 2))
    to_right = (moved & (after == solutions)).sum(axis=(0, 2))
    transitions = len(answers) - 1
    return {
        "moves": moved.sum(axis=(0, 2)),
        "from_right": from_right,
        "to_right": to_right,
        "transitions": transitions,
        "net_gain_per_step": (to_right - from_right) / transitions,
    }


def first_solved(correct):
    """Return the first solved step of each puzzle (from 1), or 0."""
    return samples.first_solved(correct)


def regressions(correct):
    """Return True for each puzzle that is solved at a step and unsolved at a later step."""
    solved = correct == 81
    ever = np.maximum.accumulate(solved, axis=0)
    return (ever & ~solved).any(axis=0)


def block_rates(correct, block):
    """Return the gains, the losses and the numbers at risk of each block of steps.

    For a block from step s to step s + block, a gain is a puzzle unsolved at s and solved at
    s + block. A loss is the reverse. Step 0 is the start, with no puzzle solved.
    """
    solved = np.vstack([np.zeros((1, correct.shape[1]), dtype=bool), correct == 81])
    starts = np.arange(0, len(correct) - block + 1, block)
    first, last = solved[starts], solved[starts + block]
    return {
        "start_steps": starts,
        "gains": first < last,
        "losses": first > last,
        "unsolved_at_start": ~first,
        "solved_at_start": first,
    }


def solve_speed(correct_empty, empty_counts, first, start_after):
    """Return D and the puzzles with D (plan M2.4), for puzzles first solved after `start_after`.

    D = 2 x (first solved step - the last step before it with 10 or more wrong empty cells), in
    passes. Puzzles with no such step have no D.
    """
    steps, count = correct_empty.shape
    wrong = empty_counts[None, :] - correct_empty.astype(np.int64)
    many = wrong >= WRONG_LIMIT
    late = first > start_after
    d = np.full(count, np.nan)
    for puzzle in np.flatnonzero(late):
        before = np.flatnonzero(many[: first[puzzle] - 1, puzzle])
        if len(before):
            d[puzzle] = 2 * (first[puzzle] - (before[-1] + 1))
    return d, late


# ---- Rules ----


def group_mean(values, mask):
    """Return the mean of the values of a group, or None for a group too small to publish."""
    return float(np.mean(values[mask])) if mask.sum() >= SMALLEST_GROUP else None


def summary(value, low, high):
    return {"value": float(value), "low": float(low), "high": float(high)}


def ratio_summary(numerators, denominators, grids, tests, seed):
    """Return the ratio of sums with its grid bootstrap margin for each column."""
    draws = stats.ratio_draws(numerators, denominators, grids, seed)
    low, high = stats.interval(draws, tests)
    value = stats.ratio(numerators, denominators)
    if np.ndim(value) == 0:
        return summary(value, low, high)
    return [summary(*values) for values in zip(value, low, high, strict=True)]


def exact_margin(found, units, grids, tests):
    """Return the summary `found` of a share, with an exact margin if the share is 0 or 1.

    At a share of 0 or 1, each grid resample gives the same share. Thus the bootstrap gives no
    margin. Then the margin is the Clopper-Pearson interval with each grid as one try. This margin
    is wider than a margin with each puzzle as one try.
    """
    if found["value"] not in (0.0, 1.0):
        return found
    tries = len(np.unique(grids[np.asarray(units) > 0]))
    low, high = stats.clopper_pearson(int(found["value"]) * tries, tries, tests)
    return found | {"low": low, "high": high, "exact_margin_grids": tries}


def clopper_summary(events, tries, tests):
    low, high = stats.clopper_pearson(int(events), int(tries), tests)
    return {"events": int(events), "tries": int(tries), "value": events / tries if tries else None,
            "low": low, "high": high}


def progress_answer(low, high, margin=1.0):
    """Return the answer of a progress rule: a change of correct empty cells with its margin."""
    if low > margin:
        return "progress"
    if -margin <= low and high <= margin:
        return "no progress"
    if high < -margin:
        return "loss"
    return "unclear"


def band_answer(low, high, small, large, names):
    """Return the answer of a rule with two limits (plan 3.2 T5 and 3.3).

    `names` has the answers for: whole margin at or below `small`, whole margin at or above `large`,
    whole margin between them, else.
    """
    if high <= small:
        return names[0]
    if low >= large:
        return names[1]
    if small <= low and high <= large:
        return names[2]
    return names[3]


# ---- The traces of the jobs ----


class Condition:
    """The saved trace of one condition of a job, with its puzzles."""

    def __init__(self, job, name):
        self.path = jobs.folder() / job / name
        record = jobs.json.loads((self.path / "job.json").read_text())
        self.answer_steps = list(record["spec"]["answer_steps"])
        with np.load(self.path / "puzzles.npz") as puzzles:
            self.rows, self.clues = puzzles["rows"], puzzles["clues"]
            self.solutions, self.groups = puzzles["solutions"], puzzles["groups"]
        self.cache = {}

    def __getitem__(self, name):
        if name not in self.cache:
            self.cache[name] = trace.load(self.path, name)
        return self.cache[name]

    def at(self, name, steps):
        """Return a value of the answer steps (answers, runners_up, log_confidences) at steps."""
        places = [self.answer_steps.index(step) for step in steps]
        return self[name][places]

    def solved(self, step):
        return self["correct"][step - 1] == 81


TYPE_NAMES = ("fixed", "cycle", "wander")


def window_values(condition, end, keep):
    """Return the values of M1.1 to M1.5 for each puzzle of `keep` in the window that ends at `end`.

    `ratios` has pairs (numerators, denominators). Each measure is the ratio of the sums. The end
    types (M1.1) and the final run use only the puzzles that are unsolved at `end`.
    """
    steps = jobs.window(end)
    answers = condition.at("answers", steps)[:, keep]
    clues, solutions = condition.clues[keep], condition.solutions[keep]
    unsolved = ~condition.solved(end)[keep]
    kinds, final_run = end_types(answers[:, unsolved])
    types = np.zeros((len(clues), 3))
    types[unsolved] = np.stack([kinds == k for k in range(3)], axis=1)
    ones = np.ones(len(clues))
    moved = moves(answers, clues, solutions)
    empty = clues == 0
    last = answers[-1]
    right = (last == solutions) & empty
    wrong = (last != solutions) & empty
    log_confidence = condition.at("log_confidences", [end])[0][keep]
    confidence = np.exp(log_confidence.astype(np.float64))
    conflicts = condition["conflicts"][np.array(steps) - 1][:, keep].mean(axis=0)
    cells = right | wrong
    puzzles = np.repeat(np.arange(len(clues)), 81).reshape(len(clues), 81)
    ratios = {f"end_type_{name}": (types[:, k], unsolved.astype(float))
              for k, name in enumerate(TYPE_NAMES)}
    ratios |= {
        "correct_empty_at_end": (right.sum(1).astype(float), ones),
        "moves_per_step": (moved["moves"] / moved["transitions"], ones),
        "moves_from_right_share": (moved["from_right"].astype(float), moved["moves"]),
        "moves_to_right_share": (moved["to_right"].astype(float), moved["moves"]),
        "net_gain_per_step": (moved["net_gain_per_step"], ones),
        "conflicts_mean": (conflicts, ones),
        "confidence_right_empty": ((confidence * right).sum(1), right.sum(1)),
        "confidence_wrong_empty": ((confidence * wrong).sum(1), wrong.sum(1)),
    }
    return {
        "steps": steps,
        "unsolved": unsolved,
        "ratios": ratios,
        "final_run": final_run.astype(float),
        "wrong_empty": wrong.sum(axis=1).astype(float),
        # The AUC of (- log confidence) for wrong against right empty cells.
        "auc": (-log_confidence[cells], wrong[cells], puzzles[cells]),
    }


def window_measures(condition, end, keep, tests, seed, grids):
    """Return the measurements M1.1 to M1.5 in the window that ends at `end`.

    `keep` selects the puzzles. The end types and the final run use only the puzzles of `keep`
    that are unsolved at `end`. With fewer than SMALLEST_GROUP of them, they are None.
    """
    found = window_values(condition, end, keep)
    grids = grids[keep]
    unsolved = found["unsolved"]
    small = unsolved.sum() < SMALLEST_GROUP
    out = {
        "puzzles": int(keep.sum()),
        "window": [found["steps"][0], found["steps"][-1]],
        "end_type_puzzles": int(unsolved.sum()),
    }
    for name, (numerators, denominators) in found["ratios"].items():
        skip = small and name.startswith("end_type")
        out[name] = None if skip else ratio_summary(numerators, denominators, grids, tests, seed)
        if out[name] is not None and name.startswith("end_type"):
            out[name] = exact_margin(out[name], denominators, grids, tests)
    out["final_run_median"] = None if small else median_summary(
        found["final_run"], grids[unsolved], tests, seed
    )
    out["wrong_empty_median"] = median_summary(found["wrong_empty"], grids, tests, seed)
    scores, labels, puzzles = found["auc"]
    value = stats.auc(scores, labels)
    draws = stats.auc_draws(scores, labels, puzzles, grids, seed)
    out["auc_low_confidence_for_wrong"] = summary(
        value, *stats.normal_interval(value, draws, tests)
    )
    return out


def median_summary(values, grids, tests, seed, all_grids=None):
    draws = stats.weighted_median_draws(values, grids, seed, all_grids=all_grids)
    return summary(stats.weighted_median(values), *stats.interval(draws, tests))


def difference(first, second, first_grids, second_grids, tests, seed):
    """Return first - second for the measures of `window_values`, with one grid index for both.

    A grid in both sets gets the same weight in each resample (plan section 4).
    """
    grids = np.concatenate([first_grids, second_grids])
    out = {}
    for name in first["ratios"]:
        (n1, d1), (n2, d2) = first["ratios"][name], second["ratios"][name]
        zeros1, zeros2 = np.zeros(len(n1)), np.zeros(len(n2))
        numerators = np.stack([np.r_[n1, zeros2], np.r_[zeros1, n2]], axis=1)
        denominators = np.stack([np.r_[d1, zeros2], np.r_[zeros1, d2]], axis=1)
        draws = stats.ratio_draws(numerators, denominators, grids, seed)
        low, high = stats.interval(draws[:, 0] - draws[:, 1], tests)
        values = stats.ratio(numerators, denominators)
        out[name] = summary(values[0] - values[1], low, high)
        if name.startswith("end_type") and set(values) <= {0.0, 1.0}:
            # Both shares are 0 or 1, so the bootstrap gives no margin. Use the exact margins.
            one = exact_margin(summary(values[0], 0, 0), d1, first_grids, tests)
            two = exact_margin(summary(values[1], 0, 0), d2, second_grids, tests)
            out[name] |= {"low": one["low"] - two["high"], "high": one["high"] - two["low"]}
    for name, first_grids_of, second_grids_of in (
        ("final_run_median", first_grids[first["unsolved"]], second_grids[second["unsolved"]]),
        ("wrong_empty_median", first_grids, second_grids),
    ):
        key = "final_run" if name == "final_run_median" else "wrong_empty"
        draws = [stats.weighted_median_draws(found[key], g, seed, all_grids=grids)
                 for found, g in ((first, first_grids_of), (second, second_grids_of))]
        value = stats.weighted_median(first[key]) - stats.weighted_median(second[key])
        out[name] = summary(value, *stats.interval(draws[0] - draws[1], tests))
    values, draws = [], []
    for found, g in ((first, first_grids), (second, second_grids)):
        scores, labels, puzzles = found["auc"]
        values.append(stats.auc(scores, labels))
        draws.append(stats.auc_draws(scores, labels, puzzles, g, seed, all_grids=grids))
    value = values[0] - values[1]
    out["auc_low_confidence_for_wrong"] = summary(
        value, *stats.normal_interval(value, draws[0] - draws[1], tests)
    )
    return out


def curve(values, every_steps):
    """Return the mean of a value (steps, n) at each multiple of `every_steps`, from step 1."""
    steps = np.arange(every_steps, len(values) + 1, every_steps)
    return {"steps": steps.tolist(), "mean": values[steps - 1].mean(axis=1).round(4).tolist()}


def causal_contrast(changed, null, grids, tests, seed):
    """Return the share of `changed` and of `null` (per puzzle, 0 to 1) and their contrast.

    The contrast is computed inside each grid resample. Its lower margin above 0 shows an effect
    larger than the noise null.
    """
    numerators = np.stack([changed, null], axis=1).astype(float)
    draws = stats.ratio_draws(numerators, np.ones_like(numerators), grids, seed)
    values = stats.ratio(numerators, np.ones_like(numerators))
    contrast = draws[:, 0] - draws[:, 1]
    low, high = stats.interval(contrast, tests)
    return {
        "share": float(values[0]),
        "null_share": float(values[1]),
        "contrast": summary(values[0] - values[1], low, high),
    }


def cross_job_turnover(job, name, reference_job, reference_name):
    """Return True for each puzzle of a base run with a different solved state at step 2,048.

    The reference run has the same puzzles in a different job. Plan section 2: if a puzzle has a
    different state, this turnover is a third noise null. Each causal decision on the set must
    also clear it.
    """
    base, reference = Condition(job, name), Condition(reference_job, reference_name)
    order = np.argsort(reference.rows)
    places = order[np.searchsorted(reference.rows, base.rows, sorter=order)]
    if not np.array_equal(reference.rows[places], base.rows):
        raise ValueError(f"The reference run does not have all puzzles of {job}/{name}.")
    return base.solved(jobs.MAIN_STEP) != reference.solved(jobs.MAIN_STEP)[places]


def question_1(grids_of, probe=None):
    """Return the summary of question 1. `grids_of` gives the grid number of rows.

    `probe` has the result of the failure probe (M1.6, T13 and T14) from `probes`.
    """
    seed, tests = samples.SEEDS["bootstrap"], TESTS_1
    late_step = jobs.late_step()
    failures, late = Condition("J4", "official"), Condition("J5", "official")
    f_grids, l_grids = grids_of(failures.rows), grids_of(late.rows)
    out = {"late_step": late_step, "failures": len(failures.rows), "late": len(late.rows)}
    # At step T, only the puzzles that are unsolved at T in their own traces.
    keep_f = ~failures.solved(late_step)
    keep_l = ~late.solved(late_step)
    out["at_late_step"] = {
        "excluded_failures": int((~keep_f).sum()),
        "excluded_late": int((~keep_l).sum()),
        "failures": window_measures(failures, late_step, keep_f, tests, seed, f_grids),
        "late": window_measures(late, late_step, keep_l, tests, seed, l_grids),
        # F - L, descriptive. One grid index for F and L together (plan section 4).
        "failures_minus_late": difference(
            window_values(failures, late_step, keep_f), window_values(late, late_step, keep_l),
            f_grids[keep_f], l_grids[keep_l], tests, seed,
        ),
    }
    # At the later steps, all of F. The end types use the puzzles unsolved at the window end.
    every_f = np.ones(len(failures.rows), dtype=bool)
    unsolved = {step: ~failures.solved(step) for step in (jobs.MAIN_STEP, jobs.LONG_STEP)}
    out["at_main_step"] = window_measures(failures, jobs.MAIN_STEP, every_f, tests, seed, f_grids)
    out["at_long_step"] = window_measures(failures, jobs.LONG_STEP, every_f, tests, seed, f_grids)
    # Descriptive: only the puzzles of F that are unsolved at the long step.
    out["at_long_step_unsolved"] = window_measures(
        failures, jobs.LONG_STEP, unsolved[jobs.LONG_STEP], tests, seed, f_grids
    )
    out["unsolved_at_main_step_in_j4"] = int(unsolved[jobs.MAIN_STEP].sum())
    correct_empty = failures["correct_empty"].astype(float)
    out["curves"] = {
        "failures_correct_empty": curve(correct_empty, 64),
        "failures_conflicts": curve(failures["conflicts"].astype(float), 64),
        "late_correct_empty": curve(late["correct_empty"].astype(float), 64),
        "late_conflicts": curve(late["conflicts"].astype(float), 64),
    }
    ones = np.ones(len(failures.rows))
    change_long = correct_empty[jobs.LONG_STEP - 1] - correct_empty[jobs.MAIN_STEP - 1]
    change_late = correct_empty[jobs.MAIN_STEP - 1] - correct_empty[late_step - 1]
    progress = ratio_summary(change_long, ones, f_grids, tests, seed)
    selection = ratio_summary(change_late, ones, f_grids, tests, seed)
    never = ~(failures["correct"] == 81).any(axis=0)
    types = {name: out["at_main_step"][f"end_type_{name}"] for name in TYPE_NAMES}
    # T1 to T3: an end type with a lower margin of 50% or more. Only one type can have it.
    common = [name for name in TYPE_NAMES if types[name] and types[name]["low"] >= 0.5]
    rules = {"T1_T3_end_type_at_main_step": common[0] if common else "mixed"}
    rules["T4_progress_after_4096_passes"] = {
        "change": progress,
        "answer": progress_answer(progress["low"], progress["high"]),
        "solved_at_16384_passes": ratio_summary(
            failures.solved(jobs.LONG_STEP).astype(float), ones, f_grids, tests, seed
        ),
        "never_solved": int(never.sum()),
        "change_of_never_solved": group_mean(change_long, never),
    }
    rules["T5_change_from_late_step_to_main_step"] = {
        "change": selection,
        "answer": progress_answer(selection["low"], selection["high"]),
    }
    rules.update(hint_rules(grids_of, tests, seed))
    if probe is not None:
        rules.update(probe)
    out["rules"] = rules
    return out


def hint_rules(grids_of, tests, seed):
    """Return the rules T6 to T12 of question 1 and the losses of the late set (plan M1.7)."""
    out = {}
    end = jobs.MAIN_STEP

    def solved(name):
        condition = Condition("J7", name)
        answers = condition.at("answers", [end])[0]
        return (answers == condition.solutions).all(axis=-1)

    base = solved("CF_base")
    grids = grids_of(Condition("J7", "CF_base").rows)
    nulls = {name: solved(f"CF_{name}") & ~base for name in ("batch250", "sym")}
    nulls["cross_job"] = cross_job_turnover("J7", "CF_base", "J3", "official")
    out["cross_job_differences_of_the_failure_set"] = int(nulls["cross_job"].sum())
    gains = {
        "hint1": np.mean([solved(f"CF_hint1_{k}") & ~base for k in (1, 2, 3)], axis=0),
        "hint_conf": solved("CF_hint_conf") & ~base,
        "hint_low": solved("CF_hint_low") & ~base,
    }
    for number, (name, gained) in zip((6, 8, 10), gains.items(), strict=True):
        result = {f"against_{null_name}": causal_contrast(gained, null, grids, tests, seed)
                  for null_name, null in nulls.items()}
        result["answer"] = all(r["contrast"]["low"] > 0 for r in result.values())
        out[f"T{number}_T{number + 1}_{name}_releases_failures"] = result
    placement = causal_contrast(
        solved("CF_hint_conf"), solved("CF_hint_low"), grids, tests, seed
    )["contrast"]
    out["T12_placement_matters"] = {
        "difference": placement,
        "answer": bool(placement["low"] > 0 or placement["high"] < 0),
    }
    late_base = solved("CL_base")
    late_grids = grids_of(Condition("J7", "CL_base").rows)
    lost = late_base & ~solved("CL_hint1_1")
    late_nulls = {name: late_base != solved(f"CL_{name}") for name in ("batch250", "sym")}
    late_nulls["cross_job"] = cross_job_turnover("J7", "CL_base", "J3", "official")
    out["late_set_losses_descriptive"] = {
        f"against_{name}": causal_contrast(lost, null, late_grids, tests, seed)
        for name, null in late_nulls.items()
    }
    return out


def unsolved_changes(condition, columns):
    """Return M2.5 for the puzzles of `columns`, for each 128-pass interval.

    The values use the puzzles that are unsolved at the end of the interval: the share whose answer
    at the end of the interval is different from the answer at its start, the mean confidence of
    the empty cells at its end, and the mean state change of one step in the interval. A group
    with fewer than SMALLEST_GROUP puzzles gets None.
    """
    steps = np.arange(64, jobs.LONG_STEP + 1, 64)
    answers = condition.at("answers", steps)[:, columns]
    changed = (answers[1:] != answers[:-1]).any(axis=-1).astype(float)
    unsolved = condition["correct"][steps[1:] - 1][:, columns] < 81
    empty = (condition.clues[columns] == 0).astype(float)
    confidence = np.exp(condition.at("log_confidences", steps[1:])[:, columns].astype(np.float64))
    confidence = (confidence * empty).sum(axis=-1) / empty.sum(axis=-1)
    state = condition["state_change"][steps[0] : steps[-1], columns].astype(np.float64)
    state = state.reshape(len(steps) - 1, 64, -1).mean(axis=1)
    return {
        "passes": (2 * steps[1:]).tolist(),
        "unsolved": unsolved.sum(axis=1).tolist(),
        "answer_change_share": [group_mean(c, u) for c, u in zip(changed, unsolved, strict=True)],
        "mean_confidence_empty": [
            group_mean(c, u) for c, u in zip(confidence, unsolved, strict=True)
        ],
        "mean_state_change_per_step": [
            group_mean(c, u) for c, u in zip(state, unsolved, strict=True)
        ],
    }


def question_2(grids_of):
    """Return the summary of question 2."""
    seed, tests = samples.SEEDS["bootstrap"], TESTS_2
    long = Condition("J6", "official")
    failures = Condition("J4", "official")
    one = samples.load(jobs.samples_folder(), "failures_one")
    f1 = np.isin(failures.rows, one)
    grids = grids_of(long.rows)
    correct = long["correct"]
    f1_correct = failures["correct"][:, f1]
    out = {"long": len(long.rows), "failures_one": int(f1.sum())}
    # M2.1: the solved count at each step, from step 1.
    out["solved_counts"] = {
        "long": (correct == 81).sum(axis=1).tolist(),
        "failures_one": (f1_correct == 81).sum(axis=1).tolist(),
    }
    for name, values in (("long", correct), ("failures_one", f1_correct)):
        blocks = block_rates(values, 256)
        gains, at_risk = blocks["gains"].sum(axis=1), blocks["unsolved_at_start"].sum(axis=1)
        losses, solved_start = blocks["losses"].sum(axis=1), blocks["solved_at_start"].sum(axis=1)
        out[f"{name}_blocks"] = {
            "start_passes": (2 * blocks["start_steps"]).tolist(),
            "gains": gains.tolist(), "at_risk": at_risk.tolist(),
            "losses": losses.tolist(), "solved_at_start": solved_start.tolist(),
        }
        ever = (values == 81).any(axis=0)
        out[f"{name}_regressions"] = clopper_summary(regressions(values).sum(), ever.sum(), tests)
    # M2.5: answer changes, confidence and state change of the unsolved puzzles.
    out["m2_5_unsolved"] = {
        "long": unsolved_changes(long, np.ones(len(long.rows), dtype=bool)),
        "failures_one": unsolved_changes(failures, f1),
    }
    first = first_solved(correct)
    final = correct[-1] == 81
    groups = {
        "first_solved_by_512_passes": (first >= 1) & (first <= 256),
        "first_solved_513_to_4096_passes": (first > 256) & (first <= 2_048),
        "first_solved_4097_to_16384_passes": first > 2_048,
        "never_solved": first == 0,
    }
    # The source groups of LONG (samples.group_of).
    out["source_groups"] = {
        name: {
            "puzzles": int((long.groups == number).sum()),
            "solved_at_4096_passes": int((long.solved(jobs.MAIN_STEP) & (long.groups == number))
                                         .sum()),
            "solved_at_16384_passes": int((final & (long.groups == number)).sum()),
        }
        for number, name in enumerate(("forum_hardest", "01_file1", "other_sources"))
    }
    out["m2_6_groups"] = {
        name: {"puzzles": int(mask.sum()), "solved_at_16384_passes": int((mask & final).sum())}
        for name, mask in groups.items()
    }
    # T1: exact McNemar test of the gains and losses from 4,096 to 16,384 passes.
    at_main, at_long = long.solved(jobs.MAIN_STEP), long.solved(jobs.LONG_STEP)
    g, l = int((at_long & ~at_main).sum()), int((at_main & ~at_long).sum())
    low, high = stats.mcnemar(g, l, tests)
    answer = "more" if low > 0.5 else "fewer" if high < 0.5 else "no clear change"
    rules = {
        "T1_more_passes_add_solved_puzzles": {
            "gains": g, "losses": l, "interval_of_gain_share": [low, high], "answer": answer,
            "net_change_share": (g - l) / len(at_main),
            "unsolved_at_4096_passes": int((~at_main).sum()),
            "solved_at_4096_passes": int(at_main.sum()),
        }
    }
    # T2: gains at the end on the failures with one puzzle on each grid.
    start = f1_correct[6_144 - 1] < 81
    end = f1_correct[-1] == 81
    gains_end = clopper_summary((start & end).sum(), start.sum(), tests)
    answer = ("continue" if gains_end["low"] >= 0.005 else
              "almost stop" if gains_end["high"] < 0.005 else "unclear")
    rules["T2_gains_continue_at_the_end"] = {
        "gains": gains_end, "answer": answer,
        "losses": int((~start & ~end).sum()),
    }
    # T3: the block rates of passes 513-1,024 and 3,585-4,096 in each resample.
    blocks = block_rates(correct, 256)
    places = [list(blocks["start_steps"]).index(s) for s in (256, 1_792)]
    numerators = np.stack([blocks["gains"][p] for p in places], axis=1).astype(float)
    denominators = np.stack([blocks["unsolved_at_start"][p] for p in places], axis=1).astype(float)
    draws = stats.ratio_draws(numerators, denominators, grids, seed)
    low, high = stats.interval(draws[:, 0] - draws[:, 1], tests)
    rates = stats.ratio(numerators, denominators)
    rules["T3_gains_shrink"] = {
        "early_rate": float(rates[0]), "late_rate": float(rates[1]),
        "difference": summary(rates[0] - rates[1], low, high), "answer": bool(low > 0),
    }
    # T4: the regressions of the long set.
    found = out["long_regressions"]
    answer = ("stable" if found["high"] < 0.005 else
              "not stable" if found["low"] >= 0.005 else "unclear")
    ever = (correct == 81).any(axis=0)
    rules["T4_solved_answers_are_stable"] = {
        "regressions": found, "answer": answer,
        "lasting_losses": clopper_summary((ever & ~final).sum(), ever.sum(), tests),
    }
    # T5: the speed of a solve.
    empty_counts = (long.clues == 0).sum(axis=1)
    d, late = solve_speed(long["correct_empty"], empty_counts, first, 256)
    has = ~np.isnan(d)
    median = None
    if has.sum() >= SMALLEST_GROUP:
        median = median_summary(d[has], grids[has], tests, seed)
    names = ("sudden", "gradual", "between", "unclear")
    rules["T5_speed_of_a_solve"] = {
        "puzzles_first_solved_after_512_passes": int(late.sum()),
        "with_d": int(has.sum()),
        "median_d_passes": median,
        "answer": band_answer(median["low"], median["high"], 64, 256, names) if median else None,
    }
    out["rules"] = rules
    return out
