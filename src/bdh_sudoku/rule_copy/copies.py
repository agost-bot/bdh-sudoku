"""Baselines, rule-based copies and rule features for next-step prediction.

Every predictor takes the puzzle clues `(n, 81)`, the model's current answer grid `(n, 81)` and
the model's current digit confidences `(n, 81, 9)` at step `t`, and predicts the next answer grid
`(n, 81)` with digits in `1..9`.

All operations are vectorized in NumPy and preserve Sudoku cell and digit symmetries.
"""

import numpy as np

from bdh_sudoku.grid import UNITS, UNITS_OF_CELL
from bdh_sudoku.interpretability.layers import PEER_MASK, PEERS

DIGITS = 9
CONF_FLOOR = 1e-7

# Fixed pre-registered weights of the soft copy (docs/rule_copy_plan.md section 5).
SOFT_WEIGHTS = {
    "clue_conflict": -10.0,
    "empty_peer_conf_sum": -1.0,
    "naked_single": 2.0,
    "hidden_single": 2.0,
}

# The 12 digit-symmetric features for each (cell, digit) pair (docs/rule_copy_plan.md section 5).
FEATURE_NAMES = (
    "conf",
    "log_conf",
    "conf_gap",
    "is_current",
    "is_second",
    "clue_conflict",
    "peer_answer_conflicts",
    "empty_peer_conf_sum",
    "empty_peer_conf_max",
    "is_naked_single",
    "is_hidden_single",
    "unit_other_max_conf",
)

# For each cell c and each of its 3 units j, the position of cell c inside UNITS[UNITS_OF_CELL[c, j]].
_CELL_UNIT_POS = np.array(
    [[int(np.flatnonzero(UNITS[u] == cell)[0]) for u in UNITS_OF_CELL[cell]] for cell in range(81)],
    dtype=np.int64,
)
_PEER_MASK_F32 = PEER_MASK.astype(np.float32)
_DIGIT_VALUES = np.arange(1, DIGITS + 1, dtype=np.uint8)


def second_choice_digits(answers, confidences):
    """Return the runner-up digit `(n, 81)` in `1..9`: highest confidence excluding `answers`."""
    answers = np.asarray(answers, dtype=np.uint8)
    confidences = np.asarray(confidences, dtype=np.float32)
    others = confidences.copy()
    rows = np.arange(len(answers))[:, None]
    cells = np.arange(81)[None, :]
    others[rows, cells, answers - 1] = -np.inf
    return (others.argmax(axis=-1) + 1).astype(np.uint8)


def _hidden_singles(allowed, is_empty, clue_onehot):
    """Return `(n, 81, 9)` bool: True if digit `d` can go only in cell `c` of some unit."""
    cand = allowed & is_empty[..., None]
    unit_cand_count = cand[:, UNITS].sum(axis=2)  # (n, 27, 9)
    unit_has_clue = clue_onehot[:, UNITS].any(axis=2)  # (n, 27, 9)
    unit_hidden = (unit_cand_count == 1) & ~unit_has_clue  # (n, 27, 9)
    return cand & unit_hidden[:, UNITS_OF_CELL].any(axis=2)


def _unit_other_max_conf(eff_conf):
    """Return `(n, 81, 9)` float32: min over cell's 3 units of max_{q in unit, q != c} eff_conf."""
    u_conf = eff_conf[:, UNITS]  # (n, 27, 9, 9)
    n = len(eff_conf)
    arg1 = u_conf.argmax(axis=2)  # (n, 27, 9)
    max1 = np.take_along_axis(u_conf, arg1[:, :, None, :], axis=2)  # (n, 27, 1, 9)
    masked = u_conf.copy()
    b_idx = np.arange(n)[:, None, None]
    u_idx = np.arange(len(UNITS))[None, :, None]
    d_idx = np.arange(DIGITS)[None, None, :]
    masked[b_idx, u_idx, arg1, d_idx] = -1.0
    max2 = masked.max(axis=2, keepdims=True)  # (n, 27, 1, 9)
    pos = np.arange(9, dtype=np.int64)[None, None, :, None]
    other_max = np.where(pos == arg1[:, :, None, :], max2, max1)  # (n, 27, 9, 9)
    cell_units = other_max[:, UNITS_OF_CELL, _CELL_UNIT_POS]  # (n, 81, 3, 9)
    return cell_units.min(axis=2).astype(np.float32)


def compute_rule_signals(clues, answers, confidences):
    """Return a dict of vectorized Sudoku rule and confidence signals for `(n, 81)` grids."""
    clues = np.asarray(clues, dtype=np.uint8)
    answers = np.asarray(answers, dtype=np.uint8)
    confidences = np.asarray(confidences, dtype=np.float32)
    is_clue = clues > 0
    is_empty = ~is_clue
    shown = np.where(is_clue, clues, answers)

    clue_onehot = clues[..., None] == _DIGIT_VALUES  # (n, 81, 9)
    shown_onehot = shown[..., None] == _DIGIT_VALUES  # (n, 81, 9)
    eff_conf = np.where(is_clue[..., None], clue_onehot.astype(np.float32), confidences)

    clue_peer_counts = clue_onehot[:, PEERS].sum(axis=2)  # (n, 81, 9)
    clue_conflict = clue_peer_counts > 0
    clue_allowed = ~clue_conflict

    peer_answer_conflicts = shown_onehot[:, PEERS].sum(axis=2)  # (n, 81, 9)
    peer_allowed = peer_answer_conflicts == 0

    clue_naked = is_empty[..., None] & clue_allowed & (clue_allowed.sum(axis=-1, keepdims=True) == 1)
    peer_naked = is_empty[..., None] & peer_allowed & (peer_allowed.sum(axis=-1, keepdims=True) == 1)
    clue_hidden = _hidden_singles(clue_allowed, is_empty, clue_onehot)
    peer_hidden = _hidden_singles(peer_allowed, is_empty, clue_onehot)

    empty_conf = np.where(is_empty[..., None], confidences, 0.0)
    empty_peer_conf_sum = np.einsum("ij,njd->nid", _PEER_MASK_F32, empty_conf).astype(np.float32)
    empty_peer_conf_max = empty_conf[:, PEERS].max(axis=2).astype(np.float32)
    unit_other_max = _unit_other_max_conf(eff_conf)

    return {
        "is_clue": is_clue,
        "is_empty": is_empty,
        "clue_conflict": clue_conflict,
        "clue_allowed": clue_allowed,
        "peer_answer_conflicts": peer_answer_conflicts,
        "peer_allowed": peer_allowed,
        "clue_naked": clue_naked,
        "peer_naked": peer_naked,
        "clue_hidden": clue_hidden,
        "peer_hidden": peer_hidden,
        "empty_peer_conf_sum": empty_peer_conf_sum,
        "empty_peer_conf_max": empty_peer_conf_max,
        "unit_other_max_conf": unit_other_max,
    }


def _best_allowed_digit(mask, confidences):
    """Return `(n, 81)` best digit (1..9) where `mask` is True, or 0 where no digit is masked."""
    has = mask.any(axis=-1)
    masked = np.where(mask, confidences, -np.inf)
    best = (masked.argmax(axis=-1) + 1).astype(np.uint8)
    return np.where(has, best, 0).astype(np.uint8)


# ---- Baselines ----


def keep_current(clues, answers, confidences):
    """Baseline 1: keep the current answer digit of every cell."""
    del clues, confidences
    return np.asarray(answers, dtype=np.uint8).copy()


def second_choice(clues, answers, confidences):
    """Baseline 2: predict the second-most-confident digit of every cell."""
    del clues
    return second_choice_digits(answers, confidences)


# ---- Rule-based copies ----


def hard_copy(clues, answers, confidences):
    """Hard rule-based copy: fixed deterministic Sudoku rules in priority order.

    1. Clue cell keeps its clue.
    2. Naked single against clue peers, then against all 20 current peers (`shown`).
    3. Hidden single against clue peers, then against all 20 current peers (`shown`).
    4. Clue-conflict repair: if current answer matches a clue peer, switch to the highest-confidence
       digit with no peer conflict (falling back to no clue-peer conflict, then current answer).
    5. All other cells keep their current answer.
    """
    clues = np.asarray(clues, dtype=np.uint8)
    answers = np.asarray(answers, dtype=np.uint8)
    confidences = np.asarray(confidences, dtype=np.float32)
    sig = compute_rule_signals(clues, answers, confidences)

    # Start from default: keep current answer, then apply rules from lowest to highest priority.
    pred = answers.copy()

    # Rule 4: clue-conflict repair on current answer.
    rows = np.arange(len(answers))[:, None]
    cells = np.arange(81)[None, :]
    current_clue_conflict = sig["clue_conflict"][rows, cells, answers - 1]
    repair_peer = _best_allowed_digit(sig["peer_allowed"], confidences)
    repair_clue = _best_allowed_digit(sig["clue_allowed"], confidences)
    repaired = np.where(repair_peer > 0, repair_peer, np.where(repair_clue > 0, repair_clue, answers))
    pred = np.where(sig["is_empty"] & current_clue_conflict, repaired, pred)

    # Rule 3b & 3a: hidden singles (peer, then clue overrides).
    for mask in (sig["peer_hidden"], sig["clue_hidden"]):
        pick = _best_allowed_digit(mask, confidences)
        pred = np.where(pick > 0, pick, pred)

    # Rule 2b & 2a: naked singles (peer, then clue overrides).
    for mask in (sig["peer_naked"], sig["clue_naked"]):
        pick = _best_allowed_digit(mask, confidences)
        pred = np.where(pick > 0, pick, pred)

    # Rule 1: clue cell keeps its clue.
    pred = np.where(sig["is_clue"], clues, pred)
    return pred.astype(np.uint8)


def soft_scores(clues, answers, confidences, weights=SOFT_WEIGHTS):
    """Return `(n, 81, 9)` float32 soft-copy scores for each digit of each cell."""
    clues = np.asarray(clues, dtype=np.uint8)
    answers = np.asarray(answers, dtype=np.uint8)
    confidences = np.asarray(confidences, dtype=np.float32)
    sig = compute_rule_signals(clues, answers, confidences)

    naked = (sig["clue_naked"] | sig["peer_naked"]).astype(np.float32)
    hidden = (sig["clue_hidden"] | sig["peer_hidden"]).astype(np.float32)
    scores = (
        np.log(np.maximum(confidences, CONF_FLOOR))
        + weights["clue_conflict"] * sig["clue_conflict"].astype(np.float32)
        + weights["empty_peer_conf_sum"] * sig["empty_peer_conf_sum"]
        + weights["naked_single"] * naked
        + weights["hidden_single"] * hidden
    )
    return scores.astype(np.float32)


def soft_copy(clues, answers, confidences, weights=SOFT_WEIGHTS):
    """Soft rule-based copy: pick the highest-scoring digit; clue cells keep their clue."""
    clues = np.asarray(clues, dtype=np.uint8)
    scores = soft_scores(clues, answers, confidences, weights=weights)
    pred = (scores.argmax(axis=-1) + 1).astype(np.uint8)
    return np.where(clues > 0, clues, pred).astype(np.uint8)


# ---- Features for the learned upper reference ----


def extract_features(clues, answers, confidences):
    """Return `(n, 81, 9, 12)` float32 rule and confidence features matching `FEATURE_NAMES`."""
    clues = np.asarray(clues, dtype=np.uint8)
    answers = np.asarray(answers, dtype=np.uint8)
    confidences = np.asarray(confidences, dtype=np.float32)
    sig = compute_rule_signals(clues, answers, confidences)

    log_conf = np.log(np.maximum(confidences, CONF_FLOOR)).astype(np.float32)
    # Gap to the best other digit: conf[d] - max_{k != d} conf[k].
    top_idx = confidences.argmax(axis=-1)  # (n, 81)
    rows = np.arange(len(answers))[:, None]
    cells = np.arange(81)[None, :]
    top1 = confidences[rows, cells, top_idx][..., None]
    masked = confidences.copy()
    masked[rows, cells, top_idx] = -np.inf
    top2 = masked.max(axis=-1, keepdims=True)
    is_top = np.arange(DIGITS)[None, None, :] == top_idx[..., None]
    best_other = np.where(is_top, top2, top1)
    conf_gap = (confidences - best_other).astype(np.float32)

    is_current = (answers[..., None] == _DIGIT_VALUES).astype(np.float32)
    runner_up = second_choice_digits(answers, confidences)
    is_second = (runner_up[..., None] == _DIGIT_VALUES).astype(np.float32)
    is_naked = (sig["clue_naked"] | sig["peer_naked"]).astype(np.float32)
    is_hidden = (sig["clue_hidden"] | sig["peer_hidden"]).astype(np.float32)

    return np.stack(
        [
            confidences,
            log_conf,
            conf_gap,
            is_current,
            is_second,
            sig["clue_conflict"].astype(np.float32),
            sig["peer_answer_conflicts"].astype(np.float32),
            sig["empty_peer_conf_sum"],
            sig["empty_peer_conf_max"],
            is_naked,
            is_hidden,
            sig["unit_other_max_conf"],
        ],
        axis=-1,
    ).astype(np.float32)
