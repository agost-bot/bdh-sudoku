"""Human-readable probabilistic rule-based copy of the official BDH Sudoku model.

Exploratory module added after `docs/rule_copy_plan.md` was finalized. All design choices and
hyperparameters were selected strictly on Part A grids (`parts == 0`) before evaluating on
held-out Part B grids (`parts == 1`).

The module implements one unified, self-contained probabilistic Sudoku rule engine in pure NumPy
with zero neural network weights, zero recursion, and zero backtracking stack:

1. **One-step probabilistic copy (`probabilistic_bp_step`)**:
   Given `(clues, confidences_t)` at step `t`, runs 2 layers (matching the 2 layers per step of
   the official BDH model) of entropy-gated soft Sudoku Belief Propagation:
   - Rule 1 (Clue & forced-single anchor): clue cells stay fixed at 1.0; empty cells uniquely
     forced by deterministic singles + locked candidates from clues receive a steady pull
     (analogous to BDH re-adding `v0` at each step).
   - Rule 2 (Peer exclusion): penalizes digit `d` by the strongest peer claiming `d` (`p_max`)
     and the total peer probability mass on `d` (`p_sum`).
   - Rule 3 (Soft hidden single / unit conservation): penalizes digit `d` by the smallest
     other-cell mass across its row, column and 3x3 box (`u_min`) and the log total mass in all
     three units (`unit_log`).
   - Rule 4 (Uncertainty gate): scales the update by `min(1, 2 * (1 - max_d P(c, d)))` so
     already-certain cells stay locked while ambiguous cells respond to peer constraints.

2. **Standalone independent solver (`solve_standalone`)**:
   Runs from `clues` alone for `steps` steps (2 layers per step) without touching the neural
   model at all, combining the same Sudoku constraint rules with one probabilistic deadlock-
   breaking rule:
   - Rule 5 (Probabilistic commitment & conflict-driven forgetting): propagate singles and locked
     candidates; if a contradiction appears, probabilistically forget non-clue assumptions (more
     aggressively near the contradiction than far away); if ambiguous with no contradiction, score
     allowed candidates with the soft BP rules above, select a most-constrained cell (MRV), and
     sample a digit from its soft BP distribution.
"""

import numpy as np

from bdh_sudoku import propagation
from bdh_sudoku.grid import UNITS, UNITS_OF_CELL
from bdh_sudoku.interpretability.layers import PEER_MASK, PEERS

DIGITS = 9
PROB_FLOOR = 1e-7

# Fixed parameters selected strictly on Part A (never tuned on Part B).
BP_PARAMS = {
    "layers": 2,
    "w_pmax": 0.25,
    "w_umin": 0.25,
    "w_unit": 0.12,
    "w_psum": 0.03,
    "w_prop": 0.40,
    "gate_scale": 2.0,
}

STANDALONE_PARAMS = {
    "layers_per_step": 2,
    "forget_local": 0.90,
    "forget_global": 0.50,
    "bp_temp": 0.25,
}

# Precomputed unit adjacency masks (excluding self) for row, column and 3x3 box peers.
def _unit_masks():
    row_m = np.zeros((81, 81), dtype=np.float32)
    col_m = np.zeros((81, 81), dtype=np.float32)
    box_m = np.zeros((81, 81), dtype=np.float32)
    for cell in range(81):
        r, col = divmod(cell, 9)
        br, bc = (r // 3) * 3, (col // 3) * 3
        for other in range(81):
            if other == cell:
                continue
            qr, qc = divmod(other, 9)
            if qr == r:
                row_m[cell, other] = 1.0
            if qc == col:
                col_m[cell, other] = 1.0
            if (qr // 3) * 3 == br and (qc // 3) * 3 == bc:
                box_m[cell, other] = 1.0
    return row_m, col_m, box_m


ROW_MASK, COL_MASK, BOX_MASK = _unit_masks()
PEER_MASK_F32 = PEER_MASK.astype(np.float32)
_DIGIT_VALUES = np.arange(1, DIGITS + 1, dtype=np.uint8)
_BIT_SHIFTS = np.arange(DIGITS, dtype=np.int16)
_DIGITS_TABLE = np.zeros(512, dtype=np.uint8)
_DIGITS_TABLE[1 << np.arange(DIGITS)] = _DIGIT_VALUES
_POPCOUNT = np.array([bin(mask).count("1") for mask in range(512)], dtype=np.int8)


def _soft_bp_message(eff):
    """Compute peer-exclusion and unit-conservation signals from `(n, 81, 9)` effective beliefs."""
    p_max = eff[:, PEERS].max(axis=2)
    r_sum = np.einsum("ij,njd->nid", ROW_MASK, eff)
    c_sum = np.einsum("ij,njd->nid", COL_MASK, eff)
    b_sum = np.einsum("ij,njd->nid", BOX_MASK, eff)
    u_min = np.minimum(np.minimum(r_sum, c_sum), b_sum)
    p_sum = np.einsum("ij,njd->nid", PEER_MASK_F32, eff)
    unit_log = (
        np.log(np.maximum(r_sum + eff, 1e-5))
        + np.log(np.maximum(c_sum + eff, 1e-5))
        + np.log(np.maximum(b_sum + eff, 1e-5))
    )
    return p_max, u_min, unit_log, p_sum


def clue_anchor(clues):
    """Return `(n, 81)` digits uniquely forced by singles + locked candidates from `clues`."""
    filled, _, contra, _ = propagate_partial(clues)
    return np.where(contra[:, None], np.asarray(clues, dtype=np.uint8), filled)


def probabilistic_bp_step(clues, confidences, forced=None, params=BP_PARAMS):
    """Predict the next-step digit probability distribution `(n, 81, 9)` via 2-layer soft BP.

    Uses only `clues`, current `confidences` `(n, 81, 9)`, and Sudoku constraint rules.
    """
    clues = np.asarray(clues, dtype=np.uint8)
    confidences = np.asarray(confidences, dtype=np.float32)
    if forced is None:
        forced = clue_anchor(clues)

    is_clue = clues > 0
    clue_oh = (clues[..., None] == _DIGIT_VALUES).astype(np.float32)
    prop_oh = (((forced > 0) & (~is_clue))[..., None] & (forced[..., None] == _DIGIT_VALUES)).astype(
        np.float32
    )

    p = confidences
    for _ in range(params["layers"]):
        eff = np.where(is_clue[..., None], clue_oh, p)
        log_p = np.log(np.maximum(eff, PROB_FLOOR))
        p_max, u_min, unit_log, p_sum = _soft_bp_message(eff)
        delta = (
            -params["w_pmax"] * p_max
            - params["w_umin"] * u_min
            - params["w_unit"] * unit_log
            - params["w_psum"] * p_sum
            + params["w_prop"] * prop_oh
        )
        uncertainty = 1.0 - eff.max(axis=-1, keepdims=True)
        delta = delta * np.minimum(1.0, params["gate_scale"] * uncertainty)
        scores = log_p + delta
        scores -= scores.max(axis=-1, keepdims=True)
        exp_s = np.exp(scores)
        p = np.where(is_clue[..., None], clue_oh, exp_s / exp_s.sum(axis=-1, keepdims=True)).astype(
            np.float32
        )
    return p


def probabilistic_bp_predict(clues, answers, confidences, forced=None, params=BP_PARAMS):
    """Return `(pred_grid, cond_next_grid, next_probs)` from `probabilistic_bp_step`.

    - `pred_grid` `(n, 81)`: argmax next digit (clue cells keep their clue).
    - `cond_next_grid` `(n, 81)`: highest-probability next digit excluding `answers` (for
      evaluating digit selection conditioned on a cell changing).
    - `next_probs` `(n, 81, 9)`: full predicted probability distribution at step `t + 1`.
    """
    clues = np.asarray(clues, dtype=np.uint8)
    answers = np.asarray(answers, dtype=np.uint8)
    probs = probabilistic_bp_step(clues, confidences, forced=forced, params=params)
    pred = np.where(clues > 0, clues, (probs.argmax(axis=-1) + 1).astype(np.uint8))

    no_cur = probs.copy()
    rows = np.arange(len(answers))[:, None]
    cells = np.arange(81)[None, :]
    no_cur[rows, cells, answers - 1] = -1.0
    cond_next = np.where(clues > 0, clues, (no_cur.argmax(axis=-1) + 1).astype(np.uint8))
    return pred.astype(np.uint8), cond_next.astype(np.uint8), probs


# ---- Standalone stateless probabilistic Sudoku solver (zero neural weights, zero search stack) ----


def propagate_partial(grids):
    """Propagate naked singles, hidden singles and locked candidates on partial grids `(n, 81)`.

    Unlike `bdh_sudoku.propagation.fill_cells`, this function never raises on contradictions;
    instead it returns `(filled_grids, candidates_mask, contradiction, conflict_cells)` so the
    probabilistic solver can detect and escape contradictory commitments.
    """
    grids = np.array(grids, dtype=np.uint8, copy=True)
    masks = np.where(grids > 0, 1 << (np.maximum(grids, 1).astype(np.int16) - 1), 0)
    peer_used = np.bitwise_or.reduce(masks[:, PEERS], axis=2)
    conflict_cells = (grids > 0) & ((peer_used & masks) != 0)
    candidates = np.where(grids > 0, 0, 511 & ~peer_used).astype(np.int16)
    dead_cells = (grids == 0) & (candidates == 0)
    conflict_cells |= dead_cells
    contradiction = conflict_cells.any(axis=1)

    active = np.flatnonzero(~contradiction)
    for _ in range(25):
        if len(active) == 0:
            break
        old = candidates[active]
        placed = propagation._singles(old)
        multi = (placed & (placed - 1)) != 0
        has_multi = multi.any(axis=1)
        if has_multi.any():
            conflict_cells[active[has_multi]] |= multi[has_multi]
            contradiction[active[has_multi]] = True
            active = active[~has_multi]
            if len(active) == 0:
                break
            old = candidates[active]
            placed = placed[~has_multi]
        grids[active] += _DIGITS_TABLE[placed]
        used = np.bitwise_or.reduce(placed[:, UNITS], axis=2)
        used = np.bitwise_or.reduce(used[:, UNITS_OF_CELL], axis=2)
        new = np.where(placed, 0, old & ~used)
        rows = new.reshape(-1, 9, 9)
        removed = propagation._locked_in_rows(rows)
        removed |= propagation._locked_in_rows(rows.swapaxes(1, 2)).swapaxes(1, 2)
        new &= ~removed.reshape(-1, 81)
        dead = (grids[active] == 0) & (new == 0)
        has_dead = dead.any(axis=1)
        if has_dead.any():
            conflict_cells[active[has_dead]] |= dead[has_dead]
            contradiction[active[has_dead]] = True
        candidates[active] = new
        active = active[(~has_dead) & (new != old).any(axis=1)]

    all_masks = np.where(grids > 0, 1 << (np.maximum(grids, 1).astype(np.int16) - 1), candidates)
    unit_union = np.bitwise_or.reduce(all_masks[:, UNITS], axis=2)
    bad_units = unit_union != 511
    if bad_units.any():
        contradiction |= bad_units.any(axis=1)
        conflict_cells |= bad_units[:, UNITS_OF_CELL].any(axis=2)
    return grids, candidates, contradiction, conflict_cells


def solve_standalone(clues, steps=2_048, seed=72409, params=STANDALONE_PARAMS):
    """Run the independent probabilistic Sudoku rule solver from `clues` alone (no neural model).

    Returns a dict with:
    - `final_answers`: `(n, 81)` uint8 final grid at `steps` (0 for unfilled cells if unsolved).
    - `first_solved`: `(n,)` int32 first step (1..steps) where all 81 cells form a valid Sudoku
      matching the clues, or 0 if unsolved.
    - `solved_at_step`: `(steps, n)` bool indicating whether each puzzle is validly solved at
      every step `1..steps`.
    """
    clues = np.asarray(clues, dtype=np.uint8)
    n = len(clues)
    rng = np.random.Generator(np.random.PCG64(seed))

    base_grids, _, _, _ = propagate_partial(clues)
    state = base_grids.copy()
    solved_at_step = np.zeros((steps, n), dtype=bool)
    first_solved = np.zeros(n, dtype=np.int32)

    layers = params["layers_per_step"]
    forget_local = params["forget_local"]
    forget_global = params["forget_global"]
    bp_temp = params["bp_temp"]

    for step in range(1, steps + 1):
        for _ in range(layers):
            filled, cands, contra, conf_cells = propagate_partial(state)
            is_solved = (~contra) & (filled > 0).all(axis=1)
            newly = is_solved & (first_solved == 0)
            first_solved[newly] = step
            state[is_solved] = filled[is_solved]

            # Rule 5a: on contradictions, probabilistically forget non-clue assumptions
            # (concentrated on cells and peers near the contradiction; no recursion stack).
            if contra.any():
                c_idx = np.flatnonzero(contra)
                near = conf_cells[c_idx] | conf_cells[c_idx][:, PEERS].any(axis=2)
                f_prob = np.where(near, forget_local, forget_global)
                keep = (base_grids[c_idx] > 0) | (rng.random(f_prob.shape) >= f_prob)
                state[c_idx] = np.where(keep, state[c_idx], 0)

            # Rule 5b: on unsolved non-contradictory puzzles, score allowed candidates using the
            # same soft BP rules (peer exclusion + unit conservation), pick a most-constrained cell
            # (MRV), and sample one digit probabilistically.
            work = (~is_solved) & (~contra)
            if work.any():
                w_idx = np.flatnonzero(work)
                gw, cw = filled[w_idx], cands[w_idx]
                al = ((cw[..., None] >> _BIT_SHIFTS) & 1).astype(np.float32)
                icw = gw > 0
                cohw = (gw[..., None] == _DIGIT_VALUES).astype(np.float32)
                eff = np.where(
                    icw[..., None], cohw, al / np.maximum(al.sum(axis=-1, keepdims=True), 1.0)
                )
                p_max, u_min, _, p_sum = _soft_bp_message(eff)
                sc = np.where(al > 0.5, (-0.3 * p_max - 0.5 * u_min - 0.05 * p_sum) / bp_temp, -1e9)
                sc -= sc.max(axis=-1, keepdims=True)
                exp_s = np.where(al > 0.5, np.exp(sc), 0.0)
                pw = exp_s / np.maximum(exp_s.sum(axis=-1, keepdims=True), 1e-12)

                # Pick a cell with fewest remaining candidates (MRV), slight preference for sharp BP.
                cnt = np.where(icw, 99.0, _POPCOUNT[cw].astype(np.float32))
                cnt -= 0.1 * pw.max(axis=-1)
                cnt += rng.uniform(0.0, 0.05, size=cnt.shape)
                chosen_cell = cnt.argmin(axis=1)

                probs_cell = pw[np.arange(len(w_idx)), chosen_cell]
                cdf = np.cumsum(probs_cell, axis=1)
                chosen_digit = (cdf < rng.random(len(w_idx))[:, None]).sum(axis=1).clip(0, 8) + 1
                gw[np.arange(len(w_idx)), chosen_cell] = chosen_digit.astype(np.uint8)
                state[w_idx] = gw

        solved_at_step[step - 1] = first_solved > 0

    return {
        "final_answers": state,
        "first_solved": first_solved,
        "solved_at_step": solved_at_step,
    }
