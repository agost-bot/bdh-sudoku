"""Human-readable probabilistic rule-based copy of the official BDH Sudoku model.

Exploratory module added after `docs/rule_copy_plan.md` was finalized. All design choices and
hyperparameters were selected strictly on Part A grids (`parts == 0`) before evaluating on
held-out Part B grids (`parts == 1`).

The module implements three self-contained, human-readable components in pure NumPy with zero
neural network weights, zero recursion, and zero backtracking stack:

1. **Step transition copy (`probabilistic_bp_step` / `probabilistic_bp_predict`)**:
   Predicts the next-step digit distribution `(n, 81, 9)` via 2 layers per step (matching the
   2 layers per step of the official BDH model), implementing the four mechanisms causally
   isolated in BDH on Part A:
   - Rule 1 (Soft Sudoku BP — Layer 1 peer heads): clue & forced-single anchor (`w_prop`),
     soft hidden-single unit conservation (`w_umin`, `w_unit`).
   - Rule 2 (Quadratic peer-conflict suppression & anti-overcommitment — Layer 2 Head 0):
     suppresses digit `d` quadratically when both the cell and a peer claim `d` (`w_conf`),
     dampens overcommitment on uncertain cells (`w_anti`), and applies non-peer same-digit
     saturation damping (`w_nonp`) in Layer 2.
   - Rule 3 (Short-term velocity & peer-oscillation repulsion — orthogonal latent state `v_perp`):
     when the previous step's distribution `prev_confidences` is supplied causally, pushes away
     from digits that peers just moved into (`w_peer_osc`) while tracking own velocity
     (`w_self_osc`).
   - Rule 4 (Uncertainty gate — Layer 2 Head 1): scales updates by
     `min(1, gate_scale * (1 - max_d P(c, d)))` so sharp cells lock while ambiguous cells update.

2. **Standalone dual-memory probabilistic rule solver (`solve_standalone`)**:
   Runs from `clues` alone for `steps` steps (2 layers per step) without touching the neural
   model, combining singles + locked-candidate propagation, 2-layer soft BP candidate scoring,
   a decaying dual conflict memory `U(c, d)` (penalizing choices that led to contradictions),
   immediate runner-up flipping when a fresh tentative commitment hits a contradiction, and
   conflict-localized probabilistic forgetting.

3. **Purely parallel continuous reflection copy (`solve_parallel_dr`)**:
   Runs 100% all-81-cells-in-parallel continuous 4-constraint Douglas-Rachford reflection
   (cell, row, column and 3x3 box views = 36 continuous coordinates per cell, matching the
   effective dimensionality of BDH's latent state `v_t`) plus a global conflict-free locking
   gate (analogous to BDH's Layer 2 Head 1). Uses zero discrete propagation and zero cell
   picking, directly reproducing BDH's continuous wandering dynamics on unsolved puzzles.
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
    "w_pmax": 0.0,
    "w_umin": 0.15,
    "w_unit": 0.35,
    "w_psum": 0.0,
    "w_prop": 0.45,
    "w_conf": 0.45,
    "w_anti": 0.15,
    "w_nonp": 0.08,
    "w_peer_osc": 0.18,
    "w_self_osc": 0.10,
    "gate_scale": 2.0,
}

STANDALONE_PARAMS = {
    "layers_per_step": 2,
    "bp_layers": 2,
    "dual_alpha": 2.0,
    "dual_gamma": 0.90,
    "forget_local": 0.90,
    "forget_global": 0.55,
    "bp_temp": 0.25,
}

DR_PARAMS = {
    "layers_per_step": 2,
    "beta": 1.0,
    "init_noise": 0.005,
    "readout_temp": 0.50,
}

BOX_CELLS = UNITS[18:27]
PEER_MASK_F32 = PEER_MASK.astype(np.float32)
_DIGIT_VALUES = np.arange(1, DIGITS + 1, dtype=np.uint8)
_BIT_SHIFTS = np.arange(DIGITS, dtype=np.int16)
_DIGITS_TABLE = np.zeros(512, dtype=np.uint8)
_DIGITS_TABLE[1 << np.arange(DIGITS)] = _DIGIT_VALUES
_POPCOUNT = np.array([bin(mask).count("1") for mask in range(512)], dtype=np.int8)


def _soft_bp_message(eff):
    """Compute peer-exclusion and unit-conservation signals from `(n, 81, 9)` effective beliefs."""
    er = eff.reshape(-1, 9, 9, 9)
    r_tot = er.sum(axis=2, keepdims=True)
    c_tot = er.sum(axis=1, keepdims=True)
    r_sum = (r_tot - er).reshape(-1, 81, 9)
    c_sum = (c_tot - er).reshape(-1, 81, 9)

    eb = eff[:, BOX_CELLS]
    b_tot = eb.sum(axis=2, keepdims=True)
    b_sum = np.empty_like(eff)
    b_sum[:, BOX_CELLS] = b_tot - eb
    b_full = np.empty_like(eff)
    b_full[:, BOX_CELLS] = np.broadcast_to(b_tot, eb.shape)

    p_max = eff[:, PEERS].max(axis=2)
    u_min = np.minimum(np.minimum(r_sum, c_sum), b_sum)
    p_sum = r_sum + c_sum + b_sum
    unit_log = (
        np.log(np.maximum(np.broadcast_to(r_tot, er.shape).reshape(-1, 81, 9), 1e-5))
        + np.log(np.maximum(np.broadcast_to(c_tot, er.shape).reshape(-1, 81, 9), 1e-5))
        + np.log(np.maximum(b_full, 1e-5))
    )
    return p_max, u_min, unit_log, p_sum


def clue_anchor(clues):
    """Return `(n, 81)` digits uniquely forced by singles + locked candidates from `clues`."""
    filled, _, contra, _ = propagate_partial(clues)
    return np.where(contra[:, None], np.asarray(clues, dtype=np.uint8), filled)


def probabilistic_bp_step(clues, confidences, forced=None, prev_confidences=None, params=BP_PARAMS):
    """Predict the next-step digit probability distribution `(n, 81, 9)` via 2-layer BDH rules.

    Uses only `clues`, current `confidences` `(n, 81, 9)`, optional causal `prev_confidences`
    from step `t - 1`, and Sudoku constraint rules.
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

    w_peer_osc = params.get("w_peer_osc", 0.0)
    w_self_osc = params.get("w_self_osc", 0.0)
    if prev_confidences is not None and (w_peer_osc != 0.0 or w_self_osc != 0.0):
        prev_c = np.asarray(prev_confidences, dtype=np.float32)
        eff_cur = np.where(is_clue[..., None], clue_oh, confidences)
        eff_prv = np.where(is_clue[..., None], clue_oh, prev_c)
        lp_cur = np.log(np.maximum(eff_cur, PROB_FLOOR))
        lp_cur -= lp_cur.mean(axis=-1, keepdims=True)
        lp_prv = np.log(np.maximum(eff_prv, PROB_FLOOR))
        lp_prv -= lp_prv.mean(axis=-1, keepdims=True)
        d_osc = lp_cur - lp_prv
        peer_dosc = d_osc[:, PEERS].mean(axis=2)
    else:
        d_osc = None
        peer_dosc = None

    p = confidences
    layers = params["layers"]
    w_conf = params.get("w_conf", 0.0)
    w_anti = params.get("w_anti", 0.0)
    w_nonp = params.get("w_nonp", 0.0)

    for layer_idx in range(layers):
        eff = np.where(is_clue[..., None], clue_oh, p)
        log_p = np.log(np.maximum(eff, PROB_FLOOR))
        p_max, u_min, unit_log, p_sum = _soft_bp_message(eff)
        delta = (
            -params["w_pmax"] * p_max
            - params["w_umin"] * u_min
            - params["w_unit"] * unit_log
            - params["w_psum"] * p_sum
            + params["w_prop"] * prop_oh
            - w_conf * (eff * p_max)
            - w_anti * (eff * (1.0 - p_max))
        )
        if w_nonp != 0.0 and layer_idx == layers - 1:
            # BDH Layer 2 Head 0: suppress overcommitted digits saturated on clean non-peers.
            ans_c = np.where(is_clue, clues, (eff.argmax(axis=-1) + 1).astype(np.uint8))
            clean = (~(ans_c[:, PEERS] == ans_c[:, :, None]).any(axis=2)).astype(np.float32)[..., None]
            ec = eff * clean
            tot_clean = ec.sum(axis=1, keepdims=True)
            peer_clean = ec[:, PEERS].sum(axis=2)
            nonp_clean = np.maximum(tot_clean - peer_clean - ec, 0.0) / float(DIGITS)
            delta = delta - w_nonp * eff * nonp_clean

        if layer_idx == 0 and peer_dosc is not None:
            delta = delta - w_peer_osc * peer_dosc + w_self_osc * d_osc

        uncertainty = 1.0 - eff.max(axis=-1, keepdims=True)
        delta = delta * np.minimum(1.0, params["gate_scale"] * uncertainty)
        scores = log_p + delta
        scores -= scores.max(axis=-1, keepdims=True)
        exp_s = np.exp(np.clip(scores, -30.0, 0.0))
        p = np.where(is_clue[..., None], clue_oh, exp_s / exp_s.sum(axis=-1, keepdims=True)).astype(
            np.float32
        )
    return p


def probabilistic_bp_predict(clues, answers, confidences, forced=None, prev_confidences=None,
                             params=BP_PARAMS):
    """Return `(pred_grid, cond_next_grid, next_probs)` from `probabilistic_bp_step`.

    - `pred_grid` `(n, 81)`: argmax next digit (clue cells keep their clue).
    - `cond_next_grid` `(n, 81)`: highest-probability next digit excluding `answers` (for
      evaluating digit selection conditioned on a cell changing).
    - `next_probs` `(n, 81, 9)`: full predicted probability distribution at step `t + 1`.
    """
    clues = np.asarray(clues, dtype=np.uint8)
    answers = np.asarray(answers, dtype=np.uint8)
    probs = probabilistic_bp_step(
        clues, confidences, forced=forced, prev_confidences=prev_confidences, params=params
    )
    pred = np.where(clues > 0, clues, (probs.argmax(axis=-1) + 1).astype(np.uint8))

    no_cur = probs.copy()
    rows = np.arange(len(answers))[:, None]
    cells = np.arange(81)[None, :]
    no_cur[rows, cells, answers - 1] = -1.0
    cond_next = np.where(clues > 0, clues, (no_cur.argmax(axis=-1) + 1).astype(np.uint8))
    return pred.astype(np.uint8), cond_next.astype(np.uint8), probs


# ---- Standalone dual-memory probabilistic Sudoku solver (zero weights, zero search stack) ----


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


def _candidate_bp_probs(grids, cands, dual_u, temp=0.25, bp_layers=2):
    """Score allowed candidates with `bp_layers` of soft Sudoku BP minus dual conflict memory."""
    al = ((cands[..., None] >> _BIT_SHIFTS) & 1).astype(np.float32)
    is_filled = grids > 0
    fill_oh = (grids[..., None] == _DIGIT_VALUES).astype(np.float32)
    p = np.where(
        is_filled[..., None], fill_oh, al / np.maximum(al.sum(axis=-1, keepdims=True), 1.0)
    ).astype(np.float32)
    for _ in range(bp_layers):
        p_max, u_min, _, p_sum = _soft_bp_message(p)
        sc = np.where(al > 0.5, (-0.30 * p_max - 0.50 * u_min - 0.05 * p_sum - dual_u) / temp, -1e9)
        sc -= sc.max(axis=-1, keepdims=True)
        exp_s = np.where(al > 0.5, np.exp(np.clip(sc, -30.0, 0.0)), 0.0)
        p = np.where(
            is_filled[..., None], fill_oh, exp_s / np.maximum(exp_s.sum(axis=-1, keepdims=True), 1e-12)
        ).astype(np.float32)
    return p


def solve_standalone(clues, steps=2_048, seed=72409, params=STANDALONE_PARAMS):
    """Run the independent dual-memory probabilistic Sudoku solver from `clues` alone.

    Uses zero neural weights, zero recursion, and zero backtracking stack:
    - Propagates naked singles, hidden singles and locked candidates.
    - Scores open candidates with 2-layer soft Sudoku BP penalized by a decaying dual conflict
      memory `dual_u(cell, digit)` (analogous to BDH's conflict-memory subspace in `v_perp`).
    - When a fresh tentative commitment immediately hits a contradiction, flips that cell to its
      runner-up digit and records a conflict penalty in `dual_u`; if a deeper conflict persists,
      probabilistically forgets assumptions (concentrated near the contradiction).

    Returns a dict with `final_answers` `(n, 81)`, `first_solved` `(n,)`, and `solved_at_step`
    `(steps, n)`.
    """
    clues = np.asarray(clues, dtype=np.uint8)
    n = len(clues)
    rng = np.random.Generator(np.random.PCG64(seed))

    base_grids, _, _, _ = propagate_partial(clues)
    state = base_grids.copy()
    guessed = np.zeros_like(state)
    dual_u = np.zeros((n, 81, DIGITS), dtype=np.float32)
    last_cell = np.full(n, -1, dtype=np.int32)
    last_digit = np.zeros(n, dtype=np.uint8)
    last_alt = np.zeros(n, dtype=np.uint8)
    last_was_flip = np.zeros(n, dtype=bool)

    solved_at_step = np.zeros((steps, n), dtype=bool)
    first_solved = np.zeros(n, dtype=np.int32)

    layers = params["layers_per_step"]
    bp_layers = params.get("bp_layers", 2)
    dual_alpha = params.get("dual_alpha", 2.0)
    dual_gamma = params.get("dual_gamma", 0.90)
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

            dual_u *= dual_gamma

            if contra.any():
                c_idx = np.flatnonzero(contra)
                can_flip = (~last_was_flip[c_idx]) & (last_cell[c_idx] >= 0) & (last_alt[c_idx] > 0)
                if can_flip.any():
                    fi = c_idx[can_flip]
                    fc = last_cell[fi]
                    fd = last_digit[fi]
                    fa = last_alt[fi]
                    dual_u[fi, fc, fd - 1] = np.minimum(
                        dual_u[fi, fc, fd - 1] + 2.0 * dual_alpha, 6.0
                    )
                    guessed[fi, fc] = fa
                    state[fi] = np.where(base_grids[fi] > 0, base_grids[fi], guessed[fi])
                    last_digit[fi] = fa
                    last_alt[fi] = 0
                    last_was_flip[fi] = True

                if (~can_flip).any():
                    ri = c_idx[~can_flip]
                    near = conf_cells[ri] | conf_cells[ri][:, PEERS].any(axis=2)
                    g_c = guessed[ri]
                    g_oh = ((g_c > 0)[..., None] & (g_c[..., None] == _DIGIT_VALUES)).astype(
                        np.float32
                    )
                    pen_w = np.where(near, dual_alpha, 0.35 * dual_alpha)[..., None]
                    dual_u[ri] = np.minimum(dual_u[ri] + pen_w * g_oh, 6.0)
                    f_prob = np.where(near, forget_local, forget_global)
                    keep_g = rng.random(f_prob.shape) >= f_prob
                    has_lc = last_cell[ri] >= 0
                    if has_lc.any():
                        keep_g[np.flatnonzero(has_lc), last_cell[ri[has_lc]]] = False
                    guessed[ri] = np.where(keep_g, g_c, 0)
                    state[ri] = np.where(base_grids[ri] > 0, base_grids[ri], guessed[ri])
                    last_cell[ri] = -1
                    last_alt[ri] = 0
                    last_was_flip[ri] = False

            work = (~is_solved) & (~contra)
            if work.any():
                w_idx = np.flatnonzero(work)
                gw, cw = filled[w_idx], cands[w_idx]
                pw = _candidate_bp_probs(gw, cw, dual_u[w_idx], temp=bp_temp, bp_layers=bp_layers)
                icw = gw > 0
                cnt = np.where(icw, 99.0, _POPCOUNT[cw].astype(np.float32))
                cnt -= 0.15 * pw.max(axis=-1)
                cnt += rng.uniform(0.0, 0.05, size=cnt.shape)
                chosen_cell = cnt.argmin(axis=1)

                probs_cell = pw[np.arange(len(w_idx)), chosen_cell]
                cdf = np.cumsum(probs_cell, axis=1)
                chosen_digit = ((cdf < rng.random(len(w_idx))[:, None]).sum(axis=1).clip(0, 8) + 1).astype(
                    np.uint8
                )
                p_no_d = probs_cell.copy()
                p_no_d[np.arange(len(w_idx)), chosen_digit - 1] = -1.0
                alt_digit = np.where(
                    p_no_d.max(axis=1) > 1e-6, p_no_d.argmax(axis=1) + 1, 0
                ).astype(np.uint8)

                gw[np.arange(len(w_idx)), chosen_cell] = chosen_digit
                guessed[w_idx, chosen_cell] = chosen_digit
                last_cell[w_idx] = chosen_cell
                last_digit[w_idx] = chosen_digit
                last_alt[w_idx] = alt_digit
                last_was_flip[w_idx] = False
                state[w_idx] = gw

        solved_at_step[step - 1] = first_solved > 0

    return {
        "final_answers": state,
        "first_solved": first_solved,
        "solved_at_step": solved_at_step,
    }


# ---- Purely parallel continuous reflection copy (4-constraint Douglas-Rachford + global lock) ----


def _dr_project_all(z, is_clue, clue_oh, allowed):
    """Project 4 continuous `(n, 81, 9)` views onto cell, row, column and box one-hot sets."""
    n = len(is_clue)
    rows_n = np.arange(n)

    # View 0: cell-digit one-hot (clues fixed).
    idx0 = np.where(allowed, z[0], -1e9).argmax(axis=-1)
    a0 = np.zeros_like(z[0])
    a0[rows_n[:, None], np.arange(81)[None, :], idx0] = 1.0
    a0 = np.where(is_clue[..., None], clue_oh, a0)

    # View 1: row-digit one-hot.
    xr = z[1].reshape(n, 9, 9, 9)
    alr = allowed.reshape(n, 9, 9, 9)
    cr = clue_oh.reshape(n, 9, 9, 9)
    idx1 = np.where(alr, xr, -1e9).argmax(axis=2)
    a1 = np.zeros_like(xr)
    a1[rows_n[:, None, None], np.arange(9)[None, :, None], idx1, np.arange(9)[None, None, :]] = 1.0
    a1 = np.where(cr.any(axis=2, keepdims=True), cr, a1).reshape(n, 81, 9)

    # View 2: column-digit one-hot.
    xc = z[2].reshape(n, 9, 9, 9)
    alc = allowed.reshape(n, 9, 9, 9)
    cc = clue_oh.reshape(n, 9, 9, 9)
    idx2 = np.where(alc, xc, -1e9).argmax(axis=1)
    a2 = np.zeros_like(xc)
    a2[rows_n[:, None, None], idx2, np.arange(9)[None, :, None], np.arange(9)[None, None, :]] = 1.0
    a2 = np.where(cc.any(axis=1, keepdims=True), cc, a2).reshape(n, 81, 9)

    # View 3: 3x3 box-digit one-hot.
    xb = z[3][:, BOX_CELLS]
    alb = allowed[:, BOX_CELLS]
    cb = clue_oh[:, BOX_CELLS]
    idx3 = np.where(alb, xb, -1e9).argmax(axis=2)
    a3b = np.zeros_like(xb)
    a3b[rows_n[:, None, None], np.arange(9)[None, :, None], idx3, np.arange(9)[None, None, :]] = 1.0
    a3 = np.empty_like(z[3])
    a3[:, BOX_CELLS] = np.where(cb.any(axis=2, keepdims=True), cb, a3b)

    return np.stack([a0, a1, a2, a3], axis=0)


def solve_parallel_dr(clues, steps=2_048, seed=72409, params=DR_PARAMS, record_window=None):
    """Run purely parallel continuous 4-constraint Douglas-Rachford + global conflict lock.

    Maintains 4 continuous `(n, 81, 9)` constraint views (cell, row, col, box = 36 dims/cell)
    updated simultaneously across all 81 cells with zero discrete propagation and zero cell
    picking. Once a board reaches 0 peer conflicts, a global locking gate (analogous to BDH's
    Layer 2 Head 1) snaps and freezes the solution with 0 regressions.

    If `record_window=(start_step, end_step)` (1-indexed inclusive) is given, also returns
    `window_answers` `(w, n, 81)` and `window_confidences` `(w, n, 81, 9)` for analyzing
    continuous wandering dynamics.
    """
    clues = np.asarray(clues, dtype=np.uint8)
    n = len(clues)
    rng = np.random.Generator(np.random.PCG64(seed))

    is_clue = clues > 0
    clue_oh = (clues[..., None] == _DIGIT_VALUES).astype(np.float32)
    clue_block = clue_oh[:, PEERS].any(axis=2)
    allowed = (~clue_block) & (~is_clue[..., None])

    base = np.where(
        is_clue[..., None],
        clue_oh,
        np.where(allowed, 1.0 / np.maximum(allowed.sum(axis=-1, keepdims=True), 1.0), 0.0),
    ).astype(np.float32)
    z = np.repeat(base[None], 4, axis=0)
    if params["init_noise"] > 0.0:
        z = z + rng.normal(0.0, params["init_noise"], size=z.shape).astype(np.float32) * allowed[None]

    solved_at_step = np.zeros((steps, n), dtype=bool)
    first_solved = np.zeros(n, dtype=np.int32)
    locked = np.zeros(n, dtype=bool)
    final_answers = np.zeros((n, 81), dtype=np.uint8)

    win_ans = []
    win_conf = []
    w_start, w_end = record_window if record_window is not None else (-1, -1)

    layers = params["layers_per_step"]
    beta = params["beta"]
    temp = params["readout_temp"]

    for step in range(1, steps + 1):
        active = ~locked
        if active.any():
            za = z[:, active]
            ica = is_clue[active]
            coha = clue_oh[active]
            ala = allowed[active]
            for _ in range(layers):
                a = _dr_project_all(za, ica, coha, ala)
                r = 2.0 * a - za
                b = r.mean(axis=0, keepdims=True)
                za = za + beta * (b - a)
            z[:, active] = za

        x = z.mean(axis=0)
        ans = np.where(is_clue, clues, (np.where(allowed, x, -1e9).argmax(axis=-1) + 1).astype(np.uint8))
        has_conf = (ans[:, PEERS] == ans[:, :, None]).any(axis=(1, 2))
        newly = (~has_conf) & (~locked)
        if newly.any():
            first_solved[newly] = step
            locked[newly] = True
            sol_oh = (ans[newly][..., None] == _DIGIT_VALUES).astype(np.float32)
            z[:, newly] = sol_oh[None]
        final_answers = ans
        solved_at_step[step - 1] = locked

        if w_start <= step <= w_end:
            sc = np.where(allowed, x / temp, -1e9)
            sc -= sc.max(axis=-1, keepdims=True)
            exp_s = np.where(allowed, np.exp(np.clip(sc, -30.0, 0.0)), 0.0)
            probs = np.where(
                is_clue[..., None],
                clue_oh,
                exp_s / np.maximum(exp_s.sum(axis=-1, keepdims=True), 1e-12),
            ).astype(np.float32)
            probs = np.where(locked[:, None, None], (ans[..., None] == _DIGIT_VALUES).astype(np.float32), probs)
            win_ans.append(ans.copy())
            win_conf.append(probs)

    out = {
        "final_answers": final_answers,
        "first_solved": first_solved,
        "solved_at_step": solved_at_step,
    }
    if record_window is not None:
        out["window_answers"] = np.stack(win_ans, axis=0)
        out["window_confidences"] = np.stack(win_conf, axis=0)
    return out
