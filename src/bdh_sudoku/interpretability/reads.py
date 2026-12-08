"""The reads, the neuron activity and the layers: questions 3 and 6 and the sparse activity of
question 5 (plan 3.3, 3.5 and 3.6).

The statistics come from the eager pass of jobs J1 (official model, main sample) and J2 (untrained
model). The causal conditions come from jobs J8 and J9 on the causal set. The causal set is in fixed
pairs for the swap of reads, so its bootstrap resamples the pairs.
"""

import numpy as np
import torch

from bdh_sudoku.interpretability import dynamics, jobs, layers, samples, stats
from bdh_sudoku.model import HEADS

TESTS_3 = 24
TESTS_5 = 3
TESTS_6 = 23
RULE_STEPS = (8, jobs.MAIN_STEP)
SMALLEST_EFFECT = 0.01  # A needed input changes 1% or more of the puzzles.
RARE = 1e-4  # A rare neuron is active on fewer than 1 in 10,000 cells.
MAP_CELL = 40  # The reader cell of the read map: row 5, column 5.
MAP_STEP = 8
MAP_CHUNK = 250  # The puzzles of one pass on the CPU.


def peer_answer(low, high):
    """Return the answer of a peer-share rule of question 3."""
    if low >= 0.50:
        return "reads mostly from peers"
    if high < 0.15:
        return "avoids peers"
    if 0.15 <= low and high <= 0.35:
        return "near uniform"
    if 0.35 <= low and high <= 0.50:
        return "between"
    return "unclear"


def causal_rule(base, changed, null, clusters, tests, seed, cross=None):
    """Return the causal rule of plan section 3 for one condition.

    `base`, `changed` and `null` are True for each solved puzzle. The net loss share is (lost -
    gained) / N. The null turnover share is the share of puzzles with a different result in the
    null condition. The contrast of the two is computed inside each resample. `cross` is True for
    each puzzle of the third noise null (plan section 2). The condition must also clear it.
    """
    lost, gained = base & ~changed, ~base & changed
    columns = [lost.astype(float) - gained, (base != null).astype(float)]
    if cross is not None:
        columns.append(cross.astype(float))
    numerators = np.stack(columns, axis=1)
    denominators = np.ones_like(numerators)
    draws = stats.ratio_draws(numerators, denominators, clusters, seed)
    values = stats.ratio(numerators, denominators)
    out = {"lost": int(lost.sum()), "gained": int(gained.sum()),
           "net_loss_share": float(values[0])}
    lows = []
    for column, name in enumerate(("batch250", "cross_job")[: len(columns) - 1], 1):
        low, high = stats.interval(draws[:, 0] - draws[:, column], tests)
        out[f"{name}_turnover_share"] = float(values[column])
        out[f"contrast_with_{name}"] = dynamics.summary(values[0] - values[column], low, high)
        lows.append(low)
    out["needed"] = bool(min(lows) > 0 and values[0] >= SMALLEST_EFFECT)
    return out


def solved_at_end(job, name):
    """Return True for each solved puzzle at the last answer step of a condition."""
    condition = dynamics.Condition(job, name)
    answers = condition.at("answers", [condition.answer_steps[-1]])[0]
    return (answers == condition.solutions).all(axis=-1)


def pair_clusters(count):
    """Return the cluster of each puzzle of the causal set: the pair 2k, 2k + 1."""
    return np.arange(count) // 2


def shares(condition, count=None):
    """Return the peer shares and the clue shares (numerators, read cells) of a condition.

    The arrays have the shape (steps, n, layers, HEADS, 2 kinds). Kind 0 is the empty cells.
    """
    share_sum = condition["share_sum"].astype(np.float64)
    read_cells = condition["read_cells"].astype(np.float64)
    if count is not None:
        share_sum, read_cells = share_sum[:, :count], read_cells[:, :count]
    return share_sum[..., 0], share_sum[..., 1], read_cells


def share_table(numerators, denominators, grids, tests, seed):
    """Return the ratio of sums (value, low, high) for each step and place, and the draws.

    The arrays have the shape (steps, n, ...). The draws have one column for each step and place.
    """
    shape = (numerators.shape[0],) + numerators.shape[2:]
    count = numerators.shape[1]
    numerators = np.moveaxis(numerators, 1, 0).reshape(count, -1)
    denominators = np.moveaxis(denominators, 1, 0).reshape(count, -1)
    draws = stats.ratio_draws(numerators, denominators, grids, seed)
    low, high = stats.interval(draws, tests)
    values = stats.ratio(numerators, denominators)
    return values.reshape(shape), low.reshape(shape), high.reshape(shape), draws


def table_of(values, low, high):
    """Return a value table with its margins, as lists for JSON."""
    return {"value": np.round(values, 4).tolist(), "low": np.round(low, 4).tolist(),
            "high": np.round(high, 4).tolist()}


def question_3(index):
    """Return the summary of question 3."""
    seed, tests = samples.SEEDS["bootstrap"], TESTS_3
    official = dynamics.Condition("J1", "official")
    untrained = dynamics.Condition("J2", "untrained")
    probes = samples.SUBSETS["probes"][1]
    # M3.1: official on S1, official and untrained on P4. Kind 0 is the empty cells.
    table, found = {}, {}
    for name, condition, count in (
        ("official_main", official, None),
        ("official_probe_set", official, probes),
        ("untrained_probe_set", untrained, probes),
    ):
        peers, clue_shares, cells = shares(condition, count)
        grids = index(condition.rows[: len(cells[0])])
        found[name] = share_table(peers, cells, grids, tests, seed)
        clue = share_table(clue_shares, cells, grids, tests, seed)
        table[name] = {
            "steps": list(jobs.POWERS),
            "axes": ["step", "layer", "head", "cell kind (empty, clue)"],
            "peer_share": table_of(*found[name][:3]),
            "clue_share": table_of(*clue[:3]),
        }
    values, low, high, _ = found["official_main"]
    untrained_values = found["untrained_probe_set"][0]
    rules = {}
    for step in RULE_STEPS:
        place = jobs.POWERS.index(step)
        for layer in range(2):
            for head in range(HEADS):
                at = (place, layer, head, 0)
                rules[f"step{step}_layer{layer + 1}_head{head}"] = {
                    "peer_share": dynamics.summary(values[at], low[at], high[at]),
                    "untrained_peer_share": float(untrained_values[at]),
                    "answer": peer_answer(low[at], high[at]),
                }
    base = solved_at_end("J8", "base")
    null = solved_at_end("J8", "batch250")
    cross = dynamics.cross_job_turnover("J8", "base", "J1", "official")
    clusters = pair_clusters(len(base))
    removed = {
        "read0": "all reads and all updates",
        "readswap": "the reads of the puzzle itself (replaced by the reads of its pair)",
        "peers": "the reads from the 60 non-peers",
        "nonpeers": "the reads from the 20 peers",
    } | {f"head{h}": f"the reads and writes of head {h}" for h in range(HEADS)}
    for name, text in removed.items():
        result = causal_rule(base, solved_at_end("J8", name), null, clusters, tests, seed, cross)
        rules[f"condition_{name}"] = result | {"removed_input": text}
    return {"table": table, "cross_job_differences": int(cross.sum()), "rules": rules}



def read_map(model, clues, step=MAP_STEP, cell=MAP_CELL):
    """Return the mean read share of `cell` on each cell (layers, HEADS, 81) and the reader count.

    The model does `step` - 1 steps on the CPU. In the next step, each layer gives the read weights
    of `cell`. The share of cell j is w_ij divided by the sum of the read weights of `cell`. The
    mean uses only the puzzles where `cell` is empty and has a read weight above 0.
    """
    sums = torch.zeros(model.layers, HEADS, 81, dtype=torch.float64)
    readers = torch.zeros(model.layers, HEADS, dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, len(clues), MAP_CHUNK):
            part = torch.from_numpy(np.asarray(clues[start : start + MAP_CHUNK]))
            v = v0 = model.embed(part)
            for _ in range(step - 1):
                v = model.step(v, v0)
            empty = part[:, cell] == 0
            for position in range(model.layers):
                record = {}
                v = layers.layer(model, v, position, record=record)
                weights = record["weights"][:, :, cell].double()  # (HEADS, n, 81)
                total = weights.sum(-1, keepdim=True)
                keep = (total[..., 0] > 0) & empty
                share = weights / torch.where(total > 0, total, torch.ones_like(total))
                sums[position] += (share * keep[..., None]).sum(1)
                readers[position] += keep.sum(1)
    return (sums / readers[..., None]).numpy(), readers.numpy()


def read_map_summary(model, clues):
    """Return the descriptive read map of question 3 for the puzzles `clues`."""
    share, readers = read_map(model, clues)
    return {
        "cell": MAP_CELL,
        "step": MAP_STEP,
        "puzzles": len(clues),
        "readers": readers.astype(int).tolist(),
        "axes": ["layer", "head", "cell"],
        "share": np.round(share, 5).tolist(),
    }

def activity(condition, count=None):
    """Return the active shares of x and y (steps, n, layers, HEADS, 2 kinds, 2) and cell counts."""
    active = condition["active_sum"].astype(np.float64)
    clues = condition.clues
    if count is not None:
        active, clues = active[:, :count], clues[:count]
    empty = (clues == 0).sum(axis=1).astype(float)
    return active, np.stack([empty, 81 - empty], axis=1)  # (n, 2 kinds)


def question_5_sparsity(index):
    """Return the sparse activity part of question 5 (M5.1, M5.2 and T1)."""
    seed, tests = samples.SEEDS["bootstrap"], TESTS_5
    probes = samples.SUBSETS["probes"][1]
    official = dynamics.Condition("J1", "official")
    untrained = dynamics.Condition("J2", "untrained")
    out = {"shares": {}}
    for name, condition, count in (
        ("official_main", official, None),
        ("official_probe_set", official, probes),
        ("untrained_probe_set", untrained, probes),
    ):
        active, kinds = activity(condition, count)
        # The mean over the heads. Each head has the same cells.
        mean = active.mean(axis=3)  # (steps, n, layers, 2 kinds, 2)
        cells = np.broadcast_to(kinds[None, :, None, :, None], mean.shape)
        grids = index(condition.rows[: mean.shape[1]])
        out["shares"][name] = {
            "steps": list(jobs.POWERS),
            "axes": ["step", "layer", "cell kind (empty, clue)", "neuron kind (x, y)"],
            "active_share": table_of(*share_table(mean, cells, grids, tests, seed)[:3]),
        }
    out["paper_value"] = "about 5% of y (section 1.3) and of x (section 4.1)"
    out["neurons"] = {
        "official_main": neuron_summary(jobs.folder() / "J1" / "official", None),
        "official_probe_set": neuron_summary(jobs.folder() / "J1" / "official", (0, probes)),
        "untrained_probe_set": neuron_summary(jobs.folder() / "J2" / "untrained", (0, probes)),
    }
    # T1: the contrast (official y share - untrained y share / 5) inside each resample.
    grids = index(official.rows[:probes])
    a_official, kinds = activity(official, probes)
    a_untrained, _ = activity(untrained, probes)
    columns = []
    for step in RULE_STEPS:
        place = jobs.POWERS.index(step)
        for values in (a_official, a_untrained):
            columns.append(values[place][:, :, :, 0, 1].mean(axis=(1, 2)))
    numerators = np.stack(columns, axis=1)
    denominators = np.repeat(kinds[:, :1], len(columns), axis=1)
    draws = stats.ratio_draws(numerators, denominators, grids, seed)
    values = stats.ratio(numerators, denominators)
    results = {}
    for number, step in enumerate(RULE_STEPS):
        first, second = 2 * number, 2 * number + 1
        low, high = stats.interval(draws[:, first] - draws[:, second] / 5, tests)
        results[str(step)] = {
            "official_y_share": float(values[first]),
            "untrained_y_share": float(values[second]),
            "official_minus_untrained_over_5": dynamics.summary(
                values[first] - values[second] / 5, low, high
            ),
        }
    answer = all(r["official_minus_untrained_over_5"]["high"] < 0 for r in results.values())
    out["rules"] = {"T1_sparse_against_the_untrained_model": {"steps": results, "answer": answer}}
    return out


def neuron_summary(path, positions):
    """Return the silent, rare and top neurons over the 12 statistics steps (M5.2)."""
    from bdh_sudoku.interpretability import trace

    counts = trace.load(path, "neuron_counts", positions).sum(axis=0)  # (layers, HEADS, 2, 2, n)
    with np.load(path / "puzzles.npz") as puzzles:
        total = len(puzzles["rows"])
    if positions is not None:
        total = min(positions[1], total) - positions[0]
    cells = total * 81 * len(jobs.POWERS)
    out = {}
    for layer in range(counts.shape[0]):
        for kind, name in ((0, "x"), (1, "y")):
            values = counts[layer, :, kind, 1].ravel()  # All cells, all heads.
            ordered = np.sort(values)[::-1]
            total_activity = ordered.sum()
            out[f"layer{layer + 1}_{name}"] = {
                "neurons": int(len(values)),
                "silent": int((values == 0).sum()),
                "rare": int((values < RARE * cells).sum()),
                "top_1_percent_share": float(ordered[: len(values) // 100].sum() / total_activity),
                "top_10_percent_share": float(ordered[: len(values) // 10].sum() / total_activity),
            }
    return out


def question_6(index):
    """Return the summary of question 6."""
    seed, tests = samples.SEEDS["bootstrap"], TESTS_6
    base = solved_at_end("J8", "base")
    null = solved_at_end("J8", "batch250")
    cross = dynamics.cross_job_turnover("J8", "base", "J1", "official")
    clusters = pair_clusters(len(base))
    rules, out = {}, {"cross_job_differences": int(cross.sum())}
    # M6.1 and T1 to T3: the number of layers in each step.
    curves = {}
    for k in (1, 3, 4):
        condition = dynamics.Condition("J9", f"K{k}")
        correct = condition["correct"]
        steps = np.arange(384 // k, len(correct) + 1, 384 // k)
        curves[f"K{k}"] = {
            "passes": (k * steps).tolist() + [k * len(correct)],
            "solved_share": [float((correct[s - 1] == 81).mean()) for s in steps]
            + [float((correct[-1] == 81).mean())],
        }
        rules[f"T_layers_per_step_{k}"] = causal_rule(
            base, solved_at_end("J9", f"K{k}"), null, clusters, tests, seed, cross
        )
    base_correct = dynamics.Condition("J8", "base")["correct"]
    steps = np.arange(192, len(base_correct) + 1, 192)
    curves["K2"] = {
        "passes": (2 * steps).tolist() + [2 * len(base_correct)],
        "solved_share": [float((base_correct[s - 1] == 81).mean()) for s in steps]
        + [float((base_correct[-1] == 81).mean())],
    }
    out["layer_count_curves"] = curves
    if all(rules[f"T_layers_per_step_{k}"]["needed"] for k in (1, 3, 4)):
        out["layer_count_answer"] = "the model is tuned to 2 layers per step"
    # M6.2 and T4 to T15: one head off in one layer.
    solved = {}
    for layer in (1, 2):
        for head in range(HEADS):
            name = f"layer{layer}_head{head}"
            solved[name] = solved_at_end("J9", name)
            rules[f"T_{name}_off"] = causal_rule(
                base, solved[name], null, clusters, tests, seed, cross
            )
    turnover = (base != null).astype(float)
    different_jobs = []
    for head in range(HEADS):
        first, second = solved[f"layer1_head{head}"], solved[f"layer2_head{head}"]
        numerators = np.stack([first, second, turnover, cross], axis=1).astype(float)
        draws = stats.ratio_draws(numerators, np.ones_like(numerators), clusters, seed)
        values = stats.ratio(numerators, np.ones_like(numerators))
        d = values[0] - values[1]
        sign = 1.0 if d >= 0 else -1.0
        d_low, d_high = stats.interval(draws[:, 0] - draws[:, 1], tests)
        result = {"difference": dynamics.summary(d, d_low, d_high)}
        lows = []
        for column, name in ((2, "batch250"), (3, "cross_job")):
            contrast = sign * (draws[:, 0] - draws[:, 1]) - draws[:, column]
            c_low, c_high = stats.interval(contrast, tests)
            result[f"against_{name}"] = dynamics.summary(sign * d - values[column], c_low, c_high)
            lows.append(c_low)
        holds = bool((d_low > 0.01 or d_high < -0.01) and min(lows) > 0)
        rules[f"T_head{head}_layer1_against_layer2"] = result | {"answer": holds}
        different_jobs.append(holds)
    # M6.3: the readout after layer 1 against the answer after the step.
    official = dynamics.Condition("J1", "official")
    lens = official["lens"][:, :, 0]  # (steps, n, 81)
    step_answers = official.at("answers", list(jobs.POWERS))
    empty = official.clues == 0
    grids = index(official.rows)
    counts = np.stack([
        ((lens == official.solutions) & empty).sum(axis=-1),
        ((lens == step_answers) & empty).sum(axis=-1),
        ((step_answers == official.solutions) & empty).sum(axis=-1),
    ], axis=-1).astype(float)  # (steps, n, 3)
    cells = np.broadcast_to(empty.sum(axis=-1)[None, :, None], counts.shape).astype(float)
    lens_table = share_table(counts, cells, grids, tests, seed)[:3]
    out["readout_after_layer_1"] = {
        "steps": list(jobs.POWERS),
        "axes": ["step", "share of empty cells (right after layer 1, same as the step answer, "
                 "right after the step)"],
        "shares": table_of(*lens_table),
    }
    # M6.4 and T16 to T23: the peer share of layer 1 against layer 2 for each head.
    peers, _, cells = shares(official)
    for step in RULE_STEPS:
        place = jobs.POWERS.index(step)
        for head in range(HEADS):
            numerators = peers[place][:, :, head, 0]  # (n, layers)
            denominators = cells[place][:, :, head, 0]
            draws = stats.ratio_draws(numerators, denominators, grids, seed)
            low, high = stats.interval(draws[:, 0] - draws[:, 1], tests)
            values = stats.ratio(numerators, denominators)
            holds = bool(low > 0.10 or high < -0.10)
            rules[f"T_step{step}_head{head}_peer_share_layer1_minus_layer2"] = {
                "difference": dynamics.summary(values[0] - values[1], low, high),
                "answer": holds,
            }
            different_jobs.append(holds)
    out["rules"] = rules
    out["layers_do_different_jobs"] = any(different_jobs)
    return out
