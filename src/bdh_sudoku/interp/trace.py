"""The trace of the model on a set of puzzles. The study jobs use it on the GPU.

The trace does the steps in batches, with the numbers of the scores (`score.batch_answers`): the
number format bf16, batches of 1,000 puzzles and empty puzzles that fill the last batch. The step
function can be `model.step` or a step with a change (`layers.step`).

For each puzzle, a trace can keep these values (`Spec` selects them):

- At each step: the correct cells and the correct empty cells.
- At each step, optional: the conflicts and the state change. A conflict is a pair of peers that
  show the same digit. A cell shows its clue or, if it has no clue, its answer. The state change is
  the mean over the cells of the length of v_t - v_(t-1).
- At the answer steps: the answers, the runner-up digits and the log confidences (float32). The
  runner-up digit of a cell has the largest logit of the other 8 digits. The confidence of a cell is
  the probability of its answer. Its log does not round to 0 when the probability is near 1.
- At the state steps, for the first `state_rows` puzzles of the set: the state v after the step.
- At the statistics steps: values of the read and of the neurons (see `layer_statistics`). A second
  pass of the step in eager mode makes them. This pass does not change the trace.
- At the synapse step: the synapse values of selected neurons (see `synapses`), as float16. If a
  value is larger than float16 permits, the trace stops with an error.

Each complete batch goes into its own file. A new start of the same trace skips the saved batches.
"""

import dataclasses
import json
import os
import time

import numpy as np
import torch

from bdh_sudoku.interp.layers import PEER_MASK, PEERS, Change, layer, layer_count
from bdh_sudoku.model import HEADS, layer_norm
from bdh_sudoku.score import BATCH_SIZE, number_format, puzzle_batches

STATS_CHUNK = 250  # The puzzles in one part of the eager pass.
FLOAT16_MAX = 65_504.0


@dataclasses.dataclass(frozen=True)
class Spec:
    """The steps and the values of a trace."""

    steps: int
    answer_steps: tuple = ()
    state_steps: tuple = ()
    state_rows: int = 0
    stats_steps: tuple = ()
    conflicts: bool = False
    state_change: bool = False
    synapse_step: int | None = None
    batch_size: int = BATCH_SIZE

    def __post_init__(self):
        for steps in (self.answer_steps, self.state_steps, self.stats_steps):
            if list(steps) != sorted(set(steps)) or any(not 1 <= s <= self.steps for s in steps):
                raise ValueError("Each list of steps must be sorted, different and in 1 to steps.")


def log_confidence(logits, answer):
    """Return the log of the probability of the answer (n, 81) as float32.

    The value is -log(1 + sum of exp(l - l_answer)) over the other 8 digits, in float64. Thus it
    does not round to 0 when the probability is near 1.
    """
    values = logits.double()
    winner = values.gather(-1, answer.long()[..., None] - 1)
    others = (values - winner).exp().sum(-1) - 1  # The answer adds exp(0) = 1.
    return (-torch.log1p(others.clamp(min=0))).float()


def conflicts(clues, answers):
    """Return the number of peer pairs (n) that show the same digit."""
    shown = torch.where(clues > 0, clues, answers)
    peers = torch.from_numpy(PEERS).to(clues.device)
    return (shown[:, peers] == shown[:, :, None]).sum((1, 2)) // 2


def layer_statistics(model, v, v0, clues, change, neuron_counts):
    """Do one step in eager mode and return the statistics of each puzzle.

    The statistics of each layer and head, for empty cells (kind 0) and clue cells (kind 1):

    - `share_sum` (n, layers, HEADS, 2 kinds, 2 masks): the sum over the cells of the share of the
      read weight from the peers (mask 0) and from the clue cells (mask 1).
    - `read_cells` (n, layers, HEADS, 2 kinds): the cells with a read weight above 0. Only these
      cells have a share.
    - `active_sum` (n, layers, HEADS, 2 kinds, 2): the sum over the cells of the share of the
      neurons with x > 0 (0) and y > 0 (1).
    - `lens` (n, layers - 1, 81): the answers after each layer except the last, as if the step
      ended there: the readout of LN(v_layer + v0).
    - `step_answers` (n, 81): the answers after the step in eager mode. They must agree with the
      answers of the compiled step on almost all cells.

    The function adds the cells with x > 0 and y > 0 of each neuron to `neuron_counts`, an array
    (layers, HEADS, 2 for x and y, 2 for empty cells and all cells, neurons) of this step.
    """
    layers = layer_count(model, change)
    n = len(v)
    empty = (clues == 0).float()
    kinds = torch.stack([empty, 1 - empty], dim=1)  # (n, 2, 81)
    peers = torch.from_numpy(PEER_MASK).to(v.device).float()
    clue_mask = (clues > 0).float()
    out = {
        "share_sum": torch.zeros(n, layers, HEADS, 2, 2, device=v.device),
        "read_cells": torch.zeros(n, layers, HEADS, 2, device=v.device),
        "active_sum": torch.zeros(n, layers, HEADS, 2, 2, device=v.device),
        "lens": torch.zeros(n, max(layers - 1, 0), 81, dtype=torch.uint8, device=v.device),
    }
    for position in range(layers):
        record = {}
        v = layer(model, v, position, change, record)
        if position < layers - 1:
            out["lens"][:, position] = (model.logits(layer_norm(v + v0)).argmax(-1) + 1).byte()
        with torch.autocast(v.device.type, enabled=False):
            weights = record["weights"].float()  # (HEADS, n, 81, 81)
            total = weights.sum(-1)
            has_read = total > 0
            safe = torch.where(has_read, total, torch.ones_like(total))
            for mask, other in enumerate((peers[None, None], clue_mask[None, :, None, :])):
                share = torch.where(has_read, (weights * other).sum(-1) / safe, 0.0)
                summed = torch.einsum("hnc,nkc->nhk", share, kinds)
                out["share_sum"][:, position, :, :, mask] = summed
            out["read_cells"][:, position] = torch.einsum("hnc,nkc->nhk", has_read.float(), kinds)
            for index, values in enumerate((record["x"], record["y"])):
                active = (values > 0).float()
                out["active_sum"][:, position, :, :, index] = torch.einsum(
                    "hnc,nkc->nhk", active.mean(-1), kinds
                )
                counts = torch.einsum("hncm,nc->hm", active, empty)
                neuron_counts[position, :, index, 0] += counts.double()
                neuron_counts[position, :, index, 1] += active.sum((1, 2)).double()
    out["step_answers"] = (model.logits(layer_norm(v + v0)).argmax(-1) + 1).byte()
    return out


def synapses(model, v, change, y_index, x_index):
    """Do one step in eager mode and return the synapse values of each puzzle.

    For a puzzle, layer and head, sigma = the sum over the 81 cells of y x^T. `y_index` (layers,
    HEADS, k) selects the y neurons of each layer and head. `x_index` is a dict of choices, each
    (layers, HEADS, k), that selects the x neurons. The result has one array
    (n, layers, HEADS, k, k) for each choice.
    """
    layers = layer_count(model, change)
    rows = torch.arange(HEADS, device=v.device)[:, None]
    out = {name: [] for name in x_index}
    for position in range(layers):
        record = {}
        v = layer(model, v, position, change, record)
        with torch.autocast(v.device.type, enabled=False):
            y_neurons = torch.as_tensor(y_index[position], device=v.device)
            y = record["y"][rows, :, :, y_neurons].float()
            # Advanced indexing puts the selected neurons in front: (HEADS, k, n, 81).
            for name, index in x_index.items():
                x_neurons = torch.as_tensor(index[position], device=v.device)
                x = record["x"][rows, :, :, x_neurons].float()
                out[name].append(torch.einsum("hinc,hjnc->nhij", y, x))
    return {name: torch.stack(values, dim=1) for name, values in out.items()}


@torch.no_grad()
def run_batch(model, step_function, clues, solutions, count, first, spec, change, extra=None):
    """Return the values (numpy arrays) of the first `count` puzzles of one batch.

    `clues` and `solutions` (batch, 81) are on the device. `first` is the position of the batch in
    the set. `extra` can have `neuron_counts` and the synapse neurons `y_index` and `x_index`.
    """
    extra = extra or {}
    device = clues.device
    steps = spec.steps
    per_step = {
        "correct": torch.zeros(steps, len(clues), dtype=torch.uint8, device=device),
        "correct_empty": torch.zeros(steps, len(clues), dtype=torch.uint8, device=device),
    }
    if spec.conflicts:
        per_step["conflicts"] = torch.zeros(steps, len(clues), dtype=torch.int16, device=device)
    if spec.state_change:
        shape = (steps, len(clues))
        per_step["state_change"] = torch.zeros(shape, dtype=torch.float16, device=device)
    answers, runners_up, log_confidences, states, statistics, sigma = [], [], [], [], [], None
    state_count = max(0, min(count, spec.state_rows - first))
    empty = clues == 0
    # The eager passes use only the puzzles of the set, not the empty puzzles that fill the batch.
    chunks = [slice(i, min(i + STATS_CHUNK, count)) for i in range(0, count, STATS_CHUNK)]
    with number_format(device):
        v = v0 = model.embed(clues)
        for step in range(1, steps + 1):
            if step in spec.stats_steps:
                counts = extra["neuron_counts"][spec.stats_steps.index(step)]
                parts = [
                    layer_statistics(model, v[part], v0[part], clues[part], change, counts)
                    for part in chunks
                ]
                statistics.append({key: torch.cat([p[key] for p in parts]) for key in parts[0]})
            if step == spec.synapse_step:
                parts = [
                    synapses(model, v[part], change, extra["y_index"], extra["x_index"])
                    for part in chunks
                ]
                sigma = {key: torch.cat([p[key] for p in parts]) for key in parts[0]}
            new = step_function(v, v0)
            if spec.state_change:
                change_size = (new.float() - v.float()).norm(dim=-1).mean(-1)
                per_step["state_change"][step - 1] = change_size.half()
            v = new
            logits = model.logits(v)
            answer = (logits.argmax(-1) + 1).byte()
            right = answer == solutions
            per_step["correct"][step - 1] = right.sum(-1).byte()
            per_step["correct_empty"][step - 1] = (right & empty).sum(-1).byte()
            if spec.conflicts:
                per_step["conflicts"][step - 1] = conflicts(clues, answer).short()
            if step in spec.answer_steps:
                # The runner-up is the largest logit of the other 8 digits, also after a tie.
                others = logits.float().scatter(-1, answer.long()[..., None] - 1, -torch.inf)
                answers.append(answer)
                runners_up.append((others.argmax(-1) + 1).byte())
                log_confidences.append(log_confidence(logits, answer))
            if step in spec.state_steps and state_count:
                states.append(v[:state_count].half())

    def numpy(tensor):
        return tensor.cpu().numpy()

    out = {name: numpy(values[:, :count]) for name, values in per_step.items()}
    if answers:
        out["answers"] = numpy(torch.stack(answers)[:, :count])
        out["runners_up"] = numpy(torch.stack(runners_up)[:, :count])
        out["log_confidences"] = numpy(torch.stack(log_confidences)[:, :count])
    if states:
        out["states"] = numpy(torch.stack(states))
    for key in statistics[0] if statistics else ():
        out[key] = numpy(torch.stack([s[key] for s in statistics]))
    for name, values in (sigma or {}).items():
        if values.abs().max() > FLOAT16_MAX:
            raise OverflowError(f"A synapse value of {name} is too large for float16.")
        out[f"sigma_{name}"] = numpy(values.half())
    return out


def save_batch(path, values):
    """Save a complete batch. A file with its final name is complete and on the disk."""
    new = path.with_suffix(".tmp")
    with open(new, "wb") as file:
        np.savez(file, **values)
        file.flush()
        os.fsync(file.fileno())
    new.replace(path)


def run_set(folder, model, step_function, clues, solutions, spec, change, should_stop, extra=None):
    """Save the values of each batch of a set. Skip the saved batches.

    Return True if all batches are complete. If `should_stop` returns True before a batch, return
    False. The neuron counts (statistics steps, layers, HEADS, 2, 2, neurons) of each batch go into
    its file.
    """
    (folder / "batches").mkdir(parents=True, exist_ok=True)
    extra = dict(extra or {})
    size = spec.batch_size
    pairs = zip(puzzle_batches(clues, size), puzzle_batches(solutions, size), strict=True)
    for (first, count, batch), (_, _, solution_batch) in pairs:
        path = folder / "batches" / f"{first:07d}.npz"
        if path.exists():
            continue
        if should_stop():
            return False
        start = time.monotonic()
        if spec.stats_steps:
            neurons = model.D_x.shape[-1]
            layers = layer_count(model, change)
            shape = (len(spec.stats_steps), layers, HEADS, 2, 2, neurons)
            extra["neuron_counts"] = torch.zeros(shape, dtype=torch.float64, device=batch.device)
        values = run_batch(
            model, step_function, batch, solution_batch, count, first, spec, change, extra
        )
        if spec.stats_steps:
            values["neuron_counts"] = extra["neuron_counts"].cpu().numpy()
        save_batch(path, values)
        line = {"update": first // spec.batch_size + 1, "seconds": time.monotonic() - start}
        with open(folder / "speed.jsonl", "a") as file:
            file.write(json.dumps(line) + "\n")
    return True


def load(folder, name, positions=None):
    """Return the joined values of one name from the batch files of a set, in the order of the set.

    The puzzle axis is axis 0 for the synapse values and axis 1 for all other values. The value
    `neuron_counts` is the sum over the batches. `positions` (start, stop) selects the batches
    whose first puzzle is in this range of the set. By default, the function uses all batches.
    """
    parts = []
    for path in sorted((folder / "batches").glob("*.npz")):
        if positions is not None and not positions[0] <= int(path.stem) < positions[1]:
            continue
        with np.load(path) as batch:
            if name in batch.files:
                parts.append(batch[name])
    if name == "neuron_counts":
        return np.sum(parts, axis=0)
    return np.concatenate(parts, axis=0 if name.startswith("sigma_") else 1)
