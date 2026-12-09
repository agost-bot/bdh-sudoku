"""Trace recording for the rule-based copy study.

Records `correct` `(steps, n)` at every step `1..steps`, plus `answers` `(len(recorded), n, 81)`
and 9-digit softmax `confidences` `(len(recorded), n, 81, 9)` at each step in `recorded_steps`.
Each completed batch is saved atomically to `batches/<first:07d>.npz` so interrupted runs resume
cleanly without recomputing completed batches.
"""

import json
import os
import time

import numpy as np
import torch

from bdh_sudoku.score import number_format, puzzle_batches


@torch.no_grad()
def run_batch(model, step_function, clues, solutions, count, steps, recorded_steps):
    """Run one padded batch for `steps` steps and return numpy arrays for the first `count` rows."""
    device = clues.device
    recorded_set = set(recorded_steps)
    correct = torch.zeros(steps, len(clues), dtype=torch.uint8, device=device)
    answers, confidences = [], []

    with number_format(device):
        v = v0 = model.embed(clues)
        for step in range(1, steps + 1):
            v = step_function(v, v0)
            logits = model.logits(v)
            answer = (logits.argmax(-1) + 1).byte()
            correct[step - 1] = (answer == solutions).sum(-1).byte()
            if step in recorded_set:
                probs = logits.float().softmax(dim=-1)
                answers.append(answer[:count].cpu())
                confidences.append(probs[:count].cpu())

    return {
        "correct": correct[:, :count].cpu().numpy(),
        "answers": torch.stack(answers).numpy().astype(np.uint8),
        "confidences": torch.stack(confidences).numpy().astype(np.float32),
    }


def save_batch(path, values):
    """Save one completed batch atomically."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as file:
        np.savez(file, **values)
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)


def run_set(folder, model, step_function, clues, solutions, steps, recorded_steps, batch_size,
            should_stop):
    """Save all batches of a trace. Skip already saved batches. Return True if complete."""
    (folder / "batches").mkdir(parents=True, exist_ok=True)
    pairs = zip(puzzle_batches(clues, batch_size), puzzle_batches(solutions, batch_size), strict=True)
    for (first, count, clue_batch), (_, _, sol_batch) in pairs:
        path = folder / "batches" / f"{first:07d}.npz"
        if path.exists():
            continue
        if should_stop():
            return False
        start = time.monotonic()
        values = run_batch(
            model, step_function, clue_batch, sol_batch, count, steps, recorded_steps
        )
        save_batch(path, values)
        line = {"update": first // batch_size + 1, "seconds": time.monotonic() - start}
        with open(folder / "speed.jsonl", "a") as file:
            file.write(json.dumps(line) + "\n")
    return True


def load(folder, name):
    """Load and concatenate one array across all batch files along the puzzle axis (axis 1)."""
    parts = []
    for path in sorted((folder / "batches").glob("*.npz")):
        with np.load(path) as batch:
            parts.append(batch[name])
    return np.concatenate(parts, axis=1)
