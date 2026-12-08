"""These tests cover the conditions and the jobs of the interpretability study on the CPU."""

import json

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku import evaluate, run_training, split
from bdh_sudoku.grid import UNITS
from bdh_sudoku.interpretability import conditions, jobs, samples, trace
from bdh_sudoku.interpretability.conditions import Condition
from bdh_sudoku.interpretability.layers import Change
from bdh_sudoku.model import BDH


@pytest.fixture(scope="module")
def puzzles():
    solutions = random_solutions(6, seed=1)
    return random_clues(solutions, seed=2), solutions


@pytest.fixture(scope="module")
def model():
    return BDH(2, torch.Generator().manual_seed(7)).requires_grad_(False)


def test_hint_one(puzzles):
    clues, solutions = puzzles
    new = conditions.hint_one(clues, solutions, 1)
    added = (new != clues)
    assert (added.sum(axis=1) == 1).all()
    assert (clues[added] == 0).all() and (new[added] == solutions[added]).all()
    assert np.array_equal(new, conditions.hint_one(clues, solutions, 1))
    assert not np.array_equal(new, conditions.hint_one(clues, solutions, 2))


def test_hint_by_confidence(puzzles):
    clues, solutions = puzzles
    clues = clues[:3].copy()
    solutions = solutions[:3]
    answers = solutions.copy()
    log_confidences = np.full((3, 81), -0.5, dtype=np.float32)
    empty = [np.flatnonzero(row == 0) for row in clues]
    # Puzzle 0: two wrong cells. The second has the larger confidence.
    a, b = empty[0][:2]
    answers[0, [a, b]] = solutions[0, [a, b]] % 9 + 1
    log_confidences[0, a], log_confidences[0, b] = -0.3, -0.1
    # Puzzle 1: two wrong cells with the same confidence. The lower cell gets the digit.
    c, d = empty[1][:2]
    answers[1, [c, d]] = solutions[1, [c, d]] % 9 + 1
    log_confidences[1, [c, d]] = -0.2
    # Puzzle 2: no wrong cell.
    new, changed = conditions.hint_by_confidence(clues, solutions, answers, log_confidences, True)
    assert changed.tolist() == [True, True, False]
    assert np.flatnonzero(new[0] != clues[0]).tolist() == [b]
    assert np.flatnonzero(new[1] != clues[1]).tolist() == [c]
    assert np.array_equal(new[2], clues[2])
    low, _ = conditions.hint_by_confidence(clues, solutions, answers, log_confidences, False)
    assert np.flatnonzero(low[0] != clues[0]).tolist() == [a]


def test_symmetric(puzzles):
    clues, solutions = puzzles
    new_clues, new_solutions = conditions.symmetric(clues, solutions)
    assert not np.array_equal(new_clues, clues)
    assert ((new_clues == 0) | (new_clues == new_solutions)).all()
    assert ((new_clues > 0).sum(axis=1) == (clues > 0).sum(axis=1)).all()
    for solution in new_solutions:
        for unit in UNITS:
            assert sorted(solution[unit]) == list(range(1, 10))
    again = conditions.symmetric(clues, solutions)
    assert np.array_equal(again[0], new_clues)


@torch.no_grad()
def test_step_functions_on_the_cpu(model, puzzles):
    clues = torch.from_numpy(puzzles[0]).long()
    v = v0 = model.embed(clues)
    cpu = torch.device("cpu")
    assert conditions.step_function(model, Condition("a"), cpu) == model.step
    copy = conditions.step_function(model, Condition("b", copy=True), cpu)
    assert torch.equal(copy(v, v0), model.step(v, v0))
    swap = conditions.step_function(model, Condition("s", change=Change(swap=True)), cpu)
    assert not torch.equal(swap(v, v0), model.step(v, v0))


class TinyTraining(samples.Training):
    """Six made-up training puzzles, rows 0 to 5, each on its own grid."""

    def __init__(self, clues, solutions):
        self.puzzles = type("Puzzles", (), {"clues": clues, "solutions": solutions})()
        self.rows = np.arange(len(clues))
        self.held_out = np.array([], dtype=np.int64)
        self.grids = np.arange(len(clues))
        self.groups = np.zeros(len(clues), dtype=np.int8)
        self.parts = np.zeros(len(clues), dtype=np.int8)


@pytest.fixture
def runs(tmp_path, monkeypatch, model):
    monkeypatch.setattr(run_training, "RUNS", tmp_path)
    monkeypatch.setattr(jobs, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(jobs, "load_model", lambda kind: model)
    monkeypatch.setattr(jobs, "versions", lambda: {"gpu": "cpu"})
    monkeypatch.setattr(jobs.signal, "signal", lambda *args: None)  # Keep the handlers of pytest.
    return tmp_path


@torch.no_grad()
def test_prepare_work_and_hints(runs, puzzles, model):
    clues, solutions = puzzles
    training = TinyTraining(clues, solutions)
    rows = np.arange(6)
    spec = trace.Spec(steps=3, answer_steps=(3,), batch_size=4)
    path = jobs.prepare("J7", jobs.Item(Condition("CF_base", batch_size=4), rows, spec), training)
    jobs.work(path)
    assert json.loads((path / "complete.json").read_text())["puzzles"] == 6
    v = v0 = model.embed(torch.from_numpy(clues))
    for _ in range(3):
        v = model.step(v, v0)
    assert np.array_equal(trace.load(path, "answers")[0], (model.logits(v).argmax(-1) + 1).numpy())
    # The same folder with other settings is an error.
    other = trace.Spec(steps=4, answer_steps=(4,), batch_size=4)
    with pytest.raises(RuntimeError):
        jobs.prepare("J7", jobs.Item(Condition("CF_base", batch_size=4), rows, other), training)
    # The hint by confidence uses the base run of the same job.
    hint = Condition("CF_hint_conf", batch_size=4, puzzles="hint_conf")
    hint_path = jobs.prepare("J7", jobs.Item(hint, rows, spec, base="CF_base"), training)
    with np.load(hint_path / "puzzles.npz") as saved:
        added = (saved["clues"] != clues).sum(axis=1)
        assert (added == saved["changed"]).all()
    record = json.loads((hint_path / "job.json").read_text())
    assert jobs.condition_of(record) == hint and jobs.spec_of(record) == spec


def test_condition_of_a_saved_change():
    condition = Condition("layer2_head1", change=Change(layer_heads_off=((1, 1),), heads_off=(2,)))
    record = json.loads(json.dumps({"condition": jobs.dataclasses.asdict(condition)}))
    assert jobs.condition_of(record) == condition


def save_condition(path, answer_steps, answers, rows=None, solutions=None, **values):
    """Save a made-up condition folder with one batch file."""
    (path / "batches").mkdir(parents=True)
    (path / "job.json").write_text(json.dumps({"spec": {"answer_steps": answer_steps}}))
    trace.save_batch(path / "batches" / "0000000.npz", {"answers": answers, **values})
    if rows is not None:
        np.savez(path / "puzzles.npz", rows=rows, solutions=solutions)


def test_checks_against_the_reference(runs, puzzles):
    _, solutions = puzzles
    main = np.arange(100, 106)
    samples_folder = runs / "interp" / "samples"
    samples_folder.mkdir(parents=True)
    np.save(samples_folder / "main.npy", main)
    record = {"main": {"sha256": samples.checksum(main)}}
    (samples_folder / "samples.json").write_text(json.dumps(record))
    reference = np.stack([solutions])  # J1 has the answers at step 2,048 for all 6 puzzles.
    reference_path = runs / "interp" / "J1" / "official"
    save_condition(reference_path, [2_048], reference)
    rows = main[[4, 1, 2]]
    answers = solutions[[4, 1, 2]].copy()
    answers[1, 0] = answers[1, 0] % 9 + 1  # One different answer: a lost puzzle.
    base = runs / "interp" / "J8" / "base"
    save_condition(base, [2_048], answers[None], rows, solutions[[4, 1, 2]])
    long = runs / "interp" / "J6" / "official"
    save_condition(long, [2_048], reference, main, solutions)
    # The checks need complete conditions. J6 runs before J1, so the J1 checks have it.
    assert jobs.checks("J6") == {}
    for path in (reference_path, base, long):
        (path / "complete.json").write_text("{}")
    expected = {"different_answers": 1, "solved_only_here": 0, "solved_only_in_reference": 1}
    assert jobs.checks("J8") == {"J8_base_against_J1": expected}
    found = jobs.checks("J1")
    assert set(found) == {"J8_base_against_J1", "J6_official_against_J1"}
    assert found["J6_official_against_J1"]["different_answers"] == 0


def test_j0_passes():
    found = {"a_against_saved_score": 0, "b_against_a": 0,
             "eager_cell_agreement": {"8": 0.9995, "2048": 1.0}}
    assert jobs.j0_passes(found)
    assert not jobs.j0_passes(found | {"a_against_saved_score": 1})
    assert not jobs.j0_passes(found | {"eager_cell_agreement": {"8": 0.99, "2048": 1.0}})


def test_synapse_neurons_use_only_the_neuron_puzzles(runs):
    result = runs / "interp" / "J1" / "official"
    (result / "batches").mkdir(parents=True)
    shape = (len(jobs.POWERS), 2, 4, 2, 2, 300)
    for first in (0, 8_000, 11_000, 12_000):
        counts = np.zeros(shape)
        if first in (8_000, 11_000):
            # Neurons 0 to 199 have activity at step 2,048. The most active neurons are the last.
            counts[-1, :, :, :, 1, :200] = np.arange(200) + 1
        else:
            counts[-1, :, :, :, 1, 250:] = 1_000  # These puzzles must not count.
        trace.save_batch(result / "batches" / f"{first:07d}.npz", {"neuron_counts": counts})
    chosen = jobs.synapse_neurons("official")
    assert chosen["y_index"].shape == (2, 4, 128)
    assert set(chosen["y_index"][0, 0]) == set(range(72, 200))
    assert set(chosen["x_index"]["top"][1, 3]) == set(range(72, 200))
    assert set(chosen["x_index"]["random"].ravel()) <= set(range(200))


def test_job_zero_items(monkeypatch):
    monkeypatch.setattr(split, "load_split", lambda *args: ({}, None, None))
    monkeypatch.setattr(evaluate, "training_rows", lambda arrays: np.arange(10))
    items = jobs.job_items("J0", type("Args", (), {"split": None})())
    assert [item.condition.name for item in items] == ["a", "b", "c"]
    assert all(len(item.spec.answer_steps) == 37 and item.spec.steps == 2_048 for item in items)
    assert items[0].spec.stats_steps == (8, 2_048) and items[1].spec.stats_steps == ()
    assert items[1].condition.copy and items[2].spec.batch_size == 250


def test_windows():
    assert jobs.window(10) == tuple(range(1, 11))
    assert jobs.window(2_048) == tuple(range(1_985, 2_049))
    assert jobs.steps_of(jobs.window(70), jobs.every(64, 200)) == tuple(range(7, 71)) + (128, 192)
