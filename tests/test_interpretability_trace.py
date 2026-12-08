"""These tests cover the layer copy and the trace of the interpretability study on the CPU."""

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku.grid import UNITS
from bdh_sudoku.interpretability import layers, trace
from bdh_sudoku.interpretability.layers import PEER_MASK, PEERS, Change
from bdh_sudoku.model import BDH, layer_norm


@pytest.fixture(scope="module")
def model():
    return BDH(2, torch.Generator().manual_seed(5)).requires_grad_(False)


@pytest.fixture(scope="module")
def puzzles():
    rng = np.random.default_rng(3)
    solutions = random_solutions(5, rng)
    clues = random_clues(solutions, rng)
    return torch.from_numpy(clues).long(), torch.from_numpy(solutions).long()


def test_peers():
    assert PEERS.shape == (81, 20)
    for cell in range(81):
        same_unit = {other for unit in UNITS if cell in unit for other in unit} - {cell}
        assert set(PEERS[cell]) == same_unit
    assert (PEER_MASK == PEER_MASK.T).all()


@torch.no_grad()
def test_layer_with_no_change_is_the_model_layer(model, puzzles):
    v = model.embed(puzzles[0])
    for _ in range(3):
        expected = model.layer(v)
        assert torch.equal(layers.layer(model, v), expected)
        v = expected
    v0 = model.embed(puzzles[0])
    assert torch.equal(layers.step(model, v, v0), model.step(v, v0))


def slow_read(model, v, change, position=0):
    """Return the read a (HEADS, n, 81, D) with loops over the cells."""
    x = torch.relu(torch.einsum("ncd,hdm->hncm", v, model.D_x))
    keep = layers.head_keep(change, position, x.device, x.dtype)
    if keep is not None:
        x = x * keep[:, None, None, None]
    n = len(v)
    a = torch.zeros(x.shape[0], n, 81, v.shape[-1], dtype=torch.float64)
    for b in range(n):
        source = b ^ 1 if change.swap else b
        for i in range(81):
            for j in range(81):
                if j == i:
                    continue
                if change.read == "zero":
                    continue
                if change.read == "peers" and not PEER_MASK[i, j]:
                    continue
                if change.read == "nonpeers" and PEER_MASK[i, j]:
                    continue
                w = (x[:, b, i].double() * x[:, source, j].double()).sum(-1)
                a[:, b, i] += w[:, None] * v[source, j].double()[None]
    return a


@pytest.mark.parametrize(
    "change",
    [
        Change(),
        Change(read="peers"),
        Change(read="nonpeers"),
        Change(read="zero"),
        Change(swap=True),
        Change(heads_off=(1,)),
        Change(layer_heads_off=((0, 2),)),
    ],
)
@torch.no_grad()
def test_read_changes(model, puzzles, change):
    v = model.embed(puzzles[0][:4])
    record = {}
    layers.layer(model, v, 0, change, record)
    source = v[[1, 0, 3, 2]] if change.swap else v
    a = record["weights"] @ source
    assert torch.allclose(a.double(), slow_read(model, v, change), rtol=1e-5, atol=1e-3)


@torch.no_grad()
def test_layer_head_off_only_in_its_layer(model, puzzles):
    v = model.embed(puzzles[0][:2])
    change = Change(layer_heads_off=((1, 3),))
    first, second = {}, {}
    layers.layer(model, v, 0, change, first)
    layers.layer(model, v, 1, change, second)
    assert first["x"][3].abs().sum() > 0
    assert second["x"][3].abs().sum() == 0
    assert torch.equal(layers.layer(model, v, 0, change), model.layer(v))


@torch.no_grad()
def test_read_zero_keeps_the_state(model, puzzles):
    v = model.embed(puzzles[0][:2])
    assert torch.allclose(layers.layer(model, v, 0, Change(read="zero")), layer_norm(v))


def test_layer_count(model):
    assert layers.layer_count(model, Change()) == 2
    assert layers.layer_count(model, Change(layers=3)) == 3


def test_conflicts(puzzles):
    clues, solutions = puzzles
    assert trace.conflicts(clues, solutions).tolist() == [0] * len(clues)
    answers = solutions.clone()
    rng = np.random.default_rng(1)
    answers[clues == 0] = torch.from_numpy(rng.integers(1, 10, int((clues == 0).sum())))
    expected = []
    for clue, answer in zip(clues, answers, strict=True):
        shown = torch.where(clue > 0, clue, answer)
        pairs = sum(shown[i] == shown[j] for i in range(81) for j in PEERS[i] if j > i)
        expected.append(int(pairs))
    assert trace.conflicts(clues, answers).tolist() == expected


@torch.no_grad()
def test_trace_counts_and_answers(model, puzzles, tmp_path):
    clues, solutions = puzzles
    spec = trace.Spec(steps=4, answer_steps=(2, 4), state_steps=(1, 3), state_rows=4,
                      stats_steps=(1, 4), conflicts=True, state_change=True, batch_size=3)
    done = trace.run_set(
        tmp_path, model, model.step, clues, solutions, spec, Change(), lambda: False
    )
    assert done
    count = len(clues)
    correct = trace.load(tmp_path, "correct")
    answers = trace.load(tmp_path, "answers")
    runners_up = trace.load(tmp_path, "runners_up")
    log_confidences = trace.load(tmp_path, "log_confidences")
    found_conflicts = trace.load(tmp_path, "conflicts")
    states = trace.load(tmp_path, "states")
    assert correct.shape == (4, count) and answers.shape == (2, count, 81)
    assert log_confidences.dtype == np.float32 and found_conflicts.shape == (4, count)
    assert states.shape == (2, 4, 81, 256)
    v = v0 = model.embed(clues)
    for step in range(1, 5):
        v = model.step(v, v0)
        logits = model.logits(v)
        answer = logits.argmax(-1) + 1
        assert correct[step - 1].tolist() == (answer == solutions).sum(-1).tolist()
        assert found_conflicts[step - 1].tolist() == trace.conflicts(clues, answer).tolist()
        if step in (2, 4):
            place = (2, 4).index(step)
            assert answers[place].tolist() == answer.tolist()
            ordered = logits.argsort(-1, descending=True)
            assert runners_up[place].tolist() == (ordered[..., 1] + 1).tolist()
            expected = logits.log_softmax(-1).amax(-1).numpy()
            assert np.allclose(log_confidences[place], expected, atol=1e-5)
        if step in (1, 3):
            assert np.allclose(states[(1, 3).index(step)], v[:4].numpy(), atol=1e-2)
    share = trace.load(tmp_path, "share_sum")
    read_cells = trace.load(tmp_path, "read_cells")
    assert share.shape == (2, count, 2, 4, 2, 2)
    assert ((share[..., 0] <= read_cells + 1e-4) & (share >= 0)[..., 0]).all()
    counts = trace.load(tmp_path, "neuron_counts")
    assert counts.shape == (2, 2, 4, 2, 2, 2048)
    assert (counts[..., 0, :] <= counts[..., 1, :]).all()
    # The second batch starts at position 3. Its counts are a part of the sum.
    second = trace.load(tmp_path, "neuron_counts", positions=(3, 5))
    assert (second <= counts).all() and second.sum() < counts.sum()
    assert trace.load(tmp_path, "correct", positions=(3, 5)).shape == (4, 2)


@torch.no_grad()
def test_peer_share_against_a_loop(model, puzzles):
    clues = puzzles[0][:2]
    v = v0 = model.embed(clues)
    counts = torch.zeros(2, 4, 2, 2, 2048, dtype=torch.float64)
    out = trace.layer_statistics(model, v, v0, clues, Change(), counts)
    record = {}
    layers.layer(model, v, 0, Change(), record)
    weights = record["weights"].double()
    for b in range(2):
        for h in range(4):
            shares = []
            for i in range(81):
                total = weights[h, b, i].sum()
                if clues[b, i] == 0 and total > 0:
                    shares.append(float(weights[h, b, i, PEERS[i]].sum() / total))
            assert abs(out["share_sum"][b, 0, h, 0, 0].item() - sum(shares)) < 1e-3
            assert out["read_cells"][b, 0, h, 0].item() == len(shares)


@torch.no_grad()
def test_stop_and_resume_give_the_same_files(model, puzzles, tmp_path):
    clues, solutions = puzzles
    spec = trace.Spec(steps=3, answer_steps=(3,), batch_size=2)
    calls = []

    def stop_after_one():
        calls.append(1)
        return len(calls) > 1

    def run(name, should_stop):
        return trace.run_set(
            tmp_path / name, model, model.step, clues, solutions, spec, Change(), should_stop
        )

    assert not run("a", stop_after_one)
    assert run("a", lambda: False)
    assert run("b", lambda: False)
    for name in ("correct", "answers"):
        assert np.array_equal(trace.load(tmp_path / "a", name), trace.load(tmp_path / "b", name))
    assert "conflicts" not in np.load(next((tmp_path / "a" / "batches").glob("*.npz"))).files


def test_large_synapse_values_stop_the_trace(model, puzzles, monkeypatch):
    clues, solutions = puzzles
    monkeypatch.setattr(trace, "FLOAT16_MAX", 1e-6)
    spec = trace.Spec(steps=2, synapse_step=1, batch_size=2)
    index = np.tile(np.arange(3), (2, 4, 1))
    extra = {"y_index": index, "x_index": {"top": index}}
    with pytest.raises(OverflowError):
        trace.run_batch(model, model.step, clues[:2], solutions[:2], 2, 0, spec, Change(), extra)


@torch.no_grad()
def test_synapses_against_a_loop(model, puzzles):
    clues = puzzles[0][:2]
    v = model.embed(clues)
    rng = np.random.default_rng(4)
    y_index = rng.integers(0, 2048, (2, 4, 3))
    x_index = {"top": rng.integers(0, 2048, (2, 4, 4))}
    sigma = trace.synapses(model, v, Change(), y_index, x_index)["top"]
    assert sigma.shape == (2, 2, 4, 3, 4)
    first, second = {}, {}
    after_first = layers.layer(model, v, 0, Change(), first)
    layers.layer(model, after_first, 1, Change(), second)
    for position, record in enumerate((first, second)):
        for b in range(2):
            for h in range(4):
                y = record["y"][h, b][:, y_index[position, h]]
                x = record["x"][h, b][:, x_index["top"][position, h]]
                assert torch.allclose(sigma[b, position, h], y.T @ x, atol=1e-4)


def test_log_confidence_does_not_round_to_zero():
    gaps = (30.0, 31.0, 40.0, 2.0)
    logits = torch.zeros(1, len(gaps), 9)
    logits[0, :, 0] = torch.tensor(gaps)
    answer = torch.ones(1, len(gaps), dtype=torch.uint8)
    found = trace.log_confidence(logits, answer)[0]
    expected = [-np.log1p(8 * np.exp(-gap)) for gap in gaps]
    assert np.allclose(found.numpy(), expected, rtol=1e-6)
    assert found[0] < found[1] < found[2] < 0
