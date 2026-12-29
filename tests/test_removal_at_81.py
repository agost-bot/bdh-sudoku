"""Tests of the script of `experiments/removal_at_81` that trains the removal of
candidates from the count with other options of its training."""

import dataclasses
import importlib
import inspect
import sys
from pathlib import Path

import pytest
from test_removal_rule import run
from test_targets_at_once import scripts  # noqa: F401

from bdh_sudoku.backtracking import inner

FOLDER = Path(__file__).resolve().parent.parent / "experiments" / "removal_at_81"


@pytest.fixture(scope="module")
def options(scripts):  # noqa: F811
    """The script `training_options.py` of the experiment, as a module. It imports the
    training script by its name, so it is loaded while the folders of `scripts` are on
    the path."""
    kept = sys.modules.pop("training_options", None)
    sys.path.insert(0, str(FOLDER))
    try:
        yield importlib.import_module("training_options")
    finally:
        sys.path.remove(str(FOLDER))
        sys.modules.pop("training_options", None)
        if kept is not None:
            sys.modules["training_options"] = kept


def test_the_script_with_other_options_of_the_training(
    options, scripts, monkeypatch, capsys  # noqa: F811
):
    """The script runs the training script with `ruled=1` and with the chain `writes` of
    its arguments `returns`, `rate`, `eps`, `cost` and `tries`. Nothing else of the chain
    changes."""
    learn, calls = scripts["learn"], []
    assert options.learn is learn

    def made_up(size, given, tasks_of, chains, **named):
        calls.append((named["problems"]["sudoku"], chains["sudoku"]))
        return {}, []

    monkeypatch.setattr(inner, "train", made_up)
    rest = ("size=small", "task=sudoku", "seeds=2", "lesson=30", "chains=writes", "workers=1")
    text = "small size, task sudoku, {'random': 200000, 'few': 100000}, device cpu, lesson 30"
    text = f"{text}, compare 0, share 0.3, chains writes, ruled 1"
    kept = dict(inner.RULED_WRITES.options)
    new = {"returns", "rate", "eps"}
    assert kept and not new & set(kept) and inner.RULED_WRITES.tries is None
    given = ("returns=8", "rate=0.005", "eps=1e-3", "tries=1")
    lines = run(options, monkeypatch, capsys, *given, *rest)
    mine = kept | {"returns": 8, "rate": 0.005, "eps": 0.001}
    assert lines == [f"chain writes, options {mine}, trainings 1", text]
    ((record, chains),) = calls
    assert record.ruled is True
    assert chains == (
        dataclasses.replace(inner.RULED_WRITES, tries=1, options=tuple(mine.items())),
    )
    # The options go to the training of the chain: the function has them.
    assert new <= set(inspect.signature(inner.learn).parameters)
    # Without the four arguments, the chain is that of a lesson with the count, with
    # the trainings of its method.
    calls.clear()
    lines = run(options, monkeypatch, capsys, *rest, "ruled=1")
    assert lines == [f"chain writes, options {kept}, trainings {inner.SHARED['tries']}", text]
    assert calls[0][1] == (inner.RULED_WRITES,)
    # Another cost of the size of a weight: the first line has it, and the chain.
    calls.clear()
    assert inner.RULED_WRITES.cost == 1e-3
    lines = run(options, monkeypatch, capsys, "cost=1e-4", "returns=8", "tries=1", *rest)
    some = kept | {"returns": 8}
    assert lines[0] == f"chain writes, cost 0.0001, options {some}, trainings 1"
    assert calls[0][1] == (
        dataclasses.replace(inner.RULED_WRITES, tries=1, cost=1e-4, options=tuple(some.items())),
    )
    calls.clear()
    assert run(options, monkeypatch, capsys, "cost=1e-3", *rest)[0] == (
        f"chain writes, options {kept}, trainings {inner.SHARED['tries']}"
    )
    assert calls[0][1] == (inner.RULED_WRITES,)
    # One of the four alone.
    calls.clear()
    assert run(options, monkeypatch, capsys, "returns=0", *rest)[0] == (
        f"chain writes, options {kept | {'returns': 0}}, trainings {inner.SHARED['tries']}"
    )
    one = tuple((kept | {"returns": 0}).items())
    assert calls[0][1] == (dataclasses.replace(inner.RULED_WRITES, options=one),)
    # Wrong arguments end the script with the reason, and train nothing.
    calls.clear()
    numbers = "The arguments `returns` and `tries` are whole numbers"
    numbers = f"{numbers}, and `rate`, `eps` and `cost` are numbers."
    wrong = {
        ("returns=1.5",): numbers,
        ("tries=two",): numbers,
        ("rate=fast",): numbers,
        ("returns=-1",): "The argument `returns` is 0 or more.",
        ("rate=0",): "The argument `rate` is above 0.",
        ("rate=nan",): "The argument `rate` is above 0.",
        ("rate=inf",): "The argument `rate` is above 0.",
        ("eps=small",): numbers,
        ("eps=0",): "The argument `eps` is above 0.",
        ("eps=-1e-3",): "The argument `eps` is above 0.",
        ("eps=nan",): "The argument `eps` is above 0.",
        ("cost=low",): numbers,
        ("cost=-1e-4",): "The argument `cost` is 0 or more.",
        ("cost=nan",): "The argument `cost` is 0 or more.",
        ("cost=inf",): "The argument `cost` is 0 or more.",
        ("tries=0",): "The argument `tries` is 1 or more.",
        ("ruled=0",): "The script is for a lesson with the count: `ruled` is 1.",
        ("rate=1", "rate=2"): "The argument `rate` is there twice.",
        ("depth=3",): "The script has no argument `depth`.",
    }
    for given, reason in wrong.items():
        with pytest.raises(SystemExit) as stopped:
            run(options, monkeypatch, capsys, *given, *rest)
        assert str(stopped.value) == reason
    assert not calls
