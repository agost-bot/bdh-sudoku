"""These tests cover the files of the checkpoints.

The content of a checkpoint is on the disk before the file gets its final name.
"""

import os
from pathlib import Path

import pytest
import torch

from bdh_sudoku import checkpoint
from bdh_sudoku.model import BDH


def save(folder, updates, named=False):
    state = {"updates": updates, "value": torch.full((3,), updates)}
    return checkpoint.save(folder, state, named)


def files(folder):
    return {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}


def test_folder_keeps_three_regular_checkpoints_and_all_named_checkpoints(tmp_path):
    assert checkpoint.latest(tmp_path) is None
    for updates in (1, 2, 10, 11, 100_000_000):
        save(tmp_path, updates)
        path = save(tmp_path, updates + 5, named=True)
        assert checkpoint.latest(tmp_path) == path
    regular = ("00000010", "00000011", "100000000")
    named = ("00000006", "00000007", "00000015", "00000016", "100000005")
    assert files(tmp_path) == {f"regular/update_{number}.pt" for number in regular} | {
        f"named/update_{number}.pt" for number in named
    }
    # The order is the order of the numbers, and not of the letters in the names.
    for updates in range(99_999_997, 100_000_001):
        save(tmp_path / "other", updates)
    assert files(tmp_path / "other") == {
        f"regular/update_{updates}.pt" for updates in (99_999_998, 99_999_999, 100_000_000)
    }
    path = save(tmp_path, 100_000_006)
    assert checkpoint.latest(tmp_path) == path
    assert checkpoint.number_of_updates(path) == 100_000_006
    assert torch.equal(checkpoint.load(path)["value"], torch.full((3,), 100_000_006))


@pytest.mark.parametrize("relative", [False, True])
def test_new_file_and_its_folders_are_on_the_disk_before_old_files_go(
    tmp_path, monkeypatch, relative
):
    monkeypatch.chdir(tmp_path)
    run = Path("runs/search_1") if relative else tmp_path / "runs" / "search_1"
    for updates in (1, 2, 3):
        save(run, updates)
    old, new = (run / f"regular/update_0000000{updates}.pt" for updates in (1, 4))
    folders = (run / "regular", run, run.parent, tmp_path)
    real, syncs = os.fsync, []

    def record(descriptor):
        status = os.fstat(descriptor)
        same = (os.path.samestat(status, folder.stat()) for folder in folders)
        place = next((place for place, found in enumerate(same) if found), "file")
        syncs.append((place, new.exists(), old.exists()))
        real(descriptor)

    monkeypatch.setattr(checkpoint.os, "fsync", record)
    save(run, 4)
    # Other syncs are also correct.
    file = syncs.index(("file", False, True))
    assert all(file < syncs.index((place, True, True)) for place in range(4))
    assert new.exists() and not old.exists()


@pytest.mark.parametrize("problem", ["write", "sync", "rename"])
def test_failed_save_keeps_all_old_checkpoints(tmp_path, monkeypatch, problem):
    for updates in (1, 2, 3):
        save(tmp_path, updates)
    save(tmp_path, 2, named=True)
    contents = {name: (tmp_path / name).read_bytes() for name in files(tmp_path)}

    def stop(*args, **kwargs):
        if problem == "write":
            args[1].write(b"a part of the content")
        raise OSError("The disk is full.")

    target, name = {
        "write": (torch, "save"),
        "sync": (checkpoint.os, "fsync"),
        "rename": (type(tmp_path), "replace"),
    }[problem]
    with monkeypatch.context() as context:
        context.setattr(target, name, stop)
        for named in (False, True):
            with pytest.raises(OSError, match="The disk is full"):
                save(tmp_path, 4, named)
    assert {name: (tmp_path / name).read_bytes() for name in files(tmp_path)} == contents
    assert checkpoint.latest(tmp_path) == tmp_path / "regular/update_00000003.pt"
    # The next save is successful.
    assert checkpoint.latest(tmp_path) != save(tmp_path, 4) == checkpoint.latest(tmp_path)


@pytest.mark.parametrize("layers", [1, 2, 4])
def test_ema_model_has_the_weights_and_the_layers_of_the_checkpoint(tmp_path, layers):
    model, ema = (BDH(layers, torch.Generator().manual_seed(seed)) for seed in (92, 93))
    state = {"updates": 1, "settings": {"layers": layers}}
    state |= {"model": model.state_dict(), "ema": ema.state_dict()}
    path = checkpoint.save(tmp_path, state, named=False)
    loaded = checkpoint.load_ema(path)
    assert loaded.layers == layers
    assert loaded.state_dict().keys() == ema.state_dict().keys()
    for name, value in ema.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)


def test_file_checksum_is_sha256(tmp_path):
    (tmp_path / "file").write_bytes(b"abc")
    # The standard of SHA-256 gives this checksum of "abc" as an example.
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert checkpoint.file_sha256(tmp_path / "file") == expected
