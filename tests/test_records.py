"""These tests cover the versions in the records. They use a made-up repo and `nvidia-smi`.

The versions show if the work tree is clean.
"""

import subprocess

from bdh_sudoku import records


def test_versions_show_a_changed_work_tree(tmp_path, monkeypatch):
    for name in ("GIT_DIR", "GIT_WORK_TREE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(records, "REPO_DIR", tmp_path)
    monkeypatch.setattr(records, "nvidia_smi", lambda *_: ["GPU", "1.2"])
    user = ["-c", "user.name=test", "-c", "user.email=test"]

    def git(*arguments):
        command = ["git", *user, *arguments]
        return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)

    git("init")
    git("commit", "--allow-empty", "-m", "test")
    versions = records.versions()
    assert versions["commit"] == git("rev-parse", "HEAD").stdout.strip() and versions["clean_tree"]
    assert (versions["gpu"], versions["driver"]) == ("GPU", "1.2")
    (tmp_path / "new").touch()
    assert not records.versions()["clean_tree"]
