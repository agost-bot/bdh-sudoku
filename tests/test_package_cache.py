"""Tests of the folder of package files that the test job of GitHub keeps between its runs.

The workflow names the folder, and the install script downloads the package files of the lock
file into it and installs from it. With no folder, pip keeps no downloaded file: this is the
case in the dev container."""

import re
import subprocess

import pytest

from bdh_sudoku.paths import REPO_DIR

WORKFLOW = (REPO_DIR / ".github" / "workflows" / "tests.yml").read_text()
SCRIPT = REPO_DIR / ".devcontainer" / "install.sh"
END = "end of a call"
START = ["config=/dev/null", "-m", "pip", "--isolated"]
LOCKED = ["--require-hashes", "--requirement", "requirements.lock"]
# The second command of the script builds this package. It keeps no file in each case.
SECOND = [*START, "install", "--no-cache-dir"]
SECOND += ["--no-deps", "--no-build-isolation", "--editable", "."]
# A made-up `python`: it writes down the config file of pip and its arguments. For a download
# it makes the folder of the download with one file. It fails for the pip command in `FAILS`.
PROGRAM = """#!/usr/bin/env bash
printf '%s\\n' "config=$PIP_CONFIG_FILE" "$@" "$END" >> "$CALLS"
before=""
for word in "$@"; do
  if [[ "$before" == "--dest" ]]; then
    mkdir -p "$word"
    : > "$word/made_up.whl"
  fi
  before="$word"
done
if [[ -n "${FAILS:-}" && "$4" == "$FAILS" ]]; then
  exit 3
fi
"""


def lines_of(text):
    """Return the lines of a part of the workflow with no comment and no empty line. Each
    line keeps the spaces before it: they say to what step and to what key a line belongs."""
    lines = [line.rstrip() for line in text.splitlines()]
    return [line for line in lines if line.strip() and not line.strip().startswith("#")]


def run_script(tmp_path, folder, fails=""):
    """Run the install script with the made-up `python`. Return its exit code and the
    arguments of each call.

    The made-up program is the first `python` of the path, and the script runs in an empty
    folder: no package is installed. `folder` is the value of `BDH_PACKAGE_FILES`, or None for
    no such variable."""
    programs = tmp_path / "programs"
    programs.mkdir(exist_ok=True)
    program = programs / "python"
    program.write_text(PROGRAM)
    program.chmod(0o755)
    written = tmp_path / "calls.txt"
    written.unlink(missing_ok=True)
    empty = tmp_path / "empty"
    empty.mkdir(exist_ok=True)
    env = {"PATH": f"{programs}:/usr/bin:/bin", "CALLS": str(written), "END": END, "FAILS": fails}
    if folder is not None:
        env["BDH_PACKAGE_FILES"] = str(folder)
    done = subprocess.run(["bash", str(SCRIPT)], cwd=empty, env=env, capture_output=True, text=True)
    calls = written.read_text().split(f"{END}\n")
    assert calls[-1] == ""
    return done.returncode, [call.splitlines() for call in calls[:-1]]


@pytest.mark.parametrize("folder", [None, ""])
def test_the_install_script_keeps_no_file_with_no_folder(tmp_path, folder):
    """With no variable, or with an empty one, the script downloads to no folder, and each
    command has `--no-cache-dir`. The first command installs only files with a hash in the
    lock file."""
    code, calls = run_script(tmp_path, folder)
    assert code == 0
    assert calls == [[*START, "install", "--no-cache-dir", *LOCKED], SECOND]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["calls.txt", "empty", "programs"]
    assert list((tmp_path / "empty").iterdir()) == []


def test_the_install_script_fills_the_folder_and_installs_from_it(tmp_path):
    """With a folder that is not there, pip downloads the files of the lock file, with their
    hashes, to a folder with `.part` at the end. The script gives it the name of the variable
    after the download. Then pip installs from the folder, with the hashes and with no package
    index. The name of the folder is one argument, also with a space in it."""
    folder = tmp_path / "kept files"
    part = str(folder) + ".part"
    code, calls = run_script(tmp_path, folder)
    assert code == 0
    assert calls == [
        [*START, "download", "--no-cache-dir", *LOCKED, "--dest", part],
        [*START, "install", "--no-cache-dir", "--no-index", "--find-links", str(folder), *LOCKED],
        SECOND,
    ]
    assert folder.is_dir() and not (tmp_path / "kept files.part").exists()
    assert [path.name for path in folder.iterdir()] == ["made_up.whl"]
    # The next run finds the folder: it downloads nothing.
    code, calls = run_script(tmp_path, folder)
    assert code == 0
    assert calls == [
        [*START, "install", "--no-cache-dir", "--no-index", "--find-links", str(folder), *LOCKED],
        SECOND,
    ]
    assert [path.name for path in folder.iterdir()] == ["made_up.whl"]


def test_a_download_that_fails_leaves_no_folder_with_the_name(tmp_path):
    """The script stops at a download that fails, and it installs nothing. The files that
    came are in the folder with `.part`, and no folder has the name of the variable: the next
    run downloads again."""
    folder = tmp_path / "kept files"
    part = str(folder) + ".part"
    code, calls = run_script(tmp_path, folder, fails="download")
    assert code == 3
    assert calls == [[*START, "download", "--no-cache-dir", *LOCKED, "--dest", part]]
    assert not folder.exists() and (tmp_path / "kept files.part" / "made_up.whl").exists()
    code, calls = run_script(tmp_path, folder)
    assert code == 0 and [call[4] for call in calls] == ["download", "install", "install"]
    assert folder.is_dir() and not (tmp_path / "kept files.part").exists()
    # An install that fails stops the script too.
    code, calls = run_script(tmp_path, folder, fails="install")
    assert code == 3 and [call[4] for call in calls] == ["install"]


def test_the_workflow_keeps_the_folder_of_the_package_files():
    """The steps of the workflow before the tests: the Python step keeps the cache folder of
    pip under a name with the hash of the lock file, the next step names a folder inside it for
    the install script, and the package files of another lock file are removed before the
    install."""
    head, jobs = WORKFLOW.split("\njobs:\n")
    # The tests also run after a change of `main`: each pull request can read the folder that
    # this run saves.
    assert lines_of(head)[:7] == [
        "name: Tests",
        "on:",
        "  pull_request:",
        "  push:",
        "    branches: [main]",
        "permissions:",
        "  contents: read",
    ]
    lines = lines_of(jobs)
    (start,) = [at for at, line in enumerate(lines) if "actions/setup-python" in line]
    action = r"      - uses: actions/setup-python@[0-9a-f]{40} # v7\.\d+\.\d+"
    assert re.fullmatch(action, lines[start])
    assert lines[start - 1] == "          persist-credentials: false"
    assert lines[start + 1 : start + 14] == [
        "        id: python",
        "        with:",
        '          python-version: "3.12.16"',
        "          cache: pip",
        "          cache-dependency-path: requirements.lock",
        "      - run: |",
        '          python -m venv "$RUNNER_TEMP/venv"',
        '          echo "$RUNNER_TEMP/venv/bin" >> "$GITHUB_PATH"',
        # A failure of pip stops the step here: the value is not part of another command.
        '          kept="$(python -m pip cache dir)"',
        '          echo "BDH_PACKAGE_FILES=${kept:?}/locked-packages" >> "$GITHUB_ENV"',
        "      - if: steps.python.outputs.cache-hit != 'true'",
        '        run: rm -rf -- "${BDH_PACKAGE_FILES:?}"',
        "      - run: bash .devcontainer/install.sh",
    ]
    # One step installs the packages, and no other line has the folder or removes a file.
    everything = lines_of(WORKFLOW)
    assert sum("install.sh" in line for line in everything) == 1
    assert sum("BDH_PACKAGE_FILES" in line for line in everything) == 2
    assert sum("rm " in line for line in everything) == 1
    assert sum("cache" in line for line in everything) == 4
    assert (REPO_DIR / "requirements.lock").is_file()
