"""Tests of the container config, the lock file and the test of the environment."""

import dataclasses
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from bdh_sudoku import environment
from bdh_sudoku.environment import Environment

CONFIG = json.loads(environment.CONTAINER_CONFIG.read_text())
LOCK = environment.LOCK_FILE.read_text()
EXPECTED = Environment(
    image="cuda@sha256:1", python="3.12.1", packages={"a": Version("1"), "b": Version("2")}
)


def test_image_name_has_a_digest_and_cuda_13_4_or_older():
    match = re.fullmatch(
        r"nvidia/cuda:(\d+)\.(\d+)\.\d+-base-ubuntu24\.04@sha256:[0-9a-f]{64}", CONFIG["image"]
    )
    assert match
    assert (int(match[1]), int(match[2])) <= (13, 4)


def test_container_gets_the_name_of_its_image():
    assert CONFIG["containerEnv"][environment.IMAGE_VARIABLE] == CONFIG["image"]


def test_config_gives_the_container_access_to_the_gpu():
    assert CONFIG["runArgs"] == ["--gpus=all"]


def test_feature_lock_has_the_digest_of_each_feature():
    path = environment.REPO_DIR / ".devcontainer" / "devcontainer-lock.json"
    locked = json.loads(path.read_text())["features"]
    assert locked.keys() == CONFIG["features"].keys()
    for name, feature in locked.items():
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", feature["integrity"])
        assert feature["resolved"] == f"{name.rsplit(':', 1)[0]}@{feature['integrity']}"


def test_lock_file_gives_the_version_and_the_hash_of_each_package():
    # Each requirement is one logical line. A backslash at the end of a line continues it.
    lines = LOCK.replace("\\\n", " ").splitlines()
    requirements = [s for s in lines if s.strip() and not s.lstrip().startswith(("#", "--"))]
    assert len(requirements) == len(environment.locked_packages(LOCK)) > 0
    for requirement in requirements:
        assert re.fullmatch(r"[a-z0-9-]+==\S+(\s+--hash=sha256:[0-9a-f]{64})+", requirement.strip())


def test_lock_file_gives_only_the_two_package_indexes_and_wheels():
    lines = LOCK.replace("\\\n", " ").splitlines()
    assert [s for s in lines if s.lstrip().startswith("--")] == [
        "--index-url https://pypi.org/simple",
        "--extra-index-url https://download.pytorch.org/whl/cu134",
        "--only-binary :all:",
    ]


def test_lock_file_agrees_with_each_line_of_the_input_file():
    lines = (environment.REPO_DIR / "requirements.in").read_text().splitlines()
    requirements = [Requirement(s) for s in lines if s.strip() and not s.startswith("#")]
    locked = environment.locked_packages(LOCK)
    for requirement in requirements:
        assert locked[canonicalize_name(requirement.name)] in requirement.specifier
    # uv writes "-r requirements.in" after each package that this file gives.
    blocks = re.split(r"^(?=[a-z0-9-]+==)", LOCK, flags=re.MULTILINE)[1:]
    direct = {block.split("==")[0] for block in blocks if "-r requirements.in" in block}
    assert direct == {canonicalize_name(requirement.name) for requirement in requirements}


def test_installed_packages_are_the_locked_packages():
    assert environment.installed_packages() == environment.locked_packages(LOCK)


def test_torch_is_the_cuda_version_and_works_with_numpy_on_the_cpu():
    assert torch.version.cuda == "13.4"
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    product = torch.from_numpy(values) @ torch.from_numpy(values).T
    np.testing.assert_array_equal(product.numpy(), values @ values.T)


def test_names_and_versions_have_one_form():
    text = "Typing_Extensions==4.1 \\\n    --hash=sha256:0\n# c==1\nd.e==2.0\n"
    assert environment.locked_packages(text) == {
        "typing-extensions": Version("4.1.0"),
        "d-e": Version("2"),
    }


def test_two_versions_of_one_package_are_an_error(monkeypatch):
    found = [SimpleNamespace(name="a_b", version="2"), SimpleNamespace(name="A-b", version="1")]
    monkeypatch.setattr(environment.importlib.metadata, "distributions", lambda: found)
    with pytest.raises(RuntimeError, match="a-b has two versions: 2 and 1"):
        environment.installed_packages()


def test_same_environment_has_no_differences():
    assert environment.differences(EXPECTED, EXPECTED) == []


@pytest.mark.parametrize(
    ("change", "part", "want", "have"),
    [
        ({"image": None}, "image", "cuda@sha256:1", "nothing"),
        ({"python": "3.12.2"}, "Python", "3.12.1", "3.12.2"),
        ({"packages": {"a": Version("1"), "b": Version("3")}}, "package b", "2", "3"),
        ({"packages": {"a": Version("1")}}, "package b", "2", "nothing"),
        ({"packages": EXPECTED.packages | {"c": Version("4")}}, "package c", "nothing", "4"),
    ],
)
def test_each_difference_gives_one_line(change, part, want, have):
    current = dataclasses.replace(EXPECTED, **change)
    line = f"{part}: the repo needs {want}, and this setup has {have}."
    assert environment.differences(EXPECTED, current) == [line]


def test_check_accepts_the_image_name_of_the_config():
    current = environment.check_environment({environment.IMAGE_VARIABLE: CONFIG["image"]})
    assert current == environment.expected_environment()


def test_check_stops_with_no_image_name():
    with pytest.raises(RuntimeError, match="image: the repo needs nvidia/cuda:.* has nothing"):
        environment.check_environment({})
