"""The made-up results of all stages, for the tests of the results and of notebook 2, and the
options that run the tests in parts: `--part` and `--write-part-times`."""

import json
import math
from pathlib import Path

import pytest

# The table of the times, for the split of `--part`. `--write-part-times` writes it. A line
# with the name of a test function (`tests/test_x.py::test_y`) has the seconds of the
# function. A line with the name of a file has the seconds of the other functions of the
# file together.
TIMES = Path(__file__).with_name("part_times.json")
# A test function with this many seconds or more has its own line in the table.
LONG = 1.0


def pytest_addoption(parser):
    parser.addoption(
        "--part",
        default=None,
        metavar="K/N",
        help="Run part K of N parts of the tests. Each test is in exactly one of the parts.",
    )
    parser.addoption(
        "--write-part-times",
        default=None,
        metavar="FILE",
        help="Write the seconds of the test files of this run to FILE, for --part.",
    )


def function_of(name):
    """Return the file and the function of a test, from its name for pytest
    (`tests/test_x.py::test_y[z]`), without the parameters in the brackets."""
    file, _, rest = name.partition("::")
    return file, rest.split("[")[0]


def seconds_of(functions, table):
    """Return the seconds of each function of each file, from the table of the times.

    `functions` has the names of the functions of each file. A function with no line gets
    the same share of the line of its file. A file with no line at all gets the mean of
    the files that have one, in the same shares.
    """
    seconds = {}
    for file, some in functions.items():
        own = {name: table[f"{file}::{name}"] for name in some if f"{file}::{name}" in table}
        if file in table or own:
            others = len(some) - len(own)
            share = table.get(file, 0.0) / others if others else 0.0
            seconds[file] = {name: own.get(name, share) for name in some}
    sums = [sum(some.values()) for some in seconds.values()]
    usual = sum(sums) / len(sums) if sums else 1.0
    for file, some in functions.items():
        if file not in seconds:
            seconds[file] = dict.fromkeys(some, usual / len(some))
    # No function has the time 0: with no time at all, the mean of a part were 0.
    return {
        file: {name: max(0.001, one) for name, one in seconds[file].items()} for file in functions
    }


def parts_of(names, table, count):
    """Return the part of each test function, a number from 1 to `count`, by the file and
    the name of the function.

    `names` has the names of the tests for pytest, in their order, and `table` the table
    of the times.

    The tests of a file stay in one part. They share fixtures and results that the first of
    them makes: each part with a test of the file makes these again. Only a file with more
    time than the mean of a part is cut, into pieces of functions that are next to each
    other and take about the same time. The pieces go to the parts from the longest to
    the shortest, each to the part with the least time until then.

    The forms of a function with other parameters are in one part: the split does not
    depend on how pytest writes the values of the parameters. The result comes from the
    arguments alone, so each job of the test workflow on GitHub makes the same split.
    """
    functions = {}
    for name in names:
        file, function = function_of(name)
        functions.setdefault(file, {})[function] = None
    seconds = seconds_of(functions, table)
    limit = sum(sum(some.values()) for some in seconds.values()) / count
    pieces = []
    for file, some in seconds.items():
        whole = sum(some.values())
        # A piece is full at its share of the time of the file. The small number is for the
        # rounding of the sums: equal functions make equal pieces.
        cuts = math.ceil(whole / limit)
        cut, until = [[]], 0.0
        for name, one in some.items():
            if cut[-1] and until >= whole * len(cut) / cuts - 1e-9:
                cut.append([])
            cut[-1].append(name)
            until += one
        for number, piece in enumerate(cut):
            pieces.append((sum(some[name] for name in piece), file, number, piece))
    sums, part = [0.0] * count, {}
    for share, file, _, piece in sorted(pieces, key=lambda piece: (-piece[0], piece[1], piece[2])):
        number = sums.index(min(sums))
        sums[number] += share
        part.update({(file, name): number + 1 for name in piece})
    return part


def numbers_of(text):
    """Return the numbers K and N of the option `--part`, or stop pytest with a message."""
    try:
        number, count = (int(one) for one in text.split("/"))
    except ValueError:
        number, count = 0, 0
    if not 1 <= number <= count:
        raise pytest.UsageError(f"--part is K/N with whole numbers and 1 <= K <= N, not {text!r}.")
    return number, count


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """With `--part=K/N`, keep the tests of part K of N. Pytest counts the other tests as
    deselected. The hook is the last of its kind: the split is of the tests that the other
    options keep (the normal test command keeps no test of the GPU)."""
    text = config.getoption("--part")
    if text is None:
        return
    number, count = numbers_of(text)
    table = json.loads(TIMES.read_text()) if TIMES.exists() else {}
    part = parts_of([item.nodeid for item in items], table, count)
    kept, left = [], []
    for item in items:
        (kept if part[function_of(item.nodeid)] == number else left).append(item)
    if left:
        config.hook.pytest_deselected(items=left)
        items[:] = kept


class Times:
    """The seconds of the test functions of a run, for `--write-part-times`."""

    def __init__(self, path):
        self.path = Path(path)
        self.seconds = {}

    def pytest_runtest_logreport(self, report):
        """Add the time of one stage of a test (its setup, its call or its teardown)."""
        file, function = function_of(report.nodeid)
        some = self.seconds.setdefault(file, {})
        some[function] = some.get(function, 0.0) + report.duration

    def pytest_sessionfinish(self):
        """Write the table. The lines of a file with a test in this run are new. The lines
        of the other files stay: a run of some tests changes only their files."""
        before = json.loads(self.path.read_text()) if self.path.exists() else {}
        table = {
            key: one for key, one in before.items() if key.partition("::")[0] not in self.seconds
        }
        for file, some in self.seconds.items():
            table[file] = round(sum(one for one in some.values() if one < LONG), 1)
            table |= {f"{file}::{name}": round(one, 1) for name, one in some.items() if one >= LONG}
        self.path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n")


def pytest_configure(config):
    path = config.getoption("--write-part-times")
    if path is not None:
        config.pluginmanager.register(Times(path))


def make(tmp_path_factory, test):
    pytest.importorskip("safetensors")  # The freeze exports the weights.
    from made_up_results import make_stages

    folder = tmp_path_factory.mktemp("made_up") / "stages"
    make_stages(folder, test)
    return folder


@pytest.fixture(scope="session")
def stages(tmp_path_factory):
    """Return the folder with the made-up runs and the results of each stage."""
    return make(tmp_path_factory, test=True)


@pytest.fixture(scope="session")
def refusal(tmp_path_factory):
    """Return the folder of the made-up stages with no test file. The owner refuses the test."""
    return make(tmp_path_factory, test=False)
