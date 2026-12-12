"""``junit_test_file`` against the JUnit XML that pytest itself writes.

``record-file-seconds`` (``tools/ci_test_plan.py``) reads each CI leg's
``--junitxml`` reports and finds each test case's file from its class name and
name. Each check runs pytest in a subprocess, in one process and with two
xdist workers, as the engine jobs run it.
"""

from __future__ import annotations

from collections import Counter
from xml.etree import ElementTree

import pytest

from tools import ci_test_plan

pytest_plugins = ["pytester"]

# Test files in nested directories, with functions, parametrized cases,
# classes nested in classes, and a module that skips itself as it is imported.
_FILES = {
    "pkg/tests/test_plain.py": (
        "import pytest\n"
        "\n"
        "def test_one():\n"
        "    pass\n"
        "\n"
        "@pytest.mark.parametrize('value', ['a.b', 2])\n"
        "def test_each(value):\n"
        "    pass\n"
    ),
    "pkg/tests/deeper/test_classes.py": (
        "class TestGroup:\n"
        "    def test_inside(self):\n"
        "        pass\n"
        "\n"
        "    class TestNested:\n"
        "        def test_deeper(self):\n"
        "            pass\n"
    ),
    "pkg/tests/test_skips_itself.py": (
        "import pytest\n"
        "\n"
        "pytest.importorskip('a_package_no_environment_installs')\n"
        "\n"
        "def test_never_collected():\n"
        "    pass\n"
    ),
}


@pytest.mark.parametrize(
    "arguments", [(), ("-n", "2")], ids=["one process", "two xdist workers"]
)
def test_each_test_case_pytest_writes_names_its_file(
    pytester: pytest.Pytester, arguments: tuple[str, ...]
) -> None:
    for name, source in _FILES.items():
        path = pytester.path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    result = pytester.runpytest_subprocess(
        "-p", "no:cacheprovider", "--junitxml=report.xml", *arguments
    )
    cases = ElementTree.parse(pytester.path / "report.xml").getroot().iter("testcase")
    files = Counter(
        ci_test_plan.junit_test_file(
            case.get("classname", ""), case.get("name", ""), set(_FILES)
        )
        for case in cases
    )

    assert result.ret == 0, result.stdout.str()
    assert files == {
        "pkg/tests/test_plain.py": 3,
        "pkg/tests/deeper/test_classes.py": 2,
        "pkg/tests/test_skips_itself.py": 1,
    }
