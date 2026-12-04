"""The memory and CPU cores a build may use (``microcosm.build.host_resources``).

Every reading of the machine's memory and CPU count goes through this module
(tracker task 1.8 · 1): the machine's own figures, a Linux cgroup's limits, a
Modal stage container's request, and the operator's ``--memory-budget`` and
``--max-cores``. The cgroup files are read from a directory the test writes, in
both cgroup versions' layouts.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import types
from fractions import Fraction

import pytest

from microcosm.build import host_resources
from test_support.paths import paths_for

GIB = 2**30
MIB = 2**20
REPOSITORY = paths_for("microcosm-build").repository
LOADER = REPOSITORY / "tools" / "load_host_resources.py"
MODAL = "MICROCOSM_MODAL_RESOURCES"
BUDGET = "MICROCOSM_MEMORY_BUDGET"
MAX_CORES = "MICROCOSM_MAX_CORES"


def _write(root, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


def _modal(cpu=4.0, cpu_limit=None, memory_mib=128 * 1024, name="heavy") -> dict:
    return {
        MODAL: json.dumps(
            {
                "class": name,
                "cpu": cpu,
                "cpu_limit": cpu_limit,
                "memory_mib": memory_mib,
            }
        )
    }


# ---------------------------------------------------------------------------
# The machine's own figures
# ---------------------------------------------------------------------------


def test_usable_cores_are_the_cpus_the_process_may_use(tmp_path) -> None:
    assert host_resources.usable_cores(cpu_count=10, cgroup_root=tmp_path) == 10
    assert host_resources.usable_cores() >= 1


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        # cgroup v2: no quota, a fractional quota rounded up, a quota above
        # the CPUs the process may use.
        ({"cpu.max": "max 100000"}, 10),
        ({"cpu.max": "150000 100000"}, 2),
        ({"cpu.max": "1600000 100000"}, 10),
        # cgroup v1: no quota, a quota of 2.5 CPUs.
        ({"cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"}, 10),
        ({"cpu/cpu.cfs_quota_us": "250000", "cpu/cpu.cfs_period_us": "100000"}, 3),
        # A file that cannot be read as a quota sets none.
        ({"cpu.max": "unexpected"}, 10),
        ({"cpu/cpu.cfs_quota_us": "100000", "cpu/cpu.cfs_period_us": "0"}, 10),
    ],
)
def test_a_cgroup_cpu_quota_limits_the_usable_cores(tmp_path, files, expected) -> None:
    for relative, text in files.items():
        _write(tmp_path, relative, text)
    assert host_resources.usable_cores(cpu_count=10, cgroup_root=tmp_path) == expected


def test_total_memory_is_the_machines_memory(tmp_path) -> None:
    assert (
        host_resources.total_memory_bytes(
            physical_memory_bytes=32 * GIB, cgroup_root=tmp_path
        )
        == 32 * GIB
    )
    assert host_resources.total_memory_bytes() > 0


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"memory.max": "max"}, 32 * GIB),
        ({"memory.max": str(8 * GIB)}, 8 * GIB),
        ({"memory.max": str(64 * GIB)}, 32 * GIB),
        # cgroup v1 reports "no limit" as a number near 2**63.
        ({"memory/memory.limit_in_bytes": str(2**63 - 4096)}, 32 * GIB),
        ({"memory/memory.limit_in_bytes": str(12 * GIB)}, 12 * GIB),
        ({"memory.max": "unexpected"}, 32 * GIB),
    ],
)
def test_a_cgroup_memory_limit_limits_the_total_memory(
    tmp_path, files, expected
) -> None:
    for relative, text in files.items():
        _write(tmp_path, relative, text)
    assert (
        host_resources.total_memory_bytes(
            physical_memory_bytes=32 * GIB, cgroup_root=tmp_path
        )
        == expected
    )


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({"SC_PAGE_SIZE": 16384, "SC_PHYS_PAGES": 96 * 2**16}, 96 * GIB),
        ({"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": -1}, None),
        ({"SC_PAGE_SIZE": 4096}, None),
        (None, None),
    ],
)
def test_the_machines_memory_is_read_from_sysconf_or_not_at_all(
    monkeypatch, values, expected
) -> None:
    """Linux and macOS give both values. A system without sysconf, or without
    the name, reads as None, and so does sysconf's indeterminate -1."""

    def sysconf(name):
        if name not in values:
            raise ValueError(f"unrecognized configuration name {name!r}")
        return values[name]

    if values is None:
        monkeypatch.delattr(host_resources.os, "sysconf")
    else:
        monkeypatch.setattr(host_resources.os, "sysconf", sysconf)
    assert host_resources.machine_memory_bytes() == expected


def test_the_machines_cpu_count_is_os_cpu_count(monkeypatch) -> None:
    monkeypatch.setattr(host_resources.os, "cpu_count", lambda: 7)
    assert host_resources.machine_cpu_count() == 7
    monkeypatch.setattr(host_resources.os, "cpu_count", lambda: None)
    assert host_resources.machine_cpu_count() is None


def test_total_memory_is_refused_where_the_machine_does_not_give_it(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(host_resources, "machine_memory_bytes", lambda: None)
    with pytest.raises(host_resources.HostResourcesError, match="physical memory"):
        host_resources.total_memory_bytes(cgroup_root=tmp_path, environ={})


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"memory.max": str(8 * GIB)}, 8 * GIB),
        ({"memory.max": "max"}, None),
        ({"memory/memory.limit_in_bytes": str(4 * GIB)}, 4 * GIB),
        ({"memory/memory.limit_in_bytes": "9223372036854771712"}, None),
        # A v2 file that is not a number leaves the v1 file to be read.
        (
            {
                "memory.max": "not a number",
                "memory/memory.limit_in_bytes": str(2 * GIB),
            },
            2 * GIB,
        ),
        ({}, None),
    ],
)
def test_a_containers_memory_limit_is_read_from_its_cgroup(
    tmp_path, files, expected
) -> None:
    """cgroup v2's memory.max, else cgroup v1's limit: a number of bytes, or
    "max" and v1's near-2**63 value for no limit (microcosm#931)."""

    for relative, text in files.items():
        _write(tmp_path, relative, text)
    assert host_resources.cgroup_memory_limit_bytes(tmp_path) == expected


def test_no_cgroup_is_read_off_linux(monkeypatch) -> None:
    monkeypatch.setattr(host_resources.sys, "platform", "darwin")
    assert host_resources.cgroup_memory_limit_bytes() is None
    assert host_resources.cgroup_cpu_quota() is None
    assert host_resources.cgroup_memory_in_use_bytes() is None


# ---------------------------------------------------------------------------
# Modal stage containers
# ---------------------------------------------------------------------------


def test_a_modal_container_plans_with_the_memory_it_requested(tmp_path) -> None:
    """Modal sets no memory limit for these classes and gVisor reports the
    host's memory, so the request is the figure (Anthony, 1 December)."""

    _write(tmp_path, "memory.max", str(512 * GIB))
    assert (
        host_resources.total_memory_bytes(
            physical_memory_bytes=1024 * GIB,
            cgroup_root=tmp_path,
            environ=_modal(memory_mib=112 * 1024),
        )
        == 112 * GIB
    )


@pytest.mark.parametrize(
    ("cpu", "cpu_limit", "expected"),
    [
        # The base and ACS staging classes set a limit equal to the request.
        (4.0, 4.0, 4),
        (16.0, 16.0, 16),
        # A limit above the request, and a fractional one, rounded up.
        (0.5, 1.5, 2),
        # No limit (check, heavy, light): the request, rounded up.
        (4.0, None, 4),
        (2.0, None, 2),
        (0.125, None, 1),
    ],
)
def test_a_modal_container_plans_with_its_classes_cpu_figure(
    tmp_path, cpu, cpu_limit, expected
) -> None:
    """The class's CPU limit, or its request when it sets none (Anthony,
    1 December); the CPUs gVisor shows and any quota play no part."""

    _write(tmp_path, "cpu.max", "100000 100000")
    assert (
        host_resources.usable_cores(
            cpu_count=64,
            cgroup_root=tmp_path,
            environ=_modal(cpu=cpu, cpu_limit=cpu_limit),
        )
        == expected
    )


@pytest.mark.parametrize(
    "value",
    [
        "not json",
        "[]",
        json.dumps({"class": "heavy", "cpu": 4.0, "memory_mib": 1024}),
        json.dumps({"class": "heavy", "cpu": 0, "cpu_limit": None, "memory_mib": 1024}),
        json.dumps(
            {"class": "heavy", "cpu": 4.0, "cpu_limit": None, "memory_mib": 1.5}
        ),
    ],
)
def test_a_modal_request_that_is_not_one_is_refused_for_sizing(value) -> None:
    """Telemetry leaves such a value out; sizing refuses it, so a build in a
    Modal container never plans from the host's readings."""

    environ = {MODAL: value}
    assert host_resources.modal_resources(environ) is None
    with pytest.raises(host_resources.HostResourcesError, match=MODAL):
        host_resources.total_memory_bytes(environ=environ)
    with pytest.raises(host_resources.HostResourcesError, match=MODAL):
        host_resources.usable_cores(environ=environ)


def test_modal_resources_reads_the_runners_request() -> None:
    environ = _modal(cpu=4.0, cpu_limit=4.0, memory_mib=112 * 1024, name="base")
    assert host_resources.modal_resources(environ) == {
        "class": "base",
        "cpu": 4.0,
        "cpu_limit": 4.0,
        "memory_mib": 112 * 1024,
    }
    assert host_resources.modal_resources({}) is None


# ---------------------------------------------------------------------------
# Memory free now
# ---------------------------------------------------------------------------


def test_available_memory_is_the_machines_figure_outside_a_container(
    tmp_path,
) -> None:
    assert (
        host_resources.available_memory_bytes(
            machine_available_bytes=20 * GIB, cgroup_root=tmp_path, environ={}
        )
        == 20 * GIB
    )


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        # cgroup v2: 8 GiB limit, 6 GiB in use of which 1 GiB is inactive
        # file pages the kernel reclaims first: 3 GiB of room.
        (
            {
                "memory.max": str(8 * GIB),
                "memory.current": str(6 * GIB),
                "memory.stat": f"anon 123\ninactive_file {GIB}\nactive_file 7",
            },
            3 * GIB,
        ),
        # cgroup v1, the same figures under its names.
        (
            {
                "memory/memory.limit_in_bytes": str(8 * GIB),
                "memory/memory.usage_in_bytes": str(6 * GIB),
                "memory/memory.stat": f"total_inactive_file {GIB}",
            },
            3 * GIB,
        ),
        # Use above the limit leaves no room; no limit leaves the machine's.
        ({"memory.max": str(4 * GIB), "memory.current": str(5 * GIB)}, 0),
        ({"memory.max": "max", "memory.current": str(5 * GIB)}, 20 * GIB),
        # A limit whose use cannot be read leaves the machine's figure.
        ({"memory.max": str(4 * GIB)}, 20 * GIB),
    ],
)
def test_available_memory_inside_a_cgroup_is_the_room_left_under_its_limit(
    tmp_path, files, expected
) -> None:
    for relative, text in files.items():
        _write(tmp_path, relative, text)
    assert (
        host_resources.available_memory_bytes(
            machine_available_bytes=20 * GIB, cgroup_root=tmp_path, environ={}
        )
        == expected
    )


def test_available_memory_in_a_modal_container_is_the_room_left_in_its_request(
    tmp_path,
) -> None:
    """A 16 GiB request on a 64 GiB host with 60 GiB available: 4 GiB in use,
    12 GiB of the request left."""

    assert (
        host_resources.available_memory_bytes(
            machine_available_bytes=60 * GIB,
            physical_memory_bytes=64 * GIB,
            cgroup_root=tmp_path,
            environ=_modal(memory_mib=16 * 1024),
        )
        == 12 * GIB
    )
    assert (
        host_resources.available_memory_bytes(
            machine_available_bytes=40 * GIB,
            physical_memory_bytes=64 * GIB,
            cgroup_root=tmp_path,
            environ=_modal(memory_mib=16 * 1024),
        )
        == 0
    )


def test_available_memory_reads_psutil_when_no_figure_is_given(
    monkeypatch, tmp_path
) -> None:
    fake_psutil = types.ModuleType("psutil")
    fake_psutil.virtual_memory = lambda: types.SimpleNamespace(available=5 * GIB)
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    assert (
        host_resources.available_memory_bytes(cgroup_root=tmp_path, environ={})
        == 5 * GIB
    )


# ---------------------------------------------------------------------------
# The operator's settings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "fraction", "amount"),
    [
        ("0.75", Fraction(3, 4), None),
        ("1", Fraction(1), None),
        ("1.0", Fraction(1), None),
        (".5", Fraction(1, 2), None),
        ("0.333", Fraction(333, 1000), None),
        ("24GiB", None, 24 * GIB),
        ("1.5GiB", None, 3 * GIB // 2),
        ("0.5GiB", None, GIB // 2),
    ],
)
def test_a_memory_budget_is_a_share_or_an_amount(text, fraction, amount) -> None:
    budget = host_resources.parse_memory_budget(text)
    assert (budget.text, budget.fraction, budget.amount_bytes) == (
        text,
        fraction,
        amount,
    )


@pytest.mark.parametrize(
    "text",
    [
        "0",
        "0.0",
        "1.5",
        "24",
        "2",
        "-0.5",
        "24GB",
        "24G",
        "0GiB",
        "GiB",
        "nan",
        "inf",
        "1e-1",
        " 0.5",
        "0.5 ",
        "",
        ".",
        "24 GiB",
        "٠.5",
    ],
)
def test_anything_else_is_not_a_memory_budget(text) -> None:
    """A bare number above 1 could mean GiB or a share, so it is refused."""
    with pytest.raises(host_resources.HostResourcesError, match="--memory-budget"):
        host_resources.parse_memory_budget(text)


def test_a_share_of_memory_rounds_down_to_a_whole_byte() -> None:
    share = host_resources.parse_memory_budget("0.75")
    for total in (32 * GIB, 32 * 10**9 + 1, 7):
        assert share.bytes_of(total) == total * 3 // 4
    assert host_resources.parse_memory_budget("24GiB").bytes_of(128 * GIB) == 24 * GIB


@pytest.mark.parametrize(("text", "expected"), [("4", 4), ("007", 7), ("96", 96)])
def test_max_cores_is_a_positive_whole_number(text, expected) -> None:
    assert host_resources.parse_max_cores(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "0",
        "-1",
        "+4",
        "4.0",
        " 4",
        "four",
        "٣",
        "",
        pytest.param("9" * 5000, id="long"),
    ],
)
def test_anything_else_is_not_a_core_count(text) -> None:
    with pytest.raises(host_resources.HostResourcesError, match="--max-cores"):
        host_resources.parse_max_cores(text)


def test_the_default_budget_is_three_quarters_of_memory_and_every_usable_core(
    tmp_path,
) -> None:
    budget = host_resources.resource_budget(
        {}, total_memory_bytes=32 * GIB, usable_cores=10
    )
    assert budget.memory_budget.text == "0.75"
    assert budget.memory_budget_bytes == 24 * GIB
    assert (budget.max_cores, budget.cores) == (None, 10)
    blank = host_resources.resource_budget(
        {BUDGET: "", MAX_CORES: ""}, total_memory_bytes=32 * GIB, usable_cores=10
    )
    assert blank == budget


def test_the_settings_set_the_budget_and_the_cores() -> None:
    budget = host_resources.resource_budget(
        {BUDGET: "24GiB", MAX_CORES: "4"}, total_memory_bytes=128 * GIB, usable_cores=18
    )
    assert budget.memory_budget_bytes == 24 * GIB
    assert (budget.usable_cores, budget.max_cores, budget.cores) == (18, 4, 4)
    share = host_resources.resource_budget(
        {BUDGET: "0.5", MAX_CORES: "32"}, total_memory_bytes=128 * GIB, usable_cores=18
    )
    assert share.memory_budget_bytes == 64 * GIB
    # --max-cores above the usable cores plans for the usable cores.
    assert share.cores == 18


def test_a_budget_above_the_total_memory_is_refused() -> None:
    with pytest.raises(host_resources.HostResourcesError, match="above"):
        host_resources.resource_budget(
            {BUDGET: "48GiB"}, total_memory_bytes=32 * GIB, usable_cores=4
        )
    with pytest.raises(host_resources.HostResourcesError, match=BUDGET):
        host_resources.resource_budget(
            {BUDGET: "75"}, total_memory_bytes=32 * GIB, usable_cores=4
        )
    with pytest.raises(host_resources.HostResourcesError, match=MAX_CORES):
        host_resources.resource_budget(
            {MAX_CORES: "many"}, total_memory_bytes=32 * GIB, usable_cores=4
        )


def test_the_budget_reads_this_machine_and_says_where_each_figure_came_from(
    tmp_path,
) -> None:
    _write(tmp_path, "memory.max", str(8 * GIB))
    _write(tmp_path, "cpu.max", "200000 100000")
    budget = host_resources.resource_budget({}, cgroup_root=tmp_path)
    assert (budget.total_memory_bytes, budget.memory_source) == (
        min(8 * GIB, host_resources.machine_memory_bytes()),
        "cgroup_limit"
        if host_resources.machine_memory_bytes() > 8 * GIB
        else "physical_memory",
    )
    assert budget.cores_source in ("cgroup_quota", "process_cpu_count")
    modal = host_resources.resource_budget(
        {**_modal(cpu=4.0, cpu_limit=None, memory_mib=128 * 1024), MAX_CORES: "2"},
        cgroup_root=tmp_path,
    )
    assert modal.record() == {
        "total_memory_bytes": 128 * GIB,
        "memory_source": "modal_request",
        "usable_cores": 4,
        "cores_source": "modal_cpu_request",
        "memory_budget": "0.75",
        "memory_budget_bytes": 96 * GIB,
        "max_cores": 2,
        "cores": 2,
    }
    line = modal.describe()
    for text in (
        "96.00 GiB",
        "75% of memory",
        "128.00 GiB",
        "modal_request",
        "--max-cores 2",
        "modal_cpu_request",
    ):
        assert text in line, text


# ---------------------------------------------------------------------------
# The build commands' options
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--max-cores", "4"], {MAX_CORES: "4"}),
        (["--max-cores=4"], {MAX_CORES: "4"}),
        (["--memory-budget", "0.5", "--out", "x"], {BUDGET: "0.5"}),
        (
            ["--memory-budget=24GiB", "--max-cores", "2", "--max-cores", "3"],
            {BUDGET: "24GiB", MAX_CORES: "3"},
        ),
        # Nothing after "--" is an option; a trailing option without its
        # value is left for argparse to refuse.
        (["--", "--max-cores", "4"], {}),
        (["--max-cores"], {}),
        (["--max-cores-other", "4", "--stage", "all"], {}),
        ([], {}),
    ],
)
def test_the_options_are_copied_into_their_variables(argv, expected) -> None:
    environ = {"UNRELATED": "value"}
    host_resources.apply_resource_options(argv, environ)
    assert environ == {"UNRELATED": "value", **expected}


def test_an_option_that_is_not_a_setting_is_refused_before_anything_loads() -> None:
    environ: dict[str, str] = {}
    with pytest.raises(host_resources.HostResourcesError, match="--max-cores"):
        host_resources.apply_resource_options(["--max-cores", "four"], environ)
    with pytest.raises(host_resources.HostResourcesError, match="--memory-budget"):
        host_resources.apply_resource_options(["--memory-budget", "75"], environ)
    assert environ == {}


def test_an_option_that_disagrees_with_its_variable_is_refused() -> None:
    environ = {MAX_CORES: "8"}
    with pytest.raises(host_resources.HostResourcesError, match=MAX_CORES):
        host_resources.apply_resource_options(["--max-cores", "4"], environ)
    assert environ == {MAX_CORES: "8"}
    # The same setting, however it is written, is not a disagreement.
    same = {MAX_CORES: "4", BUDGET: "0.50"}
    host_resources.apply_resource_options(
        ["--max-cores", "04", "--memory-budget", ".5"], same
    )
    assert same == {MAX_CORES: "04", BUDGET: ".5"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-weight-ratio")
    host_resources.add_resource_arguments(parser)
    return parser


def test_a_parser_takes_both_options_and_names_them_in_its_help() -> None:
    parser = _parser()
    args = parser.parse_args(["--memory-budget", "0.5", "--max-cores", "4"])
    assert (args.memory_budget, args.max_cores) == ("0.5", "4")
    assert parser.parse_args([]).memory_budget is None
    help_text = parser.format_help()
    assert "--memory-budget" in help_text and "--max-cores" in help_text


def test_an_option_that_reached_its_variable_gives_the_budget() -> None:
    args = _parser().parse_args(["--max-cores", "4"])
    environ = {MAX_CORES: "4"}
    budget = host_resources.check_resource_arguments(args, environ)
    assert budget.max_cores == 4
    stream = io.StringIO()
    host_resources.report_resource_budget(args, environ, stream=stream)
    assert stream.getvalue().startswith("Resource budget: ")
    # A namespace without the options, as tests of the commands build, reads
    # the variables alone.
    assert (
        host_resources.check_resource_arguments(argparse.Namespace(), {}).max_cores
        is None
    )


def test_an_abbreviated_option_that_never_reached_its_variable_is_refused() -> None:
    """argparse takes --max-core for --max-cores, but the copy before numpy
    loaded did not, so the libraries never saw it."""

    args = _parser().parse_args(["--max-core", "4"])
    assert args.max_cores == "4"
    with pytest.raises(host_resources.HostResourcesError, match="in full"):
        host_resources.check_resource_arguments(args, {})
    with pytest.raises(SystemExit, match="--max-cores"):
        host_resources.report_resource_budget(args, {}, stream=io.StringIO())


def test_a_refused_budget_stops_the_command() -> None:
    with pytest.raises(SystemExit, match=BUDGET):
        host_resources.report_resource_budget(
            argparse.Namespace(), {BUDGET: "1.5"}, stream=io.StringIO()
        )


# ---------------------------------------------------------------------------
# Loading the module from its file
# ---------------------------------------------------------------------------


def _run_loader(*arguments: str, environ: dict[str, str] | None = None):
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in (MODAL, BUDGET, MAX_CORES)
    }
    environment.update(environ or {})
    return subprocess.run(
        [sys.executable, str(LOADER), *arguments],
        cwd=REPOSITORY,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_loader_prints_a_figure_without_loading_the_build_package() -> None:
    completed = _run_loader("total-memory-bytes", environ=_modal(memory_mib=16 * 1024))
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == str(16 * GIB)
    cores = _run_loader("usable-cores", environ=_modal(cpu=2.0, cpu_limit=3.0))
    assert cores.stdout.strip() == "3"
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'tools');"
            "from load_host_resources import load_host_resources;"
            "module = load_host_resources();"
            "assert load_host_resources() is module;"
            "print(module.total_memory_bytes() > 0,"
            " 'microcosm.build' in sys.modules, 'numpy' in sys.modules)",
        ],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.split() == ["True", "False", "False"]


def test_the_loader_refuses_an_unknown_figure_and_an_unusable_request() -> None:
    assert _run_loader("memory").returncode == 2
    refused = _run_loader("total-memory-bytes", environ={MODAL: "not json"})
    assert refused.returncode == 1
    assert MODAL in refused.stderr


def test_the_loader_reads_available_memory_through_psutil(tmp_path) -> None:
    (tmp_path / "psutil.py").write_text(
        "from types import SimpleNamespace\n"
        f"def virtual_memory():\n    return SimpleNamespace(available={3 * GIB})\n"
    )
    completed = _run_loader(
        "available-memory-bytes", environ={"PYTHONPATH": str(tmp_path)}
    )
    assert completed.returncode == 0, completed.stderr
    assert int(completed.stdout) <= 3 * GIB
