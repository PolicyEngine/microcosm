"""The Route A supervisor and sampler read memory the build's way.

``tools/route_a/supervise.py`` admits a stage only when enough memory is free,
and stops it when its processes' memory footprint passes the memory budget
(tracker task 2.6 · 4); ``tools/route_a/sample_series.py`` records free memory
and the footprint over a stage. Free memory and the budget come from
``microcosm.build.host_resources`` (tracker task 1.8 · 1), and each process's
footprint from ``microcosm.build.worker_pool.process_memory_bytes``, which the
pool's own memory caps read. Both modules are loaded from their files
(``tools/load_host_resources.py``) rather than through the ``microcosm.build``
package, which would load numpy and pandas into a process that runs beside
every stage. The tools need psutil for their process trees, which the
engine-free environment does not install, so a stand-in psutil module is put
in its place here.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import types
from collections.abc import Mapping
from pathlib import Path

import pytest

from test_support.microcosm_build.route_a_driver import ROUTE_A_TOOLS

GIB = 2**30
MIB = 2**20


class _PsutilError(Exception):
    pass


class _StandInProcess:
    """One process of a stand-in tree: its resident memory and its children."""

    def __init__(
        self, pid: int, rss: int, children: list[_StandInProcess] | None = None
    ) -> None:
        self.pid = pid
        self._rss = rss
        self._children = children or []

    def memory_info(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(rss=self._rss)

    def cpu_times(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(user=1.0, system=0.5)

    def children(self, recursive: bool = False) -> list[_StandInProcess]:
        assert recursive
        return list(self._children)


#: The stand-in tree's pid for the stage's own process, whatever its real pid.
ROOT = 0


def _fake_psutil(
    resident_bytes: Mapping[int, int] | None = None,
) -> types.ModuleType:
    """A stand-in whose machine-wide figure is far above what host_resources
    is made to report, so the tests show which one the tools used.

    ``resident_bytes`` gives each process of the stage's tree its resident
    memory: :data:`ROOT` for the stage's own process, whatever pid it has, and
    other keys for its children.
    """

    module = types.ModuleType("psutil")
    module.Error = _PsutilError
    module.virtual_memory = lambda: types.SimpleNamespace(available=500 * GIB)
    module.swap_memory = lambda: types.SimpleNamespace(used=0)
    module.pid_exists = lambda pid: True
    tree = dict(resident_bytes or {ROOT: 0})

    def process(pid: int) -> _StandInProcess:
        children = [
            _StandInProcess(child_pid, rss)
            for child_pid, rss in tree.items()
            if child_pid != ROOT
        ]
        return _StandInProcess(pid, tree[ROOT], children)

    module.Process = process
    return module


def _build_module(monkeypatch, name: str) -> types.ModuleType:
    """The module ``tools/load_host_resources.py`` loads for ``name``; the
    tools load that same module."""

    monkeypatch.syspath_prepend(str(ROUTE_A_TOOLS.parent))
    from load_host_resources import load_build_module

    return load_build_module(name)


def _host_resources_from_file(monkeypatch, available_bytes: int) -> None:
    """Make the module ``tools/load_host_resources.py`` loads report
    ``available_bytes`` free."""

    monkeypatch.setattr(
        _build_module(monkeypatch, "host_resources"),
        "available_memory_bytes",
        lambda: available_bytes,
    )


def _footprints(monkeypatch, footprint_bytes: Mapping[int, int | None]) -> None:
    """Make ``worker_pool.process_memory_bytes``, loaded from its file, report
    ``footprint_bytes`` for each pid of the stand-in tree; :data:`ROOT` gives
    the stage's own process. ``None`` is a footprint it cannot read."""

    def process_memory_bytes(pid: int) -> int | None:
        return footprint_bytes[pid if pid in footprint_bytes else ROOT]

    monkeypatch.setattr(
        _build_module(monkeypatch, "worker_pool"),
        "process_memory_bytes",
        process_memory_bytes,
    )


def _load(
    monkeypatch,
    file_name: str,
    resident_bytes: Mapping[int, int] | None = None,
) -> types.ModuleType:
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(resident_bytes))
    specification = importlib.util.spec_from_file_location(
        f"route_a_{file_name.removesuffix('.py')}_under_test", ROUTE_A_TOOLS / file_name
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _limits(**changes: int) -> dict[str, int]:
    """The limits ``route_a.sh``'s ``write_config`` writes, with no memory
    limit among them: the supervisor reads the memory budget itself."""
    return {
        "wall_seconds": 600,
        "cpu_seconds": 600,
        "output_bytes": GIB,
        "log_bytes": GIB,
        "disk_floor_bytes": 0,
        "disk_floor_persist_seconds": 0,
        "disk_admission_bytes": 0,
        "available_ram_admission_bytes": 0,
        **changes,
    }


def _supervise(
    monkeypatch,
    tmp_path: Path,
    supervise: types.ModuleType,
    *,
    argv: list[str],
    env: Mapping[str, str] | None = None,
    limits: Mapping[str, int] | None = None,
) -> tuple[int, Path]:
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "argv": argv,
                "cwd": str(tmp_path),
                "env": dict(env or {}),
                "limits": dict(limits or _limits()),
            }
        )
    )
    out = tmp_path / "stage"
    monkeypatch.setattr(sys, "argv", ["supervise.py", str(out), str(config)])
    return supervise.main(), out


@pytest.mark.parametrize("explicit_path", [False, True])
def test_supervised_python_imports_from_the_stage_environment(
    monkeypatch, tmp_path: Path, explicit_path: bool
) -> None:
    _host_resources_from_file(monkeypatch, 5 * GIB)
    _footprints(monkeypatch, {ROOT: MIB})
    supervise = _load(monkeypatch, "supervise.py")
    for directory in ("decoy", "src", "configured"):
        package = tmp_path / directory / "stage_sentinel"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()

    # Empty prefix overrides let the old supervisor reach the import, too.
    inherited = {
        "PYTHONPATH": str(tmp_path / "decoy"),
        "PYTHONHOME": "",
        "PYTHONPLATLIBDIR": "",
        "PYTHONUSERBASE": "other",
        "PYTHONSTARTUP": "other.py",
        "PYTHONEXECUTABLE": "other",
        "PYTHONSAFEPATH": "1",
        "VIRTUAL_ENV": "other",
        "UV_PROJECT": "other",
        "UV_PROJECT_ENVIRONMENT": "other",
        "UV_PYTHON": "other",
        "UV_FROZEN": "1",
    }
    keep = {"PYTHONHASHSEED": "7", "PYTHONUNBUFFERED": "1", "STAGE_PARENT": "yes"}
    parent = {**inherited, **keep}
    monkeypatch.setattr(os, "environ", parent)
    config = {"STAGE_SETTING": "yes"}
    if explicit_path:
        config.update(PYTHONPATH=str(tmp_path / "configured"), UV_FROZEN="1")

    # Model an editable install: the worktree's src comes after PYTHONPATH.
    probe = """
import json, os, sys
from pathlib import Path

sys.path.append(str(Path.cwd() / "src"))
import stage_sentinel

drop, keep = map(json.loads, sys.argv[1:])
Path("probe.json").write_text(json.dumps({
    "origin": stage_sentinel.__file__,
    "present": [key for key in drop if key in os.environ],
    "kept": {key: os.environ.get(key) for key in keep},
}))
"""
    expected = {**keep, **config}
    expected.pop("UV_FROZEN", None)
    returncode, out = _supervise(
        monkeypatch,
        tmp_path,
        supervise,
        argv=[
            sys.executable,
            "-S",
            "-c",
            probe,
            json.dumps(sorted(inherited.keys() - expected.keys())),
            json.dumps(list(expected)),
        ],
        env=config,
    )

    assert returncode == 0
    assert json.loads((out / "RESULT.json").read_text())["status"] == "COMPLETED"
    result = json.loads((tmp_path / "probe.json").read_text())
    source = tmp_path / ("configured" if explicit_path else "src")
    assert Path(result["origin"]).resolve() == source / "stage_sentinel" / "__init__.py"
    assert result["present"] == []
    assert result["kept"] == expected
    assert parent == {**inherited, **keep}


def test_the_supervisor_admits_a_stage_by_host_resources_free_memory(
    monkeypatch, tmp_path: Path
) -> None:
    _host_resources_from_file(monkeypatch, 5 * GIB)
    path_before = list(sys.path)
    supervise = _load(monkeypatch, "supervise.py")
    assert sys.path == path_before
    returncode, out = _supervise(
        monkeypatch,
        tmp_path,
        supervise,
        argv=["true"],
        limits={"available_ram_admission_bytes": 8 * GIB, "disk_admission_bytes": 0},
    )

    assert returncode == 3

    admission = json.loads((out / "ADMISSION.json").read_text())
    assert admission["admitted"] is False
    assert admission["observed_available_ram_bytes"] == 5 * GIB
    assert json.loads((out / "RESULT.json").read_text()) == {
        "status": "REFUSED_ADMISSION"
    }


def test_the_supervisor_stops_a_stage_whose_footprint_passes_the_memory_budget(
    monkeypatch, tmp_path: Path
) -> None:
    """The stage's processes' footprints, summed, pass the 1 GiB budget its
    environment sets, while their resident memory is well under it: the
    supervisor stops the stage. A process whose footprint cannot be read
    counts its resident memory. The supervisor's own setting is not the
    stage's, and does not apply."""
    monkeypatch.setenv("MICROCOSM_MEMORY_BUDGET", "0.5")
    _host_resources_from_file(monkeypatch, 500 * GIB)
    _footprints(monkeypatch, {ROOT: 300 * MIB, 101: 700 * MIB, 102: None})
    supervise = _load(
        monkeypatch, "supervise.py", {ROOT: 100 * MIB, 101: 100 * MIB, 102: 100 * MIB}
    )

    returncode, out = _supervise(
        monkeypatch,
        tmp_path,
        supervise,
        argv=["sleep", "60"],
        env={"MICROCOSM_MEMORY_BUDGET": "1GiB"},
    )

    assert returncode == 1
    result = json.loads((out / "RESULT.json").read_text())
    assert result["status"] == "FAIL"
    assert result["refusal"] == "MEMORY_BUDGET"
    assert result["peak_footprint_bytes"] == 1_100 * MIB
    assert result["peak_rss_bytes"] == 300 * MIB
    assert result["memory_budget_bytes"] == GIB
    admission = json.loads((out / "ADMISSION.json").read_text())
    assert admission["memory_budget"]["memory_budget"] == "1GiB"
    assert admission["memory_budget"]["memory_budget_bytes"] == GIB


def test_the_supervisor_runs_a_stage_within_the_budget_under_no_fixed_limit(
    monkeypatch, tmp_path: Path
) -> None:
    """A stage whose limits carry no memory limit runs to completion within
    the default budget, 75% of memory, and its result records the peak
    footprint and resident memory beside the budget."""
    monkeypatch.delenv("MICROCOSM_MEMORY_BUDGET", raising=False)
    _host_resources_from_file(monkeypatch, 500 * GIB)
    _footprints(monkeypatch, {ROOT: 30 * MIB, 101: 50 * MIB})
    supervise = _load(monkeypatch, "supervise.py", {ROOT: 20 * MIB, 101: 40 * MIB})

    returncode, out = _supervise(
        monkeypatch,
        tmp_path,
        supervise,
        argv=[sys.executable, "-c", "import time; time.sleep(0.5)"],
    )

    assert returncode == 0
    result = json.loads((out / "RESULT.json").read_text())
    assert result["status"] == "COMPLETED"
    assert result["refusal"] is None
    assert result["peak_footprint_bytes"] == 80 * MIB
    assert result["peak_rss_bytes"] == 60 * MIB
    budget = json.loads((out / "ADMISSION.json").read_text())["memory_budget"]
    assert budget["memory_budget"] == "0.75"
    assert result["memory_budget_bytes"] == budget["memory_budget_bytes"]
    assert budget["memory_budget_bytes"] == int(budget["total_memory_bytes"] * 3 / 4)


@pytest.mark.parametrize(
    "setting", ["MICROCOSM_MEMORY_BUDGET", "MICROCOSM_MODAL_RESOURCES"]
)
def test_the_supervisor_refuses_a_stage_whose_budget_it_cannot_compute(
    monkeypatch, tmp_path: Path, setting: str
) -> None:
    """A budget that cannot be computed, from any of the settings it reads,
    stops the stage before it starts, and is not an admission refusal, which
    the driver retries for hours."""
    _host_resources_from_file(monkeypatch, 500 * GIB)
    supervise = _load(monkeypatch, "supervise.py")

    returncode, out = _supervise(
        monkeypatch,
        tmp_path,
        supervise,
        argv=["true"],
        env={setting: "lots"},
    )

    assert returncode == 1
    result = json.loads((out / "RESULT.json").read_text())
    assert result["status"] == "FAIL"
    assert result["refusal"] == "RESOURCE_BUDGET_ERROR"
    assert setting in result["error"]
    assert not (out / "COMMAND.json").exists()
    assert not (out / "PID.json").exists()


def test_the_supervisor_refuses_a_config_that_sets_a_resident_memory_limit(
    monkeypatch, tmp_path: Path
) -> None:
    """A config written for the resident memory limit the supervisor no
    longer reads, such as the procedures of the 18 October rerun record, is
    refused before the stage starts, rather than run under the budget without
    a word."""
    _host_resources_from_file(monkeypatch, 500 * GIB)
    supervise = _load(monkeypatch, "supervise.py")

    returncode, out = _supervise(
        monkeypatch,
        tmp_path,
        supervise,
        argv=["true"],
        limits=_limits(rss_bytes=32 * GIB),
    )

    assert returncode == 1
    result = json.loads((out / "RESULT.json").read_text())
    assert result["status"] == "FAIL"
    assert result["refusal"] == "RSS_LIMIT_NOT_READ"
    assert "rss_bytes" in result["error"]
    assert "MICROCOSM_MEMORY_BUDGET" in result["error"]
    assert not (out / "COMMAND.json").exists()
    assert not (out / "PID.json").exists()


def test_a_build_module_is_loaded_from_one_directory_per_process(
    monkeypatch, tmp_path: Path
) -> None:
    """The tools load each build module once per process, and refuse to load
    it again from another checkout, whose figures could differ."""
    loaded = _build_module(monkeypatch, "host_resources")
    from load_host_resources import load_build_module

    assert load_build_module("host_resources") is loaded
    (tmp_path / "host_resources.py").write_text("")
    with pytest.raises(ImportError, match="already loaded"):
        load_build_module("host_resources", tmp_path)


def _sample_once(
    monkeypatch, tmp_path: Path, sampler: types.ModuleType, series: Path
) -> list[dict[str, str]]:
    stage = tmp_path / "stage"
    stage.mkdir(exist_ok=True)
    (stage / "PID.json").write_text(json.dumps({"pid": os.getpid()}))

    def stop_after_one_row(_seconds: float) -> None:
        (stage / "RESULT.json").write_text("{}")

    monkeypatch.setattr(sampler.time, "sleep", stop_after_one_row)
    monkeypatch.setattr(
        sys,
        "argv",
        ["sample_series.py", str(stage), str(series), str(os.getpid()), "1"],
    )

    assert sampler.main() == 0

    with series.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_the_sampler_records_free_memory_and_the_footprint(
    monkeypatch, tmp_path: Path
) -> None:
    _host_resources_from_file(monkeypatch, 7 * GIB)
    _footprints(monkeypatch, {ROOT: 3 * GIB, 101: None})
    sampler = _load(monkeypatch, "sample_series.py", {ROOT: 2 * GIB, 101: GIB})

    rows = _sample_once(monkeypatch, tmp_path, sampler, tmp_path / "series.csv")

    assert len(rows) == 1
    assert rows[0]["available_ram_bytes"] == str(7 * GIB)
    assert rows[0]["tree_rss_bytes"] == str(3 * GIB)
    # The process whose footprint cannot be read counts its resident memory.
    assert rows[0]["tree_footprint_bytes"] == str(4 * GIB)


def test_the_sampler_moves_aside_a_series_with_other_columns(
    monkeypatch, tmp_path: Path
) -> None:
    """A stage restarted by a newer driver does not append rows under an
    older series' header: that series is moved aside, kept whole."""
    _host_resources_from_file(monkeypatch, 7 * GIB)
    _footprints(monkeypatch, {ROOT: GIB})
    sampler = _load(monkeypatch, "sample_series.py", {ROOT: GIB})
    series = tmp_path / "series.csv"
    older = "utc,stage_dir,child_pid,tree_rss_bytes\n2026-12-01T00:00:00Z,stage,1,5\n"
    series.write_text(older)

    rows = _sample_once(monkeypatch, tmp_path, sampler, series)

    assert len(rows) == 1
    assert rows[0]["tree_footprint_bytes"] == str(GIB)
    aside = [path for path in tmp_path.iterdir() if path.name.startswith("series.")]
    aside.remove(series)
    assert len(aside) == 1
    assert aside[0].read_text() == older
