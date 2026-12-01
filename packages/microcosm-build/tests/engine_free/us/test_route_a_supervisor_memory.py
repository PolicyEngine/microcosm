"""The Route A supervisor and sampler read free memory the build's one way.

``tools/route_a/supervise.py`` admits a stage only when enough memory is free,
and ``tools/route_a/sample_series.py`` records free memory over a stage. Both
read it through ``microcosm.build.host_resources`` (tracker task 1.8 · 1),
loaded from its file (``tools/load_host_resources.py``) rather than through the
``microcosm.build`` package, which would load numpy and pandas into a process
that runs beside every stage; a container's cgroup limit bounds the figure.
They need psutil for their process trees, which the engine-free environment
does not install, so a stand-in psutil module is put in its place here.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

from test_support.microcosm_build.route_a_driver import ROUTE_A_TOOLS

GIB = 2**30


class _PsutilError(Exception):
    pass


def _fake_psutil() -> types.ModuleType:
    """A stand-in whose machine-wide figure is far above what host_resources
    is made to report, so the tests show which one the tools used."""

    module = types.ModuleType("psutil")
    module.Error = _PsutilError
    module.virtual_memory = lambda: types.SimpleNamespace(available=500 * GIB)
    module.swap_memory = lambda: types.SimpleNamespace(used=0)
    module.pid_exists = lambda pid: True
    return module


def _host_resources_from_file(monkeypatch, available_bytes: int) -> None:
    """Make the module ``tools/load_host_resources.py`` loads report
    ``available_bytes`` free; the tools load that same module."""

    monkeypatch.syspath_prepend(str(ROUTE_A_TOOLS.parent))
    from load_host_resources import load_host_resources

    monkeypatch.setattr(
        load_host_resources(), "available_memory_bytes", lambda: available_bytes
    )


def _load(monkeypatch, file_name: str) -> types.ModuleType:
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil())
    specification = importlib.util.spec_from_file_location(
        f"route_a_{file_name.removesuffix('.py')}_under_test", ROUTE_A_TOOLS / file_name
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_the_supervisor_admits_a_stage_by_host_resources_free_memory(
    monkeypatch, tmp_path: Path
) -> None:
    _host_resources_from_file(monkeypatch, 5 * GIB)
    path_before = list(sys.path)
    supervise = _load(monkeypatch, "supervise.py")
    assert sys.path == path_before
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "argv": ["true"],
                "cwd": str(tmp_path),
                "limits": {
                    "available_ram_admission_bytes": 8 * GIB,
                    "disk_admission_bytes": 0,
                },
            }
        )
    )
    out = tmp_path / "stage"
    monkeypatch.setattr(sys, "argv", ["supervise.py", str(out), str(config)])

    assert supervise.main() == 3

    admission = json.loads((out / "ADMISSION.json").read_text())
    assert admission["admitted"] is False
    assert admission["observed_available_ram_bytes"] == 5 * GIB
    assert json.loads((out / "RESULT.json").read_text()) == {
        "status": "REFUSED_ADMISSION"
    }


def test_the_sampler_records_host_resources_free_memory(
    monkeypatch, tmp_path: Path
) -> None:
    _host_resources_from_file(monkeypatch, 7 * GIB)
    sampler = _load(monkeypatch, "sample_series.py")
    stage = tmp_path / "stage"
    stage.mkdir()
    series = tmp_path / "series.csv"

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
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["available_ram_bytes"] == str(7 * GIB)
