"""Each country's check file: its name, ``checks.json``, and its layout.

Tracker task 7b · 9 named the check file ``<country>/checks.json`` (it was
``gates.json``), listing its checks under ``checks``, each naming the check
it runs under ``check``; tracker task 7b · 10 renamed it. The digests
(``policy_sha256``, ``gates_manifest_sha256``) are computed over the entries
in the old layout, ``gates`` with each naming its ``gate``; the release
contract pins them and every published build records them, so the rename
moves none of them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from microcosm.build import country_spec, verification
from microcosm.build.country_spec import GatesManifest, load_country_spec
from microcosm.build.gate_battery import gates_manifest_sha256, gates_policy_sha256
from microcosm.build.transport.compose import support_structural_columns

PACKAGE_ROOT = Path(country_spec.__file__).parent
COUNTRIES = tuple(
    sorted(path.parent.name for path in PACKAGE_ROOT.glob("*/country_package.json"))
)
TRANSPORT_GRAPHS = tuple(sorted(PACKAGE_ROOT.glob("*/transport_graph.json")))


def _declared_paths(country: str) -> set[str]:
    package = json.loads(
        (PACKAGE_ROOT / country / "country_package.json").read_text(encoding="utf-8")
    )
    return {row["path"] for row in package["resources"]}


def _committed(country: str) -> dict:
    path = PACKAGE_ROOT / country / "checks.json"
    assert path.is_file(), f"{country} has no checks.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _as_report_copy(committed: dict) -> dict:
    """The committed file in the old layout, which the digests are computed over."""

    copy = {key: value for key, value in committed.items() if key != "checks"}
    copy["gates"] = [
        {("gate" if key == "check" else key): value for key, value in entry.items()}
        for entry in committed["checks"]
    ]
    return copy


def test_the_check_file_is_named_checks_json() -> None:
    assert getattr(country_spec, "CHECK_FILE_NAME", None) == "checks.json"
    assert verification.CHECK_FILE_NAME == "checks.json"


def test_there_are_countries_to_check() -> None:
    assert {"uk", "us", "be", "nz"} <= set(COUNTRIES)
    assert len(TRANSPORT_GRAPHS) >= 2


@pytest.mark.parametrize("country", COUNTRIES)
def test_each_country_declares_checks_json_and_no_gates_json(country: str) -> None:
    declared = _declared_paths(country)
    assert "checks.json" in declared
    assert "gates.json" not in declared
    assert (PACKAGE_ROOT / country / "checks.json").is_file()
    assert not (PACKAGE_ROOT / country / "gates.json").exists()


@pytest.mark.parametrize("country", COUNTRIES)
def test_each_committed_check_file_lists_its_checks_by_check(country: str) -> None:
    committed = _committed(country)
    assert "gates" not in committed
    assert committed["checks"]
    for entry in committed["checks"]:
        assert "gate" not in entry, entry["id"]
        assert entry["check"], entry["id"]
        assert entry["group"] in {"build", "promotion"}, entry["id"]


@pytest.mark.parametrize("country", COUNTRIES)
def test_the_committed_file_and_the_report_copy_read_alike(country: str) -> None:
    """Both layouts give one manifest, so the check digests do not move."""

    assert hasattr(GatesManifest, "from_check_file")
    committed = _committed(country)
    from_file = GatesManifest.from_check_file(committed, country=country)
    from_copy = GatesManifest.from_mapping(
        _as_report_copy(committed), country=country, require_group=True
    )
    assert from_file == from_copy
    assert from_file == load_country_spec(country).gates
    assert gates_policy_sha256(from_file) == gates_policy_sha256(from_copy)
    assert gates_manifest_sha256(from_file) == gates_manifest_sha256(from_copy)


def test_a_check_file_in_the_old_layout_is_refused() -> None:
    assert hasattr(GatesManifest, "from_check_file")
    old_layout = _as_report_copy(_committed("uk"))
    with pytest.raises(ValueError, match=r"checks\.json.*'gates'.*7b · 10"):
        GatesManifest.from_check_file(old_layout, country="uk")


def test_a_committed_entry_that_names_its_gate_is_refused() -> None:
    assert hasattr(GatesManifest, "from_check_file")
    committed = _committed("uk")
    entry = dict(committed["checks"][0])
    entry["gate"] = entry.pop("check")
    committed["checks"] = [entry, *committed["checks"][1:]]
    with pytest.raises(ValueError, match=r"'gate'.*'check'"):
        GatesManifest.from_check_file(committed, country="uk")


def test_a_committed_entry_without_a_group_is_refused() -> None:
    assert hasattr(GatesManifest, "from_check_file")
    committed = _committed("uk")
    entry = dict(committed["checks"][0])
    del entry["group"]
    committed["checks"] = [entry, *committed["checks"][1:]]
    with pytest.raises(ValueError, match="group"):
        GatesManifest.from_check_file(committed, country="uk")


def _transport_spec(resource_name: str, document: dict) -> dict:
    return {"country": "be", "resources": {resource_name: document}}


_SUPPORT_ROW = {"entity": "person", "column": "age", "reason": "drawn by the donor"}
_SUPPORT_CHECK_FILE = {
    "version": 1,
    "country": "be",
    "policy": "fixture",
    "phases": ["terminal"],
    "checks": [
        {
            "id": "support_rows",
            "check": "support",
            "phase": "terminal",
            "criticality": "release_blocking",
            "group": "build",
            "parameters": {"structural_columns": [_SUPPORT_ROW]},
        }
    ],
}


def test_the_transport_build_reads_the_renamed_check_file() -> None:
    spec = _transport_spec("checks", _SUPPORT_CHECK_FILE)
    assert support_structural_columns(spec) == [_SUPPORT_ROW]


def test_the_transport_build_refuses_a_check_file_under_its_old_name() -> None:
    spec = _transport_spec("gates", _as_report_copy(_SUPPORT_CHECK_FILE))
    with pytest.raises(ValueError, match=r"checks\.json.*7b · 10"):
        support_structural_columns(spec)


def test_the_transport_build_refuses_the_old_layout_under_the_new_name() -> None:
    """A ``checks`` resource still listing its entries under ``gates`` is
    refused, rather than read as a check file with no checks (review round 4)."""
    spec = _transport_spec("checks", _as_report_copy(_SUPPORT_CHECK_FILE))
    with pytest.raises(ValueError, match=r"checks\.json.*'gates'.*7b · 10"):
        support_structural_columns(spec)


def test_a_transport_check_report_written_before_the_rename_still_decodes() -> None:
    """The transport check step records its check file in its report. A report
    written before tracker task 7b · 10 records it under ``gates``, each entry
    naming its ``gate``, and decodes to the same checks."""
    from microcosm.build.transport.gate_kernels import _report_manifest

    before = _report_manifest(_as_report_copy(_SUPPORT_CHECK_FILE), country="be")
    assert before == _report_manifest(_SUPPORT_CHECK_FILE, country="be")
    assert [entry.gate for entry in before.gates] == ["support"]


@pytest.mark.parametrize("graph", TRANSPORT_GRAPHS, ids=lambda path: path.parent.name)
def test_each_transport_graph_hands_its_check_step_the_renamed_file(
    graph: Path,
) -> None:
    document = json.loads(graph.read_text(encoding="utf-8"))
    bound = [
        (name, value["resource"])
        for node in document["nodes"]
        if node["kernel"] == "gates.battery@1"
        for name, value in node["params"].items()
        if isinstance(value, dict) and "resource" in value
    ]
    assert bound
    assert {resource for _, resource in bound} == {"checks"}
