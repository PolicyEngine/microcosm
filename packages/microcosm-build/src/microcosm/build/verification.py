"""What a verification report records of the checks, for every country.

The verification command (``tools/verify_build.py``, tracker task 7b · 10)
writes one report, :mod:`microcosm.data.verification_report`, for the build
it verifies. Its check results come from the reports the check runner
(:mod:`microcosm.build.gate_battery`) wrote while the build ran and while it
was verified, and its check file is the country's ``gates.json``. This
module derives both, so each country's verification records them the same
way:

- :func:`check_file_reference` names the country's committed ``gates.json``
  by the SHA-256 of its bytes and the two digests of its entries that each
  check report carries (``gates_manifest_sha256`` and ``policy_sha256``).
- :func:`check_results` gives each check of the manifest its group, phase,
  blocking setting and status: the status each check report recorded for
  it, the worse of two when two reports ran it, or ``skipped`` for every
  check of a group whose mode is ``skip``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping
from importlib import resources
from typing import Any

from microcosm.build.country_spec import GatesManifest
from microcosm.build.gate_battery import gates_manifest_sha256, gates_policy_sha256
from microcosm.data.verification_report import CHECK_GROUPS, combined_status

__all__ = ["CHECK_FILE_NAME", "check_file_reference", "check_results"]

#: The check file each country package holds.
CHECK_FILE_NAME = "gates.json"


def check_file_reference(country: str, gates: GatesManifest) -> dict[str, str]:
    """The country's committed check file, as a verification report names it.

    ``gates`` is the manifest loaded from that file
    (:func:`microcosm.build.country_spec.load_gates_manifest`); its digests
    are the ones a check report run over the whole file would carry.
    """

    raw = (
        resources.files(f"microcosm.build.{country}")
        .joinpath(CHECK_FILE_NAME)
        .read_bytes()
    )
    return {
        "filename": CHECK_FILE_NAME,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "gates_manifest_sha256": gates_manifest_sha256(gates),
        "policy_sha256": gates_policy_sha256(gates),
    }


def check_results(
    gates: GatesManifest,
    *,
    modes: Mapping[str, str],
    reports: Mapping[str, Mapping[str, Any]],
    excluded: Collection[str] = (),
) -> dict[str, dict[str, Any]]:
    """Each check's result, in the manifest's order.

    ``modes`` gives each group its ``--checks`` mode. ``reports`` are the
    check reports read, by name, each the runner's report payload (its
    ``gates`` keyed by check id). ``excluded`` are the ids of checks this
    verification does not cover (the UK's local-area checks in a national
    build), which get no result.

    Raises:
        ValueError: A check of a group that was not skipped is in no report,
            or a report records a check the manifest does not declare.
    """

    declared = {entry.id for entry in gates.gates}
    for name, report in reports.items():
        undeclared = sorted(set(report.get("gates", {})) - declared)
        if undeclared:
            raise ValueError(
                f"the check report {name!r} records checks the check file does "
                f"not declare: {undeclared}."
            )
    results: dict[str, dict[str, Any]] = {}
    unreported: list[str] = []
    for entry in gates.gates:
        if entry.id in excluded:
            continue
        if entry.group not in CHECK_GROUPS:
            raise ValueError(f"check {entry.id!r} has no known group {entry.group!r}.")
        if modes[entry.group] == "skip":
            status, statuses = "skipped", {}
        else:
            statuses = {
                name: str(report["gates"][entry.id]["status"])
                for name, report in reports.items()
                if entry.id in report.get("gates", {})
            }
            if not statuses:
                unreported.append(entry.id)
                continue
            status = combined_status(statuses.values())
        results[entry.id] = {
            "group": entry.group,
            "phase": entry.phase,
            "criticality": entry.criticality,
            "status": status,
            "statuses": statuses,
        }
    if unreported:
        raise ValueError(
            f"checks of a group that was not skipped are in no check report: "
            f"{unreported}."
        )
    return results
