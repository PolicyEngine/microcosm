"""A UK local-area release candidate that passes every check.

The candidate preflight's tests and the ``local_release`` part's tests start
from this ``rowwise_candidate_manifest.json`` and change one field to make one
check fail. Its geography block is the stand-in spine's, whose supports
``uk_full_build_cli.patch_support_register`` registers. The build's four part
files, which the preflight reads, are written by :func:`write_build_part_files`;
:func:`part_file_from_outcomes` writes one part's file from the outcomes a
build decided it on, as the sign-off draft reads it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from test_support.microcosm_build.uk_check_parts import uk_conditions_holding
from test_support.microcosm_build.uk_full_build_cli import synthetic_geography_binding


def good_candidate_manifest(*, dataset_path: str, dataset_sha256: str) -> dict:
    """The manifest of a release candidate whose dataset is ``dataset_path``."""

    return {
        "release_role": "dense",
        "parameters": {
            "release_candidate": True,
            "epochs": 2000,
            "n_clones": 5,
            "skip_holdout": False,
            "doctrine": {
                "max_weight_ratio": 10.0,
                "target_weight_rule": "nation_nested_loss_family_sized_sqrt_count",
                "solve_epochs": 2000,
                "clone_count": 5,
                "frs_vintages": ["2022_23", "2023_24", "2024_25"],
            },
        },
        "releasable": True,
        "blocked_at_f100": False,
        "solve": {
            "measure_resolution": {"blocks": 1},
            "target_weight_rule_override": {},
        },
        "fit": {"rotated_holdout": {"n_folds": 5, "mean_holdout_loss": 0.2}},
        "census_household_uprating": {
            "applied": True,
            "grains": {
                "constituency": {"factor": 1.0335597414671631},
                "local_authority": {"factor": 1.0335595204737118},
            },
            "household_cells": {
                "applied": True,
                "cells": 1,
                "total_cells": 1,
                "attempted_cells": 1,
                "eligible_cells": 1,
                "skipped_cells": 0,
                "holds": [
                    {
                        "target_name": "ons.census.households@E14000001",
                        "geography_level": "constituency",
                        "from_period": 2021,
                        "to_period": 2025,
                        "attempted": True,
                        "eligible": True,
                        "applied": True,
                        "skipped": False,
                        "reason": "census_vintage_hold_uprated",
                    }
                ],
            },
            "tenure_cells": {
                "applied": True,
                "cells": 1,
                "total_cells": 1,
                "attempted_cells": 1,
                "eligible_cells": 1,
                "skipped_cells": 0,
                "holds": [
                    {
                        "attempted": True,
                        "eligible": True,
                        "applied": True,
                        "skipped": False,
                        "target_name": "ons.tenure.owned_outright@E14000001",
                        "geography_level": "constituency",
                        "from_period": 2021,
                        "to_period": 2025,
                        "reason": "census_vintage_hold_uprated",
                    }
                ],
            },
        },
        "measure_exclusions": {
            "obr.housing_benefit": {
                "reason": "synthetic gap",
                "tracking": "microcosm#869",
                "approved_by": "synthetic_reviewer",
                "adjudication": "synthetic decision",
                "approved_on": "2026-09-03",
                "expires_on": "2026-10-03",
            }
        },
        "identity": {"spine": {"pin_verified": True}, "ladder": {"pin_verified": True}},
        "geography": {"assignment": synthetic_geography_binding()},
        "outputs": {"dataset": {"path": dataset_path, "sha256": dataset_sha256}},
    }


#: The parts of ``uk/checks.json`` the local-area build runs, each written to
#: its own part file.
BUILD_CHECK_PARTS = ("calibration", "national", "local", "local_diagnostic")


def part_file_document(
    part: str,
    *,
    release_candidate: bool = True,
    mode: str = "enforce",
    stopped_at: str | None = None,
    policy_sha256: str = "0" * 64,
) -> dict:
    """A finished UK part file whose stages all passed, run under the policy
    ``policy_sha256`` names.

    ``stopped_at`` names a stage that blocked instead, with one failed
    release-blocking outcome, and leaves the later stages unreached; a
    ``skip`` part ran no stage.
    """

    from microcosm.build.check_run import checks_file_record
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import part_manifest

    gates = part_manifest(load_country_spec("uk").gates, part)
    stages: list[dict] = []
    reached = True
    for stage in () if mode == "skip" else gates.phases:
        status = "passed" if reached else "unreached"
        outcomes: list[dict] = []
        if stage == stopped_at:
            status = "failed"
            entry = next(
                entry
                for entry in gates.gates
                if entry.phase == stage and entry.criticality == "release_blocking"
            )
            outcomes.append(
                {
                    "entry": entry.id,
                    "check": entry.gate,
                    "criticality": entry.criticality,
                    "status": "failed",
                    "blocking": True,
                    "waived": False,
                    "reduced_build_record": None,
                    "reason": None,
                    "failures": ["a stand-in failure"],
                    "details": {},
                    "evidence_sha256": None,
                }
            )
            reached = False
        stages.append(
            {"stage": stage, "status": status, "decided_at": None, "outcomes": outcomes}
        )
    return {
        "schema_version": 1,
        "kind": "microcosm_check_results",
        "country": "uk",
        "parts": [
            {
                "part": part,
                "checks_file": checks_file_record("uk"),
                "run": {
                    "release_candidate": release_candidate,
                    "reduced_build": None,
                    "synthetic_smoke": False,
                    "mode": mode,
                    "conditions": uk_conditions_holding(gates) or {},
                    "waivers": {},
                    "policy_sha256": policy_sha256,
                },
                "finished": True,
                "stopped_at": stopped_at,
                "stages": stages,
            }
        ],
    }


def part_file_from_outcomes(
    part: str,
    stage_outcomes: Mapping[str, Sequence],
    *,
    release_candidate: bool,
    reduced_build=None,
) -> dict:
    """The file a build writes for one UK part it decided, enforcing, on
    ``stage_outcomes`` (each stage's ``GateOutcome`` objects, by stage name),
    with every condition the part's entries use true.

    A stage holding a blocking outcome failed and stops the part; the later
    stages are unreached.
    """

    from microcosm.build.check_run import checks_file_record
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import (
        _json_safe,
        blocking_outcomes,
        part_manifest,
        reduced_build_record,
    )

    gates = part_manifest(load_country_spec("uk").gates, part)
    stages: list[dict] = []
    stopped_at = None
    for stage in gates.phases:
        if stopped_at is not None:
            stages.append(
                {
                    "stage": stage,
                    "status": "unreached",
                    "decided_at": None,
                    "outcomes": [],
                }
            )
            continue
        outcomes = tuple(stage_outcomes[stage])
        blocking = {
            outcome.entry.id
            for outcome in blocking_outcomes(
                outcomes,
                release_candidate=release_candidate,
                reduced_build=reduced_build,
            )
        }
        if blocking:
            stopped_at = stage
        stages.append(
            {
                "stage": stage,
                "status": "failed" if blocking else "passed",
                "decided_at": None,
                "outcomes": [
                    {
                        "entry": outcome.entry.id,
                        "check": outcome.entry.gate,
                        "criticality": outcome.entry.criticality,
                        "status": outcome.status.value,
                        "blocking": outcome.entry.id in blocking,
                        "waived": False,
                        "reduced_build_record": reduced_build_record(
                            outcome, reduced_build=reduced_build
                        ),
                        "reason": outcome.reason,
                        "failures": []
                        if outcome.result is None
                        else [str(line) for line in outcome.result.failures],
                        "details": {}
                        if outcome.result is None
                        else _json_safe(dict(outcome.result.details)),
                        "evidence_sha256": outcome.evidence_sha256,
                    }
                    for outcome in outcomes
                ],
            }
        )
    return {
        "schema_version": 1,
        "kind": "microcosm_check_results",
        "country": "uk",
        "parts": [
            {
                "part": part,
                "checks_file": checks_file_record("uk"),
                "run": {
                    "release_candidate": release_candidate,
                    "reduced_build": None
                    if reduced_build is None
                    else reduced_build.to_payload(),
                    "synthetic_smoke": False,
                    "mode": "enforce",
                    "conditions": uk_conditions_holding(gates) or {},
                    "waivers": {},
                    "policy_sha256": "0" * 64,
                },
                "finished": True,
                "stopped_at": stopped_at,
                "stages": stages,
            }
        ],
    }


def write_build_part_files(
    candidate_dir: Path,
    *,
    stem: str,
    policy_digests: dict[str, str] | None = None,
) -> dict[str, dict]:
    """Write the build's four passed part files as
    ``<candidate_dir>/<stem>.<part>.check_results.json``, each part under the
    policy digest ``policy_digests`` gives it, and return the manifest's
    ``outputs`` records of them, keyed ``<part>_check_results``."""

    import hashlib
    import json

    records: dict[str, dict] = {}
    for part in BUILD_CHECK_PARTS:
        part_path = candidate_dir / f"{stem}.{part}.check_results.json"
        document = part_file_document(
            part, **({"policy_sha256": policy_digests[part]} if policy_digests else {})
        )
        content = json.dumps(document, indent=2).encode("utf-8")
        part_path.write_bytes(content)
        records[f"{part}_check_results"] = {
            "path": str(part_path),
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
    return records
