"""A synthetic US national donor, and the figures two reviews recorded, for the
tests of the local-area build's donor limitations (tracker task 3.1 · 8).

``write_donor_build`` writes a donor build folder (its H5, release manifest
and calibration diagnostics) and returns the staging summary's ``base`` block
that names it, as staging records a build-folder donor. ``write_soi_feed``
writes a consumer facts file holding SOI's two counts the checks compare
with. ``DONOR_REVIEWS`` holds, per review, the five figures mappings as
materialize measures them, filled with the figures each review recorded.
``donor_outcomes`` grades figures through the ``local`` part's five entries,
as materialize's check run records them for finalize.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

DONOR_BUILD_ID = "populace-us-2024-0000000-000000000000-20260101T000000Z"
DONOR_RELEASE = "microcosm-us-2024-national"
_H5 = "microcosm_us_2024.h5"

#: SOI's two counts in the feed both reviews read: Table 1.4's TY2023 returns
#: with an other-income net loss, and the TY2023 Form W-2 Box 7 returns.
SOI_LOSS_RETURNS = 318_839.0
SOI_TIP_RETURNS = 6_038_613.0


def donor_households() -> pd.DataFrame:
    return pd.DataFrame(
        {"household_id": [1, 2, 3, 4], "household_weight": [10.0, 20.0, 30.0, 40.0]}
    )


def donor_people(*, tips: bool = True) -> pd.DataFrame:
    """Eight people in four households and six tax units, the four Social
    Security amounts under the names release files store them under.

    Households 1 and 4 are native records, household 2 a primary PUF copy and
    household 3 a tail copy. Every reporter's components cover their report,
    so the per-record Social Security check passes. Tax units 11 and 31 net a
    miscellaneous-income loss (weights 10 and 30); tax units 21, 41 and 42
    carry tips (weights 20, 40 and 40).
    """

    rows = [
        # household, tax unit, age, SS_VAL, retirement, disability, survivors,
        # miscellaneous income, tips
        (1, 11, 70, 1000, 1000.0, 0.0, 0.0, -50.0, 0.0),
        (1, 11, 40, 0, 0.0, 0.0, 0.0, 20.0, 0.0),
        (2, 21, 66, 500, 500.0, 0.0, 0.0, 0.0, 100.0),
        (2, 22, 30, 0, 0.0, 0.0, 0.0, 40.0, 0.0),
        (3, 31, 80, 0, 0.0, 0.0, 300.0, -10.0, 0.0),
        (3, 31, 10, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (4, 41, 65, 200, 0.0, 200.0, 0.0, 0.0, 50.0),
        (4, 42, 64, 300, 300.0, 0.0, 0.0, 5.0, 25.0),
    ]
    clone = {1: 0, 2: 1, 3: 2, 4: 0}
    table = pd.DataFrame(
        {
            "person_household_id": [row[0] for row in rows],
            "person_tax_unit_id": [row[1] for row in rows],
            "age": [float(row[2]) for row in rows],
            "SS_VAL": [float(row[3]) for row in rows],
            "social_security_retirement_reported": [row[4] for row in rows],
            "social_security_disability_reported": [row[5] for row in rows],
            "social_security_dependents_reported": [0.0 for _ in rows],
            "social_security_survivors_reported": [row[6] for row in rows],
            "miscellaneous_income": [row[7] for row in rows],
            "tip_income": [row[8] for row in rows],
            "person_support_clone_index": [clone[row[0]] for row in rows],
            "person_support_channel": [
                "asec" if clone[row[0]] == 0 else "puf_tax_detail" for row in rows
            ],
        }
    )
    return table if tips else table.drop(columns="tip_income")


def write_donor_build(
    folder: Path,
    *,
    people: pd.DataFrame | None = None,
    delivery_gate: bool = True,
    default_dataset: bool = True,
    manifest_sha256: str | None = None,
) -> dict:
    """Write a donor build folder; return the staging summary's ``base`` block
    naming it.

    The release manifest records the 65 and over SSI band at 990 of SSA's
    1,000 recipients and a dense default dataset, unless ``delivery_gate`` or
    ``default_dataset`` leaves either out. ``manifest_sha256`` replaces the
    microdata digest the manifest records.
    """

    folder.mkdir(parents=True)
    h5 = folder / _H5
    with pd.HDFStore(h5, mode="w") as store:
        store.put("household", donor_households(), format="table")
        store.put(
            "person", donor_people() if people is None else people, format="table"
        )
    sha256 = hashlib.sha256(h5.read_bytes()).hexdigest()
    recorded = manifest_sha256 or sha256
    manifest: dict = {
        "release": DONOR_RELEASE,
        "build": DONOR_BUILD_ID,
        "artifacts": {
            "microcosm_us_2024": {"kind": "microdata", "path": _H5, "sha256": recorded}
        },
    }
    if delivery_gate:
        manifest["ssi_take_up_delivery"] = {
            "passed": True,
            "details": {
                "enforced_bands": [
                    {
                        "age_band": "18_64",
                        "target": 50.0,
                        "selected_recipient_weight": 49.0,
                    },
                    {
                        "age_band": "65_plus",
                        "target": 1000.0,
                        "selected_recipient_weight": 990.0,
                    },
                ],
                "fenced_bands": [],
            },
        }
    if default_dataset:
        manifest["default_dataset"] = {
            "method": "dense_no_l0",
            "sparse": False,
            "n_candidate_households": 4,
            "n_exported_households": 4,
        }
    manifest_path = folder / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "calibration_diagnostics.json").write_text(
        json.dumps(
            {
                "targets": [
                    {
                        "name": (
                            "irs_soi.ty2023.form_w2_social_security_tips."
                            "box_7_social_security_tips.amount@2024"
                        ),
                        "target": 5000.0,
                        "final_estimate": 5100.0,
                        "relative_error": 0.02,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return {
        "path": str(h5),
        "sha256": sha256,
        "donor_release": {
            "manifest_path": str(manifest_path),
            "artifact": "microcosm_us_2024",
            "repo_id": "policyengine/populace-us",
            "release": DONOR_RELEASE,
            "build": DONOR_BUILD_ID,
            "sha256": recorded,
        },
    }


def _feed_row(record_set: str, measure: str, source_row: str, value: float) -> str:
    return json.dumps(
        {
            "layout": {
                "record_set_id": record_set,
                "measure_id": measure,
                "source_row_id": source_row,
            },
            "value": value,
        }
    )


def write_soi_feed(path: Path, *, tips: bool = True) -> Path:
    """A consumer facts file holding Table 1.4's loss returns for two tax
    years (5 in 2022, 8 in 2023) beside rows that are not the count, and,
    unless ``tips`` is false, 400 Form W-2 Box 7 returns."""

    rows = [
        _feed_row(
            "irs_soi.ty2022.table_1_4", "other_income_net_loss_returns", "all", 5
        ),
        _feed_row(
            "irs_soi.ty2023.table_1_4", "other_income_net_loss_returns", "all", 8
        ),
        # Another row and another measure of the same table are not the count.
        _feed_row(
            "irs_soi.ty2023.table_1_4", "other_income_net_loss_returns", "joint", 3
        ),
        _feed_row("irs_soi.ty2023.table_1_4", "other_income_net_loss_amount", "all", 1),
        _feed_row("census.pep.population", "population", "all", 7),
    ]
    if tips:
        rows.append(
            _feed_row(
                "irs_soi.ty2023.form_w2_social_security_tips",
                "return_count",
                "box_7_social_security_tips",
                400,
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


# -- the two reviews' figures ----------------------------------------------


def _review_figures(
    *,
    aged_ssi_recipients: float,
    loss_tax_units: float,
    net_miscellaneous_income: float,
    tip_tax_units: float,
    tips_amount: tuple[float, float],
    social_security: dict,
) -> dict[str, dict]:
    """The five figures mappings, keyed by evidence name, filled with one
    review's recorded figures. Both reviews read a dense donor of 345,942
    households and SSA's 2,382,142 aged SSI recipients."""

    estimate, target = tips_amount
    return {
        "donor_aged_ssi_band": {
            "source": "release_manifest.json, ssi_take_up_delivery, band 65_plus",
            "band_is": "enforced",
            "gate_passed": True,
            "recipients_aged_65_and_over": aged_ssi_recipients,
            "ssa_count": 2_382_142.0,
            "relative_difference": aged_ssi_recipients / 2_382_142.0 - 1.0,
        },
        "donor_miscellaneous_loss": {
            "weighted_tax_units_with_a_net_loss": loss_tax_units,
            "weighted_net_total": net_miscellaneous_income,
            "soi_loss_returns": SOI_LOSS_RETURNS,
            "soi_tax_year": 2023,
            "times_soi_loss_returns": loss_tax_units / SOI_LOSS_RETURNS,
        },
        "donor_tip_returns": {
            "weighted_tax_units_with_tips": tip_tax_units,
            "amount_target": {
                "name": (
                    "irs_soi.ty2023.form_w2_social_security_tips."
                    "box_7_social_security_tips.amount@2024"
                ),
                "target": target,
                "final_estimate": estimate,
                "relative_error": estimate / target - 1.0,
            },
            "soi_tip_returns": SOI_TIP_RETURNS,
            "soi_tax_year": 2023,
            "relative_difference": tip_tax_units / SOI_TIP_RETURNS - 1.0,
        },
        "donor_dataset_selection": {
            "source": "release_manifest.json",
            "sparse": False,
            "method": "dense_no_l0",
            "candidate_households": 345_942,
            "exported_households": 345_942,
            "h5_households": 345_942,
        },
        "donor_social_security": social_security,
    }


def _social_security_group(
    *, modelled: float, reported: float, reporters: int, erased: int
) -> dict:
    return {
        "share_aged_65_and_over_with_modelled_receipt": modelled,
        "share_aged_65_and_over_with_cps_reported_receipt": reported,
        "cps_reporters": {"records": reporters},
        "erased_reporters": {"records": erased},
    }


#: The national built at 12693b9db, the County Files donor, reviewed on
#: 30 Nov 2026.
NOVEMBER_27_BUILD = "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z"
#: The national built at 36d85b031, reviewed on 17 Dec 2026 (microcosm#2164).
DECEMBER_16_BUILD = "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z"

#: The figures each review recorded. 27 November: the local-area tool's
#: entry for it in its list of reviewed donors, and its comments, at
#: 2bd58a14c, which measured its Social Security build-wide (83.2% of
#: weighted people aged 65 and over receiving it); its figures here are those
#: of its published files, read on 29 Dec 2026, which round to the review's.
#: Its H5 marks its PUF-support rows (support channel and clone index, no raw
#: spine ID), so the per-record check decides, and passes: none of its
#: 148,109 CPS reporters is erased, and none of its 73,203 primary PUF copies
#: falls short. 16 December:
#: microcosm#2164's entry and comments; its H5 marks its PUF-support rows and
#: passes the per-record check (86.4% against 80.0% CPS-reported, none of
#: 74,883 reporters erased). Where a review gives a rounded figure, the value
#: here rounds to it.
DONOR_REVIEWS: Mapping[str, dict[str, dict]] = {
    "27_november": _review_figures(
        aged_ssi_recipients=2_384_997.38,
        loss_tax_units=1_596_282.2,
        net_miscellaneous_income=-8_854_734_094.5,
        tip_tax_units=1_377_337.3,
        tips_amount=(28.29e9, 28.28e9),
        social_security={
            "build_wide": _social_security_group(
                modelled=0.8316, reported=0.8024, reporters=148_109, erased=0
            ),
            "support_roles_marked": True,
            "by_support_role": {
                "puf_tax_detail": _social_security_group(
                    modelled=0.8401, reported=0.7811, reporters=74_906, erased=0
                ),
            },
            "erasure_check": {"status": "pass"},
        },
    ),
    "16_december": _review_figures(
        aged_ssi_recipients=2_384_096.0,
        loss_tax_units=1_430_000.0,
        net_miscellaneous_income=8.00e9,
        tip_tax_units=1_686_000.0,
        tips_amount=(34.27e9, 34.29e9),
        social_security={
            "build_wide": _social_security_group(
                modelled=0.85, reported=0.81, reporters=150_000, erased=0
            ),
            "support_roles_marked": True,
            "by_support_role": {
                "puf_tax_detail": _social_security_group(
                    modelled=0.864, reported=0.800, reporters=74_883, erased=0
                ),
            },
            "erasure_check": {"status": "pass"},
        },
    ),
}


def grade_donor_entry(entry_id: str, figures: Mapping[str, Mapping]):
    """The entry's verdict on ``figures`` (keyed by evidence name), at the
    thresholds us/checks.json declares, through the check's binding."""

    from microcosm.build.check_registry import check_bindings
    from microcosm.build.gate_battery import EvidenceContext
    from microcosm.build.us_runtime.battery_bindings import us_part_manifest
    from microcosm.build.us_runtime.donor_limitations import (
        DONOR_LIMITATION_EVIDENCE,
    )

    (entry,) = (
        entry for entry in us_part_manifest("local").gates if entry.id == entry_id
    )
    binding = check_bindings("us", checks={entry.gate})[entry.gate]
    evidence = DONOR_LIMITATION_EVIDENCE[entry_id]
    return binding.evaluate(
        EvidenceContext(artifacts={evidence: figures[evidence]}), entry.parameters
    )


def donor_outcomes(figures: Mapping[str, Mapping]) -> dict:
    """Each of the five entries' outcome on ``figures``, by entry ID, as the
    check run records it: passed or failed by its verdict; ``evidence_absent``
    with the check's reason where ``figures`` gives materialize's reason a
    figure was not measured (``DonorLimitationFigures.artifacts``); and
    ``evidence_absent`` with the battery's reason where ``figures`` has no
    mapping for its evidence."""

    from microcosm.build.gate_battery import EvidenceAbsent, GateOutcome, GateStatus
    from microcosm.build.us_runtime.battery_bindings import us_part_manifest
    from microcosm.build.us_runtime.donor_limitations import (
        DONOR_LIMITATION_ENTRIES,
        DONOR_LIMITATION_EVIDENCE,
    )

    entries = {entry.id: entry for entry in us_part_manifest("local").gates}
    outcomes = {}
    for entry_id in DONOR_LIMITATION_ENTRIES.values():
        evidence = DONOR_LIMITATION_EVIDENCE[entry_id]
        if evidence not in figures:
            outcomes[entry_id] = GateOutcome(
                entry=entries[entry_id],
                status=GateStatus.EVIDENCE_ABSENT,
                reason=f"missing evidence: {evidence}",
            )
            continue
        try:
            verdict = grade_donor_entry(entry_id, figures)
        except EvidenceAbsent as absent:
            outcomes[entry_id] = GateOutcome(
                entry=entries[entry_id],
                status=GateStatus.EVIDENCE_ABSENT,
                reason=absent.reason,
            )
            continue
        outcomes[entry_id] = GateOutcome(
            entry=entries[entry_id],
            status=GateStatus.PASSED if verdict.passed else GateStatus.FAILED,
            result=verdict,
        )
    return outcomes
