"""The committed US QRF tail-concentration exception list (microcosm#1585 item 11).

It replaces the per-run ``--qrf-tail-concentration-exclusions`` file: each
entry is an approval receipt in the UK exception lists' layout, read only while
in force.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from datetime import date
from importlib.resources import files
from pathlib import Path

import pytest

_MODULE = "microcosm.build.us_runtime.qrf_tail_exception_list"
_EVALUATED_ON = date(2026, 12, 10)


def _exception_list_module():
    assert importlib.util.find_spec(_MODULE) is not None, (
        f"{_MODULE} holds the committed QRF tail-concentration exception list"
    )
    return importlib.import_module(_MODULE)


def _receipt(reason: str, *, approved_on: str, expires_on: str) -> dict:
    return {
        "reason": reason,
        "approved_by": "reviewer-handle",
        "adjudication": "PolicyEngine/microcosm#481",
        "approved_on": approved_on,
        "expires_on": expires_on,
    }


def _write_list(tmp_path: Path, exclusions: object, **fields: object) -> Path:
    payload = {
        "schema_version": 2,
        "description": "A test exception list.",
        "exclusions": exclusions,
        **fields,
    }
    list_path = tmp_path / "qrf_tail_concentration_reviewed_exclusions.json"
    list_path.write_text(json.dumps(payload))
    return list_path


def test_the_committed_list_loads_and_starts_empty() -> None:
    module = _exception_list_module()
    committed = files("microcosm.build.us").joinpath(
        "qrf_tail_concentration_reviewed_exclusions.json"
    )

    exception_list = module.load_qrf_tail_exception_list()

    assert exception_list.label == "us/qrf_tail_concentration_reviewed_exclusions.json"
    assert dict(exception_list.receipts) == {}
    assert exception_list.sha256 == hashlib.sha256(committed.read_bytes()).hexdigest()


def test_entries_are_read_only_while_in_force(tmp_path) -> None:
    module = _exception_list_module()
    list_path = _write_list(
        tmp_path,
        {
            "estate_income": _receipt(
                "donor tail", approved_on="2026-12-01", expires_on="2027-06-01"
            ),
            "bond_assets": _receipt(
                "lapsed decision", approved_on="2026-06-01", expires_on="2026-12-09"
            ),
            "farm_income": _receipt(
                "decision dated ahead",
                approved_on="2026-12-11",
                expires_on="2027-06-01",
            ),
            "rental_income": _receipt(
                "last day in force", approved_on="2026-12-01", expires_on="2026-12-10"
            ),
        },
    )
    exception_list = module.load_qrf_tail_exception_list(list_path)

    in_force = module.qrf_tail_exceptions_in_force(exception_list, now=_EVALUATED_ON)

    assert in_force.evaluated_on == _EVALUATED_ON
    assert dict(in_force.reasons) == {
        "estate_income": "donor tail",
        "rental_income": "last day in force",
    }
    assert in_force.expired == ("bond_assets",)
    assert in_force.not_yet_in_force == ("farm_income",)
    assert in_force.out_of_force() == {
        "expired": ["bond_assets"],
        "not_yet_in_force": ["farm_income"],
    }
    assert exception_list.label == str(list_path)
    assert exception_list.sha256 == hashlib.sha256(list_path.read_bytes()).hexdigest()
    assert exception_list.receipt_records()["bond_assets"] == _receipt(
        "lapsed decision", approved_on="2026-06-01", expires_on="2026-12-09"
    )


def test_entries_out_of_force_are_failure_lines_naming_the_decision(tmp_path) -> None:
    module = _exception_list_module()
    exception_list = module.load_qrf_tail_exception_list(
        _write_list(
            tmp_path,
            {
                "bond_assets": _receipt(
                    "lapsed", approved_on="2026-06-01", expires_on="2026-12-09"
                ),
                "farm_income": _receipt(
                    "ahead", approved_on="2026-12-11", expires_on="2027-06-01"
                ),
            },
        )
    )
    in_force = module.qrf_tail_exceptions_in_force(exception_list, now=_EVALUATED_ON)

    expired_line, ahead_line = module.qrf_tail_receipt_failures(
        exception_list, in_force
    )

    assert expired_line.startswith(module.US_QRF_TAIL_RECEIPT_PREFIX)
    assert "bond_assets (expires_on 2026-12-09" in expired_line
    assert "reviewer-handle" in expired_line
    assert "PolicyEngine/microcosm#481" in expired_line
    assert "2026-12-10" in expired_line
    assert ahead_line.startswith(module.US_QRF_TAIL_RECEIPT_PREFIX)
    assert "farm_income (approved_on 2026-12-11" in ahead_line
    in_force_only = module.qrf_tail_exceptions_in_force(
        exception_list, now=date(2026, 12, 9)
    )
    assert in_force_only.expired == ()
    assert len(module.qrf_tail_receipt_failures(exception_list, in_force_only)) == 1


@pytest.mark.parametrize(
    ("exclusions", "message"),
    [
        ({"estate_income": "donor tail"}, "must be an object"),
        (
            {
                "estate_income": {
                    "reason": "donor tail",
                    "approved_by": "reviewer-handle",
                    "adjudication": "PolicyEngine/microcosm#481",
                    "approved_on": "2026-12-01",
                }
            },
            "fields must be exactly",
        ),
        (
            {
                "estate_income": {
                    **_receipt(
                        "donor tail", approved_on="2026-12-01", expires_on="2027-06-01"
                    ),
                    "release_lines": ["national"],
                }
            },
            "release_lines must be a non-empty list",
        ),
    ],
)
def test_the_list_refuses_entries_without_a_complete_receipt(
    tmp_path, exclusions, message
) -> None:
    module = _exception_list_module()

    with pytest.raises(ValueError, match=message):
        module.load_qrf_tail_exception_list(_write_list(tmp_path, exclusions))


def test_the_list_refuses_the_old_per_run_layout(tmp_path) -> None:
    module = _exception_list_module()
    old_layout = tmp_path / "qrf_tail_exclusions.json"
    old_layout.write_text(json.dumps({"estate_income": "donor tail"}))

    with pytest.raises(ValueError, match="fields must be exactly"):
        module.load_qrf_tail_exception_list(old_layout)


def test_the_us_country_package_declares_the_list() -> None:
    """The spec engine refuses a file its country package does not declare
    (review round 1 of tracker task 7b · 11)."""
    from microcosm.build.country_spec import load_country_spec

    package = json.loads(
        files("microcosm.build.us").joinpath("country_package.json").read_text()
    )

    assert {
        "path": "qrf_tail_concentration_reviewed_exclusions.json",
        "kind": "legacy_json",
        "schema_id": "legacy_json",
    } in package["resources"]
    assert load_country_spec("us") is not None


def test_the_dry_run_outlook_is_certain_only_for_expired_entries(tmp_path) -> None:
    """The release reads the list after its solve, on the dry run's day or
    later: an expired entry stays expired, but an entry not yet in force may
    come into force, and one in force may expire, before the release reads
    it (review round 1 of tracker task 7b · 11)."""
    module = _exception_list_module()
    exception_list = module.load_qrf_tail_exception_list(
        _write_list(
            tmp_path,
            {
                "bond_assets": _receipt(
                    "lapsed", approved_on="2026-06-01", expires_on="2026-12-09"
                ),
                "farm_income": _receipt(
                    "ahead", approved_on="2026-12-11", expires_on="2027-06-01"
                ),
                "estate_income": _receipt(
                    "expiring", approved_on="2026-12-01", expires_on="2026-12-16"
                ),
                "rental_income": _receipt(
                    "lasting", approved_on="2026-12-01", expires_on="2026-12-17"
                ),
                "interest_income": _receipt(
                    "far ahead", approved_on="2027-01-15", expires_on="2027-06-01"
                ),
            },
        )
    )
    in_force = module.qrf_tail_exceptions_in_force(exception_list, now=_EVALUATED_ON)

    outlook = module.qrf_tail_receipt_outlook(exception_list, in_force, horizon_days=7)

    expired_line, out_of_reach_line = outlook.certain
    assert expired_line.startswith(module.US_QRF_TAIL_RECEIPT_PREFIX)
    assert "bond_assets (expires_on 2026-12-09" in expired_line
    assert "farm_income" not in expired_line
    # Not in force within the 7 days the release reads the list in: the
    # release is certain to fail on it (review round 3).
    assert out_of_reach_line.startswith(module.US_QRF_TAIL_RECEIPT_PREFIX)
    assert "interest_income (approved_on 2027-01-15" in out_of_reach_line
    assert "farm_income" not in out_of_reach_line
    # Whether an entry not yet in force is certain or at risk depends on its
    # column (review round 2), so the dry run's check decides it.
    [(column, ahead_line)] = outlook.not_yet_in_force.items()
    assert column == "farm_income"
    assert ahead_line.startswith("farm_income: exception receipt")
    assert "in force from 2026-12-11" in ahead_line
    [expiring_line] = outlook.expiring
    assert expiring_line.startswith("estate_income: exception receipt")
    assert "expires on 2026-12-16" in expiring_line
