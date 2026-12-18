"""Shared pieces of the US fiscal-refresh builder's tests."""

from __future__ import annotations

import importlib.util

from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def load_builder_module():
    """A fresh copy of the fiscal-refresh builder tool."""

    root = _TEST_PATHS.repository
    path = root / "tools" / "build_us_fiscal_refresh_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_fiscal_refresh_release", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def ssi_prior_final_artifact_payload() -> dict:
    """A prior attempt's final us_ssi_take_up.json, schema 2 (Build N shape).

    Contract strings are frozen LITERALS on purpose: this fixture documents
    what Build N's certified artifact actually carries, so drift in the
    module constants cannot silently redefine what the loader accepts
    (microcosm#507 sol review finding 10).
    """

    bands = [
        ("under_18", 1_001_922.0, 177_582.0, 60_000.0),
        ("18_64", 3_905_779.0, 6_000_000.0, 2_500_000.0),
        ("65_plus", 2_382_142.0, 3_995_000.0, 900_000.0),
    ]
    return {
        "schema_version": 2,
        "classification": "release_diagnostics",
        "variable": "takes_up_ssi_if_eligible",
        "candidate_definition": "uncapped_ssi > 0 at 2024-12",
        "target_table": "ssa_ssi_federal_payment_recipients_by_age",
        "target_source": (
            "https://www.ssa.gov/policy/docs/statcomps/ssi_monthly/2024-12/table01.html"
        ),
        "target_period": "2024-12",
        "target_measure": "Total with—Federal payment",
        "age_bands": [
            {
                "age_band": key,
                "target": target,
                "candidate_capacity": capacity,
                "reporter_candidate_floor": floor,
            }
            for key, target, capacity, floor in bands
        ],
    }
