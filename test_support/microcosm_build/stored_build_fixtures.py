"""Build folders of each release, in the form each stores its per-target results.

The stored-build readers (``microcosm.build.us_runtime.stored_builds`` and
``microcosm.build.uk_runtime.stored_builds``) read two build folders of one
release. Each ``write_*_build`` function here writes one build's folder,
``<root>/<build>/``, from a list of stored target rows (the ``targets`` of its
``calibration_diagnostics.json``) and a build id, with the build manifest and
the release manifest that name the build and record the diagnostics' SHA-256,
and returns the folder.

Each ``*_rows`` function gives a small set of rows of that release whose
estimates all miss their targets by one relative error, so builds that are
better than, as good as or worse than another differ only in that error, and
a ``target_scale`` other than 1 gives rows that share no target value with the
default ones. The row functions (``us_stored_row``, ``uk_national_row`` and
``uk_local_area_row``) make one row each, for a test that needs another.

A Belgian build's rows name their geography through the document's hierarchy
catalogs, so ``be_national_diagnostics`` gives the whole document and
``write_be_national_build`` takes it in place of the rows.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

US_LOCAL_AREA_RELEASE = "microcosm-us-2024-local"
US_NATIONAL_RELEASE = "microcosm-us-2024-national"
UK_NATIONAL_RELEASE = "microcosm-uk-2024-25-national"
UK_LOCAL_AREA_RELEASE = "microcosm-uk-2024-25-dense"
BE_NATIONAL_RELEASE = "microcosm-be-2026-national"
#: The check results file a US local-area build's folder holds, under the
#: name the local-area tool writes it (``check_results.json``); its ``local``
#: part holds the district ESS outcome.
US_CHECK_RESULTS_FILENAME = "check_results.json"
US_PERIOD = 2024
UK_PERIOD = 2025
_US_STATES = {"01": ("al", "Alabama"), "02": ("ak", "Alaska")}
#: The UK-wide area and two English regions.
UK_COUNTRY = "K02000001"
UK_REGIONS = ("E12000001", "E12000002")
#: Contract targets of ``uk/uk_population_targets.json`` that one mode of the
#: ``calibration_line`` product leaves out: the high-value homes region rows
#: bind in mode ``local`` only, a CenTax childcare-parent band in mode
#: ``national`` only.
UK_LOCAL_ONLY_TARGET = "microcosm.high_value_homes.over_1m_by_region"
UK_NATIONAL_ONLY_TARGET = "microcosm.centax_childcare_parents.ani_50k_to_80k"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _estimate(target: float, relative_error: float) -> float:
    return float(target) * (1.0 + float(relative_error))


def _relative_error(target: float, estimate: float) -> float:
    return (estimate - target) / target if target else estimate - target


def _write_folder(
    root: Path,
    build: str,
    diagnostics: Mapping[str, Any],
    build_manifest: Mapping[str, Any],
    release_manifest: Mapping[str, Any],
) -> Path:
    """Write the diagnostics and both manifests; the release manifest records
    the diagnostics' SHA-256 under ``artifacts.calibration_diagnostics``."""

    folder = Path(root) / build
    folder.mkdir(parents=True)
    data = json.dumps(diagnostics).encode()
    (folder / "calibration_diagnostics.json").write_bytes(data)
    digest = _digest(data)
    (folder / "build_manifest.json").write_text(json.dumps(build_manifest))
    artifacts = dict(release_manifest.get("artifacts") or {})
    artifacts["calibration_diagnostics"] = {
        "kind": "diagnostics",
        "path": "calibration_diagnostics.json",
        "sha256": digest,
    }
    (folder / "release_manifest.json").write_text(
        json.dumps({**release_manifest, "artifacts": artifacts})
    )
    return folder


# ---------------------------------------------------------------------------
# US rows
# ---------------------------------------------------------------------------


def us_stored_row(
    name: str,
    family: str,
    target: float,
    estimate: float | None,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """One US diagnostics row: ``name`` without its period, the family the
    registry gave it, its target, the build's final estimate and its metadata."""

    return {
        "name": f"{name}@{US_PERIOD}",
        "target_name": name,
        "period": US_PERIOD,
        "entity": "household",
        "filter": "",
        "registry": {"family": family},
        "metadata": dict(metadata),
        "target": float(target),
        "final_estimate": None if estimate is None else float(estimate),
        "relative_error": (
            None if estimate is None else _relative_error(target, float(estimate))
        ),
    }


def _us_soi_row(
    state: str | None,
    measure: str,
    target: float,
    relative_error: float,
    *,
    unit: str,
) -> dict[str, Any]:
    if state is None:
        place, metadata = "us", {"ledger_geography_level": "country"}
    else:
        abbreviation, label = _US_STATES[state]
        place = f"state_broad.{abbreviation}"
        metadata = {
            "ledger_geography_level": "state",
            "ledger_geography_name": label,
            "state_fips": state,
        }
    name = f"irs_soi.ty2023.historic_table_2.{place}.all.{measure}"
    return us_stored_row(
        name,
        "irs_soi",
        target,
        _estimate(target, relative_error),
        {
            **metadata,
            "ledger_fact_key": f"fact:{name}",
            "ledger_measure_unit": unit,
            "measure_mode": "sum",
            "source_measure_id": measure,
            "ledger_layout_record_set_spec_id": "irs_soi.historic_table_2.state_broad",
        },
    )


def _us_population_row(
    name: str, target: float, relative_error: float, level: str, **metadata: Any
) -> dict[str, Any]:
    return us_stored_row(
        name,
        "census_population",
        target,
        _estimate(target, relative_error),
        {"geography_level": level, **metadata},
    )


def us_local_area_rows(
    relative_error: float = 0.0, *, target_scale: float = 1.0
) -> list[dict[str, Any]]:
    """A US local-area build's rows: state IRS SOI rows and the state,
    district and county population totals of two states.

    Args:
        relative_error: Every row's estimate is its target times
            ``1 + relative_error``.
        target_scale: Every target is multiplied by it, so rows of another
            scale share no target value with these.
    """

    def value(target: float) -> float:
        return target * target_scale

    return [
        _us_soi_row(
            "01", "adjusted_gross_income", value(1000.0), relative_error, unit="usd"
        ),
        _us_soi_row("01", "return_count", value(400.0), relative_error, unit="count"),
        _us_soi_row(
            "02", "adjusted_gross_income", value(500.0), relative_error, unit="usd"
        ),
        _us_soi_row("02", "return_count", value(300.0), relative_error, unit="count"),
        _us_population_row("pop_state_01", value(5000.0), relative_error, "state"),
        _us_population_row("pop_state_02", value(700.0), relative_error, "state"),
        _us_population_row(
            "pop_cd_0101", value(2500.0), relative_error, "congressional_district"
        ),
        _us_population_row(
            "pop_cd_0102", value(2500.0), relative_error, "congressional_district"
        ),
        _us_population_row(
            "pop_cd_0200", value(700.0), relative_error, "congressional_district"
        ),
        _us_population_row(
            "pop_county_01001",
            value(600.0),
            relative_error,
            "county",
            county_fips="01001",
        ),
        _us_population_row(
            "pop_county_01003",
            value(4400.0),
            relative_error,
            "county",
            county_fips="01003",
        ),
    ]


def us_effective_sample_sizes(scale: float = 1.0) -> dict[str, dict[str, Any]]:
    """The ``effective_sample_size`` detail of the local part's district ESS
    outcome: Kish effective sample size by state FIPS and by four-digit
    district code, at the design weights and at the calibrated weights
    (``scale`` times the design ones)."""

    design = {
        "effective_sample_size_by_state": {"01": 60.0, "02": 45.0},
        "effective_sample_size_by_district": {
            "0101": 15.0,
            "0102": 16.0,
            "0200": 35.0,
        },
    }
    calibrated = {
        key: {code: size * scale for code, size in sizes.items()}
        for key, sizes in design.items()
    }
    return {"design": design, "calibrated": calibrated}


def us_local_check_results(
    effective_sample_size: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """A ``CheckResultsV1`` document holding the ``local`` part, whose stage
    ``local.district_ess_collapse`` holds the passed outcome of entry
    ``us_local_district_ess_collapse``. Its details carry
    ``effective_sample_size`` when one is given, and nothing otherwise."""

    details = (
        {}
        if effective_sample_size is None
        else {"effective_sample_size": dict(effective_sample_size)}
    )
    return {
        "schema_version": 1,
        "kind": "microcosm_check_results",
        "country": "us",
        "parts": [
            {
                "part": "local",
                "checks_file": {
                    "path": "packages/microcosm-build/src/microcosm/build/us/checks.json",
                    "sha256": "0" * 64,
                    "version": 1,
                },
                "run": {
                    "release_candidate": True,
                    "reduced_build": None,
                    "synthetic_smoke": False,
                    "mode": "enforce",
                    "conditions": {},
                    "waivers": {},
                    "policy_sha256": "1" * 64,
                },
                "finished": True,
                "stopped_at": None,
                "stages": [
                    {
                        "stage": "local.district_ess_collapse",
                        "status": "passed",
                        "decided_at": "local.finalize",
                        "outcomes": [
                            {
                                "entry": "us_local_district_ess_collapse",
                                "check": "us_district_ess_collapse",
                                "criticality": "diagnostic",
                                "status": "passed",
                                "blocking": False,
                                "waived": False,
                                "reduced_build_record": None,
                                "reason": None,
                                "failures": [],
                                "details": details,
                                "evidence_sha256": None,
                            }
                        ],
                    }
                ],
            }
        ],
    }


def write_us_local_area_build(
    root: Path,
    build: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    soi_mode: str = "state_county",
    geographies: str = "state,cd,county",
    loss_cap: float | None = 10.0,
    engine: str = "2.145.3",
    effective_sample_size: Mapping[str, Any] | None = None,
    local_check_results: bool = True,
    release: str = US_LOCAL_AREA_RELEASE,
) -> Path:
    """Write a US local-area build's folder and return it.

    Args:
        root: The folder the build's folder is made in.
        build: The build id, which both manifests name; it is also the
            folder's name.
        rows: The stored target rows (``us_local_area_rows`` or
            ``us_stored_row``).
        soi_mode: The build's recorded ``--soi-mode``, the local mode whose
            declared target set the reader uses.
        geographies: The build's recorded ``--geographies``.
        loss_cap: The cap the build recorded calibrating under, or ``None``
            for a build that records none.
        engine: The policyengine-us version the build manifest records.
        effective_sample_size: The ``effective_sample_size`` detail of the
            district ESS outcome (``us_effective_sample_sizes``), or ``None``
            for an outcome whose details hold no such key.
        local_check_results: Whether to write ``check_results.json``;
            ``False`` gives the folder of a build published before the local
            part's results were stored in it.
        release: The release both manifests name.
    """

    diagnostics = {
        "schema_version": 9,
        "build": {
            "soi_mode": soi_mode,
            "geographies": geographies,
            "families": "snap,medicaid,soi",
            "target_loss_cap": loss_cap,
        },
        "target_loss_basis": {"cap": loss_cap},
        "final_loss": 0.01,
        "fraction_within_10pct": 0.9,
        "target_surface": {"n_records": 1000, "sha256": "2" * 64},
        "targets": [dict(row) for row in rows],
    }
    folder = _write_folder(
        root,
        build,
        diagnostics,
        {
            "build": build,
            "build_sha": "a1b2c3d",
            "runtime": {"policyengine_us": engine, "policyengine_core": "3.0.0"},
            "calibration": {},
        },
        {"release": release, "build": build, "built_at": "2026-12-01T00:00:00Z"},
    )
    if local_check_results:
        (folder / US_CHECK_RESULTS_FILENAME).write_text(
            json.dumps(us_local_check_results(effective_sample_size))
        )
    return folder


def us_national_rows(
    relative_error: float = 0.0,
    *,
    target_scale: float = 1.0,
    district: bool = False,
) -> list[dict[str, Any]]:
    """A US national build's rows: country and state IRS SOI rows and the
    country population total.

    Args:
        relative_error: Every row's estimate is its target times
            ``1 + relative_error``.
        target_scale: Every target is multiplied by it.
        district: Also a congressional-district row, which the mode
            ``national_state`` leaves out and the mode ``full`` keeps.
    """

    def value(target: float) -> float:
        return target * target_scale

    rows = [
        _us_soi_row(
            None, "adjusted_gross_income", value(15000.0), relative_error, unit="usd"
        ),
        _us_soi_row(None, "return_count", value(1600.0), relative_error, unit="count"),
        _us_soi_row(
            "01", "adjusted_gross_income", value(1000.0), relative_error, unit="usd"
        ),
        _us_soi_row("01", "return_count", value(400.0), relative_error, unit="count"),
        _us_soi_row(
            "02", "adjusted_gross_income", value(500.0), relative_error, unit="usd"
        ),
        _us_soi_row("02", "return_count", value(300.0), relative_error, unit="count"),
        us_stored_row(
            "census_population.us.total",
            "census_population",
            value(330000.0),
            _estimate(value(330000.0), relative_error),
            {
                "ledger_geography_level": "country",
                "ledger_fact_key": "fact:census_population.us.total",
                "ledger_measure_unit": "count",
                "source_measure_id": "resident_population",
            },
        ),
    ]
    if district:
        name = "irs_soi.ty2023.congressional_district.al.0101.adjusted_gross_income"
        rows.append(
            us_stored_row(
                name,
                "irs_soi",
                value(300.0),
                _estimate(value(300.0), relative_error),
                {
                    "ledger_geography_level": "congressional_district",
                    "congressional_district_geoid": "0101",
                    "state_fips": "01",
                    "ledger_fact_key": f"fact:{name}",
                    "ledger_measure_unit": "usd",
                    "source_measure_id": "adjusted_gross_income",
                },
            )
        )
    return rows


def write_us_national_build(
    root: Path,
    build: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    target_surface_mode: str = "national_state",
    loss_cap: float = 1.0,
    family_multipliers: Mapping[str, float] | None = None,
    engine: str = "1.600.0",
    release: str = US_NATIONAL_RELEASE,
) -> Path:
    """Write a US national build's folder and return it.

    Args:
        root: The folder the build's folder is made in.
        build: The build id, which both manifests name; it is also the
            folder's name.
        rows: The stored target rows (``us_national_rows`` or
            ``us_stored_row``).
        target_surface_mode: The ``--target-surface`` mode. The build
            manifest records ``calibration.target_surface_selection`` only
            for a mode other than ``full``, as the national tool does.
        loss_cap: The cap the build recorded calibrating under.
        family_multipliers: The ``--target-family-loss-multiplier`` values
            the build recorded, if any.
        engine: The policyengine-us version the build manifest records.
        release: The release the release manifest names.
    """

    diagnostics = {
        "schema_version": 9,
        "build": {
            "target_loss_family_multipliers": (
                dict(family_multipliers) if family_multipliers else None
            ),
            "target_loss_cap": loss_cap,
        },
        "final_loss": 0.02,
        "fraction_within_10pct": 0.8,
        "target_surface": {"n_records": 2000, "sha256": "3" * 64},
        "targets": [dict(row) for row in rows],
    }
    calibration: dict[str, Any] = {}
    if target_surface_mode != "full":
        calibration["target_surface_selection"] = {
            "mode": target_surface_mode,
            "compiled_targets": len(rows),
            "calibrated_targets": len(rows),
            "dropped_congressional_district_targets": 0,
        }
    return _write_folder(
        root,
        build,
        diagnostics,
        {
            "build_id": build,
            "build_sha": "d4e5f6a",
            "runtime": {"policyengine-us": engine, "policyengine-core": "3.0.0"},
            "calibration": calibration,
        },
        {"release": release, "build": build, "built_at": "2026-12-01T00:00:00Z"},
    )


# ---------------------------------------------------------------------------
# UK rows
# ---------------------------------------------------------------------------


def _uk_row(
    name: str,
    family: str,
    target: float,
    estimate: float | None,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "name": f"{name}@{UK_PERIOD}",
        "target_name": name,
        "period": UK_PERIOD,
        "entity": "household",
        "registry": {"family": family},
        "metadata": dict(metadata),
        "target": float(target),
        "final_estimate": None if estimate is None else float(estimate),
        "relative_error": (
            None if estimate is None else _relative_error(target, float(estimate))
        ),
    }


def uk_national_row(
    contract_target_id: str,
    family: str,
    level: str,
    geography_id: str,
    target: float,
    estimate: float | None,
    *,
    unit: str = "gbp",
) -> dict[str, Any]:
    """One UK national row: its contract target, register family, level
    (``country`` or ``region``), Ledger geography id, target and estimate
    (``None`` for a row stored without model figures)."""

    return _uk_row(
        f"{contract_target_id}.{geography_id}",
        family,
        target,
        estimate,
        {
            "contract_target_id": contract_target_id,
            "ledger_geography_level": level,
            "ledger_geography_id": geography_id,
            "ledger_measure_unit": unit,
        },
    )


def uk_local_area_row(
    area_type: str,
    area_code: str,
    metric: str,
    family: str,
    target: float,
    estimate: float | None,
) -> dict[str, Any]:
    """One UK local row: its ``area_type`` (``constituency``, ``la`` or
    ``brma``), area code, metric and census family, as the local surface
    stores it, with no level key."""

    return _uk_row(
        f"{area_type}/{area_code}/{metric}",
        family,
        target,
        estimate,
        {
            "area_type": area_type,
            "area_code": area_code,
            "metric": metric,
            "family": family,
        },
    )


def uk_national_rows(
    relative_error: float = 0.0, *, target_scale: float = 1.0
) -> list[dict[str, Any]]:
    """A UK national build's rows: two OBR country rows, the CenTax
    childcare-parent country row (mode ``national`` only), and two regions'
    population and high-value homes rows (the latter mode ``local`` only).

    Args:
        relative_error: Every row's estimate is its target times
            ``1 + relative_error``.
        target_scale: Every target is multiplied by it.
    """

    def row(
        contract_target_id: str,
        family: str,
        level: str,
        geography_id: str,
        target: float,
        unit: str = "gbp",
    ) -> dict[str, Any]:
        value = target * target_scale
        return uk_national_row(
            contract_target_id,
            family,
            level,
            geography_id,
            value,
            _estimate(value, relative_error),
            unit=unit,
        )

    return [
        row("obr.income_tax", "obr", "country", UK_COUNTRY, 250000.0),
        row("obr.vat", "obr", "country", UK_COUNTRY, 160000.0),
        row(
            UK_NATIONAL_ONLY_TARGET,
            "centax_childcare_parents",
            "country",
            UK_COUNTRY,
            900.0,
            unit="count",
        ),
        *(
            row(
                "ons.population_by_region",
                "ons_population",
                "region",
                region,
                target,
                unit="count",
            )
            for region, target in zip(UK_REGIONS, (2700.0, 7400.0), strict=True)
        ),
        *(
            row(
                UK_LOCAL_ONLY_TARGET,
                "high_value_homes",
                "region",
                region,
                target,
                unit="count",
            )
            for region, target in zip(UK_REGIONS, (20.0, 60.0), strict=True)
        ),
    ]


def uk_local_area_rows(
    relative_error: float = 0.0, *, target_scale: float = 1.0
) -> list[dict[str, Any]]:
    """A UK local-area build's rows: constituency, local-authority and BRMA
    rows, beside the national rows of ``uk_national_rows``.

    Args:
        relative_error: Every row's estimate is its target times
            ``1 + relative_error``.
        target_scale: Every target is multiplied by it.
    """

    def row(
        area_type: str, area_code: str, metric: str, family: str, target: float
    ) -> dict[str, Any]:
        value = target * target_scale
        return uk_local_area_row(
            area_type,
            area_code,
            metric,
            family,
            value,
            _estimate(value, relative_error),
        )

    return [
        row("constituency", "E14001063", "age/0_15", "age", 18000.0),
        row("constituency", "E14001064", "age/0_15", "age", 16000.0),
        row("constituency", "E14001063", "households", "households", 42000.0),
        row("la", "E06000001", "council_tax/band_a", "council_tax", 21000.0),
        row("la", "E06000002", "council_tax/band_a", "council_tax", 30000.0),
        row("brma", "S33000001", "rent/two_bed", "private_rent", 750.0),
        *uk_national_rows(relative_error, target_scale=target_scale),
    ]


def _uk_build_manifest(release: str, build: str, engine: str) -> dict[str, Any]:
    return {
        "release": release,
        "build": build,
        "build_sha": "b7c8d9e",
        "runtime": {"policyengine-uk": engine, "policyengine-core": "3.0.0"},
    }


def write_uk_national_build(
    root: Path,
    build: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    loss_cap: float = 10.0,
    engine: str = "2.60.0",
    release: str = UK_NATIONAL_RELEASE,
) -> Path:
    """Write a UK national build's folder and return it.

    Args:
        root: The folder the build's folder is made in.
        build: The build id, which both manifests name; it is also the
            folder's name.
        rows: The stored target rows (``uk_national_rows`` or
            ``uk_national_row``).
        loss_cap: The cap the solve's options record.
        engine: The policyengine-uk version the build manifest records.
        release: The release both manifests name.
    """

    diagnostics = {
        "schema_version": 9,
        "build": {"build_kind": "uk_national_build"},
        "options": {"target_loss_cap": loss_cap},
        "final_loss": 0.03,
        "fraction_within_10pct": 0.85,
        "targets": [dict(row) for row in rows],
    }
    return _write_folder(
        root,
        build,
        diagnostics,
        _uk_build_manifest(release, build, engine),
        {"release": release, "build": build, "built_at": "2026-12-01T00:00:00Z"},
    )


def write_uk_local_area_build(
    root: Path,
    build: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    geography_levels: Sequence[str] | None = None,
    loss_cap: float = 10.0,
    engine: str = "2.60.0",
    release: str = UK_LOCAL_AREA_RELEASE,
) -> Path:
    """Write a UK local-area build's folder and return it.

    Args:
        root: The folder the build's folder is made in.
        build: The build id, which both manifests name; it is also the
            folder's name.
        rows: The stored target rows (``uk_local_area_rows``,
            ``uk_local_area_row`` or ``uk_national_row``).
        geography_levels: The levels the build requested, recorded as
            ``build.target_scope.geography_levels``; ``None`` records that it
            requested every level.
        loss_cap: The cap the solve's options record.
        engine: The policyengine-uk version the build manifest records.
        release: The release both manifests name.
    """

    levels = None if geography_levels is None else sorted(geography_levels)
    diagnostics = {
        "schema_version": 9,
        "build": {
            "build_kind": "uk_full_build",
            "target_scope": {
                "geography_levels": levels,
                "explicit": levels is not None,
            },
        },
        "options": {"target_loss_cap": loss_cap},
        "final_loss": 0.04,
        "fraction_within_10pct": 0.75,
        "targets": [dict(row) for row in rows],
    }
    return _write_folder(
        root,
        build,
        diagnostics,
        _uk_build_manifest(release, build, engine),
        {"release": release, "build": build, "built_at": "2026-12-01T00:00:00Z"},
    )


# ---------------------------------------------------------------------------
# BE
# ---------------------------------------------------------------------------


def be_national_diagnostics(relative_error: float) -> dict[str, Any]:
    """The schema 9 calibration diagnostics of a BE build whose every estimate
    is ``relative_error`` above its target: one row per demography target of
    BE's spec, for the country and its regions."""

    # The BE spec takes the transport graph's modules to read.
    from test_support.microcosm_build.spec_release import calibration_diagnostics

    return calibration_diagnostics("be", relative_error=relative_error)


def write_be_national_build(
    root: Path,
    build: str,
    diagnostics: Mapping[str, Any],
    *,
    release: str = BE_NATIONAL_RELEASE,
) -> Path:
    """Write a BE build's folder and return it.

    Args:
        root: The folder the build's folder is made in.
        build: The build id, which both manifests name; it is also the
            folder's name.
        diagnostics: The build's calibration diagnostics
            (``be_national_diagnostics``).
        release: The release both manifests name.
    """

    return _write_folder(
        root,
        build,
        diagnostics,
        {"release": release, "build": build, "runtime": {"python": "3.13.5"}},
        {"release": release, "build": build, "built_at": "2026-12-01T00:00:00Z"},
    )
