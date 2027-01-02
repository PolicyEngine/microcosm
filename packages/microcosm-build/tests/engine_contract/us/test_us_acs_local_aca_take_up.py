"""The ACS local ACA take-up stage with the real engine (microcosm#1720).

The release tool's pre-pass runs the fiscal lane's batched ACA tax-unit
table under materialize's engine-pass contract, first on the donor
households, then on the ACS households, in the take-up steps' context
(``_TakeUpEngineRuns``, tracker task 3.1 · 5), from the household batch files
its first run writes from the staging H5 (tracker task 3.1 · 7; here the
staged frame written as one), and the stage runs the fiscal
lane's ``aca_marketplace_inputs`` manifest stage on the ACS tax units against
what the donor rows leave of each state count. From policyengine-us 2.180.7
(microcosm#1985) the stage assigns seven inputs, unsubsidized take-up and
the price-response inputs included. Engine-free tests cover the accounting
on invented values; these tests check that the real engine's values flow
through it and that the static inputs are the engine's defaults.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import acs_local_aca_take_up as stage
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.frame import Frame
from test_support.microcosm_build.us_acs_local_esi_premiums import (
    build_lane,
    dense_donor,
    raw_acs,
)
from test_support.microcosm_build.us_acs_local_release_tool import (
    load_staging_builder_module,
    load_tool_module,
    open_local_check_run,
    take_up_engine_runs,
)

TAKE_UP = "takes_up_aca_if_eligible"
UNSUBSIDIZED = "takes_up_unsubsidized_aca_marketplace"
RATIO = "selected_marketplace_plan_benchmark_ratio"
DRAW, P_REF, S_REF, F_REF = stage.ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS
CMS = "cms_aca_aptc_recipients_by_state"
UNSUBSIDIZED_TABLE = "cms_aca_unsubsidized_consumers_by_state"
ACS = "acs_2024_1yr"


@pytest.fixture(scope="module")
def staged() -> Frame:
    """A staged lane frame with the ACA inputs on donor rows only.

    The donor stores the seven ACA inputs, as a national release on
    policyengine-us 2.180.7 does (here the static price-response inputs);
    the ACS rows carry them missing, with the ``SERIALNO``/``SPORDER`` keys
    PUMS gives them, and no person reports Marketplace coverage.
    """

    frame = build_lane(dense_donor(120), raw_acs(100), n_estimators=5).frame
    tax_unit = frame.table("tax_unit").copy()
    person = frame.table("person").copy()
    household = frame.table("household").copy()
    acs_units = tax_unit[spine_column("tax_unit")].eq(ACS)
    acs_persons = person[spine_column("person")].eq(ACS).to_numpy()
    acs_households = household[spine_column("household")].eq(ACS)
    rng = np.random.default_rng(0)
    tax_unit[TAKE_UP] = pd.Series(rng.random(len(tax_unit)) < 0.5, dtype=object).where(
        ~acs_units, np.nan
    )
    tax_unit[RATIO] = pd.Series(
        np.where(rng.random(len(tax_unit)) < 0.3, 0.8, 1.0)
    ).where(~acs_units, np.nan)
    tax_unit[UNSUBSIDIZED] = pd.Series(
        rng.random(len(tax_unit)) < 0.1, dtype=object
    ).where(~acs_units, np.nan)
    for column in stage.ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS:
        tax_unit[column] = pd.Series(
            np.full(len(tax_unit), stage._ENGINE_DEFAULTS[column])
        ).where(~acs_units, np.nan)
    person["has_marketplace_health_coverage_at_interview"] = False
    # Pinned, so the eligible pool never rests on a drawn has_esi: staging
    # writes it from HINS1 (microcosm#1720, A6), which this fixture lacks.
    person["has_esi"] = False
    person["SPORDER"] = np.where(acs_persons, 1.0, np.nan)
    household["SERIALNO"] = pd.Series(
        [f"2024HU{value:07d}" for value in household["household_id"]], dtype=object
    ).where(acs_households, np.nan)
    return Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "tax_unit": tax_unit,
            "person": person,
            "household": household,
        },
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )


def _summary(tmp_path, frame: Frame):
    audit = load_staging_builder_module()._legacy._engine_input_null_audit(frame)
    path = tmp_path / "acs_multispine_staging.summary.json"
    path.write_text(json.dumps({"reviewed_engine_input_nulls": audit}))
    return path


def _tables(frame: Frame, values: dict[str, float]) -> dict[str, pd.DataFrame]:
    states = sorted({int(code) for code in frame.table("household")["state_fips"]})
    return {
        name: pd.DataFrame(
            {"state_fips": [f"{code:02d}" for code in states], "target": value}
        )
        for name, value in values.items()
    }


def test_the_stage_runs_on_the_real_engine_and_meets_the_cms_residuals(
    tmp_path, staged
) -> None:
    """The real engine's ``aca_magi_fraction`` and candidate credit flow
    through the donor stage's FPL fill draw and CMS calibration (#1905)."""

    tool = load_tool_module()
    summary = _summary(tmp_path, staged)
    acs = staged.table("tax_unit")[spine_column("tax_unit")].eq(ACS).to_numpy()

    # Counts far above what any set of rows carries: every eligible ACS
    # unit takes up, which measures each state's donor contribution and ACS
    # capacity with the engine.
    huge = _tables(staged, {CMS: 1e9, UNSUBSIDIZED_TABLE: 1e9})
    # Materialize opens the check run the stage's grade goes through
    # (microcosm#2172); each run here opens its own. Each run's context
    # writes the staged frame as its staging H5 and its batch directories
    # beside it.
    with (
        open_local_check_run(tool, tmp_path / "saturated"),
        take_up_engine_runs(
            tool,
            staged,
            tmp_path / "saturated-staging",
            summary_path=summary,
            hh_chunk=60,
        ) as engine,
    ):
        _saturated, measured = tool._with_local_aca_take_up(
            staged, seed=3, targets={"target_tables": huge}, engine=engine
        )
    assert measured["engine_prepass"]["acs_eligible_tax_units"] > 0
    assert measured["engine_prepass"]["donor"]["eligible_tax_units"] > 0
    rows = {
        name: {row["state_fips"]: row for row in entry["states"]}
        for name, entry in measured["tables"].items()
    }

    # Counts that leave each state's ACS rows half their capacity to fill.
    tables = {
        name: pd.DataFrame(
            {
                "state_fips": list(by_state),
                "target": [
                    row["donor"] + 0.5 * row["acs_capacity"]
                    for row in by_state.values()
                ],
            }
        )
        for name, by_state in rows.items()
    }
    # One batch this time: the donor contributions must not depend on it.
    with (
        open_local_check_run(tool, tmp_path / "measured"),
        take_up_engine_runs(
            tool,
            staged,
            tmp_path / "measured-staging",
            summary_path=summary,
            hh_chunk=1_000,
        ) as engine,
    ):
        result, receipt = tool._with_local_aca_take_up(
            staged, seed=3, targets={"target_tables": tables}, engine=engine
        )

    assert receipt["binding_table"] == CMS
    assert receipt["unsubsidized_binding_table"] == UNSUBSIDIZED_TABLE
    assert receipt["target_sources"] == {CMS: "given", UNSUBSIDIZED_TABLE: "given"}
    assert receipt["stop_after"] == "support_clip"
    assert receipt["gate"]["passed"], receipt["gate"]["failures"]
    assert receipt["gate"]["report_only"] is True
    for name in (CMS, UNSUBSIDIZED_TABLE):
        for row in receipt["tables"][name]["states"]:
            if row["acs_capacity"] <= 0:
                continue
            assert row["donor"] == pytest.approx(rows[name][row["state_fips"]]["donor"])
            assert (
                abs(row["acs_delivered"] - row["residual"]) < row["acs_max_unit_weight"]
            )
    assert receipt["unsubsidized_take_up"]["buyers_without_take_up"] == 0
    price = receipt["price_response"]
    assert price["derived_rows"] == price["checked_rows"] == int(acs.sum())
    assert price["draws_not_reproducing_take_up"] == 0
    # The engine places the ACS eligible units in CMS FPL bands.
    bands = receipt["fpl_diagnostics"]["fpl_bands"]
    known = sum(
        bands[band]["eligible_people"]
        for band in bands
        if band not in {"unknown", "above_400_fpl"}
    )
    assert known > 0
    units = result.table("tax_unit")
    assert units.loc[acs, TAKE_UP].notna().all()
    assert units.loc[acs, RATIO].between(0.5, 1.5).all()
    flags = units.loc[acs, TAKE_UP].astype(bool)
    assert flags.any() and not flags.all()
    # The engine compares the draw with the reference probability in float32;
    # the baseline reproduces every assigned flag.
    draw = units.loc[acs, DRAW].to_numpy(dtype=np.float32)
    p_ref = units.loc[acs, P_REF].to_numpy(dtype=np.float32)
    assert np.array_equal(draw < p_ref, flags.to_numpy())
    for column in (S_REF, F_REF):
        assert units.loc[acs, column].between(0.0, 1.0).all(), column
    # Donor cells are the donor's own.
    for column in stage.ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        assert (
            units.loc[~acs, column].tolist()
            == staged.table("tax_unit").loc[~acs, column].tolist()
        ), column
    # The recorded assignment reproduces the stage on a fresh staging frame.
    path = tmp_path / tool.ACS_ACA_TAKE_UP_FILENAME
    receipt["assignment_file"] = {
        "name": path.name,
        "sha256": tool._write_aca_take_up(result, path),
    }
    applied = tool._with_recorded_aca_take_up(staged, receipt, path)
    for column in stage.ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        assert applied.table("tax_unit")[column].tolist() == units[column].tolist()


def test_the_static_inputs_are_the_engines_defaults() -> None:
    """A missing cell in the pre-pass, and a unit whose stored flag stands,
    read the stage's static inputs; they must be what the engine itself
    defaults to (a draw below 0 is no draw, so the stored flag stands)."""

    from policyengine_us import CountryTaxBenefitSystem

    variables = CountryTaxBenefitSystem().variables
    assert set(stage._ENGINE_DEFAULTS) == set(stage.ACS_LOCAL_ACA_TAKE_UP_COLUMNS)
    for column, value in stage._ENGINE_DEFAULTS.items():
        assert variables[column].entity.key == "tax_unit", column
        assert variables[column].default_value == value, column
    assert stage._ENGINE_DEFAULTS[DRAW] < 0
