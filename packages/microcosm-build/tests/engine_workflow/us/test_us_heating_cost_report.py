import json

import numpy as np
import pytest

from microcosm.build.us_runtime import heating_cost as cost
from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine
from test_support.microcosm_build.us_acs_local_obbba_inputs import acs_frame
from tools import build_us_acs_local_release as local
from tools import build_us_fiscal_refresh_release as national
from tools import report_us_heating_cost as comparison


def test_heating_round_trip_and_report(tmp_path, monkeypatch):
    frame = acs_frame()
    h = frame.table("household")
    p = frame.table("person")
    frame = frame.replace_tables(
        household=h.assign(
            SERIALNO=h.household_id.astype(str),
            BLD=4,
            TEN=3,
            FS=np.where(h.state_fips == 6, 1, 2),
            ELEFP=3,
            GASFP=3,
            HFL=np.where(h.state_fips == 6, 3, 9),
            FULFP=2,
        ),
        person=p.filter(regex="^person_|^age$|is_female").assign(
            employment_income_before_lsr=np.where(p.A_LINENO == 1, 16000.0, 0.0),
            pre_subsidy_rent=np.where(p.A_LINENO == 1, 7200.0, 0.0),
        ),
        spm_unit=frame.table("spm_unit").assign(takes_up_snap_if_eligible=True),
    )
    monkeypatch.setattr(cost, "reference", lambda: None)
    enabled = cost.with_heating_cost(frame, "heating")
    national._assert_no_formula_owned_columns(enabled)
    projected, dropped = local.project_input_only(enabled)
    assert not dropped and cost.FLAG in projected.table("spm_unit")
    path = tmp_path / "enabled.h5"
    PolicyEngineUSEngine(contract=cost.contract("heating")).write_dataset(
        enabled, path, 2024
    )
    result = comparison.report(path)
    assert result["file_year"] == 2024
    totals = result["totals"]
    assert set(totals) == {"06", "12", "36", "48", "US"}
    assert totals["US"]["heating_snap_share"] == 1
    assert totals["US"]["heating_or_electricity_share"] == 1
    assert 0 < totals["US"]["heating_share"] < 1
    assert totals["12"]["heating_snap_share"] is None
    for year in (2024, 2026):
        for measure in ("households", "people", "benefits"):
            key = f"heating_{year}_{measure}"
            assert totals["US"][key] > 0
            assert totals["US"][key] == pytest.approx(
                sum(row[key] for state, row in totals.items() if state != "US")
            )
        assert (
            totals["US"][f"heating_or_electricity_{year}_benefits"]
            > totals["US"][f"off_{year}_benefits"]
        )
    assert "SERIALNO" not in json.dumps(result, allow_nan=False)


def test_report_batches_and_weights(monkeypatch):
    frame = acs_frame()
    h = frame.table("household")
    frame = frame.replace_tables(
        household=h.assign(
            SERIALNO=h.household_id.astype(str),
            BLD=4,
            TEN=3,
            FS=1,
            ELEFP=3,
            GASFP=3,
            HFL=9,
            FULFP=2,
        )
    )
    batches = []

    class Reader:
        n_households = 48

        def select(self, positions):
            batches.append(len(positions))
            ids = h.household_id.iloc[positions]
            return frame.select(
                frame.table("person").person_household_id.isin(ids).to_numpy()
            )

    def simulate(batch, year, values, i, n):
        assert n == 3
        for period in (year, 2026):
            yield period, np.ones((batch.n("spm_unit"), 3))

    from contextlib import nullcontext

    monkeypatch.setattr(
        comparison, "LegacyCalibratedUSH5Households", lambda path: nullcontext(Reader())
    )
    monkeypatch.setattr(comparison.pd, "read_hdf", lambda *args: np.array([2024]))
    monkeypatch.setattr(cost, "reference", lambda: None)
    monkeypatch.setattr(comparison, "simulate", simulate)
    totals = comparison.report("synthetic", 20)["totals"]
    assert batches == [20, 20, 8]
    assert totals["US"]["off_2024_benefits"] == pytest.approx(48_000_000)
    assert totals["US"]["heating_share"] == 0
    assert totals["US"]["heating_or_electricity_share"] == 1


@pytest.mark.parametrize("fuel", [3, 7])
@pytest.mark.parametrize("electricity", [1, 2])
def test_no_separate_electric_bill_on_spm_units(fuel, electricity, monkeypatch):
    frame = acs_frame()
    h = frame.table("household")
    frame = frame.replace_tables(
        household=h.assign(
            SERIALNO=h.household_id.astype(str),
            BLD=4,
            TEN=3,
            FS=1,
            ELEFP=electricity,
            GASFP=3,
            HFL=fuel,
            FULFP=2,
        )
    )
    monkeypatch.setattr(cost, "reference", lambda: None)
    for mode in cost.MODES[1:]:
        enabled = cost.with_heating_cost(frame, mode)
        assert not enabled.table("spm_unit")[cost.FLAG].any()
