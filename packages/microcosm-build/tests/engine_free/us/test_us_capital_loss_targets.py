"""Compile synthetic capital rows and score them on returns sharing households."""

from __future__ import annotations

import numpy as np
import pytest

from microcosm.build.us_runtime import compile_us_fiscal_target_registry
from test_support.microcosm_build import us_batched_target_materialization as helpers
from test_support.microcosm_build.us_fiscal_targets import (
    _cbo_income_source_projection_fact,
    _soi_capital_gains_fact,
    packaged_reference_facts,
)

_TABLE = "irs_soi.ty2024.table_1_4"


def _loss_row(kind, *, table=_TABLE, state=False):
    measure = f"net_capital_loss_{kind}"
    fact = _soi_capital_gains_fact(
        2024,
        source_record_id=f"{table}.all.{measure}",
        layout_record_set_id=table,
        measure_id=measure,
        value=4 if kind == "returns" else 6_700,
        geography_level="state" if state else "country",
        geography_id="0400000US06" if state else "0100000US",
    )
    fact["observed_measure"]["unit"] = "count" if kind == "returns" else "usd"
    return fact


def _compile(*facts, age=False):
    registry = compile_us_fiscal_target_registry(
        [*packaged_reference_facts(), *facts],
        target_period=2024,
        age_targets=age,
        allow_unaged_dollar_targets=not age,
    )
    ids = {fact["lineage"]["source_record_id"] for fact in facts}
    return tuple(
        spec
        for spec in registry.specs
        if spec.metadata["ledger_source_record_id"] in ids
    )


def _score(monkeypatch, specs):
    builder = helpers._load_builder_module()
    frame = helpers._nested_frame()
    original = helpers._record_value
    # The fake engine supplies the newer engine's hand-computed deductions.
    # Unit 10 nets +600. Separate filer 11 shares its household and loses
    # 50,000. Unit 20 has a deduction but does not file.
    gains = {
        1: 1_000,
        2: -400,
        3: -50_000,
        4: -8_000,
        5: -6_000,
        6: 3_300,
        7: -12_000,
        8: 4_000,
        9: -200,
        10: -300,
    }
    distributions = {5: 800, 9: 200}
    status = {10: "JOINT", 11: "SEPARATE", 30: "JOINT", 40: "JOINT"}

    def record_value(variable, record_id):
        if variable == "capital_gains":
            return gains.get(record_id, 0)
        if variable == "non_sch_d_capital_gains":
            return distributions.get(record_id, 0)
        if variable == "filing_status":
            return status.get(record_id, "SINGLE")
        if variable == "files_return_for_aca_ptc":
            return record_id != 20
        if variable == "limited_capital_loss":
            people = frame.person.loc[
                frame.person.person_tax_unit_id == record_id, "person_id"
            ]
            net = sum(gains.get(i, 0) + distributions.get(i, 0) for i in people)
            cap = 1_500 if status.get(record_id) == "SEPARATE" else 3_000
            return min(max(-net, 0), cap)
        return original(variable, record_id)

    for variable in ("capital_gains", "non_sch_d_capital_gains"):
        monkeypatch.setitem(helpers._VARIABLE_ENTITIES, variable, "person")
    monkeypatch.setitem(helpers._VARIABLE_ENTITIES, "limited_capital_loss", "tax_unit")
    monkeypatch.setattr(helpers, "_record_value", record_value)
    # The fake engine normally narrows the SOI register to a few unrelated
    # variables. Exercise the actual register used to compile these rows.
    register = builder.SOI_VARIABLE_MAP
    ledger = helpers._install_fake_engine(builder, monkeypatch, reform_specs=())
    monkeypatch.setattr(builder, "SOI_VARIABLE_MAP", register)
    result, rows, _, compilation = builder._materialize_target_frame_and_rows(
        frame, specs, maximum_microsim_batch_size=None
    )
    assert not compilation["dropped_target_names"]
    return helpers._household_with_target_rows(result, rows), ledger


def test_table_1_4_counts_filers_with_a_deductible_loss(monkeypatch):
    specs = _compile(_loss_row("amount"), _loss_row("returns"))
    assert len(specs) == 2
    assert all(s.metadata["base_variable"] == "limited_capital_loss" for s in specs)
    household, _ = _score(monkeypatch, specs)
    columns = {s.metadata["source_measure_id"]: household[s.measure] for s in specs}
    # Joint return 30 nets -6,000 + 3,300 + 800. Joint return 40 hits
    # the cap. Unit 41 breaks even and unit 42 deducts another 300.
    np.testing.assert_array_equal(
        columns["net_capital_loss_amount"], [1_500, 0, 1_900, 3_300, 0]
    )
    np.testing.assert_array_equal(columns["net_capital_loss_returns"], [1, 0, 1, 2, 0])


@pytest.mark.parametrize("kind", ["amount", "returns"])
def test_only_national_table_1_4_supplies_the_loss(kind):
    assert not _compile(_loss_row(kind, state=True))
    assert not _compile(_loss_row(kind, table="irs_soi.ty2024.historic_table_2.us"))


def test_cbo_nets_spouses_but_keeps_a_gain_beside_another_returns_loss(monkeypatch):
    (spec,) = _compile(
        _cbo_income_source_projection_fact(2024, "net_capital_gain", value=600),
        age=True,
    )
    assert spec.value == 600
    assert spec.metadata["aging_factor_source"] == "source_projection_level"
    household, ledger = _score(monkeypatch, (spec,))
    np.testing.assert_array_equal(household[spec.measure], [600, 0, 0, 0, 0])
    assert all("limited_capital_loss" not in sim.known for sim in ledger.simulations)
