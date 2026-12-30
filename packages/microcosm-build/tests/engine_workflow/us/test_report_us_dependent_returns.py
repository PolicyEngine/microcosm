"""Synthetic 2023 Texas households, in the order of the dependent-return examples."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_batched_target_materialization import ACA_INPUTS
from test_support.microcosm_build.us_fiscal_targets import _dynamic_ledger_fact


@pytest.fixture(scope="module")
def tool():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "tools"))
        import report_us_dependent_returns

        yield report_us_dependent_returns


def homes(n=12):
    rows = []
    for i in range(1, n + 1):
        roles = ["HEAD", "SPOUSE", "DEPENDENT"]
        if i == 9:
            roles.append("DEPENDENT")
        for j, role in enumerate(roles):
            child = j >= 2
            wages = {
                1: 5000,
                2: 18000,
                5: 20000,
                8: 20000,
                9: 18000,
                11: 18000,
                12: 20000,
            }
            rows.append(
                dict(
                    person_id=len(rows) + 1,
                    person_household_id=i,
                    person_tax_unit_id=i,
                    person_family_id=i,
                    person_spm_unit_id=i,
                    person_marital_unit_id=i * 10 + max(0, j - 1),
                    tax_unit_role_input=role,
                    age=({7: 62, 8: 22}.get(i, 17) if child else 44 + j),
                    is_full_time_college_student=child and i == 8,
                    employment_income_before_lsr=wages.get(i, 0)
                    if child
                    else (0 if i == 11 else (100000, 60000)[j]),
                    taxable_interest_income=2000 if child and i == 3 else 0,
                    long_term_capital_gains_before_response=(
                        {4: 1000, 5: -5000, 12: -7000}.get(i, 0)
                        if child
                        else {4: -800, 5: 6000, 12: -8000}.get(i, 0)
                        if j == 0
                        else 0
                    ),
                    self_employment_income_before_lsr=2000 if child and i == 6 else 0,
                    taxable_private_pension_income=3000 if child and i == 7 else 0,
                    us_bonds_for_higher_ed=100 if child and i == 12 else 0,
                )
            )
    person = pd.DataFrame(rows)
    tables = {"person": person}
    for entity in ("household", "tax_unit", "family", "marital_unit", "spm_unit"):
        column = entity + "_id"
        tables[entity] = pd.DataFrame({column: person["person_" + column].unique()})
    tables["household"]["state_fips"] = 48
    tables["tax_unit"] = tables["tax_unit"].assign(
        **ACA_INPUTS, would_file_taxes_voluntarily=False
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.arange(1, n + 1, dtype=float), WeightKind.CALIBRATED)},
    )


@pytest.fixture(scope="module")
def data(tool):
    return tool.batch(homes(), 2023)


def amounts(tool, data, measure, bounds=None):
    return tool.contributions(data, measure, bounds)[:, :3] / data.weights[:, None]


def test_three_examples(tool, data):
    np.testing.assert_array_equal(
        amounts(tool, data, tool.COUNT)[:3], [[1, 1, 2], [1, 2, 2], [1, 2, 2]]
    )
    np.testing.assert_array_equal(
        amounts(tool, data, tool.WAGES)[:3],
        [[165000, 160000, 165000], [178000] * 3, [160000] * 3],
    )
    np.testing.assert_array_equal(
        amounts(tool, data, tool.AGI)[:3],
        [[160000, 160000, 165000], [160000, 178000, 178000], [160000, 162000, 162000]],
    )
    np.testing.assert_array_equal(
        amounts(tool, data, "income_tax_liability_amount")[:3],
        [[19221] * 3, [19221, 19636, 19636], [19221, 19296, 19296]],
    )


def test_flags_and_parent_amounts(tool):
    frame = homes()
    dep = frame.person.tax_unit_role_input == "DEPENDENT"
    singles = tool.separate(frame, dep.to_numpy(), ["us_bonds_for_higher_ed"])
    for flag in (
        "claimable_as_dependent_on_another_return",
        "claimed_as_dependent_on_another_return",
    ):
        assert singles.person[flag].equals(dep)
    assert singles.person.us_bonds_for_higher_ed.sum() == 0
    assert frame.person.us_bonds_for_higher_ed.sum() == 100


def test_own_band(tool, data):
    assert amounts(tool, data, tool.WAGES, (15000, 20000))[1].tolist() == [
        0,
        18000,
        18000,
    ]
    assert amounts(tool, data, tool.COUNT, (100000, 200000))[1].tolist() == [1, 1, 1]


def test_separate_losses(tool, data):
    gains = amounts(tool, data, tool.GAINS)
    losses = amounts(tool, data, "net_capital_loss_amount")
    assert gains[3].tolist() == [200, 0, 0]
    assert losses[3].tolist() == [800] * 3
    assert gains[4].tolist() == [1000, 6000, 6000]
    assert losses[4].tolist() == [0, 3000, 3000]
    # Two separate annual limits, even in one household.
    assert losses[11].tolist() == [3000, 6000, 6000]


def test_other_filers(tool, data):
    np.testing.assert_array_equal(
        amounts(tool, data, tool.COUNT)[5:11],
        [[1, 2, 2], [1, 2, 2], [1, 2, 2], [1, 3, 3], [1, 1, 1], [0, 1, 1]],
    )
    assert amounts(tool, data, tool.BUSINESS)[5].tolist() == [2000] * 3
    assert (
        amounts(tool, data, "taxable_pension_income_amount")[6].tolist() == [3000] * 3
    )
    assert amounts(tool, data, tool.WAGES)[10].tolist() == [0, 18000, 18000]


def test_release_and_claimants(tool, data):
    frame = homes()
    release = tool.release
    sim = tool.shared.simulation_for_year(frame, 2023, check_formula_inputs=False)
    system = sim.tax_benefit_system
    mask = release._soi_population_mask(frame, sim, system, "filers")

    def raw(name):
        return release._soi_tax_unit_values(
            frame=frame, simulation=sim, system=system, variable=name
        )

    for measure, source in tool.SOURCES.items():
        if source == "count":
            row = mask
        else:
            values = (
                release.soi_difference_concept_values(
                    raw("income_tax_before_credits"),
                    raw("income_tax_non_refundable_credits"),
                )
                if source in release.SOI_DIFFERENCE_CONCEPTS
                else raw(release.SOI_VARIABLE_MAP[source])
            )
            row = (
                release._soi_component_row(
                    values, source, indicator=measure not in tool.AMOUNTS
                )
                * mask
            )
        np.testing.assert_allclose(amounts(tool, data, measure)[:, 0], row)
    for name in (
        "filing_status",
        "income_tax_non_refundable_credits",
        "income_tax_before_credits",
        "income_tax_after_nonrefundable_credits",
        "taxable_income",
        tool.AGI,
    ):
        np.testing.assert_array_equal(data.today[name], data.claimants[name])
    for name in ("filing_status", "income_tax_non_refundable_credits"):
        np.testing.assert_array_equal(
            data.claimants[name], release._calculate_array(sim, name)
        )


def fact(table, value, band=False, year=2023):
    name = f"irs_soi.ty{year}.{table}"
    label = "under20" if band else "all"
    return _dynamic_ledger_fact(
        source_record_id=f"{name}.{label}.return_count",
        source_name="irs_soi",
        measure_id="return_count",
        value=value,
        period_value=year,
        layout_record_set_id=name,
        groupby_value_id=label,
        universe_constraints=[
            {"variable": "adjusted_gross_income", "operator": "<", "value": 20000}
        ]
        if band
        else [],
    )


def test_file_batches_and_shares(tool, tmp_path):
    h5, ledger, out = (
        tmp_path / name for name in ("homes.h5", "facts.jsonl", "report.json")
    )
    dataset = tool.release._dataset_from_frame(
        homes(3), assert_no_formula_owned_columns=False
    )
    dataset.time_period = "2023"
    dataset.save(str(h5))
    facts = [
        fact("table_1_1", 10),
        fact("table_1_1", 4, True),
        fact("table_1_1", 12, year=2022),
        fact("table_4_3.all_returns_excluding_dependents", 8),
    ]
    ledger.write_text("\n".join(map(json.dumps, facts)))
    before = h5.read_bytes(), ledger.read_bytes()

    def run(size):
        assert (
            tool.main(
                [
                    "--h5",
                    str(h5),
                    "--ledger-facts",
                    str(ledger),
                    "--out",
                    str(out),
                    "--maximum-microsim-batch-size",
                    size,
                ]
            )
            == 0
        )
        result = json.loads(out.read_text())
        assert result.pop("time")
        return result

    report = run("0")
    assert run("1") == report
    assert before == (h5.read_bytes(), ledger.read_bytes())
    row = report["national"][tool.COUNT]
    assert row["dependent_share"]["irs"] == 0.2
    assert row["dependent_share"]["required"] == 5 / 11
    assert row["changes"]["required_minus_today"] == {
        "change": 5,
        "records": 2,
        "effective": 25 / 13,
    }
    assert row["difference_pct"]["required"] == 10
    assert report["bands"]["[-inf, 20000)"][tool.COUNT]["totals"]["required"] == 5
    assert report["national"][tool.WAGES]["dependent_share"]["irs"] == "no fact"
    assert "person_id" not in out.read_text() and "largest" not in out.read_text()


def test_source_cells_and_partnership(tool):
    frame = homes(3)
    ids = frame.person.person_id.to_numpy()
    frame = frame.with_columns(
        "person",
        person_source_id=ids,
        person_spine_source_id=ids,
        person_support_channel=np.where(ids <= 3, "asec", "acs"),
        person_support_clone_index=(ids > 6).astype(int),
        partnership_income=np.where(ids == 6, 1000, 0),
    )
    data = tool.batch(frame, 2023)
    assert amounts(tool, data, tool.PARTNERSHIP)[1].tolist() == [1000] * 3
    cells = {
        (row["source"], row["claimant_files"], row["required"]): row["amounts"]
        for row in tool.breakdown(data.children)
    }
    assert len(cells) == 12
    assert cells["asec", True, False][tool.WAGES] == 5000
    assert cells["acs", True, True][tool.WAGES] == 36000
    assert cells["puf_tax_detail", True, True][tool.INTEREST] == 6000
    assert cells["acs", False, False][tool.WAGES] == 0


def test_same_year_comparison_and_historic_bands(tool):
    excluded = "table_4_3.all_returns_excluding_dependents"
    historic = "historic_table_2.us"
    refs = tool.references(
        [
            fact("table_1_1", 20),
            fact(excluded, 16),
            fact(excluded, 19, year=2024),
            fact(historic, 10),
            fact(historic, 4, True),
        ],
        2024,
    )
    assert refs[tool.COUNT, None]["dependent_share"] == 0.2
    assert refs[tool.COUNT, (-np.inf, 20000)]["value"] == 8
    refs = tool.references([fact("table_1_1", 20), fact(excluded, 19, year=2024)], 2024)
    assert "dependent_share" not in refs[tool.COUNT, None]
