"""Form 1040 lines 4b, 5a and 5b in the national and local matrices."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import fiscal_targets as fiscal
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build import us_batched_target_materialization as fake

TAXABLE = (
    "taxable_401k_distributions",
    "taxable_403b_distributions",
    "keogh_distributions",
)
EXEMPT = ("tax_exempt_401k_distributions", "tax_exempt_403b_distributions")
LINES = {
    "taxable_pension_income": ("taxable_pension_income", *TAXABLE),
    "total_pension_income": ("pension_income", *TAXABLE, *EXEMPT),
    "ira_distributions": ("taxable_ira_distributions", "taxable_sep_distributions"),
}
INPUTS = set().union(*LINES.values())


@pytest.fixture(scope="module")
def release():
    return fake._load_builder_module()


def _columns(release, frame, specs, inputs, missing=None):
    n = frame.n("tax_unit")
    arrays = {
        "filing_status": np.full(n, "SINGLE"),
        "state_income_tax": np.zeros(n),
        "rental_income": np.zeros(frame.n("person")),
        "farm_rent_income": np.zeros(frame.n("person")),
        **inputs,
    }
    entities = {
        key: SimpleNamespace(
            entity=SimpleNamespace(key="person" if key in INPUTS else "tax_unit")
        )
        for key in set(arrays) | INPUTS
        if key != missing
    }

    def calculate(variable, *, period):
        return arrays.get(
            variable, np.zeros(frame.n("person") if variable in INPUTS else n)
        )

    return release._base_simulation_household_columns(
        frame,
        specs,
        simulation=SimpleNamespace(calculate=calculate),
        system=SimpleNamespace(variables=entities),
        soi_population="all-tax-units",
    )


@pytest.mark.parametrize("line", LINES)
def test_amount_and_positive_returns(release, line):
    assert fiscal._soi_base_variables(line) == LINES[line]
    frame = fake._nested_frame().with_columns(
        "person", is_tax_unit_dependent=np.arange(11) == 5
    )
    specs = (
        fake._soi("amount", line),
        fake._soi("returns", line, measure_mode="indicator_sum"),
    )
    # Household 1 has a couple with one source each and an empty second
    # unit. Household 2 has both on one person. In 3 only a dependent
    # receives a withdrawal. The last two have just the original or neither.
    for account in LINES[line][1:]:
        inputs = {
            LINES[line][0]: np.array([2, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0]),
            account: np.array([0, 3, 0, 3, 0, 3, 0, 0, 0, 0, 0]),
        }
        rows = _columns(release, frame, specs, inputs)
        np.testing.assert_array_equal(
            rows["amount"], [5.0000, 5.0000, 3.0000, 2.0000, 0.0000]
        )
        np.testing.assert_array_equal(rows["returns"], [1, 1, 1, 1, 0])
        with pytest.raises(ValueError, match=account):
            _columns(release, frame, specs, inputs, missing=account)
    for variable in INPUTS:
        rows = _columns(release, frame, specs, {variable: np.ones(11)})
        included = int(variable in LINES[line])
        np.testing.assert_array_equal(
            rows["amount"], np.array([3, 1, 2, 4, 1]) * included
        )
        np.testing.assert_array_equal(
            rows["returns"], np.array([2, 1, 1, 3, 1]) * included
        )


def test_other_soi_columns_are_unchanged(release, monkeypatch):
    ids = np.arange(1, 257)
    tables = {"person": pd.DataFrame({"person_id": ids})}
    for entity in ("household", "tax_unit", "family", "spm_unit", "marital_unit"):
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
        tables["person"][f"person_{entity}_id"] = ids
    tables["household"]["state_fips"] = 6
    frame = Frame(
        tables, US_SCHEMA, {"household": Weights(np.ones(len(ids)), WeightKind.DESIGN)}
    )
    names = {*release.SOI_VARIABLE_MAP, *release.SOI_DIFFERENCE_CONCEPTS, "count"}
    specs = tuple(
        fake._soi(name + mode, name, measure_mode=mode)
        for name in sorted(names)
        for mode in ("sum", "indicator_sum")
    )
    rng = np.random.default_rng(417)
    variables = (
        set(release.SOI_VARIABLE_MAP.values())
        | INPUTS
        | {
            "ctc_limiting_tax_liability",
            "rental_income",
            "farm_rent_income",
            "income_tax_before_credits",
            "income_tax_non_refundable_credits",
        }
    )
    inputs = {key: rng.integers(-50, 100, len(ids)) for key in sorted(variables)}
    with monkeypatch.context() as old:
        old.setattr(release, "SOI_SUM_CONCEPTS", {})
        before = _columns(release, frame, specs, inputs)
    after = _columns(release, frame, specs, inputs)
    for spec in specs:
        if spec.metadata["variable"] not in LINES:
            np.testing.assert_array_equal(after[spec.measure], before[spec.measure])


@pytest.mark.parametrize("line", LINES)
def test_local_and_national_sums(release, monkeypatch, line):
    from tools import build_us_acs_local_release as local

    frame = fake._nested_frame()
    for key in INPUTS:
        monkeypatch.setitem(fake._VARIABLE_ENTITIES, key, "person")
    original = fake._record_value

    def value(key, index):
        if key in INPUTS:
            return float(index == 1 and key in LINES[line])
        return original(key, index)

    monkeypatch.setattr(fake, "_record_value", value)
    fake._install_fake_engine(release, monkeypatch, reform_specs=())
    monkeypatch.setattr(release, "SOI_VARIABLE_MAP", fiscal.SOI_VARIABLE_MAP)
    specs = (
        fake._soi("national", line),
        fake._soi("state", line, state_fips="06"),
        fake._soi(
            "district", line, state_fips="06", congressional_district_geoid="0601"
        ),
    )
    chunk = SimpleNamespace(
        chunk_index=0, low=0, household_ids=np.arange(1, 6), frame=frame
    )
    result = local._materialize_chunk(
        release,
        local.cd_surface.plan_district_split(specs),
        chunk,
        batch=2,
        refuse_population_aggregates=(),
    )
    matrix = local.cd_surface.SparseTargetAssembler(3, 5)
    matrix.add_parts(result.matrix_parts)
    np.testing.assert_array_equal(
        matrix.to_csr().toarray(), [[len(LINES[line]), 0, 0, 0, 0]] * 3
    )
