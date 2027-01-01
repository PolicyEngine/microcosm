"""Form 1040 retirement lines on invented tax units."""

from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.build.us_runtime import fiscal_targets as targets
from microcosm.calibrate.target_rows import target_rows_from_household_columns
from test_support.microcosm_build.us_county_files import load_tool, population_tables
from test_support.paths import paths_for

PENSION = "taxable_pension_income"
TOTAL = "total_pension_income"
IRA = "ira_distributions"
OLD = {PENSION: PENSION, TOTAL: "pension_income", IRA: "taxable_ira_distributions"}
NS = SimpleNamespace
PLANS = (
    "taxable_401k_distributions",
    "taxable_403b_distributions",
    "keogh_distributions",
)
EXEMPT = ("tax_exempt_401k_distributions", "tax_exempt_403b_distributions")
SEP = "taxable_sep_distributions"


@pytest.fixture
def release(monkeypatch):
    monkeypatch.syspath_prepend(str(paths_for("microcosm-build").repository / "tools"))
    return load_tool("build_us_fiscal_refresh_release")


def specs_for(concepts, **geo):
    for concept in concepts:
        for mode in ("sum", "indicator_sum"):
            name = f"{concept}_{mode}"
            yield NS(
                family="irs_soi",
                name=name,
                measure=name,
                metadata=dict(
                    variable=concept,
                    source_variable=concept,
                    measure_mode=mode,
                    agi_lower_bound="-inf",
                    agi_upper_bound="inf",
                    filing_status="All",
                    **geo,
                ),
            )


def frame_for(sizes):
    tables = population_tables(sizes)
    tables["household"]["state_fips"] = 6
    tables["household"]["congressional_district_geoid"] = 601
    return NS(table=tables.__getitem__, n=lambda key: len(tables[key]))


def columns(release, frame, specs, data, missing=None):
    names = set(data) | set(OLD.values()) | {*PLANS, *EXEMPT, SEP}
    names.update(("rental_income", "farm_rent_income"))
    variables = {k: NS(entity=NS(key="person")) for k in names - {missing}}
    variables["state_income_tax"] = NS(entity=NS(key="household"))

    def calculate(name, **kwargs):
        entity = "person" if name in names else "tax_unit"
        return data.get(name, np.zeros(frame.n(entity)))

    return release._base_simulation_household_columns(
        frame,
        tuple(specs),
        simulation=NS(calculate=calculate),
        system=NS(variables=variables),
        soi_population="all-tax-units",
    )


@pytest.mark.parametrize(
    "line,accounts",
    [(PENSION, PLANS), (TOTAL, PLANS + EXEMPT), (IRA, (SEP,))],
)
def test_amount_and_one_return_per_positive_unit(release, line, accounts):
    assert targets._soi_base_variables(line) == (OLD[line], *accounts)
    # Line alone, each account alone, together, empty, couple, dependent,
    # then a unit with only accounts belonging to other lines.
    n = len(accounts)
    frame = frame_for([1] * (n + 3) + [2, 2, 1])
    frame.table("person")["is_tax_unit_dependent"] = False
    frame.table("person").loc[n + 6, "is_tax_unit_dependent"] = True
    data = {key: np.zeros(n + 8) for key in (*OLD.values(), *PLANS, *EXEMPT, SEP)}
    data[OLD[line]][[0, n + 1, n + 3]] = 10
    for i, key in enumerate(accounts):
        data[key][[i + 1, n + 1, n + 4, n + 6]] = 2
    for key in set(data) - {OLD[line], *accounts}:
        data[key][-1] = 100
    result = columns(release, frame, specs_for([line]), data)
    both = 10.0000 + 2.0000 * n
    expected = [10.0000] + [2.0000] * n + [both, 0.0000, both, 2.0000 * n, 0.0000]
    np.testing.assert_array_equal(result[line + "_sum"], expected)
    np.testing.assert_array_equal(
        result[line + "_indicator_sum"], np.array(expected) > 0
    )


def test_missing_input_and_unknown_variable(release):
    frame = frame_for([1])
    assert columns(release, frame, specs_for([IRA]), {})[IRA + "_sum"][0] == 0.0000
    with pytest.raises(ValueError, match=SEP):
        columns(release, frame, specs_for([IRA]), {}, missing=SEP)


def test_other_concepts_preserved(release, monkeypatch):
    rng = np.random.default_rng(412)
    frame = frame_for([1] * 256)
    names = {
        *release.SOI_VARIABLE_MAP.values(),
        *OLD.values(),
        *PLANS,
        *EXEMPT,
        SEP,
        "ctc_limiting_tax_liability",
        "farm_rent_income",
        "income_tax_non_refundable_credits",
    }
    data = {key: rng.integers(-100, 101, 256) for key in sorted(names)}
    concepts = [*release.SOI_VARIABLE_MAP, *release.SOI_DIFFERENCE_CONCEPTS]
    concepts.extend(["count", *OLD])
    specs = tuple(specs_for(concepts))
    after = columns(release, frame, specs, data)
    monkeypatch.setattr(release, "SOI_SUM_CONCEPTS", {})
    monkeypatch.setattr(release, "SOI_VARIABLE_MAP", release.SOI_VARIABLE_MAP | OLD)
    before = columns(release, frame, specs, data)
    for spec in specs:
        if spec.metadata["variable"] not in OLD:
            np.testing.assert_array_equal(after[spec.name], before[spec.name])


def test_local_and_national_rows(release, monkeypatch):
    local = load_tool("build_us_acs_local_release")
    frame = frame_for([2])
    data = {PLANS[0]: np.array([2, 3]), SEP: np.array([1, 4])}
    national = columns(release, frame, specs_for(OLD), data)

    def materialize(frame, specs, **kwargs):
        values = columns(release, frame, specs, data)
        hh = frame.table("household").assign(**values)
        rows = target_rows_from_household_columns(hh, values)
        return frame, rows, NS(specs=specs), {}

    monkeypatch.setattr(release, "_materialize_target_frame_and_rows", materialize)
    for geo in ({}, {"congressional_district_geoid": "0601"}):
        specs = tuple(specs_for(OLD, state_fips="06", **geo))
        plan = NS(
            engine_specs=specs,
            declared=specs,
            children=(),
            n_rows=len(specs),
            direct_rows=list(enumerate(s.name for s in specs)),
        )
        chunk = NS(chunk_index=0, low=0, household_ids=np.array([100]), frame=frame)
        result = local._materialize_chunk(
            release, plan, chunk, batch=1, refuse_population_aggregates=False
        )
        expected = [national[s.name][0] for s in specs]
        assert expected == [5.0000, 1] * 3
        np.testing.assert_array_equal(np.concatenate(result.matrix_parts[2]), expected)


def test_checkpoint_invalidates_pre_sum_rows(release):
    assert release.TARGET_FRAME_CHECKPOINT_MATERIALIZER_VERSION >= 20
