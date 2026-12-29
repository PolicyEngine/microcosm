"""Survivor income by source and help from outside the household (made-up people)."""

from __future__ import annotations

import json
from hashlib import sha256
from importlib.resources import files

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.gates import parity_gate
from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime import (
    US_ELIGIBILITY_INPUTS_NONCONSTANT_PERSON_COLUMNS,
    US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS,
    puf_support,
    scf_education_debt,
    snap_fill_asset_propensity,
    with_us_eligibility_inputs,
)
from microcosm.build.us_runtime.asec_census_person_columns import (
    ASEC_CENSUS_PERSON_COLUMNS,
)
from microcosm.build.us_runtime.asec_sources import ASEC_DEFAULT_POOL_INCOME_YEARS
from microcosm.build.us_runtime.battery_bindings import (
    US_CHECK_SPECS,
    USCheckBinding,
)
from microcosm.build.us_runtime.cps_carried import TAXABLE_PENSION_FRACTION
from microcosm.build.us_runtime.l0_refit_export import (
    US_RELEASE_REQUIRED_PERSON_SOURCE_COLUMNS,
)
from microcosm.build.us_runtime.nonzero_shares import us_nonzero_shares
from microcosm.build.us_runtime.parity_reference import (
    load_ecps_parity_known_gaps,
    load_ecps_parity_reference,
)
from microcosm.build.us_runtime.puf_support import clone_us_frame_for_puf_support
from microcosm.build.us_runtime.release_input_coverage import (
    ReleaseInputColumn,
    ReleaseInputCoverageManifest,
    load_release_input_coverage_manifest,
    us_ecps_parity_known_gaps_for,
    us_release_input_coverage_gate,
)
from microcosm.build.us_runtime.support_provenance import (
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.build.us_runtime.survivor_income import (
    US_SURVIVOR_AND_ASSISTANCE_INPUTS,
    US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS,
    US_SURVIVOR_INCOME_ROUTED_COLUMNS,
    US_SURVIVOR_INCOME_SOURCES,
    split_us_survivor_income,
    us_financial_assistance_report,
    us_inputs_older_files_lack,
    us_survivor_income_receipt,
    with_us_survivor_income_by_source,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for

_CODEBOOKS = json.loads(
    (
        paths_for("microcosm-build").tests
        / "fixtures"
        / "us_cps_survivor_codebooks.json"
    ).read_text()
)["answers"]
_KINDS = ("survivor_benefits", "private_pension", "public_pension", "estate_income")
_KIND_OF_CODE = {
    1: "private_pension",
    2: "public_pension",
    3: "public_pension",
    4: "public_pension",
    5: "public_pension",
    6: "survivor_benefits",
    7: "survivor_benefits",
    8: "estate_income",
    9: "private_pension",
    10: "survivor_benefits",
}


def _answers(*people: tuple[float, float, float, float, float, float]) -> pd.DataFrame:
    """People as (FIN_VAL, SRVS_VAL, SUR_SC1, SUR_SC2, SUR_VAL1, SUR_VAL2)."""

    return pd.DataFrame(
        list(people), columns=list(US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS)
    )


# ---------------------------------------------------------------------------
# The code list is Census's own
# ---------------------------------------------------------------------------


def _codebook(survey_year: str, name: str) -> dict:
    entry = _CODEBOOKS[survey_year][name]
    assert sha256(entry["text"].encode()).hexdigest() == entry["sha256"]
    answer = json.loads(entry["text"])
    assert answer["name"] == name
    return answer


def test_the_codebooks_cover_every_survey_year_a_new_base_pools() -> None:
    assert [int(year) for year in sorted(_CODEBOOKS)] == [
        year + 1 for year in ASEC_DEFAULT_POOL_INCOME_YEARS
    ]


@pytest.mark.parametrize("name", ["SUR_SC1", "SUR_SC2"])
@pytest.mark.parametrize("survey_year", sorted(_CODEBOOKS))
def test_the_code_list_is_census_own_in_each_survey_year(survey_year, name) -> None:
    listed = _codebook(survey_year, name)["values"]["item"]
    assert {int(code): label for code, label in listed.items()} == {
        code: source.label for code, source in US_SURVIVOR_INCOME_SOURCES.items()
    }


@pytest.mark.parametrize("survey_year", sorted(_CODEBOOKS))
def test_the_restored_columns_are_the_codebooks(survey_year) -> None:
    restored = {
        column.name: column.domain
        for column in ASEC_CENSUS_PERSON_COLUMNS
        if column.name in US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS
    }
    assert set(restored) == set(_CODEBOOKS[survey_year])
    for name, domain in restored.items():
        values = _codebook(survey_year, name)["values"]
        if domain is None:
            # A dollar amount: a range that starts at nothing.
            assert values["range"]
            assert min(int(part["min"]) for part in values["range"]) in (0, 1)
        else:
            assert domain == {int(code) for code in values["item"]}


# ---------------------------------------------------------------------------
# What each code is, and answers that don't fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize(("code", "kind"), sorted(_KIND_OF_CODE.items()))
def test_each_code_is_one_kind_of_money(code, kind, slot) -> None:
    codes, amounts = [0, 0], [0, 0]
    codes[slot], amounts[slot] = code, 9_000
    split = split_us_survivor_income(_answers((0, 9_000, *codes, *amounts)))
    assert split.loc[0, list(_KINDS)].to_dict() == {
        **dict.fromkeys(_KINDS, 0.0),
        kind: 9_000.0,
    }
    assert split["federal_pension"].tolist() == [9_000.0 if code == 2 else 0.0]


def test_two_sources_go_to_two_places() -> None:
    split = split_us_survivor_income(
        _answers((0, 15_000, 2, 6, 12_000, 3_000), (0, 5_000, 9, 9, 1_000, 4_000))
    )
    assert split["public_pension"].tolist() == [12_000.0, 0.0]
    assert split["survivor_benefits"].tolist() == [3_000.0, 0.0]
    assert split["private_pension"].tolist() == [0.0, 5_000.0]


@pytest.mark.parametrize(
    ("person", "expected", "rule"),
    [
        # An amount without a code is "Other or don't know".
        ((0, 700, 0, 0, 700, 0), {"survivor_benefits": 700}, "amount_without_a_code"),
        # A code without an amount holds no money.
        ((0, 0, 1, 0, 0, 0), {}, "code_without_an_amount"),
        (
            (0, 500, 8, 4, 500, 0),
            {"estate_income": 500},
            "code_without_an_amount",
        ),
        # Money the two sources don't account for is of an unknown source.
        (
            (0, 1_000, 1, 0, 600, 0),
            {"private_pension": 600, "survivor_benefits": 400},
            "sources_below_the_total",
        ),
        ((0, 800, 0, 0, 0, 0), {"survivor_benefits": 800}, "sources_below_the_total"),
        # Sources above the total are scaled down to it.
        (
            (0, 600, 1, 4, 900, 300),
            {"private_pension": 450, "public_pension": 150},
            "sources_above_the_total",
        ),
        ((0, 0, 1, 0, 900, 0), {}, "sources_above_the_total"),
    ],
)
def test_an_answer_that_does_not_fit_has_a_rule(person, expected, rule) -> None:
    answers = _answers(person)
    split = split_us_survivor_income(answers)
    assert split.loc[0, list(_KINDS)].to_dict() == {
        **dict.fromkeys(_KINDS, 0.0),
        **expected,
    }
    counts = us_survivor_income_receipt(answers)
    assert counts.pop("people_with_survivor_income") == int(person[1] > 0)
    assert counts[rule] == 1
    # A fitting answer beside it moves no count.
    both = us_survivor_income_receipt(_answers(person, (0, 5, 3, 0, 5, 0)))
    assert both.pop("people_with_survivor_income") == int(person[1] > 0) + 1
    assert both == counts


_amount = st.integers(-1_000, 200_000)
_code = st.integers(0, 10)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(
        st.tuples(_amount, _amount, _code, _code, _amount, _amount),
        min_size=1,
        max_size=12,
    )
)
def test_the_parts_always_add_up_to_the_census_total(people) -> None:
    answers = _answers(*people)
    split = split_us_survivor_income(answers)
    assert (split >= 0).all(axis=None)
    np.testing.assert_allclose(
        split[list(_KINDS)].sum(axis=1), answers["SRVS_VAL"].clip(lower=0), rtol=1e-12
    )
    assert (split["federal_pension"] <= split["public_pension"]).all()


def test_a_code_census_does_not_list_is_refused() -> None:
    with pytest.raises(ValueError, match="SUR_SC2 holds 1 values outside"):
        split_us_survivor_income(_answers((0, 5, 1, 11, 5, 0)))


# ---------------------------------------------------------------------------
# The eligibility stage
# ---------------------------------------------------------------------------

_RAW = {
    **dict.fromkeys(
        ("PEDISDRS", "PEDISEAR", "PEDISEYE", "PEDISOUT", "PEDISPHY", "PEDISREM"), 2
    ),
    "A_HSCOL": 0,
    "A_FTPT": 0,
    "PEPAR1": -1,
    "PEPAR2": -1,
    "A_LINENO": 1,
    "VET_VAL": 0,
    "SSI_VAL": 0,
    "A_AGE": 40,
}
#: One person per household: one of each survivor code, one with none, and one
#: whose amounts don't fit. The dollars differ by person.
_PEOPLE = _answers(
    *((100 + code, 1_000 * code, code, 0, 1_000 * code, 0) for code in range(1, 11)),
    (7_500, 0, 0, 0, 0, 0),
    (0, 5_000, 2, 0, 3_000, 0),
)


def _frame(answers: pd.DataFrame | None = None, **columns) -> Frame:
    answers = _PEOPLE if answers is None else answers
    n = len(answers)
    ids = np.arange(1, n + 1)
    person = pd.DataFrame(
        {
            "person_id": ids,
            **{
                f"person_{entity}_id": ids
                for entity in (
                    "household",
                    "tax_unit",
                    "spm_unit",
                    "family",
                    "marital_unit",
                )
            },
            "PH_SEQ": ids,
            **_RAW,
        }
    )
    person["PEDISPHY"] = np.where(ids == 1, 1, 2)
    person = pd.concat([person, answers.reset_index(drop=True)], axis=1)
    return Frame(
        {
            "person": person.assign(**columns),
            **{
                entity: pd.DataFrame({f"{entity}_id": ids})
                for entity in (
                    "household",
                    "tax_unit",
                    "spm_unit",
                    "family",
                    "marital_unit",
                )
            },
        },
        US_SCHEMA,
        {"household": Weights(np.ones(n), WeightKind.DESIGN)},
    )


def _older(frame: Frame) -> Frame:
    """The frame as a build made it before the columns were fetched."""

    return frame.replace_tables(
        person=frame.table("person").drop(
            columns=[
                column
                for column in (
                    *US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS,
                    *US_SURVIVOR_AND_ASSISTANCE_INPUTS,
                )
                if column in frame.table("person")
            ]
        )
    )


def _staged(frame: Frame) -> Frame:
    return with_us_eligibility_inputs(frame, seed=0, time_period=2024)


def test_the_stage_writes_both_inputs_as_told() -> None:
    person = _staged(_frame()).table("person")
    assert person["financial_assistance"].tolist() == [
        *(100.0 + code for code in range(1, 11)),
        7_500.0,
        0.0,
    ]
    # Codes 6, 7 and 10, and the 2,000 the last person's source leaves open.
    assert person["survivor_benefits"].tolist() == [
        *[0.0] * 5,
        6_000.0,
        7_000.0,
        0.0,
        0.0,
        10_000.0,
        0.0,
        2_000.0,
    ]


def test_the_amounts_stay_in_their_own_income_years_dollars() -> None:
    """No factor by survey year: the file holds what the respondent told."""

    answers = _answers(*[(4_000, 9_000, 6, 0, 9_000, 0)] * 3)
    years = list(ASEC_DEFAULT_POOL_INCOME_YEARS)
    person = _staged(_frame(answers, source_year=years, VET_VAL=2_500)).table("person")
    assert person["source_year"].tolist() == years
    for column, told in (
        ("financial_assistance", 4_000.0),
        ("survivor_benefits", 9_000.0),
        ("veterans_benefits", 2_500.0),
    ):
        assert person[column].tolist() == [told] * 3


def test_a_table_from_before_the_columns_keeps_its_old_outputs() -> None:
    newer, older = _staged(_frame()), _staged(_older(_frame()))
    assert set(US_SURVIVOR_AND_ASSISTANCE_INPUTS).isdisjoint(older.table("person"))
    pd.testing.assert_frame_equal(
        older.table("person"), _older(newer).table("person"), check_like=True
    )


@pytest.mark.parametrize("dropped", US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS)
def test_part_of_the_columns_is_refused(dropped) -> None:
    frame = _frame()
    partial = frame.replace_tables(person=frame.table("person").drop(columns=[dropped]))
    with pytest.raises((SourceRuntimeError, ValueError), match=rf"not \['{dropped}'\]"):
        _staged(partial)
    with pytest.raises(ValueError, match=rf"not \['{dropped}'\]"):
        with_us_survivor_income_by_source(partial, diagnostics={})


def test_no_list_that_an_older_file_must_fill_names_the_inputs() -> None:
    """The L0 export requires its list of every base it cuts, and the pool draws
    each declared eligibility output for ACS rows."""

    for names in (
        US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS,
        US_ELIGIBILITY_INPUTS_NONCONSTANT_PERSON_COLUMNS,
        US_RELEASE_REQUIRED_PERSON_SOURCE_COLUMNS,
    ):
        assert set(US_SURVIVOR_AND_ASSISTANCE_INPUTS).isdisjoint(names)


def test_only_a_frame_without_any_trace_of_them_reads_as_older() -> None:
    frame = _staged(_frame())
    person = frame.table("person")
    assert us_inputs_older_files_lack(frame) == {}
    older = us_inputs_older_files_lack(_older(frame))
    assert set(older) == set(US_SURVIVOR_AND_ASSISTANCE_INPUTS)
    assert all("built before" in reason for reason in older.values())
    for kept in (
        *US_SURVIVOR_AND_ASSISTANCE_INPUTS,
        *US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS,
    ):
        one = _older(frame).with_columns("person", **{kept: person[kept].to_numpy()})
        assert us_inputs_older_files_lack(one) == {}, kept


def test_a_frame_the_stage_never_ran_on_is_incomplete_and_not_older() -> None:
    raw = _older(_frame())
    assert "veterans_benefits" not in raw.table("person")
    assert us_inputs_older_files_lack(raw) == {}
    # The stage itself decides: its output on the same table is an older file.
    assert set(us_inputs_older_files_lack(_staged(raw))) == set(
        US_SURVIVOR_AND_ASSISTANCE_INPUTS
    )


def test_every_sum_of_money_income_counts_both_inputs() -> None:
    """The county surface's sum has its own test, beside the tool's others."""

    for summed in (
        snap_fill_asset_propensity.SNAP_FILL_INCOME_COLUMNS,
        scf_education_debt._RECIPIENT_HOUSEHOLD_INCOME_COLUMNS,
    ):
        for column in US_SURVIVOR_AND_ASSISTANCE_INPUTS:
            assert summed.count(column) == 1
        # The Census answers behind them are not income a second time.
        assert set(US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS).isdisjoint(summed)
    assert set(US_SURVIVOR_AND_ASSISTANCE_INPUTS) in [
        set(group) for group in snap_fill_asset_propensity._SNAP_FILL_OLDER_BASE_GROUPS
    ]


# ---------------------------------------------------------------------------
# The survey half's pensions and estate income
# ---------------------------------------------------------------------------


def _finalized(answers: pd.DataFrame | None = None) -> Frame:
    """Both halves with their own pension and estate lines, as finalization
    leaves them. The values have no exact short form, so a rewrite would show."""

    expanded = clone_us_frame_for_puf_support(_staged(_frame(answers)))
    person = expanded.table("person")
    rng = np.random.default_rng(3)
    return expanded.with_columns(
        "person",
        **{
            column: rng.uniform(0, 20_000, len(person)) / 3
            for column in US_SURVIVOR_INCOME_ROUTED_COLUMNS
        },
    )


def _halves(frame: Frame) -> tuple[pd.DataFrame, pd.DataFrame]:
    person = frame.table("person").sort_values(support_source_id_column("person"))
    clone = person[support_clone_index_column("person")]
    return person[clone.eq(0)], person[clone.eq(1)]


def test_the_survey_half_gets_each_source_and_nothing_else() -> None:
    before = _finalized()
    record: dict[str, object] = {}
    after = with_us_survivor_income_by_source(before, diagnostics=record)
    old, _ = _halves(before)
    new, _ = _halves(after)
    share = TAXABLE_PENSION_FRACTION
    private = np.array([1_000, *[0] * 7, 9_000, 0, 0, 0], dtype=float)
    public = np.array([0, 2_000, 3_000, 4_000, 5_000, *[0] * 6, 3_000], dtype=float)
    federal = np.array([0, 2_000, *[0] * 9, 3_000], dtype=float)
    estate = np.array([*[0] * 7, 8_000, *[0] * 4], dtype=float)
    for column, added in (
        ("taxable_private_pension_income", private * share),
        ("tax_exempt_private_pension_income", private * (1 - share)),
        ("taxable_public_pension_income", public * share),
        ("tax_exempt_public_pension_income", public * (1 - share)),
        ("taxable_federal_pension_income", federal * share),
        ("estate_income", estate),
    ):
        np.testing.assert_allclose(new[column] - old[column], added, atol=1e-9)
        untouched = added == 0
        assert (
            new.loc[untouched, column].to_numpy().tobytes()
            == old.loc[untouched, column].to_numpy().tobytes()
        ), column
    # Every survivor's dollar is in the file once.
    routed = [
        column
        for column in US_SURVIVOR_INCOME_ROUTED_COLUMNS
        if column != "taxable_federal_pension_income"
    ]
    np.testing.assert_allclose(
        (new[routed] - old[routed]).sum(axis=1) + new["survivor_benefits"],
        _PEOPLE["SRVS_VAL"],
        atol=1e-9,
    )
    others = [c for c in old.columns if c not in US_SURVIVOR_INCOME_ROUTED_COLUMNS]
    pd.testing.assert_frame_equal(new[others], old[others])
    assert record["applied"] is True
    assert record["survey_people"] == len(_PEOPLE)
    assert record["people_with_survivor_income"] == 11
    assert record["sources_below_the_total"] == 1
    assert record["people_added_to"] == {
        "taxable_private_pension_income": 2,
        "tax_exempt_private_pension_income": 2,
        "taxable_public_pension_income": 5,
        "tax_exempt_public_pension_income": 5,
        "taxable_federal_pension_income": 2,
        "estate_income": 1,
    }
    json.dumps(record)


def test_the_tax_file_copies_keep_every_byte() -> None:
    before = _finalized()
    after = with_us_survivor_income_by_source(before, diagnostics={})
    _, old = _halves(before)
    _, new = _halves(after)
    assert list(new.columns) == list(old.columns)
    pd.testing.assert_frame_equal(new, old, check_exact=True)
    for column in US_SURVIVOR_INCOME_ROUTED_COLUMNS:
        assert new[column].to_numpy().tobytes() == old[column].to_numpy().tobytes(), (
            column
        )


def test_the_copies_inherit_both_inputs_from_their_survey_record() -> None:
    survey, copies = _halves(
        with_us_survivor_income_by_source(_finalized(), diagnostics={})
    )
    for column in US_SURVIVOR_AND_ASSISTANCE_INPUTS:
        assert copies[column].tolist() == survey[column].tolist()
        assert (copies[column] > 0).any()


def test_a_frame_from_before_the_columns_passes_as_it_is() -> None:
    older = _older(_finalized())
    record: dict[str, object] = {}
    assert with_us_survivor_income_by_source(older, diagnostics=record) is older
    assert record["applied"] is False


def test_a_missing_line_is_refused() -> None:
    frame = _finalized()
    without = frame.replace_tables(
        person=frame.table("person").drop(columns=["estate_income"])
    )
    with pytest.raises(ValueError, match=r"requires person column\(s\) \['estate"):
        with_us_survivor_income_by_source(without, diagnostics={})


def test_whole_dollar_lines_are_refused_rather_than_truncated() -> None:
    frame = _finalized()
    whole = frame.table("person")["estate_income"].to_numpy().astype(np.int64)
    with pytest.raises(ValueError, match="requires a float estate_income"):
        with_us_survivor_income_by_source(
            frame.with_columns("person", estate_income=whole), diagnostics={}
        )


@pytest.mark.parametrize("column", US_SURVIVOR_INCOME_ROUTED_COLUMNS)
def test_a_blank_line_is_refused_where_it_would_swallow_money(column) -> None:
    frame = _finalized()
    person = frame.table("person")
    after = with_us_survivor_income_by_source(frame, diagnostics={}).table("person")
    gets = (after[column] != person[column]).to_numpy()
    assert 0 < gets.sum() < len(person)

    def blanked(rows: np.ndarray) -> Frame:
        values = np.where(rows, np.nan, person[column])
        return frame.with_columns("person", **{column: values})

    with pytest.raises(ValueError, match=rf"^{column} is blank for {gets.sum()} "):
        with_us_survivor_income_by_source(blanked(gets), diagnostics={})
    # A blank where nothing is added loses nothing, and stays a blank.
    kept = with_us_survivor_income_by_source(blanked(~gets), diagnostics={})
    values = kept.table("person")[column].to_numpy()
    assert np.isnan(values[~gets]).all()
    np.testing.assert_array_equal(values[gets], after[column].to_numpy()[gets])


def test_a_copied_dependents_survivor_pension_is_in_no_line_of_the_copy() -> None:
    """The limit that the module docstring names: a dependent on a copy keeps
    their own survey pension, and no estate income."""

    lines = set(US_SURVIVOR_INCOME_ROUTED_COLUMNS)
    held = puf_support.PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS
    assert lines & held == {
        "taxable_private_pension_income",
        "taxable_public_pension_income",
    }
    assert "estate_income" in puf_support._PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS


# ---------------------------------------------------------------------------
# The release gates, on files from before and after
# ---------------------------------------------------------------------------


class _Engine:
    """The one engine surface the coverage gate reads."""

    def default_values(self, names):
        return dict.fromkeys(names, 0.0)


_MANIFEST = ReleaseInputCoverageManifest(
    reference={"source": "test"},
    columns=tuple(
        ReleaseInputColumn(name, "required")
        for name in (
            *US_SURVIVOR_AND_ASSISTANCE_INPUTS,
            "is_disabled",
            "veterans_benefits",
        )
    ),
    probes=(),
)


def _coverage(frame: Frame):
    return us_release_input_coverage_gate(frame, _Engine(), manifest=_MANIFEST)


def _parity(frame: Frame):
    """The parity check as the release runs it, through its binding. The tool's
    own gate stands in: it grades the two layers alone."""

    reference = load_ecps_parity_reference().nonzero_shares
    layers = US_SURVIVOR_AND_ASSISTANCE_INPUTS
    assert all(reference[layer] > 0 for layer in layers)

    def gate(graded, **given):
        # As the tool's gate: the checked-in register unless it is given gaps.
        known_gaps = given.pop("known_gaps", None)
        assert not given
        if known_gaps is None:
            known_gaps = load_ecps_parity_known_gaps()
        return parity_gate(
            us_nonzero_shares(graded, columns=layers),
            {layer: reference[layer] for layer in layers},
            known_gaps=[gap.variable for gap in known_gaps],
        )

    binding = USCheckBinding(
        US_CHECK_SPECS["us_ecps_parity"], tool={"_ecps_parity_gate": gate}
    )
    return binding.evaluate(EvidenceContext(frame=frame), {})


def _with_a_veteran() -> Frame:
    return _staged(_frame(VET_VAL=np.arange(len(_PEOPLE)) * 100))


def test_both_inputs_are_required_and_no_longer_reviewed_gaps() -> None:
    manifest = load_release_input_coverage_manifest()
    names = set(US_SURVIVOR_AND_ASSISTANCE_INPUTS)
    assert names <= manifest.required_columns
    assert names.isdisjoint(manifest.reviewed_exclusions)
    assert names.isdisjoint(gap.variable for gap in load_ecps_parity_known_gaps())


def test_the_release_gates_pass_a_file_with_both_inputs() -> None:
    frame = _with_a_veteran()
    coverage = _coverage(frame)
    assert coverage.passed, coverage.failures
    assert "built_before" not in coverage.details
    parity = _parity(frame)
    assert parity.passed, parity.failures
    # The register alone, which the gate loads itself.
    assert us_ecps_parity_known_gaps_for(frame) is None


def test_the_release_gates_pass_an_older_file_and_say_what_it_lacks() -> None:
    older = _older(_with_a_veteran())
    coverage = _coverage(older)
    assert coverage.passed, coverage.failures
    assert set(coverage.details["built_before"]) == set(
        US_SURVIVOR_AND_ASSISTANCE_INPUTS
    )
    assert coverage.details["dormant_exclusions"] == sorted(
        US_SURVIVOR_AND_ASSISTANCE_INPUTS
    )
    parity = _parity(older)
    assert parity.passed, parity.failures
    assert set(US_SURVIVOR_AND_ASSISTANCE_INPUTS) <= set(parity.details["exempted"])
    given = us_ecps_parity_known_gaps_for(older)
    register = load_ecps_parity_known_gaps()
    assert given[: len(register)] == register
    gaps = {gap.variable: gap for gap in given[len(register) :]}
    assert set(gaps) == set(US_SURVIVOR_AND_ASSISTANCE_INPUTS)
    for column in US_SURVIVOR_AND_ASSISTANCE_INPUTS:
        assert gaps[column].reason == coverage.details["built_before"][column]
    # Its other gaps are refused as before.
    for lost, refused in (
        ("is_disabled", ["is_disabled"]),
        # Without the stage's own mark the frame is incomplete, not older.
        (
            "veterans_benefits",
            ["financial_assistance", "survivor_benefits", "veterans_benefits"],
        ),
    ):
        without = older.replace_tables(
            person=older.table("person").drop(columns=[lost])
        )
        assert (
            sorted(line.split(":")[0] for line in _coverage(without).failures)
            == refused
        )


@pytest.mark.parametrize("lost", US_SURVIVOR_AND_ASSISTANCE_INPUTS)
def test_the_release_gates_refuse_a_newer_file_that_lost_an_input(lost) -> None:
    frame = _with_a_veteran()
    person = frame.table("person")
    for damaged in (person.drop(columns=[lost]), person.assign(**{lost: 0.0})):
        newer = frame.replace_tables(person=damaged)
        assert [line.split(":")[0] for line in _coverage(newer).failures] == [lost]
        assert [line.split(":")[0] for line in _parity(newer).failures] == [lost]


# ---------------------------------------------------------------------------
# Outside help beside Census's published total
# ---------------------------------------------------------------------------


def _weighted(frame: Frame, weight: float) -> Frame:
    households = len(frame.table("household"))
    return Frame(
        {name: frame.table(name) for name in frame.schema.entities},
        frame.schema,
        {"household": Weights(np.full(households, weight), WeightKind.CALIBRATED)},
    )


@pytest.mark.parametrize("weight", [1.0, 4_000_000.0])
def test_outside_help_is_reported_beside_census_total_and_stops_nothing(weight) -> None:
    """Far under Census's total and far over it, the verdict is the same."""

    frame = _weighted(_with_a_veteran(), weight)
    told = _PEOPLE["FIN_VAL"]
    report = us_financial_assistance_report(frame)
    # PINC-08 for 2024: 3,514 thousand people at a mean of $11,370.
    assert report["published_dollars"] == 3_514_000 * 11_370
    assert report["people"] == (told > 0).sum() * weight
    assert report["dollars"] == pytest.approx(told.sum() * weight)
    assert report["dollars_over_published"] == pytest.approx(
        told.sum() * weight / report["published_dollars"]
    )
    gate = _coverage(frame)
    assert gate.passed, gate.failures
    assert gate.details["reported_only"] == {"financial_assistance": report}
    json.dumps(gate.details)


def test_a_file_without_outside_help_reports_none() -> None:
    older = _older(_with_a_veteran())
    assert us_financial_assistance_report(older) is None
    assert "reported_only" not in _coverage(older).details


def test_no_calibration_target_reads_outside_help() -> None:
    package = files("microcosm.build.us")
    for name in (
        "fiscal_target_references.json",
        "fiscal_target_registers.json",
        "local_target_construction.json",
    ):
        assert "financial_assistance" not in package.joinpath(name).read_text()
