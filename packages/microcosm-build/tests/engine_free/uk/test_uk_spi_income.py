"""Tests split from packages/microcosm-build/tests/test_uk_spi_income.py."""

# ruff: noqa: F403, F405
from dataclasses import replace as _replace

from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime import donor_aging as uk_donor_aging
from microcosm.build.uk_runtime.national_frame import uk_national_frame as _uk_frame
from microcosm.build.uk_runtime.spi_rank_transport import (
    SPIDominantDrawRule,
    cell_fold_ids,
    cross_fit_transport,
    identity_uniforms,
)
from microcosm.build.uk_runtime.spi_support import support_source_id_column
from test_support.microcosm_build.uk_clone_first_frames import GEOGRAPHIC_RADIX
from test_support.microcosm_build.uk_geographic_clones import with_geographic_clones
from test_support.microcosm_build.uk_spi_income import *


def test_spi_disability_refresh_reuses_frs_derivation_for_spi_people() -> None:
    weeks = 52
    person = pd.DataFrame(
        {
            "attendance_allowance_reported": [0.0, 19 * weeks, 0.0],
            "afcs_reported": [0.0, 0.0, 1.0],
        },
        index=[10, 20, 30],
    )
    for column in frs_disability.FRS_DISABILITY_OUTPUT_COLUMNS:
        if column.endswith("_category"):
            person[column] = ["BASE", "STALE", "STALE"]
        else:
            person[column] = [True, False, False]
    spi_people = pd.Series([False, True, True], index=person.index)
    category_rates = frs_disability.UKDWPDisabilityCategoryRates(
        aa_lower=10,
        aa_higher=20,
        dla_sc_lower=10,
        dla_sc_middle=20,
        dla_sc_higher=30,
        dla_m_lower=10,
        dla_m_higher=20,
        pip_m_standard=10,
        pip_m_enhanced=20,
        pip_dl_standard=10,
        pip_dl_enhanced=20,
        instant="2024-01-01",
        source="fixture",
    )
    flag_rates = frs_disability.UKDWPDisabilityFlagRates(
        aa_higher=20,
        dla_sc_higher=30,
        pip_dl_enhanced=20,
        instant="2024-01-01",
        source="fixture",
    )
    output_columns = list(frs_disability.FRS_DISABILITY_OUTPUT_COLUMNS)
    non_spi_before = person.loc[~spi_people, output_columns].copy()
    expected = frs_disability.derive_frs_disability(
        person.loc[spi_people],
        category_rates=category_rates,
        flag_rates=flag_rates,
    )

    result = spi_income._refresh_disability_derived_inputs(
        person,
        spi_people=spi_people,
        category_rates=category_rates,
        flag_rates=flag_rates,
    )

    pd.testing.assert_frame_equal(result.loc[spi_people, output_columns], expected)
    pd.testing.assert_frame_equal(
        result.loc[~spi_people, output_columns], non_spi_before
    )


def test_spi_carer_take_up_refresh_follows_the_refilled_receipt() -> None:
    """The carer flag is re-derived from the refilled receipt on SPI rows only."""

    person = pd.DataFrame(
        {
            "carers_allowance_reported": [0.0, 0.0, 12.0, 5.0],
            # Root-stage flags: row 20 kept its donor's True although the fill
            # zeroed the receipt; row 30 kept a False although the fill gave
            # it one; row 40 is a base row whose stale True must survive.
            "would_claim_carers_allowance": [False, True, False, True],
        },
        index=[10, 20, 30, 40],
    )
    person["would_claim_carers_allowance"] = person[
        "would_claim_carers_allowance"
    ].astype(bool)
    spi_people = pd.Series([False, True, True, False], index=person.index)

    result = spi_income._refresh_carer_take_up_input(person, spi_people=spi_people)

    assert result["would_claim_carers_allowance"].tolist() == [False, False, True, True]
    assert result["would_claim_carers_allowance"].dtype == bool
    # A frame without the flag (an older synthetic manifest) passes through.
    bare = pd.DataFrame({"carers_allowance_reported": [1.0]}, index=[1])
    assert (
        "would_claim_carers_allowance"
        not in spi_income._refresh_carer_take_up_input(
            bare, spi_people=pd.Series([True], index=[1])
        )
    )


def test_spi_carer_link_is_taken_again_from_the_channels_benefits() -> None:
    """A3 (microcosm#1095): the copies' re-imputed disability benefits decide
    their carers' link by frs_disability's rule, outside carers drawn at the
    FRS channel's share; the FRS rows keep their values."""

    from microcosm.build.uk_runtime.frs_spine import (
        FRS_CARE_HELPER_BIT,
        FRS_CARE_OUTSIDE_BIT,
    )

    column = frs_disability.CARER_LINK_COLUMN
    # The carriers the twin hands its copies: the care tab lists each carer,
    # and member 2 or someone outside gets their 35 hours.
    member = (1 << FRS_CARE_HELPER_BIT) | (1 << 2)
    outside = (1 << FRS_CARE_HELPER_BIT) | (1 << FRS_CARE_OUTSIDE_BIT)
    rows = [
        # FRS household 1: the share's only base carer, whose member qualifies,
        # so the survey's share is one.
        (1001, 1, member, 35.0, "NONE", True),
        (1002, 1, 0, 0.0, "STANDARD", False),
        # FRS household 2: a stale value the refresh leaves alone.
        (2001, 2, outside, 35.0, "NONE", False),
        # A copy whose member's re-imputed benefit no longer qualifies.
        (101001, 101, member, 35.0, "NONE", True),
        (101002, 101, 0, 0.0, "NONE", False),
        # A copy's outside carer, drawn at the share of one.
        (102001, 102, outside, 35.0, "NONE", False),
        # A copy whose member's re-imputed benefit now qualifies.
        (103001, 103, member, 35.0, "NONE", False),
        (103002, 103, 0, 0.0, "ENHANCED", False),
        # Care hours and no link in the care tab keep the engine's default.
        (104001, 104, 0, 10.0, "NONE", False),
    ]
    person = pd.DataFrame(
        rows,
        columns=[
            "person_id",
            "person_household_id",
            "frs_care_recipients",
            "care_hours",
            "pip_dl_category",
            column,
        ],
    ).assign(aa_category="NONE", dla_sc_category="NONE", carers_allowance_reported=0.0)
    household = pd.DataFrame(
        {
            "household_id": [1, 2, 101, 102, 103, 104],
            "household_weight": [10.0, 10.0, 1.0, 1.0, 1.0, 1.0],
            "household_source_id": [1, 2, 1, 2, 3, 4],
            # The true source each floor counts (microcosm#931).
            "source_household_id": [1, 2, 1, 2, 3, 4],
        }
    )
    spi_channel = person["person_household_id"].ge(100)

    result, receipt = spi_income._refresh_carer_link(
        person.copy(), household, spi_channel=spi_channel, min_hours=35.0
    )

    by_id = dict(zip(result["person_id"], result[column], strict=True))
    assert by_id == {
        1001: True,
        1002: False,
        2001: False,
        101001: False,
        101002: False,
        102001: True,
        103001: True,
        103002: False,
        104001: True,
    }
    assert result[column].dtype == bool
    # The share rests on one survey household, so the receipt withholds it.
    assert receipt["share"] == "<3"
    assert receipt["changed_support"] == "3-9"
    # The refresh rides the SPI stage's QRF evidence into the HMRC replay
    # report, whose freeze refuses row-data keys such as "records".
    from microcosm.build.uk_runtime.hmrc_replay import _freeze_evidence_mapping

    _freeze_evidence_mapping({"carer_link_refresh": receipt}, label="qrf_evidence")
    # A frame without the link (an older synthetic manifest) passes through.
    bare = person.drop(columns=[column])
    passed, none = spi_income._refresh_carer_link(
        bare, household, spi_channel=spi_channel, min_hours=35.0
    )
    assert none is None
    assert column not in passed


def test_spi_carer_link_share_counts_the_frs_channels_true_sources() -> None:
    """On the clone-first spine the FRS channel holds every geographic clone
    (microcosm#931): the share the copies' outside carers are drawn at rests
    on two survey households here, in four clone households, so the receipt
    withholds it, as it would at one clone. The draw still reads the share."""

    from microcosm.build.uk_runtime.frs_spine import (
        FRS_CARE_HELPER_BIT,
        FRS_CARE_OUTSIDE_BIT,
    )

    column = frs_disability.CARER_LINK_COLUMN
    member = (1 << FRS_CARE_HELPER_BIT) | (1 << 2)
    outside = (1 << FRS_CARE_HELPER_BIT) | (1 << FRS_CARE_OUTSIDE_BIT)
    rows = []
    # Survey households 1 and 2 at two clones: each clone's carer gives the
    # line to member 2, whose daily living component qualifies.
    for clone in (0, 1):
        for survey in (1, 2):
            household = survey + clone * GEOGRAPHIC_RADIX
            shift = clone * GEOGRAPHIC_RADIX
            rows.append((survey * 1000 + 1 + shift, household, member, 35.0, "NONE"))
            rows.append((survey * 1000 + 2 + shift, household, 0, 0.0, "STANDARD"))
    # An SPI copy of survey household 1 whose carer cares outside the home.
    rows.append((101001, 101, outside, 35.0, "NONE"))
    person = pd.DataFrame(
        rows,
        columns=[
            "person_id",
            "person_household_id",
            "frs_care_recipients",
            "care_hours",
            "pip_dl_category",
        ],
    ).assign(
        aa_category="NONE",
        dla_sc_category="NONE",
        carers_allowance_reported=0.0,
        **{column: False},
    )
    household_ids = [1, 2, 1 + GEOGRAPHIC_RADIX, 2 + GEOGRAPHIC_RADIX, 101]
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "household_weight": [1.0] * len(household_ids),
            "household_source_id": [1, 2, 1, 2, 1],
            "source_household_id": [1, 2, 1, 2, 1],
        }
    )
    spi_channel = person["person_household_id"].eq(101)

    result, receipt = spi_income._refresh_carer_link(
        person.copy(), household, spi_channel=spi_channel, min_hours=35.0
    )

    assert receipt["share"] == "<3"
    assert receipt["share_support"] == "<3"
    by_id = dict(zip(result["person_id"], result[column], strict=True))
    assert by_id[101001]


def test_spi_esa_group_returns_to_the_engines_default_on_redrawn_rows() -> None:
    """A redrawn row's ESA comes from another donor, so its group is reset."""

    person = pd.DataFrame(
        {
            # Root-stage answers: rows 20 and 40 reported a group outside the
            # support group; row 40 is a base row whose answer must survive.
            "esa_includes_support_component": [True, False, True, False],
        },
        index=[10, 20, 30, 40],
    )
    spi_people = pd.Series([False, True, True, False], index=person.index)

    result = spi_income._refresh_esa_support_component(person, spi_people=spi_people)

    assert result["esa_includes_support_component"].tolist() == [
        True,
        True,
        True,
        False,
    ]
    assert result["esa_includes_support_component"].dtype == bool
    # A frame without the flag (an older synthetic manifest) passes through.
    bare = pd.DataFrame({"esa_income_reported": [1.0]}, index=[1])
    assert "esa_includes_support_component" not in (
        spi_income._refresh_esa_support_component(
            bare, spi_people=pd.Series([True], index=[1])
        )
    )


def test_a_redrawn_row_with_a_profit_keeps_no_drawn_trading_loss() -> None:
    """Profit and loss never both hold an amount (uk-data#528, microcosm#1095)."""

    person = pd.DataFrame(
        {
            # Row 20: the tape's profit beside a drawn loss, which goes. Row 30:
            # no profit, so its drawn loss stays. Row 40 is a base row whose
            # FRS values are left alone.
            "self_employment_income": [0.0, 900.0, 0.0, 0.0],
            "trading_loss": [0.0, 250.0, 400.0, 600.0],
        },
        index=[10, 20, 30, 40],
    )
    spi_people = pd.Series([False, True, True, False], index=person.index)

    result = spi_income._clear_trading_loss_beside_profit(person, spi_people=spi_people)

    assert result["trading_loss"].tolist() == [0.0, 0.0, 400.0, 600.0]
    assert result["self_employment_income"].tolist() == [0.0, 900.0, 0.0, 0.0]
    # A frame without the column (an older synthetic manifest) passes through.
    bare = pd.DataFrame({"self_employment_income": [1.0]}, index=[1])
    assert "trading_loss" not in spi_income._clear_trading_loss_beside_profit(
        bare, spi_people=pd.Series([True], index=[1])
    )


def test_drawn_owner_manager_inputs_keep_the_root_stages_rules() -> None:
    """The fill draws the flags as 0 or 1; the root stage's rules then hold on
    the redrawn rows, and the FRS rows keep their answers (microcosm#1095)."""

    person = pd.DataFrame(
        {
            # Row 10 (FRS) keeps an inconsistent answer as the root gave it.
            # Row 20 drew an owner in a property business and a trade: the
            # property business wins. Row 30 drew main employment and income
            # without an owner: both go. Row 40 drew an owner in another job.
            "stands_as_sole_owner_or_partner_of_company": [0.0, 1.0, 0.0, 1.0],
            "is_engaged_in_owned_company_trade": [1.0, 0.0, 1.0, 1.0],
            "owned_company_is_main_employment": [1.0, 1.0, 1.0, 0.0],
            "owned_company_carries_on_trade": [1.0, 1.0, 1.0, 1.0],
            "owned_company_carries_on_property_business": [0.0, 1.0, 0.0, 0.0],
            "owned_company_income_share": [5.0, 700.0, 300.0, 50.0],
        },
        index=[10, 20, 30, 40],
    )
    spi_people = pd.Series([False, True, True, True], index=person.index)

    result = spi_income._owner_manager_flags_from_draws(person, spi_people=spi_people)

    assert result["stands_as_sole_owner_or_partner_of_company"].tolist() == [
        False,
        True,
        False,
        True,
    ]
    assert result["is_engaged_in_owned_company_trade"].tolist() == [
        True,
        True,
        False,
        True,
    ]
    assert result["owned_company_is_main_employment"].tolist() == [
        True,
        True,
        False,
        False,
    ]
    assert result["owned_company_carries_on_trade"].tolist() == [
        True,
        False,
        False,
        False,
    ]
    assert result["owned_company_carries_on_property_business"].tolist() == [
        False,
        True,
        False,
        False,
    ]
    assert result["owned_company_income_share"].tolist() == [5.0, 700.0, 0.0, 50.0]
    assert result["stands_as_sole_owner_or_partner_of_company"].dtype == bool
    # The inputs are set together: a frame with only some of them refuses.
    with pytest.raises(ValueError, match="set together"):
        spi_income._owner_manager_flags_from_draws(
            person[["stands_as_sole_owner_or_partner_of_company"]],
            spi_people=spi_people,
        )


def test_spi_uc_gainful_self_employment_follows_the_rows_drawn_incomes() -> None:
    """A drawn row's gainful self-employment takes the root's whole rule."""

    person = pd.DataFrame(
        {
            "employment_status": [
                "FT_EMPLOYED",
                "FT_SELF_EMPLOYED",
                "PT_EMPLOYED",
                "FT_SELF_EMPLOYED",
                "FT_SELF_EMPLOYED",
                "FT_EMPLOYED",
            ],
            # Row 10's drawn profit no longer out-earns its pay. Rows 20 and 40
            # keep a self-employed main job the draw conditioned on, so the
            # main-job route flags them whatever their profit (microcosm#840).
            # Rows 30 and 50 draw a profit above their pay, whatever the
            # status. Row 60 is a base row whose flag stays.
            "self_employment_income": [500.0, 0.0, 9_000.0, 3_000.0, 8_000.0, 0.0],
            "employment_income": [20_000.0, 0.0, 4_000.0, 25_000.0, 1_000.0, 30_000.0],
            "uc_is_in_gainful_self_employment": [True, True, False, True, False, True],
        },
        index=[10, 20, 30, 40, 50, 60],
    )
    spi_people = pd.Series([True, True, True, True, True, False], index=person.index)

    result, receipt = spi_income._refresh_uc_gainful_self_employment(
        person, spi_people=spi_people
    )

    assert result["uc_is_in_gainful_self_employment"].tolist() == [
        False,
        True,
        True,
        True,
        True,
        True,
    ]
    assert result["uc_is_in_gainful_self_employment"].dtype == bool
    assert receipt == {
        "rule": receipt["rule"],
        "rows": 5,
        "flagged_rows": 4,
        "main_job_route_rows": 3,
        "earnings_route_rows": 2,
        "main_job_route_only_rows": 2,
    }
    assert "main job" in receipt["rule"] and "twin's flag" in receipt["rule"]
    bare = pd.DataFrame({"employment_status": ["FT_EMPLOYED"]}, index=[1])
    bare_result, bare_receipt = spi_income._refresh_uc_gainful_self_employment(
        bare, spi_people=pd.Series([True], index=[1])
    )
    assert "uc_is_in_gainful_self_employment" not in bare_result
    assert bare_receipt is None


def test_a_redrawn_row_drops_its_frs_twins_landlord_carrier() -> None:
    """The carrier is the FRS respondent's answer; a redrawn row's letting is its donor's."""

    person = pd.DataFrame(
        {
            "property_income": [0.0, 6_000.0, 0.0],
            "reports_rent_from_other_property": [True, True, True],
        },
        index=[10, 20, 30],
    )
    spi_people = pd.Series([True, True, False], index=person.index)

    result = spi_income._refresh_landlord_carrier(person, spi_people=spi_people)

    # Row 30 is a base row and keeps its answer.
    assert result["reports_rent_from_other_property"].tolist() == [False, False, True]
    assert result["reports_rent_from_other_property"].dtype == bool
    assert result["property_income"].tolist() == [0.0, 6_000.0, 0.0]
    bare = pd.DataFrame({"property_income": [0.0]}, index=[1])
    assert "reports_rent_from_other_property" not in (
        spi_income._refresh_landlord_carrier(
            bare, spi_people=pd.Series([True], index=[1])
        )
    )


def test_spi_uc_start_up_period_holds_only_while_the_row_stays_self_employed() -> None:
    """A redrawn row keeps its donor's start-up period only while self-employed."""

    person = pd.DataFrame(
        {
            "employment_status": [
                "FT_EMPLOYED",
                "FT_SELF_EMPLOYED",
                "FT_EMPLOYED",
                "FT_EMPLOYED",
            ],
            # Row 20 keeps a self-employed status, row 30 keeps imputed
            # self-employment income, row 40 is a base row whose flag stays.
            "self_employment_income": [0.0, 0.0, 800.0, 0.0],
            "uc_is_in_startup_period": [True, True, True, True],
        },
        index=[10, 20, 30, 40],
    )
    spi_people = pd.Series([True, True, True, False], index=person.index)

    result = spi_income._refresh_uc_start_up_period(person, spi_people=spi_people)

    assert result["uc_is_in_startup_period"].tolist() == [False, True, True, True]
    assert result["uc_is_in_startup_period"].dtype == bool
    bare = pd.DataFrame({"employment_status": ["FT_EMPLOYED"]}, index=[1])
    assert "uc_is_in_startup_period" not in spi_income._refresh_uc_start_up_period(
        bare, spi_people=pd.Series([True], index=[1])
    )


def test_a_drawn_rows_annual_income_descriptors_follow_its_drawn_incomes() -> None:
    """Tape income is the tax year's; a twin's spell stays only beside no draw."""

    person = pd.DataFrame(
        {
            # Row 10 drew pay, row 20 drew a record with neither pay nor
            # profit, row 30 drew a profit only, row 40 is an undrawn copy and
            # row 50 a base row; the last two keep their descriptors.
            "employment_income": [30_000.0, 0.0, 0.0, 0.0, 18_000.0],
            "self_employment_income": [0.0, 0.0, 12_000.0, 0.0, 0.0],
            "employment_income_annual_share": [0.5, 1.0, 1.0, 0.5, 0.25],
            "employment_income_other_spells": [4_000.0, 5_000.0, 2_000.0, 6_000.0, 0.0],
            "self_employment_income_annual_share": [1.0, 1.0, 0.5, 1.0, 1.0],
            "self_employment_income_other_spells": [0.0, 1_000.0, 3_000.0, 0.0, 0.0],
            "private_pension_income_annual_share": [1.0, 0.4, 1.0, 0.4, 1.0],
            "contributory_benefits_annual_share": [1.0, 0.6, 1.0, 0.6, 1.0],
        },
        index=[10, 20, 30, 40, 50],
    )
    spi_people = pd.Series([True, True, True, False, False], index=person.index)

    result = spi_income._refresh_annual_income_descriptors(
        person.copy(), spi_people=spi_people
    )

    for column in (
        "employment_income_annual_share",
        "self_employment_income_annual_share",
        "private_pension_income_annual_share",
        "contributory_benefits_annual_share",
    ):
        assert result[column].tolist()[:3] == [1.0, 1.0, 1.0], column
        assert result[column].tolist()[3:] == person[column].tolist()[3:], column
    assert result["employment_income_other_spells"].tolist() == [
        0.0,
        5_000.0,
        2_000.0,
        6_000.0,
        0.0,
    ]
    assert result["self_employment_income_other_spells"].tolist() == [
        0.0,
        1_000.0,
        0.0,
        0.0,
        0.0,
    ]
    assert result["employment_income"].tolist() == person["employment_income"].tolist()
    bare = pd.DataFrame({"employment_income": [0.0]}, index=[1])
    assert list(
        spi_income._refresh_annual_income_descriptors(
            bare, spi_people=pd.Series([True], index=[1])
        ).columns
    ) == ["employment_income"]
    with pytest.raises(ValueError, match="only some annual income descriptors"):
        spi_income._refresh_annual_income_descriptors(
            person.drop(columns="contributory_benefits_annual_share"),
            spi_people=spi_people,
        )


def test_finite_numeric_diagnostic_names_columns_and_counts() -> None:
    frame = pd.DataFrame(
        {
            "good": [1.0, 2.0, 3.0],
            "bad": [np.nan, np.inf, 3.0],
            "also_bad": ["not-numeric", 1.0, 2.0],
        }
    )

    with pytest.raises(ValueError) as error:
        spi_income._require_finite_numeric(frame, label="diagnostic fixture")

    message = str(error.value)
    assert "'bad': 2" in message
    assert "'also_bad': 1" in message
    assert "good" not in message


def test_spi_qrf_fails_closed_on_missing_donor_component(monkeypatch, tmp_path) -> None:
    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path, drop="OTHERINV")
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)

    with pytest.raises(ValueError, match="OTHERINV"):
        impute_uk_spi_income_support(
            support,
            donor_path,
            donor_sample_size=None,
            state_pension_age=66,
            allow_in_sample_reference=True,
        )


def test_spi_donor_preserves_documented_unattributed_sex_code(tmp_path) -> None:
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, delimiter="\t")
    raw.loc[0, "SEX"] = 0

    donor = spi_income._prepare_spi_donor(raw, seed=7)

    assert donor.loc[0, "gender"] == "UNKNOWN"
    assert set(donor["gender"]) == {"UNKNOWN", "MALE", "FEMALE"}


def test_spi_donor_keeps_narrow_pe_employment_and_broad_hmrc_measure(
    tmp_path,
) -> None:
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, delimiter="\t")

    donor = spi_income._prepare_spi_donor(raw, seed=7)
    expected_pe_employment = raw["PAY"] + raw["EPB"] + raw["TAXTERM"]
    np.testing.assert_array_equal(
        donor["employment_income"],
        expected_pe_employment,
    )
    np.testing.assert_array_equal(
        donor[SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN],
        raw["MOTHINC"],
    )
    assert donor[SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN].lt(0.0).any()
    assert donor[SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN].gt(0.0).any()

    derived = spi_income.derive_hmrc_income_auxiliaries(
        donor.assign(tax_free_savings_income=0.0)
    )
    expected_hmrc_employed = (
        (raw["PAY"] + raw["EPB"] - raw["EXPS"]).clip(lower=0.0)
        + raw["INCPBEN"]
        + raw["OSSBEN"]
        + raw["TAXTERM"]
        + raw["UBISJA"]
        + raw["MOTHINC"]
    )
    np.testing.assert_array_equal(
        derived[SPI_HMRC_EMPLOYED_INCOME_COLUMN],
        expected_hmrc_employed,
    )
    np.testing.assert_array_equal(
        derived[HMRC_SPI_ASSESSABLE_INCOME_COLUMN],
        derived[SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN]
        + derived[SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN],
    )


def test_spi_donor_carries_the_profit_before_losses_and_the_losses(tmp_path) -> None:
    """The chain's two last draws (uk-data#528, microcosm#1095)."""

    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, delimiter="\t")

    donor = spi_income._prepare_spi_donor(raw, seed=7)
    profit = donor[spi_income.SPI_PROFIT_BEFORE_LOSSES_DRAW_COLUMN]
    losses = donor[spi_income.SPI_LOSSES_BROUGHT_FORWARD_DRAW_COLUMN]
    np.testing.assert_array_equal(
        profit, (raw["PROFITS"] - raw["CAPALL"]).clip(lower=0.0)
    )
    np.testing.assert_array_equal(losses, raw["LOSSBF"].clip(lower=0.0))
    # The profit after the losses is the profit the chain draws.
    np.testing.assert_array_equal(
        (profit - losses).clip(lower=0.0), donor["self_employment_income"]
    )
    assert list(spi_income.SPI_INCOME_QRF_OUTPUT_COLUMNS[-2:]) == list(
        spi_income.SPI_LOSS_DRAW_COLUMNS
    )


def test_losses_brought_forward_move_out_of_the_profit_into_loss_relief() -> None:
    """The drawn rows' profit becomes the year's profit, its losses brought
    forward go to both loss inputs, and the profit after the relief is the
    one the chain drew (uk-data#528, microcosm#1095)."""

    profit_draw = spi_income.SPI_PROFIT_BEFORE_LOSSES_DRAW_COLUMN
    loss_draw = spi_income.SPI_LOSSES_BROUGHT_FORWARD_DRAW_COLUMN
    person = pd.DataFrame(
        {
            # Row 1: a profit left after its losses; row 2: losses larger than
            # the profit; row 3: no losses; row 4: a base row.
            "self_employment_income": [6_000.0, 0.0, 4_000.0, 500.0],
            profit_draw: [9_000.0, 5_000.0, 4_000.0, 0.0],
            loss_draw: [2_500.0, 8_000.0, 0.0, 0.0],
            "loss_relief": [0.0, 0.0, 0.0, 0.0],
            "ni_class_4_losses_brought_forward": [0.0, 0.0, 0.0, 0.0],
        },
        index=[1, 2, 3, 4],
    )
    spi_people = pd.Series([True, True, True, False], index=person.index)
    net = person["self_employment_income"].copy()

    moved = spi_income._move_losses_brought_forward_to_loss_relief(
        person, spi_people=spi_people
    )

    assert moved["self_employment_income"].tolist() == [
        9_000.0,
        5_000.0,
        4_000.0,
        500.0,
    ]
    # Row 1's whole loss was relieved, so the relief is the gap to the drawn
    # net profit; row 2 keeps its losses, at least the profit.
    assert moved["loss_relief"].tolist() == [3_000.0, 8_000.0, 0.0, 0.0]
    assert moved["ni_class_4_losses_brought_forward"].tolist() == [
        3_000.0,
        8_000.0,
        0.0,
        0.0,
    ]
    np.testing.assert_array_equal(
        (moved["self_employment_income"] - moved["loss_relief"]).clip(lower=0.0), net
    )
    assert not set(spi_income.SPI_LOSS_DRAW_COLUMNS) & set(moved.columns)
    # A frame without the draws (an older synthetic manifest) passes through.
    bare = pd.DataFrame({"self_employment_income": [1.0]}, index=[1])
    assert spi_income._move_losses_brought_forward_to_loss_relief(
        bare, spi_people=pd.Series([True], index=[1])
    ).equals(bare)


def test_hmrc_earned_income_reads_the_profit_after_loss_relief(tmp_path) -> None:
    """TEI and TI are the same before and after the move (microcosm#1095)."""

    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, delimiter="\t")
    donor = spi_income._prepare_spi_donor(raw, seed=7).assign(
        tax_free_savings_income=0.0, loss_relief=0.0
    )
    before = spi_income.derive_hmrc_income_auxiliaries(donor.copy())
    moved = spi_income._move_losses_brought_forward_to_loss_relief(
        donor.copy(), spi_people=pd.Series(True, index=donor.index)
    )
    assert (moved["loss_relief"] > 0).any()
    after = spi_income.derive_hmrc_income_auxiliaries(moved)

    for column in (
        SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN,
        SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN,
        HMRC_SPI_ASSESSABLE_INCOME_COLUMN,
    ):
        np.testing.assert_array_equal(after[column], before[column])


def test_hmrc_employed_income_is_floored_at_zero(tmp_path) -> None:
    """A negative miscellaneous employment leaf can take the employed-income
    identity below zero: the column holds zero there, the earned and assessable
    totals are those of a zero identity, and the helper names that row alone
    (microcosm#931)."""

    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, delimiter="\t")
    donor = spi_income._prepare_spi_donor(raw, seed=7).assign(
        tax_free_savings_income=0.0, loss_relief=0.0
    )
    misc = SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN
    others = [c for c in spi_income.SPI_HMRC_EMPLOYED_INCOME_LEAF_COLUMNS if c != misc]
    first, second = donor.index[0], donor.index[1]
    donor.loc[[first, second], others] = 0.0
    donor.loc[[first, second], misc] = -500.0
    donor.loc[second, SPI_HMRC_PAY_COLUMN] = 1_000.0

    floored = spi_income.hmrc_employed_income_floored(donor)
    derived = spi_income.derive_hmrc_income_auxiliaries(donor)
    zero_identity = donor.copy()
    zero_identity.loc[first, misc] = 0.0
    reference = spi_income.derive_hmrc_income_auxiliaries(zero_identity)

    assert floored[0] and not floored[1]
    assert derived.loc[second, SPI_HMRC_EMPLOYED_INCOME_COLUMN] == 500.0
    assert (derived[SPI_HMRC_EMPLOYED_INCOME_COLUMN] >= 0.0).all()
    for column in (
        SPI_HMRC_EMPLOYED_INCOME_COLUMN,
        SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN,
        HMRC_SPI_ASSESSABLE_INCOME_COLUMN,
    ):
        assert derived.loc[first, column] == reference.loc[first, column]


def test_spi_donor_rejects_leaf_reconciliation_drift(tmp_path) -> None:
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, delimiter="\t")
    # Preserve the published TI = TEI + TII identity while breaking Annex A's
    # source-leaf formula, proving the two source diagnostics are independent.
    raw["TEI"] += 1_000.0
    raw["TI"] += 1_000.0

    with pytest.raises(ValueError, match="source-leaf reconciliation"):
        spi_income._prepare_spi_donor(raw, seed=7)


def test_spi_donor_accepts_a_composite_within_its_clipped_term_slack(
    tmp_path,
) -> None:
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, delimiter="\t")
    # Record 0 as a composite whose averaged EXPS is 1,000: averaged after the
    # floor, its published TEI and TI may stand up to min(PAY + EPB, EXPS) =
    # 1,000 above the formulas on its averaged leaves (microcosm#1879).
    raw.loc[0, "AGERANGE"] = -1
    raw.loc[0, "EXPS"] = 1_000.0
    spi_income._prepare_spi_donor(raw, seed=7)
    # Not further above them than the slack and the £15 rounding envelope,
    over = raw.copy()
    over.loc[0, ["TEI", "TI"]] += 20.0
    with pytest.raises(ValueError, match="composite TEI"):
        spi_income._prepare_spi_donor(over, seed=7)
    # never below them by more than the rounding envelope,
    under = raw.copy()
    under.loc[0, "EXPS"] = 0.0
    under.loc[0, ["TEI", "TI"]] -= 20.0
    with pytest.raises(ValueError, match="composite TEI"):
        spi_income._prepare_spi_donor(under, seed=7)
    # and an ordinary record carries no slack.
    ordinary = raw.copy()
    ordinary.loc[0, "AGERANGE"] = 2
    with pytest.raises(ValueError, match="ordinary TEI"):
        spi_income._prepare_spi_donor(ordinary, seed=7)


_SPI_SOURCE_LEAVES = (
    "PAY",
    "EPB",
    "EXPS",
    "INCPBEN",
    "OSSBEN",
    "TAXTERM",
    "UBISJA",
    "OTHERINC",
    "SRP",
    "PENSION",
    "PROFITS",
    "CAPALL",
    "LOSSBF",
    "OTHERINV",
    "DIVIDENDS",
    "INCPROP",
    "INCBBS",
)
_SPI_AMOUNT = st.one_of(
    st.just(0.0), st.floats(min_value=0.0, max_value=250_000.0, allow_nan=False)
)
#: Annex A documents a negative CAPALL as a net balancing charge, and PROFITS
#: from zero; both trade leaves are drawn signed, for the general case.
_SPI_SIGNED_AMOUNT = st.one_of(
    _SPI_AMOUNT, st.floats(min_value=-50_000.0, max_value=0.0, allow_nan=False)
)


def _spi_member(**leaves: float) -> dict[str, float]:
    return {**dict.fromkeys((*_SPI_SOURCE_LEAVES, "MOTHINC"), 0.0), **leaves}


@settings(max_examples=200, deadline=None)
@given(
    members=st.lists(
        st.fixed_dictionaries(
            {
                **{leaf: _SPI_AMOUNT for leaf in _SPI_SOURCE_LEAVES},
                "PROFITS": _SPI_SIGNED_AMOUNT,
                "CAPALL": _SPI_SIGNED_AMOUNT,
                "MOTHINC": st.floats(min_value=-5_000.0, max_value=5_000.0),
            }
        ),
        min_size=2,
        max_size=12,
    )
)
# The microcosm#2018 review's case: a member's net balancing charge carries
# the gap past the slack the averaged leaves give, and the check refuses.
@example(
    members=[
        _spi_member(PROFITS=10_000.0, CAPALL=-5_000.0),
        _spi_member(CAPALL=20_000.0),
    ]
)
def test_a_composite_of_exact_records_reconciles_within_its_clipped_term_slack(
    members,
) -> None:
    # SN 9638 Annex B: a composite record averages the records it stands for,
    # each exact against Annex A's formulas. max(0, x) does not commute with
    # the average, so the composite's TEI and TI exceed the formulas on its
    # averaged leaves, never fall short of them, by at most the slack its own
    # leaves give where every trade leaf is non-negative (microcosm#1879). A
    # member's net balancing charge or loss can carry the gap past the slack;
    # the check then refuses the tape, never accepts it.
    composite = (
        _with_exact_spi_totals(pd.DataFrame(members)).mean().to_frame().T
    ).assign(AGERANGE=-1)
    formula = _with_exact_spi_totals(composite)
    slack = float(spi_income._spi_composite_clipped_term_slack(composite)[0])
    gap = float(composite.loc[0, "TEI"] - formula.loc[0, "TEI"])
    assert gap >= -1e-6
    if all(min(member["PROFITS"], member["CAPALL"]) >= 0.0 for member in members):
        assert gap <= slack + 1e-6
    assert composite.loc[0, "TI"] - formula.loc[0, "TI"] == pytest.approx(gap, abs=1e-6)
    assert composite.loc[0, "TII"] == pytest.approx(formula.loc[0, "TII"], abs=1e-6)
    tolerance = spi_income.SPI_SOURCE_LEAF_RECONCILIATION_ABS_TOLERANCE_GBP[
        "composite"
    ]["TEI"]
    if gap > slack + tolerance + 1e-6:
        with pytest.raises(ValueError, match="composite TEI"):
            spi_income._validate_spi_source_leaf_reconciliation(composite)
    elif gap < slack + tolerance - 1e-6:
        spi_income._validate_spi_source_leaf_reconciliation(composite)
    for shift in (slack + tolerance + 1.0, -tolerance - 1.0):
        moved = composite.copy()
        moved["TEI"] = formula["TEI"] + shift
        moved["TI"] = moved["TEI"] + moved["TII"]
        with pytest.raises(ValueError, match="composite TEI"):
            spi_income._validate_spi_source_leaf_reconciliation(moved)
    # The same leaves on an ordinary record carry no slack.
    ordinary = composite.assign(AGERANGE=1)
    if gap > tolerance + 1e-6:
        with pytest.raises(ValueError, match="ordinary TEI"):
            spi_income._validate_spi_source_leaf_reconciliation(ordinary)
    elif gap < tolerance - 1e-6:
        spi_income._validate_spi_source_leaf_reconciliation(ordinary)


@pytest.mark.skipif(
    not _PINNED_SPI_DONOR_PATH.is_file(),
    reason="licensed pinned SPI donor is not staged locally",
)
def test_real_pinned_spi_donor_reconciles_documented_source_leaves() -> None:
    spi_income._verify_spi_donor_identity(_PINNED_SPI_DONOR_PATH)
    raw = spi_income.read_spi_donor_tape(_PINNED_SPI_DONOR_PATH)

    donor = spi_income._prepare_spi_donor(raw, seed=42)

    assert len(donor) == 1_039_943


def test_the_tape_reader_takes_the_documented_names_in_any_case(tmp_path) -> None:
    # The 2023-24 tape's header is lower case and the 2022-23 tape's upper
    # case (microcosm#1879); every reader of the tape takes the documented
    # names, in upper case, from read_spi_donor_tape.
    path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(path)
    upper = pd.read_csv(path, sep="\t")
    lower = upper.rename(columns=lambda name: f" {name.lower()}")
    lower.to_csv(path, sep="\t", index=False)
    pd.testing.assert_frame_equal(spi_income.read_spi_donor_tape(path), upper)
    # Two names that differ only in case or spacing are refused, not merged.
    lower.insert(0, "Sex", lower[" sex"])
    lower.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="differ only in case or spacing"):
        spi_income.read_spi_donor_tape(path)


def test_spi_donor_rejects_undocumented_sex_code(tmp_path) -> None:
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, delimiter="\t")
    raw.loc[0, "SEX"] = 3

    with pytest.raises(ValueError, match="documented codes 0/1/2"):
        spi_income._prepare_spi_donor(raw, seed=7)


def test_spi_donor_carries_restricted_finance_costs_with_their_relief(
    tmp_path,
) -> None:
    """microcosm#1106: LLIR_RESTRICT_AMT_TOT becomes the property_finance_costs
    leaf, and the donor is refused unless TAX_CRED carries 20% relief on it."""

    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, delimiter="\t")

    donor = spi_income._prepare_spi_donor(raw, seed=7)

    assert donor["property_finance_costs"].tolist() == [0.0, 0.0, 200.0, 300.0]
    check = donor.attrs["property_finance_costs"]
    assert check["rows_with_restricted_costs"] == 2
    assert check["weighted_restricted_costs_gbp"] == pytest.approx(
        3.0 * 200.0 + 4.0 * 300.0
    )
    assert check["median_relief_ratio"] == pytest.approx(0.2)
    # The leaf is drawn after every income leaf, so it conditions on them all
    # and moves no earlier draw; only the two loss draws, which the stage
    # drops, come after it (microcosm#1095).
    assert spi_income.SPI_INCOME_QRF_OUTPUT_COLUMNS[-3] == "property_finance_costs"
    assert spi_income.SPI_INCOME_QRF_OUTPUT_COLUMNS[-2:] == (
        spi_income.SPI_LOSS_DRAW_COLUMNS
    )

    wrong = raw.copy()
    wrong["TAX_CRED"] = wrong["LLIR_RESTRICT_AMT_TOT"] * 0.4
    with pytest.raises(ValueError, match="20% finance-cost relief"):
        spi_income._prepare_spi_donor(wrong, seed=7)
    negative = raw.copy()
    negative.loc[0, "LLIR_RESTRICT_AMT_TOT"] = -1.0
    with pytest.raises(ValueError, match="negative costs"):
        spi_income._prepare_spi_donor(negative, seed=7)
    none = raw.copy()
    none[["LLIR_RESTRICT_AMT_TOT", "TAX_CRED"]] = 0.0
    assert (
        spi_income._prepare_spi_donor(none, seed=7).attrs["property_finance_costs"][
            "median_relief_ratio"
        ]
        is None
    )


def test_spi_qrf_fails_closed_on_unreviewed_stage2_gap(monkeypatch, tmp_path) -> None:
    support = _dead_support(drop_stage2="universal_credit_reported")
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)

    with pytest.raises(ValueError, match="universal_credit_reported"):
        impute_uk_spi_income_support(
            support,
            donor_path,
            donor_sample_size=None,
            state_pension_age=66,
            allow_in_sample_reference=True,
        )


def test_spi_qrf_fails_closed_on_missing_retained_frs_hmrc_leaf(
    monkeypatch,
    tmp_path,
) -> None:
    missing = FRS_HMRC_OSSBEN_IDENTIFIABLE_SUBSET_COLUMN
    support = _dead_support(drop_hmrc_leaf=missing)
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)

    with pytest.raises(ValueError, match=missing):
        impute_uk_spi_income_support(
            support,
            donor_path,
            donor_sample_size=None,
            state_pension_age=66,
            allow_in_sample_reference=True,
        )


@pytest.mark.parametrize(
    "unavailable_full_concept",
    spi_income.FRS_HMRC_UNAVAILABLE_FULL_CONCEPT_COLUMNS,
)
def test_spi_qrf_forbids_source_absent_full_concepts_on_frs(
    monkeypatch,
    tmp_path,
    unavailable_full_concept,
) -> None:
    support = _dead_support()
    person = support.person.copy()
    person[unavailable_full_concept] = 0.0
    support = replace(support, person=person)
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)

    with pytest.raises(ValueError, match=unavailable_full_concept):
        impute_uk_spi_income_support(
            support,
            donor_path,
            donor_sample_size=None,
            state_pension_age=66,
            allow_in_sample_reference=True,
        )


def test_spi_qrf_requires_current_donor_filename(tmp_path) -> None:
    support = _dead_support()
    donor_path = tmp_path / "put2021uk.tab"
    _write_donor(donor_path)

    with pytest.raises(ValueError, match=SPI_DONOR_FILENAME):
        impute_uk_spi_income_support(
            support, donor_path, allow_in_sample_reference=True
        )


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing_variable", "Missing SPI uprating variable"),
        ("missing_index", "Unsupported SPI uprating index"),
        ("blank_index", "Unsupported SPI uprating index"),
        ("callable_index", "Unsupported SPI uprating index"),
        ("missing_parameter", "Missing SPI uprating parameter"),
        ("nonpositive_index", "SPI uprating index must be positive"),
        ("nonfinite_index", "SPI uprating index must be positive"),
    ],
)
def test_declared_spi_uprating_mapping_cannot_silently_become_nominal(
    monkeypatch, defect, message
) -> None:
    variables = {
        name: SimpleNamespace(uprating="index")
        for name in spi_income.SPI_INCOME_UPRATING_VARIABLES.values()
        if name is not None
    }
    variable = "self_employment_income"
    if defect == "missing_variable":
        del variables[variable]
    elif defect == "missing_index":
        variables[variable] = SimpleNamespace()
    elif defect == "blank_index":
        variables[variable].uprating = ""
    elif defect == "callable_index":
        variables[variable].uprating = lambda _: 1.0

    def parameters(period):
        if defect == "missing_parameter":
            return SimpleNamespace()
        value = 100.0 if period.startswith("2022") else 120.0
        if defect == "nonpositive_index":
            value = 0.0
        elif defect == "nonfinite_index":
            value = np.nan
        return SimpleNamespace(index=value)

    system = SimpleNamespace(variables=variables, parameters=parameters)
    # The factors read the engine through the UK donor-aging reader.
    monkeypatch.setattr(
        uk_donor_aging,
        "engine_indices",
        lambda: uk_donor_aging.engine_indices_from(system),
    )

    # Bypass memoization so one runtime's cached factors cannot conceal a
    # changed or incomplete installed-engine contract.
    with pytest.raises(ValueError, match=message):
        spi_income._spi_income_uprating_factors.__wrapped__(2024)


def test_person_bridge_matches_the_tape_formulas() -> None:
    person = pd.DataFrame(
        {
            "age": [30.0, 70.0, 45.0, 50.0],
            "employment_income": [20_000.0, 0.0, 0.0, 3_000.0],
            "self_employment_income": [0.0, 0.0, 0.0, 9_000.0],
            "private_pension_income": [0.0, 4_000.0, 0.0, 0.0],
            "state_pension_reported": [0.0, 9_000.0, 0.0, 0.0],
            "employment_status": [
                "FT_EMPLOYED",
                "RETIRED",
                "PT_SELF_EMPLOYED",
                "FT_SELF_EMPLOYED",
            ],
        }
    )
    bridge = spi_income._person_bridge(person, state_pension_age=66)
    assert bridge["main_source"].tolist() == ["pay", "pension", "other", "trade"]
    assert bridge["has_pay"].tolist() == [1.0, 0.0, 0.0, 1.0]
    # A self-employed main job at a loss still files trade pages.
    assert bridge["has_trade"].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert bridge["at_or_over_spa"].tolist() == [0.0, 1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="missing column"):
        spi_income._person_bridge(
            person.drop(columns=["employment_status"]), state_pension_age=66
        )


def test_taxable_income_mask_applies_the_no_record_rule() -> None:
    columns = {
        "age": 40.0,
        "employment_income": 0.0,
        "self_employment_income": 0.0,
        "private_pension_income": 0.0,
        "state_pension_reported": 0.0,
        "employment_status": "UNEMPLOYED",
        "savings_interest_income": 0.0,
        "individual_savings_account_interest_income": 0.0,
        "dividend_income": 0.0,
        "property_income": 0.0,
        "miscellaneous_income": 0.0,
    }
    rows = [
        dict(columns),  # nothing at all
        # ISA interest is not taxable: 900 outside ISAs stays under the floor
        # (microcosm#1360).
        {
            **columns,
            "savings_interest_income": 900.0,
            "individual_savings_account_interest_income": 600.0,
        },
        {**columns, "dividend_income": 1_200.0},
        {**columns, "employment_status": "FT_SELF_EMPLOYED"},
        {**columns, "state_pension_reported": 10.0},
        {**columns, "property_income": 600.0, "miscellaneous_income": 500.0},
    ]
    mask = spi_income._taxable_income_mask(pd.DataFrame(rows))
    assert mask.tolist() == [False, False, True, True, True, True]


def test_stage_refuses_in_sample_reference_unless_allowed(
    monkeypatch, tmp_path
) -> None:
    """A full build never holds too few predictor cells to cross-fit the
    reference; when the fold draw yields one fold, the stage refuses unless a
    sampled rung or a synthetic fixture says it may locate in-sample."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)
    monkeypatch.setattr(
        spi_income,
        "cell_fold_ids",
        lambda predictors, *, folds, seed, used=None: (
            np.zeros(len(predictors), dtype=np.int64),
            1,
        ),
    )
    with pytest.raises(ValueError, match="allowed only on a sampled rung"):
        impute_uk_spi_income_support(
            support,
            donor_path,
            seed=9,
            n_estimators=3,
            donor_sample_size=None,
            state_pension_age=66,
        )


def test_stage_requires_the_identity_key(monkeypatch, tmp_path) -> None:
    support = _dead_support()
    person = support.person.drop(columns=["person_source_id"])
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)
    with pytest.raises(ValueError, match="person_source_id"):
        impute_uk_spi_income_support(
            replace(support, person=person),
            donor_path,
            seed=9,
            n_estimators=3,
            donor_sample_size=None,
            state_pension_age=66,
            allow_in_sample_reference=True,
        )


def test_spi_donor_refuses_undocumented_bridge_codes(tmp_path) -> None:
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, sep="\t")
    for column, bad in (("MAINSRCE", 7), ("SEINC_NUM", 2), ("SPA", 3)):
        drifted = raw.copy()
        drifted.loc[0, column] = bad
        with pytest.raises(ValueError, match=f"{column} has undocumented code"):
            spi_income.prepare_spi_donor_table(drifted, seed=1)
    fractional = raw.copy()
    fractional["SPA"] = fractional["SPA"].astype(float)
    fractional.loc[0, "SPA"] = 0.5
    with pytest.raises(ValueError, match="integer codes"):
        spi_income.prepare_spi_donor_table(fractional, seed=1)


def test_spi_donor_bridge_is_validated_against_the_published_codes(tmp_path) -> None:
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, sep="\t")
    donor = spi_income.prepare_spi_donor_table(raw, seed=1)
    assert donor["main_source"].tolist() == ["pay"] * 4
    assert donor["has_pay"].tolist() == [1.0] * 4
    assert donor["has_trade"].tolist() == [1.0] * 4
    assert donor["at_or_over_spa"].tolist() == [0.0, 0.0, 1.0, 1.0]
    receipt = donor.attrs["bridge"]
    assert receipt["main_source"]["weighted_agreement"] == 1.0
    assert (
        receipt["main_source"]["by_published_code"]["main source pay"]["agreement"]
        == 1.0
    )
    assert receipt["has_pay"]["pay_share_among_main_source_pay"] == 1.0
    assert receipt["has_trade"]["seinc_num_share_among_positive_profits"] == 1.0
    assert receipt["has_trade"]["positive_profits_share_among_seinc_num"] == 1.0
    assert receipt["at_or_over_spa"]["srp_share_among_spa"] == 1.0
    assert receipt["at_or_over_spa"]["spa_share_among_srp"] == 1.0
    assert receipt["composite_weighted_share"] == 0.0
    # The indicator codes, not the leaves, set has_trade and at_or_over_spa on
    # a coded record: a record that files no trade pages with a profit, and a
    # State Pension recipient under State Pension age, follow their codes,
    # and the receipt reports both directions of each code against its leaf.
    coded = raw.copy()
    coded.loc[0, "SEINC_NUM"] = 0
    # Record 1's trade (PROFITS 2,000 less CAPALL 100) leaves its totals too.
    coded.loc[1, ["PROFITS", "CAPALL", "LOSSBF"]] = [0.0, 0.0, 0.0]
    coded.loc[1, ["TEI", "TI"]] = coded.loc[1, ["TEI", "TI"]] - 1_900.0
    coded.loc[2, "SPA"] = 0
    prepared = spi_income.prepare_spi_donor_table(coded, seed=1)
    # Record 0 has a profit but no pages: not a trade. Record 1 files the
    # pages with no profit: a trade, and the reverse share drops below one.
    assert prepared.loc[0, "has_trade"] == 0.0 and prepared.loc[1, "has_trade"] == 1.0
    assert prepared.loc[2, "at_or_over_spa"] == 0.0
    assert prepared.loc[3, "at_or_over_spa"] == 1.0
    bridge = prepared.attrs["bridge"]
    assert bridge["has_trade"]["seinc_num_share_among_positive_profits"] < 1.0
    assert 0.0 < bridge["has_trade"]["positive_profits_share_among_seinc_num"] < 1.0
    assert bridge["at_or_over_spa"]["spa_share_among_srp"] < 1.0
    assert bridge["at_or_over_spa"]["srp_share_among_spa"] == 1.0
    # Composites carry no code and follow their leaves.
    composite = raw.copy()
    composite.loc[3, ["AGERANGE", "MAINSRCE", "SEINC_NUM", "SPA"]] = [-1, -1, -1, -1]
    prepared = spi_income.prepare_spi_donor_table(composite, seed=1)
    assert prepared.loc[3, ["has_trade", "at_or_over_spa"]].tolist() == [1.0, 1.0]
    assert prepared.attrs["bridge"]["composite_weighted_share"] == 0.4
    # A tape whose published code the leaves no longer translate is refused.
    disagreeing = raw.copy()
    disagreeing["MAINSRCE"] = 2
    with pytest.raises(ValueError, match="no longer translates"):
        spi_income.prepare_spi_donor_table(disagreeing, seed=1)


def test_state_pension_led_records_coded_other_are_reported_not_validated(
    tmp_path,
) -> None:
    # HMRC's MAINSRCE counts the State Pension as pension only beside a
    # private pension, so a record whose largest source is the State Pension
    # alone is coded other, where the bridge, as the FRS twin, counts it as
    # pension. Such records are reported with their published codes and
    # excused from the agreement (microcosm#1879).
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    raw = pd.read_csv(donor_path, sep="\t")
    led = raw.copy()
    led.loc[3, ["PAY", "EPB", "EXPS", "PENSION", "PROFITS", "CAPALL", "LOSSBF"]] = 0.0
    led.loc[3, "SRP"] = 10_000.0
    led.loc[3, ["MAINSRCE", "SEINC_NUM"]] = [5, 0]
    led = _with_exact_spi_totals(led)
    prepared = spi_income.prepare_spi_donor_table(led, seed=1)
    assert prepared.loc[3, "main_source"] == "pension"
    main_source = prepared.attrs["bridge"]["main_source"]
    # Records 0 to 2 carry 6 of the 10 weight, all of it agreeing.
    assert main_source["weighted_agreement"] == 1.0
    assert main_source["by_published_code"]["main source other"]["agreement"] is None
    state_pension_led = main_source["state_pension_led"]
    assert state_pension_led["excused_when_published_as"] == "other"
    assert state_pension_led["classified_weighted_share"] == pytest.approx(0.4)
    assert state_pension_led["excused_weighted_share"] == pytest.approx(0.4)
    assert state_pension_led["published_code_shares"] == {
        "main source pay": 0.0,
        "main source other": 1.0,
    }
    # Beside a private pension the record is validated, and disagrees.
    private = led.copy()
    private.loc[3, "PENSION"] = 100.0
    private = _with_exact_spi_totals(private)
    with pytest.raises(ValueError, match="no longer translates"):
        spi_income.prepare_spi_donor_table(private, seed=1)


#: The microcosm#2018 review's made-up tapes: 60 percent of the weight
#: State-Pension-led, which HMRC codes pay (a mismatch the check must refuse)
#: or other (what its rule for the State Pension gives those records).
_STATE_PENSION_LED_TAPES = {
    code: [
        {"FACT": 40.0, "MAINSRCE": 1, "main_source": "pay", "pension": 0.0},
        {"FACT": 60.0, "MAINSRCE": code, "main_source": "pension", "pension": 0.0},
    ]
    for code in (1, 5)
}


@settings(max_examples=200, deadline=None)
@given(
    records=st.lists(
        st.fixed_dictionaries(
            {
                "FACT": st.floats(min_value=0.5, max_value=100.0),
                "MAINSRCE": st.sampled_from(tuple(spi_income.SPI_MAINSRCE_CODES)),
                "main_source": st.sampled_from(spi_income.SPI_MAIN_SOURCE_LEVELS),
                "pension": st.sampled_from((0.0, 100.0)),
            }
        ),
        min_size=1,
        max_size=12,
    )
)
@example(records=_STATE_PENSION_LED_TAPES[1])
@example(records=_STATE_PENSION_LED_TAPES[5])
def test_the_bridge_excuses_only_the_state_pension_led_records_coded_other(
    records,
) -> None:
    # The leaf-defined main source must match MAINSRCE on 0.95 of the
    # classified weight, less the State-Pension-led records (pension, no
    # private pension) that HMRC codes other, as its rule for the State
    # Pension gives them; those it codes otherwise stay in (microcosm#1879).
    tape = pd.DataFrame(records)
    numeric = tape[["FACT", "MAINSRCE"]].assign(
        PAY=0.0, PROFITS=0.0, SEINC_NUM=0, SRP=0.0, SPA=0
    )
    donor = tape[["main_source"]].assign(private_pension_income=tape["pension"])
    weight = tape["FACT"].to_numpy()
    published = tape["MAINSRCE"].map(spi_income.SPI_MAINSRCE_CODES).to_numpy()
    classified = published != "composite"
    led = (tape["main_source"].eq("pension") & tape["pension"].le(0.0)).to_numpy()
    excused = classified & led & (published == "other")
    checked = classified & ~excused
    agree = checked & (tape["main_source"].to_numpy() == published)
    expected = weight[agree].sum() / weight[checked].sum() if checked.any() else None
    floor = spi_income.SPI_MAIN_SOURCE_MINIMUM_AGREEMENT
    if expected is not None and expected < floor - 1e-9:
        with pytest.raises(ValueError, match="no longer translates"):
            spi_income._spi_bridge_receipt(numeric, donor)
        return
    if expected is not None and expected < floor + 1e-9:
        return
    main_source = spi_income._spi_bridge_receipt(numeric, donor)["main_source"]
    if expected is None:
        assert main_source["weighted_agreement"] is None
    else:
        assert main_source["weighted_agreement"] == pytest.approx(expected)
    if classified.any():
        state_pension_led = main_source["state_pension_led"]
        total = weight[classified].sum()
        assert state_pension_led["classified_weighted_share"] == pytest.approx(
            weight[classified & led].sum() / total
        )
        assert state_pension_led["excused_weighted_share"] == pytest.approx(
            weight[excused].sum() / total
        )


class _Tape:
    def __init__(self, classes: dict[str, tuple[int, ...]]) -> None:
        self._classes = classes

    def sign_classes(self, target: str) -> tuple[int, ...]:
        return self._classes.get(target, (0, 1))


def test_sign_class_mismatches_name_the_located_targets_only() -> None:
    """A reference whose gate orders other classes than the tape's is a
    mismatch on a located target; an identity or degenerate target (no
    reference classes) is not."""
    receipt = {
        "targets": {
            target: {"reference_classes": [0, 1]}
            for target in spi_income.SPI_INCOME_QRF_OUTPUT_COLUMNS
        }
    }
    receipt["targets"]["private_pension_income"]["reference_classes"] = [1]
    receipt["targets"]["hmrc_spi_incapacity_benefit_income"]["reference_classes"] = None
    tape = _Tape({"hmrc_spi_incapacity_benefit_income": (0,)})
    assert spi_income._sign_class_mismatches(receipt, tape) == {
        "private_pension_income": {"reference": [1], "tape": [0, 1]}
    }
    receipt["targets"]["private_pension_income"]["reference_classes"] = [0, 1]
    assert spi_income._sign_class_mismatches(receipt, tape) == {}


def test_stage_refuses_a_sign_class_mismatch_unless_sampled(
    monkeypatch, tmp_path
) -> None:
    """A full build refuses a located target whose reference sign classes
    differ from the tape forest's; a sampled rung or a synthetic fixture
    records the mismatch in the transport receipt instead."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)
    mismatch = {"private_pension_income": {"reference": [1], "tape": [0, 1]}}
    monkeypatch.setattr(
        spi_income, "_sign_class_mismatches", lambda receipt, tape: mismatch
    )
    # The synthetic support cannot cross-fit (too few cells); let the transport
    # locate in-sample either way so the sign-class check is what decides.
    real_cross_fit = spi_income.cross_fit_transport
    monkeypatch.setattr(
        spi_income,
        "cross_fit_transport",
        lambda *args, **kwargs: real_cross_fit(
            *args, **{**kwargs, "allow_in_sample": True}
        ),
    )
    options = dict(seed=9, n_estimators=3, donor_sample_size=None, state_pension_age=66)
    with pytest.raises(ValueError, match="sign classes differ from the tape forest's"):
        impute_uk_spi_income_support(
            support, donor_path, allow_in_sample_reference=False, **options
        )
    # The sampled path reaches the stage-1 draw (the disability refresh then
    # needs the engine on this synthetic frame), with the mismatch receipted.
    seen: dict[str, object] = {}
    original = _FakeFittedQRF.predict_from_uniforms

    def predict_from_uniforms(self, predictors, *, quantiles, sign_uniforms):
        seen["reached"] = True
        return original(
            self, predictors, quantiles=quantiles, sign_uniforms=sign_uniforms
        )

    monkeypatch.setattr(_FakeFittedQRF, "predict_from_uniforms", predict_from_uniforms)
    try:
        result = impute_uk_spi_income_support(
            support, donor_path, allow_in_sample_reference=True, **options
        )
    except ImportError:
        result = None
    assert seen.get("reached") is True
    if result is not None:
        assert result.stage1_transport["sign_class_mismatches"] == mismatch


_PAY_FLOOR_2024_25 = spi_income.SPIEmploymentPayFloor(
    age_thresholds=(0.0, 18.0, 21.0, 23.0, 25.0),
    hourly_rates=(6.40, 8.60, 11.44, 11.44, 11.44),
    weeks_in_year=52.0,
    instant="2024-04-30",
    source="fixture",
)


def _pay_floor_frames(
    rows: list[dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """One person per household; ``source`` names its source household.

    ``twin_pay`` is a drawn row's FRS twin's employment income before the
    draw (well paid unless given), and an FRS row (``drawn`` false) is the
    floor's reference for the hourly-pay check.
    """

    person = pd.DataFrame(
        {
            "person_household_id": np.arange(1, len(rows) + 1),
            "age": [row["age"] for row in rows],
            "employment_status": [row.get("status", "FT_EMPLOYED") for row in rows],
            # The spine annualises usual weekly hours at 52 (uk-data#531).
            "hours_worked": [row["weekly_hours"] * 52.0 for row in rows],
            SPI_HMRC_PAY_COLUMN: [row["pay"] for row in rows],
            "self_employment_income": [row.get("trade", 0.0) for row in rows],
        },
        index=np.arange(10, 10 + len(rows)),
    )
    household = pd.DataFrame(
        {
            "household_id": np.arange(1, len(rows) + 1),
            "household_source_id": [row.get("source", i) for i, row in enumerate(rows)],
            "source_household_id": [row.get("source", i) for i, row in enumerate(rows)],
        }
    )
    rows_mask = pd.Series([row.get("drawn", True) for row in rows], index=person.index)
    weights = pd.Series(
        [float(row.get("weight", 100.0)) for row in rows], index=person.index
    )
    twin_pay = pd.Series(
        [float(row.get("twin_pay", 60_000.0)) for row in rows], index=person.index
    )[rows_mask]
    return person, household, rows_mask, weights, twin_pay


def _floor(person, household, rows, weights, twin_pay):
    return spi_income._floor_employment_pay_at_minimum_wage(
        person,
        rows=rows,
        floor=_PAY_FLOOR_2024_25,
        household=household,
        person_weights=weights,
        twin_pay=twin_pay,
        reference_rows=~rows,
    )


def test_spi_pay_floor_rate_follows_the_age_bands() -> None:
    rates = _PAY_FLOOR_2024_25.hourly_rate(np.array([16, 17.9, 18, 20.5, 21, 64]))
    np.testing.assert_allclose(rates, [6.40, 6.40, 8.60, 8.60, 11.44, 11.44])
    with pytest.raises(ValueError, match="increasing age thresholds from zero"):
        spi_income.SPIEmploymentPayFloor(
            age_thresholds=(16.0, 21.0),
            hourly_rates=(6.40, 11.44),
            weeks_in_year=52.0,
            instant="2024-04-30",
            source="fixture",
        )
    with pytest.raises(ValueError, match="hourly rates must be positive"):
        spi_income.SPIEmploymentPayFloor(
            age_thresholds=(0.0,),
            hourly_rates=(0.0,),
            weeks_in_year=52.0,
            instant="2024-04-30",
            source="fixture",
        )


def test_spi_pay_floor_lifts_only_drawn_employee_pay_below_its_floor() -> None:
    person, household, rows, weights, twin_pay = _pay_floor_frames(
        [
            {"age": 30, "weekly_hours": 30, "pay": 5_000.0},  # floored, 21+
            {"age": 19, "weekly_hours": 20, "pay": 2_000.0},  # floored, 18-20
            {"age": 17, "weekly_hours": 10, "pay": 1_000.0},  # floored, under 18
            # The twin's own rate, under the minimum wage, caps the floor.
            {"age": 30, "weekly_hours": 30, "pay": 5_000.0, "twin_pay": 9_000.0},
            # A twin without pay caps nothing.
            {"age": 30, "weekly_hours": 30, "pay": 5_000.0, "twin_pay": 0.0},
            {"age": 30, "weekly_hours": 30, "pay": 50_000.0},  # above the floor
            {"age": 30, "weekly_hours": 0, "pay": 1_000.0},  # no hours
            {"age": 30, "weekly_hours": 30, "pay": 0.0},  # no drawn pay
            {
                "age": 30,
                "weekly_hours": 40,
                "pay": 1_000.0,
                "status": "FT_SELF_EMPLOYED",
            },
            {"age": 30, "weekly_hours": 40, "pay": 1_000.0, "drawn": False},  # FRS row
        ]
    )
    before = person.copy()
    floored, receipt, uplift = _floor(person, household, rows, weights, twin_pay)

    pay = floored[SPI_HMRC_PAY_COLUMN].to_numpy()
    lifted = [
        30 * 52 * 11.44,
        20 * 52 * 8.60,
        10 * 52 * 6.40,
        9_000.0,
        30 * 52 * 11.44,
    ]
    np.testing.assert_allclose(pay[:5], lifted)
    np.testing.assert_array_equal(pay[5:], before[SPI_HMRC_PAY_COLUMN].to_numpy()[5:])
    np.testing.assert_allclose(
        uplift.to_numpy(),
        [
            *(np.asarray(lifted) - [5_000.0, 2_000.0, 1_000.0, 5_000.0, 5_000.0]),
            0,
            0,
            0,
            0,
        ],
    )
    assert list(uplift.index) == list(person.index[rows.to_numpy()])
    # Only the PAY leaf moves; the input frame is not modified.
    pd.testing.assert_frame_equal(
        floored.drop(columns=[SPI_HMRC_PAY_COLUMN]),
        before.drop(columns=[SPI_HMRC_PAY_COLUMN]),
    )
    pd.testing.assert_frame_equal(person, before)
    # Five floored rows on five source households beside one unfloored: the
    # floored weight, share and amount beside the eligible weight would give
    # back that one household's, so they are withheld; the mean uplift rests
    # on the five.
    assert receipt["floored"] == {
        "source_households": "3-9",
        "weighted_people": "<3",
        "weighted_share_of_eligible": "<3",
        "weighted_mean_uplift_gbp": pytest.approx(float(uplift.to_numpy()[:5].mean())),
        "weighted_amount_added_gbp": "<3",
    }
    assert receipt["eligible"]["source_households"] == "3-9"
    assert receipt["rate"] == spi_income.SPI_EMPLOYMENT_PAY_FLOOR_RATE_RULE
    assert receipt["annual_income"] == spi_income.SPI_EMPLOYMENT_PAY_FLOOR_ANNUAL_RULE
    assert receipt["hourly_rate_by_age_from"] == {
        "0": 6.40,
        "18": 8.60,
        "21": 11.44,
        "23": 11.44,
        "25": 11.44,
    }
    # Each share has a side on one source household (the unfloored row, the
    # twin-capped row still under the minimum wage, the one FRS employee), so
    # none is given; and no row stays below its floor.
    assert receipt["hourly_pay_check"] == {
        "spi_drawn_employees": {
            "source_households": "3-9",
            "below_minimum_wage_share_before": "<3",
            "below_minimum_wage_share_after": "<3",
        },
        "frs_employees": {
            "source_households": "<3",
            "below_minimum_wage_share": "<3",
        },
        "eligible_rows_below_their_floor_after": 0,
    }
    # Deterministic: the same inputs floor the same rows to the same pay.
    again, again_receipt, _ = _floor(person, household, rows, weights, twin_pay)
    pd.testing.assert_frame_equal(again, floored)
    assert again_receipt == receipt


def test_spi_pay_floor_receipt_counts_source_households_not_copies() -> None:
    # Twelve floored copies of two source households, then twelve floored
    # rows of twelve households beside ten, then two, unfloored ones.
    copies = [
        {"age": 40, "weekly_hours": 35, "pay": 1_000.0, "source": index % 2}
        for index in range(12)
    ]
    _, receipt, _ = _floor(*_pay_floor_frames(copies))
    assert receipt["floored"]["source_households"] == "<3"
    assert receipt["floored"]["weighted_mean_uplift_gbp"] == "<3"

    def receipt_of(unfloored: int) -> dict[str, object]:
        rows_ = [
            {"age": 40, "weekly_hours": 35, "pay": 1_000.0, "source": 100 + index}
            for index in range(12)
        ] + [
            {"age": 40, "weekly_hours": 35, "pay": 90_000.0, "source": 200 + index}
            for index in range(unfloored)
        ]
        return _floor(*_pay_floor_frames(rows_))[1]

    receipt = receipt_of(10)
    minimum = 35 * 52 * 11.44
    assert receipt["eligible"] == {"source_households": 20, "weighted_people": 2_200.0}
    assert receipt["floored"]["source_households"] == 10
    assert receipt["floored"]["weighted_people"] == pytest.approx(1_200.0)
    assert receipt["floored"]["weighted_share_of_eligible"] == pytest.approx(
        1_200.0 / 2_200.0
    )
    assert receipt["floored"]["weighted_mean_uplift_gbp"] == pytest.approx(
        minimum - 1_000.0
    )
    assert receipt["floored"]["weighted_amount_added_gbp"] == pytest.approx(
        1_200.0 * (minimum - 1_000.0)
    )
    # Before the floor twelve of the twenty-two weighted rows were below the
    # minimum wage, after it none; the reference has no FRS rows here.
    check = receipt["hourly_pay_check"]
    assert check["spi_drawn_employees"]["below_minimum_wage_share_before"] == (
        pytest.approx(1_200.0 / 2_200.0)
    )
    assert check["spi_drawn_employees"]["below_minimum_wage_share_after"] == 0.0
    assert check["eligible_rows_below_their_floor_after"] == 0

    # Two unfloored sources: the floored weight, share or amount beside the
    # eligible weight would give back their weight, so none is given; nor are
    # the hourly-pay shares, whose rest is the same two.
    receipt = receipt_of(2)
    assert receipt["eligible"] == {"source_households": 10, "weighted_people": 1_400.0}
    assert receipt["floored"] == {
        "source_households": 10,
        "weighted_people": "<3",
        "weighted_share_of_eligible": "<3",
        "weighted_mean_uplift_gbp": pytest.approx(minimum - 1_000.0),
        "weighted_amount_added_gbp": "<3",
    }
    assert (
        receipt["hourly_pay_check"]["spi_drawn_employees"][
            "below_minimum_wage_share_before"
        ]
        == "<3"
    )


def test_spi_pay_floor_counts_are_source_households_at_three_clones() -> None:
    """Three geographic clones of every row, each at a third of its weight,
    give the one-clone receipt's counts: support and the rows left below their
    floor count distinct source households (microcosm#931)."""

    rows = [
        {"age": 40, "weekly_hours": 35, "pay": pay, "source": 100 + index // 2}
        for index, pay in enumerate([1_000.0] * 12 + [90_000.0] * 10)
    ]
    receipts = {}
    for clones in (1, 3):
        cloned = [
            {**row, "weight": 100.0 / clones} for _ in range(clones) for row in rows
        ]
        receipts[clones] = _floor(*_pay_floor_frames(cloned))[1]
    for receipt in receipts.values():
        assert receipt["eligible"]["source_households"] == 10
        assert receipt["floored"]["source_households"] == "3-9"
    check = {
        clones: receipt["hourly_pay_check"] for clones, receipt in receipts.items()
    }
    assert check[3]["eligible_rows_below_their_floor_after"] == 0
    assert (
        check[3]["spi_drawn_employees"]["source_households"]
        == (check[1]["spi_drawn_employees"]["source_households"])
    )


def test_spi_pay_floor_compares_the_drawn_rows_with_frs_employees() -> None:
    # Ten FRS employees on the minimum wage and ten below it beside twelve
    # drawn rows the floor lifts: half the FRS rows are below the minimum wage.
    frs = [
        {
            "age": 40,
            "weekly_hours": 35,
            "pay": 35 * 52 * (11.44 if index < 10 else 9.0),
            "source": 300 + index,
            "drawn": False,
        }
        for index in range(20)
    ]
    drawn = [
        {"age": 40, "weekly_hours": 35, "pay": 1_000.0, "source": 100 + index}
        for index in range(12)
    ]
    _, receipt, _ = _floor(*_pay_floor_frames(frs + drawn))
    assert receipt["hourly_pay_check"]["frs_employees"] == {
        "source_households": 20,
        "below_minimum_wage_share": pytest.approx(0.5),
    }


def test_spi_pay_floor_refuses_a_frame_without_hours() -> None:
    person, household, rows, weights, twin_pay = _pay_floor_frames(
        [{"age": 30, "weekly_hours": 30, "pay": 5_000.0}]
    )
    with pytest.raises(ValueError, match="hours_worked"):
        _floor(
            person.drop(columns=["hours_worked"]), household, rows, weights, twin_pay
        )


def test_floored_rows_keep_the_tape_pay_as_their_year_of_pay() -> None:
    person = pd.DataFrame(
        {
            "employment_income": [20_000.0, 30_000.0, 50_000.0],
            "employment_income_annual_share": [1.0, 1.0, 0.4],
        },
        index=[10, 11, 12],
    )
    uplift = pd.Series([8_000.0, 0.0], index=[10, 11])
    kept = spi_income._keep_floored_rows_year_of_pay(person.copy(), uplift=uplift)
    # Tape pay 12,000 of a floored 20,000: a 0.6 share; the others keep theirs.
    np.testing.assert_allclose(
        kept["employment_income_annual_share"].to_numpy(), [0.6, 1.0, 0.4]
    )
    # Without the descriptors (a frame built before #1344) nothing moves.
    bare = person.drop(columns=["employment_income_annual_share"])
    pd.testing.assert_frame_equal(
        spi_income._keep_floored_rows_year_of_pay(bare.copy(), uplift=uplift), bare
    )
    with pytest.raises(ValueError, match="must exceed its uplift"):
        spi_income._keep_floored_rows_year_of_pay(
            person.copy(), uplift=pd.Series([20_000.0], index=[10])
        )


def test_each_spi_fit_takes_its_operations_gate_calibration(
    monkeypatch, tmp_path
) -> None:
    """The tape forest and the FRS reference forests take stage 1's declared
    gate, stage 2 its own (microcosm#1359): the reference gate places a twin's
    observed sign where the tape gate reads it, so they are calibrated alike.
    The FRS fits fold by household; the tape's records stand alone."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    monkeypatch.setattr(_FakeQRF, "fit_gates", [])
    _bypass_reviewed_donor_identity(monkeypatch)
    real_cross_fit = spi_income.cross_fit_transport
    monkeypatch.setattr(
        spi_income,
        "cross_fit_transport",
        lambda *args, **kwargs: real_cross_fit(
            *args, **{**kwargs, "allow_in_sample": True}
        ),
    )
    try:
        result = impute_uk_spi_income_support(
            support,
            donor_path,
            seed=9,
            n_estimators=3,
            donor_sample_size=None,
            state_pension_age=66,
            allow_in_sample_reference=True,
            stage1_gate_calibration="cross_fitted",
        )
    except ImportError:
        result = None
    (tape_kind, tape_gate, tape_groups), *frs_fits = _FakeQRF.fit_gates
    assert (tape_kind, tape_gate, tape_groups) == ("design", "cross_fitted", None)
    *reference_fits, stage2_fit = frs_fits
    assert reference_fits
    assert {gate for _, gate, _ in reference_fits} == {"cross_fitted"}
    assert stage2_fit[1] == "in_sample"
    households = set(support.person["person_household_id"])
    for kind, _, groups in frs_fits:
        assert kind == "importance"
        assert groups is not None and set(groups) <= households
    if result is not None:
        assert result.gate_outcomes
        assert {key.split(":", 1)[0] for key in result.gate_outcomes} == {
            spi_income.SPI_DONOR_FIT_NAME,
            spi_income.SPI_TRANSPORT_FIT_NAME,
        }
        assert set(result.gate_outcomes.values()) == {"cross_fitted"}


def _geographic_clones_of(support):
    """The support's tables as two geographic clones at half the weight."""

    household = support.household.drop(columns="household_weight")
    pool = with_geographic_clones(
        _uk_frame(
            person=support.person,
            benunit=support.benunit,
            household=household,
            household_weights=support.household["household_weight"].to_numpy(),
            weight_kind=support.household_weight_kind,
            time_period="2023",
            mass_log=support.mass_log,
        )
    )
    cloned = pool.table("household").copy()
    cloned["household_weight"] = pool.weights_for("household").values
    return _replace(
        support,
        person=pool.table("person"),
        benunit=pool.table("benunit"),
        household=cloned,
    )


#: The id columns a geographic clone mints, with each copy's source id: the
#: support channel runs after the geographic expansion on the clone-first
#: spine, so each clone's copies copy that clone's own FRS rows.
_CLONE_MINTED_COLUMNS = {
    "person": ("person_id", "person_household_id", "person_benunit_id"),
    "benunit": ("benunit_id",),
    "household": ("household_id",),
}


def _clone_first_support(support, n_clones: int):
    """The support as the clone-first spine makes it, at ``n_clones`` clones.

    Clone ``k`` repeats every row, SPI copies included, with its ids and its
    copy's source id minted at ``k`` in the copy-id table's
    ``geographic_support`` field, its household's ``household_clone_index``
    ``k``, the same ``source_household_id`` and its household's weight over
    ``n_clones``. Each table is in id order, as the spine stacks the support
    channel's copies after every clone's FRS rows.
    """

    tables = {}
    for entity, columns in _CLONE_MINTED_COLUMNS.items():
        table = getattr(support, entity)
        clones = []
        for k in range(n_clones):
            clone = table.copy()
            for column in (*columns, support_source_id_column(entity)):
                if k:
                    clone[column] = copy_id_table.mint(
                        clone[column], "geographic_support", k
                    )
            if entity == "household":
                clone["household_clone_index"] = np.full(len(clone), k, np.int64)
                clone["household_weight"] = clone["household_weight"] / n_clones
            clones.append(clone)
        tables[entity] = (
            pd.concat(clones, ignore_index=True)
            .sort_values(columns[0], kind="stable")
            .reset_index(drop=True)
        )
    return _replace(support, **tables)


def test_a_household_table_carrying_the_artifact_clone_index_is_refused(
    monkeypatch, tmp_path
) -> None:
    """No spine stage writes the artifact's bare clone_index, and a table
    carrying it would train clone 0 at its own weight rather than the fold's
    (microcosm#931)."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)
    with pytest.raises(ValueError, match="artifact's clone_index"):
        impute_uk_spi_income_support(
            _replace(support, household=support.household.assign(clone_index=0)),
            donor_path,
            seed=9,
            n_estimators=3,
            donor_sample_size=None,
            state_pension_age=66,
            allow_in_sample_reference=True,
            stage1_gate_calibration="cross_fitted",
        )


def test_geographic_clones_train_the_frs_forests_as_their_survey_records(
    monkeypatch, tmp_path
) -> None:
    """Two geographic clones of every household at half its weight hand the
    reference and stage-2 forests the rows and weights the households hand
    them alone (microcosm#931)."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)
    real_cross_fit = spi_income.cross_fit_transport
    monkeypatch.setattr(
        spi_income,
        "cross_fit_transport",
        lambda *args, **kwargs: real_cross_fit(
            *args, **{**kwargs, "allow_in_sample": True}
        ),
    )

    def frs_fits(frame):
        monkeypatch.setattr(_FakeQRF, "fit_gates", [])
        monkeypatch.setattr(_FakeQRF, "fit_weight_values", [])
        try:
            impute_uk_spi_income_support(
                frame,
                donor_path,
                seed=9,
                n_estimators=3,
                donor_sample_size=None,
                state_pension_age=66,
                allow_in_sample_reference=True,
                stage1_gate_calibration="cross_fitted",
            )
        except ImportError:
            pass
        # The tape forest trains on the tape, not on the frame.
        return list(
            zip(_FakeQRF.fit_gates[1:], _FakeQRF.fit_weight_values[1:], strict=True)
        )

    alone = frs_fits(support)
    cloned = frs_fits(_geographic_clones_of(support))
    assert alone and len(cloned) == len(alone)
    for ((kind, gate, groups), weights), (
        (cloned_kind, cloned_gate, cloned_groups),
        cloned_weights,
    ) in zip(alone, cloned, strict=True):
        assert (cloned_kind, cloned_gate) == (kind, gate)
        np.testing.assert_array_equal(cloned_groups, groups)
        np.testing.assert_array_equal(cloned_weights, weights)


def _impute_recording_transport(
    monkeypatch, frame, donor_path, *, translate=True, **stage_options
):
    """Run the stage on ``frame``, recording what it hands the transport.

    Returns the stage's result, the transport call's keyword arguments and
    the transport's result. ``translate=False`` drops the twin identities
    the stage passes, so the twin check reads each copy's own identity, as
    it did before the stage translated it through its fold.

    The stage reads the DWP disability rates from the engine when none are
    supplied, and the engine-free tier installs no engine: fixed stand-in
    rates keep the helper hermetic, whatever ran before it in the process
    (microcosm#931).
    """

    from microcosm.build.uk_runtime import frs_disability
    from test_support.microcosm_build.uk_frs_disability import _category_rates, _flags

    monkeypatch.setattr(
        frs_disability,
        "uk_dwp_disability_category_rates",
        lambda year: _category_rates(),
    )
    monkeypatch.setattr(
        frs_disability, "uk_dwp_disability_flag_rates", lambda year: _flags()
    )
    calls = []

    def recording(*args, **kwargs):
        kwargs = {**kwargs, "allow_in_sample": True}
        if not translate:
            kwargs.pop("twin_identities")
        transport = cross_fit_transport(*args, **kwargs)
        calls.append((kwargs, transport))
        return transport

    monkeypatch.setattr(spi_income, "cross_fit_transport", recording)
    result = impute_uk_spi_income_support(
        frame,
        donor_path,
        seed=9,
        n_estimators=3,
        donor_sample_size=None,
        state_pension_age=66,
        allow_in_sample_reference=True,
        stage1_gate_calibration="cross_fitted",
        **stage_options,
    )
    ((kwargs, transport),) = calls
    return result, kwargs, transport


def _same_transport(first, second) -> bool:
    return first.receipt == second.receipt and all(
        first.quantiles[target].tobytes() == second.quantiles[target].tobytes()
        and first.sign_uniforms[target].tobytes()
        == second.sign_uniforms[target].tobytes()
        for target in SPI_INCOME_QRF_OUTPUT_COLUMNS
    )


def test_the_forests_fold_receipt_is_absent_at_one_clone_and_rounded_at_three(
    monkeypatch, tmp_path
) -> None:
    """The stage records how its forests' geographic fold met their survey
    records only on more than one clone, counted in true source households
    and rounded (microcosm#931)."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)
    alone, _, _ = _impute_recording_transport(monkeypatch, support, donor_path)
    assert alone.geographic_fold is None
    one, _, _ = _impute_recording_transport(
        monkeypatch, _clone_first_support(support, 1), donor_path
    )
    assert one.geographic_fold is None
    three, _, _ = _impute_recording_transport(
        monkeypatch, _clone_first_support(support, 3), donor_path
    )
    # Four FRS households train the forests; no clone differs from another.
    assert three.geographic_fold == {
        "clone_count": 3,
        "records": "3-9",
        "varied_records": 0,
        "varied_share": 0,
    }


def test_the_twin_check_reaches_every_clones_copies(monkeypatch, tmp_path) -> None:
    """On the clone-first spine each clone's SPI copies copy that clone's own
    FRS rows, and the forests train on clone 0's rows, which the other
    clones fold into. The stage translates each copy's twin through the fold
    for the twin check alone: clone 1's copies are checked against their
    twin's fold too, and a fold-key cell moved on one of them is refused,
    while every copy's uniforms stay keyed on its own twin, so clone 1 draws
    apart from clone 0. On one clone the two keys are the same and the
    transport is the one the untranslated check gives (microcosm#931)."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)

    alone, kwargs, transport = _impute_recording_transport(
        monkeypatch, support, donor_path
    )
    assert kwargs["twin_identities"].tobytes() == kwargs["identities"].tobytes()
    untranslated, _, before = _impute_recording_transport(
        monkeypatch, support, donor_path, translate=False
    )
    assert _same_transport(transport, before)
    pd.testing.assert_frame_equal(alone.person, untranslated.person, check_exact=True)

    two = _clone_first_support(support, 2)
    _, kwargs, transport = _impute_recording_transport(monkeypatch, two, donor_path)
    identities, twins = kwargs["identities"], kwargs["twin_identities"]
    clone_one = identities >= GEOGRAPHIC_RADIX
    assert int(clone_one.sum()) == int((~clone_one).sum()) == 4
    # Each copy keeps its own twin's id; the check reads clone 1's twins on
    # the clone-0 rows they folded into, which the forests train on.
    assert twins[~clone_one].tolist() == identities[~clone_one].tolist()
    assert (
        twins[clone_one].tolist() == (identities[clone_one] - GEOGRAPHIC_RADIX).tolist()
    )
    assert set(twins.tolist()) <= set(kwargs["training_identities"].tolist())
    for target in SPI_INCOME_QRF_OUTPUT_COLUMNS:
        placed = identity_uniforms(identities, target=target, part="quantile", seed=9)
        np.testing.assert_array_equal(transport.quantiles[target], placed)
        assert not np.isin(placed[clone_one], placed[~clone_one]).any()

    # A gender flip that moves a clone-1 copy off its twin's fold.
    predictors = kwargs["recipient_predictors"]
    fold_call = {
        "folds": kwargs["folds"],
        "seed": kwargs["seed"],
        "used": kwargs["used"],
    }
    flipped = predictors["gender"].map({"MALE": "FEMALE", "FEMALE": "MALE"})
    folds, _ = cell_fold_ids(predictors, **fold_call)
    moved, _ = cell_fold_ids(predictors.assign(gender=flipped), **fold_call)
    candidates = np.flatnonzero(clone_one & (moved != folds))
    assert candidates.size
    label = predictors.index[candidates[0]]
    person = two.person.copy()
    person.loc[label, "gender"] = flipped.loc[label]
    mutated = _replace(two, person=person)
    # Before the translation the check could not see clone 1's twins.
    _impute_recording_transport(monkeypatch, mutated, donor_path, translate=False)
    with pytest.raises(ValueError, match="differs from its twin's"):
        _impute_recording_transport(monkeypatch, mutated, donor_path)


def _with_one_differing_clone(support):
    """``support`` with clone 1 of its first FRS record reporting more dividends.

    Dividends are a forest input that moves no fold-key cell and keeps the
    row a reference row, so the record's two clones differ only on what the
    forests read, as a stage run per area could leave them. Returns the
    support and the transport key of the clone that differs.
    """

    person = support.person.copy()
    clone = person["person_household_id"].map(
        support.household.set_index("household_id")["household_clone_index"]
    )
    frs = person[support_channel_column("person")].eq(
        spi_income.BASE_FRS_SUPPORT_CHANNEL
    )
    clone_one = frs & clone.eq(1)
    first = person.loc[clone_one, "person_id"].min()
    varied = clone_one & person["person_id"].eq(first)
    person.loc[varied, "dividend_income"] += 1.0
    key = person.loc[varied, "person_source_id"].item()
    return _replace(support, person=person), key


def test_differing_clones_with_spine_keys_leave_the_training_rows_as_they_are(
    monkeypatch, tmp_path
) -> None:
    """On the clone-first spine geographic_expand mints each clone's ids
    before the support channel keys every row on its own id, so each clone's
    FRS rows carry their own transport key. The forests train on geographic
    clone 0's rows alone (microcosm#1815), so a record whose clone 1 differs
    on what the forests read trains as it trains when its clones agree:
    clone 1's key reaches neither the training rows nor the twins, which
    stay clone 0's. The receipt still counts the record that varies."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)
    two = _clone_first_support(support, 2)
    agreeing_result, agreeing, _ = _impute_recording_transport(
        monkeypatch, two, donor_path
    )
    differing_support, key = _with_one_differing_clone(two)
    folded_keys = agreeing["training_identities"].tolist()
    assert key not in folded_keys

    differing_result, differing, _ = _impute_recording_transport(
        monkeypatch, differing_support, donor_path
    )
    keys = differing["training_identities"]
    assert pd.Index(keys).is_unique
    assert keys.tolist() == folded_keys
    assert key not in differing["twin_identities"].tolist()
    assert differing["twin_identities"].tolist() == agreeing["twin_identities"].tolist()
    assert agreeing_result.geographic_fold["varied_records"] == 0
    assert differing_result.geographic_fold["varied_records"] != 0


def test_differing_clones_that_share_a_key_meet_the_transport_once(
    monkeypatch, tmp_path
) -> None:
    """Clones made after the support channel, as the dense pool makes them,
    keep their record's transport key. Two that differ on what the forests
    read no longer meet the transport under one key: only clone 0's row
    trains (microcosm#1815), so the stage runs, on the training rows it takes
    when the clones agree."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)
    agreeing_support = _geographic_clones_of(support)
    pooled, key = _with_one_differing_clone(agreeing_support)
    frs = pooled.person[support_channel_column("person")].eq(
        spi_income.BASE_FRS_SUPPORT_CHANNEL
    )
    assert int((frs & pooled.person["person_source_id"].eq(key)).sum()) == 2

    _, agreeing, _ = _impute_recording_transport(
        monkeypatch, agreeing_support, donor_path
    )
    _, differing, _ = _impute_recording_transport(monkeypatch, pooled, donor_path)
    keys = differing["training_identities"]
    assert pd.Index(keys).is_unique
    assert keys.tolist() == agreeing["training_identities"].tolist()
    assert keys.tolist().count(key) == 1


def test_the_dominant_draw_rule_reads_each_recipients_clone_and_true_source(
    monkeypatch, tmp_path
) -> None:
    """With the redraw rule on, the stage hands it the stage-1 draws with each
    recipient's clone, true source household, prior weight and eligibility,
    and its redraw draws the rows it selects through the fitted forest at the
    uniforms given, in their order. Where no clone carries enough copies to
    be judged, the stage's output is the output without the rule
    (microcosm#1765)."""

    support = _dead_support()
    donor_path = tmp_path / SPI_DONOR_FILENAME
    _write_donor(donor_path)
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    _bypass_reviewed_donor_identity(monkeypatch)
    seen = []
    original = _FakeFittedQRF.predict_from_uniforms

    def predict_from_uniforms(self, predictors, *, quantiles, sign_uniforms):
        seen.append((list(predictors.index), quantiles, sign_uniforms))
        return original(
            self, predictors, quantiles=quantiles, sign_uniforms=sign_uniforms
        )

    monkeypatch.setattr(_FakeFittedQRF, "predict_from_uniforms", predict_from_uniforms)
    real = spi_income.redraw_dominant_identity_draws
    calls = []

    def recording(draws, **kwargs):
        # Probe the redraw while the stage's forest is alive: every other
        # recipient, at uniforms of its own.
        rows = np.zeros(len(draws), dtype=bool)
        rows[::2] = True
        quantiles = {
            target: np.full(int(rows.sum()), 0.25) for target in kwargs["quantiles"]
        }
        signs = {
            target: np.full(int(rows.sum()), 0.75) for target in kwargs["sign_uniforms"]
        }
        before = len(seen)
        redrawn = kwargs["redraw"](rows, quantiles, signs)
        values, receipt = real(draws, **kwargs)
        calls.append((draws, kwargs, receipt, rows, redrawn, seen[before:]))
        return values, receipt

    monkeypatch.setattr(spi_income, "redraw_dominant_identity_draws", recording)
    frame = _clone_first_support(support, 3)
    without, _, _ = _impute_recording_transport(monkeypatch, frame, donor_path)
    assert calls == []
    rule = SPIDominantDrawRule(
        maximum_copy_share=0.5, minimum_carrying_copies=20, tries=8
    )
    with_rule, _, _ = _impute_recording_transport(
        monkeypatch, frame, donor_path, dominant_draw_rule=rule
    )

    ((draws, kwargs, receipt, rows, redrawn, probe),) = calls
    assert kwargs["rule"] is rule
    assert with_rule.dominant_draw_redraw == receipt
    assert receipt["source_households_drawn_again"] == 0
    pd.testing.assert_frame_equal(with_rule.person, without.person)
    # Every clone's recipients copy the same true source households, and no
    # reserved band carrier is on this frame.
    for name in ("identities", "weights", "sources", "clones", "eligible", "counted"):
        assert len(kwargs[name]) == len(draws)
    clones = np.asarray(kwargs["clones"])
    # The receipt reads clone 0's recipients (microcosm#1815).
    np.testing.assert_array_equal(
        np.asarray(kwargs["counted"], dtype=bool), clones == 0
    )
    sources = np.asarray(kwargs["sources"])
    assert sorted(set(clones.tolist())) == [0, 1, 2]
    for k in (1, 2):
        np.testing.assert_array_equal(
            np.sort(sources[clones == k]), np.sort(sources[clones == 0])
        )
    assert np.asarray(kwargs["eligible"], dtype=bool).all()
    # The probe drew the rows it selected, in their order, at its uniforms.
    ((index, quantiles, signs),) = probe
    assert index == list(draws.index[rows])
    assert list(redrawn.index) == index
    assert list(redrawn.columns) == list(draws.columns)
    for target in draws.columns:
        np.testing.assert_array_equal(quantiles[target], 0.25)
        np.testing.assert_array_equal(signs[target], 0.75)
