from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import (
    MEASURE_TO_COLUMN,
    build_ai_exposure_table,
    build_complementarity_theta,
    build_dsit_soc2010_to_soc2020,
    build_us_measure_chain,
    exposure_for_major_group,
    exposure_for_soc,
    load_ai_exposure_table,
    load_major_group_ai_exposure_table,
)
from microcosm.build.uk_runtime import ai_exposure_sources as sources


def test_unit_group_table_covers_all_soc2020_unit_groups() -> None:
    table = load_ai_exposure_table()

    assert len(table) == 412
    assert table.index.str.fullmatch(r"\d{4}").all()
    assert set(table["mapping_quality"]) <= {
        "direct",
        "chained",
        "imputed-from-parent",
    }
    for column in MEASURE_TO_COLUMN.values():
        assert table[column].notna().all()


def test_known_codes_return_scores_in_expected_ranges() -> None:
    theta = exposure_for_soc(["1111", "7113", "2211"], measure="complementarity")
    assert ((theta > 0.0) & (theta < 1.0)).all()
    # Medical practitioners are more AI-complementary than telephone
    # salespersons (Pizzinelli et al. 2023's lawyers/telemarketers contrast).
    assert theta[2] > theta[1]

    c_aioe = exposure_for_soc(["4112", "9267"], measure="c_aioe")
    assert np.isfinite(c_aioe).all()
    assert (np.abs(c_aioe) < 3.0).all()
    # Administrative occupations are more exposed than elementary ones.
    assert c_aioe[0] > c_aioe[1]

    eloundou = exposure_for_soc(["4112"], measure="eloundou_beta")
    assert 0.0 <= eloundou[0] <= 1.0

    # DSIT Annex 1 publishes telephone salespersons (SOC 7113, unchanged
    # between SOC 2010 and SOC 2020) at 1.101573 (AI) and 1.966413 (LLM).
    assert exposure_for_soc(["7113"], measure="dsit_aioe")[0] == pytest.approx(
        1.101573, abs=1e-4
    )
    assert exposure_for_soc(["7113"], measure="dsit_llm")[0] == pytest.approx(
        1.966413, abs=1e-4
    )


def test_integer_codes_match_string_codes() -> None:
    assert exposure_for_soc([4112], measure="felten_aioe")[0] == pytest.approx(
        exposure_for_soc(["4112"], measure="felten_aioe")[0]
    )


def test_parent_code_fallback() -> None:
    table = load_ai_exposure_table()
    expected_411 = table.loc[table.index.str.startswith("411"), "c_aioe"].mean()

    # A 3-digit code resolves to the mean of its unit groups.
    assert exposure_for_soc(["411"])[0] == pytest.approx(expected_411)
    # An unknown 4-digit code falls back to its 3-digit parent.
    assert "4119" not in table.index
    assert exposure_for_soc(["4119"])[0] == pytest.approx(expected_411)

    # A code with no 3-digit parent falls back to the 2-digit parent.
    expected_41 = table.loc[table.index.str.startswith("41"), "c_aioe"].mean()
    assert not table.index.str.startswith("419").any()
    assert exposure_for_soc(["4190"])[0] == pytest.approx(expected_41)


def test_unknown_code_returns_nan_with_warning() -> None:
    with pytest.warns(UserWarning, match="0000"):
        result = exposure_for_soc(["0000", "1111"])

    assert np.isnan(result[0])
    assert np.isfinite(result[1])

    with pytest.warns(UserWarning):
        assert np.isnan(exposure_for_soc(["not-a-code"])[0]).all()


def test_invalid_measure_raises() -> None:
    with pytest.raises(ValueError, match="Unknown measure"):
        exposure_for_soc(["1111"], measure="webb_2020")


def test_major_group_lookup() -> None:
    table = load_major_group_ai_exposure_table()
    assert list(table.index) == [str(group) for group in range(1, 10)]
    assert (table["weighting"] == "ashe_2025_table14_jobs").all()

    scores = exposure_for_major_group([1, 2, 9], measure="c_aioe")
    assert np.isfinite(scores).all()
    # Professional occupations are more exposed than elementary occupations.
    assert scores[1] > scores[2]

    theta = exposure_for_major_group(["1", "9"], measure="complementarity")
    assert ((theta > 0.0) & (theta < 1.0)).all()
    # Managers have higher AI complementarity than elementary occupations.
    assert theta[0] > theta[1]

    with pytest.warns(UserWarning, match="0"):
        missing = exposure_for_major_group([0])
    assert np.isnan(missing[0])


def test_major_group_accepts_frs_thousands_coding() -> None:
    # FRS adult.tab codes SOC 2020 major groups as 1000-9000.
    frs_codes = [group * 1000 for group in range(1, 10)]
    plain_codes = list(range(1, 10))

    for measure in ("c_aioe", "complementarity", "felten_aioe"):
        np.testing.assert_allclose(
            exposure_for_major_group(frs_codes, measure=measure),
            exposure_for_major_group(plain_codes, measure=measure),
        )

    # String FRS coding works too, and non-multiples of 1000 stay unknown.
    np.testing.assert_allclose(
        exposure_for_major_group(["4000"]), exposure_for_major_group(["4"])
    )
    with pytest.warns(UserWarning, match="4100"):
        assert np.isnan(exposure_for_major_group(["4100"])[0])


# ----------------------------------------------------------------------------
# Builders, offline
# ----------------------------------------------------------------------------

#: O*NET 27.3 Work Context ratings (CX scale, 1-5) and Job Zones for the two
#: occupations at the ends of theta. Source: O*NET 27.3 Database, US Department
#: of Labor, Employment and Training Administration (CC BY 4.0).
_ONET_RATINGS = {
    # element: (51-9031 cutters and trimmers, 29-1022 oral surgeons)
    "Public Speaking": (1.28, 2.66),
    "Face-to-Face Discussions": (2.89, 4.94),
    "Contact With Others": (3.39, 4.84),
    "Responsibility for Outcomes and Results": (3.22, 4.76),
    "Responsible for Others' Health and Safety": (2.23, 4.85),
    "Physical Proximity": (2.37, 4.96),
    "Outdoors, Exposed to Weather": (1.02, 1.00),
    "Consequence of Error": (2.13, 4.10),
    "Freedom to Make Decisions": (3.16, 4.93),
    "Impact of Decisions on Co-workers or Company Results": (2.28, 4.94),
    "Frequency of Decision Making": (2.05, 4.80),
    "Degree of Automation": (2.22, 1.72),
    "Structured versus Unstructured Work": (3.44, 4.60),
}
_JOB_ZONES = {"51-9031.00": 1, "29-1022.00": 5}


def _onet_tables(extra_zones=(), middle_codes=()):
    rows = []
    for element, (low, high) in _ONET_RATINGS.items():
        rated = {"51-9031.00": low, "29-1022.00": high}
        rated |= {code: (low + high) / 2 for code in middle_codes}
        rows += [(code, element, "CX", value) for code, value in rated.items()]
    context = pd.DataFrame(
        rows, columns=["O*NET-SOC Code", "Element Name", "Scale ID", "Data Value"]
    )
    zones = pd.DataFrame(
        [*_JOB_ZONES.items(), *extra_zones], columns=["O*NET-SOC Code", "Job Zone"]
    )
    return context, zones


def test_theta_reproduces_the_documented_extremes() -> None:
    theta = build_complementarity_theta(*_onet_tables()).set_index("soc2018_code")
    scores = theta["complementarity_theta"]
    assert scores["29-1022"] == pytest.approx(0.818125, abs=1e-6)
    assert scores["51-9031"] == pytest.approx(0.348403, abs=1e-6)
    # A Job Zone runs 1-5 and enters as a fifth of itself.
    assert theta["skills"].to_dict() == {"51-9031": 0.2, "29-1022": 1.0}


def test_job_zones_need_work_context_ratings() -> None:
    # 29-2011.04 has a Job Zone but no ratings, so it does not count.
    rated = ["29-2011.00", "29-2011.01", "29-2011.02"]
    zones = [*zip(rated, (4, 4, 5), strict=True), ("29-2011.04", 1)]
    theta = build_complementarity_theta(*_onet_tables(zones, rated))
    skills = theta.set_index("soc2018_code")["skills"]
    assert skills["29-2011"] == pytest.approx((4 + 4 + 5) / 3 / 5)


def _chain(**changes) -> pd.DataFrame:
    """One US occupation reaching one UK unit group by one path."""
    inputs = {
        "theta": pd.DataFrame(
            {"soc2018_code": ["11-1011"], "complementarity_theta": [0.5]}
        ),
        "felten_aioe": pd.DataFrame(
            {"soc2010_code": ["11-1011"], "felten_aioe": [1.0]}
        ),
        "eloundou": pd.DataFrame({"soc2018_code": ["11-1011"], "eloundou_beta": [0.4]}),
        "soc2010_soc2018": pd.DataFrame(
            {"soc2010_code": ["11-1011"], "soc2018_code": ["11-1011"]}
        ),
        "isco08_soc2010": pd.DataFrame(
            {"isco08_code": ["1120"], "soc2010_code": ["11-1011"]}
        ),
        "coding_index": pd.DataFrame(
            {
                "soc2010_code": ["1115"],
                "soc2020_code": ["1111"],
                "isco08_code": ["1120"],
            }
        ),
    }
    return build_us_measure_chain(**(inputs | changes)).set_index("soc2020_code")


def test_single_path_is_direct() -> None:
    row = _chain().loc["1111"]
    assert row["mapping_quality"] == "direct"
    assert row["n_isco_links"] == 1
    # The only theta is also the minimum, so nothing is taken off.
    assert row["c_aioe"] == pytest.approx(1.0)


def test_two_us_paths_are_not_direct() -> None:
    # One 2010 occupation split in two in 2018, rated 0.2 and 0.4.
    split = ["11-1011", "11-1012"]
    row = _chain(
        theta=pd.DataFrame(
            {"soc2018_code": split, "complementarity_theta": [0.2, 0.4]}
        ),
        soc2010_soc2018=pd.DataFrame(
            {"soc2010_code": ["11-1011"] * 2, "soc2018_code": split}
        ),
    ).loc["1111"]
    assert row["complementarity_theta"] == pytest.approx(0.3)
    assert row["mapping_quality"] == "chained"
    # c_aioe is composed at US SOC 2010 with the lowest SOC 2018 theta.
    assert row["c_aioe"] == pytest.approx(1.0 * (1 - (0.3 - 0.2)))


def test_felten_joins_at_soc_2010() -> None:
    # Felten's 25-9041 split into three 2018 codes; its score must survive.
    split = ["25-9042", "25-9043", "25-9049"]
    row = _chain(
        theta=pd.DataFrame(
            {"soc2018_code": split, "complementarity_theta": [0.5, 0.5, 0.5]}
        ),
        felten_aioe=pd.DataFrame(
            {"soc2010_code": ["25-9041"], "felten_aioe": [0.4516636]}
        ),
        soc2010_soc2018=pd.DataFrame(
            {"soc2010_code": ["25-9041"] * 3, "soc2018_code": split}
        ),
        isco08_soc2010=pd.DataFrame(
            {"isco08_code": ["1120"], "soc2010_code": ["25-9041"]}
        ),
    ).loc["1111"]
    assert row["felten_aioe"] == pytest.approx(0.4516636)


# The workbook readers, on small files laid out like the published ones.


def _workbook(sheet: str, rows: list[list]) -> io.BytesIO:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame([["cover"]]).to_excel(
            writer, sheet_name="Cover", header=False, index=False
        )
        pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, header=False, index=False)
    buffer.seek(0)
    return buffer


def test_dsit_reader_and_known_match() -> None:
    # Annex 1 has a title, a blank row, then the headers on row 3.
    annex = sources.read_dsit_annex1(
        _workbook(
            "AIOE by education level",
            [
                ["Table 1: Exposure to AI", None, None, None, None, None],
                [None] * 6,
                ["Education level", "SOC", "Description", "All AI", "LLM", "Ranked AI"],
                ["Level 2", 7113, "Telephone salespersons", 1.101573, 1.966413, 1],
            ],
        )
    )
    index = pd.DataFrame(
        {"soc2010_code": ["7113"], "soc2020_code": ["7113"], "isco08_code": ["5244"]}
    )
    row = build_dsit_soc2010_to_soc2020(annex, index).set_index("soc2020_code")
    assert row.loc["7113", "dsit_aioe"] == pytest.approx(1.101573)
    assert row.loc["7113", "dsit_llm"] == pytest.approx(1.966413)
    assert row.loc["7113", "n_soc2010_links"] == 1


def test_ons_index_reader_takes_exact_columns_and_drops_new_entries() -> None:
    index = sources.read_ons_coding_index(
        _workbook(
            "SOC2020 coding index",
            [
                [
                    "SOC_2010",
                    "SOC_2020",
                    "SOC_2020_ext",
                    "ISCO-08 code based on SOC2020",
                    "VERSNO",
                ],
                ["1115", "1111", "1111/00", "1120", "V1"],
                ["1116", "1111", "1111/00", "1111", "V14 new"],
                ["1115", "}}}}", "}}}}", "1120", "V1"],
            ],
        )
    )
    assert index.to_dict("records") == [
        {"soc2010_code": "1115", "soc2020_code": "1111", "isco08_code": "1120"}
    ]


def test_felten_and_eloundou_readers() -> None:
    felten = sources.read_felten_aioe(
        _workbook(
            "Appendix A",
            [
                ["SOC Code", "Occupation Title", "AIOE"],
                ["25-9041", "Teacher Assistants", 0.4516636],
            ],
        )
    )
    assert felten.to_dict("records") == [
        {"soc2010_code": "25-9041", "felten_aioe": 0.4516636}
    ]
    # Lawyers: people rated 0.475 and the model 0.425. Detail codes average.
    eloundou = sources.read_eloundou_beta(
        io.StringIO(
            "O*NET-SOC Code,Title,dv_rating_beta,human_rating_beta\n"
            "23-1011.00,Lawyers,0.425,0.475\n"
            "11-1011.00,Chief Executives,0.9,0.2\n"
            "11-1011.03,Chief Sustainability Officers,0.9,0.4\n"
        )
    ).set_index("soc2018_code")["eloundou_beta"]
    assert eloundou["23-1011"] == pytest.approx(0.475)
    assert eloundou["11-1011"] == pytest.approx(0.3)


def test_changed_source_file_is_refused(tmp_path) -> None:
    source = sources.AI_EXPOSURE_SOURCES["eloundou"]
    (tmp_path / source.filename).write_text("not the pinned file")
    with pytest.raises(ValueError, match="SHA-256"):
        sources.read_source("eloundou", source_dir=tmp_path)


# Composition: which rows were filled, and the round trip.


def _inputs_from_packaged(table):
    """The two builder inputs the packaged table implies, gaps put back."""
    gaps = table["filled_measures"].str.split(";")
    raw = table.copy()
    for column in sorted(set(MEASURE_TO_COLUMN.values())):
        raw[column] = raw[column].mask([column in names for names in gaps])
    many = (raw["mapping_quality"] != "direct").astype(int) + 1
    us_chain = raw[
        [
            "c_aioe",
            "complementarity_theta",
            "felten_aioe",
            "eloundou_beta",
            "n_isco_links",
        ]
    ].assign(n_us_paths=many)
    dsit = raw[["dsit_aioe", "dsit_llm"]].assign(n_soc2010_links=many)
    return us_chain.reset_index(), dsit.reset_index()


def test_builder_reproduces_every_packaged_column() -> None:
    packaged = load_ai_exposure_table()
    built = build_ai_exposure_table(*_inputs_from_packaged(packaged))
    pd.testing.assert_frame_equal(built, packaged, check_dtype=False, rtol=0, atol=2e-6)


def test_filled_scores_are_named_and_not_direct() -> None:
    table = load_ai_exposure_table()
    # 1112 has only an Eloundou score of its own; the rest are 1111's.
    assert table.loc["1112", "filled_measures"] == (
        "c_aioe;complementarity_theta;felten_aioe;dsit_aioe;dsit_llm"
    )
    filled = table["filled_measures"] != ""
    assert (table.loc[filled, "mapping_quality"] == "imputed-from-parent").all()
    assert (table.loc[~filled, "mapping_quality"] != "imputed-from-parent").all()


def test_gap_no_parent_can_fill_is_refused() -> None:
    us_chain, dsit = _inputs_from_packaged(load_ai_exposure_table())
    us_chain.loc[us_chain["soc2020_code"].str.startswith("24"), "eloundou_beta"] = None
    with pytest.raises(ValueError, match="2412.*eloundou_beta"):
        build_ai_exposure_table(us_chain, dsit)


# ----------------------------------------------------------------------------
# The full rebuild from the published files
# ----------------------------------------------------------------------------

_SOURCE_DIR = os.environ.get("MICROCOSM_UK_AI_EXPOSURE_SOURCE_DIR", "")


@pytest.mark.skipif(
    not _SOURCE_DIR,
    reason=(
        "set MICROCOSM_UK_AI_EXPOSURE_SOURCE_DIR to a folder holding the eight "
        "files named in ai_exposure_sources.AI_EXPOSURE_SOURCES; needs xlrd"
    ),
)
def test_rebuild_from_published_files_matches_packaged_table() -> None:
    theta = build_complementarity_theta(source_dir=_SOURCE_DIR)
    scores = theta.set_index("soc2018_code")["complementarity_theta"]
    assert len(scores) == 759
    assert scores.min() == pytest.approx(0.348403, abs=1e-6)
    assert scores.max() == pytest.approx(0.818125, abs=1e-6)
    assert scores.median() == pytest.approx(0.614, abs=1e-3)

    built = build_ai_exposure_table(source_dir=_SOURCE_DIR)
    pd.testing.assert_frame_equal(
        built, load_ai_exposure_table(), check_dtype=False, rtol=0, atol=1e-6
    )
