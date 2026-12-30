from __future__ import annotations

import inspect
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pytest

from microcosm.build.serialization_dtypes import CANONICAL_STRING_DTYPE
from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime import h5_io
from microcosm.build.us_runtime.acs_bedrooms import prepare_acs_bedroom_donor
from microcosm.build.us_runtime.acs_inputs import map_acs_native_inputs
from microcosm.build.us_runtime.acs_pums import (
    ACS_2024_1YR_SPINE,
    AcsPumsSource,
    build_acs_pums_unit_frame,
    load_acs_pums_tables,
)
from microcosm.build.us_runtime.base_pool import with_optional_acs_spine
from microcosm.build.us_runtime.h5_io import (
    US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
    load_legacy_calibrated_us_h5,
    write_nullable_us_h5,
)
from microcosm.build.us_runtime.immigration import (
    _source_aware_immigration_profile,
    us_immigration_evidence_features,
)
from microcosm.build.us_runtime.operator_boundary import (
    assert_operator_free_source_frame,
)
from microcosm.build.us_runtime.spine_assembly import assemble_spines
from microcosm.build.us_runtime.spm_universe_source import (
    INCLUDED,
    OUTSIDE,
    attach_spm_universe_status,
)
from microcosm.build.us_runtime.stacked_spine import assemble_stacked_spine
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights, read_frame_table


def _write_csv_zip(
    path: Path,
    members: dict[str, list[dict[str, object]]],
) -> None:
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, rows in members.items():
            archive.writestr(name, pd.DataFrame(rows).to_csv(index=False))


def _household(serialno: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "SERIALNO": serialno,
        "ST": "06",
        "PUMA": "12345",
        "WGTP": 10,
        "NP": 1,
        "ADJHSG": 1_000_000,
        "TEN": 1,
        "BDSP": 2,
        "RNTP": None,
        "GRNTP": None,
        "TAXAMT": 2_400,
        "TYPEHUGQ": 1,
    }
    row.update(overrides)
    return row


def _person(
    serialno: str,
    sporder: int,
    relationship: int,
    **overrides: object,
) -> dict[str, object]:
    row: dict[str, object] = {
        "SERIALNO": serialno,
        "SPORDER": sporder,
        "RELSHIPP": relationship,
        "AGEP": 40,
        "SEX": 1,
        "MAR": 1,
        "ADJINC": 1_000_000,
        "WAGP": 50_000,
        "SEMP": 0,
        "SSP": 0,
        "SSIP": 0,
        "RETP": 0,
        "INTP": 0,
        "CIT": 1,
        "POBP": 6,
        "YOEP": None,
        "PWGTP": 10,
    }
    row.update(overrides)
    in_work_universe = int(row["AGEP"]) >= 16
    for column, value in (
        ("OCCP", 1010),
        ("INDP", 7380),
        ("WKWN", 52),
        ("ESR", 1),
    ):
        row.setdefault(column, value if in_work_universe else None)
    return row


_ACS_IMMIGRATION_EVIDENCE = ("CIT", "POBP", "YOEP")


def _source(tmp_path: Path, *, immigration_evidence: bool = True) -> AcsPumsSource:
    """The shared fixture; ``immigration_evidence=False`` drops CIT/POBP/YOEP.

    The loader keeps those three optional (microcosm#1020): an absent column
    stays absent, and the immigration consumers refuse rows without them.
    """

    household_zip = tmp_path / "csv_hus.zip"
    person_zip = tmp_path / "csv_pus.zip"
    _write_csv_zip(
        household_zip,
        {
            "psam_husa.csv": [
                _household("2024HU0000002", ST="36", PUMA="00100", WGTP=20),
                _household(
                    "2024HU0000003",
                    ST="12",
                    PUMA="00500",
                    WGTP=30,
                    NP=0,
                ),
            ],
            "psam_husb.csv": [_household("2024HU0000001", NP=3)],
        },
    )
    members = {
        "psam_pusa.csv": [
            _person(
                "2024HU0000002",
                1,
                20,
                MAR=4,
                WAGP=30_000,
                CIT=5,
                POBP=164,
                YOEP=2021,
            ),
            _person(
                "2024HU0000001",
                1,
                20,
                AGEP=42,
                WAGP=60_000,
            ),
        ],
        "psam_pusb.csv": [
            _person(
                "2024HU0000001",
                2,
                21,
                AGEP=40,
                SEX=2,
                WAGP=45_000,
            ),
            _person(
                "2024HU0000001",
                3,
                25,
                AGEP=10,
                MAR=5,
                WAGP=None,
            ),
        ],
    }
    if not immigration_evidence:
        members = {
            name: [
                {k: v for k, v in row.items() if k not in _ACS_IMMIGRATION_EVIDENCE}
                for row in rows
            ]
            for name, rows in members.items()
        }
    _write_csv_zip(person_zip, members)
    return AcsPumsSource(household_zip=household_zip, person_zip=person_zip)


def _bedrooms_source(tmp_path: Path, *, allocation: bool) -> AcsPumsSource:
    households = [
        _household("studio", TEN=3, BDSP=0, RNTP=1_000, GRNTP=1_200, TAXAMT=None),
        _household("high", TEN=1, BDSP=8),
        _household("maximum", TEN=4, BDSP=99, TAXAMT=None, WGTP=23),
        *[
            _household(
                f"gq{kind}", WGTP=0, TYPEHUGQ=kind, TEN=None, BDSP=None, TAXAMT=None
            )
            for kind in (2, 3)
        ],
    ]
    if allocation:
        for row, flag in zip(households, [0, 1, 0, None, None], strict=True):
            row["FBDSP"] = flag
    people = [
        _person(row["SERIALNO"], 1, relationship, MAR=5)
        for row, relationship in zip(households, [20, 20, 20, 37, 38], strict=True)
    ]
    source = AcsPumsSource(tmp_path / "bedrooms-hh.zip", tmp_path / "bedrooms-p.zip")
    _write_csv_zip(
        source.household_zip,
        {"psam_husa.csv": households[:2], "psam_husb.csv": households[2:]},
    )
    _write_csv_zip(source.person_zip, {"psam_pusa.csv": people})
    return source


@pytest.mark.parametrize("allocation", [False, True])
def test_acs_loader_preserves_bedrooms_and_optional_allocation(tmp_path, allocation):
    tables, _ = load_acs_pums_tables(
        _bedrooms_source(tmp_path, allocation=allocation), chunksize=1
    )
    household = tables["household"].set_index("SERIALNO")
    assert household.loc[["studio", "high", "maximum"], "BDSP"].tolist() == [0, 8, 99]
    assert household.loc[["gq2", "gq3"], "BDSP"].isna().all()
    assert "bedrooms" not in household
    assert "BDSP" not in tables["person"]
    if allocation:
        assert household.loc[["studio", "high", "maximum"], "FBDSP"].tolist() == [
            0,
            1,
            0,
        ]
        assert household.loc[["gq2", "gq3"], "FBDSP"].isna().all()
    else:
        assert "FBDSP" not in household


@pytest.mark.parametrize("allocation", [False, True])
def test_acs_archive_to_native_bedrooms_keeps_blanks_and_topcodes(tmp_path, allocation):
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    frame, _ = build_acs_pums_unit_frame(
        _bedrooms_source(tmp_path, allocation=allocation), chunksize=1
    )
    result = map_acs_native_inputs(frame)
    household = result.frame.table("household").set_index("SERIALNO")
    assert household.loc[["studio", "high", "maximum"], "bedrooms"].tolist() == [
        0,
        8,
        99,
    ]
    assert household.loc[["gq2", "gq3"], "bedrooms"].isna().all()
    assert household["bedrooms"].dtype == np.float64
    assert result.native_inputs["bedrooms"]["observed_rows"] == 3
    assert result.native_inputs["bedrooms"]["missing_rows"] == 2
    assert "BDSP" not in result.frame.person
    for column in ("BDSP", "FBDSP") if allocation else ("BDSP",):
        pd.testing.assert_series_equal(
            result.frame.table("household")[column], frame.table("household")[column]
        )
    assert ("FBDSP" in household) == allocation
    assert_operator_free_source_frame(
        result.frame, label="ACS bedrooms archive", native_inputs=result.native_inputs
    )
    if allocation:
        donor = prepare_acs_bedroom_donor(result.frame)
        assert donor["SERIALNO"].tolist() == ["maximum", "studio"]
        assert donor["bedrooms"].tolist() == [99, 0]
        assert donor["household_weight"].tolist() == [23, 10]
    else:
        with pytest.raises(ValueError, match="FBDSP"):
            prepare_acs_bedroom_donor(result.frame)


def test_acs_loader_preserves_hours_and_allocation_without_filling_blanks(tmp_path):
    household_zip = tmp_path / "hours-hh.zip"
    person_zip = tmp_path / "hours-person.zip"
    _write_csv_zip(household_zip, {"psam_husa.csv": [_household("hours", NP=2)]})
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("hours", 1, 20, WKHP=40, WKL=1, FWKHP=1),
                _person("hours", 2, 25, AGEP=12, WKHP=None, WKL=None, FWKHP=0),
            ]
        },
    )
    tables, _ = load_acs_pums_tables(AcsPumsSource(household_zip, person_zip))
    assert tables["person"]["WKHP"].iloc[0] == 40
    assert pd.isna(tables["person"]["WKHP"].iloc[1])
    assert tables["person"]["FWKHP"].tolist() == [1, 0]
    assert "weekly_hours_worked_before_lsr" not in tables["person"]


_IMMIGRATION_SOURCES = {
    "CIT": 5,
    "YOEP": 2015,
    "POBP": 303,
    # microcosm#1720: employer and direct-purchase coverage, loaded like the
    # other coverage items.
    "HINS1": 1,
    "HINS2": 2,
    "HINS3": 2,
    "HINS4": 1,
    "HINS5": 2,
    "HINS6": 2,
    "HINS7": 2,
    "COW": 5,
    "SCHG": 15,
    "ESR": 4,
    "MIL": 2,
}


def _immigration_source(tmp_path: Path) -> AcsPumsSource:
    household_zip = tmp_path / "immigration-hh.zip"
    person_zip = tmp_path / "immigration-person.zip"
    _write_csv_zip(household_zip, {"psam_husa.csv": [_household("imm", NP=2)]})
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("imm", 1, 20, **_IMMIGRATION_SOURCES),
                # A US-born child: Census blanks for entry year, class of
                # worker, school, employment and military service.
                _person(
                    "imm",
                    2,
                    25,
                    AGEP=10,
                    MAR=5,
                    WAGP=None,
                    **{
                        **_IMMIGRATION_SOURCES,
                        "CIT": 1,
                        "YOEP": None,
                        "POBP": 6,
                        "HINS4": 2,
                        "COW": None,
                        "SCHG": None,
                        "ESR": None,
                        "MIL": None,
                    },
                ),
            ]
        },
    )
    return AcsPumsSource(household_zip, person_zip)


def test_acs_loader_keeps_immigration_sources_and_renames_military_service(
    tmp_path: Path,
) -> None:
    """microcosm#1020: ACS MIL (military service) must not land in the CPS
    ``MIL`` (military health coverage) column the ASEC stage reads."""

    tables, _ = load_acs_pums_tables(_immigration_source(tmp_path))
    person = tables["person"]
    assert "MIL" not in person
    assert person["ACS_MIL"].iloc[0] == 2
    for column, value in _IMMIGRATION_SOURCES.items():
        assert person["ACS_MIL" if column == "MIL" else column].iloc[0] == value
    # Census blanks stay missing; they are never read as a code or a zero.
    for column in ("YOEP", "COW", "SCHG", "ESR", "ACS_MIL"):
        assert pd.isna(person[column].iloc[1])
    assert person["CIT"].tolist() == [5, 1]


def test_acs_loader_keeps_the_subsidy_recode_under_acs_source_names(
    tmp_path: Path,
) -> None:
    """microcosm#1720: HIMRKS (Subsidized Marketplace Coverage) and its
    allocation flag stay on the ACS rows as raw source items, under ACS_
    names; absent in the source, they stay absent."""

    household_zip = tmp_path / "subsidy-hh.zip"
    person_zip = tmp_path / "subsidy-person.zip"
    _write_csv_zip(household_zip, {"psam_husa.csv": [_household("sub", NP=2)]})
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("sub", 1, 20, HINS2=1, HIMRKS=1, FHIMRKSP=1),
                _person("sub", 2, 21, HINS2=2, HIMRKS=0, FHIMRKSP=0),
            ]
        },
    )
    tables, _ = load_acs_pums_tables(AcsPumsSource(household_zip, person_zip))
    person = tables["person"]
    assert "HIMRKS" not in person and "FHIMRKSP" not in person
    assert person["ACS_HIMRKS"].tolist() == [1, 0]
    assert person["ACS_FHIMRKSP"].tolist() == [1, 0]

    absent, _ = load_acs_pums_tables(_source(tmp_path))
    for column in ("HIMRKS", "FHIMRKSP", "ACS_HIMRKS", "ACS_FHIMRKSP"):
        assert column not in absent["person"]


def test_acs_loader_leaves_absent_immigration_sources_absent(tmp_path: Path) -> None:
    tables, _ = load_acs_pums_tables(_source(tmp_path, immigration_evidence=False))
    # ESR is also a required work-experience column, so it is always loaded.
    optional = [column for column in _IMMIGRATION_SOURCES if column != "ESR"]
    assert "ESR" in tables["person"]
    for column in (*optional, "ACS_MIL"):
        assert column not in tables["person"]


def test_acs_rows_without_immigration_evidence_cannot_feed_the_kernel(
    tmp_path: Path,
) -> None:
    """The loader keeps CIT/POBP/YOEP optional (microcosm#1020), so the
    refusal sits with the consumers: the kernel's evidence profile, which the
    ACS transfer reads (microcosm#767), refuses a row with no citizenship
    source instead of reading the blank as a code."""

    def person_view(source: AcsPumsSource) -> pd.DataFrame:
        # The unit frame derives the kernel's A_AGE from AGEP
        # (_with_structural_columns); the loader's raw table carries only AGEP.
        person = load_acs_pums_tables(source)[0]["person"]
        return person.assign(A_AGE=person["AGEP"])

    without = person_view(_source(tmp_path, immigration_evidence=False))
    with pytest.raises(SourceRuntimeError, match="exactly one row-level citizenship"):
        _source_aware_immigration_profile(without, time_period=2024)
    # The same archive with the three columns feeds it: one row-level source
    # per person, read from CIT (5 = not a citizen).
    person = person_view(_source(tmp_path))
    profile = _source_aware_immigration_profile(person, time_period=2024)
    keys = list(
        zip(
            person["SERIALNO"].astype(str),
            person["SPORDER"].astype(int),
            strict=True,
        )
    )
    assert dict(zip(keys, profile.is_citizen.tolist(), strict=True)) == {
        ("2024HU0000001", 1): True,
        ("2024HU0000001", 2): True,
        ("2024HU0000001", 3): True,
        ("2024HU0000002", 1): False,
    }


def test_acs_frame_without_immigration_evidence_refuses_transfer_predictors(
    tmp_path: Path,
) -> None:
    """The ACS transfer reads its immigration predictors through
    us_immigration_evidence_features on the built unit frame (microcosm#767);
    a frame from an archive without CIT/POBP/YOEP refuses there."""

    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    frame, _metadata = build_acs_pums_unit_frame(
        _source(tmp_path, immigration_evidence=False)
    )
    with pytest.raises(SourceRuntimeError, match="exactly one row-level citizenship"):
        us_immigration_evidence_features(frame, time_period=2024)
    frame, _metadata = build_acs_pums_unit_frame(_source(tmp_path))
    features = us_immigration_evidence_features(frame, time_period=2024)
    assert np.isfinite(features.to_numpy()).all()
    assert sorted(features["is_us_citizen"].tolist()) == [0.0, 1.0, 1.0, 1.0]


_WORK_DISABILITY_SOURCES = {
    "WKWN": 26,
    "DDRS": 2,
    "DEAR": 1,
    "DEYE": 2,
    "DOUT": 2,
    "DPHY": 2,
    "DREM": 2,
}


def _work_disability_source(tmp_path: Path) -> AcsPumsSource:
    household_zip = tmp_path / "work-disability-hh.zip"
    person_zip = tmp_path / "work-disability-person.zip"
    _write_csv_zip(household_zip, {"psam_husa.csv": [_household("wd", NP=2)]})
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person(
                    "wd", 1, 20, WKHP=20, WKL=1, FWKHP=0, **_WORK_DISABILITY_SOURCES
                ),
                # A 3-year-old: Census blanks for weeks worked and for the
                # items asked from age 5 (DREM/DPHY/DDRS) and 15 (DOUT).
                _person(
                    "wd",
                    2,
                    25,
                    AGEP=3,
                    MAR=5,
                    WAGP=None,
                    **{
                        **_WORK_DISABILITY_SOURCES,
                        "WKWN": None,
                        "DEAR": 2,
                        "DREM": None,
                        "DPHY": None,
                        "DDRS": None,
                        "DOUT": None,
                    },
                ),
            ]
        },
    )
    return AcsPumsSource(household_zip, person_zip)


def test_acs_loader_keeps_weeks_worked_and_disability_items(tmp_path: Path) -> None:
    """microcosm#1021: the local lane maps these natively; blanks stay blank."""

    tables, _ = load_acs_pums_tables(_work_disability_source(tmp_path))
    person = tables["person"]
    for column, value in _WORK_DISABILITY_SOURCES.items():
        assert person[column].iloc[0] == value
    for column in ("WKWN", "DREM", "DPHY", "DDRS", "DOUT"):
        assert pd.isna(person[column].iloc[1])
    assert person["DEAR"].tolist() == [1, 2]
    for column in ("weeks_worked", "is_disabled", "is_blind"):
        assert column not in person


def test_acs_loader_leaves_absent_work_disability_sources_absent(
    tmp_path: Path,
) -> None:
    tables, _ = load_acs_pums_tables(_source(tmp_path))
    # WKWN is also a required work-experience column, so it is always loaded.
    optional = [column for column in _WORK_DISABILITY_SOURCES if column != "WKWN"]
    assert "WKWN" in tables["person"]
    for column in optional:
        assert column not in tables["person"]


def _receipt_source(tmp_path: Path) -> AcsPumsSource:
    household_zip = tmp_path / "receipt-hh.zip"
    person_zip = tmp_path / "receipt-person.zip"
    _write_csv_zip(
        household_zip,
        {
            "psam_husa.csv": [
                _household("rcpt1", NP=2, FS=1),
                # Group quarters: FS is a housing-unit item, blank here.
                _household(
                    "rcpt2", NP=1, WGTP=0, TYPEHUGQ=3, TEN=None, BDSP=None, FS=None
                ),
            ]
        },
    )
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("rcpt1", 1, 20, MAR=5, PAP=2_400),
                # Under 15: PAP is a Census blank.
                _person("rcpt1", 2, 25, AGEP=9, MAR=5, WAGP=None, PAP=None),
                _person("rcpt2", 1, 38, MAR=5, PAP=0),
            ]
        },
    )
    return AcsPumsSource(household_zip, person_zip)


def test_acs_loader_keeps_snap_recipiency_and_public_assistance(
    tmp_path: Path,
) -> None:
    """microcosm#1022: the local lane anchors receives_snap on household FS and
    records person PAP; blanks stay blank."""

    tables, _ = load_acs_pums_tables(_receipt_source(tmp_path))
    household = tables["household"]
    assert household["FS"].iloc[0] == 1
    assert pd.isna(household["FS"].iloc[1])
    person = tables["person"]
    assert person["PAP"].iloc[0] == 2_400
    assert pd.isna(person["PAP"].iloc[1])
    assert person["PAP"].iloc[2] == 0
    for column in ("receives_snap", "receives_tanf"):
        assert column not in household
        assert column not in person


def test_built_acs_frame_carries_fs_on_the_household_table(tmp_path: Path) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    frame, _metadata = build_acs_pums_unit_frame(_receipt_source(tmp_path))
    household = frame.table("household")
    assert household["FS"].iloc[0] == 1
    assert pd.isna(household["FS"].iloc[1])
    assert "FS" not in frame.table("person")
    assert "receives_snap" not in frame.table("spm_unit")


def test_acs_loader_leaves_absent_receipt_sources_absent(tmp_path: Path) -> None:
    tables, _ = load_acs_pums_tables(_source(tmp_path))
    assert "FS" not in tables["household"]
    assert "PAP" not in tables["person"]


def _vehicle_source(tmp_path: Path) -> AcsPumsSource:
    household_zip = tmp_path / "vehicle-hh.zip"
    person_zip = tmp_path / "vehicle-person.zip"
    _write_csv_zip(
        household_zip,
        {
            "psam_husa.csv": [
                _household("veh1", NP=1, VEH=6),
                _household("veh2", NP=1, VEH=0),
                # Group quarters: VEH is a housing-unit item, blank here.
                _household(
                    "veh3", NP=1, WGTP=0, TYPEHUGQ=3, TEN=None, BDSP=None, VEH=None
                ),
            ]
        },
    )
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("veh1", 1, 20, MAR=5),
                _person("veh2", 1, 20, MAR=5),
                _person("veh3", 1, 38, MAR=5),
            ]
        },
    )
    return AcsPumsSource(household_zip, person_zip)


def test_acs_loader_keeps_vehicles_available(tmp_path: Path) -> None:
    """microcosm#1022: the local lane records VEH as vehicle availability,
    never as the owned count; the top code and the group-quarters blank are
    kept as read."""

    tables, _ = load_acs_pums_tables(_vehicle_source(tmp_path))
    household = tables["household"].set_index("SERIALNO")
    assert household.loc["veh1", "VEH"] == 6
    assert household.loc["veh2", "VEH"] == 0
    assert pd.isna(household.loc["veh3", "VEH"])
    assert "household_vehicles_owned" not in household
    assert "VEH" not in load_acs_pums_tables(_source(tmp_path))[0]["household"]


def test_built_acs_frame_carries_veh_on_the_household_table(tmp_path: Path) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    frame, _metadata = build_acs_pums_unit_frame(_vehicle_source(tmp_path))
    household = frame.table("household").set_index("SERIALNO")
    assert household.loc["veh1", "VEH"] == 6
    assert pd.isna(household.loc["veh3", "VEH"])
    assert "VEH" not in frame.table("person")
    assert "household_vehicles_owned" not in household


def _other_income_source(tmp_path: Path) -> AcsPumsSource:
    household_zip = tmp_path / "other-income-hh.zip"
    person_zip = tmp_path / "other-income-person.zip"
    _write_csv_zip(household_zip, {"psam_husa.csv": [_household("oi", NP=2)]})
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("oi", 1, 20, OIP=4_800),
                # A 10-year-old: Census blanks for the income items.
                _person("oi", 2, 25, AGEP=10, MAR=5, WAGP=None, OIP=None),
            ]
        },
    )
    return AcsPumsSource(household_zip, person_zip)


def test_acs_loader_keeps_other_income(tmp_path: Path) -> None:
    """microcosm#1022: OIP is the local income pass's child-support predictor;
    the loader keeps it raw and a Census blank stays blank."""

    tables, _ = load_acs_pums_tables(_other_income_source(tmp_path))
    person = tables["person"]
    assert person["OIP"].iloc[0] == 4_800
    assert pd.isna(person["OIP"].iloc[1])
    assert "acs_other_income" not in person


def test_acs_loader_leaves_an_absent_other_income_source_absent(
    tmp_path: Path,
) -> None:
    tables, _ = load_acs_pums_tables(_source(tmp_path))
    assert "OIP" not in tables["person"]


def _race_source(tmp_path: Path) -> AcsPumsSource:
    household_zip = tmp_path / "race-hh.zip"
    person_zip = tmp_path / "race-person.zip"
    _write_csv_zip(household_zip, {"psam_husa.csv": [_household("race", NP=2)]})
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("race", 1, 20, RAC1P=6, HISP=1),
                _person("race", 2, 21, RAC1P=1, HISP=3),
            ]
        },
    )
    return AcsPumsSource(household_zip, person_zip)


def test_acs_loader_keeps_race_and_hispanic_origin(tmp_path: Path) -> None:
    """microcosm#1720: RAC1P and HISP reach the ACS rows raw, under their own
    names, for the overtime and car-loan stages' ORG and SCF predictors; an
    older source without them loads without them."""

    tables, _ = load_acs_pums_tables(_race_source(tmp_path))
    person = tables["person"]
    assert person["RAC1P"].tolist() == [6, 1]
    assert person["HISP"].tolist() == [1, 3]
    absent, _ = load_acs_pums_tables(_source(tmp_path))
    assert "RAC1P" not in absent["person"] and "HISP" not in absent["person"]


def test_built_acs_frame_carries_race_and_hispanic_origin(tmp_path: Path) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    frame, _metadata = build_acs_pums_unit_frame(_race_source(tmp_path))
    person = frame.table("person").sort_values("source_row_id")
    assert person["RAC1P"].tolist() == [6, 1]
    assert person["HISP"].tolist() == [1, 3]


def test_built_acs_frame_carries_the_immigration_sources(tmp_path: Path) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    frame, _metadata = build_acs_pums_unit_frame(_immigration_source(tmp_path))
    person = frame.table("person").sort_values("source_row_id")
    assert "MIL" not in person
    assert person["ACS_MIL"].iloc[0] == 2
    assert person["CIT"].tolist() == [5, 1]
    assert person["SPORDER"].tolist() == [1, 2]
    assert frame.table("household")["SERIALNO"].tolist() == ["imm"]


def test_acs_archive_to_native_inputs_carries_work_experience_on_every_row(tmp_path):
    household_zip = tmp_path / "work-hh.zip"
    person_zip = tmp_path / "work-person.zip"
    _write_csv_zip(household_zip, {"psam_husa.csv": [_household("work", NP=4)]})
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("work", 1, 20, WKWN=13),
                # ACS retains the most recent job for up to five years.
                _person("work", 2, 21, ESR=6, WKWN=None),
                _person("work", 3, 28, AGEP=16, ESR=6, OCCP=None, INDP=None, WKWN=None),
                _person("work", 4, 25, AGEP=15, MAR=5),
            ]
        },
    )
    frame, _ = build_acs_pums_unit_frame(AcsPumsSource(household_zip, person_zip))
    result = map_acs_native_inputs(frame)
    person = result.frame.person.sort_values("source_person_id")

    assert person["detailed_occupation_recode"].tolist() == [8, 8, 53, 0]
    assert person["detailed_industry_recode"].tolist() == [13, 13, 23, 0]
    assert person["major_industry_recode"].tolist() == [9, 9, 15, 0]
    assert person["worked_last_year"].tolist() == [True, False, False, False]
    assert person["worked_last_year"].dtype == bool
    assert person["detailed_industry_recode"].dtype == np.int16
    for column in (
        "detailed_occupation_recode",
        "detailed_industry_recode",
        "major_industry_recode",
        "worked_last_year",
    ):
        assert result.native_inputs[column]["observed_rows"] == 4
        assert result.native_inputs[column]["missing_rows"] == 0
    assert_operator_free_source_frame(
        result.frame,
        label="ACS native work-experience fixture",
        native_inputs=result.native_inputs,
    )


@pytest.mark.parametrize("column", ["OCCP", "INDP", "WKWN", "ESR"])
def test_acs_loader_refuses_missing_work_experience_source_columns(tmp_path, column):
    household_zip = tmp_path / "missing-work-hh.zip"
    person_zip = tmp_path / "missing-work-person.zip"
    _write_csv_zip(household_zip, {"psam_husa.csv": [_household("work")]})
    row = _person("work", 1, 20)
    del row[column]
    _write_csv_zip(person_zip, {"psam_pusa.csv": [row]})

    with pytest.raises(ValueError, match=f"missing required column.*{column}"):
        load_acs_pums_tables(AcsPumsSource(household_zip, person_zip))


def _asec_shaped_frame() -> Frame:
    """Return one ASEC-like row sharing only structural and lineage fields."""

    person = pd.DataFrame(
        {
            "person_id": np.asarray([101], dtype=np.int64),
            "person_household_id": np.asarray([201], dtype=np.int64),
            "person_tax_unit_id": np.asarray([301], dtype=np.int64),
            "person_spm_unit_id": np.asarray([401], dtype=np.int64),
            "person_family_id": np.asarray([501], dtype=np.int64),
            "person_marital_unit_id": np.asarray([601], dtype=np.int64),
            "source_year": np.asarray([2024], dtype=np.int64),
            "source_household_id": np.asarray([7], dtype=np.int64),
            # Pinned to the canonical storage, exactly as checkpoint restore
            # delivers the real ASEC channel. A bare astype(str) would follow
            # the environment's storage default and mask the cross-channel
            # divergence this fixture exists to model (pyarrow environments
            # resolve fresh 'str' casts to pyarrow storage).
            "source_person_id": pd.Series(["7-1"]).astype(CANONICAL_STRING_DTYPE),
            "source_row_id": np.asarray([0], dtype=np.int64),
            "A_AGE": np.asarray([55], dtype=np.int64),
        }
    )
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {"household_id": np.asarray([201], dtype=np.int64)}
            ),
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": np.asarray([301], dtype=np.int64)}
            ),
            "spm_unit": pd.DataFrame(
                {"spm_unit_id": np.asarray([401], dtype=np.int64)}
            ),
            "family": pd.DataFrame({"family_id": np.asarray([501], dtype=np.int64)}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": np.asarray([601], dtype=np.int64)}
            ),
        },
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([10.0], dtype=np.float64),
                WeightKind.DESIGN,
            )
        },
        pd.Series(["asec_2024"], dtype=object),
    )


def test_load_acs_pums_tables_streams_all_csv_members_and_keeps_native_blanks(
    tmp_path: Path,
) -> None:
    tables, metadata = load_acs_pums_tables(_source(tmp_path), chunksize=1)

    assert tables["household"]["SERIALNO"].tolist() == [
        "2024HU0000001",
        "2024HU0000002",
    ]
    assert tables["person"]["SERIALNO"].tolist() == [
        "2024HU0000001",
        "2024HU0000001",
        "2024HU0000001",
        "2024HU0000002",
    ]
    assert pd.isna(tables["person"].loc[2, "WAGP"])
    foreign_born = (
        tables["person"].loc[tables["person"]["SERIALNO"].eq("2024HU0000002")].iloc[0]
    )
    assert (foreign_born["CIT"], foreign_born["POBP"], foreign_born["YOEP"]) == (
        5,
        164,
        2021,
    )
    assert metadata["vacant_household_rows_dropped"] == 1
    assert metadata["household_csv_members"] == ["psam_husa.csv", "psam_husb.csv"]
    assert metadata["person_csv_members"] == ["psam_pusa.csv", "psam_pusb.csv"]


def test_build_acs_pums_unit_frame_preserves_lineage_geography_and_weights(
    tmp_path: Path,
) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    frame, metadata = build_acs_pums_unit_frame(_source(tmp_path), chunksize=1)

    assert frame.n("household") == 2
    assert frame.n("person") == 4
    assert set(frame.strata) == {ACS_2024_1YR_SPINE}
    household = frame.table("household")
    assert household["SERIALNO"].tolist() == [
        "2024HU0000001",
        "2024HU0000002",
    ]
    assert household["ST"].tolist() == ["06", "36"]
    assert household["PUMA"].tolist() == ["12345", "00100"]
    assert household["state_fips"].tolist() == [6, 36]
    assert household["puma"].tolist() == ["0612345", "3600100"]
    assert household["puma_geoid"].tolist() == ["0612345", "3600100"]
    assert frame.weights_for("household").values.tolist() == [10.0, 20.0]
    assert "SERIALNO" not in frame.table("person")
    person = frame.table("person")
    assert person["source_household_id"].tolist() == [1, 1, 1, 2]
    assert person["source_person_id"].tolist() == ["1", "2", "3", "1"]
    assert person["source_row_id"].tolist() == [0, 1, 2, 3]
    assert person["source_household_id"].dtype == np.dtype(np.int64)
    assert pd.api.types.is_string_dtype(person["source_person_id"].dtype)
    assert person["source_row_id"].dtype == np.dtype(np.int64)
    assert person.loc[person["source_household_id"].eq(2), "CIT"].item() == 5
    assert person.loc[person["source_household_id"].eq(2), "POBP"].item() == 164
    assert person.loc[person["source_household_id"].eq(2), "YOEP"].item() == 2021
    assert metadata["weighted_household_population"] == pytest.approx(30.0)


def test_build_acs_pums_unit_frame_derives_only_structural_relationship_fields(
    tmp_path: Path,
) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    frame, _metadata = build_acs_pums_unit_frame(_source(tmp_path), chunksize=2)
    people = frame.table("person").set_index(
        ["source_household_id", "source_person_id"]
    )
    head = people.loc[(1, "1")]
    spouse = people.loc[(1, "2")]
    child = people.loc[(1, "3")]
    lone_head = people.loc[(2, "1")]

    assert (head["A_SPOUSE"], spouse["A_SPOUSE"], child["A_SPOUSE"]) == (2, 1, 0)
    assert (child["PEPAR1"], child["PEPAR2"]) == (1, 2)
    assert (head["A_EXPRRP"], spouse["A_EXPRRP"], child["A_EXPRRP"]) == (1, 4, 5)
    assert lone_head["A_EXPRRP"] == 2
    assert (head["A_MARITL"], spouse["A_MARITL"], child["A_MARITL"]) == (
        1,
        1,
        7,
    )
    assert lone_head["A_MARITL"] == 6
    assert head["person_marital_unit_id"] == spouse["person_marital_unit_id"]
    assert child["person_marital_unit_id"] != head["person_marital_unit_id"]


def test_built_acs_lineage_assembles_with_asec_without_measured_coercion(
    tmp_path: Path,
) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    acs, _metadata = build_acs_pums_unit_frame(_source(tmp_path), chunksize=1)
    measured_wages = acs.table("person")["WAGP"].copy()
    raw_serials = acs.table("household")["SERIALNO"].copy()

    assembled = assemble_spines(
        {"asec": _asec_shaped_frame(), "acs": acs},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )

    person = assembled.table("person")
    acs_person = person.loc[person["person_support_channel"].eq("acs")].sort_values(
        "source_row_id"
    )
    pd.testing.assert_series_equal(
        acs_person["WAGP"].reset_index(drop=True),
        measured_wages.reset_index(drop=True),
    )
    assert person["source_household_id"].dtype == np.dtype(np.int64)
    assert (
        person["source_person_id"].dtype
        == _asec_shaped_frame().table("person")["source_person_id"].dtype
    )
    assert person["source_row_id"].dtype == np.dtype(np.int64)

    household = assembled.table("household")
    acs_household = household.loc[household["household_support_channel"].eq("acs")]
    pd.testing.assert_series_equal(
        acs_household["SERIALNO"].reset_index(drop=True),
        raw_serials.reset_index(drop=True),
        check_dtype=False,
    )


def test_stacked_pool_h5_preserves_object_typehugq_and_local_spm_status(
    tmp_path: Path,
) -> None:
    pytest.importorskip("microunit")
    pytest.importorskip("tables")
    source, _ = build_acs_pums_unit_frame(_bedrooms_source(tmp_path, allocation=False))
    acs = map_acs_native_inputs(source).frame
    asec = _asec_shaped_frame().with_columns("person", SPM_ID=[11])
    asec = asec.with_columns("household", HRHTYPE=[9])
    assert acs.table("household")["TYPEHUGQ"].dtype == np.int64
    assert asec.table("household")["HRHTYPE"].dtype == np.int64

    # The join takes its ACS frame over, and the stacked pool below reads it.
    local = with_optional_acs_spine(asec, acs.replace_tables())
    assert local.table("household")["TYPEHUGQ"].dtype == np.float64
    assert local.table("household")["HRHTYPE"].dtype == np.float64
    expected = attach_spm_universe_status(local).status
    assert expected.tolist() == [
        OUTSIDE,
        OUTSIDE,
        INCLUDED,
        INCLUDED,
        INCLUDED,
        INCLUDED,
    ]

    def check_stack(frame: Frame) -> None:
        # Each survey's integer column is padded with None on the other arm.
        household = frame.table("household")
        assert household["TYPEHUGQ"].dtype == object
        assert household["HRHTYPE"].dtype == object
        assert household["TYPEHUGQ"].tolist() == [2, 3, 1, 1, 1, None]
        assert household["HRHTYPE"].tolist() == [None, None, None, None, None, 9]
        np.testing.assert_array_equal(
            attach_spm_universe_status(frame).status, expected
        )

    stacked = assemble_stacked_spine(asec, acs, sample_fraction=1.0, sample_seed=42)
    check_stack(stacked.frame)
    path = tmp_path / "stacked.h5"
    write_nullable_us_h5(
        stacked.frame,
        path,
        period=2024,
        artifact_kind=US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
    )
    # The pool's own loader needs a publication receipt, which this synthetic
    # stack lacks. Both loaders read tables through the same function.
    for loader in (load_legacy_calibrated_us_h5, h5_io._load_us_multispine_pool):
        assert (
            inspect.getclosurevars(loader).globals["read_frame_table"]
            is read_frame_table
        )
    check_stack(load_legacy_calibrated_us_h5(path))


def test_build_acs_pums_unit_frame_canonicalizes_string_storage(
    tmp_path: Path,
) -> None:
    """The parse boundary must not leak environment-resolved string storage.

    With pyarrow installed, pandas resolves fresh ``astype(str)`` casts to
    pyarrow-backed storage while checkpoint-restored channels carry the
    canonical python-backed dtype — the exact split that failed the first
    full-scale spine assembly (both sides printed as 'str').
    """

    pytest.importorskip("microunit")
    frame, _metadata = build_acs_pums_unit_frame(_source(tmp_path), chunksize=1)

    for entity in frame.entities:
        table = frame.table(entity)
        offending = {
            column: dtype
            for column, dtype in table.dtypes.items()
            if isinstance(dtype, pd.StringDtype) and dtype != CANONICAL_STRING_DTYPE
        }
        assert not offending, f"{entity} carries non-canonical string storage"
    assert frame.table("person")["source_person_id"].dtype == CANONICAL_STRING_DTYPE


def test_load_acs_pums_tables_rejects_duplicate_household_serialno(
    tmp_path: Path,
) -> None:
    source = _source(tmp_path)
    _write_csv_zip(
        source.household_zip,
        {
            "psam_husa.csv": [_household("2024HU0000001")],
            "psam_husb.csv": [_household("2024HU0000001")],
        },
    )

    with pytest.raises(ValueError, match="duplicate household SERIALNO"):
        load_acs_pums_tables(source, chunksize=1)


def test_load_acs_pums_tables_rejects_orphan_people(tmp_path: Path) -> None:
    source = _source(tmp_path)
    _write_csv_zip(
        source.person_zip,
        {"psam_pusa.csv": [_person("2024HU9999999", 1, 20)]},
    )

    with pytest.raises(ValueError, match="missing from the household archive"):
        load_acs_pums_tables(source, chunksize=1)


def test_load_acs_pums_tables_requires_native_structure_columns(
    tmp_path: Path,
) -> None:
    source = _source(tmp_path)
    _write_csv_zip(
        source.person_zip,
        {
            "psam_pusa.csv": [
                {
                    "SERIALNO": "2024HU0000001",
                    "SPORDER": 1,
                    "AGEP": 40,
                    "SEX": 1,
                    "MAR": 1,
                }
            ]
        },
    )

    with pytest.raises(ValueError, match="RELSHIPP"):
        load_acs_pums_tables(source)


def test_build_acs_pums_unit_frame_uses_person_weight_for_gq_placeholder(
    tmp_path: Path,
) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    household_zip = tmp_path / "csv_hus.zip"
    person_zip = tmp_path / "csv_pus.zip"
    _write_csv_zip(
        household_zip,
        {
            "psam_husa.csv": [
                _household(
                    "2024GQ0000001",
                    WGTP=0,
                    TYPEHUGQ=2,
                    TEN=None,
                    BDSP=None,
                    TAXAMT=None,
                )
            ]
        },
    )
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person(
                    "2024GQ0000001",
                    1,
                    37,
                    MAR=5,
                    PWGTP=99,
                )
            ]
        },
    )

    frame, _metadata = build_acs_pums_unit_frame(
        AcsPumsSource(household_zip=household_zip, person_zip=person_zip)
    )

    assert frame.weights_for("household").values.tolist() == [99.0]
    assert frame.table("person")["A_EXPRRP"].tolist() == [14]


def test_build_acs_pums_unit_frame_handles_gq_alongside_multi_person_housing(
    tmp_path: Path,
) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    household_zip = tmp_path / "csv_hus.zip"
    person_zip = tmp_path / "csv_pus.zip"
    _write_csv_zip(
        household_zip,
        {
            "psam_husa.csv": [
                _household("2024HU0000001", WGTP=10, NP=2),
                _household(
                    "2024GQ0000001",
                    WGTP=0,
                    TYPEHUGQ=2,
                    TEN=None,
                    BDSP=None,
                    TAXAMT=None,
                ),
            ]
        },
    )
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("2024HU0000001", 1, 20, PWGTP=11),
                _person("2024HU0000001", 2, 25, MAR=5, PWGTP=12),
                _person("2024GQ0000001", 1, 37, MAR=5, PWGTP=99),
            ]
        },
    )

    frame, _metadata = build_acs_pums_unit_frame(
        AcsPumsSource(household_zip=household_zip, person_zip=person_zip)
    )

    assert frame.weights_for("household").values.tolist() == [99.0, 10.0]


def test_build_acs_pums_unit_frame_uses_adjusted_income_for_dependency_test(
    tmp_path: Path,
) -> None:
    pytest.importorskip("microunit")  # sanctioned tax-unit constructor (us extra)
    household_zip = tmp_path / "csv_hus.zip"
    person_zip = tmp_path / "csv_pus.zip"
    _write_csv_zip(
        household_zip,
        {"psam_husa.csv": [_household("2024HU0000001", NP=2)]},
    )
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("2024HU0000001", 1, 20, MAR=5, WAGP=50_000),
                _person(
                    "2024HU0000001",
                    2,
                    33,
                    AGEP=30,
                    MAR=5,
                    ADJINC=1_100_000,
                    WAGP=100_000,
                ),
            ]
        },
    )

    frame, _metadata = build_acs_pums_unit_frame(
        AcsPumsSource(household_zip=household_zip, person_zip=person_zip)
    )
    people = frame.table("person")

    assert people["person_tax_unit_id"].nunique() == 2
    assert "WSAL_VAL" not in people
    assert "SEMP_VAL" not in people


def test_max_households_prioritizes_housing_units_and_filters_person_chunks(
    tmp_path: Path,
) -> None:
    household_zip = tmp_path / "csv_hus.zip"
    person_zip = tmp_path / "csv_pus.zip"
    _write_csv_zip(
        household_zip,
        {
            "psam_husa.csv": [
                _household("2024HU0000001", NP=2),
                _household("2024HU0000002", NP=1),
                _household("2024HU0000003", NP=0),
                _household(
                    "2024GQ0000001",
                    NP=1,
                    WGTP=0,
                    TYPEHUGQ=2,
                    TEN=None,
                    BDSP=None,
                    TAXAMT=None,
                ),
            ]
        },
    )
    _write_csv_zip(
        person_zip,
        {
            "psam_pusa.csv": [
                _person("2024HU0000001", 1, 20),
                _person("2024HU0000001", 2, 25, MAR=5),
                _person("2024HU0000002", 1, 20, MAR=5),
                _person("2024GQ0000001", 1, 37, MAR=5, PWGTP=99),
            ]
        },
    )

    tables, metadata = load_acs_pums_tables(
        AcsPumsSource(
            household_zip=household_zip,
            person_zip=person_zip,
            max_households=2,
        ),
        chunksize=1,
    )

    assert set(tables["household"]["TYPEHUGQ"]) == {1}
    assert len(tables["household"]) == 2
    assert len(tables["person"]) == 3
    assert metadata["vacant_household_rows_dropped"] == 1


def test_load_acs_pums_tables_rejects_np_person_count_mismatch(
    tmp_path: Path,
) -> None:
    household_zip = tmp_path / "csv_hus.zip"
    person_zip = tmp_path / "csv_pus.zip"
    _write_csv_zip(
        household_zip,
        {"psam_husa.csv": [_household("2024HU0000001", NP=2)]},
    )
    _write_csv_zip(
        person_zip,
        {"psam_pusa.csv": [_person("2024HU0000001", 1, 20)]},
    )

    with pytest.raises(ValueError, match="NP/person row-count mismatch"):
        load_acs_pums_tables(
            AcsPumsSource(household_zip=household_zip, person_zip=person_zip)
        )


def test_load_acs_pums_tables_accepts_official_state_header_alias(
    tmp_path: Path,
) -> None:
    household_zip = tmp_path / "csv_hus.zip"
    person_zip = tmp_path / "csv_pus.zip"
    housing = _household("2024HU0000001")
    housing["STATE"] = housing.pop("ST")
    _write_csv_zip(household_zip, {"psam_husa.csv": [housing]})
    _write_csv_zip(
        person_zip,
        {"psam_pusa.csv": [_person("2024HU0000001", 1, 20)]},
    )

    tables, _metadata = load_acs_pums_tables(
        AcsPumsSource(household_zip=household_zip, person_zip=person_zip)
    )

    assert tables["household"]["ST"].tolist() == ["06"]


@pytest.mark.parametrize("column", ["TAXAMT", "BDSP"])
def test_load_acs_pums_tables_requires_native_mapping_columns(
    tmp_path: Path,
    column: str,
) -> None:
    household_zip = tmp_path / "csv_hus.zip"
    person_zip = tmp_path / "csv_pus.zip"
    housing = _household("2024HU0000001")
    del housing[column]
    _write_csv_zip(household_zip, {"psam_husa.csv": [housing]})
    _write_csv_zip(
        person_zip,
        {"psam_pusa.csv": [_person("2024HU0000001", 1, 20)]},
    )

    with pytest.raises(ValueError, match=f"missing required column.*{column}"):
        load_acs_pums_tables(
            AcsPumsSource(household_zip=household_zip, person_zip=person_zip)
        )


def _school_home(tmp_path, members):
    source = AcsPumsSource(tmp_path / "housing.zip", tmp_path / "people.zip")
    home = _household("H", NP=len(members))
    rows = [
        _person("H", i, rel, AGEP=age, SCHG=grade, MAR=mar, WAGP=wage)
        for i, (rel, age, grade, mar, wage) in enumerate(members, 1)
    ]
    _write_csv_zip(source.household_zip, {"psam_husa.csv": [home]})
    _write_csv_zip(source.person_zip, {"psam_pusa.csv": rows})
    return source


_PARENT = (20, 45, None, 5, 50000)
_COLLEGE = (25, 20, 15, 5, 10000)


def test_school_default_and_cps_equivalence(tmp_path):
    from microcosm.frame.units import assign_us_unit_structure

    source = _school_home(tmp_path, [_PARENT, _COLLEGE])
    default, metadata = build_acs_pums_unit_frame(source)
    off, old = build_acs_pums_unit_frame(source, student_rule=False)
    assert len(default.table("tax_unit")) == 2
    assert metadata == old and "student_rule" not in metadata
    for entity in default.entities:
        pd.testing.assert_frame_equal(default.table(entity), off.table(entity))
    on, report = build_acs_pums_unit_frame(source, student_rule=True)
    rows = on.table("person")
    assert rows.tax_unit_role_input.tolist() == ["HEAD", "DEPENDENT"]
    assert on.table("tax_unit").filing_status_input.tolist() == ["HEAD_OF_HOUSEHOLD"]
    assert not {"A_ENRLW", "A_HSCOL", "A_FTPT"}.intersection(rows)
    pd.testing.assert_series_equal(rows.SCHG, off.table("person").SCHG)
    assert report["student_rule"]["claimed"]["20"]["2"] == {
        "records": 1,
        "people": 10.0000,
    }
    cps = assign_us_unit_structure(
        pd.DataFrame(
            dict(
                PH_SEQ=[1, 1],
                A_LINENO=[1, 2],
                A_AGE=[45, 20],
                A_MARITL=[7, 7],
                A_SPOUSE=[0, 0],
                A_EXPRRP=[1, 4],
                PEPAR1=[0, 1],
                PEPAR2=[0, 0],
                A_ENRLW=[2, 1],
                A_HSCOL=[0, 2],
                A_FTPT=[0, 1],
                WSAL_VAL=[50000, 10000],
            )
        ),
        year=2024,
        household_weights=on.weights_for("household"),
    )
    for column in ("person_tax_unit_id", "tax_unit_role_input"):
        assert rows[column].tolist() == cps.table("person")[column].tolist()


@pytest.mark.parametrize(
    "members,roles",
    [
        ([_PARENT, (25, 20, None, 5, 10000)], "HH"),
        ([_PARENT, (25, 20, 10, 5, 10000)], "HH"),
        ([_PARENT, (25, 23, 15, 5, 10000), (25, 24, 15, 5, 10000)], "HDH"),
        ([_PARENT, (25, 19, 14, 5, 10000), (25, 22, 16, 5, 10000)], "HDD"),
        ([_PARENT, (25, 21, 15, 5, 30000)], "HD"),
        ([(20, 45, None, 1, 50000), (21, 45, None, 1, 50000), _COLLEGE], "HSD"),
        ([_PARENT, (25, 21, 15, 1, 10000), (32, 21, None, 1, 10000)], "HHH"),
        ([(20, 21, 15, 5, 10000), (29, 45, None, 5, 50000)], "HH"),
        ([(38, 20, 15, 5, 10000)], "H"),
        ([_PARENT, (25, 21, 15, 5, 10000), (30, 0, None, 5, 0)], "HDD"),
        # microunit 0.1.0 leaves adult siblings and grandchildren independent.
        *[([_PARENT, (rel, 20, 15, 5, 10000)], "HH") for rel in (22, 34, 36, 28, 30)],
    ],
)
def test_school_microunit_010(tmp_path, members, roles):
    frame, meta = build_acs_pums_unit_frame(
        _school_home(tmp_path, members), student_rule=True
    )
    assert "".join(frame.table("person").tax_unit_role_input.str[0]) == roles
    assert len(frame.table("tax_unit")) == roles.count("H")
    if "S" in roles:
        assert frame.table("tax_unit").filing_status_input.tolist() == ["JOINT"]
    if members[0][1] == 21:
        assert meta["student_rule"]["unclaimed_19_23"]["20"]["records"] == 1
    if members[1:2] == [(25, 21, 15, 1, 10000)]:
        assert meta["student_rule"]["married_excluded"]["records"] == 1


@pytest.mark.parametrize("grade", [0, 17, 3.5, "invalid", "missing"])
def test_school_invalid(tmp_path, grade):
    source = (
        _source(tmp_path)
        if grade == "missing"
        else _school_home(tmp_path, [_PARENT, (25, 20, grade, 5, 0)])
    )
    build_acs_pums_unit_frame(source)
    with pytest.raises(ValueError, match="SCHG"):
        build_acs_pums_unit_frame(source, student_rule=True)


@pytest.mark.parametrize(
    "members,expected",
    [
        (
            [
                (20, 55, None, 1, 50000),
                (21, 55, None, 1, 50000),
                (26, 5, 2, 5, 0),
                (27, 30, None, 5, 50000),
            ],
            [2, 2, 3, 3],
        ),
        ([_PARENT, _COLLEGE], [1, 3]),
        ([_PARENT, (34, 30, None, 5, 50000)], [0, 3]),
    ],
)
def test_school_own_children(tmp_path, members, expected):
    from microcosm.build.us_runtime.acs_local_student_flag import with_acs_own_children

    frame, _ = build_acs_pums_unit_frame(_school_home(tmp_path, members))
    rows = frame.table("person").assign(own_children_in_household=3)
    result, receipt = with_acs_own_children(frame.replace_tables(person=rows))
    pd.testing.assert_frame_equal(
        result.table("person"), rows.assign(own_children_in_household=expected)
    )
    changed = expected.count(expected[0])
    assert receipt == {
        "changed": changed,
        "transitions": [{"old": 3, "new": expected[0], "records": changed}],
    }


def test_school_comparison(tmp_path, capsys):
    import json

    from tools.compare_us_acs_student_rule import main

    source = _school_home(tmp_path, [_PARENT, _COLLEGE])
    main(
        [
            str(source.household_zip),
            str(source.person_zip),
            "--max-households",
            "1",
            "--output",
            str(tmp_path / "counts"),
        ]
    )
    report = json.loads((tmp_path / "counts.json").read_text())
    assert report["tax units"]["before"]["weighted"] == 20.0000
    assert report["06 tax units"]["after"]["weighted"] == 10.0000
    assert report["06 dependents 19-23"] == report["dependents 20"]
    assert report["dependents 20"]["after"]["weighted"] == 10.0000
    assert report["units HEAD_OF_HOUSEHOLD, 1 dependents"]["after"]["records"] == 1
    assert "06 tax units" in (tmp_path / "counts.txt").read_text()
    assert not capsys.readouterr().out
