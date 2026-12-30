from __future__ import annotations

import warnings
from collections.abc import Callable
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from microcosm.build.us_runtime.puf_support import (
    PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID,
    clone_us_frame_for_puf_support,
)
from microcosm.build.us_runtime.spine_assembly import assemble_spines
from microcosm.build.us_runtime.support_provenance import (
    PUF_TAX_DETAIL_CLONE_INDEX,
    SPINE_ASSEMBLY_MANIFEST_KEY,
    spine_provenance_counts,
    spine_source_id_column,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
    validate_assembly_provenance,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights


def _asec_frame() -> Frame:
    return Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray([1, 2], dtype=np.int64),
                    "person_household_id": np.asarray([10, 20], dtype=np.int64),
                    "person_tax_unit_id": np.asarray([100, 200], dtype=np.int64),
                    "person_spm_unit_id": np.asarray([1_000, 2_000], dtype=np.int64),
                    "person_family_id": np.asarray([10_000, 20_000], dtype=np.int64),
                    "person_marital_unit_id": np.asarray(
                        [100_000, 200_000], dtype=np.int64
                    ),
                    "age": np.asarray([30, 40], dtype=np.int64),
                    "asec_measured_income": np.asarray([10.0, 20.0]),
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([10, 20], dtype=np.int64),
                    "state_fips": np.asarray([6, 36], dtype=np.int64),
                }
            ),
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": np.asarray([100, 200], dtype=np.int64)}
            ),
            "spm_unit": pd.DataFrame(
                {"spm_unit_id": np.asarray([1_000, 2_000], dtype=np.int64)}
            ),
            "family": pd.DataFrame(
                {"family_id": np.asarray([10_000, 20_000], dtype=np.int64)}
            ),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": np.asarray([100_000, 200_000], dtype=np.int64)}
            ),
        },
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([100.0, 300.0]),
                WeightKind.DESIGN,
            )
        },
        pd.Series(["asec_2024", "asec_2023"], dtype=object),
    )


def _acs_frame(*, age_dtype: str = "int64") -> Frame:
    return Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray([1], dtype=np.int64),
                    "person_household_id": np.asarray([10], dtype=np.int64),
                    "person_tax_unit_id": np.asarray([100], dtype=np.int64),
                    "person_spm_unit_id": np.asarray([1_000], dtype=np.int64),
                    "person_family_id": np.asarray([10_000], dtype=np.int64),
                    "person_marital_unit_id": np.asarray([100_000], dtype=np.int64),
                    "age": np.asarray([50], dtype=age_dtype),
                    "acs_measured_income": np.asarray([30.0]),
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([10], dtype=np.int64),
                    "state_fips": np.asarray([12], dtype=np.int64),
                    "puma": pd.Series(["1200101"], dtype=object),
                }
            ),
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": np.asarray([100], dtype=np.int64)}
            ),
            "spm_unit": pd.DataFrame(
                {"spm_unit_id": np.asarray([1_000], dtype=np.int64)}
            ),
            "family": pd.DataFrame({"family_id": np.asarray([10_000], dtype=np.int64)}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": np.asarray([100_000], dtype=np.int64)}
            ),
        },
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([50.0]),
                WeightKind.CALIBRATED,
            )
        },
        pd.Series(["acs_2024_1yr"], dtype=object),
    )


def _snapshot(frame: Frame) -> tuple[dict[str, pd.DataFrame], pd.Series, np.ndarray]:
    return (
        {entity: frame.table(entity).copy(deep=True) for entity in frame.entities},
        frame.strata.copy(deep=True),
        frame.weights_for("household").values.copy(),
    )


def _with_structural_ids(frame: Frame, ids: list[int]) -> Frame:
    values = np.asarray(ids, dtype=np.int64)
    tables = {entity: frame.table(entity).copy(deep=True) for entity in frame.entities}
    person = tables[US_SCHEMA.person_entity]
    person[US_SCHEMA.person_id_column] = values
    for entity in US_SCHEMA.group_entities:
        tables[entity][US_SCHEMA.entity_id_column(entity)] = values
        person[US_SCHEMA.membership_column(entity)] = values
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
    )


def test_assemble_spines__combines_raw_sources_before_operators() -> None:
    asec = _asec_frame()
    acs = _acs_frame()
    asec_before = _snapshot(asec)
    acs_before = _snapshot(acs)

    result = assemble_spines(
        {"acs": acs, "asec": asec},
        household_mass_shares={"asec": 0.75, "acs": 0.25},
    )

    assert result.n("person") == 3
    assert result.weights_for("household").kind is WeightKind.IMPORTANCE
    np.testing.assert_allclose(
        result.weights_for("household").values,
        np.asarray([75.0, 225.0, 100.0]),
    )
    assert result.weights_for("household").total == pytest.approx(400.0)
    assert result.strata.tolist() == ["asec_2024", "asec_2023", "acs_2024_1yr"]

    person = result.table("person")
    assert person["person_id"].tolist() == [1, 2, 3]
    assert person["person_household_id"].tolist() == [10, 20, 21]
    assert person["age"].tolist() == [30, 40, 50]
    assert person["asec_measured_income"].tolist()[:2] == [10.0, 20.0]
    assert np.isnan(person["asec_measured_income"].iloc[2])
    assert np.isnan(person["acs_measured_income"].iloc[0])
    assert np.isnan(person["acs_measured_income"].iloc[1])
    assert person["acs_measured_income"].iloc[2] == 30.0
    assert person["asec_measured_income"].dtype == np.dtype(np.float64)
    assert person["acs_measured_income"].dtype == np.dtype(np.float64)

    for entity in US_SCHEMA.entities:
        table = result.table(entity)
        channel = support_channel_column(entity)
        source_id = support_source_id_column(entity)
        spine_source_id = spine_source_id_column(entity)
        clone_index = support_clone_index_column(entity)
        assert set(table[channel]) == {"asec", "acs"}
        assert table[clone_index].eq(0).all()
        assert table[source_id].equals(table[US_SCHEMA.entity_id_column(entity)])
        acs_rows = table[channel].eq("acs")
        assert table.loc[acs_rows, spine_source_id].tolist() == [
            _acs_frame().table(entity)[US_SCHEMA.entity_id_column(entity)].iloc[0]
        ]

    for frame, snapshot in ((asec, asec_before), (acs, acs_before)):
        tables, strata, weights = snapshot
        for entity in frame.entities:
            assert_frame_equal(frame.table(entity), tables[entity])
        assert_series_equal(frame.strata, strata)
        np.testing.assert_array_equal(frame.weights_for("household").values, weights)

    assert len(result.mass_log) == 2
    assert [record.new_total for record in result.mass_log] == pytest.approx(
        [300.0, 100.0]
    )
    assert all(
        "pre-operator spine assembly" in record.reason for record in result.mass_log
    )


def test_assemble_spines__accepts_a_future_source_channel() -> None:
    result = assemble_spines(
        {"asec": _asec_frame(), "future_survey": _acs_frame()},
        household_mass_shares={"asec": 0.5, "future_survey": 0.5},
    )

    assert set(result.table("household")["household_support_channel"]) == {
        "asec",
        "future_survey",
    }


def test_assembly_manifest_is_immutable_and_detects_channel_forgery() -> None:
    assembled = assemble_spines(
        {"asec": _asec_frame(), "acs": _acs_frame()},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    manifest = assembled.metadata[SPINE_ASSEMBLY_MANIFEST_KEY]
    with pytest.raises(TypeError):
        manifest["channels"] = ("forged_source",)

    person = assembled.table("person")
    person.loc[0, "person_support_channel"] = "forged_source"
    assembled = assembled.replace_tables(person=person)
    with pytest.raises(ValueError, match="assembly manifest.*unknown channel"):
        validate_assembly_provenance(
            assembled,
            boundary="test assembly output",
        )


def test_assembly_manifest_detects_declared_channel_count_drift() -> None:
    assembled = assemble_spines(
        {"asec": _asec_frame(), "acs": _acs_frame()},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    person = assembled.table("person")
    person.loc[0, "person_support_channel"] = "acs"
    assembled = assembled.replace_tables(person=person)

    with pytest.raises(
        ValueError,
        match="native row counts drifted from the assembly manifest",
    ):
        validate_assembly_provenance(
            assembled,
            boundary="test assembly output",
        )


def test_assembly_manifest_detects_cross_grain_channel_disagreement() -> None:
    assembled = assemble_spines(
        {"asec": _asec_frame(), "acs": _acs_frame()},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    person = assembled.table("person")
    # Preserve every per-channel count while assigning two people to the
    # opposite source from their linked households.
    person.loc[[0, 2], "person_support_channel"] = ["acs", "asec"]
    assembled = assembled.replace_tables(person=person)

    with pytest.raises(ValueError, match="cross-grain.*person/household"):
        validate_assembly_provenance(
            assembled,
            boundary="test assembly output",
        )


def _cloned_assembly() -> Frame:
    return clone_us_frame_for_puf_support(
        assemble_spines(
            {"asec": _asec_frame(), "acs": _acs_frame()},
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )
    )


_ASSEMBLY_PROVENANCE_READERS = pytest.mark.parametrize(
    "reader",
    [validate_assembly_provenance, spine_provenance_counts],
    ids=["validate", "counts"],
)


@_ASSEMBLY_PROVENANCE_READERS
@pytest.mark.parametrize(
    "bad_index",
    [np.inf, -np.inf, np.nan, 1.5, -1.0, 2.0**63],
    ids=[
        "inf",
        "negative_inf",
        "nan",
        "non_integer",
        "negative_float",
        "float_past_int64",
    ],
)
def test_assembly_provenance_rejects_malformed_clone_indices_before_casting(
    reader: Callable[..., object],
    bad_index: float,
) -> None:
    # Corrupt a PUF-detail copy rather than a native row, so the frozen
    # native-row counts still match: only clone-index validation can refuse.
    # Before #992's gate fix, +inf here passed validation and the receipt
    # counter then died in an opaque pandas cast.
    cloned = _cloned_assembly()
    person = cloned.table("person")
    column = support_clone_index_column("person")
    copy_row = person.index[person[column].eq(PUF_TAX_DETAIL_CLONE_INDEX)][0]
    person[column] = person[column].astype(np.float64)
    person.loc[copy_row, column] = bad_index
    cloned = cloned.replace_tables(person=person)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(
            ValueError,
            match=(
                r"test assembly output: assembly manifest provenance column "
                r"'person_support_clone_index' must contain nonnegative integers "
                r"\(finite and representable as int64\)"
            ),
        ):
            reader(cloned, boundary="test assembly output")


def test_assembly_provenance_readers_accept_integral_float_clone_indices() -> None:
    cloned = _cloned_assembly()
    baseline = spine_provenance_counts(cloned, boundary="test assembly output")
    person_counts = baseline["person"]["by_clone_index"]
    assert person_counts == {"0": 3, "1": 3}

    for entity in cloned.entities:
        table = cloned.table(entity)
        column = support_clone_index_column(entity)
        table[column] = table[column].astype(np.float64)
        cloned = cloned.replace_tables(**{entity: table})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert validate_assembly_provenance(
            cloned,
            boundary="test assembly output",
        )
        assert (
            spine_provenance_counts(cloned, boundary="test assembly output") == baseline
        )


@pytest.mark.parametrize(
    ("spines", "shares", "match"),
    [
        (
            {"asec": _asec_frame()},
            {"asec": 1.0},
            "at least two peer",
        ),
        (
            {"asec": _asec_frame(), "puf_tax_detail": _acs_frame()},
            {"asec": 0.5, "puf_tax_detail": 0.5},
            "clone operator channel",
        ),
        (
            {"asec": _asec_frame(), "acs": _acs_frame()},
            {"asec": 1.0},
            "keys must exactly match",
        ),
        (
            {"asec": _asec_frame(), "acs": _acs_frame()},
            {"asec": 0.6, "acs": 0.5},
            "sum to one",
        ),
    ],
)
def test_assemble_spines__rejects_invalid_contracts(
    spines: dict[str, Frame],
    shares: dict[str, float],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        assemble_spines(spines, household_mass_shares=shares)


def test_assemble_spines__rejects_shared_dtype_mismatch() -> None:
    with pytest.raises(ValueError, match="identical dtypes.*age"):
        assemble_spines(
            {"asec": _asec_frame(), "acs": _acs_frame(age_dtype="float64")},
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )


def test_assemble_spines__string_storage_mismatch_is_named_in_the_error() -> None:
    """Divergent pandas string storages must be visible in the refusal.

    Both python- and pyarrow-backed 'str' dtypes print identically under
    str(); the first full-scale run failed with an error whose two sides both
    read 'str'. The refusal must render repr so the storages are legible.
    """

    pytest.importorskip("pyarrow")

    def _with_probe(frame: Frame, storage: str, value: str) -> Frame:
        tables = {entity: frame.table(entity).copy() for entity in frame.entities}
        person = tables["person"]
        person["stacked_probe_label"] = pd.Series(
            [value] * len(person),
            index=person.index,
        ).astype(pd.StringDtype(storage=storage, na_value=np.nan))
        return Frame(
            tables,
            US_SCHEMA,
            {"household": frame.weights_for("household")},
            frame.strata,
        )

    with pytest.raises(
        ValueError, match="identical dtypes.*stacked_probe_label"
    ) as excinfo:
        assemble_spines(
            {
                "asec": _with_probe(_asec_frame(), "python", "x"),
                "acs": _with_probe(_acs_frame(), "pyarrow", "y"),
            },
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )
    message = str(excinfo.value)
    # The python-backed side names its storage explicitly; pandas omits the
    # storage kwarg from the repr of the environment-default (pyarrow) side.
    # Both reprs must appear and must differ — under str() both sides
    # rendered as 'str' and the mismatch was unreadable.
    asec_repr = repr(pd.StringDtype(storage="python", na_value=np.nan))
    acs_repr = repr(pd.StringDtype(storage="pyarrow", na_value=np.nan))
    assert asec_repr != acs_repr
    assert asec_repr in message
    assert acs_repr in message


def test_assemble_spines__owns_support_provenance() -> None:
    asec = _asec_frame()
    tables = {entity: asec.table(entity).copy() for entity in asec.entities}
    tables["person"]["person_source_id"] = tables["person"]["person_id"]
    pretagged = Frame(
        tables,
        US_SCHEMA,
        {"household": asec.weights_for("household")},
        asec.strata,
    )

    with pytest.raises(ValueError, match="provenance owner"):
        assemble_spines(
            {"asec": pretagged, "acs": _acs_frame()},
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )


def test_assemble_spines__rejects_negative_source_ids_before_clone() -> None:
    negative = _with_structural_ids(_asec_frame(), [-5, 95])
    positive = _with_structural_ids(_asec_frame(), [1, 2])

    with pytest.raises(
        ValueError,
        match=r"Spine 'asec'.*negative source IDs.*-5",
    ):
        assemble_spines(
            {"asec": negative, "acs": positive},
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )


def test_clone_safe_bound_is_the_documented_literal() -> None:
    """The bound is part of the assembly/clone composition contract:
    10**15 - 1 caps the decimal multiplier at 10**16, leaving clone
    indices up to 921 inside int64. A drifted constant must fail HERE —
    the payload-based tests below derive from the constant and cannot
    see it move (sol round-3 finding)."""

    assert PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID == 10**15 - 1


def test_remap_ids_raises_governed_error_instead_of_overflowing() -> None:
    """Direct _remap_ids regression: overflow-shaped inputs must raise
    the governed ValueError naming the bound, never OverflowError."""

    from microcosm.build.us_runtime.puf_support import _remap_ids

    with pytest.raises(ValueError, match=r"overflow int64.*999999999999999"):
        _remap_ids(
            np.array([10**18], dtype="int64"),
            clone_index=9,
            id_multiplier=10**19,
        )


def test_assemble_spines__rejects_ids_above_the_clone_safe_bound() -> None:
    """Round-2 blocker: int64-valid IDs above the shared bound assembled
    fine, then overflowed the clone stage's decimal remap (OverflowError:
    'Python int too large to convert to C long'). Assembly now rejects
    them at the door, naming the shared constant's value."""

    oversized = _with_structural_ids(
        _asec_frame(),
        [1, PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID + 1],
    )
    low = _with_structural_ids(_asec_frame(), [1, 2])

    with pytest.raises(ValueError, match=r"clone-safe bound"):
        assemble_spines(
            {"asec": oversized, "acs": low},
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )


def test_assemble_then_clone_composes_at_the_clone_safe_bound() -> None:
    """The bound itself must compose: assembly accepts it and the clone
    remap stays inside int64 (multiplier 10**16, clone index 1)."""

    at_bound = _with_structural_ids(
        _asec_frame(), [1, PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID]
    )
    low = _with_structural_ids(_asec_frame(), [2, 3])
    assembled = assemble_spines(
        {"asec": at_bound, "acs": low},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )

    cloned = clone_us_frame_for_puf_support(assembled)

    for entity in US_SCHEMA.entities:
        id_column = US_SCHEMA.entity_id_column(entity)
        assert not cloned.table(entity)[id_column].duplicated().any()
        assert (cloned.table(entity)[id_column] >= 0).all()


def test_assemble_then_clone_composes_for_adversarial_nonnegative_ids() -> None:
    wide = _with_structural_ids(_asec_frame(), [5, 95])
    low = _with_structural_ids(_asec_frame(), [1, 2])
    assembled = assemble_spines(
        {"asec": wide, "acs": low},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )

    cloned = clone_us_frame_for_puf_support(assembled)

    for entity in US_SCHEMA.entities:
        id_column = US_SCHEMA.entity_id_column(entity)
        assert cloned.n(entity) == 2 * assembled.n(entity)
        assert not cloned.table(entity)[id_column].duplicated().any()


def test_clone_rejects_fractional_assembled_source_ids_without_truncation() -> None:
    assembled = assemble_spines(
        {"asec": _asec_frame(), "acs": _acs_frame()},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    person = assembled.table("person")
    person["person_source_id"] = person["person_source_id"].astype(np.float64)
    person.loc[0, "person_source_id"] = 1.5
    assembled = assembled.replace_tables(person=person)

    with pytest.raises(
        ValueError,
        match=r"Preassembled source IDs in 'person_source_id' must be integral",
    ):
        clone_us_frame_for_puf_support(assembled)


def test_three_spine_output_is_invariant_across_all_input_permutations() -> None:
    frames = {
        "asec": _asec_frame(),
        "acs": _acs_frame(),
        "future_survey": _acs_frame(),
    }
    shares = {"asec": 0.5, "acs": 0.25, "future_survey": 0.25}
    baseline: Frame | None = None
    seen_orders: set[tuple[str, ...]] = set()

    for order in permutations(frames):
        seen_orders.add(order)
        result = assemble_spines(
            {channel: frames[channel] for channel in order},
            household_mass_shares={channel: shares[channel] for channel in order},
        )
        if baseline is None:
            baseline = result
            continue
        for entity in US_SCHEMA.entities:
            assert_frame_equal(result.table(entity), baseline.table(entity))
        assert_series_equal(result.strata, baseline.strata)
        np.testing.assert_array_equal(
            result.weights_for("household").values,
            baseline.weights_for("household").values,
        )
        assert result.mass_log == baseline.mass_log

    assert len(seen_orders) == 6


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
def test_padded_integer_codes_round_trip_through_hdf(dtype, tmp_path):
    asec = _asec_frame()
    asec = asec.replace_tables(
        household=asec.table("household").assign(
            code=pd.Series([2**53, 1], dtype=dtype)
        )
    )
    acs = _acs_frame()
    acs = acs.replace_tables(
        household=acs.table("household").assign(other=pd.Series([pd.NA], dtype="Int64"))
    )
    assembled = assemble_spines(
        {"asec": asec, "acs": acs},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    codes = assembled.table("household")[["code", "other", "state_fips"]]
    assert codes["state_fips"].dtype == np.int64
    assert codes["other"].dtype == np.float64
    assert codes["other"].isna().all()
    assert_series_equal(codes["code"], pd.Series([2**53, 1, np.nan], name="code"))
    path = tmp_path / "codes.h5"
    codes.to_hdf(path, key="codes", format="table")
    assert_frame_equal(pd.read_hdf(path, key="codes"), codes)


@pytest.mark.parametrize("value", [-(2**53) - 1, 2**53 + 1, 2**64 - 1])
def test_padded_integer_codes_reject_precision_loss(value):
    acs = _acs_frame()
    acs = acs.replace_tables(person=acs.table("person").assign(raw_code=[value]))
    with pytest.raises(ValueError, match=r"raw_code.*2\*\*53"):
        assemble_spines(
            {"asec": _asec_frame(), "acs": acs},
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )


def _family_spine() -> Frame:
    frame = _acs_frame()
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = pd.concat([tables["person"]] * 3, ignore_index=True).assign(
        person_id=[1, 2, 3],
        age=[41, 40, 8],
        parent_1_id=[0, 0, 1],
        parent_2_id=[0, 0, 2],
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": frame.weights_for("household")},
        pd.Series(["acs_2024_1yr"] * 3),
    )


def test_padded_parent_ids_remain_exact_in_large_puf_clones():
    family = _family_spine()
    family = family.replace_tables(
        person=family.table("person").assign(
            person_id=[1, 2, PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID]
        )
    )
    assembled = assemble_spines(
        {"asec": family, "acs": _acs_frame()},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    people = clone_us_frame_for_puf_support(assembled).table("person")
    assert people["parent_1_id"].dtype == np.int64
    assert people["parent_1_id"].tolist() == [0, 0, 1, 0, 0, 0, 10**16 + 1, 0]


def test_overlapping_families_keep_both_parents_on_their_spine():
    assembled = assemble_spines(
        {"asec": _family_spine(), "acs": _family_spine()},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    people = assembled.table("person")
    assert people["person_id"].tolist() == [1, 2, 3, 4, 5, 6]
    assert people["parent_1_id"].tolist() == [0, 0, 1, 0, 0, 4]
    assert people["parent_2_id"].tolist() == [0, 0, 2, 0, 0, 5]
    assert people[spine_source_id_column("person")].tolist() == [1, 2, 3] * 2
