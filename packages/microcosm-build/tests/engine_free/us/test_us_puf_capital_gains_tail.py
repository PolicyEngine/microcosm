"""US PUF capital-gains own-tail transfer tests."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import pickle
import warnings
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.puf_capital_gains_tail as tail_module
import microcosm.build.us_runtime.puf_interest_components as interest_module
from microcosm.build.donor_aging import (
    LEG_POSITIVE,
    AgingGroup,
    AnchorLeg,
    DonorAgingPlan,
    age_donor,
)
from microcosm.build.us_runtime.capital_gain_distributions import (
    load_capital_gain_distribution_shares,
)
from microcosm.build.us_runtime.puf_aggregate_records import (
    load_default_puf_aggregate_disaggregation_spec,
)
from microcosm.build.us_runtime.puf_capital_gains_tail import (
    PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN,
    PUF_CAPITAL_GAINS_TAIL_DONOR_AGI_BAND_COLUMN,
    PUF_CAPITAL_GAINS_TAIL_DONOR_FILING_STATUS_COLUMN,
    PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN,
    PUF_CAPITAL_GAINS_TAIL_DONOR_SYNTHETIC_COLUMN,
    PUF_CAPITAL_GAINS_TAIL_PERSON_COLUMNS,
    PUF_CAPITAL_GAINS_TAIL_POSITIVE_MASS_FIVE_X_TARGET,
    PUF_CAPITAL_GAINS_TAIL_QUANTILE,
    PUF_CAPITAL_GAINS_TAIL_TRANSFER_WEIGHT_COLUMN,
    assert_puf_capital_gains_tail_survives_selection,
    puf_capital_gains_tail_concentration_gate,
    select_puf_capital_gains_tail_donors,
    transfer_puf_capital_gains_tail,
    write_puf_capital_gains_tail_manifest,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_DONOR_SOURCE_ADJUSTED_GROSS_INCOME_COLUMN,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    clone_us_frame_for_puf_support,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.build.us_runtime.support_provenance import (
    spine_assembly_manifest,
    spine_source_id_column,
)
from microcosm.build.us_runtime.unit_placement import tax_unit_role_rank
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.fragmented_tables import (
    fragmentation_warning_messages,
    with_fragmented_table,
)
from test_support.microcosm_build.frame_contents import frame_contents_sha256
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _expanded_recipient_frame(roles: tuple[str, ...] = ("HEAD",)) -> Frame:
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_household_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_tax_unit_id": np.asarray([10, 20, 30, 40], dtype="int64"),
            "person_spm_unit_id": np.asarray([100, 200, 300, 400], dtype="int64"),
            "person_family_id": np.asarray(
                [1_000, 2_000, 3_000, 4_000],
                dtype="int64",
            ),
            "person_marital_unit_id": np.asarray(
                [10_000, 20_000, 30_000, 40_000],
                dtype="int64",
            ),
            "employment_income_before_lsr": [50_000.0, 80_000.0, 5_000.0, 9_000.0],
            "self_employment_income_before_lsr": [0.0, 2_000.0, 0.0, 1_000.0],
            "taxable_interest_income": [10.0, 20.0, 30.0, 40.0],
            "qualified_dividend_income": [0.0, 0.0, 0.0, 0.0],
            "non_qualified_dividend_income": [0.0, 0.0, 0.0, 0.0],
            "short_term_capital_gains": [100.0, -200.0, 300.0, -400.0],
            "long_term_capital_gains_before_response": [
                1_000.0,
                2_000.0,
                3_000.0,
                4_000.0,
            ],
            "long_term_capital_gains_on_collectibles": [1.0, 2.0, 3.0, 4.0],
            "non_sch_d_capital_gains": [5.0, 6.0, 7.0, 8.0],
            "charitable_cash_donations": 2.0,
            "charitable_non_cash_donations": 3.0,
        }
    )
    person = pd.concat(
        [
            person.assign(
                person_id=person["person_id"] + i * len(person),
                tax_unit_role_input=role,
            )
            for i, role in enumerate(roles)
        ],
        ignore_index=True,
    )
    tables = {
        "person": person,
        "household": pd.DataFrame(
            {
                "household_id": np.asarray([1, 2, 3, 4], dtype="int64"),
                "state_fips": [6, 36, 48, 12],
            }
        ),
        "tax_unit": pd.DataFrame(
            {
                "tax_unit_id": np.asarray([10, 20, 30, 40], dtype="int64"),
                "filing_status_input": ["JOINT", "SINGLE", "JOINT", "SINGLE"],
                "adjusted_gross_income": [50_000.0, 82_000.0, 5_000.0, 10_000.0],
                "income_tax": [4_000.0, 8_000.0, 0.0, 100.0],
                "unrecaptured_section_1250_gain": [10.0, 20.0, 30.0, 40.0],
            }
        ),
        "spm_unit": pd.DataFrame(
            {"spm_unit_id": np.asarray([100, 200, 300, 400], dtype="int64")}
        ),
        "family": pd.DataFrame(
            {"family_id": np.asarray([1_000, 2_000, 3_000, 4_000], dtype="int64")}
        ),
        "marital_unit": pd.DataFrame(
            {
                "marital_unit_id": np.asarray(
                    [10_000, 20_000, 30_000, 40_000],
                    dtype="int64",
                )
            }
        ),
    }
    base = Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([100.0, 300.0, 200.0, 400.0]),
                WeightKind.DESIGN,
            )
        },
        pd.Series(["a", "b", "c", "d"] * len(roles), name="stratum"),
    )
    return clone_us_frame_for_puf_support(base)


def test_tail_execution_identity_binds_resolved_spec_and_soi_asset(
    tmp_path: Path,
) -> None:
    baseline = tail_module.puf_capital_gains_tail_execution_inputs_identity()
    buckets = baseline["aggregate_disaggregation_spec"]["buckets"]
    assert [bucket["recid"] for bucket in buckets] == sorted(
        bucket["recid"] for bucket in buckets
    )

    source = interest_module.files("microcosm.build.us").joinpath(
        interest_module._SOURCE_ASSET
    )
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["agi_bands"][0]["total_interest_paid_amount"] += 1
    payload["agi_bands"][0]["investment_interest_amount"] += 1
    changed_asset = tmp_path / interest_module._SOURCE_ASSET
    changed_asset.write_text(json.dumps(payload), encoding="utf-8")
    changed = interest_module.puf_e19200_interest_components_asset_identity(
        changed_asset
    )

    soi = baseline["soi_e19200_agi_bands"]
    assert soi["asset_sha256"] != changed["asset_sha256"]
    assert soi["agi_bands"][0] != changed["agi_bands"][0]
    assert soi["runtime_agi_bands"]["agi_bands"] == soi["agi_bands"]
    assert len(soi["runtime_agi_bands"]["sha256"]) == 64


def test_tail_execution_identity_rejects_runtime_soi_band_asset_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed_first = dataclasses.replace(
        tail_module.US_PUF_E19200_AGI_BANDS[0],
        label="runtime-drift",
    )
    monkeypatch.setattr(
        tail_module,
        "US_PUF_E19200_AGI_BANDS",
        (changed_first, *tail_module.US_PUF_E19200_AGI_BANDS[1:]),
    )

    with pytest.raises(
        ValueError,
        match="runtime SOI AGI bands differ.*content-bound packaged asset",
    ):
        tail_module.puf_capital_gains_tail_execution_inputs_identity()


def _donor() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tax_unit_id": [10, 20, 1_000_001],
            "weight": [996.0, 3.0, 1.0],
            "filing_status_code": [1.0, 2.0, 1.0],
            PUF_DONOR_SOURCE_ADJUSTED_GROSS_INCOME_COLUMN: [
                100_000.0,
                5_000_000.0,
                10_000_000.0,
            ],
            "short_term_capital_gains": [0.0, -10_000_000.0, 5_000_000.0],
            "long_term_capital_gains_before_response": [
                100_000.0,
                100_000_000.0,
                75_000_000.0,
            ],
            "long_term_capital_gains_on_collectibles": [
                0.0,
                2_000_000.0,
                1_000_000.0,
            ],
            "non_sch_d_capital_gains": [0.0, 3_000_000.0, 0.0],
            "charitable_cash_donations": [8.0, 100.0, 0.0],
            "charitable_non_cash_donations": [9.0, 500.0, 0.0],
            "unrecaptured_section_1250_gain": [
                0.0,
                4_000_000.0,
                250_000.0,
            ],
        }
    )


def _assembled_native_recipient_frame() -> Frame:
    expanded = _expanded_recipient_frame()
    native = expanded.select(
        expanded.table("person")[support_clone_index_column("person")].eq(0).to_numpy()
    )
    tables = {entity: native.table(entity).copy() for entity in native.entities}
    for entity, table in tables.items():
        table[spine_source_id_column(entity)] = table[
            support_source_id_column(entity)
        ].to_numpy()
    return Frame(
        tables,
        native.schema,
        {
            "household": Weights(
                native.weights_for("household").values * 2.0,
                native.weights_for("household").kind,
            )
        },
        native.strata,
        mass_log=native.mass_log,
        metadata=spine_assembly_manifest(tables, channels=("asec", "acs")),
    )


def _partially_attached_recipient_frame() -> Frame:
    return clone_us_frame_for_puf_support(
        _assembled_native_recipient_frame(),
        clone_attachment_fraction=0.5,
        clone_attachment_seed=1,
    )


def _replace_entity_table(frame: Frame, entity: str, table: pd.DataFrame) -> Frame:
    tables = {name: frame.table(name).copy() for name in frame.entities}
    tables[entity] = table
    return Frame(
        tables,
        frame.schema,
        {name: frame.weights_for(name) for name in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _frame_digest(frame: Frame) -> str:
    """Hash every frame byte-bearing surface for pre-fix parity checks."""

    payload = (
        [(entity, frame.table(entity)) for entity in frame.entities],
        [
            (
                entity,
                frame.weights_for(entity).values,
                frame.weights_for(entity).kind.value,
            )
            for entity in frame.weighted_entities
        ],
        frame.strata,
        frame.mass_log,
    )
    return hashlib.sha256(pickle.dumps(payload, protocol=5)).hexdigest()


def _pre_652_all_adequate_reference_frame() -> Frame:
    """Run the pre-support-filter allocation path in the live test runtime."""

    frame = _expanded_recipient_frame()
    donor = _donor()
    tail, _selection = select_puf_capital_gains_tail_donors(donor)
    normalization = frame.weights_for("household").total / float(donor["weight"].sum())
    assigned_weights = tail["weight"].to_numpy(dtype=np.float64) * normalization
    candidates = tail_module._recipient_candidates(
        frame,
        maximum_transfer_weight=float(assigned_weights.max()),
        seed=567,
    )
    assignments = tail_module._assign_tail_donors(
        tail,
        assigned_weights=assigned_weights,
        candidates=candidates,
    )
    reference, _clone_receipt = tail_module._clone_and_transfer(frame, assignments)
    return reference


def _load_support_builder_module():
    root = _TEST_PATHS.repository
    path = root / "tools" / "build_us_puf_support_base.py"
    spec = importlib.util.spec_from_file_location("build_us_puf_support_base", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "roles",
    [
        ("DEPENDENT", "HEAD"),
        ("HEAD", "DEPENDENT"),
        ("DEPENDENT", "SPOUSE", "HEAD"),
        ("dependent", "head"),
        (b"HEAD", b"DEPENDENT"),
    ],
)
def test_tail_recipient_head_gets_person_amounts(
    roles: tuple[str | bytes, ...],
) -> None:
    donor = _donor()
    transferred, manifest = transfer_puf_capital_gains_tail(
        _expanded_recipient_frame(roles), donor, seed=567
    )
    person = transferred.table("person")
    donors = donor.set_index("tax_unit_id")
    assert manifest["record_count"] == 2
    head, spouse, dependent = 0, 1, 2
    for record in manifest["records"]:
        members = person.loc[
            person["person_tax_unit_id"].eq(record["tail_tax_unit_id"])
        ]
        originals = person.loc[
            person["person_tax_unit_id"].eq(record["recipient_tax_unit_id"])
        ].set_index("person_source_id")
        assert members["tax_unit_role_input"].tolist() == list(roles)
        ranks = tax_unit_role_rank(members["tax_unit_role_input"])
        assert members.loc[ranks == head, "person_id"].tolist() == [
            record["tail_person_id"]
        ]
        for rank, (_, member) in zip(ranks, members.iterrows(), strict=True):
            for column in PUF_CAPITAL_GAINS_TAIL_PERSON_COLUMNS:
                if rank == head:
                    expected = donors.at[record["donor_source_id"], column]
                elif rank == dependent and column in {
                    "short_term_capital_gains",
                    "long_term_capital_gains_before_response",
                }:
                    # The survey recorded these for the dependent, who keeps them.
                    expected = originals.at[member["person_source_id"], column]
                    assert expected != 0.0
                else:
                    assert rank in {spouse, dependent}
                    expected = 0.0
                assert member[column] == expected


def test_a_missing_gain_of_a_tail_dependent_reads_as_zero() -> None:
    frame = _expanded_recipient_frame(("HEAD", "DEPENDENT"))
    person = frame.table("person").copy()
    dependents = person["tax_unit_role_input"].eq("DEPENDENT")
    person.loc[dependents, "short_term_capital_gains"] = np.nan
    transferred, manifest = transfer_puf_capital_gains_tail(
        frame.replace_tables(person=person), _donor(), seed=567
    )
    tail_units = [record["tail_tax_unit_id"] for record in manifest["records"]]
    after = transferred.table("person")
    tail_dependents = after.loc[
        after["person_tax_unit_id"].isin(tail_units)
        & after["tax_unit_role_input"].eq("DEPENDENT")
    ]
    assert tail_dependents["short_term_capital_gains"].tolist() == [0.0, 0.0]


def _candidate_proxies(frame: Frame) -> pd.Series:
    candidates = tail_module._recipient_candidates(
        frame, maximum_transfer_weight=1.0, seed=567
    )
    return candidates.set_index("recipient_tax_unit_source_id")[
        ["recipient_agi_proxy", "recipient_agi_band_index"]
    ]


def test_tail_recipient_agi_proxy_adds_up_the_filers() -> None:
    # Everybody in a unit has the same amounts here, so a dependent who counted
    # would raise the proxy, and with it the band a donor is matched to.
    head = _candidate_proxies(_expanded_recipient_frame(("HEAD",)))
    couple = _candidate_proxies(_expanded_recipient_frame(("HEAD", "SPOUSE")))
    family = _candidate_proxies(
        _expanded_recipient_frame(("DEPENDENT", "SPOUSE", "HEAD", "DEPENDENT"))
    )
    assert head["recipient_agi_proxy"].tolist() == [51_110.0, 83_820.0, 8_330.0, 13_640]
    pd.testing.assert_frame_equal(family, couple)
    assert couple["recipient_agi_proxy"].eq(2.0 * head["recipient_agi_proxy"]).all()


def test_tail_host_band_limits_the_net_loss_once_per_return() -> None:
    frame = _expanded_recipient_frame(("HEAD", "SPOUSE"))
    people = frame.person.copy()
    short, long = PUF_CAPITAL_GAINS_TAIL_PERSON_COLUMNS[:2]
    people.loc[:, list(tail_module._RECIPIENT_AGI_PROXY_COLUMNS)] = 0.0
    heads = people["tax_unit_role_input"].eq("HEAD")
    people.loc[heads, "employment_income_before_lsr"] = 600_000.0
    people.loc[heads, long] = -500_000.0
    people.loc[~heads, short] = [0.0, 0.0, 498_000.0, 501_000.0] * 2
    people.loc[~heads, "tax_unit_role_input"] = [
        "SPOUSE",
        "DEPENDENT",
        "SPOUSE",
        "SPOUSE",
    ] * 2
    units = frame.table("tax_unit").copy()
    units["filing_status_input"] = ["JOINT", "SEPARATE", "JOINT", "JOINT"] * 2
    hosts = frame.replace_tables(person=people, tax_unit=units)

    candidates = _candidate_proxies(hosts)
    expected = np.array([597_000.0, 598_500.0, 598_000.0, 601_000.0])
    np.testing.assert_array_equal(candidates["recipient_agi_proxy"], expected)
    np.testing.assert_array_equal(
        candidates["recipient_agi_band_index"], tail_module._agi_band_indices(expected)
    )
    assert hosts.person.loc[heads, long].eq(-500_000.0).all()


def _recipients_by_origin(ages: list[float], origins: list[str]) -> Frame:
    """The four one-person tax units with these ages, from these surveys."""

    native = _assembled_native_recipient_frame()
    tables = {
        entity: native.table(entity).assign(**{support_channel_column(entity): origins})
        for entity in native.entities
    }
    tables["person"]["age"] = ages
    return clone_us_frame_for_puf_support(
        Frame(
            tables,
            native.schema,
            {"household": native.weights_for("household")},
            native.strata,
            metadata=spine_assembly_manifest(tables, channels=("asec", "acs")),
        )
    )


def test_a_unit_an_acs_child_heads_is_no_tail_recipient() -> None:
    def candidates(ages: list[float]) -> pd.DataFrame:
        return tail_module._recipient_candidates(
            _recipients_by_origin(ages, ["asec", "acs", "acs", "asec"]),
            maximum_transfer_weight=1.0,
            seed=567,
        )

    adults = candidates([40.0, 40.0, 40.0, 40.0])
    assert sorted(adults["recipient_tax_unit_source_id"]) == [10, 20, 30, 40]
    # Unit 20 is an ACS 14-year-old's, unit 30 an ACS 15-year-old's and unit 40 a
    # CPS 14-year-old's. Only the first one leaves, and nobody else's draw moves.
    pd.testing.assert_frame_equal(
        candidates([40.0, 14.0, 15.0, 14.0]),
        adults.loc[adults["recipient_tax_unit_source_id"].ne(20)].reset_index(
            drop=True
        ),
    )


def test_the_tail_never_lands_on_an_acs_child() -> None:
    donor = _donor()
    origins = ["acs"] * 4

    def single_recipient(ages: list[float]) -> tuple[int, pd.DataFrame]:
        transferred, manifest = transfer_puf_capital_gains_tail(
            _recipients_by_origin(ages, origins), donor, seed=567
        )
        (record,) = (
            record
            for record in manifest["records"]
            if record["donor_source_id"] == 1_000_001
        )
        person = transferred.table("person")
        holder = person.loc[person["person_id"].eq(record["tail_person_id"])].iloc[0]
        return int(holder[support_source_id_column("person")]), person

    # Units 20 and 40 are the single filers. Make a child of the one the single
    # donor lands on, and it lands on the other.
    first, _person = single_recipient([40.0] * 4)
    assert first in {2, 4}
    ages = [40.0] * 4
    ages[first - 1] = 14.0
    second, person = single_recipient(ages)
    assert second == ({2, 4} - {first}).pop()
    tail_people = person[support_clone_index_column("person")].eq(2)
    assert person.loc[tail_people, "age"].tolist() == [40.0, 40.0]


def test_tail_recipient_agi_proxy_needs_every_role() -> None:
    frame = _expanded_recipient_frame()
    person = frame.table("person")
    for broken in (
        person.drop(columns="tax_unit_role_input"),
        person.assign(tax_unit_role_input="PRIMARY"),
        person.assign(tax_unit_role_input=None),
    ):
        with pytest.raises(ValueError, match=r"tax_unit_role_input.*microcosm#2105"):
            _candidate_proxies(frame.replace_tables(person=broken))


@pytest.mark.parametrize("roles", [("DEPENDENT", "SPOUSE"), ("HEAD", "HEAD")])
def test_tail_recipient_head_must_be_unique(roles: tuple[str, str]) -> None:
    with pytest.raises(ValueError, match="#2100"):
        transfer_puf_capital_gains_tail(
            _expanded_recipient_frame(roles), _donor(), seed=567
        )


def test_tail_transfer_matches_full_and_partial_clone_attachments() -> None:
    assembled = _assembled_native_recipient_frame()
    full = clone_us_frame_for_puf_support(
        assembled,
        clone_attachment_fraction=1.0,
        clone_attachment_seed=1,
    )
    partial = _partially_attached_recipient_frame()

    assert tail_module._support_clone_multiplier(full) == 100_000
    assert tail_module._support_clone_multiplier(partial) == 100_000
    household = partial.table("household")
    clone_index = household[support_clone_index_column("household")]
    attached_sources = household.loc[
        clone_index.eq(1),
        support_source_id_column("household"),
    ].astype("int64")
    assert attached_sources.tolist() == [2, 3]

    transferred, manifest = transfer_puf_capital_gains_tail(
        partial,
        _donor(),
        seed=567,
    )

    assert manifest["record_count"] == 2
    assert manifest["clone"]["id_multiplier"] == 100_000
    partial.weights_for("household").assert_mass_conserved(
        transferred.weights_for("household")
    )


def test_support_clone_multiplier_rejects_unmatched_detail_source_id() -> None:
    partial = _partially_attached_recipient_frame()
    person = partial.table("person").copy()
    detail = person[support_clone_index_column("person")].eq(1)
    person.loc[person.index[detail][0], support_source_id_column("person")] = 999_999
    corrupted = _replace_entity_table(partial, "person", person)

    with pytest.raises(
        ValueError,
        match=(
            "PUF support person detail clone source IDs have no native match: "
            r"\[999999\]"
        ),
    ):
        tail_module._support_clone_multiplier(corrupted)


def test_support_clone_multiplier_rejects_duplicate_detail_source_id() -> None:
    partial = _partially_attached_recipient_frame()
    person = partial.table("person").copy()
    detail_positions = person.index[
        person[support_clone_index_column("person")].eq(1)
    ].tolist()
    source_id = support_source_id_column("person")
    person.loc[detail_positions[1], source_id] = person.loc[
        detail_positions[0], source_id
    ]
    corrupted = _replace_entity_table(partial, "person", person)

    with pytest.raises(
        ValueError,
        match="PUF support person detail clone source IDs are not unique",
    ):
        tail_module._support_clone_multiplier(corrupted)


def test_tail_selection_consumes_synthetic_eligibility() -> None:
    assert PUF_CAPITAL_GAINS_TAIL_QUANTILE == 0.995
    default_spec = load_default_puf_aggregate_disaggregation_spec()
    assert default_spec.synthetic_tail_support_eligible

    eligible, receipt = select_puf_capital_gains_tail_donors(
        _donor(),
        spec=default_spec,
    )
    assert eligible["tax_unit_id"].tolist() == [20, 1_000_001]
    assert receipt["comparison"] == "strictly_greater_than"
    assert receipt["quantile_boundary"] == 100_000.0
    assert receipt["boundary_source"] == "quantile"
    assert receipt["realized_boundary"] == 100_000.0
    assert receipt["next_reference_quantile"] == 0.999
    assert receipt["next_reference_boundary"] == 90_000_000.0
    assert receipt["recipient_topcode"] == 1_999_998.0
    assert receipt["tail_record_count"] == 2
    assert receipt["synthetic_tail_record_count"] == 1

    regular_only, regular_receipt = select_puf_capital_gains_tail_donors(
        _donor(),
        spec=dataclasses.replace(
            default_spec,
            synthetic_tail_support_eligible=False,
        ),
    )
    assert regular_only["tax_unit_id"].tolist() == [20]
    assert not regular_receipt["synthetic_tail_support_eligible"]
    assert regular_receipt["synthetic_tail_record_count"] == 0


@pytest.mark.parametrize(
    ("percentile", "rows"), [(100_000.0, [1, 2]), (1_999_998.0, [1])]
)
def test_tail_keeps_exact_donors_when_percentile_sets_cutoff(
    percentile: float, rows: list[int]
) -> None:
    donor = _donor()
    donor.loc[0, "long_term_capital_gains_before_response"] = percentile
    # Include a gain below the survey ceiling when the percentile allows it.
    donor.loc[2, "short_term_capital_gains"] = 0.0
    donor.loc[2, "long_term_capital_gains_before_response"] = 500_000.0
    tail, receipt = select_puf_capital_gains_tail_donors(donor)

    assert receipt["quantile_boundary"] == receipt["realized_boundary"] == percentile
    assert receipt["boundary_source"] == "quantile"
    pd.testing.assert_frame_equal(
        tail[donor.columns], donor.iloc[rows].reset_index(drop=True), check_exact=True
    )


def _donor_above_topcode() -> pd.DataFrame:
    donor = _donor()
    donor["weight"] = [993.0, 3.0, 3.0]
    donor.loc[0, "long_term_capital_gains_before_response"] = 1_999_998.0
    # One gain lies strictly between the topcode and the percentile.
    gap = donor.iloc[:1].assign(
        tax_unit_id=30, weight=1.0, long_term_capital_gains_before_response=1_999_999.0
    )
    return pd.concat([donor, gap], ignore_index=True)


def test_tail_selects_every_eligible_gain_strictly_above_topcode() -> None:
    donor = _donor_above_topcode()
    tail, receipt = select_puf_capital_gains_tail_donors(donor)

    assert receipt["quantile_boundary"] == 80_000_000.0
    assert receipt["realized_boundary"] == 1_999_998.0
    assert receipt["boundary_source"] == "recipient_topcode"
    pd.testing.assert_frame_equal(
        tail[donor.columns],
        donor.iloc[[1, 3, 2]].reset_index(drop=True),
        check_exact=True,
    )


def test_tail_caps_the_percentile_after_aging_net_gains() -> None:
    donor = _donor().assign(
        short_term_capital_gains=[-100_000.0, 500_000.0, 0.0],
        long_term_capital_gains_before_response=[1_600_000.0, 2_000_000.0, 2_500_000.0],
    )
    gains = ("short_term_capital_gains", "long_term_capital_gains_before_response")
    group = AgingGroup(
        "net_capital_gain", gains, (AnchorLeg(LEG_POSITIVE, 3_000_000.0),)
    )
    aged, _ = age_donor(
        donor,
        weights=donor["weight"],
        plan=DonorAgingPlan("synthetic", 2024, (group,)),
        columns=gains,
    )
    before, original = select_puf_capital_gains_tail_donors(donor)
    assert original["realized_boundary"] == 1_500_000.0
    assert before["tax_unit_id"].tolist() == [20, 1_000_001]

    tail, receipt = select_puf_capital_gains_tail_donors(aged)
    assert receipt["quantile_boundary"] == aged.loc[0, list(gains)].sum()
    assert receipt["quantile_boundary"] > receipt["realized_boundary"] == 1_999_998.0
    assert receipt["boundary_source"] == "recipient_topcode"
    pd.testing.assert_frame_equal(tail[aged.columns], aged, check_exact=True)


@pytest.mark.parametrize("reference", [1_999_997.0, 1_999_998.0])
def test_tail_refuses_upper_reference_at_or_below_topcode(reference: float) -> None:
    # The last record exceeds the ceiling but has too little weight to set q99.9.
    donor = _donor()
    donor.loc[1, "short_term_capital_gains"] = 0.0
    donor.loc[1, "long_term_capital_gains_before_response"] = reference
    with pytest.raises(ValueError, match=r"q0\.999=.*no longer exceeds"):
        select_puf_capital_gains_tail_donors(donor)


def test_tail_transfer_at_topcode_conserves_weights_and_validates_manifest() -> None:
    frame = _expanded_recipient_frame()
    transferred, manifest = transfer_puf_capital_gains_tail(
        frame, _donor_above_topcode(), seed=567
    )
    boundary = manifest["boundary"]
    assert boundary["boundary_source"] == "recipient_topcode"
    assert boundary["quantile_boundary"] == 80_000_000.0
    assert boundary["realized_boundary"] == 1_999_998.0
    assert {row["donor_source_id"] for row in manifest["records"]} == {
        20,
        30,
        1_000_001,
    }
    assert sum(row["assigned_weight"] for row in manifest["records"]) == 7.0
    assert manifest["weight_domain"]["assigned_tail_weight"] == 7.0
    assert manifest["weight_domain"]["skipped_tail_weight"] == 0.0
    frame.weights_for("household").assert_mass_conserved(
        transferred.weights_for("household")
    )
    digest = tail_module.validate_puf_capital_gains_tail_manifest(manifest)
    assert digest == manifest["manifest_sha256"]
    terminal = tail_module.puf_capital_gains_tail_terminal_support_receipt(manifest)
    assert terminal["tail_manifest_sha256"] == digest
    tail_module.validate_puf_capital_gains_tail_terminal_support_receipt(terminal)


def test_tail_transfer_splits_weights_and_copies_joint_vectors(
    tmp_path: Path,
) -> None:
    frame = _expanded_recipient_frame()
    person = frame.table("person").copy()
    clone_index = person[support_clone_index_column("person")]
    qbi_flag = pd.Series(pd.NA, index=person.index, dtype="boolean")
    qbi_flag.loc[clone_index.eq(1)] = [True, False, True, False]
    person["business_is_sstb"] = qbi_flag
    frame = _replace_entity_table(frame, "person", person)
    donor = _donor()
    before_household_weights = frame.weights_for("household")
    before_employment_mass = float(
        np.dot(
            frame.table("person")["employment_income_before_lsr"],
            frame.resolve_weights("person").values,
        )
    )
    before_tax_unit_masses = {
        column: float(
            np.dot(
                frame.table("tax_unit")[column],
                frame.resolve_weights("tax_unit").values,
            )
        )
        for column in ("adjusted_gross_income", "income_tax")
    }
    before_state_weights = (
        pd.Series(
            frame.weights_for("household").values,
            index=frame.table("household")["state_fips"],
        )
        .groupby(level=0)
        .sum()
    )

    transferred, manifest = transfer_puf_capital_gains_tail(
        frame,
        donor,
        seed=567,
    )
    repeated, repeated_manifest = transfer_puf_capital_gains_tail(
        frame,
        donor,
        seed=567,
    )

    assert manifest["manifest_sha256"] == repeated_manifest["manifest_sha256"]
    assert manifest["assignment_sha256"] == repeated_manifest["assignment_sha256"]
    pd.testing.assert_frame_equal(
        transferred.table("person"),
        repeated.table("person"),
    )
    np.testing.assert_array_equal(
        transferred.weights_for("household").values,
        repeated.weights_for("household").values,
    )

    before_household_weights.assert_mass_conserved(transferred.weights_for("household"))
    assert transferred.n("household") == frame.n("household") + 2
    assert transferred.n("person") == frame.n("person") + 2
    for group in US_SCHEMA.group_entities:
        assert transferred.n(group) == frame.n(group) + 2
    assert manifest["weight_domain"]["design_weight_normalization"] == 1.0
    assert manifest["weight_domain"]["assigned_tail_weight"] == 4.0
    assert manifest["clone"]["household_weight_difference"] == 0.0
    for group in US_SCHEMA.group_entities:
        assert manifest["clone"]["effective_group_weight_differences"][group] == 0.0
    assert manifest["carrier_reconciliation"]["passed"]
    assert manifest["carrier_reconciliation"]["observed_tail_tax_unit_count"] == 2
    assert set(
        manifest["carrier_reconciliation"]["maximum_absolute_differences"].values()
    ) == {0.0}
    assert manifest["joint_vector_policy"]["amount_scale"] == 1.0
    assert not manifest["joint_vector_policy"]["legs_scaled_independently"]

    after_employment_mass = float(
        np.dot(
            transferred.table("person")["employment_income_before_lsr"],
            transferred.resolve_weights("person").values,
        )
    )
    assert after_employment_mass == before_employment_mass
    for column, before_mass in before_tax_unit_masses.items():
        after_mass = float(
            np.dot(
                transferred.table("tax_unit")[column],
                transferred.resolve_weights("tax_unit").values,
            )
        )
        assert after_mass == before_mass
    after_state_weights = (
        pd.Series(
            transferred.weights_for("household").values,
            index=transferred.table("household")["state_fips"],
        )
        .groupby(level=0)
        .sum()
    )
    pd.testing.assert_series_equal(after_state_weights, before_state_weights)

    person = transferred.table("person")
    tax_unit = transferred.table("tax_unit")
    household = transferred.table("household")
    transferred_clone_index = person[support_clone_index_column("person")]
    transferred_flag = person["business_is_sstb"]
    assert pd.api.types.is_bool_dtype(transferred_flag.dtype)
    assert transferred_flag.loc[transferred_clone_index.eq(0)].isna().all()
    assert transferred_flag.loc[transferred_clone_index.eq(1)].notna().all()
    source_id_column = support_source_id_column("person")
    detail_flag_by_source = pd.Series(
        transferred_flag.loc[transferred_clone_index.eq(1)].array,
        index=person.loc[transferred_clone_index.eq(1), source_id_column],
    )
    tail_flag = transferred_flag.loc[transferred_clone_index.eq(2)]
    expected_tail_flag = person.loc[
        transferred_clone_index.eq(2), source_id_column
    ].map(detail_flag_by_source)
    pd.testing.assert_series_equal(
        tail_flag.reset_index(drop=True),
        expected_tail_flag.reset_index(drop=True),
        check_names=False,
    )
    for record in manifest["records"]:
        tail_tax_unit_id = record["tail_tax_unit_id"]
        tail_household_id = record["tail_household_id"]
        tail_people = person.loc[person["person_tax_unit_id"] == tail_tax_unit_id]
        assert len(tail_people) == 1
        for column in tail_module._GAIN_PERSON_COLUMNS:
            assert tail_people[column].sum() == record["joint_vector"][column]
        tail_tax_unit = tax_unit.loc[tax_unit["tax_unit_id"] == tail_tax_unit_id]
        assert len(tail_tax_unit) == 1
        assert bool(tail_tax_unit[PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN].iloc[0])
        assert (
            tail_tax_unit[PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN].iloc[0]
            == record["donor_source_id"]
        )
        assert (
            bool(tail_tax_unit[PUF_CAPITAL_GAINS_TAIL_DONOR_SYNTHETIC_COLUMN].iloc[0])
            == record["donor_is_synthetic"]
        )
        assert (
            tail_tax_unit[PUF_CAPITAL_GAINS_TAIL_DONOR_FILING_STATUS_COLUMN].iloc[0]
            == record["donor_filing_status_code"]
        )
        assert (
            tail_tax_unit[PUF_CAPITAL_GAINS_TAIL_DONOR_AGI_BAND_COLUMN].iloc[0]
            == record["donor_agi_band_index"]
        )
        assert (
            tail_tax_unit[PUF_CAPITAL_GAINS_TAIL_TRANSFER_WEIGHT_COLUMN].iloc[0]
            == record["assigned_weight"]
        )
        assert (
            tail_tax_unit["unrecaptured_section_1250_gain"].iloc[0]
            == record["joint_vector"]["unrecaptured_section_1250_gain"]
        )
        assert (
            tail_tax_unit["filing_status_input"].iloc[0]
            == record["donor_filing_status"]
        )
        tail_household = household.loc[household["household_id"] == tail_household_id]
        assert len(tail_household) == 1
        assert (
            tail_household[support_channel_column("household")].iloc[0]
            == PUF_TAX_DETAIL_SUPPORT_CHANNEL
        )
        assert tail_household[support_clone_index_column("household")].iloc[0] == 2
        assert record["recipient_household_weight_before"] == (
            record["recipient_household_weight_after"] + record["assigned_weight"]
        )

    for column in (
        "short_term_capital_gains",
        "long_term_capital_gains_before_response",
    ):
        reconciliation = manifest["signed_leg_reconciliation"][column]
        assert reconciliation["difference"] == 0.0
        assert (
            reconciliation["expected_frame_weighted_signed_mass"]
            == (reconciliation["transferred_frame_weighted_signed_mass"])
        )
    assert manifest["tail_concentration_gate"]["passed"]
    assert manifest["frame_after_stage_concentration_gate"]["passed"]
    after_receipt = manifest["tail_distribution_receipts"]["frame_after_stage"]
    assert after_receipt["positive_mass_five_x_target"] == (
        PUF_CAPITAL_GAINS_TAIL_POSITIVE_MASS_FIVE_X_TARGET
    )
    assert after_receipt["positive_mass_five_x_headroom"] == (
        after_receipt["positive_mass_five_x_ceiling"]
        - PUF_CAPITAL_GAINS_TAIL_POSITIVE_MASS_FIVE_X_TARGET
    )
    assert after_receipt["positive_mass_five_x_target_exceeded"] == (
        after_receipt["positive_mass_five_x_ceiling"]
        > PUF_CAPITAL_GAINS_TAIL_POSITIVE_MASS_FIVE_X_TARGET
    )
    assert (
        manifest["tail_distribution_receipts"]["donor"]["conditional_positive_mean"]
        == manifest["tail_distribution_receipts"]["frame_transferred"][
            "conditional_positive_mean"
        ]
    )

    manifest_path = tmp_path / "tail.manifest.json"
    file_sha = write_puf_capital_gains_tail_manifest(manifest_path, manifest)
    assert file_sha == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    first_bytes = manifest_path.read_bytes()
    repeated_sha = write_puf_capital_gains_tail_manifest(
        manifest_path,
        repeated_manifest,
    )
    assert repeated_sha == file_sha
    assert manifest_path.read_bytes() == first_bytes

    tampered = json.loads(first_bytes)
    tampered["records"][0]["tail_person_id"] += 1
    tampered_payload = dict(tampered)
    tampered_payload.pop("manifest_sha256")
    tampered["manifest_sha256"] = hashlib.sha256(
        json.dumps(
            tampered_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
    ).hexdigest()
    with pytest.raises(ValueError, match="assignment SHA mismatch"):
        write_puf_capital_gains_tail_manifest(manifest_path, tampered)


def test_thin_filing_status_is_named_counted_and_not_attached() -> None:
    """A thin status is skipped whole while an adequate peer still attaches."""

    frame = _expanded_recipient_frame()
    donor = _donor()
    donor.loc[donor["tax_unit_id"].eq(20), "filing_status_code"] = 3.0

    transferred, manifest = transfer_puf_capital_gains_tail(
        frame,
        donor,
        seed=567,
    )

    support = manifest["recipient_support"]
    by_status = {receipt["filing_status"]: receipt for receipt in support["strata"]}
    assert support["insufficient_support_stratum_count"] == 1
    assert support["insufficient_support_strata"] == ["SEPARATE"]
    assert by_status["SEPARATE"] == {
        "filing_status_code": 3,
        "filing_status": "SEPARATE",
        "status": "insufficient_support",
        "observed_count": 0,
        "required_minimum": 1,
        "attached_donor_count": 0,
        "skipped_donor_count": 1,
    }
    assert by_status["SINGLE"]["status"] == "attached"
    assert by_status["SINGLE"]["observed_count"] == 2
    assert by_status["SINGLE"]["required_minimum"] == 1
    assert by_status["SURVIVING_SPOUSE"]["status"] == "not_applicable"
    assert manifest["record_count"] == 1
    assert {record["donor_filing_status"] for record in manifest["records"]} == {
        "SINGLE"
    }
    assert transferred.n("household") == frame.n("household") + 1


def test_tail_transfer_leaves_its_input_frame_unchanged() -> None:
    """The transfer reads the input's tables without copying them."""

    frame = _expanded_recipient_frame()
    before = frame_contents_sha256(frame)

    transfer_puf_capital_gains_tail(frame, _donor(), seed=567)

    assert frame_contents_sha256(frame) == before


def test_tail_transfer_of_a_table_in_many_blocks_gives_no_fragmentation_warning() -> (
    None
):
    """The tables the transfer writes keep the input's blocks, one per added column."""

    frame = with_fragmented_table(_expanded_recipient_frame(), "tax_unit")

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        transfer_puf_capital_gains_tail(frame, _donor(), seed=567)

    assert fragmentation_warning_messages(recorded) == []


def test_adequate_strata_match_pre_fix_frame_bytes() -> None:
    """All-adequate fixtures preserve the exact pre-#652 allocation bytes."""

    transferred, manifest = transfer_puf_capital_gains_tail(
        _expanded_recipient_frame(),
        _donor(),
        seed=567,
    )

    # Pandas' pickle bytes vary across supported runtime versions, so compare
    # against the exact pre-#652 path under the same runtime instead of blessing
    # one environment's pickle digest.
    assert _frame_digest(transferred) == _frame_digest(
        _pre_652_all_adequate_reference_frame()
    )
    assert manifest["assignment_sha256"] == (
        "1b2262da65fa851e0a990ca9f04dee661de0145724f82aef679557bc92418937"
    )
    assert manifest["recipient_support"]["insufficient_support_strata"] == []


def test_tail_support_receipt_tampering_fails_closed() -> None:
    """Rehashing only the envelope cannot launder a changed support count."""

    _transferred, manifest = transfer_puf_capital_gains_tail(
        _expanded_recipient_frame(),
        _donor(),
        seed=567,
    )
    tampered = json.loads(json.dumps(manifest))
    tampered["recipient_support"]["strata"][0]["observed_count"] += 1
    tampered.pop("manifest_sha256")
    tampered["manifest_sha256"] = tail_module._canonical_sha256(tampered)

    with pytest.raises(ValueError, match="recipient-support SHA mismatch"):
        tail_module.validate_puf_capital_gains_tail_manifest(tampered)


def test_tail_transfer_rejects_group_membership_crossing_households() -> None:
    frame = _expanded_recipient_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    person = tables["person"]
    puf = person[support_channel_column("person")].eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL)
    shared_family_id = int(person.loc[puf, "person_family_id"].iloc[0])
    person.loc[puf, "person_family_id"] = shared_family_id
    referenced_family_ids = set(person["person_family_id"].astype("int64"))
    tables["family"] = tables["family"].loc[
        tables["family"]["family_id"].isin(referenced_family_ids)
    ]
    invalid = Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )

    with pytest.raises(ValueError, match="family membership crosses"):
        transfer_puf_capital_gains_tail(invalid, _donor(), seed=567)


def test_transfer_reconciliation_reads_materialized_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_clone = tail_module._clone_and_transfer

    def corrupt_clone(frame, assignments):
        transferred, receipt = real_clone(frame, assignments)
        person = transferred.table("person")
        tail = person[support_clone_index_column("person")].eq(2)
        position = person.index[tail][0]
        person.loc[position, "short_term_capital_gains"] += 1.0
        transferred = transferred.replace_tables(person=person)
        return transferred, receipt

    monkeypatch.setattr(tail_module, "_clone_and_transfer", corrupt_clone)

    with pytest.raises(
        AssertionError,
        match="materialized carrier changed short_term_capital_gains",
    ):
        transfer_puf_capital_gains_tail(
            _expanded_recipient_frame(),
            _donor(),
            seed=567,
        )


def test_transfer_reconciliation_reads_materialized_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_clone = tail_module._clone_and_transfer

    def corrupt_clone(frame, assignments):
        transferred, receipt = real_clone(frame, assignments)
        tax_unit = transferred.table("tax_unit")
        applied = tax_unit[PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN].astype(bool)
        position = tax_unit.index[applied][0]
        tax_unit.loc[position, PUF_CAPITAL_GAINS_TAIL_DONOR_AGI_BAND_COLUMN] += 1
        transferred = transferred.replace_tables(tax_unit=tax_unit)
        return transferred, receipt

    monkeypatch.setattr(tail_module, "_clone_and_transfer", corrupt_clone)

    with pytest.raises(
        AssertionError,
        match="materialized carrier changed lineage field donor_agi_band_index",
    ):
        transfer_puf_capital_gains_tail(
            _expanded_recipient_frame(),
            _donor(),
            seed=567,
        )


def test_frozen_selection_must_retain_every_tail_donor() -> None:
    transferred, manifest = transfer_puf_capital_gains_tail(
        _expanded_recipient_frame(),
        _donor(),
        seed=567,
    )
    receipt = assert_puf_capital_gains_tail_survives_selection(
        transferred,
        transferred,
    )
    assert receipt["passed"]
    assert receipt["status"] == "retained"
    assert receipt["base_tail_record_count"] == manifest["record_count"]

    person = transferred.table("person")
    without_tail = transferred.select(
        ~person[support_clone_index_column("person")].eq(2).to_numpy()
    )
    with pytest.raises(
        ValueError,
        match="Regenerate the selection-source manifest",
    ):
        assert_puf_capital_gains_tail_survives_selection(
            transferred,
            without_tail,
        )


def test_tail_vectors_feed_schedule_d_stage_without_changing_source_legs() -> None:
    transferred, manifest = transfer_puf_capital_gains_tail(
        _expanded_recipient_frame(),
        _donor(),
        seed=567,
    )
    source_columns = (
        "short_term_capital_gains",
        "long_term_capital_gains_before_response",
        "non_sch_d_capital_gains",
    )
    before = transferred.table("person")[list(source_columns)].copy()
    builder = _load_support_builder_module()

    distributed, _ = builder._capital_gain_distributions_stage(
        SimpleNamespace(seed=567, target_year=2024),
        transferred,
    )

    pd.testing.assert_frame_equal(
        distributed.table("person")[list(source_columns)],
        before,
    )
    schedule_d_by_tax_unit = (
        distributed.table("person")
        .groupby("person_tax_unit_id", sort=False)[
            "schedule_d_capital_gain_distributions"
        ]
        .sum()
    )
    share = load_capital_gain_distribution_shares().schedule_d_cgd_share_of_lt_net_gains
    for record in manifest["records"]:
        vector = record["joint_vector"]
        actual = schedule_d_by_tax_unit.loc[record["tail_tax_unit_id"]]
        if vector["non_sch_d_capital_gains"] > 0.0:
            assert actual == 0.0
        else:
            assert actual == pytest.approx(
                vector["long_term_capital_gains_before_response"] * share
            )


def test_tail_stratum_passes_existing_weighted_top_100_gate() -> None:
    tail_count = 600
    combined = np.linspace(2_100_000.0, 10_000_000.0, tail_count)
    short_term = np.where(
        np.arange(tail_count) % 2 == 0,
        -0.1 * combined,
        0.1 * combined,
    )
    donor = pd.DataFrame(
        {
            "tax_unit_id": np.arange(1, tail_count + 2, dtype=np.int64),
            "weight": np.concatenate(
                [np.asarray([996.0]), np.full(tail_count, 4.0 / tail_count)]
            ),
            "filing_status_code": np.ones(tail_count + 1),
            PUF_DONOR_SOURCE_ADJUSTED_GROSS_INCOME_COLUMN: np.concatenate(
                [np.asarray([100_000.0]), combined]
            ),
            "short_term_capital_gains": np.concatenate([np.asarray([0.0]), short_term]),
            "long_term_capital_gains_before_response": np.concatenate(
                [np.asarray([100_000.0]), combined - short_term]
            ),
            "long_term_capital_gains_on_collectibles": np.concatenate(
                [np.asarray([0.0]), 0.01 * combined]
            ),
            "non_sch_d_capital_gains": np.zeros(tail_count + 1),
            "unrecaptured_section_1250_gain": np.concatenate(
                [np.asarray([0.0]), 0.005 * combined]
            ),
        }
    )

    tail, receipt = select_puf_capital_gains_tail_donors(donor)
    assert len(tail) == tail_count
    assert receipt["realized_boundary"] == 100_000.0
    gate = puf_capital_gains_tail_concentration_gate(tail)
    assert gate.passed
    assert (
        gate.details["carrier_counts"]["short_term_plus_long_term_capital_gains"]
        == tail_count
    )
    assert gate.details["top_share"]["short_term_plus_long_term_capital_gains"] < 0.75


def test_joint_vectors_arrive_verbatim_from_selected_donors() -> None:
    """microcosm#570 review, Critical: the candidate merge previously
    replaced donor joint-vector values held at tax-unit grain (notably
    unrecaptured_section_1250_gain) with the RECIPIENT's existing values —
    99.7% of intended donor mass lost, and reconciliation self-confirmed
    because it derives expectations from assignments. Every joint-vector
    column must arrive verbatim from the SELECTED donor, per-column, into
    assignments, the manifest, and the materialized frame."""
    from microcosm.build.us_runtime.puf_capital_gains_tail import (
        transfer_puf_capital_gains_tail,
    )

    frame = _expanded_recipient_frame()
    donor = _donor()
    transferred, manifest = transfer_puf_capital_gains_tail(frame, donor, seed=7)

    donor_by_id = donor.set_index("tax_unit_id")
    joint_columns = (
        "short_term_capital_gains",
        "long_term_capital_gains_before_response",
        "long_term_capital_gains_on_collectibles",
        "non_sch_d_capital_gains",
        "unrecaptured_section_1250_gain",
    )
    records = manifest["records"]
    assert records
    for record in records:
        source = donor_by_id.loc[record["donor_source_id"]]
        for column in joint_columns:
            assert float(record["joint_vector"][column]) == float(source[column]), (
                f"{column} did not arrive verbatim for donor "
                f"{record['donor_source_id']}"
            )
    # And the materialized frame carries the same values on the tail clones.
    tax_unit = transferred.table("tax_unit")
    by_tail = {record["tail_tax_unit_id"]: record for record in records}
    clone_mask = tax_unit["tax_unit_id"].isin(list(by_tail))
    assert int(clone_mask.sum()) == len(records)
    for _, clone in tax_unit.loc[clone_mask].iterrows():
        record = by_tail[int(clone["tax_unit_id"])]
        for column in (
            "long_term_capital_gains_on_collectibles",
            "non_sch_d_capital_gains",
            "unrecaptured_section_1250_gain",
        ):
            if column in tax_unit.columns:
                assert float(clone[column]) == float(record["joint_vector"][column])


def test_frame_gate_scopes_to_stage_attributable_worsening() -> None:
    """microcosm#571 rounds 1-2: the comparator reads RAW pre/post
    measurements under the production gate's finite/positive-mass mask
    (only the min-carriers floor omitted), derives over-threshold
    membership from the PRODUCTION gate, tolerates ULP noise, and fails
    only over-threshold columns the stage strictly worsened. The replay
    case pins the exact Base-P3 geometry: pre 100%/97 carriers (thin —
    the production gate omits it), post ~83.9%/1,135 carriers (over
    threshold, gate-flagged), NOT worsened -> passes."""
    from microcosm.build.gates import tail_concentration_gate
    from microcosm.build.us_runtime.puf_capital_gains_tail import (
        _WORSENING_SHARE_TOLERANCE,
        _raw_top_share_receipts,
        _stage_attributable_concentration_failures,
    )

    n = 3_000
    weights = np.ones(n)
    pre_collect = np.zeros(n)
    pre_collect[:97] = 1_000_000.0
    # Post: 100 records at $1M + 1,035 records sized so the top-100 share
    # lands at the replay's 0.839: rest = top * (1/share - 1).
    post_collect = np.zeros(n)
    post_collect[:100] = 1_000_000.0
    rest_total = 100 * 1_000_000.0 * (1.0 / 0.839 - 1.0)
    post_collect[100:1_135] = rest_total / 1_035
    # A NaN row must not poison the measurement (round-2 High).
    pre_collect[n - 1] = np.nan
    post_collect[n - 1] = np.nan

    pre_receipts = _raw_top_share_receipts({"collect": pre_collect}, weights)
    post_receipts = _raw_top_share_receipts({"collect": post_collect}, weights)
    assert pre_receipts["collect"]["top_share"] == pytest.approx(1.0)
    assert pre_receipts["collect"]["carriers"] == 97
    assert post_receipts["collect"]["top_share"] == pytest.approx(0.839, abs=1e-9)
    assert post_receipts["collect"]["carriers"] == 1_135
    assert pre_receipts["collect"]["distinct_values"] == 1
    assert post_receipts["collect"]["distinct_values"] == 2

    # Membership through the PRODUCTION gate: pre is thin (omitted), post
    # is checked and fails the absolute threshold.
    pre_gate = tail_concentration_gate(
        {"collect": pre_collect[np.isfinite(pre_collect)]},
        {"collect": weights[np.isfinite(pre_collect)]},
    )
    assert "collect" not in pre_gate.details["top_share"]
    post_gate = tail_concentration_gate(
        {"collect": post_collect[np.isfinite(post_collect)]},
        {"collect": weights[np.isfinite(post_collect)]},
    )
    assert not post_gate.passed

    failures, receipts = _stage_attributable_concentration_failures(
        pre_receipts, post_receipts, post_gate
    )
    assert failures == []
    assert receipts["collect"]["over_threshold"] is True
    assert receipts["collect"]["stage_worsened_share"] is False
    assert receipts["collect"]["pre_stage_carriers"] == 97
    assert receipts["collect"]["post_stage_carriers"] == 1_135

    # A stage-worsened over-threshold column still fails, derived through
    # the production gate as well.
    worsened_pre = np.zeros(n)
    worsened_pre[:700] = np.linspace(1.0, 700.0, 700)
    worsened_post = np.zeros(n)
    worsened_post[:600] = 1.0
    worsened_post[:100] = 1_000_000.0
    worsened_gate = tail_concentration_gate({"w": worsened_post}, {"w": weights})
    assert not worsened_gate.passed
    worsened_failures, worsened_receipts = _stage_attributable_concentration_failures(
        _raw_top_share_receipts({"w": worsened_pre}, weights),
        _raw_top_share_receipts({"w": worsened_post}, weights),
        worsened_gate,
    )
    assert len(worsened_failures) == 1 and worsened_failures[0].startswith("w:")
    assert worsened_receipts["w"]["stage_worsened_share"] is True

    # ULP-scale movement is numerical noise, not a worsening — asserted
    # against an OVER-THRESHOLD gate result so the tolerance is load-bearing
    # (review round 3: an all-zero gate made this vacuous).
    noisy = np.zeros(n)
    noisy[:600] = 1.0
    noisy[:100] = 1_000_000.0
    noisy_gate = tail_concentration_gate({"n": noisy}, {"n": weights})
    assert not noisy_gate.passed
    noise_failures, noise_receipts = _stage_attributable_concentration_failures(
        {"n": {"top_share": 0.84, "carriers": 900, "distinct_values": 900}},
        {
            "n": {
                "top_share": 0.84 + _WORSENING_SHARE_TOLERANCE / 2,
                "carriers": 900,
                "distinct_values": 900,
            }
        },
        noisy_gate,
    )
    assert noise_failures == []
    assert noise_receipts["n"]["over_threshold"] is True
    assert noise_receipts["n"]["stage_worsened_share"] is False


def test_undeclared_candidate_overlap_fails_loud() -> None:
    """microcosm#570 hardening: a donor/candidate column collision outside
    the declared partition (joint vector = donor-owned; donor tax-unit
    outputs = recipient-owned) must raise instead of silently replacing
    donor payload."""
    import microcosm.build.us_runtime.puf_capital_gains_tail as mod

    frame = _expanded_recipient_frame()
    donor = _donor()
    tail, _ = mod.select_puf_capital_gains_tail_donors(donor)
    weights = tail["weight"].to_numpy(dtype=np.float64)
    candidates = mod._recipient_candidates(
        frame,
        maximum_transfer_weight=float(weights.max()),
        seed=7,
    )
    poisoned = candidates.copy()
    poisoned["filing_status_code"] = 1.0  # collides with the donor's column
    with pytest.raises(ValueError, match="undeclared donor/candidate"):
        mod._assign_tail_donors(
            tail,
            assigned_weights=weights,
            candidates=poisoned,
        )


def test_donor_key_bijection_is_asserted(monkeypatch) -> None:
    """microcosm#570 hardening: every selected donor must be consumed exactly
    once; a dropped assignment fails at construction."""
    import microcosm.build.us_runtime.puf_capital_gains_tail as mod

    frame = _expanded_recipient_frame()
    donor = _donor()
    real_assign = mod._assign_tail_donors

    def dropping_assign(*args, **kwargs):
        return real_assign(*args, **kwargs).iloc[:-1]

    monkeypatch.setattr(mod, "_assign_tail_donors", dropping_assign)
    with pytest.raises(ValueError, match="bijection"):
        mod.transfer_puf_capital_gains_tail(frame, donor, seed=7)


def test_shift_person_references_moves_ids_and_keeps_the_zero_sentinel() -> None:
    person = pd.DataFrame(
        {
            "person_id": np.asarray([11, 12, 13], dtype=np.int64),
            "parent_1_id": np.asarray([0, 11, 11], dtype=np.int64),
            "parent_2_id": np.asarray([0, 0, 12], dtype=np.int64),
        }
    )
    tail_module._shift_person_references(person, 10)

    assert person["parent_1_id"].tolist() == [0, 21, 21]
    assert person["parent_2_id"].tolist() == [0, 0, 22]
    assert person["parent_1_id"].dtype == np.int64


def test_tail_clone_shifts_person_references_on_the_cloned_people(monkeypatch) -> None:
    """microcosm#884: the clone path must route cloned people through the shift."""

    calls: list[tuple[int, int]] = []
    real = tail_module._shift_person_references

    def spy(person: pd.DataFrame, id_multiplier: int) -> None:
        calls.append((len(person), int(id_multiplier)))
        real(person, id_multiplier)

    monkeypatch.setattr(tail_module, "_shift_person_references", spy)
    _pre_652_all_adequate_reference_frame()

    assert len(calls) == 1
    assert calls[0][0] > 0 and calls[0][1] > 0


def test_tail_keeps_donors_and_signed_mass_on_loss_hosts() -> None:
    frame = _expanded_recipient_frame()
    short, long = PUF_CAPITAL_GAINS_TAIL_PERSON_COLUMNS[:2]
    donor = _donor()
    # Keep the donor's net gain while moving the loss to the long-term leg.
    donor.loc[1, [short, long]] = [100_000_000.0, -10_000_000.0]
    _, original = transfer_puf_capital_gains_tail(frame, donor, seed=7)
    people = frame.person.copy()
    detail = people[support_clone_index_column("person")].eq(1)
    people.loc[detail, long] = -100_000.0
    hosts = frame.replace_tables(person=people)
    np.testing.assert_array_equal(
        _candidate_proxies(hosts)["recipient_agi_proxy"], [47_010, 79_020, 2_030, 7_040]
    )
    result, receipt = transfer_puf_capital_gains_tail(hosts, donor, seed=7)
    assert (
        {row["donor_source_id"] for row in receipt["records"]}
        == {row["donor_source_id"] for row in original["records"]}
        == {20, 1_000_001}
    )
    frame.weights_for("household").assert_mass_conserved(
        result.weights_for("household")
    )
    clone = result.person[support_clone_index_column("person")]
    assert result.person.loc[clone.eq(1), long].eq(-100_000).all()
    tail = clone.eq(2)
    for column, expected in ((short, 305_000_000), (long, 45_000_000)):
        observed = np.dot(
            result.person.loc[tail, column],
            result.resolve_weights("person").values[tail],
        )
        assert observed == pytest.approx(expected)
        assert receipt["signed_leg_reconciliation"][column]["difference"] == 0
    loss = result.person.loc[tail & result.person[long].lt(0)]
    assert loss["long_term_capital_gains_on_collectibles"].tolist() == [2_000_000]
    assert loss["non_sch_d_capital_gains"].tolist() == [3_000_000]
    assert result.table("tax_unit").set_index("tax_unit_id").loc[
        loss["person_tax_unit_id"], "unrecaptured_section_1250_gain"
    ].tolist() == [4_000_000]


def test_gifts_replace_every_members_amount_only_on_the_copy() -> None:
    frame = _expanded_recipient_frame(("DEPENDENT", "SPOUSE", "HEAD"))
    donor = _donor()
    # A normalization of one half makes assigned and donor weights distinct.
    donor["weight"] *= 2
    donor.loc[1, "charitable_cash_donations"] = 100.37
    result, receipt = transfer_puf_capital_gains_tail(frame, donor, seed=567)
    people = result.table("person")
    originals = frame.table("person")
    gifts = ["charitable_cash_donations", "charitable_non_cash_donations"]
    assert receipt["gift_columns"] == gifts
    pd.testing.assert_frame_equal(
        people.iloc[: len(originals)][gifts], originals[gifts], check_exact=True
    )
    for record, expected in zip(
        receipt["records"], ([100.37, 500.0], [0.0, 0.0]), strict=True
    ):
        members = people.loc[
            people["person_tax_unit_id"].eq(record["tail_tax_unit_id"])
        ]
        assert members[gifts].values.tolist() == [[0.0, 0.0], [0.0, 0.0], expected]
        for column in gifts:
            assert column not in json.dumps(record)
            assert column not in receipt["frame_concentration_receipts"]
            assert column not in json.dumps(receipt["tail_concentration_gate"])
            assert column not in json.dumps(
                receipt["frame_after_stage_concentration_gate"]
            )
    # Three people each held 2 cash and 3 noncash. The copies weigh 3 and 1.
    for column, before, after in zip(gifts, (24, 36), (301.11, 1500), strict=True):
        assert receipt["gifts"][column] == pytest.approx(
            {
                "selected_donor_top_share": 1.0,
                "giving_donors": 1,
                "weighted_recipient": before,
                "weighted_donor": after,
                "difference": after - before,
                "giving_copies": 1,
            }
        )
    tail_module.validate_puf_capital_gains_tail_manifest(receipt)


def test_gifts_cannot_change_assignments_weights_bands_or_gains() -> None:
    frame = _expanded_recipient_frame()
    donor = _donor()
    baseline, old = transfer_puf_capital_gains_tail(frame, donor, seed=567)
    for column in tail_module.PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS:
        donor[column] = [1e18, 0.0, 1e15]
    moved, new = transfer_puf_capital_gains_tail(frame, donor, seed=567)
    for key in (
        "boundary",
        "weight_domain",
        "recipient_support",
        "records",
        "assignment_sha256",
        "donor_records_sha256",
        "signed_leg_reconciliation",
        "tail_distribution_receipts",
        "tail_concentration_gate",
        "frame_concentration_receipts",
    ):
        assert old[key] == new[key]
    assert old["gift_assignment_sha256"] != new["gift_assignment_sha256"]
    assert old["manifest_sha256"] != new["manifest_sha256"]
    for column in tail_module._GAINS_VECTOR_COLUMNS:
        entity = moved.column_entity(column)
        assert (
            moved.table(entity)[column].to_numpy().tobytes()
            == baseline.table(entity)[column].to_numpy().tobytes()
        )
    assert (
        moved.weights_for("household").values.tobytes()
        == baseline.weights_for("household").values.tobytes()
    )


def test_selected_givers_include_skipped_strata() -> None:
    donor = _donor()
    donor.loc[1, "filing_status_code"] = 3
    _, receipt = transfer_puf_capital_gains_tail(
        _expanded_recipient_frame(), donor, seed=567
    )
    for values in receipt["gifts"].values():
        assert values["giving_donors"] == 1
        assert values["selected_donor_top_share"] == 1.0
        assert values["weighted_donor"] == values["giving_copies"] == 0
        assert values["difference"] == -values["weighted_recipient"] < 0
    tail_module.validate_puf_capital_gains_tail_manifest(receipt)


def _concentrated_donor(column: str) -> pd.DataFrame:
    # Keep the gains used for selection identical and above the survey ceiling.
    donor = _donor().iloc[[1] * 500].reset_index(drop=True)
    donor["tax_unit_id"] = np.arange(len(donor))
    if column == "long_term_capital_gains_before_response":
        donor["short_term_capital_gains"] = 100_000_000.0
    donor[column] = 1.0
    donor.loc[0, column] = 1e12
    return donor


@pytest.mark.parametrize("column", tail_module._GAINS_VECTOR_COLUMNS)
def test_the_early_check_stops_concentration_in_any_gains_column(column: str) -> None:
    with pytest.raises(ValueError, match=f"{column}: top 100"):
        tail_module.preflight_puf_capital_gains_tail(_concentrated_donor(column))


@pytest.mark.parametrize("column", tail_module.PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS)
@pytest.mark.parametrize("gift", [-1.0, np.nan, np.inf])
def test_the_early_check_refuses_a_bad_gift(column: str, gift: float) -> None:
    donor = _donor()
    donor.loc[1, column] = gift
    with pytest.raises(ValueError, match=f"{column} must be finite and nonnegative"):
        tail_module.preflight_puf_capital_gains_tail(donor)


@pytest.mark.parametrize("column", tail_module.PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS)
def test_the_early_check_refuses_a_missing_gift_column(column: str) -> None:
    with pytest.raises(ValueError, match=f"missing gift column {column}"):
        tail_module.preflight_puf_capital_gains_tail(_donor().drop(columns=column))


@pytest.mark.parametrize("column", tail_module.PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS)
def test_gift_concentration_is_measured_without_a_veto(column: str) -> None:
    donor = _concentrated_donor(column)
    selected, early = tail_module.preflight_puf_capital_gains_tail(donor)
    assert early["tail_concentration_gate"]["passed"]
    assert column not in json.dumps(early["tail_concentration_gate"])
    # The other donors cannot attach. Check the share on all selected donors.
    donor.loc[1:, "filing_status_code"] = 3
    _, receipt = transfer_puf_capital_gains_tail(
        _expanded_recipient_frame(), donor, seed=567
    )
    assert len(selected) == receipt["gifts"][column]["giving_donors"] == 500
    assert receipt["gifts"][column]["giving_copies"] == 1
    assert receipt["gifts"][column]["selected_donor_top_share"] == pytest.approx(
        (1e12 + 99) / (1e12 + 499)
    )


@pytest.mark.parametrize("stage", ["all", "pre_clone", "clone", "transfer"])
def test_concentrated_gains_stop_before_fitting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stage: str
) -> None:
    from tools import build_us_puf_support_base as builder

    donor = _concentrated_donor("non_sch_d_capital_gains")
    args = SimpleNamespace(
        out=tmp_path, puf_h5=None, ledger_facts=None, target_year=2024
    )
    frame = _expanded_recipient_frame()
    monkeypatch.setattr(builder, "_puf_tax_unit_donor_from_h5", lambda *a, **kw: donor)

    def unexpected(*args, **kwargs):
        pytest.fail("The build continued with a concentrated donor.")

    for name in (
        "_load_base_frame_from_args",
        "load_asec_2023_weeks_unemployed_source",
        "initialize_primary_puf_qrf_chain",
        "impute_and_audit_us_puf_support",
    ):
        monkeypatch.setattr(builder, name, unexpected)
    monkeypatch.setattr(builder, "clone_us_frame_for_puf_support", lambda frame: frame)
    with pytest.raises(ValueError, match="non_sch_d_capital_gains: top 100"):
        if stage == "all":
            builder._run_all_steps(args, boundary_observer=None)
        elif stage == "pre_clone":
            builder._pre_clone_enrichment_stage(args, frame, {})
        elif stage == "clone":
            builder._clone_feature_extraction_stage(args, frame)
        else:
            transfer_puf_capital_gains_tail(frame, donor, seed=567)


def test_pool_checks_the_finished_donor_before_survey_work(monkeypatch) -> None:
    from tools import build_us_multispine_pool as pool

    args = SimpleNamespace(puf_h5=None, puf_source_year_csv=None, ledger_facts=None)
    monkeypatch.setattr(
        pool, "load_ledger_consumer_artifact", lambda path: SimpleNamespace(facts=[])
    )
    monkeypatch.setattr(
        pool,
        "load_puf_tax_unit_donor",
        lambda *args, **kwargs: _concentrated_donor("non_sch_d_capital_gains"),
    )
    with pytest.raises(ValueError, match="non_sch_d_capital_gains: top 100"):
        pool._load_inputs(args, acs_source_manifest=None)
    donor = _donor()
    monkeypatch.setattr(pool, "load_puf_tax_unit_donor", lambda *a, **kw: donor)
    _, summary = pool._load_puf_donor(args)
    _, receipt = transfer_puf_capital_gains_tail(
        _expanded_recipient_frame(), donor, seed=567
    )
    early = summary["tail_preflight"]
    assert early["tail_concentration_gate"] == receipt["tail_concentration_gate"]
    assert early["boundary"].items() <= receipt["boundary"].items()


@pytest.mark.parametrize("column", tail_module.PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS)
@pytest.mark.parametrize("role", ["HEAD", "SPOUSE", "DEPENDENT"])
def test_gift_corruption_fails_transfer_and_selection(
    monkeypatch, column, role
) -> None:
    frame = _expanded_recipient_frame(("HEAD", "SPOUSE", "DEPENDENT"))
    donor = _donor()
    base, manifest = transfer_puf_capital_gains_tail(frame, donor, seed=567)
    people = base.table("person").copy()
    tail = people[support_clone_index_column("person")].eq(2)
    people.loc[tail & people["tax_unit_role_input"].eq(role), column] += 1.0
    wrong = base.replace_tables(person=people)
    with pytest.raises(ValueError, match="gifts"):
        assert_puf_capital_gains_tail_survives_selection(base, wrong)
    with pytest.raises(ValueError, match="gifts"):
        tail_module.assert_tail_gifts_preserved(wrong, manifest)
    clone = tail_module._clone_and_transfer

    def corrupt(frame, assignments):
        _, receipt = clone(frame, assignments)
        return wrong, receipt

    monkeypatch.setattr(tail_module, "_clone_and_transfer", corrupt)
    with pytest.raises((ValueError, AssertionError), match=f"gifts|{column}"):
        transfer_puf_capital_gains_tail(frame, donor, seed=567)


def test_old_base_and_resealed_gift_receipts_are_refused() -> None:
    base, manifest = transfer_puf_capital_gains_tail(
        _expanded_recipient_frame(), _donor(), seed=567
    )
    version = tail_module.PUF_CAPITAL_GAINS_TAIL_VERSION_COLUMN
    units = base.table("tax_unit")
    # A base made before the last changes to its amounts has number 4.
    older = [units.assign(**{version: number}) for number in (2, 3, 4)]
    for old in (units.drop(columns=version), *older):
        stale = base.replace_tables(tax_unit=old)
        with pytest.raises(ValueError, match="Rebuild the base"):
            assert_puf_capital_gains_tail_survives_selection(stale, stale)
    for change in (
        lambda m: m.update(schema_version=2),
        lambda m: m["gift_columns"].pop(),
        lambda m: m["gifts"].pop("charitable_cash_donations"),
        lambda m: m["gifts"]["charitable_non_cash_donations"].update(difference=0),
        lambda m: m["records"][0]["joint_vector"].update(charitable_cash_donations=1),
    ):
        wrong = json.loads(json.dumps(manifest))
        change(wrong)
        del wrong["manifest_sha256"]
        wrong["manifest_sha256"] = tail_module._canonical_sha256(wrong)
        with pytest.raises(ValueError, match="identity|gift|vector"):
            tail_module.validate_puf_capital_gains_tail_manifest(wrong)


def test_the_spec_schemas_list_every_tail_control() -> None:
    live = tail_module.puf_capital_gains_tail_concentration_controls_identity()
    controls = set(live)
    found = []
    fixed = []

    def visit(node: object) -> None:
        if isinstance(node, dict):
            for name in ("concentration_gate", "tail_concentration_controls"):
                block = node.get(name)
                if isinstance(block, dict) and "additionalProperties" in block:
                    found.append((set(block["properties"]), set(block["required"])))
                    fixed.append(
                        {
                            key: rule["const"]
                            for key, rule in block["properties"].items()
                            if "const" in rule
                        }
                    )
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    schemas = files("microcosm.build.spec_engine") / "schema"
    for name in ("imputation.schema.json", "calibration.schema.json"):
        visit(json.loads((schemas / name).read_text(encoding="utf-8")))
    assert found == [(controls, controls)] * 2
    # A value the schema fixes must be the live one, the version included.
    assert all({"schema_version", "selection_rule"} <= set(rules) for rules in fixed)
    assert all(rules == {key: live[key] for key in rules} for rules in fixed)
