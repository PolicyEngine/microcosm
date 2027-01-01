from __future__ import annotations

import gc
import json
import re
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from microcosm.build.gates import FitWeightRecord
from microcosm.build.us_runtime import acs_multispine
from microcosm.build.us_runtime.acs_inputs import ACS_SPM_ROLE_SPLIT_PARTITION
from microcosm.build.us_runtime.acs_local_cps_predictors import (
    ACS_WAGES,
    ACS_WEEKS_WORKED,
    AcsLocalDonor,
)
from microcosm.build.us_runtime.acs_local_dependent_income import (
    acs_local_dependent_income_signal_gate,
)
from microcosm.build.us_runtime.acs_local_esi_premiums import (
    acs_local_esi_premium_transfer_target_families,
)
from microcosm.build.us_runtime.acs_local_farm_rent_holders import (
    acs_local_farm_rent_holders_signal_gate,
)
from microcosm.build.us_runtime.acs_local_hours import (
    ACS_UNDER15_ZERO_POLICY,
    acs_local_hours_transfer_target_families,
)
from microcosm.build.us_runtime.acs_local_income import (
    acs_local_income_transfer_target_families,
)
from microcosm.build.us_runtime.acs_local_spm_units import (
    acs_local_spm_unit_signal_gate,
)
from microcosm.build.us_runtime.acs_local_weeks_deferrals import (
    acs_local_weeks_deferrals_target_families,
)
from microcosm.build.us_runtime.acs_pums import AcsPumsSource
from microcosm.build.us_runtime.acs_transfer import (
    AcsImputedInput,
    AcsTransferPattern,
    AcsTransferResult,
    declared_acs_transfer_target_families,
)
from microcosm.build.us_runtime.base_pool import spine_column, with_optional_acs_spine
from microcosm.build.us_runtime.educational_attainment import (
    BACHELORS_DEGREE,
    HIGH_SCHOOL_GRADUATE,
    NOT_IN_UNIVERSE,
    SOME_COLLEGE_NO_DEGREE,
    US_ASEC_ATTAINMENT_SOURCE_COLUMN,
    US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN,
)
from microcosm.build.us_runtime.puma_ladder import UsPumaLadder
from microcosm.build.us_runtime.relationship_inputs import US_UNMARRIED_PARTNER_FLAG
from microcosm.build.us_runtime.spm_composition import check_spm_composition
from microcosm.build.us_runtime.spm_role_source import NATIVE_SPM_ROLE
from microcosm.build.us_runtime.ssdi_medicare_months import (
    US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_local_esi_premiums import (
    build_lane,
    income_donor,
    raw_acs,
)


def _must_not_run(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("the disabled ACS path must do no downstream work")


def test__given_no_source__then_base_frame_is_an_untouched_identity(
    monkeypatch,
) -> None:
    base = object()
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        _must_not_run,
    )
    monkeypatch.setattr(acs_multispine, "map_acs_native_inputs", _must_not_run)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", _must_not_run)
    monkeypatch.setattr(acs_multispine, "with_optional_acs_spine", _must_not_run)
    monkeypatch.setattr(
        acs_multispine,
        "us_puma_ladder_assignment_summary",
        _must_not_run,
    )

    result = acs_multispine.build_optional_acs_multispine(
        cast(Frame, base),
        source=None,
        chunksize=0,
        acs_share=2.0,
        seed=-1,
        n_estimators=0,
        puma_ladder=cast(Any, object()),
        geography_seed=-1,
    )

    assert result.frame is base
    assert result.fit_records == ()
    assert result.provenance == {"enabled": False}
    json.dumps(result.provenance, allow_nan=False)


def test_json_ready_omits_empty_opt_in_transfer_pattern_regimes() -> None:
    pattern = AcsTransferPattern(
        name="fixture",
        observed_optional_predictors=(),
        predictors=("age",),
        seed=1,
        weight_kind="source",
        donor_rows=2,
        recipient_rows=1,
    )

    legacy = acs_multispine._json_ready(pattern)
    selected = acs_multispine._json_ready(
        replace(
            pattern,
            target_regimes=(("fixture_target", "positive_only"),),
        )
    )

    assert isinstance(legacy, dict)
    assert "target_regimes" not in legacy
    assert isinstance(selected, dict)
    assert selected["target_regimes"] == [["fixture_target", "positive_only"]]


# microcosm#1387: the local lane's SEMP-covered partnership rule reaches the
# shared transfer only when asked for; off, the call is exactly as before.
@pytest.mark.parametrize("semp_covers", [False, True])
def test__given_source__then_stages_run_in_order_and_provenance_is_json_ready(
    monkeypatch,
    tmp_path,
    semp_covers,
) -> None:
    events: list[tuple[Any, ...]] = []
    # A base with no SPM independence role: the ACS spine derives none.
    base = SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)
    raw_acs = object()
    mapped_acs = object()
    # The post-transfer adult-care gate probes the transferred frame's person
    # table; an empty table means "columns absent", so the gate scopes out.
    transferred_acs = SimpleNamespace(
        table=lambda entity: pd.DataFrame(), schema=US_SCHEMA
    )
    pooled = object()
    source = AcsPumsSource(
        tmp_path / "csv_hus.zip",
        tmp_path / "csv_pus.zip",
    )
    target_families = {"person": {"tax_detail": ("taxable_interest_income",)}}
    fit_record = FitWeightRecord("acs_transfer:person:tax_detail", "design")
    imputed = AcsImputedInput(
        column="taxable_interest_income",
        entity="person",
        family="tax_detail",
        donor_spine="asec_puf",
        donor_channel="puf_support",
        predictors=("age", "is_female"),
        seed=91,
        weight_kind="design",
    )

    def fake_load(actual_source, *, chunksize):
        events.append(("load", actual_source, chunksize))
        return raw_acs, {
            "spine": "acs_2024_1yr",
            "person_rows": np.int64(2),
            "scratch_path": Path("inputs/acs"),
        }

    def fake_map(actual_raw):
        events.append(("map", actual_raw))
        return SimpleNamespace(
            frame=mapped_acs,
            native_inputs={
                "age": {
                    "entity": "person",
                    "source_columns": ("AGEP",),
                }
            },
        )

    def fake_transfer(actual_recipient, actual_donor, **kwargs):
        events.append(("transfer", actual_recipient, actual_donor, kwargs))
        return SimpleNamespace(
            frame=transferred_acs,
            imputed_inputs=(imputed,),
            fit_records=(fit_record,),
            deferred_inputs=("congressional_district_geoid",),
            resolved_donor_channel="puf_support",
        )

    def fake_pool(actual_base, actual_acs, *, acs_share):
        events.append(("pool", actual_base, actual_acs, acs_share))
        return pooled

    monkeypatch.setattr(acs_multispine, "build_acs_pums_unit_frame", fake_load)
    monkeypatch.setattr(acs_multispine, "map_acs_native_inputs", fake_map)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", fake_transfer)
    monkeypatch.setattr(acs_multispine, "with_optional_acs_spine", fake_pool)
    # microcosm#1022: the native FS receipt anchor is local-lane opt-in; the
    # default (pool) path keeps the transfer's receives_snap.
    monkeypatch.setattr(
        acs_multispine, "require_acs_receipt_anchor_sources", _must_not_run
    )
    monkeypatch.setattr(
        acs_multispine, "with_acs_local_snap_receipt_anchor", _must_not_run
    )
    # microcosm#1712: so is the SNAP asset call; the default path keeps the
    # shared transfer's liquid assets.
    monkeypatch.setattr(acs_multispine, "require_acs_snap_asset_donor", _must_not_run)
    monkeypatch.setattr(acs_multispine, "transfer_acs_snap_asset_draws", _must_not_run)
    # microcosm#1023: the adult-nonrelative SPM split is local-lane opt-in;
    # the default (pool) path keeps the loader's one unit per household.
    monkeypatch.setattr(
        acs_multispine, "split_acs_adult_nonrelative_spm_units", _must_not_run
    )

    result = acs_multispine.build_optional_acs_multispine(
        cast(Frame, base),
        source,
        chunksize=25_000,
        acs_share=0.4,
        target_families=target_families,
        donor_spine="asec_puf",
        donor_channel="puf_support",
        seed=19,
        n_estimators=37,
        semp_covers_partnership_income=semp_covers,
    )

    assert events == [
        ("load", source, 25_000),
        ("map", raw_acs),
        (
            "transfer",
            mapped_acs,
            base,
            {
                "target_families": target_families,
                "donor_spine": "asec_puf",
                "donor_channel": "puf_support",
                "seed": 19,
                "n_estimators": 37,
                "max_targets_per_fit": 8,
                **({"semp_covers_partnership_income": True} if semp_covers else {}),
            },
        ),
        ("pool", base, transferred_acs, 0.4),
    ]
    assert result.frame is pooled
    assert result.fit_records == (fit_record,)
    assert result.provenance == {
        "enabled": True,
        "acs_share": 0.4,
        "loader": {
            "spine": "acs_2024_1yr",
            "person_rows": 2,
            "scratch_path": "inputs/acs",
        },
        "native_inputs": {
            "age": {
                "entity": "person",
                "source_columns": ["AGEP"],
            }
        },
        "withheld_native_inputs": {},
        "spm_independence_role": None,
        "acs_group_quarters_children": None,
        "imputed_inputs": [
            {
                "column": "taxable_interest_income",
                "entity": "person",
                "family": "tax_detail",
                "donor_spine": "asec_puf",
                "donor_channel": "puf_support",
                "predictors": ["age", "is_female"],
                "seed": 91,
                "weight_kind": "design",
                "patterns": [],
                "imputed_recipient_rows": 0,
                "unmodeled_recipient_rows": 0,
                "derivation": None,
                "reconciliation": None,
                "structural_receipt": None,
                "under_15_income": None,
            }
        ],
        "deferred_inputs": ["congressional_district_geoid"],
        "adult_care_recipient_gate": None,
        "fit_records": [
            {
                "fit_name": "acs_transfer:person:tax_detail",
                "weight_kind": "design",
            }
        ],
        "fit_configuration": {
            "donor_spine": "asec_puf",
            "requested_donor_channel": "puf_support",
            "resolved_donor_channel": "puf_support",
            "seed": 19,
            "n_estimators": 37,
            "max_targets_per_fit": 8,
        },
    }
    json.dumps(result.provenance, allow_nan=False)


# microcosm#2022 (tax-only): the shared plan is fitted in two calls, the tax
# families on every donor row with the aligned predictors, the rest as
# without the switch; the multispine stage makes that one step in place of
# the shared call. Off (the default), the call is exactly as above.
def test__given_tax_scale_predictors__then_the_split_replaces_the_shared_call(
    monkeypatch,
    tmp_path,
) -> None:
    events: list[tuple[Any, ...]] = []
    base = SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)
    raw_acs = object()
    mapped_acs = object()
    transferred_acs = SimpleNamespace(
        table=lambda entity: pd.DataFrame(), schema=US_SCHEMA
    )
    pooled = object()
    source = AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip")
    target_families = {"person": {"puf_tax_itemization": ("taxable_interest_income",)}}
    receipt = {
        "issue": "microcosm#2022",
        "promoted_rows": np.int64(3),
        "split": {"tax": {"resolved_donor_channel": None}},
    }

    def fake_load(actual_source, *, chunksize):
        events.append(("load", actual_source))
        return raw_acs, {"spine": "acs_2024_1yr"}

    def fake_map(actual_raw):
        events.append(("map", actual_raw))
        return SimpleNamespace(frame=mapped_acs, native_inputs={})

    def fake_split(actual_recipient, actual_donor, **kwargs):
        events.append(("split", actual_recipient, actual_donor, kwargs))
        return SimpleNamespace(
            transfer=AcsTransferResult(
                frame=cast(Frame, transferred_acs),
                resolved_donor_channel="puf_support",
            ),
            receipt=receipt,
        )

    def fake_pool(actual_base, actual_acs, *, acs_share):
        events.append(("pool", actual_base, actual_acs, acs_share))
        return pooled

    monkeypatch.setattr(acs_multispine, "build_acs_pums_unit_frame", fake_load)
    monkeypatch.setattr(acs_multispine, "map_acs_native_inputs", fake_map)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs_on_tax_scale", fake_split)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", _must_not_run)
    monkeypatch.setattr(acs_multispine, "with_optional_acs_spine", fake_pool)
    monkeypatch.setattr(
        acs_multispine, "require_acs_receipt_anchor_sources", _must_not_run
    )

    result = acs_multispine.build_optional_acs_multispine(
        cast(Frame, base),
        source,
        chunksize=25_000,
        acs_share=0.4,
        target_families=target_families,
        donor_spine="asec_puf",
        donor_channel="puf_support",
        seed=19,
        n_estimators=37,
        tax_scale_predictors=True,
    )

    assert events == [
        ("load", source),
        ("map", raw_acs),
        (
            "split",
            mapped_acs,
            base,
            {
                "seed": 19,
                "target_families": target_families,
                "donor_spine": "asec_puf",
                "donor_channel": "puf_support",
                "n_estimators": 37,
                "max_targets_per_fit": 8,
                "semp_covers_partnership_income": False,
            },
        ),
        ("pool", base, transferred_acs, 0.4),
    ]
    assert result.frame is pooled
    assert result.provenance["acs_local_tax_scale_predictors"] == {
        "issue": "microcosm#2022",
        "promoted_rows": 3,
        "split": {"tax": {"resolved_donor_channel": None}},
    }
    # The other families' call keeps the requested channel's record; the tax
    # call's rows are recorded beside it.
    fit_configuration = result.provenance["fit_configuration"]
    assert fit_configuration["requested_donor_channel"] == "puf_support"
    assert fit_configuration["resolved_donor_channel"] == "puf_support"
    assert fit_configuration["tax_families_donor_channel"] is None
    json.dumps(result.provenance, allow_nan=False)


# microcosm#1712: the shared calls draw as without the switch, then the three
# liquid assets are drawn again in a call of their own that reads household
# SNAP receipt, on the ACS-only frame, before the receipt anchor and pooling.
# The donor is checked before the ACS spine is loaded.
def test__given_snap_asset_predictors__then_the_asset_call_follows_the_shared_call(
    monkeypatch,
    tmp_path,
) -> None:
    events: list[tuple[Any, ...]] = []
    base = SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)
    raw_acs = object()
    mapped_acs = object()
    transferred_acs = object()
    redrawn_acs = SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)
    anchored_acs = object()
    pooled = object()
    source = AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip")
    target_families = {"person": {"model_required_numeric": ("bank_account_assets",)}}
    shared = AcsTransferResult(
        frame=cast(Frame, transferred_acs), resolved_donor_channel="puf_support"
    )
    receipt = {
        "issue": "microcosm#1712",
        "resolved_donor_channel": "puf_support",
        "fits": np.int64(2),
    }

    def fake_donor_check(actual_base):
        events.append(("donor", actual_base))

    def fake_load(actual_source, *, chunksize):
        events.append(("load", actual_source))
        return raw_acs, {"spine": "acs_2024_1yr"}

    def fake_check(frame):
        events.append(("check", frame))

    def fake_map(actual_raw):
        events.append(("map", actual_raw))
        return SimpleNamespace(frame=mapped_acs, native_inputs={})

    def fake_transfer(actual_recipient, actual_donor, **kwargs):
        events.append(("transfer", actual_recipient, actual_donor))
        return shared

    def fake_assets(actual_shared, actual_donor, **kwargs):
        events.append(("assets", actual_shared, actual_donor, kwargs))
        return SimpleNamespace(
            transfer=AcsTransferResult(
                frame=cast(Frame, redrawn_acs), resolved_donor_channel="puf_support"
            ),
            receipt=receipt,
        )

    def fake_anchor(frame):
        events.append(("anchor", frame))
        return anchored_acs, {"issue": "microcosm#1022"}

    def fake_pool(actual_base, actual_acs, *, acs_share):
        events.append(("pool", actual_base, actual_acs, acs_share))
        return pooled

    monkeypatch.setattr(
        acs_multispine, "require_acs_snap_asset_donor", fake_donor_check
    )
    monkeypatch.setattr(acs_multispine, "build_acs_pums_unit_frame", fake_load)
    monkeypatch.setattr(
        acs_multispine, "require_acs_receipt_anchor_sources", fake_check
    )
    monkeypatch.setattr(acs_multispine, "map_acs_native_inputs", fake_map)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", fake_transfer)
    monkeypatch.setattr(acs_multispine, "transfer_acs_snap_asset_draws", fake_assets)
    monkeypatch.setattr(
        acs_multispine, "with_acs_local_snap_receipt_anchor", fake_anchor
    )
    monkeypatch.setattr(acs_multispine, "with_optional_acs_spine", fake_pool)

    result = acs_multispine.build_optional_acs_multispine(
        cast(Frame, base),
        source,
        chunksize=25_000,
        acs_share=0.4,
        target_families=target_families,
        donor_spine="asec_puf",
        donor_channel="puf_support",
        seed=19,
        n_estimators=37,
        native_receipt_anchors=True,
        snap_asset_predictors=True,
    )

    assert events == [
        ("donor", base),
        ("load", source),
        ("check", raw_acs),
        ("map", raw_acs),
        ("transfer", mapped_acs, base),
        (
            "assets",
            shared,
            base,
            {
                "seed": 19,
                "target_families": target_families,
                "donor_spine": "asec_puf",
                "donor_channel": "puf_support",
                "n_estimators": 37,
                "max_targets_per_fit": 8,
            },
        ),
        ("anchor", redrawn_acs),
        ("pool", base, anchored_acs, 0.4),
    ]
    assert result.frame is pooled
    assert result.provenance["acs_local_snap_asset_predictors"] == {
        "issue": "microcosm#1712",
        "resolved_donor_channel": "puf_support",
        "fits": 2,
    }
    fit_configuration = result.provenance["fit_configuration"]
    assert fit_configuration["resolved_donor_channel"] == "puf_support"
    assert fit_configuration["snap_asset_donor_channel"] == "puf_support"
    json.dumps(result.provenance, allow_nan=False)


def test__given_snap_asset_predictors_without_receipt_anchors__then_nothing_loads(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(acs_multispine, "require_acs_snap_asset_donor", _must_not_run)
    monkeypatch.setattr(acs_multispine, "build_acs_pums_unit_frame", _must_not_run)

    with pytest.raises(ValueError, match="pass native_receipt_anchors=True"):
        acs_multispine.build_optional_acs_multispine(
            cast(
                Frame,
                SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA),
            ),
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
            snap_asset_predictors=True,
        )


def test__given_receipt_anchors__then_fs_overrides_the_transfer_before_pooling(
    monkeypatch,
    tmp_path,
) -> None:
    """microcosm#1022: the local lane checks FS/PAP on the loader frame before
    any fit, overrides the transferred receives_snap on the ACS-only frame
    after the shared transfer, pools the anchored frame, and records the
    receipt."""

    events: list[tuple[Any, ...]] = []
    raw_acs = object()
    mapped_acs = object()
    transferred_acs = SimpleNamespace(
        table=lambda entity: pd.DataFrame(), schema=US_SCHEMA
    )
    anchored_acs = object()
    # A base with no SPM independence role: the ACS spine derives none.
    base = SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)
    receipt = {"issue": "microcosm#1022", "snap": {"units_anchored": np.int64(4)}}

    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (raw_acs, {"spine": "acs_2024_1yr"}),
    )

    def fake_check(frame):
        events.append(("check", frame))

    def fake_map(frame):
        events.append(("map", frame))
        return SimpleNamespace(frame=mapped_acs, native_inputs={})

    def fake_transfer(recipient, donor, **kwargs):
        events.append(("transfer", recipient))
        return SimpleNamespace(
            frame=transferred_acs,
            imputed_inputs=(),
            fit_records=(),
            deferred_inputs=(),
            resolved_donor_channel="puf_support",
        )

    def fake_anchor(frame):
        events.append(("anchor", frame))
        return anchored_acs, receipt

    def fake_pool(actual_base, actual_acs, **kwargs):
        events.append(("pool", actual_base, actual_acs))
        return object()

    monkeypatch.setattr(
        acs_multispine, "require_acs_receipt_anchor_sources", fake_check
    )
    monkeypatch.setattr(acs_multispine, "map_acs_native_inputs", fake_map)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", fake_transfer)
    monkeypatch.setattr(
        acs_multispine, "with_acs_local_snap_receipt_anchor", fake_anchor
    )
    monkeypatch.setattr(acs_multispine, "with_optional_acs_spine", fake_pool)

    result = acs_multispine.build_optional_acs_multispine(
        cast(Frame, base),
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        native_receipt_anchors=True,
    )

    assert events == [
        ("check", raw_acs),
        ("map", raw_acs),
        ("transfer", mapped_acs),
        ("anchor", transferred_acs),
        ("pool", base, anchored_acs),
    ]
    assert result.provenance["acs_local_receipt_anchors"] == {
        "issue": "microcosm#1022",
        "snap": {"units_anchored": 4},
    }
    json.dumps(result.provenance, allow_nan=False)


def test__given_spm_split__then_it_runs_on_the_loader_frame_before_mapping(
    monkeypatch,
    tmp_path,
) -> None:
    """microcosm#1023: the local lane splits the loader frame's SPM units
    before the native mapping and every transfer, and records the receipt."""

    events: list[tuple[Any, ...]] = []
    raw_acs = object()
    split_acs = object()
    receipt = {"issue": "microcosm#1023", "persons_moved": np.int64(3)}
    # A base with no SPM independence role: the ACS spine derives none.
    base = SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)

    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (raw_acs, {"spine": "acs_2024_1yr"}),
    )

    def fake_split(frame):
        events.append(("split", frame))
        return split_acs, receipt

    def fake_map(frame):
        events.append(("map", frame))
        return SimpleNamespace(frame=object(), native_inputs={})

    def fake_transfer(recipient, donor, **kwargs):
        return SimpleNamespace(
            frame=SimpleNamespace(
                table=lambda entity: pd.DataFrame(), schema=US_SCHEMA
            ),
            imputed_inputs=(),
            fit_records=(),
            deferred_inputs=(),
            resolved_donor_channel="puf_support",
        )

    monkeypatch.setattr(
        acs_multispine, "split_acs_adult_nonrelative_spm_units", fake_split
    )
    monkeypatch.setattr(acs_multispine, "map_acs_native_inputs", fake_map)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", fake_transfer)
    monkeypatch.setattr(
        acs_multispine, "with_optional_acs_spine", lambda base, acs, **k: object()
    )

    result = acs_multispine.build_optional_acs_multispine(
        cast(Frame, base),
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        split_adult_nonrelative_spm_units=True,
    )

    assert events == [("split", raw_acs), ("map", split_acs)]
    assert result.provenance["acs_local_spm_units"] == {
        "issue": "microcosm#1023",
        "persons_moved": 3,
    }
    json.dumps(result.provenance, allow_nan=False)


def test__given_tiny_frames__then_mapping_transfer_and_pool_interoperate(
    monkeypatch,
    tmp_path,
) -> None:
    base = _base_donor_frame()
    raw_acs = _raw_acs_frame()
    source = AcsPumsSource(
        tmp_path / "csv_hus.zip",
        tmp_path / "csv_pus.zip",
    )

    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (
            raw_acs,
            {
                "spine": "acs_2024_1yr",
                "vintage": actual_source.vintage,
                "chunksize": chunksize,
            },
        ),
    )

    result = acs_multispine.build_optional_acs_multispine(
        base,
        source,
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
    )

    person = result.frame.table("person")
    acs_people = person[person[spine_column("person")] == "acs_2024_1yr"]
    assert acs_people["employment_income_before_lsr"].tolist() == pytest.approx(
        [55_000.0, 0.0]
    )
    assert acs_people["qualified_dividend_income"].notna().all()
    assert (
        result.frame.weights_for("household").total
        == base.weights_for("household").total
    )
    assert {item["column"] for item in result.provenance["imputed_inputs"]} == {
        "qualified_dividend_income"
    }
    assert result.fit_records[0].weight_kind == "design"


def test_dependent_income_changes_only_acs_dependents_after_the_draw(
    monkeypatch, tmp_path
) -> None:
    raw = _raw_acs_frame().with_columns(
        "person",
        tax_unit_role_input=["HEAD", "DEPENDENT"],
        INTP=[100.0, 300.0],
        OIP=[0.0, 0.0],
        taxable_interest_income=[20.0, 10.0],
        taxable_private_pension_income=[40.0, 80.0],
        alimony_income=[60.0, 50.0],
    )
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (raw, {}),
    )

    def build(**options):
        return acs_multispine.build_optional_acs_multispine(
            _base_donor_frame(),
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
            target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
            seed=4,
            n_estimators=2,
            **options,
        )

    default = build()
    off = build(dependent_income=False)
    on = build(dependent_income=True)
    key = "acs_local_dependent_income"
    assert key not in default.provenance
    assert off.provenance == default.provenance
    for entity in default.frame.entities:
        pd.testing.assert_frame_equal(
            off.frame.table(entity), default.frame.table(entity)
        )
    assert {k: v for k, v in on.provenance.items() if k != key} == off.provenance
    assert on.provenance[key]["dependents_15_plus"] == 1
    assert on.provenance[key]["under_15_cleared"]["people"] == 0
    json.dumps(on.provenance, allow_nan=False)
    before, after = off.frame.person, on.frame.person
    dep = before[spine_column("person")].eq("acs_2024_1yr") & before["age"].eq(15)
    pd.testing.assert_frame_equal(after.loc[~dep], before.loc[~dep])
    assert before.loc[dep, "taxable_private_pension_income"].item() == 80
    assert after.loc[dep, "taxable_private_pension_income"].item() == 0
    assert after.loc[dep, "alimony_income"].item() == 0
    investment = ["taxable_interest_income", "qualified_dividend_income"]
    assert after.loc[dep, investment].sum(axis=1).item() == pytest.approx(330)


def test_dependent_income_runs_between_the_asset_and_weeks_draws(
    monkeypatch, tmp_path
) -> None:
    """Each step reads the frame the one before it returned. The weeks pass
    groups its fits by the predictors that are filled in, so a child's native
    blanks reach it as blanks."""
    small = _raw_acs_frame()
    child = small.person.iloc[[1]].assign(
        person_id=12, AGEP=10, WAGP=np.nan, SEMP=np.nan
    )
    tables = {entity: small.table(entity) for entity in small.entities}
    tables["person"] = pd.concat([small.person, child], ignore_index=True)
    raw = Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.asarray([50.0]), WeightKind.DESIGN)},
        pd.Series("acs_2024_1yr", index=range(3), dtype=object),
    ).with_columns(
        "person",
        tax_unit_role_input=["HEAD", "DEPENDENT", "DEPENDENT"],
        INTP=[100.0, 300.0, 0.0],
        OIP=[0.0, 0.0, 0.0],
        taxable_interest_income=[20.0, 10.0, 0.0],
        taxable_private_pension_income=[40.0, 80.0, 0.0],
        alimony_income=[60.0, 50.0, 0.0],
    )
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (raw, {}),
    )
    calls: list[tuple[str, pd.DataFrame]] = []

    receipt = {"resolved_donor_channel": "asec"}

    def assets(transferred, base, **_kwargs):
        calls.append(("assets", transferred.frame.person.copy()))
        drawn = transferred.frame.with_columns("person", bank_account_assets=7.0)
        return SimpleNamespace(
            transfer=replace(transferred, frame=drawn), receipt=receipt
        )

    def weeks(frame, base, **_kwargs):
        calls.append(("weeks", frame.person.copy()))
        return SimpleNamespace(
            frame=frame.with_columns("person", weeks_unemployed=9.0),
            fit_records=(),
            imputed_inputs=(),
            receipt=receipt,
        )

    def car_loans(frame, **_kwargs):
        calls.append(("car loans", frame.person.copy()))
        return frame, {}

    for name, stand_in in {
        "require_acs_snap_asset_donor": lambda base: None,
        "require_acs_receipt_anchor_sources": lambda raw: None,
        "acs_cps_race_predictors": lambda person: None,
        "require_acs_local_obbba_input_universes": lambda frame, **_kwargs: None,
        "with_acs_local_snap_receipt_anchor": lambda frame: (frame, {}),
        "transfer_acs_snap_asset_draws": assets,
        "with_acs_local_weeks_deferrals": weeks,
        "with_acs_local_auto_loans": car_loans,
    }.items():
        monkeypatch.setattr(acs_multispine, name, stand_in)

    def build(*, dependent_income: bool):
        calls.clear()
        result = acs_multispine.build_optional_acs_multispine(
            _base_donor_frame(),
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
            target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
            seed=4,
            n_estimators=2,
            native_receipt_anchors=True,
            snap_asset_predictors=True,
            weeks_deferrals=True,
            auto_loans_donor=SimpleNamespace(table=None, identity={}),
            dependent_income=dependent_income,
        )
        assert [name for name, _ in calls] == ["assets", "weeks", "car loans"]
        people = dict(calls)
        for name in ("weeks", "car loans"):
            assert people[name]["bank_account_assets"].eq(7).all(), name
        assert people["car loans"]["weeks_unemployed"].eq(9).all()
        return result, people

    _, off = build(dependent_income=False)
    result, on = build(dependent_income=True)
    pd.testing.assert_frame_equal(on["assets"], off["assets"])
    pension = "taxable_private_pension_income"
    assert off["weeks"][pension].tolist() == [40, 80, 0]
    for name in ("weeks", "car loans"):
        assert on[name][pension].tolist() == [40, 0, 0], name
        pd.testing.assert_frame_equal(on[name].iloc[[0, 2]], off[name].iloc[[0, 2]])
    native = ["employment_income_before_lsr", "self_employment_income_before_lsr"]
    assert on["weeks"].loc[2, native].isna().all()

    frame = result.frame
    gate = acs_local_dependent_income_signal_gate(
        frame,
        acs_rows=frame.person[spine_column("person")].eq("acs_2024_1yr").to_numpy(),
        receipt=result.provenance["acs_local_dependent_income"],
    )
    assert gate.passed, gate.failures


def _copies(frame: Frame, count: int) -> Frame:
    """``count`` copies of a small frame side by side, each with its own ids."""

    tables = {}
    for entity in frame.entities:
        parts = []
        for index in range(count):
            table = frame.table(entity).copy()
            for column in table:
                if column == f"{entity}_id" or (
                    column.startswith("person_") and column.endswith("_id")
                ):
                    table[column] += 100 * index
            parts.append(table)
        tables[entity] = pd.concat(parts, ignore_index=True)
    weights = frame.weights_for("household")
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.tile(weights.values, count), weights.kind)},
        pd.Series(frame.strata.iloc[0], index=tables["person"].index, dtype=object),
    )


def test_farm_rent_step_changes_only_farm_rent_after_the_dependents(
    monkeypatch, tmp_path
) -> None:
    """The real mapping, draws and join on made-up people, with the step and
    without it. Rental income, gains and flags are drawn, and stay bit for bit."""

    count = 24
    person = {
        "tax_unit_role_input": ["HEAD", "DEPENDENT"],
        "INTP": [100.0, 300.0],
        "OIP": [0.0, 0.0],
        "taxable_interest_income": [20.0, 10.0],
        "taxable_private_pension_income": [40.0, 80.0],
        "alimony_income": [60.0, 50.0],
        # Each head drew a gain or a loss. Each dependent drew one part in three.
        "farm_rent_income": [0.0, 5.0],
    }
    raw = _copies(_raw_acs_frame().with_columns("person", **person), count)
    head = raw.person["tax_unit_role_input"].eq("HEAD").to_numpy()
    drawn = raw.person["farm_rent_income"].to_numpy(copy=True)
    drawn[head] = np.where(np.arange(count) % 3, 900.0, -70.0)
    raw = raw.with_columns("person", farm_rent_income=drawn)
    donor = _copies(_base_donor_frame(), 10)
    rows = np.arange(donor.n("person"))
    donor = donor.with_columns(
        "person",
        tax_unit_role_input=np.tile(["HEAD", "SPOUSE", "HEAD", "DEPENDENT"], 10),
        # 1 of 20 returns has a gain and 2 have a loss: 300 and 200 of 4,000.
        farm_rent_income=np.select([rows == 2, np.isin(rows, [4, 9])], [50.0, -9.0]),
        rental_income=np.where(rows % 3, 0.0, 40.0 * rows - 300.0),
        long_term_capital_gains_before_response=np.where(rows % 4, 0.0, 9.0 * rows),
        farm_rent_income_would_be_qualified=rows % 2 == 0,
    )
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (raw, {}),
    )
    seen: list[pd.DataFrame] = []

    def weeks(frame, base, **_kwargs):
        seen.append(frame.person.copy())
        return SimpleNamespace(
            frame=frame.with_columns("person", weeks_unemployed=9.0),
            fit_records=(),
            imputed_inputs=(),
            receipt={"resolved_donor_channel": "asec"},
        )

    monkeypatch.setattr(acs_multispine, "with_acs_local_weeks_deferrals", weeks)

    def build(**options):
        return acs_multispine.build_optional_acs_multispine(
            donor,
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
            target_families={
                "person": {
                    "tax_detail": (
                        "rental_income",
                        "long_term_capital_gains_before_response",
                        "farm_rent_income_would_be_qualified",
                    )
                }
            },
            seed=4,
            n_estimators=2,
            dependent_income=True,
            weeks_deferrals=True,
            **options,
        )

    default, off, on = (
        build(),
        build(farm_rent_holders=False),
        build(farm_rent_holders=True),
    )
    key, farm = "acs_local_farm_rent_holders", "farm_rent_income"
    assert key not in default.provenance
    assert off.provenance == default.provenance
    assert {k: v for k, v in on.provenance.items() if k != key} == off.provenance
    json.dumps(on.provenance, allow_nan=False)
    for entity in off.frame.entities:
        before, after = off.frame.table(entity), on.frame.table(entity)
        if entity == "person":
            before, after = before.drop(columns=farm), after.drop(columns=farm)
        pd.testing.assert_frame_equal(after, before, check_exact=True)
    # The weeks pass reads the frame with the step done.
    assert (seen[2][farm] != seen[0][farm]).any()

    receipt = on.provenance[key]
    assert receipt["donor"]["rates"] == {"positive": 0.075, "negative": 0.05}
    assert receipt["acs_before"]["tax_units"] == {"positive": 16, "negative": 8}
    # 24 returns of one weight: 1.8 and 1.2 of them, so the second one crosses.
    assert receipt["acs_after"]["tax_units"] == {"positive": 2, "negative": 2}
    assert receipt["dependents_kept"]["people"] == count
    people = on.frame.person
    acs = people[spine_column("person")].eq("acs_2024_1yr")
    dependents = people["tax_unit_role_input"].eq("DEPENDENT")
    pd.testing.assert_series_equal(
        people.loc[~acs | dependents, farm],
        off.frame.person.loc[~acs | dependents, farm],
    )
    investment = ["taxable_interest_income", "rental_income", farm]
    assert people.loc[acs & dependents, investment].sum(axis=1).to_numpy() == (
        pytest.approx(330)
    )
    for gate in (
        acs_local_farm_rent_holders_signal_gate(
            on.frame, acs_rows=acs.to_numpy(), receipt=receipt
        ),
        acs_local_dependent_income_signal_gate(
            on.frame,
            acs_rows=acs.to_numpy(),
            receipt=on.provenance["acs_local_dependent_income"],
        ),
    ):
        assert gate.passed, gate.failures


def test_a_donor_without_farm_rent_is_refused_before_the_acs_loads(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(acs_multispine, "build_acs_pums_unit_frame", _must_not_run)
    with pytest.raises(ValueError, match="Farm rent holders need person column"):
        acs_multispine.build_optional_acs_multispine(
            _base_donor_frame(),
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
            farm_rent_holders=True,
        )


def test_code_free_base_has_zero_federal_pensions_on_both_spines(
    monkeypatch, tmp_path
) -> None:
    base = _base_donor_frame().with_columns("person", taxable_public_pension_income=0.0)
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (_raw_acs_frame(), {}),
    )
    result = acs_multispine.build_optional_acs_multispine(
        base,
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        target_families={"person": {"tax_detail": ("taxable_public_pension_income",)}},
        n_estimators=2,
    )
    assert "taxable_federal_pension_income" not in base.person
    person = result.frame.person
    for spine, count in (("asec_puf", 4), ("acs_2024_1yr", 2)):
        rows = person.loc[person[spine_column("person")] == spine]
        assert len(rows) == count
        for column in (
            "taxable_public_pension_income",
            "taxable_federal_pension_income",
        ):
            np.testing.assert_array_equal(rows[column].to_numpy(), np.zeros(count))


def test__given_a_role_bearing_base__then_the_acs_spine_derives_the_role(
    monkeypatch,
    tmp_path,
) -> None:
    """The pooled role is complete on both spines, so nothing registers it."""

    base = _base_donor_frame()
    base = base.with_columns("person", **{NATIVE_SPM_ROLE: [True, True, True, False]})
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (_raw_acs_frame(), {}),
    )

    result = acs_multispine.build_optional_acs_multispine(
        base,
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
    )

    person = result.frame.table("person")
    role = person[NATIVE_SPM_ROLE]
    assert role.dtype == np.dtype(bool)
    assert not role.isna().any()
    acs = person[spine_column("person")].eq("acs_2024_1yr")
    # RELSHIPP [20, 25]: the reference person holds the role, the child not.
    assert role[acs].tolist() == [True, False]
    assert role[~acs].tolist() == [True, True, True, False]
    receipt = result.provenance["spm_independence_role"]
    assert receipt["persons"] == 2
    assert receipt["role_true_persons"] == 1
    assert receipt["source_columns"] == ["RELSHIPP"]
    assert NATIVE_SPM_ROLE not in {
        item["column"] for item in result.provenance["imputed_inputs"]
    }
    json.dumps(result.provenance, allow_nan=False)


def test__given_a_role_bearing_base_and_the_spm_split__then_split_off_heads_hold_it(
    monkeypatch,
    tmp_path,
) -> None:
    """microcosm#1061 on main: the local lane's split partition carries the role.

    The reference person's unit keeps the household rule; the roommate and
    the 16-year-old other nonrelative each head a unit of their own, the teen
    as an independent minor, so every SPM unit has a classified adult.
    """

    base = _base_donor_frame()
    base = base.with_columns("person", **{NATIVE_SPM_ROLE: [True, True, True, False]})
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (_raw_acs_frame_with_nonrelatives(), {}),
    )

    result = acs_multispine.build_optional_acs_multispine(
        base,
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
        split_adult_nonrelative_spm_units=True,
    )

    person = result.frame.table("person")
    acs = person[spine_column("person")].eq("acs_2024_1yr")
    # RELSHIPP [20, 25, 34, 36]: the reference person, her child, a roommate
    # and a 16-year-old other nonrelative.
    assert person.loc[acs, NATIVE_SPM_ROLE].tolist() == [True, False, True, True]
    assert person.loc[~acs, NATIVE_SPM_ROLE].tolist() == [True, True, True, False]
    units = person.loc[acs, "person_spm_unit_id"].to_numpy()
    assert units[0] == units[1]
    assert len(set(units)) == 3
    receipt = result.provenance["spm_independence_role"]
    assert receipt["partition"] == ACS_SPM_ROLE_SPLIT_PARTITION
    assert receipt["persons"] == 4
    assert receipt["role_branches"]["split_off_sole_person"] == 2
    assert receipt["split_off_spm_units"] == 2
    assert receipt["split_off_persons_aged_15_to_17"] == 1
    assert receipt["independent_minor_persons"] == 1
    split = result.provenance["acs_local_spm_units"]
    assert split["persons_moved"] == 2
    assert acs_local_spm_unit_signal_gate(result.frame, receipt=split).passed
    composition = check_spm_composition(result.frame)
    assert composition.status == "PASS"
    json.dumps(result.provenance, allow_nan=False)


def test__given_a_partner_free_base__then_the_acs_spine_withholds_the_flag(
    monkeypatch,
    tmp_path,
) -> None:
    """A base from before #38 leaves the flag off both spines, not half null."""

    raw = _raw_acs_frame()
    raw = raw.with_columns("person", AGEP=[40, 38], RELSHIPP=[20, 22])
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (raw, {}),
    )

    result = acs_multispine.build_optional_acs_multispine(
        _base_donor_frame(),
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
    )

    assert US_UNMARRIED_PARTNER_FLAG not in result.frame.table("person")
    assert US_UNMARRIED_PARTNER_FLAG not in result.provenance["native_inputs"]
    assert result.provenance["withheld_native_inputs"] == {
        US_UNMARRIED_PARTNER_FLAG: "the base carries no such column"
    }
    json.dumps(result.provenance, allow_nan=False)


def test__given_a_partner_bearing_base__then_the_flag_is_complete_on_both_spines(
    monkeypatch,
    tmp_path,
) -> None:
    """RELSHIPP 22 marks the ACS partner; the base keeps its own values."""

    base = _base_donor_frame()
    base = base.with_columns(
        "person", **{US_UNMARRIED_PARTNER_FLAG: [False, True, False, False]}
    )
    raw = _raw_acs_frame()
    raw = raw.with_columns("person", AGEP=[40, 38], RELSHIPP=[20, 22])
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (raw, {}),
    )

    result = acs_multispine.build_optional_acs_multispine(
        base,
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
    )

    person = result.frame.table("person")
    flag = person[US_UNMARRIED_PARTNER_FLAG]
    assert not flag.isna().any()
    acs = person[spine_column("person")].eq("acs_2024_1yr")
    assert flag[acs].astype(bool).tolist() == [False, True]
    assert flag[~acs].astype(bool).tolist() == [False, True, False, False]
    assert result.provenance["withheld_native_inputs"] == {}
    assert result.provenance["native_inputs"][US_UNMARRIED_PARTNER_FLAG][
        "source_columns"
    ] == ["RELSHIPP"]
    assert US_UNMARRIED_PARTNER_FLAG not in {
        item["column"] for item in result.provenance["imputed_inputs"]
    }


def test__given_incomplete_or_non_boolean_donor_partner_flag__then_raises(
    monkeypatch,
    tmp_path,
) -> None:
    """A donor carrying a partial or non-Boolean partner column fails closed."""

    bad_series = (
        pd.Series([False, None, True, False], dtype=object),
        pd.Series([0, 1, 0, 0], dtype=object),
        pd.Series([0, 1, pd.NA, 0], dtype="Int64"),
        pd.Series(
            pd.Categorical(
                [False, "invalid", pd.NA, False], categories=[False, "invalid"]
            )
        ),
    )
    for bad_values in bad_series:
        base = _base_donor_frame()
        base = base.with_columns(
            "person",
            **{
                US_UNMARRIED_PARTNER_FLAG: bad_values.to_numpy()
                if bad_values.dtype == object
                else bad_values
            },
        )
        monkeypatch.setattr(
            acs_multispine,
            "build_acs_pums_unit_frame",
            lambda actual_source, *, chunksize: (_raw_acs_frame(), {}),
        )
        with pytest.raises(ValueError, match="complete Boolean values without nulls"):
            acs_multispine.build_optional_acs_multispine(
                base,
                AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
                chunksize=2,
                acs_share=0.25,
                target_families={
                    "person": {"tax_detail": ("qualified_dividend_income",)}
                },
                seed=4,
                n_estimators=2,
            )


def _load_staging_builder():
    """The legacy staging builder, for its transfer-coverage audit."""

    import importlib.util

    from test_support.paths import paths_for

    path = (
        paths_for("microcosm-build").repository
        / "tools"
        / "_legacy"
        / "build_us_acs_multispine_base.py"
    )
    spec = importlib.util.spec_from_file_location(
        "legacy_build_us_acs_multispine_base_for_multispine_tests", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _raw_acs_frame_with_group_quarters_child(*, hours: bool = False) -> Frame:
    """The family above plus a one-person group-quarters record of a child.

    With ``hours``, the family's second member is a nine-year-old and ``WKHP``
    is present: 40 for the adult, blank (out of the source universe) for both
    children, so the native hours mapping runs and only the under-15
    completion is needed for the staged rows.
    """

    family = _raw_acs_frame()
    family_person = family.table("person").copy()
    if hours:
        family_person["AGEP"] = [40, 9]
        family_person["WKHP"] = [40.0, np.nan]
    person = pd.concat(
        [
            family_person,
            pd.DataFrame(
                {
                    "person_id": [12],
                    "person_household_id": [12],
                    "person_tax_unit_id": [12],
                    "person_spm_unit_id": [12],
                    "person_family_id": [12],
                    "person_marital_unit_id": [12],
                    "AGEP": [10],
                    "SEX": [2],
                    "RELSHIPP": [37],
                    "ADJINC": [1_100_000],
                    "WAGP": [0.0],
                    "SEMP": [0.0],
                    "SSP": [0.0],
                    "SSIP": [0.0],
                    "RETP": [0.0],
                    "INTP": [0.0],
                    **({"WKHP": [np.nan]} if hours else {}),
                }
            ),
        ],
        ignore_index=True,
    )
    household = pd.concat(
        [
            family.table("household").assign(TYPEHUGQ=[1]),
            pd.DataFrame(
                {
                    "household_id": [12],
                    "state_fips": [6],
                    "puma": ["0600100"],
                    "ADJHSG": [1_000_000],
                    "TEN": [np.nan],
                    "RNTP": [np.nan],
                    "GRNTP": [np.nan],
                    "TAXAMT": [np.nan],
                    "TYPEHUGQ": [3],
                }
            ),
        ],
        ignore_index=True,
    )
    return Frame(
        {
            "person": person,
            "household": household,
            "tax_unit": pd.DataFrame({"tax_unit_id": [10, 12]}),
            "spm_unit": pd.DataFrame({"spm_unit_id": [10, 12]}),
            "family": pd.DataFrame({"family_id": [10, 12]}),
            "marital_unit": pd.DataFrame({"marital_unit_id": [10, 12]}),
        },
        US_SCHEMA,
        {"household": Weights(np.asarray([50.0, 5.0]), WeightKind.DESIGN)},
        pd.Series("acs_2024_1yr", index=person.index, dtype=object),
    )


@pytest.mark.parametrize("drop", [False, True])
def test__given_the_interim_drop__then_group_quarters_children_leave_first(
    monkeypatch, tmp_path, drop
) -> None:
    """microcosm#1263, d1484: with the drop, the group-quarters child never
    reaches the role derivation or the transfer, and the role receipt covers
    exactly the staged rows; without it, the receipt counts the child."""

    base = _base_donor_frame()
    base = base.with_columns("person", **{NATIVE_SPM_ROLE: [True, True, True, False]})
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (
            _raw_acs_frame_with_group_quarters_child(),
            {},
        ),
    )

    result = acs_multispine.build_optional_acs_multispine(
        base,
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
        drop_group_quarters_children=drop,
    )

    person = result.frame.table("person")
    acs_persons = int(person[spine_column("person")].eq("acs_2024_1yr").sum())
    receipt = result.provenance["spm_independence_role"]
    dropped = result.provenance["acs_group_quarters_children"]
    if drop:
        assert acs_persons == 2
        assert receipt["persons"] == 2
        assert receipt["group_quarters_units_without_classified_adult"] == 0
        assert dropped["households_dropped"] == 1
        assert dropped["persons_dropped"] == 1
        assert dropped["status"] == "interim"
    else:
        assert acs_persons == 3
        assert receipt["persons"] == 3
        assert receipt["group_quarters_units_without_classified_adult"] == 1
        assert dropped is None
    json.dumps(result.provenance, allow_nan=False)


def test__given_the_drop_and_the_hours_completion__then_hours_receipts_agree(
    monkeypatch, tmp_path
) -> None:
    """Round-4 review regression (microcosm#1264). The staging builder's
    coverage audit accepts native hours as complete only when the native
    receipt's missing rows equal the under-15 completion's modeled rows
    (``_require_default_transfer_coverage``). Dropped before the native
    mapping, the group-quarters child is in neither count; dropped after it,
    the native receipt counted it and the audit refused a valid staging."""

    base = _base_donor_frame()
    base = base.with_columns("person", **{NATIVE_SPM_ROLE: [True, True, True, False]})
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (
            _raw_acs_frame_with_group_quarters_child(hours=True),
            {},
        ),
    )

    result = acs_multispine.build_optional_acs_multispine(
        base,
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        hours_under15_policy=ACS_UNDER15_ZERO_POLICY,
        seed=4,
        n_estimators=2,
        drop_group_quarters_children=True,
    )

    native = result.provenance["native_inputs"]["weekly_hours_worked_before_lsr"]
    modeled = result.provenance["hours_modeled_completion"]
    assert result.provenance["acs_group_quarters_children"]["persons_dropped"] == 1
    assert native["missing_rows"] == modeled["modeled_rows"] == 1
    assert native["observed_rows"] == 1
    assert result.provenance["spm_independence_role"]["persons"] == 2
    # The staging builder's own audit accepts the staged hours as native and
    # complete (round-5 review: call the audit rather than restate it).
    coverage = _load_staging_builder()._require_default_transfer_coverage(
        result,
        base,
        target_families={"person": {"hours": ("weekly_hours_worked_before_lsr",)}},
    )
    assert coverage["native_registered_inputs"] == ["weekly_hours_worked_before_lsr"]
    assert coverage["modeled_hours_rows"] == 1


def test__given_a_role_free_base__then_the_acs_spine_derives_none(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (_raw_acs_frame(), {}),
    )

    result = acs_multispine.build_optional_acs_multispine(
        _base_donor_frame(),
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
    )

    assert NATIVE_SPM_ROLE not in result.frame.table("person")
    assert result.provenance["spm_independence_role"] is None


def test__given_a_broken_acs_household__then_the_role_refuses_before_any_fit(
    monkeypatch,
    tmp_path,
) -> None:
    base = _base_donor_frame()
    base = base.with_columns("person", **{NATIVE_SPM_ROLE: [True, True, True, False]})
    raw = _raw_acs_frame()
    raw = raw.with_columns("person", RELSHIPP=[25, 25])
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (raw, {}),
    )
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", _must_not_run)

    with pytest.raises(ValueError, match="not exactly one head"):
        acs_multispine.build_optional_acs_multispine(
            base,
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        )


def test__given_ladder__then_multispine_records_geography_assignment(
    monkeypatch,
    tmp_path,
) -> None:
    base = _base_donor_frame()
    raw_acs = _raw_acs_frame()
    source = AcsPumsSource(
        tmp_path / "csv_hus.zip",
        tmp_path / "csv_pus.zip",
    )
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (
            raw_acs,
            {
                "spine": "acs_2024_1yr",
                "vintage": actual_source.vintage,
                "chunksize": chunksize,
            },
        ),
    )

    result = acs_multispine.build_optional_acs_multispine(
        base,
        source,
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
        puma_ladder=_test_puma_ladder(),
        geography_seed=31,
    )

    household = result.frame.table("household")
    acs_row = household[household[spine_column("household")].eq("acs_2024_1yr")]
    assert acs_row["puma"].tolist() == ["0600100"]
    assert acs_row["congressional_district_geoid"].tolist() == [601]
    assert acs_row["county_fips"].tolist() == ["06001"]
    geography = result.provenance["geography_ladder"]
    assert geography["applied"] is True
    assert geography["seed"] == 31
    assert geography["resolved_model_inputs"] == [
        "congressional_district_geoid",
        "county_fips",
    ]
    assert geography["unresolved_sub_puma_inputs"] == [
        "block_geoid",
        "tract_geoid",
    ]


def _test_puma_ladder() -> UsPumaLadder:
    puma = np.asarray([600_100, 3_600_100], dtype=np.int64)
    population = np.asarray([100.0, 200.0])
    return UsPumaLadder(
        puma=puma,
        puma_population=population,
        cd_overlap_puma=puma.copy(),
        cd_overlap_cd=np.asarray([601, 3_601], dtype=np.int64),
        cd_overlap_population=population.copy(),
        county_overlap_puma=puma.copy(),
        county_overlap_county=np.asarray([6_001, 36_001], dtype=np.int32),
        county_overlap_population=population.copy(),
        tract_overlap_puma=puma.copy(),
        tract_overlap_tract=np.asarray([6_001_000_100, 36_001_000_100], dtype=np.int64),
        tract_overlap_population=population.copy(),
        metadata={
            "schema_version": 1,
            "kind": "us_puma_ladder",
            "puma_vintage": "2020_puma",
            "sampling_basis": "population",
            "layers": {
                "congressional_district": {"vintage": "119th_congress"},
                "county": {"vintage": "2020_census"},
                "tract": {"vintage": "2020_census"},
            },
        },
    )


def _build_tiny_multispine(monkeypatch, tmp_path, base: Frame):
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda actual_source, *, chunksize: (_raw_acs_frame(), {}),
    )
    return acs_multispine.build_optional_acs_multispine(
        base,
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
    )


def test__given_a_base_with_the_attainment_columns__then_the_pool_leaves_them_out(
    monkeypatch,
    tmp_path,
) -> None:
    """microcosm#297: only ASEC rows carry A_HGA and the auxiliary class, and
    no ACS transfer target fills them, so no pooled row holds a gap."""

    base = _base_donor_frame()
    a_hga = [43, 39, 40, 0]
    classes = [
        BACHELORS_DEGREE,
        HIGH_SCHOOL_GRADUATE,
        SOME_COLLEGE_NO_DEGREE,
        NOT_IN_UNIVERSE,
    ]
    base = base.with_columns(
        "person",
        **{
            US_ASEC_ATTAINMENT_SOURCE_COLUMN: a_hga,
            US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN: classes,
        },
    )

    result = _build_tiny_multispine(monkeypatch, tmp_path, base)

    person = result.frame.table("person")
    assert US_ASEC_ATTAINMENT_SOURCE_COLUMN not in person
    assert US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN not in person
    assert len(person) == 6
    assert result.provenance["dropped_base_person_columns"] == [
        US_ASEC_ATTAINMENT_SOURCE_COLUMN,
        US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN,
    ]
    assert base.person[US_ASEC_ATTAINMENT_SOURCE_COLUMN].tolist() == a_hga
    assert base.person[US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN].tolist() == classes
    assert (
        result.frame.weights_for("household").total
        == base.weights_for("household").total
    )
    json.dumps(result.provenance, allow_nan=False)


def test__given_a_base_without_the_attainment_columns__then_provenance_omits_the_drop(
    monkeypatch,
    tmp_path,
) -> None:
    result = _build_tiny_multispine(monkeypatch, tmp_path, _base_donor_frame())

    assert "dropped_base_person_columns" not in result.provenance


@pytest.mark.parametrize("carried", [True, False])
def test__given_a_base_with_or_without_disability_months__then_no_acs_row_is_blank(
    monkeypatch, tmp_path, carried
) -> None:
    """microcosm#876: ACS rows get 0 months when the national file has the column.
    An older national file leaves it off both spines."""

    (column,) = US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS
    base = _base_donor_frame()
    if carried:
        base = base.with_columns("person", **{column: [24, 0, 0, 0]})

    result = _build_tiny_multispine(monkeypatch, tmp_path, base)

    person = result.frame.table("person")
    assert (column in person) is carried
    assert (column in base.person) is carried
    zeroed = result.provenance.get("zeroed_acs_person_columns")
    assert zeroed == ([column] if carried else None)
    if carried:
        acs = person[spine_column("person")].eq("acs_2024_1yr")
        assert pd.api.types.is_integer_dtype(person[column])
        assert person.loc[~acs, column].tolist() == [24, 0, 0, 0]
        assert person.loc[acs, column].tolist() == [0, 0]
    json.dumps(result.provenance, allow_nan=False)


def _base_donor_frame() -> Frame:
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "person_household_id": [1, 1, 2, 2],
            "person_tax_unit_id": [1, 1, 2, 2],
            "person_spm_unit_id": [1, 1, 2, 2],
            "person_family_id": [1, 1, 2, 2],
            "person_marital_unit_id": [1, 1, 2, 2],
            "age": [42.0, 38.0, 65.0, 12.0],
            "is_female": [False, True, True, False],
            "qualified_dividend_income": [100.0, 20.0, 2_000.0, 0.0],
        }
    )
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": [1, 2], "state_fips": [6, 36]}),
            "tax_unit": pd.DataFrame({"tax_unit_id": [1, 2]}),
            "spm_unit": pd.DataFrame({"spm_unit_id": [1, 2]}),
            "family": pd.DataFrame({"family_id": [1, 2]}),
            "marital_unit": pd.DataFrame({"marital_unit_id": [1, 2]}),
        },
        US_SCHEMA,
        {"household": Weights(np.asarray([100.0, 300.0]), WeightKind.DESIGN)},
        pd.Series("asec_puf", index=person.index, dtype=object),
    )


def _raw_acs_frame() -> Frame:
    person = pd.DataFrame(
        {
            "person_id": [10, 11],
            "person_household_id": [10, 10],
            "person_tax_unit_id": [10, 10],
            "person_spm_unit_id": [10, 10],
            "person_family_id": [10, 10],
            "person_marital_unit_id": [10, 10],
            "AGEP": [40, 15],
            "SEX": [1, 2],
            "RELSHIPP": [20, 25],
            "ADJINC": [1_100_000, 1_100_000],
            "WAGP": [50_000.0, 0.0],
            "SEMP": [0.0, np.nan],
            "SSP": [0.0, 0.0],
            "SSIP": [0.0, 0.0],
            "RETP": [0.0, 0.0],
            "INTP": [100.0, 0.0],
        }
    )
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {
                    "household_id": [10],
                    "state_fips": [6],
                    "puma": ["0600100"],
                    "ADJHSG": [1_000_000],
                    "TEN": [3],
                    "RNTP": [1_000.0],
                    "GRNTP": [1_200.0],
                    "TAXAMT": [np.nan],
                }
            ),
            "tax_unit": pd.DataFrame({"tax_unit_id": [10]}),
            "spm_unit": pd.DataFrame({"spm_unit_id": [10]}),
            "family": pd.DataFrame({"family_id": [10]}),
            "marital_unit": pd.DataFrame({"marital_unit_id": [10]}),
        },
        US_SCHEMA,
        {"household": Weights(np.asarray([50.0]), WeightKind.DESIGN)},
        pd.Series("acs_2024_1yr", index=person.index, dtype=object),
    )


def _raw_acs_frame_with_nonrelatives() -> Frame:
    """One loader-shaped ACS household that the microcosm#1023 split divides.

    A reference person, her child, a roommate (34) and a 16-year-old other
    nonrelative (36). Each nonrelative is alone in their tax unit, as the
    loader's tax units leave a person 15 or over with no parent pointer, and
    the SPM unit is still the household fallback.
    """

    person = pd.DataFrame(
        {
            "person_id": [10, 11, 12, 13],
            "person_household_id": [10, 10, 10, 10],
            "person_tax_unit_id": [10, 10, 11, 12],
            "person_spm_unit_id": [10, 10, 10, 10],
            "person_family_id": [10, 10, 10, 10],
            "person_marital_unit_id": [10, 11, 12, 13],
            "SPORDER": [1, 2, 3, 4],
            "AGEP": [40, 10, 30, 16],
            "SEX": [2, 1, 1, 2],
            "RELSHIPP": [20, 25, 34, 36],
            "ADJINC": [1_100_000] * 4,
            "WAGP": [50_000.0, 0.0, 30_000.0, 0.0],
            "SEMP": [0.0, np.nan, 0.0, 0.0],
            "SSP": [0.0] * 4,
            "SSIP": [0.0] * 4,
            "RETP": [0.0] * 4,
            "INTP": [100.0, 0.0, 0.0, 0.0],
        }
    )
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {
                    "household_id": [10],
                    "state_fips": [6],
                    "puma": ["0600100"],
                    "ADJHSG": [1_000_000],
                    "TEN": [3],
                    "RNTP": [1_000.0],
                    "GRNTP": [1_200.0],
                    "TAXAMT": [np.nan],
                }
            ),
            "tax_unit": pd.DataFrame({"tax_unit_id": [10, 11, 12]}),
            "spm_unit": pd.DataFrame({"spm_unit_id": [10]}),
            "family": pd.DataFrame({"family_id": [10]}),
            "marital_unit": pd.DataFrame({"marital_unit_id": [10, 11, 12, 13]}),
        },
        US_SCHEMA,
        {"household": Weights(np.asarray([50.0]), WeightKind.DESIGN)},
        pd.Series("acs_2024_1yr", index=person.index, dtype=object),
    )


def test__given_wic_take_up__then_acs_decisions_are_drawn_before_pooling(
    monkeypatch,
    tmp_path,
) -> None:
    """microcosm#1154 (the design of microcosm#1156): the donor's decisions are
    checked before the ACS spine is loaded, the ACS rows' are drawn on the
    ACS-only frame after the shared transfer, and the pooled frame is checked
    after assembly."""

    events: list[tuple[Any, ...]] = []
    raw_acs = object()
    mapped_acs = object()
    transferred_acs = SimpleNamespace(
        table=lambda entity: pd.DataFrame(), schema=US_SCHEMA
    )
    drawn_acs = object()
    pooled = SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)
    base = SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)
    receipt = {"issue": "microcosm#1154", "weighted_take_up_share": np.float64(0.03)}
    source = AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip")

    def fake_load(source, *, chunksize):
        events.append(("load",))
        return raw_acs, {"spine": "acs_2024_1yr"}

    def fake_require(person, *, what):
        events.append(("require", what))

    def fake_map(frame):
        events.append(("map", frame))
        return SimpleNamespace(frame=mapped_acs, native_inputs={})

    def fake_transfer(recipient, donor, **kwargs):
        events.append(("transfer", recipient))
        return SimpleNamespace(
            frame=transferred_acs,
            imputed_inputs=(),
            fit_records=(),
            deferred_inputs=(),
            resolved_donor_channel="puf_support",
        )

    def fake_draw(frame, *, seed, time_period):
        events.append(("wic", frame, seed, time_period))
        return drawn_acs, receipt

    def fake_pool(actual_base, actual_acs, **kwargs):
        events.append(("pool", actual_base, actual_acs))
        return pooled

    monkeypatch.setattr(acs_multispine, "build_acs_pums_unit_frame", fake_load)
    monkeypatch.setattr(acs_multispine, "require_complete_us_wic_take_up", fake_require)
    monkeypatch.setattr(acs_multispine, "map_acs_native_inputs", fake_map)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", fake_transfer)
    monkeypatch.setattr(acs_multispine, "with_acs_local_wic_take_up", fake_draw)
    monkeypatch.setattr(acs_multispine, "with_optional_acs_spine", fake_pool)

    result = acs_multispine.build_optional_acs_multispine(
        cast(Frame, base), source, wic_take_up=True, seed=5
    )

    assert events == [
        ("require", "ACS pool donor"),
        ("load",),
        ("map", raw_acs),
        ("transfer", mapped_acs),
        ("wic", transferred_acs, 5, source.vintage),
        ("pool", base, drawn_acs),
        ("require", "ACS pool"),
    ]
    assert result.provenance["wic_take_up"] == {
        "issue": "microcosm#1154",
        "weighted_take_up_share": 0.03,
    }
    json.dumps(result.provenance, allow_nan=False)


def test__given_no_wic_take_up__then_no_wic_step_runs(monkeypatch, tmp_path) -> None:
    """The flag is the ACS local lane's; without it the pool builder is unchanged."""

    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (object(), {"spine": "acs_2024_1yr"}),
    )
    monkeypatch.setattr(
        acs_multispine, "require_complete_us_wic_take_up", _must_not_run
    )
    monkeypatch.setattr(acs_multispine, "with_acs_local_wic_take_up", _must_not_run)
    monkeypatch.setattr(
        acs_multispine,
        "map_acs_native_inputs",
        lambda frame: SimpleNamespace(frame=object(), native_inputs={}),
    )
    monkeypatch.setattr(
        acs_multispine,
        "transfer_acs_inputs",
        lambda recipient, donor, **kwargs: SimpleNamespace(
            frame=SimpleNamespace(
                table=lambda entity: pd.DataFrame(), schema=US_SCHEMA
            ),
            imputed_inputs=(),
            fit_records=(),
            deferred_inputs=(),
            resolved_donor_channel="puf_support",
        ),
    )
    monkeypatch.setattr(
        acs_multispine, "with_optional_acs_spine", lambda *args, **kwargs: object()
    )

    result = acs_multispine.build_optional_acs_multispine(
        cast(
            Frame,
            SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA),
        ),
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
    )

    assert "wic_take_up" not in result.provenance


def _obbba_donor(name: str) -> AcsLocalDonor:
    return AcsLocalDonor(pd.DataFrame({"donor": [name]}), {"path": f"{name}.file"})


def _transferred(recipient: object, donor: object, **kwargs: object) -> object:
    return SimpleNamespace(
        frame=SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA),
        imputed_inputs=(),
        fit_records=(),
        deferred_inputs=(),
        resolved_donor_channel="puf_support",
    )


def test__given_obbba_input_donors__then_each_runs_on_acs_rows_before_pooling(
    monkeypatch,
    tmp_path,
) -> None:
    """microcosm#1720: the tip, overtime and car-loan steps run on the
    ACS-only frame, in that order, after every other ACS-only step and before
    pooling. ACS RAC1P and HISP are checked before the mapping and any fit,
    the wages and weeks worked the steps read after the native mappings and
    before any fit, and the car-loan step reads the donor release only for
    its receipt."""

    events: list[tuple[Any, ...]] = []
    raw_acs = SimpleNamespace(table=lambda entity: pd.DataFrame({"entity": [entity]}))
    mapped_acs = object()
    status_acs = object()
    transferred = _transferred(None, None)
    base = SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)
    source = AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip")
    donors = {name: _obbba_donor(name) for name in ("tips", "overtime", "loans")}

    def fake_load(source, *, chunksize):
        events.append(("load",))
        return raw_acs, {"spine": "acs_2024_1yr"}

    def fake_race(person):
        events.append(("race", person["entity"].iloc[0]))

    def fake_status(frame):
        events.append(("status", frame))
        return SimpleNamespace(frame=status_acs, native_inputs={}, receipt={})

    def fake_universes(frame, *, weeks_worked):
        events.append(("universes", frame, weeks_worked))

    def fake_transfer(recipient, donor, **kwargs):
        events.append(("transfer", recipient))
        return transferred

    def fake_wic(frame, *, seed, time_period):
        events.append(("wic", frame))
        return "after_wic", {"issue": "microcosm#1154"}

    def fake_tips(frame, *, sipp_donor, donor_identity, seed):
        assert sipp_donor is donors["tips"].table
        events.append(("tips", frame, dict(donor_identity), seed))
        return "after_tips", {"step": "tips", "share": np.float64(0.01)}

    def fake_overtime(frame, *, org_donor, donor_identity, seed, time_period):
        assert org_donor is donors["overtime"].table
        events.append(("overtime", frame, dict(donor_identity), seed, time_period))
        return "after_overtime", {"step": "overtime"}

    def fake_loans(frame, *, scf_donor, donor_identity, seed, donor_release):
        assert scf_donor is donors["loans"].table
        events.append(("loans", frame, dict(donor_identity), seed, donor_release))
        return "after_loans", {"step": "loans"}

    def fake_pool(actual_base, actual_acs, **kwargs):
        events.append(("pool", actual_acs))
        return SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA)

    monkeypatch.setattr(acs_multispine, "build_acs_pums_unit_frame", fake_load)
    monkeypatch.setattr(acs_multispine, "acs_cps_race_predictors", fake_race)
    monkeypatch.setattr(
        acs_multispine,
        "map_acs_native_inputs",
        lambda frame: SimpleNamespace(frame=mapped_acs, native_inputs={}),
    )
    monkeypatch.setattr(acs_multispine, "map_acs_local_status_inputs", fake_status)
    monkeypatch.setattr(
        acs_multispine, "require_acs_local_obbba_input_universes", fake_universes
    )
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", fake_transfer)
    monkeypatch.setattr(
        acs_multispine, "require_complete_us_wic_take_up", lambda person, *, what: None
    )
    monkeypatch.setattr(acs_multispine, "with_acs_local_wic_take_up", fake_wic)
    monkeypatch.setattr(acs_multispine, "with_acs_local_tips", fake_tips)
    monkeypatch.setattr(acs_multispine, "with_acs_local_overtime", fake_overtime)
    monkeypatch.setattr(acs_multispine, "with_acs_local_auto_loans", fake_loans)
    monkeypatch.setattr(acs_multispine, "with_optional_acs_spine", fake_pool)

    result = acs_multispine.build_optional_acs_multispine(
        cast(Frame, base),
        source,
        status_inputs=True,
        wic_take_up=True,
        tips_donor=donors["tips"],
        overtime_donor=donors["overtime"],
        auto_loans_donor=donors["loans"],
        seed=5,
    )

    assert events == [
        ("load",),
        ("race", "person"),
        ("status", mapped_acs),
        ("universes", status_acs, True),
        ("transfer", status_acs),
        ("wic", transferred.frame),
        ("tips", "after_wic", {"path": "tips.file"}, 5),
        ("overtime", "after_tips", {"path": "overtime.file"}, 5, source.vintage),
        ("loans", "after_overtime", {"path": "loans.file"}, 5, base),
        ("pool", "after_loans"),
    ]
    assert result.provenance["acs_local_tips"] == {"step": "tips", "share": 0.01}
    assert result.provenance["acs_local_overtime"] == {"step": "overtime"}
    assert result.provenance["acs_local_auto_loans"] == {"step": "loans"}
    json.dumps(result.provenance, allow_nan=False)


def test__given_no_obbba_input_donors__then_no_obbba_step_runs(
    monkeypatch, tmp_path
) -> None:
    """Each step is the ACS local lane's and runs only when its donor is given."""

    for name in (
        "acs_cps_race_predictors",
        "require_acs_local_obbba_input_universes",
        "with_acs_local_tips",
        "with_acs_local_overtime",
        "with_acs_local_auto_loans",
    ):
        monkeypatch.setattr(acs_multispine, name, _must_not_run)
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (object(), {"spine": "acs_2024_1yr"}),
    )
    monkeypatch.setattr(
        acs_multispine,
        "map_acs_native_inputs",
        lambda frame: SimpleNamespace(frame=object(), native_inputs={}),
    )
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", _transferred)
    monkeypatch.setattr(
        acs_multispine, "with_optional_acs_spine", lambda *args, **kwargs: object()
    )

    result = acs_multispine.build_optional_acs_multispine(
        cast(
            Frame,
            SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA),
        ),
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
    )

    for key in ("acs_local_tips", "acs_local_overtime", "acs_local_auto_loans"):
        assert key not in result.provenance


def test__given_an_overtime_donor_without_status_inputs__then_nothing_loads(
    monkeypatch, tmp_path
) -> None:
    """The overtime step reads the status-inputs step's exemption flags."""

    monkeypatch.setattr(acs_multispine, "build_acs_pums_unit_frame", _must_not_run)
    with pytest.raises(ValueError, match=r"status_inputs=True \(microcosm#1720\)"):
        acs_multispine.build_optional_acs_multispine(
            cast(
                Frame,
                SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA),
            ),
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
            overtime_donor=_obbba_donor("overtime"),
        )


def test__given_a_car_loan_donor__then_unreadable_race_fails_before_any_fit(
    monkeypatch, tmp_path
) -> None:
    raw_acs = SimpleNamespace(
        table=lambda entity: pd.DataFrame({"RAC1P": [1, 11], "HISP": [1, 2]})
    )
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (raw_acs, {"spine": "acs_2024_1yr"}),
    )
    monkeypatch.setattr(acs_multispine, "map_acs_native_inputs", _must_not_run)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", _must_not_run)
    with pytest.raises(ValueError, match="RAC1P is blank or outside its 2024 codes"):
        acs_multispine.build_optional_acs_multispine(
            cast(
                Frame,
                SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA),
            ),
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
            auto_loans_donor=_obbba_donor("loans"),
        )


class _ReachedTheFirstFitError(Exception):
    pass


def _first_fit(*_args: object, **_kwargs: object) -> None:
    raise _ReachedTheFirstFitError


_OBBBA_DONOR_ARGUMENTS = {
    "tips": "tips_donor",
    "overtime": "overtime_donor",
    "loans": "auto_loans_donor",
}


@pytest.mark.parametrize(
    ("donor", "blank", "refusal"),
    [
        ("tips", ACS_WAGES, "aged 15+"),
        ("overtime", ACS_WAGES, "aged 15+"),
        ("loans", ACS_WAGES, "aged 15+"),
        ("overtime", ACS_WEEKS_WORKED, "aged 16+"),
        ("tips", ACS_WEEKS_WORKED, None),
        ("loans", ACS_WEEKS_WORKED, None),
    ],
)
def test__given_an_obbba_donor__then_a_blank_its_step_refuses_stops_before_any_fit(
    monkeypatch, tmp_path, donor, blank, refusal
) -> None:
    """The steps run after every fit, but the wages and weeks worked they read
    are read the same way once the native mappings have landed: a blank inside
    the item's universe stops the build before the first transfer. Only the
    overtime step reads weeks worked, so only its donor refuses that blank."""

    person = pd.DataFrame(
        {
            "age": [10.0, 40.0],
            ACS_WAGES: [np.nan, 1_000.0],
            ACS_WEEKS_WORKED: [np.nan, 40.0],
        }
    )
    person.loc[1, blank] = np.nan
    mapped = SimpleNamespace(table=lambda entity: {"person": person}[entity])
    monkeypatch.setattr(
        acs_multispine,
        "build_acs_pums_unit_frame",
        lambda source, *, chunksize: (
            SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA),
            {"spine": "acs_2024_1yr"},
        ),
    )
    monkeypatch.setattr(acs_multispine, "acs_cps_race_predictors", lambda person: None)
    monkeypatch.setattr(
        acs_multispine,
        "map_acs_native_inputs",
        lambda frame: SimpleNamespace(frame=object(), native_inputs={}),
    )
    monkeypatch.setattr(
        acs_multispine,
        "map_acs_local_status_inputs",
        lambda frame: SimpleNamespace(frame=mapped, native_inputs={}, receipt={}),
    )
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", _first_fit)

    expected = (
        pytest.raises(
            ValueError,
            match=rf"1 ACS person\(s\) {re.escape(refusal)} have a blank {blank}",
        )
        if refusal is not None
        else pytest.raises(_ReachedTheFirstFitError)
    )
    with expected:
        acs_multispine.build_optional_acs_multispine(
            cast(
                Frame,
                SimpleNamespace(table=lambda entity: pd.DataFrame(), schema=US_SCHEMA),
            ),
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
            status_inputs=True,
            **{_OBBBA_DONOR_ARGUMENTS[donor]: _obbba_donor(donor)},
        )


def test__given_every_acs_transfer_plan__then_none_fills_wages_or_weeks() -> None:
    """The early reads give what the steps would see only while no transfer
    fills these columns: a null-only transfer naming either would fill the
    blanks the early reads refuse."""

    plans = (
        declared_acs_transfer_target_families(),
        acs_local_hours_transfer_target_families(),
        acs_local_income_transfer_target_families(),
        acs_local_esi_premium_transfer_target_families(),
        acs_local_weeks_deferrals_target_families(),
    )
    targets = {
        target
        for plan in plans
        for families in plan.values()
        for family_targets in families.values()
        for target in family_targets
    }
    assert {"hours_worked_last_week", "weekly_hours_worked_before_lsr"} <= targets
    assert targets.isdisjoint({ACS_WAGES, ACS_WEEKS_WORKED})


def test__given_an_hours_donor_factory__then_its_donor_is_freed_before_the_join(
    monkeypatch,
) -> None:
    """The donor the factory qualifies serves the hours fit alone, so the
    builder lets it go before it joins the surveys (3.1 · 3)."""

    donor_person_tables: list[weakref.ref] = []

    def qualified_hours_donor(base: Frame) -> tuple[Frame, Frame, dict[str, object]]:
        donor = Frame.adopt(
            {entity: base.table(entity).copy(deep=False) for entity in base.entities},
            base.schema,
            {"household": base.weights_for("household")},
            base.strata,
        )
        donor_person_tables.append(weakref.ref(donor._tables["person"]))
        return base, donor, {"source": "fixture"}

    donor_held_at_join: list[bool] = []

    def recorded_join(base: Frame, acs: Frame, **options: Any) -> Frame:
        gc.collect()
        donor_held_at_join.append(donor_person_tables[0]() is not None)
        return with_optional_acs_spine(base, acs, **options)

    monkeypatch.setattr(acs_multispine, "with_optional_acs_spine", recorded_join)
    result = build_lane(
        income_donor(120),
        raw_acs(60, income_sources=True),
        n_estimators=5,
        seed=5,
        esi_premiums=False,
        hours_donor_factory=qualified_hours_donor,
    )

    assert donor_held_at_join == [False]
    assert result.provenance["fit_configuration"]["hours_donor_channel"] == "asec"
    assert result.provenance["local_hours_source"] == {"source": "fixture"}


def test_own_investment_off_preserves_staging_payload_and_receipts(
    monkeypatch, tmp_path
):
    import h5py

    builder = _load_staging_builder()
    monkeypatch.setattr(acs_multispine, "with_own_investment", _must_not_run)
    default = _build_tiny_multispine(monkeypatch, tmp_path, _base_donor_frame())
    explicit = acs_multispine.build_optional_acs_multispine(
        _base_donor_frame(),
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
        own_investment=False,
    )
    assert "own_investment" not in default.provenance
    assert json.dumps(default.provenance) == json.dumps(explicit.provenance)

    def stored_bytes(frame, path):
        # HDF object creation timestamps can differ even on identical writes.
        builder._write_dataset(frame, path, period=2024)
        payload = {}

        def capture(name, node):
            if isinstance(node, h5py.Dataset):
                data = node[()]
                payload[name] = (
                    data.dtype.str,
                    data.shape,
                    tuple(bytes(value) for value in data.flat)
                    if data.dtype.hasobject
                    else data.tobytes(),
                )

        with h5py.File(path) as staging:
            staging.visititems(capture)
        assert payload
        return payload

    assert stored_bytes(default.frame, tmp_path / "default.h5") == stored_bytes(
        explicit.frame, tmp_path / "off.h5"
    )


def test_school_defaults_preserve_transfer_and_receipts(monkeypatch, tmp_path):
    base = _base_donor_frame()
    default = _build_tiny_multispine(monkeypatch, tmp_path, base)
    off = acs_multispine.build_optional_acs_multispine(
        base,
        AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
        chunksize=2,
        acs_share=0.25,
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=4,
        n_estimators=2,
        student_rule=False,
        own_children_from_relationship=False,
    )
    for entity in default.frame.entities:
        pd.testing.assert_frame_equal(
            default.frame.table(entity), off.frame.table(entity), check_exact=True
        )
    assert default.frame.metadata == off.frame.metadata
    assert default.provenance == off.provenance
    assert not {"student_flag", "own_children"}.intersection(off.provenance)


@pytest.mark.parametrize("student_rule", [False, True])
@pytest.mark.parametrize("family_links", [False, True])
def test_the_loader_gets_each_family_rule(
    monkeypatch, tmp_path, student_rule, family_links
) -> None:
    class LoadedError(Exception):
        """Stop once the loader has its options."""

    def load(source, *, chunksize, **rules):
        tables = rules.pop("family_link_tables", None)
        assert (tables == {}) is family_links
        assert rules == {
            name: True
            for name, on in (
                ("student_rule", student_rule),
                ("family_links", family_links),
            )
            if on
        }
        raise LoadedError

    monkeypatch.setattr(acs_multispine, "build_acs_pums_unit_frame", load)
    with pytest.raises(LoadedError):
        acs_multispine.build_optional_acs_multispine(
            _base_donor_frame(),
            AcsPumsSource(tmp_path / "csv_hus.zip", tmp_path / "csv_pus.zip"),
            target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
            student_rule=student_rule,
            family_links=family_links,
        )


def test_family_links_only_override_linked_adults_after_transfer(tmp_path) -> None:
    from zipfile import ZipFile

    household = tmp_path / "csv_hus.zip"
    with ZipFile(household, "w") as archive:
        archive.writestr(
            "psam_husa.csv",
            "SERIALNO,ST,PUMA,WGTP,NP,ADJHSG,TEN,BDSP,RNTP,GRNTP,TAXAMT,TYPEHUGQ\n"
            "2024HU0000001,06,00100,10,9,1000000,1,5,,,2400,1\n",
        )
    # Reference couple, childless couple, couple with child, lone parent and child.
    rows = [
        (20, 60, 1, 1, None, None),
        (21, 58, 2, 1, None, None),
        (25, 30, 1, 1, 1, 1),
        (32, 29, 2, 1, 1, 1),
        (25, 32, 1, 1, 2, 2),
        (32, 31, 2, 1, 2, 2),
        (30, 6, 1, 5, 2, 4),
        (25, 28, 2, 5, 3, 3),
        (30, 4, 2, 5, 3, 5),
    ]
    people = pd.DataFrame(
        rows, columns=["RELSHIPP", "AGEP", "SEX", "MAR", "SFN", "SFR"]
    )
    working = people.AGEP >= 16
    people = people.assign(
        SERIALNO="2024HU0000001",
        SPORDER=np.arange(1, len(rows) + 1),
        ADJINC=1_000_000,
        PWGTP=10,
        WAGP=np.where(working, 50_000, 0),
        SEMP=0,
        SSP=0,
        SSIP=0,
        RETP=0,
        INTP=0,
        OCCP=np.where(working, 1010, np.nan),
        INDP=np.where(working, 7380, np.nan),
        WKWN=np.where(working, 52, np.nan),
        ESR=np.where(working, 1, np.nan),
    )
    base = _base_donor_frame().with_columns(
        "person", own_children_in_household=[3, 4, 5, 6]
    )
    column = "own_children_in_household"

    def build(name, data, **options):
        path = tmp_path / name
        with ZipFile(path, "w") as archive:
            archive.writestr("psam_pusa.csv", data.to_csv(index=False))
        return acs_multispine.build_optional_acs_multispine(
            base,
            AcsPumsSource(household, path),
            target_families={
                "person": {
                    "model_required_discrete": (column,),
                    "tax_detail": ("qualified_dividend_income",),
                }
            },
            n_estimators=2,
            seed=4,
            **options,
        )

    legacy = build("legacy.zip", people.drop(columns=["SFN", "SFR"]))
    default = build("default.zip", people)
    off = build("off.zip", people, family_links=False)
    for result in (default, off):
        assert result.fit_records == legacy.fit_records
        assert result.provenance == legacy.provenance
        assert result.frame.metadata == legacy.frame.metadata
        assert result.frame.entities == legacy.frame.entities
        for entity in legacy.frame.entities:
            pd.testing.assert_frame_equal(
                result.frame.table(entity), legacy.frame.table(entity)
            )
        np.testing.assert_array_equal(
            result.frame.weights_for("household").values,
            legacy.frame.weights_for("household").values,
        )
    assert "family_links" not in off.provenance["loader"]
    linked = build("linked.zip", people, family_links=True)
    assert linked.provenance["loader"]["family_links"]
    before = off.frame.table("person")
    after = linked.frame.table("person")
    pd.testing.assert_series_equal(
        before["qualified_dividend_income"], after["qualified_dividend_income"]
    )
    expected = before[column].copy()
    assert after[column].dtype == before[column].dtype
    acs = before[spine_column("person")].eq("acs_2024_1yr")
    assert after.loc[acs, ["parent_1_id", "parent_2_id"]].eq(0).all().all()
    assert (expected[acs] >= 3).all()
    expected.loc[acs & before["SPORDER"].isin([3, 4])] = 0
    expected.loc[acs & before["SPORDER"].isin([5, 6, 8])] = 1
    pd.testing.assert_series_equal(after[column], expected)
    # The relationship rule writes the reference couple's count and nobody
    # else's: three people here are that couple's own children.
    both = build(
        "both.zip", people, family_links=True, own_children_from_relationship=True
    )
    expected.loc[acs & before["SPORDER"].isin([1, 2])] = 3
    pd.testing.assert_series_equal(both.frame.table("person")[column], expected)
