"""Contract tests for the replacement head-to-head scorer.

The scorer is one common path for incumbent and candidate; these tests pin
the pieces that make the head-to-head honest without running the heavy
microsim materialization: the signature has one target-membership switch, which
drops BEA's employer premium target for an incumbent without its columns,
the scored-column contract cannot go silently missing on either side, the
terminal-battery receipt is observed rather than asserted, and the fixture
end-to-end run is deterministic byte-for-byte.
"""

# ruff: noqa: F401

from __future__ import annotations

import importlib.util
import inspect
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.h5_io import write_nullable_us_h5
from microcosm.calibrate import TargetRegistry
from microcosm.calibrate.registry import TargetSpec
from microcosm.calibrate.target_rows import target_rows_from_household_columns
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_head_to_head_module():
    root = _TEST_PATHS.repository
    tools_path = str(root / "tools")
    if tools_path not in sys.path:
        sys.path.insert(0, tools_path)
    name = "score_us_release_head_to_head"
    if name in sys.modules:
        return sys.modules[name]
    path = root / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_frame(
    *,
    measure_values: tuple[float, float],
    channels: tuple[str, str] | None = ("asec", "asec"),
) -> Frame:
    household = {
        "household_id": np.asarray([1, 2], dtype="int64"),
        "state_fips": np.asarray([6, 36], dtype="int64"),
        "m_income": np.asarray(measure_values, dtype="float64"),
        "n_flagged": np.asarray([1.0, 0.0], dtype="float64"),
    }
    person = {
        "person_id": np.asarray([1, 2], dtype="int64"),
        "person_household_id": np.asarray([1, 2], dtype="int64"),
        "person_tax_unit_id": np.asarray([1, 2], dtype="int64"),
        "person_spm_unit_id": np.asarray([1, 2], dtype="int64"),
        "person_family_id": np.asarray([1, 2], dtype="int64"),
        "person_marital_unit_id": np.asarray([1, 2], dtype="int64"),
    }
    tax_unit = {"tax_unit_id": np.asarray([1, 2], dtype="int64")}
    spm_unit = {"spm_unit_id": np.asarray([1, 2], dtype="int64")}
    if channels is not None:
        # The by-origin battery scopes its masks on the battery entities
        # (person, tax_unit, spm_unit), matching the observed live incumbent.
        for prefix, table in (
            ("person", person),
            ("tax_unit", tax_unit),
            ("spm_unit", spm_unit),
        ):
            table[f"{prefix}_support_channel"] = np.asarray(channels, dtype=object)
            table[f"{prefix}_support_clone_index"] = np.asarray([0, 0], dtype="int64")
    tables = {
        "person": pd.DataFrame(person),
        "household": pd.DataFrame(household),
        "tax_unit": pd.DataFrame(tax_unit),
        "spm_unit": pd.DataFrame(spm_unit),
        "family": pd.DataFrame({"family_id": np.asarray([1, 2], dtype="int64")}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.asarray([1, 2], dtype="int64")}
        ),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([10.0, 20.0], dtype="float64"),
                WeightKind.CALIBRATED,
            )
        },
    )


def _tiny_registry() -> TargetRegistry:
    return TargetRegistry(
        [
            TargetSpec(
                name="tiny_income_total",
                entity="household",
                value=500.0,
                measure="m_income",
                period=2024,
                source="fixture",
                family="fixture_family",
            ),
            TargetSpec(
                name="tiny_flagged_count",
                entity="household",
                value=12.0,
                measure="n_flagged",
                period=2024,
                source="fixture",
                family="fixture_family",
                metadata={"measure_mode": "indicator_sum"},
            ),
        ],
        country="us",
    )


def _fixture_yardstick(module, registry=None) -> object:
    registry = registry if registry is not None else _tiny_registry()
    release = module.release
    loss_weights = release._fiscal_target_loss_weights(registry)
    loss_basis = release._fiscal_target_loss_basis(registry, loss_weights)
    return module.FiscalYardstick(
        registry=registry,
        loss_weights=loss_weights,
        loss_basis=loss_basis,
        identity={
            "country": "us",
            "version": registry.version,
            "target_count": len(registry.specs),
            "ledger_facts": {"filename": "fixture.jsonl", "sha256": "0" * 64},
            "congressional_district_vintage_crosswalk": {
                "filename": "fixture.parquet",
                "sha256": "1" * 64,
            },
            "target_period": 2024,
            "age_targets": False,
            "allow_unaged_dollar_targets": True,
            "target_profile_coverage": {"passed": True, "failures": []},
            "environment": {
                "microcosm_commit": "fixture",
                "policyengine_us_version": "fixture",
            },
        },
    )


def _fixture_artifact(module, *, sha256: str, measure_values: tuple[float, float]):
    return module.LoadedArtifact(
        frame=_tiny_frame(measure_values=measure_values),
        identity={
            "kind": "h5",
            "filename": f"{sha256[:8]}.h5",
            "sha256": sha256,
            "size_bytes": 123,
        },
        loader={"kind": "microcosm_entity_h5", "weight_kind": "calibrated"},
        h5_path=Path(f"/nonexistent/{sha256[:8]}.h5"),
    )


def _tiny_frame_with_marketplace_columns(
    *,
    formula_owned: bool,
    interview_leaf: bool,
) -> Frame:
    frame = _tiny_frame(measure_values=(1.0, 2.0))
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    if formula_owned:
        tables["person"]["has_marketplace_health_coverage"] = np.asarray(
            [True, False], dtype=bool
        )
    if interview_leaf:
        tables["person"]["has_marketplace_health_coverage_at_interview"] = np.asarray(
            [True, False], dtype=bool
        )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": frame.weights_for("household")},
    )


def _patch_release_seams(module, monkeypatch) -> None:
    """Stub the four heavy release seams; everything downstream runs real."""

    release = module.release

    def _identity_repair(frame):
        return frame, {"mode": "fixture_noop"}

    def _stub_gate(*args, **kwargs):
        return SimpleNamespace(passed=True, failures=(), details={})

    def _stub_cd_probe(h5_path):
        return {
            module.CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR: None,
            module.CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR: None,
            "household_congressional_district_geoid": {
                "exists": True,
                "positive_unique_count": 2,
            },
        }

    monkeypatch.setattr(release, "_with_base_population_mass_repair", _identity_repair)
    monkeypatch.setattr(release, "_base_population_scale_gate", _stub_gate)
    monkeypatch.setattr(release, "_health_input_signal_gate", _stub_gate)
    monkeypatch.setattr(
        release, "_materialize_target_frame_and_rows", _fixture_materialize
    )
    monkeypatch.setattr(release, "_read_cd_vintage_support_provenance", _stub_cd_probe)


def _fixture_materialize(frame, specs, **kwargs):
    """The same engine-free materializer in the parent and spawned children.

    As target compilation does, it returns each target measure the household
    table holds as a target row, and leaves that column out of the target
    frame.
    """
    household = frame.table("household")
    measures = [
        measure
        for measure in dict.fromkeys(spec.measure for spec in specs)
        if isinstance(measure, str)
        and measure != "household_id"
        and measure in household.columns
    ]
    target_frame = Frame(
        {
            entity: (
                household.drop(columns=measures)
                if entity == "household"
                else frame.table(entity)
            )
            for entity in frame.entities
        },
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
    )
    return (
        target_frame,
        target_rows_from_household_columns(household, measures),
        TargetRegistry(list(specs), country="us"),
        {
            "declared_targets": len(specs),
            "compiled_candidate_targets": len(specs),
            "dropped_target_names": [],
            "fixture_materialization": {
                "household_ids": frame.table("household")["household_id"].tolist(),
                "target_names": [spec.name for spec in specs],
            },
        },
    )


def _initialize_fixture_slice_worker(*args):
    """Install test seams explicitly because spawn inherits no monkeypatches."""
    module = _load_head_to_head_module()
    state = module._initialize_slice_worker(*args)
    _patch_release_seams(module, pytest.MonkeyPatch())
    log_dir = os.environ.get("MICROCOSM_TEST_H2H_SLICE_LOG_DIR")
    if log_dir is not None:
        score_slice = module._score_household_slice

        def record_slice(*args, **kwargs):
            result = score_slice(*args, **kwargs)
            with (Path(log_dir) / f"{os.getpid()}.txt").open("a") as stream:
                stream.write("slice\n")
            return result

        module._score_household_slice = record_slice
    return state


def _install_soi_fixture_engine(module, monkeypatch):
    from test_support.microcosm_build import (
        us_batched_target_materialization as helpers,
    )

    helpers._install_fake_engine(module.release, monkeypatch, reform_specs=())
    original = helpers._record_value

    def value(variable, record_id):
        if variable == "files_return_for_aca_ptc":
            return record_id == 1
        if variable == "adjusted_gross_income":
            return {1: 100.0, 2: 300.0}[record_id]
        return original(variable, record_id)

    monkeypatch.setattr(helpers, "_record_value", value)


def _initialize_soi_fixture_slice_worker(*args):
    module = _load_head_to_head_module()
    _install_soi_fixture_engine(module, pytest.MonkeyPatch())
    return module._initialize_slice_worker(*args)


def _failing_fixture_materialize(frame, specs, **kwargs):
    if 3 in frame.table("household")["household_id"].to_numpy():
        raise ValueError("fixture materialization failed for household 3")
    return _fixture_materialize(frame, specs, **kwargs)


def _initialize_failing_fixture_slice_worker(*args):
    state = _initialize_fixture_slice_worker(*args)
    module = _load_head_to_head_module()
    module.release._materialize_target_frame_and_rows = _failing_fixture_materialize
    return state


def _initialize_low_limit_fixture_slice_worker(*args):
    """A fixture worker whose own memory check fires after its first slice."""
    state = _initialize_fixture_slice_worker(*args)
    _load_head_to_head_module().MAX_RSS_BYTES = 1
    return state


def _initialize_refusing_fixture_slice_worker(*args):
    raise ValueError("fixture worker start refused")


def _three_household_fixture_artifact(module, *, sha256: str, measure_values):
    """Extend the existing frame with a shorter household-slice tail."""
    artifact = _fixture_artifact(
        module,
        sha256=sha256,
        measure_values=measure_values,
    )
    tables = {}
    for entity in artifact.frame.entities:
        table = artifact.frame.table(entity)
        third_row = table.iloc[[-1]].copy()
        for column in table.columns:
            if column.endswith("_id"):
                third_row[column] = 3
        tables[entity] = pd.concat([table, third_row], ignore_index=True)
    return replace(
        artifact,
        frame=Frame(
            tables,
            US_SCHEMA,
            {
                "household": Weights(
                    np.asarray([10.0, 20.0, 30.0], dtype=np.float64),
                    WeightKind.CALIBRATED,
                )
            },
        ),
    )


def _score_loaded_as_incumbent(module, monkeypatch, loaded) -> dict[str, object]:
    _patch_release_seams(module, monkeypatch)
    monkeypatch.setattr(
        module,
        "compile_yardstick",
        lambda **kwargs: _fixture_yardstick(module),
    )
    monkeypatch.setattr(module, "load_artifact", lambda path, **kwargs: loaded)
    return module.score_head_to_head(
        incumbent=loaded.h5_path,
        candidate=None,
        ledger_facts=Path("/fixture/facts.jsonl"),
        congressional_district_vintage_crosswalk=Path("/fixture/crosswalk.parquet"),
        maximum_microsim_batch_size=1,
    )


def _complete_battery_comparisons(module) -> dict[str, dict[str, object]]:
    comparisons: dict[str, dict[str, object]] = {}
    for label, row in module._canonical_battery_contract().items():
        metric = row["metric"]
        if metric == "boolean_incidence":
            receipt = {
                "status": "tested",
                "metric": metric,
                "asec_incidence": 0.5,
                "acs_incidence": 0.5,
                "incidence_ratio_acs_over_asec": 1.0,
            }
        elif metric == "categorical_tvd":
            receipt = {
                "status": "tested",
                "metric": metric,
                "total_variation_distance": 0.0,
                "category_shares": {
                    "asec": {"fixture": 1.0},
                    "acs": {"fixture": 1.0},
                },
            }
        else:
            receipt = {
                "status": "tested",
                "metric": metric,
                "legs": {
                    sign: {
                        "asec_incidence": 0.5,
                        "acs_incidence": 0.5,
                        "incidence_ratio_acs_over_asec": 1.0,
                        "quantile_envelope_distance": 0.0,
                    }
                    for sign in ("positive", "negative")
                },
            }
        comparisons[label] = receipt
    return comparisons


__all__ = [name for name in globals() if not name.startswith("__")]
