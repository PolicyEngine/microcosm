"""Live-byte oracles for pure stacked authority and checkpoint projections."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from microcosm.build.spec_engine.loader import load_bundle
from microcosm.build.spec_engine.model import ResolvedSpec, thaw_json
from microcosm.build.spec_engine.stacked_authority_semantics import (
    project_stacked_authority_receipt,
    project_stacked_checkpoint_base_identity,
    project_stacked_checkpoint_static_components,
    stacked_identity_bytes,
)
from microcosm.build.us_runtime.stacked_spine import (
    stacked_spine_authority_receipt,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

ROOT = _TEST_PATHS.repository
MODULE = (
    ROOT / "packages/microcosm-build/src/microcosm/build/spec_engine/"
    "stacked_authority_semantics.py"
)


@pytest.fixture(scope="module")
def resolved_us_spec() -> ResolvedSpec:
    return load_bundle("us")


@pytest.fixture(scope="module")
def pool_tool() -> ModuleType:
    path = ROOT / "tools" / "build_us_multispine_pool.py"
    spec = importlib.util.spec_from_file_location(
        "spec_engine_stacked_identity_live_oracle",
        path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def test_authority_projection_is_field_and_byte_identical_to_live_generation_zero(
    resolved_us_spec: ResolvedSpec,
) -> None:
    projected = project_stacked_authority_receipt(resolved_us_spec)
    live = dict(stacked_spine_authority_receipt())

    assert projected == live
    assert stacked_identity_bytes(projected) == _canonical_bytes(live)
    assert projected["sha256"] == (
        "785fcb453d095c72b59fbc00427f79359bacaf1b0bf678665b42646d12151248"  # HUB-REPIN
    )
    assert {
        name: component["sha256"] for name, component in projected["components"].items()
    } == {
        "declared_surface": (
            "391069bf411a95ea9b79d685766c8b3a73bd04943a666ae89aab6bd8508df3f3"
        ),
        "gap_fill_plan": (
            "09028495292225a2b003cb66535b17f19af4a758d9bf264e441d87b73e1dca92"
        ),
        "joint_metric_registry": (
            "cacc6c11e114dbae3aaa2761cc6b3fcb1191cd9b689b1c2bd096614c51ebff8b"
        ),
        "late_producer_schedule": (
            "663bbb8856428c0805d9b982b8964f3c3a8bb88e7642b9505dc01e80c055e901"  # HUB-REPIN
        ),
        "metric_registry": (
            "2a7ad160f1df083ae3a0518063ead117acbd46b2365fe1a34dc19e7ee4971a27"
        ),
        "post_puf_transfer_surface": (
            "47872b6c2fbb56e9b8516c9ddeedf8cd59b7eb9c6b46692b99b6b5d453f4d955"
        ),
        "post_transfer_calibration": (
            "141519684c72ab84a077ae0f5716a0416f1e19da57262948e459633cbe560576"
        ),
        "puf_capital_gains_tail_support_contract": (
            "91bc9272cb7f28c6271fb9695ddf6ec05fe55b4458070fc47ae4a1d9607f3c89"
        ),
        "support_profile": (
            "fd8b92353f53f7e562a829b4d7c82b888d3ce25a436195d3b334b14132b73e46"
        ),
    }


def test_checkpoint_projection_is_field_and_byte_identical_to_live_oracle(
    resolved_us_spec: ResolvedSpec,
    pool_tool: ModuleType,
) -> None:
    verified = {
        "zeta": pool_tool._VerifiedInput(
            role="zeta",
            path=Path("unused-zeta"),
            expected_sha256="b" * 64,
            actual_sha256="b" * 64,
            size_bytes=23,
        ),
        "alpha": pool_tool._VerifiedInput(
            role="alpha",
            path=Path("unused-alpha"),
            expected_sha256="a" * 64,
            actual_sha256="a" * 64,
            size_bytes=17,
        ),
        "puma_ladder": pool_tool._VerifiedInput(
            role="puma_ladder",
            path=Path("unused-puma-ladder"),
            expected_sha256=pool_tool._STACKED_PUMA_LADDER_SHA256,
            actual_sha256=pool_tool._STACKED_PUMA_LADDER_SHA256,
            size_bytes=29,
        ),
        "congressional_district_vintage_crosswalk": pool_tool._VerifiedInput(
            role="congressional_district_vintage_crosswalk",
            path=Path("unused-cd-crosswalk"),
            expected_sha256=pool_tool._STACKED_CD_CROSSWALK_SHA256,
            actual_sha256=pool_tool._STACKED_CD_CROSSWALK_SHA256,
            size_bytes=77_935,
        ),
    }
    pins = {
        role: {"sha256": pin.actual_sha256, "size_bytes": pin.size_bytes}
        for role, pin in verified.items()
    }
    stack_receipt = {
        "sample_seed": 578,
        "sample_fraction": 0.25,
        "survey_samples": {
            "asec": {"realized_household_count": 3},
            "acs": {"realized_household_count": 5},
        },
        "unicode_probe": "Caf\u00e9",
    }
    generated = thaw_json(resolved_us_spec.generated_authorities)
    assert isinstance(generated, dict)
    engine_lock = generated["engine_abi_lock"]
    assert isinstance(engine_lock, dict)
    engine = engine_lock["engine"]
    assert isinstance(engine, dict)

    projected = project_stacked_checkpoint_base_identity(
        resolved_us_spec,
        input_pins=pins,
        stack_receipt=stack_receipt,
        sample_fraction=0.25,
        sample_seed=578,
        clone_attachment_fraction=0.4,
        clone_attachment_seed=991,
    )
    live = pool_tool._stacked_checkpoint_base_identity(
        verified,
        stack_receipt=stack_receipt,
        sample_fraction=0.25,
        sample_seed=578,
        clone_attachment_fraction=0.4,
        clone_attachment_seed=991,
        policyengine_us_version=str(engine["version"]),
    )

    assert projected == live
    assert stacked_identity_bytes(projected) == _canonical_bytes(live)
    assert list(projected["inputs"]) == [
        "alpha",
        "congressional_district_vintage_crosswalk",
        "puma_ladder",
        "zeta",
    ]
    assert (
        projected["pool_code"]["late_producer_schedule"]["schedule_sha256"]
        == "c99fcae40f1afa474d06cff7ce8fc239d9a57fc39642df8103c56b7cc5507430"  # HUB-REPIN
    )


def test_static_projection_selects_exact_defaulted_live_identity_components(
    resolved_us_spec: ResolvedSpec,
    pool_tool: ModuleType,
) -> None:
    generated = thaw_json(resolved_us_spec.generated_authorities)
    assert isinstance(generated, dict)
    engine_lock = generated["engine_abi_lock"]
    assert isinstance(engine_lock, dict)
    engine = engine_lock["engine"]
    assert isinstance(engine, dict)
    live = pool_tool._stacked_checkpoint_base_identity(
        {},
        stack_receipt={"sample_fraction": 1.0, "sample_seed": 578},
        sample_fraction=1.0,
        sample_seed=578,
        clone_attachment_fraction=1.0,
        clone_attachment_seed=578,
        policyengine_us_version=str(engine["version"]),
    )
    selected_keys = (
        "artifact_kind",
        "schema_version",
        "materializer_version",
        "pipeline",
        "period",
        "model_seed",
        "policyengine_us_version",
        "geography_assignment",
        "stacked_authority",
        "pool_code",
    )
    expected = {key: live[key] for key in selected_keys}

    projected = project_stacked_checkpoint_static_components(resolved_us_spec)

    assert projected == expected
    assert stacked_identity_bytes(projected) == _canonical_bytes(expected)
    assert not {"inputs", "sampling", "clone_attachment"}.intersection(projected)


def test_production_projector_has_no_executor_or_frozen_evidence_dependency() -> None:
    source = MODULE.read_text(encoding="utf-8")
    forbidden_import_fragments = (
        "from tools",
        "import tools",
        "country_spec",
        "us_runtime",
        "take_up_contract.json",
        "source_stages.json",
        "support_spine.json",
    )
    assert all(fragment not in source for fragment in forbidden_import_fragments)
