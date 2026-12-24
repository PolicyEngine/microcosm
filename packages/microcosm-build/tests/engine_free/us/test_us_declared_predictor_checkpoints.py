"""Changing a stage's predictors in the stage file makes saved checkpoints stale."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from importlib.resources import files
from pathlib import Path
from types import ModuleType

import pytest

from microcosm.build.us_runtime import (
    child_support,
    disability_benefits,
    prior_year_income,
    stacked_spine,
)
from test_support.microcosm_build.us_multispine_pool_tool import (
    _verified_inputs_fixture,
)
from test_support.paths import paths_for

_REPOSITORY = paths_for("microcosm-build").repository
_STAGE_FILE = Path(str(files("microcosm.build.us").joinpath("source_stages.json")))
each_stage = pytest.mark.parametrize(
    ("stage", "module", "operator"),
    [
        ("child_support_inputs", child_support, "with_us_child_support_inputs"),
        (
            "disability_benefits_input",
            disability_benefits,
            "with_us_disability_benefits",
        ),
        ("prior_year_income", prior_year_income, "with_us_prior_year_income_inputs"),
    ],
    ids=["child_support", "disability_benefits", "prior_year_income"],
)


def _drop_last_predictor(stage: str, path: Path) -> tuple[list[str], list[str]]:
    """Rewrite the stage file at ``path`` with one predictor fewer for a stage.

    Returns the stage's list before and after.
    """

    manifest = json.loads(path.read_text(encoding="utf-8"))
    (operation,) = (
        operation
        for row in manifest["stages"]
        if row["stage"] == stage
        for operation in row["operations"]
        if "predictors" in operation
    )
    listed = operation["predictors"]
    operation["predictors"] = listed[:-1]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return listed, listed[:-1]


def _load_tool(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"{name}_declared_predictors", _REPOSITORY / "tools" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pool_tool() -> ModuleType:
    return _load_tool("build_us_multispine_pool")


@pytest.fixture(scope="module")
def base_tool() -> ModuleType:
    return _load_tool("build_us_puf_support_base")


@each_stage
def test_a_changed_list_moves_the_stacked_checkpoint_identity(
    stage: str,
    module: ModuleType,
    operator: str,
    pool_tool: ModuleType,
    prime_primary_qrf_worker_identity: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    verified = _verified_inputs_fixture(pool_tool, tmp_path / "pins")
    monkeypatch.setattr(
        pool_tool,
        "pool_remaining_stage_input_manifest_receipt",
        lambda: {"fixture": "remaining-stage manifest"},
    )

    def identity() -> dict[str, object]:
        return pool_tool._stacked_checkpoint_base_identity(
            verified,
            stack_receipt={"sample_fraction": 0.01, "sample_seed": 578},
            sample_fraction=0.01,
            sample_seed=578,
            clone_attachment_fraction=1.0,
            clone_attachment_seed=578,
            policyengine_us_version="fixture",
        )

    def held(identity: dict[str, object]) -> list[str]:
        """The stage's own list, as the checkpoint identity holds it."""

        semantics = identity["pool_code"]["late_producer_resource_semantics"]
        (resource,) = (
            resource
            for row in semantics["producers"]
            if row["producer"] == f"source:{operator}"
            for resource in row["resources"].values()
        )
        (predictors,) = (
            operation["parameters"]["predictors"]
            for operation in resource["binding"]["source_stage_spec"][
                "resolved_stage_spec"
            ]["operations"]
            if "predictors" in operation["parameters"]
        )
        return predictors

    before = identity()
    changed = tmp_path / "us"
    changed.mkdir()
    shutil.copyfile(_STAGE_FILE, changed / "source_stages.json")
    listed, shorter = _drop_last_predictor(stage, changed / "source_stages.json")
    for reader in (stacked_spine, module):
        monkeypatch.setattr(reader, "files", lambda _package: changed)

    after = identity()
    assert held(before) == listed
    assert held(after) == shorter
    assert pool_tool._pool_checkpoint_identity_sha256(
        after
    ) != pool_tool._pool_checkpoint_identity_sha256(before)


@each_stage
def test_a_changed_list_stops_a_support_base_resume(
    stage: str,
    module: ModuleType,
    operator: str,
    base_tool: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # A checkout with the tool and the stage file at their own paths.
    checkout = tmp_path / "checkout"
    copies = [
        checkout / path.relative_to(_REPOSITORY)
        for path in (
            _REPOSITORY / "tools" / "build_us_puf_support_base.py",
            _REPOSITORY / "pyproject.toml",
            _REPOSITORY / "uv.lock",
            _STAGE_FILE,
        )
    ]
    for copy in copies:
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_REPOSITORY / copy.relative_to(checkout), copy)
    monkeypatch.setattr(base_tool, "__file__", str(copies[0]))
    args = base_tool._parse_args(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--puf-h5",
            str(tmp_path / "puf.h5"),
            "--out",
            str(tmp_path / "out"),
            "--without-block-ladder",
        ]
    )

    def open_checkpoints() -> object:
        return base_tool.StageRuntime(
            tmp_path / "checkpoints",
            base_tool.OUTER_STAGE_PIPELINE,
            run_config=base_tool._stage_run_config(args),
        )

    open_checkpoints()
    open_checkpoints()
    _drop_last_predictor(stage, copies[-1])

    with pytest.raises(ValueError, match="run_config differs"):
        open_checkpoints()
