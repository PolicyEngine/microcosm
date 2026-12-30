import ast
import hashlib
import importlib.util
import inspect
import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build import FitWeightRecord
from microcosm.build.frame_checkpoint import (
    load_frame_checkpoint,
    write_frame_checkpoint,
)
from microcosm.build.outer_stage_runtime import frame_identity
from microcosm.build.us_runtime import (
    US_PUF_SUPPORT_FIT_NAME,
    clone_us_frame_for_puf_support,
)
from microcosm.build.us_runtime import puf_capital_gains_tail as tail_module
from microcosm.build.us_runtime.battery_bindings import us_declared_thresholds
from microcosm.build.us_runtime.puf_capital_gains_tail import (
    PUF_CAPITAL_GAINS_TAIL_MANIFEST_SCHEMA_VERSION,
    PUF_CAPITAL_GAINS_TAIL_STAGE_NAME,
    puf_capital_gains_tail_support_contract_identity,
)
from microcosm.build.us_runtime.puf_qrf_chain import PRIMARY_QRF_TARGET_ORDER
from microcosm.build.us_runtime.puf_support import (
    PUF_SE_HEALTH_DEDUCTION,
    PUF_TAX_DETAIL_NATIONAL_TAX_UNIT_OUTPUTS,
)
from microcosm.build.us_runtime.spm_independence_role import (
    US_SPM_INDEPENDENCE_ROLE_PROVENANCE_KEY,
    _role_binding_sha256,
)
from microcosm.build.us_runtime.spm_role_source import NATIVE_SPM_ROLE
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    MassChangeRecord,
    WeightKind,
    Weights,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_support_builder_module():
    root = _TEST_PATHS.repository
    path = root / "tools" / "build_us_puf_support_base.py"
    spec = importlib.util.spec_from_file_location("build_us_puf_support_base", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _stage_check_run(builder, tmp_path: Path):
    """Open the base part's check run around a stage function called alone.

    ``_run_all`` and each checkpointed step's process open it themselves. A
    stage run alone reaches none of the stages before it, so it runs as a
    sample build does: not a release candidate, so the entries it never
    reaches do not stop it, while a failed check still does.
    """

    return builder._base_check_run(
        SimpleNamespace(out=tmp_path / "out", asec_max_households=1)
    )


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
    ).hexdigest()


def _valid_capital_gains_tail_manifest() -> dict[str, object]:
    """Return the smallest schema-current manifest for repair-path tests."""

    record = {
        "donor_source_id": 1,
        "donor_weight": 1.0,
        "assigned_weight": 1.0,
        "donor_filing_status_code": 1,
        "donor_filing_status": "SINGLE",
        "donor_agi_band_index": 0,
        "donor_agi_band": "fixture",
        "donor_is_synthetic": False,
        "joint_vector": dict.fromkeys(tail_module._GAINS_VECTOR_COLUMNS, 0.0),
        "recipient_household_source_id": 1,
        "recipient_tax_unit_source_id": 1,
        "recipient_household_id": 1,
        "recipient_tax_unit_id": 1,
        "tail_household_id": 2,
        "tail_tax_unit_id": 2,
        "tail_person_id": 2,
    }
    records = [record]
    strata = [
        {
            "filing_status_code": code,
            "filing_status": name,
            "status": "attached" if code == 1 else "not_applicable",
            "observed_count": 1 if code == 1 else 0,
            "required_minimum": 1 if code == 1 else 0,
            "attached_donor_count": 1 if code == 1 else 0,
            "skipped_donor_count": 0,
        }
        for code, name in (
            (1, "SINGLE"),
            (2, "JOINT"),
            (3, "SEPARATE"),
            (4, "HEAD_OF_HOUSEHOLD"),
            (5, "SURVIVING_SPOUSE"),
        )
    ]
    recipient_support: dict[str, object] = {
        "contract": puf_capital_gains_tail_support_contract_identity(),
        "candidate_count": 1,
        "selected_donor_count": 1,
        "attached_donor_count": 1,
        "skipped_donor_count": 0,
        "attached_stratum_count": 1,
        "insufficient_support_stratum_count": 0,
        "not_applicable_stratum_count": 4,
        "insufficient_support_strata": [],
        "strata": strata,
    }
    recipient_support["sha256"] = _canonical_sha256(recipient_support)
    donor_projection = [
        {
            key: record[key]
            for key in (
                "donor_source_id",
                "donor_weight",
                "donor_filing_status_code",
                "donor_filing_status",
                "donor_agi_band_index",
                "donor_agi_band",
                "donor_is_synthetic",
                "joint_vector",
            )
        }
    ]
    assignment_projection = [
        {
            key: record[key]
            for key in (
                "donor_source_id",
                "assigned_weight",
                "recipient_household_source_id",
                "recipient_tax_unit_source_id",
                "recipient_household_id",
                "recipient_tax_unit_id",
                "tail_household_id",
                "tail_tax_unit_id",
                "tail_person_id",
            )
        }
    ]
    manifest: dict[str, object] = {
        "artifact_kind": "populace_puf_capital_gains_tail_transfer",
        "gains_level": tail_module.PUF_GAINS_LEVEL_WHOLE_TAX_FILE,
        "schema_version": PUF_CAPITAL_GAINS_TAIL_MANIFEST_SCHEMA_VERSION,
        "stage": PUF_CAPITAL_GAINS_TAIL_STAGE_NAME,
        "boundary": {"tail_record_count": 1},
        "joint_vector_columns": list(tail_module._GAINS_VECTOR_COLUMNS),
        "gift_columns": list(tail_module.PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS),
        "gift_assignment_sha256": "a" * 64,
        "gifts": {
            column: {
                "selected_donor_top_share": 0.0,
                "giving_donors": 0,
                "weighted_recipient": 0.0,
                "weighted_donor": 0.0,
                "difference": 0.0,
                "giving_copies": 0,
            }
            for column in tail_module.PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS
        },
        "recipient_support": recipient_support,
        "donor_records_sha256": _canonical_sha256(donor_projection),
        "assignment_sha256": _canonical_sha256(assignment_projection),
        "record_count": 1,
        "records": records,
    }
    manifest["manifest_sha256"] = _canonical_sha256(manifest)
    return manifest


def _minimal_us_frame() -> Frame:
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3], dtype="int64"),
            "person_household_id": np.asarray([1, 1, 2], dtype="int64"),
            "person_tax_unit_id": np.asarray([10, 10, 20], dtype="int64"),
            "person_spm_unit_id": np.asarray([100, 100, 200], dtype="int64"),
            "person_family_id": np.asarray([1000, 1000, 2000], dtype="int64"),
            "person_marital_unit_id": np.asarray([10000, 10000, 20000], dtype="int64"),
            "employment_income_before_lsr": np.asarray(
                [50_000, 20_000, 125_000], dtype="int64"
            ),
        }
    )
    tables = {
        "person": person,
        "household": pd.DataFrame(
            {
                "household_id": np.asarray([1, 2], dtype="int64"),
                "state_fips": np.asarray([6, 36], dtype="int64"),
            }
        ),
        "tax_unit": pd.DataFrame(
            {
                "tax_unit_id": np.asarray([10, 20], dtype="int64"),
                "filing_status_input": ["JOINT", "SINGLE"],
            }
        ),
        "spm_unit": pd.DataFrame({"spm_unit_id": np.asarray([100, 200])}),
        "family": pd.DataFrame({"family_id": np.asarray([1000, 2000])}),
        "marital_unit": pd.DataFrame({"marital_unit_id": np.asarray([10000, 20000])}),
    }
    strata = pd.Series(["asec_2024", "asec_2024", "asec_2023"], name="stratum")
    weights = {
        "household": Weights(
            values=np.asarray([100.0, 300.0]),
            kind=WeightKind.DESIGN,
        )
    }
    return Frame(tables, US_SCHEMA, weights, strata)


def _raw_asec_frame() -> Frame:
    source = _minimal_us_frame()
    tables = {entity: source.table(entity).copy() for entity in source.entities}
    person = tables["person"].drop(columns=["employment_income_before_lsr"])
    person["source_year"] = np.asarray([2022, 2022, 2022], dtype=np.int64)
    person["source_household_id"] = np.asarray([101, 101, 202], dtype=np.int64)
    person["source_person_id"] = np.asarray(
        [f"{value:022d}" for value in (1, 2, 3)],
        dtype=object,
    )
    person["source_row_id"] = np.asarray([0, 1, 2], dtype=np.int64)
    person["PERIDNUM"] = person["source_person_id"].to_numpy()
    person["P_SEQ"] = np.asarray([1, 2, 1], dtype=np.int64)
    person["A_LINENO"] = np.asarray([1, 2, 1], dtype=np.int64)
    person["A_AGE"] = np.asarray([31, 29, 50], dtype=np.int64)
    person["PERRP"] = np.asarray([40, 43, 41], dtype=np.int64)
    tables["person"] = person
    return Frame(
        tables,
        source.schema,
        {entity: source.weights_for(entity) for entity in source.weighted_entities},
        pd.Series(["asec_2022"] * 3, name="stratum"),
    )


def _weeks_source() -> pd.DataFrame:
    source = pd.DataFrame(
        {
            "PH_SEQ": [101, 101, 202],
            "P_SEQ": [1, 2, 1],
            "A_LINENO": [1, 2, 1],
            "PERIDNUM": [f"{value:022d}" for value in (1, 2, 3)],
            "LKWEEKS": [7, -1, 12],
        }
    )
    source.attrs["source_audit"] = {"rows": 3}
    return source


def _education_source() -> pd.DataFrame:
    source = pd.DataFrame(
        {
            "source_year": [2022, 2022, 2022],
            "PH_SEQ": [101, 101, 202],
            "P_SEQ": [1, 2, 1],
            "A_LINENO": [1, 2, 1],
            "PERIDNUM": [f"{value:022d}" for value in (1, 2, 3)],
            "ED_VAL": [0.0, 500.0, 1_000.0],
            "A_LFSR": [1, 3, 7],
        }
    )
    source.attrs["source_audit"] = {2022: {"rows": 3}}
    return source


def _public_assistance_type_source() -> pd.DataFrame:
    source = pd.DataFrame(
        {
            "source_year": [2022, 2022, 2022],
            "PH_SEQ": [101, 101, 202],
            "P_SEQ": [1, 2, 1],
            "A_LINENO": [1, 2, 1],
            "PERIDNUM": [f"{value:022d}" for value in (1, 2, 3)],
            "PAW_VAL": [0.0, 250.0, 125.0],
            "PAW_TYP": [0, 1, 2],
        }
    )
    source.attrs["source_audit"] = {2022: {"rows": 3}}
    return source


def _pension_source() -> pd.DataFrame:
    source = pd.DataFrame(
        {
            "source_year": [2022, 2022, 2022],
            "PH_SEQ": [101, 101, 202],
            "P_SEQ": [1, 2, 1],
            "A_LINENO": [1, 2, 1],
            "PERIDNUM": [f"{value:022d}" for value in (1, 2, 3)],
            "PNSN_VAL": [0.0, 0.0, 0.0],
            "PEN_SC1": [0, 0, 0],
            "PEN_SC2": [0, 0, 0],
            "PEN_VAL1": [0.0, 0.0, 0.0],
            "PEN_VAL2": [0.0, 0.0, 0.0],
        }
    )
    source.attrs["source_audit"] = {2022: {"rows": 3}}
    return source


def _pooled_source_receipt(tmp_path: Path) -> dict[str, object]:
    return {
        "kind": "pooled_asec",
        "target_year": 2022,
        "sources": [
            {
                "year": 2022,
                "path": str((tmp_path / "asec_2022.h5").resolve()),
                "sha256": "a" * 64,
                "share": 1.0,
                "max_households": None,
            }
        ],
        "support_spine_spec": None,
        "metadata": {"weighted_person_population": 400.0},
    }


def _with_person_column(frame: Frame, column: str, values: np.ndarray) -> Frame:
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"][column] = values
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _raw_stage_args(builder, tmp_path: Path, extra: tuple[str, ...] = ()):
    return builder._parse_args(
        [
            *extra,
            "--asec-h5",
            f"2022={tmp_path / 'asec_2022.h5'}",
            "--target-year",
            "2022",
            "--puf-h5",
            str(tmp_path / "puf.h5"),
            "--asec-2023-weeks-unemployed-source",
            str(tmp_path / "asec_weeks.zip"),
            "--asec-education-source",
            f"2022={tmp_path / 'asec_education.zip'}",
            "--out",
            str(tmp_path / "out"),
            "--without-block-ladder",
            "--stage",
            "source_construction",
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
        ]
    )


def _patch_raw_stage_sources(
    monkeypatch: pytest.MonkeyPatch,
    builder,
    *,
    frame: Frame,
    source_receipt: dict[str, object],
) -> None:
    monkeypatch.setattr(
        builder,
        "_load_base_frame_from_args",
        lambda _args: (frame, source_receipt),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_2023_weeks_unemployed_source",
        lambda _path: _weeks_source(),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_education_assistance_sources",
        lambda _paths, *, income_years: _education_source(),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_public_assistance_type_sources",
        lambda _paths, *, income_years: _public_assistance_type_source(),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_pension_sources",
        lambda _paths, *, income_years: _pension_source(),
    )
    monkeypatch.setattr(
        builder,
        "_builder_code_identity",
        lambda: {"source_sha256": "raw-stage-fixture"},
    )
    monkeypatch.setattr(builder, "_sha256", lambda _path: "f" * 64)


def _support_donor() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "filing_status_code": [1.0, 2.0, 4.0, 1.0],
            "tax_unit_person_count": [1.0, 2.0, 1.0, 2.0],
            "employment_income_before_lsr": [1_000.0, 2_000.0, 3_000.0, 4_000.0],
            "weight": [1.0, 1.0, 1.0, 1.0],
        }
    )


def _minimal_us_puf_support_frame() -> Frame:
    # Tax detail goes to a unit's head and spouse, so each person needs a role
    # (microcosm#2105).
    with_ages = _with_person_column(
        _minimal_us_frame(),
        "age",
        np.asarray([42, 40, 51], dtype="int64"),
    )
    return _with_person_column(
        with_ages,
        "tax_unit_role_input",
        np.asarray(["HEAD", "SPOUSE", "HEAD"], dtype=object),
    )


def test_equivalence_h5_metadata_mode_disables_all_leaf_timestamps(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")  # pandas HDF backend patched by the metadata mode
    builder = _load_support_builder_module()
    paths = [tmp_path / "first.h5", tmp_path / "second.h5"]
    for path in paths:
        with builder._without_pytables_leaf_timestamps(True):
            with pd.HDFStore(path, mode="w") as store:
                store.put(
                    "person",
                    pd.DataFrame({"value": [1.0, 2.0]}),
                    format="table",
                    data_columns=True,
                )
        import tables

        with tables.open_file(path, mode="r") as h5:
            leaves = list(h5.walk_nodes("/", classname="Leaf"))
            assert leaves
            assert all(leaf._get_obj_timestamps().ctime == 0 for leaf in leaves)
    assert paths[0].read_bytes() == paths[1].read_bytes()


_SUPPORT_FIT_KWARGS = dict(
    predictors=(
        "puf_predictor_filing_status_code",
        "puf_predictor_tax_unit_person_count",
    ),
    person_outputs=("employment_income_before_lsr",),
    tax_unit_outputs=(),
    n_estimators=4,
    seed=0,
)


class TestBaseBuildWeightsAudit:
    """The base build records and enforces the PUF-support fit's weight kind.

    This is what makes the build-level weights audit (microcosm #300) real for the
    actual production tool: ``impute_and_audit_us_puf_support`` runs the fit,
    records its resolved weight kind, writes the audit into the build summary, and
    aborts the build on a failing audit. Engine-free — the imputation's
    formula-owned guard degrades to its static seed without ``policyengine_us``.
    """

    def test_base_build_records_design_weight_kind_in_the_summary(
        self, tmp_path: Path
    ) -> None:
        builder = _load_support_builder_module()

        with _stage_check_run(builder, tmp_path):
            _imputed, weights_audit = builder.impute_and_audit_us_puf_support(
                clone_us_frame_for_puf_support(_minimal_us_puf_support_frame()),
                _support_donor(),
                tail_bound_diagnostics=[],
                **_SUPPORT_FIT_KWARGS,
            )

        assert weights_audit["passed"] is True
        assert weights_audit["failures"] == []
        assert weights_audit["details"]["resolved_weight_kinds"] == {
            US_PUF_SUPPORT_FIT_NAME: "design"
        }

    def test_base_build_summary_json_carries_the_audit(self, tmp_path: Path) -> None:
        # The audit record must survive JSON serialization the summary uses.
        builder = _load_support_builder_module()

        with _stage_check_run(builder, tmp_path):
            _imputed, weights_audit = builder.impute_and_audit_us_puf_support(
                clone_us_frame_for_puf_support(_minimal_us_puf_support_frame()),
                _support_donor(),
                tail_bound_diagnostics=[],
                **_SUPPORT_FIT_KWARGS,
            )
        round_tripped = json.loads(json.dumps({"weights_audit": weights_audit}))

        assert round_tripped["weights_audit"]["details"]["resolved_weight_kinds"] == {
            US_PUF_SUPPORT_FIT_NAME: "design"
        }

    def test_national_paths_both_request_the_last_deduction_draw(
        self, monkeypatch, tmp_path
    ) -> None:
        builder = _load_support_builder_module()
        params = inspect.signature(builder.impute_and_audit_us_puf_support).parameters
        assert (
            params["tax_unit_outputs"].default
            == PUF_TAX_DETAIL_NATIONAL_TAX_UNIT_OUTPUTS
        )
        args = SimpleNamespace(
            checkpoint_dir=tmp_path,
            puf_h5=tmp_path / "processed",
            puf_source_year_csv=tmp_path / "source",
            ledger_facts=tmp_path / "facts",
            target_year=2024,
            seed=23,
            n_estimators=2,
        )
        monkeypatch.setattr(
            builder,
            "_checked_puf_donor",
            lambda args: (_support_donor(), {"tail_preflight": {}}),
        )
        monkeypatch.setattr(builder, "_puf_e01000_reconciliation_basis", lambda *a: {})
        monkeypatch.setattr(builder, "_sha256", lambda path: "synthetic")
        captured = {}
        monkeypatch.setattr(
            builder,
            "initialize_primary_puf_qrf_chain",
            lambda *a, **kwargs: captured.update(kwargs),
        )
        expanded, _ = builder._clone_feature_extraction_stage(
            args, _minimal_us_puf_support_frame()
        )
        assert captured["tax_unit_outputs"] == params["tax_unit_outputs"].default
        assert captured["tax_unit_outputs"][-1] == PUF_SE_HEALTH_DEDUCTION

        # A resume from a chain without this draw must not reach placement.
        monkeypatch.setattr(
            builder, "primary_qrf_target_order", lambda path: PRIMARY_QRF_TARGET_ORDER
        )
        with pytest.raises(ValueError, match="health deduction last"):
            builder._qrf_finalization_stage(args, expanded)

    def test_qrf_finalization_stage_records_tail_bound_diagnostics(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        builder = _load_support_builder_module()
        record = {
            "output": "non_sch_d_capital_gains",
            "rule": "weighted_positive_donor_quantile",
            "quantile": 0.999,
            "bound_value": 100.0,
            "clipped_row_count": 2,
            "clipped_mass_before": 1_903.0,
            "clipped_mass_after": 700.0,
        }

        def fake_finalize(
            frame, _checkpoint_dir, *, tail_bound_diagnostics, survey_rental_map
        ):
            assert tail_bound_diagnostics is not None
            assert survey_rental_map == {}
            tail_bound_diagnostics.append(record)
            return frame, "design"

        monkeypatch.setattr(
            builder,
            "finalize_primary_puf_qrf_chain",
            fake_finalize,
        )
        monkeypatch.setattr(
            builder,
            "primary_qrf_target_order",
            lambda path: builder.NATIONAL_QRF_TARGET_ORDER,
        )
        with _stage_check_run(builder, tmp_path):
            _frame, metadata = builder._qrf_finalization_stage(
                SimpleNamespace(checkpoint_dir=tmp_path),
                clone_us_frame_for_puf_support(
                    _minimal_us_puf_support_frame().with_columns(
                        "person",
                        RNT_VAL=[1, 2, 3],
                        rental_income=[1.0, 2.0, 3.0],
                        taxable_interest_income=[0.0] * 3,
                        short_term_capital_gains=[0.0] * 3,
                    )
                ),
            )

        assert metadata["survey_rental_map"]["rule"] == "survey_rental_line_26"
        assert metadata["puf_tax_detail_tail_bounds"] == [record]
        assert json.loads(json.dumps(metadata))["puf_tax_detail_tail_bounds"] == [
            record
        ]

    @pytest.mark.parametrize("staged", [False, True])
    def test_capital_gains_tail_stage_writes_and_binds_manifest(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        staged: bool,
    ) -> None:
        builder = _load_support_builder_module()
        frame = _minimal_us_frame()
        donor = pd.DataFrame({"donor": [1], PUF_SE_HEALTH_DEDUCTION: [2.0]})
        manifest = {
            "manifest_sha256": "payload-sha",
            "donor_records_sha256": "donor-sha",
            "assignment_sha256": "assignment-sha",
            "record_count": 2,
            "boundary": {"quantile": 0.995, "realized_boundary": 1.5},
            "weight_domain": {"assigned_tail_weight": 4.0},
            "joint_vector_columns": ["short_term_capital_gains"],
            "gift_columns": list(tail_module.PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS),
            "gift_assignment_sha256": "a" * 64,
            "gifts": {"fixture": True},
            "joint_vector_policy": {"legs_scaled_independently": False},
            "clone": {"household_weight_difference": 0.0},
            "carrier_reconciliation": {"passed": True},
            "tail_distribution_receipts": {
                "donor": {},
                "frame_after_stage": {
                    "positive_mass_five_x_target_exceeded": True,
                },
            },
            "signed_leg_reconciliation": {"short_term_capital_gains": {}},
            "tail_concentration_gate": {"passed": True},
            "frame_after_stage_concentration_gate": {"passed": True},
        }
        captured: dict[str, object] = {}

        def fake_transfer(actual_frame, actual_donor, *, seed, gains_level):
            captured["frame"] = actual_frame
            captured["donor"] = actual_donor
            captured["seed"] = seed
            captured["gains_level"] = gains_level
            return actual_frame, manifest

        def fake_write(path, actual_manifest):
            captured.setdefault("paths", []).append(path)
            captured["manifest"] = actual_manifest
            return "file-sha"

        monkeypatch.setattr(builder, "transfer_puf_capital_gains_tail", fake_transfer)
        monkeypatch.setattr(
            builder,
            "puf_capital_gains_by_half",
            lambda actual_frame, *, ceiling: {"frame": actual_frame, "at": ceiling},
        )
        monkeypatch.setattr(
            builder,
            "write_puf_capital_gains_tail_manifest",
            fake_write,
        )
        checkpoint_dir = tmp_path / "checkpoints" if staged else None
        actual_frame, metadata = builder._capital_gains_tail_transfer_stage(
            SimpleNamespace(
                out=tmp_path,
                checkpoint_dir=checkpoint_dir,
                target_year=2024,
                seed=567,
                puf_gains_level="whole_tax_file",
            ),
            frame,
            donor=donor,
        )

        assert actual_frame is frame
        manifest_filename = "base_populace_us_2024_puf_capital_gains_tail.manifest.json"
        manifest_path = tmp_path / manifest_filename
        checkpoint_manifest_path = manifest_path
        expected_paths = [manifest_path]
        if checkpoint_dir is not None:
            checkpoint_manifest_path = checkpoint_dir / "artifacts" / manifest_filename
            expected_paths.append(checkpoint_manifest_path)
        pd.testing.assert_frame_equal(
            captured.pop("donor"), pd.DataFrame({"donor": [1]})
        )
        assert captured == {
            "frame": frame,
            "seed": 567,
            "gains_level": "whole_tax_file",
            "paths": expected_paths,
            "manifest": manifest,
        }
        assert metadata["manifest_file_sha256"] == "file-sha"
        assert metadata["checkpoint_manifest_path"] == str(checkpoint_manifest_path)
        assert metadata["manifest_sha256"] == "payload-sha"
        assert metadata["record_count"] == 2
        for key in ("gift_columns", "gift_assignment_sha256", "gifts"):
            assert metadata[key] == manifest[key]
        assert metadata["boundary"] == manifest["boundary"]
        assert metadata["gains_level"] == "whole_tax_file"
        assert metadata["ordinary_copies"] is None
        assert metadata["gains_by_half"] == {"frame": frame, "at": 1.5}
        assert metadata["tail_concentration_gate"] == {"passed": True}

    def test_capital_gains_tail_stage_enforces_five_x_target(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        builder = _load_support_builder_module()
        monkeypatch.setattr(
            builder,
            "transfer_puf_capital_gains_tail",
            lambda frame, _donor, *, seed, gains_level: (
                frame,
                {
                    "tail_distribution_receipts": {
                        "frame_after_stage": {
                            "positive_mass_five_x_target_exceeded": False,
                            "positive_mass_five_x_ceiling": 1.2e12,
                            "positive_mass_five_x_target": 1.2709e12,
                        }
                    }
                },
            ),
        )
        monkeypatch.setattr(
            builder,
            "write_puf_capital_gains_tail_manifest",
            lambda *_args: pytest.fail("failed ceiling was written"),
        )

        with pytest.raises(ValueError, match="did not clear"):
            builder._capital_gains_tail_transfer_stage(
                SimpleNamespace(
                    out=tmp_path,
                    checkpoint_dir=None,
                    target_year=2024,
                    seed=567,
                    puf_gains_level="rest_of_tax_file",
                ),
                _minimal_us_frame(),
                donor=pd.DataFrame({"donor": [1]}),
            )

    @pytest.mark.parametrize("damage", ["missing", "tampered"])
    def test_capital_gains_tail_manifest_repairs_from_checkpoint_copy(
        self,
        damage: str,
        tmp_path: Path,
    ) -> None:
        builder = _load_support_builder_module()
        manifest = _valid_capital_gains_tail_manifest()
        output = tmp_path / "out" / "tail.json"
        checkpoint = tmp_path / "checkpoints" / "artifacts" / "tail.json"
        file_sha256 = builder.write_puf_capital_gains_tail_manifest(
            output,
            manifest,
        )
        assert (
            builder.write_puf_capital_gains_tail_manifest(checkpoint, manifest)
            == file_sha256
        )
        metadata = {
            "manifest_path": str(output),
            "checkpoint_manifest_path": str(checkpoint),
            "manifest_file_sha256": file_sha256,
            "manifest_sha256": manifest["manifest_sha256"],
            "donor_records_sha256": manifest["donor_records_sha256"],
            "assignment_sha256": manifest["assignment_sha256"],
            "record_count": 1,
        }
        if damage == "missing":
            output.unlink()
        else:
            output.write_text("{}\n", encoding="utf-8")

        repaired = builder._ensure_capital_gains_tail_manifest(metadata)

        assert repaired == manifest
        assert output.read_bytes() == checkpoint.read_bytes()

    def test_capital_gains_tail_manifest_refuses_when_both_copies_are_invalid(
        self,
        tmp_path: Path,
    ) -> None:
        builder = _load_support_builder_module()
        output = tmp_path / "out.json"
        checkpoint = tmp_path / "checkpoint.json"
        output.write_text("{}\n", encoding="utf-8")
        checkpoint.write_text("{}\n", encoding="utf-8")

        with pytest.raises(RuntimeError, match="No valid"):
            builder._ensure_capital_gains_tail_manifest(
                {
                    "manifest_path": str(output),
                    "checkpoint_manifest_path": str(checkpoint),
                    "manifest_file_sha256": "expected",
                    "manifest_sha256": "payload",
                    "donor_records_sha256": "donor",
                    "assignment_sha256": "assignment",
                    "record_count": 1,
                }
            )

    def test_base_build_aborts_when_the_audit_fails(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Prove the wiring can actually fail the build: a fit that resolves
        # unweighted (simulated by recording a "none" record) makes the check
        # run stop the build with SystemExit naming the fit, so a release
        # cannot ship a silently unweighted support fit.
        builder = _load_support_builder_module()

        def fake_impute(expanded, donor, *, fit_records=None, **_kwargs):
            if fit_records is not None:
                fit_records.append(FitWeightRecord(US_PUF_SUPPORT_FIT_NAME, "none"))
            return expanded

        monkeypatch.setattr(builder, "impute_us_puf_tax_detail_support", fake_impute)

        with (
            _stage_check_run(builder, tmp_path),
            pytest.raises(SystemExit) as exc,
        ):
            builder.impute_and_audit_us_puf_support(
                clone_us_frame_for_puf_support(_minimal_us_frame()),
                _support_donor(),
                **_SUPPORT_FIT_KWARGS,
            )

        assert "[us_base_weights_audit]" in str(exc.value)
        assert US_PUF_SUPPORT_FIT_NAME in str(exc.value)
        assert "unweighted" in str(exc.value)


def test_cd_vintage_crosswalk_requires_cd_assignment() -> None:
    builder = _load_support_builder_module()

    with pytest.raises(SystemExit) as exc:
        builder._parse_args(
            [
                "--base-h5",
                "base.h5",
                "--puf-h5",
                "puf.h5",
                "--out",
                "out",
                "--congressional-district-vintage-crosswalk",
                "crosswalk.csv",
            ]
        )

    assert exc.value.code == 2


def test_pooled_asec_mode_rejects_base_h5_at_parse_time() -> None:
    builder = _load_support_builder_module()

    with pytest.raises(SystemExit) as exc:
        builder._parse_args(
            [
                "--base-h5",
                "base.h5",
                "--asec-h5",
                "2024=asec_2024.h5",
                "--puf-h5",
                "puf.h5",
                "--out",
                "out",
            ]
        )

    assert exc.value.code == 2


def test_weeks_unemployed_source_override_parses() -> None:
    builder = _load_support_builder_module()

    args = builder._parse_args(
        [
            "--base-h5",
            "base.h5",
            "--puf-h5",
            "puf.h5",
            "--asec-2023-weeks-unemployed-source",
            "asecpub23csv.zip",
            "--out",
            "out",
            "--without-block-ladder",
        ]
    )

    assert args.asec_2023_weeks_unemployed_source == Path("asecpub23csv.zip")


def test_stage_cli_defaults_to_legacy_all_without_checkpoints() -> None:
    builder = _load_support_builder_module()

    args = builder._parse_args(
        [
            "--base-h5",
            "base.h5",
            "--puf-h5",
            "puf.h5",
            "--out",
            "out",
            "--without-block-ladder",
        ]
    )

    assert args.stage == "all"
    assert args.checkpoint_dir is None


def test_reconciled_outer_pipeline_order_is_locked() -> None:
    builder = _load_support_builder_module()
    expected = (
        "source_construction",
        "pre_clone_enrichment",
        "clone_feature_extraction",
        "primary_qrf_chain",
        "qrf_finalization",
        "capital_gains_tail_transfer",
        "capital_gain_distributions",
        "qbi_reconciliation",
        "wic_post_clone",
        "housing_assistance",
        "prior_year_income_post_clone",
        "child_support_post_clone",
        "disability_benefits_post_clone",
        "workers_compensation_post_clone",
        "weeks_unemployed_post_clone",
        "childcare_post_clone",
        "adult_care_post_clone",
        "energy_subsidy_post_clone",
        "retirement_contributions_post_clone",
        "retirement_distributions_post_clone",
        "education_inputs_post_clone",
        "congressional_district_assignment",
        "block_ladder_assignment",
        "final_export",
    )

    assert builder.PIPELINE_STEPS == expected
    assert builder.OUTER_STAGE_PIPELINE.names == expected
    assert tuple(name for name, _boundaries in builder.STAGE_BOUNDARIES) == expected


def test_raw_stage_copy_adds_only_exact_source_mappings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    args = _raw_stage_args(builder, tmp_path)
    source = _raw_asec_frame()
    before = frame_identity(source)
    monkeypatch.setattr(
        builder,
        "load_asec_2023_weeks_unemployed_source",
        lambda _path: _weeks_source(),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_education_assistance_sources",
        lambda _paths, *, income_years: _education_source(),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_public_assistance_type_sources",
        lambda _paths, *, income_years: _public_assistance_type_source(),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_pension_sources",
        lambda _paths, *, income_years: _pension_source(),
    )

    raw, mappings = builder._asec_raw_source_mapping_frame(
        args,
        source,
        weeks_path=tmp_path / "asec_weeks.zip",
    )

    assert frame_identity(source) == before
    assert "LKWEEKS" not in source.table("person")
    assert "ED_VAL" not in source.table("person")
    assert "A_LFSR" not in source.table("person")
    assert "PAW_TYP" not in source.table("person")
    assert "PEN_VAL1" not in source.table("person")
    assert "PEN_VAL2" not in source.table("person")
    assert raw.table("person")["LKWEEKS"].tolist() == [7.0, -1.0, 12.0]
    assert raw.table("person")["ED_VAL"].tolist() == [0.0, 500.0, 1_000.0]
    assert raw.table("person")["A_LFSR"].tolist() == [1, 3, 7]
    assert raw.table("person")["PAW_TYP"].tolist() == [0, 1, 2]
    assert raw.table("person")["PERRP"].tolist() == [40, 43, 41]
    assert set(mappings) == {
        "A_LFSR", "ED_VAL", "LKWEEKS", "PAW_TYP", "PEN_VAL1", "PEN_VAL2"
    }
    assert all(
        mapping["operation"] == "exact_source_join"
        and mapping["join_keys"] == ["source_year", "PERIDNUM"]
        for mapping in mappings.values()
    )
    builder.assert_operator_free_source_frame(raw, label="raw-stage fixture")


def test_direct_builder_attaches_measured_labor_force_status_without_mutation() -> None:
    builder = _load_support_builder_module()
    source = _raw_asec_frame()
    before = frame_identity(source)

    attached = builder._with_asec_labor_force_status_source(
        source,
        _education_source(),
    )

    assert frame_identity(source) == before
    assert "A_LFSR" not in source.table("person")
    assert attached.table("person")["A_LFSR"].tolist() == [1, 3, 7]
    assert np.array_equal(
        attached.weights_for("household").values,
        source.weights_for("household").values,
    )


def test_direct_immigration_path_uses_labor_force_status_ephemerally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_support_builder_module()
    source = _raw_asec_frame()
    observed: list[list[int]] = []

    def immigration(frame: Frame, *, seed: int, time_period: int) -> Frame:
        observed.append(frame.table("person")["A_LFSR"].tolist())
        return frame

    monkeypatch.setattr(builder, "with_us_immigration_inputs", immigration)
    result = builder._with_us_immigration_inputs_from_asec_source(
        source,
        _education_source(),
        seed=7,
        time_period=2024,
    )

    assert observed == [[1, 3, 7]]
    assert "A_LFSR" not in source.table("person")
    assert "A_LFSR" not in result.table("person")


# SHA-256 of what checkpoints of the frames these steps build from the
# fixtures below hold once read back (`_decoded_checkpoint_sha256`), recorded
# with the steps as they were on main before they stopped copying every table:
# the raw ASEC step at 794611a (merge of #1929), with the pension join,
# extended with measured A_LFSR for #767, and the base H5 loader at 5842909 (merge of #1887). Both H5 formats give the
# loader the same data.
_RAW_STAGE_CHECKPOINT_SHA256 = (
    "6708a2e52671f9e28ec13a6e33b6956fb93a5441f2e9ac7da4c1ce275e942f4e"
)
_LOADED_BASE_CHECKPOINT_SHA256 = (
    "49fccc0927e192335ae49774af361723702353ac68f4adad11d948fa4197bf8d"
)


def _raw_asec_frame_with_receipts() -> Frame:
    """The raw ASEC fixture with a mass-log entry and stage metadata to carry."""

    frame = _raw_asec_frame()
    return Frame(
        {entity: frame.table(entity) for entity in frame.entities},
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=(
            MassChangeRecord(
                entity="household",
                old_total=300.0,
                new_total=400.0,
                declared_factor=None,
                reason="fixture pooling before the raw source copy",
            ),
        ),
        metadata={"fixture_receipt": {"step": "source_construction"}},
    )


def _patch_raw_stage_source_files(monkeypatch: pytest.MonkeyPatch, builder) -> None:
    monkeypatch.setattr(
        builder,
        "load_asec_2023_weeks_unemployed_source",
        lambda _path: _weeks_source(),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_education_assistance_sources",
        lambda _paths, *, income_years: _education_source(),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_public_assistance_type_sources",
        lambda _paths, *, income_years: _public_assistance_type_source(),
    )
    monkeypatch.setattr(
        builder,
        "load_asec_pension_sources",
        lambda _paths, *, income_years: _pension_source(),
    )


def _columns_in_other_memory(result: pd.DataFrame, source: pd.DataFrame) -> list[str]:
    """The NumPy-backed columns of ``source`` that ``result`` holds in other memory."""

    return [
        column
        for column in source.columns
        if isinstance(source[column].dtype, np.dtype)
        and not np.shares_memory(result[column].to_numpy(), source[column].to_numpy())
    ]


def _decoded_checkpoint_sha256(frame: Frame, path: Path) -> str:
    """SHA-256 of what a checkpoint of ``frame`` holds once read back.

    It covers each table's name, column names, dtypes, index and values, the
    weights, the strata and the mass log, so it changes with the data a
    checkpoint holds and not with the HDF5 library's file layout.
    """

    write_frame_checkpoint(path, frame)
    loaded = load_frame_checkpoint(path).frame
    digest = hashlib.sha256()
    for name in loaded.entities:
        table = loaded.table(name)
        header = (name, list(table.columns), [str(dtype) for dtype in table.dtypes])
        digest.update(repr(header).encode())
        digest.update(
            pd.util.hash_pandas_object(table, index=True).to_numpy().tobytes()
        )
    for entity in loaded.weighted_entities:
        weights = loaded.weights_for(entity)
        digest.update(repr((entity, weights.kind.value)).encode())
        digest.update(np.ascontiguousarray(weights.values).tobytes())
    digest.update(
        pd.util.hash_pandas_object(loaded.strata, index=True).to_numpy().tobytes()
    )
    digest.update(repr(loaded.mass_log).encode())
    return digest.hexdigest()


def test_raw_stage_copy_shares_every_table_the_source_joins_leave_alone(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    _patch_raw_stage_source_files(monkeypatch, builder)
    source = _raw_asec_frame_with_receipts()

    raw, _mappings = builder._asec_raw_source_mapping_frame(
        _raw_stage_args(builder, tmp_path),
        source,
        weeks_path=tmp_path / "asec_weeks.zip",
    )

    # The five joins write a new person table; every other table, and the
    # weights, are the source's own memory.
    group_entities = [entity for entity in source.entities if entity != "person"]
    assert {
        entity: _columns_in_other_memory(raw.table(entity), source.table(entity))
        for entity in group_entities
    } == {entity: [] for entity in group_entities}
    assert np.shares_memory(
        raw.weights_for("household").values,
        source.weights_for("household").values,
    )
    assert raw.mass_log == source.mass_log
    assert raw.metadata == source.metadata


def test_raw_stage_copy_checkpoint_holds_the_data_main_wrote(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    _patch_raw_stage_source_files(monkeypatch, builder)

    raw, _mappings = builder._asec_raw_source_mapping_frame(
        _raw_stage_args(builder, tmp_path),
        _raw_asec_frame_with_receipts(),
        weeks_path=tmp_path / "asec_weeks.zip",
    )

    assert (
        _decoded_checkpoint_sha256(raw, tmp_path / "raw_stage.frame.h5")
        == _RAW_STAGE_CHECKPOINT_SHA256
    )


def _write_base_h5(path: Path, h5_format: str) -> None:
    """A two-household US H5 in the table layout the base H5 loader reads.

    ``h5_format`` is pandas' HDF format. US base H5s are written in
    ``"table"`` format with data columns, which pandas reads back as views
    into one record array per table; ``"fixed"`` gives one array per block.
    """

    tables = {
        "person": pd.DataFrame(
            {
                "person_id": np.asarray([1, 2, 3], dtype="int64"),
                "person_household_id": np.asarray([1, 1, 2], dtype="int64"),
                "person_tax_unit_id": np.asarray([10, 10, 20], dtype="int64"),
                "person_spm_unit_id": np.asarray([100, 100, 200], dtype="int64"),
                "person_family_id": np.asarray([1000, 1000, 2000], dtype="int64"),
                "person_marital_unit_id": np.asarray(
                    [10000, 10000, 20000], dtype="int64"
                ),
                "age": np.asarray([41.0, 39.0, 67.0]),
                "employment_income_before_lsr": np.asarray([50_000.0, 20_000.0, 0.0]),
            }
        ),
        "household": pd.DataFrame(
            {
                "household_id": np.asarray([1, 2], dtype="int64"),
                "household_weight": np.asarray([1_250.5, 830.25]),
                "state_fips": np.asarray([6, 36], dtype="int64"),
            }
        ),
        "tax_unit": pd.DataFrame({"tax_unit_id": np.asarray([10, 20], dtype="int64")}),
        "spm_unit": pd.DataFrame(
            {"spm_unit_id": np.asarray([100, 200], dtype="int64")}
        ),
        "family": pd.DataFrame({"family_id": np.asarray([1000, 2000], dtype="int64")}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.asarray([10000, 20000], dtype="int64")}
        ),
    }
    with pd.HDFStore(path, mode="w") as store:
        for name, table in tables.items():
            if h5_format == "table":
                store.put(name, table, format="table", data_columns=True)
            else:
                store.put(name, table, format="fixed")


def _install_recording_dataset_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> list[object]:
    """Stand in for ``policyengine_us.data.USSingleYearDataset``.

    Like the real class, it reads each table from the H5 into a new
    DataFrame that only the dataset object holds. Each dataset it makes is
    appended to the returned list.
    """

    datasets: list[object] = []

    class RecordingDataset:
        def __init__(self, file_path: str) -> None:
            with pd.HDFStore(file_path, mode="r") as store:
                self.person = store["person"]
                self.household = store["household"]
                self.tax_unit = store["tax_unit"]
                self.spm_unit = store["spm_unit"]
                self.family = store["family"]
                self.marital_unit = store["marital_unit"]
            datasets.append(self)

    package = ModuleType("policyengine_us")
    data_module = ModuleType("policyengine_us.data")
    data_module.USSingleYearDataset = RecordingDataset
    package.data = data_module
    monkeypatch.setitem(sys.modules, "policyengine_us", package)
    monkeypatch.setitem(sys.modules, "policyengine_us.data", data_module)
    return datasets


@pytest.mark.parametrize("h5_format", ["fixed", "table"])
def test_base_h5_loader_takes_the_tables_it_reads_without_copying(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    h5_format: str,
) -> None:
    builder = _load_support_builder_module()
    base_h5 = tmp_path / "base.h5"
    _write_base_h5(base_h5, h5_format)
    datasets = _install_recording_dataset_reader(monkeypatch)

    frame = builder._load_frame(base_h5)

    (dataset,) = datasets
    read_tables = {entity: getattr(dataset, entity) for entity in frame.entities}
    assert {
        entity: _columns_in_other_memory(frame.table(entity), read_tables[entity])
        for entity in frame.entities
        if entity != "household"
    } == {entity: [] for entity in frame.entities if entity != "household"}
    household = frame.table("household")
    assert list(household.columns) == ["household_id", "state_fips"]
    assert np.shares_memory(
        household["household_id"].to_numpy(),
        read_tables["household"]["household_id"].to_numpy(),
    )
    np.testing.assert_array_equal(
        frame.weights_for("household").values, [1_250.5, 830.25]
    )
    assert frame.weights_for("household").kind is WeightKind.CALIBRATED


@pytest.mark.parametrize("h5_format", ["fixed", "table"])
def test_base_h5_loader_checkpoint_holds_the_data_main_wrote(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    h5_format: str,
) -> None:
    builder = _load_support_builder_module()
    base_h5 = tmp_path / "base.h5"
    _write_base_h5(base_h5, h5_format)
    _install_recording_dataset_reader(monkeypatch)

    frame = builder._load_frame(base_h5)

    assert (
        _decoded_checkpoint_sha256(frame, tmp_path / "loaded_base.frame.h5")
        == _LOADED_BASE_CHECKPOINT_SHA256
    )


@pytest.mark.parametrize("execution", ["all", "pre_clone_enrichment"])
def test_spm_stage_receives_explicit_asec_source_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution: str,
) -> None:
    builder = _load_support_builder_module()
    monkeypatch.setattr(
        builder, "_checked_puf_donor", lambda args: (None, {"tail_preflight": {}})
    )
    args = _raw_stage_args(builder, tmp_path)
    frame = _raw_asec_frame()
    _patch_raw_stage_sources(
        monkeypatch,
        builder,
        frame=frame,
        source_receipt=_pooled_source_receipt(tmp_path),
    )
    for name in (
        "derive_us_cps_carried_inputs",
        "with_us_prior_year_income_inputs",
        "with_us_relationship_inputs",
    ):
        monkeypatch.setattr(builder, name, lambda value, **_kwargs: value)
    monkeypatch.setattr(
        builder,
        "us_relationship_inputs_signal_gate",
        lambda _frame, **_thresholds: SimpleNamespace(
            passed=True, failures=(), details={}
        ),
    )
    calls = []

    def capture_spm_stage(value, *, seed, time_period, asec_spm_role_source_paths):
        calls.append((value, seed, time_period, asec_spm_role_source_paths))
        raise RuntimeError("SPM stage reached")

    monkeypatch.setattr(builder, "with_us_spm_independence_role", capture_spm_stage)
    with pytest.raises(RuntimeError, match="SPM stage reached"):
        if execution == "all":
            # _run_all opens the base part's check run itself.
            builder._run_all(args)
        else:
            with _stage_check_run(builder, tmp_path):
                builder._pre_clone_enrichment_stage(
                    args,
                    frame,
                    {"weeks_unemployed_source_path": str(tmp_path / "asec_weeks.zip")},
                )

    assert calls == [(frame, args.seed, 2022, {2022: tmp_path / "asec_education.zip"})]


def test_real_spm_gate_payload_serializes_through_stage_completion(
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    units = np.arange(1, 51, dtype=np.int64)
    ages = np.tile([40, 35, 16], len(units))
    ages[:3] = [17, 16, 10]
    roles = np.tile([True, True, False], len(units))
    roles[:3] = [True, False, False]
    person = pd.DataFrame(
        {"person_id": np.arange(len(ages)), "age": ages, NATIVE_SPM_ROLE: roles}
    )
    tables = {"person": person}
    for entity in US_SCHEMA.group_entities:
        person[US_SCHEMA.membership_column(entity)] = np.repeat(units, 3)
        tables[entity] = pd.DataFrame({US_SCHEMA.id_column(entity): units})
    frame = Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(len(units)), WeightKind.DESIGN)},
        metadata={
            US_SPM_INDEPENDENCE_ROLE_PROVENANCE_KEY: {
                "persons_joined": len(person),
                "table_rows": len(person),
                "native_spm_units": len(units),
                "true_role_persons": int(roles.sum()),
                "person_role_binding_sha256": _role_binding_sha256(person),
                "source_checks": [{"income_year": 2024, "checks": {"counts": True}}],
                "nonmissing_optional_raw_fields_checked": {"A_FAMTYP": len(person)},
            }
        },
    )
    gate = builder.us_spm_independence_role_signal_gate(
        frame, **us_declared_thresholds("us_base_spm_independence_role")
    )
    assert gate.passed, gate.failures
    payload = builder._checked_gate_payload(gate)
    assert json.loads(json.dumps(payload)) == payload

    runtime = builder.StageRuntime(
        tmp_path / "checkpoints",
        builder.OUTER_STAGE_PIPELINE,
        run_config={"fixture": "spm-gate-serialization"},
    )
    runtime.complete("source_construction", frame)
    runtime.complete(
        "pre_clone_enrichment",
        frame,
        metadata={"signals": {"spm_independence_role_signal": payload}},
    )
    assert runtime.metadata["pre_clone_enrichment"]["signals"] == {
        "spm_independence_role_signal": payload
    }


def test_pooled_source_stage_dual_exports_without_changing_legacy_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    args = _raw_stage_args(builder, tmp_path)
    source = _raw_asec_frame()
    _patch_raw_stage_sources(
        monkeypatch,
        builder,
        frame=source,
        source_receipt=_pooled_source_receipt(tmp_path),
    )

    def add_age(frame: Frame, **_kwargs) -> Frame:
        return _with_person_column(
            frame,
            "age",
            frame.table("person")["A_AGE"].to_numpy(),
        )

    baseline_runtime = builder.StageRuntime(
        tmp_path / "legacy-baseline",
        builder.OUTER_STAGE_PIPELINE,
        run_config=builder._stage_run_config(args),
    )
    baseline_source = baseline_runtime.complete("source_construction", source)
    baseline_enriched = baseline_runtime.complete(
        "pre_clone_enrichment",
        add_age(source),
    )

    monkeypatch.setattr(builder, "derive_us_cps_carried_inputs", add_age)
    # These synthetic arguments carry no facts to age a tax-record donor with.
    monkeypatch.setattr(
        builder, "_checked_puf_donor", lambda _args: (None, {"tail_preflight": {}})
    )
    identity_transforms = (
        "with_us_prior_year_income_inputs",
        "with_us_relationship_inputs",
        "with_us_spm_independence_role",
        "with_us_medicare_take_up_input",
        "with_us_eligibility_inputs",
        "with_us_pregnancy_inputs",
        "with_us_wic_claim_input",
        "with_us_child_support_inputs",
        "with_us_disability_benefits",
        "with_us_workers_compensation",
        "with_us_weeks_unemployed",
        "with_us_childcare_inputs",
        "with_us_energy_subsidy_input",
        "with_us_retirement_contribution_inputs",
        "with_us_retirement_distribution_inputs",
        "with_us_esi_premium_inputs",
    )
    for name in identity_transforms:
        monkeypatch.setattr(builder, name, lambda value, **_kwargs: value)
    monkeypatch.setattr(
        builder,
        "_with_us_immigration_inputs_from_asec_source",
        lambda value, _source, **_kwargs: value,
    )
    # These arguments name no ACS donor, so housing passes through undrawn.
    monkeypatch.setattr(
        builder, "_with_drawn_housing_inputs", lambda _args, base: (base, None)
    )
    passing_gate = SimpleNamespace(passed=True, failures=(), details={})
    for name in (
        "us_relationship_inputs_signal_gate",
        "us_spm_independence_role_signal_gate",
        "us_medicare_take_up_signal_gate",
        "us_housing_inputs_signal_gate",
        "us_eligibility_inputs_signal_gate",
        "us_pregnancy_signal_gate",
        "us_wic_claim_signal_gate",
        "us_esi_premiums_signal_gate",
    ):
        monkeypatch.setattr(builder, name, lambda _frame, **_thresholds: passing_gate)

    builder._run_outer_stage(args)
    runtime = builder.StageRuntime(
        args.checkpoint_dir,
        builder.OUTER_STAGE_PIPELINE,
        run_config=builder._stage_run_config(args),
    )
    source_checkpoint = runtime.load("source_construction")
    assert frame_identity(source_checkpoint.frame) == frame_identity(source)
    assert source_checkpoint.path.read_bytes() == baseline_source.path.read_bytes()
    assert "ED_VAL" not in source_checkpoint.frame.table("person")
    assert "LKWEEKS" not in source_checkpoint.frame.table("person")
    assert "A_LFSR" not in source_checkpoint.frame.table("person")
    assert "PAW_TYP" not in source_checkpoint.frame.table("person")

    raw_path = args.checkpoint_dir / builder.ASEC_RAW_STAGE_CHECKPOINT_FILENAME
    raw, raw_metadata = builder.load_asec_raw_stage_checkpoint(raw_path)
    assert raw_metadata["stage"] == "raw_source_mapping"
    assert raw.table("person")["LKWEEKS"].tolist() == [7.0, -1.0, 12.0]
    assert raw.table("person")["ED_VAL"].tolist() == [0.0, 500.0, 1_000.0]
    assert raw.table("person")["A_LFSR"].tolist() == [1, 3, 7]
    assert raw.table("person")["PAW_TYP"].tolist() == [0, 1, 2]
    assert raw.table("person")["PERRP"].tolist() == [40, 43, 41]
    assert "age" not in raw.table("person")
    assert [path.name for path in args.checkpoint_dir.glob("*.frame.h5")] == [
        "000_source_construction.frame.h5"
    ]

    args.stage = "pre_clone_enrichment"
    builder._run_outer_stage(args)
    enriched_checkpoint = runtime.load("pre_clone_enrichment")
    enriched = enriched_checkpoint.frame
    assert enriched_checkpoint.path.read_bytes() == baseline_enriched.path.read_bytes()
    assert enriched.table("person")["age"].tolist() == [31, 29, 50]
    assert "ED_VAL" not in enriched.table("person")
    assert "LKWEEKS" not in enriched.table("person")
    assert "A_LFSR" not in enriched.table("person")
    assert "PAW_TYP" not in enriched.table("person")
    assert sorted(path.name for path in args.checkpoint_dir.glob("*.frame.h5")) == [
        "000_source_construction.frame.h5",
        "001_pre_clone_enrichment.frame.h5",
    ]


def test_completed_source_stage_repairs_raw_auxiliary_without_rewriting_legacy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    args = _raw_stage_args(builder, tmp_path)
    source = _raw_asec_frame()
    _patch_raw_stage_sources(
        monkeypatch,
        builder,
        frame=source,
        source_receipt=_pooled_source_receipt(tmp_path),
    )

    builder._run_outer_stage(args)
    raw_path = args.checkpoint_dir / builder.ASEC_RAW_STAGE_CHECKPOINT_FILENAME
    source_path = args.checkpoint_dir / "000_source_construction.frame.h5"
    context_path = args.checkpoint_dir / "stage_run_context.json"
    expected_raw = raw_path.read_bytes()
    expected_source = source_path.read_bytes()
    expected_context = context_path.read_bytes()
    raw_path.unlink()

    builder._run_outer_stage(args)

    assert raw_path.read_bytes() == expected_raw
    assert source_path.read_bytes() == expected_source
    assert context_path.read_bytes() == expected_context
    repaired, _metadata = builder.load_asec_raw_stage_checkpoint(raw_path)
    assert repaired.table("person")["ED_VAL"].tolist() == [0.0, 500.0, 1_000.0]
    assert repaired.table("person")["A_LFSR"].tolist() == [1, 3, 7]
    assert repaired.table("person")["PAW_TYP"].tolist() == [0, 1, 2]
    assert repaired.table("person")["PERRP"].tolist() == [40, 43, 41]


@pytest.mark.parametrize(
    ("recorded_is_pinned", "refusal"),
    [(True, None), (False, r"read bytes with sha256")],
    ids=["receipt-equals-pin", "receipt-differs-from-pin"],
)
def test_completed_source_stage_reentry_holds_the_receipt_to_the_asec_pins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recorded_is_pinned: bool,
    refusal: str | None,
) -> None:
    from microcosm.build.us_runtime.asec_sources import ASEC_SOURCE_ARTIFACTS

    builder = _load_support_builder_module()
    pin = ASEC_SOURCE_ARTIFACTS[2022].sha256
    args = _raw_stage_args(builder, tmp_path, ("--asec-h5-sha256", f"2022={pin}"))
    receipt = _pooled_source_receipt(tmp_path)
    if recorded_is_pinned:
        receipt["sources"][0]["sha256"] = pin
    _patch_raw_stage_sources(
        monkeypatch, builder, frame=_raw_asec_frame(), source_receipt=receipt
    )

    # The patched loader stands in for the fresh path, whose own receipt check
    # lives inside the real loader; the second entry is the completed branch.
    builder._run_outer_stage(args)
    raw_path = args.checkpoint_dir / builder.ASEC_RAW_STAGE_CHECKPOINT_FILENAME
    expected_raw = raw_path.read_bytes()
    raw_path.unlink()

    if refusal is not None:
        with pytest.raises(SystemExit, match=refusal):
            builder._run_outer_stage(args)
        assert not raw_path.exists(), "a refused re-entry repairs nothing"
        return
    builder._run_outer_stage(args)
    assert raw_path.read_bytes() == expected_raw


def test_source_and_preclone_stages_round_trip_design_weight_kind(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    monkeypatch.setattr(
        builder, "_checked_puf_donor", lambda args: (None, {"tail_preflight": {}})
    )
    weeks_path = tmp_path / "weeks.zip"
    args = builder._parse_args(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--puf-h5",
            str(tmp_path / "puf.h5"),
            "--asec-2023-weeks-unemployed-source",
            str(weeks_path),
            "--out",
            str(tmp_path / "out"),
            "--without-block-ladder",
            "--stage",
            "source_construction",
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
        ]
    )
    frame = _minimal_us_frame()
    monkeypatch.setattr(
        builder,
        "_load_base_frame_from_args",
        lambda _args: (frame, {"kind": "fixture"}),
    )
    weeks = pd.DataFrame({"PERIDNUM": [1]})
    weeks.attrs["source_audit"] = {"fixture": True}
    monkeypatch.setattr(
        builder,
        "load_asec_2023_weeks_unemployed_source",
        lambda _path: weeks,
    )
    identity_transforms = (
        "derive_us_cps_carried_inputs",
        "with_us_prior_year_income_inputs",
        "with_us_relationship_inputs",
        "with_us_spm_independence_role",
        "with_us_medicare_take_up_input",
        "with_us_eligibility_inputs",
        "with_us_pregnancy_inputs",
        "with_us_wic_claim_input",
        "with_us_child_support_inputs",
        "with_us_disability_benefits",
        "with_us_workers_compensation",
        "with_us_weeks_unemployed",
        "with_us_childcare_inputs",
        "with_us_energy_subsidy_input",
        "with_us_retirement_contribution_inputs",
        "with_us_retirement_distribution_inputs",
        "with_us_esi_premium_inputs",
    )
    for name in identity_transforms:
        monkeypatch.setattr(builder, name, lambda value, **_kwargs: value)
    monkeypatch.setattr(
        builder,
        "_with_us_immigration_inputs_from_asec_source",
        lambda value, _source, **_kwargs: value,
    )
    # These arguments name no ACS donor, so housing passes through undrawn.
    monkeypatch.setattr(
        builder, "_with_drawn_housing_inputs", lambda _args, base: (base, None)
    )
    passing_gate = SimpleNamespace(passed=True, failures=(), details={})
    for name in (
        "us_relationship_inputs_signal_gate",
        "us_spm_independence_role_signal_gate",
        "us_medicare_take_up_signal_gate",
        "us_housing_inputs_signal_gate",
        "us_eligibility_inputs_signal_gate",
        "us_pregnancy_signal_gate",
        "us_wic_claim_signal_gate",
        "us_esi_premiums_signal_gate",
    ):
        monkeypatch.setattr(builder, name, lambda _frame, **_thresholds: passing_gate)
    monkeypatch.setattr(builder, "_sha256", lambda _path: "fixture-sha256")

    builder._run_outer_stage(args)
    args.stage = "pre_clone_enrichment"
    builder._run_outer_stage(args)

    runtime = builder.StageRuntime(
        args.checkpoint_dir,
        builder.OUTER_STAGE_PIPELINE,
        run_config=builder._stage_run_config(args),
    )
    loaded = runtime.load("pre_clone_enrichment")
    assert runtime.context.completed == (
        "source_construction",
        "pre_clone_enrichment",
    )
    assert loaded.frame.weights_for("household").kind is WeightKind.DESIGN
    assert not (
        args.checkpoint_dir / builder.ASEC_RAW_STAGE_CHECKPOINT_FILENAME
    ).exists()


def test_weeks_post_clone_rejects_source_content_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    weeks_path = tmp_path / "weeks.zip"
    monkeypatch.setattr(builder, "_sha256", lambda _path: "changed-sha256")
    monkeypatch.setattr(
        builder,
        "load_asec_2023_weeks_unemployed_source",
        lambda _path: pytest.fail("drifted weeks source was loaded"),
    )

    with pytest.raises(SystemExit, match="changed between pre-clone and post-clone"):
        builder._post_qrf_frame_stage(
            "weeks_unemployed_post_clone",
            SimpleNamespace(seed=0, target_year=2024),
            _minimal_us_frame(),
            {
                "source_construction": {
                    "weeks_unemployed_source_path": str(weeks_path)
                },
                "pre_clone_enrichment": {
                    "weeks_unemployed_source": {"sha256": "original-sha256"}
                },
            },
        )


def test_outer_stage_resume_rejects_changed_builder_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    args = builder._parse_args(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--puf-h5",
            str(tmp_path / "puf.h5"),
            "--out",
            str(tmp_path / "out"),
            "--without-block-ladder",
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
        ]
    )
    monkeypatch.setattr(
        builder,
        "_builder_code_identity",
        lambda: {"source_sha256": "first"},
    )
    first_config = builder._stage_run_config(args)
    builder.StageRuntime(
        args.checkpoint_dir,
        builder.OUTER_STAGE_PIPELINE,
        run_config=first_config,
    )
    monkeypatch.setattr(
        builder,
        "_builder_code_identity",
        lambda: {"source_sha256": "second"},
    )

    with pytest.raises(ValueError, match="run_config differs"):
        builder.StageRuntime(
            args.checkpoint_dir,
            builder.OUTER_STAGE_PIPELINE,
            run_config=builder._stage_run_config(args),
        )


def _resumable_builder_args(
    builder,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    monkeypatch.setattr(
        builder,
        "_builder_code_identity",
        lambda: {"source_sha256": "builder"},
    )
    return builder._parse_args(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--puf-h5",
            str(tmp_path / "puf.h5"),
            "--out",
            str(tmp_path / "out"),
            "--without-block-ladder",
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
        ]
    )


@pytest.mark.parametrize(
    "variable",
    ("POPULACE_FIT_N_JOBS", "POPULACE_FIT_PREDICT_WORKERS"),
)
def test_outer_stage_resume_accepts_a_changed_qrf_thread_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    variable: str,
) -> None:
    builder = _load_support_builder_module()
    args = _resumable_builder_args(builder, monkeypatch, tmp_path)
    monkeypatch.delenv(variable, raising=False)
    first_config = builder._open_stage_runtime(args).context.run_config
    assert first_config["thread_environment"][variable] is None

    monkeypatch.setenv(variable, "3")
    resumed = builder._open_stage_runtime(args)

    assert resumed.context.run_config == first_config


@pytest.mark.parametrize(
    ("variable", "first_value", "changed_value"),
    (
        ("OMP_NUM_THREADS", "1", "2"),
        ("PYTHONHASHSEED", "0", "1"),
        ("MICROCOSM_THREADS", "2", "3"),
    ),
)
def test_outer_stage_resume_refuses_other_changed_environment_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    variable: str,
    first_value: str,
    changed_value: str,
) -> None:
    builder = _load_support_builder_module()
    args = _resumable_builder_args(builder, monkeypatch, tmp_path)
    monkeypatch.setenv(variable, first_value)
    builder._open_stage_runtime(args)

    monkeypatch.setenv(variable, changed_value)
    with pytest.raises(ValueError, match="run_config differs"):
        builder._open_stage_runtime(args)


def test_outer_stage_resume_refuses_a_changed_blas_thread_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """With no thread variable set, OpenBLAS follows the host's CPUs."""

    builder = _load_support_builder_module()
    args = _resumable_builder_args(builder, monkeypatch, tmp_path)
    monkeypatch.setattr(builder, "_blas_threads_in_use", lambda: [["openblas", 4]])
    first_config = builder._open_stage_runtime(args).context.run_config
    assert first_config["thread_environment"]["blas_threads_in_use"] == [
        ["openblas", 4]
    ]

    monkeypatch.setattr(builder, "_blas_threads_in_use", lambda: [["openblas", 8]])
    with pytest.raises(ValueError, match="run_config differs"):
        builder._open_stage_runtime(args)


def test_blas_threads_in_use_lists_each_loaded_blas_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_support_builder_module()
    loaded_pools = [
        {"user_api": "openmp", "internal_api": "openmp", "num_threads": 10},
        {"user_api": "blas", "internal_api": "openblas", "num_threads": 6},
        {"user_api": "blas", "internal_api": "openblas", "num_threads": 4},
    ]
    monkeypatch.setattr(builder, "threadpool_info", lambda: loaded_pools)

    assert builder._blas_threads_in_use() == [["openblas", 4], ["openblas", 6]]


def test_puf_donor_builder_threads_explicit_source_year_agi(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    path = tmp_path / "puf.h5"
    source_path = tmp_path / "puf_2015.csv"
    feed_path = tmp_path / "consumer_facts.jsonl"
    facts = ("fact",)
    donor_aging = object()
    arrays = {
        "tax_unit_id": np.asarray([10.0, 20.0]),
        "household_weight": np.asarray([1.0, 2.0]),
    }
    adjusted_gross_income = np.asarray([-5_000.0, 250_000.0])
    captured: dict[str, object] = {}

    monkeypatch.setattr(builder, "_read_h5_arrays", lambda actual: arrays)

    def fake_agi(
        actual_source_path: Path,
        *,
        processed_tax_unit_ids,
        processed_tax_unit_weights,
    ) -> np.ndarray:
        captured["source_path"] = actual_source_path
        captured["processed_tax_unit_ids"] = processed_tax_unit_ids
        captured["processed_tax_unit_weights"] = processed_tax_unit_weights
        return adjusted_gross_income

    schedule_e = {
        "partnership_income": np.asarray([10.0, 20.0]),
        "passive_partnership_s_corp_income": np.asarray([1.0, 0.0]),
    }

    def fake_schedule_e(actual_source_path: Path, actual_arrays, *, receipt):
        captured["schedule_e_source_path"] = actual_source_path
        captured["schedule_e_arrays"] = actual_arrays
        receipt["weighted_line_32"] = 30.0
        return schedule_e

    def fake_feed(actual_feed_path):
        captured["feed_path"] = actual_feed_path
        return SimpleNamespace(facts=facts)

    def fake_aging(*, facts, build_year, arrays, source_year_puf_csv):
        captured["aging"] = (facts, build_year, arrays, source_year_puf_csv)
        return donor_aging

    def fake_donor(
        actual_arrays,
        *,
        adjusted_gross_income,
        schedule_e_partnership_s_corp,
        donor_build_summary,
        donor_aging,
    ):
        captured["arrays"] = actual_arrays
        captured["adjusted_gross_income"] = adjusted_gross_income
        captured["schedule_e"] = schedule_e_partnership_s_corp
        captured["donor_build_summary"] = donor_build_summary
        captured["donor_aging"] = donor_aging
        donor_build_summary["mortgage_field_quarantine"] = {"screened_record_count": 2}
        return "donor"

    monkeypatch.setattr(builder, "_source_year_puf_adjusted_gross_income", fake_agi)
    monkeypatch.setattr(
        builder, "_source_year_puf_partnership_s_corp_income", fake_schedule_e
    )
    monkeypatch.setattr(builder, "load_ledger_consumer_artifact", fake_feed)
    monkeypatch.setattr(builder, "prepare_us_puf_donor_aging", fake_aging)
    monkeypatch.setattr(builder, "puf_tax_unit_donor_from_arrays", fake_donor)

    donor_build_summary: dict[str, object] = {}
    assert (
        builder._puf_tax_unit_donor_from_h5(
            path,
            source_puf_csv=source_path,
            ledger_facts=feed_path,
            build_year=2024,
            donor_build_summary=donor_build_summary,
        )
        == "donor"
    )
    # The donor ages to the build year from the feed (microcosm#1248).
    assert captured["feed_path"] == feed_path
    assert captured["aging"] == (facts, 2024, arrays, source_path)
    assert captured["donor_aging"] is donor_aging
    assert captured["source_path"] == source_path
    assert captured["processed_tax_unit_ids"] is arrays["tax_unit_id"]
    assert captured["processed_tax_unit_weights"] is arrays["household_weight"]
    assert captured["arrays"] is arrays
    assert captured["adjusted_gross_income"] is adjusted_gross_income
    assert captured["schedule_e_source_path"] == source_path
    assert captured["schedule_e_arrays"] is arrays
    assert captured["schedule_e"] is schedule_e
    assert captured["donor_build_summary"] is donor_build_summary
    assert donor_build_summary == {
        "mortgage_field_quarantine": {"screened_record_count": 2},
        "schedule_e_line_32": {"weighted_line_32": 30.0},
    }


def test_source_year_puf_input_content_is_checkpoint_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    source = tmp_path / "puf_2015.csv"
    source.write_bytes(b"first")
    args = builder._parse_args(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--puf-h5",
            str(tmp_path / "puf.h5"),
            "--puf-source-year-csv",
            str(source),
            "--out",
            str(tmp_path / "out"),
            "--without-block-ladder",
        ]
    )
    monkeypatch.setattr(
        builder,
        "_builder_code_identity",
        lambda: {"source_sha256": "builder"},
    )
    first = builder._stage_run_config(args)
    source.write_bytes(b"second")
    second = builder._stage_run_config(args)

    assert first["puf_source_year_csv"] == str(source.resolve())
    assert first["puf_source_year_csv_sha256"] != second["puf_source_year_csv_sha256"]


def test_processed_puf_input_content_is_checkpoint_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    puf = tmp_path / "puf.h5"
    puf.write_bytes(b"first")
    args = builder._parse_args(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--puf-h5",
            str(puf),
            "--out",
            str(tmp_path / "out"),
            "--without-block-ladder",
        ]
    )
    monkeypatch.setattr(
        builder,
        "_builder_code_identity",
        lambda: {"source_sha256": "builder"},
    )
    first = builder._stage_run_config(args)
    builder.StageRuntime(
        tmp_path / "checkpoints",
        builder.OUTER_STAGE_PIPELINE,
        run_config=first,
    )
    puf.write_bytes(b"second")
    second = builder._stage_run_config(args)

    assert first["puf_h5"] == str(puf.resolve())
    assert first["puf_h5_sha256"] != second["puf_h5_sha256"]
    with pytest.raises(ValueError, match="run_config differs"):
        builder.StageRuntime(
            tmp_path / "checkpoints",
            builder.OUTER_STAGE_PIPELINE,
            run_config=second,
        )


def test_monolith_equivalence_observer_writes_all_boundaries_and_raw_bits(
    tmp_path: Path,
) -> None:
    import h5py

    builder = _load_support_builder_module()
    frame = _minimal_us_frame()
    observer = builder._EquivalenceBoundaryObserver(tmp_path)
    raw = pd.DataFrame(
        {
            "first": np.asarray([0.0, -0.0], dtype=np.float64),
            "second": np.asarray([1.25, np.nan], dtype=np.float64),
        }
    )
    for stage in builder.PIPELINE_STEPS:
        if stage == "primary_qrf_chain":
            observer.observe_primary_qrf(frame, raw)
        else:
            observer.observe_frame(stage, frame)
    observer.assert_complete()

    boundary_files = sorted(tmp_path.glob("*.frame.h5"))
    assert len(boundary_files) == len(builder.PIPELINE_STEPS)
    raw_files = sorted((tmp_path / "primary_qrf" / "targets").glob("*.h5"))
    assert [path.name for path in raw_files] == [
        "000__first.h5",
        "001__second.h5",
    ]
    with h5py.File(raw_files[0], mode="r") as h5:
        np.testing.assert_array_equal(
            np.asarray(h5["raw_draw_bits"], dtype=np.uint64),
            raw["first"].to_numpy().view(np.uint64),
        )


@pytest.mark.parametrize("stage", ["a", "b", "c", "d", "all"])
def test_stage_cli_accepts_declared_stage_names(stage: str) -> None:
    builder = _load_support_builder_module()

    args = builder._parse_args(
        [
            "--base-h5",
            "base.h5",
            "--puf-h5",
            "puf.h5",
            "--out",
            "out",
            "--without-block-ladder",
            "--stage",
            stage,
            "--checkpoint-dir",
            "checkpoints",
        ]
    )

    assert args.stage == stage
    assert args.checkpoint_dir == Path("checkpoints")


def test_stage_cli_rejects_unknown_stage() -> None:
    builder = _load_support_builder_module()

    with pytest.raises(SystemExit) as exc:
        builder._parse_args(
            [
                "--base-h5",
                "base.h5",
                "--puf-h5",
                "puf.h5",
                "--out",
                "out",
                "--without-block-ladder",
                "--stage",
                "not-a-stage",
            ]
        )

    assert exc.value.code == 2


def test_named_stage_requires_checkpoint_directory() -> None:
    builder = _load_support_builder_module()

    with pytest.raises(SystemExit) as exc:
        builder._parse_args(
            [
                "--base-h5",
                "base.h5",
                "--puf-h5",
                "puf.h5",
                "--out",
                "out",
                "--without-block-ladder",
                "--stage",
                "a",
            ]
        )

    assert exc.value.code == 2


def test_main_legacy_all_has_no_checkpoint_side_effects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    # asec_max_households: the parser's default, no household limit.
    args = SimpleNamespace(
        stage="all",
        checkpoint_dir=None,
        out=tmp_path / "out",
        asec_max_households=None,
        ledger_facts=tmp_path / "consumer_facts.jsonl",
    )
    calls: list[object] = []
    sentinel_frame = object()
    monkeypatch.setattr(builder, "_parse_args", lambda _argv: args)
    # The feed check has its own tests below.
    monkeypatch.setattr(
        builder, "_verify_puf_donor_aging_feed", lambda actual: calls.append(actual)
    )
    monkeypatch.setattr(
        builder,
        "_run_all",
        lambda actual_args: calls.append(actual_args) or sentinel_frame,
    )
    monkeypatch.setattr(
        builder,
        "_run_staged_all",
        lambda *_args, **_kwargs: pytest.fail("legacy path entered staged runtime"),
    )

    builder.main([])

    # The feed is checked before the pipeline starts.
    assert calls == [args, args]


def test_main_checkpointed_all_dispatches_fresh_process_supervisor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    args = SimpleNamespace(
        stage="all",
        checkpoint_dir=tmp_path,
        target_year=2024,
        out=tmp_path / "out",
        # The parser's default: no household limit.
        asec_max_households=None,
        ledger_facts=tmp_path / "consumer_facts.jsonl",
    )
    calls: list[object] = []
    monkeypatch.setattr(builder, "_parse_args", lambda _argv: args)
    # The feed check has its own tests below.
    monkeypatch.setattr(
        builder, "_verify_puf_donor_aging_feed", lambda actual: calls.append(actual)
    )
    monkeypatch.setattr(
        builder,
        "_run_all",
        lambda _args: pytest.fail("checkpointed path entered monolith"),
    )
    monkeypatch.setattr(
        builder,
        "_run_staged_all",
        # The parent's telemetry run comes along; its own tests are in
        # test_us_modal_build_programs_telemetry.py. So do the ASEC digests
        # the pin check computed (none here); their tests are in
        # test_us_puf_support_base_parent_digests.py.
        lambda actual_args, telemetry, *, verified_asec_sha256: calls.append(
            actual_args
        ),
    )

    builder.main([])

    # The feed is checked before the first step process starts.
    assert calls == [args, args]


def test_build_refuses_a_missing_feed_before_any_step(tmp_path: Path) -> None:
    builder = _load_support_builder_module()
    args = SimpleNamespace(ledger_facts=None, target_year=2024)

    with pytest.raises(SystemExit, match="--ledger-facts is required"):
        builder._verify_puf_donor_aging_feed(args)
    with pytest.raises(ValueError, match="--ledger-facts is required"):
        builder._puf_tax_unit_donor_from_h5(
            tmp_path / "puf.h5",
            source_puf_csv=tmp_path / "puf_2015.csv",
            ledger_facts=None,
            build_year=2024,
        )


def test_build_refuses_a_feed_that_cannot_age_the_donor(tmp_path: Path) -> None:
    builder = _load_support_builder_module()
    feed = tmp_path / "consumer_facts.jsonl"
    feed.write_text("")
    args = SimpleNamespace(ledger_facts=feed, target_year=2024)

    with pytest.raises(SystemExit, match="cannot age the PUF donor to 2024"):
        builder._verify_puf_donor_aging_feed(args)


def test_staged_all_defaults_fresh_children_to_fixed_python_hash_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_support_builder_module()
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)

    environment = builder._staged_subprocess_environment()

    assert environment["PYTHONHASHSEED"] == "0"


def test_completed_staged_all_reenters_final_child_for_crash_window_repair(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    calls: list[tuple[list[str], dict[str, str]]] = []

    class CompletedRuntime:
        def __init__(self, *_args, **_kwargs) -> None:
            self.context = SimpleNamespace(completed=builder.PIPELINE_STEPS)

    monkeypatch.setattr(builder, "StageRuntime", CompletedRuntime)
    monkeypatch.setattr(builder, "_stage_run_config", lambda _args: {})
    monkeypatch.setattr(
        builder,
        "_stage_cli_args",
        lambda _args, stage: ["--stage", stage],
    )

    def fake_run(command, *, check, env):
        assert not check
        calls.append((command, env))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(builder.subprocess, "run", fake_run)
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)

    builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path))

    assert len(calls) == 1
    assert calls[0][0][-2:] == ["--stage", "final_export"]
    assert calls[0][1]["PYTHONHASHSEED"] == "0"


def test_completed_final_stage_repairs_missing_artifacts_and_alias(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    # final_export's record names the previous step's checkpoint, which
    # runtime.load returns.
    checkpoint = tmp_path / "022_block_ladder_assignment.frame.h5"
    checkpoint.write_bytes(b"valid-checkpoint")
    output = tmp_path / "output.h5"
    summary = tmp_path / "summary.json"
    metadata = {
        "output_h5": str(output),
        "output_sha256": "output-digest",
        "summary_path": str(summary),
        "summary_sha256": "summary-digest",
    }
    frame = object()
    runtime = SimpleNamespace(
        load=lambda _stage: SimpleNamespace(frame=frame, path=checkpoint),
        metadata={
            builder.PUF_CAPITAL_GAINS_TAIL_STAGE_NAME: {},
            "final_export": metadata,
        },
    )
    calls: list[object] = []
    monkeypatch.setattr(
        builder,
        "_ensure_capital_gains_tail_manifest",
        lambda _metadata: None,
    )
    monkeypatch.setattr(
        builder,
        "_export_staged_result",
        lambda _args, frame, _metadata: (
            calls.append(frame)
            or {
                "output_sha256": "output-digest",
                "summary_sha256": "summary-digest",
            }
        ),
    )

    builder._repair_completed_final_stage(
        SimpleNamespace(checkpoint_dir=tmp_path), runtime
    )

    assert calls == [frame]
    _assert_hard_link(tmp_path / builder.ALL_STAGE_CHECKPOINT_FILENAME, checkpoint)


def _final_export_args(tmp_path: Path, location_rule: str) -> SimpleNamespace:
    return SimpleNamespace(
        stage="final_export",
        checkpoint_dir=tmp_path / "checkpoints",
        location_rule=location_rule,
    )


_STEP_MARKER_COLUMN = "employment_income_before_lsr"


def _frame_written_by_step(step_index: int) -> Frame:
    """The fixture frame with two person columns set from the step's index.

    ``employment_income_before_lsr`` holds the index, and ``source_row_id``
    differs per step, so each step's frame also has its own frame identity
    (which covers the pooled-provenance columns).
    """

    marked = _with_person_column(
        _minimal_us_frame(),
        _STEP_MARKER_COLUMN,
        np.full(3, step_index, dtype="int64"),
    )
    return _with_person_column(
        marked,
        "source_row_id",
        np.arange(3, dtype="int64") + 10 * step_index,
    )


def _step_markers(frame: Frame) -> list[int]:
    return frame.table("person")[_STEP_MARKER_COLUMN].tolist()


def _complete_steps_before_final_export(builder, args: SimpleNamespace):
    """Complete every step before ``final_export`` as the staged build does.

    ``primary_qrf_chain`` records its predecessor's checkpoint, as in the
    build; every other step writes the fixture frame with one person column
    set to its index, so a test can tell which step's frame it was given.
    Returns the runtime and the names of the checkpoint files the steps
    wrote, in pipeline order.
    """

    pipeline = builder._pipeline_for(args)
    runtime = builder.StageRuntime(args.checkpoint_dir, pipeline, run_config={})
    written_checkpoint_names: list[str] = []
    for step_index, stage in enumerate(pipeline.names[:-1]):
        if stage == "primary_qrf_chain":
            runtime.complete_without_frame(stage)
        else:
            completed = runtime.complete(stage, _frame_written_by_step(step_index))
            written_checkpoint_names.append(completed.path.name)
    return runtime, written_checkpoint_names


def _assert_hard_link(alias: Path, target: Path) -> None:
    assert not alias.is_symlink()
    assert alias.lstat().st_ino == target.stat().st_ino
    assert alias.lstat().st_dev == target.stat().st_dev


def _patch_final_export_dependencies(
    monkeypatch: pytest.MonkeyPatch, builder, out_dir: Path
) -> list[Frame]:
    """Replace what ``final_export`` calls beyond the step runtime.

    - ``_export_staged_result``: writes two small files in ``out_dir``
      instead of the engine export, and records the frame it is given.
    - ``_ensure_capital_gains_tail_manifest``: does nothing.
    - ``_stage_run_config``: returns ``{}``, the run config
      ``_complete_steps_before_final_export`` records, so the step's
      runtime accepts the directory.
    - ``profile_stage``: does nothing.
    - ``_step_check_run`` and ``_finish_check_run``: open and finish no
      check run, since the steps before were completed without running their
      checks (test_us_puf_support_base_gate_battery.py drives the check run
      across steps).

    Returns the list that receives each frame the export is given.
    """

    exported_frames: list[Frame] = []

    def export(_args, frame: Frame, _stage_metadata) -> dict[str, object]:
        exported_frames.append(frame)
        out_dir.mkdir(parents=True, exist_ok=True)
        output_h5 = out_dir / "base.h5"
        summary_path = out_dir / "base.summary.json"
        output_h5.write_bytes(b"fixture output h5")
        summary_path.write_text('{"fixture": "summary"}', encoding="utf-8")
        return {
            "output_h5": str(output_h5),
            "output_sha256": hashlib.sha256(output_h5.read_bytes()).hexdigest(),
            "summary_path": str(summary_path),
            "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        }

    monkeypatch.setattr(builder, "_export_staged_result", export)
    monkeypatch.setattr(
        builder, "_ensure_capital_gains_tail_manifest", lambda _metadata: None
    )
    monkeypatch.setattr(builder, "_stage_run_config", lambda _args: {})
    monkeypatch.setattr(
        builder, "profile_stage", lambda *_args, **_kwargs: nullcontext()
    )

    @contextmanager
    def no_check_run(_args, _completed):
        yield SimpleNamespace(save=lambda: None)

    monkeypatch.setattr(builder, "_step_check_run", no_check_run)
    monkeypatch.setattr(builder, "_finish_check_run", lambda: None)
    return exported_frames


@pytest.mark.parametrize("location_rule", ["legacy", "block_v1"])
def test_staged_final_export_records_the_previous_checkpoint_without_writing_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    location_rule: str,
) -> None:
    builder = _load_support_builder_module()
    args = _final_export_args(tmp_path, location_rule)
    runtime, written_checkpoint_names = _complete_steps_before_final_export(
        builder, args
    )
    steps = builder._pipeline_steps_for(args)
    previous_checkpoint = args.checkpoint_dir / written_checkpoint_names[-1]
    assert previous_checkpoint.name == f"{len(steps) - 2:03d}_{steps[-2]}.frame.h5"
    previous_bytes = previous_checkpoint.read_bytes()
    exported_frames = _patch_final_export_dependencies(
        monkeypatch, builder, tmp_path / "out"
    )
    events: list[str] = []
    fake_export = builder._export_staged_result

    def recording_export(*export_args):
        events.append("export")
        return fake_export(*export_args)

    @contextmanager
    def recording_profiler(stage_name: str, checkpoint_dir: Path):
        assert checkpoint_dir == args.checkpoint_dir
        events.append(f"start profiling {stage_name}")
        yield
        events.append(f"finish profiling {stage_name} without an error")

    @contextmanager
    def recording_check_run(_args, _completed):
        # Saved only when the step calls it, as the real one is.
        yield SimpleNamespace(save=lambda: events.append("save check results"))

    complete_without_frame = builder.StageRuntime.complete_without_frame

    def recording_complete_without_frame(self, stage_name, **kwargs):
        events.append(f"record {stage_name} as complete")
        return complete_without_frame(self, stage_name, **kwargs)

    link_all_stage_checkpoint = builder._link_all_stage_checkpoint

    def recording_link(checkpoint_dir: Path, source: Path) -> None:
        events.append(f"link alias to {source.name}")
        link_all_stage_checkpoint(checkpoint_dir, source)

    monkeypatch.setattr(builder, "_export_staged_result", recording_export)
    monkeypatch.setattr(builder, "profile_stage", recording_profiler)
    monkeypatch.setattr(builder, "_step_check_run", recording_check_run)
    monkeypatch.setattr(
        builder,
        "_finish_check_run",
        lambda: events.append("finish the check run"),
    )
    monkeypatch.setattr(
        builder.StageRuntime,
        "complete_without_frame",
        recording_complete_without_frame,
    )
    monkeypatch.setattr(builder, "_link_all_stage_checkpoint", recording_link)

    builder._run_outer_stage(args)

    # The step runs inside the profiler, and the check run finishes, writing
    # the part's check results, before the export. The step saves no stages of
    # its own: finishing closed the run, and no later step carries them.
    assert events == [
        "start profiling final_export",
        "finish the check run",
        "export",
        "record final_export as complete",
        f"link alias to {previous_checkpoint.name}",
        "finish profiling final_export without an error",
    ]
    # The export was given the previous step's frame, and no checkpoint file
    # for final_export exists: only the alias was added.
    assert [_step_markers(frame) for frame in exported_frames] == [[len(steps) - 2] * 3]
    assert sorted(path.name for path in args.checkpoint_dir.glob("*.frame.h5")) == (
        sorted([*written_checkpoint_names, builder.ALL_STAGE_CHECKPOINT_FILENAME])
    )
    assert not list(args.checkpoint_dir.glob("*final_export*"))
    assert previous_checkpoint.read_bytes() == previous_bytes
    context = json.loads(
        (args.checkpoint_dir / "stage_run_context.json").read_text(encoding="utf-8")
    )
    assert context["completed"] == list(steps)
    # Every step's frame has its own identity, so the identity comparison
    # below tells the previous step's record from the others.
    written_identities = [
        record["identity"]["sha256"]
        for record in context["stage_records"]
        if record["wrote_frame"]
    ]
    assert len(set(written_identities)) == len(written_identities)
    previous_record, final_record = context["stage_records"][-2:]
    assert final_record["stage"] == "final_export"
    assert final_record["wrote_frame"] is False
    assert final_record["checkpoint_stage"] == steps[-2]
    assert final_record["checkpoint_filename"] == previous_checkpoint.name
    for key in ("checkpoint_filename", "checkpoint_sha256", "identity"):
        assert final_record[key] == previous_record[key]
    assert set(final_record["metadata"]) == {
        "output_h5",
        "output_sha256",
        "summary_path",
        "summary_sha256",
    }
    loaded = runtime.load("final_export")
    assert loaded.path == previous_checkpoint
    assert _step_markers(loaded.frame) == [len(steps) - 2] * 3
    _assert_hard_link(
        args.checkpoint_dir / builder.ALL_STAGE_CHECKPOINT_FILENAME,
        previous_checkpoint,
    )


@pytest.mark.parametrize("location_rule", ["legacy", "block_v1"])
def test_completed_final_export_repair_links_the_previous_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    location_rule: str,
) -> None:
    builder = _load_support_builder_module()
    args = _final_export_args(tmp_path, location_rule)
    _runtime, written_checkpoint_names = _complete_steps_before_final_export(
        builder, args
    )
    exported_frames = _patch_final_export_dependencies(
        monkeypatch, builder, tmp_path / "out"
    )
    builder._run_outer_stage(args)
    context_path = args.checkpoint_dir / "stage_run_context.json"
    context_bytes = context_path.read_bytes()
    export_metadata = json.loads(context_bytes)["stage_records"][-1]["metadata"]
    output_h5 = Path(export_metadata["output_h5"])
    summary_path = Path(export_metadata["summary_path"])
    alias = args.checkpoint_dir / builder.ALL_STAGE_CHECKPOINT_FILENAME
    # A stop after the completion record was saved and before the alias was
    # linked, with the export's files lost as well.
    output_h5.unlink()
    summary_path.unlink()
    alias.unlink()

    builder._run_outer_stage(args)

    previous_index = len(builder._pipeline_steps_for(args)) - 2
    assert [_step_markers(frame) for frame in exported_frames] == [
        [previous_index] * 3,
        [previous_index] * 3,
    ]
    repaired_sha256 = hashlib.sha256(output_h5.read_bytes()).hexdigest()
    assert repaired_sha256 == export_metadata["output_sha256"]
    assert summary_path.is_file()
    _assert_hard_link(alias, args.checkpoint_dir / written_checkpoint_names[-1])
    assert context_path.read_bytes() == context_bytes
    assert not list(args.checkpoint_dir.glob("*final_export*"))


def test_completed_final_export_that_wrote_its_own_frame_still_repairs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A record in which final_export wrote its own checkpoint still repairs.

    The real command does not resume such a directory with later builder
    code, because the recorded run config holds the builder's source digest
    and a resume compares it. This test patches the run config so that it
    matches, and checks the repair itself: ``runtime.load`` follows the older
    record to ``NNN_final_export.frame.h5``.
    """

    builder = _load_support_builder_module()
    args = _final_export_args(tmp_path, "legacy")
    runtime, _written_checkpoint_names = _complete_steps_before_final_export(
        builder, args
    )
    exported_frames = _patch_final_export_dependencies(
        monkeypatch, builder, tmp_path / "out"
    )
    predecessor = runtime.load_predecessor("final_export")
    export_metadata = builder._export_staged_result(
        args, predecessor.frame, runtime.metadata
    )
    own_checkpoint = runtime.complete(
        "final_export", predecessor.frame, metadata=export_metadata
    ).path
    final_index = len(builder.PIPELINE_STEPS) - 1
    assert own_checkpoint.name == f"{final_index:03d}_final_export.frame.h5"
    alias = args.checkpoint_dir / builder.ALL_STAGE_CHECKPOINT_FILENAME
    alias.write_bytes(b"stale alias")
    Path(export_metadata["output_h5"]).unlink()

    builder._run_outer_stage(args)

    assert len(exported_frames) == 2
    assert Path(export_metadata["output_h5"]).is_file()
    _assert_hard_link(alias, own_checkpoint)


def test_staged_export_serializes_e01000_reconciliation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    frame = _minimal_us_frame()
    basis = {"artifact_kind": "fixture-basis"}
    tail = {"artifact_kind": "fixture-tail"}
    receipt = {
        "artifact_kind": "populace_puf_e01000_capital_gains_reconciliation",
        "schema_version": 1,
    }
    captured: dict[str, object] = {}

    class AllSignals(dict):
        def __contains__(self, _key: object) -> bool:
            return True

        def __getitem__(self, key: str) -> object:
            return {"name": key, "passed": True}

    def fake_finalize(
        actual_basis,
        actual_tail,
        *,
        frame_columns,
    ):
        captured["basis"] = actual_basis
        captured["tail"] = actual_tail
        captured["frame_columns"] = frame_columns
        return receipt

    def fake_write(_args, _frame, path: Path) -> None:
        path.write_bytes(b"fixture-h5")

    monkeypatch.setattr(
        builder,
        "_ensure_capital_gains_tail_manifest",
        lambda _metadata: None,
    )
    monkeypatch.setattr(builder, "_write_policyengine_dataset", fake_write)
    monkeypatch.setattr(
        builder,
        "finalize_puf_e01000_reconciliation",
        fake_finalize,
    )
    monkeypatch.setattr(
        builder, "_merged_stage_signals", lambda _metadata: AllSignals()
    )
    monkeypatch.setattr(builder, "_channel_weight_totals", lambda _frame: {})
    monkeypatch.setattr(builder, "_channel_output_totals", lambda _frame: {})
    monkeypatch.setattr(
        builder,
        "us_immigration_composition_summary",
        lambda _frame: {},
    )
    args = SimpleNamespace(
        out=tmp_path,
        target_year=2024,
        seed=7,
        n_estimators=4,
        congressional_district_vintage_crosswalk=None,
        block_ladder_artifact=None,
    )
    stage_metadata = {
        "source_construction": {
            "base_source": {"kind": "generated"},
            "base_rows": {"household": 2},
            "base_household_weight_total": 400.0,
        },
        "pre_clone_enrichment": {
            "acs_h5": None,
            "acs_sha256": None,
            "acs_rent_donor_rows": None,
            "weeks_unemployed_source": {},
        },
        "clone_feature_extraction": {
            "puf_h5": "puf.h5",
            "puf_sha256": "puf-sha",
            "puf_source_year_csv": "puf_2015.csv",
            "puf_source_year_csv_sha256": "source-sha",
            "puf_donor_rows": 4,
            "puf_donor_columns": ["weight"],
            "puf_donor_build_summary": {},
            "puf_e01000_reconciliation_basis": basis,
        },
        "qrf_finalization": {
            "weights_audit": {"passed": True},
            "puf_tax_detail_tail_bounds": [],
            "survey_rental_map": {},
        },
        builder.PUF_CAPITAL_GAINS_TAIL_STAGE_NAME: tail,
        "congressional_district_assignment": {"congressional_district_assignment": {}},
        "block_ladder_assignment": {"geography_ladder_assignment": {}},
    }

    result = builder._export_staged_result(args, frame, stage_metadata)

    summary = json.loads(Path(result["summary_path"]).read_text())
    assert summary["puf_e01000_reconciliation"] == receipt
    assert captured["basis"] is basis
    assert captured["tail"] is tail
    assert captured["frame_columns"] == {
        entity: tuple(frame.table(entity).columns) for entity in frame.entities
    }


def test_direct_named_stage_requires_fixed_python_hash_seed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    monkeypatch.setattr(
        builder,
        "_parse_args",
        lambda _argv: SimpleNamespace(
            stage="source_construction",
            checkpoint_dir=Path("checkpoints"),
            out=tmp_path / "out",
            # The parser's default: no household limit.
            asec_max_households=None,
        ),
    )
    monkeypatch.setattr(
        builder,
        "_run_configured_stage",
        lambda _args: pytest.fail("unseeded named stage ran"),
    )

    with pytest.raises(SystemExit, match="require an explicit PYTHONHASHSEED"):
        builder.main([])


def test_pooled_asec_mode_loads_sources_with_manifest_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    captured = {}
    sentinel_frame = object()
    asec_2023 = tmp_path / "asec_2023.h5"
    asec_2024 = tmp_path / "asec_2024.h5"

    def fake_build_pooled_asec_unit_frame(sources, *, target_year):
        captured["sources"] = tuple(sources)
        captured["target_year"] = target_year
        return sentinel_frame, {
            "target_person_population": 123.0,
            "weighted_person_population": 123.0,
        }

    monkeypatch.setattr(
        builder,
        "build_pooled_asec_unit_frame",
        fake_build_pooled_asec_unit_frame,
    )
    monkeypatch.setattr(builder, "_sha256", lambda path: f"sha:{Path(path).name}")

    args = builder._parse_args(
        [
            "--asec-h5",
            f"2023={asec_2023}",
            "--asec-h5",
            f"2024={asec_2024}",
            "--asec-education-source",
            f"2023={tmp_path / 'asecpub24csv.zip'}",
            "--asec-education-source",
            f"2024={tmp_path / 'asecpub25csv.zip'}",
            "--target-year",
            "2024",
            "--asec-max-households",
            "50",
            "--puf-h5",
            "puf.h5",
            "--out",
            "out",
            "--without-block-ladder",
        ]
    )

    frame, metadata = builder._load_base_frame_from_args(args)

    assert frame is sentinel_frame
    assert captured["target_year"] == 2024
    assert [
        (
            source.year,
            source.path.name,
            source.max_households,
            source.census_person_source,
            source.census_person_pin,
        )
        for source in captured["sources"]
    ] == [
        (2023, "asec_2023.h5", 50, tmp_path / "asecpub24csv.zip", None),
        (2024, "asec_2024.h5", 50, tmp_path / "asecpub25csv.zip", None),
    ]
    assert metadata == {
        "kind": "pooled_asec",
        "target_year": 2024,
        "sources": [
            {
                "year": 2023,
                "path": str(asec_2023.resolve()),
                "sha256": "sha:asec_2023.h5",
                "share": None,
                "max_households": 50,
            },
            {
                "year": 2024,
                "path": str(asec_2024.resolve()),
                "sha256": "sha:asec_2024.h5",
                "share": None,
                "max_households": 50,
            },
        ],
        "support_spine_spec": None,
        "metadata": {
            "target_person_population": 123.0,
            "weighted_person_population": 123.0,
        },
    }


def test_support_spine_spec_resolves_relative_years_and_shares(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    captured = {}
    sentinel_frame = object()
    spec_path = tmp_path / "support_spine.json"
    asec_2024 = tmp_path / "asec_2024.h5"
    asec_2025 = tmp_path / "asec_2025.h5"
    spec_path.write_text(
        json.dumps(
            {
                "version": 1,
                "country": "us",
                "policy": "test support-spine spec",
                "support_spine": {
                    "stage": "asec_load",
                    "method": "pool_raw_asec_years",
                    "target_year_from_build_config": True,
                    "sources": [
                        {
                            "role": "prior",
                            "survey": "CPS ASEC",
                            "source": "https://www.census.gov/programs-surveys/cps.html",
                            "source_year_offset": -1,
                            "share": 0.25,
                        },
                        {
                            "role": "current",
                            "survey": "CPS ASEC",
                            "source": "https://www.census.gov/programs-surveys/cps.html",
                            "source_year_offset": 0,
                            "share": 0.75,
                        },
                    ],
                },
            }
        )
    )

    def fake_build_pooled_asec_unit_frame(sources, *, target_year):
        captured["sources"] = tuple(sources)
        captured["target_year"] = target_year
        return sentinel_frame, {"weighted_person_population": 1.0}

    monkeypatch.setattr(
        builder,
        "build_pooled_asec_unit_frame",
        fake_build_pooled_asec_unit_frame,
    )
    monkeypatch.setattr(builder, "_sha256", lambda path: f"sha:{Path(path).name}")
    resolved = {}

    def fake_resolve(paths, *, income_years):
        resolved["call"] = (paths, income_years)
        return {year: tmp_path / f"census_{year}.zip" for year in income_years}

    monkeypatch.setattr(builder, "resolve_asec_spm_role_source_paths", fake_resolve)

    args = builder._parse_args(
        [
            "--asec-h5",
            f"2024={asec_2024}",
            "--asec-h5",
            f"2025={asec_2025}",
            "--target-year",
            "2025",
            "--support-spine-spec",
            str(spec_path),
            "--puf-h5",
            "puf.h5",
            "--out",
            "out",
            "--without-block-ladder",
        ]
    )

    frame, metadata = builder._load_base_frame_from_args(args)

    assert frame is sentinel_frame
    assert captured["target_year"] == 2025
    assert [
        (source.year, source.path.name, source.share) for source in captured["sources"]
    ] == [
        (2024, "asec_2024.h5", 0.25),
        (2025, "asec_2025.h5", 0.75),
    ]
    # Spine-spec sources are bound to their Census person files like any other.
    assert resolved["call"] == (None, (2024, 2025))
    assert [source.census_person_source for source in captured["sources"]] == [
        tmp_path / "census_2024.zip",
        tmp_path / "census_2025.zip",
    ]
    assert metadata["support_spine_spec"]["path"] == str(spec_path.resolve())
    assert metadata["support_spine_spec"]["sources"][0]["resolved_year"] == 2024
    assert metadata["support_spine_spec"]["sources"][1]["resolved_year"] == 2025


def test_pooled_asec_sources_fetch_unmapped_census_person_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A pooled year without --asec-education-source is fetched and pinned (#720).

    Source construction resolves the Census person files exactly as the SPM
    role stage does, so no base built from --asec-h5 inputs can skip the
    restoration of the columns its H5 lacks.
    """

    from microcosm.build.us_runtime import spm_independence_role

    builder = _load_support_builder_module()
    fetched = []

    def fake_fetch(year):
        fetched.append(year)
        return tmp_path / f"fetched_{year}.csv"

    monkeypatch.setattr(
        spm_independence_role, "fetch_asec_education_assistance_source", fake_fetch
    )
    args = builder._parse_args(
        [
            "--asec-h5",
            f"2024={tmp_path / 'asec_2024.h5'}",
            "--asec-h5",
            f"2022={tmp_path / 'asec_2022.h5'}",
            "--asec-education-source",
            f"2024={tmp_path / 'asecpub25csv.zip'}",
            "--puf-h5",
            "puf.h5",
            "--out",
            "out",
            "--without-block-ladder",
        ]
    )

    sources = builder._asec_sources_from_args(args, support_spine_spec=None)

    assert fetched == [2022]
    assert [(source.year, source.census_person_source) for source in sources] == [
        (2024, tmp_path / "asecpub25csv.zip"),
        (2022, tmp_path / "fetched_2022.csv"),
    ]


def test_pooled_asec_sources_refuse_an_income_year_without_census_pins(
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    args = builder._parse_args(
        [
            "--asec-h5",
            f"2021={tmp_path / 'asec_2021.h5'}",
            "--asec-education-source",
            f"2021={tmp_path / 'asecpub22csv.zip'}",
            "--puf-h5",
            "puf.h5",
            "--out",
            "out",
            "--without-block-ladder",
        ]
    )

    with pytest.raises(ValueError, match=r"income year\(s\) \[2021\]"):
        builder._asec_sources_from_args(args, support_spine_spec=None)


def test_support_spine_spec_requires_mapped_asec_year(tmp_path: Path) -> None:
    builder = _load_support_builder_module()

    args = builder._parse_args(
        [
            "--asec-h5",
            f"2024={tmp_path / 'asec_2024.h5'}",
            "--target-year",
            "2025",
            "--support-spine-spec",
            "default",
            "--puf-h5",
            "puf.h5",
            "--out",
            "out",
            "--without-block-ladder",
        ]
    )

    with pytest.raises(ValueError, match="current_asec.*2025"):
        builder._load_base_frame_from_args(args)


def test_support_spine_spec_rejects_extra_asec_year_mapping(tmp_path: Path) -> None:
    builder = _load_support_builder_module()

    args = builder._parse_args(
        [
            "--asec-h5",
            f"2023={tmp_path / 'asec_2023.h5'}",
            "--asec-h5",
            f"2024={tmp_path / 'asec_2024.h5'}",
            "--asec-h5",
            f"2022={tmp_path / 'asec_2022.h5'}",
            "--target-year",
            "2024",
            "--support-spine-spec",
            "default",
            "--puf-h5",
            "puf.h5",
            "--out",
            "out",
            "--without-block-ladder",
        ]
    )

    with pytest.raises(ValueError, match="unused --asec-h5.*2022"):
        builder._load_base_frame_from_args(args)


def test_period_specific_output_filenames_keep_default_compatibility() -> None:
    builder = _load_support_builder_module()

    assert builder._dataset_filename(2024) == "base_populace_us_2024_puf_support.h5"
    assert (
        builder._summary_filename(2024)
        == "base_populace_us_2024_puf_support.summary.json"
    )
    assert builder._dataset_filename(2025) == "base_populace_us_2025_puf_support.h5"


def test_block_ladder_is_required_unless_explicitly_opted_out() -> None:
    builder = _load_support_builder_module()

    with pytest.raises(SystemExit) as exc:
        builder._parse_args(
            ["--base-h5", "base.h5", "--puf-h5", "puf.h5", "--out", "out"]
        )

    assert exc.value.code == 2


def test_block_ladder_and_opt_out_are_contradictory() -> None:
    builder = _load_support_builder_module()

    with pytest.raises(SystemExit) as exc:
        builder._parse_args(
            [
                "--base-h5",
                "base.h5",
                "--puf-h5",
                "puf.h5",
                "--out",
                "out",
                "--block-ladder-artifact",
                "ladder.npz",
                "--without-block-ladder",
            ]
        )

    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("failing_gate", "failure_message"),
    [
        ("child_support", "PUF child-support channel is default-only"),
        ("disability_benefits", "PUF disability-benefits channel is default-only"),
        ("wic_claim", "PUF WIC-claim channel is default-only"),
        ("educator_expense", "PUF educator-expense channel is default-only"),
        ("form_4952", "PUF Form 4952 channel is default-only"),
        ("salt_refund", "PUF SALT-refund channel is default-only"),
        ("adult_care", "adult-care expense surface is a structural zero"),
        ("energy_subsidy", "PUF energy-subsidy channel is default-only"),
        ("weeks_unemployed", "PUF weeks-unemployed channel is default-only"),
        (
            "retirement_distributions",
            "PUF retirement-distribution channel is default-only",
        ),
    ],
)
def test_main_runs_cps_only_inputs_before_clone_and_after_puf_then_fails_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failing_gate: str,
    failure_message: str,
) -> None:
    builder = _load_support_builder_module()
    child_support_calls: list[tuple[object, int, int]] = []
    disability_benefits_calls: list[tuple[object, int, int]] = []
    weeks_unemployed_calls: list[tuple[object, int, int, object]] = []
    weeks_unemployed_gate_frames: list[object] = []
    weeks_unemployed_source_loads: list[Path] = []
    educator_expense_gate_frames: list[object] = []
    form_4952_gate_frames: list[object] = []
    salt_refund_gate_frames: list[object] = []
    adult_care_gate_frames: list[object] = []
    energy_subsidy_gate_frames: list[object] = []
    retirement_distribution_calls: list[tuple[object, int, int, bool]] = []
    retirement_distribution_gate_frames: list[object] = []
    prior_year_income_calls: list[tuple[object, int, int]] = []
    prior_year_income_gate_frames: list[object] = []
    prior_year_income_reconciliation_frames: list[object] = []
    capital_gains_tail_calls: list[object] = []
    capital_gain_distributions_calls: list[object] = []
    qbi_reconciliation_calls: list[object] = []

    monkeypatch.setattr(
        builder,
        "_parse_args",
        lambda: type(
            "Args",
            (),
            {
                "out": tmp_path,
                "target_year": 2024,
                "seed": 7,
                "n_estimators": 4,
                "puf_h5": tmp_path / "puf.h5",
                "acs_h5": tmp_path / "acs.h5",
                "asec_2023_weeks_unemployed_source": (tmp_path / "asecpub23csv.zip"),
                # The parser's default: no household limit.
                "asec_max_households": None,
                "ledger_facts": tmp_path / "consumer_facts.jsonl",
            },
        )(),
    )
    # The feed check has its own tests.
    monkeypatch.setattr(builder, "_verify_puf_donor_aging_feed", lambda args: None)
    monkeypatch.setattr(
        builder,
        "_load_base_frame_from_args",
        lambda args: ("raw", {"kind": "fixture"}),
    )
    monkeypatch.setattr(
        builder,
        "derive_us_cps_carried_inputs",
        lambda frame, **_kwargs: "cps",
    )

    def fake_prior_year_income(frame, *, seed, time_period):
        prior_year_income_calls.append((frame, seed, time_period))
        return "prior-year-direct" if frame == "cps" else "prior-year-puf"

    monkeypatch.setattr(
        builder,
        "with_us_prior_year_income_inputs",
        fake_prior_year_income,
    )
    monkeypatch.setattr(
        builder,
        "with_us_relationship_inputs",
        lambda frame, *, seed, time_period: "relationship-inputs",
    )
    monkeypatch.setattr(
        builder,
        "us_relationship_inputs_signal_gate",
        lambda frame, **_thresholds: type(
            "Gate", (), {"passed": True, "failures": (), "details": {}}
        )(),
    )
    monkeypatch.setattr(
        builder,
        "with_us_spm_independence_role",
        lambda frame, **_kwargs: frame,
    )
    monkeypatch.setattr(
        builder,
        "us_spm_independence_role_signal_gate",
        lambda frame, **_thresholds: type(
            "Gate", (), {"passed": True, "failures": (), "details": {}}
        )(),
    )
    monkeypatch.setattr(
        builder,
        "with_us_medicare_take_up_input",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "us_medicare_take_up_signal_gate",
        lambda frame, **_thresholds: type(
            "Gate", (), {"passed": True, "failures": (), "details": {}}
        )(),
    )
    housing_gate_frames: list[object] = []

    def fake_housing_inputs_signal_gate(frame):
        housing_gate_frames.append(frame)
        return type(
            "Gate",
            (),
            {
                "passed": frame != "relationship-inputs",
                "failures": (
                    ("housing inputs absent",) if frame == "relationship-inputs" else ()
                ),
                "details": {},
            },
        )()

    monkeypatch.setattr(
        builder,
        "us_housing_inputs_signal_gate",
        fake_housing_inputs_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "load_acs_2022_rent_donor",
        lambda path: "acs-rent-donor",
    )
    monkeypatch.setattr(
        builder,
        "with_us_housing_inputs",
        lambda frame, *, seed, time_period, acs_rent_donor: "housing-direct",
    )
    monkeypatch.setattr(
        builder,
        "with_us_eligibility_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_pregnancy_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_wic_claim_input",
        lambda frame, *, seed, time_period: frame,
    )
    for gate_name in (
        "us_eligibility_inputs_signal_gate",
        "us_pregnancy_signal_gate",
        "us_esi_premiums_signal_gate",
    ):
        monkeypatch.setattr(
            builder,
            gate_name,
            lambda frame, **_thresholds: type(
                "Gate", (), {"passed": True, "failures": (), "details": {}}
            )(),
        )
    esi_premium_calls: list[object] = []

    def fake_esi_premium_inputs(frame, *, seed, time_period):
        esi_premium_calls.append((frame, seed, time_period))
        return frame

    monkeypatch.setattr(builder, "with_us_esi_premium_inputs", fake_esi_premium_inputs)
    monkeypatch.setattr(
        builder,
        "us_wic_claim_signal_gate",
        lambda frame: type(
            "Gate",
            (),
            {
                "passed": not (
                    failing_gate == "wic_claim" and frame == "qbi-reconciled"
                ),
                "failures": (
                    ("PUF WIC-claim channel is default-only",)
                    if failing_gate == "wic_claim" and frame == "qbi-reconciled"
                    else ()
                ),
                "details": {},
            },
        )(),
    )

    def fake_child_support(frame, *, seed, time_period):
        child_support_calls.append((frame, seed, time_period))
        return (
            "child-support-direct" if frame == "housing-direct" else "child-support-puf"
        )

    monkeypatch.setattr(builder, "with_us_child_support_inputs", fake_child_support)

    def fake_disability_benefits(frame, *, seed, time_period):
        disability_benefits_calls.append((frame, seed, time_period))
        if frame == "child-support-direct":
            return "disability-benefits-direct"
        return "disability-benefits-puf"

    monkeypatch.setattr(
        builder,
        "with_us_disability_benefits",
        fake_disability_benefits,
    )

    def fake_load_weeks_unemployed_source(path, **_kwargs):
        weeks_unemployed_source_loads.append(Path(path))
        return "weeks-source"

    def fake_with_weeks_unemployed(
        frame,
        *,
        seed,
        time_period,
        asec_2023_source,
    ):
        weeks_unemployed_calls.append((frame, seed, time_period, asec_2023_source))
        return frame

    monkeypatch.setattr(
        builder,
        "load_asec_2023_weeks_unemployed_source",
        fake_load_weeks_unemployed_source,
    )
    monkeypatch.setattr(
        builder,
        "with_us_weeks_unemployed",
        fake_with_weeks_unemployed,
    )
    monkeypatch.setattr(
        builder,
        "with_us_workers_compensation",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_childcare_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_adult_care_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_energy_subsidy_input",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_retirement_contribution_inputs",
        lambda frame, *, seed, time_period: frame,
    )

    def fake_retirement_distributions(
        frame,
        *,
        seed,
        time_period,
        force_puf_imputation=False,
    ):
        retirement_distribution_calls.append(
            (frame, seed, time_period, force_puf_imputation)
        )
        if frame == "disability-benefits-direct":
            return "retirement-distributions-direct"
        return "retirement-distributions-puf"

    monkeypatch.setattr(
        builder,
        "with_us_retirement_distribution_inputs",
        fake_retirement_distributions,
    )
    monkeypatch.setattr(
        builder,
        "_with_us_immigration_inputs_from_asec_source",
        lambda frame, _source, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "clone_us_frame_for_puf_support",
        lambda frame: "expanded",
    )
    monkeypatch.setattr(
        builder, "_checked_puf_donor", lambda args: (None, {"tail_preflight": {}})
    )
    monkeypatch.setattr(
        builder,
        "_puf_e01000_reconciliation_basis",
        lambda args, donor, donor_build_summary: {"fixture": True},
    )
    monkeypatch.setattr(
        builder,
        "finalize_puf_e01000_reconciliation",
        lambda basis, tail, *, frame_columns: {"fixture": True},
    )
    monkeypatch.setattr(
        builder,
        "impute_and_audit_us_puf_support",
        lambda expanded, donor, **kwargs: ("puf-imputed", {"passed": True}),
    )
    monkeypatch.setattr(
        builder,
        "with_us_survey_rental_on_line_26",
        lambda frame, *, diagnostics: "rental-mapped",
    )

    def fake_capital_gains_tail(args, frame, *, donor=None):
        capital_gains_tail_calls.append((frame, donor))
        return "capital-gains-tail", {}

    monkeypatch.setattr(
        builder,
        "_capital_gains_tail_transfer_stage",
        fake_capital_gains_tail,
    )

    def fake_capital_gain_distributions(args, frame):
        capital_gain_distributions_calls.append(frame)
        return "capital-gain-distributions", {}

    monkeypatch.setattr(
        builder,
        "_capital_gain_distributions_stage",
        fake_capital_gain_distributions,
    )

    def fake_qbi_reconciliation(frame):
        qbi_reconciliation_calls.append(frame)
        return "qbi-reconciled"

    monkeypatch.setattr(
        builder,
        "with_us_qbi_input_reconciliation",
        fake_qbi_reconciliation,
    )
    monkeypatch.setattr(
        builder,
        "impute_us_housing_assistance_to_puf_support",
        lambda frame, *, seed: "housing-puf",
    )
    passing_gate = type(
        "Gate",
        (),
        {"passed": True, "failures": (), "details": {}},
    )()

    def fake_prior_year_income_gate(frame, **_thresholds):
        prior_year_income_gate_frames.append(frame)
        return passing_gate

    monkeypatch.setattr(
        builder,
        "us_prior_year_income_signal_gate",
        fake_prior_year_income_gate,
    )

    def fake_prior_year_income_reconciliation_gate(frame):
        prior_year_income_reconciliation_frames.append(frame)
        return passing_gate

    monkeypatch.setattr(
        builder,
        "us_prior_year_income_source_reconciliation_gate",
        fake_prior_year_income_reconciliation_gate,
    )
    monkeypatch.setattr(
        builder, "us_qbi_inputs_signal_gate", lambda frame, **_thresholds: passing_gate
    )
    monkeypatch.setattr(
        builder,
        "us_farm_business_income_signal_gate",
        lambda frame, **_thresholds: passing_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_domestic_production_ald_signal_gate",
        lambda frame, **_thresholds: passing_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_child_support_signal_gate",
        lambda frame: type(
            "Gate",
            (),
            {
                "passed": failing_gate != "child_support",
                "failures": (
                    ("PUF child-support channel is default-only",)
                    if failing_gate == "child_support"
                    else ()
                ),
                "details": {},
            },
        )(),
    )
    monkeypatch.setattr(
        builder,
        "us_disability_benefits_signal_gate",
        lambda frame: type(
            "Gate",
            (),
            {
                "passed": failing_gate != "disability_benefits",
                "failures": (
                    ("PUF disability-benefits channel is default-only",)
                    if failing_gate == "disability_benefits"
                    else ()
                ),
                "details": {},
            },
        )(),
    )
    monkeypatch.setattr(
        builder,
        "us_workers_compensation_signal_gate",
        lambda frame: type(
            "Gate", (), {"passed": True, "failures": (), "details": {}}
        )(),
    )

    def fake_weeks_unemployed_signal_gate(frame, **_thresholds):
        weeks_unemployed_gate_frames.append(frame)
        return type(
            "Gate",
            (),
            {
                "passed": failing_gate != "weeks_unemployed",
                "failures": (
                    ("PUF weeks-unemployed channel is default-only",)
                    if failing_gate == "weeks_unemployed"
                    else ()
                ),
                "details": {},
            },
        )()

    monkeypatch.setattr(
        builder,
        "us_weeks_unemployed_signal_gate",
        fake_weeks_unemployed_signal_gate,
    )

    def fake_educator_expense_signal_gate(frame, **_thresholds):
        educator_expense_gate_frames.append(frame)
        return type(
            "Gate",
            (),
            {
                "passed": failing_gate != "educator_expense",
                "failures": (
                    ("PUF educator-expense channel is default-only",)
                    if failing_gate == "educator_expense"
                    else ()
                ),
                "details": {},
            },
        )()

    monkeypatch.setattr(
        builder,
        "us_educator_expense_signal_gate",
        fake_educator_expense_signal_gate,
    )

    def fake_form_4952_election_signal_gate(frame, **_thresholds):
        form_4952_gate_frames.append(frame)
        return type(
            "Gate",
            (),
            {
                "passed": failing_gate != "form_4952",
                "failures": (
                    ("PUF Form 4952 channel is default-only",)
                    if failing_gate == "form_4952"
                    else ()
                ),
                "details": {},
            },
        )()

    monkeypatch.setattr(
        builder,
        "us_form_4952_election_signal_gate",
        fake_form_4952_election_signal_gate,
    )

    def fake_salt_refund_income_signal_gate(frame, **_thresholds):
        salt_refund_gate_frames.append(frame)
        return type(
            "Gate",
            (),
            {
                "passed": failing_gate != "salt_refund",
                "failures": (
                    ("PUF SALT-refund channel is default-only",)
                    if failing_gate == "salt_refund"
                    else ()
                ),
                "details": {},
            },
        )()

    monkeypatch.setattr(
        builder,
        "us_salt_refund_income_signal_gate",
        fake_salt_refund_income_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_capital_gain_details_signal_gate",
        lambda frame, **_thresholds: passing_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_childcare_signal_gate",
        lambda frame: passing_gate,
    )

    def fake_adult_care_signal_gate(frame):
        adult_care_gate_frames.append(frame)
        return type(
            "Gate",
            (),
            {
                "passed": failing_gate != "adult_care",
                "failures": (
                    ("adult-care expense surface is a structural zero",)
                    if failing_gate == "adult_care"
                    else ()
                ),
                "details": {},
            },
        )()

    monkeypatch.setattr(
        builder,
        "us_adult_care_signal_gate",
        fake_adult_care_signal_gate,
    )

    def fake_energy_subsidy_signal_gate(frame):
        energy_subsidy_gate_frames.append(frame)
        return type(
            "Gate",
            (),
            {
                "passed": failing_gate != "energy_subsidy",
                "failures": (
                    ("PUF energy-subsidy channel is default-only",)
                    if failing_gate == "energy_subsidy"
                    else ()
                ),
                "details": {},
            },
        )()

    monkeypatch.setattr(
        builder,
        "us_energy_subsidy_signal_gate",
        fake_energy_subsidy_signal_gate,
    )
    monkeypatch.setattr(
        builder, "us_alimony_signal_gate", lambda frame, **_thresholds: passing_gate
    )
    monkeypatch.setattr(
        builder,
        "us_casualty_loss_signal_gate",
        lambda frame, **_thresholds: passing_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_misc_itemized_signal_gate",
        lambda frame, **_thresholds: passing_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_retirement_contributions_signal_gate",
        lambda frame: passing_gate,
    )

    def fake_retirement_distributions_signal_gate(frame, **_thresholds):
        retirement_distribution_gate_frames.append(frame)
        return type(
            "Gate",
            (),
            {
                "passed": failing_gate != "retirement_distributions",
                "failures": (
                    ("PUF retirement-distribution channel is default-only",)
                    if failing_gate == "retirement_distributions"
                    else ()
                ),
                "details": {},
            },
        )()

    monkeypatch.setattr(
        builder,
        "us_retirement_distributions_signal_gate",
        fake_retirement_distributions_signal_gate,
    )

    with pytest.raises(SystemExit, match=failure_message):
        builder.main()

    assert capital_gains_tail_calls == [("rental-mapped", None)]
    assert capital_gain_distributions_calls == ["capital-gains-tail"]
    assert qbi_reconciliation_calls == ["capital-gain-distributions"]
    if failing_gate == "wic_claim":
        assert child_support_calls == [("housing-direct", 7, 2024)]
        assert prior_year_income_calls == [("cps", 7, 2024)]
        assert prior_year_income_gate_frames == []
        assert prior_year_income_reconciliation_frames == []
        assert housing_gate_frames == ["housing-direct"]
    else:
        assert child_support_calls == [
            ("housing-direct", 7, 2024),
            ("prior-year-puf", 7, 2024),
        ]
        assert prior_year_income_calls == [
            ("cps", 7, 2024),
            ("housing-puf", 7, 2024),
        ]
        assert prior_year_income_gate_frames == ["prior-year-puf"]
        assert prior_year_income_reconciliation_frames == ["prior-year-puf"]
        assert housing_gate_frames == ["housing-direct", "prior-year-puf"]
    expected_disability_calls = [("child-support-direct", 7, 2024)]
    if failing_gate not in {"child_support", "wic_claim"}:
        expected_disability_calls.append(("child-support-puf", 7, 2024))
    assert disability_benefits_calls == expected_disability_calls
    expected_weeks_calls = [("disability-benefits-direct", 7, 2024, "weeks-source")]
    if failing_gate not in {"wic_claim", "child_support", "disability_benefits"}:
        expected_weeks_calls.append(
            ("disability-benefits-puf", 7, 2024, "weeks-source")
        )
    assert weeks_unemployed_calls == expected_weeks_calls
    assert weeks_unemployed_source_loads == [tmp_path / "asecpub23csv.zip"]
    assert weeks_unemployed_gate_frames == (
        ["disability-benefits-puf"]
        if failing_gate not in {"wic_claim", "child_support", "disability_benefits"}
        else []
    )
    assert educator_expense_gate_frames == (
        ["disability-benefits-puf"]
        if failing_gate
        in {
            "educator_expense",
            "form_4952",
            "salt_refund",
            "adult_care",
            "energy_subsidy",
            "retirement_distributions",
        }
        else []
    )
    assert form_4952_gate_frames == (
        ["disability-benefits-puf"]
        if failing_gate
        in {
            "form_4952",
            "salt_refund",
            "adult_care",
            "energy_subsidy",
            "retirement_distributions",
        }
        else []
    )
    assert salt_refund_gate_frames == (
        ["disability-benefits-puf"]
        if failing_gate
        in {"salt_refund", "adult_care", "energy_subsidy", "retirement_distributions"}
        else []
    )
    assert adult_care_gate_frames == (
        ["disability-benefits-puf"]
        if failing_gate in {"adult_care", "energy_subsidy", "retirement_distributions"}
        else []
    )
    assert energy_subsidy_gate_frames == (
        ["disability-benefits-puf"]
        if failing_gate in {"energy_subsidy", "retirement_distributions"}
        else []
    )
    expected_retirement_distribution_calls = [
        ("disability-benefits-direct", 7, 2024, False)
    ]
    if failing_gate == "retirement_distributions":
        expected_retirement_distribution_calls.append(
            ("disability-benefits-puf", 7, 2024, True)
        )
    assert retirement_distribution_calls == expected_retirement_distribution_calls
    assert retirement_distribution_gate_frames == (
        ["retirement-distributions-puf"]
        if failing_gate == "retirement_distributions"
        else []
    )
    # microcosm#454: the ESI premium stage runs once, on the ASEC frame right
    # after the direct retirement-distribution pass and before the clone; the
    # clone carries its columns unchanged, so it never re-runs on the PUF half.
    assert esi_premium_calls == [("retirement-distributions-direct", 7, 2024)]


def test_resume_retirement_stage_forces_puf_imputation() -> None:
    """The resume-side ownership boundary is pinned (PR #557 round 2, low).

    The live post-clone boundary is behaviorally asserted above; this pins
    the named-stage resume branch so deleting its force flag fails a test
    (source-pin precedent: the main-summary gate tests below).
    """
    builder = _load_support_builder_module()
    source = Path(builder.__file__).read_text(encoding="utf-8")
    marker = 'elif stage == "retirement_distributions_post_clone":'
    assert marker in source
    window = source.split(marker, 1)[1].split("elif ", 1)[0]
    assert "with_us_retirement_distribution_inputs(" in window
    assert "force_puf_imputation=True" in window


def test_main_summary_records_retirement_distribution_gate() -> None:
    builder = _load_support_builder_module()
    source = Path(builder.__file__).read_text(encoding="utf-8")

    assert '"retirement_distributions_signal": {' in source
    assert '"passed": retirement_distributions_gate.passed' in source
    assert '"failures": list(retirement_distributions_gate.failures)' in source
    assert '"details": dict(retirement_distributions_gate.details)' in source


def test_both_build_paths_compare_the_support_halves() -> None:
    """Both paths check the same frame after retirement distributions and
    carry both results in their summaries."""
    builder = _load_support_builder_module()
    source = Path(builder.__file__).read_text(encoding="utf-8")
    functions = {
        node.name: node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }
    for name, frame in (
        ("_run_all_steps", "imputed"),
        ("_post_qrf_frame_stage", "frame"),
    ):
        calls = sorted(
            (
                call
                for call in ast.walk(functions[name])
                if isinstance(call, ast.Call)
                and ast.unparse(call.func) == "_base_check"
            ),
            key=lambda call: call.lineno,
        )
        sites = [tuple(ast.unparse(value) for value in call.args) for call in calls]
        retirement = sites.index(("'base.retirement_distributions'", frame))
        for offset, check in enumerate(
            ("support_half_levels", "dependent_drawn_income"), 1
        ):
            site = (f"'base.{check}'", frame)
            assert sites[retirement + offset] == site, name
            assert sites.count(site) == 1

    for check in ("support_half_levels", "dependent_drawn_income"):
        assert f'"{check}": _checked_gate_payload({check}_gate)' in source
        assert f'signals["{check}"] = _checked_gate_payload(' in source
        assert f'        "{check}",' in source  # the staged summary requires it


def test_main_summary_records_esi_premium_gates() -> None:
    """microcosm#454: the base summary carries the stage lineage twice, on the
    ASEC frame and again on the support-cloned frame, in both build paths."""
    builder = _load_support_builder_module()
    source = Path(builder.__file__).read_text(encoding="utf-8")

    assert '"esi_premiums_signal": {' in source
    assert '"passed": esi_premiums_gate.passed' in source
    assert '"details": dict(esi_premiums_gate.details)' in source
    assert '"esi_premiums_post_clone_signal": {' in source
    assert '"details": dict(esi_premiums_post_clone_gate.details)' in source
    assert 'signals["esi_premiums_signal"] = _checked_gate_payload(' in source
    assert (
        'signals["esi_premiums_post_clone_signal"] = _checked_gate_payload(' in source
    )
    for name in ("esi_premiums_signal", "esi_premiums_post_clone_signal"):
        assert f'        "{name}",' in source  # the staged summary requires it
    boundaries = dict(builder.STAGE_BOUNDARIES)["pre_clone_enrichment"]
    assert boundaries.index("with_us_esi_premium_inputs") == (
        boundaries.index("with_us_retirement_distribution_inputs") + 1
    )


def test_main_summary_records_weeks_unemployed_gate() -> None:
    builder = _load_support_builder_module()
    source = Path(builder.__file__).read_text(encoding="utf-8")

    assert '"weeks_unemployed_signal": {' in source
    assert '"passed": weeks_unemployed_gate.passed' in source
    assert '"failures": list(weeks_unemployed_gate.failures)' in source
    assert '"details": dict(weeks_unemployed_gate.details)' in source


def test_main_summary_records_salt_refund_income_gate() -> None:
    builder = _load_support_builder_module()
    source = Path(builder.__file__).read_text(encoding="utf-8")

    assert '"salt_refund_income_signal": {' in source
    assert '"passed": salt_refund_income_gate.passed' in source
    assert '"failures": list(salt_refund_income_gate.failures)' in source
    assert '"details": dict(salt_refund_income_gate.details)' in source


def test_main_summary_records_energy_subsidy_gate() -> None:
    builder = _load_support_builder_module()
    source = Path(builder.__file__).read_text(encoding="utf-8")

    assert '"energy_subsidy_signal": {' in source
    assert '"passed": energy_subsidy_gate.passed' in source
    assert '"failures": list(energy_subsidy_gate.failures)' in source
    assert '"details": dict(energy_subsidy_gate.details)' in source


def test_main_summary_records_prior_year_income_gate() -> None:
    builder = _load_support_builder_module()
    source = Path(builder.__file__).read_text(encoding="utf-8")

    assert '"prior_year_income_signal": {' in source
    assert '"passed": prior_year_income_gate.passed' in source
    assert '"failures": list(prior_year_income_gate.failures)' in source
    assert '"details": dict(prior_year_income_gate.details)' in source
    assert '"prior_year_income_source_reconciliation": {' in source
    assert '"passed": prior_year_income_reconciliation_gate.passed' in source


def test_stage_cli_round_trips_the_locked_run_config(tmp_path: Path) -> None:
    """Child-stage argv reconstruction preserves the locked run identity.

    ``--stage all`` locks ``_stage_run_config(parent_args)`` into the
    checkpoint context, then spawns each stage child with
    ``_stage_cli_args``-reconstructed argv; the child recomputes the config
    and refuses on any difference. base-r4 died in six seconds because a
    newly added input (``--asec-education-source``) entered the run config
    without entering the reconstruction. This round-trip pins the whole
    class: every parsed input that the run config records must survive
    reconstruction bit for bit.
    """

    builder = _load_support_builder_module()
    puf = tmp_path / "puf.h5"
    puf.write_bytes(b"puf")
    source_puf = tmp_path / "puf_2015.csv"
    source_puf.write_bytes(b"source puf")
    sidecar = tmp_path / "asecpub24csv.zip"
    sidecar.write_bytes(b"zip")
    argv = [
        "--asec-h5",
        f"2023={tmp_path / 'census_cps_2023.h5'}",
        "--asec-h5",
        f"2024={tmp_path / 'census_cps_2024.h5'}",
        "--puf-h5",
        str(puf),
        "--puf-source-year-csv",
        str(source_puf),
        "--asec-education-source",
        f"2023={sidecar}",
        "--target-year",
        "2024",
        "--out",
        str(tmp_path / "out"),
        "--seed",
        "0",
        "--stage",
        "all",
        "--checkpoint-dir",
        str(tmp_path / "ck"),
        "--without-block-ladder",
    ]
    parent = builder._parse_args(argv)
    child_argv = builder._stage_cli_args(parent, "source_construction")
    child = builder._parse_args(child_argv)

    parent_config = builder._stage_run_config(parent)
    child_config = builder._stage_run_config(child)
    assert child_config == parent_config


@pytest.mark.parametrize("pooled", [True, False])
def test_weeks_source_only_for_2022_rows(monkeypatch, tmp_path, pooled):
    builder = _load_support_builder_module()
    args = _raw_stage_args(builder, tmp_path)
    args.asec_2023_weeks_unemployed_source = None
    args.asec_h5 = ["2023=a", "2024=b", "2025=c"] if pooled else None
    frame = _with_person_column(
        _raw_asec_frame(), "source_year", np.array([2023, 2024, 2025])
    )
    monkeypatch.setattr(builder, "_load_base_frame_from_args", lambda _: (frame, {}))
    monkeypatch.setattr(
        builder,
        "fetch_asec_2023_weeks_unemployed_source",
        lambda: pytest.fail("unused weeks archive fetched"),
    )
    _, metadata = builder._source_construction_stage(args)
    assert metadata["weeks_unemployed_source_path"] is None
    assert builder._weeks_path(args, frame, metadata) is None
    assert builder._weeks_record(None, None) is None
    metadata["weeks_unemployed_source_path"] = "stale.zip"
    with pytest.raises(ValueError, match="Checkpoint weeks source"):
        builder._weeks_path(args, frame, metadata)
    args.asec_2023_weeks_unemployed_source = tmp_path / "unused.zip"
    with pytest.raises(ValueError, match="requires 2022 rows"):
        builder._source_construction_stage(args)
    if pooled:
        with pytest.raises(ValueError, match="disagree"):
            builder._weeks_path(args, _raw_asec_frame())


def test_resume_2022_weeks_path_and_receipt(monkeypatch, tmp_path):
    builder = _load_support_builder_module()
    args = _raw_stage_args(builder, tmp_path)
    frame = _raw_asec_frame()
    _patch_raw_stage_source_files(monkeypatch, builder)
    path = args.asec_2023_weeks_unemployed_source
    metadata = {"weeks_unemployed_source_path": str(path)}
    assert builder._weeks_path(args, frame, metadata) == path
    with pytest.raises(ValueError, match="Checkpoint weeks source"):
        builder._weeks_path(args, frame, {"weeks_unemployed_source_path": None})
    _, mappings = builder._asec_raw_source_mapping_frame(args, frame, weeks_path=path)
    weeks = mappings["LKWEEKS"]
    assert weeks["source_pins"] == [builder.asec_person_source_pin(2022)]
    assert weeks["audit"] == _weeks_source().attrs.get("source_audit", {})
    args.asec_h5 = None
    args.asec_2023_weeks_unemployed_source = None
    monkeypatch.setattr(
        builder, "fetch_asec_2023_weeks_unemployed_source", lambda: path
    )
    assert builder._weeks_path(args, frame) == path


def test_carried_weeks_mapping_pins_only_the_verified_years(monkeypatch, tmp_path):
    builder = _load_support_builder_module()
    args = _raw_stage_args(builder, tmp_path)
    years = [2023, 2024, 2025]
    args.asec_h5 = [f"{year}=sample.h5" for year in years]
    args.asec_education_source = [f"{year}={tmp_path}/{year}.csv" for year in years]
    args.asec_2023_weeks_unemployed_source = None
    frame = _raw_asec_frame().with_columns(
        "person", source_year=np.array(years), LKWEEKS=np.array([7, -1, 12])
    )
    for name, source in (
        ("load_asec_education_assistance_sources", _education_source()),
        ("load_asec_public_assistance_type_sources", _public_assistance_type_source()),
        ("load_asec_pension_sources", _pension_source()),
    ):
        monkeypatch.setattr(
            builder,
            name,
            lambda paths, *, income_years, data=source: data.assign(source_year=years),
        )

    def verify(person, paths):
        assert paths == {year: tmp_path / f"{year}.csv" for year in years}
        assert person["LKWEEKS"].tolist() == [7, -1, 12]
        return {"rows": 3, "income_years": years}

    monkeypatch.setattr(builder, "verify_carried_weeks", verify)
    raw, mapping = builder._asec_raw_source_mapping_frame(args, frame, weeks_path=None)
    assert mapping["LKWEEKS"]["source_pins"] == [
        builder.asec_person_source_pin(year) for year in years
    ]
    assert mapping["LKWEEKS"]["audit"]["income_years"] == years
    pd.testing.assert_series_equal(raw.person["LKWEEKS"], frame.person["LKWEEKS"])
