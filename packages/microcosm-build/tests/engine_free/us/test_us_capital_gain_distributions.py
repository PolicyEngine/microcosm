from __future__ import annotations

import hashlib
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.frame_checkpoint import (
    load_frame_checkpoint,
    write_frame_checkpoint,
)
from microcosm.build.source_manifest import SourceOperationSpec
from microcosm.build.source_runtime import (
    SourceRuntimeConfig,
    SourceRuntimeContext,
    SourceRuntimeError,
    run_source_stage,
)
from microcosm.build.us_runtime import US_SOURCE_MANIFEST
from microcosm.build.us_runtime.capital_gain_distributions import (
    load_capital_gain_distribution_shares,
    split_us_component_by_share_from_manifest,
)
from microcosm.build.us_runtime.source_runtime import us_source_operation_handlers
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    MassChangeRecord,
    WeightKind,
    Weights,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

_SOURCE_COLUMN = "long_term_capital_gains_before_response"
_EXCLUSIVE_COLUMN = "non_sch_d_capital_gains"
_OUTPUT_COLUMN = "schedule_d_capital_gain_distributions"


def _toy_tax_units() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tax_unit_id": [1, 2, 3, 4, 5],
            "tax_unit_weight": [100.0, 100.0, 100.0, 100.0, 100.0],
            "long_term_capital_gains_before_response": [
                10_000.0,
                0.0,
                -4_000.0,
                50_000.0,
                8_000.0,
            ],
            "non_sch_d_capital_gains": [0.0, 0.0, 0.0, 0.0, 3_000.0],
        }
    )


def _toy_us_frame() -> Frame:
    """Place the existing tax-unit fixture's inputs on PUF-style people."""

    toy = _toy_tax_units()
    tax_unit_ids = toy["tax_unit_id"].to_numpy(dtype="int64")
    person_tax_unit_ids = np.asarray([1, 1, 2, 3, 4, 5], dtype="int64")
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 7, dtype="int64"),
            "person_household_id": person_tax_unit_ids,
            "person_tax_unit_id": person_tax_unit_ids,
            "person_spm_unit_id": person_tax_unit_ids,
            "person_family_id": person_tax_unit_ids,
            "person_marital_unit_id": person_tax_unit_ids,
            # Split tax unit 1 across two people so the test exercises the
            # person -> tax-unit -> person seam: each holds their own gain's
            # part of the memo.
            _SOURCE_COLUMN: np.asarray(
                [6_000.0, 4_000.0, 0.0, -4_000.0, 50_000.0, 8_000.0]
            ),
            _EXCLUSIVE_COLUMN: np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 3_000.0]),
        }
    )
    tables = {"person": person}
    for entity in US_SCHEMA.group_entities:
        tables[entity] = pd.DataFrame({f"{entity}_id": tax_unit_ids})
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                toy["tax_unit_weight"].to_numpy(dtype=float),
                WeightKind.DESIGN,
            )
        },
        pd.Series(["puf_tax_detail"] * len(person), name="stratum"),
    )


def _load_support_builder_module():
    root = _TEST_PATHS.repository
    path = root / "tools" / "build_us_puf_support_base.py"
    spec = importlib.util.spec_from_file_location("build_us_puf_support_base", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _capital_gain_stage_args(builder, checkpoint_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        stage=builder.CAPITAL_GAIN_DISTRIBUTIONS_STAGE_NAME,
        checkpoint_dir=checkpoint_dir,
        seed=0,
        target_year=2024,
        out=checkpoint_dir / "out",
    )


def _prime_capital_gain_stage_predecessor(
    builder,
    checkpoint_dir: Path,
    frame: Frame,
):
    """Commit the exact outer-stage prefix ending at CG tail transfer."""

    runtime = builder.StageRuntime(
        checkpoint_dir,
        builder.OUTER_STAGE_PIPELINE,
        run_config={},
    )
    runtime.complete("source_construction", frame)
    runtime.complete("pre_clone_enrichment", frame)
    runtime.complete("clone_feature_extraction", frame)
    runtime.complete_without_frame("primary_qrf_chain")
    runtime.complete("qrf_finalization", frame)
    runtime.complete(builder.PUF_CAPITAL_GAINS_TAIL_STAGE_NAME, frame)
    return runtime


def _split_operation(**overrides) -> SourceOperationSpec:
    raw = {
        "kind": "split_component_by_share",
        "resource": "soca_capital_gain_distribution_shares",
        "share_field": "schedule_d_cgd_share_of_lt_net_gains",
        "source_column": "long_term_capital_gains_before_response",
        "output": "schedule_d_capital_gain_distributions",
        "exclusive_with": ["non_sch_d_capital_gains"],
    }
    raw.update(overrides)
    return SourceOperationSpec.from_mapping(raw)


def _context() -> SourceRuntimeContext:
    return SourceRuntimeContext(config=SourceRuntimeConfig(), tables={})


class TestSharesResource:
    def test_packaged_resource_rederives_its_own_anchor(self) -> None:
        shares = load_capital_gain_distribution_shares()
        share = shares.schedule_d_cgd_share_of_lt_net_gains
        anchor = shares.anchor
        residual = (
            anchor["soca_all_route_capital_gain_distributions_k"]
            - anchor["pub1304_direct_1040_route_k"]
        )
        assert np.isclose(residual, anchor["schedule_d_route_residual_k"])
        assert np.isclose(
            share,
            residual
            / (
                anchor["soca_long_term_total_net_gain_k"]
                - anchor["pub1304_direct_1040_route_k"]
            ),
            rtol=1e-6,
        )
        # TY2015: $68.1B Schedule-D route over $690.7B of Schedule-D LT
        # net gains — the split is a bit under ten percent.
        assert 0.09 < share < 0.11


class TestCapitalGainDistributionsStage:
    def test_manifest_stage_splits_the_schedule_d_route(self) -> None:
        stage = US_SOURCE_MANIFEST.stage_map()["capital_gain_distributions"]
        toy = _toy_tax_units()

        result = run_source_stage(
            stage,
            tables={"tax_unit": toy},
            operation_handlers=us_source_operation_handlers(),
            config=SourceRuntimeConfig(seed=0, target_year=2024),
        )

        share = (
            load_capital_gain_distribution_shares().schedule_d_cgd_share_of_lt_net_gains
        )
        out = result["schedule_d_capital_gain_distributions"]
        assert np.isclose(out.iloc[0], 10_000.0 * share)
        # Zero and negative long-term gains get nothing.
        assert out.iloc[1] == 0.0
        assert out.iloc[2] == 0.0
        assert np.isclose(out.iloc[3], 50_000.0 * share)
        # The two reporting routes are mutually exclusive on a real return.
        assert out.iloc[4] == 0.0
        # The source column is untouched and the split never exceeds it.
        pd.testing.assert_series_equal(
            result["long_term_capital_gains_before_response"],
            toy["long_term_capital_gains_before_response"],
        )
        assert (
            out
            <= result["long_term_capital_gains_before_response"].clip(lower=0.0) + 1e-9
        ).all()
        # National reconstruction: the split is exactly proportional.
        eligible_lt = toy.loc[
            (toy["long_term_capital_gains_before_response"] > 0)
            & ~(toy["non_sch_d_capital_gains"] > 0),
            "long_term_capital_gains_before_response",
        ].sum()
        assert np.isclose(out.sum(), share * eligible_lt)

    def test_base_outer_stage_records_and_materializes_the_declared_split(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        builder = _load_support_builder_module()
        frame = _toy_us_frame()
        args = _capital_gain_stage_args(builder, tmp_path)
        runtime = _prime_capital_gain_stage_predecessor(builder, tmp_path, frame)
        monkeypatch.setattr(builder, "_stage_run_config", lambda _args: {})
        monkeypatch.setattr(
            builder,
            "profile_stage",
            lambda *_args, **_kwargs: nullcontext(),
        )

        builder._run_outer_stage(args)

        completed = runtime.load(builder.CAPITAL_GAIN_DISTRIBUTIONS_STAGE_NAME)
        actual_frame = completed.frame
        # The base-builder grain adapter must preserve both PUF-produced person
        # inputs exactly; only the new memo output is added.
        pd.testing.assert_series_equal(
            actual_frame.person[_SOURCE_COLUMN],
            frame.person[_SOURCE_COLUMN],
        )
        pd.testing.assert_series_equal(
            actual_frame.person[_EXCLUSIVE_COLUMN],
            frame.person[_EXCLUSIVE_COLUMN],
        )
        assert _OUTPUT_COLUMN in actual_frame.person
        assert _OUTPUT_COLUMN not in actual_frame.table("tax_unit")

        toy = _toy_tax_units()
        expected = run_source_stage(
            US_SOURCE_MANIFEST.stage_map()["capital_gain_distributions"],
            tables={"tax_unit": toy},
            operation_handlers=us_source_operation_handlers(),
            config=SourceRuntimeConfig(seed=0, target_year=2024),
        )
        actual_tax_units = actual_frame.place(
            _OUTPUT_COLUMN,
            "tax_unit",
            how="sum",
        ).table("tax_unit")
        np.testing.assert_allclose(
            actual_tax_units[_OUTPUT_COLUMN].to_numpy(),
            expected[_OUTPUT_COLUMN].to_numpy(),
        )

        # Each person holds the memo of their own gain, so tax unit 1 splits
        # 60 to 40 (microcosm#2105). The unit with a loss and the unit with
        # gains reported outside Schedule D have no memo.
        share = (
            load_capital_gain_distribution_shares().schedule_d_cgd_share_of_lt_net_gains
        )
        np.testing.assert_allclose(
            actual_frame.person[_OUTPUT_COLUMN].to_numpy(),
            share * np.asarray([6_000.0, 4_000.0, 0.0, 0.0, 50_000.0, 0.0]),
        )

        context = json.loads(
            (tmp_path / "stage_run_context.json").read_text(encoding="utf-8")
        )
        pipeline_names = [entry["name"] for entry in context["pipeline"]["stages"]]
        stage_index = pipeline_names.index(
            builder.CAPITAL_GAIN_DISTRIBUTIONS_STAGE_NAME
        )
        assert pipeline_names[stage_index - 1 : stage_index + 2] == [
            builder.PUF_CAPITAL_GAINS_TAIL_STAGE_NAME,
            builder.CAPITAL_GAIN_DISTRIBUTIONS_STAGE_NAME,
            "qbi_reconciliation",
        ]
        assert context["completed"] == pipeline_names[: stage_index + 1]
        stage_record = context["stage_records"][stage_index]
        assert stage_record["stage"] == builder.CAPITAL_GAIN_DISTRIBUTIONS_STAGE_NAME
        assert (
            stage_record["checkpoint_stage"]
            == builder.CAPITAL_GAIN_DISTRIBUTIONS_STAGE_NAME
        )
        assert stage_record["checkpoint_filename"] == (
            f"{stage_index:03d}_{builder.CAPITAL_GAIN_DISTRIBUTIONS_STAGE_NAME}"
            ".frame.h5"
        )
        assert stage_record["wrote_frame"] is True

    def test_base_outer_stage_fails_loudly_when_predecessor_has_output(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        builder = _load_support_builder_module()
        args = _capital_gain_stage_args(builder, tmp_path)
        populated, _metadata = builder._capital_gain_distributions_stage(
            args,
            _toy_us_frame(),
        )
        runtime = _prime_capital_gain_stage_predecessor(
            builder,
            tmp_path,
            populated,
        )
        monkeypatch.setattr(builder, "_stage_run_config", lambda _args: {})
        monkeypatch.setattr(
            builder,
            "profile_stage",
            lambda *_args, **_kwargs: nullcontext(),
        )

        with pytest.raises(SourceRuntimeError, match="already exists"):
            builder._run_outer_stage(args)

        # This is an uncompleted CGD stage whose predecessor already carries
        # the output, not a normal resume of an already-committed stage.
        assert (
            runtime.context.completed[-1] == builder.PUF_CAPITAL_GAINS_TAIL_STAGE_NAME
        )
        assert builder.CAPITAL_GAIN_DISTRIBUTIONS_STAGE_NAME not in (
            runtime.context.completed
        )
        context = json.loads(
            (tmp_path / "stage_run_context.json").read_text(encoding="utf-8")
        )
        assert all(
            record["stage"] != builder.CAPITAL_GAIN_DISTRIBUTIONS_STAGE_NAME
            for record in context["stage_records"]
        )

    def test_split_requires_a_frame(self) -> None:
        with pytest.raises(SourceRuntimeError, match="must follow read_table"):
            split_us_component_by_share_from_manifest(
                None, _split_operation(), _context()
            )

    def test_split_rejects_unknown_parameters(self) -> None:
        with pytest.raises(SourceRuntimeError, match="unexpected parameter"):
            split_us_component_by_share_from_manifest(
                _toy_tax_units(), _split_operation(bogus=1), _context()
            )

    def test_split_rejects_unknown_resource_and_share_field(self) -> None:
        with pytest.raises(SourceRuntimeError, match="knows only"):
            split_us_component_by_share_from_manifest(
                _toy_tax_units(),
                _split_operation(resource="somewhere_else"),
                _context(),
            )
        with pytest.raises(SourceRuntimeError, match="share_field"):
            split_us_component_by_share_from_manifest(
                _toy_tax_units(),
                _split_operation(share_field="not_a_field"),
                _context(),
            )

    def test_split_refuses_to_overwrite_an_existing_output(self) -> None:
        frame = _toy_tax_units()
        frame["schedule_d_capital_gain_distributions"] = 1.0
        with pytest.raises(SourceRuntimeError, match="already exists"):
            split_us_component_by_share_from_manifest(
                frame, _split_operation(), _context()
            )

    def test_split_requires_source_and_exclusive_columns(self) -> None:
        missing_source = _toy_tax_units().drop(
            columns=["long_term_capital_gains_before_response"]
        )
        with pytest.raises(SourceRuntimeError, match="source column"):
            split_us_component_by_share_from_manifest(
                missing_source, _split_operation(), _context()
            )
        missing_exclusive = _toy_tax_units().drop(columns=["non_sch_d_capital_gains"])
        with pytest.raises(SourceRuntimeError, match="exclusive_with"):
            split_us_component_by_share_from_manifest(
                missing_exclusive, _split_operation(), _context()
            )

    def test_split_handler_is_registered(self) -> None:
        handlers = us_source_operation_handlers()
        assert (
            handlers["split_component_by_share"]
            is split_us_component_by_share_from_manifest
        )


# SHA-256 of what a checkpoint of the base step's output on
# `_toy_us_frame_with_receipts()` holds once read back
# (`_decoded_checkpoint_sha256`), recorded with the step that splits a unit's
# memo by each person's own gain (microcosm#2105). A change that only rewrites
# how the step builds its result has to reproduce it.
_STEP_OUTPUT_CHECKPOINT_SHA256 = (
    "11f27397a9a34a0b1419d87c1e58a9ff1481a5d1be35507c3e46f01b9f653629"
)


def _toy_us_frame_with_receipts() -> Frame:
    """The toy frame with a mass-log entry and stage metadata to carry."""

    frame = _toy_us_frame()
    return Frame(
        {entity: frame.table(entity) for entity in frame.entities},
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=(
            MassChangeRecord(
                entity="household",
                old_total=400.0,
                new_total=500.0,
                declared_factor=1.25,
                reason="fixture resampling before the capital gain step",
            ),
        ),
        metadata={"fixture_receipt": {"step": "capital_gains_tail_transfer"}},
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


def test_base_step_shares_its_input_columns_and_carries_metadata(
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    frame = _toy_us_frame_with_receipts()

    result, _metadata = builder._capital_gain_distributions_stage(
        _capital_gain_stage_args(builder, tmp_path), frame
    )

    # The step adds one person column and copies no table: every column the
    # input carried is the input's own memory.
    assert {
        entity: _columns_in_other_memory(result.table(entity), frame.table(entity))
        for entity in frame.entities
    } == {entity: [] for entity in frame.entities}
    assert set(result.person.columns) == {*frame.person.columns, _OUTPUT_COLUMN}
    assert result.mass_log == frame.mass_log
    assert result.metadata == frame.metadata


def test_base_step_hands_the_split_a_shallow_copy_of_the_tax_unit_table(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    frame = _toy_us_frame_with_receipts()
    input_tax_unit_columns = list(frame.table("tax_unit").columns)
    handed_tables: dict[str, pd.DataFrame] = {}
    split_runner = builder.run_source_stage

    def record_tables(stage, *, tables, **options):
        handed_tables.update(tables)
        return split_runner(stage, tables=tables, **options)

    monkeypatch.setattr(builder, "run_source_stage", record_tables)

    builder._capital_gain_distributions_stage(
        _capital_gain_stage_args(builder, tmp_path), frame
    )

    handed = handed_tables["tax_unit"]
    assert np.shares_memory(
        handed["tax_unit_id"].to_numpy(),
        frame.table("tax_unit")["tax_unit_id"].to_numpy(),
    )
    # The weight column the step adds stays on the copy it hands over.
    assert len(handed.columns) > len(input_tax_unit_columns)
    assert list(frame.table("tax_unit").columns) == input_tax_unit_columns


def test_base_step_puts_the_memo_on_the_person_with_the_gain(
    tmp_path: Path,
) -> None:
    builder = _load_support_builder_module()
    frame = _toy_us_frame()
    # Tax unit 1's first person has a loss, and the second has the gain.
    gains = np.asarray([-2_000.0, 12_000.0, 0.0, -4_000.0, 50_000.0, 8_000.0])

    result, _metadata = builder._capital_gain_distributions_stage(
        _capital_gain_stage_args(builder, tmp_path),
        frame.with_columns("person", **{_SOURCE_COLUMN: gains}),
    )

    share = load_capital_gain_distribution_shares().schedule_d_cgd_share_of_lt_net_gains
    memo = result.person[_OUTPUT_COLUMN].to_numpy()
    # The unit's net gain is 10,000, as in the toy frame.
    np.testing.assert_allclose(
        memo, share * np.asarray([0.0, 10_000.0, 0.0, 0.0, 50_000.0, 0.0])
    )
    # The memo is part of its holder's own gain.
    assert (memo <= np.clip(gains, 0.0, None)).all()


def test_base_step_checkpoint_holds_the_recorded_data(tmp_path: Path) -> None:
    builder = _load_support_builder_module()

    result, _metadata = builder._capital_gain_distributions_stage(
        _capital_gain_stage_args(builder, tmp_path), _toy_us_frame_with_receipts()
    )

    assert (
        _decoded_checkpoint_sha256(
            result, tmp_path / "capital_gain_distributions.frame.h5"
        )
        == _STEP_OUTPUT_CHECKPOINT_SHA256
    )
