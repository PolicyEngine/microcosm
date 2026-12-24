"""Tests split from packages/microcosm-build/tests/test_us_release_head_to_head_scorer.py."""

# ruff: noqa: F403, F405
import ast
import gc
import hashlib
import json
import multiprocessing
import re
import signal
import sys
import time
import weakref
from functools import cache

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime import with_us_esi_premium_inputs
from microcosm.build.us_runtime.household_batch_files import (
    HouseholdBatchFileError,
    HouseholdBatchFiles,
)
from microcosm.build.worker_pool import (
    WorkerPool,
    WorkerPoolError,
    WorkerPoolUnitError,
)
from test_support.microcosm_build.us_release_head_to_head_scorer import *


def test_scorecard_code_citations_resolve() -> None:
    @cache
    def definitions(path):
        tree = ast.parse((_TEST_PATHS.repository / path).read_text(), filename=path)
        names = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                names.add(node.name)
            elif isinstance(node, ast.ClassDef):
                names.update(
                    f"{node.name}.{method.name}"
                    for method in node.body
                    if isinstance(method, ast.FunctionDef)
                )
            elif isinstance(node, ast.Assign):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
        return names

    module = _load_head_to_head_module()
    for key, citations in module._CODE_CITATIONS.items():
        for citation in citations.split("; "):
            path, name = citation.split("::")
            assert name in definitions(path), f"{key} cites missing {citation}"


def test_head_to_head_signature_has_one_target_membership_switch() -> None:
    """``leave_out_employer_premium_target``, which the tool refuses unless the
    incumbent lacks the target's columns (microcosm#2345)."""
    module = _load_head_to_head_module()

    assert set(inspect.signature(module.score_head_to_head).parameters) == {
        "incumbent",
        "candidate",
        "ledger_facts",
        "age_targets",
        "soi_population",
        "allow_unaged_dollar_targets",
        "congressional_district_vintage_crosswalk",
        "leave_out_employer_premium_target",
        "maximum_microsim_batch_size",
        "workers",
        "worker_max_slices",
        "worker_memory_cap_bytes",
        "slice_batch_parent",
        "candidate_manifest_sha256",
        "candidate_worker_identity_attestation",
    }


def test_the_command_reaches_every_option_of_the_scoring_function(
    monkeypatch, tmp_path
) -> None:
    """US certification runs this command in a process of its own, pooled or
    not, so its 20 GiB check reads only that process's peak; each option of
    ``score_head_to_head`` must therefore be one the command passes on."""

    module = _load_head_to_head_module()
    parameters = set(inspect.signature(module.score_head_to_head).parameters)
    calls: list[dict] = []
    payload = {
        "artifacts": {
            "incumbent": {"identity": {"sha256": "0" * 64}},
            "candidate": None,
        }
    }

    def score(**options):
        calls.append(options)
        return payload

    monkeypatch.setattr(module, "score_head_to_head", score)
    monkeypatch.setattr(
        module,
        "write_scorecard",
        lambda payload, prefix: (
            prefix.with_suffix(".json"),
            prefix.with_suffix(".md"),
        ),
    )
    required = [
        "--incumbent",
        str(tmp_path / "incumbent.h5"),
        "--ledger-facts",
        str(tmp_path / "facts.jsonl"),
        "--out-prefix",
        str(tmp_path / "scorecard"),
    ]
    pool = [
        "--workers",
        "3",
        "--worker-max-slices",
        "10",
        "--worker-memory-cap-bytes",
        str(6 * 2**30),
        "--slice-batch-parent",
        str(tmp_path / "post_export_batches"),
    ]

    assert module.main(required + pool) == 0

    (options,) = calls
    assert set(options) == parameters
    assert {
        name: options[name]
        for name in (
            "workers",
            "worker_max_slices",
            "worker_memory_cap_bytes",
            "slice_batch_parent",
        )
    } == {
        "workers": 3,
        "worker_max_slices": 10,
        "worker_memory_cap_bytes": 6 * 2**30,
        "slice_batch_parent": tmp_path / "post_export_batches",
    }
    with pytest.raises(SystemExit):
        module._parse_args(required + ["--worker-memory-cap-bytes", "0"])


def test_each_slice_worker_runs_under_the_memory_cap_it_is_given(
    monkeypatch,
) -> None:
    """US certification scores on its own pool settings, so the cap it plans
    for each post-export worker reaches the scoring tool's pool too."""

    from test_support.microcosm_build.us_release_head_to_head_worker_death import (
        OneHouseholdFrame,
    )

    module = _load_head_to_head_module()
    chosen: list[object] = []

    class _PoolStartedError(Exception):
        pass

    def record_settings(settings, **pool_options):
        chosen.append(settings)
        raise _PoolStartedError

    monkeypatch.setattr(module, "WorkerPool", record_settings)
    with pytest.raises(_PoolStartedError):
        next(
            module._score_chunks_parallel(
                OneHouseholdFrame(),
                (SimpleNamespace(measure="first"),),
                loss_weights=(1.0,),
                artifact_name="fixture",
                maximum_microsim_batch_size=None,
                workers=3,
                worker_max_slices=4,
                worker_memory_cap_bytes=6 * 2**30,
            )
        )

    [settings] = chosen
    assert (
        settings.workers,
        settings.max_units_per_worker,
        settings.memory_cap_bytes,
    ) == (3, 4, 6 * 2**30)


def test_each_slice_worker_reuses_this_processs_engine_lock_check(
    monkeypatch,
) -> None:
    """A worker that checked policyengine-us's lock file itself would build
    two tax-benefit systems as it starts, and the engine keeps their variable
    modules for the worker's life; the post-export workers are handed the
    parent's check instead (``_post_export_worker_settings``), and so are the
    scoring tool's (microcosm#1889)."""

    from test_support.microcosm_build.us_release_head_to_head_worker_death import (
        OneHouseholdFrame,
    )

    module = _load_head_to_head_module()
    lock_check_record = {"MICROCOSM_FIXTURE_LOCK_CHECK": "passed"}

    class _PoolStartedError(Exception):
        pass

    for parent_record, expected_environment in (
        (lock_check_record, lock_check_record),
        # No attested check ran here: each worker checks the lock file itself.
        ({}, None),
    ):
        chosen: list[object] = []

        def record_settings(settings, chosen=chosen, **pool_options):
            chosen.append(settings)
            raise _PoolStartedError

        def parent_lock_check(record=parent_record) -> dict[str, str]:
            return dict(record)

        monkeypatch.setattr(module, "WorkerPool", record_settings)
        monkeypatch.setattr(
            module, "us_engine_abi_lock_check_environment", parent_lock_check
        )
        with pytest.raises(_PoolStartedError):
            next(
                module._score_chunks_parallel(
                    OneHouseholdFrame(),
                    (SimpleNamespace(measure="first"),),
                    loss_weights=(1.0,),
                    artifact_name="fixture",
                    maximum_microsim_batch_size=None,
                    workers=2,
                )
            )

        [settings] = chosen
        assert settings.worker_environment == expected_environment


def test_the_memory_check_reads_this_processs_own_peak_where_linux_reports_it(
    monkeypatch, tmp_path
) -> None:
    """On Linux a child started with vfork or posix_spawn, as Python's
    subprocess normally starts one there, receives its parent's peak in
    ``ru_maxrss`` when it starts its program, so certification's serial
    scoring process would begin at certification's own peak. ``VmHWM`` is the
    process's own peak since then (microcosm#1889)."""

    module = _load_head_to_head_module()
    status = tmp_path / "status"
    status.write_text(
        "Name:\tpython\nVmPeak:\t99999999 kB\nVmHWM:\t 1048576 kB\nVmRSS:\t 524288 kB\n"
    )
    monkeypatch.setattr(module, "_PROCESS_STATUS_FILE", status)
    inherited_peak = 64 * 2**30

    def inherited_rusage(who):
        return SimpleNamespace(ru_maxrss=inherited_peak)

    monkeypatch.setattr(module.resource, "getrusage", inherited_rusage)

    assert module._peak_rss_bytes() == 2**30
    module._assert_rss_below_limit("fixture")

    status.write_text("VmHWM:\t20971520 kB\n")
    with pytest.raises(MemoryError, match="reached the 20 GiB scoring limit"):
        module._assert_rss_below_limit("fixture")


def test_the_memory_check_reads_ru_maxrss_where_there_is_no_process_status(
    monkeypatch, tmp_path
) -> None:
    """macOS has no /proc and starts a new process's ``ru_maxrss`` near zero."""

    module = _load_head_to_head_module()
    monkeypatch.setattr(module, "_PROCESS_STATUS_FILE", tmp_path / "missing")

    def lifetime_rusage(who):
        return SimpleNamespace(ru_maxrss=4096)

    monkeypatch.setattr(module.resource, "getrusage", lifetime_rusage)

    # Darwin reports bytes; Linux and the other supported hosts report KiB.
    assert module._peak_rss_bytes() == (
        4096 if sys.platform == "darwin" else 4096 * 1024
    )


def test_a_chunk_holds_the_targets_of_at_most_one_reform(monkeypatch) -> None:
    """Materializing a chunk builds one reformed tax-benefit system for each
    tax-expenditure reform among its targets, about 0.45 GB each that the
    engine keeps registered until the slice is scored, so one chunk holding
    all 11 would not fit a worker's 6 GiB (microcosm#1889). A chunk still ends
    at ``MATERIALIZE_SCORE_CHUNK_SPECS`` targets."""

    module = _load_head_to_head_module()
    monkeypatch.setattr(module, "MATERIALIZE_SCORE_CHUNK_SPECS", 3)
    first, second, third = (
        reform.measure for reform in module.release.US_JCT_TAX_EXPENDITURE_REFORMS[:3]
    )

    def specs_measuring(*measures):
        return tuple(SimpleNamespace(measure=measure) for measure in measures)

    assert module._spec_chunk_ranges(
        specs_measuring("a", "b", first, first, "c", second, third, "d", "e", "f", "g")
    ) == ((0, 3), (3, 5), (5, 6), (6, 9), (9, 11))
    # Without a reform, chunks are the fixed-size ones.
    assert module._spec_chunk_ranges(specs_measuring(*"abcdefg")) == (
        (0, 3),
        (3, 6),
        (6, 7),
    )
    assert module._spec_chunk_ranges(()) == ((0, 0),)


def test_each_reform_is_scored_in_a_chunk_of_its_own_on_both_paths(
    monkeypatch,
) -> None:
    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)
    # The fixture's two targets stand for two reforms.
    monkeypatch.setattr(
        module.release,
        "US_JCT_TAX_EXPENDITURE_REFORMS",
        (SimpleNamespace(measure="m_income"), SimpleNamespace(measure="n_flagged")),
    )
    materialized_measures: list[list[str]] = []
    materialize = module.release._materialize_target_frame_and_rows

    def record_materialize(frame, specs, **options):
        materialized_measures.append([spec.measure for spec in specs])
        return materialize(frame, specs, **options)

    monkeypatch.setattr(
        module.release, "_materialize_target_frame_and_rows", record_materialize
    )
    monkeypatch.setattr(module, "WorkerPool", _in_process_pool())
    artifact = _three_household_fixture_artifact(
        module, sha256="a" * 64, measure_values=(100.0, 300.0)
    )
    monkeypatch.setattr(module, "load_artifact", lambda path, **_: artifact)
    monkeypatch.setattr(
        module, "compile_yardstick", lambda **_: _fixture_yardstick(module)
    )

    weighted_losses = []
    for workers in (1, 2):
        materialized_measures.clear()
        scorecard = module.score_head_to_head(
            incumbent=artifact.h5_path,
            candidate=None,
            ledger_facts=Path("/fixture/facts.jsonl"),
            congressional_district_vintage_crosswalk=Path("/fixture/crosswalk.parquet"),
            maximum_microsim_batch_size=2,
            workers=workers,
        )
        incumbent = scorecard["artifacts"]["incumbent"]
        chunking = incumbent["normalization_receipts"]["materialize_score_chunking"]
        assert [chunk["spec_range"] for chunk in chunking["chunks"]] == [
            [0, 1],
            [1, 2],
        ], workers
        assert chunking["chunk_count"] == 2, workers
        # Each chunk over the slices [1, 2] and [3].
        assert materialized_measures == [
            ["m_income"],
            ["m_income"],
            ["n_flagged"],
            ["n_flagged"],
        ], workers
        weighted_losses.append(incumbent["fiscal"]["weighted_loss"])
    assert weighted_losses[0] == weighted_losses[1]


def test_the_slice_files_are_removed_when_scoring_fails_or_stops_early(
    monkeypatch, tmp_path
) -> None:
    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)
    monkeypatch.setattr(module, "MATERIALIZE_SCORE_CHUNK_SPECS", 1)
    monkeypatch.setattr(module, "WorkerPool", _in_process_pool())
    frame = _three_household_fixture_artifact(
        module, sha256="a" * 64, measure_values=(100.0, 300.0)
    ).frame
    yardstick = _fixture_yardstick(module)
    slice_parent = tmp_path / "slices"

    def scored_chunks():
        return module._score_chunks_parallel(
            frame,
            yardstick.registry.specs,
            loss_weights=yardstick.loss_weights,
            artifact_name="fixture",
            maximum_microsim_batch_size=2,
            workers=2,
            slice_batch_parent=slice_parent,
        )

    # The caller reads the first chunk and closes the rest.
    chunks = scored_chunks()
    next(chunks)
    assert len(list(slice_parent.glob("post-export-batches-*"))) == 1
    chunks.close()
    assert not slice_parent.exists()

    # A slice whose scoring fails.
    monkeypatch.setattr(
        module.release,
        "_materialize_target_frame_and_rows",
        _failing_fixture_materialize,
    )
    with pytest.raises(RuntimeError, match="fixture materialization failed"):
        list(scored_chunks())
    assert not slice_parent.exists()


class _TrackedFrame(Frame):
    """A frame a test can hold a weak reference to; ``Frame`` has slots."""


def test_the_parent_holds_no_build_frame_while_its_workers_score(monkeypatch) -> None:
    """US certification plans 6 GiB for the certifying process while workers
    score, so it keeps no national build's frame once the workers can read
    the build's slices from their files (microcosm#1889)."""

    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)
    frame_references: list[weakref.ref] = []
    frame_alive_as_workers_start: list[bool] = []

    def load_tracked_artifact(path, **_):
        fixture = _three_household_fixture_artifact(
            module, sha256="a" * 64, measure_values=(100.0, 300.0)
        )
        tracked = _TrackedFrame(
            {entity: fixture.frame.table(entity) for entity in fixture.frame.entities},
            US_SCHEMA,
            {"household": fixture.frame.weights_for("household")},
        )
        frame_references.append(weakref.ref(tracked))
        return replace(fixture, frame=tracked)

    class CheckingPool(_in_process_pool()):
        def __init__(self, *arguments, **options) -> None:
            gc.collect()
            frame_alive_as_workers_start.append(frame_references[-1]() is not None)
            super().__init__(*arguments, **options)

    monkeypatch.setattr(module, "WorkerPool", CheckingPool)
    monkeypatch.setattr(module, "load_artifact", load_tracked_artifact)
    monkeypatch.setattr(
        module, "compile_yardstick", lambda **_: _fixture_yardstick(module)
    )

    scorecard = module.score_head_to_head(
        incumbent=Path("/fixture/incumbent.h5"),
        candidate=None,
        ledger_facts=Path("/fixture/facts.jsonl"),
        congressional_district_vintage_crosswalk=Path("/fixture/crosswalk.parquet"),
        maximum_microsim_batch_size=2,
        workers=2,
    )

    assert frame_alive_as_workers_start == [False]
    # What the payload reads from the build was read before it was released.
    incumbent = scorecard["artifacts"]["incumbent"]
    assert incumbent["identity"]["sha256"] == "a" * 64
    assert incumbent["fiscal"]["household_count"] == 3


def _slice_files(module, directory: Path, frames) -> tuple[tuple[str, str], ...]:
    """The paths and digests of ``frames`` written as the scoring tool writes
    its household slices."""
    return HouseholdBatchFiles(
        directory,
        frames,
        label=module._SLICE_FILE_LABEL,
        writer=module._SLICE_FILE_WRITER,
    ).files


def test_a_changed_slice_file_is_refused_naming_the_scoring_tool(tmp_path) -> None:
    module = _load_head_to_head_module()
    frame = _three_household_fixture_artifact(
        module, sha256="a" * 64, measure_values=(100.0, 300.0)
    ).frame
    [(slice_path, sha256)] = _slice_files(module, tmp_path, [frame])
    Path(slice_path).write_bytes(b"changed")
    state = module._initialize_slice_worker(
        [(slice_path, sha256)], (), np.array([]), "fixture", ((0, 0),), None
    )

    with pytest.raises(HouseholdBatchFileError) as refused:
        state.slices[0]

    assert str(refused.value) == (
        f"Head-to-head batch file {slice_path} has SHA-256 "
        f"{hashlib.sha256(b'changed').hexdigest()}, not the {sha256} the scoring "
        "tool wrote; the batch is refused."
    )


def _in_process_pool(start_up_arguments: list[tuple] | None = None) -> type:
    """The shared worker pool's interface, running each unit in this process,
    so a test sees what a worker is given when it starts and for each unit.
    Each pool's start-up arguments are added to ``start_up_arguments``."""

    class InProcessPool:
        def __init__(
            self, settings, *, initializer, initargs, unit_function, describe_unit
        ) -> None:
            if start_up_arguments is not None:
                start_up_arguments.append(initargs)
            self.state = initializer(*initargs)
            self.unit_function = unit_function

        def __enter__(self):
            return self

        def __exit__(self, *exception) -> bool:
            return False

        def map(self, units):
            return (self.unit_function(self.state, unit) for unit in list(units))

        def report(self):
            return SimpleNamespace(failed_attempts=())

    return InProcessPool


def test_the_memory_cap_and_slice_directory_reach_each_builds_scoring(
    monkeypatch, tmp_path
) -> None:
    module = _load_head_to_head_module()
    scored: list[dict] = []
    monkeypatch.setattr(module, "load_artifact", lambda path, **_: SimpleNamespace())
    monkeypatch.setattr(
        module,
        "compile_yardstick",
        lambda **_kwargs: SimpleNamespace(identity={}, loss_basis={}),
    )

    def score(**options):
        scored.append(options)
        return {"name": options["artifact_name"]}, (("fixture",),)

    monkeypatch.setattr(module, "score_loaded_artifact", score)
    monkeypatch.setattr(module, "_assert_identical_scored_contracts", lambda _: None)
    monkeypatch.setattr(module, "_comparison_payload", lambda *_: {})
    monkeypatch.setattr(module, "_canonical_battery_contract", lambda: {})
    monkeypatch.setattr(module, "_assert_rss_below_limit", lambda _: None)

    module.score_head_to_head(
        incumbent=tmp_path / "incumbent.h5",
        candidate=tmp_path / "candidate.h5",
        ledger_facts=tmp_path / "facts.jsonl",
        workers=2,
        worker_memory_cap_bytes=8 * 2**30,
        slice_batch_parent=tmp_path / "batches",
    )

    assert [
        (
            options["artifact_name"],
            options.get("worker_memory_cap_bytes"),
            options.get("slice_batch_parent"),
        )
        for options in scored
    ] == [
        ("incumbent", 8 * 2**30, tmp_path / "batches"),
        ("candidate", 8 * 2**30, tmp_path / "batches"),
    ]


def test_each_slice_worker_reads_only_its_own_households_from_a_checked_file(
    monkeypatch,
) -> None:
    """A worker holds one household slice at a time, never the whole build, so
    what it holds does not grow with the build under the per-worker memory
    cap US certification plans for its post-export workers (microcosm#1889).
    Each slice is read from a file the parent wrote and recorded the SHA-256
    of, and the files are removed once the build is scored."""

    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)
    monkeypatch.setattr(module, "MATERIALIZE_SCORE_CHUNK_SPECS", 1)
    frame = _three_household_fixture_artifact(
        module, sha256="a" * 64, measure_values=(100.0, 300.0)
    ).frame
    yardstick = _fixture_yardstick(module)
    specs = yardstick.registry.specs
    start_up_arguments: list[tuple] = []
    scored_households: list[list[int]] = []
    score_slice = module._score_household_slice

    def record_slice(slice_frame, chunk_specs, positions, **options):
        assert options["soi_population"] == "all-tax-units"
        scored_households.append(
            slice_frame.table("household")["household_id"].tolist()
        )
        return score_slice(slice_frame, chunk_specs, positions, **options)

    monkeypatch.setattr(module, "WorkerPool", _in_process_pool(start_up_arguments))
    monkeypatch.setattr(module, "_score_household_slice", record_slice)

    parallel = list(
        module._score_chunks_parallel(
            frame,
            specs,
            loss_weights=yardstick.loss_weights,
            artifact_name="fixture",
            maximum_microsim_batch_size=2,
            workers=2,
            worker_max_slices=2,
            worker_memory_cap_bytes=6 * 2**30,
            soi_population="all-tax-units",
        )
    )

    [arguments] = start_up_arguments
    assert not any(isinstance(argument, Frame) for argument in arguments)
    # Two chunks of one spec, each over the slices [1, 2] and [3].
    assert scored_households == [[1, 2], [3], [1, 2], [3]]
    slice_files = arguments[0]
    assert [Path(path).name for path, _ in slice_files] == [
        "batch-00000.pickle",
        "batch-00001.pickle",
    ]
    assert not any(Path(path).exists() for path, _ in slice_files)
    for chunk_index, chunk in enumerate(parallel):
        sequential = module._score_chunk_household_sliced(
            frame,
            specs[chunk_index : chunk_index + 1],
            chunk_loss_weights=yardstick.loss_weights[chunk_index : chunk_index + 1],
            artifact_name="fixture",
            chunk_label=f"chunk {chunk_index + 1}/2",
            soi_population="all-tax-units",
            maximum_microsim_batch_size=2,
        )
        for field in ("estimates", "targets", "scales"):
            assert np.array_equal(
                getattr(chunk, field).view(np.uint64),
                getattr(sequential, field).view(np.uint64),
            )
        for field in ("diagnostic_names", "scored_contract", "compilation"):
            assert getattr(chunk, field) == getattr(sequential, field)


def test_parallel_scoring_runs_on_the_shared_worker_pool() -> None:
    module = _load_head_to_head_module()

    assert module.WorkerPool is WorkerPool
    assert not hasattr(module, "ProcessPoolExecutor")
    # Worker replacement needs no interpreter check: the shared pool replaces
    # workers itself instead of through ProcessPoolExecutor.
    assert not hasattr(module, "_assert_worker_recycling_supported")


def _parallel_fixture(module, monkeypatch):
    # Use the production repair, including its changed household weights and
    # mass log. Sending the unrepaired artifact frame would fail comparison.
    mass_repair = module.release._with_base_population_mass_repair
    _patch_release_seams(module, monkeypatch)
    monkeypatch.setattr(
        module.release, "_with_base_population_mass_repair", mass_repair
    )
    monkeypatch.setattr(module, "MATERIALIZE_SCORE_CHUNK_SPECS", 1)
    monkeypatch.setattr(
        module, "_initialize_slice_worker", _initialize_fixture_slice_worker
    )
    artifacts = {
        Path("/fixture/incumbent.h5"): _three_household_fixture_artifact(
            module, sha256="a" * 64, measure_values=(100.0, 300.0)
        ),
        Path("/fixture/candidate.h5"): _three_household_fixture_artifact(
            module, sha256="b" * 64, measure_values=(200.0, 290.0)
        ),
    }
    monkeypatch.setattr(module, "load_artifact", lambda path, **kwargs: artifacts[path])
    monkeypatch.setattr(
        module, "compile_yardstick", lambda **kwargs: _fixture_yardstick(module)
    )
    return artifacts


def test_spawned_workers_score_identically_to_sequential_cli(
    monkeypatch, tmp_path
) -> None:
    module = _load_head_to_head_module()
    _parallel_fixture(module, monkeypatch)
    original_aggregate = module._fiscal_rows_and_aggregate
    estimate_vectors = []

    def capture_estimates(**kwargs):
        estimate_vectors.append(kwargs["estimates"].copy())
        return original_aggregate(**kwargs)

    monkeypatch.setattr(module, "_fiscal_rows_and_aggregate", capture_estimates)
    payloads = []
    markdown_bytes = []
    # Six tasks per artifact force a replacement even for two workers with K=2.
    # The single-worker recycling case also verifies K opts into spawn by itself.
    configurations = [(1, None), (3, None), (2, 1), (2, 2), (1, 2)]
    for workers, worker_max_slices in configurations:
        prefix = tmp_path / f"workers-{workers}-max-slices-{worker_max_slices}"
        worker_log_dir = tmp_path / f"{prefix.name}-slice-logs"
        worker_log_dir.mkdir()
        monkeypatch.setenv("MICROCOSM_TEST_H2H_SLICE_LOG_DIR", str(worker_log_dir))
        start = time.perf_counter()
        recycling_args = (
            ["--worker-max-slices", str(worker_max_slices)]
            if worker_max_slices is not None
            else []
        )
        assert (
            module.main(
                [
                    "--incumbent",
                    "/fixture/incumbent.h5",
                    "--candidate",
                    "/fixture/candidate.h5",
                    "--ledger-facts",
                    "/fixture/facts.jsonl",
                    "--congressional-district-vintage-crosswalk",
                    "/fixture/crosswalk.parquet",
                    "--maximum-microsim-batch-size",
                    "1",
                    "--workers",
                    str(workers),
                    "--out-prefix",
                    str(prefix),
                    *recycling_args,
                ]
            )
            == 0
        )
        print(
            f"h2h fixture timing: workers={workers} "
            f"worker_max_slices={worker_max_slices} "
            f"elapsed_seconds={time.perf_counter() - start:.6f}"
        )
        payload = json.loads(prefix.with_suffix(".json").read_text())
        assert payload["run_metadata"].pop("workers") == workers
        assert (
            payload["run_metadata"].pop("worker_max_slices", None) == worker_max_slices
        )
        payloads.append(payload)
        markdown_bytes.append(prefix.with_suffix(".md").read_bytes())
        if worker_max_slices is not None:
            worker_slice_counts = [
                len(log.read_text().splitlines()) for log in worker_log_dir.iterdir()
            ]
            assert sum(worker_slice_counts) == 12  # Six slices for each artifact.
            assert max(worker_slice_counts) <= worker_max_slices

    assert all(payload == payloads[0] for payload in payloads[1:])
    assert all(rendered == markdown_bytes[0] for rendered in markdown_bytes[1:])
    assert len(estimate_vectors) == 2 * len(configurations)
    for offset in range(2, len(estimate_vectors), 2):
        for sequential, parallel in zip(
            estimate_vectors[:2], estimate_vectors[offset : offset + 2], strict=True
        ):
            assert np.array_equal(sequential, parallel)
            assert np.array_equal(sequential.view(np.uint64), parallel.view(np.uint64))
    for artifact in payloads[0]["artifacts"].values():
        repair = artifact["normalization_receipts"]["base_population_mass_repair"]
        assert repair["applied"] is True
        assert repair["factor"] != 1.0
        chunks = artifact["normalization_receipts"]["materialize_score_chunking"][
            "chunks"
        ]
        assert [chunk["spec_range"] for chunk in chunks] == [[0, 1], [1, 2]]
        assert all(
            chunk["target_compilation"]["household_slice_row_counts"] == [1, 1, 1]
            for chunk in chunks
        )
        digests = [
            digest
            for chunk in chunks
            for digest in chunk["target_compilation"]["slice_compilation_sha256s"]
        ]
        assert len(set(digests)) == len(digests)


def test_spawned_worker_failure_includes_chunk_and_slice_label(monkeypatch) -> None:
    module = _load_head_to_head_module()
    _parallel_fixture(module, monkeypatch)
    monkeypatch.setattr(
        module, "_initialize_slice_worker", _initialize_failing_fixture_slice_worker
    )
    # Both chunks fail on the last household. Either worker can report first.
    with pytest.raises(
        RuntimeError,
        match=r"incumbent chunk [12]/2 slice 2/2.*fixture materialization failed",
    ):
        module.score_head_to_head(
            incumbent=Path("/fixture/incumbent.h5"),
            candidate=None,
            ledger_facts=Path("/fixture/facts.jsonl"),
            congressional_district_vintage_crosswalk=Path("/fixture/crosswalk.parquet"),
            maximum_microsim_batch_size=2,
            workers=3,
        )


def test_a_workers_own_memory_limit_stops_the_run_without_scoring_the_slice_again(
    monkeypatch,
) -> None:
    """The scorer's 20 GiB check stays fatal in a worker, as in one process."""
    module = _load_head_to_head_module()
    _parallel_fixture(module, monkeypatch)
    monkeypatch.setattr(
        module, "_initialize_slice_worker", _initialize_low_limit_fixture_slice_worker
    )
    with pytest.raises(
        WorkerPoolUnitError,
        match=r"incumbent chunk 1/2 slice 1/2 .*scoring limit",
    ) as failure:
        module.score_head_to_head(
            incumbent=Path("/fixture/incumbent.h5"),
            candidate=None,
            ledger_facts=Path("/fixture/facts.jsonl"),
            congressional_district_vintage_crosswalk=Path("/fixture/crosswalk.parquet"),
            maximum_microsim_batch_size=2,
            workers=1,
            worker_max_slices=100,
        )
    assert len(failure.value.causes) == 1


def test_a_worker_start_failure_names_the_artifact(monkeypatch) -> None:
    module = _load_head_to_head_module()
    _parallel_fixture(module, monkeypatch)
    monkeypatch.setattr(
        module, "_initialize_slice_worker", _initialize_refusing_fixture_slice_worker
    )
    with pytest.raises(
        WorkerPoolError,
        match=r"incumbent slice workers failed: .*fixture worker start refused",
    ):
        module.score_head_to_head(
            incumbent=Path("/fixture/incumbent.h5"),
            candidate=None,
            ledger_facts=Path("/fixture/facts.jsonl"),
            congressional_district_vintage_crosswalk=Path("/fixture/crosswalk.parquet"),
            maximum_microsim_batch_size=2,
            workers=2,
        )


def test_abrupt_worker_death_is_labelled_and_leaves_no_children(
    monkeypatch, capsys
) -> None:
    from test_support.microcosm_build.us_release_head_to_head_worker_death import (
        OneHouseholdFrame,
        exit_slice_worker,
        initialize_slice_worker,
    )

    module = _load_head_to_head_module()
    monkeypatch.setattr(module, "MATERIALIZE_SCORE_CHUNK_SPECS", 1)
    monkeypatch.setattr(module, "_initialize_slice_worker", initialize_slice_worker)
    monkeypatch.setattr(module, "_score_slice_worker", exit_slice_worker)

    def timeout_handler(signum, frame) -> None:
        for process in multiprocessing.active_children():
            process.kill()
        raise TimeoutError("worker death pool did not shut down within 60 seconds")

    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.setitimer(signal.ITIMER_REAL, 0)
    try:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, 60)
        with pytest.raises(
            WorkerPoolUnitError,
            match=r"fixture chunk [12]/2 slice 1/1 failed on all 2 attempts",
        ) as failure:
            list(
                module._score_chunks_parallel(
                    OneHouseholdFrame(),
                    (
                        SimpleNamespace(measure="first"),
                        SimpleNamespace(measure="second"),
                    ),
                    loss_weights=(1.0, 1.0),
                    artifact_name="fixture",
                    maximum_microsim_batch_size=None,
                    workers=2,
                )
            )

        assert len(failure.value.causes) == 2
        assert all("exited with code 97" in cause for cause in failure.value.causes)
        assert multiprocessing.active_children() == []
        # Each failed attempt is reported on stderr, as the memory receipts are.
        stderr = capsys.readouterr().err
        assert re.search(
            r"fixture chunk [12]/2 slice 1/1: attempt 1 ended without a result "
            r"\(the worker exited with code 97\)",
            stderr,
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for process in multiprocessing.active_children():
            process.kill()
            process.join(timeout=5)
        signal.signal(signal.SIGALRM, old_handler)
        signal.setitimer(signal.ITIMER_REAL, *old_timer)


@pytest.mark.parametrize("workers", [0, -1])
def test_workers_must_be_positive(workers) -> None:
    module = _load_head_to_head_module()
    with pytest.raises(ValueError, match="workers"):
        module.score_head_to_head(
            incumbent=Path("/fixture/incumbent.h5"),
            candidate=None,
            ledger_facts=Path("/fixture/facts.jsonl"),
            workers=workers,
        )


def test_workers_cli_defaults_to_one() -> None:
    module = _load_head_to_head_module()
    args = module._parse_args(
        [
            "--incumbent",
            "/fixture/incumbent.h5",
            "--ledger-facts",
            "/fixture/facts.jsonl",
            "--out-prefix",
            "/fixture/scorecard",
        ]
    )
    assert args.workers == 1
    assert args.worker_max_slices is None


@pytest.mark.parametrize("worker_max_slices", [0, -1])
def test_worker_max_slices_must_be_positive(worker_max_slices) -> None:
    module = _load_head_to_head_module()
    with pytest.raises(ValueError, match="worker_max_slices"):
        module.score_head_to_head(
            incumbent=Path("/fixture/incumbent.h5"),
            candidate=None,
            ledger_facts=Path("/fixture/facts.jsonl"),
            worker_max_slices=worker_max_slices,
        )
    with pytest.raises(SystemExit):
        module._parse_args(
            [
                "--incumbent",
                "/fixture/incumbent.h5",
                "--ledger-facts",
                "/fixture/facts.jsonl",
                "--out-prefix",
                "/fixture/scorecard",
                "--worker-max-slices",
                str(worker_max_slices),
            ]
        )


def test_worker_full_household_slice_matches_sequential(monkeypatch, tmp_path) -> None:
    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)
    frame = _tiny_frame(measure_values=(100.0, 300.0))
    yardstick = _fixture_yardstick(module)
    materialize = module.release._materialize_target_frame_and_rows

    def assert_full_slice_guard(frame, specs, **kwargs):
        assert kwargs["refuse_population_aggregates"] is None
        assert kwargs["target_materialization_cache_dir"] is None
        assert kwargs["target_materialization_cache_context"] is None
        return materialize(frame, specs, **kwargs)

    monkeypatch.setattr(
        module.release, "_materialize_target_frame_and_rows", assert_full_slice_guard
    )
    # A worker reads its slice from the file the parent wrote for it.
    slice_files = _slice_files(module, tmp_path, [frame])
    state = module._initialize_slice_worker(
        slice_files,
        yardstick.registry.specs,
        yardstick.loss_weights,
        "fixture",
        module._spec_chunk_ranges(yardstick.registry.specs),
        None,
    )
    worker_result = module._score_slice_worker(state, (0, 0))
    parallel = module._reduce_scored_slices(
        [worker_result],
        slice_count=1,
        artifact_name="fixture",
        chunk_label="chunk 1/1",
        maximum_microsim_batch_size=None,
    )
    sequential = module._score_chunk_household_sliced(
        frame,
        yardstick.registry.specs,
        chunk_loss_weights=yardstick.loss_weights,
        artifact_name="fixture",
        chunk_label="chunk 1/1",
        maximum_microsim_batch_size=None,
    )
    for field in ("estimates", "targets", "scales"):
        assert np.array_equal(
            getattr(parallel, field).view(np.uint64),
            getattr(sequential, field).view(np.uint64),
        )
    for field in ("diagnostic_names", "scored_contract", "compilation"):
        assert getattr(parallel, field) == getattr(sequential, field)


@st.composite
def _slice_arrays_and_completion_order(draw):
    slice_count = draw(st.integers(min_value=1, max_value=8))
    width = draw(st.integers(min_value=1, max_value=8))
    rows = draw(
        st.lists(
            st.lists(
                st.floats(
                    min_value=-1e200,
                    max_value=1e200,
                    allow_nan=False,
                    allow_infinity=False,
                    width=64,
                ),
                min_size=width,
                max_size=width,
            ),
            min_size=slice_count,
            max_size=slice_count,
        )
    )
    completion_order = draw(st.permutations(tuple(range(slice_count))))
    return rows, completion_order


def _scored_slice(module, row, slice_index):
    estimates = np.asarray(row, dtype=np.float64)
    width = len(estimates)
    compilation = {
        "declared_targets": width,
        "compiled_candidate_targets": width,
        "dropped_target_names": [],
        "fixture_slice_index": slice_index,
    }
    return module.ScoredSlice(
        slice_index=slice_index,
        estimates=estimates,
        targets=np.ones(width),
        scales=np.ones(width),
        diagnostic_names=tuple(f"target-{index}" for index in range(width)),
        scored_contract=(("household", "m_income", "measure"),),
        compilation=compilation,
        compilation_digest=module._canonical_sha256(compilation),
        slice_size=slice_index + 1,
    )


# Shared machines can stall input generation without a slow strategy.
@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(case=_slice_arrays_and_completion_order())
@example(case=([[1e16], [1.0], [-1e16]], (2, 0, 1)))
@example(case=([[-0.0]], (0,)))
def test_parallel_reduction_preserves_sequential_float64_bits(case) -> None:
    module = _load_head_to_head_module()
    rows, completion_order = case
    slices = [_scored_slice(module, row, index) for index, row in enumerate(rows)]
    assert len({result.compilation_digest for result in slices}) == len(slices)
    expected = slices[0].estimates.copy()
    for result in slices[1:]:
        np.add(expected, result.estimates, out=expected)
    for order in (range(len(slices)), completion_order):
        actual = module._reduce_scored_slices(
            (slices[index] for index in order),
            slice_count=len(slices),
            artifact_name="fixture",
            chunk_label="chunk 1/1",
            maximum_microsim_batch_size=len(slices),
        )
        assert np.array_equal(actual.estimates, expected)
        assert np.array_equal(
            actual.estimates.view(np.uint64), expected.view(np.uint64)
        )
        assert actual.compilation["household_slice_row_counts"] == [
            result.slice_size for result in slices
        ]
        assert actual.compilation["slice_compilation_sha256s"] == [
            result.compilation_digest for result in slices
        ]


@pytest.mark.parametrize(
    ("field", "changed", "message"),
    [
        ("targets", np.asarray([2.0]), "target vector"),
        ("scales", np.asarray([2.0]), "loss-scale vector"),
        ("diagnostic_names", ("changed",), "diagnostic names"),
        ("scored_contract", (), "scored-column contract"),
    ],
)
def test_parallel_reduction_checks_every_cross_slice_contract(field, changed, message):
    module = _load_head_to_head_module()
    first = _scored_slice(module, [1.0], 0)
    second = replace(_scored_slice(module, [2.0], 1), **{field: changed})
    with pytest.raises(RuntimeError, match=message):
        module._reduce_scored_slices(
            [second, first],
            slice_count=2,
            artifact_name="fixture",
            chunk_label="chunk 1/1",
            maximum_microsim_batch_size=1,
        )


def test_candidate_worker_attestation_propagates_from_cli_to_artifact_loader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module = _load_head_to_head_module()
    incumbent = tmp_path / "incumbent.h5"
    candidate = tmp_path / "candidate.manifest.json"
    attestation = tmp_path / "worker-attestation.json"
    pin = "a" * 64
    args = module._parse_args(
        [
            "--incumbent",
            str(incumbent),
            "--candidate",
            str(candidate),
            "--candidate-manifest-sha256",
            pin,
            "--candidate-worker-identity-attestation",
            str(attestation),
            "--ledger-facts",
            str(tmp_path / "facts.jsonl"),
            "--out-prefix",
            str(tmp_path / "scorecard"),
        ]
    )
    assert args.candidate_worker_identity_attestation == attestation

    calls: list[tuple[Path, str | None, Path | None]] = []

    def fake_load_artifact(
        path: Path,
        *,
        expected_manifest_sha256: str | None = None,
        worker_identity_attestation: Path | None = None,
    ) -> SimpleNamespace:
        calls.append((path, expected_manifest_sha256, worker_identity_attestation))
        return SimpleNamespace()

    monkeypatch.setattr(module, "load_artifact", fake_load_artifact)
    monkeypatch.setattr(
        module,
        "compile_yardstick",
        lambda **_kwargs: SimpleNamespace(identity={}, loss_basis={}),
    )
    monkeypatch.setattr(
        module,
        "score_loaded_artifact",
        lambda **kwargs: ({"name": kwargs["artifact_name"]}, (("fixture",),)),
    )
    monkeypatch.setattr(module, "_assert_identical_scored_contracts", lambda _: None)
    monkeypatch.setattr(module, "_comparison_payload", lambda *_: {})
    monkeypatch.setattr(module, "_canonical_battery_contract", lambda: {})
    monkeypatch.setattr(module, "_assert_rss_below_limit", lambda _: None)

    module.score_head_to_head(
        incumbent=args.incumbent,
        candidate=args.candidate,
        ledger_facts=args.ledger_facts,
        candidate_manifest_sha256=args.candidate_manifest_sha256,
        candidate_worker_identity_attestation=(
            args.candidate_worker_identity_attestation
        ),
    )

    assert calls == [
        (incumbent, None, None),
        (candidate, pin, attestation),
    ]


def test_pool_scorecard_preserves_worker_authentication_receipts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module = _load_head_to_head_module()
    manifest_path = tmp_path / "candidate.manifest.json"
    pool_path = tmp_path / "candidate.h5"
    attestation_path = tmp_path / "worker-attestation.json"
    authentication = {
        "semantic_identity_sha256": "b" * 64,
        "compatibility_attestation_sha256": "c" * 64,
        "purpose": "scoring_only",
    }
    authenticated = SimpleNamespace(
        path=pool_path,
        sha256="d" * 64,
        size_bytes=123,
        manifest_sha256="e" * 64,
        publication_run_id="fixture-run",
        worker_execution_authentication=authentication,
    )
    captured: dict[str, object] = {}

    def fake_scoring_loader(path: Path, **kwargs):
        captured["path"] = path
        captured.update(kwargs)
        return (
            _tiny_frame(measure_values=(1.0, 2.0)),
            {
                "release_id": "fixture-release",
                "status": "gate_failed",
                "simulation_ready": False,
                "terminal_gates": {"passed": False},
            },
            authenticated,
        )

    monkeypatch.setattr(
        module,
        "load_authenticated_us_multispine_pool_for_scoring",
        fake_scoring_loader,
    )
    monkeypatch.setattr(
        module,
        "_drop_historical_formula_owned_columns",
        lambda frame: (frame, {"count": 0, "columns_by_entity": {}}),
    )

    loaded = module._load_pool_manifest(
        manifest_path,
        expected_manifest_sha256="e" * 64,
        worker_identity_attestation=attestation_path,
    )

    assert captured == {
        "path": manifest_path,
        "expected_manifest_sha256": "e" * 64,
        "worker_identity_attestation": attestation_path,
    }
    assert loaded.identity["worker_execution_authentication"] == authentication
    assert loaded.loader["worker_execution_authentication"] == authentication


def test_dense_candidate_streaming_plan_is_independent_of_total_pool_size() -> None:
    module = _load_head_to_head_module()
    dense_25pct_households = 918_350

    planned = module._streaming_target_column_payload_upper_bound_bytes(
        total_households=dense_25pct_households,
        household_slice_size=5_000,
        chunk_spec_count=module.MATERIALIZE_SCORE_CHUNK_SPECS,
    )
    one_dense_copy = (
        dense_25pct_households
        * module.MATERIALIZE_SCORE_CHUNK_SPECS
        * np.dtype(np.float64).itemsize
    )

    assert planned < 1024**3
    assert planned < module.MAX_RSS_BYTES
    assert one_dense_copy > module.MAX_RSS_BYTES


def test_canonical_battery_contract_matches_production_registries() -> None:
    module = _load_head_to_head_module()

    contract = module._canonical_battery_contract()

    single = len(module.CANONICAL_ORIGIN_BATTERY_METRIC_REGISTRY)
    joint = len(module.CANONICAL_ORIGIN_BATTERY_JOINT_METRIC_REGISTRY)
    assert single == 144
    assert joint == 1
    assert len(contract) == single + joint
    assert sum(len(row["metric_legs"]) for row in contract.values()) == 397
    assert (
        sum(row["metric"] == "monetary_sign_separated" for row in contract.values())
        == 84
    )
    assert sum(row["metric"] == "boolean_incidence" for row in contract.values()) == 56
    assert sum(row["metric"] == "categorical_tvd" for row in contract.values()) == 5
    assert (
        "person/source_operator_immigration/"
        "joint[ssn_card_type,immigration_status_str][clone_0]" in contract
    )
    for row in contract.values():
        assert row["metric_legs"] == list(module._metric_legs(row["metric"]))


def test_observed_origin_battery_is_evidence_not_assertion(monkeypatch) -> None:
    module = _load_head_to_head_module()

    monkeypatch.setattr(
        module,
        "materialize_multispine_agreement_outputs",
        lambda frame: SimpleNamespace(
            frame=frame,
            receipt={"persisted_to_artifact": False},
        ),
    )
    monkeypatch.setattr(
        module,
        "by_origin_battery_artifact_evidence",
        lambda frame: SimpleNamespace(
            passed=True,
            failures=(),
            details={"comparisons": _complete_battery_comparisons(module)},
        ),
    )

    no_columns = module._battery_payload_from_observed_origins(
        _tiny_frame(measure_values=(1.0, 2.0), channels=None)
    )
    asec_only = module._battery_payload_from_observed_origins(
        _tiny_frame(measure_values=(1.0, 2.0), channels=("asec", "asec"))
    )
    both_origins = module._battery_payload_from_observed_origins(
        _tiny_frame(measure_values=(1.0, 2.0), channels=("asec", "acs"))
    )

    assert no_columns["status"] == "inapplicable"
    assert "no support-channel" in no_columns["reason"]
    assert asec_only["status"] == "inapplicable"
    assert "empty ACS side" in asec_only["reason"]
    assert asec_only["observed_origins"]["total_acs_rows"] == 0
    assert asec_only["observed_origins"]["entities"]["person"]["asec_rows"] == 2
    assert both_origins["status"] == "computed_finished_h5"
    assert both_origins["production_receipt_authenticated"] is False
    # Four legs for each sign-separated metric, one per flag and category.
    expected_legs = 84 * 4 + 56 + 5
    assert both_origins["metric_leg_count"] == expected_legs
    assert both_origins["scalar_leg_status_counts"] == {"computed": expected_legs}
    for payload in (no_columns, asec_only):
        assert payload["comparison_count"] == 145
        assert all(
            row["status"] == "inapplicable" for row in payload["comparisons"].values()
        )


def test_pool_battery_receipt_refuses_a_silently_missing_scalar_leg() -> None:
    module = _load_head_to_head_module()
    comparisons = _complete_battery_comparisons(module)
    label = next(
        label
        for label, row in comparisons.items()
        if row["metric"] == "boolean_incidence"
    )
    del comparisons[label]["incidence_ratio_acs_over_asec"]
    terminal_gates = {
        "gates": {
            "us_by_origin_battery": {
                "passed": True,
                "failures": [],
                "details": {"comparisons": comparisons},
            }
        }
    }

    with pytest.raises(ValueError, match="omits computed leg"):
        module._battery_payload_from_pool_receipt(terminal_gates)


def test_origin_probe_uses_clone_zero_positive_weight_scope() -> None:
    module = _load_head_to_head_module()
    frame = _tiny_frame(measure_values=(1.0, 2.0), channels=("acs", "asec"))
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    for entity in ("person", "tax_unit", "spm_unit"):
        tables[entity].loc[tables[entity].index[0], f"{entity}_support_clone_index"] = 1
    clone_scoped = Frame(
        tables,
        US_SCHEMA,
        {"household": frame.weights_for("household")},
    )
    zero_weight_scoped = Frame(
        {entity: frame.table(entity).copy() for entity in frame.entities},
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([0.0, 20.0], dtype="float64"),
                WeightKind.CALIBRATED,
            )
        },
    )

    observed_by_clone = module._observed_origin_receipt(clone_scoped)
    observed_by_weight = module._observed_origin_receipt(zero_weight_scoped)

    for observed in (observed_by_clone, observed_by_weight):
        assert observed["total_acs_rows"] == 0
        assert observed["total_asec_rows"] == 3
        for entity in ("person", "tax_unit", "spm_unit"):
            receipt = observed["entities"][entity]
            assert receipt["raw_origin_row_counts"] == {"acs": 1, "asec": 1}
            assert receipt["origin_row_counts"] == {"asec": 1}


def test_scored_column_contract_refuses_silently_missing_columns() -> None:
    module = _load_head_to_head_module()
    registry = _tiny_registry()
    complete = _tiny_frame(measure_values=(1.0, 2.0))
    broken_tables = {
        entity: complete.table(entity).copy() for entity in complete.entities
    }
    broken_tables["household"] = broken_tables["household"].drop(columns=["n_flagged"])
    broken = Frame(
        broken_tables,
        US_SCHEMA,
        {"household": complete.weights_for("household")},
    )

    contract = module.scored_column_contract(
        complete, registry.specs, artifact_name="incumbent"
    )

    assert ("household", "m_income", "measure") in contract
    assert ("household", "n_flagged", "measure") in contract
    with pytest.raises(ValueError, match="lacks scored column"):
        module.scored_column_contract(broken, registry.specs, artifact_name="candidate")
    with pytest.raises(ValueError, match="differs from incumbent"):
        module._assert_identical_scored_contracts(
            {"incumbent": contract, "candidate": contract[:-1]}
        )


def test_fixture_end_to_end_is_deterministic_and_shares_one_path(
    monkeypatch, tmp_path
) -> None:
    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)
    yardstick = _fixture_yardstick(module)
    incumbent = _fixture_artifact(
        module, sha256="a" * 64, measure_values=(100.0, 300.0)
    )
    candidate = _fixture_artifact(
        module, sha256="b" * 64, measure_values=(200.0, 290.0)
    )
    incumbent_path = Path("/fixture/incumbent.h5")
    candidate_path = Path("/fixture/candidate.h5")
    artifacts = {incumbent_path: incumbent, candidate_path: candidate}
    monkeypatch.setattr(module, "compile_yardstick", lambda **kwargs: yardstick)
    monkeypatch.setattr(
        module,
        "load_artifact",
        lambda path, **kwargs: artifacts[path],
    )

    def _score_both() -> dict[str, object]:
        return module.score_head_to_head(
            incumbent=incumbent_path,
            candidate=candidate_path,
            ledger_facts=Path("/fixture/facts.jsonl"),
            congressional_district_vintage_crosswalk=Path("/fixture/crosswalk.parquet"),
            maximum_microsim_batch_size=1,
        )

    payload_one = _score_both()
    payload_two = _score_both()

    assert payload_one == payload_two

    incumbent_fiscal = payload_one["artifacts"]["incumbent"]["fiscal"]
    rows = incumbent_fiscal["targets"]
    assert [row["name"] for row in rows] == [
        "tiny_income_total",
        "tiny_flagged_count",
    ]
    # Hand-computed: estimates are A @ w with w = (10, 20).
    # m_income: 100*10 + 300*20 = 7000 vs target 500 -> relative error 13.0,
    # capped scaled error 1.0. n_flagged: 1*10 + 0*20 = 10 vs target 12
    # -> relative error -1/6.
    assert rows[0]["actual"] == pytest.approx(7000.0)
    assert rows[0]["relative_error"] == pytest.approx(13.0)
    assert rows[0]["capped_scaled_absolute_error"] == pytest.approx(1.0)
    assert rows[1]["actual"] == pytest.approx(10.0)
    assert rows[1]["relative_error"] == pytest.approx(-2.0 / 12.0)
    contribution_sum = sum(row["weighted_loss_contribution"] for row in rows)
    assert contribution_sum == pytest.approx(incumbent_fiscal["weighted_loss"])

    comparison = payload_one["comparison"]
    counts = comparison["per_target_absolute_relative_error"]
    # Candidate: m_income actual 200*10 + 290*20 = 7800 (worse than 7000);
    # n_flagged identical inputs -> equal.
    assert counts["incumbent_lower_count"] == 1
    assert counts["equal_count"] == 1
    assert counts["candidate_lower_count"] == 0
    assert comparison["terminal_battery"]["head_to_head_comparable"] is False
    assert comparison["no_threshold_applied"] is True

    first = module.write_scorecard(payload_one, tmp_path / "one" / "scorecard")
    second = module.write_scorecard(payload_two, tmp_path / "two" / "scorecard")
    for path_one, path_two in zip(first, second, strict=True):
        assert path_one.read_bytes() == path_two.read_bytes()
    markdown = first[1].read_text()
    assert "US release replacement scorecard" in markdown
    assert "empty ACS side" in markdown


def test_render_markdown_without_recorded_soi_population(monkeypatch) -> None:
    module = _load_head_to_head_module()
    artifact = _fixture_artifact(module, sha256="a" * 64, measure_values=(100, 300))
    payload = _score_loaded_as_incumbent(module, monkeypatch, artifact)
    del payload["yardstick"]["soi_population"]

    assert "IRS SOI population: `unrecorded`" in module.render_markdown(payload)


def test_chunked_scoring_recombination_matches_one_shot(monkeypatch) -> None:
    """Chunked materialize-and-score must reproduce a one-shot score_targets
    + production attribution bitwise: same aggregate, same per-target rows."""

    from microcosm.calibrate import score_targets
    from microcosm.calibrate._target_loss_attribution import (
        assemble_target_loss_attribution,
    )

    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)
    monkeypatch.setattr(module, "MATERIALIZE_SCORE_CHUNK_SPECS", 2)
    registry = TargetRegistry(
        [
            TargetSpec(
                name=name,
                entity="household",
                value=value,
                measure=measure,
                period=2024,
                source="fixture",
                family="fixture_family",
                signed=value < 0,
                metadata=(
                    {"measure_mode": "indicator_sum"} if measure == "n_flagged" else {}
                ),
            )
            for name, measure, value in (
                ("five_income_a", "m_income", 5_000.0),
                ("five_flagged_b", "n_flagged", 12.0),
                ("five_income_c", "m_income", 7_100.0),
                ("five_zero_d", "n_flagged", 0.0),
                ("five_income_e", "m_income", -250.0),
            )
        ],
        country="us",
    )
    yardstick = _fixture_yardstick(module, registry=registry)
    frame = _tiny_frame(measure_values=(100.0, 300.0))
    artifact = module.LoadedArtifact(
        frame=frame,
        identity={
            "kind": "h5",
            "filename": "five.h5",
            "sha256": "d" * 64,
            "size_bytes": 5,
        },
        loader={"kind": "microcosm_entity_h5", "weight_kind": "calibrated"},
        h5_path=Path("/nonexistent/five.h5"),
    )

    payload, _ = module.score_loaded_artifact(
        artifact=artifact,
        artifact_name="incumbent",
        yardstick=yardstick,
        maximum_microsim_batch_size=1,
    )

    one_shot = score_targets(
        frame,
        registry.to_target_set(),
        target_loss_weights=yardstick.loss_weights,
        target_loss_cap=module.release.US_FISCAL_TARGET_LOSS_CAP,
    )
    attribution = assemble_target_loss_attribution(one_shot)

    chunking = payload["normalization_receipts"]["materialize_score_chunking"]
    assert chunking["chunk_count"] == 3
    assert [chunk["spec_range"] for chunk in chunking["chunks"]] == [
        [0, 2],
        [2, 4],
        [4, 5],
    ]
    assert all(
        chunk["target_compilation"]["household_slices"] == 2
        for chunk in chunking["chunks"]
    )
    assert payload["fiscal"]["weighted_loss"] == float(one_shot.final_loss)
    assert payload["fiscal"]["fraction_within_10pct"] == one_shot.fraction_within_10pct
    rows = payload["fiscal"]["targets"]
    assert len(rows) == 5
    for row, diagnostic, attribution_row in zip(
        rows,
        one_shot.diagnostics,
        attribution.rows,
        strict=True,
    ):
        assert row["actual"] == float(diagnostic.final_estimate)
        assert row["target"] == float(diagnostic.target)
        assert row["relative_error"] == float(diagnostic.relative_error)
        assert row["target_loss_weight"] == attribution_row["target_loss_weight"]
        assert (
            row["target_loss_weight_share"]
            == attribution_row["target_loss_weight_share"]
        )
        assert row["target_loss_scale"] == attribution_row["target_loss_scale"]
        assert (
            row["capped_scaled_absolute_error"]
            == attribution_row["final_capped_scaled_error"]
        )
        assert (
            row["weighted_loss_contribution"]
            == attribution_row["final_loss_contribution"]
        )


def test_slice_digests_ignore_the_per_slice_batching_receipt(monkeypatch) -> None:
    """A shorter tail changes counts without changing the compiled contract."""

    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)
    stub_materialize = module.release._materialize_target_frame_and_rows
    guard_receipt = {
        "armed": True,
        "population_aggregate_variables_checked": list(
            module.release.US_POPULATION_AGGREGATE_VARIABLES
        ),
    }

    def _materialize_with_receipt(frame, specs, **kwargs):
        assert kwargs["refuse_population_aggregates"] is True
        target_frame, target_rows, registry, compilation = stub_materialize(
            frame, specs, **kwargs
        )
        compilation.pop("fixture_materialization")
        return (
            target_frame,
            target_rows,
            registry,
            {
                **compilation,
                "target_materialization_batching": {
                    "households": frame.n("household"),
                    "batches": 1,
                },
                "target_materialization_population_aggregate_guard": guard_receipt,
            },
        )

    monkeypatch.setattr(
        module.release, "_materialize_target_frame_and_rows", _materialize_with_receipt
    )

    artifact = _three_household_fixture_artifact(
        module, sha256="e" * 64, measure_values=(1.0, 2.0)
    )
    payload, _ = module.score_loaded_artifact(
        artifact=artifact,
        artifact_name="incumbent",
        yardstick=_fixture_yardstick(module),
        maximum_microsim_batch_size=2,
    )

    chunks = payload["normalization_receipts"]["materialize_score_chunking"]["chunks"]
    assert chunks
    for chunk in chunks:
        compilation = chunk["target_compilation"]
        assert compilation["household_slices"] == 2
        assert compilation["household_slice_row_counts"] == [2, 1]
        assert "target_materialization_batching" not in compilation
        assert (
            compilation["target_materialization_population_aggregate_guard"]
            == guard_receipt
        )
        assert len(compilation["slice_compilation_sha256s"]) == 2
        assert len(set(compilation["slice_compilation_sha256s"])) == 1
        digested_compilation = {
            key: value
            for key, value in compilation.items()
            if key
            not in {
                "household_slices",
                "household_slice_size",
                "household_slice_row_counts",
                "slice_compilation_sha256s",
            }
        }
        assert compilation["slice_compilation_sha256s"][0] == module._canonical_sha256(
            digested_compilation
        )
        del digested_compilation["target_materialization_population_aggregate_guard"]
        assert compilation["slice_compilation_sha256s"][0] != module._canonical_sha256(
            digested_compilation
        )


def test_household_slices_refuse_population_aggregates(monkeypatch) -> None:
    module = _load_head_to_head_module()
    fixture_spec = importlib.util.spec_from_file_location(
        "batched_materialization_fixtures",
        Path(__file__).with_name("test_us_batched_target_materialization.py"),
    )
    fixtures = importlib.util.module_from_spec(fixture_spec)
    assert fixture_spec.loader is not None
    fixture_spec.loader.exec_module(fixtures)
    aggregate = "medicaid_slcsp_state_denominator"
    ledger = fixtures._install_fake_engine(
        module.release,
        monkeypatch,
        reform_specs=(),
        aggregate_reads={"aggregate_probe": (aggregate,)},
    )
    specs = (fixtures._variable("aggregate_total", base_variable="aggregate_probe"),)

    with pytest.raises(
        ValueError,
        match=rf"household batch 1/1 computed .*{aggregate}@2024",
    ):
        module._score_chunk_household_sliced(
            fixtures._nested_frame(),
            specs,
            chunk_loss_weights=np.ones(len(specs)),
            artifact_name="fixture",
            chunk_label="aggregate probe",
            maximum_microsim_batch_size=2,
        )
    assert len(ledger.simulations) == 1
    assert ledger.simulations[0].dataset is None


def test_dropped_targets_fail_loudly_before_scoring(monkeypatch) -> None:
    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)

    def _dropping_materialize(frame, specs, **kwargs):
        kept = list(specs)[:-1]
        return (
            frame,
            target_rows_from_household_columns(frame.table("household"), ()),
            TargetRegistry(kept, country="us"),
            {
                "declared_targets": len(specs),
                "compiled_candidate_targets": len(kept),
                "dropped_target_names": [list(specs)[-1].name],
            },
        )

    monkeypatch.setattr(
        module.release, "_materialize_target_frame_and_rows", _dropping_materialize
    )

    with pytest.raises(ValueError, match="did not materialize the full fiscal"):
        module.score_loaded_artifact(
            artifact=_fixture_artifact(
                module, sha256="c" * 64, measure_values=(1.0, 2.0)
            ),
            artifact_name="incumbent",
            yardstick=_fixture_yardstick(module),
            maximum_microsim_batch_size=None,
        )


def test_artifact_path_keeps_h5_symlink_name(tmp_path) -> None:
    """A Hugging Face cache snapshot is an .h5-named symlink to an
    extensionless blob; the scorer must keep the snapshot name so the
    dataset loader's suffix validation and the filename identity both see
    the real artifact name."""

    module = _load_head_to_head_module()
    blob = tmp_path / "blobs" / ("a" * 8)
    blob.parent.mkdir()
    blob.write_bytes(b"not-really-h5")
    snapshot = tmp_path / "snapshots" / "populace_us_2024.h5"
    snapshot.parent.mkdir()
    snapshot.symlink_to(blob)

    kept = module._resolved_artifact_path(snapshot)

    assert kept.name == "populace_us_2024.h5"
    assert kept.suffix == ".h5"
    with pytest.raises(FileNotFoundError):
        module._resolved_artifact_path(tmp_path / "missing.h5")


def test_live_incumbent_identity_annotation() -> None:
    module = _load_head_to_head_module()

    pin = module._POLICYENGINE_LIVE_US_INCUMBENT
    matched = module._live_incumbent_identity_if_matched(pin["sha256"])
    unmatched = module._live_incumbent_identity_if_matched("f" * 64)

    assert unmatched is None
    assert matched is not None
    resolved = matched["policyengine_package_resolved"]
    assert resolved["repo_id"] == "policyengine/populace-us"
    assert resolved["filename"] == "populace_us_2024.h5"
    assert resolved["default_dataset"] == "populace_us_2024"
    assert (
        resolved["revision"]
        == "populace-us-2024-buildp-sparse-rmloss100-cae8640-20260728T011454Z"
    )


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_sequential_cli_matches_origin_main_household_scoring(
    monkeypatch, tmp_path, batch_size
) -> None:
    """Compare the refactor with main's frozen loop, including all JSON receipts."""
    module = _load_head_to_head_module()
    from test_support.microcosm_build.us_release_head_to_head_main_baseline import (
        _score_chunk_household_sliced as origin_main_scorer,
    )

    _parallel_fixture(module, monkeypatch)
    branch_scorer = module._score_chunk_household_sliced
    original_aggregate = module._fiscal_rows_and_aggregate
    estimate_vectors = []

    def capture_estimates(**kwargs):
        estimate_vectors.append(kwargs["estimates"].copy())
        return original_aggregate(**kwargs)

    monkeypatch.setattr(module, "_fiscal_rows_and_aggregate", capture_estimates)
    json_documents = []
    markdown_documents = []

    def baseline(*args, soi_population, esi_scale_factor, **kwargs):
        assert soi_population == "filers"
        # The fixture's registry has no employer premium target.
        assert esi_scale_factor is None
        return origin_main_scorer(*args, **kwargs)

    for label, scorer in (
        ("origin-main", baseline),
        ("branch", branch_scorer),
    ):
        monkeypatch.setattr(module, "_score_chunk_household_sliced", scorer)
        prefix = tmp_path / label
        argv = [
            "--incumbent",
            "/fixture/incumbent.h5",
            "--candidate",
            "/fixture/candidate.h5",
            "--ledger-facts",
            "/fixture/facts.jsonl",
            "--congressional-district-vintage-crosswalk",
            "/fixture/crosswalk.parquet",
            "--workers",
            "1",
            "--out-prefix",
            str(prefix),
        ]
        argv.extend(["--maximum-microsim-batch-size", str(batch_size)])
        assert module.main(argv) == 0
        payload = json.loads(prefix.with_suffix(".json").read_text())
        # Main did not have worker metadata; remove only that documented addition.
        assert payload["run_metadata"].pop("workers") == 1
        json_documents.append(
            json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n"
        )
        markdown_documents.append(prefix.with_suffix(".md").read_bytes())

    assert json_documents[0] == json_documents[1]
    assert markdown_documents[0] == markdown_documents[1]
    assert len(estimate_vectors) == 4
    for original, refactored in zip(
        estimate_vectors[:2], estimate_vectors[2:], strict=True
    ):
        assert original.tobytes() == refactored.tobytes()


@pytest.mark.parametrize(
    ("corruption", "expected_type"),
    [
        ("dropped_target", ValueError),
        ("registry_contract", ValueError),
        ("household_row_count", RuntimeError),
    ],
)
def test_sequential_slice_errors_match_origin_main(
    monkeypatch, corruption, expected_type
) -> None:
    module = _load_head_to_head_module()
    from test_support.microcosm_build.us_release_head_to_head_main_baseline import (
        _score_chunk_household_sliced as origin_main_scorer,
    )

    _patch_release_seams(module, monkeypatch)
    materialize = module.release._materialize_target_frame_and_rows
    frame = _tiny_frame(measure_values=(1.0, 2.0))
    registry = _tiny_registry()

    def corrupt_materialize(slice_frame, specs, **kwargs):
        target_frame, target_rows, compiled_registry, compilation = materialize(
            slice_frame, specs, **kwargs
        )
        if corruption == "dropped_target":
            compilation["dropped_target_names"] = [specs[0].name]
        elif corruption == "registry_contract":
            compiled_registry = TargetRegistry(list(reversed(specs)), country="us")
        else:
            target_frame = frame
        return target_frame, target_rows, compiled_registry, compilation

    monkeypatch.setattr(
        module.release, "_materialize_target_frame_and_rows", corrupt_materialize
    )
    errors = []
    for scorer in (origin_main_scorer, module._score_chunk_household_sliced):
        with pytest.raises(expected_type) as caught:
            scorer(
                frame,
                registry.specs,
                chunk_loss_weights=np.ones(len(registry.specs)),
                artifact_name="fixture",
                chunk_label="chunk 1/1",
                maximum_microsim_batch_size=1,
            )
        assert type(caught.value) is expected_type
        errors.append((type(caught.value), str(caught.value).encode("utf-8")))
    assert errors[0] == errors[1]


@pytest.mark.parametrize("batch_size", [1, None])
def test_each_household_slice_scores_its_target_rows(monkeypatch, batch_size) -> None:
    """Every household slice passes the target rows target compilation
    returned for it to ``score_targets``, one row per scored measure.
    ``test_sequential_cli_matches_origin_main_household_scoring`` compares the
    bytes with main's loop, which scores the same values as columns."""

    module = _load_head_to_head_module()
    _patch_release_seams(module, monkeypatch)
    frame = _tiny_frame(measure_values=(1.0, 2.0))
    registry = _tiny_registry()
    score = module.score_targets
    stored_rows = []

    def recording_score(target_frame, targets, **kwargs):
        stored_rows.append(kwargs.get("target_rows"))
        return score(target_frame, targets, **kwargs)

    monkeypatch.setattr(module, "score_targets", recording_score)
    module._score_chunk_household_sliced(
        frame,
        registry.specs,
        chunk_loss_weights=np.ones(len(registry.specs)),
        artifact_name="fixture",
        chunk_label="chunk 1/1",
        maximum_microsim_batch_size=batch_size,
    )

    assert len(stored_rows) == (2 if batch_size == 1 else 1)
    for rows in stored_rows:
        assert rows is not None
        assert set(rows.row_names) == {"m_income", "n_flagged"}


def test_the_comparison_payload_keeps_the_us_scorecard_names() -> None:
    """The shared comparison (microcosm.build.head_to_head) leaves this
    payload, and so the written scorecard, exactly as it was."""

    def side(errors, loss, status):
        return {
            "fiscal": {
                "targets": [
                    {
                        "name": name,
                        "period": 2024,
                        "absolute_relative_error": abs(error),
                    }
                    for name, error in errors
                ],
                "weighted_loss": loss,
            },
            "terminal_battery": {"status": status},
        }

    module = _load_head_to_head_module()
    payload = module._comparison_payload(
        side([("a", 0.2), ("b", 0.1), ("c", 0.3)], 0.5, "computed_finished_h5"),
        side([("a", 0.1), ("b", 0.1), ("c", -0.4)], 0.25, "computed_finished_h5"),
    )

    assert payload["decision"] == "owner_decides_flip"
    assert payload["fiscal_weighted_loss"] == {
        "incumbent": 0.5,
        "candidate": 0.25,
        "candidate_minus_incumbent": -0.25,
    }
    per_target = payload["per_target_absolute_relative_error"]
    assert (
        per_target["candidate_lower_count"],
        per_target["equal_count"],
        per_target["incumbent_lower_count"],
    ) == (1, 1, 1)
    assert per_target["targets"][2] == {
        "name": "c",
        "period": 2024,
        "incumbent_absolute_relative_error": 0.3,
        "candidate_absolute_relative_error": 0.4,
        "candidate_minus_incumbent_absolute_relative_error": 0.4 - 0.3,
        "lower_absolute_relative_error": "incumbent",
    }
    assert payload["terminal_battery"]["head_to_head_comparable"] is True


@pytest.mark.parametrize(
    "population,execution",
    [
        ("filers", "sequential"),
        ("filers", "in-process"),
        ("all-tax-units", "sequential"),
        ("all-tax-units", "in-process"),
        ("all-tax-units", "spawn"),
    ],
)
def test_head_to_head_soi_population_reaches_both_artifacts_and_reports(
    monkeypatch, tmp_path, capsys, population, execution
):
    from test_support.microcosm_build import (
        us_batched_target_materialization as helpers,
    )

    module = _load_head_to_head_module()
    materialize = module.release._materialize_target_frame_and_rows
    _patch_release_seams(module, monkeypatch)
    started: list[tuple] = []
    if execution == "spawn":
        monkeypatch.setattr(
            module, "_initialize_slice_worker", _initialize_soi_fixture_slice_worker
        )
    else:
        monkeypatch.setattr(
            module.release, "_materialize_target_frame_and_rows", materialize
        )
        _install_soi_fixture_engine(module, monkeypatch)
        monkeypatch.setattr(module, "WorkerPool", _in_process_pool(started))

    def load(path, **kwargs):
        candidate = path.stem == "candidate"
        artifact = _fixture_artifact(
            module, sha256=("b" if candidate else "a") * 64, measure_values=(100, 300)
        )
        frame = artifact.frame.with_columns(
            "tax_unit",
            would_file_taxes_voluntarily=[True, False],
            takes_up_aca_if_eligible=[False, False],
        )
        # The incumbent weights the filer at 10 and the nonfiler at 20.
        if candidate:
            frame = frame.with_weights(
                "household",
                Weights(np.array([20.0, 10.0]), WeightKind.CALIBRATED),
                mass="conserve",
            )
        return replace(artifact, frame=frame)

    registry = TargetRegistry(
        [
            helpers._soi("returns", "count"),
            helpers._soi("agi", "adjusted_gross_income"),
        ],
        country="us",
    )
    monkeypatch.setattr(module, "load_artifact", load)
    monkeypatch.setattr(
        module,
        "compile_yardstick",
        lambda **kwargs: _fixture_yardstick(module, registry),
    )
    monkeypatch.setattr(module, "MATERIALIZE_SCORE_CHUNK_SPECS", 1)
    prefix = tmp_path / "score"
    args = [
        "--incumbent",
        "/fixture/incumbent.h5",
        "--candidate",
        "/fixture/candidate.h5",
        "--ledger-facts",
        "/fixture/feed",
        "--out-prefix",
        str(prefix),
        "--congressional-district-vintage-crosswalk",
        "/fixture/crosswalk.parquet",
        "--workers",
        "1" if execution == "sequential" else "2",
    ]
    if population != "filers":
        args.extend(["--soi-population", population])
    assert module.main(args) == 0
    assert len(started) == (2 if execution == "in-process" else 0)
    report = json.loads(prefix.with_suffix(".json").read_text())
    assert report["yardstick"]["soi_population"] == population
    for name, filer_weight, nonfiler_weight in (
        ("incumbent", 10, 20),
        ("candidate", 20, 10),
    ):
        rows = report["artifacts"][name]["fiscal"]["targets"]
        included = nonfiler_weight if population == "all-tax-units" else 0
        assert {row["name"]: row["actual"] for row in rows} == {
            "returns": filer_weight + included,
            "agi": 100 * filer_weight + 300 * included,
        }
    assert population in prefix.with_suffix(".md").read_text()
    assert json.loads(capsys.readouterr().out)["soi_population"] == population


# ---------------------------------------------------------------------------
# BEA's employer premium target (microcosm#2345)
# ---------------------------------------------------------------------------


def _with_employer_premiums(frame):
    """The tiny frame after the premium stage: household 1 holds a worker's
    policy, and household 2 a retiree's and no worker's."""

    frame = frame.with_columns(
        "person",
        NOW_OWNGRP=np.asarray([1, 1]),
        NOW_HIPAID=np.asarray([2, 2]),
        NOW_GRPFTYP=np.asarray([2, 2]),
        NOW_GRPFTYP2=np.asarray([3, 3]),
        PEMLR=np.asarray([1, 5]),
        NOEMP=np.asarray([6, 0]),
        PEIO1COW=np.asarray([4, 0]),
    )
    return with_us_esi_premium_inputs(frame, seed=0, time_period=2024)


def _employer_premium_scoring(module, monkeypatch, tmp_path, *, before_the_stage=()):
    """Score two files on a returns target and BEA's employer premium target.

    Target compilation, the yardstick and the column check are the tool's own;
    the engine, the feed and the loader are stand-ins. ``before_the_stage``
    names the files without the premium stage's columns. Returns the files'
    frames and a function that runs the command on them.
    """

    from test_support.microcosm_build import (
        us_batched_target_materialization as helpers,
    )

    release = module.release
    materialize = release._materialize_target_frame_and_rows
    _patch_release_seams(module, monkeypatch)
    monkeypatch.setattr(release, "_materialize_target_frame_and_rows", materialize)
    _install_soi_fixture_engine(module, monkeypatch)
    monkeypatch.setattr(module, "WorkerPool", _in_process_pool())

    frames = {}
    for name, weights in (("incumbent", [10.0, 20.0]), ("candidate", [25.0, 5.0])):
        frame = _tiny_frame(measure_values=(100.0, 300.0)).with_columns(
            "tax_unit",
            would_file_taxes_voluntarily=[True, False],
            takes_up_aca_if_eligible=[False, False],
        )
        if name not in before_the_stage:
            frame = _with_employer_premiums(frame)
        frames[name] = frame.with_weights(
            "household",
            Weights(np.asarray(weights), WeightKind.CALIBRATED),
            mass="conserve",
        )
        with pd.HDFStore(tmp_path / f"{name}.h5", mode="w") as store:
            for entity in ("person", "household"):
                columns = frames[name].table(entity).columns
                store.put(entity, pd.DataFrame({column: [0.0] for column in columns}))

    def load(path, **kwargs):
        artifact = _fixture_artifact(
            module,
            sha256=("a" if path.stem == "incumbent" else "b") * 64,
            measure_values=(100.0, 300.0),
        )
        return replace(artifact, frame=frames[path.stem])

    registry = TargetRegistry(
        [
            helpers._soi("returns", "count"),
            helpers._spec(
                "employer_premiums",
                "bea",
                {
                    "materializer": release.ESI_ANCHOR_UNIVERSE_MATERIALIZER,
                    "measure_mode": "sum",
                },
            ),
        ],
        country="us",
    )
    facts, crosswalk = tmp_path / "facts.jsonl", tmp_path / "crosswalk.csv"
    facts.write_text("{}")
    crosswalk.write_text("fixture")
    monkeypatch.setattr(module, "load_artifact", load)
    for seam, stand_in in {
        "load_ledger_consumer_artifact": lambda path: SimpleNamespace(facts=()),
        "load_congressional_district_vintage_crosswalk": lambda path: None,
        "compile_us_fiscal_target_registry": lambda facts, **options: registry,
        "_national_gate_verdict": lambda *_: SimpleNamespace(passed=True, failures=()),
        "_git_output": lambda *_: "f" * 40,
        "_package_or_workspace_version": lambda name: "fixture",
    }.items():
        monkeypatch.setattr(release, seam, stand_in)
    prefix = tmp_path / "score"

    def score(*options):
        arguments = {
            "--incumbent": tmp_path / "incumbent.h5",
            "--candidate": tmp_path / "candidate.h5",
            "--ledger-facts": facts,
            "--congressional-district-vintage-crosswalk": crosswalk,
            # One household a slice, so a slice holds the retiree's policy alone.
            "--maximum-microsim-batch-size": 1,
            "--out-prefix": prefix,
        }
        argv = [str(item) for pair in arguments.items() for item in pair]
        assert module.main([*argv, *options]) == 0
        return json.loads(prefix.with_suffix(".json").read_text())

    return frames, score


@pytest.mark.parametrize("workers", ["1", "2"])
def test_a_slice_of_a_retirees_policy_alone_takes_the_files_scale_factor(
    monkeypatch, tmp_path, workers
) -> None:
    """The scorer's estimate is the total that the release gate reports for the
    whole file, though its last slice holds no worker's policy."""

    module = _load_head_to_head_module()
    frames, score = _employer_premium_scoring(module, monkeypatch, tmp_path)

    report = score("--workers", workers)

    registry = report["yardstick"]["fiscal_registry"]
    assert registry["leave_out_employer_premium_target"] is False
    assert registry["left_out_targets"] == []
    totals = []
    for name, frame in frames.items():
        rows = report["artifacts"][name]["fiscal"]["targets"]
        actual = {row["name"]: row["actual"] for row in rows}["employer_premiums"]
        gate = module.release.us_esi_premiums_anchor_gate(frame, time_period=2024)
        assert actual == pytest.approx(
            gate.details["anchor_universe_employer_total"], rel=1e-12
        )
        totals.append(actual)
    assert totals[0] != pytest.approx(totals[1], rel=1e-3)


@pytest.mark.parametrize("lacking", ["incumbent", "candidate"])
def test_a_file_without_the_premium_columns_is_refused(
    monkeypatch, tmp_path, lacking
) -> None:
    module = _load_head_to_head_module()
    _, score = _employer_premium_scoring(
        module, monkeypatch, tmp_path, before_the_stage=(lacking,)
    )
    with pytest.raises(
        ValueError,
        match=f"{lacking} cannot be scored on BEA's employer premium target: .*lacks",
    ):
        score()


def test_the_employer_premium_target_is_left_out_for_both_files_and_recorded(
    monkeypatch, tmp_path
) -> None:
    module = _load_head_to_head_module()
    _, score = _employer_premium_scoring(
        module, monkeypatch, tmp_path, before_the_stage=("incumbent",)
    )

    report = score("--leave-out-employer-premium-target")

    registry = report["yardstick"]["fiscal_registry"]
    assert registry["leave_out_employer_premium_target"] is True
    assert registry["target_count"] == 1
    [left_out] = registry["left_out_targets"]
    assert left_out["name"] == "employer_premiums"
    assert "employer_sponsored_insurance_premiums, NOW_OWNGRP" in left_out["reason"]
    for name in ("incumbent", "candidate"):
        rows = report["artifacts"][name]["fiscal"]["targets"]
        assert [row["name"] for row in rows] == ["returns"]
    markdown = (tmp_path / "score.md").read_text()
    assert "Left out for both artifacts: `employer_premiums`, because" in markdown


@pytest.mark.parametrize(
    ("before_the_stage", "refusal"),
    [
        # Nothing to leave out: the incumbent can be scored on the target.
        ((), "incumbent.h5 holds them all"),
        (("candidate",), "incumbent.h5 holds them all"),
        # A new build must give the target.
        (("incumbent", "candidate"), "candidate.h5 lacks employer_sponsored"),
    ],
)
def test_the_employer_premium_target_is_left_out_for_an_old_incumbent_alone(
    monkeypatch, tmp_path, before_the_stage, refusal
) -> None:
    module = _load_head_to_head_module()
    _, score = _employer_premium_scoring(
        module, monkeypatch, tmp_path, before_the_stage=before_the_stage
    )

    def load(path, **kwargs):
        pytest.fail("a file was loaded for a refused option")

    monkeypatch.setattr(module, "load_artifact", load)
    with pytest.raises(ValueError, match=refusal):
        score("--leave-out-employer-premium-target")
    manifest = tmp_path / "pool.manifest.json"
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="not the pool manifest"):
        module._employer_premium_target_reason(manifest, None)
