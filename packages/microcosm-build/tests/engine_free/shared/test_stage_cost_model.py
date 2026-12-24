"""The per-stage cost model the builds plan from (tracker tasks 2.6 · 1 and
3.2 · 1).

The model is package data, ``stage_cost_model.json`` beside
:mod:`microcosm.build.stage_cost_model`. Each entry keeps the three newest
runs' readings of one stage; each figure is the largest over them, with the
run it came from. An entry no run has measured says why. A UK build's entries
are also keyed by the survey years and household copies it built from; a US
build's record neither.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from microcosm.build import stage_cost_model
from microcosm.build.pool_planner import LOCAL_AREA_STAGES
from microcosm.build.stage_cost_model import (
    LARGE_BATCHES,
    RUNS_KEPT,
    SMALL_BATCH_HOUSEHOLDS,
    SMALL_BATCHES,
    KeyedReading,
    StageCost,
    StageCostModelError,
    StageKey,
    batch_band,
    load_stage_cost_model,
    merge_readings,
    model_document,
    read_stage_cost_model_document,
    write_stage_cost_model,
)

GIB = 2**30
MACHINE = {
    "kind": "local",
    "os": "Darwin",
    "architecture": "arm64",
    "cpu_model": "Apple M5 Max",
    "logical_cpus": 18,
    "memory_total_bytes": 128 * GIB,
}
PACKAGED = Path(stage_cost_model.__file__).resolve().parent / "stage_cost_model.json"


def _reading(
    run_id: str,
    ended_at: str,
    *,
    tree_bytes: int | None = 10 * GIB,
    main_bytes: int | None = None,
    worker_bytes: int | None = None,
    one_worker_bytes: int | None = None,
    measure: str = "footprint",
    cpu_seconds: float | None = 100.0,
    wall_seconds: float | None = 60.0,
    batch_size: int | None = None,
) -> dict[str, object]:
    def peak(value: int | None) -> dict[str, object] | None:
        if value is None:
            return None
        return {"bytes": value, "measure": measure, "source": "stage_end_figures"}

    return {
        "run_id": run_id,
        "run_started_at": ended_at,
        "stage_ended_at": ended_at,
        "commit": "c" * 40,
        "machine": dict(MACHINE),
        "threads": None,
        "batch_size": batch_size,
        "tree_peak": peak(tree_bytes),
        "main_process_peak": peak(main_bytes),
        "worker_peak": peak(worker_bytes),
        "one_worker_peak": peak(one_worker_bytes),
        "cpu_seconds": (
            None
            if cpu_seconds is None
            else {"seconds": cpu_seconds, "source": "stage_end_figures"}
        ),
        "wall_seconds": wall_seconds,
    }


def _entry(
    stage: str,
    readings: list[dict[str, object]],
    *,
    pipeline: str = "us_fiscal_refresh",
    run_kind: str = "release",
    sample_fraction: float = 1.0,
    survey_years: int | None = None,
    household_copies: int | None = None,
    band: str | None = None,
    unmeasured: str | None = None,
) -> dict[str, object]:
    return {
        "pipeline": pipeline,
        "run_kind": run_kind,
        "stage": stage,
        "sample_fraction": sample_fraction,
        "survey_years": survey_years,
        "household_copies": household_copies,
        "batch_band": band,
        "pooled": band is not None,
        "unmeasured": unmeasured,
        "readings": readings,
    }


def _found(model, pipeline: str, stage: str, **key):
    """The model's entry for the stage, which must be there."""
    entry = model.find(pipeline, stage, **key)
    assert entry is not None, f"the model has no entry for {pipeline} {stage} {key}"
    return entry


def _figure(entry, name: str):
    """The entry's figure ``name``, which must be measured."""
    figure = entry.figure(name)
    assert figure is not None, f"{entry.key} has no {name}"
    return figure


def _document(*entries: dict[str, object]) -> dict[str, object]:
    return {
        "kind": "microcosm_stage_cost_model",
        "schema_version": stage_cost_model.SCHEMA_VERSION,
        "runs_kept": RUNS_KEPT,
        "entries": list(entries),
    }


# ---------------------------------------------------------------------------
# The packaged model
# ---------------------------------------------------------------------------


def test_the_package_ships_the_model_and_it_loads() -> None:
    assert PACKAGED.is_file()
    model = load_stage_cost_model()
    assert model.runs_kept == RUNS_KEPT == 3
    assert model.entries
    # Every entry keeps at most three readings, one per run.
    for entry in model.entries:
        assert len(entry.readings) <= RUNS_KEPT
        assert len({reading.run_id for reading in entry.readings}) == len(
            entry.readings
        )


def test_the_packaged_model_is_seeded_from_the_measured_release_build() -> None:
    """Seeded from the 27 November 2026 release build on the build Mac: its
    target compilation's process-tree footprint peaked at 82.0 GB."""
    model = load_stage_cost_model()
    compilation = model.find(
        "us_fiscal_refresh", "target_compilation", run_kind="release"
    )
    assert compilation is not None and compilation.measured
    tree_peak = compilation.figure("tree_peak")
    assert tree_peak is not None
    assert tree_peak.value == 82_026_701_712
    assert tree_peak.measure == "footprint"
    assert tree_peak.run_id == "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z"
    # A base step and a local-area staging stage are there too.
    assert _found(
        model, "us_puf_support_base", "primary_qrf_chain", run_kind="build"
    ).measured
    assert _found(
        model, "us_acs_multispine_staging", "build_multispine", run_kind="build"
    ).measured


LOCAL_AREA_STEPS = ("materialize", "calibrate", "qa", "finalize", "package")


def test_the_packaged_model_holds_each_local_area_release_step() -> None:
    """Tracker task 4.1 · 2: each step of the local-area release build has a
    reading from a full-size run whose steps report the main process and one
    worker at one moment, and each of ``materialize``'s pools has the memory
    of a worker at the batch sizes builds use."""
    model = load_stage_cost_model()
    for stage in LOCAL_AREA_STEPS:
        entry = _found(model, "us_acs_local_release", stage, run_kind="build")
        assert entry.measured, stage
        assert entry.unmeasured is None
        one_worker = _figure(entry, "one_worker_peak")
        assert (one_worker.measure, one_worker.source) == (
            "footprint",
            "stage_end_figures",
        ), stage
    materialize = _figure(
        _found(model, "us_acs_local_release", "materialize", run_kind="build"),
        "tree_peak",
    )
    assert materialize.run_id == "us-acs-local-release-20261204T170804Z-680e3474"
    assert (materialize.measure, materialize.source) == (
        "footprint",
        "heartbeat_readings",
    )
    for stage in LOCAL_AREA_STAGES.values():
        pool = _found(
            model,
            stage.pipeline,
            stage.name,
            run_kind=stage.run_kind,
            maximum_batch_size=20_000,
        )
        assert pool.pooled, stage.name
        assert pool.key.batch_band == LARGE_BATCHES
        worker = _figure(pool, "worker_peak")
        assert (worker.measure, worker.source) == ("footprint", "pool_report")


def test_the_model_is_at_schema_3_and_a_schema_2_file_is_refused() -> None:
    """Tracker task 3.1 · 2 added ``one_worker_peak`` to every reading and
    raised the schema by one, after tracker task 3.2 · 1 raised it to 2; the
    loader refuses the schema before."""
    assert stage_cost_model.SCHEMA_VERSION == 3
    assert json.loads(PACKAGED.read_text(encoding="utf-8"))["schema_version"] == 3
    old = _document(_entry("calibrating", [_reading("run-a", "2026-12-01T00:00:00Z")]))
    old["schema_version"] = 2
    for reading in old["entries"][0]["readings"]:
        del reading["one_worker_peak"]
    with pytest.raises(StageCostModelError, match="schema_version 2"):
        read_stage_cost_model_document(old)


def test_a_reading_s_memory_with_one_worker_is_read_written_and_merged() -> None:
    """``one_worker_peak``: the largest total, at one reading, of the build
    process and its largest child, for a pooled stage or any other."""
    assert "one_worker_peak" in stage_cost_model.FIGURE_NAMES
    model = read_stage_cost_model_document(
        _document(
            _entry(
                "materialize",
                [
                    _reading(
                        "run-b",
                        "2026-12-02T00:00:00Z",
                        main_bytes=20 * GIB,
                        one_worker_bytes=26 * GIB,
                    ),
                    _reading(
                        "run-a",
                        "2026-12-01T00:00:00Z",
                        main_bytes=21 * GIB,
                        one_worker_bytes=29 * GIB,
                    ),
                ],
                pipeline="us_acs_local_release",
                run_kind="build",
            )
        )
    )
    entry = model.entries[0]
    one_worker = _figure(entry, "one_worker_peak")
    assert (one_worker.value, one_worker.run_id, one_worker.source) == (
        29 * GIB,
        "run-a",
        "stage_end_figures",
    )
    assert entry.readings[0].one_worker_peak.bytes == 26 * GIB
    written = model_document(model)["entries"][0]["readings"][0]
    assert written["one_worker_peak"] == {
        "bytes": 26 * GIB,
        "measure": "footprint",
        "source": "stage_end_figures",
    }
    assert list(written).index("one_worker_peak") == (
        list(written).index("worker_peak") + 1
    )
    newer = _keyed(
        "materialize",
        _reading("run-c", "2026-12-03T00:00:00Z", one_worker_bytes=31 * GIB),
        pipeline="us_acs_local_release",
        run_kind="build",
    )
    _merged, changes = merge_readings(model, [newer])
    [moved] = [change for change in changes if change.figure == "one_worker_peak"]
    assert (moved.before.value, moved.after.value) == (29 * GIB, 31 * GIB)


#: The December 2026 runs whose pools the packaged model reads (tracker task
#: 4.1 · 1), a certification and a release of two different national builds.
#: Both ran with batches of 2,000 households.
POOLED_CERTIFICATION_RUN = (
    "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z-certify"
)
POOLED_RELEASE_RUN = "populace-us-2024-1ed085d-eb4962373c8b-20261216T000342Z"


def _assert_measured_by(pool: StageCost, run_id: str, worker_source: str) -> None:
    """``pool`` holds one reading, ``run_id``'s, with a worker's peak from
    ``worker_source`` and the build process's peak, both footprints."""
    assert pool.pooled
    assert pool.key.batch_band == SMALL_BATCHES
    assert pool.measured
    assert pool.unmeasured is None
    assert [reading.run_id for reading in pool.readings] == [run_id]
    worker = _figure(pool, "worker_peak")
    assert (worker.run_id, worker.measure, worker.source) == (
        run_id,
        "footprint",
        worker_source,
    )
    main = _figure(pool, "main_process_peak")
    assert (main.run_id, main.measure, main.source) == (
        run_id,
        "footprint",
        "stage_end_figures",
    )


def _assert_unmeasured_for_large_batches(pool: StageCost) -> None:
    """``pool`` holds no figure, and says that no full-size build has run
    it with batches of more than 2,000 households."""
    assert pool.pooled
    assert pool.key.batch_band == LARGE_BATCHES
    assert not pool.measured
    assert pool.readings == ()
    assert pool.figure("worker_peak") is None
    assert pool.figure("main_process_peak") is None
    assert "batches of more than 2,000 households" in pool.unmeasured


def test_the_packaged_pooled_scoring_entry_is_measured_for_the_batches_builds_use() -> (
    None
):
    """Tracker task 4.1 · 1: the certification of 16 December 2026 scored in
    the pool with batches of 2,000 households, the size national builds use,
    so that band holds one worker's and the certifying process's peak. No
    full-size build has run larger batches, so that band says so."""
    model = load_stage_cost_model()

    def scoring_pool(size: int) -> StageCost:
        return _found(
            model,
            "us_fiscal_refresh",
            "post_export_scoring",
            run_kind="certification",
            maximum_batch_size=size,
        )

    pool = scoring_pool(2_000)
    _assert_measured_by(pool, POOLED_CERTIFICATION_RUN, "stage_end_figures")
    assert round(_figure(pool, "worker_peak").value / GIB, 2) == 3.21
    assert round(_figure(pool, "main_process_peak").value / GIB, 2) == 4.30
    _assert_unmeasured_for_large_batches(scoring_pool(5_000))


#: One worker's peak in each pool that the release build plans when the pool
#: starts, in GiB, from the pool's own report.
STAGE_START_POOL_WORKER_GIB = {
    "pooled_target_compilation": 5.11,
    "december_ssi_amounts": 1.28,
    "aca_source_inputs": 1.71,
    "medicaid_eligibility": 1.65,
    "snap_eligibility": 1.55,
    "other_health_insurance_premiums": 2.35,
}


def test_the_packaged_stage_start_pool_entries_are_measured_for_the_batches_builds_use() -> (
    None
):
    """Tracker tasks 2.6 · 5 and 4.1 · 1: pooled target compilation and each
    pooled input run hold entries of their own, one for each batch band,
    beside the release's stage entries. The release of 16 December 2026
    measured them at 2,000 households; no full-size build has run larger
    batches. Target compilation's own entry, the release stage's whole,
    stays unpooled."""
    model = load_stage_cost_model()
    for stage, worker_gib in STAGE_START_POOL_WORKER_GIB.items():
        pools = {
            size: _found(
                model,
                "us_fiscal_refresh",
                stage,
                run_kind="release",
                maximum_batch_size=size,
            )
            for size in (2_000, 5_000)
        }
        _assert_measured_by(pools[2_000], POOLED_RELEASE_RUN, "pool_report")
        worker = _figure(pools[2_000], "worker_peak")
        assert round(worker.value / GIB, 2) == worker_gib, stage
        _assert_unmeasured_for_large_batches(pools[5_000])
    compilation = _found(
        model, "us_fiscal_refresh", "target_compilation", run_kind="release"
    )
    assert not compilation.pooled
    assert compilation.measured


def test_a_worker_peak_from_the_pool_s_own_report_is_read() -> None:
    """A pooled target compilation's or input run's worker peak is the
    largest footprint its pool read from any worker (the pool's report)."""
    assert "pool_report" in stage_cost_model.SOURCES
    reading = _reading(
        "pooled-run", "2026-12-10T00:00:00Z", main_bytes=30 * GIB, batch_size=2_000
    )
    reading["worker_peak"] = {
        "bytes": 5 * GIB,
        "measure": "footprint",
        "source": "pool_report",
    }
    reading["cpu_seconds"] = None
    reading["wall_seconds"] = None
    model = read_stage_cost_model_document(
        _document(_entry("pooled_target_compilation", [reading], band=SMALL_BATCHES))
    )
    worker = _figure(model.entries[0], "worker_peak")
    assert (worker.value, worker.source) == (5 * GIB, "pool_report")
    assert (
        model_document(model)["entries"][0]["readings"][0]["worker_peak"]
        == (reading["worker_peak"])
    )


def test_a_stage_the_model_lacks_is_none_and_a_sample_run_is_kept_apart() -> None:
    model = load_stage_cost_model()
    _found(model, "us_fiscal_refresh", "target_compilation", run_kind="release")
    assert model.find("us_fiscal_refresh", "no_such_stage", run_kind="release") is None
    # No 5% run has reported: the full-size figures are not a 5% run's.
    assert (
        model.find(
            "us_fiscal_refresh",
            "target_compilation",
            run_kind="release",
            sample_fraction=0.05,
        )
        is None
    )


def test_the_packaged_model_holds_us_builds_whose_entries_name_no_recipe() -> None:
    """Tracker task 3.2 · 1: the key gained the survey years and household
    copies a UK build is made of. Every packaged entry is a US build's, which
    records neither, so both are null, and a lookup that names neither finds
    the entry it found before."""
    document = json.loads(PACKAGED.read_text(encoding="utf-8"))
    assert document["schema_version"] == stage_cost_model.SCHEMA_VERSION == 3
    assert document["entries"]
    for entry in document["entries"]:
        assert (entry["survey_years"], entry["household_copies"]) == (None, None)
    model = load_stage_cost_model()
    assert {
        (entry.key.survey_years, entry.key.household_copies) for entry in model.entries
    } == {(None, None)}
    compilation = _found(
        model, "us_fiscal_refresh", "target_compilation", run_kind="release"
    )
    assert compilation.key.describe() == "us_fiscal_refresh release target_compilation"


def test_the_model_module_loaded_from_its_file_reads_the_packaged_model() -> None:
    """The planner and Route A's supervisor load it from its file, before or
    without the microcosm packages (as tools/load_host_resources.py does), so
    it imports only the standard library."""
    path = Path(stage_cost_model.__file__)
    imported: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(str(node.module).split(".")[0])
    assert imported - {"__future__"} <= set(sys.stdlib_module_names)
    specification = importlib.util.spec_from_file_location(
        "_stage_cost_model_by_path", path
    )
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    try:
        specification.loader.exec_module(module)
        loaded = module.load_stage_cost_model()
    finally:
        sys.modules.pop(specification.name, None)
    assert loaded.entries
    assert len(loaded.entries) == len(load_stage_cost_model().entries)


# ---------------------------------------------------------------------------
# Figures and batch bands
# ---------------------------------------------------------------------------


def test_each_figure_is_the_largest_over_the_kept_readings_with_its_run() -> None:
    model = read_stage_cost_model_document(
        _document(
            _entry(
                "calibrating",
                [
                    _reading(
                        "run-c",
                        "2026-12-03T00:00:00Z",
                        tree_bytes=30 * GIB,
                        cpu_seconds=500.0,
                        wall_seconds=900.0,
                    ),
                    _reading(
                        "run-b",
                        "2026-12-02T00:00:00Z",
                        tree_bytes=34 * GIB,
                        measure="rss",
                        cpu_seconds=700.0,
                        wall_seconds=600.0,
                    ),
                    _reading(
                        "run-a",
                        "2026-12-01T00:00:00Z",
                        tree_bytes=None,
                        cpu_seconds=None,
                        wall_seconds=1_200.0,
                    ),
                ],
            )
        )
    )
    entry = _found(model, "us_fiscal_refresh", "calibrating", run_kind="release")
    tree = _figure(entry, "tree_peak")
    assert (tree.value, tree.measure, tree.source, tree.run_id) == (
        34 * GIB,
        "rss",
        "stage_end_figures",
        "run-b",
    )
    assert _figure(entry, "cpu_seconds").value == 700.0
    assert _figure(entry, "cpu_seconds").run_id == "run-b"
    wall = _figure(entry, "wall_seconds")
    assert (wall.value, wall.run_id) == (1_200.0, "run-a")
    # No reading measured the main process on its own.
    assert entry.figure("main_process_peak") is None
    with pytest.raises(KeyError):
        entry.figure("peak")


@pytest.mark.parametrize(
    ("size", "band"),
    [
        (1, SMALL_BATCHES),
        (SMALL_BATCH_HOUSEHOLDS, SMALL_BATCHES),
        (SMALL_BATCH_HOUSEHOLDS + 1, LARGE_BATCHES),
        (5_000, LARGE_BATCHES),
        # A whole-file batch and a size not known plan as large batches, as
        # post-export scoring's worker peak does today.
        (0, LARGE_BATCHES),
        (None, LARGE_BATCHES),
    ],
)
def test_a_batch_size_falls_in_one_of_two_bands(size, band) -> None:
    assert batch_band(size) == band
    assert SMALL_BATCHES == f"up_to_{SMALL_BATCH_HOUSEHOLDS}"
    assert LARGE_BATCHES == f"over_{SMALL_BATCH_HOUSEHOLDS}"


def test_a_pooled_stage_is_found_by_its_batch_band() -> None:
    model = read_stage_cost_model_document(
        _document(
            _entry(
                "post_export_scoring",
                [
                    _reading(
                        "small",
                        "2026-12-04T00:00:00Z",
                        main_bytes=4 * GIB,
                        worker_bytes=4 * GIB,
                        batch_size=2_000,
                    )
                ],
                run_kind="certification",
                band=SMALL_BATCHES,
            ),
            _entry(
                "post_export_scoring",
                [
                    _reading(
                        "large",
                        "2026-12-04T00:00:00Z",
                        main_bytes=4 * GIB,
                        worker_bytes=6 * GIB,
                        batch_size=5_000,
                    )
                ],
                run_kind="certification",
                band=LARGE_BATCHES,
            ),
        )
    )

    def worker(size: int | None) -> int:
        entry = _found(
            model,
            "us_fiscal_refresh",
            "post_export_scoring",
            run_kind="certification",
            maximum_batch_size=size,
        )
        return _figure(entry, "worker_peak").value

    assert worker(2_000) == 4 * GIB
    assert worker(5_000) == 6 * GIB
    assert worker(None) == 6 * GIB


# ---------------------------------------------------------------------------
# What the loader refuses
# ---------------------------------------------------------------------------


def _valid_document() -> dict[str, object]:
    return _document(
        _entry("calibrating", [_reading("run-a", "2026-12-01T00:00:00Z")]),
        _entry(
            "post_export_scoring",
            [],
            run_kind="certification",
            band=LARGE_BATCHES,
            unmeasured="No pooled run has reported.",
        ),
    )


def _broken(change) -> dict[str, object]:
    document = copy.deepcopy(_valid_document())
    change(document)
    return document


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda doc: doc.update(kind="other"), id="another kind"),
        pytest.param(lambda doc: doc.update(schema_version=4), id="a later schema"),
        pytest.param(
            lambda doc: doc.update(schema_version=2),
            id="the schema before memory with one worker",
        ),
        pytest.param(
            lambda doc: doc.update(schema_version=1), id="the schema before the recipe"
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"][0].pop("one_worker_peak"),
            id="a reading without its memory with one worker",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].pop("survey_years"),
            id="an entry without survey years",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].update(survey_years=3),
            id="survey years without household copies",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].update(household_copies=5),
            id="household copies without survey years",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].update(survey_years=0, household_copies=5),
            id="no survey years",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].update(survey_years=1, household_copies=0),
            id="no household copies",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].update(survey_years=True, household_copies=5),
            id="a boolean for survey years",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].update(survey_years=1, household_copies=5.0),
            id="a fraction for household copies",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].update(survey_years="3", household_copies=5),
            id="text for survey years",
        ),
        pytest.param(lambda doc: doc.update(extra=1), id="an unknown key"),
        pytest.param(lambda doc: doc.update(runs_kept=4), id="another run count"),
        pytest.param(
            lambda doc: doc["entries"].append(copy.deepcopy(doc["entries"][0])),
            id="the same stage twice",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"].extend(
                _reading(f"run-{index}", "2026-11-30T00:00:00Z") for index in range(3)
            ),
            id="more readings than runs kept",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"].append(
                _reading("run-a", "2026-11-30T00:00:00Z")
            ),
            id="one run twice",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"].append(
                _reading("run-z", "2026-12-02T00:00:00Z")
            ),
            id="readings not newest first",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].update(unmeasured="why"),
            id="a measured entry with a reason it is unmeasured",
        ),
        pytest.param(
            lambda doc: doc["entries"][1].update(unmeasured=None),
            id="an unmeasured entry without a reason",
        ),
        pytest.param(
            lambda doc: doc["entries"][1].update(pooled=False),
            id="a batch band on a stage that is not pooled",
        ),
        pytest.param(
            lambda doc: doc["entries"][1].update(batch_band="up_to_3000"),
            id="an unknown batch band",
        ),
        pytest.param(
            lambda doc: doc["entries"][0].update(sample_fraction=0.0),
            id="a sample fraction of zero",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"][0].update(
                worker_peak={
                    "bytes": 1,
                    "measure": "footprint",
                    "source": "stage_end_figures",
                }
            ),
            id="a worker peak on a stage that is not pooled",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"][0]["tree_peak"].update(bytes=-1),
            id="negative bytes",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"][0]["tree_peak"].update(
                bytes=True
            ),
            id="a boolean for bytes",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"][0]["tree_peak"].update(
                measure="resident"
            ),
            id="an unknown measure",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"][0]["tree_peak"].update(
                source="a document"
            ),
            id="an unknown source",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"][0].update(
                stage_ended_at="yesterday"
            ),
            id="a time that is not one",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"][0].update(wall_seconds=-1.0),
            id="negative seconds",
        ),
        pytest.param(
            lambda doc: doc["entries"][0]["readings"][0]["machine"].update(gpu=1),
            id="an unknown machine field",
        ),
    ],
)
def test_the_loader_refuses_a_model_that_is_not_one(change) -> None:
    read_stage_cost_model_document(_valid_document())
    with pytest.raises(StageCostModelError):
        read_stage_cost_model_document(_broken(change))


def test_a_model_file_written_is_read_back_the_same(tmp_path) -> None:
    model = read_stage_cost_model_document(_valid_document())
    path = tmp_path / "model.json"
    write_stage_cost_model(model, path)
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert json.loads(text) == model_document(model)
    assert load_stage_cost_model(path) == model
    # The packaged file is written the same way, so a refresh's diff shows
    # only what moved.
    packaged = PACKAGED.read_text(encoding="utf-8")
    rewritten = tmp_path / "packaged.json"
    write_stage_cost_model(load_stage_cost_model(), rewritten)
    assert rewritten.read_text(encoding="utf-8") == packaged


# ---------------------------------------------------------------------------
# Merging new readings (the refresh tool)
# ---------------------------------------------------------------------------


def _keyed(stage: str, reading: dict[str, object], **key) -> KeyedReading:
    model = read_stage_cost_model_document(_document(_entry(stage, [reading], **key)))
    assert len(model.entries) == 1
    entry = model.entries[0]
    return KeyedReading(key=entry.key, pooled=entry.pooled, reading=entry.readings[0])


def test_merging_keeps_the_three_newest_runs_and_reports_what_moved() -> None:
    model = read_stage_cost_model_document(
        _document(
            _entry(
                "calibrating",
                [
                    _reading("run-c", "2026-12-03T00:00:00Z", tree_bytes=20 * GIB),
                    _reading("run-b", "2026-12-02T00:00:00Z", tree_bytes=40 * GIB),
                    _reading("run-a", "2026-12-01T00:00:00Z", tree_bytes=30 * GIB),
                ],
            )
        )
    )
    new = _keyed(
        "calibrating", _reading("run-d", "2026-12-04T00:00:00Z", tree_bytes=25 * GIB)
    )
    merged, changes = merge_readings(model, [new])
    entry = _found(merged, "us_fiscal_refresh", "calibrating", run_kind="release")
    assert [reading.run_id for reading in entry.readings] == ["run-d", "run-c", "run-b"]
    # run-b's 40 GiB is still among the three newest.
    assert _figure(entry, "tree_peak").value == 40 * GIB
    assert not [change for change in changes if change.figure == "tree_peak"]

    newer = _keyed(
        "calibrating", _reading("run-e", "2026-12-05T00:00:00Z", tree_bytes=22 * GIB)
    )
    again, changes = merge_readings(merged, [newer])
    entry = _found(again, "us_fiscal_refresh", "calibrating", run_kind="release")
    assert [reading.run_id for reading in entry.readings] == ["run-e", "run-d", "run-c"]
    # The 40 GiB run dropped out: the largest of the last three is 25 GiB.
    assert _figure(entry, "tree_peak").value == 25 * GIB
    moved = [change for change in changes if change.figure == "tree_peak"]
    assert len(moved) == 1
    moved = moved[0]
    assert (moved.before.value, moved.after.value) == (40 * GIB, 25 * GIB)
    assert moved.key == entry.key


def test_merging_a_run_again_replaces_its_reading() -> None:
    model = read_stage_cost_model_document(
        _document(
            _entry(
                "calibrating",
                [_reading("run-a", "2026-12-01T00:00:00Z", tree_bytes=30 * GIB)],
            )
        )
    )
    again = _keyed(
        "calibrating", _reading("run-a", "2026-12-01T00:00:00Z", tree_bytes=31 * GIB)
    )
    merged, _ = merge_readings(model, [again])
    entry = _found(merged, "us_fiscal_refresh", "calibrating", run_kind="release")
    assert [reading.run_id for reading in entry.readings] == ["run-a"]
    assert _figure(entry, "tree_peak").value == 31 * GIB


def test_merging_measures_an_unmeasured_entry_and_adds_new_stages() -> None:
    model = read_stage_cost_model_document(_valid_document())
    pooled = _keyed(
        "post_export_scoring",
        _reading(
            "pooled-run",
            "2026-12-06T00:00:00Z",
            main_bytes=5 * GIB,
            worker_bytes=6 * GIB,
            batch_size=5_000,
        ),
        run_kind="certification",
        band=LARGE_BATCHES,
    )
    new_stage = _keyed(
        "materialize",
        _reading("local-run", "2026-12-06T00:00:00Z"),
        pipeline="us_acs_local_release",
        run_kind="build",
    )
    merged, changes = merge_readings(model, [pooled, new_stage])
    pool = _found(
        merged,
        "us_fiscal_refresh",
        "post_export_scoring",
        run_kind="certification",
        maximum_batch_size=5_000,
    )
    assert pool.measured and pool.unmeasured is None
    assert _figure(pool, "worker_peak").value == 6 * GIB
    assert _found(
        merged, "us_acs_local_release", "materialize", run_kind="build"
    ).measured
    # Nothing is ever removed, and the entries stay in one order.
    assert len(merged.entries) == len(model.entries) + 1
    keys = [entry.key.sort_key() for entry in merged.entries]
    assert keys == sorted(keys)
    assert {change.figure for change in changes if change.key == pool.key} >= {
        "worker_peak",
        "main_process_peak",
    }


def test_merging_keeps_sample_fractions_and_batch_bands_apart() -> None:
    model = read_stage_cost_model_document(
        _document(
            _entry(
                "calibrating",
                [_reading("full", "2026-12-01T00:00:00Z", tree_bytes=30 * GIB)],
            )
        )
    )
    sample = _keyed(
        "calibrating",
        _reading("sample", "2026-12-02T00:00:00Z", tree_bytes=2 * GIB),
        sample_fraction=0.05,
    )
    merged, _ = merge_readings(model, [sample])
    full = _found(merged, "us_fiscal_refresh", "calibrating", run_kind="release")
    five = _found(
        merged,
        "us_fiscal_refresh",
        "calibrating",
        run_kind="release",
        sample_fraction=0.05,
    )
    assert [reading.run_id for reading in full.readings] == ["full"]
    assert [reading.run_id for reading in five.readings] == ["sample"]


UK_SPINE = {"pipeline": "uk-frs-spine", "run_kind": "spine"}


def test_builds_of_other_survey_years_or_household_copies_have_their_own_entries() -> (
    None
):
    """Tracker task 3.2 · 1: a UK build's steps before it copies its
    households cost by the survey years it reads, and later steps by years
    times copies. One year at one copy, one year at five copies and three
    years at five copies are three entries, each found by its own numbers,
    and none is a US build's entry, which names neither."""
    model = read_stage_cost_model_document(_document())
    readings = [
        _keyed(
            "spine_graph",
            _reading(run_id, f"2026-12-0{day}T00:00:00Z", tree_bytes=tree),
            survey_years=years,
            household_copies=copies,
            **UK_SPINE,
        )
        for run_id, day, years, copies, tree in (
            ("one-year-one-copy", 1, 1, 1, 4 * GIB),
            ("one-year-five-copies", 2, 1, 5, 9 * GIB),
            ("three-years-five-copies", 3, 3, 5, 21 * GIB),
        )
    ]
    merged, changes = merge_readings(model, readings)
    assert len(merged.entries) == 3
    for years, copies, run_id, tree in (
        (1, 1, "one-year-one-copy", 4 * GIB),
        (1, 5, "one-year-five-copies", 9 * GIB),
        (3, 5, "three-years-five-copies", 21 * GIB),
    ):
        entry = _found(
            merged,
            "uk-frs-spine",
            "spine_graph",
            run_kind="spine",
            survey_years=years,
            household_copies=copies,
        )
        assert [reading.run_id for reading in entry.readings] == [run_id]
        assert _figure(entry, "tree_peak").value == tree
        assert (entry.key.survey_years, entry.key.household_copies) == (years, copies)
    assert merged.find("uk-frs-spine", "spine_graph", run_kind="spine") is None
    assert (
        merged.find(
            "uk-frs-spine",
            "spine_graph",
            run_kind="spine",
            survey_years=3,
            household_copies=1,
        )
        is None
    )
    assert {change.key for change in changes} == {entry.key for entry in merged.entries}
    # The numbers are written as the file holds them, and read back the same.
    written = model_document(merged)
    assert [
        (entry["survey_years"], entry["household_copies"])
        for entry in written["entries"]
    ] == [(1, 1), (1, 5), (3, 5)]
    assert read_stage_cost_model_document(written) == merged


def test_survey_years_and_copies_sort_after_the_sample_and_name_the_entry() -> None:
    """Entries sort by pipeline, run kind and stage, a full-size run before a
    sample, then by survey years and household copies, then by batch band;
    a line of text about an entry names its numbers."""
    model = read_stage_cost_model_document(
        _document(
            _entry(
                "spine_graph",
                [_reading("three-years", "2026-12-03T00:00:00Z")],
                survey_years=3,
                household_copies=5,
                **UK_SPINE,
            ),
            _entry(
                "spine_graph",
                [_reading("sample", "2026-12-04T00:00:00Z")],
                sample_fraction=0.1,
                survey_years=1,
                household_copies=1,
                **UK_SPINE,
            ),
            _entry(
                "spine_graph",
                [_reading("one-year", "2026-12-02T00:00:00Z")],
                survey_years=1,
                household_copies=5,
                **UK_SPINE,
            ),
        )
    )
    assert [entry.readings[0].run_id for entry in model.entries] == [
        "one-year",
        "three-years",
        "sample",
    ]
    assert [entry.key.describe() for entry in model.entries] == [
        "uk-frs-spine spine spine_graph survey years 1 household copies 5",
        "uk-frs-spine spine spine_graph survey years 3 household copies 5",
        "uk-frs-spine spine spine_graph sample 0.1 survey years 1 household copies 1",
    ]


def test_a_reading_with_survey_years_and_no_copies_is_refused() -> None:
    model = read_stage_cost_model_document(_document())
    reading = _keyed("calibrating", _reading("run-b", "2026-12-02T00:00:00Z")).reading
    key = StageKey(
        pipeline="uk-frs-calibration",
        run_kind="calibration",
        stage="calibrating",
        sample_fraction=1.0,
        batch_band=None,
        survey_years=3,
        household_copies=None,
    )
    with pytest.raises(StageCostModelError):
        merge_readings(model, [KeyedReading(key=key, pooled=False, reading=reading)])


def test_merging_refuses_a_reading_that_calls_a_pooled_stage_unpooled() -> None:
    model = read_stage_cost_model_document(_valid_document())
    reading = _keyed("calibrating", _reading("run-b", "2026-12-02T00:00:00Z")).reading
    key = StageKey(
        pipeline="us_fiscal_refresh",
        run_kind="certification",
        stage="post_export_scoring",
        sample_fraction=1.0,
        batch_band=LARGE_BATCHES,
    )
    with pytest.raises(StageCostModelError):
        merge_readings(model, [KeyedReading(key=key, pooled=False, reading=reading)])
