"""Loaders for the ACS local release chain's two tools, and the check runs the
release tool's steps open.

``tools/`` is not a package, so tests in more than one category load the
tools by path through these helpers.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from test_support.paths import paths_for

if TYPE_CHECKING:
    from microcosm.build.check_run import CheckRun

_TOOLS = paths_for("microcosm-build").repository / "tools"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tool_module() -> ModuleType:
    """``tools/build_us_acs_local_release.py``, freshly executed."""

    return _load("build_us_acs_local_release")


def load_staging_builder_module() -> ModuleType:
    """``tools/build_us_acs_multispine_base.py``, the staging shim."""

    return _load("build_us_acs_multispine_base")


# ---------------------------------------------------------------------------
# The release tool's check runs (the local part of us/checks.json)
# ---------------------------------------------------------------------------


def passing_self_employment_identity(*_args, **_kwargs):
    """A stand-in for the release tool's ``_require_acs_self_employment_identity``
    in a test whose fixture it does not check.

    A passing verdict, since the binding of the check reads its result: a
    stand-in that returns nothing fails the entry closed.
    """

    from microcosm.build.gates import GateResult

    return GateResult(name="acs_self_employment_identity", passed=True)


def _passing_registry(failing_checks: frozenset[str] = frozenset()):
    """A binding under each check name the ``local`` entries name, with
    which every entry passes on no evidence, but the entries of
    ``failing_checks``, which fail."""

    from microcosm.build.gate_battery import FunctionBinding
    from microcosm.build.gates import GateResult
    from microcosm.build.us_runtime.battery_bindings import us_part_manifest

    entries = us_part_manifest("local").gates
    keys = frozenset(key for entry in entries for key in entry.parameters)

    def passing_binding(check: str) -> FunctionBinding:
        if check in failing_checks:
            verdict = GateResult(
                name=check, passed=False, failures=(f"{check}: stand-in failure",)
            )
        else:
            verdict = GateResult(name=check, passed=True)
        return FunctionBinding(check, lambda **_: verdict, parameter_keys=keys)

    return {
        check: passing_binding(check) for check in {entry.gate for entry in entries}
    }


def save_passing_local_check_results(
    checkpoint_dir: Path | str,
    steps: Iterable[str] = ("materialize", "calibrate", "finalize"),
    *,
    block_v1: bool = False,
    failing: Iterable[str] = (),
) -> None:
    """Save, under ``checkpoint_dir``, the check results ``steps`` save when
    every check they run passes, as each step's process would.

    A test that runs a later step on a checkpoint whose earlier steps it never
    ran calls it, since a full build cannot ship without them. ``block_v1`` is
    the staging's location rule: on legacy staging finalize does not run the
    block location. The entries ``failing`` names fail instead, saved as a
    ``--checks report`` step saves them.
    """

    from microcosm.build.check_run import (
        CHECK_RESULTS_FILENAME,
        STEP_CHECK_RESULTS_DIRECTORY,
        open_check_run,
        run_stage,
    )
    from microcosm.build.us_runtime.battery_bindings import us_part_manifest
    from microcosm.data.contract import US_LOCAL_RELEASE_ID
    from test_support.microcosm_build.us_local_check_places import (
        US_LOCAL_FINALIZE_STAGE,
        step_stages,
    )

    conditions = {"staging_location_rule_block_v1": block_v1}
    directory = Path(checkpoint_dir)
    failing_ids = frozenset(failing)
    entries = {entry.id: entry for entry in us_part_manifest("local").gates}
    failing_checks = frozenset(entries[entry_id].gate for entry_id in failing_ids)
    for step in steps:
        with open_check_run(
            us_part_manifest("local"),
            "local",
            release_id=US_LOCAL_RELEASE_ID,
            results_path=directory / CHECK_RESULTS_FILENAME,
            save_path=directory / STEP_CHECK_RESULTS_DIRECTORY / f"{step}.json",
            registry=_passing_registry(failing_checks),
            release_candidate=True,
            conditions=conditions,
            mode="report" if failing_ids else "enforce",
        ) as check_run:
            finalize = step == "finalize"
            for stage in step_stages(step, conditions):
                run_stage(
                    stage, decide_at=US_LOCAL_FINALIZE_STAGE if finalize else None
                )
            if finalize:
                run_stage(US_LOCAL_FINALIZE_STAGE)
            check_run.save()


@contextmanager
def open_local_check_run(
    tool: ModuleType,
    directory: Path | str,
    *,
    release_candidate: bool = False,
    block_v1: bool = False,
    waivers: Mapping[str, tuple[str, ...]] | None = None,
) -> Iterator[CheckRun]:
    """Open a ``local`` check run over ``tool``'s checks, for a test that calls
    one of its check places outside the step that opens one.

    A sample build by default, so a stage the call leaves out does not stop
    it; its results go under ``directory``. Each stage runs once per check
    run, so a test that calls a place again opens a new one.
    """

    from microcosm.build.check_run import CHECK_RESULTS_FILENAME, open_check_run
    from microcosm.build.us_runtime.battery_bindings import us_part_manifest

    with open_check_run(
        us_part_manifest("local"),
        "local",
        release_id=tool.US_LOCAL_RELEASE_ID,
        results_path=Path(directory) / CHECK_RESULTS_FILENAME,
        tool=vars(tool),
        release_candidate=release_candidate,
        conditions={"staging_location_rule_block_v1": block_v1},
        waivers=waivers,
    ) as check_run:
        yield check_run


def write_staging_file(path: Path, frame) -> str:
    """Write ``frame`` to ``path`` as a staging H5 and return its SHA-256.

    The take-up steps' engine runs read their household batches from the
    staging H5 (tracker task 3.1 · 7), so a test that runs them on a frame
    writes the frame first and hands the context the file.
    """

    import hashlib

    from microcosm.build.us_runtime.h5_io import (
        LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
        write_nullable_us_h5,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    write_nullable_us_h5(
        frame, path, period=2024, artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def staging_households_of(
    tool: ModuleType, frame, directory: Path
) -> Iterator[tuple[object, Path]]:
    """``frame`` written as the staging H5 ``staging.h5`` in ``directory``,
    open to be read some households at a time, and the file's path.

    The county income pass and the engine pass's chunks read every column
    the staging H5 stores for their households from the open file (tracker
    task 3.1 · 8), so a test that runs them on a frame writes the frame
    first and hands them the reader. A frame holding every column it was
    written with gets its own cells back.
    """

    staging_h5 = Path(directory) / "staging.h5"
    staging_sha256 = write_staging_file(staging_h5, frame)
    with tool._open_staging_households(
        staging_h5, expected_sha256=staging_sha256
    ) as staging:
        yield staging, staging_h5


def materialize_chunked_from_staging(
    tool: ModuleType, frame, specs, directory: Path, **options
):
    """``materialize_chunked`` on ``frame``, written as the staging H5 its
    chunks read their columns from (:func:`staging_households_of`), in a new
    directory inside ``directory`` that also holds the chunk files while the
    run lasts; ``options`` are its other keywords."""

    import tempfile

    run_directory = Path(tempfile.mkdtemp(dir=directory))
    with staging_households_of(tool, frame, run_directory) as (staging, staging_h5):
        return tool.materialize_chunked(
            frame,
            specs,
            staging=staging,
            staging_h5=staging_h5,
            **{"batch_parent": run_directory, **options},
        )


def take_up_engine_runs(
    tool: ModuleType,
    frame,
    directory: Path,
    *,
    summary_path: Path,
    hh_chunk: int,
    batch_parent: Path | None = None,
    **options,
):
    """The take-up steps' context (``_TakeUpEngineRuns``) over ``frame``,
    written as the staging H5 ``staging.h5`` in ``directory``; its batch
    directories go in ``batch_parent``, by default ``directory``. ``options``
    are the context's other keywords (``workers``, ``worker_setup``,
    ``report_pool``)."""

    staging_h5 = Path(directory) / "staging.h5"
    staging_sha256 = write_staging_file(staging_h5, frame)
    return tool._TakeUpEngineRuns(
        staging_h5=staging_h5,
        staging_sha256=staging_sha256,
        summary_path=summary_path,
        hh_chunk=hh_chunk,
        batch_parent=Path(directory) if batch_parent is None else batch_parent,
        **options,
    )


def unused_take_up_engine_runs(tool: ModuleType, directory: Path, *, hh_chunk: int):
    """A take-up context for a step whose engine runs a test replaces: it
    names a staging H5 that is never read."""

    return tool._TakeUpEngineRuns(
        staging_h5=Path(directory) / "unread-staging.h5",
        staging_sha256="0" * 64,
        summary_path=Path(directory) / "unread-staging.summary.json",
        hh_chunk=hh_chunk,
        batch_parent=Path(directory),
    )


def no_formula_outputs_or_reviewed_nulls(tool: ModuleType, monkeypatch) -> None:
    """The take-up runs' preparation with nothing to do and no
    policyengine-us: no column is formula-owned, and the reviewed-null rules
    name no register entry and no engine input, so no null is counted and
    nothing is filled (what stubbing ``_formula_owned_columns`` and
    ``fill_reviewed_nulls`` did before tracker task 3.1 · 7)."""

    monkeypatch.setattr(tool, "_formula_owned_column_names", lambda columns: set())
    monkeypatch.setattr(
        tool,
        "read_reviewed_null_rules",
        lambda summary_path, **options: tool.ReviewedNullRules(
            context=tool._ReviewedNullContext({}, frozenset(), frozenset(), None),
            refusal=None,
        ),
    )


def serve_staging_frame(tool: ModuleType, monkeypatch, frame) -> None:
    """Have materialize read ``frame`` as the staging H5, for a test whose
    take-up steps are replaced: the column load gives ``frame``, and reading
    the other columns of the households it keeps gives them unchanged."""

    from contextlib import nullcontext

    monkeypatch.setattr(tool, "_load_staging_columns", lambda *_a, **_k: frame)
    monkeypatch.setattr(
        tool, "_open_staging_households", lambda *_a, **_k: nullcontext()
    )
    monkeypatch.setattr(
        tool, "_with_stored_columns", lambda _staging, selected, **_k: selected
    )
