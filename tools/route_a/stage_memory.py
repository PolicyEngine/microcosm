"""The free memory a Route A stage waits for, from the pool planner (tracker
task 2.6 · 4).

    python stage_memory.py --build-worktree DIR admission STAGE \\
        [--release-args=TEXT] [--build-record PATH]
    python stage_memory.py --build-worktree DIR check [STAGE ...] \\
        [--release-args=TEXT] [--build-record PATH]

A stage whose command runs a pooled stage (one of the pool planner's
``POOLED_STAGES``, ``microcosm.build.pool_planner``) waits until the machine
has free memory for that pool's parent process and one worker, as the planner
plans them: the largest such sum over the pooled stages the command runs, the
parent alone when the stage's workers setting says ``serial``, and never more
than the memory budget. The pool starts its other workers as memory frees up
(tracker task 2.6 · 3). Every other stage starts without waiting for memory,
and no stage waits for a whole-stage peak an earlier build measured (Anthony,
9 December 2026). ``admission`` prints a stage's figure in bytes.

``check`` reads the memory budget, plans every pooled stage the named stages
run, and prints the budget and each plan; where the planner refuses one, it
prints the refusal and exits 1, so the driver refuses the run before its first
stage. A budget setting that is not one is refused the same way, as are
planner modules or a cost model that cannot be read: each with one message.

A stage's command runs a pooled stage when the pooled stage's telemetry
pipeline and run kind are the command's (:data:`STAGE_RUNS`); the probe runs
certification's post-export scoring alone, at the probe's own batch size
(:data:`PROBE_BATCH_SIZE`). A pooled stage is planned at the largest household
batch the command scores: certification's is the one its build recorded
(``--build-record``, for a build already accepted), as certification reads
it, and otherwise the release's
``--maximum-microsim-batch-size`` in ``--release-args`` (the driver's
``RELEASE_EXTRA_ARGS``, split into words as the driver splits it; given as
``--release-args=TEXT``, since the text starts with ``--``), unknown when that
is not given.

The planner, the budget and the cost model are the build worktree's
(``--build-worktree``), loaded from their files without numpy
(``tools/load_host_resources.py``), so the driver plans with the figures the
build commit's own stages plan with. A build commit without the planner runs
no planned pool, and no stage waits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Final

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_host_resources import (  # noqa: E402
    BUILD_MODULES_RELATIVE,
    load_build_module,
)

del sys.path[0]

if TYPE_CHECKING:
    # For type checkers only: the command loads these modules from the build
    # worktree's files, without the package.
    from microcosm.build.host_resources import ResourceBudget
    from microcosm.build.pool_planner import PooledStage, PooledStagePlan
    from microcosm.build.stage_cost_model import StageCostModel

#: Every stage the Route A driver configures.
STAGES: Final = (
    "prefetch",
    "sample",
    "base",
    "preflight-base",
    "release-dry-run",
    "release",
    "sparse-release-dry-run",
    "sparse-release",
    "probe-sample",
    "probe",
    "certify",
    "preflight-release",
    # Verification, staging and upload (tracker task 3.1 · 6): none runs a
    # pooled stage.
    "verify",
    "stage-bundle",
    "upload",
    # The dense build's certification, verification, staging and upload, and
    # the US local-area build (tracker task 3.1 · 9, local_area.sh): only
    # the dense build's certification runs a pooled stage, certification's.
    "dense-certify",
    "dense-verify",
    "dense-stage-bundle",
    "dense-upload",
    "local-staging",
    "local-fills-check",
    "local-materialize",
    "local-calibrate",
    "local-qa",
    "local-finalize",
    "local-package",
    "local-verify",
    "local-stage-bundle",
    "local-upload",
)
#: The telemetry pipeline and run kind of the command a stage runs: a pooled
#: stage of the same pipeline and run kind runs in it. A stage not named here
#: runs no pooled stage. The sparse release runs the release tool as the
#: dense release does, on its L0 and refit arm.
STAGE_RUNS: Final[Mapping[str, tuple[str, str]]] = {
    "base": ("us_puf_support_base", "build"),
    "release-dry-run": ("us_fiscal_refresh", "dry_run"),
    "release": ("us_fiscal_refresh", "release"),
    "sparse-release-dry-run": ("us_fiscal_refresh", "dry_run"),
    "sparse-release": ("us_fiscal_refresh", "release"),
    "certify": ("us_fiscal_refresh", "certification"),
    "dense-certify": ("us_fiscal_refresh", "certification"),
}
#: The probe (tools/probe_us_post_export.py) runs certification's post-export
#: scoring alone.
PROBE: Final = "probe"
PROBE_POOLED_STAGE: Final = "post_export_scoring"
#: The probe's household batch size: its --batch-size default, which the
#: driver does not set (``DEFAULT_BATCH_SIZE`` there, which a test holds this
#: to).
PROBE_BATCH_SIZE: Final = 2_000
#: Certification, of the sparse build or the dense one, plans at the batch
#: size its build recorded.
CERTIFY_STAGES: Final = ("certify", "dense-certify")
#: The release's options for its largest household batch.
BATCH_SIZE_OPTIONS: Final = (
    "--maximum-microsim-batch-size",
    "--maximum-microsimulation-batch-size",
)


class StageMemoryError(ValueError):
    """A release argument or a build record this command cannot read."""


@dataclass(frozen=True)
class BuildModules:
    """The build worktree's ``host_resources``, ``stage_cost_model`` and
    ``pool_planner``, loaded from their files."""

    host_resources: ModuleType
    stage_cost_model: ModuleType
    pool_planner: ModuleType


def load_build_modules(build_worktree: Path) -> BuildModules | None:
    """The build worktree's modules; ``None`` when it has no pool planner."""
    directory = Path(build_worktree) / BUILD_MODULES_RELATIVE
    if not (directory / "pool_planner.py").is_file():
        return None
    return BuildModules(
        host_resources=load_build_module("host_resources", directory),
        stage_cost_model=load_build_module("stage_cost_model", directory),
        pool_planner=load_build_module("pool_planner", directory),
    )


def pooled_stages(planner: ModuleType, stage: str) -> list[PooledStage]:
    """The pooled stages ``stage``'s command runs."""
    if stage == PROBE:
        pooled = planner.POOLED_STAGES.get(PROBE_POOLED_STAGE)
        return [] if pooled is None else [pooled]
    run = STAGE_RUNS.get(stage)
    return [
        pooled
        for pooled in planner.POOLED_STAGES.values()
        if (pooled.pipeline, pooled.run_kind) == run
    ]


def release_batch_size(release_args: str) -> int | None:
    """The last ``--maximum-microsim-batch-size`` (or its longer spelling) in
    the release's arguments; ``None`` when there is none."""
    words = release_args.split()
    size: str | None = None
    for index, word in enumerate(words):
        name, equals, value = word.partition("=")
        if name not in BATCH_SIZE_OPTIONS:
            continue
        if not equals:
            value = words[index + 1] if index + 1 < len(words) else ""
        size = value
    if size is None:
        return None
    if not size.isascii() or not size.isdigit():
        raise StageMemoryError(
            f"RELEASE_EXTRA_ARGS gives {BATCH_SIZE_OPTIONS[0]} {size!r}, not a "
            "whole number of households."
        )
    return int(size)


def recorded_batch_size(build_record: Path) -> int | None:
    """The largest household batch a build recorded in its post-export
    scoring plan, as certification reads it; ``None`` when its plan could
    not be built or holds none."""
    try:
        record = json.loads(Path(build_record).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StageMemoryError(
            f"cannot read the build record {build_record}: {error}"
        ) from None
    plan = record.get("post_export_scoring_plan") if isinstance(record, dict) else None
    if not isinstance(plan, dict) or "error" in plan:
        return None
    size = plan.get("maximum_batch_size")
    return None if isinstance(size, bool) or not isinstance(size, int) else size


def stage_batch_size(
    stage: str, *, release_args: str, build_record: Path | None
) -> int | None:
    """The largest household batch ``stage``'s pooled stages score."""
    if stage == PROBE:
        return PROBE_BATCH_SIZE
    if stage in CERTIFY_STAGES and build_record is not None:
        return recorded_batch_size(build_record)
    return release_batch_size(release_args)


def stage_plans(
    stage: str,
    *,
    modules: BuildModules,
    budget: ResourceBudget,
    model: StageCostModel,
    environment: Mapping[str, str],
    release_args: str,
    build_record: Path | None = None,
) -> list[PooledStagePlan]:
    """The planner's plan of each pooled stage ``stage``'s command runs.

    Raises:
        PoolPlanError: The planner's refusal (the build worktree's class).
        StageMemoryError: For a batch size this command cannot read.
    """
    stages = pooled_stages(modules.pool_planner, stage)
    if not stages:
        return []
    plans = modules.pool_planner.plan_pooled_stages(
        stages,
        budget=budget,
        model=model,
        environment=environment,
        maximum_batch_size=stage_batch_size(
            stage, release_args=release_args, build_record=build_record
        ),
    )
    return list(plans.values())


def admission_bytes(plans: Sequence[PooledStagePlan], budget: ResourceBudget) -> int:
    """The free memory a stage with ``plans`` waits for: the largest planned
    parent plus one worker (the parent alone when serial), at most the
    budget; 0 with no plan."""
    largest = max(
        (
            plan.parent_peak.bytes + (0 if plan.serial else plan.worker_peak.bytes)
            for plan in plans
        ),
        default=0,
    )
    return min(largest, int(budget.memory_budget_bytes))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stage_memory.py",
        description="The free memory a Route A stage waits for, from the pool planner.",
    )
    parser.add_argument("--build-worktree", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    admission = commands.add_parser(
        "admission", help="print the free memory a stage waits for, in bytes"
    )
    admission.add_argument("stage", choices=STAGES)
    admission.add_argument("--release-args", default="")
    admission.add_argument("--build-record", type=Path)
    check = commands.add_parser(
        "check", help="plan every pooled stage the named stages run"
    )
    check.add_argument("stages", nargs="*", choices=STAGES, metavar="STAGE")
    check.add_argument("--release-args", default="")
    check.add_argument("--build-record", type=Path)
    return parser


def main(
    argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None
) -> int:
    arguments = _parser().parse_args(argv)
    environment = dict(os.environ if environ is None else environ)
    try:
        modules = load_build_modules(arguments.build_worktree)
    except (ImportError, OSError, SyntaxError) as error:
        print(
            "cannot load the pool planner from the build worktree "
            f"{arguments.build_worktree}: {error}",
            file=sys.stderr,
        )
        return 1
    if modules is None:
        if arguments.command == "admission":
            print(0)
        else:
            print(
                f"The build worktree {arguments.build_worktree} has no pool "
                "planner: no stage waits for free memory."
            )
        return 0
    refused = (
        modules.host_resources.HostResourcesError,
        modules.stage_cost_model.StageCostModelError,
        modules.pool_planner.PoolPlanError,
        StageMemoryError,
    )
    stages = [arguments.stage] if arguments.command == "admission" else arguments.stages
    try:
        budget = modules.host_resources.resource_budget(environment)
        model = modules.stage_cost_model.load_stage_cost_model()
    except refused as error:
        print(error, file=sys.stderr)
        return 1
    plans: dict[str, list[PooledStagePlan]] = {}
    problems: list[str] = []
    for stage in stages:
        try:
            plans[stage] = stage_plans(
                stage,
                modules=modules,
                budget=budget,
                model=model,
                environment=environment,
                release_args=arguments.release_args,
                build_record=arguments.build_record,
            )
        except refused as error:
            problems.append(f"{stage}: {error}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    if arguments.command == "admission":
        print(admission_bytes(plans[arguments.stage], budget))
        return 0
    print(budget.describe())
    for stage, stage_plan in plans.items():
        for plan in stage_plan:
            print(f"{stage}: {plan.describe()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
