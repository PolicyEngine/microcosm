"""The resource plan a build command runs under, recorded as run metadata.

Tracker tasks 1.8 · 4 and 3.2 · 1. Each run of a build command that records
one (the national release's build and certification, the local-area release,
the base and the ACS staging command; the household build and the
calibration are to record one too, with their household recipe) records what
it was allowed to use and the counts it set, once per run, so a planner
(tracker task 2.6) can size workers from measured costs
(:mod:`microcosm.build.stage_cost_model`) and the plan they ran under:

- ``machine``: the memory and cores the build may plan with
  (:func:`microcosm.build.host_resources.resource_budget`), and where each
  reading came from;
- ``memory_budget`` and ``max_cores``: the ``--memory-budget`` and
  ``--max-cores`` settings, each with its source (the option, its variable, or
  the default), and ``cores``, the usable cores at most ``--max-cores``;
- ``threads``: ``MICROCOSM_THREADS`` and the value of every thread variable the
  build commands fill (``tools/us_build_thread_environment.py``), as the
  libraries read them, ``None`` when unset;
- ``qrf``: the QRF fit jobs and prediction workers, as the QRF would start
  with them, and how each was found
  (:mod:`microcosm.build.qrf_thread_controls`, which the primary-QRF
  worker's binding reads too);
- ``batch_size``: the command's batch or chunk option and its value;
- ``post_export_workers``: the pooled-stage planner's plan for post-export
  scoring (:mod:`microcosm.build.pool_planner`, tracker task 2.6 · 2), when
  the run scores the written H5;
- ``sample``: the fraction of the households a run on a sample built on, and
  how many households that is when known (:class:`SampleSize`); a full-size
  run records none;
- ``household_limit``: the cap a smoke run put on the households it read,
  with the option that set it (:class:`HouseholdLimit`); a run without one
  records none;
- ``household_recipe``: when the command passes one, the survey years and
  the copies of each household its households were made from
  (:class:`HouseholdRecipe`), which key its figures in the cost model; a
  command that passes none records none.

Building a plan loads no country's build module, so any build can call it.

The plan is run metadata (decision 1.1 · 1): no output and no output
comparison depends on it. It goes in the run's first telemetry event
(``details.identity.resource_plan``), in the release's build record and
manifests, and, for commands that write no manifest, in a file beside their
outputs. A command whose stages can run in separate invocations keeps one
entry per invocation in such a file (:class:`InvocationPlans`), listing the
stages that invocation finished, so each stage keeps the plan of the
invocation that produced its results.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from microcosm.build import host_resources
from microcosm.build.qrf_thread_controls import audit_thread_controls

__all__ = [
    "INVOCATION_PLANS_SCHEMA_VERSION",
    "RESOURCE_PLAN_SCHEMA_VERSION",
    "THREAD_SETTING",
    "THREAD_VARIABLES",
    "BatchSize",
    "HouseholdLimit",
    "HouseholdRecipe",
    "InvocationPlans",
    "SampleSize",
    "invocation_plans",
    "merged_invocations",
    "read_invocation_plans",
    "record_invocation_plan",
    "resource_plan",
]

RESOURCE_PLAN_SCHEMA_VERSION: Final = 1
INVOCATION_PLANS_SCHEMA_VERSION: Final = 1

#: The one thread count of the build commands that fill
#: :data:`THREAD_VARIABLES` from it.
THREAD_SETTING: Final = "MICROCOSM_THREADS"
#: The variables the build commands fill from the thread count
#: (``FILLED_VARIABLES`` in ``tools/us_build_thread_environment.py``, which a
#: test holds this to), and numexpr's maximum, which a count above 64 fills.
THREAD_VARIABLES: Final = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
    "NUMEXPR_MAX_THREADS",
)

#: Where a setting came from when neither its option nor its variable is set.
DEFAULT_SOURCE: Final = "default"


@dataclass(frozen=True)
class BatchSize:
    """A command's batch or chunk option and the value its run uses.

    Attributes:
        option: The option's name, such as ``--hh-chunk``.
        value: Its value; ``None`` when the option takes none.
    """

    option: str
    value: int | None

    def record(self) -> dict[str, object]:
        return {"option": self.option, "value": self.value}


@dataclass(frozen=True)
class SampleSize:
    """The sample a run built on, for a run on part of its households.

    The per-stage cost model (tracker task 2.6 · 1) keeps a sample run's
    figures apart from full-size runs'; a run whose plan records no sample is
    full-size.

    Attributes:
        fraction: The fraction of the households the run built on, above 0
            and below 1.
        households: How many households the sample holds, ``None`` when the
            run does not know before it loads them.
    """

    fraction: float
    households: int | None = None

    def __post_init__(self) -> None:
        fraction = self.fraction
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, int | float)
            or not 0 < fraction < 1
        ):
            raise ValueError(
                f"A sample's fraction is above 0 and below 1, not {fraction!r}."
            )
        households = self.households
        if households is not None and (
            isinstance(households, bool)
            or not isinstance(households, int)
            or households < 0
        ):
            raise ValueError(
                f"A sample's household count is a whole number, not {households!r}."
            )

    def record(self) -> dict[str, object]:
        return {"fraction": float(self.fraction), "households": self.households}


@dataclass(frozen=True)
class HouseholdLimit:
    """A smoke run's cap on the households it reads, as its option sets it.

    The per-stage cost model (tracker task 2.6 · 1) leaves such a run out:
    its figures are not a full build's, and no fraction says how much
    smaller it is.

    Attributes:
        option: The option that set the cap, such as
            ``--asec-max-households``. A cap an input file was built with
            names that input first, as in ``staging --max-households``.
        households: The value it was given. The plan records the value as
            given, so it never stops a build; the command checks it.
    """

    option: str
    households: int

    def __post_init__(self) -> None:
        households = self.households
        if isinstance(households, bool) or not isinstance(households, int):
            raise ValueError(
                f"A household limit is a whole number, not {households!r}."
            )

    def record(self) -> dict[str, object]:
        return {"option": self.option, "households": self.households}


def _whole_number_of_one_or_more(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


@dataclass(frozen=True)
class HouseholdRecipe:
    """What a build's households were made from: the survey years read and
    the copies made of each household.

    The per-stage cost model (tracker task 3.2 · 1) keys the figures of a
    build that records one by both: steps before the copies are made cost by
    the survey years, and later ones by years times copies, so 15 copies of
    one year and 5 copies of three years are different builds.

    Attributes:
        survey_years: How many survey years were read, 1 or more.
        household_copies: How many copies were made of each household, 1 or
            more.
    """

    survey_years: int
    household_copies: int

    def __post_init__(self) -> None:
        for name in ("survey_years", "household_copies"):
            value = getattr(self, name)
            if not _whole_number_of_one_or_more(value):
                raise ValueError(
                    f"A household recipe's {name} is a whole number of 1 or more, "
                    f"not {value!r}."
                )

    def record(self) -> dict[str, object]:
        return {
            "survey_years": self.survey_years,
            "household_copies": self.household_copies,
        }


def _setting_source(
    options: object | None,
    attribute: str,
    option: str,
    variable: str,
    environment: Mapping[str, str],
) -> str:
    """The option when the command was given it, else the variable when it is
    set, else the default. A given option has already been copied into its
    variable (``host_resources.apply_resource_options``)."""
    if getattr(options, attribute, None) is not None:
        return option
    if environment.get(variable, "") != "":
        return variable
    return DEFAULT_SOURCE


def _qrf_workers() -> dict[str, object]:
    """The QRF fit jobs and prediction workers this process would start the
    QRF with; a setting the QRF would refuse is recorded as the refusal, since
    the plan never stops a build."""
    try:
        return audit_thread_controls()
    except ValueError as error:
        return {"error": str(error)}


def resource_plan(
    budget: host_resources.ResourceBudget,
    *,
    options: object | None = None,
    environment: Mapping[str, str] | None = None,
    batch_size: BatchSize | None = None,
    post_export_workers: Mapping[str, object] | None = None,
    sample: SampleSize | None = None,
    household_limit: HouseholdLimit | None = None,
    household_recipe: HouseholdRecipe | None = None,
) -> dict[str, object]:
    """The plan of one run, as JSON-ready run metadata.

    Args:
        budget: The run's :class:`~microcosm.build.host_resources.ResourceBudget`.
        options: The command's parsed arguments, to tell an option from its
            variable; ``None`` for a run that takes no resource options.
        environment: The environment the thread counts and the settings'
            sources are read from; this process's by default. The QRF's
            figures are always this process's, as the QRF reads them.
        batch_size: The command's batch or chunk option, ``None`` for a
            command that has none.
        post_export_workers: The post-export scoring plan of the pooled-stage
            planner (``PooledStagePlan.record()``, tracker task 2.6 · 2):
            its workers, their caps, and where its figures came from, for a
            run that scores the written H5.
        sample: The sample a run on part of its households built on; a
            full-size run records none.
        household_limit: The cap a smoke run put on the households it read;
            a run without one records none.
        household_recipe: The survey years and household copies the build's
            households were made from; a command that passes none records
            none.
    """
    environment = os.environ if environment is None else environment
    plan: dict[str, object] = {
        "schema_version": RESOURCE_PLAN_SCHEMA_VERSION,
        "machine": {
            "total_memory_bytes": budget.total_memory_bytes,
            "memory_source": budget.memory_source,
            "usable_cores": budget.usable_cores,
            "cores_source": budget.cores_source,
        },
        "memory_budget": {
            "setting": budget.memory_budget.text,
            "bytes": budget.memory_budget_bytes,
            "source": _setting_source(
                options,
                "memory_budget",
                host_resources.MEMORY_BUDGET_OPTION,
                host_resources.MEMORY_BUDGET_VARIABLE,
                environment,
            ),
        },
        "max_cores": {
            "setting": budget.max_cores,
            "source": _setting_source(
                options,
                "max_cores",
                host_resources.MAX_CORES_OPTION,
                host_resources.MAX_CORES_VARIABLE,
                environment,
            ),
        },
        "cores": budget.cores,
        "threads": {
            name: environment.get(name) for name in (THREAD_SETTING, *THREAD_VARIABLES)
        },
        "qrf": _qrf_workers(),
        "batch_size": None if batch_size is None else batch_size.record(),
    }
    if post_export_workers is not None:
        plan["post_export_workers"] = dict(post_export_workers)
    if sample is not None:
        plan["sample"] = sample.record()
    if household_limit is not None:
        plan["household_limit"] = household_limit.record()
    if household_recipe is not None:
        plan["household_recipe"] = household_recipe.record()
    return plan


# --------------------------------------------------------------------------- #
# One entry per invocation, for commands whose stages run separately           #
# --------------------------------------------------------------------------- #


def _same_invocation(entry: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    return (entry.get("started_at"), entry.get("telemetry_run_id")) == (
        other.get("started_at"),
        other.get("telemetry_run_id"),
    )


def merged_invocations(
    earlier: Sequence[Mapping[str, Any]], latest: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """``earlier`` with ``latest``'s stages added: to its own invocation's
    entry (the same start and telemetry run) when there is one, else as a new
    entry at the end. A stage ``latest`` finished is taken from any other
    entry that finished it before, and an entry left with no stages is
    dropped, so each stage keeps the plan of the invocation that finished it
    last."""
    taken = list(dict.fromkeys(latest["stages"]))
    merged: list[dict[str, Any]] = []
    added = False
    for entry in earlier:
        if _same_invocation(entry, latest):
            stages = [*entry["stages"], *(s for s in taken if s not in entry["stages"])]
            merged.append({**entry, "stages": stages})
            added = True
            continue
        stages = [stage for stage in entry["stages"] if stage not in taken]
        if stages:
            merged.append({**entry, "stages": stages})
    if not added:
        merged.append({**latest, "stages": taken})
    return merged


def _well_formed(entries: object) -> bool:
    return isinstance(entries, list) and all(
        isinstance(entry, dict)
        and isinstance(entry.get("stages"), list)
        and all(isinstance(stage, str) for stage in entry["stages"])
        for entry in entries
    )


def _refuse_constant(name: str) -> object:
    raise ValueError(f"{name} is not strict JSON")


def read_invocation_plans(path: Path | str) -> list[dict[str, Any]]:
    """The entries ``path`` holds, in the order they were recorded; none when
    it does not exist.

    A file that cannot be read as entries is reported on standard error and
    read as none, so a damaged record of run metadata never stops a build;
    the next record replaces it.
    """
    path = Path(path)
    if not path.exists():
        return []
    try:
        # Strict JSON, as the file is written: a NaN another program wrote
        # would make the next write refuse the file.
        document = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=_refuse_constant
        )
    except (OSError, ValueError) as error:
        print(
            f"warning: the resource plans in {path} cannot be read ({error}); "
            "they are left out, and replaced when the next plan is recorded.",
            file=sys.stderr,
            flush=True,
        )
        return []
    entries = (
        document.get("invocations")
        if isinstance(document, dict)
        and document.get("schema_version") == INVOCATION_PLANS_SCHEMA_VERSION
        else None
    )
    if not _well_formed(entries):
        print(
            f"warning: {path} does not hold resource plans of schema "
            f"{INVOCATION_PLANS_SCHEMA_VERSION}; they are left out, and replaced "
            "when the next plan is recorded.",
            file=sys.stderr,
            flush=True,
        )
        return []
    return entries


def invocation_plans(entries: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    """The document a plans file holds, and the block a manifest carries."""
    return {
        "schema_version": INVOCATION_PLANS_SCHEMA_VERSION,
        "invocations": [dict(entry) for entry in entries],
    }


def _entries_with(
    path: Path,
    plan: Mapping[str, object],
    *,
    stages: Sequence[str],
    telemetry_run_id: str | None,
    started_at: str,
    replaces_earlier: bool,
) -> list[dict[str, Any]]:
    latest = {
        "stages": [str(stage) for stage in stages],
        "started_at": started_at,
        "telemetry_run_id": telemetry_run_id,
        "plan": dict(plan),
    }
    earlier = read_invocation_plans(path)
    if replaces_earlier:
        earlier = [entry for entry in earlier if _same_invocation(entry, latest)]
    return merged_invocations(earlier, latest)


def record_invocation_plan(
    path: Path | str,
    plan: Mapping[str, object],
    *,
    stages: Sequence[str],
    telemetry_run_id: str | None = None,
    started_at: str | None = None,
    replaces_earlier: bool = False,
) -> list[dict[str, Any]]:
    """Add this invocation's ``plan`` to the plans file at ``path``, and
    return the entries it then holds.

    ``stages`` are stages the invocation finished, ``started_at`` its start
    (now by default) and ``telemetry_run_id`` the telemetry run its figures
    went to; together they name the invocation, whose entry a later call adds
    to. With ``replaces_earlier`` the other invocations' entries go: they
    belong to an earlier build. The file is replaced in one rename, so a
    reader never sees part of it, and a failed write leaves no staged file.
    """
    path = Path(path)
    entries = _entries_with(
        path,
        plan,
        stages=stages,
        telemetry_run_id=telemetry_run_id,
        started_at=started_at or datetime.now(UTC).isoformat(),
        replaces_earlier=replaces_earlier,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.tmp")
    try:
        staged.write_text(
            json.dumps(invocation_plans(entries), indent=1, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(staged, path)
    except BaseException:
        # The cleanup's own failure must not hide the original error.
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)
        raise
    return entries


class InvocationPlans:
    """One invocation's entry in a plans file, added to as the invocation
    finishes each stage (:func:`record_invocation_plan`).

    An invocation that finishes nothing, because its own checks refused it or
    its first stage failed, leaves no entry, and takes no stage from the run
    that finished it. ``replaces_earlier`` marks an invocation that builds
    anew (the base's run with nothing finished yet): once it finishes a
    stage, the entries of the build before it go. A file that cannot be
    written is reported on standard error: the plan never stops a build.
    """

    def __init__(
        self,
        path: Path | str,
        plan: Mapping[str, object],
        *,
        telemetry_run_id: str | None = None,
        started_at: str | None = None,
        replaces_earlier: bool = False,
    ) -> None:
        self.path = Path(path)
        self.plan = dict(plan)
        self.telemetry_run_id = telemetry_run_id
        self.started_at = started_at or datetime.now(UTC).isoformat()
        self.replaces_earlier = replaces_earlier

    def entries_after(self, stages: Sequence[str]) -> list[dict[str, Any]]:
        """The entries the file would hold once this invocation adds
        ``stages``, read without writing: for a stage whose own output
        records them before it finishes (the local-area package stage's
        manifests)."""
        return _entries_with(
            self.path,
            self.plan,
            stages=stages,
            telemetry_run_id=self.telemetry_run_id,
            started_at=self.started_at,
            replaces_earlier=self.replaces_earlier,
        )

    def add(self, stages: Sequence[str]) -> None:
        """Add ``stages`` to this invocation's entry; nothing for none."""
        if not stages:
            return
        try:
            record_invocation_plan(
                self.path,
                self.plan,
                stages=stages,
                telemetry_run_id=self.telemetry_run_id,
                started_at=self.started_at,
                replaces_earlier=self.replaces_earlier,
            )
        except (OSError, ValueError) as error:
            print(
                f"warning: the resource plan could not be written to {self.path} "
                f"({error}); the build goes on without it.",
                file=sys.stderr,
                flush=True,
            )
