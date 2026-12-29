"""Stand-ins for policyengine-us in the US build's pooled and serial runs.

Engine-free tests replace each place where the US release tools run
policyengine-us on one batch of households with a stand-in here:

- the six per-batch functions of the national release tool's input runs
  (``tools/build_us_fiscal_refresh_release.py``): ``_december_ssi_batch``,
  ``_medicaid_eligibility_batch``, ``_snap_eligibility_batch``,
  ``_aca_source_input_batch`` and, in ``us_runtime.other_health_insurance``,
  ``business_limit_batch`` and ``modeled_premium_batch``. The local-area tool's
  SSI, Medicaid and ACA
  take-up steps run the first, second and fourth too, and its SNAP take-up
  step the third, for each SPM unit's share of 2024's months with a benefit
  (microcosm#1712 part B);
- the local-area tool's county AGI pass on one batch, ``_soi_agi_batch``
  (``tools/build_us_acs_local_release.py``);
- the engine pass on one household chunk of the local-area materialize stage,
  the national tool's ``_materialize_target_frame_and_rows`` (the chunk
  engine).

Each stand-in computes its values from a SHA-256 digest of everything it is
handed (:func:`handed_digest`): every column of every table, with its name
and dtype, so the batch's IDs too, the batch's household weights, and any
other table it is handed. A change in one cell, one null fill, one dtype or
one weight therefore changes its values. The values also follow a few rules
that keep the take-up steps' checks passing on the fixtures here: an adult
who reports SSI is always an SSI candidate, and a person whose ``HINS4`` is 1
is always Medicaid-eligible.

The chunk engine gives each target's value on each household of the chunk.
A target that names a parent row (``cross_grain_parent``) gets its parent's
values, and every target is zero on households outside the state, district
or county its metadata names, so a district or county row split from its
parent equals the row materialized directly, as the local-area tool checks.
Every target compiles.

:func:`install_stand_ins` installs the stand-ins of the national tool in the
test's own process; :func:`install_stand_ins_in_worker` is the
``worker_setup`` hook a pool worker calls with the national tool it loaded,
since a test's monkeypatches do not reach spawned workers. A test passes
options to the stand-ins through the environment, which spawned workers
inherit. Each option names the run of a stand-in (:data:`STAND_IN_RUNS`):

- :data:`CALL_LOG`: a directory; every stand-in call appends one JSON line to
  ``<pid>.jsonl`` there: the run, the batch and the batch count (``None`` for
  the chunk engine, which is not told them), the population-aggregate
  refusal flag, the batch's household IDs and how many of them are ACS
  households, every column's dtype by ``<table>.<column>``, the SSI take-up
  cells (``None`` where the batch has no such column) and what else the
  stand-in was handed (the period and adapter of a health batch, the names
  of the ACA target tables);
- :data:`FAILURES`: JSON ``{"<run>": {"<batch>": "<message>"}}``; that batch
  raises ``ValueError(message)``, or, for the message ``"tool error"``, the
  national tool's own ``PoolReleaseIdentityMismatchError``;
- :data:`FAIL_ON_HOUSEHOLD`: a household ID; a batch that holds it raises
  ``RuntimeError``;
- :data:`REFUSE_ON_HOUSEHOLD`: a household ID; a batch that holds it raises
  ``ValueError``, as the national tool's batches do when they refuse an
  engine (one that computed a population-wide sum, for example);
- :data:`MEMORY_ONCE`: JSON ``{"run": ..., "batch": n, "marker": path}``; the
  batch raises ``MemoryError`` the first time it runs and writes the marker
  file, so its second attempt succeeds;
- :data:`UNKNOWN_IDS`: a run; its first batch returns an ID that is not in
  the frame;
- :data:`FRACTIONAL_VALUES`: ``"1"`` makes the chunk engine's values
  sevenths, so their conversion to float32 rounds;
- :data:`CHANGE`: ``"<run>:<kind>"``; that stand-in changes the first batch it
  is handed that holds an ACS household before it digests it: ``cell`` adds
  one year to one person's age, ``null`` leaves one filled cell of the
  registered flag null, and ``dtype`` stores ``age`` as float32 (the same
  values).

The module also holds the policyengine-us adapter and tax-benefit system the
materialize stage reads (:func:`install_policyengine_us`), the staging
fixture ``test_materialize_outputs_unchanged`` runs that stage on
(:func:`staging_frame`, :func:`write_staging`), a stand-in for the whole
engine pass of the materialize stage (:func:`materialize_stand_in`), and
fractional values for the fake engine of
:mod:`test_support.microcosm_build.us_batched_target_materialization`
(:func:`with_fractional_fake_values`). Every value is invented.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.other_health_insurance as other_health_insurance
from microcosm.build.serialization_dtypes import CANONICAL_STRING_DTYPE
from microcosm.build.us_runtime.acs_local_aca_take_up import (
    ACS_LOCAL_ACA_TAKE_UP_COLUMNS,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.h5_io import (
    LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    write_nullable_us_h5,
)
from microcosm.build.us_runtime.input_run_pool import (
    ACA_SOURCE_INPUT_RUN,
    DECEMBER_SSI_RUN,
    MEDICAID_ELIGIBILITY_RUN,
    OTHER_HEALTH_INSURANCE_PREMIUM_RUN,
    SE_HEALTH_LIMIT_RUN,
    SNAP_ELIGIBILITY_RUN,
)
from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SNAP_FILL_ASSET_BAND_LABELS,
    SnapFillAssetOnlyPropensity,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.frame_contents import platform_independent_floats

__all__ = [
    "ACA_TARGET_TABLES",
    "CALL_LOG",
    "CHANGE",
    "CHUNK_ENGINE_RUN",
    "COUNTY_AGI_RUN",
    "COUNTY_OVERLAPS",
    "COUNTY_POPULATIONS",
    "ENVIRONMENT_OPTIONS",
    "FAILURES",
    "FAIL_ON_HOUSEHOLD",
    "FRACTIONAL_VALUES",
    "MATERIALIZE_RUNS",
    "MEMORY_ONCE",
    "REFUSE_ON_HOUSEHOLD",
    "REGISTERED_AMOUNT",
    "REGISTERED_FLAG",
    "SNAP_TARGETS",
    "SSI_MEDICAID_TARGETS",
    "STAND_IN_RUNS",
    "UNKNOWN_ID",
    "UNKNOWN_IDS",
    "ZERO_INCOME_COUNTY",
    "StandInEngine",
    "StandInSystem",
    "call_log",
    "handed_digest",
    "install_policyengine_us",
    "install_stand_ins",
    "install_stand_ins_in_worker",
    "materialize_stand_in",
    "reset_changes",
    "soi_agi_batch",
    "staging_frame",
    "stand_ins",
    "with_fractional_fake_values",
    "write_staging",
]

CALL_LOG = "MICROCOSM_TEST_STAND_IN_CALL_LOG"
FAILURES = "MICROCOSM_TEST_STAND_IN_FAILURES"
FAIL_ON_HOUSEHOLD = "MICROCOSM_TEST_STAND_IN_FAIL_ON_HOUSEHOLD"
REFUSE_ON_HOUSEHOLD = "MICROCOSM_TEST_STAND_IN_REFUSE_ON_HOUSEHOLD"
MEMORY_ONCE = "MICROCOSM_TEST_STAND_IN_MEMORY_ONCE"
UNKNOWN_IDS = "MICROCOSM_TEST_STAND_IN_UNKNOWN_IDS"
FRACTIONAL_VALUES = "MICROCOSM_TEST_STAND_IN_FRACTIONAL_VALUES"
CHANGE = "MICROCOSM_TEST_STAND_IN_CHANGE"
ENVIRONMENT_OPTIONS = (
    CALL_LOG,
    FAILURES,
    FAIL_ON_HOUSEHOLD,
    REFUSE_ON_HOUSEHOLD,
    MEMORY_ONCE,
    UNKNOWN_IDS,
    FRACTIONAL_VALUES,
    CHANGE,
)

#: The run names of the county AGI pass and of the chunk engine; the input
#: runs keep the names ``us_runtime.input_run_pool`` gives them.
COUNTY_AGI_RUN = "county_soi_agi"
CHUNK_ENGINE_RUN = "materialize_chunk"
#: Each stand-in's run, by the name of the function it replaces.
STAND_IN_RUNS = {
    "_december_ssi_batch": DECEMBER_SSI_RUN,
    "_medicaid_eligibility_batch": MEDICAID_ELIGIBILITY_RUN,
    "_snap_eligibility_batch": SNAP_ELIGIBILITY_RUN,
    "_aca_source_input_batch": ACA_SOURCE_INPUT_RUN,
    "business_limit_batch": SE_HEALTH_LIMIT_RUN,
    "modeled_premium_batch": OTHER_HEALTH_INSURANCE_PREMIUM_RUN,
    "_soi_agi_batch": COUNTY_AGI_RUN,
    "_materialize_target_frame_and_rows": CHUNK_ENGINE_RUN,
}
#: The runs of the stand-ins the local-area materialize stage calls.
MATERIALIZE_RUNS = (
    DECEMBER_SSI_RUN,
    MEDICAID_ELIGIBILITY_RUN,
    ACA_SOURCE_INPUT_RUN,
    SNAP_ELIGIBILITY_RUN,
    COUNTY_AGI_RUN,
    CHUNK_ENGINE_RUN,
)
#: An ID no fixture frame holds.
UNKNOWN_ID = 999_999

#: A registered engine input of the staging fixture, null on the ACS rows
#: only and stored as a nullable Boolean.
REGISTERED_FLAG = "stand_in_registered_flag"
#: A registered household amount of the staging fixture, null on the ACS
#: rows only.
REGISTERED_AMOUNT = "stand_in_registered_amount"
#: Columns the stand-in engine computes: the engine pass holds them back.
_FORMULA_OWNED = frozenset(
    {"stand_in_formula_output", "household_stand_in_formula_output"}
)
_SSI = "takes_up_ssi_if_eligible"
_MEDICAID = "takes_up_medicaid_if_eligible"
_ACA_TAKE_UP, _ACA_UNSUBSIDIZED, _ACA_RATIO, *_ACA_PRICE_RESPONSE = (
    ACS_LOCAL_ACA_TAKE_UP_COLUMNS
)
_INCOME = "employment_income_before_lsr"
#: The metadata key of a row split from a parent row
#: (``microcosm.build.cross_grain.PARENT_KEY``).
_PARENT_KEY = "cross_grain_parent"
#: Household geography columns a target's metadata can name.
_GEOGRAPHY_COLUMNS = ("state_fips", "congressional_district_geoid", "county_fips")


# ---------------------------------------------------------------------------
# What a stand-in is handed
# ---------------------------------------------------------------------------


def _update(digest, *parts: str) -> None:
    for part in parts:
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)


def _update_table(digest, name: str, table: pd.DataFrame) -> None:
    for column in sorted(table.columns, key=str):
        values = table[column]
        _update(digest, name, str(column), str(values.dtype))
        digest.update(
            pd.util.hash_pandas_object(values, index=False).to_numpy().tobytes()
        )


def handed_digest(
    frame: Frame, tables: Mapping[str, pd.DataFrame] | None = None
) -> bytes:
    """SHA-256 of every column of ``frame`` (name, dtype and values, in name
    order within each table), its household weights and ``tables``."""

    digest = hashlib.sha256()
    for entity in sorted(frame.entities):
        _update_table(digest, entity, frame.table(entity))
    weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    _update(digest, "household weights")
    digest.update(weights.tobytes())
    for name in sorted(tables or {}):
        _update_table(digest, f"table {name}", tables[name])
    return digest.digest()


def _draws(digest: bytes, key: str, shape) -> np.ndarray:
    """Uniform draws in [0, 1) seeded by ``digest`` and ``key``: the same on
    every platform."""

    seed = hashlib.sha256(digest + key.encode("utf-8")).digest()
    return np.random.default_rng(np.frombuffer(seed, dtype=np.uint32)).random(shape)


#: The runs whose stand-in already changed a batch, in this process.
_changed: set[str] = set()


def reset_changes() -> None:
    """Let each stand-in change a batch again (:data:`CHANGE`)."""

    _changed.clear()


def _acs_households(frame: Frame) -> int:
    households = frame.table("household")
    if "household_spine" not in households:
        return 0
    return int(households["household_spine"].astype(str).eq(ACS_2024_1YR_SPINE).sum())


def _with_change(run: str, frame: Frame) -> Frame:
    """``frame``, or a copy with :data:`CHANGE`'s change for this run."""

    requested = os.environ.get(CHANGE, "")
    if not requested:
        return frame
    changed_run, kind = requested.split(":")
    if changed_run != run or run in _changed or not _acs_households(frame):
        return frame
    _changed.add(run)
    person = frame.table("person").copy()
    if kind == "cell":
        person.loc[person.index[0], "age"] = person["age"].iloc[0] + 1.0
    elif kind == "null":
        acs = person["person_spine"].astype(str).eq(ACS_2024_1YR_SPINE).to_numpy()
        flags = person[REGISTERED_FLAG].astype("boolean")
        flags.iloc[int(np.flatnonzero(acs)[0])] = pd.NA
        person[REGISTERED_FLAG] = flags
    elif kind == "dtype":
        person["age"] = person["age"].astype(np.float32)
    else:
        raise ValueError(f"Unknown change {kind!r}.")
    return frame.replace_tables(person=person)


def _log(event: dict) -> None:
    directory = os.environ.get(CALL_LOG)
    if not directory:
        return
    with (Path(directory) / f"{os.getpid()}.jsonl").open("a") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def call_log(directory: Path) -> dict[int, list[dict]]:
    """Each process's logged stand-in calls, in order, by process ID."""

    return {
        int(log_file.stem): [
            json.loads(text) for text in log_file.read_text().splitlines()
        ]
        for log_file in sorted(Path(directory).glob("*.jsonl"))
    }


def _ssi_take_up(person: pd.DataFrame) -> list[bool | None] | None:
    if _SSI not in person.columns:
        return None
    return [None if pd.isna(value) else bool(value) for value in person[_SSI]]


def _handed(
    tool,
    run: str,
    frame: Frame,
    *,
    batch,
    batches,
    refusal,
    tables: Mapping[str, pd.DataFrame] | None = None,
    **extra,
) -> tuple[Frame, bytes]:
    """Log the call, raise what the environment asks this batch to, and
    return the frame the stand-in computes from with its digest."""

    frame = _with_change(run, frame)
    households = [int(value) for value in frame.table("household")["household_id"]]
    _log(
        {
            "run": run,
            "batch": batch,
            "batches": batches,
            "refuse_population_aggregates": refusal,
            "households": households,
            "acs_households": _acs_households(frame),
            "dtypes": {
                f"{entity}.{column}": str(dtype)
                for entity in sorted(frame.entities)
                for column, dtype in frame.table(entity).dtypes.items()
            },
            "ssi_take_up": _ssi_take_up(frame.table("person")),
            **extra,
        }
    )
    failing = os.environ.get(FAIL_ON_HOUSEHOLD)
    if failing and int(failing) in households:
        raise RuntimeError(f"the stand-in engine refuses household {failing}")
    refused = os.environ.get(REFUSE_ON_HOUSEHOLD)
    if refused and int(refused) in households:
        raise ValueError(
            f"the stand-in engine refuses household {refused}: it computed a "
            "population-wide sum"
        )
    memory_once = json.loads(os.environ.get(MEMORY_ONCE) or "null")
    if (
        memory_once is not None
        and memory_once["run"] == run
        and memory_once["batch"] == batch
    ):
        marker = Path(memory_once["marker"])
        if not marker.exists():
            marker.write_text("ran out of memory once\n")
            raise MemoryError("stand-in batch ran out of memory")
    message = json.loads(os.environ.get(FAILURES) or "{}").get(run, {}).get(str(batch))
    if message == "tool error":
        raise tool.PoolReleaseIdentityMismatchError(
            f"stand-in {run} batch {batch} refused"
        )
    if message is not None:
        raise ValueError(message)
    return frame, handed_digest(frame, tables)


def _returned_ids(run: str, ids: np.ndarray, batch) -> np.ndarray:
    """``ids``, with :data:`UNKNOWN_IDS`'s unknown ID in the first batch."""

    ids = np.asarray(ids)
    if os.environ.get(UNKNOWN_IDS) == run and batch == 1:
        ids = ids.copy()
        ids[0] = UNKNOWN_ID
    return ids


def _numbers(table: pd.DataFrame, column: str) -> np.ndarray:
    """``column`` as float64, NaN where it is missing or not a number."""

    if column not in table.columns:
        return np.full(len(table), np.nan)
    return pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=np.float64)


def _unit_household_weights(batch_frame: Frame, entity: str) -> np.ndarray:
    """Each unit's household weight, read through its first person."""

    person = batch_frame.table("person")
    unit_ids = batch_frame.table(entity)[f"{entity}_id"].to_numpy()
    home = (
        person.groupby(f"person_{entity}_id")["person_household_id"]
        .first()
        .reindex(unit_ids)
        .to_numpy()
    )
    household_weights = pd.Series(
        np.asarray(batch_frame.weights_for("household").values, dtype=np.float64),
        index=batch_frame.table("household")["household_id"].to_numpy(),
    )
    return household_weights.reindex(home).to_numpy()


# ---------------------------------------------------------------------------
# The stand-ins
# ---------------------------------------------------------------------------


def stand_ins(tool) -> dict[str, Callable]:
    """The stand-ins of the national tool's functions, bound to ``tool`` (the
    national release tool loaded in the calling process), by the name of the
    function each replaces."""

    def december_ssi_batch(
        batch_frame, *, refuse_population_aggregates, batch, batches
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each person's December uncapped SSI. An adult who reports SSI is a
        candidate; any other adult is one on a draw; a child is none. A
        candidate's amount is a whole number of dollars from 100 to 899."""

        batch_frame, digest = _handed(
            tool,
            DECEMBER_SSI_RUN,
            batch_frame,
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
        )
        person = batch_frame.table("person")
        draws = _draws(digest, "uncapped_ssi", (len(person), 2))
        adult = _numbers(person, "age") >= 18
        reporter = np.nan_to_num(_numbers(person, "ssi_reported"), nan=0.0) > 0
        candidate = adult & (reporter | (draws[:, 0] < 0.5))
        uncapped = np.where(candidate, 100.0 + np.floor(draws[:, 1] * 800.0), 0.0)
        ids = _returned_ids(DECEMBER_SSI_RUN, person["person_id"].to_numpy(), batch)
        return ids, uncapped

    def medicaid_eligibility_batch(
        batch_frame, *, refuse_population_aggregates, batch, batches
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each person's Medicaid eligibility: ``HINS4`` 1 makes a person
        eligible; anyone else under 65 is on a draw."""

        batch_frame, digest = _handed(
            tool,
            MEDICAID_ELIGIBILITY_RUN,
            batch_frame,
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
        )
        person = batch_frame.table("person")
        draws = _draws(digest, "is_medicaid_eligible", len(person))
        covered = _numbers(person, "HINS4") == 1.0
        eligible = covered | ((_numbers(person, "age") < 65) & (draws < 0.5))
        ids = _returned_ids(
            MEDICAID_ELIGIBILITY_RUN, person["person_id"].to_numpy(), batch
        )
        return ids, eligible

    def snap_eligibility_batch(
        batch_frame,
        *,
        batch,
        batches,
        refuse_population_aggregates,
        benefit_month_share=False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each SPM unit's SNAP eligibility, on a draw, or with
        ``benefit_month_share`` the share of 2024's months it would receive a
        benefit (the SNAP take-up step's engine pass, microcosm#1712 part
        B): a whole number of twelfths from 1 to 12 for every unit, so each
        state of any sample has SNAP-eligible weight, which the step's
        check requires wherever FNS counts households."""

        batch_frame, digest = _handed(
            tool,
            SNAP_ELIGIBILITY_RUN,
            batch_frame,
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
            benefit_month_share=benefit_month_share,
        )
        units = batch_frame.table("spm_unit")
        eligible = _draws(digest, "snap", len(units)) < 0.3
        ids = _returned_ids(
            SNAP_ELIGIBILITY_RUN, units["spm_unit_id"].to_numpy(), batch
        )
        if not benefit_month_share:
            return ids, eligible
        months = 1.0 + np.floor(_draws(digest, "snap months", len(units)) * 12.0)
        return ids, months / 12.0

    def aca_source_input_batch(
        batch_frame,
        *,
        target_tables,
        batch,
        batches,
        refuse_population_aggregates,
        microsimulation_cls=None,
    ) -> pd.DataFrame:
        """The filled ACA columns of each tax unit."""

        batch_frame, digest = _handed(
            tool,
            ACA_SOURCE_INPUT_RUN,
            batch_frame,
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
            tables=dict(target_tables),
            target_tables=sorted(target_tables),
        )
        units = batch_frame.table("tax_unit")
        person = batch_frame.table("person")
        unit_ids = units["tax_unit_id"].to_numpy()
        size = (
            person.groupby("person_tax_unit_id")
            .size()
            .reindex(unit_ids)
            .to_numpy(dtype=np.float64)
        )
        household_weight = _unit_household_weights(batch_frame, "tax_unit")
        draws = _draws(digest, "aca", (len(units), 6))
        eligible = draws[:, 0] < 0.4
        credit = np.where(eligible, 500.0 + np.floor(draws[:, 1] * 7_000.0), 0.0)
        enrollee = draws[:, 2] < 0.5
        slcsp = 5_000.0 + np.floor(draws[:, 4] * 7_000.0)
        fpg = 15_060.0 + 5_380.0 * (size - 1.0)
        magi_fraction = 0.8 + np.floor(draws[:, 5] * 520.0) / 100.0
        return pd.DataFrame(
            {
                "tax_unit_id": _returned_ids(ACA_SOURCE_INPUT_RUN, unit_ids, batch),
                "tax_unit_weight": np.where(eligible, household_weight * size, 0.0),
                "household_weight": household_weight,
                "is_aca_ptc_eligible": eligible,
                "aca_unsubsidized_person_weight": np.where(
                    enrollee, household_weight * size, 0.0
                ),
                "is_aca_unsubsidized_eligible": enrollee & ~eligible,
                "health_insurance_premiums_without_medicare_part_b": np.floor(
                    draws[:, 3] * 6_000.0
                ),
                "assigned_aca_ptc": credit,
                "weighted_assigned_aca_ptc": credit * household_weight,
                "slcsp": slcsp,
                "aca_ptc_slcsp": slcsp,
                "aca_magi": magi_fraction * fpg,
                "aca_fpg": fpg,
                "aca_magi_fraction": magi_fraction,
            }
        )

    def business_limit_batch(
        batch_frame, *, period, engine, batch, batches, refuse_population_aggregates
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each person's limit on the self-employed health deduction: a whole
        number of dollars from 1 to 40,000."""

        from microcosm.frame.adapters import policyengine_us as adapter_module

        if not isinstance(engine, adapter_module.PolicyEngineUSEngine):
            raise TypeError(f"stand-in limit batch was handed {engine!r}")
        batch_frame, digest = _handed(
            tool,
            SE_HEALTH_LIMIT_RUN,
            batch_frame,
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
            period=period,
            engine=id(engine),
        )
        person = batch_frame.table("person")
        draws = _draws(digest, "business limits", len(person))
        ids = _returned_ids(SE_HEALTH_LIMIT_RUN, person["person_id"].to_numpy(), batch)
        return ids, 1.0 + np.floor(draws * 40_000.0)

    def modeled_premium_batch(
        batch_frame, *, period, engine, batch, batches, refuse_population_aggregates
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Each tax unit's CHIP, Marketplace and Medicaid premiums."""

        from microcosm.frame.adapters import policyengine_us as adapter_module

        if not isinstance(engine, adapter_module.PolicyEngineUSEngine):
            raise TypeError(f"stand-in premium batch was handed {engine!r}")
        batch_frame, digest = _handed(
            tool,
            OTHER_HEALTH_INSURANCE_PREMIUM_RUN,
            batch_frame,
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
            period=period,
            engine=id(engine),
        )
        units = batch_frame.table("tax_unit")
        draws = _draws(digest, "premiums", (len(units), 3))
        ids = _returned_ids(
            OTHER_HEALTH_INSURANCE_PREMIUM_RUN, units["tax_unit_id"].to_numpy(), batch
        )
        return ids, {
            "chip_premium": np.floor(draws[:, 0] * 600.0),
            "marketplace_net_premium": np.floor(draws[:, 1] * 3_000.0),
            "medicaid_premium": np.floor(draws[:, 2] * 300.0),
        }

    def materialize_target_frame_and_rows(
        sub_frame,
        specs,
        *,
        maximum_microsim_batch_size,
        refuse_population_aggregates,
    ):
        """Each target's value on each household of the chunk.

        A target's values come from the digest and the name of the target,
        or of its parent where it names one: a whole number from 1 to 1,000
        (sevenths of one with :data:`FRACTIONAL_VALUES`). Each is zero on a
        household outside the state, district or county the target names.
        """

        from microcosm.calibrate.target_rows import TargetRowAssembler

        specs = list(specs)
        names = pd.DataFrame(
            {
                "name": [spec.name for spec in specs],
                "measure": [spec.measure for spec in specs],
            }
        )
        sub_frame, digest = _handed(
            tool,
            CHUNK_ENGINE_RUN,
            sub_frame,
            batch=None,
            batches=None,
            refusal=refuse_population_aggregates,
            tables={"targets": names},
            maximum_microsim_batch_size=maximum_microsim_batch_size,
        )
        households = sub_frame.table("household")
        household_ids = households["household_id"].to_numpy()
        fractional = os.environ.get(FRACTIONAL_VALUES) == "1"
        values: dict[str, np.ndarray] = {}
        for spec in specs:
            if spec.measure in values:
                continue
            source = spec.metadata.get(_PARENT_KEY) or spec.name
            amounts = 1.0 + np.floor(
                _draws(digest, f"target {source}", len(household_ids)) * 1_000.0
            )
            if fractional:
                amounts = amounts / 7.0
            inside = np.ones(len(household_ids), dtype=bool)
            for column in _GEOGRAPHY_COLUMNS:
                code = spec.metadata.get(column)
                if code in (None, "") or column not in households.columns:
                    continue
                inside &= _numbers(households, column) == float(int(code))
            values[spec.measure] = np.where(inside, amounts, 0.0)
        assembler = TargetRowAssembler(household_ids)
        assembler.add_batch(np.arange(len(household_ids)), values)
        return sub_frame, assembler.finish(), SimpleNamespace(specs=specs), None

    def assert_no_formula_owned_columns(frame) -> None:
        present = {
            column
            for entity in frame.entities
            for column in frame.table(entity).columns
        }
        if present & _FORMULA_OWNED:
            raise ValueError(
                "Formula-owned PolicyEngine columns are present before export: "
                f"{sorted(present & _FORMULA_OWNED)}."
            )

    return {
        "_december_ssi_batch": december_ssi_batch,
        "_medicaid_eligibility_batch": medicaid_eligibility_batch,
        "_snap_eligibility_batch": snap_eligibility_batch,
        "_aca_source_input_batch": aca_source_input_batch,
        "business_limit_batch": business_limit_batch,
        "modeled_premium_batch": modeled_premium_batch,
        "_materialize_target_frame_and_rows": materialize_target_frame_and_rows,
        "_assert_no_formula_owned_columns": assert_no_formula_owned_columns,
    }


def soi_agi_batch(
    part, *, period: int, batch: int, batches: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The local-area tool's ``_soi_agi_batch``: each tax unit's filed AGI.

    A tax unit with earnings files, with an AGI of its earnings times a drawn
    factor from 1 to 1.875; one without has an AGI of 0.
    """

    part, digest = _handed(
        None, COUNTY_AGI_RUN, part, batch=batch, batches=batches, refusal=True
    )
    units = part.table("tax_unit")
    person = part.table("person")
    unit_ids = units["tax_unit_id"].to_numpy()
    earnings = (
        pd.Series(np.nan_to_num(_numbers(person, _INCOME), nan=0.0))
        .groupby(person["person_tax_unit_id"].to_numpy())
        .sum()
        .reindex(unit_ids, fill_value=0.0)
        .to_numpy()
    )
    factor = 1.0 + np.floor(_draws(digest, "agi", len(units)) * 8.0) / 8.0
    return (
        part.table("household")["household_id"].to_numpy(),
        unit_ids,
        earnings * factor,
    )


#: The per-batch functions that live in ``other_health_insurance``.
_HEALTH_BATCHES = ("business_limit_batch", "modeled_premium_batch")


def install_stand_ins(tool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-ins of the national tool ``tool``, in this process, undone
    when the test ends."""

    replacements = stand_ins(tool)
    for name in _HEALTH_BATCHES:
        monkeypatch.setattr(other_health_insurance, name, replacements.pop(name))
    for name, stand_in in replacements.items():
        monkeypatch.setattr(tool, name, stand_in)


def install_stand_ins_in_worker(tool) -> None:
    """The ``worker_setup`` hook: the stand-ins, in a pool worker, of the
    national tool it loaded. They are never undone; the worker process ends
    with them."""

    replacements = stand_ins(tool)
    for name in _HEALTH_BATCHES:
        setattr(other_health_insurance, name, replacements.pop(name))
    for name, stand_in in replacements.items():
        setattr(tool, name, stand_in)


# ---------------------------------------------------------------------------
# The whole engine pass of the materialize stage, and the fake engine's
# fractional values
# ---------------------------------------------------------------------------


def materialize_stand_in(module, materialize, *, calls: list | None = None):
    """A stand-in for ``prepare_materialize_chunks`` of the tool ``module``.

    ``materialize(frame, specs, **options)`` gives the surface, from the frame
    the materialize stage hands over; the frame the stage keeps for its later
    steps is the tool's own ``frame_for_later_steps``. ``calls`` collects the
    options of each call. A surface without a ``workers`` record gets the
    plan the chunks of ``frame`` would make from the stage's request
    (``_plan_materialize_chunks``, tracker task 3.1 · 2).
    """

    @contextmanager
    def prepare(frame, specs, **options):
        if calls is not None:
            calls.append(options)
        households = frame.n("household")

        def run():
            surface = materialize(frame, specs, **options)
            if getattr(surface, "workers", None) is None:
                chunk_plan = module._plan_materialize_chunks(
                    options["workers"],
                    households=households,
                    hh_chunk=options["hh_chunk"],
                    batch=options["batch"],
                )
                surface.workers = None if chunk_plan is None else chunk_plan.record()
            return surface

        yield SimpleNamespace(
            frame_after_chunks=module.frame_for_later_steps, materialize=run
        )

    return prepare


#: Fake-engine variables whose values stay whole: statuses, flags, counts, ages.
_WHOLE_VALUED_VARIABLES = frozenset(
    {"filing_status", "tax_unit_itemizes", "eitc_child_count", "age"}
)


def with_fractional_fake_values(monkeypatch) -> None:
    """Make the fake engine of
    :mod:`test_support.microcosm_build.us_batched_target_materialization`, in
    this process, divide its amounts by 7.

    The fake engine's own values are whole, and float32 holds those exactly;
    sevenths make the float64-to-float32 conversion round.
    """

    from test_support.microcosm_build import (
        us_batched_target_materialization as fake_engine,
    )

    whole = fake_engine._record_value

    def fractional(variable: str, record_id: int):
        value = whole(variable, record_id)
        if variable in _WHOLE_VALUED_VARIABLES:
            return value
        return value / 7.0

    monkeypatch.setattr(fake_engine, "_record_value", fractional)


# ---------------------------------------------------------------------------
# The engine adapter, tax-benefit system and policyengine-us module
# ---------------------------------------------------------------------------


class StandInEngine:
    """The adapter methods the materialize stage reads, for the fixture."""

    def _structural_columns(self) -> set[str]:
        return {US_SCHEMA.person_id_column} | {
            column
            for group in US_SCHEMA.group_entities
            for column in (
                US_SCHEMA.id_column(group),
                US_SCHEMA.membership_column(group),
            )
        }

    def formula_owned_outputs(self, names) -> set[str]:
        return set(names) & _FORMULA_OWNED

    def variables(self) -> list[str]:
        return sorted(StandInSystem.variables)


class StandInSystem:
    """``CountryTaxBenefitSystem.variables``: the fixture's engine inputs."""

    variables = {
        REGISTERED_FLAG: SimpleNamespace(default_value=False, value_type=bool),
        REGISTERED_AMOUNT: SimpleNamespace(default_value=0.0, value_type=float),
        _SSI: SimpleNamespace(default_value=True, value_type=bool),
        _MEDICAID: SimpleNamespace(default_value=True, value_type=bool),
        _ACA_TAKE_UP: SimpleNamespace(default_value=True, value_type=bool),
        _ACA_UNSUBSIDIZED: SimpleNamespace(default_value=True, value_type=bool),
        _ACA_RATIO: SimpleNamespace(default_value=1.0, value_type=float),
        **{
            column: SimpleNamespace(default_value=default, value_type=float)
            for column, default in zip(
                _ACA_PRICE_RESPONSE, (-1.0, 1.0, 0.0, 0.0), strict=True
            )
        },
        "would_file_taxes_voluntarily": SimpleNamespace(
            default_value=False, value_type=bool
        ),
        "files_return_for_aca_ptc": SimpleNamespace(
            default_value=False, value_type=bool
        ),
    }


def _no_engine(*_args, **_kwargs):
    raise AssertionError("A stand-in replaces every policyengine-us engine here.")


def install_policyengine_us(patch: pytest.MonkeyPatch) -> None:
    """Stand in for policyengine-us: its adapter, system and module."""

    import sys

    from microcosm.frame.adapters import policyengine_us as adapter_module

    patch.setattr(adapter_module, "PolicyEngineUSEngine", StandInEngine)
    patch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(
            CountryTaxBenefitSystem=StandInSystem, Microsimulation=_no_engine
        ),
    )


# ---------------------------------------------------------------------------
# The staging fixture of the materialize test
# ---------------------------------------------------------------------------

#: The district of each state; each source population has one sampling
#: stratum per district.
_DISTRICT_OF_STATE = {6: 601, 36: 3601}
#: Two counties in each state, in one PUMA of the state.
_COUNTIES_OF_STATE = {6: (6001, 6003), 36: (36001, 36003)}
_PUMA_OF_STATE = {6: 600101, 36: 3600101}
#: The county whose persons earn nothing, so every household there has an
#: AGI of 0 and minimum support moves households with an AGI into it.
ZERO_INCOME_COUNTY = 6003
#: The ladder's county populations, and its county-PUMA overlaps that
#: minimum support reads.
COUNTY_POPULATIONS = {6001: 3_000.0, 6003: 1_000.0, 36001: 3_000.0, 36003: 1_000.0}
COUNTY_OVERLAPS = {
    county: [(_PUMA_OF_STATE[county // 1000], population)]
    for county, population in COUNTY_POPULATIONS.items()
}

#: SSA counts far above what any sample of the fixture can deliver, so every
#: SSI band is saturated and every candidate takes SSI up, whatever the
#: stand-ins return; CMS counts between the donor rows' enrollment and the
#: eligible persons' weight in each state at most sample sizes.
SSI_MEDICAID_TARGETS = {
    "ssi_band_targets": {
        "under_18": 1.0e12,
        "18_64": 1.0e12,
        "65_plus": 1.0e12,
    },
    "medicaid_state_targets": pd.DataFrame(
        {"state_fips": ["06", "36"], "target": [20_000.0, 20_000.0]}
    ),
    "medicaid_substitutions": [],
}
#: The fiscal lane's ACA state counts; the ACA grade only reports on them.
ACA_TARGET_TABLES = {
    "target_tables": {
        "cms_aca_aptc_recipients_by_state": pd.DataFrame(
            {"state_fips": ["06", "36"], "target": [10_000.0, 9_000.0]}
        ),
        "cms_aca_unsubsidized_consumers_by_state": pd.DataFrame(
            {"state_fips": ["06", "36"], "target": [9_000.0, 6_000.0]}
        ),
    }
}

#: FNS state households for the SNAP take-up step, and the donor release's
#: liquid-asset factors it divides its draws by (invented, as in the step's
#: own tests).
SNAP_TARGETS = {
    "state_targets": pd.DataFrame(
        {"state_fips": ["06", "36"], "target": [2_000.0, 2_000.0]}
    ),
    "fill_propensity": SnapFillAssetOnlyPropensity(
        factors=tuple(
            float(value)
            for value in np.linspace(1.6, 0.4, len(SNAP_FILL_ASSET_BAND_LABELS))
        ),
        donor_households=(120,) * len(SNAP_FILL_ASSET_BAND_LABELS),
        observed_receipt=(0.3,) * len(SNAP_FILL_ASSET_BAND_LABELS),
        expected_receipt=(0.3,) * len(SNAP_FILL_ASSET_BAND_LABELS),
        state_fips=(6, 36),
    ),
    "fill_propensity_source": {
        "name": "us_snap_state_take_up.json",
        "sha256": "0" * 64,
        "entry": "fill_propensity",
    },
}


def _strings(values) -> pd.arrays.StringArray:
    return pd.array(values, dtype=CANONICAL_STRING_DTYPE)


def _flags(values: np.ndarray, missing: np.ndarray) -> pd.arrays.BooleanArray:
    """Nullable flags, missing where ``missing`` is set."""

    flags = pd.array(np.asarray(values).astype(bool), dtype="boolean")
    flags[missing] = pd.NA
    return flags


def _rounded(values: np.ndarray) -> np.ndarray:
    return platform_independent_floats(np.asarray(values, dtype=np.float64))


def staging_frame(
    *,
    households_per_stratum: int = 100,
    persons_in_household_order: bool = False,
    extra_person_number_columns: int = 0,
) -> Frame:
    """An invented staging frame materialize runs on from end to end.

    Two source populations (donor and ACS) times two states, one district
    each, with ``households_per_stratum`` households in each stratum. Donor
    households hold two or three persons, ACS households three or four: an
    SSI reporter aged 18 to 64 with Medicaid coverage (``HINS4`` 1), an SSI
    reporter aged 65 or over without it, a child aged 3 to 5 and, in every
    other household, an adult who reports no SSI. Persons are stored out of
    household order. Donor rows store SSI, Medicaid and ACA take-up; ACS rows
    hold them null, and the ACA flags are nullable Booleans. The registered
    flag and amount are null on the ACS rows only. Each state has two
    counties in one PUMA; the persons of :data:`ZERO_INCOME_COUNTY` earn
    nothing. Every float is a multiple of 2**-16 and every weight a whole
    number, so the digests hold on macOS and Linux.

    ``persons_in_household_order`` stores the persons in household order, as
    the staging build stores them, and ``extra_person_number_columns`` adds
    that many float columns no step reads to the person table
    (``extra_number_0``, ...), drawn from a generator of their own; with
    their defaults the frame is the one the digests were recorded with.
    """

    generator = np.random.default_rng(20261216)
    strata = [
        (spine, state)
        for spine in (ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE)
        for state in _DISTRICT_OF_STATE
    ]
    household_spine = np.repeat([spine for spine, _ in strata], households_per_stratum)
    household_state = np.repeat([state for _, state in strata], households_per_stratum)
    household_count = len(household_spine)
    household_ids = np.arange(1, household_count + 1, dtype=np.int64)
    acs_household = household_spine == ACS_2024_1YR_SPINE
    group_quarters = acs_household & (household_ids % 10 == 3)
    household_county = np.asarray(
        [
            _COUNTIES_OF_STATE[state][int(household % 3 == 0)]
            for state, household in zip(household_state, household_ids, strict=True)
        ],
        dtype=np.int64,
    )

    sizes = np.where(acs_household, 3, 2) + household_ids % 2
    person_household = np.repeat(household_ids, sizes)
    person_count = len(person_household)
    person_ids = np.arange(1, person_count + 1, dtype=np.int64)
    order = np.concatenate([np.arange(1, size + 1) for size in sizes])
    acs_person = np.repeat(acs_household, sizes)
    donor_person = ~acs_person
    person_spine = np.repeat(household_spine, sizes)
    person_county = np.repeat(household_county, sizes)
    has_source_identity = donor_person | (person_household % 4 == 0)

    age = np.select(
        [order == 2, order == 3],
        [
            generator.integers(65, 86, person_count),
            3 + person_household % 3,
        ],
        generator.integers(19, 64, person_count),
    ).astype(np.float64)
    child = order == 3
    head_start_child = child & (person_household % 20 == 1)
    adult = ~child
    reporter = acs_person & ((order == 1) | (order == 2))
    ssi_reported = np.where(
        acs_person & (age >= 15), np.where(reporter, 9_000.0, 0.0), np.nan
    )
    coverage = np.where(
        (order == 1) | ((order == 4) & (person_household % 4 == 1)), 1.0, 2.0
    )
    income = np.where(
        adult & (person_county != ZERO_INCOME_COUNTY),
        generator.integers(1, 90, person_count) * 1_000.0,
        0.0,
    )
    reports_semp = acs_person & adult & (generator.random(person_count) < 0.2)
    semp = np.where(
        reports_semp, generator.integers(1, 50, person_count) * 1_000.0, np.nan
    )
    zeros = np.zeros(person_count)
    roles = np.asarray(["HEAD", "SPOUSE", "DEPENDENT", "DEPENDENT"])[order - 1]

    person = pd.DataFrame(
        {
            "person_id": person_ids,
            "person_household_id": person_household,
            "person_tax_unit_id": person_household,
            "person_spm_unit_id": person_household,
            "person_family_id": person_household,
            "person_marital_unit_id": person_ids,
            "person_spine": _strings(person_spine),
            "age": age,
            "weekly_hours_worked_before_lsr": generator.integers(
                0, 60, person_count
            ).astype(np.float64),
            "hours_worked_last_week": generator.integers(0, 60, person_count).astype(
                np.float64
            ),
            "SEMP": semp,
            "ADJINC": np.full(person_count, 1_000_000.0),
            _INCOME: income,
            "self_employment_income_before_lsr": np.where(reports_semp, semp, 0.0),
            "farm_operations_income": zeros,
            "partnership_self_employment_net_earnings": zeros,
            "sstb_self_employment_income_before_lsr": zeros,
            "partnership_income": zeros,
            "s_corp_income": zeros,
            "passive_partnership_s_corp_income": zeros,
            "tax_unit_role_input": _strings(roles),
            "is_snap_abawd_discretionary_exempt": _flags(
                (age >= 18) & (age <= 64) & (person_ids % 10 == 0), acs_person
            ),
            "takes_up_medicare_if_eligible": _flags(
                (age >= 65) & (person_ids % 5 != 0), acs_person
            ),
            "takes_up_head_start_if_eligible": _flags(head_start_child, acs_person),
            "takes_up_wic_if_eligible": person_ids % 3 != 0,
            _SSI: _flags(order == 2, acs_person),
            # The ACS rows' reporter aged 65 or over without Medicaid coverage
            # stores no Medicaid take-up: the step keeps a stored cell.
            _MEDICAID: _flags(
                np.where(acs_person, False, order % 2 == 1),
                acs_person & (order != 2),
            ),
            REGISTERED_FLAG: _flags(person_ids % 4 == 0, acs_person),
            "ssi_reported": ssi_reported,
            "HINS4": np.where(acs_person, coverage, np.nan),
            "HINS3": np.where(acs_person, np.where(age >= 65, 1.0, 2.0), np.nan),
            "SPORDER": np.where(acs_person, order, np.nan),
            "has_marketplace_health_coverage_at_interview": person_ids % 7 == 0,
            # The liquid assets the SNAP take-up step bands households by.
            "bank_account_assets": np.where(
                adult, 1_000.0 * (person_household % 7), 0.0
            ),
            "stock_assets": np.where(adult & (person_household % 3 == 0), 4_000.0, 0.0),
            "bond_assets": np.where(adult & (person_household % 5 == 0), 2_500.0, 0.0),
            "source_year": np.where(has_source_identity, 2024.0, np.nan),
            "source_household_id": np.where(
                has_source_identity, person_household + 10_000, np.nan
            ),
            "source_person_id": np.where(
                has_source_identity, person_ids + 20_000, np.nan
            ),
            "immigration_status_str": _strings(["CITIZEN"] * person_count),
            "stand_in_formula_output": _rounded(generator.normal(size=person_count)),
            "extra_count": generator.integers(0, 9, person_count),
            "extra_flag": generator.random(person_count) < 0.5,
            "extra_nullable": _flags(
                generator.random(person_count) < 0.5,
                generator.random(person_count) < 0.2,
            ),
            "extra_value_0": _rounded(generator.normal(size=person_count)),
        }
    )
    if extra_person_number_columns:
        extra_generator = np.random.default_rng(20261221)
        person = pd.concat(
            [
                person,
                pd.DataFrame(
                    _rounded(
                        extra_generator.normal(
                            size=(person_count, extra_person_number_columns)
                        )
                    ),
                    columns=[
                        f"extra_number_{number}"
                        for number in range(extra_person_number_columns)
                    ],
                ),
            ],
            axis=1,
        )
    if not persons_in_household_order:
        # Persons of one household are scattered through the stored person
        # rows.
        person = person.iloc[generator.permutation(person_count)].reset_index(drop=True)

    serials = [f"2024HU{household:07d}" for household in household_ids]
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "household_spine": _strings(household_spine),
            "state_fips": household_state.astype(np.int64),
            "congressional_district_geoid": np.asarray(
                [_DISTRICT_OF_STATE[state] for state in household_state],
                dtype=np.int64,
            ),
            "county_fips": household_county,
            "puma": np.asarray(
                [_PUMA_OF_STATE[state] for state in household_state], dtype=np.int64
            ),
            "SERIALNO": _strings(
                [
                    serial if is_acs else None
                    for serial, is_acs in zip(serials, acs_household, strict=True)
                ]
            ),
            "TYPEHUGQ": np.where(
                acs_household, np.where(group_quarters, 2.0, 1.0), np.nan
            ),
            "VEH": np.where(
                acs_household & ~group_quarters,
                generator.integers(0, 7, household_count),
                np.nan,
            ),
            "household_vehicles_owned": np.where(
                acs_household, 0.0, generator.integers(0, 4, household_count)
            ),
            "household_source_id": household_ids + 40_000,
            REGISTERED_AMOUNT: np.where(
                acs_household,
                np.nan,
                generator.integers(0, 500, household_count) * 1.0,
            ),
            "household_stand_in_formula_output": _rounded(
                generator.normal(size=household_count)
            ),
            "household_extra_value": _rounded(generator.normal(size=household_count)),
        }
    )
    housing_take_up = generator.random(household_count) < 0.1
    spm_unit = pd.DataFrame(
        {
            "spm_unit_id": household_ids,
            "spm_unit_spine": _strings(household_spine),
            "takes_up_snap_if_eligible": _flags(
                generator.random(household_count) < 0.85, acs_household
            ),
            "takes_up_tanf_if_eligible": _flags(
                generator.random(household_count) < 0.25, acs_household
            ),
            "receives_snap": generator.random(household_count) < 0.15,
            "receives_tanf": generator.random(household_count) < 0.05,
            "receives_housing_assistance": _flags(housing_take_up, acs_household),
            "takes_up_housing_assistance_if_eligible": housing_take_up,
            "spm_unit_source_id": np.where(
                acs_household & (household_ids % 4 != 1),
                np.nan,
                household_ids + 30_000.0,
            ),
        }
    )
    aca_take_up = generator.random(household_count) < 0.3
    tax_unit = pd.DataFrame(
        {
            "tax_unit_id": household_ids,
            "tax_unit_spine": _strings(household_spine),
            "takes_up_eitc": _flags(
                generator.random(household_count) < 0.8, acs_household
            ),
            "tax_unit_source_id": np.where(
                acs_household & (household_ids % 4 != 1),
                np.nan,
                household_ids + 50_000.0,
            ),
            "filing_status_input": _strings(["SINGLE"] * household_count),
            "would_file_taxes_voluntarily": household_ids % 5 == 0,
            _ACA_TAKE_UP: _flags(aca_take_up, acs_household),
            _ACA_UNSUBSIDIZED: _flags(
                ~aca_take_up & (household_ids % 6 == 0), acs_household
            ),
            _ACA_RATIO: np.where(
                acs_household,
                np.nan,
                np.where(aca_take_up, 0.75, 1.0),
            ),
            **{
                column: np.where(acs_household, np.nan, default)
                for column, default in zip(
                    _ACA_PRICE_RESPONSE, (-1.0, 1.0, 0.0, 0.0), strict=True
                )
            },
        }
    )
    family = pd.DataFrame(
        {
            "family_id": household_ids,
            "family_extra_value": _rounded(generator.normal(size=household_count)),
        }
    )
    marital_unit = pd.DataFrame({"marital_unit_id": person_ids})
    return Frame(
        {
            "person": person,
            "household": household,
            "spm_unit": spm_unit,
            "tax_unit": tax_unit,
            "family": family,
            "marital_unit": marital_unit,
        },
        US_SCHEMA,
        {
            "household": Weights(
                generator.integers(50, 151, household_count).astype(np.float64),
                WeightKind.CALIBRATED,
            )
        },
    )


def write_staging(directory: Path, frame: Frame) -> Path:
    """Write ``frame`` as the staging H5, with its summary's null register."""

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "staging.h5"
    write_nullable_us_h5(
        frame, path, period=2024, artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND
    )
    register = [
        {
            "entity": entity,
            "column": column,
            "missing_rows": int(frame.table(entity)[column].isna().sum()),
        }
        for entity, column in (
            ("person", REGISTERED_FLAG),
            ("household", REGISTERED_AMOUNT),
        )
    ]
    path.with_suffix(".summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": register,
                "output": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            }
        )
    )
    for name in ("facts.jsonl", "ladder.npz", "county_facts.jsonl"):
        (directory / name).write_bytes(f"invented {name}".encode())
    return path
