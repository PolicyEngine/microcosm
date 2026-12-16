"""A stand-in engine a spawned pool worker can import, for pooled tests of the
SSI and Medicaid take-up step (tracker task 2.5 · 2) and of the SNAP take-up
step (microcosm#1712 part B).

The take-up steps of ``tools/build_us_acs_local_release.py`` run
policyengine-us in spawned pool workers, which a test's monkeypatches do not
reach. A test passes :func:`install_take_up_stand_in` as ``worker_setup``:
each worker runs it once, before its first batch. It replaces the national
release tool's per-batch functions, ``_december_ssi_batch``,
``_medicaid_eligibility_batch`` and ``_snap_eligibility_batch``, which the
tool's batch loops call too, so the same call installs the stand-in in the
test's own process for a serial run.

The stand-in reads the frames of the take-up steps' own tests
(``test_us_acs_local_ssi_medicaid_take_up.py`` and
``test_us_acs_local_snap_take_up.py``):

- December ``uncapped_ssi`` is the person's ``stub_uncapped_ssi``;
- ``is_medicaid_eligible`` is the person's ``stub_medicaid_eligible``;
- an SPM unit's SNAP month share is its ``stub_snap_month_share`` (and
  ``is_snap_eligible`` its positivity).

Each run's log records the SSI take-up cells its batch read
(``takes_up_ssi_if_eligible``) and their dtype, so a test can check that a
Medicaid run saw the SSI take-up the step assigned, in the form a serial run
reads it. :func:`stand_in_ssi_person_uncapped_amount`
and :func:`stand_in_medicaid_person_eligibility` replace the batch loops
themselves in a test's own process, as the step's own tests do, and log the
whole view as one batch.

Behaviour a test sets in its own process reaches each worker through the
environment, which spawned workers inherit:

- :data:`ENGINE_LOG`: a directory; each process appends one JSON line per
  batch to ``<pid>.jsonl`` there, with the variable, the batch number and
  count, the batch's household ids, and the SSI take-up cells it read;
- :data:`FAIL_ON_HOUSEHOLD`: a household id; a batch that holds it raises
  ``RuntimeError``;
- :data:`REFUSE_ON_HOUSEHOLD`: a household id; a batch that holds it raises
  ``ValueError``, as the national tool's batches do when they refuse an
  engine (one that computed a population-wide sum, for example).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

__all__ = [
    "ELIGIBLE",
    "ENGINE_LOG",
    "FAIL_ON_HOUSEHOLD",
    "REFUSE_ON_HOUSEHOLD",
    "SSI",
    "UNCAPPED",
    "SNAP_MONTH_SHARE",
    "engine_log",
    "install_take_up_stand_in",
    "stand_in_medicaid_eligibility",
    "stand_in_medicaid_person_eligibility",
    "stand_in_snap_eligibility",
    "stand_in_ssi_person_uncapped_amount",
    "stand_in_uncapped_ssi",
]

ENGINE_LOG = "MICROCOSM_TEST_LOCAL_TAKE_UP_ENGINE_LOG"
FAIL_ON_HOUSEHOLD = "MICROCOSM_TEST_LOCAL_TAKE_UP_FAIL_ON_HOUSEHOLD"
REFUSE_ON_HOUSEHOLD = "MICROCOSM_TEST_LOCAL_TAKE_UP_REFUSE_HOUSEHOLD"

#: The stand-in engine's inputs, as the take-up tests' frames name them.
UNCAPPED = "stub_uncapped_ssi"
ELIGIBLE = "stub_medicaid_eligible"
SNAP_MONTH_SHARE = "stub_snap_month_share"
SSI = "takes_up_ssi_if_eligible"


def _ssi_take_up(person: pd.DataFrame) -> list[bool | None] | None:
    if SSI not in person.columns:
        return None
    return [None if pd.isna(value) else bool(value) for value in person[SSI]]


def _record(variable: str, frame, *, batch: int, batches: int) -> None:
    person = frame.table("person")
    households = [int(value) for value in frame.table("household")["household_id"]]
    failing = os.environ.get(FAIL_ON_HOUSEHOLD)
    if failing and int(failing) in households:
        raise RuntimeError(f"the stand-in engine refuses household {failing}")
    refused = os.environ.get(REFUSE_ON_HOUSEHOLD)
    if refused and int(refused) in households:
        raise ValueError(
            f"the stand-in engine refuses household {refused}: it computed a "
            "population-wide sum"
        )
    directory = os.environ.get(ENGINE_LOG)
    if not directory:
        return
    event = {
        "variable": variable,
        "batch": batch,
        "batches": batches,
        "households": households,
        "ssi_take_up": _ssi_take_up(person),
        "ssi_dtype": str(person[SSI].dtype) if SSI in person.columns else None,
    }
    with (Path(directory) / f"{os.getpid()}.jsonl").open("a") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def stand_in_uncapped_ssi(
    batch_frame, *, refuse_population_aggregates: bool, batch: int, batches: int
) -> tuple[np.ndarray, np.ndarray]:
    """The batch's person IDs and each person's ``stub_uncapped_ssi``, in
    the batch's person order, as ``_december_ssi_batch`` returns them."""

    assert refuse_population_aggregates is True
    _record("uncapped_ssi", batch_frame, batch=batch, batches=batches)
    person = batch_frame.table("person")
    return person["person_id"].to_numpy(), person[UNCAPPED].to_numpy(dtype=np.float64)


def stand_in_medicaid_eligibility(
    batch_frame, *, refuse_population_aggregates: bool, batch: int, batches: int
) -> tuple[np.ndarray, np.ndarray]:
    """The batch's person IDs and each person's ``stub_medicaid_eligible``,
    in the batch's person order, as ``_medicaid_eligibility_batch`` returns
    them."""

    assert refuse_population_aggregates is True
    _record("is_medicaid_eligible", batch_frame, batch=batch, batches=batches)
    person = batch_frame.table("person")
    return person["person_id"].to_numpy(), person[ELIGIBLE].to_numpy(dtype=bool)


def stand_in_snap_eligibility(
    batch_frame,
    *,
    refuse_population_aggregates: bool,
    batch: int,
    batches: int,
    benefit_month_share: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """The batch's SPM unit IDs and each unit's ``stub_snap_month_share``
    (with ``benefit_month_share``; otherwise whether it is positive), in the
    batch's SPM-unit order, as ``_snap_eligibility_batch`` returns them."""

    assert refuse_population_aggregates is True
    _record(
        "snap_benefit_month_share" if benefit_month_share else "is_snap_eligible",
        batch_frame,
        batch=batch,
        batches=batches,
    )
    unit = batch_frame.table("spm_unit")
    share = unit[SNAP_MONTH_SHARE].to_numpy(dtype=np.float64)
    return unit["spm_unit_id"].to_numpy(), (share if benefit_month_share else share > 0)


def stand_in_ssi_person_uncapped_amount(
    view, *, maximum_microsim_batch_size, refuse_population_aggregates=None
) -> np.ndarray:
    """The batch loop's stand-in: the whole view as one batch."""

    _person_ids, uncapped = stand_in_uncapped_ssi(
        view,
        refuse_population_aggregates=refuse_population_aggregates,
        batch=1,
        batches=1,
    )
    return uncapped


def stand_in_medicaid_person_eligibility(
    view, *, maximum_microsim_batch_size, refuse_population_aggregates=None
) -> np.ndarray:
    """The batch loop's stand-in: the whole view as one batch."""

    _person_ids, eligible = stand_in_medicaid_eligibility(
        view,
        refuse_population_aggregates=refuse_population_aggregates,
        batch=1,
        batches=1,
    )
    return eligible


def install_take_up_stand_in(release_tool, patch=None) -> None:
    """Replace ``release_tool``'s per-batch take-up functions with the stand-in.

    ``patch`` is the test's ``monkeypatch`` in the test's own process. A pool
    worker passes none: its replacements last until the worker process ends.
    """

    patch = pytest.MonkeyPatch() if patch is None else patch
    patch.setattr(release_tool, "_december_ssi_batch", stand_in_uncapped_ssi)
    patch.setattr(
        release_tool, "_medicaid_eligibility_batch", stand_in_medicaid_eligibility
    )
    patch.setattr(release_tool, "_snap_eligibility_batch", stand_in_snap_eligibility)


def engine_log(directory: Path) -> dict[int, list[dict]]:
    """The batches each process ran, in order."""

    return {
        int(path.stem): [json.loads(line) for line in path.read_text().splitlines()]
        for path in sorted(Path(directory).glob("*.jsonl"))
    }
