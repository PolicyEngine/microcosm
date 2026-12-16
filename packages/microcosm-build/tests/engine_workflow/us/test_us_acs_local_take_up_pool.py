"""The SSI and Medicaid take-up step's engine runs with policyengine-us, in
this process and in the shared worker pool (tracker task 2.5 · 2).

Before materialize's chunks, ``_with_local_ssi_medicaid_take_up``
(``tools/build_us_acs_local_release.py``) runs policyengine-us four times:
December ``uncapped_ssi`` and ``is_medicaid_eligible`` over the donor
households, then over the ACS households, the second with the SSI take-up the
step has just assigned. With materialize's worker plan each run's household
batches run in spawned pool workers, each loading policyengine-us and the
release tools itself. Two workers must give the serial step's engine values,
assignment file, assignment digest and take-up columns, byte for byte.
``engine_free/us/test_us_acs_local_take_up_pool.py`` checks the same over
more batches and worker counts with a stand-in engine.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.local_materialize_pool import (
    LOCAL_MATERIALIZE_WORKERS_VARIABLE,
    plan_local_materialize_workers,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_local_reviewed_nulls import (
    RENT,
    load_tool_module,
    write_summary,
)
from test_support.microcosm_build.worker_pool_identity import (
    canonical_result_bytes,
)

SSI = "takes_up_ssi_if_eligible"
MEDICAID = "takes_up_medicaid_if_eligible"

#: (household_id, state_fips, ACS household): three donor households of one
#: person, then four ACS households of two.
_HOUSEHOLDS = (
    (1, 6, False),
    (2, 36, False),
    (3, 48, False),
    (4, 6, True),
    (5, 36, True),
    (6, 48, True),
    (7, 6, True),
)
#: (household_id, age, employment income, HINS4, donor SSI and Medicaid
#: take-up): people with no earnings and people with some, children,
#: working-age adults and people over 65.
_PERSONS = (
    (1, 71, 0.0, None, True, True),
    (2, 34, 18_000.0, None, False, True),
    (3, 9, 0.0, None, False, True),
    (4, 72, 0.0, 1.0, None, None),
    (4, 68, 9_000.0, 2.0, None, None),
    (5, 41, 0.0, 1.0, None, None),
    (5, 12, 0.0, 1.0, None, None),
    (6, 80, 0.0, 2.0, None, None),
    (6, 52, 42_000.0, 2.0, None, None),
    (7, 26, 6_000.0, 1.0, None, None),
    (7, 2, 0.0, 1.0, None, None),
)
_HH_CHUNK = 2


def _frame() -> Frame:
    household_ids = np.asarray([row[0] for row in _PERSONS], dtype=np.int64)
    acs_household = {row[0]: row[2] for row in _HOUSEHOLDS}
    acs = np.asarray([acs_household[household] for household in household_ids])
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(_PERSONS) + 1, dtype=np.int64),
            "person_household_id": household_ids,
            "person_tax_unit_id": household_ids * 10,
            "person_spm_unit_id": household_ids * 100,
            "person_family_id": household_ids * 1000,
            "person_marital_unit_id": np.arange(1, len(_PERSONS) + 1, dtype=np.int64),
            "age": np.asarray([row[1] for row in _PERSONS], dtype=float),
            "employment_income_before_lsr": np.asarray([row[2] for row in _PERSONS]),
            "ssi_reported": np.zeros(len(_PERSONS)),
            "HINS4": np.asarray(
                [np.nan if row[3] is None else row[3] for row in _PERSONS]
            ),
            "SPORDER": np.asarray(
                [np.nan, np.nan, np.nan, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
            ),
            spine_column("person"): np.where(
                acs, ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE
            ),
            SSI: pd.Series([row[4] for row in _PERSONS], dtype=object),
            MEDICAID: pd.Series([row[5] for row in _PERSONS], dtype=object),
        }
    )
    tables = {"person": person}
    for entity in ("tax_unit", "spm_unit", "family", "marital_unit"):
        ids = np.unique(person[f"person_{entity}_id"].to_numpy())
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    households = np.asarray([row[0] for row in _HOUSEHOLDS], dtype=np.int64)
    acs_households = np.asarray([row[2] for row in _HOUSEHOLDS])
    tables["household"] = pd.DataFrame(
        {
            "household_id": households,
            spine_column("household"): np.where(
                acs_households, ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE
            ),
            "SERIALNO": pd.Series(
                [f"2024HU{household:07d}" for household in households], dtype=object
            ).where(acs_households, np.nan),
            "state_fips": np.asarray([row[1] for row in _HOUSEHOLDS], dtype=np.int64),
        }
    )
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.linspace(1.0, 2.0, len(_HOUSEHOLDS)), WeightKind.DESIGN
            )
        },
    )


def _targets() -> dict:
    return {
        "ssi_band_targets": {"under_18": 1_000_000.0, "18_64": 2.0, "65_plus": 3.0},
        "medicaid_state_targets": pd.DataFrame(
            {"state_fips": [6, 36, 48], "target": [3.0, 2.0, 2.0]}
        ),
        "medicaid_substitutions": [],
    }


class _Step:
    """The tool's take-up step, recording each engine run's values."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.module = load_tool_module()
        self.tmp_path = tmp_path
        # The tool refuses a staging summary with no null register; this
        # frame holds no column the register names, so nothing is filled.
        self.summary = write_summary(tmp_path / "staging.summary.json", {RENT: 0})
        # The signal check reads SSA and CMS counts this frame is too small
        # for; the comparison here is of the engine values and the assignment.
        monkeypatch.setattr(
            self.module,
            "shadow_gate",
            lambda name, _check, _context: SimpleNamespace(
                name=name, passed=True, failures=()
            ),
        )
        self.values: list[np.ndarray] = []
        self.frame = _frame()
        own = self.module.with_acs_local_ssi_medicaid_take_up

        def recording(frame, **options):
            for key in ("uncapped_ssi", "medicaid_eligibility"):
                options[key] = self._recorded(options[key])
            return own(frame, **options)

        monkeypatch.setattr(
            self.module, "with_acs_local_ssi_medicaid_take_up", recording
        )

    def _recorded(self, function):
        """``function``, recording the values it returns in the step's
        person order: the step hands each callable a person mask and the
        columns to set, and places the values it returns by person ID."""

        def call(mask, columns):
            values = function(mask, columns)
            person_ids = self.frame.table("person")["person_id"].to_numpy()[mask]
            self.values.append(values.reindex(person_ids).to_numpy(copy=True))
            return values

        return call

    def run(self, *, label: str, workers=None) -> tuple[dict, dict]:
        self.values = []
        self.frame = _frame()
        batch_directory = self.tmp_path / f"batches-{label}"
        result, receipt = self.module._with_local_ssi_medicaid_take_up(
            self.frame,
            seed=5,
            targets=_targets(),
            summary_path=self.summary,
            hh_chunk=_HH_CHUNK,
            workers=workers,
            batch_directory=batch_directory,
        )
        assert not batch_directory.exists(), label
        path = self.tmp_path / f"assignment-{label}.npz"
        self.module._write_ssi_medicaid_take_up(result, path)
        person = result.table("person")
        outputs = {
            "engine_values": list(self.values),
            "assignment_file": path.read_bytes(),
            "assigned_sha256": receipt["assigned_sha256"],
            "take_up": person[["person_id", SSI, MEDICAID]],
        }
        return outputs, receipt


def test_pooled_take_up_runs_give_the_serial_values_and_assignment_with_the_real_engine(
    monkeypatch, tmp_path
) -> None:
    step = _Step(monkeypatch, tmp_path)
    serial, _receipt = step.run(label="serial")
    uncapped_donor, eligible_donor, uncapped_acs, eligible_acs = serial["engine_values"]
    # The engine found SSI candidates and Medicaid-eligible persons in both
    # views, so the comparison is not of zeros.
    assert uncapped_donor.dtype == np.float64 and (uncapped_donor > 0).any()
    assert uncapped_acs.dtype == np.float64 and (uncapped_acs > 0).any()
    assert eligible_donor.dtype == np.bool_ and eligible_donor.any()
    assert eligible_acs.dtype == np.bool_ and eligible_acs.any()

    plan = plan_local_materialize_workers(
        {LOCAL_MATERIALIZE_WORKERS_VARIABLE: "2"},
        total_memory_bytes=64 * 2**30,
        usable_cores=8,
        batch_size=_HH_CHUNK,
    )
    pooled, receipt = step.run(label="pooled", workers=plan)
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert [entry["plan"]["mode"] for entry in engine_runs] == ["pooled"] * 4
    assert [entry["batches"] for entry in engine_runs] == [2, 2, 2, 2]
    for entry in engine_runs:
        assert entry["pool"]["units_completed"] == 2
        assert os.getpid() not in {stat["worker_pid"] for stat in entry["batch_stats"]}
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)
