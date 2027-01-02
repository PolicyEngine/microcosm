"""The take-up steps' engine runs with policyengine-us, in this process and
in the shared worker pool (tracker tasks 2.5 · 2, 3.1 · 5 and 3.1 · 7).

Before materialize's chunks, ``_with_local_ssi_medicaid_take_up``
(``tools/build_us_acs_local_release.py``) runs policyengine-us four times:
December ``uncapped_ssi`` and ``is_medicaid_eligible`` over the donor
households, then over the ACS households, the second with the SSI take-up the
step has just assigned. ``_with_local_aca_take_up`` then runs the national
release tool's ACA source-input run twice, over the donor households and
then the ACS households, in the same context (``_TakeUpEngineRuns``). The
steps' first run reads the staging H5, here the frame the steps are given
written as one, and writes two sets of household batch files, the donor
households' and the ACS households', which all six runs read; leaving the
context removes them (tracker task 3.1 · 7). Each run's units carry the
take-up columns as the frame its step handed it holds them. With
materialize's request to plan each run's pool, each run's batches run in
spawned pool workers of the national release tool's pooled runner (tracker
tasks 3.1 · 4a and 3.1 · 5), each a ``_StagingBatchWorker`` of the local-area
tool that loads policyengine-us and runs the national release tool's input
run worker. Two workers must give the serial steps' engine values and
tables, assignment files, assignment digests and take-up columns, byte for
byte.
``engine_free/us/test_us_acs_local_take_up_pool.py`` checks the same over
more batches and worker counts with a stand-in engine.

The SNAP take-up step (``_with_local_snap_take_up``, microcosm#1712 part B)
runs policyengine-us twice, for each SPM unit's share of 2024's months with
a positive ``snap_if_takes_up``: over the donor households, then over the ACS
households, one of which holds two SPM units. Its pooled runs must give the
serial step's values, placed by SPM unit, and assignment the same way.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_local_aca_take_up import (
    ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS,
    ACS_LOCAL_ACA_TAKE_UP_COLUMNS,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_local_release_tool import (
    take_up_engine_runs,
)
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
ACA_TAKE_UP = "takes_up_aca_if_eligible"
ACA_UNSUBSIDIZED = "takes_up_unsubsidized_aca_marketplace"
ACA_RATIO = "selected_marketplace_plan_benchmark_ratio"
CMS = "cms_aca_aptc_recipients_by_state"
UNSUBSIDIZED_TABLE = "cms_aca_unsubsidized_consumers_by_state"
#: The engine's defaults of the ACA price-response inputs, which the donor
#: rows store, as a national release does.
_PRICE_RESPONSE_DEFAULTS = dict(
    zip(ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS, (-1.0, 1.0, 0.0, 0.0), strict=True)
)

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
#: working-age adults and people over 65. Donor household 2's earner and ACS
#: household 6's are eligible for a premium tax credit, so the ACA runs give
#: each group a benchmark premium.
_PERSONS = (
    (1, 71, 0.0, None, True, True),
    (2, 34, 40_000.0, None, False, True),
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
            # No one reports Marketplace coverage or employer coverage, so
            # the ACA step's eligible pool rests on the engine alone.
            "has_marketplace_health_coverage_at_interview": False,
            "has_esi": False,
        }
    )
    tables = {"person": person}
    for entity in ("tax_unit", "spm_unit", "family", "marital_unit"):
        ids = np.unique(person[f"person_{entity}_id"].to_numpy())
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    # One tax unit per household: the donor units store the ACA inputs, the
    # ACS units hold them missing, for the ACA step to assign.
    tax_unit = tables["tax_unit"]
    acs_unit = np.asarray(
        [acs_household[unit // 10] for unit in tax_unit["tax_unit_id"]]
    )
    tax_unit[spine_column("tax_unit")] = np.where(
        acs_unit, ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE
    )
    donor_values = {
        ACA_TAKE_UP: [True, False, True],
        ACA_UNSUBSIDIZED: [False, True, False],
        ACA_RATIO: [1.0, 0.8, 1.0],
        **{
            column: [default] * 3
            for column, default in _PRICE_RESPONSE_DEFAULTS.items()
        },
    }
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        stored = iter(donor_values[column])
        tax_unit[column] = pd.Series(
            [np.nan if acs else next(stored) for acs in acs_unit],
            dtype=object if column in (ACA_TAKE_UP, ACA_UNSUBSIDIZED) else float,
        )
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


def _aca_targets() -> dict:
    """State counts of ACA takers for the ACA step: one taker per state for
    the premium tax credit and none unsubsidized."""

    return {
        "target_tables": {
            name: pd.DataFrame(
                {"state_fips": ["06", "36", "48"], "target": [value] * 3}
            )
            for name, value in ((CMS, 1.0), (UNSUBSIDIZED_TABLE, 0.0))
        }
    }


class _Step:
    """The tool's take-up steps in one context, recording each engine run's
    values and tables."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.module = load_tool_module()
        self.tmp_path = tmp_path
        # The tool refuses a staging summary with no null register; this
        # frame holds no column the register names, so nothing is filled.
        self.summary = write_summary(tmp_path / "staging.summary.json", {RENT: 0})
        # The signal check reads SSA and CMS counts this frame is too small
        # for; the comparison here is of the engine values and the assignment.
        # The step runs it as a stage of its check run (microcosm#2172), so the
        # stage's place passes here.
        monkeypatch.setattr(
            self.module,
            "_local_check",
            lambda stage, _evidence, **_options: SimpleNamespace(
                name=stage, passed=True, failures=()
            ),
        )
        self.values: list[np.ndarray] = []
        self.aca_tables: list[pd.DataFrame] = []
        self.frame = _frame()
        own = self.module.with_acs_local_ssi_medicaid_take_up

        def recording(frame, **options):
            for key in ("uncapped_ssi", "medicaid_eligibility"):
                options[key] = self._recorded(options[key])
            return own(frame, **options)

        monkeypatch.setattr(
            self.module, "with_acs_local_ssi_medicaid_take_up", recording
        )
        own_aca = self.module.with_acs_local_aca_take_up

        def recording_aca(frame, **options):
            options["aca_tax_units"] = self._recorded_tables(options["aca_tax_units"])
            return own_aca(frame, **options)

        monkeypatch.setattr(self.module, "with_acs_local_aca_take_up", recording_aca)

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

    def _recorded_tables(self, function):
        """``function``, recording the ACA tax-unit table it returns."""

        def call(mask, columns, tables):
            table = function(mask, columns, tables)
            self.aca_tables.append(table.copy())
            return table

        return call

    def run(self, *, label: str, workers=None) -> tuple[dict, dict, dict]:
        self.values = []
        self.aca_tables = []
        self.frame = _frame()
        batch_parent = self.tmp_path / f"batches-{label}"
        # The steps' engine runs read their household batches from the
        # staging H5 (tracker task 3.1 · 7): here, the frame they are given.
        with take_up_engine_runs(
            self.module,
            self.frame,
            self.tmp_path / f"staging-{label}",
            summary_path=self.summary,
            hh_chunk=_HH_CHUNK,
            batch_parent=batch_parent,
            workers=workers,
        ) as engine:
            result, receipt = self.module._with_local_ssi_medicaid_take_up(
                self.frame, seed=5, targets=_targets(), engine=engine
            )
            result, aca_receipt = self.module._with_local_aca_take_up(
                result, seed=5, targets=_aca_targets(), engine=engine
            )
        assert not batch_parent.exists(), label
        path = self.tmp_path / f"assignment-{label}.npz"
        self.module._write_ssi_medicaid_take_up(result, path)
        aca_path = self.tmp_path / f"aca-assignment-{label}.npz"
        self.module._write_aca_take_up(result, aca_path)
        person = result.table("person")
        outputs = {
            "engine_values": list(self.values),
            "assignment_file": path.read_bytes(),
            "assigned_sha256": receipt["assigned_sha256"],
            "take_up": person[["person_id", SSI, MEDICAID]],
            "aca_engine_tables": list(self.aca_tables),
            "aca_assignment_file": aca_path.read_bytes(),
            "aca_assigned_sha256": aca_receipt["assigned_sha256"],
            "aca_take_up": result.table("tax_unit")[
                ["tax_unit_id", *ACS_LOCAL_ACA_TAKE_UP_COLUMNS]
            ],
        }
        return outputs, receipt, aca_receipt


def test_pooled_take_up_runs_give_the_serial_values_and_assignment_with_the_real_engine(
    monkeypatch, tmp_path
) -> None:
    """Both steps in one context: two pool workers give the serial steps'
    engine values, ACA tables, assignments and digests, byte for byte, and
    every run, the ACA step's two included, runs in the pool, from the two
    batch file sets the steps' first run wrote."""
    step = _Step(monkeypatch, tmp_path)
    serial, _receipt, _aca_receipt = step.run(label="serial")
    uncapped_donor, eligible_donor, uncapped_acs, eligible_acs = serial["engine_values"]
    # The engine found SSI candidates and Medicaid-eligible persons in both
    # views, so the comparison is not of zeros.
    assert uncapped_donor.dtype == np.float64 and (uncapped_donor > 0).any()
    assert uncapped_acs.dtype == np.float64 and (uncapped_acs > 0).any()
    assert eligible_donor.dtype == np.bool_ and eligible_donor.any()
    assert eligible_acs.dtype == np.bool_ and eligible_acs.any()
    # The engine's ACA tables over the donor tax units, then the ACS ones,
    # with each unit's benchmark premium.
    donor_table, acs_table = serial["aca_engine_tables"]
    assert sorted(donor_table["tax_unit_id"]) == [10, 20, 30]
    assert sorted(acs_table["tax_unit_id"]) == [40, 50, 60, 70]
    assert (donor_table["slcsp"] > 0).any() and (acs_table["slcsp"] > 0).any()

    # The materialize stage's request to plan each run's pool when it starts
    # (tracker task 3.1 · 2).
    planning = step.module._LocalPoolPlanning(
        {"MICROCOSM_LOCAL_MATERIALIZE_WORKERS": "2"},
        total_memory_bytes=64 * 2**30,
        usable_cores=8,
    )
    pooled, receipt, aca_receipt = step.run(label="pooled", workers=planning)
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert [entry["plan"]["mode"] for entry in engine_runs] == ["pooled"] * 4
    assert [entry["batches"] for entry in engine_runs] == [2, 2, 2, 2]
    assert [entry["batch_files"] for entry in engine_runs] == [
        "written",
        "reused",
        "reused",
        "reused",
    ]
    aca_runs = aca_receipt["engine_prepass"].get("engine_runs")
    assert aca_runs is not None
    assert [entry["run"] for entry in aca_runs] == ["aca_source_inputs"] * 2
    assert [entry["plan"]["mode"] for entry in aca_runs] == ["pooled"] * 2
    assert [entry["batches"] for entry in aca_runs] == [2, 2]
    assert [entry["batch_files"] for entry in aca_runs] == ["reused", "reused"]
    for entry in [*engine_runs, *aca_runs]:
        assert entry["pool"]["units_completed"] == 2
        assert entry["pool"]["worker_starts"] >= 1
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)


# ---------------------------------------------------------------------------
# microcosm#1712 part B: the SNAP take-up step
# ---------------------------------------------------------------------------

SNAP = "takes_up_snap_if_eligible"
_ASSETS = ("bank_account_assets", "stock_assets", "bond_assets")


def _snap_frame() -> Frame:
    """The SSI step's frame after the earlier take-up stages, with the earner
    of ACS household 6 in an SPM unit of their own (microcosm#1061): two
    adults of one housing unit, one with no income and one with $42,000."""

    frame = _frame()
    person = frame.table("person").copy()
    # Every take-up flag the earlier stages assign is complete by now.
    person[SSI] = person[SSI].fillna(False).astype(bool)
    person[MEDICAID] = person[MEDICAID].fillna(True).astype(bool)
    earner = person.index[
        (person["person_household_id"] == 6)
        & (person["employment_income_before_lsr"] > 0)
    ]
    person.loc[earner, "person_spm_unit_id"] = 601
    # The earner's household holds liquid assets, which both its units take.
    for position, column in enumerate(_ASSETS):
        person[column] = np.where(
            person["employment_income_before_lsr"] > 20_000.0, 5_000.0 * position, 0.0
        )
    units = np.unique(person["person_spm_unit_id"].to_numpy())
    acs_unit = units >= 400
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = person
    tables["spm_unit"] = pd.DataFrame(
        {
            "spm_unit_id": units,
            spine_column("spm_unit"): np.where(
                acs_unit, ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE
            ),
            # The donor rows' stored flags, and the engine-free draw on ACS
            # rows.
            SNAP: np.asarray([True, False, True, False, True, True, False, True]),
            # Household 4's unit reports receipt.
            "receives_snap": units == 400,
        }
    )
    return Frame(tables, US_SCHEMA, {"household": frame.weights_for("household")})


def _snap_targets() -> dict:
    from microcosm.build.us_runtime.snap_fill_asset_propensity import (
        SNAP_FILL_ASSET_BAND_LABELS,
        SnapFillAssetOnlyPropensity,
    )

    bands = len(SNAP_FILL_ASSET_BAND_LABELS)
    return {
        "state_targets": pd.DataFrame(
            {"state_fips": ["06", "36", "48"], "target": [4.0, 3.0, 2.0]}
        ),
        "fill_propensity": SnapFillAssetOnlyPropensity(
            factors=tuple(float(value) for value in np.linspace(1.5, 0.5, bands)),
            donor_households=(100,) * bands,
            observed_receipt=(0.3,) * bands,
            expected_receipt=(0.3,) * bands,
            state_fips=(4, 8),
        ),
        "fill_propensity_source": {"name": "us_snap_state_take_up.json"},
    }


class _SnapStep:
    """The tool's SNAP take-up step, recording each engine run's values."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.module = load_tool_module()
        self.tmp_path = tmp_path
        self.summary = write_summary(tmp_path / "staging.summary.json", {RENT: 0})
        # The state gate on this frame's few units is not what is compared.
        # The step runs it as a stage of its check run (microcosm#2172), so the
        # stage's place passes here.
        monkeypatch.setattr(
            self.module,
            "_local_check",
            lambda stage, _evidence, **_options: SimpleNamespace(
                name=stage, passed=True, failures=()
            ),
        )
        self.values: list[np.ndarray] = []
        own = self.module.with_acs_local_snap_take_up

        def recording(frame, **options):
            share = options["benefit_month_share"]
            unit_ids = frame.table("spm_unit")["spm_unit_id"]

            def call(mask, columns):
                # The values by SPM-unit ID, recorded in the frame's order.
                values = share(mask, columns)
                units = unit_ids[unit_ids.isin(values.index)]
                self.values.append(values.reindex(units).to_numpy(copy=True))
                return values

            options["benefit_month_share"] = call
            return own(frame, **options)

        monkeypatch.setattr(self.module, "with_acs_local_snap_take_up", recording)

    def run(self, *, label: str, workers=None) -> tuple[dict, dict]:
        self.values = []
        batch_parent = self.tmp_path / f"snap-batches-{label}"
        frame = _snap_frame()
        # The step's engine runs read their household batches from the
        # staging H5 (tracker task 3.1 · 7): here, the frame it is given.
        with take_up_engine_runs(
            self.module,
            frame,
            self.tmp_path / f"snap-staging-{label}",
            summary_path=self.summary,
            hh_chunk=_HH_CHUNK,
            batch_parent=batch_parent,
            workers=workers,
        ) as engine:
            result, receipt = self.module._with_local_snap_take_up(
                frame, seed=5, targets=_snap_targets(), engine=engine
            )
        assert not batch_parent.exists(), label
        path = self.tmp_path / f"snap-assignment-{label}.npz"
        self.module._write_snap_take_up(result, path)
        outputs = {
            "engine_values": list(self.values),
            "assignment_file": path.read_bytes(),
            "assigned_sha256": receipt["assigned_sha256"],
            "take_up": result.table("spm_unit")[["spm_unit_id", SNAP]],
        }
        return outputs, receipt


def test_pooled_snap_runs_give_the_serial_month_shares_and_assignment_with_the_real_engine(
    monkeypatch, tmp_path
) -> None:
    step = _SnapStep(monkeypatch, tmp_path)
    serial, receipt = step.run(label="serial")
    donor, acs = serial["engine_values"]
    # One value per SPM unit: three donor units, five ACS units in four
    # housing units. The engine found units with a positive benefit in both
    # views and a unit without one (household 6's earner), so the comparison
    # is not of one value.
    assert donor.dtype == np.float64 and donor.shape == (3,)
    assert acs.dtype == np.float64 and acs.shape == (5,)
    assert ((acs >= 0.0) & (acs <= 1.0)).all()
    assert (donor > 0).any() and (acs > 0).any() and (acs == 0).any()
    # The ACS units in frame order are 400, 500, 600, 601 and 700: housing
    # unit 6's two SPM units get their own month shares.
    assert acs[2] > 0 and acs[3] == 0
    assert receipt["engine_prepass"]["acs_domain_units"] == int((acs > 0).sum())
    # The reporting unit takes up whatever the residual.
    flags = serial["take_up"].set_index("spm_unit_id")[SNAP]
    assert bool(flags[400]) is True

    # The materialize stage's request to plan each run's pool when it starts
    # (tracker task 3.1 · 2).
    planning = step.module._LocalPoolPlanning(
        {"MICROCOSM_LOCAL_MATERIALIZE_WORKERS": "2"},
        total_memory_bytes=64 * 2**30,
        usable_cores=8,
    )
    pooled, receipt = step.run(label="pooled", workers=planning)
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert [entry["run"] for entry in engine_runs] == ["snap_eligibility"] * 2
    assert [entry["plan"]["mode"] for entry in engine_runs] == ["pooled"] * 2
    assert [entry["batches"] for entry in engine_runs] == [2, 2]
    assert [entry["batch_files"] for entry in engine_runs] == ["written", "reused"]
    assert [entry["spm_units"] for entry in engine_runs] == [3, 5]
    for entry in engine_runs:
        assert entry["pool"]["units_completed"] == 2
        assert entry["pool"]["worker_starts"] >= 1
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)
