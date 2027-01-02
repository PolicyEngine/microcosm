"""The pre-R2 check for counties whose SOI AGI row would be empty (microcosm#922).

``tools/check_us_acs_county_agi_support.py`` lists counties that have
households but none with a nonzero AGI: R2's ``attach_surface`` refuses such
a county after the engine pass. These tests stub the engine pass (the
household AGI), so no country engine is imported; the engine-tier test
``engine_workflow/us/test_us_acs_county_agi_support_engine.py`` runs it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_local_release_tool import (
    staging_households_of,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
requires_pytables = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="requires pytables (the build environment)",
)


@pytest.fixture(scope="module")
def check():
    path = _TEST_PATHS.repository / "tools" / "check_us_acs_county_agi_support.py"
    spec = importlib.util.spec_from_file_location("check_us_county_agi", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _frame(person_columns: dict[str, list] | None = None) -> Frame:
    """Six households in three counties of state 01, one person each.

    01001 and 01003 hold two donor households each; 01005 holds two ACS
    households, the second a group-quarters record.
    """

    n = 6
    ids = np.arange(1, n + 1)
    person = pd.DataFrame(
        {
            "person_id": ids,
            **{f"person_{entity}_id": ids for entity in US_SCHEMA.group_entities},
            "age": np.full(n, 40.0),
            **(person_columns or {}),
        }
    )
    tables = {"person": person}
    for entity in US_SCHEMA.group_entities:
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    household = tables["household"]
    household["state_fips"] = np.full(n, 1)
    household["county_fips"] = [1001, 1001, 1003, 1003, 1005, 1005]
    household["county_fips_2023"] = household["county_fips"]
    household["household_spine"] = pd.Series(
        ["asec_puf"] * 4 + ["acs_2024_1yr"] * 2, dtype=object
    )
    household["TYPEHUGQ"] = [np.nan] * 4 + [1.0, 3.0]
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(n), WeightKind.CALIBRATED)},
    )


def test_report_lists_counties_with_households_but_no_nonzero_agi(check) -> None:
    households = _frame().table("household")
    nonzero = np.asarray([True, True, False, False, False, True])

    report = check.county_agi_report(
        households,
        nonzero,
        county_column="county_fips_2023",
        county_populations={1001: 10.0, 1003: 5.0, 1005: 5.0, 1007: 3.0},
    )

    assert report["at_risk"] == ["01003"]
    assert report["at_risk_detail"]["01003"] == {
        "households": 2,
        "supporting_households": 2,
        "households_with_agi_income": 0,
    }
    # 1007 has ladder population but no household after the minimum-support
    # moves (the report's input), so R2's check_support refuses it.
    assert report["no_household"] == ["01007"]
    assert report["unsupported_counties"] == ["01007"]
    # A group-quarters record counts for AGI but not for support.
    assert report["by_county"]["01005"]["supporting_households"] == 1
    assert report["fewer_than_min_support_with_agi_income"] == ["01001", "01005"]
    assert report["counties_outside_ladder"] == []
    assert check.exit_status(report) == check.EXIT_R2_REFUSES


def test_report_lists_the_counties_r2_refuses_before_its_engine_pass(check) -> None:
    households = _frame().table("household").copy()
    # 01005 keeps only its group-quarters record, and one household names
    # 01009, a county outside the ladder.
    households["county_fips_2023"] = [1001, 1001, 1003, 1009, 1003, 1005]
    nonzero = np.ones(len(households), dtype=bool)

    report = check.county_agi_report(
        households,
        nonzero,
        county_column="county_fips_2023",
        county_populations={1001: 10.0, 1003: 5.0, 1005: 5.0},
    )

    assert report["at_risk"] == []
    assert report["no_household"] == []
    assert report["counties_outside_ladder"] == ["01009"]
    assert report["unsupported_counties"] == ["01005"]
    assert check.exit_status(report) == check.EXIT_R2_REFUSES
    # Without the ladder neither list is checked.
    unladdered = check.county_agi_report(
        households, nonzero, county_column="county_fips_2023"
    )
    assert unladdered["counties_outside_ladder"] is None
    assert unladdered["unsupported_counties"] is None
    assert check.exit_status(unladdered) == 0


def test_exit_status_3_takes_precedence_over_2(check) -> None:
    at_risk = {"at_risk": ["01003"], "counties_outside_ladder": []}
    assert check.exit_status({**at_risk, "unsupported_counties": []}) == 2
    assert check.exit_status({**at_risk, "unsupported_counties": ["01005"]}) == 3
    assert (
        check.exit_status(
            {
                **at_risk,
                "counties_outside_ladder": ["01009"],
                "unsupported_counties": [],
            }
        )
        == 3
    )
    assert check.exit_status({"at_risk": [], "unsupported_counties": None}) == 0


def test_ladder_support_moves_no_household_when_a_county_is_outside_the_ladder(
    check, monkeypatch: pytest.MonkeyPatch
) -> None:
    import microcosm.build.us_runtime.puma_ladder as puma_ladder

    households = _frame().table("household")
    surface = check.county_surface
    planned = []
    monkeypatch.setattr(puma_ladder, "load_us_puma_ladder", lambda path: "ladder")
    monkeypatch.setattr(surface, "county_puma_overlaps", lambda path, column: {})

    def plan(
        households, populations, overlaps, *, county_column, per_county, household_agi
    ):
        planned.append(sorted(populations))
        return [], {"rewritten_columns": [county_column], "moves": []}

    monkeypatch.setattr(surface, "plan_minimum_support", plan)
    for populations, expected in (
        # 01005 is outside this ladder: R2 refuses the run before any move.
        ({1001: 10.0, 1003: 5.0, 1007: 3.0}, []),
        # Every county is in the ladder and 01007 has no household: R2 plans
        # its moves.
        ({1001: 10.0, 1003: 5.0, 1005: 5.0, 1007: 3.0}, [[1001, 1003, 1005, 1007]]),
    ):
        planned.clear()
        monkeypatch.setattr(
            surface,
            "with_county_populations",
            lambda ladder, known, geographies, *, county_column, _p=populations: {
                "county": _p
            },
        )

        _moved, ladder_populations, support = check.ladder_support(
            households,
            Path("ladder.npz"),
            county_column="county_fips_2023",
            county_min_support=3,
        )

        assert ladder_populations == populations
        assert planned == expected
        assert (support is None) is (not expected)


_NEVER_DEFAULT = frozenset(
    {
        ("person", "takes_up_ssi_if_eligible"),
        ("person", "is_blind"),
        ("spm_unit", "takes_up_snap_if_eligible"),
    }
)


#: The columns of ``_NEVER_DEFAULT`` that an R2 stage fills on ACS rows;
#: ``is_blind`` stands in for one that staging must fill.
_STAGE_FILLED = frozenset(
    {
        ("person", "takes_up_ssi_if_eligible"),
        ("spm_unit", "takes_up_snap_if_eligible"),
    }
)
#: One person per household: persons 5 and 6 are ACS rows.
_PERSON_SPINE = ["asec_puf"] * 4 + ["acs_2024_1yr"] * 2


def _hold_back(check, frame, agi_inputs):
    return check.hold_back_null_runtime_columns(
        frame,
        never_default_filled=_NEVER_DEFAULT,
        stage_filled=_STAGE_FILLED,
        agi_inputs=agi_inputs,
    )


def test_null_stage_filled_columns_on_acs_rows_outside_the_agi_are_held_back(
    check,
) -> None:
    frame = _frame(
        {
            "person_spine": _PERSON_SPINE,
            "takes_up_ssi_if_eligible": [True, True, True, True, np.nan, True],
            "is_blind": [False] * 6,
        }
    )

    held_frame, held = _hold_back(check, frame, {"is_blind", "age"})

    assert held == {"person": ["takes_up_ssi_if_eligible"]}
    assert "takes_up_ssi_if_eligible" not in held_frame.table("person").columns
    assert "is_blind" in held_frame.table("person").columns
    assert held_frame.n("household") == frame.n("household")


@pytest.mark.parametrize(
    ("columns", "agi_inputs", "message"),
    [
        # An R2 stage fills it on the ACS rows, but the SOI AGI or filing decision reads it.
        (
            {"takes_up_ssi_if_eligible": [True] * 4 + [np.nan, True]},
            {"takes_up_ssi_if_eligible"},
            r"person\.takes_up_ssi_if_eligible: the SOI AGI or filing decision reads it",
        ),
        # R2's stages fill the ACS rows only; this null is on a donor row.
        (
            {"takes_up_ssi_if_eligible": [np.nan] + [True] * 4 + [np.nan]},
            {"age"},
            r"person\.takes_up_ssi_if_eligible: null on 1 non-ACS row",
        ),
        # No R2 stage fills it, so staging must, on any spine.
        (
            {"is_blind": [False] * 4 + [np.nan, False]},
            {"age"},
            r"person\.is_blind: no R2 stage fills it",
        ),
    ],
    ids=["agi-input", "donor-row", "staging-filled"],
)
def test_never_default_nulls_r2_refuses_are_refused(
    check, columns, agi_inputs, message
) -> None:
    frame = _frame({"person_spine": _PERSON_SPINE, **columns})

    with pytest.raises(SystemExit, match=message):
        _hold_back(check, frame, agi_inputs)


def test_a_null_stage_filled_column_without_a_spine_tag_is_refused(check) -> None:
    frame = _frame({"takes_up_ssi_if_eligible": [True] * 4 + [np.nan, True]})

    with pytest.raises(SystemExit, match="no person_spine column"):
        _hold_back(check, frame, {"age"})


def test_a_frame_without_null_runtime_columns_is_returned_as_is(check) -> None:
    frame = _frame({"takes_up_ssi_if_eligible": [True] * 6})

    held_frame, held = _hold_back(check, frame, {"age"})

    assert held == {}
    assert held_frame is frame


@dataclass(frozen=True)
class _Closure:
    input_leaves: tuple[str, ...]


def test_agi_engine_inputs_include_filing_inputs(check) -> None:
    class _Index:
        def variable_dependency_closure(self, name):
            if name == "files_return_for_aca_ptc":
                return _Closure(("age", "takes_up_eitc", "takes_up_aca_if_eligible"))
            assert name == "adjusted_gross_income"
            return _Closure(("age", "employment_income_before_lsr"))

    assert check.agi_engine_inputs(_Index()) == {
        "age",
        "employment_income_before_lsr",
        "takes_up_eitc",
        "takes_up_aca_if_eligible",
    }


def _formula_variable(formula) -> SimpleNamespace:
    return SimpleNamespace(
        get_formula=lambda period: formula, adds=None, subtracts=None
    )


def test_the_probe_runs_a_formula_as_a_pass_without_a_reform(check) -> None:
    """The probe's simulation has no baseline, as an engine pass without a
    reform has none (R2's and the check's): a behavioral response that returns
    then reads nothing, while asking the simulation anything else, or reading
    a variable, is a read."""

    def responds(population, period, parameters):
        if population.simulation.baseline is None:
            return 0
        return population("household_net_income", period)

    def branches(population, period, parameters):
        return population.simulation.get_branch("baseline")

    def reads(population, period, parameters):
        return population("household_net_income", period)

    assert check._reads_nothing(_formula_variable(responds), "2024", None)
    assert not check._reads_nothing(_formula_variable(branches), "2024", None)
    assert not check._reads_nothing(_formula_variable(reads), "2024", None)


def _stub_release(frame: Frame) -> SimpleNamespace:
    return SimpleNamespace(_load_staging_frame=lambda path: frame)


def _write_staging(path: Path, frame: Frame | None = None) -> Path:
    """``frame`` (by default :func:`_frame`) written as a staging H5."""

    from microcosm.build.us_runtime.h5_io import (
        LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
        write_nullable_us_h5,
    )

    write_nullable_us_h5(
        _frame() if frame is None else frame,
        path,
        period=2024,
        artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    )
    return path


def test_command_exits_2_and_reports_an_at_risk_county(
    check, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging.h5"
    staging.write_bytes(b"")
    (tmp_path / "staging.summary.json").write_text("{}")
    out = tmp_path / "report.json"
    monkeypatch.setattr(check, "_release_tool", lambda: _stub_release(_frame()))
    calls = []

    def agi(frame, summary_path, *, release, hh_chunk, batch):
        calls.append((summary_path, hh_chunk, batch))
        # 01003's households have an AGI of 0; a negative AGI is stored.
        return np.asarray([100.0, 0.0, 0.0, 0.0, -5.0, 0.0]), {"stub": True}

    monkeypatch.setattr(check, "household_agi", agi)

    status = check.main(["--h5", str(staging), "--out", str(out)])

    report = json.loads(out.read_text())
    assert status == check.EXIT_AT_RISK
    assert report["exit_status"] == check.EXIT_AT_RISK
    assert report["at_risk"] == ["01003"]
    # Without --puma-ladder, R2's support refusals are not checked.
    assert report["unsupported_counties"] is None
    assert report["households_with_agi_income"] == 2
    assert report["agi_engine"] == {"stub": True}
    assert report["minimum_support"] is None
    # The summary path defaults as R2's does: the H5 with .summary.json.
    assert calls == [(tmp_path / "staging.summary.json", check.DEFAULT_HH_CHUNK, 5_000)]

    def healthy(frame, summary_path, *, release, hh_chunk, batch):
        return np.asarray([1.0, 0.0, 0.0, 2.0, 0.0, 3.0]), {}

    monkeypatch.setattr(check, "household_agi", healthy)
    assert check.main(["--h5", str(staging), "--county-column", "county_fips"]) == 0


def test_command_exits_3_when_r2_refuses_before_its_engine_pass(
    check, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging.h5"
    staging.write_bytes(b"")
    (tmp_path / "staging.summary.json").write_text("{}")
    out = tmp_path / "report.json"
    monkeypatch.setattr(check, "_release_tool", lambda: _stub_release(_frame()))
    # 01003's households have an AGI of 0, so it is also at risk.
    monkeypatch.setattr(
        check,
        "household_agi",
        lambda frame, path, *, release, hh_chunk, batch: (
            np.asarray([1.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
            {},
        ),
    )
    calls = []

    def ladder(households, path, *, county_column, county_min_support, household_agi):
        calls.append((path, county_column, county_min_support))
        # 01005 is not in this ladder.
        return households, {1001: 10.0, 1003: 5.0}, None

    monkeypatch.setattr(check, "ladder_support", ladder)
    ladder_path = tmp_path / "ladder.npz"

    status = check.main(
        ["--h5", str(staging), "--puma-ladder", str(ladder_path), "--out", str(out)]
    )

    report = json.loads(out.read_text())
    assert status == check.EXIT_R2_REFUSES
    assert report["exit_status"] == check.EXIT_R2_REFUSES
    assert report["at_risk"] == ["01003"]
    assert report["counties_outside_ladder"] == ["01005"]
    assert report["unsupported_counties"] == []
    assert calls == [
        (
            ladder_path,
            check.county_surface.COUNTY_COLUMN_2023,
            check.county_surface.DEFAULT_COUNTY_MIN_SUPPORT,
        )
    ]


def test_an_agi_below_float32_resolution_is_stored_as_zero(
    check, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging.h5"
    staging.write_bytes(b"")
    summary = tmp_path / "other.summary.json"
    summary.write_text("{}")
    monkeypatch.setattr(check, "_release_tool", lambda: _stub_release(_frame()))
    monkeypatch.setattr(
        check,
        "household_agi",
        lambda frame, path, *, release, hh_chunk, batch: (
            np.asarray([1.0, 0.0, 1e-50, 0.0, 1.0, 0.0]),
            {},
        ),
    )

    status = check.main(["--h5", str(staging), "--staging-summary", str(summary)])

    assert status == check.EXIT_AT_RISK


def test_command_refuses_without_a_staging_summary(
    check, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging.h5"
    staging.write_bytes(b"")
    monkeypatch.setattr(check, "_release_tool", lambda: _stub_release(_frame()))

    with pytest.raises(SystemExit, match="Staging summary not found"):
        check.main(["--h5", str(staging)])


@requires_pytables
def test_command_replays_r2_take_up_in_order_before_checking_agi(
    check, tmp_path, monkeypatch
):
    """With ``--feed`` the check replays R2's take-up steps as materialize
    runs them (tracker task 3.1 · 7): it hashes the staging H5 first, loads
    only the columns the steps read, never the whole frame, runs both steps
    in one context of engine runs that read their batches from the staging H5
    it hashed and write them in a new directory beside it, removed when the
    steps end, and hands the AGI pass the frame with every stored column.
    A batch directory a killed pre-check left beside the staging H5 is
    removed first; materialize's own batch directories are not touched."""

    real = check._release_tool()
    staging = _write_staging(tmp_path / "staging.h5")
    summary = staging.with_suffix(".summary.json")
    summary.write_text("{}")
    feed = tmp_path / "feed"
    feed.write_bytes(b"fixture")
    out = tmp_path / "report.json"
    stored = _frame()
    killed_run = tmp_path / f"{check.COUNTY_AGI_TAKE_UP_BATCH_DIRECTORY}killed"
    (killed_run / "take_up_batches_donor").mkdir(parents=True)
    (killed_run / "take_up_batches_donor" / "batch-0.pkl").write_bytes(b"left")
    materialize_batches = tmp_path / "take_up_batches_of_materialize"
    materialize_batches.mkdir()
    release = SimpleNamespace(
        _load_staging_frame=lambda *_a, **_k: pytest.fail("loaded the whole frame"),
        _materialize_columns=real._materialize_columns,
        _open_staging_households=real._open_staging_households,
        _with_stored_columns=real._with_stored_columns,
    )
    loads = []

    def load_columns(path, columns, *, expected_sha256):
        loads.append((path, columns, expected_sha256))
        return real._load_staging_columns(
            path, columns, expected_sha256=expected_sha256
        )

    release._load_staging_columns = load_columns
    calls = []

    def seed_take_up(staging_frame, *, seed):
        # The steps get the loaded columns of every household, and not the
        # columns only the AGI pass reads.
        households = staging_frame.table("household")
        assert households["state_fips"].tolist() == (
            stored.table("household")["state_fips"].tolist()
        )
        assert "county_fips" not in households.columns
        assert seed == 42
        calls.append("seed")
        return staging_frame.with_columns("tax_unit", takes_up_eitc=[True] * 6), {}

    engines = []

    def stage(filled, *, targets, seed, engine):
        assert filled.table("tax_unit").takes_up_eitc.all()
        assert seed == 42
        # One context, with no request to plan a pool, for both take-up
        # steps' engine runs (tracker task 3.1 · 5), reading the staging H5
        # it hashed and writing beside it (tracker task 3.1 · 7).
        assert isinstance(engine, real._TakeUpEngineRuns)
        assert (engine.summary_path, engine.hh_chunk) == (summary, 2)
        assert engine.workers is None
        assert engine.staging_h5 == staging
        assert engine.staging_sha256 == hashlib.sha256(staging.read_bytes()).hexdigest()
        assert engine.batch_parent.parent == tmp_path
        assert engine.batch_parent.is_dir()
        engines.append(engine)
        calls.append(targets)
        return filled, {}

    def agi(filled, *args, **kwargs):
        assert kwargs["batch"] == 1
        assert filled.table("tax_unit").takes_up_eitc.all()
        for entity in stored.entities:
            assert set(stored.table(entity).columns) <= set(
                filled.table(entity).columns
            ), entity
        calls.append("agi")
        return np.ones(6), {}

    def targets(name, path, compiled):
        assert path != feed
        assert compiled == (path, ())
        return name

    release._sha256 = real._sha256
    release._TakeUpEngineRuns = real._TakeUpEngineRuns
    release.ACA_FAMILY = "aca"
    release.state_admin_surface = lambda path, families: SimpleNamespace(
        compiled_registry=path, ri_substitutions=()
    )
    release.acs_local_ssi_medicaid_take_up_targets = lambda path, compiled: targets(
        "ssi", path, compiled
    )
    release.acs_local_aca_take_up_targets = lambda path, compiled: targets(
        "aca", path, compiled
    )
    release._with_local_take_up = seed_take_up
    release._with_local_ssi_medicaid_take_up = release._with_local_aca_take_up = stage
    monkeypatch.setattr(check, "_release_tool", lambda: release)
    monkeypatch.setattr(check, "household_agi", agi)
    arguments = [
        "--h5",
        str(staging),
        "--feed",
        str(feed),
        "--expect-feed-sha256",
        hashlib.sha256(b"fixture").hexdigest(),
        "--batch",
        "1",
        "--out",
        str(out),
        "--seed",
        "42",
        "--hh-chunk",
        "2",
    ]
    assert check.main(arguments) == 0
    assert calls == ["seed", "ssi", "aca", "agi"]
    ssi_medicaid_engine, aca_engine = engines
    assert aca_engine is ssi_medicaid_engine
    ((loaded_path, columns, digest),) = loads
    assert (Path(loaded_path), columns) == (staging, real._materialize_columns())
    assert digest == hashlib.sha256(staging.read_bytes()).hexdigest()
    assert not ssi_medicaid_engine.batch_parent.exists()
    assert ssi_medicaid_engine.batch_parent.name.startswith(
        check.COUNTY_AGI_TAKE_UP_BATCH_DIRECTORY
    )
    assert {path.name for path in tmp_path.iterdir()} == {
        "staging.h5",
        "staging.summary.json",
        "feed",
        "report.json",
        materialize_batches.name,
    }
    report = json.loads(out.read_text())
    assert report["feed"] == str(feed)
    assert report["feed_sha256"] == hashlib.sha256(b"fixture").hexdigest()
    assert report["expect_feed_sha256"] == report["feed_sha256"]
    assert report["seed"] == 42


def _take_up_feed(
    tmp_path, *, medicaid=500, aptc=100, include_bronze=True, district_bands=None
):
    """A natural California Medicaid row supplies the template for missing RI.

    ``district_bands`` maps a district to its population: one ACS age band of
    every age, which a run with the PUMA ladder needs (microcosm#2036).
    """
    from microcosm.build.us_runtime import target_nesting
    from microcosm.build.us_runtime.fiscal_targets import (
        US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID,
        US_JCT_TAX_EXPENDITURE_TARGET_REFERENCES,
        US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
    )
    from test_support.microcosm_build import us_fiscal_targets as facts

    rows = [
        # The compiler always resolves these references.
        *(
            facts._ledger_fact_for_reference(ref, value=1.0)
            for ref in US_JCT_TAX_EXPENDITURE_TARGET_REFERENCES
        ),
        facts._cms_state_enrollment_fact(
            "2024-12",
            state="ca",
            state_fips="06",
            measure_id="total_medicaid_enrollment",
            value=medicaid,
        ),
        facts._cms_aptc_recipients_fact(st="ri", fips="44", value=aptc),
    ]
    if include_bronze:
        bronze = facts._dynamic_ledger_fact(
            source_record_id="cms_aca.oep2024.state_metal.ri.bronze_aptc_consumers",
            source_name="cms_aca",
            measure_id="bronze_aptc_consumers",
            value=30,
            geography_level="state",
            geography_id="0400000US44",
            groupby_value_id="ri",
            layout_record_set_id="cms_aca.oep2024.state_metal",
        )
        bronze["observed_measure"]["unit"] = "count"
        rows.append(bronze)
    for band, lower, upper, value in (
        ("under_18", 0, 18, 10),
        ("age_18_to_64", 18, 65, 20),
        ("age_65_or_older", 65, None, 30),
    ):
        constraints = [{"variable": "age", "operator": ">=", "value": lower}]
        if upper is not None:
            constraints.append({"variable": "age", "operator": "<", "value": upper})
        rows.append(
            facts._ssa_ssi_by_age_fact(
                groupby_value_id=band, value=value, universe_constraints=constraints
            )
        )

    # The ladder splits the state population and the county facts split the
    # two required state SOI totals. Each has one county in this fixture.
    pep = "census_pep.v2025.cy2024.state_resident_population_age_bands.44"
    population = facts._dynamic_ledger_fact(
        source_record_id=f"{pep}.all_ages.population",
        source_name="census_pep",
        source_concept=target_nesting.PEP_POPULATION_CONCEPT,
        measure_id="population",
        value=1_000,
        geography_level="state",
        geography_id="0400000US44",
        groupby_dimension="age",
        groupby_value_id="all_ages",
        layout_record_set_id=pep,
        layout_record_set_spec_id=US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
        universe_constraints=[{"variable": "age", "operator": ">=", "value": 0}],
    )
    population["observed_measure"]["unit"] = "count"
    rows.append(population)
    # A ladder run takes each district's population row from its ACS age
    # bands as they nest in its state's age groups (microcosm#2036). Here one
    # band holds every age, as the state's one group does.
    for district, value in sorted((district_bands or {}).items()):
        s0101 = f"census_acs.acs1_2024.s0101.congressional_district_age.{district:04d}"
        band = facts._dynamic_ledger_fact(
            source_record_id=f"{s0101}.all_ages.population",
            source_name="census_acs",
            measure_id="population",
            value=value,
            geography_level="congressional_district",
            geography_id=f"5001900US{district:04d}",
            groupby_dimension="age",
            groupby_value_id="all_ages",
            layout_record_set_id=s0101,
            layout_record_set_spec_id=US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID,
            universe_constraints=[{"variable": "age", "operator": ">=", "value": 0}],
        )
        band["observed_measure"]["unit"] = "count"
        rows.append(band)
    record_set = "irs_soi.ty2022.historic_table_2.state_broad.ri"
    for measure, value, unit in (
        ("return_count", 500, "count"),
        ("adjusted_gross_income", 50_000, "usd"),
    ):
        row = facts._dynamic_ledger_fact(
            source_record_id=f"{record_set}.all.{measure}",
            source_name="irs_soi",
            measure_id=measure,
            value=value,
            period_value=2022,
            geography_level="state",
            geography_id="0400000US44",
            layout_record_set_id=record_set,
            dimensions={"income_range": "all", "filing_status": "all"},
        )
        row["observed_measure"]["unit"] = unit
        rows.append(row)
    for year in (2022, 2024):
        rows.append(
            facts._cbo_income_source_projection_fact(
                year, "adjusted_gross_income", value=50_000
            )
        )
    feed = tmp_path / "consumer_facts.jsonl"
    feed.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return feed


@pytest.fixture(params=[False, True], ids=["aptc-only", "aptc-and-bronze"])
def include_bronze(request):
    return request.param


def _expected_aca_tables(include_bronze):
    tables = {
        "cms_aca_aptc_recipients_by_state": [
            {
                "state_fips": "44",
                "target": 100,
                "source_record_id": "cms_aca.oep2024.state_marketplace.ri.aptc_recipients",
            }
        ]
    }
    if include_bronze:
        tables["cms_aca_bronze_aptc_consumers_by_state"] = [
            {
                "state_fips": "44",
                "target": 30,
                "source_record_id": "cms_aca.oep2024.state_metal.ri.bronze_aptc_consumers",
            }
        ]
    return tables


def test_take_up_targets_do_not_depend_on_the_rows_r2_adds(
    check, tmp_path, monkeypatch, include_bronze
) -> None:
    from microcosm.build import us_runtime
    from microcosm.build.us_runtime import target_nesting
    from test_support.microcosm_build import us_county_tier, us_population_tier

    release = check._release_tool()
    feed = _take_up_feed(
        tmp_path, include_bronze=include_bronze, district_bands={4401: 1_000}
    )
    ladder = target_nesting.LadderPopulations(
        districts={4401: 1_000},
        counties={44007: 1_000},
        period=us_population_tier.LADDER_PERIOD,
    )
    crosswalk = tmp_path / "crosswalk.csv"
    us_population_tier.crosswalk(ladder.districts).assign(weight=1.0).to_csv(
        crosswalk, index=False
    )
    monkeypatch.setattr(
        us_runtime,
        "default_congressional_district_vintage_crosswalk_path",
        lambda: crosswalk,
    )
    county_facts = SimpleNamespace(
        rows=[
            us_county_tier.households_fact(44007, 400),
            us_county_tier.soi_county_fact(44007, "return_count", 500),
            us_county_tier.soi_county_fact(44007, "adjusted_gross_income", 50_000),
        ]
    )

    precheck = release.state_admin_surface(feed, ["medicaid", release.ACA_FAMILY])
    r2 = release.state_admin_surface(
        feed,
        ["medicaid", release.ACA_FAMILY, "soi"],
        soi_mode=release.SOI_MODE_STATE_COUNTY,
        county_facts=county_facts,
        population_ladder=ladder,
        geographies=["state", "cd", "county"],
    )
    assert r2.populations["county"] == {44007: 1_000}
    assert r2.county_receipts["soi"]
    assert any(
        record["state_fips"] == "44" and record["applied"]
        for record in precheck.ri_substitutions
    )
    assert r2.ri_substitutions == precheck.ri_substitutions

    def targets(surface):
        compiled = (surface.compiled_registry, surface.ri_substitutions)
        ssi_medicaid = release.acs_local_ssi_medicaid_take_up_targets(
            feed, compiled=compiled
        )
        aca = release.acs_local_aca_take_up_targets(feed, compiled=compiled)
        ssi_medicaid["medicaid_state_targets"] = ssi_medicaid[
            "medicaid_state_targets"
        ].to_dict("records")
        aca["target_tables"] = {
            name: table.to_dict("records")
            for name, table in aca["target_tables"].items()
        }
        assert aca["target_tables"] == _expected_aca_tables(include_bronze)
        return ssi_medicaid, aca

    ssi_medicaid, aca = targets(precheck)
    assert len(ssi_medicaid["ssi_band_targets"]) == 3
    assert {row["state_fips"] for row in ssi_medicaid["medicaid_state_targets"]} == {
        "06",
        "44",
    }
    assert targets(r2) == (ssi_medicaid, aca)


def _write_manifest(directory, facts_sha256):
    from microcosm.build.ledger_artifact import CONSUMER_ARTIFACT_SCHEMA_VERSION

    manifest = directory / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": CONSUMER_ARTIFACT_SCHEMA_VERSION,
                "facts_sha256": facts_sha256,
            }
        )
    )
    return manifest


@pytest.fixture
def feed_command(check, tmp_path, monkeypatch):
    # The staging H5 is written with PyTables.
    pytest.importorskip("tables")
    copies = tmp_path / "copies"
    copies.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(copies))
    release = check._release_tool()
    monkeypatch.setattr(check, "_release_tool", lambda: release)
    staging = _write_staging(tmp_path / "staging.h5")
    staging.with_suffix(".summary.json").write_text("{}")
    yield release, ["--h5", str(staging)]
    assert not list(copies.iterdir())
    # The take-up steps' batch directory beside the staging H5 is gone.
    assert not [path for path in tmp_path.iterdir() if path.name.startswith("take_up")]


@pytest.mark.parametrize("directory", [False, True], ids=["file", "directory"])
@pytest.mark.parametrize("restore", ["never", "before_compile", "after_compile"])
def test_take_up_uses_one_private_feed_copy(
    check, feed_command, tmp_path, monkeypatch, directory, restore, include_bronze
):
    release, arguments = feed_command
    source = tmp_path / "source"
    source.mkdir()
    (source / "unused.json").write_text("{}")
    out = tmp_path / "report.json"

    def write_source(*, bronze=include_bronze, **values):
        facts = _take_up_feed(source, include_bronze=bronze, **values)
        digest = hashlib.sha256(facts.read_bytes()).hexdigest()
        if directory:
            manifest = _write_manifest(source, digest)
            return source, digest, hashlib.sha256(manifest.read_bytes()).hexdigest()
        return facts, digest, None

    feed, digest, manifest_digest = write_source()

    load_columns = release._load_staging_columns

    def load_staging(path, columns, *, expected_sha256):
        write_source(medicaid=600, aptc=200, bronze=not include_bronze)
        if restore == "before_compile":
            write_source()
        return load_columns(path, columns, expected_sha256=expected_sha256)

    compile_surface = release.state_admin_surface
    compiled_from = []

    def surface(path, families):
        files = path.iterdir() if directory else path.parent.iterdir()
        compiled_from.append((path, {p.name for p in files}))
        result = compile_surface(path, families)
        if restore == "after_compile":
            # The old check saw A at both hashes even when it compiled B.
            write_source()
        return result

    received = {}

    def record_targets(frame, *, targets, **kwargs):
        received.update(targets)
        return frame, {}

    release._load_staging_frame = lambda *_a, **_k: pytest.fail("loaded whole")
    release._load_staging_columns = load_staging
    release.state_admin_surface = surface
    release._with_local_take_up = lambda frame, **kwargs: (frame, {})
    release._with_local_ssi_medicaid_take_up = record_targets
    release._with_local_aca_take_up = record_targets
    monkeypatch.setattr(check, "household_agi", lambda *a, **kw: (np.ones(6), {}))
    assert check.main([*arguments, "--feed", str(feed), "--out", str(out)]) == 0
    medicaid = received["medicaid_state_targets"].set_index("state_fips")
    assert medicaid.loc["06", "target"] == 500
    assert {
        name: table.to_dict("records")
        for name, table in received["target_tables"].items()
    } == _expected_aca_tables(include_bronze)
    [(copy, files)] = compiled_from
    assert copy != feed
    assert files == (
        {"manifest.json", "consumer_facts.jsonl"} if directory else {copy.name}
    )
    assert not copy.exists()
    report = json.loads(out.read_text())
    assert report["feed"] == str(feed)
    assert report["feed_sha256"] == digest
    assert report["feed_manifest_sha256"] == manifest_digest


def test_directory_feed_summary_without_out(
    check, feed_command, tmp_path, monkeypatch, capsys
):
    release, arguments = feed_command
    facts = _take_up_feed(tmp_path)
    digest = hashlib.sha256(facts.read_bytes()).hexdigest()
    manifest = _write_manifest(tmp_path, digest)
    release._load_staging_frame = lambda *_a, **_k: pytest.fail("loaded whole")
    release._with_local_take_up = lambda frame, **kwargs: (frame, {})
    release._with_local_ssi_medicaid_take_up = release._with_local_take_up
    release._with_local_aca_take_up = release._with_local_take_up
    monkeypatch.setattr(check, "household_agi", lambda *a, **kw: (np.ones(6), {}))

    assert (
        check.main(
            [*arguments, "--feed", str(tmp_path), "--expect-feed-sha256", digest]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["feed_sha256"] == digest
    assert (
        summary["feed_manifest_sha256"]
        == hashlib.sha256(manifest.read_bytes()).hexdigest()
    )


def test_feed_copy_preserves_the_loaders_manifest_check(check, feed_command, tmp_path):
    release, arguments = feed_command
    _take_up_feed(tmp_path)
    _write_manifest(tmp_path, "0" * 64)
    release._load_staging_frame = lambda *_a, **_k: pytest.fail("loaded whole")
    with pytest.raises(ValueError, match="fact rows do not match the manifest hash"):
        check.main([*arguments, "--feed", str(tmp_path)])


def test_feed_pin_refuses_mismatch_before_staging_load(check, feed_command, tmp_path):
    release, arguments = feed_command
    feed = _take_up_feed(tmp_path)
    release._load_staging_frame = lambda *_a, **_k: pytest.fail("loaded staging")
    release._load_staging_columns = lambda *_a, **_k: pytest.fail("loaded staging")
    release.state_admin_surface = lambda *args: pytest.fail("compiled targets")
    with pytest.raises(SystemExit, match="feed.*sha256.*mismatch"):
        check.main([*arguments, "--feed", str(feed), "--expect-feed-sha256", "0" * 64])


def test_missing_manifest_does_not_mask_a_wrong_facts_hash(
    check, feed_command, tmp_path
):
    release, arguments = feed_command
    _take_up_feed(tmp_path)
    release._load_staging_frame = lambda *_a, **_k: pytest.fail("loaded whole")
    arguments.extend(["--feed", str(tmp_path)])
    with pytest.raises(SystemExit, match="feed sha256 mismatch"):
        check.main([*arguments, "--expect-feed-sha256", "0" * 64])
    with pytest.raises(
        FileNotFoundError, match="Ledger consumer artifact has no manifest.json"
    ):
        check.main(arguments)


def test_feed_pin_requires_feed(check, capsys):
    with pytest.raises(SystemExit):
        check._parse_args(["--h5", "staging.h5", "--expect-feed-sha256", "0" * 64])
    assert "--expect-feed-sha256 requires --feed" in capsys.readouterr().err


def test_explicit_seed_even_zero_requires_feed(check, capsys):
    with pytest.raises(SystemExit) as exc:
        check._parse_args(["--h5", "staging.h5", "--seed", "0"])
    assert exc.value.code == 2
    assert "--seed requires --feed" in capsys.readouterr().err


def test_agi_batches_preserve_order_and_check_both_id_vectors(
    check, monkeypatch, tmp_path
):
    import build_us_fiscal_refresh_release as fiscal

    release = check._release_tool()
    from test_support.microcosm_build.us_batched_target_materialization import (
        ACA_INPUTS,
    )

    frame = _frame().with_columns(
        "tax_unit",
        would_file_taxes_voluntarily=[False] * 6,
        **{name: [value] * 6 for name, value in ACA_INPUTS.items()},
    )
    sizes = []
    reverse = None

    class Simulation:
        # The current-law system policyengine-us builds when it is imported.
        default_tax_benefit_system_instance = SimpleNamespace(
            variables={"files_return_for_aca_ptc": None}
        )

        def __init__(self, dataset):
            sizes.append(dataset.n("household"))
            self.ids = dataset.table("household").household_id.to_numpy()

        def calculate(self, name, period):
            if name in ("household_id", "tax_unit_id"):
                return pd.Series(self.ids[::-1] if name == reverse else self.ids)
            if name == "files_return_for_aca_ptc":
                return self.ids % 2 == 1
            assert name == "adjusted_gross_income"
            return self.ids * -100.0

        def get_holder(self, variable):
            return SimpleNamespace(get_known_periods=lambda: ())

    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(Microsimulation=Simulation),
    )
    monkeypatch.setattr(fiscal, "_dataset_from_frame", lambda frame, **kwargs: frame)
    monkeypatch.setattr(
        release, "project_input_only", lambda frame, **kwargs: (frame, {})
    )
    monkeypatch.setattr(
        release, "fill_reviewed_nulls", lambda frame, *args, **kwargs: (frame, [], [])
    )

    def agi(batch):
        # The pass reads each chunk's other columns from the staging H5
        # (tracker task 3.1 · 8); the frame holds every column it stores.
        sizes.clear()
        with staging_households_of(release, frame, tmp_path / "staging") as (
            staging,
            staging_h5,
        ):
            return release._household_agi(
                frame,
                staging,
                tmp_path / "summary.json",
                staging_h5=staging_h5,
                hh_chunk=4,
                batch=batch,
            )

    whole = agi(10)
    assert sizes == [4, 2]
    np.testing.assert_array_equal(whole, [-100, 0, -300, 0, -500, 0])
    np.testing.assert_array_equal(agi(3), whole)
    assert sizes == [3, 1, 2]
    np.testing.assert_array_equal(agi(1), whole)
    assert sizes == [1] * 6
    for reverse in ("tax_unit_id", "household_id"):
        with pytest.raises(RuntimeError, match=reverse):
            agi(2)
