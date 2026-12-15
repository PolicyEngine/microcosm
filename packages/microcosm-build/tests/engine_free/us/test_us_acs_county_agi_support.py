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
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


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


def test_command_replays_r2_take_up_in_order_before_checking_agi(
    check, tmp_path, monkeypatch
):
    staging = tmp_path / "staging.h5"
    summary = staging.with_suffix(".summary.json")
    summary.write_text("{}")
    feed = tmp_path / "feed"
    feed.write_bytes(b"fixture")
    out = tmp_path / "report.json"
    frame = _frame()
    release = _stub_release(frame)
    calls = []

    def seed_take_up(staging_frame, *, seed):
        assert staging_frame is frame
        assert seed == 42
        calls.append("seed")
        return frame.with_columns("tax_unit", takes_up_eitc=[True] * 6), {}

    def stage(filled, *, targets, summary_path, seed, hh_chunk):
        assert filled.table("tax_unit").takes_up_eitc.all()
        assert (summary_path, seed, hh_chunk) == (summary, 42, 2)
        calls.append(targets)
        return filled, {}

    def agi(filled, *args, **kwargs):
        assert kwargs["batch"] == 1
        assert filled.table("tax_unit").takes_up_eitc.all()
        calls.append("agi")
        return np.ones(6), {}

    release._sha256 = check._release_tool()._sha256
    release.ACA_FAMILY = "aca"
    release.state_admin_surface = lambda path, families: SimpleNamespace(
        compiled_registry=path, ri_substitutions=()
    )
    release.acs_local_ssi_medicaid_take_up_targets = lambda path, compiled: (
        "ssi",
        compiled,
    )
    release.acs_local_aca_take_up_targets = lambda path, compiled: ("aca", compiled)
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
    assert calls == ["seed", ("ssi", (feed, ())), ("aca", (feed, ())), "agi"]
    report = json.loads(out.read_text())
    assert report["feed"] == str(feed)
    assert report["feed_sha256"] == hashlib.sha256(b"fixture").hexdigest()
    assert report["expect_feed_sha256"] == report["feed_sha256"]
    assert report["seed"] == 42

    def replace_feed(path, compiled):
        path.write_bytes(b"newer feed")
        return "aca", compiled

    release.acs_local_aca_take_up_targets = replace_feed
    with pytest.raises(SystemExit, match="changed while this check was reading it"):
        check.main(arguments)


def test_take_up_targets_do_not_depend_on_the_rows_r2_adds(check) -> None:
    """R2 also compiles county facts and ladder populations; the pre-check does
    not. Those rows must leave the take-up targets as they are."""
    import build_us_fiscal_refresh_release as builder

    release = check._release_tool()

    def spec(name, value, level, **metadata):
        metadata["ledger_geography_level"] = level
        return SimpleNamespace(name=name, value=value, metadata=metadata)

    # Two roles can fill one ACA table, and each table takes one row a state.
    one_role_a_table = {
        table: role for role, table in builder.US_ACA_TARGET_ROLE_TABLES.items()
    }
    roles = [builder.US_MEDICAID_ENROLLMENT_TARGET_ROLE, *one_role_a_table.values()]
    main = [
        spec(
            f"{role}.{state}", 10.0 * state, "state", state_fips=state, target_role=role
        )
        for role in roles
        for state in (1, 6)
    ]
    for band in builder.US_SSI_TAKE_UP_AGE_TARGETS:
        main.append(
            spec(
                f"ssi.{band.key}",
                5.0,
                "country",
                target_role=builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE,
                age_lower_bound=band.minimum_age or 0,
                age_upper_bound=(
                    float("inf") if band.maximum_age is None else band.maximum_age + 1
                ),
            )
        )
    added = [
        spec(f"{role}.county", 3.0, "county", state_fips=1, target_role=role)
        for role in roles
    ]
    added += [
        spec("ssi.county", 2.0, "county", state_fips=1, target_role="ssi_recipients"),
        spec("population.state", 9.0, "state", state_fips=1, target_role="population"),
    ]

    def targets(specs):
        compiled = (SimpleNamespace(specs=tuple(specs)), ({"state": "44"},))
        ssi_medicaid = release.acs_local_ssi_medicaid_take_up_targets(
            "unread", compiled=compiled
        )
        aca = release.acs_local_aca_take_up_targets("unread", compiled=compiled)
        tables = aca["target_tables"]
        return (
            ssi_medicaid["ssi_band_targets"],
            ssi_medicaid["medicaid_state_targets"].to_dict("records"),
            ssi_medicaid["medicaid_substitutions"],
            {name: table.to_dict("records") for name, table in tables.items()},
        )

    precheck = targets(main)
    assert len(precheck[0]) == 3 and len(precheck[1]) == 2 and precheck[3]
    assert targets([*main, *added]) == precheck


def test_feed_pin_refuses_mismatch_before_staging_load(check, tmp_path):
    feed = tmp_path / "feed"
    feed.write_bytes(b"fixture")
    staging = tmp_path / "staging.h5"
    staging.with_suffix(".summary.json").write_text("{}")
    with pytest.raises(SystemExit, match="feed.*sha256.*mismatch"):
        check.main(
            [
                "--h5",
                str(staging),
                "--feed",
                str(feed),
                "--expect-feed-sha256",
                "0" * 64,
            ]
        )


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
        SimpleNamespace(
            CountryTaxBenefitSystem=lambda: SimpleNamespace(
                variables={"files_return_for_aca_ptc": None}
            ),
            Microsimulation=Simulation,
        ),
    )
    monkeypatch.setattr(fiscal, "_dataset_from_frame", lambda frame, **kwargs: frame)
    monkeypatch.setattr(
        release, "project_input_only", lambda frame, **kwargs: (frame, {})
    )
    monkeypatch.setattr(release, "fill_reviewed_nulls", lambda *args, **kwargs: None)

    def agi(batch):
        sizes.clear()
        return release._household_agi(
            frame, tmp_path / "summary.json", hh_chunk=4, batch=batch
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
