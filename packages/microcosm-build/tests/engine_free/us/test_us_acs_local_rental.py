"""Synthetic records for the bounded ACS rental adjustment."""

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.acs_local_rental import (
    OFFSETS,
    PARTS,
    RENT,
    adjust_rent,
    check_rent,
)


def _people(rent, offsets):
    people = pd.DataFrame(0.0, index=range(len(rent)), columns=PARTS)
    people["rental_income"] = np.asarray(rent, dtype=float)
    for i, column in enumerate(OFFSETS, 1):
        people[column] = np.asarray(offsets, dtype=float) * (i / 10)
    people["farm_rent_income"] = 8.0
    people["estate_income"] = 9.0
    return people


def _surface():
    # A gain and loss in each direction, one exactly at the reach boundary,
    # then a state with a binding AGI limit and a nonfiling household.
    return (
        np.array([1, 1, 2, 2, 3, 4, 4]),
        np.array([2, 1, 1, 1, 1, 2, 1], dtype=float),
        np.ones(7, dtype=bool),
        {
            1: (260, 140, 5, 100_000),
            2: (5, 70, 5, 100_000),
            3: (115, 110, 5, 100_000),
            4: (700, 400, 5, 20_000),
        },
        np.array([True] * 6 + [False]),
    )


def test_the_written_names_are_the_first_parts_of_the_answer():
    assert (*OFFSETS, RENT) == PARTS[:5]


def test_gain_loss_reach_boundary_and_gross_budget():
    before = _people([100, -60, 90, -20, 110, 200, 200], [400] * 6 + [40])
    initial = before.copy()
    after, records = adjust_rent(before, *_surface())
    pd.testing.assert_frame_equal(before, initial)
    check_rent(before, after, *_surface())
    np.testing.assert_allclose(after.rental_income, [150, -40, 45, -40, 110, 240, 220])
    np.testing.assert_allclose(before.sum(axis=1), after.sum(axis=1))
    np.testing.assert_allclose(after.loc[0, list(OFFSETS)], [35, 70, 105, 140])
    np.testing.assert_allclose(after.loc[2, list(OFFSETS)], [44.5, 89, 133.5, 178])
    pd.testing.assert_series_equal(before.loc[4], after.loc[4])
    for state, factor, gross in (
        ("1", 1.5, 120),
        ("2", 0.5, 65),
        ("3", 1, 0),
        ("4", 1.2, 100),
    ):
        row = records[state]
        assert row["out_of_reach"] == (state != "3")
        assert row["m"] == pytest.approx(factor)
        assert row["gross_movement"] == pytest.approx(gross)
        for name, frame in (("offsets_before", before), ("offsets_after", after)):
            states, weights, *_ = _surface()
            for column in OFFSETS:
                total = frame[column] @ (weights * (states == int(state)))
                assert row[name][column] == pytest.approx(total)
    assert records["4"]["agi_limit"] == 100
    assert records["4"]["miss_limit"] == 300
    assert records["4"]["largest_limit_share"] == 1


def test_nearest_factor_on_plateau_and_excluded_people():
    before = _people(
        [200_000, 80, 50, 0, 50, 50, 50, 50],
        [500_000, 20, 0, 20, 20, 20, 20, 20],
    )
    before.loc[7, OFFSETS[0]] = np.nan
    args = (
        np.ones(8, dtype=int),
        np.ones(8),
        # Dependent, donor and blank answer are ineligible.
        np.array([True] * 4 + [False] * 3 + [True]),
        {1: (500_000, 200_330, 20, 100_000_000)},
        np.ones(8, dtype=bool),
    )
    after, records = adjust_rent(before, *args)
    check_rent(before, after, *args)
    np.testing.assert_allclose(after.rental_income.iloc[:2], [300_000, 90])
    pd.testing.assert_frame_equal(before.iloc[2:], after.iloc[2:])
    row = records["1"]
    assert row["m"] == pytest.approx(1.5)
    assert row["people_changed"] == 2
    assert sum(row["unchanged"].values()) == 6
    assert row["largest_limit_share"] == 1


@pytest.mark.parametrize("person,delta", [(4, -1), (5, 1), (1, -2), (0, -1)])
def test_gate_rejects_budget_or_factor_drift_even_with_balanced_parts(person, delta):
    before = _people([100, -60, 90, -20, 110, 200, 200], [400] * 6 + [40])
    after, _ = adjust_rent(before, *_surface())
    after.loc[person, "rental_income"] += delta
    for i, column in enumerate(OFFSETS, 1):
        after.loc[person, column] -= delta * (i / 10)
    with pytest.raises(ValueError):
        check_rent(before, after, *_surface())


def test_fixed_seed_population_keeps_answers_and_protected_rows():
    rng = np.random.default_rng(703)
    n = 512
    before = _people(rng.normal(0, 2000, n), rng.uniform(0, 4000, n))
    states = rng.integers(1, 4, n)
    weights = rng.uniform(1, 10, n)
    eligible = rng.random(n) < 0.6
    filers = rng.random(n) < 0.9
    targets = {}
    for state, miss in enumerate([50_000, -50_000, 0], 1):
        start = before.rental_income @ (weights * filers * (states == state))
        targets[state] = (start + miss, start, 100, 4_000_000)
    args = states, weights, eligible, targets, filers
    after, _ = adjust_rent(before, *args)
    check_rent(before, after, *args)
    delta = after.rental_income - before.rental_income
    np.testing.assert_allclose(before.sum(axis=1), after.sum(axis=1))
    protected = ~eligible | (states == 3)
    pd.testing.assert_frame_equal(before[protected], after[protected])
    np.testing.assert_array_equal(
        np.sign(after.rental_income), np.sign(before.rental_income)
    )
    assert (after[list(OFFSETS)] >= 0).all().all()
    for state, direction in ((1, 1), (2, -1)):
        movement = delta[states == state] * direction
        assert (movement >= 0).all()
        assert movement.abs() @ weights[states == state] == pytest.approx(20_000)


def test_filing_units_before_households_and_export_round_trip(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from microcosm.build.us_runtime.acs_rental_surface import (
        AGI,
        RENT,
        check_final_reach,
        rental_inputs,
        with_adjusted_rent,
    )
    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
    from test_support.microcosm_build.us_acs_local_reviewed_nulls import (
        load_tool_module,
    )

    tool = load_tool_module()
    from build_us_acs_multispine_base import _legacy

    people = _people([100, 30, -20, 40, 50, 70], [400] * 6)
    people["age"] = 40
    people["tax_unit_role_input"] = ["HEAD", "DEPENDENT"] + ["HEAD"] * 4
    people["acs_interest_dividend_rental_income"] = [517, 447, 397, np.nan, 467, 487]
    people["person_id"] = np.arange(6)
    tables = {"person": people}
    for entity in US_SCHEMA.entities:
        if entity == "person":
            continue
        ids = [1, 1, 2, 3, 4, 5] if entity == "tax_unit" else [1, 1, 1, 2, 3, 4]
        people[f"person_{entity}_id"] = ids
        tables[entity] = pd.DataFrame({f"{entity}_id": np.unique(ids)})
    tables["household"]["state_fips"] = [6, 6, 6, 7]
    tables["household"]["household_spine"] = ["acs_2024_1yr"] * 2 + [
        "asec_puf",
        "acs_2024_1yr",
    ]
    weights = np.array([2.0, 3.0, 4.0, 1.0])
    frame = Frame(tables, US_SCHEMA, {"household": Weights(weights, WeightKind.DESIGN)})

    def spec(state, name, value, mode="sum"):
        return SimpleNamespace(
            family="irs_soi",
            value=value,
            metadata=dict(
                ledger_geography_level="state",
                source_variable=name,
                measure_mode=mode,
                state_fips=str(state),
                agi_lower_bound="-inf",
                agi_upper_bound="inf",
                filing_status="All",
            ),
        )

    specs = [
        spec(6, RENT, 1000),
        spec(6, RENT, 4, "indicator_sum"),
        spec(6, AGI, 1e6),
        spec(7, RENT, 70),
        spec(7, AGI, 1e6),
    ]
    filed = np.array([True, False, True, True, True])
    inputs = rental_inputs(frame, specs, 0.1, filed, people.rental_income.to_numpy())
    assert inputs[3][6] == (1000, 580, 100, 1e6)
    np.testing.assert_array_equal(inputs[2], [True, False, True, False, False, True])
    done, receipt = with_adjusted_rent(frame, frame, inputs)
    assert receipt["6"]["people_changed"] == 2
    path = tmp_path / "rental.h5"
    _legacy._write_dataset(done, path, period=2024)
    stored = tool._load_staging_frame(path)
    np.testing.assert_array_equal(
        stored.person.rental_income, [200, 30, -10, 40, 50, 70]
    )
    pd.testing.assert_frame_equal(stored.person[list(PARTS)], done.person[list(PARTS)])
    matrix = np.zeros((5, 4))
    matrix[3, 3] = 70
    check_final_reach(specs, matrix, weights, inputs[3])
    matrix[3, 3] = 78
    with pytest.raises(ValueError, match="out of rental reach"):
        check_final_reach(specs, matrix, weights, inputs[3])

    original = tmp_path / "original.h5"
    _legacy._write_dataset(frame, original, period=2024)
    digest = tool._sha256(original)
    args = SimpleNamespace(
        staging_h5=original,
        checkpoint_dir=tmp_path / "checkpoint",
        bounded_rent=True,
        target_loss_cap=0.1,
        out_h5=path,
    )
    monkeypatch.setattr(
        tool,
        "_rental_engine_inputs",
        lambda *_: (filed, people.rental_income.to_numpy()),
    )

    @tool._with_rental_baseline
    def materialize(run):
        if getattr(run, "rental_baseline", False):
            return tool._write_rental_stage(
                run, frame, specs, {"output": {"sha256": digest}}, digest
            )
        assert run.rental_targets == inputs[3]
        summary = tool._load_json(run.staging_summary)
        assert summary["rental_states"] == receipt
        assert tool._sha256(original) == digest
        identity = {"staging_sha256": summary["output"]["sha256"]}
        tool._check_investment_export(run, identity)
        run.out_h5 = original
        with pytest.raises(SystemExit, match="Consumer export changed"):
            tool._check_investment_export(run, identity)

    materialize(args)


def test_materialize_refuses_the_step_without_its_baseline():
    from types import SimpleNamespace

    from test_support.microcosm_build.us_acs_local_reviewed_nulls import (
        load_tool_module,
    )

    tool = load_tool_module()
    # main runs the baseline around the stage; a direct call has none.
    with pytest.raises(SystemExit, match="needs its baseline run first"):
        tool.do_materialize.__wrapped__(SimpleNamespace(bounded_rent=True))


OWN = {"own_investment": {}, "own_investment_gate": True}
RENT_DONE = {"rental_states": {}}


@pytest.mark.parametrize(
    ("staged", "asked", "refusal"),
    [
        ({}, {}, None),
        (OWN, {"own_investment": True}, None),
        (OWN, {}, "must match the gated staging file"),
        ({}, {"own_investment": True}, "must match the gated staging file"),
        (
            {**OWN, "own_investment_gate": False},
            {"own_investment": True},
            "must match the gated staging file",
        ),
        (RENT_DONE, {"rental_targets": {}}, None),
        (RENT_DONE, {}, "Use the original staging input"),
        ({}, {"rental_targets": {}}, "Use the original staging input"),
    ],
)
def test_materialize_takes_only_the_staging_file_of_its_options(
    staged, asked, refusal, monkeypatch, tmp_path
):
    import json
    from types import SimpleNamespace

    from test_support.microcosm_build.us_acs_local_reviewed_nulls import (
        load_tool_module,
    )

    class AcceptedError(Exception):
        pass

    def accepted(_args):
        raise AcceptedError

    tool = load_tool_module()
    for name in (
        "_local_materialize_workers",
        "_require_main_feed",
        "_require_staged_ladder",
    ):
        monkeypatch.setattr(tool, name, lambda *_a: None)
    # The first step after the two refusals, in a county run.
    monkeypatch.setattr(tool.county_surface, "load_run_county_facts", accepted)
    summary = tmp_path / "staging.summary.json"
    summary.write_text(json.dumps(staged))
    args = SimpleNamespace(
        families="soi",
        geographies="state,county",
        soi_mode=tool.SOI_MODE_STATE_COUNTY,
        cd_holdout_fraction=0.0,
        staging_summary=summary,
        **asked,
    )
    expected = (
        pytest.raises(AcceptedError)
        if refusal is None
        else pytest.raises(SystemExit, match=refusal)
    )
    with expected:
        tool.do_materialize.__wrapped__(args)


@pytest.mark.parametrize("flag", ["own_investment", "bounded_rent"])
def test_checkpoint_options_are_symmetric(flag):
    from types import SimpleNamespace

    from test_support.microcosm_build.us_acs_local_reviewed_nulls import (
        load_tool_module,
    )

    tool = load_tool_module()
    off = SimpleNamespace(own_investment=False, bounded_rent=False)
    on = SimpleNamespace(target_loss_cap=0.8, **{flag: True})
    assert tool._income_options(off) == {}
    identity = tool._income_options(on)
    assert flag in identity
    tool._require_income_options(on, identity)
    with pytest.raises(SystemExit, match="checkpoint"):
        tool._require_income_options(off, identity)
    with pytest.raises(SystemExit, match="checkpoint"):
        tool._require_income_options(on, {})


def test_both_steps_on_fixed_seed_households():
    from microcosm.build.us_runtime.acs_own_investment import (
        ANSWER,
        require_own_investment,
        with_own_investment,
    )
    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    rng = np.random.default_rng(2024)
    n = 512
    ids = np.arange(n)
    households = ids // 2
    people = pd.DataFrame(rng.uniform(0, 1000, (n, len(PARTS))), columns=PARTS)
    people["person_id"] = ids
    people["age"] = rng.integers(18, 90, n)
    people["tax_unit_role_input"] = np.where(ids % 2, "SPOUSE", "HEAD")
    people[ANSWER] = rng.integers(-1000, 8000, n).astype(float)
    people.loc[rng.random(n) < 0.1, ANSWER] = np.nan
    tables = {"person": people}
    for entity in US_SCHEMA.entities:
        if entity != "person":
            people[f"person_{entity}_id"] = households
            tables[entity] = pd.DataFrame({f"{entity}_id": np.arange(n // 2)})
    tables["household"]["state_fips"] = 6
    weights = rng.uniform(1, 10, n // 2)
    frame = Frame(tables, US_SCHEMA, {"household": Weights(weights, WeightKind.DESIGN)})
    own, _ = with_own_investment(frame)
    answered = people[ANSWER].notna().to_numpy()
    original = own.person
    start = original.rental_income @ weights[households]
    final, receipt = adjust_rent(
        original,
        np.full(n, 6),
        weights[households],
        answered,
        {6: (start - 50_000, start, 1000, 1e6)},
        np.ones(n, bool),
    )
    assert receipt["6"]["people_changed"] > 0
    require_own_investment(final, np.ones(n, bool))
    pd.testing.assert_frame_equal(people[~answered], final[~answered])
    np.testing.assert_allclose(
        final.loc[answered, list(PARTS)].sum(axis=1), people.loc[answered, ANSWER]
    )
