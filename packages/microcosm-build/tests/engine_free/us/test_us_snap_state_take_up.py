"""US SNAP state take-up stage tests (microcosm #372)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime import (
    US_SNAP_HOUSEHOLDS_TARGET_TABLE,
    US_SNAP_STATE_TAKE_UP_ANCHOR,
    US_SNAP_STATE_TAKE_UP_STAGE,
    US_SNAP_TAKE_UP_OUTPUT_COLUMN,
    US_SOURCE_MANIFEST,
    us_snap_state_take_up_gate,
    with_us_snap_state_take_up,
)
from microcosm.build.us_runtime.snap_state_take_up import (
    US_SNAP_BENEFIT_MONTH_SHARE_COLUMN,
    US_SNAP_ELIGIBILITY_COLUMN,
    US_SNAP_FILL_DRAW_COLUMN,
    US_SNAP_FILL_PROPENSITY_COLUMN,
    US_SNAP_MONTH_WEIGHT_COLUMN,
    us_snap_source_spm_unit_table,
    with_us_snap_state_take_up_rate,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

TIME_PERIOD = 2024


def _person_table(rows: list[dict]) -> pd.DataFrame:
    baseline = {"SPM_SNAPSUB": 0.0}
    records = []
    for index, row in enumerate(rows):
        record = dict(baseline)
        record.update(row)
        record.setdefault("person_id", index + 1)
        record.setdefault("person_spm_unit_id", index + 1)
        records.append(record)
    return pd.DataFrame(records)


def _us_frame(
    person_rows: list[dict],
    *,
    household_weights: list[float] | None = None,
) -> Frame:
    person = _person_table(person_rows)
    n = len(person)
    person["person_household_id"] = person["person_spm_unit_id"]
    household_ids = person["person_household_id"].to_numpy()
    unique_households = np.unique(household_ids)
    person["person_tax_unit_id"] = person["person_household_id"] + 1_000
    person["person_family_id"] = person["person_household_id"] + 3_000
    person["person_marital_unit_id"] = np.arange(n, dtype="int64") + 4_000
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": unique_households}),
        "tax_unit": pd.DataFrame({"tax_unit_id": unique_households + 1_000}),
        "spm_unit": pd.DataFrame(
            {"spm_unit_id": np.unique(person["person_spm_unit_id"])}
        ),
        "family": pd.DataFrame({"family_id": unique_households + 3_000}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.arange(n, dtype="int64") + 4_000}
        ),
    }
    weights = household_weights or [1.0] * len(unique_households)
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                values=np.asarray(weights, dtype=np.float64),
                kind=WeightKind.DESIGN,
            )
        },
    )


def _without_snapsub(frame: Frame) -> Frame:
    """The frame without the raw ASEC subsidy, as ACS local rows come."""
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = tables["person"].drop(columns=["SPM_SNAPSUB"])
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )


def _state_targets(rows: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "state_fips": state,
                "target": target,
                "source_record_id": f"usda_snap.fy2024.test.{state}",
            }
            for state, target in rows
        ]
    )


class TestManifestDeclaration:
    def test_stage_is_declared_with_calibrated_ops(self) -> None:
        stage = US_SOURCE_MANIFEST.stage_map()[US_SNAP_STATE_TAKE_UP_STAGE]
        assert tuple(stage.outputs) == (US_SNAP_TAKE_UP_OUTPUT_COLUMN,)
        kinds = [operation.kind for operation in stage.operations]
        assert kinds == [
            "read_table",
            "assign_binary_from_rate",
            "calibrate_binary_assignment",
        ]
        calibrate = stage.operations[-1]
        assert calibrate.parameters["targets"] == [US_SNAP_HOUSEHOLDS_TARGET_TABLE]
        assert calibrate.parameters["preserve_true_anchor"] == (
            US_SNAP_STATE_TAKE_UP_ANCHOR
        )
        assert calibrate.parameters["domain"] == US_SNAP_ELIGIBILITY_COLUMN
        # Both the rate prior and the count calibration read the fill draw
        # (microcosm#1712 part 2).
        assign = stage.operations[1]
        assert assign.parameters["draw"] == US_SNAP_FILL_DRAW_COLUMN
        assert calibrate.parameters["draw"] == US_SNAP_FILL_DRAW_COLUMN
        # Units count by their share of the year's benefit months (#1713).
        assert calibrate.parameters["weight"] == US_SNAP_MONTH_WEIGHT_COLUMN


class TestSourceTable:
    def test_anchor_derives_from_reported_subsidy(self) -> None:
        frame = _us_frame(
            [{"SPM_SNAPSUB": 2_400.0}, {"SPM_SNAPSUB": 0.0}, {"SPM_SNAPSUB": 0.0}]
        )
        table = us_snap_source_spm_unit_table(
            frame,
            is_snap_eligible=np.asarray([True, True, False]),
            state_fips=np.asarray(["6", "6", "36"]),
            seed=0,
        )
        assert table[US_SNAP_STATE_TAKE_UP_ANCHOR].tolist() == [True, False, False]
        assert table["state_fips"].tolist() == ["06", "06", "36"]
        assert table["spm_unit_weight"].tolist() == [1.0, 1.0, 1.0]
        # Without a propensity the fill draw is the stable draw.
        assert table[US_SNAP_FILL_PROPENSITY_COLUMN].tolist() == [1.0, 1.0, 1.0]
        assert (
            table[US_SNAP_FILL_DRAW_COLUMN].tolist()
            == table["stable_spm_unit_draw"].tolist()
        )
        # Without month shares, the eligibility flag is the share.
        assert table[US_SNAP_BENEFIT_MONTH_SHARE_COLUMN].tolist() == [1.0, 1.0, 0.0]
        assert table[US_SNAP_MONTH_WEIGHT_COLUMN].tolist() == [1.0, 1.0, 0.0]

    def test_fill_draw_is_the_stable_draw_over_the_propensity(self) -> None:
        frame = _us_frame([{}, {}, {}])
        table = us_snap_source_spm_unit_table(
            frame,
            is_snap_eligible=np.asarray([True, True, True]),
            state_fips=np.asarray(["06", "06", "06"]),
            seed=0,
            fill_propensity=np.asarray([2.0, 1.0, 0.25]),
        )
        np.testing.assert_allclose(
            table[US_SNAP_FILL_DRAW_COLUMN],
            table["stable_spm_unit_draw"] / np.asarray([2.0, 1.0, 0.25]),
        )

    @pytest.mark.parametrize(
        ("propensity", "message"),
        [
            ([1.0], "must align with the spm_unit table"),
            ([1.0, 0.0], "positive and finite"),
            ([1.0, np.inf], "positive and finite"),
        ],
    )
    def test_bad_fill_propensities_are_refused(self, propensity, message) -> None:
        frame = _us_frame([{}, {}])
        with pytest.raises(ValueError, match=message):
            us_snap_source_spm_unit_table(
                frame,
                is_snap_eligible=np.asarray([True, True]),
                state_fips=np.asarray(["06", "06"]),
                seed=0,
                fill_propensity=np.asarray(propensity),
            )

    def test_month_weight_is_weight_times_benefit_month_share(self) -> None:
        frame = _us_frame([{}, {}, {}], household_weights=[2.0, 4.0, 3.0])
        table = us_snap_source_spm_unit_table(
            frame,
            is_snap_eligible=np.asarray([True, True, False]),
            state_fips=np.asarray(["06", "06", "06"]),
            seed=0,
            benefit_month_share=np.asarray([0.25, 1.0, 0.0]),
        )
        assert table[US_SNAP_BENEFIT_MONTH_SHARE_COLUMN].tolist() == [0.25, 1.0, 0.0]
        assert table[US_SNAP_MONTH_WEIGHT_COLUMN].tolist() == [0.5, 4.0, 0.0]

    @pytest.mark.parametrize(
        ("share", "message"),
        [
            ([0.5], "must align with the spm_unit table"),
            ([0.5, 1.5], r"must lie in \[0, 1\]"),
            ([0.5, np.nan], r"must lie in \[0, 1\]"),
            ([0.5, 0.0], "positive exactly where is_snap_eligible is true"),
        ],
    )
    def test_bad_benefit_month_shares_are_refused(self, share, message) -> None:
        frame = _us_frame([{}, {}])
        with pytest.raises(ValueError, match=message):
            us_snap_source_spm_unit_table(
                frame,
                is_snap_eligible=np.asarray([True, True]),
                state_fips=np.asarray(["06", "06"]),
                seed=0,
                benefit_month_share=np.asarray(share),
            )

    def test_misaligned_inputs_are_refused(self) -> None:
        frame = _us_frame([{}, {}])
        with pytest.raises(ValueError, match="must align with the spm_unit table"):
            us_snap_source_spm_unit_table(
                frame,
                is_snap_eligible=np.asarray([True]),
                state_fips=np.asarray(["06", "06"]),
                seed=0,
            )

    def test_missing_raw_column_is_refused(self) -> None:
        frame = _us_frame([{}, {}])
        tables = {entity: frame.table(entity).copy() for entity in frame.entities}
        tables["person"] = tables["person"].drop(columns=["SPM_SNAPSUB"])
        stripped = Frame(
            tables,
            frame.schema,
            {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        )
        with pytest.raises(ValueError, match="SPM_SNAPSUB"):
            us_snap_source_spm_unit_table(
                stripped,
                is_snap_eligible=np.asarray([True, True]),
                state_fips=np.asarray(["06", "06"]),
                seed=0,
            )

    def test_without_a_supplied_anchor_or_keys_the_table_is_todays(self) -> None:
        # microcosm#1712 part B: the national tool passes neither argument.
        # The anchor is read from SPM_SNAPSUB and a unit without source
        # identity draws on its id, as before.
        frame = _us_frame([{"SPM_SNAPSUB": 2_400.0}, {}, {"SPM_SNAPSUB": 600.0}])
        arguments = {
            "is_snap_eligible": np.asarray([True, True, False]),
            "state_fips": np.asarray(["06", "06", "36"]),
            "seed": 7,
        }
        table = us_snap_source_spm_unit_table(frame, **arguments)
        explicit = us_snap_source_spm_unit_table(
            frame, **arguments, reported_receipt=None, draw_keys=None
        )
        pd.testing.assert_frame_equal(explicit, table)
        assert table[US_SNAP_STATE_TAKE_UP_ANCHOR].tolist() == [True, False, True]
        np.testing.assert_array_equal(
            table["stable_spm_unit_draw"],
            stable_identity_uniforms(
                ["1", "2", "3"], seed=7, salt=US_SNAP_TAKE_UP_OUTPUT_COLUMN
            ),
        )

    def test_a_supplied_anchor_replaces_the_reported_subsidy(self) -> None:
        table = us_snap_source_spm_unit_table(
            _without_snapsub(_us_frame([{}, {}, {}])),
            is_snap_eligible=np.asarray([True, True, False]),
            state_fips=np.asarray(["06", "06", "06"]),
            seed=0,
            reported_receipt=np.asarray([False, True, True]),
        )
        assert table[US_SNAP_STATE_TAKE_UP_ANCHOR].tolist() == [False, True, True]

    def test_a_supplied_anchor_equal_to_the_subsidy_gives_the_same_table(
        self,
    ) -> None:
        frame = _us_frame([{"SPM_SNAPSUB": 2_400.0}, {}, {}])
        arguments = {
            "is_snap_eligible": np.asarray([True, True, False]),
            "state_fips": np.asarray(["06", "06", "06"]),
            "seed": 3,
            "benefit_month_share": np.asarray([0.5, 1.0, 0.0]),
        }
        pd.testing.assert_frame_equal(
            us_snap_source_spm_unit_table(
                frame, **arguments, reported_receipt=np.asarray([True, False, False])
            ),
            us_snap_source_spm_unit_table(frame, **arguments),
        )

    @pytest.mark.parametrize(
        ("anchor", "message"),
        [
            (np.asarray([True]), "must align with the spm_unit table"),
            (np.asarray([1, 0]), "must be boolean"),
            (np.asarray([True, None], dtype=object), "must be boolean"),
        ],
    )
    def test_bad_supplied_anchors_are_refused(self, anchor, message) -> None:
        with pytest.raises(ValueError, match=message):
            us_snap_source_spm_unit_table(
                _without_snapsub(_us_frame([{}, {}])),
                is_snap_eligible=np.asarray([True, True]),
                state_fips=np.asarray(["06", "06"]),
                seed=0,
                reported_receipt=anchor,
            )

    def test_a_unit_with_a_supplied_key_draws_on_its_key(self) -> None:
        keys = ["acs_2024_1yr:A:1", "acs_2024_1yr:B:1", "acs_2024_1yr:B:3"]
        arguments = {
            "is_snap_eligible": np.asarray([True, True, True]),
            "state_fips": np.asarray(["06", "06", "06"]),
            "seed": 5,
        }
        table = us_snap_source_spm_unit_table(
            _us_frame([{}, {}, {}]),
            **arguments,
            draw_keys=np.asarray(keys, dtype=object),
        )
        np.testing.assert_array_equal(
            table["stable_spm_unit_draw"],
            stable_identity_uniforms(keys, seed=5, salt=US_SNAP_TAKE_UP_OUTPUT_COLUMN),
        )
        # The same units in another order and with other ids draw the same
        # values: the draw follows the key, not the row or the id.
        moved = [keys[2], keys[0], keys[1]]
        reordered = us_snap_source_spm_unit_table(
            _us_frame(
                [
                    {"person_spm_unit_id": 10},
                    {"person_spm_unit_id": 20},
                    {"person_spm_unit_id": 30},
                ]
            ),
            **arguments,
            draw_keys=np.asarray(moved, dtype=object),
        )
        by_key = dict(zip(keys, table["stable_spm_unit_draw"], strict=True))
        assert reordered["stable_spm_unit_draw"].tolist() == [
            by_key[key] for key in moved
        ]

    @pytest.mark.parametrize(
        ("keys", "message"),
        [
            (["a"], "must align with the spm_unit table"),
            (["a", None], "missing keys"),
            (["a", "a"], "repeat"),
        ],
    )
    def test_bad_draw_keys_are_refused(self, keys, message) -> None:
        with pytest.raises(ValueError, match=message):
            us_snap_source_spm_unit_table(
                _us_frame([{}, {}]),
                is_snap_eligible=np.asarray([True, True]),
                state_fips=np.asarray(["06", "06"]),
                seed=0,
                draw_keys=np.asarray(keys, dtype=object),
            )


class TestRatePrior:
    def test_rate_is_target_over_weighted_eligibles(self) -> None:
        table = pd.DataFrame(
            {
                "state_fips": ["06", "06", "06", "36"],
                US_SNAP_ELIGIBILITY_COLUMN: [True, True, False, True],
                "spm_unit_weight": [2.0, 2.0, 2.0, 1.0],
            }
        )
        rated = with_us_snap_state_take_up_rate(
            table, _state_targets([("06", 2.0), ("36", 5.0)])
        )
        rates = rated.set_index(rated.index)["snap_take_up_rate"]
        assert rates.iloc[0] == pytest.approx(0.5)  # 2 / (2 + 2)
        assert rates.iloc[3] == 1.0  # 5 / 1 clipped

    def test_rate_counts_eligible_units_by_month_weight(self) -> None:
        table = pd.DataFrame(
            {
                "state_fips": ["06", "06", "06"],
                US_SNAP_ELIGIBILITY_COLUMN: [True, True, False],
                "spm_unit_weight": [2.0, 2.0, 2.0],
                US_SNAP_MONTH_WEIGHT_COLUMN: [2.0, 0.5, 0.0],
            }
        )
        rated = with_us_snap_state_take_up_rate(table, _state_targets([("06", 1.25)]))
        # 1.25 / (2.0 + 0.5): the average month's eligible units, not 4.
        assert rated["snap_take_up_rate"].iloc[0] == pytest.approx(0.5)


class TestAssignment:
    def test_unsaturated_state_hits_the_fns_count(self) -> None:
        # State 06: one eligible reporter + five eligible non-reporters,
        # unit weight 1, FNS count 3 -> reporter plus exactly two fills.
        rows = [{"SPM_SNAPSUB": 1_200.0}] + [{}] * 5
        frame = _us_frame(rows)
        result, diagnostics = with_us_snap_state_take_up(
            frame,
            is_snap_eligible=np.ones(6, dtype=bool),
            state_fips=np.asarray(["06"] * 6),
            state_targets=_state_targets([("06", 3.0)]),
            seed=0,
        )
        spm_unit = result.table("spm_unit")
        takes_up = spm_unit[US_SNAP_TAKE_UP_OUTPUT_COLUMN]
        assert bool(takes_up.iloc[0]) is True  # the reporter
        assert int(takes_up.sum()) == 3
        state_row = diagnostics["states"][0]
        assert state_row["caseload_weight"] == pytest.approx(3.0)
        assert state_row["saturated"] is False
        assert us_snap_state_take_up_gate(diagnostics).passed

    def test_fill_reaches_high_propensity_units_first(self) -> None:
        # Six eligible non-reporters of weight 1 against an FNS count of 2.
        # Units 1 and 4 carry a propensity so high that their fill draws sit
        # below every other unit's, so they are the two the fill keeps,
        # whatever the stable draws.
        frame = _us_frame([{}] * 6)
        propensity = np.asarray([1e-6, 1e6, 1e-6, 1e-6, 1e6, 1e-6])
        result, diagnostics = with_us_snap_state_take_up(
            frame,
            is_snap_eligible=np.ones(6, dtype=bool),
            state_fips=np.asarray(["06"] * 6),
            state_targets=_state_targets([("06", 2.0)]),
            seed=0,
            fill_propensity=propensity,
            fill_propensity_record={"basis": "test"},
        )
        takes_up = result.table("spm_unit")[US_SNAP_TAKE_UP_OUTPUT_COLUMN]
        assert takes_up.tolist() == [False, True, False, False, True, False]
        assert diagnostics["fill_propensity"] == {"basis": "test"}
        assert us_snap_state_take_up_gate(diagnostics).passed

    def test_without_a_supplied_anchor_or_keys_the_assignment_is_todays(
        self,
    ) -> None:
        frame = _us_frame([{"SPM_SNAPSUB": 1_200.0}] + [{}] * 5)
        arguments = {
            "is_snap_eligible": np.ones(6, dtype=bool),
            "state_fips": np.asarray(["06"] * 6),
            "state_targets": _state_targets([("06", 3.0)]),
            "seed": 0,
        }
        result, diagnostics = with_us_snap_state_take_up(frame, **arguments)
        explicit, explicit_diagnostics = with_us_snap_state_take_up(
            frame, **arguments, reported_receipt=None, draw_keys=None
        )
        pd.testing.assert_frame_equal(
            explicit.table("spm_unit"), result.table("spm_unit")
        )
        assert explicit_diagnostics == diagnostics

    def test_supplied_anchors_take_up_through_downward_calibration(self) -> None:
        # Rows without SPM_SNAPSUB, as the ACS local lane passes them
        # (microcosm#1712 part B): both supplied anchors keep the flag though
        # the count is one, and no other unit is added.
        result, diagnostics = with_us_snap_state_take_up(
            _without_snapsub(_us_frame([{}] * 4)),
            is_snap_eligible=np.ones(4, dtype=bool),
            state_fips=np.asarray(["06"] * 4),
            state_targets=_state_targets([("06", 1.0)]),
            seed=0,
            reported_receipt=np.asarray([True, True, False, False]),
            draw_keys=np.asarray(["k1", "k2", "k3", "k4"], dtype=object),
        )
        takes_up = result.table("spm_unit")[US_SNAP_TAKE_UP_OUTPUT_COLUMN]
        assert takes_up.tolist() == [True, True, False, False]
        assert diagnostics["states"][0]["anchored_not_taking_up_count"] == 0
        assert us_snap_state_take_up_gate(diagnostics).passed

    def test_off_domain_units_draw_at_the_supplied_state_rate(self) -> None:
        # microcosm#1712 part B: a residual count of 0 makes the in-build
        # rate 0, so without supplied rates no unit outside the domain takes
        # up. With them each draws at its state's rate; the units in the
        # domain and the diagnostics do not move.
        n = 40
        eligible = np.arange(n) < 10
        keys = np.asarray([f"k{i}" for i in range(n)], dtype=object)
        arguments = {
            "is_snap_eligible": eligible,
            "state_fips": np.asarray(["06"] * 20 + ["36"] * 20),
            "state_targets": _state_targets([("06", 0.0), ("36", 0.0)]),
            "seed": 0,
            "reported_receipt": np.zeros(n, dtype=bool),
            "draw_keys": keys,
        }
        frame = _without_snapsub(_us_frame([{}] * n))
        residual, residual_diagnostics = with_us_snap_state_take_up(frame, **arguments)
        assert not residual.table("spm_unit")[US_SNAP_TAKE_UP_OUTPUT_COLUMN].any()

        rates = pd.DataFrame({"state_fips": [6, "36"], "rate": [0.5, 1.0]})
        result, diagnostics = with_us_snap_state_take_up(
            frame, **arguments, off_domain_state_rates=rates
        )
        takes_up = result.table("spm_unit")[US_SNAP_TAKE_UP_OUTPUT_COLUMN]
        takes_up = takes_up.to_numpy(dtype=bool)
        draws = stable_identity_uniforms(
            pd.Series(keys).astype(str), seed=0, salt=US_SNAP_TAKE_UP_OUTPUT_COLUMN
        )
        expected = np.where(np.arange(n) < 20, draws < 0.5, True)
        assert np.array_equal(takes_up[~eligible], expected[~eligible])
        assert 0 < takes_up[10:20].sum() < 10
        assert not takes_up[eligible].any()
        assert diagnostics == residual_diagnostics

    @pytest.mark.parametrize(
        ("rates", "message"),
        [
            (pd.DataFrame({"state_fips": ["06"]}), "require columns"),
            (
                pd.DataFrame({"state_fips": ["06", "6"], "rate": [0.5, 0.5]}),
                "repeat state",
            ),
            (pd.DataFrame({"state_fips": ["06"], "rate": [1.5]}), r"\[0, 1\]"),
            (pd.DataFrame({"state_fips": ["06"], "rate": [np.nan]}), r"\[0, 1\]"),
            (pd.DataFrame({"state_fips": ["36"], "rate": [0.5]}), "no rate"),
        ],
    )
    def test_bad_off_domain_rates_are_refused(self, rates, message) -> None:
        with pytest.raises(ValueError, match=message):
            with_us_snap_state_take_up(
                _us_frame([{}] * 2),
                is_snap_eligible=np.asarray([True, False]),
                state_fips=np.asarray(["06", "06"]),
                state_targets=_state_targets([("06", 1.0)]),
                seed=0,
                off_domain_state_rates=rates,
            )

    def test_diagnostics_record_no_propensity_by_default(self) -> None:
        frame = _us_frame([{}, {}])
        _, diagnostics = with_us_snap_state_take_up(
            frame,
            is_snap_eligible=np.ones(2, dtype=bool),
            state_fips=np.asarray(["06", "06"]),
            state_targets=_state_targets([("06", 1.0)]),
            seed=0,
        )
        assert diagnostics["fill_propensity"] is None

    def test_part_year_units_count_by_their_benefit_months(self) -> None:
        # State 06: six non-reporting units of weight 1, each with a benefit
        # in half the year's months, against an FNS average month of 1.5.
        # A whole-household count would stop at two fills; the average month
        # needs three.
        frame = _us_frame([{}] * 6)
        result, diagnostics = with_us_snap_state_take_up(
            frame,
            is_snap_eligible=np.ones(6, dtype=bool),
            state_fips=np.asarray(["06"] * 6),
            state_targets=_state_targets([("06", 1.5)]),
            seed=0,
            benefit_month_share=np.full(6, 0.5),
        )
        takes_up = result.table("spm_unit")[US_SNAP_TAKE_UP_OUTPUT_COLUMN]
        assert int(takes_up.sum()) == 3
        state_row = diagnostics["states"][0]
        assert state_row["eligible_weight"] == pytest.approx(3.0)
        assert state_row["caseload_weight"] == pytest.approx(1.5)
        assert state_row["max_unit_weight"] == pytest.approx(0.5)
        assert diagnostics["benefit_month_basis"] == (
            "months_with_positive_snap_if_takes_up"
        )
        assert diagnostics["schema_version"] == 2
        assert us_snap_state_take_up_gate(diagnostics).passed

    def test_unit_without_benefit_months_is_outside_the_domain(self) -> None:
        # The December-eligible unit with a zero benefit all year (share 0)
        # must not count toward the FNS caseload, so the stage fills with
        # units that would receive.
        frame = _us_frame([{}, {}, {}])
        _, diagnostics = with_us_snap_state_take_up(
            frame,
            is_snap_eligible=np.asarray([False, True, True]),
            state_fips=np.asarray(["06"] * 3),
            state_targets=_state_targets([("06", 2.0)]),
            seed=0,
            benefit_month_share=np.asarray([0.0, 1.0, 1.0]),
        )
        state_row = diagnostics["states"][0]
        assert state_row["eligible_weight"] == pytest.approx(2.0)
        assert state_row["caseload_weight"] == pytest.approx(2.0)

    def test_saturated_state_enrolls_every_eligible_unit(self) -> None:
        rows = [{}] * 3
        frame = _us_frame(rows)
        result, diagnostics = with_us_snap_state_take_up(
            frame,
            is_snap_eligible=np.asarray([True, True, False]),
            state_fips=np.asarray(["36"] * 3),
            state_targets=_state_targets([("36", 10.0)]),
            seed=0,
        )
        spm_unit = result.table("spm_unit")
        takes_up = spm_unit[US_SNAP_TAKE_UP_OUTPUT_COLUMN]
        assert bool(takes_up.iloc[0]) and bool(takes_up.iloc[1])
        state_row = diagnostics["states"][0]
        assert state_row["saturated"] is True
        assert diagnostics["saturated_states"] == ["36"]
        gate = us_snap_state_take_up_gate(diagnostics)
        assert gate.passed

    def test_reported_recipients_survive_downward_calibration(self) -> None:
        # Two eligible reporters against an FNS count of one: calibration
        # cannot remove anchored units, so both keep the flag and the gate
        # treats the anchor mass as the reachable floor.
        rows = [{"SPM_SNAPSUB": 900.0}, {"SPM_SNAPSUB": 600.0}, {}, {}]
        frame = _us_frame(rows)
        result, diagnostics = with_us_snap_state_take_up(
            frame,
            is_snap_eligible=np.ones(4, dtype=bool),
            state_fips=np.asarray(["48"] * 4),
            state_targets=_state_targets([("48", 1.0)]),
            seed=0,
        )
        takes_up = result.table("spm_unit")[US_SNAP_TAKE_UP_OUTPUT_COLUMN]
        assert bool(takes_up.iloc[0]) and bool(takes_up.iloc[1])
        assert diagnostics["national"]["anchored_not_taking_up_count"] == 0
        assert us_snap_state_take_up_gate(diagnostics).passed

    def test_empty_targets_are_refused(self) -> None:
        frame = _us_frame([{}])
        with pytest.raises(ValueError, match="non-empty FNS state household"):
            with_us_snap_state_take_up(
                frame,
                is_snap_eligible=np.asarray([True]),
                state_fips=np.asarray(["06"]),
                state_targets=pd.DataFrame(),
                seed=0,
            )


class TestGate:
    def test_state_without_target_fails(self) -> None:
        frame = _us_frame([{}, {}])
        _, diagnostics = with_us_snap_state_take_up(
            frame,
            is_snap_eligible=np.asarray([True, True]),
            state_fips=np.asarray(["06", "36"]),
            state_targets=_state_targets([("06", 1.0)]),
            seed=0,
        )
        gate = us_snap_state_take_up_gate(diagnostics)
        assert not gate.passed
        assert any("36" in failure for failure in gate.failures)

    def test_positive_target_with_zero_eligibility_fails(self) -> None:
        frame = _us_frame([{}, {}])
        _, diagnostics = with_us_snap_state_take_up(
            frame,
            is_snap_eligible=np.asarray([False, False]),
            state_fips=np.asarray(["06", "06"]),
            state_targets=_state_targets([("06", 2.0)]),
            seed=0,
        )
        gate = us_snap_state_take_up_gate(diagnostics)
        assert not gate.passed
        assert any("eligibility feed collapsed" in f for f in gate.failures)

    def test_dropped_anchor_fails_even_when_counts_agree(self) -> None:
        diagnostics = {
            "states": [
                {
                    "state_fips": "06",
                    "target": 2.0,
                    "eligible_weight": 5.0,
                    "anchored_eligible_weight": 1.0,
                    "caseload_weight": 2.0,
                    "saturated": False,
                    "anchored_not_taking_up_count": 1,
                    "max_unit_weight": 1.0,
                }
            ],
            "states_without_targets": [],
        }
        gate = us_snap_state_take_up_gate(diagnostics)
        assert not gate.passed
        assert any("anchor was not preserved" in f for f in gate.failures)

    def test_unsaturated_count_miss_fails(self) -> None:
        diagnostics = {
            "states": [
                {
                    "state_fips": "17",
                    "target": 100.0,
                    "eligible_weight": 500.0,
                    "anchored_eligible_weight": 10.0,
                    "caseload_weight": 60.0,
                    "saturated": False,
                    "anchored_not_taking_up_count": 0,
                    "max_unit_weight": 1.0,
                }
            ],
            "states_without_targets": [],
        }
        gate = us_snap_state_take_up_gate(diagnostics)
        assert not gate.passed
        assert any("misses the FNS count" in f for f in gate.failures)

    def test_universal_take_up_landmine_fails(self) -> None:
        diagnostics = {
            "states": [
                {
                    "state_fips": "17",
                    "target": 100.0,
                    "eligible_weight": 500.0,
                    "anchored_eligible_weight": 10.0,
                    "caseload_weight": 500.0,
                    "saturated": False,
                    "anchored_not_taking_up_count": 0,
                    "max_unit_weight": 1.0,
                }
            ],
            "states_without_targets": [],
        }
        gate = us_snap_state_take_up_gate(diagnostics)
        assert not gate.passed
        assert any("universal-take-up landmine" in f for f in gate.failures)
