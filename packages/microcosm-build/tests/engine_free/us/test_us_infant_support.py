"""US infant-support release signal tests (microcosm#1888)."""

from __future__ import annotations

import itertools
import json
import math
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import (
    US_INFANT_SUPPORT_GATE_NAME,
    infant_support,
    us_age_0_population_target,
    us_infant_support_measurement,
    us_infant_support_signal_gate,
    us_infant_support_summary,
)
from microcosm.calibrate.registry import TargetRegistry, TargetSpec
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_declared_thresholds import (
    at_declared_thresholds,
    us_declared_thresholds,
)

_ENTRY = "us_national_infant_support"
# The battery calls these at the tolerance us/checks.json declares.
us_infant_support_measurement = at_declared_thresholds(
    us_infant_support_measurement, _ENTRY
)
us_infant_support_summary = at_declared_thresholds(us_infant_support_summary, _ENTRY)
us_infant_support_signal_gate = at_declared_thresholds(
    us_infant_support_signal_gate, _ENTRY
)

AGE_0_NAME = "census_pep.cy2024.national_resident_population_age.age_0.population"


def _us_frame(household_weights: list[float], *, infants: int) -> Frame:
    """One adult per household, and one infant in each of the first ``infants``."""

    n_households = len(household_weights)
    household_ids = np.arange(1, n_households + 1, dtype="int64")
    adults = pd.DataFrame({"person_household_id": household_ids, "age": 35.0})
    babies = pd.DataFrame({"person_household_id": household_ids[:infants], "age": 0.0})
    person = pd.concat([adults, babies], ignore_index=True)
    n = len(person)
    person["person_id"] = np.arange(1, n + 1, dtype="int64")
    person["person_tax_unit_id"] = person["person_household_id"] + 100_000
    person["person_spm_unit_id"] = person["person_household_id"] + 200_000
    person["person_family_id"] = person["person_household_id"] + 300_000
    person["person_marital_unit_id"] = person["person_id"] + 400_000
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": household_ids}),
        "tax_unit": pd.DataFrame({"tax_unit_id": household_ids + 100_000}),
        "spm_unit": pd.DataFrame({"spm_unit_id": household_ids + 200_000}),
        "family": pd.DataFrame({"family_id": household_ids + 300_000}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": person["person_id"].to_numpy() + 400_000}
        ),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                values=np.asarray(household_weights, dtype=np.float64),
                kind=WeightKind.CALIBRATED,
            )
        },
    )


def _age_target(
    value: float,
    *,
    name: str = "pep_age_0",
    lower: str = "0",
    upper: str = "1",
    scope: str = "national",
) -> TargetSpec:
    return TargetSpec(
        name=name,
        entity="household",
        value=value,
        measure=name,
        period=2024,
        source="Census PEP V2024, nc-est2024-agesex-res.csv",
        family="census_population",
        metadata={
            "materializer": "population_age",
            "target_role": "population_age",
            "geography_scope": scope,
            "age_lower_bound": lower,
            "age_upper_bound": upper,
        },
    )


def _zero_to_four(value: float = 18_599_314.0) -> TargetSpec:
    return _age_target(
        value,
        name="census_pep.cy2024.national_resident_population_age.0_to_4.population",
        upper="5",
    )


class TestPassRule:
    @pytest.mark.parametrize(
        ("count", "passes"),
        [(98.0, True), (102.0, True), (97.99, False), (102.01, False)],
    )
    def test_count_tolerance_includes_both_endpoints(self, count, passes) -> None:
        gate = us_infant_support_signal_gate(
            _us_frame([count], infants=1), target_registry=[_age_target(100.0)]
        )

        assert gate.passed is passes
        if not passes:
            assert "outside +/-2%" in gate.failures[0]
            bound = "below 0.98" if count < 100.0 else "above 1.02"
            assert f"the exact count is {bound} times the target" in gate.failures[0]

    @pytest.mark.parametrize(
        "weights",
        [
            pytest.param([64.8, 8.3, 8.3, 8.3, 8.3], id="lower-98"),
            pytest.param([69.2, 8.2, 8.2, 8.2, 8.2], id="upper-102"),
        ],
    )
    def test_endpoint_counts_pass_in_every_row_order(self, weights) -> None:
        # Both weight lists sum to exactly 98 and 102, but a running sum over
        # one of their orders rounds just past the endpoint (review of #1892,
        # round 2).
        for order in sorted(set(itertools.permutations(weights))):
            gate = us_infant_support_signal_gate(
                _us_frame(list(order), infants=len(order)),
                target_registry=[_age_target(100.0)],
            )
            assert gate.passed, (order, gate.failures)
            assert gate.details["weighted_age_0_persons"] == math.fsum(weights)

    @pytest.mark.parametrize(
        ("weights", "target", "passes"),
        [
            # Each sums, in exact binary arithmetic, to just inside, exactly on
            # or just outside a 2% endpoint, while the rounded sum or ratio
            # lands on the other side (review of #1892, round 3).
            pytest.param([20.5, 0.08], 21.0, True, id="just-inside-98"),
            pytest.param(
                [4_900_000_000_000_024.0, 0.5],
                5_000_000_000_000_025.0,
                True,
                id="exactly-98",
            ),
            pytest.param([3_687_909.9600000004], 3_615_598.0, False, id="past-102"),
        ],
    )
    def test_endpoints_are_graded_in_exact_arithmetic(
        self, weights, target, passes
    ) -> None:
        for order in itertools.permutations(weights):
            gate = us_infant_support_signal_gate(
                _us_frame(list(order), infants=len(order)),
                target_registry=[_age_target(target)],
            )
            assert gate.passed is passes, (order, gate.failures)
            assert gate.details["age_0_target"]["within_tolerance"] is passes
            if not passes:
                # The rounded ratio prints as 1.0200; the message names the
                # bound the exact count crossed (review of #1892, round 4).
                assert "1.0200 of the PEP" in gate.failures[0]
                assert "above 1.02 times the target" in gate.failures[0]


class TestExtremeWeights:
    def test_a_finite_total_near_float_range_is_measured(self) -> None:
        with np.errstate(over="raise"):
            gate = us_infant_support_signal_gate(_us_frame([5e307] * 3, infants=3))

        assert gate.passed, gate.failures
        assert gate.details["age_0_effective_sample_size"] == pytest.approx(3.0)
        assert gate.details["age_0_records_holding_half_weight"] == 2
        json.dumps(gate.details, allow_nan=False)

    @pytest.mark.parametrize(
        ("weights", "ess"),
        [
            pytest.param([1e155], 1.0, id="squares-overflow"),
            pytest.param([1e-170, 1e-170], 2.0, id="squares-underflow"),
            # The squares are subnormal, not zero, so an ESS computed before
            # rescaling is finite and wrong (review of #1892, round 3).
            pytest.param([1.6e-162, 1.6e-162], 2.0, id="squares-partly-underflow"),
        ],
    )
    def test_the_ess_does_not_depend_on_the_weights_scale(self, weights, ess) -> None:
        with np.errstate(over="raise"):
            gate = us_infant_support_signal_gate(
                _us_frame(weights, infants=len(weights)),
                starting_frame=_us_frame(weights, infants=len(weights)),
            )

        assert gate.passed, gate.failures
        assert gate.details["age_0_effective_sample_size"] == pytest.approx(ess)
        assert gate.details["age_0_effective_sample_size_ratio"] == pytest.approx(1.0)
        json.dumps(gate.details, allow_nan=False)

    def test_starting_ess_survives_partial_underflow(self) -> None:
        details = us_infant_support_measurement(
            [0.0, 0.0],
            [1.6e-162, 1.6e-162],
            starting_age=[0.0, 0.0],
            starting_weights=[1.0, 1.0],
        )

        assert details["age_0_effective_sample_size"] == pytest.approx(2.0)
        assert details["age_0_effective_sample_size_ratio"] == pytest.approx(1.0)

    def test_a_total_just_past_float_range_fails_in_every_order(self) -> None:
        # The exact total passes the largest float in every order, though a
        # running sum over some orders stays finite (review of #1892, round 3).
        largest = sys.float_info.max
        ulp = math.ulp(largest)
        weights = [largest - ulp, ulp, math.nextafter(ulp / 2, 0.0)]
        for order in itertools.permutations(weights):
            gate = us_infant_support_signal_gate(
                _us_frame(list(order), infants=len(order))
            )
            assert not gate.passed, order
            assert "past float range" in gate.failures[0]

    def test_a_finite_total_near_float_range_counts_half_exactly(self) -> None:
        # The total is just under the largest float, but the running sums of
        # a cumulative estimate would overflow (review of #1892, round 3).
        largest = sys.float_info.max
        ulp = math.ulp(largest)
        weights = [largest - 2 * ulp] + [5 * ulp / 8] * 3
        with np.errstate(over="raise"):
            gate = us_infant_support_signal_gate(
                _us_frame(weights, infants=len(weights))
            )

        assert gate.passed, gate.failures
        assert gate.details["age_0_records_holding_half_weight"] == 1

    def test_a_total_past_float_range_fails_structurally(self) -> None:
        gate = us_infant_support_signal_gate(_us_frame([1e308, 1e308], infants=2))

        assert not gate.passed
        assert "past float range" in gate.failures[0]
        assert gate.details == {"structural_error": gate.failures[0]}

    @pytest.mark.parametrize("value", [math.inf, math.nan])
    def test_a_non_finite_target_value_never_reaches_the_gate(self, value) -> None:
        # The gate divides by the target's value; TargetSpec refuses a
        # non-finite one when it is built, so none can reach the gate.
        with pytest.raises(ValueError, match="value must be finite"):
            _age_target(value)

    def test_a_ratio_past_float_range_is_undefined(self) -> None:
        gate = us_infant_support_signal_gate(
            _us_frame([1e300], infants=1), target_registry=[_age_target(1e-300)]
        )

        assert not gate.passed
        assert gate.details["age_0_target"]["ratio"] is None
        assert "ratio is undefined" in gate.failures[0]
        json.dumps(gate.details, allow_nan=False)

    @pytest.mark.parametrize("infants", [0, 2], ids=["no-infants", "zero-weights"])
    @pytest.mark.parametrize("with_target", [False, True])
    def test_zero_weighted_count_is_graded_only_with_a_target(
        self, infants, with_target
    ) -> None:
        frame = _us_frame([0.0, 0.0, 5.0], infants=infants)
        gate = us_infant_support_signal_gate(
            frame,
            starting_frame=frame,
            target_registry=[_age_target(100.0)] if with_target else None,
        )

        assert gate.passed is not with_target
        details = gate.details
        assert details["age_0_records"] == infants
        assert details["age_0_records_positive_weight"] == 0
        assert details["weighted_age_0_persons"] == 0.0
        assert details["age_0_effective_sample_size"] == 0.0
        assert details["starting_age_0_effective_sample_size"] == 0.0
        assert details["age_0_effective_sample_size_ratio"] is None
        assert details["age_0_records_holding_half_weight"] == 0
        if with_target:
            assert details["age_0_target"]["ratio"] == 0.0
            assert "outside +/-2%" in gate.failures[0]
        else:
            assert details["age_0_target"]["status"] == "absent"

    def test_ample_support_without_the_target_passes_and_records_the_count(
        self,
    ) -> None:
        frame = _us_frame([2.0] * 1_200, infants=1_200)

        gate = us_infant_support_signal_gate(frame, target_registry=[_zero_to_four()])

        assert gate.name == US_INFANT_SUPPORT_GATE_NAME
        assert gate.passed, gate.failures
        details = gate.details
        assert details["age_0_records"] == 1_200
        assert details["age_0_records_positive_weight"] == 1_200
        assert details["age_0_records_weight_at_least_one"] == 1_200
        assert details["weighted_age_0_persons"] == pytest.approx(2_400.0)
        assert details["age_0_effective_sample_size"] == pytest.approx(1_200.0)
        assert details["age_0_records_holding_half_weight"] == 600
        # Absent target: the count is recorded, never graded.
        assert details["age_0_target"] == {
            "status": "absent",
            "relative_tolerance": 0.02,
        }
        assert details["starting_weights"] == "absent"
        assert details["age_0_effective_sample_size_ratio"] is None

    def test_thin_age_0_support_passes_and_records_its_counts(self) -> None:
        # 1,200 infants, 20 of them carrying most of the weight, as on the
        # default release (ESS 232 on 1,689 records). The ESS is recorded,
        # not graded: without the target and with the count within 2% of it,
        # the gate passes.
        weights = [1_000.0] * 20 + [1.0] * 1_000 + [0.5] * 180
        frame = _us_frame(weights, infants=1_200)

        absent = us_infant_support_signal_gate(frame)
        # 21,090 weighted infants against 21,300: 0.9901 of the target.
        within = us_infant_support_signal_gate(
            frame, target_registry=[_zero_to_four(), _age_target(21_300.0)]
        )

        for gate in (absent, within):
            assert gate.passed, gate.failures
            assert gate.failures == ()
            details = gate.details
            assert details["age_0_records"] == 1_200
            assert details["age_0_records_weight_at_least_one"] == 1_020
            assert details["weighted_age_0_persons"] == pytest.approx(21_090.0)
            # 21,090^2 / (20 * 1,000^2 + 1,000 + 180 * 0.25).
            assert details["age_0_effective_sample_size"] == pytest.approx(
                21_090.0**2 / 20_001_045.0
            )
            # 20,000 + 1,000 + 90 = 21,090; half is 10,545: eleven heavy
            # records.
            assert details["age_0_records_holding_half_weight"] == 11
            assert "min_age_0_effective_sample_size" not in details
        assert absent.details["age_0_target"]["status"] == "absent"
        assert within.details["age_0_target"]["status"] == "present"
        assert within.details["age_0_target"]["ratio"] == pytest.approx(
            21_090.0 / 21_300.0
        )

    def test_a_count_off_the_target_fails_only_when_the_target_is_present(
        self,
    ) -> None:
        frame = _us_frame([1.0] * 1_500, infants=1_500)

        off = us_infant_support_signal_gate(
            frame, target_registry=[_zero_to_four(), _age_target(1_440.0)]
        )
        within = us_infant_support_signal_gate(
            frame, target_registry=[_zero_to_four(), _age_target(1_480.0)]
        )
        absent = us_infant_support_signal_gate(frame, target_registry=[_zero_to_four()])

        assert not off.passed
        (line,) = off.failures
        assert line.startswith("weighted age-0 persons 1,500 are 1.0417 of the PEP")
        assert "outside +/-2%" in line
        assert off.details["age_0_target"]["status"] == "present"
        assert off.details["age_0_target"]["ratio"] == pytest.approx(1_500 / 1_440)
        assert within.passed, within.failures
        assert within.details["age_0_target"]["relative_error"] == pytest.approx(
            1_500 / 1_480 - 1.0
        )
        assert absent.passed, absent.failures
        assert absent.details["age_0_target"]["status"] == "absent"

    def test_thin_support_off_the_target_fails_only_on_the_count(self) -> None:
        # ESS 300 with the count at 0.3 of the target: one failure, the
        # count's; the ESS rides the details.
        frame = _us_frame([1.0] * 300, infants=300)

        gate = us_infant_support_signal_gate(
            frame, target_registry=[_age_target(1_000.0)]
        )

        assert not gate.passed
        (line,) = gate.failures
        assert line.startswith("weighted age-0 persons 300 are 0.3000")
        assert "outside +/-2%" in line
        assert gate.details["age_0_effective_sample_size"] == pytest.approx(300.0)
        assert gate.details["age_0_records_holding_half_weight"] == 150

    def test_the_count_tolerance_is_the_only_threshold(self) -> None:
        # microcosm#1888's pass rule: us/checks.json declares it and the
        # battery routes it to the gate, whose module keeps no copy. No ESS
        # floor.
        assert us_declared_thresholds(_ENTRY) == {
            "age_0_target_relative_tolerance": 0.02
        }
        assert not hasattr(infant_support, "_AGE_0_TARGET_RELATIVE_TOLERANCE")
        assert not hasattr(infant_support, "_MIN_AGE_0_EFFECTIVE_SAMPLE_SIZE")


class TestMeasurement:
    @pytest.mark.parametrize(
        ("weights", "expected"),
        [
            ([0.3] * 6, 3),
            ([0.125, 0.5, 0.375], 1),
            # The extra weight rounds away in the total, but 0.5 is now
            # strictly less than half.
            ([0.125, 0.5, 0.375, 2.0**-54], 2),
        ],
    )
    def test_records_holding_half_of_fractional_weights(
        self, weights, expected
    ) -> None:
        details = us_infant_support_measurement([0.0] * len(weights), weights)

        assert details["age_0_records_holding_half_weight"] == expected

    def test_starting_and_final_frames_use_their_own_infants(self) -> None:
        starting = _us_frame([1.0, 1.0, 1.0], infants=3)
        final = _us_frame([1.0, 3.0, 9.0], infants=2)

        details = us_infant_support_summary(final, starting_frame=starting)

        assert details["age_0_records"] == 2
        assert details["weighted_age_0_persons"] == 4.0
        assert details["age_0_records_holding_half_weight"] == 1
        assert details["age_0_effective_sample_size"] == pytest.approx(1.6)
        assert details["starting_age_0_effective_sample_size"] == pytest.approx(3.0)
        assert details["age_0_effective_sample_size_ratio"] == pytest.approx(1.6 / 3)

    def test_starting_weights_give_the_ess_ratio(self) -> None:
        final = _us_frame([1.0] * 1_200 + [0.0] * 300, infants=1_500)
        starting = _us_frame([1.0] * 1_500, infants=1_500)

        details = us_infant_support_summary(final, starting_frame=starting)

        assert details["starting_weights"] == "present"
        assert details["starting_age_0_effective_sample_size"] == pytest.approx(1_500.0)
        assert details["age_0_effective_sample_size"] == pytest.approx(1_200.0)
        assert details["age_0_effective_sample_size_ratio"] == pytest.approx(0.8)
        assert details["age_0_records"] == 1_500
        assert details["age_0_records_positive_weight"] == 1_200

    def test_persons_take_their_households_weight(self) -> None:
        # The issue's measurement: household_weight mapped to persons, not a
        # stored person weight.
        frame = _us_frame([3.0, 5.0, 7.0], infants=2)

        details = us_infant_support_summary(frame)

        assert details["weighted_age_0_persons"] == pytest.approx(8.0)
        assert details["age_0_effective_sample_size"] == pytest.approx(64.0 / 34.0)

    def test_array_measurement_matches_the_frame_summary(self) -> None:
        frame = _us_frame([2.0, 4.0, 6.0, 8.0], infants=3)
        target = _age_target(12.0)

        from_frame = us_infant_support_summary(frame, target_registry=[target])
        from_arrays = us_infant_support_measurement(
            [35.0, 35.0, 35.0, 35.0, 0.0, 0.0, 0.0],
            [2.0, 4.0, 6.0, 8.0, 2.0, 4.0, 6.0],
            age_0_target=target,
        )

        assert from_frame == from_arrays
        assert from_frame["age_0_target"]["ratio"] == pytest.approx(1.0)

    def test_invalid_inputs_are_refused(self) -> None:
        with pytest.raises(ValueError, match="finite, non-negative"):
            us_infant_support_measurement([0.0, 0.0], [1.0, -1.0])
        with pytest.raises(ValueError, match="without an age"):
            us_infant_support_measurement([0.0, np.nan], [1.0, 1.0])
        with pytest.raises(ValueError, match="do not align"):
            us_infant_support_measurement([0.0, 1.0], [1.0])

    @pytest.mark.parametrize("bad_weights", [[-1.0], [np.nan, np.inf, -np.inf]])
    def test_invalid_non_infant_weights_are_counted_in_both_frames(
        self, bad_weights
    ) -> None:
        count = len(bad_weights)
        ages = [0.0] + [35.0] * count
        weights = [1.0, *bad_weights]
        with pytest.raises(ValueError, match=f"export frame carries {count} person"):
            us_infant_support_measurement(ages, weights)
        with pytest.raises(ValueError, match=f"starting frame carries {count} person"):
            us_infant_support_measurement(
                [0.0], [1.0], starting_age=ages, starting_weights=weights
            )

    def test_a_frame_without_ages_fails_naming_the_column(self) -> None:
        frame = _us_frame([1.0, 2.0], infants=1)
        tables = {entity: frame.table(entity) for entity in frame.entities}
        tables["person"] = tables["person"].drop(columns=["age"])
        ageless = Frame(
            tables,
            US_SCHEMA,
            {"household": frame.weights_for("household")},
        )

        gate = us_infant_support_signal_gate(ageless)

        assert not gate.passed
        assert gate.failures == ("person column missing: age.",)


class TestTarget:
    def test_period_disambiguates_a_mixed_year_registry(self) -> None:
        previous = replace(
            _age_target(90.0, name=AGE_0_NAME.replace("cy2024", "cy2023")),
            period=2023,
        )
        current = _age_target(100.0, name=AGE_0_NAME)
        registry = TargetRegistry([previous, current], country="us")

        assert us_age_0_population_target(registry, period=2024) is current
        with pytest.raises(ValueError, match="2 national age-0 population targets"):
            us_age_0_population_target(registry)
        gate = us_infant_support_signal_gate(
            _us_frame([100.0], infants=1), target_registry=registry, period="2024"
        )
        assert gate.passed, gate.failures
        assert gate.details["age_0_target"]["name"] == AGE_0_NAME

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("family", "irs_soi"),
            ("target_role", "population_total"),
            ("geography_scope", "state"),
            ("age_lower_bound", "1"),
            ("age_upper_bound", "5"),
            ("period", "2023"),
        ],
    )
    def test_named_target_rejects_contradictory_fields(self, field, value) -> None:
        named = _age_target(100.0, name=AGE_0_NAME)
        if field in {"family", "period"}:
            target = replace(named, **{field: value})
        else:
            target = replace(named, metadata={**named.metadata, field: value})

        with pytest.raises(ValueError, match=field) as error:
            us_age_0_population_target([target])
        assert AGE_0_NAME in str(error.value)

    @pytest.mark.parametrize("unset", [0, "", None])
    def test_only_a_matching_name_can_supply_a_missing_year(self, unset) -> None:
        metadata_only = replace(_age_target(100.0), period=unset)
        named = replace(metadata_only, name=AGE_0_NAME, metadata={})

        assert us_age_0_population_target([metadata_only], period=2024) is None
        assert us_age_0_population_target([metadata_only]) is metadata_only
        assert us_age_0_population_target([named], period=2024) is named
        assert us_age_0_population_target([named], period=2023) is None

    def test_metadata_only_target_must_match_the_requested_period(self) -> None:
        target = replace(_age_target(100.0), period=2023)

        assert us_age_0_population_target([target], period=2024) is None
        assert us_age_0_population_target([target], period="2023") is target

    def test_the_age_0_target_is_found_by_its_metadata_or_its_name(self) -> None:
        by_metadata = _age_target(3_615_598.0)
        by_name = TargetSpec(
            name=AGE_0_NAME,
            entity="household",
            value=3_615_598.0,
            measure=AGE_0_NAME,
            period=2024,
            source="Census PEP V2024",
            family="census_population",
        )

        assert us_age_0_population_target([_zero_to_four(), by_metadata]) is by_metadata
        assert us_age_0_population_target([by_name, _zero_to_four()]) is by_name
        registry = TargetRegistry([by_metadata], country="us")
        assert us_age_0_population_target(registry) is by_metadata

    def test_other_age_targets_are_not_the_age_0_target(self) -> None:
        state = _age_target(500_000.0, name="state_age_0", scope="state")
        one_year_olds = _age_target(3_701_824.0, name="age_1", lower="1", upper="2")
        unbounded_below = _age_target(1.0, name="under_1", lower="-inf")

        assert (
            us_age_0_population_target(
                [_zero_to_four(), state, one_year_olds, unbounded_below]
            )
            is None
        )
        assert us_age_0_population_target(None) is None
        assert us_age_0_population_target([]) is None

    def test_two_age_0_targets_fail_the_gate(self) -> None:
        frame = _us_frame([1.0] * 1_200, infants=1_200)
        first = _age_target(1_200.0, name="pep_age_0_a")
        second = _age_target(1_200.0, name="pep_age_0_b")

        with pytest.raises(ValueError, match="2 national age-0 population targets"):
            us_age_0_population_target([first, second])
        gate = us_infant_support_signal_gate(frame, target_registry=[first, second])
        assert not gate.passed
        assert "2 national age-0 population targets" in gate.failures[0]
