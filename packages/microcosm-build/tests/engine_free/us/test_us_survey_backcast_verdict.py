"""Synthetic tests of the survey backcast's pass rule.

Each default pair of errors sums to zero within type. The last test checks
that the statistic tests reject two substitutions the registration names.
"""

from collections.abc import Mapping
from copy import deepcopy
from math import inf, nan, nextafter
from pathlib import Path

import pytest

from microcosm.build.us_runtime import survey_backcast_verdict
from microcosm.build.us_runtime.survey_backcast_verdict import (
    CANDIDATE,
    CONTROL,
    PAIR,
    ROWS,
    verdict,
)

ALL_MISSES = (
    "Control misses ssa_retirement count, ssa_retirement average, "
    "ssa_disability count, ssa_disability average, "
    "ssa_survivors count, ssa_survivors average, "
    "ssa_dependents count, ssa_dependents average."
)
BASELINE = ("fail", (ALL_MISSES, "Gain -0.046875 does not exceed 0.09628125."))
PASSING = ("pass", (ALL_MISSES, "Gain 0.1875 exceeds 0.09628125."))
NO_MISS = ("no_control_miss", ("No absolute control error exceeds its threshold.",))


def example(*, candidate_disability=1):
    rows = []
    for method, default_error in ((CONTROL, 0.5), (CANDIDATE, 0.25)):
        for quantity, metric in ROWS:
            count_error = (
                candidate_disability
                if method == CANDIDATE and quantity == "ssa_disability"
                else default_error
            )
            rows.append(
                dict(
                    base_year=2018,
                    target_year=2023,
                    method=method,
                    quantity=quantity,
                    metric=metric,
                    role="held_out",
                    actual_kind="outturn",
                    vintage="realized",
                    log_growth_error=count_error if metric == "count" else -count_error,
                )
            )
    se = {(*PAIR, *r): 0.125 for r in ROWS}
    se[2018, 2023, "gain"] = 0.03125
    return rows, se


def test_scope_order_and_purity():
    assert PAIR == (2018, 2023)
    assert (CONTROL, CANDIDATE) == ("uniform_per_capita", "static_aging")
    assert ROWS == tuple(
        ("ssa_" + name, metric)
        for name in ("retirement", "disability", "survivors", "dependents")
        for metric in ("count", "average")
    )
    # G = 0.5² - (3 * 0.25² + 1²) / 4 fails. Reusing retirement for disability
    # would give the passing case's 0.1875.
    for disability, expected in ((1, BASELINE), (0.25, PASSING)):
        rows, se = example(candidate_disability=disability)
        original = deepcopy((rows, se))
        assert verdict(iter(rows), se) == expected
        assert verdict(reversed(rows), se) == expected
        assert (rows, se) == original


@pytest.mark.parametrize("index", range(16))
def test_missing_or_duplicated_deciding_row(index):
    rows, se = example()
    removed = rows.pop(index)
    status, reasons = verdict(rows, se)
    assert status == "incomplete" and "found 0" in reasons[0]
    status, reasons = verdict(rows + [removed, removed], se)
    assert status == "incomplete" and "found 2" in reasons[0]


def test_match_rows_before_validating_role():
    rows, se = example()
    rows.append(dict(rows[0], role="targeted"))
    assert verdict(rows, se) == (
        "incomplete",
        ("Expected one uniform_per_capita ssa_retirement count row and found 2.",),
    )


@pytest.mark.parametrize(
    "base_year,target_year", [(2018, 2025), (2022, 2023), (2022, 2025)]
)
def test_both_years_must_match_for_rows_and_standard_errors(base_year, target_year):
    rows, se = example()
    other = dict(rows[0], base_year=base_year, target_year=target_year)
    assert verdict([*rows, other], se) == BASELINE
    assert verdict([other, *rows[1:]], se) == (
        "incomplete",
        ("Expected one uniform_per_capita ssa_retirement count row and found 0.",),
    )

    se[base_year, target_year, *ROWS[0]] = se.pop((*PAIR, *ROWS[0]))
    assert verdict(rows, se) == (
        "incomplete",
        ("Missing or invalid standard error for ssa_retirement count.",),
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("log_growth_error", None),
        ("log_growth_error", nan),
        ("log_growth_error", inf),
        ("log_growth_error", -inf),
        ("log_growth_error", False),
        ("log_growth_error", "0.1"),
        ("log_growth_error", 10**400),
        ("role", "targeted"),
        ("actual_kind", "projection"),
        ("vintage", "forecast"),
    ],
)
def test_unscorable_or_wrong_row(field, value):
    rows, se = example()
    rows[0][field] = rows[-1][field] = value
    status, reasons = verdict(rows, se)
    assert status == "incomplete"
    assert "uniform_per_capita ssa_retirement count" in reasons[0]
    assert "static_aging ssa_dependents average" in reasons[1]


def test_missing_error_and_missing_se_take_precedence_over_no_miss():
    rows, se = example()
    for row in rows[:8]:
        row["log_growth_error"] = 0
    del rows[-1]["log_growth_error"]
    assert verdict(rows, se)[0] == "incomplete"
    status, reasons = verdict(rows, {})
    assert status == "incomplete" and len(reasons) == 10


def test_missing_gain_se_takes_precedence_over_zero_control_errors():
    rows, se = example()
    for row in rows[:8]:
        row["log_growth_error"] = 0
    del se[*PAIR, "gain"]
    assert verdict(rows, se) == (
        "incomplete",
        ("Missing or invalid standard error for gain.",),
    )


def test_each_required_standard_error_is_read_once():
    rows, se = example()
    reads = []

    class LazyErrors(Mapping):
        def __getitem__(self, key):
            if key not in se:
                raise AssertionError(f"Unexpected standard error lookup for {key}")
            reads.append(key)
            return se[key]

        def __iter__(self):
            yield from se
            yield (2022, 2025, "gain")

        def __len__(self):
            return len(se) + 1

    assert verdict(rows, LazyErrors()) == BASELINE
    assert sorted(reads) == sorted(se)


def test_standard_error_keys_need_no_slicing():
    class UnsliceableKey(tuple):
        def __getitem__(self, index):
            if isinstance(index, slice):
                raise AssertionError("Sliced a standard error key")
            return super().__getitem__(index)

    rows, se = example()
    assert verdict(rows, {UnsliceableKey(k): v for k, v in se.items()}) == BASELINE


@pytest.mark.parametrize("bad", [None, 0, -0.1, nan, inf, -inf, True, "1"])
@pytest.mark.parametrize("key", [(*PAIR, *r) for r in ROWS] + [(*PAIR, "gain")])
def test_every_se_must_be_present_finite_and_positive(key, bad):
    rows, se = example()
    del se[key]
    assert verdict(rows, se)[0] == "incomplete"
    se[key] = bad
    status, reasons = verdict(rows, se)
    assert status == "incomplete" and "standard error" in reasons[0]


def test_diagnostics_cannot_help_hurt_or_supply_missing_evidence():
    rows, se = example(candidate_disability=0.25)
    # The baseline contains no diagnostic rows or diagnostic SEs.
    assert verdict(rows, se) == PASSING
    extras = [
        dict(rows[0], quantity="ssa_beneficiaries", log_growth_error=None),
        dict(rows[0], quantity="census_population_total", log_growth_error=inf),
        dict(rows[8], quantity="census_population_65_plus_male", log_growth_error=nan),
        dict(rows[8], metric="amount", log_growth_error=None),
        dict(rows[8], method="extra", log_growth_error=None),
    ]
    report = [dict(r, base_year=2022, target_year=2025) for r in rows]
    report[-1]["log_growth_error"] = None
    report[8]["log_growth_error"] = 100
    se[2022, 2025, "gain"] = nan
    assert verdict(rows + report + extras * 2, se) == PASSING
    assert verdict(rows[1:] + report, se)[0] == "incomplete"
    assert verdict(report, se)[0] == "incomplete"
    for r in ROWS:
        se[2018, 2023, *r] = 1
    outside_miss = dict(extras[0], log_growth_error=99)
    assert verdict(rows + report + [outside_miss], se)[0] == "no_control_miss"


@pytest.mark.parametrize("quantity,metric", ROWS)
def test_each_control_row_can_be_the_only_miss(quantity, metric):
    rows, se = example(candidate_disability=0.25)
    # Only this row has a nonzero control error (±2) and a threshold below 2.
    for i, r in enumerate(ROWS):
        if r == (quantity, metric):
            rows[i]["log_growth_error"] *= 4
        else:
            rows[i]["log_growth_error"] = 0
            se[*PAIR, *r] = 1
    assert verdict(rows, se) == (
        "pass",
        (f"Control misses {quantity} {metric}.", "Gain 0.1875 exceeds 0.09628125."),
    )


def test_a_candidate_miss_cannot_supply_a_control_miss():
    rows, se = example()
    for row in rows:
        row["log_growth_error"] = 0
    rows[8]["log_growth_error"] = 0.5
    assert verdict(rows, se) == NO_MISS


def test_control_must_miss_strictly_even_when_gain_is_large():
    rows, se = example(candidate_disability=0.25)
    for row in rows[:8]:
        row["log_growth_error"] *= 0.6875  # magnitude exactly 2.75 * 0.125
    se[*PAIR, "gain"] = 0.001
    assert verdict(rows, se) == NO_MISS

    # The extra step clears the row threshold but rounds away in the split.
    rows[0]["log_growth_error"] = nextafter(0.34375, inf)
    gain_reason = "Gain 0.0556640625 exceeds 0.003081."
    assert verdict(rows, se) == (
        "pass",
        ("Control misses ssa_retirement count.", gain_reason),
    )
    rows[0]["log_growth_error"] = 0.34375
    se[*PAIR, *ROWS[-1]] = nextafter(0.125, 0)
    assert verdict(rows, se) == (
        "pass",
        ("Control misses ssa_dependents average.", gain_reason),
    )


def test_strict_gain_threshold():
    rows, se = example()
    # Both the gain and its threshold evaluate the same product.
    for i, row in enumerate(rows):
        row["log_growth_error"] = (1 if i % 2 == 0 else -1) * (3.081 if i < 8 else 0)
    se[*PAIR, "gain"] = 3.081
    gain = 3.081 * 3.081
    assert verdict(rows, se) == (
        "fail",
        (ALL_MISSES, f"Gain {gain} does not exceed {gain}."),
    )
    for gain_se in (nextafter(3.081, 0), 3.080):
        se[*PAIR, "gain"] = gain_se
        assert verdict(rows, se) == (
            "pass",
            (ALL_MISSES, f"Gain {gain} exceeds {3.081 * gain_se}."),
        )

    # This gain has eight decimals, so rounding it to six would fail.
    for row in rows[:8]:
        row["log_growth_error"] /= 2
    se[*PAIR, "gain"] = nextafter(3.081 / 4, 0)
    assert verdict(rows, se)[0] == "pass"


@pytest.mark.parametrize("factor", [-2, 1.75, 3])
def test_small_gain_tied_loss_and_worse_candidate(factor):
    rows, se = example(candidate_disability=0.25)
    # A reversed error of the same magnitude also ties the loss.
    for row in rows[8:]:
        row["log_growth_error"] *= factor
    gain = 0.5**2 - (0.25 * factor) ** 2
    assert verdict(rows, se) == (
        "fail",
        (ALL_MISSES, f"Gain {gain} does not exceed 0.09628125."),
    )


def test_identical_predictions_with_zero_gain_se():
    rows, se = example()
    for control, candidate in zip(rows[:8], rows[8:], strict=True):
        candidate["log_growth_error"] = control["log_growth_error"]
    se[*PAIR, "gain"] = 0
    assert verdict(rows, se)[0] == "incomplete"


def test_mixed_changes_can_pass_or_fail():
    rows, se = example(candidate_disability=0.25)
    rows[-2]["log_growth_error"], rows[-1]["log_growth_error"] = 0.625, -0.625
    assert verdict(rows, se) == (
        "pass",
        (ALL_MISSES, "Gain 0.10546875 exceeds 0.09628125."),
    )
    rows[-2]["log_growth_error"], rows[-1]["log_growth_error"] = 1, -1
    assert verdict(rows, se) == BASELINE


def redistribution_example():
    rows, se = example()
    for i, row in enumerate(rows):
        sign = 1 if i % 4 < 2 else -1
        row["log_growth_error"] = sign * ((1, 0)[i % 2] if i < 8 else 0.5)
    return rows, se


def test_redistributing_a_common_amount_error_can_beat_an_absolute_loss_tie():
    rows, se = redistribution_example()
    # Each split goes from +/-0.5 to 0, so G = 4 * 0.5² / 4 = 0.25.
    # The default cutoff is 3.081 * 0.03125 = 0.09628125.
    status, reasons = verdict(rows, se)
    assert status == "pass"
    assert reasons[-1] == "Gain 0.25 exceeds 0.09628125."


def test_redistribution_fails_when_count_alone_would_pass():
    rows, se = redistribution_example()
    se[*PAIR, "gain"] = 0.125
    # Counts of magnitude 1 exceed 2.75 * 0.125 = 0.34375. Each type has
    # |u| = (1 - 0) / 2 = 0.5 and s = 0, so G = 0.5² = 0.25. The cutoff
    # 3.081 * 0.125 = 0.385125 lies below the count-only gain 1² - 0.5² = 0.75.
    status, reasons = verdict(rows, se)
    assert status == "fail"
    assert reasons[-1] == "Gain 0.25 does not exceed 0.385125."


def test_gain_keeps_small_change_between_cancelling_types():
    rows, se = example()
    control = (1, 2**-27, 0, 0)
    candidate = (0, 0, 1, 0)
    for count, average, split in zip(
        rows[::2], rows[1::2], control + candidate, strict=True
    ):
        count["log_growth_error"] = split
        average["log_growth_error"] = -split

    # Opposite errors give (x - (-x)) / 2 = x. The four products are
    # 1, 2**-54, -1, 0. fsum retains 2**-54, so G = 2**-56. Subtracting
    # separately rounded losses gives 0, also below 3.081 / 32 = 0.09628125.
    status, reasons = verdict(rows, se)
    assert status == "fail"
    assert reasons[-1] == f"Gain {2**-56} does not exceed 0.09628125."


def test_factored_gain_when_rounding_breaks_the_amount_identity():
    rows, se = example()
    step = 2**-52
    se[*PAIR, "gain"] = step
    # One binary64 step at 1.5 is half a step at 3. Ties to even round
    # 3 + step to 3. The candidate's average error becomes -1.5, so its
    # errors sum to step while the control's sum to zero.
    count = 1.5 + step
    averages = {CONTROL: -count, CANDIDATE: 1.5 - (3.0 + step)}
    for row in rows:
        row["log_growth_error"] = (
            count if row["metric"] == "count" else averages[row["method"]]
        )

    # Each u = 1.5 + step, s = round(3 + step) / 2 = 1.5. The sum u + s
    # also rounds to 3, so G = 4 * (step * 3) / 4 = 3 * step < 3.081 * step.
    # Squaring first rounds 2.25 + 3 * step + step² to 2.25 + 4 * step,
    # giving 4 steps of gain and a pass.
    status, reasons = verdict(rows, se)
    assert status == "fail"
    assert reasons[-1] == f"Gain {3 * step} does not exceed {3.081 * step}."


def test_nonfinite_arithmetic_is_incomplete():
    rows, se = example()
    rows[0]["log_growth_error"] = 1e200
    assert verdict(rows, se) == ("incomplete", ("Gain overflows.",))

    # Each product is finite, but the sum of the first two overflows.
    rows, se = example()
    rows[0]["log_growth_error"] = rows[2]["log_growth_error"] = 2e154
    assert verdict(rows, se) == ("incomplete", ("Gain overflows.",))

    rows, se = example()
    se[*PAIR, "gain"] = 1.5e308
    assert verdict(rows, se) == ("incomplete", ("Threshold for gain is not finite.",))

    rows, se = example()
    se[*PAIR, "ssa_survivors", "average"] = 1.5e308
    assert verdict(rows, se) == (
        "incomplete",
        ("Threshold for ssa_survivors average is not finite.",),
    )


def test_reports_all_nonfinite_checks_when_gain_summation_raises():
    rows, se = example()
    # Opposite infinite products make fsum raise instead of returning infinity.
    rows[0]["log_growth_error"] = rows[10]["log_growth_error"] = 1e200
    se[*PAIR, *ROWS[0]] = se[*PAIR, *ROWS[-1]] = se[*PAIR, "gain"] = 1.5e308
    assert verdict(rows, se) == (
        "incomplete",
        (
            "Threshold for ssa_retirement count is not finite.",
            "Threshold for ssa_dependents average is not finite.",
            "Threshold for gain is not finite.",
            "Gain overflows.",
        ),
    )

    # A missing standard error does not hide the other failures.
    del se[*PAIR, "gain"]
    assert verdict(rows, se) == (
        "incomplete",
        (
            "Threshold for ssa_retirement count is not finite.",
            "Threshold for ssa_dependents average is not finite.",
            "Missing or invalid standard error for gain.",
            "Gain overflows.",
        ),
    )


def test_overflow_in_a_sum_whose_exact_value_is_zero():
    rows, se = example()
    for row in rows:
        row["log_growth_error"] = 0
    # The products are 1e308, 1e308, -1e308 and -1e308.
    for start in (0, 2, 12, 14):
        rows[start]["log_growth_error"] = 1e154
        rows[start + 1]["log_growth_error"] = -1e154
    assert verdict(rows, se) == ("incomplete", ("Gain overflows.",))


# "Before the scored run", item 4: the tests must fail if the split statistic
# is replaced, by the count error alone for one, or if G is computed other
# than by the formula in "Statistic". Each mutant replaces one expression of
# the module's source, in memory only.
MUTANTS = {
    # (2 * count) / 2 is the count error alone, exactly.
    "count error alone": (
        'errors[method, quantity, "count"] - errors[method, quantity, "average"]',
        '2 * errors[method, quantity, "count"]',
    ),
    "difference of mean squared splits": (
        "fsum((u - s) * (u + s) for u, s in pairs) / 4",
        "fsum(u * u for u, s in pairs) / 4 - fsum(s * s for u, s in pairs) / 4",
    ),
}
STATISTIC_TESTS = (
    test_scope_order_and_purity,
    test_redistributing_a_common_amount_error_can_beat_an_absolute_loss_tie,
    test_redistribution_fails_when_count_alone_would_pass,
    test_gain_keeps_small_change_between_cancelling_types,
    test_factored_gain_when_rounding_breaks_the_amount_identity,
)


@pytest.mark.parametrize("name", MUTANTS)
def test_statistic_tests_reject_a_substituted_statistic(name, monkeypatch):
    before, after = MUTANTS[name]
    path = Path(survey_backcast_verdict.__file__)
    source = path.read_text(encoding="utf-8")
    assert source.count(before) == 1
    namespace = {"__name__": f"mutant: {name}"}
    exec(compile(source.replace(before, after), str(path), "exec"), namespace)
    monkeypatch.setitem(globals(), "verdict", namespace["verdict"])
    rejected = []
    for test in STATISTIC_TESTS:
        try:
            test()
        except AssertionError:
            rejected.append(test.__name__)
    assert rejected, f"No statistic test rejects the {name} mutant."
