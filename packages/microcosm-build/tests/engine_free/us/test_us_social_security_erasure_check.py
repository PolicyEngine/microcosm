"""The microcosm#1178 Social Security erasure check and its donor CLI.

Invariants the property tests execute, for every generated person table:

- erased reporters are a subset of reporters, which are a subset of people, in
  every support role and in every count (records, households, weighted people,
  weighted reported dollars);
- the roles partition the people and the reporters;
- the payload does not depend on row order;
- scaling every household weight by a power of two scales every weighted total
  by it exactly and leaves counts, shares and status alone;
- zeroing the components of one unerased reporter adds exactly one erased
  record, in that reporter's role only;
- writing each reporter's reported amount into one component and zero into the
  rest clears every erased and every short reporter;
- the short and undetermined reporters, and the status, match a row-by-row count
  written here without the module's array code;
- multiplying each component column by its own power of two changes the reported
  factors and nothing else;
- an assembled table, whose channel names a physical source, reads the same as
  the historical table with the same clone indices.

The differential tests run the real PUF finalizer and then the release's national
rescale, one factor per component. With microcosm#1186's restoration the check
never fails for the tested targets from 1e2 to 1e7. With restoration patched
out it counts every CPS reporter on the PUF arm as erased on a zero prediction
(the #1178 behavior) and as short on a positive prediction below the report.

The CLI tests hold its safeguards: it never writes over the H5 it reads, refuses
denied or changed files before writing anything, and prints no record value in
an error. After the central refusal the CLI loader selects only needed columns.
"""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import signal
import stat
import statistics
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.puf_support as puf_support
from microcosm.build.us_runtime import (
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    clone_us_frame_for_puf_support,
    h5_io,
    support_channel_column,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS,
    finalize_us_puf_tax_detail_predictions,
)
from microcosm.build.us_runtime.social_security_erasure_check import (
    US_SOCIAL_SECURITY_COMPONENTS,
    US_SOCIAL_SECURITY_ERASURE_CHECK_ID,
    ErasureCheckError,
    _component_factors,
    us_social_security_erasure_check,
    us_social_security_erasure_check_frame,
)
from microcosm.build.us_runtime.support_provenance import support_role_series
from microcosm.frame import Frame
from test_support.microcosm_build.us_puf_support import _minimal_us_frame
from test_support.paths import paths_for
from tools.build_us_fiscal_refresh_release import (
    US_SOCIAL_SECURITY_COMPONENT_TARGET_ROLES,
    _with_social_security_component_value_repair,
)

_ROLES = ("asec", "puf_tax_detail")
_WEIGHTED = ("weighted_people", "weighted_reported_dollars")
_COMPONENTS = list(US_SOCIAL_SECURITY_COMPONENTS)

requires_pytables = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="requires pytables (the build environment)",
)


def _person(rows: list[tuple]) -> pd.DataFrame:
    """Rows of (household, clone index, SS_VAL, (four components), age)."""

    return pd.DataFrame(
        {
            "person_id": np.arange(len(rows), dtype=np.int64),
            "person_household_id": np.asarray(
                [100 + row[0] for row in rows], dtype=np.int64
            ),
            "person_support_channel": [
                "asec" if row[1] == 0 else "puf_tax_detail" for row in rows
            ],
            "person_support_clone_index": np.asarray(
                [row[1] for row in rows], dtype=np.int64
            ),
            "SS_VAL": np.asarray([row[2] for row in rows], dtype=np.float64),
            **{
                component: np.asarray([row[3][i] for row in rows], dtype=np.float64)
                for i, component in enumerate(_COMPONENTS)
            },
            "age": np.asarray([row[4] for row in rows], dtype=np.float64),
        }
    )


def _assembled(person: pd.DataFrame, channel: str = "asec") -> pd.DataFrame:
    """The same records as an assembled table: the channel names a source."""

    ids = np.arange(len(person), dtype=np.int64)
    return person.assign(
        person_support_channel=channel,
        person_source_id=ids,
        person_spine_source_id=ids,
    )


def _weights(values: list[float]) -> pd.Series:
    return pd.Series(
        np.asarray(values, dtype=np.float64),
        index=np.arange(100, 100 + len(values), dtype=np.int64),
    )


# One native ASEC reporter that kept its benefit, one PUF-support reporter the
# erasure hit (household 101), one PUF-support reporter that kept it, and a
# PUF-support nonreporter.
_EXAMPLE = [
    (0, 0, 1_200.0, (1_200.0, 0.0, 0.0, 0.0), 70.0),
    (1, 1, 900.0, (0.0, 0.0, 0.0, 0.0), 68.0),
    (2, 1, 600.0, (600.0, 0.0, 0.0, 0.0), 40.0),
    (2, 1, 0.0, (0.0, 0.0, 0.0, 0.0), 12.0),
]


_NONE = {
    "records": 0,
    "households": 0,
    "weighted_people": 0.0,
    "weighted_reported_dollars": 0.0,
}


def _scaled(components, factors) -> tuple:
    return tuple(
        value * factor for value, factor in zip(components, factors, strict=True)
    )


def _natives(factors, household: int) -> list[tuple]:
    """One native reporter for each component, showing that component's factor."""

    return [
        (household, 0, 500.0, _scaled(500.0 * np.eye(4)[i], factors), 70.0)
        for i in range(4)
    ]


def test_counts_an_erased_puf_support_reporter_and_fails() -> None:
    payload = us_social_security_erasure_check(
        _person(_EXAMPLE), _weights([10.0, 20.0, 40.0])
    )

    assert payload["check"] == US_SOCIAL_SECURITY_ERASURE_CHECK_ID
    assert "relative shortfall up to 1e-6" in payload["rule"]
    assert payload["status"] == "fail"
    assert payload["passed"] is False
    puf = payload["by_support_role"]["puf_tax_detail"]
    assert puf["reporters"] == {
        "records": 2,
        "households": 2,
        "weighted_people": 60.0,
        "weighted_reported_dollars": 900.0 * 20.0 + 600.0 * 40.0,
    }
    assert puf["erased_reporters"] == {
        "records": 1,
        "households": 1,
        "weighted_people": 20.0,
        "weighted_reported_dollars": 18_000.0,
    }
    assert puf["people"]["records"] == 3
    assert payload["primary_puf_copies"] == {
        "reporters": puf["reporters"],
        "short_reporters": puf["erased_reporters"],
        "undetermined_reporters": _NONE,
    }
    assert payload["component_factors"] == {
        "social_security_retirement": {"native_reporters": 1, "factor": 1.0},
        "social_security_disability": {"native_reporters": 0, "factor": None},
        "social_security_dependents": {"native_reporters": 0, "factor": None},
        "social_security_survivors": {"native_reporters": 0, "factor": None},
    }
    asec = payload["by_support_role"]["asec"]
    assert asec["reporters"]["records"] == 1
    assert asec["erased_reporters"]["records"] == 0
    assert payload["people"] == 4
    assert payload["households"] == 3
    assert payload["weighted_people"] == 10.0 + 20.0 + 40.0 + 40.0
    # 65+: the ASEC reporter receives on both measures; the PUF-support 68-year
    # old reports on the CPS but carries no modeled benefit.
    assert payload["aged_65_plus"] == {
        "asec": {
            "weighted_people": 10.0,
            "cps_reported_receipt_share": 1.0,
            "modeled_receipt_share": 1.0,
        },
        "puf_tax_detail": {
            "weighted_people": 20.0,
            "cps_reported_receipt_share": 1.0,
            "modeled_receipt_share": 0.0,
        },
    }


def test_restored_reporters_pass() -> None:
    rows = list(_EXAMPLE)
    rows[1] = (1, 1, 900.0, (1_000.0, 0.0, 0.0, 0.0), 68.0)

    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 1.0, 1.0]))

    assert payload["status"] == "pass"
    assert payload["passed"] is True
    assert all(
        payload["by_support_role"][role]["erased_reporters"]["records"] == 0
        for role in _ROLES
    )


def test_rule_explains_factor_exclusions_and_rounding() -> None:
    rule = us_social_security_erasure_check(
        _person(_EXAMPLE), _weights([1.0, 1.0, 1.0])
    )["rule"]
    for term in (
        "well-formed",
        "no evidence",
        "spread",
        "non-finite",
        "subnormal ratio",
        "binary64",
        "rounding",
        "subnormal amounts",
    ):
        assert term in rule


def test_passing_payload_omits_record_ids_and_person_values() -> None:
    # Distinct markers for raw fields, separate from any computed totals.
    person = _assembled(
        _person(
            [
                (0, 0, 1_234.5, (2_469.0, 0.0, 0.0, 0.0), 72.25),
                (0, 1, 3_456.5, (6_913.0, 123.25, 234.75, 345.5), 68.75),
            ]
        ),
        channel="fixture-source",
    ).assign(
        person_id=[712345, 712346],
        person_source_id=812345,
        person_spine_source_id=912345,
        person_household_id=612345,
    )
    payload = us_social_security_erasure_check(person, pd.Series({612345: 7.0}))
    assert payload["passed"]
    encoded = json.dumps(payload)
    # Zeroes and ones also occur as counts and shares.
    for column in person:
        for value in person[column]:
            if value not in (0, 1):
                assert str(value) not in encoded


# The factors the release applied to two published files ran from 0.611 to 1.711.
@pytest.mark.parametrize(
    "factors", [(1.0, 1.0, 1.0, 1.0), (1.126, 1.711, 0.611, 0.9), (1e3, 1e-3, 1.0, 7.0)]
)
@pytest.mark.parametrize(
    ("components", "short"),
    [
        ((900.0, 0.0, 0.0, 0.0), False),
        ((0.0, 0.0, 900.0, 0.0), False),
        ((300.0, 300.0, 200.0, 200.0), False),
        ((1.0, 0.0, 0.0, 0.0), True),
        ((899.0, 0.0, 0.0, 0.0), True),
        ((0.0, 899.0, 0.0, 0.0), True),
        ((900.0, -900.0, 0.0, 0.0), True),
        ((1_800.0, -900.0, 0.0, 0.0), True),
        ((900.0, 0.0, 0.0, np.nan), True),
        # Single precision rounds dollars by about 6e-8 of their size.
        ((900.0 * (1.0 - 1e-7), 0.0, 0.0, 0.0), False),
    ],
)
def test_a_primary_copy_must_cover_its_report_before_the_rescale(
    components, short: bool, factors
) -> None:
    rows = [
        (0, 1, 900.0, _scaled(components, factors), 70.0),
        (1, 1, 50.0, _scaled((50.0, 0.0, 0.0, 0.0), factors), 70.0),
        *_natives(factors, household=2),
    ]

    payload = us_social_security_erasure_check(_person(rows), _weights([2.0, 4.0, 1.0]))

    assert payload["by_support_role"]["puf_tax_detail"]["erased_reporters"] == _NONE
    primary = payload["primary_puf_copies"]
    assert primary["reporters"]["records"] == 2
    assert primary["short_reporters"]["records"] == int(short)
    assert primary["short_reporters"]["weighted_reported_dollars"] == 1_800.0 * short
    assert primary["undetermined_reporters"] == _NONE
    assert [
        row["factor"] for row in payload["component_factors"].values()
    ] == pytest.approx(factors, rel=1e-12)
    assert payload["status"] == ("fail" if short else "pass")


@pytest.mark.parametrize(
    ("natives", "factor"),
    [
        # No native reporter holds survivors benefits alone.
        ([], None),
        ([(1, 0, 500.0, (100.0, 0.0, 0.0, 400.0), 70.0)], None),
        ([(1, 0, 500.0, (np.nan, 0.0, 0.0, 500.0), 70.0)], None),
        ([(1, 0, 500.0, (0.0, 0.0, -1.0, 500.0), 70.0)], None),
        # Two that disagree show no single factor.
        (
            [
                (1, 0, 500.0, (0.0, 0.0, 0.0, 500.0), 70.0),
                (1, 0, 500.0, (0.0, 0.0, 0.0, 499.0), 70.0),
            ],
            None,
        ),
        ([(1, 0, 500.0, (0.0, 0.0, 0.0, 500.0), 70.0)], 1.0),
    ],
)
def test_a_copy_resting_on_an_unknown_factor_is_undetermined(natives, factor) -> None:
    rows = [(0, 1, 900.0, (0.0, 0.0, 0.0, 900.0), 70.0), *natives]

    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 1.0]))

    survivors = payload["component_factors"]["social_security_survivors"]
    assert survivors["factor"] == factor
    primary = payload["primary_puf_copies"]
    assert primary["short_reporters"] == _NONE
    assert primary["undetermined_reporters"]["records"] == int(factor is None)
    assert payload["status"] == ("inconclusive" if factor is None else "pass")


def test_zero_factor_is_missing() -> None:
    factors, _ = _component_factors(
        np.array([[0.0]]), np.array([3.0]), np.array([[True]])
    )
    assert np.isnan(factors[0])


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        # Both the largest ratio and the old upper bound overflow.
        ([(1.0, np.finfo(float).max)] * 2 + [(0.5, 1e308)], None),
        # Averaging even equal middle values would overflow.
        ([(1.0, 1e308)] * 2, 1e308),
        # One subnormal step exceeds the allowed relative spread here.
        ([(1.0, 3e-318), (1.0, 3.000005e-318)], None),
        ([(1.0, 1.0000005), (1.0, 1.0)], 1.0),
    ],
)
def test_factor_requires_agreement_and_uses_the_lower_median(
    evidence, expected
) -> None:
    rows = [
        (0, 0, report, (amount, 0.0, 0.0, 0.0), 70.0) for report, amount in evidence
    ]
    rows.append((0, 1, 1.0, (evidence[0][1], 0.0, 0.0, 0.0), 70.0))
    payload = us_social_security_erasure_check(_person(rows), _weights([1.0]))

    assert payload["component_factors"]["social_security_retirement"] == {
        "native_reporters": len(evidence),
        "factor": expected,
    }
    assert payload["status"] == ("inconclusive" if expected is None else "pass")


def test_lower_median_detects_a_short_primary_with_three_native_reporters() -> None:
    rows = [
        (0, 0, 10_000.0, (amount, 0.0, 0.0, 0.0), 70.0)
        for amount in (10_000.0, 10_000.005, 10_000.0075)
    ]
    # Dividing by the median gives about 9,999.9875, below the 9,999.99
    # cutoff. The minimum factor of one would leave the primary above it.
    rows.append((1, 1, 10_000.0, (9_999.9925, 0.0, 0.0, 0.0), 70.0))
    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 1.0]))

    retirement = payload["component_factors"]["social_security_retirement"]
    assert retirement["factor"] == 10_000.005 / 10_000.0
    assert payload["status"] == "fail"


@pytest.mark.parametrize(
    ("report", "native", "primary", "factor"),
    [
        (3.0, 5e-324, 5e-324, None),  # The inferred ratio rounds to zero.
        (5e-324, 1.0, 1.0, None),  # The ratio overflows.
        (1.0, 5e-324, 1.0, None),  # Even one subnormal ratio is unusable.
        # The smallest normal factor is valid, but unscaled coverage overflows.
        (1.0, np.finfo(float).tiny, 10.0, np.finfo(float).tiny),
    ],
)
def test_unusable_factor_or_coverage_is_undetermined(
    report, native, primary, factor
) -> None:
    person = _person(
        [
            (0, 0, report, (native, 0.0, 0.0, 0.0), 70.0),
            (1, 1, 900.0, (primary, 0.0, 0.0, 0.0), 70.0),
        ]
    )
    payload = us_social_security_erasure_check(person, _weights([1.0, 2.0]))

    assert (
        payload["component_factors"]["social_security_retirement"]["factor"] == factor
    )
    assert payload["primary_puf_copies"]["undetermined_reporters"]["records"] == 1
    assert payload["primary_puf_copies"]["short_reporters"] == _NONE
    assert payload["status"] == "inconclusive"


def test_finite_unscaled_components_can_overflow_only_when_summed() -> None:
    rows = _natives([0.5] * 4, 0)
    # Each unscaled component is 1e308. Both the stored sum and each
    # unscaled amount are finite, but the unscaled sum is not.
    rows.append((1, 1, 900.0, (5e307, 5e307, 0.0, 0.0), 70.0))
    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 1.0]))
    assert payload["primary_puf_copies"]["undetermined_reporters"]["records"] == 1
    assert payload["primary_puf_copies"]["short_reporters"] == _NONE
    assert payload["status"] == "inconclusive"
    assert _primary_outcome(rows[-1], _factors(rows)) == "undetermined"


@pytest.mark.parametrize("scale", [1, 2])
def test_primary_totals_exclude_tail_copies_and_negative_reports(scale) -> None:
    rows = [
        (0, 1, 900.0, (0.0, 0.0, 0.0, 900.0), 70.0),
        (1, 1, 50.0, (50.0, 0.0, 0.0, 0.0), 70.0),
        (2, 0, 500.0, (500.0, 0.0, 0.0, 0.0), 70.0),
        (2, 2, 200.0, (200.0, 0.0, 0.0, 0.0), 70.0),
        (2, 1, -100.0, (0.0, 0.0, 0.0, 0.0), 70.0),
    ]
    payload = us_social_security_erasure_check(
        _person(rows), _weights([2.0, 4.0, 1.0]) * scale
    )
    primary = payload["primary_puf_copies"]
    assert primary["reporters"] == {
        "records": 2,
        "households": 2,
        "weighted_people": 6.0 * scale,
        "weighted_reported_dollars": 2_000.0 * scale,
    }
    assert primary["undetermined_reporters"] == {
        "records": 1,
        "households": 1,
        "weighted_people": 2.0 * scale,
        "weighted_reported_dollars": 1_800.0 * scale,
    }
    assert payload["status"] == "inconclusive"


def test_an_unknown_factor_matters_only_when_coverage_rests_on_it() -> None:
    natives = [(1, 0, 500.0, (250.0, 0.0, 0.0, 0.0), 70.0)]
    covered = (0, 1, 900.0, (450.0, 0.0, 0.0, 5.0), 70.0)
    negative = (0, 1, 900.0, (-1.0, 0.0, 0.0, 5.0), 70.0)

    payload = us_social_security_erasure_check(
        _person([covered, *natives]), _weights([1.0, 1.0])
    )
    assert payload["status"] == "pass"

    # A negative component breaks the contract under any factor, and a fault
    # outranks an undetermined copy.
    undetermined = (0, 1, 900.0, (449.0, 0.0, 0.0, 5.0), 70.0)
    payload = us_social_security_erasure_check(
        _person([negative, undetermined, *natives]), _weights([1.0, 1.0])
    )
    assert payload["primary_puf_copies"]["short_reporters"]["records"] == 1
    assert payload["primary_puf_copies"]["undetermined_reporters"]["records"] == 1
    assert payload["status"] == "fail"


def test_channel_only_legacy_table_counts_every_puf_row_as_primary() -> None:
    person = _person(_EXAMPLE).drop(columns="person_support_clone_index")
    payload = us_social_security_erasure_check(person, _weights([1.0, 2.0, 4.0]))
    primary = payload["primary_puf_copies"]
    assert primary["reporters"]["records"] == 2
    assert primary["short_reporters"]["records"] == 1
    assert payload["status"] == "fail"


def test_only_primary_copies_must_cover_the_reported_amount() -> None:
    # With clone indices, #1186 restores only index 1. An intact tail copy
    # (index 2) is no evidence, and a tail shortfall is not its failure.
    intact_tail = [(0, 2, 900.0, (900.0, 0.0, 0.0, 0.0), 70.0)]
    payload = us_social_security_erasure_check(_person(intact_tail), _weights([1.0]))
    assert payload["by_support_role"]["puf_tax_detail"]["reporters"]["records"] == 1
    assert payload["primary_puf_copies"]["reporters"]["records"] == 0
    assert payload["status"] == "inconclusive"

    short_tail = [
        (0, 0, 900.0, (900.0, 0.0, 0.0, 0.0), 70.0),
        (0, 1, 900.0, (900.0, 0.0, 0.0, 0.0), 70.0),
        (0, 2, 900.0, (1.0, 0.0, 0.0, 0.0), 70.0),
    ]
    payload = us_social_security_erasure_check(_person(short_tail), _weights([1.0]))
    assert payload["primary_puf_copies"]["short_reporters"]["records"] == 0
    assert payload["status"] == "pass"

    erased_tail = [*short_tail, (0, 2, 900.0, (0.0, 0.0, 0.0, 0.0), 70.0)]
    payload = us_social_security_erasure_check(_person(erased_tail), _weights([1.0]))
    assert payload["status"] == "fail"


def test_a_frame_without_puf_support_reporters_is_inconclusive() -> None:
    rows = [
        (0, 0, 1_200.0, (1_200.0, 0.0, 0.0, 0.0), 70.0),
        (1, 1, 0.0, (300.0, 0.0, 0.0, 0.0), 70.0),
    ]

    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 1.0]))

    assert payload["status"] == "inconclusive"
    assert payload["passed"] is False


def test_an_erased_asec_reporter_also_fails() -> None:
    rows = [
        (0, 0, 1_200.0, (0.0, 0.0, 0.0, 0.0), 70.0),
        (1, 1, 500.0, (500.0, 0.0, 0.0, 0.0), 70.0),
    ]

    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 1.0]))

    assert payload["status"] == "fail"
    assert payload["by_support_role"]["asec"]["erased_reporters"]["records"] == 1


def test_missing_values_follow_the_1186_reporter_rule() -> None:
    # A missing SS_VAL is no report (the #1186 rule fills it with zero); a
    # missing component counts as zero, so all-missing components erase.
    rows = [
        (0, 1, np.nan, (0.0, 0.0, 0.0, 0.0), 70.0),
        (1, 1, 800.0, (np.nan, np.nan, np.nan, np.nan), 70.0),
        (2, 1, 300.0, (np.nan, 300.0, np.nan, np.nan), np.nan),
    ]

    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 2.0, 4.0]))

    puf = payload["by_support_role"]["puf_tax_detail"]
    assert puf["reporters"]["records"] == 2
    assert puf["erased_reporters"]["records"] == 1
    assert puf["erased_reporters"]["weighted_reported_dollars"] == 1_600.0
    # A missing component is no evidence of coverage, so both reporters are short.
    assert payload["primary_puf_copies"]["short_reporters"]["records"] == 2
    # The missing age is not 65+.
    assert payload["aged_65_plus"]["puf_tax_detail"]["weighted_people"] == 3.0


def test_aged_receipt_shares_weight_people_from_age_65() -> None:
    person = _person(
        [
            (0, 0, 900.0, (900.0, 0.0, 0.0, 0.0), 65.0),
            (1, 0, 0.0, (0.0, 0.0, 0.0, 0.0), 70.0),
            (2, 0, 900.0, (900.0, 0.0, 0.0, 0.0), 64.0),
        ]
    )
    payload = us_social_security_erasure_check(person, _weights([1.0, 3.0, 2.0]))

    assert payload["aged_65_plus"]["asec"] == {
        "weighted_people": 4.0,
        "cps_reported_receipt_share": 0.25,
        "modeled_receipt_share": 0.25,
    }


def test_age_is_optional_and_an_empty_band_has_no_share() -> None:
    person = _person(_EXAMPLE).drop(columns="age")
    assert (
        us_social_security_erasure_check(person, _weights([1.0, 1.0, 1.0]))[
            "aged_65_plus"
        ]
        is None
    )

    young = _person([(0, 1, 100.0, (100.0, 0.0, 0.0, 0.0), 30.0)])
    receipt = us_social_security_erasure_check(young, _weights([1.0]))["aged_65_plus"]
    assert receipt["puf_tax_detail"] == {
        "weighted_people": 0.0,
        "cps_reported_receipt_share": None,
        "modeled_receipt_share": None,
    }


def test_nonempty_aged_band_with_zero_weight_has_no_shares() -> None:
    payload = us_social_security_erasure_check(
        _person(_EXAMPLE), _weights([0.0, 0.0, 1.0])
    )
    for role in _ROLES:
        assert payload["aged_65_plus"][role] == {
            "weighted_people": 0.0,
            "cps_reported_receipt_share": None,
            "modeled_receipt_share": None,
        }


@pytest.mark.parametrize("age", [np.inf, -np.inf])
def test_refuses_infinite_age(age) -> None:
    person = _person(_EXAMPLE)
    person.loc[1, "age"] = age
    with pytest.raises(ErasureCheckError, match="age holds an infinite value"):
        us_social_security_erasure_check(person, _weights([1.0, 1.0, 1.0]))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p, w: (p.drop(columns="SS_VAL"), w), "missing \\['SS_VAL'\\]"),
        (
            lambda p, w: (p.drop(columns="social_security_survivors"), w),
            "social_security_survivors",
        ),
        (
            lambda p, w: (
                p.drop(
                    columns=["person_support_channel", "person_support_clone_index"]
                ),
                w,
            ),
            "support-role metadata.*support channel",
        ),
        (lambda p, w: (p.drop(columns="person_support_channel"), w), "support channel"),
        (lambda p, w: (p, w.where(w.index != 100, -1.0)), "finite and nonnegative"),
        (lambda p, w: (p, w.where(w.index != 100, np.nan)), "finite and nonnegative"),
        (lambda p, w: (p, w.drop(index=101)), "household with no weight"),
        (
            lambda p, w: (p, pd.concat([w, pd.Series([1.0], index=[100])])),
            "repeat a household id",
        ),
        (
            lambda p, w: (p, w.set_axis(pd.MultiIndex.from_product([[1], w.index]))),
            "one household id level",
        ),
        (
            lambda p, w: (p.assign(SS_VAL=p["SS_VAL"].where(p.index != 0, np.inf)), w),
            "SS_VAL holds an infinite value",
        ),
        (
            lambda p, w: (
                p.assign(
                    social_security_retirement=p["social_security_retirement"].where(
                        p.index != 0, -np.inf
                    )
                ),
                w,
            ),
            "social_security_retirement holds an infinite value",
        ),
    ],
)
def test_malformed_inputs_fail_closed(mutate, message: str) -> None:
    person, weights = mutate(_person(_EXAMPLE), _weights([1.0, 1.0, 1.0]))

    with pytest.raises(ErasureCheckError, match=message):
        us_social_security_erasure_check(person, weights)


def _unlinked_primary() -> tuple[pd.DataFrame, pd.DataFrame]:
    person = _person(
        [
            (0, 0, 900.0, (900.0, 0.0, 0.0, 0.0), 70.0),
            (1, 1, 900.0, (900.0, 0.0, 0.0, 0.0), 70.0),
        ]
    )
    person["person_household_id"] = [100.0, np.nan]
    household = _household([1.0, 20.0]).assign(household_id=[100.0, np.nan])
    return person, household


@pytest.mark.parametrize("missing", ["both", "household", "person"])
def test_refuses_missing_household_ids(missing: str) -> None:
    person, household = _unlinked_primary()
    if missing == "household":
        person["person_household_id"] = 100.0
    elif missing == "person":
        household["household_id"] = [100.0, 101.0]

    weights = household.set_index("household_id")["household_weight"]
    with pytest.raises(ErasureCheckError) as caught:
        us_social_security_erasure_check(person, weights)
    side = "person" if missing == "person" else "household"
    assert str(caught.value) == f"Missing household id on 1 {side} row(s)."


@pytest.mark.parametrize("side", ["household", "person"])
def test_counts_masked_and_unmasked_missing_household_ids(side: str) -> None:
    ids = pd.arrays.FloatingArray(
        np.array([100.0, np.nan, 102.0]), np.array([False, False, True])
    )
    person = _person(_EXAMPLE[:3])
    weights = _weights([1.0, 2.0, 3.0])
    if side == "household":
        weights.index = pd.Index(ids)
    else:
        person["person_household_id"] = ids

    with pytest.raises(ErasureCheckError) as caught:
        us_social_security_erasure_check(person, weights)
    assert str(caught.value) == f"Missing household id on 2 {side} row(s)."


@pytest.mark.parametrize(
    ("household_dtype", "person_dtype"),
    [("float64", "int64"), ("int64", "float64"), ("Float64", "Int64")],
)
def test_matches_mixed_numeric_household_ids_exactly(
    household_dtype: str, person_dtype: str
) -> None:
    # As float64 the two large IDs are equal, so a common-dtype lookup would
    # give the primary copy the other household's weight.
    large = {"int64": 2**53 + 1, "Int64": 2**53 + 1}
    person = _person(_INTACT[:2])
    weights = _weights([1.0, 20.0])
    for dtype in (household_dtype, person_dtype):
        ids = pd.array([100, large.get(dtype, 2**53)], dtype=dtype)
        if dtype == household_dtype:
            weights.index = pd.Index(ids)
        else:
            person["person_household_id"] = ids
    with pytest.raises(ErasureCheckError, match="1 person.s. belong"):
        us_social_security_erasure_check(person, weights)

    equal = pd.array([100, 2**53], dtype="int64")
    person["person_household_id"] = equal.astype(person_dtype)
    weights.index = pd.Index(equal.astype(household_dtype))
    payload = us_social_security_erasure_check(person, weights)
    assert payload["weighted_people"] == 21.0


@pytest.mark.parametrize("column", ["SS_VAL", *_COMPONENTS, "household_weight", "age"])
@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        ("bool", True),
        ("boolean", True),
        ("complex128", 900 + 5j),
        ("datetime64[ns]", pd.Timestamp("2024-01-01")),
        ("timedelta64[ns]", pd.Timedelta(days=1)),
        ("period[M]", pd.Period("2024-01")),
        ("interval", pd.Interval(1, 2)),
        ("category", 8675309),
        ("category", "8675309"),
        ("string", "8675309"),
        ("bool[pyarrow]", True),
        ("timestamp[ns][pyarrow]", 1),
        ("duration[ns][pyarrow]", 1),
        ("date32[day][pyarrow]", 1),
        ("time64[ns][pyarrow]", 1),
        ("string[pyarrow]", "8675309"),
        ("decimal[pyarrow]", Decimal("8675309.12")),
    ],
)
def test_refuses_non_real_storage(column, dtype, value) -> None:
    if dtype.endswith("[pyarrow]"):
        pa = pytest.importorskip("pyarrow")
        if dtype == "decimal[pyarrow]":
            dtype = pd.ArrowDtype(pa.decimal128(10, 2))
    person = _person(_EXAMPLE)
    weights = _weights([1.0, 1.0, 1.0])
    index = weights.index if column == "household_weight" else person.index
    values = pd.Series([value] * len(index), index=index, dtype=dtype)
    if column == "household_weight":
        weights = values
    else:
        person[column] = values

    with pytest.raises(ErasureCheckError, match=column) as caught:
        us_social_security_erasure_check(person, weights)
    assert str(values.dtype) in str(caught.value)
    assert "8675309" not in str(caught.value)


@pytest.mark.parametrize(
    "column", ["SS_VAL", _COMPONENTS[0], "household_weight", "age"]
)
@pytest.mark.parametrize(
    ("value", "other"),
    [
        (True, True),
        (900 + 5j, 900 + 5j),
        (True, 1),
        (np.bool_(True), 1),
        (900 + 5j, 900),
        (np.complex128(900 + 5j), 900),
        ("8675309", 900),
        (Decimal("8675309.12"), 900),
        (pd.Timestamp("2024-01-01"), 900),
        (pd.Timedelta(days=1), 900),
        (np.datetime64("2024-01-01"), 900),
        (np.timedelta64(1, "D"), 900),
        (pd.Period("2024-01"), 900),
        (pd.Interval(1, 2), 900),
    ],
)
def test_refuses_non_real_objects(column, value, other) -> None:
    amount = 1 if isinstance(value, (bool, np.bool_)) else 900
    person = _person([(i, i, amount, (amount, 0, 0, 0), 70) for i in (0, 1)])
    weights = _weights([1.0, 1.0])
    if column == "household_weight":
        weights = pd.Series([other, value], index=weights.index, dtype=object)
    else:
        person[column] = pd.Series([other, value], dtype=object)

    with pytest.raises(ErasureCheckError, match=column) as caught:
        us_social_security_erasure_check(person, weights)
    assert type(value).__name__ in str(caught.value)
    assert str(value) not in str(caught.value)


@pytest.mark.parametrize(
    "dtype", ["int64", "float64", "Int64", "Float64", "float64[pyarrow]", "object"]
)
def test_accepts_real_storage(dtype) -> None:
    if dtype.endswith("[pyarrow]"):
        pytest.importorskip("pyarrow")
    person = _person(_INTACT)
    weights = _weights([1.0, 2.0, 3.0])
    expected = us_social_security_erasure_check(person, weights)
    for column in ("SS_VAL", *_COMPONENTS, "age"):
        person[column] = person[column].astype(dtype)
    weights = weights.astype(dtype)
    if dtype == "object":
        person["SS_VAL"] = pd.Series(
            [1200, 900.0, np.int64(600), np.float32(0)], dtype=object
        )
        person.loc[3, "age"] = pd.NA
    assert us_social_security_erasure_check(person, weights) == expected


@pytest.mark.parametrize(
    ("report", "weight"),
    [
        (1e308, 2.0),  # The product overflows.
        (1e308, 1.0),  # Only the sum of reported dollars overflows.
        (0.0, 1e308),  # Only the sum of weights overflows.
    ],
)
def test_refuses_overflowing_weighted_products_and_totals(report, weight) -> None:
    person = _person([(0, 1, report, (report, 0.0, 0.0, 0.0), 70.0)] * 2)
    with pytest.raises(ErasureCheckError):
        us_social_security_erasure_check(person, _weights([weight]))


def test_inconsistent_legacy_roles_fail_closed() -> None:
    person = _person(_EXAMPLE)
    person.loc[0, "person_support_clone_index"] = 1

    with pytest.raises(ErasureCheckError, match="inconsistent"):
        us_social_security_erasure_check(person, _weights([1.0, 1.0, 1.0]))


_SENTINEL = "sentinel-8675309"


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda p: p.assign(person_support_channel=_SENTINEL),
        lambda p: p.assign(person_support_clone_index=8_675_309.5),
        lambda p: p.assign(person_support_clone_index=-8_675_309),
        lambda p: p.assign(person_support_channel=_SENTINEL).drop(
            columns="person_support_clone_index"
        ),
        lambda p: _assembled(p).drop(columns="person_support_clone_index"),
    ],
)
def test_role_errors_hold_no_record_value(corrupt) -> None:
    person = corrupt(_person(_EXAMPLE))
    with pytest.raises(ValueError):
        support_role_series(person, entity="person")

    with pytest.raises(ErasureCheckError, match="support-role metadata") as caught:
        us_social_security_erasure_check(person, _weights([1.0, 1.0, 1.0]))

    assert "8675309" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_components_are_the_leaves_1186_restores() -> None:
    assert (
        US_SOCIAL_SECURITY_COMPONENTS
        == PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS
    )


# --- properties -------------------------------------------------------------

_amount = st.one_of(st.just(np.nan), st.just(0.0), st.integers(1, 50_000).map(float))
_component = st.one_of(_amount, st.integers(-50_000, -1).map(float))
_row = st.tuples(
    st.integers(0, 4),
    st.sampled_from([0, 1, 2]),
    _amount,
    st.tuples(_component, _component, _component, _component),
    st.one_of(st.just(np.nan), st.integers(0, 95).map(float)),
)


@st.composite
def _finished_rows(draw) -> list[tuple]:
    """Rows as a finished file holds them: one component each, then rescaled."""

    factors = draw(st.tuples(*[st.sampled_from([1.0, 0.611, 1.126, 1.711])] * 4))
    amounts = st.integers(1, 50_000).map(float)
    held = draw(st.sets(st.integers(0, 3)))
    rows = []
    for index in draw(st.lists(st.sampled_from(sorted(held)))) if held else []:
        amount = draw(amounts)
        components = _scaled(amount * np.eye(4)[index], factors)
        rows.append((draw(st.integers(0, 4)), 0, amount, components, 70.0))
    for _ in range(draw(st.integers(1, 8))):
        amount = draw(amounts)
        kept = draw(st.one_of(st.just(amount), amounts))
        components = _scaled(kept * np.eye(4)[draw(st.integers(0, 3))], factors)
        rows.append((draw(st.integers(0, 4)), 1, amount, components, 70.0))
    return rows


_rows = st.one_of(st.lists(_row, min_size=1, max_size=25), _finished_rows())
# A subnormal weight loses bits when halved, so a weight is zero or well above it.
_household_weights = st.lists(
    st.one_of(st.just(0.0), st.floats(1e-6, 10_000.0)), min_size=5, max_size=5
)


def _factors(rows: list[tuple]) -> list[float | None]:
    """Each component's dollars per reported dollar on the native reporters."""

    ratios: list[list[float]] = [[], [], [], []]
    for _, clone, reported, components, _ in rows:
        if clone != 0 or not reported > 0.0:
            continue
        if not all(value >= 0.0 for value in components):
            continue
        held = [index for index, value in enumerate(components) if value > 0.0]
        if len(held) == 1:
            ratios[held[0]].append(components[held[0]] / reported)
    return [
        statistics.median_low(seen)
        if seen
        and all(np.finfo(float).tiny <= ratio < np.inf for ratio in seen)
        and max(seen) - min(seen) <= min(seen) * 1e-6
        else None
        for seen in ratios
    ]


def _primary_outcome(row: tuple, factors: list[float | None]) -> str | None:
    """How a primary PUF copy kept its report, or None for any other row."""

    _, clone, reported, components, _ = row
    if clone != 1 or not reported > 0.0:
        return None
    if not all(value >= 0.0 for value in components):
        return "short"
    held = [index for index, value in enumerate(components) if value > 0.0]
    known = [index for index in held if factors[index] is not None]
    with np.errstate(over="ignore"):
        total = sum(components[index] / factors[index] for index in known)
    if not np.isfinite(total):
        return "undetermined"
    if total >= reported * (1.0 - 1e-6):
        return "kept"
    return "short" if known == held else "undetermined"


def _is_erased(row: tuple) -> bool:
    _, _, reported, components, _ = row
    return reported > 0.0 and not any(value > 0.0 for value in components)


def _expected_status(rows: list[tuple]) -> str:
    outcomes = {_primary_outcome(row, _factors(rows)) for row in rows}
    if "short" in outcomes or any(map(_is_erased, rows)):
        return "fail"
    if "undetermined" in outcomes or "kept" not in outcomes:
        return "inconclusive"
    return "pass"


@settings(max_examples=200, deadline=None)
@given(rows=_rows, weights=_household_weights)
def test_subset_partition_and_status_invariants(rows, weights) -> None:
    person = _person(rows)
    payload = us_social_security_erasure_check(person, _weights(weights))

    for role in _ROLES:
        tallies = payload["by_support_role"][role]
        for smaller, larger in (
            ("erased_reporters", "reporters"),
            ("reporters", "people"),
        ):
            for field in ("records", "households", *_WEIGHTED):
                assert tallies[smaller][field] <= tallies[larger][field]
    reported = np.nan_to_num(person["SS_VAL"].to_numpy(), nan=0.0) > 0.0
    assert sum(
        payload["by_support_role"][role]["reporters"]["records"] for role in _ROLES
    ) == int(reported.sum())
    assert sum(
        payload["by_support_role"][role]["people"]["records"] for role in _ROLES
    ) == len(rows)
    primary = payload["primary_puf_copies"]
    outcomes = [_primary_outcome(row, _factors(rows)) for row in rows]
    for outcome in ("short", "undetermined"):
        tally = primary[f"{outcome}_reporters"]
        assert tally["records"] == outcomes.count(outcome)
        for field in ("records", "households", *_WEIGHTED):
            assert tally[field] <= primary["reporters"][field]
    assert payload["status"] == _expected_status(rows)
    assert payload["passed"] is (payload["status"] == "pass")


@settings(max_examples=100, deadline=None)
@given(rows=_rows, weights=_household_weights, channel=st.sampled_from(["asec", "acs"]))
def test_an_assembled_table_reads_like_the_historical_one(
    rows, weights, channel
) -> None:
    person = _person(rows)

    assert us_social_security_erasure_check(
        _assembled(person, channel), _weights(weights)
    ) == us_social_security_erasure_check(person, _weights(weights))


@settings(max_examples=150, deadline=None)
@given(rows=_rows, weights=_household_weights, data=st.data())
def test_payload_does_not_depend_on_row_order(rows, weights, data) -> None:
    order = data.draw(st.permutations(range(len(rows))))
    person = _person(rows)
    shuffled = person.iloc[list(order)]

    assert us_social_security_erasure_check(
        shuffled, _weights(weights)
    ) == us_social_security_erasure_check(person, _weights(weights))


@settings(max_examples=150, deadline=None)
@given(
    rows=_rows,
    weights=_household_weights,
    powers=st.tuples(*[st.integers(-4, 4)] * 4),
)
def test_rescaling_a_component_column_moves_only_its_factor(
    rows, weights, powers
) -> None:
    person = _person(rows)
    base = us_social_security_erasure_check(person, _weights(weights))
    factors = [2.0**power for power in powers]
    scaled = us_social_security_erasure_check(
        person.assign(
            **{
                component: person[component] * factor
                for component, factor in zip(_COMPONENTS, factors, strict=True)
            }
        ),
        _weights(weights),
    )

    for component, factor in zip(_COMPONENTS, factors, strict=True):
        row = base["component_factors"][component]
        if row["factor"] is not None:
            row["factor"] *= factor
    assert scaled == base


@settings(max_examples=150, deadline=None)
@given(rows=_rows, weights=_household_weights, power=st.integers(-4, 4))
def test_power_of_two_weight_scaling_scales_only_weighted_totals(
    rows, weights, power
) -> None:
    factor = 2.0**power
    person = _person(rows)
    base = us_social_security_erasure_check(person, _weights(weights))
    scaled = us_social_security_erasure_check(person, _weights(weights) * factor)

    base["weighted_people"] *= factor
    for band in base["aged_65_plus"].values():
        band["weighted_people"] *= factor
    for group in (*base["by_support_role"].values(), base["primary_puf_copies"]):
        for tally in group.values():
            for field in _WEIGHTED:
                tally[field] *= factor
    assert scaled == base


@settings(max_examples=150, deadline=None)
@given(rows=_rows, weights=_household_weights, data=st.data())
def test_erasing_one_more_reporter_adds_exactly_one_record(rows, weights, data) -> None:
    person = _person(rows)
    reported = np.nan_to_num(person["SS_VAL"].to_numpy(), nan=0.0) > 0.0
    modeled = (np.nan_to_num(person[_COMPONENTS].to_numpy(), nan=0.0) > 0.0).any(axis=1)
    candidates = np.flatnonzero(reported & modeled)
    assume(candidates.size > 0)
    target = int(data.draw(st.sampled_from(candidates.tolist())))
    role = person.loc[target, "person_support_channel"]
    before = us_social_security_erasure_check(person, _weights(weights))

    person.loc[target, _COMPONENTS] = 0.0
    after = us_social_security_erasure_check(person, _weights(weights))

    for each in _ROLES:
        added = (
            after["by_support_role"][each]["erased_reporters"]["records"]
            - before["by_support_role"][each]["erased_reporters"]["records"]
        )
        assert added == (1 if each == role else 0)
    assert after["status"] == "fail"


@settings(max_examples=150, deadline=None)
@given(rows=_rows, weights=_household_weights)
def test_restoring_each_reported_amount_clears_every_fault(rows, weights) -> None:
    person = _person(rows)
    reported = np.nan_to_num(person["SS_VAL"].to_numpy(), nan=0.0) > 0.0
    person.loc[reported, _COMPONENTS] = 0.0
    person.loc[reported, "social_security_retirement"] = person.loc[reported, "SS_VAL"]

    payload = us_social_security_erasure_check(person, _weights(weights))

    assert all(
        payload["by_support_role"][role]["erased_reporters"]["records"] == 0
        for role in _ROLES
    )
    assert payload["primary_puf_copies"]["short_reporters"]["records"] == 0
    assert payload["status"] in {"pass", "inconclusive"}


# --- differential: the real PUF finalizer, with and without #1186 ------------


def _recipient_frame(components: np.ndarray) -> Frame:
    base = _minimal_us_frame()
    person = base.table("person")
    person["SS_VAL"] = components.sum(axis=1)
    person[_COMPONENTS] = components
    base = base.replace_tables(person=person)
    return clone_us_frame_for_puf_support(base)


def _finalize(frame: Frame, predictions: np.ndarray) -> Frame:
    tax_unit = frame.table("tax_unit")
    puf_index = tax_unit.index[
        tax_unit[support_channel_column("tax_unit")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    ]
    donor = pd.DataFrame({component: [0.0, 2_000.0] for component in _COMPONENTS})
    donor["weight"] = [1.0, 1.0]
    return finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        pd.DataFrame(predictions, columns=_COMPONENTS, index=puf_index),
        person_outputs=tuple(_COMPONENTS),
        tax_unit_outputs=(),
        absent_cells=PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
        recipient_share_bound_outputs=(),
    )


def _rescale_with_native_support(frame: Frame, targets) -> Frame:
    """Give the release rescale one extra native reporter per component."""

    person = frame.table("person")
    native = person.loc[person["person_support_clone_index"] == 0]
    support = native.iloc[[0] * len(_COMPONENTS)].copy()
    support["person_id"] = person["person_id"].max() + np.arange(1, 5)
    support["person_source_id"] = support["person_id"]
    support["SS_VAL"] = 500.0
    support[_COMPONENTS] = 500.0 * np.eye(4)
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = pd.concat([person, support], ignore_index=True)
    supported = Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        pd.concat([frame.strata, frame.strata.loc[support.index]], ignore_index=True),
    )
    specs = [
        SimpleNamespace(metadata={"target_role": role}, value=target)
        for role, target in zip(
            US_SOCIAL_SECURITY_COMPONENT_TARGET_ROLES, targets, strict=True
        )
    ]
    repaired, _ = _with_social_security_component_value_repair(supported, specs)
    return repaired


# The CPS-carried producer puts a reporter's SS_VAL in exactly one component.
_cps_components = st.builds(
    lambda amount, index: tuple(amount if i == index else 0 for i in range(4)),
    st.one_of(st.just(0), st.integers(1, 100_000)),
    st.integers(0, 3),
)
_targets = st.tuples(*(st.floats(1e2, 1e7) for _ in range(4)))
_puf_prediction = st.tuples(*(st.integers(0, 100_000) for _ in range(4)))


@settings(max_examples=60, deadline=None)
@given(
    cps=st.tuples(_cps_components, _cps_components, _cps_components),
    predictions=st.tuples(_puf_prediction, _puf_prediction),
    targets=_targets,
)
def test_finalizer_with_1186_never_fails_the_check(cps, predictions, targets) -> None:
    components = np.asarray(cps, dtype=np.float64)
    result = _rescale_with_native_support(
        _finalize(
            _recipient_frame(components), np.asarray(predictions, dtype=np.float64)
        ),
        targets,
    )

    payload = us_social_security_erasure_check_frame(result)

    reporters = int((components.sum(axis=1) > 0).sum())
    assert payload["status"] == ("pass" if reporters else "inconclusive")
    for role, count in (("asec", reporters + 4), ("puf_tax_detail", reporters)):
        assert payload["by_support_role"][role]["reporters"]["records"] == count
        assert payload["by_support_role"][role]["erased_reporters"]["records"] == 0


@settings(max_examples=60, deadline=None)
@given(
    cps=st.tuples(_cps_components, _cps_components, _cps_components), targets=_targets
)
def test_finalizer_without_1186_erases_every_puf_reporter_on_a_zero_prediction(
    cps,
    targets,
) -> None:
    components = np.asarray(cps, dtype=np.float64)
    frame = _recipient_frame(components)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            puf_support,
            "_preserve_cps_reported_social_security",
            lambda *args, **kwargs: None,
        )
        result = _rescale_with_native_support(
            _finalize(frame, np.zeros((2, 4))), targets
        )

    payload = us_social_security_erasure_check_frame(result)

    reporters = int((components.sum(axis=1) > 0).sum())
    puf = payload["by_support_role"]["puf_tax_detail"]
    assert puf["reporters"]["records"] == reporters
    assert puf["erased_reporters"]["records"] == reporters
    assert payload["by_support_role"]["asec"]["reporters"]["records"] == reporters + 4
    assert payload["by_support_role"]["asec"]["erased_reporters"]["records"] == 0
    assert payload["primary_puf_copies"]["short_reporters"]["records"] == reporters
    assert payload["status"] == ("fail" if reporters else "inconclusive")


@pytest.mark.parametrize("target", [1e2, 1e12])
def test_finalizer_without_1186_leaves_a_positive_shortfall(
    monkeypatch, target: float
) -> None:
    # Every person reports 60,000; the PUF predicts 400 for each tax unit. The
    # benefit is cut, not erased, so only the coverage count sees it, even when
    # the rescale lifts the cut amount above the report.
    components = np.tile([60_000.0, 0.0, 0.0, 0.0], (3, 1))
    frame = _recipient_frame(components)
    monkeypatch.setattr(
        puf_support,
        "_preserve_cps_reported_social_security",
        lambda *args, **kwargs: None,
    )

    result = _rescale_with_native_support(
        _finalize(frame, np.tile([400.0, 0.0, 0.0, 0.0], (2, 1))), [target] * 4
    )
    person = result.table("person")
    cut = person["social_security_retirement"][
        person["person_support_clone_index"] == 1
    ]
    assert (cut > 60_000.0).any() == (target == 1e12)

    payload = us_social_security_erasure_check_frame(result)

    primary = payload["primary_puf_copies"]
    assert primary["reporters"]["records"] == 3
    assert primary["short_reporters"]["records"] == 3
    erased = payload["by_support_role"]["puf_tax_detail"]["erased_reporters"]
    assert erased["records"] < 3
    assert payload["status"] == "fail"


def test_frame_entry_point_refuses_misaligned_weights() -> None:
    frame = _recipient_frame(np.zeros((3, 4)))

    class Misaligned:
        def table(self, entity: str) -> pd.DataFrame:
            return frame.table(entity)

        def weights_for(self, entity: str):
            class _W:
                values = np.ones(1)

            return _W()

    with pytest.raises(ErasureCheckError, match="household weights"):
        us_social_security_erasure_check_frame(Misaligned())


@pytest.mark.parametrize("column", ["household_weight", "SS_VAL"])
def test_frame_refuses_malformed_numbers_without_quoting_them(column, capsys) -> None:
    frame = _recipient_frame(np.zeros((3, 4)))
    weights = frame.weights_for("household").values
    if column == "household_weight":
        weights = np.full(len(weights), _SENTINEL)
    else:
        frame = frame.with_columns("person", **{column: _SENTINEL})
    malformed = SimpleNamespace(
        table=frame.table, weights_for=lambda entity: SimpleNamespace(values=weights)
    )

    with pytest.raises(ErasureCheckError, match=column) as caught:
        us_social_security_erasure_check_frame(malformed)

    printed = capsys.readouterr()
    assert _SENTINEL not in str(caught.value) + printed.out + printed.err


# --- the donor CLI ------------------------------------------------------------


def _load_cli():
    path = (
        paths_for("microcosm-build").repository
        / "tools"
        / "check_us_donor_social_security.py"
    )
    spec = importlib.util.spec_from_file_location(
        "check_us_donor_social_security", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _household(weights: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "household_id": np.arange(100, 100 + len(weights), dtype=np.int64),
            "household_weight": np.asarray(weights, dtype=np.float64),
            "state_fips": np.full(len(weights), 6, dtype=np.int64),
        }
    )


# The example with its erased reporter's benefit restored: the check passes.
_INTACT = [
    (*row[:3], (900.0, 0.0, 0.0, 0.0), row[4]) if row[2] == 900.0 else row
    for row in _EXAMPLE
]


def _write_h5(
    path: Path,
    person: pd.DataFrame,
    person_format: str = "table",
    *,
    household: pd.DataFrame | None = None,
    household_format: str = "table",
) -> Path:
    if household is None:
        household = _household([10.0, 20.0, 40.0])
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", person, format=person_format)
        store.put("household", household, format=household_format)
    return path


@requires_pytables
@pytest.mark.parametrize(
    "alias", ["same", "missing parent", "hard link", "symbolic link"]
)
def test_cli_never_writes_over_the_h5_it_reads(
    tmp_path: Path, capsys, monkeypatch, alias: str
) -> None:
    cli = _load_cli()
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    before = path.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    out = tmp_path / "out.json"
    if alias == "same":
        out = path
    elif alias == "missing parent":
        out = tmp_path / "new" / ".." / "donor.h5"
    elif alias == "hard link":
        out.hardlink_to(path)
    else:
        out.symlink_to(path)

    monkeypatch.setattr(
        cli, "_load_release_h5", lambda *args: pytest.fail("read the donor")
    )
    assert cli.main([str(path), "--out", str(out)]) == 2

    assert path.read_bytes() == before
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert not (tmp_path / "new").exists()
    assert "is the H5 being checked" in capsys.readouterr().err


@requires_pytables
@pytest.mark.parametrize("alias", ["link", "original", "replacement"])
def test_cli_rechecks_output_against_checked_and_current_donor(
    tmp_path: Path, monkeypatch, capsys, alias
) -> None:
    cli = _load_cli()
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    before = path.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    out = tmp_path / "check.json"
    load = cli._load_release_h5
    donor = {"link": path, "original": out, "replacement": tmp_path / "original.h5"}[
        alias
    ]

    def alias_after_read(*args):
        result = load(*args)
        if donor != path:
            path.rename(donor)
            path.write_bytes(b"replacement")
        if donor != out:
            out.hardlink_to(path)
        return result

    monkeypatch.setattr(cli, "_load_release_h5", alias_after_read)
    assert cli.main([str(path), "--out", str(out)]) == 2
    assert "is the H5 being checked" in capsys.readouterr().err
    assert donor.read_bytes() == before
    assert hashlib.sha256(donor.read_bytes()).hexdigest() == digest
    if alias != "link":
        assert path.read_bytes() == b"replacement"
    assert not list(tmp_path.glob("*.tmp"))


@requires_pytables
@pytest.mark.parametrize("when", ["before digest", "after digest", "after read"])
def test_cli_refuses_a_donor_replaced_during_the_read(
    tmp_path: Path, monkeypatch, capsys, when: str
) -> None:
    cli = _load_cli()
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    replacement = _write_h5(tmp_path / "other.h5", _person(_INTACT))
    out = tmp_path / "check.json"
    name = "assert_h5_unchanged" if when == "after read" else "refuse_denied_pool_h5"
    step = getattr(cli, name)
    step_returned = False

    def forbidden_open(*args, **kwargs):
        raise AssertionError("opened a replaced donor for column selection")

    def replace_around_step(*args, **kwargs):
        nonlocal step_returned
        if when != "after digest":
            replacement.replace(path)
        result = step(*args, **kwargs)
        step_returned = True
        if when != "after read":
            monkeypatch.setattr(pd, "HDFStore", forbidden_open)
        if when == "after digest":
            replacement.replace(path)
        return result

    monkeypatch.setattr(cli, name, replace_around_step)
    assert cli.main([str(path), "--out", str(out)]) == 2
    printed = capsys.readouterr()
    assert not replacement.exists()
    assert not printed.out
    assert not out.exists()
    # Before the digest, Linux can refuse as the central check opens the
    # replaced file. Once it returns, replacement must stop the projected read.
    if when == "before digest" and sys.platform == "linux" and not step_returned:
        assert printed.err.startswith("NOT CHECKED: ")
    else:
        assert printed.err == f"NOT CHECKED: {path} was replaced during the read.\n"


def test_cli_help_warns_about_small_cells(capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        _load_cli().main(["--help"])
    assert exit_info.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "small cell" in help_text
    assert "record's value" in help_text
    assert "same access rules as the H5" in help_text


@requires_pytables
def test_cli_reads_dev_fd_source_from_the_start(tmp_path: Path) -> None:
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    out = tmp_path / "check.json"
    with path.open("rb") as source:
        source.seek(123)
        assert _load_cli().main([f"/dev/fd/{source.fileno()}", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["source"]["sha256"] == digest


@requires_pytables
def test_cli_refuses_unavailable_dev_fd(tmp_path: Path, monkeypatch, capsys) -> None:
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    out = tmp_path / "check.json"

    def unavailable(source, mode):
        assert Path(source).parent == Path("/dev/fd")
        raise FileNotFoundError(_SENTINEL)

    monkeypatch.setattr(h5_io, "open", unavailable, raising=False)
    assert _load_cli().main([str(path), "--out", str(out)]) == 2
    printed = capsys.readouterr()
    assert printed.err == "NOT CHECKED: FileNotFoundError while reading the H5\n"
    assert not printed.out
    assert not out.exists()


@requires_pytables
def test_cli_refuses_dev_fd_that_pytables_cannot_open(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    out = tmp_path / "check.json"
    attempts = []

    def unavailable(source, *args, **kwargs):
        attempts.append(Path(source))
        raise OSError(_SENTINEL)

    # Leave the byte digest intact. The central check tolerates an unreadable
    # household table, but the CLI must refuse without retrying by name.
    monkeypatch.setattr(pd, "HDFStore", unavailable)
    assert _load_cli().main([str(path), "--out", str(out)]) == 2
    printed = capsys.readouterr()
    assert attempts and all(source.parent == Path("/dev/fd") for source in attempts)
    assert printed.err == "NOT CHECKED: OSError while reading the H5\n"
    assert not printed.out
    assert not out.exists()


@requires_pytables
@pytest.mark.parametrize("existing", [False, True])
def test_cli_keeps_output_private(tmp_path: Path, existing: bool) -> None:
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    out = tmp_path / "check.json"
    if existing:
        out.write_text("old contents")
        out.chmod(0o644)
    reader = out.open("rb") if existing else None
    old_mask = os.umask(0o022)
    try:
        assert _load_cli().main([str(path), "--out", str(out)]) == 0
        if reader is not None:
            assert reader.read() == b"old contents"
    finally:
        os.umask(old_mask)
        if reader is not None:
            reader.close()
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert json.loads(out.read_text())["passed"]
    assert not list(tmp_path.glob("*.tmp"))


@requires_pytables
@pytest.mark.parametrize("failure", ["write", "fsync", "replace"])
def test_cli_removes_only_its_own_temporary_output_on_failure(
    tmp_path: Path, monkeypatch, capsys, failure
) -> None:
    cli = _load_cli()
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    out = tmp_path / "check.json"
    out.write_text("old contents")
    other = tmp_path / ".check.json.other.tmp"
    other.write_text("unrelated")
    before = set(tmp_path.iterdir())
    fdopen = os.fdopen

    def fail(*args):
        raise OSError(errno.EIO, _SENTINEL, _SENTINEL)

    def fail_on_write(fd, mode, **kwargs):
        stream = fdopen(fd, mode, **kwargs)
        if mode == "w":
            stream.write("partial output")
            stream.write = fail
        return stream

    if failure == "write":
        monkeypatch.setattr(os, "fdopen", fail_on_write)
    else:
        monkeypatch.setattr(os, failure, fail)

    assert cli.main([str(path), "--out", str(out)]) == 2
    assert "while writing the output" in capsys.readouterr().err
    assert out.read_text() == "old contents"
    assert other.read_text() == "unrelated"
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("write_failed", [False, True])
def test_writer_neither_publishes_nor_removes_a_replaced_temporary_file(
    tmp_path: Path, monkeypatch, write_failed
) -> None:
    cli = _load_cli()
    source = tmp_path / "donor.h5"
    source.write_bytes(b"fixture")
    out = tmp_path / "check.json"

    def swap(fd):
        (tmp,) = tmp_path.glob("*.tmp")
        assert os.path.samestat(tmp.stat(), os.fstat(fd))
        tmp.unlink()
        tmp.write_text("unrelated")
        if write_failed:
            raise OSError("injected failure")

    monkeypatch.setattr(os, "fsync", swap)
    with pytest.raises((ErasureCheckError, OSError)):
        cli._write_output(source, source.stat(), out, "{}")
    assert not out.exists()
    (other,) = tmp_path.glob("*.tmp")
    assert other.read_text() == "unrelated"


@requires_pytables
@pytest.mark.parametrize("kind", ["source", "output", "output with reader"])
def test_cli_refuses_fifo_without_blocking(
    tmp_path: Path, capsys, monkeypatch, kind
) -> None:
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    if kind == "source":
        path, out = fifo, tmp_path / "check.json"
    else:
        path, out = _write_h5(tmp_path / "donor.h5", _person(_INTACT)), fifo
    reader = (
        os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        if kind == "output with reader"
        else None
    )
    original_open = os.open

    def guard(name, flags, *args, **kwargs):
        if Path(name) == fifo and flags & (os.O_WRONLY | os.O_RDWR):
            pytest.fail("opened FIFO for writing")
        return original_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", guard)

    def timeout(*args):
        pytest.fail(f"blocked on FIFO {kind}")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(5)
    try:
        assert _load_cli().main([str(path), "--out", str(out)]) == 2
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        if reader is not None:
            os.close(reader)
    error = capsys.readouterr().err
    assert error.startswith("NOT CHECKED: ")
    assert "regular file" in error
    assert stat.S_ISFIFO(fifo.stat().st_mode)


@requires_pytables
def test_cli_refuses_a_directory_as_output(tmp_path: Path, capsys, monkeypatch) -> None:
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    monkeypatch.chdir(tmp_path)
    assert _load_cli().main([str(path), "--out", "."]) == 2
    printed = capsys.readouterr()
    assert printed.err.startswith("NOT CHECKED: ")
    assert "regular file" in printed.err
    assert "Traceback" not in printed.err
    assert not printed.out


@requires_pytables
def test_cli_refuses_missing_household_ids(tmp_path: Path, capsys) -> None:
    person, household = _unlinked_primary()
    path = _write_h5(tmp_path / "donor.h5", person, household=household)
    out = tmp_path / "check.json"

    assert _load_cli().main([str(path), "--out", str(out)]) == 2
    printed = capsys.readouterr()
    assert printed.err == "NOT CHECKED: Missing household id on 1 household row(s).\n"
    assert not printed.out
    assert not out.exists()


@requires_pytables
def test_cli_refuses_fixed_household_table(tmp_path: Path, capsys) -> None:
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT), household_format="fixed")
    assert _load_cli().main([str(path)]) == 2
    assert (
        "NOT CHECKED: 'household' is not stored in table format"
        in capsys.readouterr().err
    )


@requires_pytables
@pytest.mark.parametrize("column", ["household_weight", "SS_VAL"])
def test_cli_refuses_malformed_numbers_without_quoting_them(
    tmp_path: Path, capsys, column: str
) -> None:
    person = _person(_INTACT)
    household = _household([10.0, 20.0, 40.0])
    table = household if column == "household_weight" else person
    table[column] = _SENTINEL
    path = _write_h5(tmp_path / "donor.h5", person, household=household)
    assert _load_cli().main([str(path)]) == 2
    printed = capsys.readouterr()
    assert printed.err.startswith("NOT CHECKED: ")
    assert _SENTINEL not in printed.err + printed.out


@requires_pytables
def test_cli_redacts_weights_it_cannot_identify(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    household = _household([1.0]).assign(household_weight=_SENTINEL)
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT[:1]), household=household)
    # The shared deny-list check converts the weights first. Skip it so the
    # loader's own conversion is the one that fails.
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(cli, "refuse_denied_pool_h5", lambda path, consumer: digest)
    assert cli.main([str(path)]) == 2
    printed = capsys.readouterr()
    assert printed.err.startswith("NOT CHECKED: Cannot identify household_weight ")
    assert _SENTINEL not in printed.err
    assert not printed.out


@requires_pytables
def test_cli_passes_raw_weights_to_the_check(tmp_path: Path, capsys) -> None:
    # Both identity checks can convert this text to a number. The erasure
    # check must still see the original storage.
    household = _household([1.0]).assign(household_weight="1.0")
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT[:1]), household=household)
    assert _load_cli().main([str(path)]) == 2
    printed = capsys.readouterr()
    assert printed.err in (
        "NOT CHECKED: household_weight has unsupported dtype str.\n",
        "NOT CHECKED: household_weight holds an unsupported str value.\n",
    )
    assert not printed.out


@requires_pytables
@pytest.mark.parametrize(
    ("step", "error"),
    [
        ("reading the H5", ValueError(_SENTINEL)),
        ("checking it", KeyError(_SENTINEL)),
        ("writing the output", TypeError(_SENTINEL)),
        ("reading the H5", OSError(_SENTINEL)),
        ("reading the H5", OSError(_SENTINEL, _SENTINEL)),
        ("checking it", OSError(10**100, _SENTINEL)),
        ("reading the H5", OSError(errno.EIO, _SENTINEL)),
        ("reading the H5", OSError(errno.EIO, "read failed", _SENTINEL)),
        ("checking it", OSError(errno.EIO, _SENTINEL)),
        ("writing the output", OSError(errno.EIO, _SENTINEL)),
    ],
)
def test_cli_redacts_unexpected_errors(
    tmp_path: Path, monkeypatch, capsys, step: str, error
) -> None:
    cli = _load_cli()
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    out = tmp_path / "check.json"

    def unexpected(*args, **kwargs):
        raise error

    if step == "reading the H5":
        monkeypatch.setattr(cli, "_load_release_h5", unexpected)
    elif step == "checking it":
        monkeypatch.setattr(cli, "us_social_security_erasure_check", unexpected)
    else:
        monkeypatch.setattr(cli, "_write_output", unexpected)
    assert cli.main([str(path), "--out", str(out)]) == 2
    printed = capsys.readouterr()
    reason = type(error).__name__
    if isinstance(error, OSError) and error.errno == errno.EIO:
        reason += f" [Errno {errno.EIO}] {os.strerror(errno.EIO)}"
    assert printed.err == f"NOT CHECKED: {reason} while {step}\n"
    assert not printed.out
    assert not out.exists()


@requires_pytables
def test_cli_refuses_nonfinite_json(tmp_path: Path, monkeypatch, capsys) -> None:
    cli = _load_cli()
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    out = tmp_path / "check.json"
    check = cli.us_social_security_erasure_check

    def nonfinite_payload(person, weights):
        return dict(check(person, weights), weighted_people=float("inf"))

    monkeypatch.setattr(cli, "us_social_security_erasure_check", nonfinite_payload)
    assert cli.main([str(path), "--out", str(out)]) == 2
    assert (
        capsys.readouterr().err == "NOT CHECKED: ValueError while writing the output\n"
    )
    assert not out.exists()


@requires_pytables
@pytest.mark.parametrize("denied_by", ["bytes", "content", "loaded weights"])
def test_cli_refuses_a_denied_file_before_checking_it(
    tmp_path: Path, monkeypatch, capsys, denied_by
) -> None:
    cli = _load_cli()
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    identity = h5_io.content_identity_of_household_weights(np.array([10.0, 20.0, 40.0]))
    denied = h5_io.DeniedPoolPublication(
        manifest_sha256="0" * 64,
        pool_h5_sha256=digest if denied_by == "bytes" else "1" * 64,
        content_identity_sha256=identity if denied_by != "bytes" else "2" * 64,
        release_id="fixture-release",
        reason="fixture exclusion",
        reference="fixture reference",
    )
    monkeypatch.setattr(h5_io, "DENIED_POOL_PUBLICATIONS", {"fixture-run": denied})

    def opened(*args, **kwargs):
        pytest.fail("opened a denied file")

    if denied_by == "bytes":
        monkeypatch.setattr(cli.pd, "HDFStore", opened)
    elif denied_by == "content":
        # The content check opens the H5 first. The CLI must not then load it.
        monkeypatch.setattr(cli, "_hdf_columns", opened)
    else:
        # A transient first read failure leaves the central check with no
        # identity. The projected household read still returns denied weights.
        get = pd.HDFStore.get
        failed = False

        def fail_once(store, key):
            nonlocal failed
            if key == "household" and not failed:
                failed = True
                raise OSError("transient read failure")
            return get(store, key)

        monkeypatch.setattr(pd.HDFStore, "get", fail_once)
        monkeypatch.setattr(cli, "us_social_security_erasure_check", opened)
    out = tmp_path / "check.json"

    assert cli.main([str(path), "--out", str(out)]) == 2
    error = capsys.readouterr().err
    assert error.startswith("NOT CHECKED: check_us_donor_social_security: ")
    assert ("H5 bytes" if denied_by == "bytes" else "content identity") in error
    if denied_by == "loaded weights":
        assert failed
        assert identity in error
        assert "loaded household weights" in error
    assert "fixture-run" in error
    assert "Reason: fixture exclusion. Reference: fixture reference." in error
    assert not out.exists()


@requires_pytables
def test_cli_redacts_value_error_inside_pool_content_identity(
    tmp_path: Path, capsys
) -> None:
    household = _household([1.0]).assign(household_weight=_SENTINEL)
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT[:1]), household=household)
    with pytest.raises(ValueError, match=_SENTINEL):
        h5_io.pool_h5_content_identity(path)

    assert _load_cli().main([str(path)]) == 2
    printed = capsys.readouterr()
    assert printed.err == "NOT CHECKED: ValueError while reading the H5\n"
    assert _SENTINEL not in printed.err + printed.out


@requires_pytables
def test_cli_refuses_a_file_that_changes_during_the_read(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    path = _write_h5(tmp_path / "donor.h5", _person(_INTACT))
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    select = pd.HDFStore.select

    def select_then_change(store, key, *args, **kwargs):
        table = select(store, key, *args, **kwargs)
        if key == "household":
            with path.open("ab") as donor:
                donor.write(b"changed")
        return table

    monkeypatch.setattr(pd.HDFStore, "select", select_then_change)
    out = tmp_path / "check.json"

    assert cli.main([str(path), "--out", str(out)]) == 2
    after = hashlib.sha256(path.read_bytes()).hexdigest()
    error = capsys.readouterr().err
    assert error.startswith("NOT CHECKED: check_us_donor_social_security: ")
    assert f"changed while being read (SHA-256 {before} before, {after} after)" in error
    assert not out.exists()


@requires_pytables
def test_cli_loader_selects_only_the_columns_it_needs(
    tmp_path: Path, monkeypatch
) -> None:
    cli = _load_cli()
    person = _assembled(_person(_INTACT)).assign(employment_income=1.0)
    path = _write_h5(tmp_path / "donor.h5", person)
    select = pd.HDFStore.select
    read = []

    def record(store, key, *args, **kwargs):
        read.append((key, set(kwargs["columns"])))
        return select(store, key, *args, **kwargs)

    def whole_table(store, key):
        pytest.fail(f"read the whole {key} table after the central refusal")

    def refuse_then_record(source, *, consumer):
        digest = h5_io.refuse_denied_pool_h5(source, consumer=consumer)
        monkeypatch.setattr(pd.HDFStore, "select", record)
        monkeypatch.setattr(pd.HDFStore, "get", whole_table)
        monkeypatch.setattr(pd.HDFStore, "__getitem__", whole_table)
        return digest

    monkeypatch.setattr(cli, "refuse_denied_pool_h5", refuse_then_record)
    assert cli.main([str(path)]) == 0
    assert read == [
        ("person", set(person) - {"person_id", "employment_income"}),
        ("household", {"household_id", "household_weight"}),
    ]


@requires_pytables
@pytest.mark.parametrize("rows", [_EXAMPLE, _INTACT, _INTACT[:1]])
def test_cli_matches_the_full_table_on_an_assembled_h5(
    tmp_path: Path, rows: list[tuple]
) -> None:
    # Without the spine id the reader would take the physical channel for a role
    # and refuse the file, or believe a channel that says nothing about clones.
    person = _assembled(_person(rows), channel="acs")
    path = _write_h5(tmp_path / "donor.h5", person)
    out = tmp_path / "check.json"

    status = _load_cli().main([str(path), "--out", str(out)])

    payload = json.loads(out.read_text())
    payload.pop("source")
    expected = us_social_security_erasure_check(person, _weights([10.0, 20.0, 40.0]))
    assert payload == json.loads(json.dumps(expected))
    assert status == (0 if expected["passed"] else 1)


@requires_pytables
def test_cli_refuses_assembled_rows_without_their_clone_index(tmp_path: Path) -> None:
    person = _assembled(_person(_INTACT), channel="puf_tax_detail").drop(
        columns="person_support_clone_index"
    )
    path = _write_h5(tmp_path / "donor.h5", person)

    assert _load_cli().main([str(path)]) == 2


@requires_pytables
def test_cli_exits_1_when_the_h5_shows_nothing(tmp_path: Path, capsys) -> None:
    rows = [(0, 0, 1_200.0, (1_200.0, 0.0, 0.0, 0.0), 70.0)]
    path = _write_h5(tmp_path / "donor.h5", _person(rows))

    assert _load_cli().main([str(path)]) == 1
    assert capsys.readouterr().out.startswith("INCONCLUSIVE")


@requires_pytables
@pytest.mark.parametrize(
    ("person", "person_format", "message"),
    [
        (_person(_INTACT).drop(columns="SS_VAL"), "table", "no person column"),
        (_person(_INTACT), "fixed", "not stored in table format"),
        (
            _person(_INTACT).assign(person_support_channel=_SENTINEL),
            "table",
            "support-role metadata",
        ),
    ],
)
def test_cli_refuses_an_h5_it_cannot_check(
    tmp_path: Path, capsys, person: pd.DataFrame, person_format: str, message: str
) -> None:
    path = _write_h5(tmp_path / "donor.h5", person, person_format)
    out = tmp_path / "check.json"

    assert _load_cli().main([str(path), "--out", str(out)]) == 2

    printed = capsys.readouterr()
    assert printed.err.startswith("NOT CHECKED: ")
    assert message in printed.err
    assert _SENTINEL not in printed.err + printed.out
    assert not out.exists()


@requires_pytables
def test_cli_refuses_a_file_that_is_no_release_h5(tmp_path: Path, capsys) -> None:
    empty = tmp_path / "empty.h5"
    with pd.HDFStore(empty, mode="w") as store:
        store.put("household", _household([1.0]), format="table")
    text = tmp_path / "text.h5"
    text.write_text("not an H5")

    for path in (empty, text, tmp_path / "absent.h5"):
        assert _load_cli().main([str(path)]) == 2
        assert capsys.readouterr().err.startswith("NOT CHECKED: ")


@requires_pytables
def test_cli_checks_a_release_h5_and_exits_on_its_status(tmp_path: Path) -> None:
    cli = _load_cli()
    person = _person(_EXAMPLE).assign(employment_income=0.0)
    path = _write_h5(tmp_path / "populace_us_2024.h5", person)
    out = tmp_path / "reports" / "check.json"

    assert cli.main([str(path), "--out", str(out), "--label", "fixture"]) == 1

    payload = json.loads(out.read_text())
    assert payload["source"]["kind"] == "release_h5"
    assert payload["source"]["label"] == "fixture"
    assert len(payload["source"]["sha256"]) == 64
    assert payload["by_support_role"]["puf_tax_detail"]["erased_reporters"] == {
        "records": 1,
        "households": 1,
        "weighted_people": 20.0,
        "weighted_reported_dollars": 18_000.0,
    }

    _write_h5(path, _person(_INTACT))
    assert cli.main([str(path), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["status"] == "pass"
