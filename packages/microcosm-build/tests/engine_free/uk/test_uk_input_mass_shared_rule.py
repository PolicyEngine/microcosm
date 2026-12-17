"""The UK input-mass gate on the shared rule judges as it did before the move.

The UK gate moved onto :mod:`microcosm.build.input_mass_policy` with no
change of verdict (microcosm#2088; María's ruling of 15 December 2026). The
oracle is the UK gate verbatim from the commit before the move
(``test_support/microcosm_build/uk_input_mass_gate_oracle.py``). Over
generated totals, carriers, receipts, policies and baseline chains, both
gates give the same result: verdict, failure lines, details and their order,
or the same refusal.
"""

from __future__ import annotations

from datetime import date

from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.uk_runtime.weighted_integrity import (
    UK_CURRENT_BUILD_REFERENCE,
    UKInputMassParityPolicy,
    UKInputMassReference,
    uk_input_mass_parity_gate,
)
from test_support.microcosm_build.uk_input_mass_gate_oracle import (
    frozen_uk_input_mass_parity_gate,
)

_NOW = date(2026, 12, 15)
_BUILD = "dbacb023"
_LABEL = f"microcosm-uk-2024-25-national@{_BUILD}"

#: Value columns, and columns UK input mass never totals (an entity id, a
#: lineage id and the exported weight), so the structural skip is exercised.
_VALUE_COLUMNS = (
    "employment_income",
    "self_employment_income",
    "pension_income",
    "gift_aid",
    "rare_flag",
)
_STRUCTURAL_COLUMNS = ("household_id", "household_source_id", "household_weight")
_COLUMNS = _VALUE_COLUMNS + _STRUCTURAL_COLUMNS

#: Receipt windows around ``_NOW``: in force, expired and not yet in force.
_WINDOWS = {
    "in_force": ("2026-12-01", "2027-06-01"),
    "expired": ("2026-01-01", "2026-06-01"),
    "premature": ("2027-01-01", "2027-06-01"),
}

_TOTALS = st.sampled_from([-40.0, 0.0, 0.5, 1.0, 4.0, 10.0, 250.0, 1.0e9])
_FACTORS = st.sampled_from([None, 0.0, 0.05, 0.11, 0.5, 0.95, 1.0, 1.4, 3.0, 8.0, -1.0])
_CARRIERS = st.sampled_from([0, 1, 2, 3, 9, 400])


def _receipt(window: str) -> dict[str, str]:
    approved_on, expires_on = _WINDOWS[window]
    return {
        "reason": "A reviewed column in the generated comparison.",
        "approved_by": "María Juaristi",
        "adjudication": "microcosm#2088 oracle test",
        "approved_on": approved_on,
        "expires_on": expires_on,
    }


@st.composite
def _comparisons(draw):
    reference_columns = draw(
        st.lists(st.sampled_from(_COLUMNS), min_size=1, max_size=8, unique=True)
    )
    reference_totals = {column: draw(_TOTALS) for column in reference_columns}
    candidate_totals: dict[str, float] = {}
    for column, total in reference_totals.items():
        factor = draw(_FACTORS)
        if factor is not None:
            candidate_totals[column] = total * factor
    for column in draw(st.lists(st.sampled_from(_COLUMNS), max_size=3, unique=True)):
        candidate_totals.setdefault(column, draw(_TOTALS))
    reference_carriers = draw(
        st.none()
        | st.fixed_dictionaries({column: _CARRIERS for column in reference_columns})
    )
    candidate_carriers = draw(
        st.none()
        | st.fixed_dictionaries({column: _CARRIERS for column in candidate_totals})
    )
    excluded = draw(st.lists(st.sampled_from(_COLUMNS), max_size=4, unique=True))
    exclusions = {
        column: _receipt(draw(st.sampled_from(sorted(_WINDOWS)))) for column in excluded
    }
    since_baseline = None
    if draw(st.booleans()):
        chained = draw(st.lists(st.sampled_from(_COLUMNS), max_size=5, unique=True))
        left_columns = [column for column in _COLUMNS if column not in chained][
            : draw(st.integers(0, 2))
        ]
        since_baseline = {
            "baseline": "microcosm-uk-2024-25-national@originbuild",
            "ratios": {
                column: draw(st.sampled_from([0.0, 0.5, 1.0, 1.7]))
                for column in chained
            },
            "left": {
                column: {
                    "reason": draw(
                        st.sampled_from(["absent", "zero_reference_total", "thin"])
                    ),
                    "last_ratio": 1.2,
                    "last_build": "microcosm-uk-2024-25-national@earlierbuild",
                }
                for column in left_columns
            },
        }
    policy = {
        "relative_tolerance": draw(st.sampled_from([0.0, 0.1, 0.5, 1.0, 5.998])),
        "minimum_reference_total": draw(st.sampled_from([0.0, 1.0, 50.0])),
        "maximum_relative_drop": draw(st.sampled_from([0.0, 0.5, 0.9, 1.0])),
        "reviewed_exclusions": exclusions,
    }
    return {
        "reference_totals": reference_totals,
        "reference_carriers": reference_carriers,
        "candidate_totals": candidate_totals,
        "candidate_carriers": candidate_carriers,
        "policy": policy,
        "since_baseline": since_baseline,
    }


def _outcome(gate, comparison):
    reference = UKInputMassReference(
        totals=comparison["reference_totals"],
        filename="microcosm_uk_2024_25.h5",
        revision=_BUILD,
        sha256="9" * 64,
        vintage="2024_25",
        label=_LABEL,
        carriers=comparison["reference_carriers"],
        since_baseline=comparison["since_baseline"],
    )
    try:
        result = gate(
            comparison["candidate_totals"],
            reference,
            descriptor=UK_CURRENT_BUILD_REFERENCE.descriptor_for(reference),
            policy=UKInputMassParityPolicy(**comparison["policy"]),
            now=_NOW,
            candidate_carriers=comparison["candidate_carriers"],
        )
    except (TypeError, ValueError) as error:
        return ("refused", type(error).__name__, str(error))
    return (
        result.name,
        result.passed,
        result.failures,
        list(result.details),
        result.details,
    )


_THIN_REFERENCE_DROP = {
    # A drop on a column one or two source households carry in the
    # reference: not judged (microcosm#1765), and its receipt is dormant.
    "reference_totals": {"employment_income": 10.0, "rare_flag": 4.0},
    "reference_carriers": {"employment_income": 900, "rare_flag": 2},
    "candidate_totals": {"employment_income": 10.0, "rare_flag": 0.0},
    "candidate_carriers": {"employment_income": 950, "rare_flag": 2},
    "policy": {
        "relative_tolerance": 5.998,
        "minimum_reference_total": 0.0,
        "maximum_relative_drop": 0.9,
        "reviewed_exclusions": {"rare_flag": _receipt("in_force")},
    },
    "since_baseline": None,
}

_LINEAGE_IDS_IN_AN_OLDER_REFERENCE = {
    # The 4-5 December case (microcosm#931): a reference resolved before the
    # lineage ids joined the skipped set still totals them, and the
    # candidate does not. Neither side's copy is compared.
    "reference_totals": {"employment_income": 10.0, "household_source_id": 5.0e9},
    "reference_carriers": {"employment_income": 900, "household_source_id": 900},
    "candidate_totals": {"employment_income": 10.5},
    "candidate_carriers": {"employment_income": 950},
    "policy": {
        "relative_tolerance": 5.998,
        "minimum_reference_total": 0.0,
        "maximum_relative_drop": 0.9,
        "reviewed_exclusions": {
            "household_source_id": _receipt("in_force"),
            "gift_aid": _receipt("expired"),
        },
    },
    "since_baseline": {
        "baseline": "microcosm-uk-2024-25-national@originbuild",
        "ratios": {"employment_income": 1.1, "household_source_id": 1.0},
        "left": {},
    },
}


@settings(max_examples=400, deadline=None)
@given(comparison=_comparisons())
@example(comparison=_THIN_REFERENCE_DROP)
@example(comparison=_LINEAGE_IDS_IN_AN_OLDER_REFERENCE)
def test_the_shared_rule_judges_uk_comparisons_as_the_uk_gate_did(
    comparison,
) -> None:
    assert _outcome(uk_input_mass_parity_gate, comparison) == _outcome(
        frozen_uk_input_mass_parity_gate, comparison
    )
