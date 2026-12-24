"""Engine-backed contract tests for the ACA PR A2/A3 wiring of PolicyEngine-US."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
from microcosm.build.us_runtime import US_SOURCE_MANIFEST
from microcosm.build.us_runtime.aca_take_up import (
    US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS,
    us_aca_source_operation_handlers,
)


def _single_adult_situation(
    *,
    employment_income: float,
    takes_up_aca: bool,
    takes_up_unsub: bool,
    benchmark_ratio: float,
    e1_values: dict[str, float],
) -> dict[str, object]:
    return {
        "people": {
            "adult": {
                "age": {"2024": 40},
                "employment_income": {"2024": employment_income},
                "is_tax_unit_head": {"2024": True},
                "has_esi": {"2024": False},
            }
        },
        "tax_units": {
            "tax_unit": {
                "members": ["adult"],
                "takes_up_aca_if_eligible": {"2024": takes_up_aca},
                "takes_up_unsubsidized_aca_marketplace": {"2024": takes_up_unsub},
                "selected_marketplace_plan_benchmark_ratio": {"2024": benchmark_ratio},
                **{col: {"2024": float(val)} for col, val in e1_values.items()},
            }
        },
        "families": {"family": {"members": ["adult"]}},
        "spm_units": {"spm_unit": {"members": ["adult"]}},
        "marital_units": {"marital_unit": {"members": ["adult"]}},
        "households": {
            "household": {
                "members": ["adult"],
                "state_code": {"2024": "FL"},
            }
        },
    }


def test_option_e1_and_unsubsidized_outputs_round_trip_through_policyengine_us() -> (
    None
):
    """Run aca_marketplace_inputs and verify 2024 baseline identity and PR A2
    unsubsidized enrollment directly against the installed policyengine-us."""
    from policyengine_us import Simulation

    # 1. Measure statutory 2024 ACA inputs directly from PolicyEngine-US for
    #    four single-adult FL tax units:
    #    - 10 & 20: $30k (~200% FPL, positive ACA PTC -> on-domain)
    #    - 30 & 40: $300k (~2000% FPL, $0 ACA PTC -> off-domain unsub-eligible)
    incomes = {10: 30_000.0, 20: 30_000.0, 30: 300_000.0, 40: 300_000.0}
    pe_rows: list[dict[str, object]] = []
    for uid, income in incomes.items():
        base_sim = Simulation(
            situation={
                "people": {
                    "adult": {
                        "age": {"2024": 40},
                        "employment_income": {"2024": income},
                        "is_tax_unit_head": {"2024": True},
                        "has_esi": {"2024": False},
                    }
                },
                "tax_units": {"tax_unit": {"members": ["adult"]}},
                "families": {"family": {"members": ["adult"]}},
                "spm_units": {"spm_unit": {"members": ["adult"]}},
                "marital_units": {"marital_unit": {"members": ["adult"]}},
                "households": {
                    "household": {
                        "members": ["adult"],
                        "state_code": {"2024": "FL"},
                    }
                },
            }
        )
        ptc_bfg = float(base_sim.calculate("aca_ptc_before_filing_gate", 2024)[0])
        is_ptc_elig = bool(base_sim.calculate("is_aca_ptc_eligible", 2024)[0]) and (
            ptc_bfg > 0.0
        )
        is_mkt_enrollee = bool(
            base_sim.calculate("is_aca_marketplace_enrollee", 2024)[0]
        )
        slcsp = float(base_sim.calculate("aca_ptc_slcsp", 2024)[0])
        pe_rows.append(
            {
                "tax_unit_id": uid,
                "state_fips": "12",
                "tax_unit_weight": 1.0 if is_ptc_elig else 0.0,
                "household_weight": 1.0,
                "aca_unsubsidized_person_weight": (
                    1.0 if (is_mkt_enrollee and not is_ptc_elig) else 0.0
                ),
                "stable_tax_unit_draw": {10: 0.10, 20: 0.90, 30: 0.15, 40: 0.85}[uid],
                "aca_magi_fraction": float(
                    base_sim.calculate("aca_magi_fraction", 2024)[0]
                ),
                "aca_magi": float(base_sim.calculate("aca_magi", 2024)[0]),
                "aca_fpg": float(base_sim.calculate("aca_fpg", 2024)[0]),
                "aca_take_up_rate": 0.0,
                "aca_unsubsidized_take_up_rate": 0.0,
                "is_aca_ptc_eligible": is_ptc_elig,
                "is_aca_unsubsidized_eligible": is_mkt_enrollee and not is_ptc_elig,
                "health_insurance_premiums_without_medicare_part_b": 0.0,
                "assigned_aca_ptc": ptc_bfg,
                "weighted_assigned_aca_ptc": ptc_bfg,
                "slcsp": slcsp,
                "aca_ptc_slcsp": slcsp,
            }
        )

    tax_units = pd.DataFrame(pe_rows)
    assert tax_units.set_index("tax_unit_id")["is_aca_ptc_eligible"].to_dict() == {
        10: True,
        20: True,
        30: False,
        40: False,
    }
    assert tax_units.set_index("tax_unit_id")[
        "is_aca_unsubsidized_eligible"
    ].to_dict() == {10: False, 20: False, 30: True, 40: True}

    people = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "tax_unit_id": [10, 20, 30, 40],
            "has_marketplace_health_coverage_at_interview": [True, False, True, False],
            "reported_has_subsidized_marketplace_health_coverage_at_interview": [
                True,
                False,
                False,
                False,
            ],
            "reported_has_unsubsidized_marketplace_health_coverage_at_interview": [
                False,
                False,
                True,
                False,
            ],
        }
    )

    stage = US_SOURCE_MANIFEST.stage_map()["aca_marketplace_inputs"]
    result = run_source_stage(
        stage,
        tables={
            "cps_person": people,
            "tax_unit": tax_units,
            "cms_aca_aptc_recipients_by_state": pd.DataFrame(
                {"state_fips": ["12"], "target": [1.0]}
            ),
            "cms_aca_unsubsidized_consumers_by_state": pd.DataFrame(
                {"state_fips": ["12"], "target": [1.0]}
            ),
        },
        operation_handlers=us_aca_source_operation_handlers(),
        config=SourceRuntimeConfig(seed=42, target_year=2024),
        stop_after="support_clip",
    ).set_index("tax_unit_id")

    # 2. Evaluate every tax unit in PolicyEngine-US with price response ENABLED.
    price_response_reform = {
        "gov.simulation.aca_take_up_price_response.enabled": {
            "2024-01-01.2100-12-31": True
        }
    }
    for uid, income in incomes.items():
        row = result.loc[uid]
        e1_values = {
            col: float(row[col]) for col in US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS
        }
        sim = Simulation(
            situation=_single_adult_situation(
                employment_income=income,
                takes_up_aca=bool(row["takes_up_aca_if_eligible"]),
                takes_up_unsub=bool(row["takes_up_unsubsidized_aca_marketplace"]),
                benchmark_ratio=float(row["selected_marketplace_plan_benchmark_ratio"]),
                e1_values=e1_values,
            ),
            reform=price_response_reform,
        )
        eff_take_up = bool(sim.calculate("effective_takes_up_aca", 2024)[0])
        enrolled = bool(sim.calculate("enrolls_in_aca_marketplace", 2024)[0])
        assigned_ptc = float(sim.calculate("assigned_aca_ptc", 2024)[0])

        # Exact 2024 baseline identity with price response enabled.
        assert eff_take_up is bool(row["takes_up_aca_if_eligible"]), uid

        if uid == 10:
            # On-domain APTC taker.
            assert eff_take_up is True
            assert enrolled is True
            assert assigned_ptc > 0.0
        elif uid == 20:
            # On-domain APTC non-taker.
            assert eff_take_up is False
            assert enrolled is False
            assert assigned_ptc == 0.0
            assert float(row["selected_marketplace_plan_benchmark_ratio"]) == 1.0
        elif uid == 30:
            # Off-domain unsubsidized buyer: enrolls with $0 PTC and neutral ratio 1.0!
            assert bool(row["takes_up_unsubsidized_aca_marketplace"]) is True
            assert eff_take_up is True
            assert enrolled is True
            assert assigned_ptc == 0.0
            assert float(
                row["selected_marketplace_plan_benchmark_ratio"]
            ) == pytest.approx(1.0)
        else:
            # Off-domain non-buyer: does NOT enroll in 2024 and keeps neutral ratio 1.0.
            assert bool(row["takes_up_unsubsidized_aca_marketplace"]) is False
            assert eff_take_up is False
            assert enrolled is False
            assert assigned_ptc == 0.0
            assert float(
                row["selected_marketplace_plan_benchmark_ratio"]
            ) == pytest.approx(1.0)
            assert np.isfinite(row["aca_take_up_draw"])
