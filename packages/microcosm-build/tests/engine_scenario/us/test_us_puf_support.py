"""Tests split from packages/microcosm-build/tests/test_us_puf_support.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_puf_support import *


@pytest.mark.parametrize("period", ["2024-01", "2024-12"])
def test_policyengine_broadcasts_annual_reported_enrollment_to_each_month(
    period: str,
) -> None:
    try:
        from policyengine_us import CountryTaxBenefitSystem, Simulation
    except ImportError:
        pytest.skip("requires the policyengine-us [us] extra")

    derived = derive_us_cps_carried_inputs(_raw_asec_predictor_frame())
    spm_flags = derived.table("spm_unit").set_index("spm_unit_id")
    person_flags = derived.table("person").set_index("person_id")
    variables = CountryTaxBenefitSystem().variables
    expected_entities = {
        "receives_tanf": "spm_unit",
        "receives_snap": "spm_unit",
        "receives_wic": "person",
    }
    for name, entity in expected_entities.items():
        variable = variables[name]
        assert variable.is_input_variable()
        assert variable.entity.key == entity
        assert variable.value_type is bool
        assert str(variable.definition_period).lower() == "month"

    situation = {
        "people": {
            f"person_{person_id}": {
                "age": {"2024": int(person_flags.loc[person_id, "age"])},
                "receives_wic": {
                    "2024": bool(person_flags.loc[person_id, "receives_wic"])
                },
            }
            for person_id in person_flags.index
        },
        "spm_units": {
            "unit_100": {
                "members": ["person_1", "person_2"],
                "receives_tanf": {"2024": bool(spm_flags.loc[100, "receives_tanf"])},
                "receives_snap": {"2024": bool(spm_flags.loc[100, "receives_snap"])},
            },
            "unit_200": {
                "members": ["person_3"],
                "receives_tanf": {"2024": bool(spm_flags.loc[200, "receives_tanf"])},
                "receives_snap": {"2024": bool(spm_flags.loc[200, "receives_snap"])},
            },
        },
        "households": {
            "household": {
                "members": ["person_1", "person_2", "person_3"],
                "state_code": {"2024": "CA"},
            }
        },
    }
    simulation = Simulation(situation=situation)

    np.testing.assert_array_equal(
        simulation.calculate("receives_tanf", period),
        spm_flags["receives_tanf"].to_numpy(dtype=bool),
    )
    np.testing.assert_array_equal(
        simulation.calculate("receives_snap", period),
        spm_flags["receives_snap"].to_numpy(dtype=bool),
    )
    np.testing.assert_array_equal(
        simulation.calculate("receives_wic", period),
        person_flags["receives_wic"].to_numpy(dtype=bool),
    )


def test_policyengine_chip_reporter_is_not_disqualified_by_medicaid_at_interview() -> (
    None
):
    """Microcosm #1412 end-to-end: a CHIP-only reporter (NOW_PCHIP=1, NOW_CAID=2,
    NOW_MCAID=1) must not get has_medicaid_health_coverage_at_interview=True and
    be disqualified from CHIP in policyengine-us."""
    try:
        from policyengine_us import Simulation
    except ImportError:
        pytest.skip("requires the policyengine-us [us] extra")

    # Two identical NJ parent+child households at $50,000 wages (~250% FPL):
    # - Household 1 child reports CHIP at interview (NOW_PCHIP=1, NOW_CAID=2, NOW_MCAID=1)
    # - Household 2 child reports Medicaid at interview (NOW_CAID=1, NOW_PCHIP=2, NOW_MCAID=1)
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_household_id": np.asarray([1, 1, 2, 2], dtype="int64"),
            "person_tax_unit_id": np.asarray([10, 10, 20, 20], dtype="int64"),
            "person_spm_unit_id": np.asarray([100, 100, 200, 200], dtype="int64"),
            "person_family_id": np.asarray([1000, 1000, 2000, 2000], dtype="int64"),
            "person_marital_unit_id": np.asarray(
                [10000, 10001, 20000, 20001], dtype="int64"
            ),
            "A_AGE": [35, 8, 35, 8],
            "A_SEX": [2, 1, 2, 1],
            "WSAL_VAL": [50_000.0, 0.0, 50_000.0, 0.0],
            "OI_VAL": [0.0, 0.0, 0.0, 0.0],
            "OI_OFF": [0, 0, 0, 0],
            "NOW_CAID": [2, 2, 2, 1],
            "NOW_PCHIP": [2, 1, 2, 2],
            "NOW_OTHMT": [2, 2, 2, 2],
            "NOW_MCAID": [2, 1, 2, 1],
            "NOW_GRP": [2, 2, 2, 2],
            "NOW_MRK": [2, 2, 2, 2],
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2], dtype="int64"),
                    "state_fips": np.asarray([34, 34], dtype="int64"),
                }
            ),
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": np.asarray([10, 20], dtype="int64")}
            ),
            "spm_unit": pd.DataFrame(
                {"spm_unit_id": np.asarray([100, 200], dtype="int64")}
            ),
            "family": pd.DataFrame(
                {"family_id": np.asarray([1000, 2000], dtype="int64")}
            ),
            "marital_unit": pd.DataFrame(
                {
                    "marital_unit_id": np.asarray(
                        [10000, 10001, 20000, 20001], dtype="int64"
                    )
                }
            ),
        },
        US_SCHEMA,
        {"household": Weights(np.asarray([1.0, 1.0]), WeightKind.DESIGN)},
    )

    derived = derive_us_cps_carried_inputs(frame).table("person").set_index("person_id")

    def _simulate_child(parent_id: int, child_id: int) -> tuple[bool, float]:
        situation = {
            "people": {
                "parent": {
                    "age": {"2024": int(derived.loc[parent_id, "age"])},
                    "employment_income_before_lsr": {
                        "2024": float(
                            derived.loc[parent_id, "employment_income_before_lsr"]
                        )
                    },
                    "has_medicaid_health_coverage_at_interview": {
                        "2024": bool(
                            derived.loc[
                                parent_id, "has_medicaid_health_coverage_at_interview"
                            ]
                        )
                    },
                    "has_other_means_tested_health_coverage_at_interview": {
                        "2024": bool(
                            derived.loc[
                                parent_id,
                                "has_other_means_tested_health_coverage_at_interview",
                            ]
                        )
                    },
                },
                "child": {
                    "age": {"2024": int(derived.loc[child_id, "age"])},
                    "has_medicaid_health_coverage_at_interview": {
                        "2024": bool(
                            derived.loc[
                                child_id, "has_medicaid_health_coverage_at_interview"
                            ]
                        )
                    },
                    "has_other_means_tested_health_coverage_at_interview": {
                        "2024": bool(
                            derived.loc[
                                child_id,
                                "has_other_means_tested_health_coverage_at_interview",
                            ]
                        )
                    },
                },
            },
            "families": {"family": {"members": ["parent", "child"]}},
            "marital_units": {
                "parent_mu": {"members": ["parent"]},
                "child_mu": {"members": ["child"]},
            },
            "tax_units": {"tax_unit": {"members": ["parent", "child"]}},
            "spm_units": {"spm_unit": {"members": ["parent", "child"]}},
            "households": {
                "household": {
                    "members": ["parent", "child"],
                    "state_code": {"2024": "NJ"},
                }
            },
        }
        sim = Simulation(situation=situation)
        eligible = bool(sim.calculate("is_chip_eligible", "2024")[1])
        chip_benefit = float(sim.calculate("chip", "2024")[1])
        return eligible, chip_benefit

    chip_reporter_eligible, chip_reporter_benefit = _simulate_child(1, 2)
    medicaid_reporter_eligible, medicaid_reporter_benefit = _simulate_child(3, 4)

    assert chip_reporter_eligible is True
    assert chip_reporter_benefit > 0.0
    assert medicaid_reporter_eligible is False
    assert medicaid_reporter_benefit == 0.0
    assert bool(derived.loc[2, "has_medicaid_health_coverage_at_interview"]) is False
    assert bool(derived.loc[4, "has_medicaid_health_coverage_at_interview"]) is True
