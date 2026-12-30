"""State EITC benchmark coverage in the release registry."""

from microcosm.build.us_runtime.reform_validation import (
    federal_eitc_state_level_specs,
    reform_validation_payload,
)
from microcosm.build.us_runtime.source_coverage import hard_target_package_aliases


def test_state_eitc_sample_tracks_calibration_vintage():
    assert "soi-historic-table-2-state-eitc-2023" in hard_target_package_aliases()
    levels = federal_eitc_state_level_specs()
    assert len(levels) == 18
    targets = {}
    for level in levels:
        state = level.state.lower()
        name = f"irs_soi.ty2023.historic_table_2.state_eitc.{state}.{state}.eitc_amount"
        targets[name] = 1.0
    payload = reform_validation_payload(
        (), period=2024, baseline_levels=levels, in_sample_targets=targets
    )
    assert len(payload["reforms"]) == 18
    for row in payload["reforms"]:
        assert row["in_sample"] is True
        assert "SOI TY2023 Historic Table 2" in row["description"]
        assert "vintage" in row["description"]
        assert row["jct"]["window"] == "TY2024"
    assert payload["out_of_sample_simulated"] is True


def test_state_eitc_sample_requires_matching_state_amount():
    levels = federal_eitc_state_level_specs()
    prefix = "irs_soi.ty2022.historic_table_2.state_eitc"
    payload = reform_validation_payload(
        (),
        period=2024,
        baseline_levels=levels,
        in_sample_targets={
            f"{prefix}.ny.ny.eitc_amount@2024": 1.0,
            f"{prefix}.nj.nj.eitc_amount@2023": 1.0,
            f"{prefix}.il.il.eitc_claims": 1.0,
            f"{prefix}.mi.mi.eitc_one_child_amount": 1.0,
            "irs_soi.ty2022.table_2_5.total_earned_income_credit_amount": 1.0,
        },
    )
    matched = [row for row in payload["reforms"] if row["in_sample"]]
    assert [row["id"] for row in matched] == ["fed_eitc_ny"]
    assert "SOI TY2022 Historic Table 2" in matched[0]["description"]
    assert payload["out_of_sample_simulated"] is False
