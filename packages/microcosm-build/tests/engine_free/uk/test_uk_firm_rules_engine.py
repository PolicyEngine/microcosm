"""The UK VAT rules through FirmRulesEngine equal the build's array seam (#2090, B1)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.build.firms import FirmRulesEngine
from microcosm.build.uk_runtime.firm_frame import UK_FIRM_ENTITY, uk_firm_frame
from microcosm.build.uk_runtime.firm_generation import (
    evaluate_vat_liability_if_registered_k,
)
from microcosm.build.uk_runtime.firm_rules import (
    LEGACY_VAT_EVALUATOR_INPUT_COLUMNS,
    UK_FIRM_VAT_OUTPUT,
    LegacyVATEvaluatorRules,
    rule_period_for_vintage,
)
from microcosm.build.uk_runtime.firm_table import build_candidate_rules_table


class _Evaluator:
    """VAT double: 20% of turnover less inputs, in thousands of pounds."""

    def net_liability_k(
        self, *, turnover_k, input_cost_k, vat_registered, data_vintage
    ):
        del data_vintage
        return np.where(vat_registered, 0.2 * (turnover_k - input_cost_k), 0.0)


def test_materialize_matches_the_array_seam_bit_for_bit() -> None:
    rng = np.random.default_rng(7)
    n = 200
    firms = pd.DataFrame(
        {
            "firm_id": rng.permutation(np.arange(1, n + 1)),
            "sic_code": rng.integers(1, 99, n),
            "annual_turnover_k": rng.lognormal(5.0, 1.5, n),
            "annual_input_k": rng.lognormal(4.5, 1.5, n),
            "employment": rng.integers(1, 50, n).astype(float),
        }
    )
    rules = LegacyVATEvaluatorRules(_Evaluator())
    vintage = "2024-25"
    expected_k = evaluate_vat_liability_if_registered_k(rules, firms, vintage)

    candidates = build_candidate_rules_table(firms)
    engine = FirmRulesEngine(
        rules=rules,
        country="uk",
        inputs=LEGACY_VAT_EVALUATOR_INPUT_COLUMNS,
        outputs=(UK_FIRM_VAT_OUTPUT,),
    )
    frame = uk_firm_frame(candidates, np.ones(len(candidates)))
    got = engine.materialize(
        frame, [UK_FIRM_VAT_OUTPUT], rule_period_for_vintage(vintage)
    )
    # The frame is in candidate (firm_id) order; the seam returns firms' order.
    by_id = pd.Series(
        got[UK_FIRM_VAT_OUTPUT], index=frame.table(UK_FIRM_ENTITY)["firm_id"].to_numpy()
    )
    got_k = by_id.loc[firms["firm_id"].to_numpy()].to_numpy() / 1000.0
    assert got_k.dtype == expected_k.dtype == np.float64
    assert got_k.tobytes() == expected_k.tobytes()
