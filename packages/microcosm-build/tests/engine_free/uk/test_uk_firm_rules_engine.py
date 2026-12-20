"""The build evaluates its VAT rules through FirmRulesEngine, as the array seam does."""

from __future__ import annotations

import numpy as np
import pandas as pd

import microcosm.build.uk_runtime.firm_generation as firm_generation
from microcosm.build.firms import FirmRulesEngine
from microcosm.build.uk_runtime.firm_generation import (
    evaluate_vat_liability_if_registered_k,
)
from microcosm.build.uk_runtime.firm_rules import (
    LegacyVATEvaluatorRules,
    align_rule_outputs,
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


def _firms(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "firm_id": rng.permutation(np.arange(1, n + 1)),
            "sic_code": rng.integers(1, 99, n),
            "annual_turnover_k": rng.lognormal(5.0, 1.5, n),
            "annual_input_k": rng.lognormal(4.5, 1.5, n),
            "employment": rng.integers(1, 50, n).astype(float),
        }
    )


def test_the_build_route_matches_the_array_seam_bit_for_bit() -> None:
    firms = _firms()
    rules = LegacyVATEvaluatorRules(_Evaluator())
    vintage = "2024-25"
    outputs = rules.evaluate(
        build_candidate_rules_table(firms), period=rule_period_for_vintage(vintage)
    )
    expected = align_rule_outputs(outputs, firms["firm_id"].to_numpy(np.int64)) / 1000.0

    got = evaluate_vat_liability_if_registered_k(rules, firms, vintage)
    assert got.dtype == expected.dtype == np.float64
    assert got.tobytes() == expected.tobytes()


def test_the_build_evaluates_its_rules_once_through_the_engine(monkeypatch) -> None:
    calls: list[tuple] = []

    class Spy(FirmRulesEngine):
        def materialize(self, bundle, variables, period):
            calls.append((bundle.schema.is_root, tuple(variables), period))
            return super().materialize(bundle, variables, period)

    monkeypatch.setattr(firm_generation, "FirmRulesEngine", Spy)
    evaluate_vat_liability_if_registered_k(
        LegacyVATEvaluatorRules(_Evaluator()), _firms(), "2024-25"
    )
    assert calls == [(True, ("vat_liability_if_registered",), 2024)]
