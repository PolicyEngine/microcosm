"""Helpers shared by the UK firm report tools (not a tool itself).

``MixDoubleRules`` and the paths ``CONSUMPTION`` and ``MIX`` were first written
for tier 2 step 2 (PolicyEngine/microcosm#1916). ``_ashe_paybill`` and the path
``BPE`` were first written for step 3 (PolicyEngine/microcosm#1917). All five
are copied from step 3's report tool. Both steps failed and their code is not
here. These lines are kept word for word because later tools borrow them, and
because every saved receipt carries the label "VAT mix test double". The VAT
formula itself came from step 2 as well: see ``firm_vat_liability_formula.py``.
The other names are step 1's own (``report_uk_firm_sut_fit.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_vat_liability_formula import (
    uk_firm_vat_mix_liability,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_sut_fit import (  # noqa: E402
    ATTRIBUTES,
    FIXTURES,
    PAYBILL,
    PROCESSED,
    REPOSITORY_ROOT,
    SUT,
    _table_15_tvd,
)

__all__ = [
    "ATTRIBUTES",
    "BPE",
    "CONSUMPTION",
    "FIXTURES",
    "MIX",
    "PAYBILL",
    "PROCESSED",
    "REPOSITORY_ROOT",
    "SUT",
    "MixDoubleRules",
    "_ashe_paybill",
    "_table_15_tvd",
]

CONSUMPTION = FIXTURES / "firm_supply_use_2024"
MIX = FIXTURES / "firm_vat_composition_2024"
BPE = FIXTURES / "firm_bpe_2025"


class MixDoubleRules:
    """The VAT mix double; the paper formula on a wholly standard-rated table."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        table = firms.copy()
        for column in ("firm_reduced_rated_supplies", "firm_zero_rated_supplies"):
            if column not in table:
                table[column] = 0.0
        return UKFirmRuleOutputs(
            firm_id=table["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=uk_firm_vat_mix_liability(table),
            provenance={"rules": "VAT mix test double"},
        )


def _ashe_paybill() -> float:
    ashe = pd.read_csv(PAYBILL / "ashe_section_annual_pay.csv").set_index("sic_section")
    return float(
        ashe.loc["ALL", "jobs_thousand"]
        * 1000
        * ashe.loc["ALL", "mean_annual_gross_pay_gbp"]
    )
