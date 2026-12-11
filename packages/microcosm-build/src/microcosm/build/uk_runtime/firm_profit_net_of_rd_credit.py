"""UK firm trading profit net of the R&D credit: tier 2 step T10p (opt-in).

Opt-in (``build_uk_firm_dataset(profit_net_of_rd_credit=True)``, CLI
``--profit-net-of-rd-credit``), status ``assumed``.

``firm_profit.py`` turns HMRC's corporation tax liability (Tables 9A/9B) into a
profit and leaves R&D out. HMRC's liability is tax *before* the R&D expenditure
credit is set off (Company Tax Return box 525; the credit is box 530), but the
credit is itself taxable income, so the liability includes the tax on it. The
imputed profit therefore already contains the credit. policyengine-uk adds the
credit to trading profit again, so tax before the credit came out above HMRC's
total. This step takes the credit off.

**The rule.** On rows of legal status 1 with qualifying R&D above 0::

    profit = max(profit - 0.20 * firm_qualifying_rd_expenditure, 0)

0.20 is the merged scheme's rate (``RDEC_RATE`` in ``firm_tax_doubles.py``).
Every other row is unchanged. There is no fitted number, scaling or draw. Where
the credit is larger than the profit, trading profit is 0 and the credit is
still taxed, so the total sits a little above HMRC's: stated, not corrected
(the build has no losses).

It is post hoc: the corporation tax miss and both possible repairs were seen on
trial tables first; HMRC's text, not the result, chose between them.

The like-for-like figure against HMRC's liability is
``corporation_tax_before_credits``. ``uk_firm_tax_totals`` still sets tax after
the credit against it, which is not like for like.

**Record fields** (``uk_firm_profit_net_of_rd_credit``): the label and rate;
``rows_changed``/``firms_changed`` (weighted); weighted profit before and after
(``weighted_profit_before_gbp``, ``weighted_profit_after_gbp``); where the floor
binds, ``floored_rows``, ``floored_firms`` and ``floored_credit_gbp`` (all
weighted but the first). The build adds tax before and after the credit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_tax_doubles import (
    RDEC_RATE,
    uk_firm_tax_doubles,
)

UK_FIRM_PROFIT_NET_STATUS = "assumed"
UK_FIRM_PROFIT_NET_LABEL = (
    "post hoc: the corporation tax miss and both possible repairs were seen on "
    "trial tables first; HMRC's text, not the result, chose between them"
)
UK_FIRM_PROFIT_NET_NOTE = (
    "uk_firm_profit's bands describe the profit before this step; its "
    "weighted_profit_gbp is after it."
)
UK_FIRM_PROFIT_NET_COMPANY_STATUS = 1


def uk_firm_profit_net_of_rd_credit(
    firms: pd.DataFrame, *, weight_column: str = "firm_weight"
) -> tuple[np.ndarray, dict[str, Any]]:
    """New trading profit per row (float64, GBP) and the record. Pure."""

    profit = firms["firm_taxable_trading_profit"].to_numpy(np.float64)
    spend = firms["firm_qualifying_rd_expenditure"].to_numpy(np.float64)
    status = firms["ons_legal_status"].to_numpy().astype(np.int64)
    weight = firms[weight_column].to_numpy(np.float64)
    for name, values in (("trading profit", profit), ("R&D", spend)):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"UK firm {name} must be finite and non-negative.")
    claims = spend > 0
    if np.any(claims & (status != UK_FIRM_PROFIT_NET_COMPANY_STATUS)):
        raise ValueError("R&D on a row outside ONS legal status 1.")
    credit = RDEC_RATE * spend
    net = np.where(claims, np.maximum(profit - credit, 0.0), profit)
    changed = net != profit
    floored = claims & (credit > profit)
    return net, {
        "status": UK_FIRM_PROFIT_NET_STATUS,
        "label": UK_FIRM_PROFIT_NET_LABEL,
        "note": UK_FIRM_PROFIT_NET_NOTE,
        "rate": float(RDEC_RATE),
        "claimant_rows": int(claims.sum()),
        "rows_changed": int(changed.sum()),
        "firms_changed": float(weight[changed].sum()),
        "weighted_profit_before_gbp": float(np.dot(weight, profit)),
        "weighted_profit_after_gbp": float(np.dot(weight, net)),
        "floored_rows": int(floored.sum()),
        "floored_firms": float(weight[floored].sum()),
        "floored_credit_gbp": float(np.dot(weight[floored], credit[floored])),
    }


def uk_firm_profit_net_tax_record(
    table: pd.DataFrame, hmrc_liability_gbp: float
) -> dict[str, Any]:
    """Tax before and after the R&D credit on the written table, against HMRC's
    liability (Tables 9A/9B). Only the first is like for like."""

    taxes = uk_firm_tax_doubles(table)
    weight = table["firm_weight"].to_numpy(np.float64)
    before = float(
        np.dot(weight, taxes["corporation_tax_before_credits"].astype(np.float64))
    )
    after = float(np.dot(weight, taxes["corporation_tax"].astype(np.float64)))
    return {
        "hmrc_liability_gbp": float(hmrc_liability_gbp),
        "tax_before_credit_gbp": before,
        "tax_before_credit_over_hmrc": before / hmrc_liability_gbp,
        "tax_after_credit_gbp": after,
        "tax_after_credit_over_hmrc": after / hmrc_liability_gbp,
        "like_for_like": "tax_before_credit_over_hmrc",
    }
