"""UK firm turnover-first target design (opt-in; tier 2, step 3c).

Under the paper's default the six HMRC net-VAT band totals are the solve's
only value targets, so weighted turnover is whatever band VAT divided by the
liability rule's net rate allows. ``turnover_first`` makes turnover the
value anchor instead: the trader counts, ONS population, sector counts and
employment stay targets, each pinned DBT BPE block's registered turnover is a
target (step 3b's rows, at ``bpe_block_turnover_importance``), and the six
net-VAT band rows stay in the system at loss weight 0. They keep their names,
targets and pre- and post-solve estimates in ``target_diagnostics`` and are
reported as checks, but pull nothing, so the weights do not depend on the
VAT rule. No VAT figure is scored.

It needs the step-3 BPE tail and the block turnover targets, and it cannot be
combined with the sector VAT targets (the weights would depend on the rule
again) or with ``vat_bands_exclude_o`` (the check rows are reported on both
O bases, so a placement rule has no role). The draws, the rules and every
other importance are unchanged; status "assumed".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_vat_target_spec import (
    uk_firm_o_out_band_targets,
)

__all__ = [
    "UK_FIRM_TURNOVER_FIRST_STATUS",
    "UK_FIRM_TURNOVER_FIRST_UNPINNED_SECTIONS",
    "check_uk_firm_turnover_first",
    "uk_firm_turnover_first_record",
]

UK_FIRM_TURNOVER_FIRST_STATUS = "assumed"
#: Sections with no BPE block target: no value anchor under turnover-first.
UK_FIRM_TURNOVER_FIRST_UNPINNED_SECTIONS = ("A", "K", "P", "Q", "R", "S")

_VAT_BAND_PREFIX = "hmrc_vat_liability/"
_BLOCK_PREFIX = "dbt_bpe_turnover/"


def check_uk_firm_turnover_first(
    *,
    bpe_section_tail: Any,
    bpe_block_turnover_targets: bool,
    calibrate_vat_liability_sector: bool,
    vat_bands_exclude_o: Any,
) -> None:
    """Raise if ``turnover_first`` is paired with a setting it cannot take."""

    if bpe_section_tail is None:
        raise ValueError("turnover_first needs bpe_section_tail.")
    if not bpe_block_turnover_targets:
        raise ValueError("turnover_first needs bpe_block_turnover_targets.")
    if calibrate_vat_liability_sector:
        raise ValueError(
            "turnover_first cannot be combined with calibrate_vat_liability_sector."
        )
    if vat_bands_exclude_o is not None:
        raise ValueError("turnover_first cannot be combined with vat_bands_exclude_o.")


def _group_weights(names: pd.Series, loss_weights: np.ndarray) -> dict[str, Any]:
    groups: dict[str, list[float]] = {}
    for name, weight in zip(names, loss_weights, strict=True):
        groups.setdefault(str(name).split("/", 1)[0], []).append(float(weight))
    return {
        group: values[0] if len(set(values)) == 1 else sorted(set(values))
        for group, values in groups.items()
    }


def uk_firm_turnover_first_record(
    diagnostics: pd.DataFrame,
    loss_weights: np.ndarray,
    firms: pd.DataFrame,
    sections: np.ndarray,
    o_liability_m: float,
) -> dict[str, Any]:
    """The ``uk_firm_turnover_first`` receipt record.

    ``diagnostics`` is the build's ``target_diagnostics`` (targets and
    estimates in £k), ``loss_weights`` the solver's per-row loss weights,
    ``firms`` the solved rows and ``sections`` their SIC sections.
    ``o_liability_m`` is section O's HMRC net-VAT liability, £m. A build has
    one rule, so the VAT check rows are under the build's own rule only.
    """

    names = diagnostics["target_name"]
    bands = diagnostics[names.str.startswith(_VAT_BAND_PREFIX)]
    o_in = {
        name[len(_VAT_BAND_PREFIX) :]: float(target) / 1000.0
        for name, target in zip(bands["target_name"], bands["target"], strict=True)
    }
    o_out = uk_firm_o_out_band_targets(o_in, o_liability_m, "top_band")
    check_rows = {
        band: {
            "target_o_in_gbp_million": o_in[band],
            "target_o_out_gbp_million": float(o_out[band]),
            "pre_solve_gbp_million": float(pre) / 1000.0,
            "post_solve_gbp_million": float(post) / 1000.0,
        }
        for band, pre, post in zip(
            o_in, bands["initial_estimate"], bands["estimate"], strict=True
        )
    }
    blocks = diagnostics[names.str.startswith(_BLOCK_PREFIX)]
    block_rows = {
        name[len(_BLOCK_PREFIX) :]: {
            "target_gbp_million": float(target) / 1000.0,
            "pre_solve_gbp_million": float(pre) / 1000.0,
            "post_solve_gbp_million": float(post) / 1000.0,
        }
        for name, target, pre, post in zip(
            blocks["target_name"],
            blocks["target"],
            blocks["initial_estimate"],
            blocks["estimate"],
            strict=True,
        )
    }
    turnover_k = firms["annual_turnover_k"].to_numpy(np.float64)
    weight = firms["firm_weight"].to_numpy(np.float64)
    base = firms["base_weight"].to_numpy(np.float64)
    unpinned = {}
    for section in UK_FIRM_TURNOVER_FIRST_UNPINNED_SECTIONS:
        rows = sections == section
        unpinned[section] = {
            "pre_solve_gbp_million": float(np.dot(base[rows], turnover_k[rows]))
            / 1000.0,
            "post_solve_gbp_million": float(np.dot(weight[rows], turnover_k[rows]))
            / 1000.0,
        }
    return {
        "design": "turnover_first",
        "status": UK_FIRM_TURNOVER_FIRST_STATUS,
        "target_loss_weights": _group_weights(names, loss_weights),
        "vat_check_rows": check_rows,
        "o_liability_gbp_million": float(o_liability_m),
        "block_turnover": block_rows,
        "unpinned_section_turnover": unpinned,
        "note": (
            "The VAT band rows are checks at loss weight 0. The overall and "
            "vat_liability_band scores average in unfitted rows and are not "
            "comparable with other designs."
        ),
    }
