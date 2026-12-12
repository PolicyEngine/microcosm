"""SIPP 2023 household balance sheet at MONTHCODE 12: identities and distribution vs SCF 2022.

Every number this writes is Observed from this run. Usage:
  sipp_balance_sheet.py <out_json>

Household = (SSUID, ERESIDENCEID) at MONTHCODE 12; household weight = the
reference person's WPFINWGT (ERELRPE in {1, 2}). TH* recodes are household
values copied to every member, so they are read off the reference person's row.
Dollars: SIPP 2023 reports the stock at 31 December 2022, so 2022 dollars, the
same basis as the SCF 2022 columns scf_load.load() returns.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/maxghenis/reviews/net-worth-components/scripts")

# The SIPP 2023 public-use file the build pins as its asset donor, pu2023.csv
# at revision 21280dca5995e978d706740a8a4b9b7860cfd7b6
# (SIPP_2023_FINANCIAL_ASSET_DONOR_REVISION); the run read a local cached copy.
SIPP = os.environ["SIPP_PU2023_CSV"]
ASSET = [
    "THVAL_BANK",
    "THVAL_STMF",
    "THVAL_BOND",
    "THVAL_RENT",
    "THVAL_RE",
    "THVAL_OTH",
    "THVAL_RET",
    "THVAL_BUS",
    "THVAL_HOME",
    "THVAL_VEH",
    "THVAL_ESAV",
]
SEC = ["THDEBT_HOME", "THDEBT_VEH", "THDEBT_RENT", "THDEBT_RE", "THDEBT_BUS"]
USEC = ["THDEBT_CC", "THDEBT_ED", "THDEBT_OT"]
EQ = {
    "HOME": ("THVAL_HOME", "THDEBT_HOME", "THEQ_HOME"),
    "VEH": ("THVAL_VEH", "THDEBT_VEH", "THEQ_VEH"),
    "RENT": ("THVAL_RENT", "THDEBT_RENT", "THEQ_RENT"),
    "RE": ("THVAL_RE", "THDEBT_RE", "THEQ_RE"),
    "BUS": ("THVAL_BUS", "THDEBT_BUS", "THEQ_BUS"),
}
TOTALS = [
    "THVAL_AST",
    "THDEBT_AST",
    "THNETWORTH",
    "THDEBT_SEC",
    "THDEBT_USEC",
    "THVAL_RMU",
]
PERSON = ["TVAL_BANK", "TVAL_STMF", "TVAL_BOND", "TMED_AMT"]
ID = ["SSUID", "PNUM", "MONTHCODE", "ERESIDENCEID", "ERELRPE", "WPFINWGT"]
TH = sorted(set(ASSET + SEC + USEC + TOTALS + [c for v in EQ.values() for c in v]))
QS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]


def wquantile(x, w, qs):
    o = np.argsort(x, kind="stable")
    xs, ws = x[o], w[o]
    cw = np.cumsum(ws) / ws.sum()
    return [float(xs[min(np.searchsorted(cw, q), len(xs) - 1)]) for q in qs]


def dist(x, w):
    o = np.argsort(x, kind="stable")
    xs, ws = x[o], w[o]
    cw = np.cumsum(ws) / ws.sum()
    tot = float(np.sum(xs * ws))
    return {
        "households_millions": float(w.sum() / 1e6),
        "quantiles": dict(zip([f"p{q * 100:g}" for q in QS], wquantile(x, w, QS))),
        "share_negative": float(np.sum(w * (x < 0)) / w.sum()),
        "share_zero": float(np.sum(w * (x == 0)) / w.sum()),
        "share_above_1m": float(np.sum(w * (x > 1e6)) / w.sum()),
        "share_above_10m": float(np.sum(w * (x > 1e7)) / w.sum()),
        "weighted_mean": float(tot / w.sum()),
        "total_trillions": tot / 1e12,
        "top_1pct": float(np.sum((xs * ws)[cw > 0.99]) / tot),
        "top_10pct": float(np.sum((xs * ws)[cw > 0.90]) / tot),
        "bottom_50pct": float(np.sum((xs * ws)[cw <= 0.5]) / tot),
        "max": float(xs[-1]),
    }


def liquid_vs_nw(liq, nw, w):
    gt = liq > nw
    return {
        "share_liquid_gt_nw": float(np.sum(w * gt) / w.sum()),
        "share_liquid_gt_nw_and_nw_positive": float(
            np.sum(w * (gt & (nw > 0))) / w.sum()
        ),
    }


LIQUID_BINS = [
    (-np.inf, 0.0),
    (0.0, 1e3),
    (1e3, 5e3),
    (5e3, 2e4),
    (2e4, 1e5),
    (1e5, 5e5),
    (5e5, np.inf),
]


def by_liquid_bin(liq, nonliq, owner, w):
    out = {}
    for lo, hi in LIQUID_BINS:
        m = (liq > lo) & (liq <= hi) if np.isfinite(lo) else (liq <= hi)
        key = f"({lo:g}, {hi:g}]"
        if not m.any():
            out[key] = None
            continue
        wm = w[m]
        out[key] = {
            "household_share": float(wm.sum() / w.sum()),
            "nonliquid_p25_p50_p75": wquantile(nonliq[m], wm, [0.25, 0.5, 0.75]),
            "nonliquid_mean": float(np.sum(wm * nonliq[m]) / wm.sum()),
            "share_nonliquid_negative": float(np.sum(wm * (nonliq[m] < 0)) / wm.sum()),
            "homeowner_share": float(np.sum(wm * owner[m]) / wm.sum()),
        }
    return out


def maxdiff(a, b):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    return {"max_abs": float(d.max()), "share_rows_over_1": float(np.mean(d > 1.0))}


def main() -> None:
    out = sys.argv[1]
    cols = ID + TH + PERSON
    # Chunked C-engine read: only the named columns and December rows are kept
    # (the pyarrow engine parsed the whole file and passed the 8 GB cap).
    raw = pd.concat(
        [
            chunk.loc[pd.to_numeric(chunk["MONTHCODE"], errors="coerce") == 12]
            for chunk in pd.read_csv(
                SIPP,
                sep="|",
                usecols=cols,
                engine="c",
                chunksize=100_000,
                low_memory=True,
            )
        ],
        ignore_index=True,
    )
    for c in TH + PERSON + ["WPFINWGT"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["hh"] = raw["SSUID"].astype(str) + ":" + raw["ERESIDENCEID"].astype(str)
    res: dict = {"december_person_rows": int(len(raw))}

    # TH* constant within household?
    nun = raw.groupby("hh")[TH].nunique(dropna=False)
    res["th_columns_not_constant_within_household"] = {
        c: int((nun[c] > 1).sum()) for c in TH if (nun[c] > 1).any()
    }

    ref = raw.loc[raw["ERELRPE"].isin([1, 2])].copy()
    res["households_with_reference_person"] = int(ref["hh"].nunique())
    res["households_total"] = int(raw["hh"].nunique())
    res["households_with_multiple_reference_rows"] = int(
        (ref.groupby("hh").size() > 1).sum()
    )
    ref = ref.drop_duplicates("hh")
    pers = raw.groupby("hh")[PERSON].sum(min_count=1)
    hh = ref.set_index("hh").join(pers, rsuffix="_sum")
    w = hh["WPFINWGT"].to_numpy(float)
    res["missing_th_networth_rows"] = int(hh["THNETWORTH"].isna().sum())
    hh = hh.loc[hh["THNETWORTH"].notna() & (hh["WPFINWGT"] > 0)]
    res["households_checked"] = int(len(hh))
    w = hh["WPFINWGT"].to_numpy(float)
    f = lambda c: hh[c].fillna(0.0).to_numpy(float)  # noqa: E731

    res["identities"] = {
        "networth_eq_ast_minus_debt": maxdiff(
            f("THNETWORTH"), f("THVAL_AST") - f("THDEBT_AST")
        ),
        "ast_eq_sum_11": maxdiff(f("THVAL_AST"), sum(f(c) for c in ASSET)),
        "ast_eq_sum_11_plus_rmu": maxdiff(
            f("THVAL_AST"), sum(f(c) for c in ASSET) + f("THVAL_RMU")
        ),
        "debt_eq_sec_plus_usec": maxdiff(
            f("THDEBT_AST"), f("THDEBT_SEC") + f("THDEBT_USEC")
        ),
        "sec_eq_sum_5": maxdiff(f("THDEBT_SEC"), sum(f(c) for c in SEC)),
        "usec_eq_cc_ed_ot": maxdiff(f("THDEBT_USEC"), sum(f(c) for c in USEC)),
        "usec_eq_cc_ed_ot_plus_med": maxdiff(
            f("THDEBT_USEC"), sum(f(c) for c in USEC) + f("TMED_AMT_sum")
        ),
        "usec_eq_cc_ed_ot_plus_reference_person_med": maxdiff(
            f("THDEBT_USEC"), sum(f(c) for c in USEC) + f("TMED_AMT")
        ),
        **{f"eq_{k}": maxdiff(f(e), f(v) - f(d)) for k, (v, d, e) in EQ.items()},
        "bank_eq_person_sum": maxdiff(f("THVAL_BANK"), f("TVAL_BANK_sum")),
        "stmf_eq_person_sum": maxdiff(f("THVAL_STMF"), f("TVAL_STMF_sum")),
        "bond_eq_person_sum": maxdiff(f("THVAL_BOND"), f("TVAL_BOND_sum")),
    }
    res["signed_columns_min"] = {
        c: float(np.nanmin(hh[c])) for c in TH if np.nanmin(hh[c]) < 0
    }
    nw = f("THNETWORTH")
    res["sipp_net_worth"] = dist(nw, w)
    res["sipp_liquid_vs_nw"] = liquid_vs_nw(
        f("THVAL_BANK") + f("THVAL_STMF") + f("THVAL_BOND"), nw, w
    )
    res["sipp_component_totals_billions"] = {
        c: float(np.sum(w * f(c)) / 1e9) for c in TH
    }
    res["sipp_component_nonzero_share"] = {
        c: float(np.sum(w * (f(c) != 0)) / w.sum()) for c in TH
    }

    from scf_load import load

    scf = load()
    sw = pd.to_numeric(scf["wgt"]).to_numpy(float)
    snw = pd.to_numeric(scf["networth"]).to_numpy(float)
    res["scf_net_worth"] = dist(snw, sw)
    sc = lambda c: pd.to_numeric(scf[c], errors="coerce").fillna(0.0).to_numpy(float)  # noqa: E731
    scf_map = {
        "bank (SIPP incl. CDs | SCF liq)": ("THVAL_BANK", sc("liq")),
        "bank_plus_cds": ("THVAL_BANK", sc("liq") + sc("cds")),
        "stocks_mf": ("THVAL_STMF", sc("stocks") + sc("nmmf")),
        "bonds": ("THVAL_BOND", sc("bond") + sc("savbnd")),
        "retirement": ("THVAL_RET", sc("retqliq")),
        "home": ("THVAL_HOME", sc("houses")),
        "home_debt": ("THDEBT_HOME", sc("mrthel")),
        # nnresre is net nonresidential equity, not gross; see the README errata.
        "other_re_incl_rental (SIPP RENT+RE | SCF oresre+nnresre gross)": (
            None,
            sc("oresre") + sc("nnresre"),
        ),
        "business": ("THVAL_BUS", sc("bus")),
        "vehicles": ("THVAL_VEH", sc("vehic")),
        "vehicle_debt": ("THDEBT_VEH", sc("veh_inst")),
        "education_debt": ("THDEBT_ED", sc("edn_inst")),
        "credit_card": ("THDEBT_CC", sc("ccbal")),
        "assets": ("THVAL_AST", sc("asset")),
        "debts": ("THDEBT_AST", sc("debt")),
        "net_worth": ("THNETWORTH", snw),
    }
    comp = {}
    for k, (sipp_col, scf_x) in scf_map.items():
        s_tot = float(
            np.sum(
                w
                * (f("THVAL_RENT") + f("THVAL_RE") if sipp_col is None else f(sipp_col))
            )
            / 1e12
        )
        c_tot = float(np.sum(sw * scf_x) / 1e12)
        comp[k] = {
            "sipp_trillions": s_tot,
            "scf_trillions": c_tot,
            "sipp_over_scf": s_tot / c_tot if c_tot else None,
        }
    res["sipp_vs_scf_totals"] = comp

    # Does the hybrid hold? It keeps a SIPP household's own liquid leaves and draws the rest
    # of its balance sheet from SCF families with the same liquid leaves. Compare non-liquid
    # wealth (net worth minus liquid) at the same liquid level in each source.
    s_liq = f("THVAL_BANK") + f("THVAL_STMF") + f("THVAL_BOND")
    c_liq = sc("liq") + sc("stocks") + sc("nmmf") + sc("bond")
    res["nonliquid_by_liquid_bin"] = {
        "definition": "nonliquid = net worth - (bank + stocks/mutual funds + bonds); "
        "SIPP household recodes THVAL_BANK+THVAL_STMF+THVAL_BOND, SCF liq+stocks+nmmf+bond "
        "(the SCF side is production's leaves; the SIPP side is not)",
        "sipp": by_liquid_bin(s_liq, nw - s_liq, f("THVAL_HOME") > 0, w),
        "scf": by_liquid_bin(c_liq, snw - c_liq, sc("houses") > 0, sw),
    }
    # Production's SIPP leaves are one person's holdings (the model fits person TVAL_*
    # and writes the draw on the lowest-line member), not the household recodes. The
    # reference person's own TVAL_* sit closer to that grain; this is still the survey,
    # not the QRF draw.
    r_liq = f("TVAL_BANK") + f("TVAL_STMF") + f("TVAL_BOND")
    # The definition means net worth - (BANK + STMF + BOND); see the README errata.
    res["nonliquid_by_reference_person_liquid_bin"] = {
        "definition": "nonliquid = household net worth - household THVAL_BANK+THVAL_STMF+THVAL_BOND, "
        "binned on the reference person's own TVAL_BANK+TVAL_STMF+TVAL_BOND "
        "(closer to production's SIPP leaves; not the QRF draw)",
        "sipp": by_liquid_bin(r_liq, nw - s_liq, f("THVAL_HOME") > 0, w),
    }

    # 50/50 mixture of the two household distributions, each normalised to its own population.
    x = np.concatenate([nw, snw])
    mw = np.concatenate([0.5 * w / w.sum(), 0.5 * sw / sw.sum()]) * sw.sum()
    res["mixture_50_50_net_worth_scf_population"] = dist(x, mw)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(
        json.dumps({k: res[k] for k in ["identities", "households_total"]}, indent=1)[
            :3000
        ]
    )


if __name__ == "__main__":
    main()
