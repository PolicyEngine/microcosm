"""Which family a target row belongs to, from its name alone; and which rows a version of the list keeps."""

FAMILIES = ("POP", "SNAP", "MED", "SSA", "TANF", "ACA", "EITC", "CTC", "TAX", "RET", "PPL", "WAGE", "INC", "DED", "OTH")
YOUNG = ("0_to_4", "5_to_9", "10_to_14", "15_to_19")
DEDUCT = ("itemized", "state_local_taxes", "real_estate", "medical_dental", "mortgage", "charit", "salt", "contributions", "interest_paid", "deduction")


def tags(name):
    """The row's family first, then its smaller groups."""
    n = name.rsplit("@", 1)[0]
    q = n.split(".")
    s, e = q[0], q[-1]
    out = []
    if s == "census_pep":
        out = ["POP", "popkids" if any(y in q for y in YOUNG) else "popold"]
    elif s == "usda_snap":
        out = ["SNAP", {"total_benefits": "snapusd", "average_monthly_households": "snaphomes"}.get(e, "snappeople")]
    elif s == "cms_medicaid":
        out = ["MED", "chip" if "chip" in e and "medicaid" not in e else "medicaid"]
    elif s in ("ssa_supplement", "ssa_ssi_monthly"):
        out = ["SSA", "ssi" if "ssi_" in n.replace("oasdi_ssi_payments", "") or e.startswith("ssi") else "oasdi"]
        if "under_18" in q:
            out.append("ssikids")
    elif s == "hhs_acf_tanf":
        out = ["TANF"]
    elif s == "cms_aca" or "premium_tax_credit" in e:
        out = ["ACA"]
    elif s == "irs_soi" and ("eitc" in n or "earned_income_credit" in n):
        out = ["EITC", "eitctable" if "table_2_5" in q else "eitcweek" if "filing_season_week47" in q else "eitcstate"]
        if "no_children" in n or "no_qualifying" in n:
            out.append("eitcnone")
        elif any(x in n for x in ("one_", "two_", "three_")) and "child" in n:
            out.append("eitckids")
        else:
            out.append("eitcall")
        out.append("eitcusd" if e.endswith(("amount", "_total")) or e == "eitc_total" else "eitccount")
    elif s == "irs_soi" and e.startswith(("ctc", "actc")):
        out = ["CTC", {"ctc_amount": "ctcusd", "actc_amount": "actcusd", "ctc_claims": "ctccount", "actc_claims": "actccount"}.get(e, "ctcother")]
        out.append("creditusd" if e.endswith("amount") else "creditcount")
    elif e == "return_count":
        band = any(("_to_" in x and x[0].isdigit()) or x in ("under_1", "1m_plus", "500k_plus") for x in q)
        out = ["TAX", "agi", "bandcount"] if band else ["RET"]
    elif e == "tax_filer_individual_count":
        out = ["PPL"]
    elif e.startswith("adjusted_gross_income") or (s == "cbo" and "adjusted_gross_income" in q):
        out = ["TAX", "agi", "agiusd"]
    elif e.startswith("taxable_income"):
        out = ["TAX", "taxable"]
    elif e.startswith(("income_tax", "total_income_tax")) or s == "census_stc" or (s == "cbo" and "income_tax" in n.replace("income_by_source", "")):
        side = "before" if "before_credits" in e else "after" if "income_tax_liability" in e else "stc" if s == "census_stc" else "othertax"
        out = ["TAX", "taxpaid", side] + ([side + ("usd" if e.endswith("amount") else "n")] if side in ("before", "after") else [])
    elif "wages" in n.split(".", 1)[1].replace("table", "") and ("wages_salaries" in e or "a034rc" in q or "wages_and_salaries" in q):
        out = ["WAGE", "wageusd" if not e.endswith("returns") else "wagecount"]
    elif s in ("ed_fsa", "federal_reserve_z1", "hhs_acf_liheap", "cms_medicare"):
        out = ["OTH"]
    elif s == "irs_soi" and any(x in e for x in DEDUCT):
        out = ["DED"]
    elif s in ("irs_soi", "cbo", "bea_nipa"):
        out = ["INC", "incss" if "social_security" in e else "incunemp" if "unemployment" in e else "incwealth" if any(x in e for x in ("interest", "dividend", "capital_gain")) else "incretire" if any(x in e for x in ("pension", "ira_")) else "incbusiness"]
    else:
        out = ["OTH", "unplaced"]
    if s == "irs_soi":
        out.append("irs")
    if out[0] == "CTC" or "popkids" in out or "eitckids" in out or "ssikids" in out or "chip" in out:
        out.append("KID")
    if out[0] in ("SNAP", "MED", "TANF", "ACA") or "ssi" in out:
        out.append("BEN")
    return out


def kept(all_tags, arm):
    """Rows that stay. a = all; -x_y = all but x and y; +x_y = ages and places plus x and y; =x_y = only x and y."""
    if arm == "a":
        return [True] * len(all_tags)
    pick = set(arm[1:].split("_")) if len(arm) > 1 else set()
    known = set().union(*map(set, all_tags))
    if pick - known:
        raise ValueError(f"{arm}: no rows for {pick - known}")
    if arm[0] == "-":
        return [not pick & set(t) for t in all_tags]
    if arm[0] == "+":
        pick = pick | {"POP"}
    return [bool(pick & set(t)) for t in all_tags]


# IRS table 2.5 combines two cells ("**" in the workbook): the split below is the all-returns row less the other three groups.
CELL = "eitc_by_agi_children.three_or_more_qualifying_children."
SPLIT = {"eitc_returns": (324948 / 635160, 311398 / 635160), "eitc_total": (2088474 / 3812252, 1724074 / 3812252)}


def changed_targets(names, target, weight, how):
    """Targets and row weights for one changed list; how = "" for the record's own."""
    target, weight = target.astype(float).copy(), weight.astype(float).copy()
    if not how:
        return target, weight
    at = {n.rsplit("@", 1)[0]: i for i, n in enumerate(names)}
    if "split" in how:
        for e, (low, high) in SPLIT.items():
            i, j = (next(at[n] for n in at if n.endswith(f"{CELL}{b}.{e}")) for b in ("25k_to_30k", "30k_to_35k"))
            target[i], target[j] = target[i] * low, target[i] * high
            weight[j] = weight[i]
    if "gap" in how:
        done = 0
        for n in at:
            q = n.split(".")
            if q[:1] != ["irs_soi"] or q[-1] != "income_tax_liability_amount" or q[2] != "historic_table_2":
                continue
            i, j = at[n], at[n.replace("income_tax_liability_amount", "income_tax_before_credits_amount")]
            place = q[4] if q[3] == "state_broad" else q[3]
            target[i] = target[j] - SHARE[q[1][-2:]][place] * (target[j] - target[i])
            done += 1
        if done != 52:
            raise ValueError(f"{done} rows changed")
    for tag, level in LEVELS.items():
        if tag not in how:
            continue
        done = 0
        for e, value in level.items():
            rows = [n for n in at if n.startswith("irs_soi.") and n.endswith("." + e)]
            ratio = value / target[at[next(n for n in rows if n.split(".")[3] == "us")]]
            for n in rows:
                target[at[n]] *= ratio
                done += 1
        if done != 104:
            raise ValueError(f"{done} rows changed")
    if "b3" in how:
        done, ratio = 0, None
        rows = [n for n in at if n.startswith("irs_soi.") and n.endswith(".income_tax_liability_amount") and n.split(".")[2] == "historic_table_2"]
        for n in sorted(rows, key=lambda n: n.split(".")[3] != "us"):
            q = n.split(".")
            i, j = at[n], at[n.replace("income_tax_liability_amount", "income_tax_before_credits_amount")]
            place = q[4] if q[3] == "state_broad" else q[3]
            part = SHARE[q[1][-2:]][place] * (target[j] - target[i])
            ratio = ratio or PART / part
            target[i] = target[j] - ratio * part
            done += 1
        if done != 52:
            raise ValueError(f"{done} rows changed")
    return target, weight


# b1: IRS Historic Table 2, tax year 2023, times growth 2023 to 2024 by part in IRS Filing Season Statistics (table 1, week 47); b2: table 1, tax year 2024, as published.
LEVELS = {"b1": {"ctc_amount": 83.77e9 * 0.9885, "actc_amount": 33.74e9 * 1.0247}, "b2": {"ctc_amount": 80775519e3, "actc_amount": 33487334e3}}
PART = 83.77e9 * 0.9885 + 3.469e9 + 7.555e9 * 0.953 + 2.203e9

# IRS Historic Table 2: of the credits between the two tax rows, the share that is child and other dependants, education, dependent care and savers credits.
SHARE = {"22": {"us": 0.648, "al": 0.715, "ak": 0.874, "az": 0.7, "ar": 0.802, "ca": 0.609, "co": 0.701, "ct": 0.617, "de": 0.771, "dc": 0.46, "fl": 0.541, "ga": 0.816, "hi": 0.68, "id": 0.728, "il": 0.734, "in": 0.838, "ia": 0.819, "ks": 0.861, "ky": 0.878, "la": 0.858, "me": 0.761, "md": 0.776, "ma": 0.622, "mi": 0.779, "mn": 0.798, "ms": 0.877, "mo": 0.84, "mt": 0.778, "ne": 0.847, "nv": 0.624, "nh": 0.716, "nj": 0.697, "nm": 0.795, "ny": 0.545, "nc": 0.805, "nd": 0.872, "oh": 0.851, "ok": 0.847, "or": 0.754, "pa": 0.799, "ri": 0.712, "sc": 0.829, "sd": 0.814, "tn": 0.833, "tx": 0.69, "ut": 0.797, "vt": 0.694, "va": 0.754, "wa": 0.687, "wv": 0.914, "wi": 0.829, "wy": 0.663}, "23": {"us": 0.641, "al": 0.677, "ak": 0.865, "az": 0.692, "ar": 0.814, "ca": 0.582, "co": 0.669, "ct": 0.611, "de": 0.712, "dc": 0.447, "fl": 0.554, "ga": 0.805, "hi": 0.656, "id": 0.751, "il": 0.697, "in": 0.841, "ia": 0.837, "ks": 0.844, "ky": 0.869, "la": 0.847, "me": 0.715, "md": 0.681, "ma": 0.584, "mi": 0.771, "mn": 0.784, "ms": 0.866, "mo": 0.811, "mt": 0.784, "ne": 0.804, "nv": 0.605, "nh": 0.651, "nj": 0.672, "nm": 0.778, "ny": 0.562, "nc": 0.793, "nd": 0.838, "oh": 0.834, "ok": 0.82, "or": 0.727, "pa": 0.76, "ri": 0.697, "sc": 0.823, "sd": 0.805, "tn": 0.81, "tx": 0.695, "ut": 0.801, "vt": 0.686, "va": 0.734, "wa": 0.664, "wv": 0.904, "wi": 0.809, "wy": 0.73}}

# IRS table 1.1, tax year 2023: returns by adjusted gross income under $100,000. Our list has no such rows.
LOW_EDGES = [1, 1e4, 25e3, 50e3, 75e3, 1e5]
LOW = [2180146, 7357751 + 8077917, 8986005 + 8702094 + 7925999, 7594157 + 15210266 + 13519034, 24135884, 15775468]
TESTS = ["a", "a!b1,b3", "a!b1", "a!b2", "a!b3", "a!b1,b3,split", "+CTC!b1", "+CTC", "+taxpaid!b3", "+TAX!b3", "+TAX_CTC!b1,b3", "+CTC_EITC!b1", "-CTC!b3", "-CTC"] + [f"-{x}!b1,b3" for x in ("TAX", "taxpaid", "EITC", "SNAP", "MED", "RET", "POP", "INC", "BEN", "irs")]
TESTS += ["a!b4", "a!b1,b3,b4", "-PPL!b1,b3", "-snapusd!b1,b3", "-snappeople!b1,b3", "-EITC_PPL!b1,b3"]
AGAIN = ["a", "a!b1", "a!b1,b3", "a!b1,b3,b4"]
