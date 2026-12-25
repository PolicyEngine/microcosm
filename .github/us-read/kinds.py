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
        out = ["TAX", "taxpaid"]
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
    return target, weight


# IRS table 1.1, tax year 2023: returns by adjusted gross income under $100,000. Our list has no such rows.
LOW_EDGES = [1, 1e4, 25e3, 50e3, 75e3, 1e5]
LOW = [2180146, 7357751 + 8077917, 8986005 + 8702094 + 7925999, 7594157 + 15210266 + 13519034, 24135884, 15775468]
TESTS = ["a", "a!low", "a!split", "a!low,split", "-RET", "-RET!low", "+TAX", "+TAX!low", "+!low", "+TAX_RET", "+TAX_CTC", "+TAX_EITC", "+TAX_CTC_EITC", "+TAX_BEN", "+agiusd", "+bandcount", "+taxable", "+taxpaid", "-TAX!low", "-CTC!low", "-EITC!low", "-BEN!low", "-irs!low"]
AGAIN = ["a", "a!low", "a!split", "-RET!low", "+TAX!low"]
