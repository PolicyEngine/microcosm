UK firm builds can record the seven firm taxes under rule doubles of policyengine-uk, beside official totals (`--tax-totals-dir`). This is tier 2 step T2, opt-in, in `uk_runtime/firm_tax_doubles.py` and `uk_runtime/firm_tax_totals.py` (microcosm#1705). The doubles are numpy copies of policyengine-uk 32c8e0a37's 2024 formulas for VAT, employer Class 1 NIC with the Employment Allowance, the apprenticeship levy, business rates in England, corporation tax with the R&D expenditure credit, and the bank surcharge, computed in policyengine-uk's stored dtypes. On a committed fixture of 282 synthetic firms evaluated by policyengine-uk (`firm_tax_parity_2024`), they equal it bit for bit. On thinned builds, their totals equal the policyengine-uk check to 1.2e-8. The official figures are copied from held fixtures into `firm_tax_totals_2024_25` by `tools/extract_uk_firm_tax_total_bases.py`. The record runs after the table is written and changes no weight or column. The receipt's `uk_firm_tax_totals` holds the totals and their components, VAT by HMRC turnover band, taxes by section, ratios to the official figures, and the weight baselines. On thinned builds of step 1:

- VAT is 1.03–1.05 of HMRC's all-band net liabilities.
- Employer NIC is 0.88–0.89 of cash receipts including Class 1A.
- The apprenticeship levy is 0.56–0.58 of cash.
- Employment Allowance cost is 1.79–1.80 of HMRC's.
- Corporation tax is 0.99 of liabilities.
- Business rates in England are 1.17 of net collectable.

These ratios were already seen in the policyengine-uk results on a seed 42 thinned build and the full build, so this is not a held-out test. The tool that reproduces the result is in PolicyEngine/microcosm#2045. The default build is unchanged.
