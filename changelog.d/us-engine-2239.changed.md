The US side builds with policyengine-us 2.239.23 and policyengine-core 3.49.37, up from 2.180.7 and 3.43.0. The UK side stays on policyengine-uk 2.180.0 and policyengine-core 3.34.10.

What doesn't move:

- No input column that a release stores is renamed, removed or moved to another entity.
- The stored inputs come from the same surveys and tax data, by the same methods.
- Every target keeps its value. One leaves the target set: Oregon's CHIP enrollment.

What moves:

- **Who is eligible.** Take-up of SSI, Medicaid, SNAP and Marketplace coverage is drawn among the people the engine finds eligible, so the assignments change where the rules did. Interest and dividends no longer count as income for SSI. SNAP's resource test no longer counts what SSI and TANF recipients own. A dependent's income counts toward Medicaid and the premium tax credit only when the dependent must file a return, and then all of it counts. Medicaid now covers immigrant children that Connecticut, Maine, Rhode Island and Vermont pay for with state funds.
- **The weights.** Calibration fits the same targets with the new formulas, so the calibrated weights change.
- **Oregon.** The engine now puts children in Oregon's Medicaid-expansion CHIP in Medicaid from 2024. Oregon joins the states whose CHIP count is not a target, and those children count toward its Medicaid target.
- **Child care costs.** SNAP, TANF and the child and dependent care credit read the reported cost. They used to subtract subsidies that the model calculated. SPM resources no longer include the child care subsidies that the model calculates for Colorado, Washington and West Virginia, so modeled SPM poverty there can rise.
- **Income tax.** The refundable part of the American opportunity credit is zero for most students under 24 who file alone, because no release stores what they cost to support. An unrelated child no longer makes a filer a head of household or qualifies them for the EITC. Medical deductions leave out dependents' premiums. Whether a filer itemizes now also depends on Maryland and Colorado income tax. Pennsylvania subtracts employee expenses from wages.
- **Early Head Start.** A file that doesn't store `takes_up_early_head_start_if_eligible` now shows no Early Head Start, where it used to pay everyone eligible. No survey we use observes enrollment, so the program stays out of releases, and zero means that it isn't estimated. The stacked pool still stores the flag as true for everyone.
- **Medicare Part D Extra Help.** The engine now calculates this subsidy, and it adds to household health benefits. Everyone eligible is assumed to apply, through the engine's default for `takes_up_part_d_lis_if_eligible`.
- **CBO market income.** It now counts child support, railroad and survivor benefits, financial help from relatives and friends, and workers' and owners' share of corporate income tax. Releases store only child support, so the other four add nothing.
- **Projected years.** Four stored inputs now grow with the CPI-U less food and energy: rent before subsidies, child care costs before subsidies, care costs for disabled adults, and tuition.
- **Reform checks.** The Kansas standard deduction reform (HB2629) gives surviving spouses the head-of-household amount, $6,480. The Colorado pension reform (HB1062) is measured against the graduated rates that start in 2027.

The notes that describe engine behavior match the new engine. They cover the reviewed default fills, the source gaps, the take-up contract, the target registers and the list of formulas that read a whole population. The static-aging backcast has its own entry for 2.239.23, whose SOI files for wages and Social Security run to tax year 2023. The files in 2.180.7 stop at 2021.
