The US side builds with policyengine-us 2.247.2 and policyengine-core 3.49.44, up from 2.180.7 and 3.43.0. The UK side stays on policyengine-uk 2.180.0 and policyengine-core 3.34.10.

What doesn't move:

- No input column that a release stores is renamed, removed or moved to another entity.
- The stored inputs come from the same surveys and tax data, by the same methods.
- Every target keeps its value. One leaves the target set: Oregon's CHIP enrollment.

What moves:

- **Who is eligible.** Take-up of SSI, Medicaid, SNAP and Marketplace coverage is drawn among the people the engine finds eligible, so the assignments change where the rules did. Interest and dividends no longer count as income for SSI. SNAP's resource test no longer counts what SSI and TANF recipients own. A dependent's income counts toward Medicaid and the premium tax credit only when the dependent must file a return, and then all of it counts. Medicaid now covers immigrant children that Connecticut, Maine, Rhode Island and Vermont pay for with state funds. A child in a Basic Health Program now counts as covered when Medicaid decides whether a parent qualifies.
- **SNAP income tests.** Many states let households with somewhat higher incomes or assets qualify for SNAP through broad-based categorical eligibility.
  - These households no longer face the net income test in Hawaii, Idaho, Indiana, Louisiana, North Dakota and Rhode Island, or in Arkansas from April 2025. In Alabama, those whose members are all elderly or disabled no longer face it when their gross income is at or below 130% of the poverty guideline.
  - In Nebraska and Oklahoma, those without an elderly or disabled member now do.
  - Those with an elderly or disabled member qualify this way only below a gross income limit in Idaho, Indiana, Nebraska and Oklahoma, which had none, and below a lower limit in South Carolina. Above it, they can still qualify under the regular rules.
  - A household of three or more that qualifies this way isn't eligible when its benefit comes to zero in Hawaii, Louisiana, North Dakota and Rhode Island, and in Idaho from July 2024. From November 2024, North Dakota compares amounts before rounding, so a household right at the limit stays eligible.
  - Iowa sets a $15,000 asset limit for this route from June 2025, and Indiana's broad-based eligibility ends in July 2026.
- **The weights.** Calibration fits the same targets with the new formulas, so the calibrated weights change.
- **Who files.** The IRS targets count only tax units that file. A filer or spouse with net self-employment earnings of $400 or more must now file, whatever their total income, so more low-income returns count toward those targets.
- **Oregon.** The engine now puts children in Oregon's Medicaid-expansion CHIP in Medicaid from 2024. Oregon joins the states whose CHIP count is not a target, and those children count toward its Medicaid target.
- **Medicaid spending.** The higher cost for disabled enrollees now goes to people under 65 who are blind, meet SSI's disability test, or receive SSI or Social Security disability benefits. It used to go to everyone under 65 whom the survey reports as disabled. This lowers modeled spending, which isn't a calibration target.
- **Child care costs.** SNAP, TANF and the child and dependent care credit read the reported cost. They used to subtract subsidies that the model calculated. SPM resources no longer include the child care subsidies that the model calculates for Colorado, Washington and West Virginia, so modeled SPM poverty there can rise. The calculated subsidies themselves change in Colorado, Nebraska and Vermont.
- **CalWORKs.** Every worker in a California family now gets the $450 income disregard for applicants. A rounding difference used to limit some families to one. Modeled TANF there can rise.
- **Income tax.**
  - An unrelated child no longer makes a filer a head of household or qualifies them for the EITC or the child tax credit. The credit for other dependents still covers that child.
  - A student under 24 who files alone gets no refundable American opportunity credit if they earn no more than half of what they cost to support. No release stores that cost, so the engine estimates it as the poverty guideline for one person plus tuition.
  - In the qualified business income deduction, self-employment tax, health premiums and pension contributions now reduce only the business income that supports them. From 2026 the deduction's $400 minimum counts only active income.
  - Medical deductions leave out dependents' premiums. Whether a filer itemizes now also depends on Maryland and Colorado income tax.
- **State income tax.** Maryland charges no state or local income tax below its minimum filing level. Pennsylvania subtracts employee expenses from wages, and its child care credit now requires a federal one. Oregon's Kids Credit leaves out unrelated children and married people who file separately, and from 2025 Oregon subtracts tips, overtime and vehicle loan interest. When both versions of Virginia's earned income credit give the same tax, the engine now uses the refundable one.
- **Early Head Start.** A file that doesn't store `takes_up_early_head_start_if_eligible` now shows no Early Head Start, where it used to pay everyone eligible. No survey we use observes enrollment, so the program stays out of releases, and zero means that it isn't estimated. The stacked pool still stores the flag as true for everyone.
- **Medicare Part D Extra Help.** The engine now calculates this subsidy, and it adds to household health benefits. Everyone eligible is assumed to apply, through the engine's default for `takes_up_part_d_lis_if_eligible`.
- **CBO market income.** It now counts child support, railroad and survivor benefits, financial help from relatives and friends, and workers' and owners' share of corporate income tax. Releases store only child support, so the other four add nothing.
- **Projected years.** Four stored inputs now grow with the CPI-U less food and energy: rent before subsidies, child care costs before subsidies, care costs for disabled adults, and tuition. Passive partnership and S corporation income now grows with all partnership and S corporation income.
- **Reform checks.** The Kansas standard deduction reform (HB2629) gives surviving spouses the head-of-household amount, $6,480. The Colorado pension reform (HB1062) is measured against the graduated rates that start in 2027. The Maryland standard deduction reform (HB411) is measured against tax that is zero below the filing level.
- **Inputs without a source.** The engine now asks about investment fees and similar deductions, an earlier unemployment benefit year, and Nebraska child care outside normal hours. Releases don't store these, so the engine reads zero or no. That leaves some state deductions too low. It treats every unemployment claim as a first claim.

The notes that describe engine behavior match the new engine. They cover the reviewed default fills, the source gaps, the take-up contract, the target registers and the list of formulas that read a whole population. The static-aging backcast has its own entry for 2.247.2, whose SOI files for wages and Social Security run to tax year 2023. The files in 2.180.7 stop at 2021.
