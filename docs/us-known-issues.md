# US known issues

## Child tax credit order dependence on policyengine-us 2.2.1

policyengine-us 2.2.1 caps the non-refundable child tax credit at
`ctc_limiting_tax_liability`, which recalculates `income_tax_before_credits`
in a `no_salt` branch that sets the SALT deduction to zero. The simulation
makes that branch the first time it needs it, by copying itself along with
every value it has calculated so far, and then reuses the branch for every
later period. So the cap depends on what the simulation calculated first:

- If the simulation calculated `income_tax_before_credits` for the period
  before it made the branch, the branch reuses that value, SALT deduction
  included. That matches the actual tax liability, which 26 U.S.C. 26(a)
  and policyengine-us 2.29.9 and later use.
- If the simulation reaches the credit first, or calculates a later period
  after it made the branch, the branch recalculates the liability without the
  SALT deduction. For a tax unit that itemizes and deducts SALT, that liability
  runs too high, and the unit can lose part of its refundable credit.

policyengine-us 2.23.3 makes the branch again for each period, and 2.29.9 caps
the credit at the actual liability in any request order
([policyengine-us#9740](https://github.com/PolicyEngine/policyengine-us/issues/9740)).
Builds on any version before 2.29.9 can carry the effect.

### Builds checked

We checked three national builds that used policyengine-us 2.2.1, by reading
their code and published files, not by rerunning them:

- `populace-us-2024-0fb05b6-4b57d15a287c-20260930T150401Z`;
- `populace-us-2024-b5db384-8b0c1950b65f-20261024T083103Z`;
- `populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9`, a
  [compatibility recertification](us-compatibility-recertification.md) of the
  b5db384 build. It claims policyengine-us 2.90.4, but it republishes the
  parent's `reform_validation.json` and `reform_coverage_smoke.json` byte for
  byte, as 2.2.1 scored them.

We haven't checked other builds, including the ACS local-area builds.

### Unaffected

- **The calibration weights.** The build computes every SOI target, the child
  tax credit targets included, by asking each household batch's simulation for
  `income_tax` first.
- **The H5 files.** The ACA, Medicaid and SNAP take-up steps reach the credit,
  if at all, only through whether the tax unit files. We infer that the error
  can't change that: any unit whose refundable credit the error could wipe out
  has income above the filing threshold and has to file either way.
- **Every 2024 baseline figure** in both diagnostic files. The build scores
  each file's 2024 baseline on fresh simulations that reach `income_tax`
  before any child tax credit variable.
- **The OBBBA and estate tax rows, and the 2024 federal, JCT and tax
  expenditure rows**, in `reform_validation.json`. The build scores each of
  these reforms on a fresh simulation that starts from `income_tax` or
  `estate_tax`.

### Affected

- **The eight `income_tax` probes at 2026 in `reform_coverage_smoke.json`.**
  The build calculates their shared baseline's 2026 income tax in the same
  simulation as its 2024 variables, after them. So that baseline runs too high,
  and each probe's effect (baseline minus reform) runs too high by the same
  amount. We estimate the amount at $0.146 billion in the b5db384 build and its
  recertification, and $0.123 billion in the 0fb05b6 build, under 0.01% of 2026
  federal income tax. To get it, we take the probes' `baseline_total` less the
  `reform_total` of the last stacked OBBBA row in `reform_validation.json`,
  `obbba_charitable_floor`. The build calculates that row on a fresh
  simulation, for 2026 alone, under current income tax law. No probe's pass or
  fail result changes.
- **Oklahoma SB2156 (`state.ok.sb2156`, 2026) in `reform_validation.json`.**
  Oklahoma's child credit counts the federal child tax credit each tax unit
  receives, and the build calculates the row's 2026 baseline after 2024. We
  estimate that the reported cut, $5.39 billion in the b5db384 build and $5.41
  billion in the 0fb05b6 build, runs $0.1 million to $1 million too large.
- **`tools/audit_us_ctc_line19_proxies.py`.** It asks for `ctc`, then
  `non_refundable_ctc`, on a fresh simulation, so on policyengine-us 2.2.1 its
  child tax credit split and cap columns carry no-SALT values.

### Possibly affected

We haven't sized two more channels. We expect small effects from both, and no
change to any pass or fail result.

- **Itemization in four state rows.** Georgia, Maryland, Colorado and
  Oklahoma follow each tax unit's federal choice between itemizing and the
  standard deduction. In the baselines of the Georgia HB1001 (2026), Maryland
  HB411 (2027), Colorado HB1062 (2027) and Oklahoma SB2156 (2026) rows, the
  `itemizing` branch has its own `no_salt` branch, which the simulation made
  during 2024. So its income tax if itemizing runs too high in those later
  years, and a tax unit near the line could switch to the standard deduction.
- **Fresh 2024 reforms that start from another variable.** The build scores
  these reforms on fresh simulations that start from the measured variable,
  not `income_tax`, so the cap takes its no-SALT value wherever that variable
  reaches the federal split before `income_tax_before_credits`:
  - the twelve state credit repeal rows in `reform_validation.json`, which
    measure `state_income_tax`;
  - the 2024 probes on `state_income_tax`, `aca_ptc`,
    `american_opportunity_credit`, `savers_credit` and `snap` in
    `reform_coverage_smoke.json`.

For the other ten state reform rows and the 2026 QBID and SNAP probes, we
searched policyengine-us 2.2.1 by variable name for reads of the federal credit
split and found none. A search by name can miss an indirect route.
