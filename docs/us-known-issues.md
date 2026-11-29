# US known issues

## Child tax credit order dependence on policyengine-us 2.2.1

policyengine-us 2.2.1 caps the non-refundable child tax credit at a tax
liability that depends on the order in which a simulation calculates
variables. In some orders it leaves out the state and local tax (SALT)
deduction. A tax unit that itemizes and deducts SALT can then lose refundable
credit and pay that much more federal income tax.

Two national builds scored their diagnostics on policyengine-us 2.2.1 with
policyengine-core 3.32.5:

- `populace-us-2024-0fb05b6-4b57d15a287c-20260930T150401Z`;
- `populace-us-2024-b5db384-8b0c1950b65f-20261024T083103Z`.

The b5db384 [compatibility recertification](us-compatibility-recertification.md),
`populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9`, republishes that
build's `reform_validation.json` and `reform_coverage_smoke.json` byte for
byte, and its `compatibility_recertification.json` records policyengine-us
2.2.1 as the parent's engine. We haven't checked other builds, including the
ACS local-area builds.

### Affected

- The build calculates the shared baseline of the eight 2026 `income_tax`
  probes in `reform_coverage_smoke.json` after its 2024 variables in one
  simulation, and each reform on a fresh 2026 simulation. It records their
  effects as `baseline_total` less `reform_total`, so a baseline that runs too
  high raises each effect by the same amount. We estimate that amount at $0.146
  billion in the b5db384 build and its recertification and $0.123 billion in
  the 0fb05b6 build, 0.0055% and 0.0046% of the baseline. We compare the
  baseline with a fresh 2026 score of current-law income tax, the
  `reform_total` of `obbba_charitable_floor` in `reform_validation.json`, so
  the estimate takes in every difference between the two scoring paths. The
  two we found both come from the cap, directly and through the choice to
  itemize. Against the fresh score all eight probes still pass, and the
  closest, auto loan interest, clears its threshold by $1.04 billion (b5db384)
  and $1.02 billion (0fb05b6).
- The build also calculates the 2026 baseline of Oklahoma SB2156
  (`state.ok.sb2156`) in `reform_validation.json` after that file's 2024 rows,
  in one shared simulation. Oklahoma allows the greater of 5% of the federal
  child tax credit and 20% of the federal child care credit, so a smaller
  federal credit can only raise baseline Oklahoma tax. The reform sets every
  Oklahoma rate to zero, so the credit can't move the reform total. Through
  this route the row's cuts of $5.39 billion (b5db384) and $5.41 billion
  (0fb05b6) in 2026 Oklahoma income tax can only run too large, by an amount we
  haven't measured. Oklahoma denies the credit above $100,000 of federal AGI,
  prorates it by the ratio of Oklahoma to federal AGI and lets it cut tax only
  to zero. Each of these, and the greater-of test, can shrink or remove the
  effect for a tax unit.
- `tools/audit_us_ctc_line19_proxies.py` asks a fresh 2024 simulation for
  `non_refundable_ctc` before `income_tax_before_credits`. So on
  policyengine-us 2.2.1 its `policyengine_non_refundable_ctc`,
  `current_pe_ctc_limit` and `refundable_ctc` proxies and its
  `non_refundable_ctc`, `refundable_ctc` and `ctc_limiting_tax_liability`
  component totals use the cap without SALT. Its other outputs don't.

### Possibly affected

- Every 2025-2027 state reform row in `reform_validation.json` except the
  three Connecticut rows measures a state tax whose formula depends on the
  federal choice to itemize. So does the measure of both 2026 qualified
  business income deduction probes. The state rows cover Iowa, Michigan and
  North Dakota (2025); Georgia, Idaho, Kansas (two rows) and Oklahoma (2026);
  and California, Colorado and Maryland (2027). The routes we found run
  directly or through federal taxable income or deductions, the qualified
  business income deduction, or a credit that can't exceed pre-credit tax,
  such as the child care credit. policyengine-us 2.2.1 decides whether a tax
  unit itemizes by comparing its income tax in an `itemizing` branch and a
  `not_itemizing` branch. In these baselines the simulation made the
  `itemizing` branch's own [`no_salt` branch](#how-request-order-sets-the-cap)
  during 2024, so in later years that branch's cap leaves out SALT. A tax unit
  that deducts SALT and whose liability limits its child tax credit can then
  switch to the standard deduction. The build runs each reform on a fresh
  simulation for its year, without that switch, so each effect includes the
  whole baseline error, which we haven't measured. The two qualified business
  income deduction probes clear their $1 million thresholds by $0.88 billion
  or more in both builds.
- The build scores each 2024 reform on a fresh simulation that starts from the
  measured variable. In a `state_income_tax` simulation, New York's 2024 child
  credit recomputes the federal credit under pre-2018 rules in a branch of its
  own, which makes its own `no_salt` branch. New York's cap therefore includes
  SALT only if the simulation had calculated `income_tax_before_credits`
  before New York's formula ran. That order depends on which states each
  household batch contains. So in the twelve 2024 state credit repeal rows in
  `reform_validation.json` and the 2024 `state_income_tax` probe, the cap can
  miss the actual liability. Oklahoma's credit asks for the federal child care
  credit, and with it pre-credit tax, before it reads the federal split, so we
  found no route through Oklahoma in 2024.

We found no route to the cap for the Connecticut rows, the 2026 `snap` probe,
the 2024 `snap` and `spm_unit_capped_work_childcare_expenses` probes, or the
2024 `ssi` asset limit and disability criteria probes. We haven't ruled one
out.

### Unaffected

- The build scores every 2024 baseline figure in both files on fresh
  simulations that request `income_tax` before any child tax credit variable.
  Those figures include the IRS SOI, state program, federal EITC by state and
  SPM poverty levels in `reform_validation.json`.
- In `reform_validation.json`, the build scores the 18 OBBBA rows (2026), the
  three `Federal reform` rows and the five `Tax expenditure` rows (2024) on
  fresh simulations that start from `income_tax` (`estate_tax` for the estate
  exemption). For the 11 `JCT tax expenditure` rows (CY2024), it reports the
  calibration's final estimates, from targets it computed with two simulations
  that both start from `income_tax`. The `Mechanical check` row measures
  `basic_income`, which reads no child tax credit variable.
- The build computes 2024 `income_tax` before any calibration target in each
  household batch. The ACA, Medicaid and SNAP take-up steps and the
  other-health-insurance premium step, which write H5 inputs from the engine,
  run 2024 simulations that never ask for `income_tax`. They reach the credit
  only through whether each tax unit files. The SSI take-up step, which also
  writes H5 inputs, reaches no child tax credit variable. So those inputs, and
  the weights the build calibrates to them, change only if the error flips a
  2024 filing decision. We infer that it can't. A unit below the filing
  threshold that itemizes owes no tax before credits. Dropping at most $10,000
  of SALT, the 2024 cap, leaves its liability under $1,000, short of its
  $2,000-per-child credit, so it can't lose all of a refundable credit it has.
  policyengine-us 2.2.1 requires a married person filing separately to file
  with any gross income in 2024, so that decision doesn't depend on tax.
- Of the 2024 reforms in `reform_coverage_smoke.json`, nine start from
  `income_tax`, and two on the qualified business income deduction reach the
  credit only inside the itemization branches, which calculate pre-credit tax
  first. Eight more set their measure to zero. The `aca_ptc` and
  `spm_unit_benefits` reforms reach the credit only through the filing
  decision, as far as we found, so we infer that they don't change either.

### How request order sets the cap

policyengine-us 2.2.1 computes the cap, `ctc_limiting_tax_liability`, in a
`no_salt` branch. There it sets the SALT deduction to zero, copies the tax
unit's itemization choice and asks for `income_tax_before_credits`, then
subtracts the tax unit's other non-refundable credits. The simulation makes
the branch on the first call, as a copy of every value it has calculated so
far, and reuses it for every later call and period. Setting SALT to zero
clears none of the copied values, so the result depends on what the simulation
had calculated for the period when it made the branch. If it had calculated
`income_tax_before_credits`, as a request for `income_tax` does first, the
branch returns that value. It includes SALT and matches the limit in 26 U.S.C.
26(a). If it had calculated nothing that depends on SALT, as happens when a
request reaches the credit first and in every later period, the branch
recalculates the liability without SALT. If it had calculated only some values
that depend on SALT, `taxable_income` for example, the branch mixes them with
no-SALT values, and the result can fall outside both liabilities.

[policyengine-us#9740](https://github.com/PolicyEngine/policyengine-us/issues/9740)
reports the issue. The policyengine-us changelog records two fixes: 2.23.3
makes the branches again for each period
([policyengine-us#9738](https://github.com/PolicyEngine/policyengine-us/pull/9738)),
and 2.29.9 caps the credit at the actual liability, SALT deduction included,
in any request order
([policyengine-us#9741](https://github.com/PolicyEngine/policyengine-us/pull/9741)).
We haven't read the source of any other version of policyengine-us or
policyengine-core.
