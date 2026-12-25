# US known issues

## Child tax credit order dependence on policyengine-us 2.2.1

policyengine-us 2.2.1 caps the non-refundable child tax credit at a tax
liability that depends on the order in which a simulation calculates variables.
In some orders it leaves the state and local tax (SALT) deduction out of that
liability. A tax unit that itemizes and deducts SALT can then lose refundable
credit and pay that much more federal income tax.

Two national builds scored their diagnostics on policyengine-us 2.2.1 with
policyengine-core 3.32.5:

- `populace-us-2024-0fb05b6-4b57d15a287c-20260930T150401Z`;
- `populace-us-2024-b5db384-8b0c1950b65f-20261024T083103Z`.

The b5db384 [compatibility recertification](us-compatibility-recertification.md),
`populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9`, republishes that
build's `reform_validation.json` and `reform_coverage_smoke.json` byte for
byte, and its `compatibility_recertification.json` records policyengine-us
2.2.1 as that build's engine. We haven't checked other builds, including the
ACS local-area builds.

Both builds scored each diagnostic file in 177 batches of up to 2,000
households. In each batch, the build asks one simulation for all of the file's
baseline figures, in order of year. It also runs each simulated reform arm in a
fresh simulation in each batch and asks it only for that arm's measure.

### Affected

- The baseline simulation for `reform_coverage_smoke.json` calculates one
  baseline for its eight `income_tax` probes for 2026, after its 2024
  variables. The build records each probe's effect as `baseline_total` less
  `reform_total`, so a baseline that runs too high raises each effect by the
  same amount. We estimate that amount at $0.146 billion (0.0055% of the
  baseline) in the b5db384 build and its recertification, and $0.123 billion
  (0.0046%) in the 0fb05b6 build. We compare the baseline with a fresh 2026
  score of current-law income tax, the `reform_total` of
  `obbba_charitable_floor` in `reform_validation.json`. So the estimate takes
  in every difference between the two scoring paths. The cap makes them differ
  in two ways, directly and through the choice to itemize. If we put the fresh
  score in place of the baseline and keep each reform total, all eight probes
  still pass. The closest, auto loan interest, clears its $100 million
  threshold by $1.04 billion (b5db384) and $1.02 billion (0fb05b6).
- The build also calculates the 2026 baseline of Oklahoma SB2156
  (`state.ok.sb2156`) in the baseline simulation for `reform_validation.json`,
  after that file's 2024 rows. Oklahoma allows the greater of 5% of the federal
  child tax credit and 20% of the federal child care credit, so a smaller
  federal credit can only raise baseline Oklahoma tax. The build models SB2156
  by setting the three positive 2026 bracket rates in each of Oklahoma's five
  filing-status schedules to zero. Oklahoma then taxes no income in 2026 under
  the reform, so the credit can't move the reform total. Through this route the
  row's cuts of $5.39 billion (b5db384) and $5.41 billion (0fb05b6) in 2026
  Oklahoma income tax can only run too large, by an amount we haven't measured.
  Oklahoma denies the credit above $100,000 of federal AGI. It prorates the
  credit by the ratio of Oklahoma to federal AGI. It caps that ratio at one,
  floors it at zero and sets it to zero when federal AGI equals zero. It also
  lets the credit cut tax only to zero. Each of these limits, and the
  greater-of test, can shrink or remove the effect for a tax unit.
- `tools/audit_us_ctc_line19_proxies.py`, which compares proxies for the IRS
  SOI child tax credit on Form 1040 line 19, asks a fresh 2024 simulation for
  `non_refundable_ctc` before `income_tax_before_credits`. So on
  policyengine-us 2.2.1 its `policyengine_non_refundable_ctc`,
  `current_pe_ctc_limit` and `refundable_ctc` proxies and its
  `non_refundable_ctc`, `refundable_ctc` and `ctc_limiting_tax_liability`
  component totals use the cap without SALT, and its other outputs don't.

### Possibly affected

- Every 2025-2027 state reform row in `reform_validation.json` except the three
  Connecticut rows measures a state tax whose formula depends on the federal
  choice to itemize. So does the measure of both qualified business income
  deduction probes for 2026. The state rows cover Iowa, Michigan and North
  Dakota (2025); Georgia, Idaho, Kansas (two rows) and Oklahoma (2026); and
  California, Colorado and Maryland (2027). Their formulas read the choice
  directly, or through federal taxable income or deductions, the qualified
  business income deduction, or a credit that can't exceed pre-credit tax, such
  as the child care credit. policyengine-us 2.2.1 decides whether a tax unit
  itemizes by comparing its income tax in an `itemizing` branch and a
  `not_itemizing` branch. In each batch's baseline simulation, the `itemizing`
  branch made its own [`no_salt` branch](#how-request-order-sets-the-cap)
  during 2024, so in later years its cap leaves out SALT. A tax unit that
  deducts SALT and whose liability limits its child tax credit can then switch
  to the standard deduction. Each reform's fresh simulation makes its branches
  in the reform's own year, so the switch never happens there. Each effect
  therefore includes the whole baseline error, which we haven't measured. In
  the scores each build published, which include that error, the two qualified
  business income deduction probes clear their $1 million thresholds by $0.88
  billion or more.
- The build scores the twelve 2024 state credit repeal rows in
  `reform_validation.json` and the `state_income_tax` probe for 2024 in fresh
  simulations that start from `state_income_tax`. The build asks the baseline
  simulation for 2024 `income_tax` before any child tax credit variable, so
  each effect carries the whole error of its reform arm. In those arms, New
  York's 2024 child credit recomputes the federal credit under pre-2018 rules
  in a `pre_tcja_ctc` branch, which takes its cap from a `no_salt` branch of
  its own. In every arm that keeps New York's credit, its eligibility test
  makes the `pre_tcja_ctc` branch in every batch with a New York household. The
  credit asks that branch for the cap only if a New York tax unit in the batch
  has a child who qualifies under pre-2018 rules. The eligibility test copies
  the simulation into `pre_tcja_ctc`, and the cap's formula later copies
  `pre_tcja_ctc` into `no_salt`. In between, the eligibility test and the
  credit's formula each clear the child tax credit values in `pre_tcja_ctc`,
  which then recalculates those values but calculates nothing that depends on
  SALT. So `no_salt` starts from whatever pre-credit tax, taxable income and
  deductions the simulation held when the eligibility test ran. By then
  `state_income_tax` has gone through every state's tax before refundable
  credits, in a fixed order, and then the refundable credits that come before
  New York's child credit. The simulation skips each of those taxes and credits
  for any state, or New York City, with no household in the batch. It runs each
  of the others for every tax unit in the batch and keeps the federal values
  they calculate. If one of those taxes or credits calculates pre-credit tax,
  as Georgia's and California's child care credits do, New York's cap includes
  SALT. If none of those taxes and credits calculates pre-credit tax but one
  calculates a federal value that carries the SALT deduction into taxable
  income, the cap keeps SALT in regular tax. For example, North Dakota's
  taxable income reads federal deductions, and Virginia's deductions read the
  federal choice to itemize, whose formula calculates federal itemized
  deductions. Even then, the cap can leave SALT out of the alternative minimum
  tax add-back and fall below the actual liability. If `no_salt` starts with no
  value that keeps the SALT deduction, as in a batch of New York households
  alone, the branch recalculates the liability without SALT. New York's credit
  never falls as its cap rises when its other inputs stay the same. So a cap
  above the actual liability can raise the credit, and a cap below it can lower
  the credit. The row that repeals New York's Empire State Child Credit
  neutralizes `ny_ctc`, so its arm never makes these branches. This route can
  therefore reach the probe and the other eleven repeal rows.
- Oklahoma's 2024 credit asks for pre-credit tax before it reads how the
  federal credit splits into non-refundable and refundable parts. An earlier
  formula can still reach the federal credit first. The simulation then keeps,
  for the rest of the batch, a cap that leaves SALT out of all or part of the
  liability. For example, Ohio's Pell grant deduction reaches the credit
  through Medicaid eligibility and whether each tax unit files. It does so in
  any batch with an Ohio household, whether or not anyone in the batch receives
  a Pell grant. In a batch with Ohio and Oklahoma households and no state that
  calculates pre-credit tax before Ohio's formula runs, Oklahoma's credit can
  then read such a cap. In a batch with Ohio and Oregon households, Oregon's
  subtraction for federal income tax runs after Ohio's formula and can read
  that cap too. This route can reach all twelve repeal rows and the probe.
  Whether either route changes a score depends on which states share each
  batch, which tax units qualify, the reform and what the simulation has
  already calculated. The build cuts each batch from up to 2,000 consecutive
  households in the H5 file it writes, and we haven't measured how the file's
  household order mixes states across batches. So we don't know whether either
  route moved a figure the builds published.
- The ACA and Medicaid take-up steps and the other-health-insurance premium
  step write H5 inputs from fresh 2024 simulations. Each reaches the decision
  whether a tax unit files before it reaches pre-credit tax. The itemization
  comparison asks for `income_tax` only inside its own branches, and the
  pre-credit tax they calculate stays there, so the cap these steps see can
  leave out SALT. policyengine-us 2.2.1 taxes collectibles gains at 28% even at
  zero taxable income, so a tax unit with no duty to file can still owe tax
  before credits. Without SALT, its cap can then reach its full child tax
  credit and leave no refundable credit. A tax unit with no EITC that files
  only to claim credits then stops filing. If it had a premium tax credit, that
  credit falls to zero and the ACA take-up step no longer counts the tax unit
  as eligible. Its members who aren't tax dependents fall under Medicaid's
  rules for non-filers, which can change their eligibility, while dependents
  keep the rules they had. So the error can change the take-up and premium
  inputs, and through them the calibration weights. We haven't measured how
  many tax units in either build meet these conditions, or how far these inputs
  and weights move. The `aca_ptc` and `spm_unit_benefits` reforms for 2024 in
  `reform_coverage_smoke.json` also reach the filing decision before pre-credit
  tax, `aca_ptc` directly and `spm_unit_benefits` through Medicaid eligibility.
  The build asks the baseline simulation for 2024 `income_tax` before any child
  tax credit variable. So each effect carries the whole error of its reform
  arm, an error we haven't measured.

### Unaffected

Given the inputs and weights each build published, the error reaches none of
the following.

- In each batch, the build asks each file's baseline simulation for 2024
  `income_tax` before any child tax credit variable, and for every 2024 figure
  before any later year. So no 2024 baseline figure in either file uses the cap
  without SALT. The 2024 baseline figures include the `IRS SOI actual`,
  `State program actual`, `Federal EITC by state` and `Census state SPM` rows
  in `reform_validation.json`.
- In `reform_validation.json`, each reform arm for the 18 OBBBA rows (2026)
  asks only for `income_tax`, or `estate_tax` for the estate exemption. The
  OBBBA rows take their baselines from such arms too. Each arm for the three
  `Federal reform` and five `Tax expenditure` rows (2024) also asks only for
  `income_tax`. For the 11 `JCT tax expenditure` rows (CY2024), the calibration
  fits each tax expenditure to JCT's figure, and the build reports the
  calibration's final estimate. The build computes each household's estimate as
  the change in its 2024 `income_tax` when a simulation zeroes the item, and in
  each batch both simulations start from `income_tax`. The `Mechanical check`
  row measures `basic_income`, which reads no child tax credit variable.
- The build's calibration target step scores each household batch in a fresh
  2024 simulation, which it asks for `income_tax` before any target column, so
  each target uses the cap with SALT. The SSI take-up step, which also writes
  H5 inputs, reaches no child tax credit variable.
- Of the 2024 reforms in `reform_coverage_smoke.json`, nine start from
  `income_tax` and eight more set their measure to zero. Two on the qualified
  business income deduction reach the credit only inside the itemization
  branches, which calculate pre-credit tax first.

We found no route to the cap from the Connecticut rows, the SNAP take-up step
or the `snap` probe for 2026. For 2024 we found none from the five `snap`
probes, the `spm_unit_capped_work_childcare_expenses` probe or the `ssi` asset
limit and disability criteria probes.

### How request order sets the cap

policyengine-us 2.2.1 computes the cap, `ctc_limiting_tax_liability`, from a
`no_salt` branch. The formula sets the branch's SALT deduction to zero, gives
it the tax unit's itemization choice and asks it for
`income_tax_before_credits`. It then subtracts the tax unit's other
non-refundable credits, as the calling simulation calculates them, and floors
the result at zero. The simulation makes the branch on the first call, as a
copy of every value it holds at that moment, and reuses that branch for every
later call in any period. Setting SALT to zero clears none of the values in the
copy. Later calculations in the simulation reach the branch only through the
itemization choice, which the formula gives it on every call. So the result
depends on what the copy holds for the period of the request. If it holds
`income_tax_before_credits`, which a request for `income_tax` calculates first,
the branch returns that value, the tax unit's pre-credit tax with its SALT
deduction. If it holds nothing for that period that depends on SALT, the branch
recalculates the liability without SALT. That happens when a request reaches
the cap before any value that depends on SALT, and in any period the simulation
hadn't calculated when it made the branch. If it holds only some values that
depend on SALT, `taxable_income` for example, the branch mixes them with
no-SALT values, and the result can fall outside both liabilities.

[policyengine-us#9740](https://github.com/PolicyEngine/policyengine-us/issues/9740)
reports the issue, and the policyengine-us changelog records two fixes. Version
2.23.3 makes the branches again for each period
([policyengine-us#9738](https://github.com/PolicyEngine/policyengine-us/pull/9738)),
and 2.29.9 starts the cap from the actual pre-credit tax, with its SALT
deduction, in any request order
([policyengine-us#9741](https://github.com/PolicyEngine/policyengine-us/pull/9741)).

## `ssn_card_type` doesn't tell a green card from a work permit

`ssn_card_type` says what the tax rules need: whether a person's Social
Security number is valid for work. It doesn't say which document the person
holds. `immigration_status_str` does.

Green card holders, refugees, people granted asylum or withholding of
deportation, and people with Temporary Protected Status may work because of
their status (8 CFR 274a.12(a)). The immigration stage therefore gives them
`NON_CITIZEN_VALID_EAD`, the same value as a person with a work permit.
policyengine-us releases before
[#12889](https://github.com/PolicyEngine/policyengine-us/pull/12889) decide on
that column alone, and refuse `OTHER_NON_CITIZEN` for the EITC, the child tax
credit, the education credits and the tip, overtime and senior deductions.
Releases with #12889 read the status as well and give the same answer for both
values. The stage takes its list of statuses from that release. The list also
names conditional entrants and Compact of Free Association citizens, but the
stage gives nobody either status. `OTHER_NON_CITIZEN` stays on Cuban and Haitian entrants and parolees
who have no permit card, and `NONE` on undocumented people.

- To find green card holders, use
  `immigration_status_str == "LEGAL_PERMANENT_RESIDENT"`. The stage also gives
  that status to people with a work permit who fit no other status.
- A reform that changes a list of accepted card values can't treat green card
  holders and permit holders differently.
- Files built before this change and the multispine pool still carry
  `OTHER_NON_CITIZEN` for green card holders, refugees and the other statuses
  above.
- In the local-area release, the ACS people's cards follow the status by the
  same rule as the donor's. Staging refuses a donor whose cards are older than
  the rule, and the release tool refuses a staging run from before it, so a new
  2024 file holds one kind of card. The 2026 and 2027 files are made from a
  finished 2024 file and copy its cards without checking them, so make them from
  a 2024 file built with the rule.
