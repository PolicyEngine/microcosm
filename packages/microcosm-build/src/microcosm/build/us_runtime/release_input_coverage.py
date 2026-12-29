"""US release input-column coverage: the eCPS export surface as a HARD gate.

microcosm #368. The launch failure this closes: an SSI asset-limit reform scored
exactly $0 on a certified default because ``ssi_countable_resources`` is 0 for
every record — the asset input columns were dropped at the base pool and are
absent from the export. This is the #340/#356/#361/#278 family: input columns
the reference eCPS exports that the sparse national release never persists, so
the engine silently defaults them and every reform binding through them scores
$0 while export-mass parity (a ~35-column weighted-mass check) still passes.
Column *mass* parity is not column *coverage*.

This module is the coverage contract. It declares, in a versioned in-repo
manifest, every input column the pinned reference eCPS populates, each with a
status:

- ``required`` — the release must persist it as a key with non-default signal;
- ``reviewed_exclusion`` — a documented, issue-tracked gap allowed to be
  absent/degenerate for now (the debt ledger that shrinks as inputs are
  restored).

:func:`us_release_input_coverage_gate` enforces it on the export frame and, wired
into the release tool, hard-fails the export before ``write_dataset`` exactly
like the export-mass parity gate. It generalizes
:func:`microcosm.build.us_runtime.l0_refit_export.assert_required_us_release_source_columns`
from five SNAP/ACA/immigration columns to the full eCPS input surface.

Per #368 ("it must be an actual gate"), the three SSI countable-resource asset
inputs (``bank_account_assets``, ``stock_assets``, ``bond_assets``) are
``required`` with NO reviewed exclusion even though they are currently absent, so
the gate ships RED for today's artifacts; asset restoration (Deliverable 2) turns
it green. A gate that fails the current default is the point, not a bug.

PolicyEngine/microcosm#978 option 1 applies the same pattern to the three ASEC
reported-receipt inputs (``receives_wic``, ``receives_snap``, ``receives_tanf``,
:data:`US_ASEC_REPORTED_RECEIPT_REQUIRED_INPUTS`). The base build derives them
and the ACS local-area transfer requires them in its donor, but nothing national
required them, so the published default shipped without them and the local chain
could only stage from an unpublished receipt-qualified child that the publish
contract refuses as a donor. They are ``required`` with no reviewed exclusion so
no future national default can ship without them.

:func:`assert_release_input_coverage_manifest_current` proves the manifest against
the pinned eCPS surface and the live PolicyEngine-US graph, so the register
cannot silently rot: it must cover exactly the reference eCPS populated layers,
every declared column must be a real engine input leaf, and the SSI asset inputs
must stay hard requirements.

A reform-coverage probe that changes a list-valued parameter declares the items
it removes or adds (:class:`ListParameterEdit`) instead of pinning the whole
list. The 2026-09-28 US release failed its post-export smoke because four probes
pinned lists copied from an older PolicyEngine-US: after 2.2.1 moved ``tanf``
to ``unearned_spm_unit``, the pinned lists re-added TANF and scored
wrong-signed. A declared edit is resolved against the installed engine's
baseline list when the reform is built, and resolution fails loudly when the
edit no longer fits that baseline.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any

from microcosm.build.gates import GateResult, input_column_coverage_gate
from microcosm.build.us_runtime.capital_gain_details import (
    US_CAPITAL_GAIN_DETAILS_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.child_support import US_CHILD_SUPPORT_OUTPUT_COLUMNS
from microcosm.build.us_runtime.disability_benefits import (
    US_DISABILITY_BENEFITS_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.domestic_production import (
    US_DOMESTIC_PRODUCTION_ALD_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.educator_expenses import (
    US_EDUCATOR_EXPENSE_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.energy_subsidy import US_ENERGY_SUBSIDY_OUTPUT_COLUMNS
from microcosm.build.us_runtime.esi_premiums import US_ESI_EMPLOYER_PREMIUM_COLUMN
from microcosm.build.us_runtime.farm_business_income import (
    US_FARM_BUSINESS_INCOME_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.form_4952 import US_FORM_4952_OUTPUT_COLUMNS
from microcosm.build.us_runtime.housing_inputs import US_HOUSING_INPUTS_OUTPUT_COLUMNS
from microcosm.build.us_runtime.medicare_take_up import (
    US_MEDICARE_TAKE_UP_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.other_health_insurance import (
    US_OTHER_HEALTH_INSURANCE_NONCONSTANT_PERSON_COLUMNS,
)
from microcosm.build.us_runtime.parity_reference import (
    ParityKnownGap,
    load_ecps_parity_known_gaps,
)
from microcosm.build.us_runtime.prior_year_income import (
    US_PRIOR_YEAR_INCOME_PERSISTED_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.qbi_inputs import US_QBI_OUTPUT_COLUMNS
from microcosm.build.us_runtime.relationship_inputs import (
    US_RELATIONSHIP_INPUTS_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.retirement_distributions import (
    US_RETIREMENT_DISTRIBUTION_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.salt_refund_income import (
    US_SALT_REFUND_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.scf_wealth import US_SCF_NET_WORTH_OUTPUT_COLUMNS
from microcosm.build.us_runtime.sipp_head_start import (
    US_SIPP_HEAD_START_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.sipp_vehicles import US_SIPP_VEHICLE_OUTPUT_COLUMNS
from microcosm.build.us_runtime.spm_independence_role import (
    US_SPM_INDEPENDENCE_ROLE_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.ssdi_medicare_months import (
    US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.ssi_disability_criteria import (
    US_SSI_DISABILITY_CRITERIA_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.ssi_take_up import US_SSI_TAKE_UP_OUTPUT_COLUMNS
from microcosm.build.us_runtime.survivor_income import (
    US_FINANCIAL_ASSISTANCE_INPUT,
    US_SURVIVOR_AND_ASSISTANCE_INPUTS,
    us_financial_assistance_report,
    us_inputs_older_files_lack,
)
from microcosm.build.us_runtime.voluntary_filing import (
    US_VOLUNTARY_FILING_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.weeks_unemployed import (
    US_WEEKS_UNEMPLOYED_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.wic_claim import US_WIC_CLAIM_OUTPUT_COLUMNS
from microcosm.build.us_runtime.workers_compensation import (
    US_WORKERS_COMPENSATION_OUTPUT_COLUMNS,
)

__all__ = [
    "US_ASEC_REPORTED_RECEIPT_REQUIRED_INPUTS",
    "US_CGD_ROUTE_REQUIRED_INPUTS",
    "US_RELEASE_INPUT_COVERAGE_RESOURCE",
    "US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION",
    "POST_REFERENCE_ECPS_REQUIRED_INPUTS",
    "REFERENCE_ECPS_LAYER_RENAMES",
    "REFERENCE_ECPS_RETIRED_LAYERS",
    "RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS",
    "ListParameterEdit",
    "ReformCoverageProbe",
    "ReleaseInputColumn",
    "ReleaseInputCoverageManifest",
    "assert_release_input_coverage_manifest_current",
    "check_resolved_list_edit_target",
    "clear_installed_list_parameter_baseline_cache",
    "installed_list_parameter_baseline",
    "list_parameter_baseline",
    "list_parameter_pieces",
    "load_release_input_coverage_manifest",
    "project_ecps_parity_known_gap_names",
    "resolve_list_parameter_edit",
    "resolve_probe_parameter_changes",
    "us_ecps_parity_known_gaps_for",
    "us_release_input_coverage_gate",
    "us_release_input_coverage_required_columns",
    "us_release_input_coverage_reviewed_exclusions",
    "us_release_input_coverage_signal_counts",
    "us_release_reform_coverage_probes",
]

US_RELEASE_INPUT_COVERAGE_RESOURCE = "release_input_coverage_manifest.json"

#: Manifest schema version this loader reads. Version 2 declares a probe's
#: list-valued parameter changes as ``list_edits`` resolved against the
#: installed engine and forbids pinning a whole list in ``parameter_changes``;
#: version 1 manifests pinned lists and are refused with a regeneration hint.
US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION = 2

# The SHA-pinned incumbent predates the verified PolicyEngine-US 1.777.0 WIC
# input rename. Preserve its historical evidence bytes while projecting the
# retired name onto the live input leaf for the current release gate.
REFERENCE_ECPS_LAYER_RENAMES = {
    "would_claim_wic": "takes_up_wic_if_eligible",
}

# Reference layers whose engine input the pinned engine removed, each with the
# live layer that carries its amount. They are neither coverage requirements
# nor graded parity layers (a rename would merge them into a layer the
# reference already carries). policyengine-us removed the tax-unit
# first/second home mortgage interest legs (policyengine-us#9605); 2.2.1 read
# them only where no person-level home_mortgage_interest was reported, and the
# person-level layer carries the whole amount (ported from microcosm#1365).
REFERENCE_ECPS_RETIRED_LAYERS = MappingProxyType(
    {
        "first_home_mortgage_interest": "home_mortgage_interest",
        "second_home_mortgage_interest": "home_mortgage_interest",
    }
)

# The frozen reference artifact predates the retired pipeline's export of the
# pure FLSA overtime-premium input, OBBBA's distinct qualifying passenger-
# vehicle interest leaf, the final pipeline's five desired retirement-
# contribution inputs, its final SIPP-imputed SSI disability criterion, and
# the #282 capital-gain-distributions route split's Schedule-D leg.
# These are hard requirements because their shipped validation rows otherwise
# become structural zeroes.
POST_REFERENCE_ECPS_REQUIRED_INPUTS = frozenset(
    {
        "fsla_overtime_premium",
        "qualified_passenger_vehicle_loan_interest",
        "traditional_401k_contributions_desired",
        "roth_401k_contributions_desired",
        "traditional_ira_contributions_desired",
        "roth_ira_contributions_desired",
        "self_employed_pension_contributions_desired",
        "schedule_d_capital_gain_distributions",
        *US_SSI_DISABILITY_CRITERIA_OUTPUT_COLUMNS,
        # PolicyEngine/microcosm#451 items 1-2: the CDCC adult-care leg
        # (base-builder adult_care_inputs stage) and the section 162(l)
        # self-employed premium attribution (other_health_insurance_premiums
        # release stage). Structural zeros before these stages exist.
        "pre_subsidy_care_expenses",
        "is_incapable_of_self_care",
        "health_insurance_premiums",
        "is_self_employed",
        # PolicyEngine/microcosm#978 option 1: the three ASEC reported-receipt
        # inputs the base build derives (cps_carried) and the ACS local-area
        # transfer requires in its donor. Hard requirements so no national
        # default can ship without them and the local chain can stage from a
        # published donor instead of an unpublished receipt-qualified child.
        "receives_wic",
        "receives_snap",
        "receives_tanf",
        # The engine's one declared dataset source input
        # (policyengine_us.spm.DATASET_SOURCE_INPUTS): without it a 15-to-17-
        # year-old heading an SPM unit is unclassified and the whole
        # population's SPM measurement refuses (SPM_COMPOSITION_REQUIRED).
        # Written by the spm_independence_role base-builder stage from the
        # pinned Census ASEC person files; the certified default carries it
        # through the Build P source enrichment.
        *US_SPM_INDEPENDENCE_ROLE_OUTPUT_COLUMNS,
        # PolicyEngine/microcosm#719: the county-file person schema carries a
        # working indicator and industry with occupation on every record.
        # Written by the org_wages release stage from ASEC WEIND/WEMIND/WKSWORK
        # (ACS spine: native INDP/WKWN through the release predictor join).
        "detailed_industry_recode",
        "major_industry_recode",
        "worked_last_year",
        # PolicyEngine/microcosm#776: the immigration stage's entry clock.
        # Without it every person gets the engine default of 5 (past the
        # federal five-year bar), and policyengine-us#9732 removes that
        # default, so no national default may ship without it.
        "years_since_us_entry",
        # PolicyEngine/microcosm#1068: public DB pension leaves split from
        # private pensions using ASEC PEN_SC1/PEN_SC2 and PEN_VAL1/PEN_VAL2.
        # Hard requirements so no national default can silently drop public
        # pensions back to zero.
        "taxable_public_pension_income",
        "tax_exempt_public_pension_income",
        # Indiana and West Virginia use the code 3 subset of taxable public
        # pensions (PolicyEngine/microcosm#2173).
        "taxable_federal_pension_income",
        # PolicyEngine/microcosm#1239: the NIIT passive pass-through probe's
        # input. The reform-coverage smoke is a diagnostic (microcosm#2088),
        # so this gate is the structural check of every probe's binding
        # inputs.
        "passive_partnership_s_corp_income",
        # PolicyEngine/microcosm#876: without it nobody under 65 qualifies for
        # Medicare through disability.
        *US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS,
    }
)

# Populated inputs in the frozen reference that have been restored from their
# primary-source derivations. Keeping this separate from the post-reference
# additions lets the anti-rot check reject any future attempt to put a completed
# family back behind a reviewed exclusion.
RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS = frozenset(
    {
        "alimony_expense",
        "alimony_income",
        "casualty_loss",
        *US_CHILD_SUPPORT_OUTPUT_COLUMNS,
        *US_DISABILITY_BENEFITS_OUTPUT_COLUMNS,
        *US_WORKERS_COMPENSATION_OUTPUT_COLUMNS,
        *US_WEEKS_UNEMPLOYED_OUTPUT_COLUMNS,
        *US_WIC_CLAIM_OUTPUT_COLUMNS,
        *US_EDUCATOR_EXPENSE_OUTPUT_COLUMNS,
        *US_DOMESTIC_PRODUCTION_ALD_OUTPUT_COLUMNS,
        *US_OTHER_HEALTH_INSURANCE_NONCONSTANT_PERSON_COLUMNS,
        US_ESI_EMPLOYER_PREMIUM_COLUMN,
        *US_FARM_BUSINESS_INCOME_OUTPUT_COLUMNS,
        *US_FORM_4952_OUTPUT_COLUMNS,
        *US_CAPITAL_GAIN_DETAILS_OUTPUT_COLUMNS,
        *US_SALT_REFUND_OUTPUT_COLUMNS,
        *US_ENERGY_SUBSIDY_OUTPUT_COLUMNS,
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
        *US_SIPP_VEHICLE_OUTPUT_COLUMNS,
        *US_VOLUNTARY_FILING_OUTPUT_COLUMNS,
        *US_SIPP_HEAD_START_OUTPUT_COLUMNS,
        *US_SSI_TAKE_UP_OUTPUT_COLUMNS,
        *US_HOUSING_INPUTS_OUTPUT_COLUMNS,
        *US_MEDICARE_TAKE_UP_OUTPUT_COLUMNS,
        *US_PRIOR_YEAR_INCOME_PERSISTED_OUTPUT_COLUMNS,
        "investment_interest_expense",
        "spm_unit_pre_subsidy_childcare_expenses",
        "household_weight",
        "unreimbursed_business_employee_expenses",
        *US_QBI_OUTPUT_COLUMNS,
        *US_RELATIONSHIP_INPUTS_OUTPUT_COLUMNS,
        *US_RETIREMENT_DISTRIBUTION_OUTPUT_COLUMNS,
        # Required of every file built with their Census columns; a file built
        # before them is graded without (us_inputs_older_files_lack).
        *US_SURVIVOR_AND_ASSISTANCE_INPUTS,
    }
)

_US_PACKAGE = "microcosm.build.us"
_ECPS_PARITY_REFERENCE_RESOURCE = "ecps_parity_reference.json"

REQUIRED_STATUS = "required"
REVIEWED_EXCLUSION_STATUS = "reviewed_exclusion"
_VALID_STATUSES = frozenset({REQUIRED_STATUS, REVIEWED_EXCLUSION_STATUS})

#: The ``adds`` list of PolicyEngine-US ``ssi_countable_resources``: the asset
#: leaves SSI eligibility keys on. Per #368 these ship as hard requirements with
#: NO reviewed exclusion, so the coverage gate and the SSI reform probe both fail
#: until the asset stage is restored.
SSI_COUNTABLE_RESOURCE_ASSETS = (
    "bank_account_assets",
    "stock_assets",
    "bond_assets",
)

#: The two legs of the #282 capital-gain-distributions route split
#: (microcosm#462 / #361 remedy): the direct route reported on Form 1040 line 7
#: without Schedule D (``non_sch_d_capital_gains``, PUF E01100, the SOI Pub
#: 1304 Table 1.4 "capital gain distributions" concept) and the Schedule D
#: line 13 route (``schedule_d_capital_gain_distributions``, a memo component
#: of ``long_term_capital_gains`` written by the ``capital_gain_distributions``
#: source stage). The Build M live default shipped the direct leg 7.3x over
#: its SOI dollar target while the Schedule-D leg was absent from the export
#: entirely. Both ship as hard requirements with NO reviewed exclusion, so a
#: release whose export drops either route leg fails the coverage gate — red
#: on today's artifacts by design until the Build N rebuild carries the split
#: through.
US_CGD_ROUTE_REQUIRED_INPUTS = (
    "non_sch_d_capital_gains",
    "schedule_d_capital_gain_distributions",
)

#: The three ASEC reported-receipt inputs (PolicyEngine/microcosm#978 option
#: 1). PolicyEngine-US 2.2.1 declares all three as formula-less monthly boolean
#: inputs (default ``False``): ``receives_wic`` on person, ``receives_snap`` and
#: ``receives_tanf`` on spm_unit. The base build derives them from ASEC
#: (``cps_carried.derive_us_cps_carried_inputs``: WICYN, SPM_SNAPSUB, PAW_VAL/
#: PAW_TYP) and the ACS local-area transfer requires them in its donor
#: (``acs_transfer_donor_requirements``), but no national gate required them, so
#: the published default shipped without them and the local chain had to stage
#: from an unpublished receipt-qualified child (#972) that the publish contract
#: rightly refuses as a donor. All three ship as hard requirements with NO
#: reviewed exclusion, so a national release whose export drops or defaults any
#: of them fails the coverage gate. The published populace-us-2024-spm-20260915
#: default persists none of the three (its Build P parent predates the receipt
#: carry of #600), so the gate is red on it by design until a national build
#: persists them.
US_ASEC_REPORTED_RECEIPT_REQUIRED_INPUTS = (
    "receives_wic",
    "receives_snap",
    "receives_tanf",
)


@dataclass(frozen=True)
class ReleaseInputColumn:
    """One declared coverage-contract column.

    Attributes:
        name: The PolicyEngine-US input variable the release must persist.
        status: ``"required"`` (present + non-degenerate) or
            ``"reviewed_exclusion"`` (a tracked gap allowed to be absent).
        reason: Why the gap is accepted — required and non-empty for a reviewed
            exclusion, empty for a hard requirement.
        issue: The tracking issue owning the gap's closure — required for a
            reviewed exclusion.
        note: Optional free-text annotation (e.g. why an absent column is still
            a hard requirement).
    """

    name: str
    status: str
    reason: str = ""
    issue: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ReleaseInputColumn.name is required.")
        if self.status not in _VALID_STATUSES:
            raise ValueError(
                f"{self.name}: status must be one of {sorted(_VALID_STATUSES)}, "
                f"got {self.status!r}."
            )
        if self.status == REVIEWED_EXCLUSION_STATUS:
            if not self.reason:
                raise ValueError(
                    f"{self.name}: a reviewed exclusion needs a reason "
                    "(an undocumented exclusion is a silent zero with extra steps)."
                )
            if not self.issue:
                raise ValueError(
                    f"{self.name}: a reviewed exclusion needs a tracking issue."
                )


#: What a reform-coverage probe's weighted budget-measure total counts.
#: ``usd`` measures carry PolicyEngine-US's ``currency-USD`` unit;
#: ``persons`` measures are person-level booleans, whose weighted sum
#: counts people.
REFORM_COVERAGE_MEASURE_UNITS = frozenset({"usd", "persons"})


_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _iso_date(text: str) -> date | None:
    """``text`` as a calendar date if it is exactly ``YYYY-MM-DD``, else None.

    The pattern comes first because ``date.fromisoformat`` also accepts ISO
    week dates (``2024-W01-1``), which would not order as instant strings.
    """
    if not _ISO_DATE.fullmatch(text):
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


@dataclass(frozen=True)
class ListParameterEdit:
    """A declared change to a list-valued parameter, relative to its baseline.

    Pinning a whole list copies the engine's baseline as it stood when the probe
    was written, so any later engine change to that list is silently reverted
    by the reform (the 2026-09-28 TANF failure). An edit names only the items
    it changes; :func:`resolve_list_parameter_edit` applies it to the installed
    engine's baseline when the reform is built.

    Attributes:
        period: The bounded ``"YYYY-MM-DD.YYYY-MM-DD"`` range the edit applies
            over, as a ``Reform.from_dict`` period key. Resolution requires
            the baseline to be one list across the whole range.
        remove: Items to drop from the baseline; each must be in it.
        add: Items to append to the baseline; none may already be in it.
    """

    period: str
    remove: tuple[str, ...] = ()
    add: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        start, separator, stop = str(self.period).partition(".")
        start_date, stop_date = _iso_date(start), _iso_date(stop)
        if not separator or start_date is None or stop_date is None:
            raise ValueError(
                f"list edit period {self.period!r} must be a bounded "
                "'YYYY-MM-DD.YYYY-MM-DD' range: an open-ended edit would "
                "resolve against one baseline and apply across later ones."
            )
        if start_date > stop_date:
            raise ValueError(f"list edit period {self.period!r} starts after it stops.")
        for kind, items in (("remove", self.remove), ("add", self.add)):
            if not isinstance(items, tuple):
                raise ValueError(f"list edit {kind} must be a tuple of item names.")
            if any(not isinstance(item, str) or not item for item in items):
                raise ValueError(
                    f"list edit {kind} items must be non-empty strings, got "
                    f"{list(items)!r}."
                )
            duplicates = sorted({item for item in items if items.count(item) > 1})
            if duplicates:
                raise ValueError(f"list edit {kind} repeats {duplicates}.")
        if not self.remove and not self.add:
            raise ValueError("a list edit must remove or add at least one item.")
        both = sorted(set(self.remove) & set(self.add))
        if both:
            raise ValueError(f"list edit both removes and adds {both}.")

    @property
    def start(self) -> str:
        """The first instant of :attr:`period`."""
        return self.period.partition(".")[0]

    @property
    def stop(self) -> str:
        """The last instant of :attr:`period`."""
        return self.period.partition(".")[2]


#: ``baseline(path, edit) -> list`` — the baseline value an edit resolves on.
ListBaselineFn = Callable[[str, ListParameterEdit], Sequence[str]]


def resolve_list_parameter_edit(
    path: str, edit: ListParameterEdit, baseline: Sequence[str]
) -> list[str]:
    """Apply ``edit`` to the baseline list of the parameter at ``path``.

    Keeps the baseline's order, drops every removed item and appends the added
    items in their declared order, so the result is the baseline minus
    ``edit.remove`` plus ``edit.add``.

    Raises:
        ValueError: If the baseline is not a list of strings, a removed item is
            not in it, or an added item already is. Each means the declared
            edit no longer describes a change to the installed engine's list,
            so scoring it would test something other than what it declares.
    """
    if isinstance(baseline, (str, bytes)) or not isinstance(baseline, Sequence):
        raise ValueError(
            f"{path}: baseline value {baseline!r} is not a list; list edits "
            "apply only to list-valued parameters."
        )
    items = list(baseline)
    if any(not isinstance(item, str) for item in items):
        raise ValueError(
            f"{path}: baseline list {items!r} holds non-string items; list "
            "edits apply only to lists of names."
        )
    missing = [item for item in edit.remove if item not in items]
    present = [item for item in edit.add if item in items]
    if missing or present:
        problems = []
        if missing:
            problems.append(f"removes {missing}, which the baseline lacks")
        if present:
            problems.append(f"adds {present}, which the baseline already has")
        raise ValueError(
            f"{path} over {edit.period}: the list edit "
            + " and ".join(problems)
            + f" (installed baseline {items}). The engine's list has changed "
            "under the probe; re-declare the edit against it."
        )
    removed = set(edit.remove)
    return [item for item in items if item not in removed] + list(edit.add)


def _is_list(value: Any) -> bool:
    return not isinstance(value, (str, bytes)) and isinstance(value, Sequence)


def _list_leaf(parameters: Any, path: str) -> Any:
    try:
        parameter = parameters.get_child(path)
    except ValueError as error:
        raise ValueError(f"{path}: not a parameter of the engine ({error}).") from error
    if not callable(parameter) or not hasattr(parameter, "values_list"):
        raise ValueError(f"{path}: not a leaf parameter of the engine.")
    return parameter


def _refuse_edit_reaching_first_value(
    path: str, edit: ListParameterEdit, first: str | None, *, where: str
) -> None:
    # PolicyEngine-US's CountryTaxBenefitSystem applies its reforms once before
    # it backdates each parameter's first value to earlier years
    # (policyengine_us.tools.parameters.backdate_parameters) and once after.
    # An edit that starts on or before the list's first breakpoint at that
    # first pass becomes the list's first value, which the backdating then
    # copies outside the edit period.
    if first is not None and edit.start <= first:
        raise ValueError(
            f"{path}: the list edit period {edit.period} starts on or before "
            f"{first}, the list's first breakpoint {where}. PolicyEngine-US "
            "applies reforms before it backdates each parameter's first value "
            "to earlier years, so an edit that reaches the first value would "
            f"be backdated outside its period. Start the edit after {first}."
        )


def _first_breakpoint(parameter: Any) -> str | None:
    instants = [str(value_at.instant_str) for value_at in parameter.values_list]
    return min(instants) if instants else None


def list_parameter_pieces(
    parameters: Any, path: str, edit: ListParameterEdit
) -> list[tuple[str, Any]]:
    """The values a ``policyengine-core`` parameter takes over an edit's period.

    Args:
        parameters: The root parameter node of a tax-benefit system.
        path: The parameter's dotted path.
        edit: The edit whose period is read.

    Returns:
        ``(instant, value)`` for ``edit.start`` and for every breakpoint in
        ``(edit.start, edit.stop]`` where the value differs from the one
        before it, in date order. Each value holds from its instant to the
        next one (or to ``edit.stop``). Values need not be lists.

    Raises:
        ValueError: If ``path`` is not a leaf parameter, or the period starts
            on or before the parameter's first breakpoint (an edit there would
            become the first value, which PolicyEngine-US backdates).
    """
    parameter = _list_leaf(parameters, path)
    _refuse_edit_reaching_first_value(
        path, edit, _first_breakpoint(parameter), where="in the tree it is read from"
    )
    pieces = [(edit.start, parameter(edit.start))]
    breakpoints = sorted(
        {
            str(value_at.instant_str)
            for value_at in parameter.values_list
            if edit.start < str(value_at.instant_str) <= edit.stop
        }
    )
    for instant in breakpoints:
        value = parameter(instant)
        if value != pieces[-1][1]:
            pieces.append((instant, value))
    return pieces


def list_parameter_baseline(
    parameters: Any, path: str, edit: ListParameterEdit
) -> list[str]:
    """Read the list a ``policyengine-core`` parameter tree holds over an edit.

    Args:
        parameters: The root parameter node of a tax-benefit system.
        path: The list-valued parameter's dotted path.
        edit: The edit whose period the list must span.

    Returns:
        The list at ``edit.start``.

    Raises:
        ValueError: If ``path`` is not a leaf parameter, the period starts on or
            before its first breakpoint (:func:`list_parameter_pieces`), a value
            it takes inside ``edit.period`` is not a list, or the list changes
            inside the period (no single baseline to edit, so the edit must be
            split at each change, all of which the message names in date
            order).
    """
    pieces = list_parameter_pieces(parameters, path, edit)
    (start, baseline), *changed = pieces
    if not _is_list(baseline):
        raise ValueError(
            f"{path}: value {baseline!r} at {start} is not a list; list "
            "edits apply only to list-valued parameters."
        )
    for instant, value in changed:
        if not _is_list(value):
            raise ValueError(
                f"{path}: value {value!r} at {instant}, inside the list edit "
                f"period {edit.period}, is not a list; list edits apply only "
                "to list-valued parameters."
            )
    if changed:
        changes = [instant for instant, _ in changed]
        raise ValueError(
            f"{path}: the list changes at {', '.join(changes)}, inside the list "
            f"edit period {edit.period}; split the edit at "
            + ("that instant" if len(changes) == 1 else "each of those instants")
            + " so each part edits one baseline."
        )
    return list(baseline)


def check_resolved_list_edit_target(
    parameters: Any,
    path: str,
    edit: ListParameterEdit,
    *,
    baseline: Sequence[str],
    resolved: Sequence[str],
) -> None:
    """Refuse to apply a resolved list edit over a list it was not resolved on.

    Applying a resolved edit writes ``resolved`` over the whole period. That
    is safe exactly when every stretch of the period holds ``baseline`` (the
    edit replaces it, as declared) or ``resolved`` (an earlier application of
    the same edit, which the write repeats). Each stretch is checked on its
    own, so an earlier application over an overlapping period is accepted and
    the write extends it over the union of the periods.

    Raises:
        ValueError: If the period starts on or before the target's first
            breakpoint (:func:`list_parameter_pieces`), or any stretch holds
            another value; the message names the first such stretch, since
            writing ``resolved`` there would revert a change the resolution
            never saw.
    """
    accepted = (list(baseline), list(resolved))
    for instant, value in list_parameter_pieces(parameters, path, edit):
        if not (_is_list(value) and list(value) in accepted):
            raise ValueError(
                f"{path} was resolved against the baseline {list(baseline)} but "
                f"the system it is applied to holds {value!r} from {instant}, "
                f"inside {edit.period}; the resolved list would revert that "
                "difference."
            )


@functools.cache
def _installed_parameter_stages() -> tuple[Mapping[str, str], Any]:
    """The installed engine's first breakpoints at its first reform pass.

    Builds one PolicyEngine-US system per process (again after
    :func:`clear_installed_list_parameter_baseline_cache`) with a reform that records
    each leaf parameter's first breakpoint the first time the system applies
    it (before backdating), and returns those with the finished system's
    parameter tree, which the baseline lists are read from.
    """
    from policyengine_core.reforms import Reform
    from policyengine_us import CountryTaxBenefitSystem

    first_breakpoints: dict[str, str] = {}

    class _RecordFirstBreakpoints(Reform):
        def apply(self) -> None:
            if first_breakpoints:
                return
            for leaf in self.parameters.get_descendants():
                if getattr(leaf, "values_list", None):
                    first = _first_breakpoint(leaf)
                    if first is not None:
                        first_breakpoints[str(leaf.name)] = first

    system = CountryTaxBenefitSystem(reform=(_RecordFirstBreakpoints,))
    return first_breakpoints, system.parameters


def clear_installed_list_parameter_baseline_cache() -> None:
    """Drop the system :func:`installed_list_parameter_baseline` caches.

    The cache keeps a reformed PolicyEngine-US system's parameter tree until
    the process exits or this is called. A long run that needs it only at
    start-up calls this afterwards; the next call to
    :func:`installed_list_parameter_baseline` builds the system again.
    """
    _installed_parameter_stages.cache_clear()


def installed_list_parameter_baseline(path: str, edit: ListParameterEdit) -> list[str]:
    """The installed PolicyEngine-US baseline list an edit resolves against.

    Builds one tax-benefit system per process (see
    ``_installed_parameter_stages``), or again after
    :func:`clear_installed_list_parameter_baseline_cache`. Besides :func:`list_parameter_baseline`
    on its finished parameter tree, the edit must start after the list's
    first breakpoint at the system's first reform pass, so the system the
    scorer builds applies the edit to the same baseline it resolved on.

    Raises:
        ImportError: If PolicyEngine-US is not installed.
        ValueError: As :func:`list_parameter_baseline`, or if the edit starts on
            or before the list's first breakpoint at the first reform pass.
    """
    first_breakpoints, parameters = _installed_parameter_stages()
    _refuse_edit_reaching_first_value(
        path,
        edit,
        first_breakpoints.get(path),
        where="when the installed engine first applies reforms",
    )
    return list_parameter_baseline(parameters, path, edit)


def _pins_a_list(value: Any) -> bool:
    """Whether a ``parameter_changes`` entry holds a list at any depth."""
    if isinstance(value, (list, tuple)):
        return True
    if isinstance(value, Mapping):
        return any(_pins_a_list(item) for item in value.values())
    return False


@dataclass(frozen=True)
class ReformCoverageProbe:
    """A pinned reform whose zero score on the export signals a coverage hole.

    A reform that mechanically binds through named input leaves must move its
    budget measure. If it scores ~$0 on the release, the leaves it binds through
    are absent/degenerate — the same silent-zero failure the column gate catches,
    proven end-to-end against the engine.

    Attributes:
        id: Stable probe id.
        name: Human-readable reform description.
        parameter_changes: ``Reform.from_dict`` payload (country ``us``) for
            scalar changes. A list value is refused: pinning a whole list
            reverts any later engine change to it, so list changes go in
            ``list_edits``.
        list_edits: Declared edits to list-valued parameters, keyed by
            parameter path and resolved against the installed engine's
            baseline when the reform is built
            (:func:`resolve_probe_parameter_changes`). A probe has parameter
            changes or list edits (or both, on different paths), or else a
            ``neutralized_variable``.
        neutralized_variable: Input leaf neutralized by a
            structural reform when no parameter change isolates the leaf.
        budget_measure: The variable whose weighted total change is scored.
        measure_unit: What the budget measure's weighted total counts:
            ``"usd"`` (dollars, the default) or ``"persons"`` (people,
            for a person-level boolean measure). The smoke gate states
            ``min_abs_effect`` in this unit, and the engine half of
            :func:`assert_release_input_coverage_manifest_current` checks
            it against the measure's PolicyEngine-US metadata.
        effect_direction: ``"reform_minus_baseline"`` or
            ``"baseline_minus_reform"``.
        period: Optional probe-specific scoring year. OBBBA probes use 2026
            while the release's source-data period remains 2024.
        expected_sign: Required sign of the direction-normalized effect.
        binding_inputs: The input leaves the reform binds through; named in the
            failure so the fix target is explicit.
        min_abs_effect: The reform fails the smoke gate when the effect in its
            declared ``expected_sign`` direction is smaller than this floor.
            The floor sits above simulation noise and far below the plausible
            effect, so a structural zero or wrong-signed result fails.
        reason: Why a $0 here means a coverage hole (the mechanism).
        issue: Tracking issue for the restoration work.
    """

    id: str
    name: str
    parameter_changes: Mapping[str, Any]
    budget_measure: str
    binding_inputs: tuple[str, ...]
    min_abs_effect: float
    reason: str
    issue: str
    effect_direction: str = "reform_minus_baseline"
    period: int | None = None
    expected_sign: str = "positive"
    neutralized_variable: str | None = None
    measure_unit: str = "usd"
    list_edits: Mapping[str, ListParameterEdit] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("ReformCoverageProbe.id is required.")
        has_params = bool(self.parameter_changes) or bool(self.list_edits)
        has_neutralize = bool(self.neutralized_variable)
        if has_params == has_neutralize:
            raise ValueError(
                f"{self.id}: provide exactly one of parameter changes "
                "(parameter_changes and/or list_edits) or neutralized_variable."
            )
        if not isinstance(self.list_edits, Mapping):
            raise ValueError(
                f"{self.id}: list_edits must map parameter paths to "
                "ListParameterEdit values."
            )
        for path, periods in self.parameter_changes.items():
            if _pins_a_list(periods):
                raise ValueError(
                    f"{self.id}: parameter_changes pins a whole list for {path}. "
                    "A pinned list reverts any later engine change to it (the "
                    "2026-09-28 TANF failure); declare the items it removes or "
                    "adds in list_edits so it resolves against the installed "
                    "engine's baseline."
                )
        for path, edit in self.list_edits.items():
            if not isinstance(path, str) or not path:
                raise ValueError(
                    f"{self.id}: list_edits keys must be non-empty parameter "
                    f"paths, got {path!r}."
                )
            if not isinstance(edit, ListParameterEdit):
                raise ValueError(
                    f"{self.id}: list_edits[{path!r}] must be a ListParameterEdit."
                )
        overlap = sorted(set(self.parameter_changes) & set(self.list_edits))
        if overlap:
            raise ValueError(
                f"{self.id}: {overlap} appear in both parameter_changes and "
                "list_edits; give each parameter one definition."
            )
        if (
            self.neutralized_variable
            and self.neutralized_variable not in self.binding_inputs
        ):
            raise ValueError(
                f"{self.id}: neutralized_variable must be one of binding_inputs."
            )
        if not self.budget_measure:
            raise ValueError(f"{self.id}: budget_measure is required.")
        if self.effect_direction not in {
            "reform_minus_baseline",
            "baseline_minus_reform",
        }:
            raise ValueError(
                f"{self.id}: effect_direction must be 'reform_minus_baseline' or "
                "'baseline_minus_reform'."
            )
        if not (self.min_abs_effect > 0):
            raise ValueError(f"{self.id}: min_abs_effect must be positive.")
        if self.period is not None and self.period < 1990:
            raise ValueError(f"{self.id}: period must be a plausible year.")
        if self.expected_sign not in {"positive", "negative", "either"}:
            raise ValueError(
                f"{self.id}: expected_sign must be 'positive', 'negative', or 'either'."
            )
        if self.measure_unit not in REFORM_COVERAGE_MEASURE_UNITS:
            raise ValueError(
                f"{self.id}: measure_unit must be one of "
                f"{sorted(REFORM_COVERAGE_MEASURE_UNITS)}."
            )


def resolve_probe_parameter_changes(
    probe: ReformCoverageProbe,
    baseline: ListBaselineFn | None = None,
) -> dict[str, Any]:
    """The probe's full ``Reform.from_dict`` payload, list edits resolved.

    Args:
        probe: The probe to resolve.
        baseline: ``baseline(path, edit)`` returns the baseline list the edit
            applies to; defaults to the installed PolicyEngine-US
            (:func:`installed_list_parameter_baseline`).

    Returns:
        ``probe.parameter_changes`` plus ``{path: {edit.period: resolved}}``
        for every list edit.

    Raises:
        ValueError: Naming the probe, if a list edit does not fit its baseline
            (see :func:`resolve_list_parameter_edit`).
    """
    baseline = baseline or installed_list_parameter_baseline
    changes: dict[str, Any] = {
        path: dict(periods) if isinstance(periods, Mapping) else periods
        for path, periods in probe.parameter_changes.items()
    }
    for path, edit in probe.list_edits.items():
        try:
            resolved = resolve_list_parameter_edit(path, edit, baseline(path, edit))
        except ValueError as error:
            raise ValueError(f"reform-coverage probe {probe.id!r}: {error}") from error
        changes[path] = {edit.period: resolved}
    return changes


@dataclass(frozen=True)
class ReleaseInputCoverageManifest:
    """The full parsed coverage contract.

    Attributes:
        reference: Provenance of the reference eCPS the surface is derived from.
        columns: Every declared column, in name order.
        probes: The pinned reform-coverage probes.
        schema_version: Manifest schema version.
    """

    reference: Mapping[str, str]
    columns: tuple[ReleaseInputColumn, ...]
    probes: tuple[ReformCoverageProbe, ...] = ()
    schema_version: int = US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION
    _by_name: dict[str, ReleaseInputColumn] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        by_name: dict[str, ReleaseInputColumn] = {}
        for column in self.columns:
            if column.name in by_name:
                raise ValueError(f"Duplicate manifest column {column.name!r}.")
            by_name[column.name] = column
        probe_ids: set[str] = set()
        for probe in self.probes:
            if probe.id in probe_ids:
                raise ValueError(f"Duplicate reform coverage probe id {probe.id!r}.")
            probe_ids.add(probe.id)
        object.__setattr__(self, "_by_name", by_name)

    @property
    def declared_columns(self) -> frozenset[str]:
        """Every column the manifest declares (required + reviewed)."""
        return frozenset(self._by_name)

    @property
    def required_columns(self) -> frozenset[str]:
        """Columns that must be present and non-degenerate."""
        return frozenset(
            column.name for column in self.columns if column.status == REQUIRED_STATUS
        )

    @property
    def reviewed_exclusions(self) -> dict[str, str]:
        """Reviewed-exclusion columns as ``name -> reason``."""
        return {
            column.name: column.reason
            for column in self.columns
            if column.status == REVIEWED_EXCLUSION_STATUS
        }


def _resource_text(resource: str) -> str:
    candidate = Path(resource)
    if candidate.exists():
        return candidate.read_text(encoding="utf-8")
    return files(_US_PACKAGE).joinpath(resource).read_text(encoding="utf-8")


def _resource_payload(resource: str) -> Mapping[str, Any]:
    raw = json.loads(_resource_text(resource))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{resource}: expected a JSON object.")
    return raw


_LIST_EDIT_KEYS = frozenset({"period", "remove", "add"})


def _parse_list_edits(raw: Any, *, where: str) -> dict[str, ListParameterEdit]:
    """Parse a probe's ``list_edits`` JSON object into declared edits.

    An omitted ``list_edits`` reaches here as ``{}``; ``null`` is refused like
    any other non-object.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: list_edits must be a JSON object.")
    edits: dict[str, ListParameterEdit] = {}
    for path, raw_edit in raw.items():
        if not isinstance(raw_edit, Mapping):
            raise ValueError(f"{where}: list_edits[{path!r}] must be a JSON object.")
        unknown = sorted(set(raw_edit) - _LIST_EDIT_KEYS)
        if unknown:
            raise ValueError(
                f"{where}: list_edits[{path!r}] has unknown key(s) {unknown}; "
                f"expected {sorted(_LIST_EDIT_KEYS)}."
            )
        items: dict[str, tuple[str, ...]] = {}
        for kind in ("remove", "add"):
            value = raw_edit.get(kind, [])
            if not isinstance(value, list):
                raise ValueError(
                    f"{where}: list_edits[{path!r}].{kind} must be a JSON array."
                )
            items[kind] = tuple(value)
        try:
            edits[str(path)] = ListParameterEdit(
                period=str(raw_edit.get("period", "")),
                remove=items["remove"],
                add=items["add"],
            )
        except ValueError as error:
            raise ValueError(f"{where}: list_edits[{path!r}]: {error}") from error
    return edits


def load_release_input_coverage_manifest(
    resource: str = US_RELEASE_INPUT_COVERAGE_RESOURCE,
) -> ReleaseInputCoverageManifest:
    """Load and validate the release input-column coverage manifest.

    Raises:
        ValueError: If the schema version is not
            :data:`US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION`, the payload shape
            is wrong, a column has an unknown status, a reviewed exclusion is
            missing its reason or issue, a probe pins a whole list or declares a
            malformed list edit, or the declared column set is empty (a
            silently-empty manifest would make the coverage gate vacuous).
    """
    payload = _resource_payload(resource)

    schema_version = payload.get("schema_version", 1)
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ValueError(f"{resource}: 'schema_version' must be an integer.")
    if schema_version == 1:
        raise ValueError(
            f"{resource}: schema_version 1 is no longer read. It pinned "
            "list-valued probe parameters as whole lists, which revert any "
            "later engine change to those lists (the 2026-09-28 TANF failure); "
            f"schema_version {US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION} "
            "declares them as list_edits resolved against the installed "
            "engine. Regenerate the manifest with "
            "tools/build_us_release_input_coverage_manifest.py."
        )
    if schema_version != US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION:
        raise ValueError(
            f"{resource}: unsupported schema_version {schema_version}; this "
            "loader reads schema_version "
            f"{US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION}."
        )

    raw_reference = payload.get("reference")
    if not isinstance(raw_reference, Mapping):
        raise ValueError(f"{resource}: 'reference' must be a JSON object.")
    reference = {str(key): str(value) for key, value in raw_reference.items()}

    raw_columns = payload.get("columns")
    if not isinstance(raw_columns, Mapping) or not raw_columns:
        raise ValueError(
            f"{resource}: 'columns' must be a non-empty JSON object; a silently "
            "empty manifest would make the coverage gate vacuous."
        )
    columns: list[ReleaseInputColumn] = []
    for name, entry in sorted(raw_columns.items()):
        if not isinstance(entry, Mapping):
            raise ValueError(f"{resource}: column {name!r} must be a JSON object.")
        columns.append(
            ReleaseInputColumn(
                name=str(name),
                status=str(entry.get("status", "")),
                reason=str(entry.get("reason", "")),
                issue=str(entry.get("issue", "")),
                note=str(entry.get("note", "")),
            )
        )

    probes: list[ReformCoverageProbe] = []
    for raw_probe in payload.get("reform_coverage_probes", []) or []:
        if not isinstance(raw_probe, Mapping):
            raise ValueError(f"{resource}: each reform probe must be a JSON object.")
        parameter_changes = raw_probe.get("parameter_changes")
        if not isinstance(parameter_changes, Mapping):
            raise ValueError(
                f"{resource}: probe {raw_probe.get('id')!r} parameter_changes "
                "must be a JSON object."
            )
        list_edits = _parse_list_edits(
            raw_probe.get("list_edits", {}),
            where=f"{resource}: probe {raw_probe.get('id')!r}",
        )
        probes.append(
            ReformCoverageProbe(
                id=str(raw_probe.get("id", "")),
                name=str(raw_probe.get("name", "")),
                parameter_changes=dict(parameter_changes),
                list_edits=list_edits,
                budget_measure=str(raw_probe.get("budget_measure", "")),
                binding_inputs=tuple(
                    str(leaf) for leaf in raw_probe.get("binding_inputs", ())
                ),
                min_abs_effect=float(raw_probe.get("min_abs_effect", 0.0)),
                reason=str(raw_probe.get("reason", "")),
                issue=str(raw_probe.get("issue", "")),
                effect_direction=str(
                    raw_probe.get("effect_direction", "reform_minus_baseline")
                ),
                period=(
                    None
                    if raw_probe.get("period") is None
                    else int(raw_probe["period"])
                ),
                expected_sign=str(raw_probe.get("expected_sign", "positive")),
                neutralized_variable=(
                    None
                    if raw_probe.get("neutralized_variable") is None
                    else str(raw_probe["neutralized_variable"])
                ),
                measure_unit=str(raw_probe.get("measure_unit", "usd")),
            )
        )

    return ReleaseInputCoverageManifest(
        reference=reference,
        columns=tuple(columns),
        probes=tuple(probes),
        schema_version=schema_version,
    )


def us_release_input_coverage_required_columns() -> frozenset[str]:
    """The hard-required input columns from the shipped manifest."""
    return load_release_input_coverage_manifest().required_columns


def us_release_input_coverage_reviewed_exclusions() -> dict[str, str]:
    """The reviewed-exclusion register from the shipped manifest."""
    return load_release_input_coverage_manifest().reviewed_exclusions


def us_release_reform_coverage_probes() -> tuple[ReformCoverageProbe, ...]:
    """The pinned reform-coverage probes from the shipped manifest."""
    return load_release_input_coverage_manifest().probes


def _degenerate_columns(
    column_values: Mapping[str, Any],
    engine: Any,
) -> tuple[set[str], set[str]]:
    """Degenerate columns and the subset with no finite/non-null observations.

    Reuses :func:`microcosm.build.gates.default_valued_columns_gate`'s exact
    degeneracy classification (same scalar/enum comparison the degenerate-input
    gate uses) so "present but no signal" is judged identically everywhere.
    """
    from microcosm.build.gates import default_valued_columns_gate

    defaults = engine.default_values(sorted(column_values))
    classification = default_valued_columns_gate(column_values, defaults)
    return (
        set(classification.details["default_valued_columns"]),
        set(classification.details["no_observed_value_columns"]),
    )


def _coverage_present_values(frame: Any, relevant: set[str]) -> dict[str, Any]:
    """The values of every ``relevant`` column the export would persist."""

    present_values: dict[str, Any] = {}
    for entity in frame.entities:
        table = frame.table(entity)
        for column in table.columns:
            if column in relevant and column not in present_values:
                present_values[column] = table[column].to_numpy()

    # Frame weights are typed pipeline state, not ordinary table data. The US
    # adapter materializes this authoritative vector as ``household_weight``
    # when writing PolicyEngine H5, overwriting any redundant table column.
    # Mirror that export behavior here so the gate covers what is persisted.
    if "household_weight" in relevant:
        present_values.pop("household_weight", None)
        if "household" in frame.weighted_entities:
            present_values["household_weight"] = frame.weights_for("household").values
    return present_values


def us_release_input_coverage_signal_counts(
    frame: Any,
    engine: Any,
    *,
    manifest: ReleaseInputCoverageManifest | None = None,
) -> dict[str, int]:
    """Each present required column's count of records off the engine default.

    Counts the same values :func:`us_release_input_coverage_gate` grades, under
    its degeneracy comparison, so a count of zero is a column the gate calls
    degenerate. The release dry run uses the counts to bound whether an L0
    household selection could leave a required column degenerate on the export.
    """

    from microcosm.build.gates import non_default_record_count

    manifest = manifest or load_release_input_coverage_manifest()
    present_values = _coverage_present_values(frame, set(manifest.required_columns))
    defaults = engine.default_values(sorted(present_values))
    return {
        column: non_default_record_count(values, defaults[column])
        for column, values in sorted(present_values.items())
        if column in defaults
    }


def us_release_input_coverage_gate(
    frame: Any,
    engine: Any,
    *,
    manifest: ReleaseInputCoverageManifest | None = None,
) -> GateResult:
    """Build the named US release input-column coverage gate for an export frame.

    Every ``required`` manifest column must be persisted by ``frame`` as a key
    with at least one finite/non-null, non-default value; a required column that
    is absent or degenerate (no observations, or every value the engine default)
    fails the gate, and a reviewed exclusion whose column now carries signal is
    stale and fails too (#286 cannot-rot). Run on the calibrated export frame
    just before ``write_dataset``, it hard-fails the release like the export-mass
    parity gate. A required column that the frame was built before is graded as
    a reviewed exclusion, and the details give the reason under
    ``built_before``. The details also put the file's financial assistance from
    outside the household beside Census's published total, under
    ``reported_only``; that comparison never moves the verdict.

    Args:
        frame: The export :class:`microcosm.frame.Frame`.
        engine: A ``PolicyEngineUSEngine`` (for input-variable defaults).
        manifest: Override the shipped manifest (tests).

    Returns:
        The ``"us_release_input_coverage"`` gate result.
    """
    manifest = manifest or load_release_input_coverage_manifest()
    built_before = {
        column: reason
        for column, reason in us_inputs_older_files_lack(frame).items()
        if column in manifest.required_columns
    }
    required = manifest.required_columns - built_before.keys()
    reviewed = {**manifest.reviewed_exclusions, **built_before}
    present_values = _coverage_present_values(frame, required | set(reviewed))
    degenerate, no_observed = _degenerate_columns(present_values, engine)
    gate = input_column_coverage_gate(
        present_values.keys(),
        required_columns=required,
        degenerate_columns=degenerate,
        no_observed_columns=no_observed,
        reviewed_exclusions=reviewed,
        name="us_release_input_coverage",
    )
    details = dict(gate.details)
    if built_before:
        details["built_before"] = built_before
    outside_help = us_financial_assistance_report(frame)
    if outside_help is not None:
        details["reported_only"] = {US_FINANCIAL_ASSISTANCE_INPUT: outside_help}
    return replace(gate, details=details)


def us_ecps_parity_known_gaps_for(frame: Any) -> tuple[ParityKnownGap, ...] | None:
    """The eCPS parity gaps of a file older than some of its layers.

    A file built before survivor income and financial assistance were fetched
    can't populate either layer, so each is a known gap of that file, with the
    reason, beside the register's. ``None`` for a file built since: the register
    alone, which the gate loads itself.
    """

    older = us_inputs_older_files_lack(frame)
    if not older:
        return None
    return (
        *load_ecps_parity_known_gaps(),
        *(
            ParityKnownGap(
                variable=column, reason=reason, issue="PolicyEngine/microcosm#38"
            )
            for column, reason in older.items()
        ),
    )


def _coverage_engine() -> Any | None:
    """A PolicyEngine-US adapter for graph checks, or ``None`` if absent.

    Mirrors the validation-leaf registry's lazy engine: succeeds without the
    ``[us]`` extra and treats a missing extra at call time as ``None``, so the
    manifest consistency check is a no-op off-build and runs live where the
    extra is installed (the build).
    """
    try:
        from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine
    except ImportError:
        return None
    try:
        return PolicyEngineUSEngine()
    except Exception:  # pragma: no cover - defensive
        return None


def _probe_measure_drift(engine: Any, probe: ReformCoverageProbe) -> list[str]:
    """Why ``probe``'s budget measure disagrees with its ``measure_unit``.

    Empty when the measure is a live PolicyEngine-US variable of the declared
    unit: a ``currency-USD`` variable for ``usd``, a person-level boolean for
    ``persons``.
    """
    try:
        metadata = engine.variable_metadata(probe.budget_measure)
        unit = engine.variable_unit(probe.budget_measure)
    except ValueError:
        return [
            f"probe {probe.id!r}: budget_measure {probe.budget_measure!r} is "
            "not a PolicyEngine-US variable."
        ]
    if probe.measure_unit == "persons":
        if (metadata.entity, metadata.dtype) != ("person", "bool"):
            return [
                f"probe {probe.id!r}: measure_unit 'persons' counts people, so "
                "its budget_measure must be a person-level boolean; "
                f"{probe.budget_measure!r} is a {metadata.dtype} on "
                f"{metadata.entity}."
            ]
    elif unit != "currency-USD":
        return [
            f"probe {probe.id!r}: measure_unit 'usd' needs a dollar "
            f"budget_measure; {probe.budget_measure!r} declares unit {unit!r}."
        ]
    return []


def _ecps_populated_layers() -> frozenset[str]:
    payload = _resource_payload(_ECPS_PARITY_REFERENCE_RESOURCE)
    shares = payload.get("nonzero_shares")
    if not isinstance(shares, Mapping) or not shares:
        raise ValueError(
            f"{_ECPS_PARITY_REFERENCE_RESOURCE}: 'nonzero_shares' must be a "
            "non-empty JSON object."
        )
    # A layer whose engine input the pinned engine retired is not a
    # requirement; its live successor is graded in its place.
    historical = {
        str(name)
        for name, share in shares.items()
        if float(share) > 0.0 and str(name) not in REFERENCE_ECPS_RETIRED_LAYERS
    }
    projected = {REFERENCE_ECPS_LAYER_RENAMES.get(name, name) for name in historical}
    if len(projected) != len(historical):
        raise ValueError(
            f"{_ECPS_PARITY_REFERENCE_RESOURCE}: reference-layer rename "
            "projection collides with another populated input."
        )
    return frozenset(projected)


def project_ecps_parity_known_gap_names(names: Iterable[str]) -> dict[str, str]:
    """Resolve eCPS parity known-gap names onto the live layers they exempt.

    ``ecps_parity_known_gaps.json`` may name a gap by the pinned reference's
    historical spelling (``would_claim_wic``), while every consumer grades the
    reference under the live names projected through
    ``REFERENCE_ECPS_LAYER_RENAMES``. An unprojected historical entry would
    exempt no live layer and slip past every guard keyed on live names, so the
    parity gate, the coverage-manifest generator, the restored-input anti-rot
    check and the cross-register check all resolve register names here.

    Returns:
        ``{live_name: register_name}`` in input order, keeping each entry's
        register spelling for provenance.

    Raises:
        ValueError: If two register names resolve onto one live layer. Like two
            reference layers, two exemptions are never merged: the register
            must say once which reason and issue own the gap.
    """
    projected: dict[str, str] = {}
    for name in names:
        register_name = str(name)
        live = REFERENCE_ECPS_LAYER_RENAMES.get(register_name, register_name)
        if live in projected:
            raise ValueError(
                f"eCPS parity known-gap exemption {register_name!r} projects onto "
                f"{live!r}, which register entry {projected[live]!r} already "
                "exempts; the rename register would merge two exemptions."
            )
        projected[live] = register_name
    return projected


def _registered_as(live: str, register_name: str) -> str:
    """A live layer name, suffixed with its register spelling when renamed."""
    if register_name == live:
        return live
    return f"{live} (registered as {register_name!r})"


def assert_release_input_coverage_manifest_current(
    *,
    engine: Any | None = None,
    manifest: ReleaseInputCoverageManifest | None = None,
    parity_known_gaps: Iterable[str] | None = None,
    list_baseline: ListBaselineFn | None = None,
) -> None:
    """Fail if the coverage manifest has drifted from its authoritative sources.

    Checked against the checked-in facts (always) and the live engine graph
    (when available):

    - The declared columns must equal the reference eCPS populated input surface
      (``ecps_parity_reference.json``), projected through reviewed upstream
      input renames, plus the explicit post-reference inputs required by shipped
      reform probes. A change to either surface must be reflected here.
    - The three SSI countable-resource asset inputs must be ``required`` with no
      reviewed exclusion — the #368 red-gate guarantee cannot be quietly undone.
    - The three ASEC reported-receipt inputs (``receives_wic``,
      ``receives_snap``, ``receives_tanf``) must be ``required`` with no
      reviewed exclusion — #978 option 1: a national default that drops them
      cannot serve as the ACS local-area donor.
    - No restored reference input may sit in the eCPS parity known-gap register
      (``ecps_parity_known_gaps.json``, or ``parity_known_gaps`` names when
      given) under either its live or its historical spelling: the parity gate
      honours both, so a restored input filed as a gap would be exempted there
      even while this manifest still requires it.
    - Every declared column must be a real PolicyEngine-US input leaf, every
      probe's ``binding_inputs`` must be live input leaves, and every probe's
      ``budget_measure`` must be a live variable in its ``measure_unit``
      (``currency-USD`` for ``usd``, a person-level boolean for
      ``persons``), so the contract cannot guard names the engine no longer
      has or state a floor in the wrong unit.
    - Every probe's ``list_edits`` must resolve against the engine's baseline
      lists, so a removed item the engine dropped (or an added item it now
      carries) fails here, before calibration, rather than in the post-export
      smoke.

    A no-op for the engine-graph half when no engine is available (the workspace
    test environment); the checked-in-facts half always runs. List edits resolve
    through ``list_baseline`` when given, else against the installed
    PolicyEngine-US when the engine was discovered here (``engine=None``); an
    explicitly injected engine without ``list_baseline`` skips them.

    Raises:
        ValueError: Naming every drift found, or if two parity known-gap names
            resolve onto one live layer.
    """
    manifest = manifest or load_release_input_coverage_manifest()
    if parity_known_gaps is None:
        parity_known_gaps = tuple(gap.variable for gap in load_ecps_parity_known_gaps())
    parity_gap_layers = project_ecps_parity_known_gap_names(parity_known_gaps)
    failures: list[str] = []

    declared = set(manifest.declared_columns)
    surface = set(_ecps_populated_layers()) | set(POST_REFERENCE_ECPS_REQUIRED_INPUTS)
    missing_from_manifest = sorted(surface - declared)
    extra_in_manifest = sorted(declared - surface)
    if missing_from_manifest:
        failures.append(
            "manifest is missing reference eCPS populated input column(s) "
            f"{missing_from_manifest}; regenerate with "
            "tools/build_us_release_input_coverage_manifest.py."
        )
    if extra_in_manifest:
        failures.append(
            "manifest declares column(s) neither populated by the reference "
            "eCPS nor documented as post-reference required inputs "
            f"{extra_in_manifest}; regenerate the manifest."
        )

    required = manifest.required_columns
    reviewed = set(manifest.reviewed_exclusions)
    for asset in SSI_COUNTABLE_RESOURCE_ASSETS:
        if asset in reviewed:
            failures.append(
                f"{asset}: SSI countable-resource asset input is a reviewed "
                "exclusion, but #368 requires it be a hard requirement with no "
                "exclusion so the gate fails until the asset stage is restored."
            )
        elif asset not in required:
            failures.append(
                f"{asset}: SSI countable-resource asset input must be a "
                "required manifest column (#368)."
            )

    for route_leg in US_CGD_ROUTE_REQUIRED_INPUTS:
        if route_leg in reviewed:
            failures.append(
                f"{route_leg}: capital-gain-distributions route leg is a "
                "reviewed exclusion, but #462 requires both #282 route legs "
                "be hard requirements with no exclusion so a release that "
                "drops either route from the export fails the coverage gate."
            )
        elif route_leg not in required:
            failures.append(
                f"{route_leg}: capital-gain-distributions route leg must be a "
                "required manifest column (#462)."
            )

    for receipt_input in US_ASEC_REPORTED_RECEIPT_REQUIRED_INPUTS:
        if receipt_input in reviewed:
            failures.append(
                f"{receipt_input}: ASEC reported-receipt input is a reviewed "
                "exclusion, but #978 requires all three receipt inputs be hard "
                "requirements with no exclusion so a national default cannot "
                "ship without the columns the ACS local-area donor needs."
            )
        elif receipt_input not in required:
            failures.append(
                f"{receipt_input}: ASEC reported-receipt input must be a "
                "required manifest column (#978)."
            )

    for column in RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS:
        if column in reviewed:
            failures.append(
                f"{column}: restored reference eCPS input cannot return to a "
                "reviewed exclusion."
            )
        elif column not in required:
            failures.append(
                f"{column}: restored reference eCPS input must remain required."
            )
    for column in sorted(
        RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS & parity_gap_layers.keys()
    ):
        failures.append(
            f"{_registered_as(column, parity_gap_layers[column])}: restored "
            "reference eCPS input cannot return to the parity known-gap "
            "register (ecps_parity_known_gaps.json); the parity gate would "
            "exempt it."
        )

    if engine is None:
        engine = _coverage_engine()
        if list_baseline is None:
            list_baseline = installed_list_parameter_baseline
    if engine is not None:
        try:
            input_variables = set(engine.variables())
        except ImportError:
            input_variables = None
        if input_variables is not None:
            non_leaves = sorted(declared - input_variables)
            if non_leaves:
                failures.append(
                    "manifest declares column(s) that are not PolicyEngine-US "
                    f"input leaves (formula-owned or unknown): {non_leaves}."
                )
            for probe in manifest.probes:
                bad_inputs = sorted(set(probe.binding_inputs) - input_variables)
                if bad_inputs:
                    failures.append(
                        f"probe {probe.id!r}: binding_inputs are not "
                        f"PolicyEngine-US input leaves: {bad_inputs}."
                    )
                failures.extend(_probe_measure_drift(engine, probe))
            if list_baseline is not None:
                for probe in manifest.probes:
                    if not probe.list_edits:
                        continue
                    try:
                        resolve_probe_parameter_changes(probe, list_baseline)
                    except ValueError as error:
                        failures.append(str(error))

    if failures:
        raise ValueError(
            "US release input-column coverage manifest has drifted:\n"
            + "\n".join(f"  - {line}" for line in failures)
        )
