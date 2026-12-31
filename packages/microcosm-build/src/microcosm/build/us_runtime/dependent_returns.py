"""Transient IRS returns for dependents. The population frame stays intact."""

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.acs_transfer import acs_tax_unit_head_or_spouse
from microcosm.build.us_runtime.fiscal_targets import (
    SOI_DIFFERENCE_CONCEPTS,
    SOI_VARIABLE_MAP,
    soi_difference_concept_values,
)
from microcosm.frame import Frame

# Select by engine input so signed totals, positive and negative legs and
# indicators use the same people. Keep the registry itself independent of mode.
RETURN_VARIABLES = frozenset(
    """
    adjusted_gross_income employment_income taxable_interest_income
    tax_exempt_interest_income ordinary_dividend_income qualified_dividend_income
    taxable_ira_distributions taxable_pension_income unemployment_compensation
    capital_gains capital_losses non_sch_d_capital_gains limited_capital_loss
    total_self_employment_income tax_unit_partnership_s_corp_income
    partnership_income s_corp_income rental_income rent_and_royalty_net_income
    estate_income traditional_ira_deduction taxable_income income_tax_before_credits
    """.split()
)
RETURN_SOURCES = {
    key for key, variable in SOI_VARIABLE_MAP.items() if variable in RETURN_VARIABLES
} | {"count", "income_tax_after_nonrefundable_credits"}


def head_or_spouse(frame):
    person = frame.person
    if "tax_unit_role_input" not in person:
        raise ValueError("Separate dependent returns require tax_unit_role_input.")
    adults, invalid = acs_tax_unit_head_or_spouse(
        person.tax_unit_role_input, person.person_tax_unit_id
    )
    if invalid.any():
        raise ValueError("invalid tax unit roles")
    return adults


def separate(frame, dependent, retained, *, standard_only=False):
    # Only the tax-unit links change. Never inherit a claimant's unit inputs.
    person = frame.person.copy()
    # Medicaid claims still point to the original tax units.
    original = frame.table("tax_unit").tax_unit_id.to_numpy(dtype=np.int64)
    added = original.max(initial=0) + np.arange(1, dependent.sum() + 1)
    ids = np.concatenate((original, added))
    links = person.person_tax_unit_id.to_numpy(dtype=np.int64, copy=True)
    links[dependent] = added
    person["person_tax_unit_id"] = links
    person["tax_unit_role_input"] = np.where(
        dependent, "HEAD", person.tax_unit_role_input
    )
    for flag in (
        "claimable_as_dependent_on_another_return",
        "claimed_as_dependent_on_another_return",
    ):
        person[flag] = dependent | person.get(flag, False)
    for name in retained:
        if name in person:
            person[name] = person[name].mask(dependent, 0)
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables.update(person=person, tax_unit=pd.DataFrame({"tax_unit_id": ids}))
    if standard_only:
        # Only the appended units are read from this simulation.
        tables["tax_unit"]["tax_unit_itemizes"] = False
    return Frame(tables, frame.schema, {"household": frame.weights_for("household")})


def components(frame, sim, sources, year, adults=None):
    """Raw values before any sign, indicator or geography operation."""
    system = sim.tax_benefit_system
    positions = pd.Index(frame.table("tax_unit").tax_unit_id).get_indexer(
        frame.person.person_tax_unit_id
    )

    def values(variable):
        if adults is not None and variable == "tax_unit_partnership_s_corp_income":
            # This unit variable sums even the dependents' K-1s.
            (variable,) = system.variables[variable].adds
        if variable == "rent_and_royalty_net_income":
            raw = np.asarray(sim.calculate("rental_income", period=year)) + np.asarray(
                sim.calculate("farm_rent_income", period=year)
            )
        else:
            raw = np.asarray(sim.calculate(variable, period=year))
            if system.variables[variable].entity.key == "tax_unit":
                return raw.astype(float)
        if adults is not None:
            raw = np.where(adults, raw, 0)
        return np.bincount(positions, weights=raw, minlength=frame.n("tax_unit"))

    result = {"count": np.ones(frame.n("tax_unit"))}
    for source in dict.fromkeys(sources):
        if source in SOI_DIFFERENCE_CONCEPTS:
            result[source] = soi_difference_concept_values(
                *(values(v) for v in SOI_DIFFERENCE_CONCEPTS[source])
            )
        elif source != "count":
            result[source] = values(SOI_VARIABLE_MAP[source])
    return result


def own_returns(frame, simulation, year, share, simulate):
    """Append one unit per dependent with income, preserving person order."""
    dependent = ~head_or_spouse(frame)
    if not dependent.any():
        return None
    system = simulation.tax_benefit_system
    irs = system.parameters(str(year)).gov.irs
    has_income = np.zeros(len(dependent), dtype=bool)
    for variable in set(irs.gross_income.sources) | {
        "employment_income",
        "taxable_ira_distributions",
        "unemployment_compensation",
        "social_security",
        "partnership_income",
        "s_corp_income",
    }:
        if system.variables[variable].entity.key == "person":
            has_income |= np.asarray(simulation.calculate(variable, period=year)) != 0
    dependent &= has_income
    if not dependent.any():
        return None
    singles = separate(
        frame,
        dependent,
        irs.ald.filer_amounts_recorded_on_dependents,
        standard_only=True,
    )
    own = simulate(singles)
    units = slice(frame.n("tax_unit"), None)
    required = np.asarray(
        own.calculate("tax_unit_is_required_to_file", period=year), dtype=bool
    )[units]
    wages = np.asarray(own.calculate("employment_income", period=year))[dependent]
    draws = stable_identity_uniforms(
        frame.person.person_id.to_numpy()[dependent],
        seed=0,
        salt="dependent-voluntary-filing",
    )
    return singles, own, units, required | ((wages > 0) & (draws < share))
