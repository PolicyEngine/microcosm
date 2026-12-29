"""The columns a household-batched policyengine-us pass can read.

``microcosm.build.household_pass_reuse`` reuses a pass's values for
households whose input columns are unchanged. For policyengine-us those
columns are every variable the pass's variable can read, the variable itself
included, because a stored column replaces a formula. The list starts from
the static dependency graph
(``PolicyEngineUSVariableMetadataIndex.variable_dependency_closure``: every
variable its formulas read through ``entity(...)``, ``add`` and similar
calls, on any branch and in any period). That graph does not follow some
reads, so the list adds, until nothing new appears:

* every string in a listed variable's class source, or among its formula
  functions' constants and closure values, that names an engine variable,
  with each such variable's own graph. That covers
  ``simulation.get_branch(...).calculate("...")``,
  ``simulation.get_holder("...")``, ``all_of_variables([...])`` and formulas
  generated at import without a class source (the state flags such as ``CA``
  read ``state_code_str`` this way);
* each listed variable's ``defined_for`` variable (state programs name their
  state flag as a ``StateCode`` member, not a string);
* every string that names an engine variable in the module-level helper
  functions a listed formula calls by name, and in the helpers those call,
  with each such variable's own graph. A helper is a function whose code is in
  the engine's own source files, so this covers the helpers a variable file
  defines, which policyengine-core loads under a generated module name.
  policyengine-us 2.145.3 computes the charitable deduction's ceilings, the
  capital gains tax and the self-employed health insurance limit in such
  helpers (``add(tax_unit, period, ["resolved_charitable_..."])``);
* every engine variable in a parameter list that a listed formula, or a helper
  it calls, names by its path, with each such variable's own graph. From
  policyengine-us 2.239.23 the choice to itemize compares Maryland's tax, whose
  nonrefundable credits are the ones
  ``gov.states.md.tax.income.credits.non_refundable`` lists; a helper reads
  them from that list one by one. The rule takes every dated version of a
  list, and does not follow a path step the formula computes
  (``p.sources[state]``).

A string that names a variable without reading it only adds a column to the
digest, which can rerun a household but never reuses a wrong value.

The helpers' reads leave out the behavioral-response measurements
(``_BEHAVIORAL_RESPONSE_READS``): ``get_behavioral_response_measurements``,
``calculate_income_lsr_effect`` and ``calculate_substitution_lsr_effect`` read
them only when the simulation has a baseline branch and nonzero elasticities,
and a pass builds no reform. ``test_us_household_pass_inputs.py`` pins that
set, so an engine whose helpers read another variable outside the list fails
until it is reviewed.
"""

from __future__ import annotations

import ast
import enum
import inspect
import textwrap
import types
from functools import cache
from pathlib import Path

from microcosm.build.household_pass_reuse import HouseholdPassInputs, PassInputColumn
from microcosm.frame.adapters.policyengine_us import PolicyEngineUSVariableMetadataIndex

__all__ = ["us_household_pass_inputs"]

#: Variables the engine's helpers name that the list leaves out: the
#: behavioral-response measurements, which the helpers read only when the
#: simulation has a baseline branch and nonzero elasticities.
_BEHAVIORAL_RESPONSE_READS = frozenset(
    {
        "household_net_income",
        "income_elasticity",
        "marginal_tax_rate",
        "marginal_tax_rate_on_capital_gains",
        "substitution_elasticity",
    }
)


def _stored_default(definition) -> object:
    """The default as a dataset stores it: Enum members by name."""

    default = definition.default_value
    if isinstance(default, enum.Enum):
        return default.name
    return default


def _absent_reads_default(definition) -> bool:
    """Whether a stored default gives the engine the same input as no column.

    Not for a variable the engine computes (a formula, or an ``adds`` or
    ``subtracts`` sum): a stored value replaces it. Not for a nonzero numeric
    default either: the engine uprates a stored value it reads at a later
    period and divides a yearly value into months, while an absent column
    reads the default unchanged.
    """

    computed = (
        bool(definition.formulas)
        or bool(getattr(definition, "adds", None))
        or bool(getattr(definition, "subtracts", None))
    )
    if computed:
        return False
    if definition.value_type in (int, float):
        return definition.default_value == 0
    return True


def us_household_pass_inputs(
    variable: str,
    *,
    metadata_index: PolicyEngineUSVariableMetadataIndex,
    system,
) -> HouseholdPassInputs:
    """Every engine variable ``variable``'s pass can read, with its table.

    ``system`` is the installed policyengine-us tax-benefit system; it gives
    each variable's entity, default and whether it has a formula. Graph nodes
    the system does not define (a few parameter paths the static index reads
    as names) are left out, because the engine reads no column by those names.
    """

    closure = metadata_index.variable_dependency_closure(variable)
    names = _readable_variables(variable, metadata_index=metadata_index, system=system)
    columns = tuple(
        PassInputColumn(
            name=name,
            entity=system.variables[name].entity.key,
            default=_stored_default(system.variables[name]),
            absent_reads_default=_absent_reads_default(system.variables[name]),
        )
        for name in names
    )
    return HouseholdPassInputs(
        variable=variable,
        columns=columns,
        description=(
            f"policyengine-us {closure.engine_version}: {len(columns)} variables "
            f"{variable} can read (dependency graph sha256 {closure.sha256}, "
            "with string, helper and defined_for reads)"
        ),
    )


def _graph_variables(
    name: str, *, metadata_index: PolicyEngineUSVariableMetadataIndex, system
) -> set[str]:
    try:
        closure = metadata_index.variable_dependency_closure(name)
    except ValueError:
        # A variable the static index does not define (one generated at
        # import) has no graph to add; its own name is still listed.
        return {name}
    return {
        node
        for node in (*closure.input_leaves, *closure.formula_nodes)
        if node in system.variables
    }


@cache
def _class_string_constants(variable_class: type) -> frozenset[str]:
    try:
        source = inspect.getsource(variable_class)
    except (OSError, TypeError):
        # A class generated at import has no class source; its formula
        # functions' constants are read in _formula_strings.
        return frozenset()
    return frozenset(
        node.value
        for node in ast.walk(ast.parse(textwrap.dedent(source)))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )


def _code_strings(code: types.CodeType) -> set[str]:
    strings = set()
    for constant in code.co_consts:
        if isinstance(constant, str):
            strings.add(constant)
        elif isinstance(constant, types.CodeType):
            strings |= _code_strings(constant)
    return strings


def _formula_strings(definition) -> set[str]:
    """Strings among the formula functions' constants and closure values."""

    strings: set[str] = set()
    for formula in definition.formulas.values():
        code = getattr(formula, "__code__", None)
        if code is not None:
            strings |= _code_strings(code)
        for cell in getattr(formula, "__closure__", None) or ():
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if isinstance(value, str):
                strings.add(value)
            elif isinstance(value, (list, tuple, set, frozenset)):
                strings |= {item for item in value if isinstance(item, str)}
    return strings


@cache
def _engine_source_root() -> Path:
    import policyengine_us

    return Path(policyengine_us.__file__).resolve().parent


@cache
def _in_engine_source(filename: str) -> bool:
    return Path(filename).resolve().is_relative_to(_engine_source_root())


def _code_names(code: types.CodeType) -> set[str]:
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= _code_names(constant)
    return names


def _helpers(definition) -> set[types.FunctionType]:
    """The engine helpers the formulas call by name, recursively."""

    pending = [
        getattr(formula, "__globals__", {}).get(name)
        for formula in definition.formulas.values()
        if getattr(formula, "__code__", None) is not None
        for name in _code_names(formula.__code__)
    ]
    helpers: set[types.FunctionType] = set()
    while pending:
        helper = pending.pop()
        if (
            not isinstance(helper, types.FunctionType)
            or helper in helpers
            or not _in_engine_source(helper.__code__.co_filename)
        ):
            continue
        helpers.add(helper)
        pending.extend(
            helper.__globals__.get(name) for name in _code_names(helper.__code__)
        )
    return helpers


def _parameter_list_strings(definition, helpers, system) -> set[str]:
    """Strings in the parameter lists the formulas and ``helpers`` name.

    A path such as ``parameters(period).gov.states.md.tax``, whether written
    whole or through local variables, leaves each of its steps among the
    functions' attribute names. This walks the parameter tree down the
    children with those names, so it can also take a list no one path spells,
    which only adds columns.
    """

    steps: set[str] = set()
    for function in (*definition.formulas.values(), *helpers):
        code = getattr(function, "__code__", None)
        if code is not None:
            steps |= _code_names(code)
    strings: set[str] = set()
    pending = [system.parameters]
    while pending:
        node = pending.pop()
        children = getattr(node, "children", None)
        if children is not None:
            pending.extend(children[step] for step in steps & children.keys())
            continue
        for dated in getattr(node, "values_list", ()):
            if isinstance(dated.value, (list, tuple)):
                strings |= {item for item in dated.value if isinstance(item, str)}
    return strings


def _extra_reads(definition, system) -> set[str]:
    """Variables ``definition`` reads that its static graph may not show."""

    reads = {
        value
        for value in (
            _class_string_constants(type(definition)) | _formula_strings(definition)
        )
        if value in system.variables
    }
    helpers = _helpers(definition)
    helper_strings = {
        value for helper in helpers for value in _code_strings(helper.__code__)
    }
    reads |= {
        value
        for value in helper_strings
        if value in system.variables and value not in _BEHAVIORAL_RESPONSE_READS
    }
    reads |= {
        value
        for value in _parameter_list_strings(definition, helpers, system)
        if value in system.variables
    }
    defined_for = getattr(definition, "defined_for", None)
    if defined_for is not None:
        reads.add(getattr(defined_for, "name", defined_for))
    reads.discard(definition.name)
    return {read for read in reads if read in system.variables}


def _readable_variables(
    variable: str, *, metadata_index: PolicyEngineUSVariableMetadataIndex, system
) -> list[str]:
    names = _graph_variables(variable, metadata_index=metadata_index, system=system)
    names.add(variable)
    pending = sorted(names)
    while pending:
        definition = system.variables[pending.pop()]
        for read in sorted(_extra_reads(definition, system) - names):
            added = {read} | _graph_variables(
                read, metadata_index=metadata_index, system=system
            )
            pending.extend(sorted(added - names))
            names |= added
    return sorted(names)
