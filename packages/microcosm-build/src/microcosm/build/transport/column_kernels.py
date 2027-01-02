"""Column kernels for transported concepts, units, receipts and scenarios.

Structured parameters are canonical JSON, each beside a ``*_sha256`` naming
the resource it came from. The kernels check only that digest's format, so
it moves the node key and authenticates nothing. The kernels never load a
country package. ``unit_rule`` is the resolved :class:`BenefitUnitRule`
representation, rather than an unresolved country proposal. ``mapping`` is a
:class:`ConceptMapping` representation; ``rulespec_paths`` selects its
bindings and the closure's defaults. With a closure, each selected path names
a module the closure lists, which may bind nothing, since a module may default
every input it reads; without one, each names a module the mapping binds.
``concepts.encode@1`` writes the defaults of the mapping's ``person_role``
entities on the person table, beside their bindings. The group kernels refuse
such an entity, and any entity the mapping's correspondence names.

The encode and scenario kernels derive no take-up draws: they refuse
``take_up_rates``, so the encoder refuses any selected take-up-threshold
binding it would execute, for want of a rate. ``takeup.assign@1`` owns the
keyed draws.

Scenario overrides re-run the same group encoder with the closure's knobs.
This preserves the encoder's allocation and state-column semantics, including
household rent conservation, instead of implementing another set of transforms.
Only columns declared as encoded inputs or closure defaults may be owned.

Receipt assignment reads a ``receipt_contract`` with ``seed_column``, ordered
``programs`` and ``exclusion_groups``. Each program names a ``program`` draw
key, ``output``, ``judgment_column`` and either ``rate`` or ``target`` (a
compiled person-count target in the declared ``surface`` artifact). A program
may require ``payment_column`` to be positive and may name existing boolean
``exclude_columns``. Program order is an explicit conflict priority. No law,
priority or take-up rate is inferred from names. A target sets the expected
take-up rate, target / eligible weighted mass; the realized weighted count is
recorded separately. All judgments must be determined.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pandas as pd

from microcosm.build import calibration_predicates as calibration_predicates_module
from microcosm.calibrate import hierarchy as hierarchy_module
from microcosm.calibrate import registry as registry_module
from microcosm.frame import concept_mapping as mapping_module
from microcosm.frame import concepts as concepts_module
from microcosm.frame import input_closure as closure_module
from microcosm.frame import unit_construction as units_module
from microcosm.frame.adapters import axiom_input_surface as input_surface_module
from microcosm.frame.concept_mapping import ConceptMapping
from microcosm.frame.concepts import derive_take_up_draws
from microcosm.frame.input_closure import (
    InputClosure,
    UndeterminedAction,
    apply_defaults,
    resolve_judgments,
)
from microcosm.frame.unit_construction import (
    MULTI_UNIT_RULE_FORMAT,
    BenefitUnitRule,
    MultiUnitRule,
    benefit_unit_membership,
    declared_unit_attributes,
    units_per_household,
)
from microcosm.graph import (
    ROWS_ALL,
    Capabilities,
    Determinism,
    KernelBase,
    KernelContext,
    KernelRegistry,
    KernelResult,
    Numeric,
    SeedSource,
    source_hash,
)
from microcosm.graph.canonical import canonical_json
from microcosm.graph.population import dtype_for_token

from . import artifact_types, graph_inputs
from . import receipt_contract as receipt_contract_module
from .artifact_types import TARGET_SURFACE_TYPE
from .graph_inputs import (
    canonical_document_param,
    require_params,
    sha256_param,
    string_param,
)
from .receipt_contract import (
    assign_receipts_v2,
    receipt_dispatch_tables,
    receipt_strata,
    validate_receipt_v2,
)
from .target_kernels import decode_target_surface

__all__ = [
    "GROUP_COLUMNS",
    "GroupColumnsKernel",
    "CONCEPTS_ENCODE",
    "CONCEPTS_ENCODE_GROUPS",
    "TAKEUP_ASSIGN",
    "UNIT_ATTRIBUTES",
    "SCENARIO_OVERRIDE",
    "TRANSPORT_SCENARIO_OVERRIDE",
    "TRANSPORT_UNIT_ATTRIBUTES",
    "ConceptsEncodeGroupsKernel",
    "ConceptsEncodeKernel",
    "ScenarioOverrideKernel",
    "TakeupAssignKernel",
    "UnitAttributesKernel",
    "assign_receipts",
    "register_column_kernels",
    "validate_receipt_contract",
]


def _whole_tables(
    context: KernelContext,
    ref: str,
    entities: tuple[str, ...],
    *,
    artifact_aliases: frozenset[str] = frozenset(),
):
    if any(
        item.rows != ROWS_ALL for item in (*context.node.inputs, *context.node.outputs)
    ):
        raise ValueError(f"{ref} requires all-row slices.")
    missing = set(entities) - set(context.tables)
    if missing:
        raise ValueError(
            f"{ref} needs {sorted(missing)} tables; declare a data-column slice "
            "on each entity."
        )
    if context.node.sources or context.node.artifact_outputs:
        raise ValueError(f"{ref} declares no sources or artifact outputs.")
    if set(context.artifacts) - artifact_aliases:
        raise ValueError(f"{ref} received undeclared artifact aliases.")
    return {entity: context.tables[entity].copy(deep=True) for entity in entities}


def _document(context: KernelContext, ref: str, name: str):
    sha256_param(context, ref, f"{name}_sha256")
    return canonical_document_param(context, ref, name)


def _unit_declaration(context: KernelContext, ref: str) -> MultiUnitRule:
    document = _document(context, ref, "unit_rule")
    if document.get("format") == MULTI_UNIT_RULE_FORMAT:
        return MultiUnitRule.from_dict(document)
    return MultiUnitRule.from_benefit_unit(BenefitUnitRule.from_spec(document))


def _paths(context: KernelContext, ref: str) -> tuple[str, ...] | None:
    value = context.params.get("rulespec_paths")
    if value is None:
        return None
    if (
        not isinstance(value, tuple)
        or not value
        or any(not isinstance(path, str) or not path for path in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{ref} rulespec_paths must be distinct non-empty paths.")
    return value


def _full_mapping(context: KernelContext, ref: str) -> ConceptMapping:
    """The whole declared mapping, after checking its selected paths exist.

    Each selected path names a module the mapping binds or the closure lists.
    With a closure, :func:`_closure` also refuses a path the closure lacks,
    so there each path names a module the closure lists, which may bind
    nothing: a module may default every input it reads.
    """
    mapping = ConceptMapping.from_dict(_document(context, ref, "mapping"))
    paths = _paths(context, ref)
    if paths is not None:
        known = {binding.module for binding in mapping.bindings}
        if "closure" in context.params:
            closure = InputClosure.from_dict(_document(context, ref, "closure"))
            known |= set(closure.modules)
        unknown = set(paths) - known
        if unknown:
            raise ValueError(f"{ref} has unknown mapping paths {sorted(unknown)}.")
    return mapping


def _mapping(
    context: KernelContext, ref: str, mapping: ConceptMapping
) -> ConceptMapping:
    """``mapping`` restricted to the selected paths, for person encoding."""
    paths = _paths(context, ref)
    if paths is None:
        return mapping
    bindings = tuple(binding for binding in mapping.bindings if binding.module in paths)
    bound = {concept for binding in bindings for concept in binding.reads}
    unmapped = {
        item.id: mapping.unmapped.get(item.id, "Outside the selected RuleSpec paths.")
        for item in concepts_module.CONCEPTS
        if item.id not in bound
    }
    return replace(mapping, bindings=bindings, unmapped=unmapped)


def _closure(context: KernelContext, ref: str) -> InputClosure | None:
    if "closure" not in context.params:
        if "closure_sha256" in context.params:
            raise ValueError(f"{ref} closure_sha256 needs a closure document.")
        return None
    closure = InputClosure.from_dict(_document(context, ref, "closure"))
    mapping = ConceptMapping.from_dict(_document(context, ref, "mapping"))
    if (closure.mapping_engine, closure.mapping_engine_version) != (
        mapping.engine,
        mapping.engine_version,
    ):
        raise ValueError(f"{ref} closure and mapping identities differ.")
    paths = _paths(context, ref)
    if paths is None:
        raise ValueError(f"{ref} needs rulespec_paths when a closure is supplied.")
    unknown = set(paths) - set(closure.modules)
    if unknown:
        raise ValueError(f"{ref} closure has no paths {sorted(unknown)}.")
    return closure


def _defaults(
    context: KernelContext,
    ref: str,
    tables: Mapping[str, pd.DataFrame],
    closure: InputClosure | None,
    engine_entities: Mapping[str, tuple[str, ...]],
) -> dict[str, pd.DataFrame]:
    """``tables`` with the closure's defaults for the selected paths.

    ``engine_entities`` maps each frame entity to the engine entities whose
    inputs its table holds. Their defaults merge into one set per table, so
    two defaults that name one input must agree.
    """
    out = dict(tables)
    if closure is None:
        return out
    for frame_entity, entities in engine_entities.items():
        defaults: dict[str, bool | int | float] = {}
        for path in _paths(context, ref):
            for engine_entity in entities:
                for name, value in closure.defaults(path, engine_entity).items():
                    if name in defaults and (
                        type(defaults[name]) is not type(value)
                        or defaults[name] != value
                    ):
                        raise ValueError(
                            f"{ref} has conflicting defaults for {name!r}."
                        )
                    defaults[name] = value
        out[frame_entity] = apply_defaults(out[frame_entity], defaults)
    return out


def _equal_scalars(left: pd.Series, right: pd.Series) -> bool:
    # Python scalar int/float equality preserves the integer's precision;
    # numpy array comparison would promote an int64 to an inexact float64.
    for before, after in zip(left.tolist(), right.tolist(), strict=True):
        before_null, after_null = pd.isna(before), pd.isna(after)
        if before_null or after_null:
            if not (before_null and after_null):
                return False
        elif before != after:
            return False
    return True


def _columns(context: KernelContext, ref: str, tables: Mapping[str, pd.DataFrame]):
    """Project computed values by id, casting only explicit graph dtypes."""
    columns = {}
    if not context.node.outputs:
        raise ValueError(f"{ref} must own at least one computed input column.")
    for owned in context.node.outputs:
        table = tables.get(owned.entity)
        if table is None or owned.column not in table:
            raise ValueError(
                f"{ref} did not encode declared column {owned.entity}.{owned.column}."
            )
        id_column = f"{owned.entity}_id"
        if (
            owned.column == id_column
            or owned.column.startswith("person_")
            and owned.column.endswith("_id")
        ):
            raise ValueError(f"{ref} cannot return structural columns.")
        values = table[owned.column].copy(deep=True)
        # The graph's dtype for the token; its "string" pins Python storage,
        # where a bare "string" would store pyarrow strings when installed.
        dtype = None if owned.dtype is None else dtype_for_token(owned.dtype)
        if dtype is not None and values.dtype != dtype:
            # The group encoder uses numpy object for labels; the graph has
            # an explicit string dtype. Integer casts must never truncate.
            if (
                owned.dtype == "string"
                and not values.dropna().map(lambda value: isinstance(value, str)).all()
            ):
                raise ValueError(f"{ref} refuses non-text values in {owned.column}.")
            if (
                owned.dtype in {"bool", "boolean"}
                and not values.dropna()
                .map(lambda value: isinstance(value, bool | np.bool_))
                .all()
            ):
                raise ValueError(f"{ref} refuses non-boolean values in {owned.column}.")
            cast = values.astype(dtype)
            if owned.dtype != "string" and not _equal_scalars(values, cast):
                raise ValueError(f"{ref} would lose values casting {owned.column}.")
            values = cast
        values.index = pd.Index(table[id_column].to_numpy(copy=True))
        columns[owned.entity, owned.column] = values
    return columns


class _ColumnKernel(KernelBase):
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        numeric=Numeric.BITWISE,
        seed_source=SeedSource.NONE,
        dependencies=("numpy", "pandas"),
    )
    _modules = ()

    def implementation_hash(self) -> str:
        return source_hash(
            type(self),
            graph_inputs,
            # canonical_document_param checks a document parameter's spelling
            # through the encoder (microcosm#931).
            canonical_json,
            *self._modules,
            dependencies=self.capabilities.dependencies,
        )


class GroupColumnsKernel(_ColumnKernel):
    """Derive columns in declaration order on persons and one partition.

    Each expression is a scalar, ["column", name] on the output entity, or a
    closed list of operations. Only sum/max (members to group) and broadcast
    (group to members) cross entities. References may use earlier outputs.
    The graph owns every intermediate that can be read by another node.
    """

    ref = "transport.group_columns@1"

    def run(self, context: KernelContext) -> KernelResult:
        require_params(context, self.ref, required=frozenset({"group", "declaration"}))
        group = string_param(context, self.ref, "group")
        if group == "person":
            raise ValueError(f"{self.ref} needs a group entity.")
        tables = _whole_tables(context, self.ref, ("person", group))
        declaration = canonical_document_param(context, self.ref, "declaration")
        if set(declaration) != {"columns"} or not isinstance(
            declaration["columns"], list
        ):
            raise ValueError(f"{self.ref} needs a list of columns.")
        ids = pd.Index(tables[group][f"{group}_id"])
        position = ids.get_indexer(tables["person"][f"person_{group}_id"])
        if (position < 0).any() or len(np.unique(position)) != len(ids):
            raise ValueError(f"{self.ref} needs a complete group partition.")

        binary = {
            "eq": np.equal,
            "gt": np.greater,
            "ge": np.greater_equal,
            "le": np.less_equal,
            "subtract": np.subtract,
        }

        def evaluate(entity, expression):
            if isinstance(expression, str | int | float):
                return expression
            if not isinstance(expression, list) or not expression:
                raise ValueError(f"{self.ref} needs a scalar or operation.")
            op, *args = expression
            if op == "column" and len(args) == 1 and isinstance(args[0], str):
                name = args[0]
                if name not in tables[entity]:
                    raise ValueError(f"{self.ref} cannot read {entity}.{name}.")
                column = tables[entity][name]
                if column.isna().any() or (
                    column.dtype.kind == "f" and not np.isfinite(column).all()
                ):
                    raise ValueError(
                        f"{self.ref} needs complete finite {entity}.{name}."
                    )
                return column.to_numpy()
            if op == "broadcast" and entity == "person" and len(args) == 1:
                return evaluate(group, ["column", args[0]])[position]
            if op in ("sum", "max") and entity == group and len(args) == 1:
                values = evaluate("person", ["column", args[0]])
                return pd.Series(values).groupby(position).agg(op).to_numpy()
            values = [evaluate(entity, arg) for arg in args]
            if op in binary and len(values) == 2:
                return binary[op](*values)
            if op in ("and", "or") and len(values) >= 2:
                if not all(np.asarray(value).dtype.kind == "b" for value in values):
                    raise ValueError(f"{self.ref} {op} requires booleans.")
                return (np.logical_and if op == "and" else np.logical_or).reduce(
                    np.broadcast_arrays(*values)
                )
            if (
                op == "where"
                and len(values) == 3
                and np.asarray(values[0]).dtype.kind == "b"
            ):
                return np.where(*values)
            raise ValueError(f"{self.ref} invalid {entity} operation {op!r}.")

        remaining = {(item.entity, item.column) for item in context.node.outputs}
        for item in declaration["columns"]:
            if not isinstance(item, dict) or set(item) != {
                "entity",
                "column",
                "expression",
            }:
                raise ValueError(f"{self.ref} needs entity, column and expression.")
            entity, column = item["entity"], item["column"]
            if (
                (entity, column) not in remaining
                or entity not in tables
                or column in tables[entity]
            ):
                raise ValueError(f"{self.ref} unexpected output {entity}.{column}.")
            values = evaluate(entity, item["expression"])
            if np.asarray(values).dtype.kind == "f" and not np.isfinite(values).all():
                raise ValueError(f"{self.ref} produced non-finite {entity}.{column}.")
            tables[entity][column] = values
            remaining.remove((entity, column))
        if remaining:
            raise ValueError(f"{self.ref} missing outputs {sorted(remaining)}.")
        return KernelResult(columns=_columns(context, self.ref, tables))


class UnitAttributesKernel(_ColumnKernel):
    """Attributes of the units CREATE already constructed; never new ids."""

    ref = "transport.unit_attributes@1"
    _modules = (units_module, mapping_module, concepts_module)

    def run(self, context: KernelContext) -> KernelResult:
        require_params(
            context, self.ref, required=frozenset({"unit_rule", "unit_rule_sha256"})
        )
        declaration = _unit_declaration(context, self.ref)
        entities = tuple(item.entity for item in declaration.units)
        tables = _whole_tables(context, self.ref, ("person", "household", *entities))
        person, household = tables["person"], tables["household"]
        household_attributes = household.loc[:, ["household_id"]].copy()
        person_attributes = person.loc[:, ["person_id"]].copy()
        outputs = {"household": household_attributes, "person": person_attributes}
        counts = {}
        for item in declaration.units:
            rule, units = item.rule, tables[item.entity]
            attributes = declared_unit_attributes(
                person, units, person[rule.membership_column], item
            )
            attributes["is_partnered"] = attributes["is_couple"]
            attributes["is_single"] = ~attributes["is_couple"]
            household_attributes[f"n_{rule.entity}_units"] = units_per_household(
                household, units, rule
            )
            outputs[item.entity] = attributes
            membership = benefit_unit_membership(
                person, units, person[rule.membership_column], rule
            )
            person_attributes[f"{item.entity}_role"] = membership.person_role
            counts[item.entity] = len(units)
        return KernelResult(
            columns=_columns(context, self.ref, outputs),
            receipt={"entity": entities[0], "n_units": counts[entities[0]]}
            if len(entities) == 1
            else {"units": counts},
        )


_ENCODE_REQUIRED = frozenset({"mapping", "mapping_sha256"})
_ENCODE_OPTIONAL = frozenset(
    {
        "rulespec_paths",
        "shares",
        "shares_sha256",
        "closure",
        "closure_sha256",
    }
)
_TAKE_UP_PARAMS = frozenset({"take_up_rates", "take_up_rates_sha256"})


def _refuse_take_up(context: KernelContext, ref: str) -> None:
    """Keep keyed take-up draws in the receipt layer (``SeedSource.NONE``)."""
    if _TAKE_UP_PARAMS & set(context.params):
        raise ValueError(
            f"{ref} derives no take-up draws; takeup.assign@1 owns them, so "
            "take_up_rates are refused."
        )


def _optional_document(context: KernelContext, ref: str, name: str):
    return (
        canonical_document_param(context, ref, name) if name in context.params else {}
    )


def _optional_resource_document(context: KernelContext, ref: str, name: str):
    if name not in context.params:
        if f"{name}_sha256" in context.params:
            raise ValueError(f"{ref} {name}_sha256 needs a {name} document.")
        return {}
    return _document(context, ref, name)


class ConceptsEncodeKernel(_ColumnKernel):
    """Encode person and household bindings plus declared closure defaults."""

    ref = "concepts.encode@1"
    # InputClosure computes through the Axiom input surface's records
    # (microcosm#931).
    _modules = (mapping_module, concepts_module, closure_module, input_surface_module)

    def run(self, context: KernelContext) -> KernelResult:
        _refuse_take_up(context, self.ref)
        require_params(
            context, self.ref, required=_ENCODE_REQUIRED, optional=_ENCODE_OPTIONAL
        )
        tables = _whole_tables(context, self.ref, ("person", "household"))
        full = _full_mapping(context, self.ref)
        mapping = _mapping(context, self.ref, full)
        encoded = mapping.encode(
            tables,
            shares=_optional_resource_document(context, self.ref, "shares"),
        )
        # A person_role entity (Axiom's Child) has one row per person in the
        # role, so its defaults go on the person table, as its bindings do.
        # The whole mapping names these entities: a selected module may
        # default every input of an entity that only other modules bind.
        # Only person_role bindings add an entity here: this kernel writes no
        # defaults for an engine entity outside the correspondence that no
        # person_role binding names, even when the closure defaults its inputs.
        entities = {
            frame: (engine,) for frame, engine in full.entity_correspondence.items()
        }
        entities["person"] += full.person_role_entities()
        outputs = _defaults(
            context, self.ref, encoded.tables, _closure(context, self.ref), entities
        )
        return KernelResult(
            columns=_columns(context, self.ref, outputs),
            receipt={"engine": mapping.engine, "n_deferred": len(encoded.deferred)},
        )


_GROUP_REQUIRED = _ENCODE_REQUIRED | frozenset(
    {"unit_rule", "unit_rule_sha256", "engine_entity"}
)
_GROUP_OPTIONAL = _ENCODE_OPTIONAL | frozenset(
    {"knobs", "scenario_sha256", "unit_entity"}
)


def _group_inputs(context: KernelContext, ref: str):
    # The whole mapping: encode_groups selects modules itself and checks
    # state bindings against every concept binding's input name.
    mapping = _full_mapping(context, ref)
    entity = string_param(context, ref, "engine_entity")
    # concepts.encode@1 writes a person_role entity's bindings and defaults
    # on the person table. Here its defaults would land on a unit table too.
    if entity in mapping.person_role_entities():
        raise ValueError(
            f"{ref} engine_entity {entity!r} holds persons in a role, not built "
            "units; concepts.encode@1 writes its inputs on the person table."
        )
    if entity in mapping.entity_correspondence.values():
        frame_entity = next(
            frame
            for frame, engine in mapping.entity_correspondence.items()
            if engine == entity
        )
        raise ValueError(
            f"{ref} engine_entity {entity!r} belongs on the {frame_entity} table, "
            "not built units; concepts.encode@1 writes its inputs there."
        )
    declaration = _unit_declaration(context, ref)
    physical = context.params.get("unit_entity")
    if physical is None:
        if len(declaration.units) != 1:
            raise ValueError(
                f"{ref} requires unit_entity when several units are declared."
            )
        matches = list(declaration.units)
    else:
        physical = string_param(context, ref, "unit_entity")
        matches = [item for item in declaration.units if item.entity == physical]
    if len(matches) != 1:
        raise ValueError(f"{ref} needs exactly one declared unit for {physical!r}.")
    rule = matches[0].rule
    tables = _whole_tables(context, ref, ("person", "household", rule.entity))
    closure = _closure(context, ref)
    knobs = _optional_document(context, ref, "knobs")
    if knobs and closure is None:
        raise ValueError(f"{ref} requires a closure for scenario knobs.")
    if knobs:
        sha256_param(context, ref, "scenario_sha256")
    elif "scenario_sha256" in context.params:
        sha256_param(context, ref, "scenario_sha256")
    membership = benefit_unit_membership(
        tables["person"],
        tables[rule.entity],
        tables["person"][rule.membership_column],
        rule,
    )
    encoded = mapping.encode_groups(
        tables,
        {entity: membership},
        modules=_paths(context, ref),
        knobs=None if closure is None else closure.group_knobs(knobs),
        state_bindings=() if closure is None else closure.state_bindings(),
        shares=_optional_resource_document(context, ref, "shares"),
    )
    outputs = _defaults(context, ref, encoded.tables, closure, {rule.entity: (entity,)})
    return mapping, encoded, outputs


class ConceptsEncodeGroupsKernel(_ColumnKernel):
    """Group bindings execute through G4's encoder and built memberships."""

    ref = "concepts.encode_groups@1"
    # InputClosure computes through the Axiom input surface's records
    # (microcosm#931).
    _modules = (
        mapping_module,
        units_module,
        concepts_module,
        closure_module,
        input_surface_module,
    )

    def run(self, context: KernelContext) -> KernelResult:
        _refuse_take_up(context, self.ref)
        require_params(
            context, self.ref, required=_GROUP_REQUIRED, optional=_GROUP_OPTIONAL
        )
        mapping, encoded, outputs = _group_inputs(context, self.ref)
        return KernelResult(
            columns=_columns(context, self.ref, outputs),
            receipt={"engine": mapping.engine, "n_deferred": len(encoded.deferred)},
        )


class ScenarioOverrideKernel(ConceptsEncodeGroupsKernel):
    """Re-encode declared group inputs under the closure's scenario knobs."""

    ref = "transport.scenario_override@1"

    def run(self, context: KernelContext) -> KernelResult:
        _refuse_take_up(context, self.ref)
        require_params(
            context,
            self.ref,
            required=_GROUP_REQUIRED
            | frozenset({"closure", "closure_sha256", "knobs", "scenario_sha256"}),
            optional=_GROUP_OPTIONAL,
        )
        if any(not owned.rewrite for owned in context.node.outputs):
            raise ValueError(f"{self.ref} owns rewrites of encoded inputs only.")
        mapping, encoded, outputs = _group_inputs(context, self.ref)
        return KernelResult(
            columns=_columns(context, self.ref, outputs),
            receipt={"engine": mapping.engine, "n_deferred": len(encoded.deferred)},
        )


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Receipt {name} must be non-empty text.")
    return value


def _finite_nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Receipt {name} must be a number.")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Receipt {name} must be finite and non-negative.")
    return value


def validate_receipt_contract(
    contract: Mapping[str, object],
) -> tuple[str, list[dict[str, object]], list | tuple]:
    """Validate all receipt contract checks independent of person/target data.

    Return the seed column, parsed programs and exclusion groups without reading
    person data, weights or a target surface. Check the exact contract fields,
    non-empty seed and required program text, an ordered non-empty program list,
    program fields and rate-or-target declarations, distinct program/output
    identities, exclusion groups naming distinct declared outputs, optional
    column/reference text, distinct exclusion columns, and finite rates in
    [0, 1]. A null optional payment column remains allowed.
    """
    if "contract_version" in contract:
        return validate_receipt_v2(contract)
    if set(contract) != {"seed_column", "programs", "exclusion_groups"}:
        raise ValueError(
            "Receipt contract declares seed_column, programs and exclusion_groups."
        )
    seed_column = _text(contract["seed_column"], "seed_column")
    programs = contract["programs"]
    groups = contract["exclusion_groups"]
    if not isinstance(programs, list | tuple) or not programs:
        raise ValueError("Receipt programs must be a non-empty ordered list.")
    if not isinstance(groups, list | tuple):
        raise ValueError("Receipt exclusion_groups must be a list.")
    parsed = []
    for row in programs:
        if not isinstance(row, Mapping):
            raise ValueError("A receipt program must be an object.")
        required = {"program", "output", "judgment_column"}
        optional = {
            "rate",
            "target",
            "target_measure",
            "payment_column",
            "exclude_columns",
        }
        if not required <= set(row) or set(row) - required - optional:
            raise ValueError("A receipt program has missing or unknown fields.")
        if ("rate" in row) == ("target" in row):
            raise ValueError("A receipt program declares exactly one rate or target.")
        if "target_measure" in row and "target" not in row:
            raise ValueError("A target_measure requires a target reference.")
        parsed_row = {**row, **{key: _text(row[key], key) for key in required}}
        payment_column = row.get("payment_column")
        if payment_column is not None:
            parsed_row["payment_column"] = _text(payment_column, "payment_column")
        excludes = row.get("exclude_columns", [])
        if not isinstance(excludes, list | tuple) or len(set(excludes)) != len(
            excludes
        ):
            raise ValueError("Receipt exclude_columns must be distinct columns.")
        parsed_row["exclude_columns"] = [
            _text(column, "exclude column") for column in excludes
        ]
        if "target" in row:
            parsed_row["target"] = _text(row["target"], "target")
            if "target_measure" in row:
                parsed_row["target_measure"] = _text(
                    row["target_measure"], "target_measure"
                )
        else:
            rate = _finite_nonnegative(row["rate"], "rate")
            if rate > 1:
                raise ValueError("Receipt rate must lie on [0, 1].")
            parsed_row["rate"] = rate
        parsed.append(parsed_row)
    outputs = [row["output"] for row in parsed]
    keys = [row["program"] for row in parsed]
    if len(set(outputs)) != len(outputs) or len(set(keys)) != len(keys):
        raise ValueError("Receipt program keys and output names must be distinct.")
    for group in groups:
        if (
            not isinstance(group, list | tuple)
            or len(group) < 2
            or len(set(group)) != len(group)
            or not set(group) <= set(outputs)
        ):
            raise ValueError("Each receipt exclusion group names distinct outputs.")
    return seed_column, parsed, groups


def assign_receipts(
    person: pd.DataFrame,
    contract: Mapping[str, object],
    *,
    weights: np.ndarray | None = None,
    targets: Mapping[str, float] | None = None,
    bindings: Mapping[str, object] | None = None,
    knobs: Mapping[str, object] | None = None,
    tables: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply explicit receipt priorities to determined eligible program draws.

    This shared pure operation contains receipt orchestration only. G4's
    judgment decoder and the content layer's stable program draws supply its
    semantics. Existing exclusions are read as booleans and never rewritten.
    The data-independent contract checks use ``validate_receipt_contract``.
    """
    if "contract_version" in contract:
        return assign_receipts_v2(
            person,
            contract,
            weights=weights,
            targets=targets,
            bindings=bindings,
            knobs=knobs,
            tables=tables,
        )
    seed_column, parsed, groups = validate_receipt_contract(contract)
    out = person.loc[:, ["person_id"]].copy()
    audit = {}
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if (
            weights.shape != (len(person),)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
        ):
            raise ValueError(
                "Receipt weights must be aligned, finite and non-negative."
            )
    for row in parsed:
        output = row["output"]
        eligible = resolve_judgments(
            person[row["judgment_column"]].to_numpy(), UndeterminedAction.REFUSE
        )
        payment_column = row.get("payment_column")
        if payment_column is not None:
            payment = person[payment_column].to_numpy(dtype=np.float64)
            if not np.isfinite(payment).all():
                raise ValueError("Receipt payment values must be finite.")
            eligible &= payment > 0
        for column in row["exclude_columns"]:
            values = person[column]
            if str(values.dtype) not in {"bool", "boolean"} or values.isna().any():
                raise ValueError(
                    "Existing receipt exclusions must be non-null booleans."
                )
            eligible &= ~values.to_numpy(dtype=bool)
        for group in groups:
            if output in group:
                for previous in group:
                    if previous in out:
                        eligible &= ~out[previous].to_numpy()
        target = None
        mass = None if weights is None else math.fsum(weights[eligible].tolist())
        if "target" in row:
            name = row["target"]
            if targets is None or name not in targets or weights is None:
                raise ValueError(
                    f"Receipt target {name!r} needs a surface and weights."
                )
            target = _finite_nonnegative(targets[name], "target")
            if target > mass:
                raise ValueError(
                    f"Receipt target {name!r} exceeds eligible weighted mass."
                )
            # target <= mass, so a zero eligible mass has a zero target.
            rate = target / mass if mass else target
        else:
            rate = row["rate"]
        draws = derive_take_up_draws(person[seed_column].to_numpy(), row["program"])
        assigned = eligible & (draws < rate)
        out[output] = assigned
        audit[output] = {
            "program": row["program"],
            "rate": rate,
            "target": target,
            "eligible_mass": mass,
            "n_receipts": int(assigned.sum()),
            "realized_mass": None
            if weights is None
            else math.fsum(weights[assigned].tolist()),
        }
    return out, audit


class TakeupAssignKernel(_ColumnKernel):
    """Receipt assignment over deterministic stable program-key draws."""

    ref = "takeup.assign@1"
    _modules = (concepts_module, closure_module)
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        numeric=Numeric.BITWISE,
        seed_source=SeedSource.KEYED,
        dependencies=("numpy", "pandas"),
    )

    def implementation_hash(self) -> str:
        from . import target_kernels

        return source_hash(
            type(self),
            graph_inputs,
            concepts_module,
            closure_module,
            target_kernels,
            target_kernels.reference_profiles_module,
            target_kernels.reference_selection_module,
            registry_module,
            hierarchy_module,
            calibration_predicates_module,
            receipt_contract_module,
            # The kernel checks the surface's type (artifact_types), and
            # decode_target_surface checks its factor evidence and Chronicle
            # feed identity through the next three, rebuilds its registry's
            # targets through calibrate.target and decodes its canonical JSON
            # (microcosm#931).
            artifact_types,
            target_kernels.reference_factors_module,
            target_kernels.ledger_artifact_module,
            target_kernels.chronicle_epoch_module,
            target_kernels.target_module,
            canonical_json,
            # reference_factors checks a published projection's schedule
            # selectors through ledger_targets (microcosm#931).
            target_kernels.ledger_targets_module,
            dependencies=self.capabilities.dependencies,
        )

    def run(self, context: KernelContext) -> KernelResult:
        required = frozenset({"receipt_contract", "receipt_contract_sha256"})
        require_params(
            context,
            self.ref,
            required=required,
            optional=frozenset(
                {
                    "calibration_bindings",
                    "calibration_bindings_sha256",
                    "profile_selection",
                }
            ),
        )
        contract = _document(context, self.ref, "receipt_contract")
        if "contract_version" in contract:
            return self._run_v2(context, contract)
        # v1 takes none of v2's optional parameters; they refuse as unknown,
        # exactly as before v2 existed.
        require_params(context, self.ref, required=required)
        tables = _whole_tables(
            context, self.ref, ("person",), artifact_aliases=frozenset({"surface"})
        )
        contract = _document(context, self.ref, "receipt_contract")
        _, programs, _ = validate_receipt_contract(contract)
        targets = None
        if context.artifacts:
            if (
                set(context.artifacts) != {"surface"}
                or context.artifacts["surface"].type != TARGET_SURFACE_TYPE
            ):
                raise ValueError(f"{self.ref} reads only the typed surface artifact.")
            surface = decode_target_surface(context.artifacts["surface"].payload)
            targets = {}
            for row in programs:
                if "target" not in row:
                    continue
                name = row["target"]
                expected_measure = row.get("target_measure", row["output"])
                matches = [
                    target for target in surface.registry.specs if target.name == name
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"Receipt target {name!r} must identify one surface row."
                    )
                (target,) = matches
                if (
                    target.entity != "person"
                    or target.filter is not None
                    or target.measure != expected_measure
                    or target.metadata.get("ledger_measure_unit") != "count"
                ):
                    raise ValueError(
                        f"Receipt target {name!r} must be an unfiltered person count of {expected_measure!r}."
                    )
                targets[name] = target.value
        table, audit = assign_receipts(
            tables["person"],
            contract,
            weights=None
            if "person" not in context.weights
            else context.weights["person"].values,
            targets=targets,
        )
        expected = set(table.columns) - {"person_id"}
        owned = {(item.entity, item.column) for item in context.node.outputs}
        if owned != {("person", column) for column in expected}:
            raise ValueError(
                f"{self.ref} must own exactly the contract's receipt flags."
            )
        return KernelResult(
            columns=_columns(context, self.ref, {"person": table}),
            receipt={"programs": audit},
        )

    def _run_v2(self, context, contract):
        _, programs, _ = validate_receipt_v2(contract)
        entities = tuple(
            dict.fromkeys(
                row[field]
                for row in programs
                for field in receipt_contract_module.RECEIPT_UNIT_FIELDS
            )
        )
        tables = _whole_tables(
            context,
            self.ref,
            tuple(dict.fromkeys((*entities, *context.tables))),
            artifact_aliases=frozenset({"surface"}),
        )
        owned = {(item.entity, item.column) for item in context.node.outputs}
        expected = {(row["projection"], row["output"]) for row in programs}
        unknown = owned - expected
        if unknown:
            raise ValueError(
                f"{self.ref} unmodelled or unknown receipt outputs {sorted(unknown)}."
            )
        if owned != expected:
            raise ValueError(
                f"{self.ref} must own exactly the contract's receipt flags."
            )
        if (
            set(context.artifacts) != {"surface"}
            or context.artifacts["surface"].type != TARGET_SURFACE_TYPE
        ):
            raise ValueError(f"{self.ref} v2 reads the typed surface artifact.")
        surface = decode_target_surface(context.artifacts["surface"].payload)
        targets = {}
        for row in programs:
            for stratum in receipt_strata(row):
                name = stratum["target"]
                matches = [
                    target for target in surface.registry.specs if target.name == name
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"Receipt target {name!r} must identify one surface row."
                    )
                (target,) = matches
                if (
                    target.entity != row["projection"]
                    or target.filter != stratum["filter"]
                    or target.measure != row["output"]
                    or target.metadata.get("ledger_measure_unit") != "count"
                ):
                    raise ValueError(
                        f"Receipt target {name!r} must be a {row['projection']} count of {row['output']!r} with declared stratum filter {stratum['filter']!r}."
                    )
                targets[name] = target.value
        if ("calibration_bindings" in context.params) != (
            "calibration_bindings_sha256" in context.params
        ):
            raise ValueError(
                f"{self.ref} calibration_bindings and its sha256 must be supplied together."
            )
        bindings = (
            _document(context, self.ref, "calibration_bindings")
            if "calibration_bindings" in context.params
            else None
        )
        knobs = (
            canonical_document_param(context, self.ref, "profile_selection")
            if "profile_selection" in context.params
            else None
        )
        outputs, program_audits = {}, {}
        # Dispatch is read from all four reserved fields; validation currently
        # permits their person values only, so this loop runs once, over one
        # projection entity. It passes the whole contract and keeps the last
        # audit, which is right only for one entity; v3 replaces it.
        for entity in dict.fromkeys(row["projection"] for row in programs):
            entity_rows = [row for row in programs if row["projection"] == entity]
            table = receipt_dispatch_tables(tables, entity_rows[0])["projection"]
            assigned, audit = assign_receipts(
                table,
                contract,
                weights=context.weights[entity].values
                if entity in context.weights
                else None,
                targets=targets,
                bindings=bindings,
                knobs=knobs,
                tables=tables,
            )
            outputs[entity] = assigned
            program_audits = audit
        return KernelResult(
            columns=_columns(context, self.ref, outputs), receipt=program_audits
        )


GROUP_COLUMNS = GroupColumnsKernel()
TRANSPORT_UNIT_ATTRIBUTES = UnitAttributesKernel()
CONCEPTS_ENCODE = ConceptsEncodeKernel()
CONCEPTS_ENCODE_GROUPS = ConceptsEncodeGroupsKernel()
TAKEUP_ASSIGN = TakeupAssignKernel()
TRANSPORT_SCENARIO_OVERRIDE = ScenarioOverrideKernel()
UNIT_ATTRIBUTES = TRANSPORT_UNIT_ATTRIBUTES
SCENARIO_OVERRIDE = TRANSPORT_SCENARIO_OVERRIDE


def register_column_kernels(registry: KernelRegistry) -> KernelRegistry:
    """Register one instance of each column kernel in the run's registry."""
    for kernel in (
        TRANSPORT_UNIT_ATTRIBUTES,
        GROUP_COLUMNS,
        CONCEPTS_ENCODE,
        CONCEPTS_ENCODE_GROUPS,
        TAKEUP_ASSIGN,
        TRANSPORT_SCENARIO_OVERRIDE,
    ):
        registry.register(kernel)
    return registry
