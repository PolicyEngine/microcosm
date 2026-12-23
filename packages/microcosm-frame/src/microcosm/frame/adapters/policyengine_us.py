"""PolicyEngine-US adapter for the :class:`~microcosm.frame.rules.RulesEngine` protocol.

``policyengine_us`` is imported lazily inside methods: this module (and
microcosm-frame itself) imports without it, and every entry point that does
need it raises a clear ``ImportError`` naming the
``microcosm-frame[policyengine]`` extra when it is absent.

Layout contract (load-bearing for the engine)
---------------------------------------------
``USSingleYearDataset`` flattens every entity table into a single
``{column: array}`` dict; ``policyengine-core`` then reconstructs the entity
graph from PolicyEngine's id/membership conventions — exactly the frame
invariants (``person_id``, ``person_{group}_id`` on the person table,
``{group}_id`` on each group table, globally unique column names). The
adapter therefore never fabricates id or membership columns: the frame
already guarantees them. The one thing it adds is the ``household_weight``
column, materialized from the frame's typed household weights.
"""

import ast
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.frame.adapters._policyengine_us_helper_reviews import HelperReview
from microcosm.frame.adapters._policyengine_us_source_index import (
    ConsumerReceipt,
    _PolicyEngineUSSourceIndex,
    _SourceVariableDefinition,
)
from microcosm.frame.adapters._policyengine_us_source_index import (
    _index_policyengine_us_sources as _build_policyengine_us_source_index,
)
from microcosm.frame.adapters.policyengine_us_concepts import (
    POLICYENGINE_US_CONCEPT_MAPPING,
)
from microcosm.frame.bundle import Frame
from microcosm.frame.concept_mapping import ConceptMapping
from microcosm.frame.materialize import (
    engine_tables,
    materialize_nullable_booleans_for_pytables,
    put_frame_table,
    read_frame_table,
)
from microcosm.frame.rules import ExportContract
from microcosm.frame.scaling import ScaleFactor, apply_scale
from microcosm.frame.schema import EntitySchema, VariableMetadata
from microcosm.frame.units import US_SCHEMA
from microcosm.frame.weights import Weights

__all__ = [
    "POLICYENGINE_US_CONCEPT_MAPPING",
    "ConsumerReceipt",
    "PolicyEngineUSEngine",
    "PolicyEngineUSVariableMetadataIndex",
    "VariableDependencyClosure",
]

_PERSON_TABLE = "person"
_GROUP_TABLES: tuple[str, ...] = (
    "household",
    "tax_unit",
    "spm_unit",
    "family",
    "marital_unit",
)
_HOUSEHOLD_WEIGHT_COLUMN = "household_weight"
_FORMULA_OWNED_COMPAT_COLUMNS = frozenset(
    {
        # PolicyEngine-US PR #8614 made this an aggregate of the two source
        # leaves. Some published wheels can still report it as an input, but
        # Microcosm must not persist it as a final dataset input.
        "partnership_s_corp_income",
        # Dividends are sourced as qualified and non-qualified leaves. Persisting
        # either total can make the stored inputs internally inconsistent.
        "dividend_income",
        "ordinary_dividend_income",
        # Social Security is sourced and targeted through benefit-type leaves.
        # Persisting the aggregate can disagree with those leaves and mask the
        # engine-owned total.
        "social_security",
    }
)
# PolicyEngine-US declares the public Social Security component names its
# constructor migrates to their sources (policyengine-us 2.1xx): each
# component may be stored under that name, which the engine moves to the pure
# ``<name>_reported`` input, or under the ``_reported`` name itself, never
# both. The names have formulas, so the declaration, read off the installed
# engine, is what makes them storable inputs here.
_MIGRATED_INPUTS_MODULE = "tools/social_security_inputs.py"
_MIGRATED_INPUTS_DECLARATION = "SOCIAL_SECURITY_COMPONENTS"
_MIGRATED_INPUT_SOURCE_SUFFIX = "_reported"


def _validated_migrated_inputs(declared: object, *, source: str) -> frozenset[str]:
    if not isinstance(declared, (tuple, list, frozenset)) or not all(
        isinstance(name, str) and name for name in declared
    ):
        raise RuntimeError(
            f"{source}.{_MIGRATED_INPUTS_DECLARATION} must be a collection of "
            f"variable names; got {declared!r}."
        )
    return frozenset(declared)


def _policyengine_us_migrated_inputs(package_root: Path) -> frozenset[str]:
    """The public input names the installed engine migrates, read import-free.

    Empty when the installed wheel has no such declaration (it migrates
    nothing, and those names classify by their own formulas as before).
    """

    path = package_root / _MIGRATED_INPUTS_MODULE
    if not path.is_file():
        return frozenset()
    tree = ast.parse(path.read_text(), filename=str(path))
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == _MIGRATED_INPUTS_DECLARATION
            for target in statement.targets
        ):
            try:
                declared = ast.literal_eval(statement.value)
            except ValueError as exc:
                raise RuntimeError(
                    f"{path}: {_MIGRATED_INPUTS_DECLARATION} is not a literal "
                    "collection of variable names."
                ) from exc
            return _validated_migrated_inputs(declared, source=str(path))
    return frozenset()


def _engine_migrated_inputs(policyengine_us: Any) -> frozenset[str]:
    """The public input names the imported engine migrates (empty if none)."""

    import importlib

    module_name = f"{policyengine_us.__name__}.tools.social_security_inputs"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return frozenset()
        raise
    declared = getattr(module, _MIGRATED_INPUTS_DECLARATION, None)
    if declared is None:
        return frozenset()
    return _validated_migrated_inputs(declared, source=module_name)


def _migrated_input_conflicts(
    migrated: frozenset[str], present: Iterable[str]
) -> set[str]:
    """Migrated names stored together with their ``_reported`` input.

    PolicyEngine-US rejects a dataset that stores a component under both
    names, so such a migrated name is not a storable input.
    """

    present = set(present)
    return {
        name
        for name in migrated
        if name in present and f"{name}{_MIGRATED_INPUT_SOURCE_SUFFIX}" in present
    }


@dataclass(frozen=True)
class VariableDependencyClosure:
    """Static transitive variable graph for one PolicyEngine output.

    Edges are ordered ``(consumer, dependency)`` pairs and are deduplicated
    across source-reference sites.  The digest binds the installed engine
    version and the complete normalized graph, so a checked-in downstream
    input manifest can fail closed on either source or dependency drift
    without executing a microsimulation.
    """

    engine_version: str
    root: str
    input_leaves: tuple[str, ...]
    formula_nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    sha256: str


# PolicyEngine ``value_type`` (a Python type) → kernel dtype kind. Enum value
# types are not listed and fall back to ``"str"`` at the call site.
_DTYPE_KIND_BY_VALUE_TYPE: dict[type, str] = {
    float: "float",
    int: "int",
    bool: "bool",
    str: "str",
}
# PolicyEngine ``definition_period`` → kernel period semantics. Anything else
# (``"eternity"``, ``"day"``) is point-in-time state.
_PERIOD_BY_DEFINITION: dict[str, str] = {"year": "year", "month": "month"}

# --- BEGIN GENERATED VARIABLE AUDIT ---
# Regenerate with:
#   uv run python tools/refresh_us_generated_variable_audit.py
# The block below is generated from the installed wheels; never edit a
# digest or a name by hand. 121 default-system variables are
# created outside ordinary top-level ``class ...(Variable)``
# declarations, so the snapshot is tied to every source and activation
# surface that produced it: a changed wheel fails closed until this
# audit is refreshed, and never silently omits a newly generated
# formula-owned output. A name policyengine_us.spm.DATASET_SOURCE_INPUTS
# declares source-deliverable is recorded as an input leaf despite its
# fallback formula; spm.py is pinned so that declaration cannot drift.
_GENERATED_SOURCE_VERSION = "2.239.23"
_GENERATED_SOURCE_SHA256: dict[str, str] = {
    "model_api.py": "64d9e68b274e53b4bdcb17aa0fe1f08f84df84415a26d8517121e37e0d77176e",
    "reforms/reforms.py": (
        "0c21a70db09a1283265cf2c98c55542ebab0aa33df5eca2c5078b9567bb4e3d5"
    ),
    "reforms/states/mi/surtax.py": (
        "7b9ff5915df57d3d1d7901980d60dd82bf7e7479b5fe3c4f6268c50df1f61278"
    ),
    "spm.py": "627afdc1e39365514555b1302f91a432d2939b7ef825285ca35ccbabc2f65661",
    "system.py": "871bf13031b080e24f1c316360c20f2330b1f72d00f7187efd93ed57b104ada3",
    "variables/gov/puf.py": (
        "17545c43549ecf34016107bc8ed2dce25a53610afb802431a1b0ea6724215e7b"
    ),
    "variables/gov/states/ok/dhs/ccs/eligibility/ok_ccs_certified_assets.py": (
        "a162ee31e5b58d0f14f64333a7968a3787879ab091c48d6cbfaed01ac82cd216"
    ),
    "variables/gov/states/tax/income/_generate_state_mfs_variables.py": (
        "1b8a262ce480871dc03fc013b7342c736c0ddd3c1d4e6e9f36c0c60c4413c13e"
    ),
    "variables/household/demographic/geographic/state/in_state.py": (
        "a3792c642387b652752461c85c03e5a9cb39fab55b4e038270374dd7e7d8aa60"
    ),
}
_GENERATED_SPM_SOURCE_VERSION = "1.1.0"
_GENERATED_SPM_SOURCE_SHA256: dict[str, str] = {
    "policyengine_adapter.py": (
        "aa5c20cd94abd3287bec097e6f3544f1c822d708cf63cf34c9ce294c3a1e85f7"
    ),
}
_GENERATED_VARIABLE_GROUPS: tuple[tuple[tuple[str, ...], str, str, str, bool], ...] = (
    (
        ("mi_surtax",),
        "tax_unit",
        "float",
        "year",
        True,
    ),
    (
        tuple(
            "e00700 e01100 e01200 e02000 e03220 e03230 e03240 e03270 "
            "e03290 e03300 e03400 e03500 e07240 e07260 e07300 e09700 "
            "e09800 e09900 e11200 e18500 e19200 e19800 e20100 e20400 "
            "e24515 e24518 e26270 e27200 e32800 e58990 e62900 e87521 "
            "e87530 p08000".split()
        ),
        "person",
        "float",
        "year",
        False,
    ),
    (
        ("ok_ccs_certified_assets",),
        "spm_unit",
        "float",
        "month",
        False,
    ),
    (
        tuple(
            "ar_agi ar_itemized_deductions ar_standard_deduction "
            "ar_taxable_income dc_taxable_income de_agi "
            "de_itemized_deductions de_standard_deduction "
            "de_taxable_income ia_agi ia_itemized_deductions "
            "ia_standard_deduction ia_taxable_income "
            "ky_itemized_deductions ky_standard_deduction "
            "ky_taxable_income ms_itemized_deductions "
            "ms_standard_deduction ms_taxable_income mt_agi "
            "mt_itemized_deductions mt_standard_deduction "
            "mt_taxable_income".split()
        ),
        "tax_unit",
        "float",
        "year",
        True,
    ),
    (
        tuple(
            "AK AL AR AZ CA CO CT DC DE FL GA HI IA ID IL IN KS KY LA MA "
            "MD ME MI MN MO MS MT NC ND NE NH NJ NM NV NY OH OK OR PA PR "
            "RI SC SD TN TX UT VA VI VT WA WI WV WY".split()
        ),
        "household",
        "bool",
        "year",
        True,
    ),
    (
        tuple("is_household_spouse is_spm_independent_minor_role".split()),
        "person",
        "bool",
        "point",
        False,
    ),
    (
        tuple(
            "spm_unit_geographic_adjustment "
            "spm_unit_reference_spm_threshold spm_unit_spm_threshold "
            "spm_unit_spm_threshold_housing_portion "
            "spm_unit_unadjusted_spm_threshold".split()
        ),
        "spm_unit",
        "float",
        "year",
        True,
    ),
    (
        tuple("spm_measurement_adults spm_measurement_children".split()),
        "spm_unit",
        "int",
        "year",
        True,
    ),
)
# --- END GENERATED VARIABLE AUDIT ---


def _index_policyengine_us_sources(
    variables_root: Path,
    *,
    parameters_root: Path | None = None,
    helper_reviews: Mapping[str, HelperReview] | None = None,
) -> _PolicyEngineUSSourceIndex:
    """Thin adapter hook over the single combined source-index implementation."""

    return _build_policyengine_us_source_index(
        variables_root,
        parameters_root=parameters_root,
        helper_reviews=helper_reviews,
    )


def _index_policyengine_us_variable_sources(
    variables_root: Path,
) -> Mapping[str, _SourceVariableDefinition]:
    """Compatibility metadata view over the combined source index."""

    return _index_policyengine_us_sources(variables_root).definitions


def _audit_pinned_sources(
    label: str,
    package_root: Path,
    version: str,
    *,
    expected_version: str,
    digests: Mapping[str, str],
) -> None:
    """Fail closed unless the installed distribution is the audited one."""

    if version != expected_version:
        raise RuntimeError(
            "PolicyEngine-US generated-variable metadata has not been audited "
            f"for installed {label} version {version!r}; expected "
            f"{expected_version!r}."
        )
    for relative_path, expected_digest in digests.items():
        source_path = package_root / relative_path
        try:
            actual_digest = sha256(source_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise RuntimeError(
                f"Required PolicyEngine-US generated-variable source is "
                f"unavailable: {source_path}."
            ) from exc
        if actual_digest != expected_digest:
            raise RuntimeError(
                "PolicyEngine-US generated-variable source changed without a "
                f"metadata audit: {source_path}."
            )


def _index_policyengine_us_generated_variable_sources(
    package_root: Path,
    *,
    version: str,
    spm_package_root: Path,
    spm_version: str,
) -> Mapping[str, _SourceVariableDefinition]:
    """Return the audited generated-variable snapshot or fail closed.

    Two distributions produce the default system's generated variables:
    policyengine-us itself (the 50-state flags, the PUF leaves, the state MFS
    factory and the Michigan surtax reform) and spm-calculator, whose
    ``build_policyengine_variables`` ``system.py`` calls to install the SPM
    measurement thresholds and independence roles. Both are pinned, because a
    new spm-calculator alone can add a formula-owned output.
    """

    _audit_pinned_sources(
        "policyengine-us",
        package_root,
        version,
        expected_version=_GENERATED_SOURCE_VERSION,
        digests=_GENERATED_SOURCE_SHA256,
    )
    _audit_pinned_sources(
        "spm-calculator",
        spm_package_root,
        spm_version,
        expected_version=_GENERATED_SPM_SOURCE_VERSION,
        digests=_GENERATED_SPM_SOURCE_SHA256,
    )

    definitions: dict[str, _SourceVariableDefinition] = {}
    for names, entity, dtype, period, formula_owned in _GENERATED_VARIABLE_GROUPS:
        for name in names:
            if name in definitions:
                raise RuntimeError(
                    f"Duplicate audited PolicyEngine-US generated variable {name!r}."
                )
            definitions[name] = _SourceVariableDefinition(
                metadata=VariableMetadata(
                    name=name,
                    entity=entity,
                    dtype=dtype,
                    period=period,
                ),
                always_computed=formula_owned,
                formula_starts=(),
            )
    return MappingProxyType(definitions)


@lru_cache(maxsize=1)
def _installed_policyengine_us_variable_sources() -> _PolicyEngineUSSourceIndex:
    try:
        package = distribution("policyengine-us")
    except PackageNotFoundError as exc:
        raise ImportError(
            "The PolicyEngine-US metadata index requires the 'policyengine-us' "
            "package. Install it with 'microcosm-frame[policyengine]'."
        ) from exc
    package_root = Path(package.locate_file("policyengine_us"))
    variables_root = package_root / "variables"
    if not variables_root.is_dir():
        raise RuntimeError(
            "The installed PolicyEngine-US variable source tree is unavailable "
            f"at {variables_root}."
        )
    try:
        spm_package = distribution("spm-calculator")
    except PackageNotFoundError as exc:
        raise ImportError(
            "The PolicyEngine-US metadata index requires the 'spm-calculator' "
            "package, which policyengine-us 2.x installs to generate the SPM "
            "measurement variables. Install it with "
            "'microcosm-frame[policyengine]'."
        ) from exc
    generated = _index_policyengine_us_generated_variable_sources(
        package_root,
        version=package.version,
        spm_package_root=Path(spm_package.locate_file("spm_calculator")),
        spm_version=spm_package.version,
    )
    source_index = _index_policyengine_us_sources(
        variables_root,
        parameters_root=package_root / "parameters",
    )
    definitions = dict(source_index.definitions)
    duplicates = sorted(set(definitions) & set(generated))
    if duplicates:
        raise RuntimeError(
            "PolicyEngine-US generated-variable audit overlaps ordinary source "
            f"classes: {duplicates}."
        )
    definitions.update(generated)
    return _PolicyEngineUSSourceIndex(
        definitions=MappingProxyType(definitions),
        consumers=source_index.consumers,
        helper_consumers=source_index.helper_consumers,
    )


@lru_cache(maxsize=1)
def _installed_policyengine_us_consumers_following_helpers() -> Mapping[
    str, tuple[ConsumerReceipt, ...]
]:
    """Every reference site, a helper's reads also under its calling variables."""

    source_index = _installed_policyengine_us_variable_sources()
    merged = {
        target: set(receipts) for target, receipts in source_index.consumers.items()
    }
    for target, receipts in source_index.helper_consumers.items():
        merged.setdefault(target, set()).update(receipts)
    return MappingProxyType(
        {target: tuple(sorted(receipts)) for target, receipts in merged.items()}
    )


@lru_cache(maxsize=1)
def _installed_policyengine_us_migrated_inputs() -> frozenset[str]:
    try:
        package = distribution("policyengine-us")
    except PackageNotFoundError as exc:
        raise ImportError(
            "The PolicyEngine-US metadata index requires the 'policyengine-us' "
            "package. Install it with 'microcosm-frame[policyengine]'."
        ) from exc
    return _policyengine_us_migrated_inputs(
        Path(package.locate_file("policyengine_us"))
    )


class PolicyEngineUSVariableMetadataIndex:
    """Import-free PolicyEngine-US variable metadata read from installed source.

    Importing :mod:`policyengine_us` constructs a complete tax-benefit system,
    and constructing an adapter system registers thousands more variable
    modules. Ownership and physical-dtype guards need only the variable class
    declarations, so this index parses those declarations once and retains only
    compact metadata. The default system's generated variables come from a
    compact audited snapshot whose source and activation files are fingerprinted;
    an unreviewed wheel version or source change fails closed.

    A read inside a module-level helper function in ``variables/`` is recorded
    under the helper's name, which :meth:`variable_dependency_closure` does not
    follow, so by default a variable's graph stops where its formula calls
    such a helper. That is the graph the pool's pinned SSI contract and the
    US engine ABI lock record. With ``follow_helpers``, each helper read is
    also a read of every variable whose formula reaches the helper call,
    directly or through other helpers, at the helper's own reference site.
    ``follow_helpers`` changes the graph only: :meth:`consumer_receipts` names
    those variables with and without it.
    """

    def __init__(self, *, follow_helpers: bool = False) -> None:
        source_index = _installed_policyengine_us_variable_sources()
        self._definitions = source_index.definitions
        self._recorded_consumers = source_index.consumers
        self._helper_consumers = source_index.helper_consumers
        self._consumers = (
            _installed_policyengine_us_consumers_following_helpers()
            if follow_helpers
            else source_index.consumers
        )
        self._engine_version = distribution("policyengine-us").version
        # Public names the engine migrates to their sources: storable inputs
        # although their classes have formulas.
        self._migrated_inputs = _installed_policyengine_us_migrated_inputs()

    def variable_metadata(self, name: str) -> VariableMetadata:
        definition = self._definitions.get(name)
        if definition is None:
            raise ValueError(f"Unknown PolicyEngine-US source variable {name!r}.")
        return definition.metadata

    def variable_unit(self, name: str) -> str | None:
        """Return the ``unit`` a variable's class declares, or None.

        ``unit = USD`` reads as ``"currency-USD"``, as the engine stores it.
        None means the class declares no unit. The audited generated-variable
        snapshot records no unit, so its variables also report None.
        """

        definition = self._definitions.get(name)
        if definition is None:
            raise ValueError(f"Unknown PolicyEngine-US source variable {name!r}.")
        return definition.unit

    def variables(self) -> list[str]:
        return sorted(
            name
            for name, definition in self._definitions.items()
            if name not in _FORMULA_OWNED_COMPAT_COLUMNS
            and (name in self._migrated_inputs or not definition.formula_owned)
        )

    def consumer_receipts(self, name: str) -> tuple[ConsumerReceipt, ...]:
        """Return immutable external reference sites for an engine variable.

        Each site names the variable that reads ``name`` there. A read inside a
        module-level helper names every variable whose formula reaches the
        helper, directly or through other helpers in any file, at the line in
        the helper where the read happens. The helper's own name stays only
        where the index finds no such variable, for instance because a class
        uses the helper as its formula or only ``name`` itself calls it. A
        check that looks the reader up then fails instead of missing the read.
        """

        if name not in self._definitions:
            raise ValueError(f"Unknown PolicyEngine-US source variable {name!r}.")
        called = self._helper_consumers.get(name, ())
        # No formula has a line inside a helper, so every other record of such
        # a line is the helper's. That holds for a helper named like a variable
        # too (``ssi_countable_income`` is both).
        helper_lines = {(receipt.path, receipt.line) for receipt in called}
        recorded = (
            receipt
            for receipt in self._recorded_consumers.get(name, ())
            if (receipt.path, receipt.line) not in helper_lines
        )
        return tuple(sorted({*recorded, *called}))

    def variable_dependency_closure(self, name: str) -> VariableDependencyClosure:
        """Return the statically authenticated transitive graph for ``name``.

        The source index records references in the target-to-consumer
        direction.  This method inverts those receipts, walks outward from the
        requested output, and classifies each reachable definition exactly as
        :meth:`variables` does.  Multiple source sites for the same reference
        collapse to one semantic edge.
        """

        if name not in self._definitions:
            raise ValueError(f"Unknown PolicyEngine-US source variable {name!r}.")

        dependencies: dict[str, set[str]] = {}
        for target, receipts in self._consumers.items():
            for receipt in receipts:
                if receipt.consumer in self._definitions:
                    dependencies.setdefault(receipt.consumer, set()).add(target)

        reachable: set[str] = set()
        edges: set[tuple[str, str]] = set()
        pending = [name]
        while pending:
            consumer = pending.pop()
            if consumer in reachable:
                continue
            reachable.add(consumer)
            for target in dependencies.get(consumer, ()):
                edges.add((consumer, target))
                if target not in reachable:
                    pending.append(target)

        inputs = set(self.variables())
        input_leaves = tuple(sorted(reachable & inputs))
        formula_nodes = tuple(sorted(reachable - inputs))
        ordered_edges = tuple(sorted(edges))
        payload = {
            "engine_version": self._engine_version,
            "root": name,
            "input_leaves": list(input_leaves),
            "formula_nodes": list(formula_nodes),
            "edges": [list(edge) for edge in ordered_edges],
        }
        digest = sha256(
            json.dumps(
                payload,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return VariableDependencyClosure(
            engine_version=self._engine_version,
            root=name,
            input_leaves=input_leaves,
            formula_nodes=formula_nodes,
            edges=ordered_edges,
            sha256=digest,
        )

    def formula_owned_outputs(self, names: Iterable[str]) -> set[str]:
        requested = set(names)
        return set(requested & _FORMULA_OWNED_COMPAT_COLUMNS) | {
            name
            for name in requested
            if name not in self._migrated_inputs
            and (definition := self._definitions.get(name)) is not None
            and definition.formula_owned
        }

    def _engine_computed_columns(
        self,
        tables: Mapping[str, pd.DataFrame],
        *,
        period: int | str,
    ) -> set[str]:
        present = {column for frame in tables.values() for column in frame.columns}
        structural = {US_SCHEMA.person_id_column} | {
            column
            for group in US_SCHEMA.group_entities
            for column in (
                US_SCHEMA.id_column(group),
                US_SCHEMA.membership_column(group),
            )
        }
        # A migrated name is a storable input, unless its ``_reported``
        # input is stored too (the engine rejects both).
        return (
            set(present & _FORMULA_OWNED_COMPAT_COLUMNS)
            | _migrated_input_conflicts(self._migrated_inputs, present)
            | {
                name
                for name in present
                if name not in structural
                and name not in self._migrated_inputs
                and (definition := self._definitions.get(name)) is not None
                and definition.computed_at(period)
            }
        )


def _engine_dataset_source_inputs(policyengine_us: Any) -> frozenset[str]:
    """The engine's declared dataset source inputs, read off the engine itself.

    ``policyengine_us.spm.DATASET_SOURCE_INPUTS`` names the variables a
    population producer must deliver from the source even though the engine
    carries a fallback formula for them ("A population producer must retain
    its observed boolean instead of treating the fallback formula as
    ownership of the input"). The formula's presence is therefore not
    ownership, and this adapter classifies such a name as an input leaf. The
    declaration must be a non-empty frozenset of variable names disjoint from
    ``REJECTED_DATASET_INPUTS``; anything else fails closed rather than
    letting a malformed upstream declaration widen the persisted surface.
    """

    import importlib

    module_name = f"{policyengine_us.__name__}.spm"
    spm = importlib.import_module(module_name)
    declared = getattr(spm, "DATASET_SOURCE_INPUTS", None)
    rejected = getattr(spm, "REJECTED_DATASET_INPUTS", None)
    if (
        not isinstance(declared, frozenset)
        or not declared
        or not all(isinstance(name, str) and name for name in declared)
    ):
        raise RuntimeError(
            f"{module_name}.DATASET_SOURCE_INPUTS must be a non-empty frozenset "
            f"of variable names; got {declared!r}."
        )
    if not isinstance(rejected, frozenset):
        raise RuntimeError(
            f"{module_name}.REJECTED_DATASET_INPUTS must be a frozenset; got "
            f"{type(rejected).__name__}."
        )
    overlap = sorted(declared & rejected)
    if overlap:
        raise RuntimeError(
            f"{module_name} declares {overlap} both as dataset source inputs and "
            "as rejected dataset inputs; the adapter cannot classify them."
        )
    return frozenset(declared)


def _is_engine_computed(variable: Any, period: int | str | None = None) -> bool:
    """Return whether a PolicyEngine variable is computed by a formula.

    Input variables (read from data, what a pool must produce) are plain source
    variables. Formula-owned outputs may be backed by a direct formula or a
    formula mapping keyed by start date.
    """
    if getattr(variable, "adds", None) or getattr(variable, "subtracts", None):
        return True
    if period is not None:
        return variable.get_formula(str(period)) is not None
    if getattr(variable, "formula", None) is not None:
        return True
    formulas = getattr(variable, "formulas", None)
    return bool(formulas)


def _references_variable(consumer: Any, target: str) -> bool:
    """Whether ``consumer`` reads ``target`` in a way that makes it load-bearing.

    A take-up flag matters to the model only if some other variable consumes
    it: through an ``adds``/``subtracts`` aggregation (e.g. ``*_enrolled``
    variables that add a take-up flag), through a ``defined_for`` gate, or by
    naming it inside a formula body. A flag no variable reads is dead — the
    engine's own default never reaches an output, so seeding it in the dataset
    changes nothing.
    """
    import inspect

    for attr in ("adds", "subtracts"):
        value = getattr(consumer, attr, None)
        if isinstance(value, (list, tuple)) and target in value:
            return True
        if isinstance(value, str) and value == target:
            return True
    if getattr(consumer, "defined_for", None) == target:
        return True
    for attribute in dir(consumer):
        if attribute != "formula" and not attribute.startswith("formula_"):
            continue
        formula = getattr(consumer, attribute, None)
        if not callable(formula):
            continue
        try:
            source = inspect.getsource(formula)
        except (OSError, TypeError):
            continue
        if target in source:
            return True
    return False


def _enum_domain(variable: Any) -> tuple[str, ...]:
    possible_values = getattr(variable, "possible_values", None)
    members = getattr(possible_values, "__members__", None)
    if isinstance(members, Mapping):
        return tuple(str(name) for name in members)
    return ()


def _stored_enum_name(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    if isinstance(value, bytes):
        return value.decode()
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return str(value)


class PolicyEngineUSEngine:
    """RulesEngine adapter backed by ``policyengine_us``.

    Args:
        contract: Column-parity contract for :meth:`write_dataset` exports.
            ``None`` means an empty contract (no required/forbidden/closed
            surface checks).
        defaults: Scalar defaults broadcast onto the owning entity table for
            contract-required columns no bundle table provides.

    The PolicyEngine tax-benefit system is instantiated lazily and cached on
    first metadata lookup, so constructing the adapter never imports
    ``policyengine_us``.
    """

    country = "us"

    def __init__(
        self,
        contract: ExportContract | None = None,
        defaults: Mapping[str, object] | None = None,
        spm: Mapping[str, object] | None = None,
    ) -> None:
        self._contract = contract if contract is not None else ExportContract.empty()
        self._defaults = dict(defaults or {})
        # Explicit SPM measurement selection, forwarded verbatim to the engine
        # as ``Microsimulation(spm=...)``.  PolicyEngine-US 2.0.0 stopped
        # inferring SPM geography from an absent county: an SPM-dependent
        # variable now raises ``SPMInputError(SPM_GEOGRAPHY_REQUIRED)`` unless
        # the caller supplies five-digit string county FIPS or selects
        # ``{"geography_kind": "national"}`` (or a fixed ``"metro"`` area with
        # its ``geography_id``).  ``None`` keeps the engine default, which is
        # county measurement, so a Frame that already carries ``county_fips``
        # is measured on its own counties exactly as before.  A stage that runs
        # before geography assignment must pass the national selection rather
        # than let the default raise.
        self._spm = None if spm is None else dict(spm)
        self._system: Any = None

    # ------------------------------------------------------------------
    # Variable metadata
    # ------------------------------------------------------------------

    def variable_metadata(self, name: str) -> VariableMetadata:
        """Return entity, dtype kind, and period semantics for a variable.

        Maps the PolicyEngine variable's ``value_type`` to a kernel dtype kind
        (``float``/``int``/``bool``/``str``; enums are reported as ``str``) and
        its ``definition_period`` to period semantics (``year``/``month``, with
        ``eternity``/``day`` reported as ``point``).

        Raises:
            ImportError: If ``policyengine_us`` is not installed.
            ValueError: If the variable is unknown to the tax-benefit system.
        """
        variable = self._variable(name)
        return VariableMetadata(
            name=name,
            entity=variable.entity.key,
            dtype=_DTYPE_KIND_BY_VALUE_TYPE.get(variable.value_type, "str"),
            period=_PERIOD_BY_DEFINITION.get(
                getattr(variable, "definition_period", "year"), "point"
            ),
        )

    def variable_unit(self, name: str) -> str | None:
        """Return the variable's ``unit``, or None when it declares none."""

        return self._variable(name).unit

    def variables(self) -> list[str]:
        """Return the engine's input variable names (those without a formula).

        Computed/formula-owned variables are excluded — a pool produces inputs,
        not outputs.

        Raises:
            ImportError: If ``policyengine_us`` is not installed.
        """
        system_variables = self._tax_benefit_system().variables
        source_inputs = self._dataset_source_inputs() | self._migrated_inputs()
        return sorted(
            name
            for name, variable in system_variables.items()
            if name not in _FORMULA_OWNED_COMPAT_COLUMNS
            and (name in source_inputs or not _is_engine_computed(variable))
        )

    def formula_owned_outputs(self, names: Iterable[str]) -> set[str]:
        """Return which of ``names`` are engine formula-owned, not input leaves.

        A name is formula-owned when the tax-benefit system computes it —
        directly or through an ``adds``/``subtracts`` aggregation or a
        start-date formula mapping — or when it is one of the
        compatibility-blocked aggregates the adapter refuses to persist even
        though some published wheels still report them as inputs
        (:data:`_FORMULA_OWNED_COMPAT_COLUMNS`). This is the complement of
        :meth:`variables` restricted to ``names``: persisting a formula-owned
        variable as a dataset input pins its baseline and masks reforms, so
        callers deriving an imputation/export surface reject exactly this set
        instead of maintaining a hand-written blocklist that goes stale as
        PolicyEngine-US adds variables (microcosm issue #301).

        Names unknown to the tax-benefit system are not flagged: they cannot be
        classified as formula-owned here, and the export/enum guards own
        unknown columns.

        Raises:
            ImportError: If ``policyengine_us`` is not installed.
        """
        variables = self._tax_benefit_system().variables
        source_inputs = self._dataset_source_inputs() | self._migrated_inputs()
        flagged: set[str] = set()
        for name in names:
            if name in _FORMULA_OWNED_COMPAT_COLUMNS:
                flagged.add(name)
                continue
            if name in source_inputs:
                continue
            variable = variables.get(name)
            if variable is not None and _is_engine_computed(variable):
                flagged.add(name)
        return flagged

    def take_up_variables(self) -> list[str]:
        """Return the engine's take-up-flag variable names, sorted.

        A take-up flag is a boolean variable whose name begins ``takes_up`` or
        carries a ``take_up_seed`` marker (the model-side draw seed some
        programs migrate to). The set is discovered from engine metadata rather
        than hard-coded, so a take-up variable PolicyEngine-US adds is picked up
        automatically (microcosm issue #312).

        Raises:
            ImportError: If ``policyengine_us`` is not installed.
        """
        system_variables = self._tax_benefit_system().variables
        return sorted(
            name
            for name in system_variables
            if name.startswith("takes_up") or "take_up_seed" in name
        )

    def take_up_contract(self) -> dict[str, dict[str, object]]:
        """Classify every take-up variable against the installed engine.

        For each name from :meth:`take_up_variables`, report the engine facts
        that decide whether the dataset must seed the flag:

        - ``entity`` — the entity the flag lives on.
        - ``value_type`` — ``"bool"``, ``"int"``, ... (the Python type name).
        - ``default`` — the engine default (``True`` means "everyone eligible
          takes up unless the dataset says otherwise").
        - ``engine_computed`` — whether PolicyEngine-US computes the flag with
          a formula, ``adds``/``subtracts`` aggregation, or a start-date
          formula mapping. ``True`` means the model draws take-up itself and
          the dataset must NOT seed the flag (it would fight the draw).
        - ``consumers`` — the variables that read the flag (empty means dead:
          seeding it changes no output).
        - ``engine_class`` — the derived class:
            ``"model_simulated"`` if ``engine_computed``;
            ``"dead"`` if no consumer reads it;
            ``"data_seeded"`` otherwise (an input leaf defaulting to universal
            take-up that the dataset must populate or ship known-wrong
            participation).

        This is the engine-derived half of the take-up contract inventory: a
        checked-in table records the intended per-program treatment and a test
        asserts it against this method, so the classification tracks the pinned
        engine version instead of a remembered snapshot (same
        metadata-derivation doctrine as :meth:`formula_owned_outputs`, microcosm
        issue #312).

        Raises:
            ImportError: If ``policyengine_us`` is not installed.
        """
        system_variables = self._tax_benefit_system().variables
        names = self.take_up_variables()
        name_set = set(names)
        consumers: dict[str, list[str]] = {name: [] for name in names}
        for consumer_name, consumer in system_variables.items():
            if consumer_name in name_set:
                continue
            for target in names:
                if _references_variable(consumer, target):
                    consumers[target].append(consumer_name)

        contract: dict[str, dict[str, object]] = {}
        for name in names:
            variable = system_variables[name]
            engine_computed = _is_engine_computed(variable)
            reads = sorted(consumers[name])
            if engine_computed:
                engine_class = "model_simulated"
            elif not reads:
                engine_class = "dead"
            else:
                engine_class = "data_seeded"
            default = getattr(variable, "default_value", None)
            if variable.value_type in _DTYPE_KIND_BY_VALUE_TYPE:
                default_value: object = default
                value_type = variable.value_type.__name__
            else:
                default_value = _stored_enum_name(default)
                value_type = "enum"
            contract[name] = {
                "entity": variable.entity.key,
                "value_type": value_type,
                "default": default_value,
                "engine_computed": engine_computed,
                "consumers": reads,
                "engine_class": engine_class,
            }
        return contract

    def default_values(self, names: Sequence[str]) -> dict[str, object]:
        """Return engine default values for the given input variable names.

        Only names the tax-benefit system knows as input variables with a
        declared default are returned: non-formula inputs and the public
        names the engine migrates to their ``_reported`` sources, which
        :meth:`variables` lists as inputs too. Unknown names and formula-owned
        variables are silently omitted, so callers can pass a whole export
        surface. Declared dataset source inputs are also omitted: permission
        to store an observation is not permission to invent one. Enum
        defaults are normalized to their stored member name (the
        representation datasets persist).

        Raises:
            ImportError: If ``policyengine_us`` is not installed.
        """
        variables = self._tax_benefit_system().variables
        source_inputs = self._dataset_source_inputs()
        migrated = self._migrated_inputs()
        defaults: dict[str, object] = {}
        for name in names:
            variable = variables.get(name)
            if (
                variable is None
                or name in source_inputs
                or (name not in migrated and _is_engine_computed(variable))
            ):
                continue
            default = getattr(variable, "default_value", None)
            if default is None:
                continue
            if variable.value_type not in _DTYPE_KIND_BY_VALUE_TYPE:
                stored = _stored_enum_name(default)
                if stored is None:
                    continue
                defaults[name] = stored
            else:
                defaults[name] = default
        return defaults

    def _entity_of(self, name: str) -> str:
        """Return the entity key a variable lives on (internal use)."""
        return self._variable(name).entity.key

    def entity_schema(self) -> EntitySchema:
        """Return the US entity schema (no engine import required)."""
        return US_SCHEMA

    def concept_mapping(self) -> ConceptMapping:
        """Return the concept-to-input mapping (no engine import required)."""
        return POLICYENGINE_US_CONCEPT_MAPPING

    # ------------------------------------------------------------------
    # Materialization
    # ------------------------------------------------------------------

    def materialize(
        self,
        bundle: Frame,
        variables: Sequence[str],
        period: int | str,
    ) -> Mapping[str, np.ndarray]:
        """Compute ``variables`` for ``period`` with a Microsimulation.

        Builds a dataset for ``period`` from the bundle's entity tables
        (with the bundle's household weights as ``household_weight``), runs a
        ``Microsimulation`` over it, and calculates each variable. The
        simulation holds ``period`` alone, not policyengine-us's projection
        to later years (see :meth:`_read_year_dataset`).

        Args:
            bundle: A US-schema bundle.
            variables: PolicyEngine variable names to compute.
            period: Period to compute for (e.g. ``2026``).

        Returns:
            One array per variable, row-aligned to the variable's entity
            table in the bundle.

        Raises:
            ImportError: If ``policyengine_us`` is not installed.
            ValueError: If a computed array's length does not match its
                entity table (a structural mismatch the kernel refuses to
                pass through).

        A caller that has to inspect or release the engine afterwards calls
        :meth:`build_microsimulation` and :meth:`calculate_variables` itself;
        this method is those two calls.
        """
        simulation = self.build_microsimulation(bundle, period)
        return self.calculate_variables(simulation, bundle, variables, period)

    def build_microsimulation(self, bundle: Frame, period: int | str) -> Any:
        """The ``Microsimulation`` :meth:`materialize` computes on.

        The dataset holds the bundle's entity tables for ``period`` alone,
        with the bundle's household weights as ``household_weight``, and the
        engine receives this adapter's SPM selection. The caller owns the
        engine: it can read what the engine computed and release it.
        """
        microsimulation_class = self._import_policyengine_us().Microsimulation
        tables = self._engine_tables(bundle)
        dataset = self._read_year_dataset(tables, period)
        return microsimulation_class(
            dataset=dataset,
            **({"spm": dict(self._spm)} if self._spm is not None else {}),
        )

    def calculate_variables(
        self,
        simulation: Any,
        bundle: Frame,
        variables: Sequence[str],
        period: int | str,
    ) -> dict[str, np.ndarray]:
        """Calculate ``variables`` for ``period`` on an engine built from ``bundle``.

        Returns one array per variable, row-aligned to the variable's entity
        table in the bundle, and raises ``ValueError`` when an array's length
        differs from that table's, as :meth:`materialize` does.
        """
        results: dict[str, np.ndarray] = {}
        for name in variables:
            entity = self._entity_of(name)
            values = np.asarray(simulation.calculate(name, period=period))
            expected = bundle.n(entity)
            if values.shape != (expected,):
                raise ValueError(
                    f"Materialized variable {name!r} has shape {values.shape} "
                    f"but entity {entity!r} has {expected} row(s)."
                )
            results[name] = values
        return results

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_contract(self) -> ExportContract:
        """Return the column-parity contract exports are gated against."""
        return self._contract

    def write_dataset(
        self,
        bundle: Frame,
        path: str | Path,
        period: int | str,
    ) -> None:
        """Write the bundle as a ``USSingleYearDataset`` HDF5 file.

        Applies the export gate: forbidden and formula-owned columns block the
        export, defaults are broadcast onto the owning entity table for
        required columns no table provides, closed contracts reject unexpected
        non-structural columns, and a dataset with violations is never
        written. After writing, the dataset is reloaded and every persisted
        column verified (round-trip check).

        Args:
            bundle: A US-schema bundle.
            path: Destination ``.h5`` path.
            period: Dataset time period (e.g. ``2026``).

        Raises:
            ImportError: If ``policyengine_us`` is not installed.
            ValueError: If ``path`` does not end in ``.h5``, the contract is
                violated (the message lists missing/forbidden/formula-owned/
                unexpected columns), or the round-trip verification fails.
        """
        output_path = Path(path)
        if output_path.suffix != ".h5":
            raise ValueError(f"path must end with '.h5', got {output_path.name!r}.")
        contract = self._contract
        tables = self._engine_tables(bundle)

        present_columns: set[str] = set()
        for frame in tables.values():
            present_columns.update(frame.columns)

        defaulted: set[str] = set()
        missing_required: list[str] = []
        for column in contract.required:
            if column in present_columns:
                continue
            if column in self._defaults:
                target = self._default_entity(column)
                if target in tables:
                    tables[target][column] = self._defaults[column]
                    present_columns.add(column)
                    defaulted.add(column)
                    continue
            missing_required.append(column)

        forbidden_present = set(contract.forbidden).intersection(present_columns)
        migrated_conflicts = _migrated_input_conflicts(
            self._migrated_inputs(), present_columns
        )
        formula_owned_present = (
            self._engine_computed_columns(tables, period=period) - migrated_conflicts
        ) | set(contract.formula_owned_excluded).intersection(present_columns)
        unexpected: set[str] = set()
        if contract.closed:
            allowed = (
                set(contract.required)
                | set(contract.optional)
                | self._structural_columns()
                | {_HOUSEHOLD_WEIGHT_COLUMN}
            )
            unexpected = present_columns - allowed

        enum_domain_failures = self._enum_domain_failures(tables)

        if (
            forbidden_present
            or missing_required
            or formula_owned_present
            or migrated_conflicts
            or unexpected
            or enum_domain_failures
        ):
            raise ValueError(
                "Export contract violated; nothing was written. Missing "
                f"required column(s): {sorted(missing_required)}; forbidden "
                f"column(s) present: {sorted(forbidden_present)}; formula-owned "
                f"column(s) present: {sorted(formula_owned_present)}; column(s) "
                "stored under both the migrated name and its "
                f"{_MIGRATED_INPUT_SOURCE_SUFFIX!r} input: "
                f"{sorted(migrated_conflicts)}; unexpected column(s) "
                f"present: {sorted(unexpected)}; enum-domain violation(s): "
                f"{enum_domain_failures}."
            )

        self._write_and_verify(tables, period=int(period), output_path=output_path)

    # ------------------------------------------------------------------
    # Lazy engine plumbing
    # ------------------------------------------------------------------

    def _dataset_source_inputs(self) -> frozenset[str]:
        """Names the engine declares source-deliverable despite a fallback formula."""

        cached = getattr(self, "_dataset_source_inputs_cache", None)
        if cached is None:
            cached = _engine_dataset_source_inputs(self._import_policyengine_us())
            self._dataset_source_inputs_cache = cached
        return cached

    def _migrated_inputs(self) -> frozenset[str]:
        """Public names the engine migrates to their ``_reported`` sources."""

        cached = getattr(self, "_migrated_inputs_cache", None)
        if cached is None:
            cached = _engine_migrated_inputs(self._import_policyengine_us())
            self._migrated_inputs_cache = cached
        return cached

    def _import_policyengine_us(self) -> Any:
        try:
            import policyengine_us
        except ImportError as exc:
            raise ImportError(
                "The PolicyEngine-US adapter requires the 'policyengine-us' "
                "package. Install it with 'microcosm-frame[policyengine]'."
            ) from exc
        return policyengine_us

    def _tax_benefit_system(self) -> Any:
        if self._system is None:
            self._system = self._import_policyengine_us().CountryTaxBenefitSystem()
        return self._system

    def _variable(self, name: str) -> Any:
        variables = self._tax_benefit_system().variables
        if name not in variables:
            raise ValueError(f"Unknown PolicyEngine-US variable {name!r}.")
        return variables[name]

    def _engine_tables(self, bundle: Frame) -> dict[str, pd.DataFrame]:
        """Copy the bundle's tables and materialize the household weights.

        The bundle owns the typed weights; the engine wants them as the
        ``household_weight`` column on the household table. The typed weights
        are always authoritative: any ``household_weight`` column already on
        the table is overwritten (never trusted), so a stale or leftover
        column can never override calibrated weights on export.
        """
        expected = (_PERSON_TABLE, *_GROUP_TABLES)
        if set(bundle.entities) != set(expected):
            raise ValueError(
                f"PolicyEngine-US adapter requires the US entities "
                f"{list(expected)}; bundle has {list(bundle.entities)}."
            )
        # The export contract materializes household weights only, so the
        # entity set is pinned rather than inherited from the bundle's
        # weighted entities.
        tables = engine_tables(bundle, weighted_entities=("household",))
        return {name: tables[name] for name in expected}

    def _build_dataset(
        self, tables: Mapping[str, pd.DataFrame], period: int | str
    ) -> Any:
        from policyengine_us.data import USSingleYearDataset

        return USSingleYearDataset(
            person=tables[_PERSON_TABLE].copy(),
            household=tables["household"].copy(),
            tax_unit=tables["tax_unit"].copy(),
            spm_unit=tables["spm_unit"].copy(),
            family=tables["family"].copy(),
            marital_unit=tables["marital_unit"].copy(),
            time_period=int(period),
        )

    def _read_year_dataset(
        self, tables: Mapping[str, pd.DataFrame], period: int | str
    ) -> Any:
        """The tables as an engine dataset whose years end at ``period``.

        Given a ``USSingleYearDataset``, ``Microsimulation`` extends it with
        an uprated copy of each later year up to the last year of the CPI-U
        parameter (2035 on policyengine-us 2.2.1). The engine then stores
        every year's inputs, and each branch it opens (federal itemization,
        some state taxes) copies all of them again. ``materialize`` reads
        only ``period``, which is the dataset's own year, and no
        policyengine-us formula reads a later year's data. So the adapter
        stops the extension at ``period`` (:func:`us_dataset_through`).
        """
        return us_dataset_through(self._build_dataset(tables, period), int(period))

    def _default_entity(self, column: str) -> str:
        """Owning table for a defaulted column, from PolicyEngine metadata.

        A column unknown to the tax-benefit system defaults to the person
        table.
        """
        variables = self._tax_benefit_system().variables
        if column in variables:
            return variables[column].entity.key
        return _PERSON_TABLE

    def _engine_computed_columns(
        self,
        tables: Mapping[str, pd.DataFrame],
        *,
        period: int | str,
    ) -> set[str]:
        """PolicyEngine-computed columns present in the pending export.

        Formula-owned columns cannot be allowed through implicitly: if a
        source table carries a PolicyEngine output name such as ``ssi``,
        keeping it in the HDF5 file turns that formula output into an input
        and masks reforms. Such columns must be removed upstream before the
        writer is called, after checking aggregate deltas.
        """
        variables = self._tax_benefit_system().variables
        migrated = self._migrated_inputs()
        source_inputs = self._dataset_source_inputs() | migrated
        present = {column for frame in tables.values() for column in frame.columns}
        structural = self._structural_columns()
        # A migrated name is a storable input, unless its ``_reported`` input
        # is stored too (the engine rejects both).
        return (
            set(present & _FORMULA_OWNED_COMPAT_COLUMNS)
            | _migrated_input_conflicts(migrated, present)
            | {
                column
                for column in present
                if column not in structural
                and column not in source_inputs
                and column in variables
                and _is_engine_computed(variables[column], period=period)
            }
        )

    def _enum_domain_failures(
        self,
        tables: Mapping[str, pd.DataFrame],
    ) -> list[str]:
        """Return enum input columns carrying values outside engine domains."""
        variables = self._tax_benefit_system().variables
        structural = self._structural_columns()
        failures: list[str] = []
        for entity, frame in tables.items():
            for column in frame.columns:
                if column in structural or column not in variables:
                    continue
                allowed = set(_enum_domain(variables[column]))
                if not allowed:
                    continue
                invalid: list[str] = []
                for value in frame[column].to_numpy(dtype=object):
                    name = _stored_enum_name(value)
                    if name not in allowed:
                        invalid.append("<missing>" if name is None else name)
                if invalid:
                    failures.append(
                        f"{entity}.{column}: {len(invalid)}/{len(frame)} value(s) "
                        "outside enum domain; invalid examples "
                        f"{sorted(set(invalid))[:8]}; allowed values "
                        f"{sorted(allowed)[:8]}"
                    )
        return failures

    def _structural_columns(self) -> set[str]:
        """Entity ids and memberships required to reconstruct the frame."""
        schema = self.entity_schema()
        return {schema.person_id_column} | {
            column
            for group in schema.group_entities
            for column in (schema.id_column(group), schema.membership_column(group))
        }

    def _write_and_verify(
        self,
        tables: Mapping[str, pd.DataFrame],
        *,
        period: int,
        output_path: Path,
    ) -> None:
        """Persist PolicyEngine-US tables and verify its dataset round-trip.

        This owns the same entity-table HDF layout as ``USSingleYearDataset``
        while routing every Frame table through Microcosm's nullable-boolean
        boundary. It then reloads through ``USSingleYearDataset`` and asserts
        every column from a non-empty table survived.

        Raises:
            ValueError: If a column expected after reload is missing.
        """
        from policyengine_us.data import USSingleYearDataset

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.unlink(missing_ok=True)
        materialized_tables = {
            name: materialize_nullable_booleans_for_pytables(table).table
            for name, table in tables.items()
        }
        with pd.HDFStore(str(output_path), mode="w") as store:
            for name in (_PERSON_TABLE, *_GROUP_TABLES):
                table = tables[name]
                if len(table) > 0:
                    put_frame_table(
                        store,
                        name,
                        table,
                        preferred_format="table",
                        data_columns=True,
                    )
            store.put(
                "_time_period",
                pd.Series([int(period)]),
                format="table",
            )

        expected_columns: set[str] = set()
        for frame in tables.values():
            if len(frame) > 0:
                expected_columns.update(frame.columns)

        reloaded = USSingleYearDataset(file_path=str(output_path))
        with pd.HDFStore(str(output_path), mode="r") as store:
            logical_tables = {
                name: read_frame_table(store, name)
                for name in (_PERSON_TABLE, *_GROUP_TABLES)
                if len(tables[name]) > 0
            }
        persisted_columns: set[str] = set()
        dtype_mismatches: list[str] = []
        for name in (_PERSON_TABLE, *_GROUP_TABLES):
            external_table = getattr(reloaded, name)
            reloaded_table = logical_tables.get(name, external_table)
            persisted_columns.update(external_table.columns)
            source_table = materialized_tables.get(name)
            if source_table is None or len(source_table) == 0:
                continue
            for column in source_table.columns:
                if column not in reloaded_table.columns:
                    continue
                source_kind = source_table[column].dtype.kind
                reloaded_kind = reloaded_table[column].dtype.kind
                # Treat the numeric kinds (int/uint/float) as compatible; a
                # round-trip that turns a number into a string (or drops a
                # column's values) is the failure this guards against.
                numeric = {"i", "u", "f"}
                same = source_kind == reloaded_kind or (
                    source_kind in numeric and reloaded_kind in numeric
                )
                if not same:
                    dtype_mismatches.append(
                        f"{name}.{column}: {source_kind!r}->{reloaded_kind!r}"
                    )

        missing = expected_columns - persisted_columns
        if missing:
            raise ValueError(
                "Export round-trip verification failed; columns absent after "
                f"reload: {sorted(missing)}."
            )
        if dtype_mismatches:
            raise ValueError(
                "Export round-trip verification failed; dtype changed on "
                f"reload: {sorted(dtype_mismatches)}."
            )


# ----------------------------------------------------------------------
# Static aging support: the series PolicyEngine-US uprates by, and the
# multi-year dataset a projected frame exports to.
# ----------------------------------------------------------------------

_POPULATION_SERIES = "calibration.gov.census.populations.total"
_PER_CAPITA_SUFFIX = "_per_capita"
_NATIONAL_TOTAL_PREFIXES = ("calibration.gov.cbo.", "calibration.gov.irs.soi.")


def _dataset_uprating_path(system: Any, column: str) -> str | None:
    """Use the same override precedence as PolicyEngine's dataset extension."""
    from policyengine_us.data.economic_assumptions import MICRODATA_UPRATING_OVERRIDES

    variable = system.variables.get(column)
    if variable is None:
        return None
    return MICRODATA_UPRATING_OVERRIDES.get(column) or getattr(
        variable, "uprating", None
    )


def _is_national_total(path: str) -> bool:
    return path.startswith(_NATIONAL_TOTAL_PREFIXES) and not path.endswith(
        _PER_CAPITA_SUFFIX
    )


def uprating_series(
    columns: Iterable[str],
    years: Iterable[int],
    *,
    system: Any | None = None,
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, float]], dict[str, str]]:
    """The series PolicyEngine-US uprates ``columns`` by, evaluated at ``years``.

    Reads the dataset-extension override, then the variable's ``uprating``
    parameter path. A CBO or IRS SOI path that names a national total (directly,
    or through a ``<total>_per_capita`` series PolicyEngine-US derives) is returned as a
    total, so static aging can solve its factor against the reweighted frame.
    Any other path is a per-person rate or a price index and is returned as
    an index. The population series that uprates the weights is skipped:
    static aging carries the weights itself.

    Args:
        columns: Variable names to look up; unknown names and variables
            without an uprating are skipped.
        years: Years to evaluate every series at (include the base year).
        system: A ``CountryTaxBenefitSystem``; the adapter's cached system
            when ``None``.

    Returns:
        ``(totals, indices, column_series)``: two ``series -> {year: value}``
        mappings and the ``column -> series`` mapping that uses them.
    """
    if system is None:
        system = PolicyEngineUSEngine()._tax_benefit_system()
    from policyengine_core.parameters.operations.get_parameter import get_parameter

    years = tuple(int(year) for year in years)
    totals: dict[str, dict[int, float]] = {}
    indices: dict[str, dict[int, float]] = {}
    column_series: dict[str, str] = {}
    for column in columns:
        path = _dataset_uprating_path(system, column)
        if not path or path == _POPULATION_SERIES:
            continue
        parameter = get_parameter(system.parameters, path)
        derived_from = getattr(parameter, "metadata", {}).get("derived_from")
        if derived_from and _is_national_total(derived_from):
            series_path, is_total = derived_from, True
        elif _is_national_total(path):
            series_path, is_total = path, True
        else:
            series_path, is_total = path, False
        table = totals if is_total else indices
        if series_path not in table:
            series_parameter = get_parameter(system.parameters, series_path)
            table[series_path] = {
                year: float(series_parameter(f"{year}-01-01")) for year in years
            }
        column_series[column] = series_path
    return totals, indices, column_series


def series_provenance(
    series: Iterable[str],
    years: Iterable[int],
    *,
    system: Any | None = None,
) -> dict[str, Any]:
    """Where national series come from, and the population behind them.

    For receipts. Each path in ``series`` is followed link by link until a
    parameter names no next link (:func:`_next_link`): its ``uprating``, read
    as policyengine-core reads it, or, when it has none, the parameter it is
    ``derived_from``. Every parameter met on the way, and the population
    series that uprates PolicyEngine-US's weights, is listed once with the
    references in its metadata block; references attached to single values
    are not collected. One parameter's list may name several vintages; which
    values come from which vintage is not in the metadata.

    Args:
        series: Parameter paths, such as the totals :func:`uprating_series`
            returns.
        years: Years to evaluate the population series at.
        system: A ``CountryTaxBenefitSystem``; the adapter's cached system
            when ``None``.

    Returns:
        ``{"population_series": path, "population": {year: value},
        "series": {path: [path, next link, ...]},
        "references": {parameter path: [reference, ...]}}``, each reference
        as :func:`_reference` gives it.

    Raises:
        ValueError: If a parameter's ``uprating`` or ``derived_from`` names
            no parameter path, or a chain returns to a parameter in it.
    """
    if system is None:
        system = PolicyEngineUSEngine()._tax_benefit_system()
    from policyengine_core.parameters.operations.get_parameter import get_parameter

    references: dict[str, list[Any]] = {}

    def visit(path: str) -> Any:
        parameter = get_parameter(system.parameters, path)
        if path not in references:
            cited = _metadata(parameter).get("reference") or []
            if isinstance(cited, (str, Mapping)):
                cited = [cited]
            references[path] = [_reference(entry) for entry in cited]
        return parameter

    chains: dict[str, list[str]] = {}
    for path in series:
        chain = [path]
        following = _next_link(path, visit(path))
        while following is not None:
            if following in chain:
                raise ValueError(
                    f"The links from parameter {path!r} form a cycle: "
                    f"{' -> '.join([*chain, following])}."
                )
            chain.append(following)
            following = _next_link(following, visit(following))
        chains[path] = chain
    population = visit(_POPULATION_SERIES)
    return {
        "population_series": _POPULATION_SERIES,
        "population": {
            int(year): float(population(f"{int(year)}-01-01")) for year in years
        },
        "series": chains,
        "references": references,
    }


def _metadata(parameter: Any) -> Mapping[str, Any]:
    return getattr(parameter, "metadata", None) or {}


def _next_link(path: str, parameter: Any) -> str | None:
    """The parameter the values of ``parameter``, at ``path``, come from.

    ``metadata["uprating"]`` is read as policyengine-core's
    ``normalize_uprating_metadata`` reads it: a parameter path, ``"self"``
    (the parameter extends its own values, which ends the chain) or a
    mapping whose ``"parameter"`` is one of those. A parameter without an
    ``uprating`` links to its ``metadata["derived_from"]``, as a
    ``<total>_per_capita`` series PolicyEngine-US derives links to its total.
    ``None`` ends the chain.

    Raises:
        ValueError: If the ``uprating`` or ``derived_from`` is present but
            names no parameter path.
    """
    metadata = _metadata(parameter)
    if metadata.get("uprating") is not None:
        key = "uprating"
        link = metadata[key]
        if isinstance(link, Mapping):
            link = link.get("parameter")
        if link == "self":
            return None
    elif metadata.get("derived_from") is not None:
        key = "derived_from"
        link = metadata[key]
    else:
        return None
    if not isinstance(link, str) or not link:
        raise ValueError(
            f"Parameter {path!r} has {key} metadata {metadata[key]!r}, "
            "which names no parameter path."
        )
    return link


def _reference(entry: Any) -> Any:
    """One reference from a parameter's metadata, as text.

    A mapping keeps the ``"title"`` and ``"href"`` it gives (those not
    empty); a mapping with neither keeps every key. Anything else becomes
    its text.
    """
    if isinstance(entry, Mapping):
        return {
            key: str(entry[key]) for key in ("title", "href") if entry.get(key)
        } or {key: str(value) for key, value in entry.items()}
    return str(entry)


def us_dataset_through(dataset: Any, end_year: int) -> Any:
    """A one-year ``USSingleYearDataset`` extended only to ``end_year``.

    Given a ``USSingleYearDataset``, ``Microsimulation`` adds an uprated copy
    of each later year up to the last year of the CPI-U parameter and stores
    every year's inputs; a simulation that reads no year after ``end_year``
    pays for those years in memory and gains nothing. policyengine-us's own
    ``extend_single_year_dataset`` with ``end_year`` returns a
    ``USMultiYearDataset`` holding the dataset's year through ``end_year``,
    which ``Microsimulation`` takes as already extended.
    """
    from policyengine_us.data import extend_single_year_dataset

    return extend_single_year_dataset(dataset, end_year=int(end_year))


def multi_year_dataset(
    bundle: Frame,
    base_year: int,
    years: Mapping[int, tuple[np.ndarray, Mapping[str, ScaleFactor]]],
) -> Any:
    """Build a ``USMultiYearDataset`` from a base-year bundle and its
    projected years.

    Args:
        bundle: The base-year US-schema bundle.
        base_year: The bundle's year.
        years: ``year -> (household weights, column factors)`` for each
            projected year after ``base_year``, as static aging produces them.
            Factors may target numeric columns with a dataset uprating rule;
            identifiers, memberships, weights and demographics remain fixed.
            A ``SignedScale`` applies separate positive factors to positive
            and negative base-year amounts, preserving each record's sign.

    Returns:
        A ``policyengine_us.data.USMultiYearDataset`` holding the base year
        and every projected year, with each year's household weights and
        factored columns. The engine reads it as already extended and applies
        no uprating of its own.
    """
    from policyengine_us.data import USMultiYearDataset

    if any(not isinstance(year, Integral) or year <= base_year for year in years):
        raise ValueError(
            f"Projection years must be integers after base year {base_year}."
        )
    engine = PolicyEngineUSEngine()
    base_tables = engine._engine_tables(bundle)
    protected_columns = (
        {bundle.schema.entity_id_column(entity) for entity in bundle.entities}
        | {
            bundle.schema.membership_column(group)
            for group in bundle.schema.group_entities
        }
        | {f"{entity}_weight" for entity in bundle.entities}
    )
    datasets = [engine._build_dataset(base_tables, base_year)]
    for year in sorted(years):
        weights, factors = years[year]
        try:
            weights = Weights(
                values=weights, kind=bundle.weights_for("household").kind
            ).values
        except ValueError as exc:
            raise ValueError(f"{year}: invalid household weights: {exc}") from exc
        if len(weights) != len(base_tables["household"]):
            raise ValueError(
                f"{year}: {len(weights)} household weights for "
                f"{len(base_tables['household'])} households."
            )
        tables = {name: table.copy() for name, table in base_tables.items()}
        tables["household"]["household_weight"] = weights
        for column, factor in factors.items():
            owner = next(
                (name for name, table in tables.items() if column in table.columns),
                None,
            )
            if owner is None:
                raise ValueError(
                    f"{year}: factored column {column!r} is not in the bundle."
                )
            if (
                column in protected_columns
                or not _dataset_uprating_path(engine._tax_benefit_system(), column)
                or engine.variable_metadata(column).dtype not in ("float", "int")
                or pd.api.types.is_bool_dtype(tables[owner][column].dtype)
            ):
                raise ValueError(f"{year}: column {column!r} cannot be factored.")
            try:
                values = apply_scale(
                    tables[owner][column].to_numpy(dtype=float), factor
                )
            except ValueError as exc:
                raise ValueError(
                    f"{year}: cannot scale column {column!r}: {exc}"
                ) from exc
            tables[owner][column] = values
        datasets.append(engine._build_dataset(tables, year))
    return USMultiYearDataset(datasets=datasets)
