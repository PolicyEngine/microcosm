"""Shared materialization of declarative Ledger target bindings."""

from __future__ import annotations

import functools
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

from microcosm.calibrate import TargetRegistry
from microcosm.frame import fragmentation_warnings_silenced

Provider = Callable[[Any, Mapping[str, Any], int | str], np.ndarray]

# Banded measures declare their slice in two places: the contract binding
# names the variable to band on (``groupby_variable``), and each compiled
# spec carries its own band's lower edge in Ledger filter metadata. Two
# encodings are in use — a numeric lower bound (HMRC SPI income bands) and a
# published range label (DWP award bands, in monthly units, hence
# ``band_period_factor``) — and both reduce to one lower edge. A band's upper
# edge is its sibling's lower edge within the same compiled contract target,
# except for DWP's half-open labels ("£20.00 to under £40.00", "Under £20.00"),
# which publish their own exclusive upper edge and keep it. Edges must
# never derive from an exclusion-pruned roster, or excluding a band silently
# widens its lower neighbour; only the compiled register's top band runs to
# infinity unless the binding declares a source-unit ``band_upper_bound``.
# Entity-count indicators: a value of one per record of the owning entity.
_COUNT_VALUE_VARIABLES = frozenset({"household_count", "person_count", "benunit_count"})
#: ``count_of`` values :func:`baseline_flag_crosstab` reads as ones.
_CROSSTAB_COUNT_OF = frozenset({"household", "person", "household_count"})

_BAND_LOWER_BOUND_SUFFIX = "_lower_bound"
_LEDGER_FILTER_PREFIX = "ledger_filter_"
_RANGE_LABEL = re.compile(
    r"([\d,]+(?:\.\d+)?)\s*(?:to(?:\s+under)?|–|—|-)\s*(?:£\s*)?([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_OPEN_LABEL = re.compile(
    r"([\d,]+(?:\.\d+)?)\s*(?:or more|or over|and over|and above|\+)",
    re.IGNORECASE,
)
# DWP's half-open amount bands publish their own exclusive upper edge:
# "£20.00 to under £40.00", and the bottom band "Under £20.00" (lower edge
# zero). The bottom form needs the pound sign, so an age filter such as
# "Under 25" never reads as an amount band.
_HALF_OPEN_LABEL = re.compile(
    r"^\s*£?\s*([\d,]+(?:\.\d+)?)\s*to\s+under\s*£?\s*([\d,]+(?:\.\d+)?)\s*$",
    re.IGNORECASE,
)
_UNDER_LABEL = re.compile(r"^\s*under\s*£\s*([\d,]+(?:\.\d+)?)\s*$", re.IGNORECASE)
#: An opt-in reading of whole-pence amount bands. DWP publishes UC award bands
#: as "£0.01 to £100.00", "£100.01 to £200.00", ..., "£2,500.01 or over": each
#: band starts a penny above its predecessor's top, so the band is the
#: upper-closed interval (label lower - £0.01, next label lower - £0.01] in
#: source units, and model values are compared in whole pence, so an award of
#: a penny a month lands in the bottom band (microcosm#1095). Where the top
#: category is not bound, ``band_upper_bound`` closes the last bound band.
WHOLE_PENCE_UPPER_CLOSED = "whole_pence_upper_closed"
BAND_SEMANTICS = frozenset({WHOLE_PENCE_UPPER_CLOSED})
_PENNY = 0.01
_MISSING_COLUMN = re.compile(r"^'(?:([a-z_0-9]+)\.)?([A-Za-z_0-9]+)'$")

#: Provider kinds whose values are additionally masked by the binding's
#: ``filters`` and ``household_conditions`` (and by a declared band on
#: ``groupby_variable``) after the provider runs. A gated measure can then be
#: scoped by a geography fan-out predicate or sliced into published bands the
#: same way a plain prepared column is. Other providers compute their own
#: population and stay closed to filters.
FILTER_AWARE_PROVIDER_KINDS = frozenset({"parameter_gated_threshold"})


class MeasureProvider(Protocol):
    """Provider of adapter-level variables needed for target materialization.

    ``knows`` answers whether the provider can compute a variable for a given
    entity. ``compute`` returns the values and a short receipted route. The
    returned array is injected into fresh probe adapters only; it is never
    written back to the source frame.
    """

    def knows(self, entity: str, variable: str) -> bool: ...

    def compute(self, entity: str, variable: str) -> tuple[np.ndarray, str]: ...


#: Prefix of the measure-input column a resolved counterfactual delta lands in.
COUNTERFACTUAL_DELTA_COLUMN_PREFIX = "counterfactual_delta__"


def counterfactual_column(binding: Mapping[str, Any]) -> str:
    """The slash-free measure-input column of a counterfactual binding's delta.

    A provider with ``counterfactual_delta(binding, period)`` resolves the
    binding's per-row delta into this column; slashes in the metric name are
    replaced because the prepared frame's HDF writer refuses them.
    """

    metric = str(binding.get("metric_name") or "")
    if not metric:
        raise ValueError("a counterfactual binding needs a metric_name")
    return COUNTERFACTUAL_DELTA_COLUMN_PREFIX + re.sub(r"[^0-9A-Za-z_]", "_", metric)


#: Prefix of the measure-input column a resolved value lands in when the frame
#: already stores the variable (microcosm#1324). A stored column holds the
#: frame's own period; the provider computes the value at the binding's
#: measurement period, and writing it under the bare name would overwrite the
#: stored column that filters, conditions and later stages still read.
ENGINE_PERIOD_COLUMN_PREFIX = "engine_period__"


def measure_input_column(adapter: Any, entity: str, variable: str) -> str:
    """The column a resolved measure input is injected under.

    A variable the adapter's frame stores goes under the reserved
    ``engine_period__`` name; any other variable keeps its own name, as
    before. An adapter that declares no ``stored_columns`` keeps every
    variable's own name.
    """

    stored = getattr(adapter, "stored_columns", None)
    if stored is not None and variable in stored.get(entity, ()):
        return ENGINE_PERIOD_COLUMN_PREFIX + variable
    return variable


def inject_measure_inputs(
    adapter: Any, measure_inputs: Mapping[tuple[str, str], np.ndarray]
) -> None:
    """Write resolved measure inputs into an adapter's working tables.

    A working table that shares its frame's columns keeps the frame's pandas
    blocks, which may be many, so pandas' "highly fragmented" warning is
    silenced while the columns are inserted.
    """

    with fragmentation_warnings_silenced():
        for (entity, variable), values in measure_inputs.items():
            column = measure_input_column(adapter, entity, variable)
            adapter.tables[entity][column] = values


def drop_injected_measure_inputs(
    adapter: Any,
    measure_inputs: Mapping[tuple[str, str], np.ndarray],
    original_columns: Mapping[str, set[str]],
) -> None:
    """Drop the columns :func:`inject_measure_inputs` added to an adapter."""

    for entity, variable in measure_inputs:
        column = measure_input_column(adapter, entity, variable)
        if column not in original_columns[entity]:
            adapter.tables[entity].drop(columns=[column], inplace=True)


@dataclass(frozen=True)
class MaterializationSkip:
    """One target measure the interpreter could not prepare."""

    name: str
    measure: str
    reason: str


@dataclass(frozen=True)
class MeasureResolution:
    """Adapter-level variables resolved for target materialization."""

    measure_inputs: Mapping[tuple[str, str], np.ndarray]
    receipt: Mapping[str, Any]


class BandEdgeCoverageError(RuntimeError):
    """A supplied band-edge register does not cover a materialized spec.

    Deliberately not a :class:`ValueError`: the per-spec materialization loop
    converts ValueErrors into :class:`MaterializationSkip` entries, and a
    register that cannot bound a spec is a wrong-register problem for the
    whole run, not a per-spec data defect — it must refuse, never let the
    target quietly drop out of the solve (#792 review finding 2).
    """


class MeasureResolutionError(RuntimeError):
    """Raised when simulated measure resolution cannot bind the registry."""

    def __init__(self, message: str, *, receipt: Mapping[str, Any]):
        super().__init__(message)
        self.receipt = dict(receipt)


@dataclass(frozen=True)
class TargetMaterializationResult:
    """Prepared target columns and skipped-measure diagnostics."""

    adapter: Any
    registry: TargetRegistry
    skipped: tuple[MaterializationSkip, ...] = field(default_factory=tuple)

    def report(self) -> dict[str, object]:
        """Return a serialisable diagnostic report."""

        return {
            "prepared_count": len(self.registry) - len(self.skipped),
            "skipped_count": len(self.skipped),
            "skipped": [skip.__dict__ for skip in self.skipped],
        }


def assert_calibration_input_finite(frame: Any) -> None:
    """Refuse NaN-bearing float inputs before calibration materialization."""

    failures: list[str] = []
    for entity in frame.entities:
        table = frame.table(entity)
        for column in table.columns:
            series = table[column]
            if getattr(series.dtype, "kind", None) != "f":
                continue
            count = int(series.isna().sum())
            if count:
                failures.append(f"{entity}.{column}: {count}")
    if failures:
        raise ValueError(
            "Calibration input contains NaN float values: " + "; ".join(failures)
        )


def resolve_target_measures(
    adapter_factory: Callable[[], Any],
    registry: TargetRegistry,
    provider: MeasureProvider,
    *,
    period: int | str,
    max_rounds: int = 8,
    contract_targets: Mapping[str, Mapping[str, Any]] | None = None,
    band_edge_registry: TargetRegistry | None = None,
) -> MeasureResolution:
    """Resolve provider-computed inputs until target materialization binds.

    ``adapter_factory`` must return a fresh adapter over the same frame each
    round. Previously resolved values are injected into those probe adapters'
    working tables only, then the shared target-binding interpreter is retried.

    The source frame is never mutated. The guarantee rests on the adapter's
    working tables taking every write through pandas, not on the later
    ``restore``: ``UKFrameTargetAdapter``'s working tables are shallow copies
    of the frame's tables under pandas copy-on-write, so a pandas write moves
    the written column to new memory and leaves the frame's alone. Any
    adapter passed here must hold working tables that no pandas write reaches
    the frame through: shallow copies under copy-on-write, or deep copies.
    ``test_uk_national_calibration.py`` holds that property directly, on the
    source frame rather than on the restored output.
    """

    validate_period = getattr(provider, "validate_period", None)
    if callable(validate_period):
        validate_period(period)
    contract = _measure_resolution_contract(
        registry, provider, contract_targets=contract_targets
    )
    measure_inputs: dict[tuple[str, str], np.ndarray] = {}
    receipt: dict[str, Any] = {
        "rounds": [],
        "attached": {},
        "provider": _measure_provider_receipt(provider),
    }
    all_skips: list[dict[str, Any]] = []
    specs_by_name = {spec.name: spec for spec in registry.specs}

    for round_index in range(max_rounds):
        probe = adapter_factory()
        _inject_measure_inputs(probe, measure_inputs)
        # With a provider at hand, a stored value column read at a period the
        # frame does not hold is routed to the provider (microcosm#1324).
        result = materialize_target_bindings(
            probe,
            registry,
            contract,
            period=period,
            band_edge_registry=band_edge_registry,
            route_stored_values=True,
        )
        skipped = tuple(result.skipped)
        # The probe holds this round's measure columns; free them before the
        # provider computes this round's missing measures.
        del probe, result
        round_receipt = {
            "round": round_index,
            "provided_before": len(measure_inputs),
            "skipped": [skip.__dict__ for skip in skipped],
        }
        receipt["rounds"].append(round_receipt)
        all_skips.extend({**skip.__dict__, "round": round_index} for skip in skipped)
        if not skipped:
            return MeasureResolution(
                measure_inputs=MappingProxyType(dict(measure_inputs)),
                receipt=MappingProxyType(receipt),
            )

        provided_before = set(measure_inputs)
        provided_this_round: set[tuple[str, str]] = set()
        progressed = False
        for skip in skipped:
            reason = str(skip.reason)
            if "counterfactual_delta" in reason or "counterfactual delta" in reason:
                key, values, route = _resolve_counterfactual_skip(
                    skip,
                    specs_by_name=specs_by_name,
                    contract=contract,
                    provider=provider,
                    period=period,
                    provided_this_round=provided_this_round,
                    provided_before=provided_before,
                    receipt=receipt,
                    all_skips=all_skips,
                )
                if values is not None:
                    measure_inputs[key] = values
                    provided_this_round.add(key)
                    receipt["attached"][f"{key[0]}.{key[1]}"] = route
                    receipt["provider"] = _measure_provider_receipt(provider)
                    progressed = True
                continue
            match = _MISSING_COLUMN.match(reason)
            if match is None:
                _raise_measure_resolution(
                    f"unparseable target materialization skip reason: {reason}",
                    receipt,
                    all_skips,
                )
            entity, variable = match.group(1), match.group(2)
            if entity is None:
                entity = _provider_entity_for(provider, variable)
            if entity is None:
                _raise_measure_resolution(
                    f"target measure {variable!r} did not identify an entity",
                    receipt,
                    all_skips,
                )
            key = (entity, variable)
            if key in provided_this_round:
                continue
            if key in provided_before:
                _raise_measure_resolution(
                    f"{entity}.{variable} remained unmaterializable after injection",
                    receipt,
                    all_skips,
                )
            if not provider.knows(entity, variable):
                _raise_measure_resolution(
                    f"provider does not know {entity}.{variable}",
                    receipt,
                    all_skips,
                )
            try:
                values, route = provider.compute(entity, variable)
            except Exception as exc:  # noqa: BLE001 - receipt preserves cause
                _raise_measure_resolution(
                    f"provider failed computing {entity}.{variable}: {exc}",
                    receipt,
                    all_skips,
                )
            measure_inputs[key] = np.asarray(values)
            # Providers can learn the comparison contract while resolving
            # inputs (for example, UC claim-state/date proxies). Preserve the
            # post-computation receipt, not only the pre-resolution snapshot.
            receipt["provider"] = _measure_provider_receipt(provider)
            provided_this_round.add(key)
            receipt["attached"][f"{entity}.{variable}"] = route
            progressed = True
        if not progressed:
            _raise_measure_resolution(
                f"measure materialization made no progress on round {round_index}",
                receipt,
                all_skips,
            )

    _raise_measure_resolution(
        f"measure materialization did not converge after {max_rounds} rounds",
        receipt,
        all_skips,
    )


def _resolve_counterfactual_skip(
    skip: MaterializationSkip,
    *,
    specs_by_name: Mapping[str, Any],
    contract: Mapping[str, Mapping[str, Any]],
    provider: MeasureProvider,
    period: int | str,
    provided_this_round: set[tuple[str, str]],
    provided_before: set[tuple[str, str]],
    receipt: dict[str, Any],
    all_skips: list[dict[str, Any]],
) -> tuple[tuple[str, str], np.ndarray | None, str]:
    """Resolve one counterfactual skip through the provider, or refuse.

    Returns the measure-input key and the delta, or ``None`` values when this
    round already provided the key (several fan-out specs share one binding).
    """

    resolve = getattr(provider, "counterfactual_delta", None)
    spec = specs_by_name.get(skip.name)
    target = (
        None
        if spec is None
        else contract.get(str(spec.metadata.get("contract_target_id")))
    )
    if not callable(resolve) or target is None:
        _raise_measure_resolution(
            "counterfactual target measure cannot be resolved",
            receipt,
            all_skips,
        )
    binding = target["bindings"]["policyengine"]
    entity = str(binding.get("from_entity") or spec.entity)
    key = (entity, counterfactual_column(binding))
    if key in provided_this_round:
        return key, None, ""
    if key in provided_before:
        _raise_measure_resolution(
            f"{entity}.{key[1]} remained unmaterializable after injection",
            receipt,
            all_skips,
        )
    try:
        values, route = resolve(binding, binding.get("measurement_period", period))
    except Exception as exc:  # noqa: BLE001 - receipt preserves cause
        _raise_measure_resolution(
            f"provider failed computing counterfactual {entity}.{key[1]}: {exc}",
            receipt,
            all_skips,
        )
    return key, np.asarray(values, dtype=float), str(route)


def _measure_resolution_contract(
    registry: TargetRegistry,
    provider: MeasureProvider,
    *,
    contract_targets: Mapping[str, Mapping[str, Any]] | None,
) -> Mapping[str, Mapping[str, Any]]:
    if contract_targets is not None:
        return contract_targets
    for owner in (registry, provider):
        value = getattr(owner, "contract_targets", None)
        if value is not None:
            return value
    raise TypeError(
        "resolve_target_measures requires contract_targets, or a registry/provider "
        "with a contract_targets attribute."
    )


def _measure_provider_receipt(provider: MeasureProvider) -> Mapping[str, Any]:
    receipt = getattr(provider, "receipt", None)
    if callable(receipt):
        return dict(receipt())
    return {"class": type(provider).__name__}


def _provider_entity_for(provider: MeasureProvider, variable: str) -> str | None:
    entity_for = getattr(provider, "entity_for", None)
    if callable(entity_for):
        value = entity_for(variable)
        return None if value is None else str(value)
    return None


def _inject_measure_inputs(
    adapter: Any, measure_inputs: Mapping[tuple[str, str], np.ndarray]
) -> None:
    inject_measure_inputs(adapter, measure_inputs)


def _raise_measure_resolution(
    message: str,
    receipt: dict[str, Any],
    skips: list[dict[str, Any]],
) -> None:
    receipt["skips"] = list(skips)
    raise MeasureResolutionError(message, receipt=receipt)


def _band_lower_edge(spec: Any, binding: Mapping[str, Any]) -> float | None:
    """This spec's band lower edge in model units, or None if unbanded.

    Reads the compiled spec's Ledger filter metadata: a ``*_lower_bound``
    entry when the publisher gives numeric edges, otherwise a range label
    such as ``"£500.01 to £600.00"`` or ``"5 or more"``. ``band_period_factor``
    converts published units to the model's (monthly award bands to annual).
    Non-band filters — ``ledger_filter_family_type = "Single, no children"``
    — carry no numeric range and are ignored here; the binding's own
    ``filters`` list applies those.
    """

    metadata = getattr(spec, "metadata", None) or {}
    factor = float(binding.get("band_period_factor", 1) or 1)
    numeric: list[tuple[str, float]] = []
    labelled: list[tuple[str, float]] = []
    for key, value in sorted(metadata.items()):
        if not key.startswith(_LEDGER_FILTER_PREFIX):
            continue
        if key.endswith(_BAND_LOWER_BOUND_SUFFIX):
            numeric.append((key, float(str(value).replace(",", ""))))
            continue
        if _UNDER_LABEL.match(str(value)):
            labelled.append((key, 0.0))
            continue
        match = _RANGE_LABEL.search(str(value)) or _OPEN_LABEL.search(str(value))
        if match is not None:
            labelled.append((key, float(match.group(1).replace(",", ""))))
    for candidates in (numeric, labelled):
        if not candidates:
            continue
        return _select_band_edge(spec, binding, candidates) * factor
    return None


def _band_label_upper_edge(spec: Any, binding: Mapping[str, Any]) -> float | None:
    """The exclusive upper edge a half-open band label publishes, if any.

    ``"£20.00 to under £40.00"`` and ``"Under £20.00"`` state their own upper
    edge, so the band never borrows it from a sibling (whose exclusion would
    otherwise widen it), in model units after ``band_period_factor``.
    """

    metadata = getattr(spec, "metadata", None) or {}
    factor = float(binding.get("band_period_factor", 1) or 1)
    uppers: list[tuple[str, float]] = []
    for key, value in sorted(metadata.items()):
        if not key.startswith(_LEDGER_FILTER_PREFIX) or key.endswith(
            _BAND_LOWER_BOUND_SUFFIX
        ):
            continue
        match = _HALF_OPEN_LABEL.match(str(value)) or _UNDER_LABEL.match(str(value))
        if match is not None:
            upper = match.group(match.lastindex or 1).replace(",", "")
            uppers.append((key, float(upper)))
    if not uppers:
        return None
    return _select_band_edge(spec, binding, uppers) * factor


def _select_band_edge(
    spec: Any,
    binding: Mapping[str, Any],
    candidates: Sequence[tuple[str, float]],
) -> float:
    """Pick the band edge belonging to this binding's groupby variable.

    A spec can carry several Ledger filters, and more than one of them can
    look like a band — an age filter alongside an income band, say. Slicing
    on the wrong variable's edges produces plausible-looking but wrong
    subpopulation totals, so the edge is bound to the declared banding
    dimension and an unresolvable tie refuses rather than picking the
    alphabetically-first key.
    """

    if len(candidates) == 1:
        return candidates[0][1]
    declared = binding.get("band_filter_dimension")
    wanted = {
        f"{_LEDGER_FILTER_PREFIX}{name}"
        for name in (declared, binding.get("groupby_variable"))
        if name
    }
    matched = [
        value
        for key, value in candidates
        if any(key == name or key.startswith(f"{name}_") for name in wanted)
    ]
    if len(matched) == 1:
        return matched[0]
    raise ValueError(
        f"banded measure {getattr(spec, 'measure', '?')!r} carries "
        f"{len(candidates)} band-like Ledger filters "
        f"({', '.join(key for key, _ in candidates)}) and "
        f"{'none' if not matched else 'several'} of them belong to "
        f"groupby_variable {binding.get('groupby_variable')!r}; declare "
        "band_filter_dimension on the binding to name the banding dimension."
    )


def _band_edges_by_group(
    registry: TargetRegistry,
    contract_targets: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[float]]:
    """Sorted band lower edges per contract target that declares bands.

    Grouped by contract target rather than by dimension: two measures can
    share a dimension while publishing different band sets, and taking the
    union of their edges would slice each measure on the other's boundaries.
    """

    edges: dict[str, set[float]] = {}
    for spec in registry.specs:
        contract_target_id = str(
            (getattr(spec, "metadata", None) or {}).get("contract_target_id", "")
        )
        target = contract_targets.get(contract_target_id)
        if target is None:
            continue
        binding = target.get("bindings", {}).get("policyengine", {})
        if not binding.get("groupby_variable"):
            continue
        lower = _band_lower_edge(spec, binding)
        if lower is not None:
            edges.setdefault(contract_target_id, set()).add(lower)
    return {key: sorted(values) for key, values in edges.items()}


def _band_bounds(
    spec: Any,
    binding: Mapping[str, Any],
    band_edges: Sequence[float],
) -> tuple[float, float]:
    """The half-open ``[lower, upper)`` this spec's band covers.

    Raises rather than returning an unsliced column: a banded measure whose
    band cannot be read would otherwise report the whole population as if it
    were one band, which is the failure this function exists to end.
    """

    lower = _band_lower_edge(spec, binding)
    if lower is None:
        raise ValueError(
            f"banded measure {getattr(spec, 'measure', '?')!r} declares "
            f"groupby_variable {binding['groupby_variable']!r} but its spec "
            "carries no readable band edge"
        )
    if lower not in band_edges:
        raise BandEdgeCoverageError(
            f"banded measure {getattr(spec, 'measure', '?')!r} carries band lower edge "
            f"{lower!r} that is absent from its contract target's band-edge set "
            f"{list(band_edges)!r}; the band-edge register does not cover this spec's "
            "band — pass the compiled (pre-exclusion) register this spec was pruned from."
        )
    upper = math.inf
    for edge in band_edges:
        if edge > lower:
            upper = edge
            break
    semantics = _band_semantics(binding)
    if semantics == WHOLE_PENCE_UPPER_CLOSED:
        if "band_upper_bound_inclusive" in binding:
            raise ValueError(
                "whole_pence_upper_closed bands are closed above; declare no "
                "band_upper_bound_inclusive"
            )
        factor = float(binding.get("band_period_factor", 1) or 1)
        step = _PENNY * factor
        closed_upper = upper - step
        # A consumer may bind only the finite portion of a published
        # histogram. band_upper_bound is then the closed top of the last bound
        # band in source units, so that band does not absorb a separately
        # published, unbound top-coded category.
        if "band_upper_bound" in binding:
            declared_upper = float(binding["band_upper_bound"]) * factor
            if not math.isfinite(declared_upper) or declared_upper <= lower - step:
                raise ValueError(
                    "band_upper_bound requires a finite bound above the band's "
                    "lower edge"
                )
            closed_upper = min(closed_upper, declared_upper)
        return lower - step, closed_upper
    own_upper = _band_label_upper_edge(spec, binding)
    if own_upper is not None:
        if not own_upper > lower:
            raise ValueError(
                f"banded measure {getattr(spec, 'measure', '?')!r} publishes an "
                f"upper edge {own_upper!r} that is not above its lower edge "
                f"{lower!r}"
            )
        upper = own_upper
    # A consumer may bind only the finite portion of a published histogram.
    # Declare its source-unit ceiling instead of allowing the last included
    # row to absorb a separately published, unbound top-coded category.
    if "band_upper_bound" in binding:
        inclusive = binding.get("band_upper_bound_inclusive")
        factor = float(binding.get("band_period_factor", 1))
        declared_upper = float(binding["band_upper_bound"]) * factor
        if (
            not isinstance(inclusive, bool)
            or not math.isfinite(factor)
            or factor <= 0
            or not math.isfinite(declared_upper)
            or declared_upper <= lower
        ):
            raise ValueError(
                "band_upper_bound requires a finite bound above the lower "
                "edge, a positive period factor and an explicit boolean "
                "band_upper_bound_inclusive"
            )
        if inclusive:
            declared_upper = np.nextafter(declared_upper, math.inf)
        upper = min(upper, declared_upper)
    elif "band_upper_bound_inclusive" in binding:
        raise ValueError("band_upper_bound_inclusive requires band_upper_bound")
    return lower, upper


def materialize_target_bindings(
    adapter: Any,
    registry: TargetRegistry,
    contract_targets: Mapping[str, Mapping[str, Any]],
    *,
    period: int | str,
    providers: Mapping[str, Provider] | None = None,
    band_edge_registry: TargetRegistry | None = None,
    route_stored_values: bool = False,
) -> TargetMaterializationResult:
    """Prepare measure columns declared by compiled Ledger target specs.

    A plain-column binding's value is read at its measurement period: the
    binding's ``measurement_period``, else ``period`` (microcosm#1324). An
    adapter with ``column_at`` reads an injected engine-period value first;
    with ``route_stored_values`` (the measure resolver's probes) a stored
    column that holds another period is reported missing, so the resolver
    computes it at the measurement period. Without it (frame-only routes, no
    provider) the stored column is read as it is. Filters, conditions and
    bands keep their stored reads: who a row counts is fixed at the frame.
    A provider binding reads its columns as the frame holds them, so a
    period it declares must be one its value reads hold. A declared period
    that any one read misses refuses the run: for a provider row on any
    frame with a period model, and for a plain row that declares any period
    but the calibration period, on a frame with period metadata.
    """

    provider_registry = {**default_provider_registry(), **(providers or {})}
    band_edges = _band_edges_by_group(
        registry if band_edge_registry is None else band_edge_registry,
        contract_targets,
    )
    skipped: list[MaterializationSkip] = []
    for spec in registry.specs:
        contract_target_id = spec.metadata.get("contract_target_id")
        target = contract_targets.get(str(contract_target_id))
        binding = target["bindings"]["policyengine"] if target is not None else {}
        binding = _with_geography_predicate(binding, spec)
        if (
            hasattr(adapter, "has_column")
            and adapter.has_column(spec.entity, spec.measure)
            and "measurement_period" not in binding
            and not binding.get("require_matching_fact_period")
        ):
            continue
        if target is None:
            skipped.append(
                MaterializationSkip(
                    name=spec.name,
                    measure=spec.measure,
                    reason="missing_contract_target",
                )
            )
            continue
        # A period-constrained binding must validate its fact and prepare again.
        # A pre-existing column has no period provenance and may be stale.
        kind = binding.get("kind")
        try:
            measurement_period = binding.get("measurement_period", period)
            if binding.get("require_matching_fact_period") and str(
                spec.metadata.get("ledger_fact_period")
            ) != str(measurement_period):
                raise ValueError(
                    f"observation period {spec.metadata.get('ledger_fact_period')!r} "
                    f"does not match declared measurement period {measurement_period}"
                )
            filter_aware = not kind or str(kind) in FILTER_AWARE_PROVIDER_KINDS
            # Before the band: a row read at two years is refused, not
            # skipped for want of its band edges.
            _refuse_ignored_measurement_period(spec, binding, adapter, period)
            band = None
            if filter_aware and binding.get("groupby_variable"):
                band = _band_bounds(
                    spec,
                    binding,
                    band_edges.get(str(contract_target_id), ()),
                )
            if kind:
                provider = provider_registry.get(str(kind))
                if provider is None:
                    raise ValueError(f"unsupported binding kind {kind!r}")
                values = provider(adapter, binding, measurement_period)
                if filter_aware:
                    entity = str(binding.get("from_entity") or spec.entity)
                    values = np.where(
                        _binding_mask(adapter, entity, binding, values, band=band),
                        values,
                        0.0,
                    )
            else:
                values = _prepared_column_values(
                    adapter,
                    spec.entity,
                    binding,
                    band=band,
                    period=measurement_period,
                    route_stored=route_stored_values,
                )
            adapter.set_column(spec.entity, spec.measure, values)
        except (KeyError, TypeError, ValueError) as error:
            skipped.append(
                MaterializationSkip(
                    name=spec.name,
                    measure=spec.measure,
                    reason=str(error),
                )
            )
    return TargetMaterializationResult(adapter, registry, tuple(skipped))


def default_provider_registry() -> dict[str, Provider]:
    """Return the generic provider engines keyed by binding kind."""

    return {
        "parameter_gated_threshold": parameter_gated_threshold,
        "baseline_flag_crosstab": baseline_flag_crosstab,
        "input_substitution_counterfactual": input_substitution_counterfactual,
    }


def parameter_gated_threshold(
    adapter: Any,
    binding: Mapping[str, Any],
    period: int | str,
) -> np.ndarray:
    """Materialize an indicator/value gated by a period parameter."""

    gate = float(adapter.parameter(str(binding["gate_parameter"]), period))
    gated = _column(
        adapter, str(binding.get("from_entity") or "person"), binding["gated_variable"]
    )
    comparison = str(binding.get("gate_comparison") or ">")
    mask = _compare(gated, comparison, gate)
    value_variable = binding.get("value_variable")
    if value_variable and value_variable != "person_count":
        return np.where(
            mask,
            _column(
                adapter,
                str(binding.get("from_entity") or "person"),
                str(value_variable),
            ),
            0.0,
        )
    return mask.astype(float)


def baseline_flag_crosstab(
    adapter: Any,
    binding: Mapping[str, Any],
    period: int | str,
) -> np.ndarray:
    """Materialize a baseline affected-flag crosstab column."""

    del period
    entity = str(binding.get("from_entity") or "household")
    flag = _column(adapter, entity, binding["affected_flag_variable"]).astype(bool)
    value_variable = str(binding.get("value_variable") or "")
    count_of = str(binding.get("count_of") or "")
    reduction = binding.get("value_reduction")
    if reduction:
        # A count declared over a member-level variable — the number of
        # children in the household, not whether it has any. Reading such a
        # boolean at the crosstab's own grain would collapse it to an
        # indicator and publish that against a count target, so the reduction
        # is declared and performed member-wise instead.
        values = _entity_reduction(adapter, reduction)
    elif value_variable and value_variable not in _COUNT_VALUE_VARIABLES:
        values = _column(adapter, entity, value_variable)
    elif count_of and count_of not in _CROSSTAB_COUNT_OF:
        values = _column(adapter, entity, count_of)
    else:
        values = np.ones_like(flag, dtype=float)
    mask = flag
    for predicate in binding.get("filters", ()):
        mask &= _predicate_mask(adapter, entity, predicate)
    for predicate in binding.get("household_conditions", ()):
        mask &= _predicate_mask(adapter, entity, predicate)
    return np.where(mask, values, 0.0)


def input_substitution_counterfactual(
    adapter: Any,
    binding: Mapping[str, Any],
    period: int | str,
) -> np.ndarray:
    """Materialize an output delta under a caller-owned counterfactual."""

    if hasattr(adapter, "counterfactual_delta"):
        return np.asarray(adapter.counterfactual_delta(binding, period), dtype=float)
    raise ValueError("adapter does not provide counterfactual_delta")


def _with_geography_predicate(
    binding: Mapping[str, Any],
    spec: Any,
) -> Mapping[str, Any]:
    """Scope a contract binding to one reference's declared geography.

    A reference authored by a geography fan-out shares its contract binding
    with every sibling cell; what distinguishes the cells is the predicate the
    authoring stamped into ``metadata.geography_predicate`` (a JSON object in
    the ordinary predicate vocabulary). It is appended to the binding's
    ``filters`` verbatim. References without the key are untouched, so no
    existing country-level reference is re-scoped by its geography stamp.
    Provider bindings accept the predicate only when their kind is in
    :data:`FILTER_AWARE_PROVIDER_KINDS`; other providers never read filters,
    so scoping them would silently publish the unscoped population.
    """

    metadata = getattr(spec, "metadata", None) or {}
    raw = metadata.get("geography_predicate")
    if not raw:
        return binding
    name = getattr(spec, "name", "<unnamed>")
    try:
        predicate = json.loads(str(raw))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{name!r}: metadata.geography_predicate is not valid JSON: {error}"
        ) from None
    if not isinstance(predicate, Mapping) or not predicate.get("variable"):
        raise ValueError(
            f"{name!r}: metadata.geography_predicate must be a predicate object "
            "naming a variable."
        )
    if binding.get("kind") and str(binding["kind"]) not in FILTER_AWARE_PROVIDER_KINDS:
        raise ValueError(
            f"{name!r}: a geography predicate cannot scope a provider binding "
            f"of kind {binding['kind']!r}; only filter-aware providers "
            f"({', '.join(sorted(FILTER_AWARE_PROVIDER_KINDS))}) read filters."
        )
    map_to = predicate.get("map_to")
    entity = getattr(spec, "entity", None)
    if map_to is not None and entity and str(map_to) != str(entity):
        raise ValueError(
            f"{name!r}: metadata.geography_predicate projects to {map_to!r} but "
            f"the reference measures {entity!r}; the mask would misalign."
        )
    return {
        **binding,
        "filters": [*binding.get("filters", ()), dict(predicate)],
    }


def _prepared_column_values(
    adapter: Any,
    entity: str,
    binding: Mapping[str, Any],
    *,
    band: tuple[float, float] | None = None,
    period: int | str | None = None,
    route_stored: bool = False,
) -> np.ndarray:
    entity = str(binding.get("from_entity") or entity)
    if "value_expression" in binding:
        values = _expression(
            adapter,
            entity,
            str(binding["value_expression"]),
            period=period,
            route_stored=route_stored,
        )
    else:
        values = _value_column(
            adapter,
            entity,
            binding["value_variable"],
            period=period,
            route_stored=route_stored,
        )
    return np.where(
        _binding_mask(adapter, entity, binding, values, band=band), values, 0.0
    )


def prepared_binding_values(
    adapter: Any,
    entity: str,
    binding: Mapping[str, Any],
    *,
    period: int | str | None = None,
) -> np.ndarray:
    """One binding's masked values at its own grain, as the national rows read it.

    Its value variable or expression, kept where its filters and conditions
    hold and zero elsewhere, through the same interpreter that materializes
    every national target. A caller that needs one binding's column (the local
    line's household metrics) reads it here, so a rebind moves every line
    that reads the declaration.
    """

    return _prepared_column_values(adapter, entity, binding, period=period)


class MeasurementPeriodError(RuntimeError):
    """A binding declares a measurement period its read route cannot honour.

    Deliberately not a :class:`ValueError`, which the per-spec loop turns into
    a skip: a declared period that is quietly ignored would measure the row
    at another year, so the whole run refuses (microcosm#1324).
    """


def _refuse_ignored_measurement_period(
    spec: Any,
    binding: Mapping[str, Any],
    adapter: Any,
    period: int | str,
) -> None:
    """Refuse a declared measurement period the read route would not honour.

    A plain-column value is read at the calibration period (through the
    provider, for a stored column) or, by declaration, at the frame's own
    period (the stored column as it is). Any other declared period would be
    read at one of those two and is refused. So is the frame's period on a
    value the frame does not hold at that period: the engine computes it at
    the calibration period, so the row would be measured there under the
    declared period. Only the value terms are checked: a filter, condition or
    band on an engine-computed variable is still read at the calibration
    period under a declared frame period. An entity count read through the
    adapter's ``column`` is ones and holds no period, so it is never checked.
    A plain row on a frame without period metadata is not checked.

    A provider binding (one with a ``kind``) reads its value columns as the
    frame holds them, whatever the period it is passed, so each value it
    reads must be held at its declared period, the calibration period
    included (:func:`_provider_value_reads`), with or without frame period
    metadata. Who it counts (filters, band, geography) is read at the frame,
    as for a plain row at the frame's own period. A provider whose reads are
    not known here may declare only the calibration period: a counterfactual
    delta is read from a column the measure resolver or the frame supplies,
    and a caller's own kind reads what it reads.

    An adapter that reports neither its frame's period nor any value's
    period has no period model to check against; its rows are read as they
    are.
    """

    declared = binding.get("measurement_period")
    value_period = getattr(adapter, "value_period", None)
    frame_period = getattr(adapter, "frame_period", None)
    if declared is None or not (callable(value_period) or frame_period is not None):
        return
    declared = str(declared)
    name = getattr(spec, "name", "?")
    kind = binding.get("kind")
    if kind:
        reads = _provider_value_reads(binding)
        if reads is None:
            if declared != str(period):
                raise MeasurementPeriodError(
                    f"target {name!r} declares measurement period {declared!r}, "
                    f"but a {kind!r} provider's reads are not known here, so "
                    f"only the calibration period {period!r} is honoured"
                )
            return
        _refuse_reads_off_period(name, reads, adapter, declared, period)
        return
    if frame_period is None or declared == str(period):
        return
    if declared != str(frame_period):
        raise MeasurementPeriodError(
            f"target {name!r} declares measurement period "
            f"{declared!r}; a plain-column read honours only the calibration "
            f"period {period!r} or the frame's period {frame_period!r}"
        )
    if not callable(value_period):
        return
    entity = str(binding.get("from_entity") or spec.entity)
    _refuse_reads_off_period(
        name,
        ((entity, variable, True) for variable in _value_variables(binding)),
        adapter,
        declared,
        period,
    )


def _refuse_reads_off_period(
    name: str,
    reads: Iterable[tuple[str, str, bool]],
    adapter: Any,
    declared: str,
    period: int | str,
) -> None:
    """Refuse a row whose value reads are not all held at its declared period.

    Each read is ``(entity, variable, through_column)``: whether the value
    is read through the adapter's ``column``, as against a member table's
    stored column (a ``value_reduction``).
    """

    off = {}
    for entity, variable, through_column in reads:
        if _read_honours(
            adapter,
            entity,
            variable,
            declared,
            period,
            through_column=through_column,
        ):
            continue
        year = _value_period(adapter, entity, variable)
        off[f"{entity}.{variable}"] = (
            f"held at {year}"
            if year is not None
            else "neither stored nor dated by name, so the engine computes it "
            f"at the calibration period {period}"
        )
    if off:
        raise MeasurementPeriodError(
            f"target {name!r} declares measurement period {declared!r}, but "
            f"reads values held at another period: {off}"
        )


def _read_honours(
    adapter: Any,
    entity: str,
    variable: str,
    declared: str,
    period: int | str,
    *,
    through_column: bool,
) -> bool:
    """Whether one read is held at the declared period.

    An entity count read through the adapter's ``column`` is ones and holds
    no period. A member reduction reads the member table as the frame
    stores it, so a count name there is checked like any other column. A
    variable that reports a period (a stored column on a frame with period
    metadata, or a measure its name dates) holds that one. On a frame
    without period metadata a stored column holds no known period and is
    read as it is. Anything else the engine computes at the calibration
    period.
    """

    if through_column and _is_entity_count(entity, variable):
        return True
    year = _value_period(adapter, entity, variable)
    if year is not None:
        return year == declared
    if getattr(adapter, "frame_period", None) is None and _frame_stores(
        adapter, entity, variable
    ):
        return True
    return str(period) == declared


def _provider_value_reads(
    binding: Mapping[str, Any],
) -> tuple[tuple[str, str, bool], ...] | None:
    """Every value column a provider binding reads.

    As :func:`parameter_gated_threshold` and :func:`baseline_flag_crosstab`
    read them, branch for branch: the gated or flag column, then the one
    value column the provider takes (a ``value_reduction``'s member
    variable, the value variable, or ``count_of``), each on the entity the
    provider reads it on, as ``(entity, variable, through_column)``. Only
    the member variable is read other than through the adapter's
    ``column``: the adapter reduces it from the member table. None for a
    provider whose reads are not known here. A caller that registers its own
    function under one of these two kinds must read as the generic provider
    does.
    """

    kind = str(binding.get("kind"))
    if kind == "parameter_gated_threshold":
        entity = str(binding.get("from_entity") or "person")
        reads = [(entity, str(binding["gated_variable"]), True)]
        if binding.get("value_variable"):
            reads.append((entity, str(binding["value_variable"]), True))
        return tuple(dict.fromkeys(reads))
    if kind != "baseline_flag_crosstab":
        return None
    entity = str(binding.get("from_entity") or "household")
    reads = [(entity, str(binding["affected_flag_variable"]), True)]
    value_variable = str(binding.get("value_variable") or "")
    count_of = str(binding.get("count_of") or "")
    reduction = binding.get("value_reduction")
    if reduction:
        member = str(reduction.get("entity") or "person")
        reads.append((member, str(reduction["variable"]), False))
    elif value_variable and value_variable not in _COUNT_VALUE_VARIABLES:
        reads.append((entity, value_variable, True))
    elif count_of and count_of not in _CROSSTAB_COUNT_OF:
        reads.append((entity, count_of, True))
    return tuple(dict.fromkeys(reads))


def _value_variables(binding: Mapping[str, Any]) -> tuple[str, ...]:
    """The value variables a plain-column binding reads."""

    if "value_expression" in binding:
        return expression_names(str(binding["value_expression"]))
    return (str(binding["value_variable"]),)


def _value_period(adapter: Any, entity: str, variable: str) -> str | None:
    """The period a read holds without the engine, as the adapter reports it.

    None for a value the engine computes, and for every value of an adapter
    that reports no periods.
    """

    value_period = getattr(adapter, "value_period", None)
    year = value_period(entity, variable) if callable(value_period) else None
    return None if year is None else str(year)


def _is_entity_count(entity: str, variable: str) -> bool:
    """Whether a read is an entity count: ones, held at no period."""

    return variable in _COUNT_VALUE_VARIABLES or variable == f"{entity}_count"


def _frame_stores(adapter: Any, entity: str, variable: str) -> bool:
    """Whether the frame itself stores a column.

    ``stored_columns`` is the frame's own, before the measure resolver injects
    the columns it computes; ``has_column`` would also see those. An adapter
    that declares neither is taken to store every column.
    """

    stored = getattr(adapter, "stored_columns", None)
    if isinstance(stored, Mapping):
        return variable in stored.get(entity, ())
    has_column = getattr(adapter, "has_column", None)
    return not callable(has_column) or bool(has_column(entity, variable))


def _binding_mask(
    adapter: Any,
    entity: str,
    binding: Mapping[str, Any],
    values: np.ndarray,
    *,
    band: tuple[float, float] | None = None,
) -> np.ndarray:
    """The population a binding measures: its filters, conditions and band.

    Shared by plain prepared columns and by filter-aware providers, so a
    geography fan-out predicate (appended to ``filters`` by
    :func:`_with_geography_predicate`) and a published band slice mean the
    same thing on both paths.
    """

    mask = np.ones_like(values, dtype=bool)
    for predicate in binding.get("filters", ()):
        mask &= _predicate_mask(adapter, entity, predicate)
    for predicate in binding.get("household_conditions", ()):
        mask &= _predicate_mask(adapter, entity, predicate)
    if band is not None:
        lower, upper = band
        banded = _column(adapter, entity, binding["groupby_variable"]).astype(float)
        if _band_semantics(binding) == WHOLE_PENCE_UPPER_CLOSED:
            pence = np.rint(banded * 100.0)
            mask &= pence > np.rint(lower * 100.0)
            if math.isfinite(upper):
                mask &= pence <= np.rint(upper * 100.0)
        else:
            mask &= (banded >= lower) & (banded < upper)
    return mask


def _band_semantics(binding: Mapping[str, Any]) -> str | None:
    """A binding's declared band reading; an undeclared value refuses."""

    semantics = binding.get("band_semantics")
    if semantics is None:
        return None
    if semantics not in BAND_SEMANTICS:
        raise ValueError(
            f"unknown band_semantics {semantics!r}; expected one of "
            f"{sorted(BAND_SEMANTICS)}"
        )
    return str(semantics)


def _entity_reduction(adapter: Any, reduction: Mapping[str, Any]) -> np.ndarray:
    """Reduce a member-level variable to the target entity's grain.

    Declared as ``value_reduction`` on a binding whose value is a count over
    members. The adapter owns the linkage, the same way it owns
    ``household_condition``; an adapter that cannot reduce refuses rather than
    falling back to a same-grain read, which would silently substitute an
    indicator for a count.
    """

    if not hasattr(adapter, "entity_reduction"):
        raise ValueError(
            "binding declares value_reduction "
            f"{dict(reduction)!r} but the adapter cannot reduce member "
            "variables; refusing to substitute a same-grain read."
        )
    return np.asarray(adapter.entity_reduction(reduction), dtype=float)


#: Predicate keys a declaration may carry that this interpreter does not
#: honour: a predicate naming one would be read at the wrong period or price
#: basis, so it refuses; such a row binds a measure that applies them instead.
_UNHONOURED_PREDICATE_KEYS = ("input_period", "price_basis")


def _predicate_mask(
    adapter: Any,
    default_entity: str,
    predicate: Mapping[str, Any],
) -> np.ndarray:
    if "reduce" in predicate and hasattr(adapter, "household_condition"):
        return np.asarray(adapter.household_condition(predicate), dtype=bool)
    unhonoured = [key for key in _UNHONOURED_PREDICATE_KEYS if key in predicate]
    if unhonoured:
        raise ValueError(
            f"predicate {dict(predicate)!r} declares {unhonoured}, which the "
            "binding interpreter does not honour; bind a measure that applies "
            "them instead."
        )
    entity = str(predicate.get("entity") or default_entity)
    variable = str(predicate.get("variable") or predicate.get("concept"))
    values = _column(adapter, entity, variable)
    if "operator" in predicate:
        operator, expected = str(predicate["operator"]), predicate["value"]
    elif "in" in predicate:
        operator, expected = "in", predicate["in"]
    elif "lower" in predicate or "upper" in predicate:
        # A range: the lower bound inclusive, the upper bound exclusive.
        numeric = values.astype(float)
        mask = np.ones(numeric.shape, dtype=bool)
        if predicate.get("lower") is not None:
            mask &= numeric >= float(predicate["lower"])
        if predicate.get("upper") is not None:
            mask &= numeric < float(predicate["upper"])
        return mask
    else:
        operator, expected = "==", predicate["equals"]
    return _compare(values, operator, expected)


def _compare(values: np.ndarray, operator: str, expected: object) -> np.ndarray:
    if operator == "==":
        return values == expected
    if operator == "!=":
        return values != expected
    if operator == "in":
        return np.isin(values, expected)
    numeric = values.astype(float)
    threshold = float(expected)
    if operator == ">":
        return numeric > threshold
    if operator == ">=":
        return numeric >= threshold
    if operator == "<":
        return numeric < threshold
    if operator == "<=":
        return numeric <= threshold
    raise ValueError(f"unsupported predicate operator {operator!r}")


_EXPRESSION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPRESSION_TOKEN = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[-+(),*])")
_EXPRESSION_NUMBER = re.compile(r"\d+(?:\.\d+)?")
#: The one function the expression grammar admits: ``max(<sum>, 0)``, a sum
#: floored at zero (the profit after losses brought forward, microcosm#1095).
_ZERO_FLOOR = "max"


def _refuse_expression(expression: str) -> ValueError:
    return ValueError(f"unsupported value_expression {expression!r}")


@functools.cache
def _parsed_expression(expression: str) -> tuple[Any, ...]:
    """A value expression's tree, from a sum of terms joined by ``+`` or ``-``.

    A term is a name, a positive constant times a name (``0.2 *
    basic_rate_savings_income``: a statutory rate applied to the base it
    taxes, which a published tax amount binds, microcosm#1418) or
    ``max(<sum>, 0)``. Anything else (another product, a bare constant, a
    leading sign) refuses.
    """

    text = expression.strip()
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _EXPRESSION_TOKEN.match(text, position)
        if match is None:
            raise _refuse_expression(expression)
        tokens.append(match.group(1))
        position = match.end()

    def term(at: int) -> tuple[tuple[Any, ...], int]:
        if at >= len(tokens):
            raise _refuse_expression(expression)
        if tokens[at] == _ZERO_FLOOR and tokens[at + 1 : at + 2] == ["("]:
            inner, at = total(at + 2)
            close = tokens[at : at + 3]
            if len(close) != 3 or close[0] != "," or close[2] != ")":
                raise _refuse_expression(expression)
            if not re.fullmatch(r"0(?:\.0+)?", close[1]):
                raise _refuse_expression(expression)
            return ("max0", inner), at + 3
        if _EXPRESSION_NUMBER.fullmatch(tokens[at]) and tokens[at + 1 : at + 2] == [
            "*"
        ]:
            coefficient = float(tokens[at])
            name = tokens[at + 2 : at + 3]
            if (
                not coefficient > 0.0
                or not name
                or name[0] == _ZERO_FLOOR
                or not _EXPRESSION_NAME.fullmatch(name[0])
            ):
                raise _refuse_expression(expression)
            return ("scaled", coefficient, ("name", name[0])), at + 3
        if tokens[at] == _ZERO_FLOOR or not _EXPRESSION_NAME.fullmatch(tokens[at]):
            raise _refuse_expression(expression)
        return ("name", tokens[at]), at + 1

    def total(at: int) -> tuple[tuple[Any, ...], int]:
        terms: list[tuple[float, tuple[Any, ...]]] = []
        sign = 1.0
        while True:
            node, at = term(at)
            terms.append((sign, node))
            if at < len(tokens) and tokens[at] in ("+", "-"):
                sign = 1.0 if tokens[at] == "+" else -1.0
                at += 1
                continue
            return ("sum", tuple(terms)), at

    tree, end = total(0)
    if end != len(tokens):
        raise _refuse_expression(expression)
    return tree


def _tree_names(node: tuple[Any, ...]) -> tuple[str, ...]:
    if node[0] == "name":
        return (node[1],)
    if node[0] == "max0":
        return _tree_names(node[1])
    if node[0] == "scaled":
        return _tree_names(node[2])
    return tuple(name for _, term in node[1] for name in _tree_names(term))


def _evaluate_tree(
    node: tuple[Any, ...], read: Callable[[str], np.ndarray]
) -> np.ndarray:
    if node[0] == "name":
        return read(node[1])
    if node[0] == "max0":
        return np.maximum(_evaluate_tree(node[1], read), 0.0)
    if node[0] == "scaled":
        return node[1] * _evaluate_tree(node[2], read)
    (sign, first), *rest = node[1]
    values = _evaluate_tree(first, read)
    total = (values if sign > 0 else -values).copy()
    for sign, term in rest:
        values = _evaluate_tree(term, read)
        total = total + (values if sign > 0 else -values)
    return total


def expression_names(expression: str) -> tuple[str, ...]:
    """Every name a value expression reads, in order, each once."""

    return tuple(dict.fromkeys(_tree_names(_parsed_expression(expression))))


def evaluate_expression(
    expression: str, read: Callable[[str], np.ndarray]
) -> np.ndarray:
    """A value expression's values, each name read through ``read``.

    Terms are summed left to right, a subtracted term as its negation, so a
    sum is the same float operations whatever adapter supplies the names.
    """

    return _evaluate_tree(_parsed_expression(expression), read)


def named_term_leaves(name: str, terms: Mapping[str, str]) -> tuple[str, ...]:
    """The names a named term reads once the terms it nests are expanded."""

    def leaves(current: str, seen: tuple[str, ...]) -> tuple[str, ...]:
        if current in seen:
            raise ValueError(f"named term {current!r} refers to itself")
        found: list[str] = []
        for part in expression_names(terms[current]):
            found.extend(leaves(part, (*seen, current)) if part in terms else (part,))
        return tuple(dict.fromkeys(found))

    return leaves(name, ())


def evaluate_named_term(
    name: str, terms: Mapping[str, str], read: Callable[[str], np.ndarray]
) -> np.ndarray:
    """A named term's values from its leaves (microcosm#1095).

    A named term is a measure declared once as an expression of this grammar
    (``terms`` maps each name to its expression). A name the expression reads
    that is itself a term is evaluated from its own expression; any other is
    read through ``read``, as floats.
    """

    named_term_leaves(name, terms)

    def value(part: str) -> np.ndarray:
        if part in terms:
            return evaluate_expression(terms[part], value)
        return np.asarray(read(part), dtype=float)

    return evaluate_expression(terms[name], value)


def _expression(
    adapter: Any,
    entity: str,
    expression: str,
    *,
    period: int | str | None = None,
    route_stored: bool = False,
) -> np.ndarray:
    return evaluate_expression(
        expression,
        lambda name: _value_column(
            adapter, entity, name, period=period, route_stored=route_stored
        ),
    )


def _value_column(
    adapter: Any,
    entity: str,
    variable: object,
    *,
    period: int | str | None,
    route_stored: bool,
) -> np.ndarray:
    """A binding's value variable at its measurement period (microcosm#1324).

    An adapter with ``column_at`` knows its frame's period and which columns
    the frame stores; any other adapter reads the column as it is.
    """

    column_at = getattr(adapter, "column_at", None)
    if callable(column_at) and period is not None:
        return np.asarray(
            column_at(entity, str(variable), period=period, route_stored=route_stored)
        )
    return _column(adapter, entity, variable)


def _column(adapter: Any, entity: str, variable: object) -> np.ndarray:
    if hasattr(adapter, "column"):
        return np.asarray(adapter.column(entity, str(variable)))
    table = adapter.tables[entity]
    return np.asarray(table[str(variable)])
