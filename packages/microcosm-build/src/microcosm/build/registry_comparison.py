"""Compare two compiled target registries, target by target (microcosm#1760).

A feed re-pin, a new rule or a new pass changes a compiled registry, and a
reader must see where. This module classes each target of two registries,
grouped by its source (the Ledger record-set spec, which has no period, or
the target's family when the target has no Ledger fact) and its geography
level:

- ``same``: the same target name and the same value;
- ``changed``: the same name and another value;
- ``renamed``: a new name with the same value, where the target is the same
  quantity at the same place once the period is taken out of the record set
  (a fiscal-year relabel, a restamped tax year);
- ``renamed_changed``: the same, with another value;
- ``new`` and ``gone``: the targets on one side only.

Each target falls in one class, and for each group the targets before, less
the ones gone, plus the new ones, are the targets after. No country is in
this module: it reads the target's name, value, family and Ledger metadata.
A US command line (``tools/compare_us_target_registries.py``) writes a
registry and runs the comparison on every re-pin.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# The compile's own rule for the period-free id of a record set: newest-vintage
# selection reads the same one, so a relabel the compile treats as one source
# is one source here too.
from microcosm.build.ledger_targets import _normalized_record_set_id

CLASSES = ("same", "changed", "renamed", "renamed_changed", "new", "gone")
#: How many target names each class lists for each group, as examples.
EXAMPLES = 5


@dataclass(frozen=True)
class _Target:
    name: str
    value: float
    group: tuple[str, str]
    identity: tuple[Any, ...]


def period_free_record_set(record_set_id: str) -> str:
    """The record-set id without its period tokens, as the compile reads it."""

    return _normalized_record_set_id(str(record_set_id))


def _target(record: Mapping[str, Any]) -> _Target:
    metadata = record.get("metadata") or {}
    level = (
        metadata.get("ledger_geography_level")
        or metadata.get("geography_level")
        or "unspecified"
    )
    spec_id = metadata.get("ledger_layout_record_set_spec_id")
    record_set = metadata.get("ledger_layout_record_set_id")
    if spec_id or record_set:
        source = str(spec_id or period_free_record_set(record_set))
        identity: tuple[Any, ...] = (
            source,
            level,
            period_free_record_set(record_set or ""),
            metadata.get("ledger_geography_id", ""),
            metadata.get("ledger_layout_measure_id", ""),
            metadata.get("ledger_layout_groupby_dimension", ""),
            metadata.get("ledger_layout_groupby_value_id", ""),
            metadata.get("ledger_entity_name", ""),
            metadata.get("ledger_entity_role", ""),
            str(record.get("entity", "")),
            tuple(
                sorted(
                    (key, value)
                    for key, value in metadata.items()
                    if key.startswith("ledger_filter_")
                )
            ),
        )
    else:
        source = f"family:{record.get('family') or 'unspecified'}"
        identity = (source, level, str(record["name"]))
    return _Target(
        name=str(record["name"]),
        value=float(record["value"]),
        group=(source, str(level)),
        identity=identity,
    )


def _unique_names(targets: Sequence[_Target], side: str) -> dict[str, _Target]:
    counts = Counter(target.name for target in targets)
    repeated = sorted(name for name, count in counts.items() if count > 1)
    if repeated:
        raise ValueError(
            f"The {side} registry holds {len(repeated)} target name(s) twice, "
            f"e.g. {repeated[:3]}; a registry names each target once."
        )
    return {target.name: target for target in targets}


def _equal(left: float, right: float) -> bool:
    return left == right or (math.isnan(left) and math.isnan(right))


def compare_registries(
    before: Iterable[Mapping[str, Any]],
    after: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Class every target of two registries and count the classes by group."""

    old = _unique_names([_target(record) for record in before], "before")
    new = _unique_names([_target(record) for record in after], "after")
    classes: dict[str, list[tuple[_Target | None, _Target | None]]] = {
        name: [] for name in CLASSES
    }
    for name in sorted(old.keys() & new.keys()):
        if old[name].group != new[name].group:
            # One name in two groups is two targets: one gone, one new.
            classes["gone"].append((old[name], None))
            classes["new"].append((None, new[name]))
            continue
        pair = (old[name], new[name])
        classes[
            "same" if _equal(old[name].value, new[name].value) else "changed"
        ].append(pair)
    old_only = defaultdict(list)
    for name in sorted(old.keys() - new.keys()):
        old_only[old[name].identity].append(old[name])
    new_only = defaultdict(list)
    for name in sorted(new.keys() - old.keys()):
        new_only[new[name].identity].append(new[name])
    for identity in sorted(old_only.keys() | new_only.keys(), key=repr):
        gone, added = old_only.get(identity, []), new_only.get(identity, [])
        if len(gone) == 1 and len(added) == 1:
            pair = (gone[0], added[0])
            kind = (
                "renamed"
                if _equal(gone[0].value, added[0].value)
                else "renamed_changed"
            )
            classes[kind].append(pair)
            continue
        classes["gone"].extend((target, None) for target in gone)
        classes["new"].extend((None, target) for target in added)

    groups: dict[tuple[str, str], dict[str, Any]] = {}

    def group(key: tuple[str, str]) -> dict[str, Any]:
        if key not in groups:
            groups[key] = {
                "source": key[0],
                "level": key[1],
                "before": 0,
                "after": 0,
                **dict.fromkeys(CLASSES, 0),
                "ratio_min": None,
                "ratio_max": None,
                "examples": {},
            }
        return groups[key]

    for target in old.values():
        group(target.group)["before"] += 1
    for target in new.values():
        group(target.group)["after"] += 1
    for kind in CLASSES:
        for before_target, after_target in classes[kind]:
            entry = group((after_target or before_target).group)
            entry[kind] += 1
            names = entry["examples"].setdefault(kind, [])
            if len(names) < EXAMPLES:
                names.append((after_target or before_target).name)
            if kind in ("changed", "renamed_changed") and before_target.value != 0:
                ratio = after_target.value / before_target.value
                entry["ratio_min"] = (
                    ratio
                    if entry["ratio_min"] is None
                    else min(entry["ratio_min"], ratio)
                )
                entry["ratio_max"] = (
                    ratio
                    if entry["ratio_max"] is None
                    else max(entry["ratio_max"], ratio)
                )
    totals = {
        "before": len(old),
        "after": len(new),
        **{kind: len(classes[kind]) for kind in CLASSES},
    }
    return {
        "kind": "target_registry_comparison",
        "version": 1,
        "classes": list(CLASSES),
        "totals": totals,
        "groups": [groups[key] for key in sorted(groups)],
    }


def comparison_markdown(report: Mapping[str, Any]) -> str:
    """The groups of a comparison that moved, as one Markdown table."""

    def ratio(entry: Mapping[str, Any]) -> str:
        if entry["ratio_min"] is None:
            return ""
        low, high = entry["ratio_min"], entry["ratio_max"]
        return f"{low:.4g}" if low == high else f"{low:.4g} to {high:.4g}"

    lines = [
        "| Source | Level | Before | After | Same | Changed | Ratio | Renamed "
        "| Renamed, changed | New | Gone |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for entry in report["groups"]:
        if entry["before"] == entry["after"] == entry["same"]:
            continue
        lines.append(
            f"| `{entry['source']}` | {entry['level']} | {entry['before']:,} "
            f"| {entry['after']:,} | {entry['same']:,} | {entry['changed']:,} "
            f"| {ratio(entry)} | {entry['renamed']:,} | {entry['renamed_changed']:,} "
            f"| {entry['new']:,} | {entry['gone']:,} |"
        )
    totals = report["totals"]
    lines.append(
        f"| **Total** | | **{totals['before']:,}** | **{totals['after']:,}** "
        f"| {totals['same']:,} | {totals['changed']:,} | | {totals['renamed']:,} "
        f"| {totals['renamed_changed']:,} | {totals['new']:,} | {totals['gone']:,} |"
    )
    unchanged = sum(
        1
        for entry in report["groups"]
        if entry["before"] == entry["after"] == entry["same"]
    )
    lines.append("")
    lines.append(f"{unchanged} other group(s) have the same targets and values.")
    return "\n".join(lines) + "\n"
