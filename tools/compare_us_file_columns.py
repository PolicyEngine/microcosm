"""Compare aggregate distributions in two trusted pandas US population stores."""

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

TOTAL_CHANGE = 0.05
BLANK_CHANGE = 0.01
BATCH_BYTES = 256_000_000
NONE = "no such record"
ROUNDED = "rounds to zero"
HIDDEN = "too few records to say"
HOLDER_CHANGE = 0.10
LARGEST_SHARE = 0.05
ENTITIES = ("household", "person", "tax_unit", "spm_unit", "family", "marital_unit")
SIDES = ("positive", "negative")
SMALL = "fewer than ten"


class ComparisonError(Exception):
    """Only fixed diagnostic text may reach the terminal."""


def read(store, entity, columns):
    storer = store.get_storer(entity)
    rows = storer.nrows if storer.is_table else storer.shape[0]
    arrays = {}
    for start in range(0, max(rows, 1), 16384):
        part = store.select(
            entity,
            start=start,
            stop=start + 16384,
            columns=columns if storer.is_table else None,
        )
        if len(part) != min(rows - start, 16384):
            raise ComparisonError("incomplete table")
        for name in columns:
            values = part[name].to_numpy()
            if start == 0:
                arrays[name] = np.empty(rows, dtype=values.dtype)
            arrays[name][start : start + len(part)] = values
    return arrays


def unique_index(values, label):
    index = pd.Index(values)
    if index.hasnans:
        raise ComparisonError(f"blank {label}")
    if not index.is_unique:
        raise ComparisonError(f"duplicate {label}")
    return index


def lookup(index, keys):
    positions = index.get_indexer(keys)
    if (positions < 0).any():
        raise ComparisonError("missing table link")
    return positions


def households(store, names):
    fields = ["household_id", "household_weight"]
    for name in fields:
        if name not in names:
            raise ComparisonError(f"missing {name}")
    clone = "household_support_clone_index"
    channel = "household_support_channel"
    marker = clone if clone in names else channel if channel in names else None
    data = read(store, "household", fields + ([marker] if marker else []))
    index = unique_index(data["household_id"], "household number")
    weights = pd.to_numeric(data["household_weight"], errors="coerce").astype(float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ComparisonError("blank, nonfinite or negative household weight")
    copies = None
    if marker == clone:
        ranks = pd.to_numeric(data[clone], errors="coerce")
        if not np.isfinite(ranks).all() or (ranks < 0).any() or (ranks % 1).any():
            raise ComparisonError("invalid household clone index")
        copies = ranks > 0
    elif marker == channel:
        roles = pd.Series(data[channel]).astype(str)
        if roles.isin(["asec", "puf_tax_detail"]).all():
            copies = roles.eq("puf_tax_detail").to_numpy()
    return index, weights, copies


def row_positions(store, entity, names, index, memberships):
    if entity == "household":
        return np.arange(len(index))
    direct = next(
        (key for key in (f"{entity}_household_id", "household_id") if key in names),
        None,
    )
    unit = f"{entity}_id"
    member = f"person_{unit}"
    if entity == "person":
        if not direct:
            raise ComparisonError("missing person household link")
        links = [
            f"person_{group}_id"
            for group in ENTITIES[2:]
            if f"person_{group}_id" in names
        ]
        memberships.update(read(store, entity, [direct, *links]))
        memberships["positions"] = lookup(index, memberships.pop(direct))
        return memberships["positions"]
    direct_positions = None
    if direct:
        direct_positions = lookup(index, read(store, entity, [direct])[direct])
        if member not in memberships:
            return direct_positions
    if member not in memberships or unit not in names:
        raise ComparisonError("missing person membership link")
    ids = unique_index(read(store, entity, [unit])[unit], "unit number")
    units = lookup(ids, memberships[member])
    positions = np.full(len(ids), -1, dtype=np.intp)
    positions[units] = memberships["positions"]
    if (positions < 0).any():
        raise ComparisonError("missing household link for unit")
    if not np.array_equal(positions[units], memberships["positions"]):
        raise ComparisonError("unit spans households")
    if direct_positions is not None and not np.array_equal(positions, direct_positions):
        raise ComparisonError("conflicting household links")
    return positions


def batches(schema, rows, budget):
    names = []
    used = 0
    for name, dtype in schema.dtypes.items():
        size = rows * getattr(dtype, "itemsize", 8)
        if names and used + size > budget:
            yield names
            names, used = [], 0
        names.append(name)
        used += size
    if names:
        yield names


def share(amount, total):
    return float(amount / total) if total else 0.0


def profile(values, weights, special, reference):
    missing = pd.isna(values)
    total = weights.sum()
    info = {
        "blank": (int(missing.sum()), share(weights[missing].sum(), total)),
    }
    if special:
        info["zero"] = bool(len(values) and (values == 0).all())
    elif reference is None or "values" in reference:
        # A high-cardinality prefix proves the whole first column is ineligible.
        if reference is None and len(pd.unique(values[:1024])) > 100:
            return info
        # Keep the original keys private. In the second file track even a
        # transition from a small code set to a high-cardinality column.
        codes, keys = pd.factorize(values, use_na_sentinel=False)
        if len(keys) <= 100 or reference is not None:
            counts = np.bincount(codes)
            masses = np.bincount(codes, weights=weights)
            info["values"] = {
                None if pd.isna(key) else key: (int(n), share(mass, total))
                for key, n, mass in zip(keys, counts, masses, strict=True)
            }
    return info


def summarize(values, weights):
    if np.isinf(values).any():
        raise ComparisonError("infinite numeric value")
    result = {}
    population = weights.sum()
    for side, mask in (
        ("positive", values > 0),
        ("negative", values < 0),
        ("zero", values == 0),
        ("blank", np.isnan(values)),
    ):
        held = weights[mask]
        result[side + "_records"] = len(held)
        result[side + "_weighted"] = float(held.sum())
        if side in SIDES:
            result[side + "_share_pct"] = 100 * share(held.sum(), population)
            amounts = values[mask] * held
            total = float(amounts.sum())
            result[side + "_total"] = total
            if total:
                shares = amounts / total
                shares.partition(max(0, len(shares) - 10))
                result[side + "_top1_pct"] = float(shares.max()) * 100
                result[side + "_top10_pct"] = float(shares[-10:].sum()) * 100
            else:
                result[side + "_top1_pct"] = result[side + "_top10_pct"] = None
    result["net_total"] = result["positive_total"] + result["negative_total"]
    result["distinct_nonzero"] = len(pd.unique(values[(values > 0) | (values < 0)]))
    return result


def scan(path, budget, reference=None):
    entity = "file"
    stats = {}
    skipped = []
    profiles = {}
    types = {}
    records = {}
    try:
        with pd.HDFStore(path, mode="r") as store:
            tables = [key for key in ENTITIES if key in store.root._v_children]
            if "household" not in tables:
                raise ComparisonError("missing household table")
            memberships = {}
            for entity in tables:
                schema = store.select(entity, start=0, stop=0)
                if not schema.columns.is_unique:
                    raise ComparisonError("duplicate column")
                if entity == "household":
                    index, weights, copies = households(store, schema)
                positions = row_positions(store, entity, schema, index, memberships)
                row_weights = weights[positions]
                records[entity] = (len(positions), float(row_weights.sum()))
                for name, dtype in schema.dtypes.items():
                    kind = "text" if dtype.kind in "OSU" else dtype.kind
                    types[f"{entity}.{name}"] = (str(dtype), kind)
                groups = {"all": slice(None)}
                if copies is not None:
                    groups.update(
                        asec=~copies[positions], puf_tax_detail=copies[positions]
                    )
                # The total of an identifier or of a weight says nothing.
                numeric = [
                    name
                    for name in schema
                    if schema[name].dtype.kind in "biuf"
                    and not name.endswith(("_id", "_weight"))
                ]
                skipped.extend(
                    f"{entity}.{name}" for name in schema if name not in numeric
                )
                for names in batches(schema, len(positions), budget):
                    batch = read(store, entity, names)
                    for name, values in batch.items():
                        if name == f"{entity}_id" and entity != "household":
                            unique_index(values, f"{entity} number")
                        column = f"{entity}.{name}"
                        profiles[column] = profile(
                            values,
                            row_weights,
                            name.endswith(("_id", "_weight")),
                            None if reference is None else reference.get(column, {}),
                        )
                        if name not in numeric:
                            continue
                        stats[f"{entity}.{name}"] = {
                            group: summarize(values[mask], row_weights[mask])
                            for group, mask in groups.items()
                        }
                    del batch, values
        info = {
            "tables": tables,
            "omitted": skipped,
            "halves": copies is not None,
        }
        return stats, profiles, types, records, info
    except ComparisonError as exc:
        raise ComparisonError(f"{entity}: {exc}") from None
    except Exception:
        raise ComparisonError(f"{entity}: unreadable table or file") from None


def small_sides(raw):
    return {
        side for side in (*SIDES, "blank", "zero") if 0 < raw[side + "_records"] < 10
    }


def rounded(value, scale=1000):
    result = round(value / scale) * scale
    return ROUNDED if value and not result else result


def percent(fraction):
    result = round(fraction * 100, 1)
    return ROUNDED if fraction and not result else result


def publish(raw, paired):
    small = small_sides(raw) | paired
    public = {}
    for key, value in raw.items():
        side = key.split("_")[0]
        if side in small or (
            key in ("net_total", "distinct_nonzero") and small.intersection(SIDES)
        ):
            public[key] = SMALL
        elif side in (*SIDES, "blank", "zero") and not raw[side + "_records"]:
            public[key] = NONE
        elif value is None or key.endswith("_pct"):
            public[key] = None if value is None else percent(value / 100)
        else:
            scale = 1_000_000 if key.endswith("_total") else 1_000
            public[key] = rounded(value, scale)
    return public


def moved(first, second, limit):
    return exceeds(abs(second - first), abs(first) * limit)


def flag(items, column, group, reason, before, after):
    if not items or (items[-1]["column"], items[-1]["group"]) != (column, group):
        items.append({"column": column, "group": group, "reasons": [], "values": {}})
    item = items[-1]
    item["reasons"].append(reason)
    item["values"][reason] = [before, after]


def compare_group(first, second, args, paired, report, column, group):
    result = {}
    for label, raw in (("first", first), ("second", second)):
        if raw is None:
            continue
        result[label] = publish(raw, paired[label])
    if first and second:
        if SMALL in result["first"].values() or SMALL in result["second"].values():
            result["notes"] = [HIDDEN]

        def note(reason, key, section="to look at"):
            a, b = result["first"][key], result["second"][key]
            if SMALL in (a, b):
                return
            flag(report[section], column, group, reason, a, b)

        result["ratios"] = {
            key: round(second[key] / value, 3)
            if value and SMALL not in (result["first"][key], result["second"][key])
            else None
            for key, value in first.items()
            if not key.endswith("_pct")
        }
        for side in SIDES:
            top = side + "_top1_pct"
            a, b = first[top] or 0, second[top] or 0
            limit = args.largest_share * 100
            n = second[side + "_records"]
            if n and exceeds(b, max(limit, 200 / n, 2 * a)):
                note(f"second {side} concentration", top)
            elif a > limit:
                note(f"first {side} concentration", top, "concentrated in both files")
            if first[side + "_records"] and not second[side + "_records"]:
                note(f"lost all {side} holders", side + "_weighted")
            for metric, limit in (
                ("total", args.total_change),
                ("weighted", args.holder_change),
                ("share_pct", args.holder_change),
            ):
                key = f"{side}_{metric}"
                if moved(first[key], second[key], limit):
                    note(f"{key} changed", key)
        base = max(first["positive_total"], -first["negative_total"])
        delta = abs(second["net_total"] - first["net_total"])
        flip = first["net_total"] * second["net_total"] < 0
        if delta > base * args.total_change or (flip and delta > base * 0.01):
            note("net_total changed", "net_total")
    return result


def display(pair, percentage=True):
    count, value = pair
    if not count:
        return NONE
    if count < 10:
        return SMALL
    return percent(value) if percentage else rounded(value)


def compare_profiles(report, column, first, second, args):
    items = report["to look at"]
    a, b = first["blank"], second["blank"]
    pair = [display(a), display(b)]
    report["blank shares (%)"][column] = pair
    if (not a[0] and b[0]) or exceeds(abs(a[1] - b[1]), args.blank_change):
        flag(items, column, "all", "blank share changed (%)", *pair)
    if second.get("zero") and not first["zero"]:
        flag(items, column, "all", "all zero", False, True)
    if "values" not in first:
        return
    old, new = first["values"], second["values"]
    rows = report["value shares (%)"][column] = {}
    rare = 0
    for key in dict.fromkeys([*old, *new]):
        a, b = old.get(key, (0, 0)), new.get(key, (0, 0))
        if not b[0] and a[0] < 200:
            rare += 1
            continue
        label = "blank" if key is None else f"value {len(rows) + 1}"
        pair = rows[label] = [display(a), display(b)]
        if not b[0]:
            reason = "gone"
        elif not a[0]:
            reason = "new"
        elif exceeds(abs(a[1] - b[1]), max(0.01, a[1] * 0.1)):
            reason = "share changed"
        else:
            continue
        flag(items, column, "all", f"{label} {reason} (%)", *pair)
    if rare:
        report["rare losses"][column] = f"{rare} rare values gone"


def exceeds(delta, limit):
    # Subtracting two proportions can put an exact cutoff a few ulps above it.
    return delta > limit and not math.isclose(delta, limit, rel_tol=1e-12)


def compare(args):
    report = {
        "columns": {},
        "to look at": [],
        "concentrated in both files": [],
        "types": {},
        "blank shares (%)": {},
        "value shares (%)": {},
        "rare losses": {},
        "limits": {
            "side and net total change": args.total_change,
            "net sign reversal": 0.01,
            "holder count and share change": args.holder_change,
            "largest share": args.largest_share,
            "multiple of equal and original shares": 2,
            "blank share change": args.blank_change,
            "table change": 0.02,
            "maximum distinct values": 100,
            "lost value minimum records": 200,
            "value share absolute change": 0.01,
            "value share relative change": 0.1,
            "minimum published records": 10,
            "batch bytes": args.batch_bytes,
        },
        "guide": [
            "all includes every record. asec is the original household group. "
            "puf_tax_detail contains support clones. Linked rows follow their household.",
            "Totals round to millions and counts to thousands. Shares are percentages "
            "to one decimal. Ratios divide unrounded second by unrounded first.",
            f"{NONE} means absent, {SMALL} means suppressed (including the paired half), "
            f"and {ROUNDED} means nonzero below display precision.",
            "Change limits are fractions. Net changes use the larger original absolute "
            "side. New blanks and new values always trigger review. Value labels are "
            "anonymous and local to a column. Pairs show first then second.",
            "Holder shares divide weighted holders by weighted records in that group. "
            "A concentration alert requires the largest share to exceed its limit, "
            "twice an equal share and twice the original share. The separate list "
            "shows original concentrations that did not trigger this alert.",
            "Value share changes must exceed both absolute and relative limits. "
            "Identifiers and weights are checked separately for blanks, types and "
            "collapse to all zeros. Omitted columns lack numeric totals.",
        ],
    }
    files = {}
    profiles, types, records = {}, {}, {}
    for label in ("first", "second"):
        try:
            data = scan(getattr(args, label), args.batch_bytes, profiles.get("first"))
            (
                files[label],
                profiles[label],
                types[label],
                records[label],
                report[label],
            ) = data
            report[label]["weighted records"] = {
                table: display(pair, False) for table, pair in records[label].items()
            }
        except ComparisonError as exc:
            raise ComparisonError(f"{label} {exc}") from None
    for label, other in (("first", "second"), ("second", "first")):
        info = report[label]
        info["only_tables"] = sorted(set(info["tables"]) - set(report[other]["tables"]))
        info["only_columns"] = sorted(
            (set(files[label]) | set(info["omitted"]))
            - (set(files[other]) | set(report[other]["omitted"]))
        )
    for table in sorted(records["first"].keys() & records["second"].keys()):
        a, b = (data[table] for data in records.values())
        if moved(a[1], b[1], 0.02):
            flag(
                report["to look at"],
                table,
                "all",
                "weighted records changed",
                display(a, False),
                display(b, False),
            )
    for column in sorted(types["first"].keys() | types["second"].keys()):
        if column in types["first"] and column in types["second"]:
            (a, kind_a), (b, kind_b) = (data[column] for data in types.values())
            if a != b:
                report["types"][column] = [a, b]
                if kind_a != kind_b:
                    flag(report["to look at"], column, "all", "type changed", a, b)
            compare_profiles(
                report,
                column,
                profiles["first"][column],
                profiles["second"][column],
                args,
            )
        a, b = (file.get(column, {}) for file in files.values())
        if not a and not b:
            continue
        groups = report["columns"][column] = {}
        halves = {
            label: set().union(
                *(small_sides(raw) for key, raw in data.items() if key != "all")
            )
            for label, data in (("first", a), ("second", b))
        }
        for group in dict.fromkeys([*a, *b]):
            paired = halves if group != "all" else {"first": set(), "second": set()}
            groups[group] = compare_group(
                a.get(group), b.get(group), args, paired, report, column, group
            )
    return report


def markdown(report):
    lines = [
        "# US population columns",
        "",
    ]
    for label in ("first", "second"):
        info = report[label]
        lines.append(f"## {label}")
        lines.append("Halves available" if info["halves"] else "No halves available")
        for table, value in info["weighted records"].items():
            lines.append(f"- {table} weighted records — {value}")
        lines.append("")
    lines.extend(report["guide"])
    lines.extend(["", "## Limits", ""])
    for key, value in report["limits"].items():
        lines.append(f"- {key} — {value}")
    for section in ("to look at", "concentrated in both files"):
        lines.extend(["", f"## {section}", ""])
        for item in report[section]:
            for reason, (a, b) in item["values"].items():
                lines.append(
                    f"- {item['column']} ({item['group']}) — {reason} — {a} → {b}"
                )
    lines.extend(["", "## Changed types", ""])
    for column, (a, b) in report["types"].items():
        lines.append(f"- {column} — {a} → {b}")
    for label in ("first", "second"):
        info = report[label]
        lines.extend(["", f"## {label} file columns", ""])
        for key in ("only_tables", "only_columns", "omitted"):
            lines.append(f"- {key} — " + (", ".join(info[key]) or "none"))
    lines.extend(["", "## Blank and value shares (%)", ""])
    for column, (a, b) in report["blank shares (%)"].items():
        lines.append(f"- {column} blanks — {a} → {b}")
        if column in report["rare losses"]:
            lines.append(f"- {column} — {report['rare losses'][column]}")
        for label, (x, y) in report["value shares (%)"].get(column, {}).items():
            lines.append(f"- {column} {label} — {x} → {y}")
    for name, groups in report["columns"].items():
        for group, entries in groups.items():
            lines.extend(
                [
                    "",
                    f"## {name} ({group})",
                    *entries.get("notes", []),
                    "",
                    "| Measure | First | Second | Ratio |",
                    "|---|---:|---:|---:|",
                ]
            )
            for key in next(iter(entries.values())):
                cells = [
                    entries.get(label, {}).get(key)
                    for label in ("first", "second", "ratios")
                ]
                lines.append(
                    f"| {key} | "
                    + " | ".join("" if x is None else str(x) for x in cells)
                    + " |"
                )
    return "\n".join(lines) + "\n"


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid arguments. See --help.\n")


def main(argv=None):
    parser = Parser(description=__doc__, prog="compare_us_file_columns.py")
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--batch-bytes", type=int, default=BATCH_BYTES)
    for option, default in (
        ("--blank-change", BLANK_CHANGE),
        ("--total-change", TOTAL_CHANGE),
        ("--holder-change", HOLDER_CHANGE),
        ("--largest-share", LARGEST_SHARE),
    ):
        parser.add_argument(
            option, type=float, default=default, help=f"fraction (default {default})"
        )
    args = parser.parse_args(argv)
    if args.batch_bytes < 1 or any(
        not math.isfinite(x) or x < 0
        for x in (
            args.total_change,
            args.holder_change,
            args.largest_share,
            args.blank_change,
        )
    ):
        parser.error("invalid threshold")
    try:
        paths = [args.first, args.second]
        for output in (args.json_out, args.markdown_out):
            if output is None:
                continue
            if output.exists() and any(
                path.exists() and output.samefile(path) for path in paths
            ):
                raise ComparisonError("output overlaps another file")
            if output.resolve() in [path.resolve() for path in paths]:
                raise ComparisonError("output overlaps another file")
            paths.append(output)
        with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise"):
            warnings.simplefilter("ignore")
            report = compare(args)
            args.json_out.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if args.markdown_out:
                args.markdown_out.write_text(markdown(report), encoding="utf-8")
    except ComparisonError as exc:
        print(exc, file=sys.stderr)
        return 2
    except Exception:
        print("Could not produce comparison report", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
