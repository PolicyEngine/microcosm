"""Compare aggregate distributions in two trusted pandas US population stores."""

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

TOTAL_CHANGE = 0.10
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


def summarize(values, weights):
    if np.isinf(values).any():
        raise ComparisonError("infinite numeric value")
    result = {}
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


def scan(path):
    entity = "file"
    stats = {}
    skipped = []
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
                for start in range(0, len(numeric), 64):
                    batch = read(store, entity, numeric[start : start + 64])
                    for name, values in batch.items():
                        stats[f"{entity}.{name}"] = {
                            group: summarize(values[mask], row_weights[mask])
                            for group, mask in groups.items()
                        }
                    del batch
        return stats, {
            "tables": tables,
            "omitted": skipped,
            "halves": copies is not None,
        }
    except ComparisonError as exc:
        raise ComparisonError(f"{entity}: {exc}") from None
    except Exception:
        raise ComparisonError(f"{entity}: unreadable table or file") from None


def publish(raw):
    small = {
        side for side in (*SIDES, "blank", "zero") if 0 < raw[side + "_records"] < 10
    }
    public = {}
    for key, value in raw.items():
        side = key.split("_")[0]
        empty_side = side in SIDES and not raw[side + "_records"]
        if (
            (empty_side and key.endswith(("_total", "_pct")))
            or side in small
            or (key in ("net_total", "distinct_nonzero") and small.intersection(SIDES))
        ):
            public[key] = SMALL
        elif value is None or key.endswith("_pct"):
            public[key] = None if value is None else round(value, 1)
        else:
            scale = 1_000_000 if key.endswith("_total") else 1_000
            public[key] = round(value / scale) * scale
    return public


def moved(first, second, limit):
    return abs(second - first) > abs(first) * limit


def compare_group(first, second, args):
    result = {}
    reasons = []
    for label, raw in (("first", first), ("second", second)):
        if raw is None:
            continue
        result[label] = publish(raw)
        for side in SIDES:
            if (raw[side + "_top1_pct"] or 0) > args.largest_share * 100:
                reasons.append(f"{label} {side} concentration")
    if first and second:
        result["ratios"] = {
            key: round(second[key] / value, 3)
            if value and SMALL not in (result["first"][key], result["second"][key])
            else None
            for key, value in first.items()
            if not key.endswith("_pct")
        }
        for side in SIDES:
            if first[side + "_records"] and not second[side + "_records"]:
                reasons.append(f"lost all {side} holders")
            # A smaller file has fewer records in every column, so only the
            # weighted holders count here. The record counts are reported.
            for metric, limit in (
                ("total", args.total_change),
                ("weighted", args.holder_change),
            ):
                key = f"{side}_{metric}"
                if moved(first[key], second[key], limit):
                    reasons.append(f"{key} changed")
    return result, reasons


def compare(args):
    report = {"columns": {}, "to look at": []}
    files = {}
    for label in ("first", "second"):
        try:
            files[label], report[label] = scan(getattr(args, label))
        except ComparisonError as exc:
            raise ComparisonError(f"{label} {exc}") from None
    for label, other in (("first", "second"), ("second", "first")):
        info = report[label]
        info["only_tables"] = sorted(set(info["tables"]) - set(report[other]["tables"]))
        info["only_columns"] = sorted(
            (set(files[label]) | set(info["omitted"]))
            - (set(files[other]) | set(report[other]["omitted"]))
        )
    for column in sorted(files["first"].keys() | files["second"].keys()):
        a, b = (file.get(column, {}) for file in files.values())
        groups = report["columns"][column] = {}
        for group in dict.fromkeys([*a, *b]):
            groups[group], reasons = compare_group(a.get(group), b.get(group), args)
            if reasons:
                report["to look at"].append(
                    {"column": column, "group": group, "reasons": reasons}
                )
    return report


def markdown(report):
    lines = [
        "# US population columns",
        "",
        "Totals rounded to millions, counts to thousands. Shares in percent. Ratios are second / first.",
        "",
    ]
    for label in ("first", "second"):
        info = report[label]
        lines.append(f"## {label}")
        lines.append("Halves available" if info["halves"] else "No halves available")
        for key in ("only_tables", "only_columns", "omitted"):
            lines.append(f"- {key} — " + (", ".join(info[key]) or "none"))
        lines.append("")
    lines.append("## to look at")
    for item in report["to look at"]:
        lines.append(
            f"- {item['column']} ({item['group']}) — " + ", ".join(item["reasons"])
        )
    for name, groups in report["columns"].items():
        for group, entries in groups.items():
            lines.extend(
                [
                    "",
                    f"## {name} ({group})",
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
    for option, default in (
        ("--total-change", TOTAL_CHANGE),
        ("--holder-change", HOLDER_CHANGE),
        ("--largest-share", LARGEST_SHARE),
    ):
        parser.add_argument(
            option, type=float, default=default, help=f"fraction (default {default})"
        )
    args = parser.parse_args(argv)
    if any(
        not math.isfinite(x) or x < 0
        for x in (args.total_change, args.holder_change, args.largest_share)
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
