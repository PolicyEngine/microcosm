"""Write a compiled US target registry, and compare two of them (microcosm#1760).

``write`` compiles the registry the way the pinned target-set tests and the
ACS-local release compile it (the feed, the packaged district crosswalk, the
build period, period aging, the Medicaid enrollment substitutions) and writes
each target's name, value, family, entity and metadata as gzipped JSON lines,
after one header line. It uses only entry points that older checkouts have
too, so it can compile the registry of another worktree::

    uv run --project <other worktree> python tools/compare_us_target_registries.py \\
        write --feed <feed.jsonl> --out before.jsonl.gz

``compare`` reads two such files and writes the comparison of
``microcosm.build.registry_comparison`` as JSON, and its table as Markdown.
Each feed re-pin commits the comparison under ``experiments/us-feed-<sha>/``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

PERIOD = 2024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _compile(feed: Path, *, target_period: int, crosswalk: Path | None):
    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
    )
    from microcosm.build.us_runtime.fiscal_targets import (
        compile_us_fiscal_target_registry,
    )
    from microcosm.build.us_runtime.medicaid_take_up import (
        apply_us_medicaid_enrollment_substitutions,
    )

    artifact = load_ledger_consumer_artifact(str(feed))
    registry = compile_us_fiscal_target_registry(
        artifact.facts,
        target_period=target_period,
        congressional_district_vintage_crosswalk=(
            load_congressional_district_vintage_crosswalk(
                crosswalk or default_congressional_district_vintage_crosswalk_path()
            )
        ),
        age_targets=True,
    )
    registry, _substitutions = apply_us_medicaid_enrollment_substitutions(registry)
    return registry


def _record(spec) -> dict[str, object]:
    return {
        "name": str(spec.name),
        "value": float(spec.value),
        "family": str(spec.family),
        "entity": str(spec.entity),
        "metadata": {str(key): str(value) for key, value in spec.metadata.items()},
    }


def write(args: argparse.Namespace) -> None:
    feed = Path(args.feed)
    registry = _compile(feed, target_period=args.period, crosswalk=args.crosswalk)
    header = {
        "kind": "us_target_registry_snapshot",
        "version": 1,
        "feed": feed.name,
        "feed_sha256": _sha256(feed),
        "target_period": args.period,
        "registry_version": registry.version,
        "targets": len(registry.specs),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(header, sort_keys=True) + "\n")
        for spec in registry.specs:
            handle.write(json.dumps(_record(spec), sort_keys=True) + "\n")
    print(f"{len(registry.specs):,} targets, version {registry.version}: {out}")


def _read(path: Path) -> tuple[dict, list[dict]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = json.loads(next(handle))
        if header.get("kind") != "us_target_registry_snapshot":
            raise ValueError(f"{path} is not a registry written by this tool.")
        return header, [json.loads(line) for line in handle]


def compare(args: argparse.Namespace) -> None:
    from microcosm.build.registry_comparison import (
        compare_registries,
        comparison_markdown,
    )

    before_header, before = _read(Path(args.before))
    after_header, after = _read(Path(args.after))
    report = compare_registries(before, after)
    report["before"] = before_header
    report["after"] = after_header
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    table = comparison_markdown(report)
    if args.markdown:
        Path(args.markdown).write_text(table)
    print(table)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    write_parser = commands.add_parser("write", help="Compile and write a registry.")
    write_parser.add_argument("--feed", required=True, help="Consumer-facts feed.")
    write_parser.add_argument("--out", required=True, help="Output .jsonl.gz file.")
    write_parser.add_argument("--period", type=int, default=PERIOD)
    write_parser.add_argument(
        "--crosswalk",
        type=Path,
        default=None,
        help="District vintage crosswalk (default: the packaged one).",
    )
    write_parser.set_defaults(handler=write)
    compare_parser = commands.add_parser("compare", help="Compare two registries.")
    compare_parser.add_argument("before")
    compare_parser.add_argument("after")
    compare_parser.add_argument("--out", required=True, help="Output JSON report.")
    compare_parser.add_argument("--markdown", help="Output Markdown table.")
    compare_parser.set_defaults(handler=compare)
    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
