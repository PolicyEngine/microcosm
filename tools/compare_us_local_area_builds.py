#!/usr/bin/env python3
"""Compare two builds of the US local-area release on the results they stored.

Usage::

    uv run python tools/compare_us_local_area_builds.py \\
        --candidate <build folder> --reference <build folder> \\
        [--candidate-calibration-summary <checkpoints/calibration_summary.json>] \\
        [--reference-calibration-summary <...>] [--releases-json <releases.json>] \\
        [--blocking-mode <local mode>] [--limit <text> ...] \\
        --out-prefix <path prefix>

A build folder is one build's folder of the release on the Hub
(``releases/microcosm-us-2024-local/<build>/``). The tool reads its
``calibration_diagnostics.json``, ``build_manifest.json`` and
``release_manifest.json``, and ``run_identity.json`` and the ``local`` part
of the check results (``check_results.json``) when they are there. The
local-area tool writes ``check_results.json`` beside its checkpoint, and no
published build folder holds it yet, so a comparison of two published builds
records no effective sample sizes, and says why. It reads no
dataset file and imports no engine: the comparison is of the per-target
results each build stored, in seconds, by the country-neutral
:mod:`microcosm.build.stored_target_comparison`.

The reading is
:func:`microcosm.build.us_runtime.stored_builds.us_local_area_comparison_inputs`,
whose module docstring says how a build's rows, weights, cap, blocking subset,
identity, effective sample sizes and held-out rows are read. This tool passes
what it returns to ``compare_stored_builds``, adds the identity comparison and
its own run record, and writes:

- ``<out-prefix>.json`` (the scorecard, with per-row values) and
- ``<out-prefix>.md`` (totals and breakdowns, no per-row values).

The decision is the owner's: no threshold is applied, and the scorecard records
what each candidate rule would have decided.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from microcosm.build.stored_target_comparison import (
    compare_stored_builds,
    render_markdown,
)
from microcosm.build.us_runtime.stored_builds import (
    DEFAULT_LOSS_CAP,
    RELEASE,
    BlockingMembership,
    ComparisonInputError,
    TargetSpec,
    declared_reading,
    identity_comparison,
    target_spec,
    us_local_area_comparison_inputs,
)
from microcosm.build.us_runtime.target_nesting import POPULATION_TOTAL_ROLE

#: The reader's names this tool's callers and tests reach through it.
__all__ = [
    "DEFAULT_LOSS_CAP",
    "RELEASE",
    "BlockingMembership",
    "ComparisonInputError",
    "TargetSpec",
    "compare_builds",
    "declared_reading",
    "identity_comparison",
    "main",
    "parse_args",
    "target_spec",
    "write_scorecard",
]


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """``value`` with tuples as lists and non-finite floats as ``None``."""

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _identity_lines(comparison: Mapping[str, Any]) -> list[str]:
    lines = []
    for name, entry in comparison["fields"].items():
        same = {True: "same", False: "different", None: "not recorded by both"}[
            entry["same"]
        ]
        shown = {
            side: "not recorded"
            if entry[side] is None
            else "none"
            if entry[side] == {}
            else entry[side]
            for side in ("reference", "candidate")
        }
        lines.append(
            f"- {name}: {same} (reference `{shown['reference']}`, candidate "
            f"`{shown['candidate']}`)"
        )
    line = (
        f"- Shared target names: {comparison['shared_target_names']:,}; equal values "
        f"{comparison['shared_targets_with_equal_values']:,}, different values "
        f"{comparison['shared_targets_with_different_values']:,}"
    )
    set_aside = comparison["shared_targets_set_aside_for_identity"]
    if set_aside:
        line += (
            f" ({set_aside:,} set aside because the builds disagree on the row's "
            "family, level or area are counted by their values)"
        )
    lines.append(line + ".")
    return lines


def _run_lines(metadata: Mapping[str, Any], weighting: Mapping[str, Any]) -> list[str]:
    clause_rows = metadata["blocking_clause_rows"]
    lines = [
        f"- Blocking mode: `{metadata['blocking_mode']}` ({metadata['blocking_mode_from']}).",
        *(
            f"- {side.capitalize()}'s rows by clause of the declared mode: "
            + ", ".join(f"`{clause}` {n:,}" for clause, n in clause_rows[side].items())
            + "."
            for side in ("reference", "candidate")
        ),
        "- Declared, with no row in either build: "
        + (
            ", ".join(f"`{entry}`" for entry in clause_rows["declared_without_rows"])
            or "none"
        )
        + ".",
    ]
    unmarked = metadata["population_totals_without_role"]
    if any(unmarked.values()):
        lines.append(
            "- Population totals stored without `target_role` (the ladder's "
            "`pop_*` rows of builds made before microcosm#1760), tested as "
            f"`{POPULATION_TOTAL_ROLE}`: reference "
            f"{unmarked['reference']:,}, candidate {unmarked['candidate']:,}."
        )
    lines.append(
        f"- Yardstick weights: rule `{weighting['rule']}`, row mapping "
        f"`{weighting['row_mapping']}`, {weighting['rows']:,} rows; the reference's "
        "copies of the rows give the same weights: "
        f"{weighting['same_weights_from_reference_rows']}."
    )
    for side in ("reference", "candidate"):
        check = metadata["own_weights"][side]
        rule = (
            f"under the weight rule it recorded, `{check['rule']}`"
            if check["rule_recorded"]
            else f"under the release's default weight rule `{check['rule']}` (it "
            "records no other)"
        )
        if check.get("net_income_scale_rows"):
            rule += (
                ", with the higher weights of its `--net-income-scale-rows "
                f"{check['net_income_scale_rows']}`"
            )
        lines.append(
            f"- {side.capitalize()}'s own weights recomputed over its own surface "
            f"{rule}: "
            + (
                f"not recomputed ({check['error']})."
                if "error" in check
                else "the build recorded no digest to compare with."
                if check["reproduced"] is None
                else f"digest reproduced: {check['reproduced']} (mapping "
                f"`{check.get('row_mapping')}`)."
            )
        )
    lines.append(
        f"- Reading, checking and comparing took {metadata['seconds']['total']:.1f} s "
        "after the tool's imports, with a peak resident memory of "
        f"{metadata['peak_rss_bytes'] / 2**20:,.0f} MiB until then (the whole "
        "process, writing included, is timed outside the tool)."
    )
    return lines


def write_scorecard(
    payload: Mapping[str, Any], markdown: str, out_prefix: Path
) -> None:
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_name(out_prefix.name + ".json")
    json_path.write_text(
        json.dumps(_json_safe(payload), indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    out_prefix.with_name(out_prefix.name + ".md").write_text(markdown, encoding="utf-8")


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


#: The reader's run record keys this tool copies into the scorecard's
#: ``run_metadata``, in its order; ``parent_area_labels`` goes to the Markdown.
_READER_RUN_KEYS = (
    "release",
    "blocking_mode",
    "blocking_mode_from",
    "blocking_clause_rows",
    "population_totals_without_role",
    "release_record",
    "own_weights",
)


def compare_builds(
    candidate_folder: Path,
    reference_folder: Path,
    *,
    release: str = RELEASE,
    candidate_summary: Path | None = None,
    reference_summary: Path | None = None,
    releases_json: Path | None = None,
    blocking_mode: str | None = None,
    loss_cap: float = DEFAULT_LOSS_CAP,
    sensitivity_caps: Sequence[float] | None = None,
    extra_limits: Sequence[str] = (),
) -> tuple[dict[str, Any], str]:
    """The scorecard (JSON payload and Markdown) of one candidate build."""

    started = time.perf_counter()
    inputs = us_local_area_comparison_inputs(
        candidate_folder,
        reference_folder,
        release=release,
        candidate_summary=candidate_summary,
        reference_summary=reference_summary,
        releases_json=releases_json,
        blocking_mode=blocking_mode,
        loss_cap=loss_cap,
        sensitivity_caps=sensitivity_caps,
        extra_limits=extra_limits,
    )
    read_seconds = time.perf_counter() - started

    compare_started = time.perf_counter()
    payload = compare_stored_builds(
        inputs.candidate,
        inputs.reference,
        weigh=inputs.weigh,
        weighting=inputs.weighting,
        loss_cap=inputs.loss_cap,
        blocking_subset=inputs.blocking_subset,
        sensitivity_caps=inputs.sensitivity_caps,
        limits=inputs.limits,
        run_metadata=inputs.run_metadata,
    )
    compare_seconds = time.perf_counter() - compare_started
    comparison = identity_comparison(
        payload["artifacts"]["candidate"]["identity"],
        payload["artifacts"]["reference"]["identity"],
        payload,
    )
    payload["identity_comparison"] = comparison
    read = inputs.run_metadata
    payload["run_metadata"] = {
        "tool": "tools/compare_us_local_area_builds.py",
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **{key: read[key] for key in _READER_RUN_KEYS},
        "seconds": {
            "read_and_check": read_seconds,
            "compare": compare_seconds,
            "total": time.perf_counter() - started,
        },
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    markdown = render_markdown(
        payload,
        title="US local-area release: stored-results comparison",
        parent_area_heading="State",
        parent_area_labels=read["parent_area_labels"],
        extra_sections=(
            ("Identity comparison", _identity_lines(comparison)),
            (
                "How this run weighed and checked the rows",
                _run_lines(payload["run_metadata"], payload["yardstick"]["weighting"]),
            ),
        ),
    )
    return payload, markdown


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--candidate", type=Path, required=True, help="Candidate build folder."
    )
    parser.add_argument(
        "--reference", type=Path, required=True, help="Reference build folder."
    )
    parser.add_argument(
        "--candidate-calibration-summary",
        type=Path,
        help="The candidate's checkpoint calibration_summary.json (held-out rows).",
    )
    parser.add_argument(
        "--reference-calibration-summary",
        type=Path,
        help="The reference's checkpoint calibration_summary.json (held-out rows).",
    )
    parser.add_argument(
        "--releases-json",
        type=Path,
        help="The Hub's releases.json: both builds must be listed and not withdrawn.",
    )
    parser.add_argument("--release", default=RELEASE)
    parser.add_argument(
        "--blocking-mode",
        help="The local mode whose declared set is the blocking subset "
        "(default: the candidate's recorded --soi-mode).",
    )
    parser.add_argument("--loss-cap", type=float, default=DEFAULT_LOSS_CAP)
    parser.add_argument(
        "--sensitivity-cap",
        type=float,
        action="append",
        help="Another cap to report the losses under (default: the builds' own "
        "caps other than --loss-cap). Repeatable.",
    )
    parser.add_argument(
        "--limit",
        action="append",
        default=[],
        help="A statement of what the comparison cannot show, added to the "
        "scorecard's limits. Repeatable.",
    )
    parser.add_argument("--out-prefix", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload, markdown = compare_builds(
            args.candidate,
            args.reference,
            release=args.release,
            candidate_summary=args.candidate_calibration_summary,
            reference_summary=args.reference_calibration_summary,
            releases_json=args.releases_json,
            blocking_mode=args.blocking_mode,
            loss_cap=args.loss_cap,
            sensitivity_caps=args.sensitivity_cap,
            extra_limits=args.limit,
        )
    except ComparisonInputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    write_scorecard(payload, markdown, args.out_prefix)
    loss = payload["comparison"]["weighted_loss"]
    blocking = payload["comparison"]["blocking_subset"]["totals"]
    print(
        f"compared {payload['surface']['compared']:,} rows; weighted loss "
        f"candidate {loss['candidate']:.6f}, reference {loss['reference']:.6f}"
        + (
            f"; blocking subset {blocking['target_count']:,} rows, candidate "
            f"{blocking['weighted_loss']['candidate']:.6f}, reference "
            f"{blocking['weighted_loss']['reference']:.6f}"
            if blocking
            else ""
        )
    )
    print(f"wrote {args.out_prefix}.json and {args.out_prefix}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
