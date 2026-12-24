"""Add every chunk's counts up against the full target list and give the verdict.

    tally.py <folder with every job's kept files> [<summary file>]

Standard library only. The list is the quick job's registry.json. A target
counts as scored only when a full-file chunk result names it as scored, so a
chunk that never ran, stopped early or lost its file leaves its targets
without an answer. Exit code: 0 pass, 1 fail, 2 unfinished.
"""

import hashlib
import json
import sys
from pathlib import Path

WANT = {
    "commit": "5668cd79f13a36fd04cdb61a79d32ceec6ccde13",
    "engine": "2.247.2",
    "core": "3.49.44",
    "h5_sha256": "6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84",
    "feed_sha256": "3b10aa4571220e634cd3b11f5096094eb8cd6a06775ed71c89525ce44b4b433e",
    "age_targets": True,
    "allow_unaged_dollar_targets": False,
    "soi_population": "filers",
}
HOUSEHOLDS, SLICES = 57_240, 29
# The national list the repository's tests pin, and the same less the one row
# for Rhode Island that the build adds and the scorer doesn't.
PINNED_SURFACE = [34_737, "1dde64c64242"]
SCORER_TARGETS = 34_736
LABELS = ("scored", "nan_or_infinite", "skipped", "refused", "no_answer")
SHOWN = {
    "scored": "scored",
    "nan_or_infinite": "NaN or infinite",
    "skipped": "skipped",
    "refused": "refused",
    "no_answer": "no answer",
}
HEAD = ["chunk", "targets", *SHOWN.values(), "slices", "households", "minutes", "GiB"]


def load(folder):
    """The quick job's target list, its chunk results and the full ones."""
    lists, quick, full, broken = [], {}, {}, []
    for path in sorted(Path(folder).rglob("*.json")):
        try:
            payload = json.loads(path.read_text())
            if path.name == "registry.json":
                if payload["sample"]:
                    lists.append(payload)
            elif path.name.startswith("chunk-"):
                results = quick if payload["sample"] else full
                results.setdefault(payload["chunk"], []).append(payload)
        except (ValueError, KeyError, TypeError) as error:
            broken.append(f"{path.name}: {type(error).__name__}")
    return lists, quick, full, broken


def tally(folder):
    """(exit code, the lines to print)."""
    lists, quick, full, broken = load(folder)
    if len(lists) != 1:
        return 2, [f"UNFINISHED: {len(lists)} target lists from the quick job, not one."]
    listed = lists[0]
    names, ranges, identity = listed["names"], listed["ranges"], listed["identity"]
    checks = [
        ("every kept file can be read", not broken, "; ".join(broken)),
        (
            "the inputs and options are the trial's",
            all(identity.get(key) == value for key, value in WANT.items()),
            str({key: identity.get(key) for key in WANT if identity.get(key) != WANT[key]}),
        ),
        (
            "with the build's stand-in row, the list is the one the repository pins",
            listed["pinned_surface"] == PINNED_SURFACE,
            str(listed["pinned_surface"]),
        ),
        (
            f"the scorer's list has {SCORER_TARGETS:,} different targets",
            len(names) == len(set(names)) == SCORER_TARGETS == identity.get("targets"),
            f"{len(names):,} rows, {len(set(names)):,} different",
        ),
        (
            "the chunks cover the list with no gap and no overlap",
            [position for start, stop in ranges for position in range(start, stop)]
            == list(range(len(names))),
            str(ranges),
        ),
        (
            "the list is the one its own hash names",
            hashlib.sha256("\n".join(names).encode()).hexdigest()
            == identity.get("names_sha256"),
            "",
        ),
        (
            "no chunk outside the plan reported",
            set(full) <= set(range(1, len(ranges) + 1)),
            str(sorted(set(full) - set(range(1, len(ranges) + 1)))),
        ),
    ]

    label_of = dict.fromkeys(names, "no_answer")
    table, details, problems = [], [], []
    for number, (start, stop) in enumerate(ranges, start=1):
        mine = names[start:stop]
        results = full.get(number, [])
        wrong = []
        if len(results) != 1:
            wrong.append(f"{len(results)} results")
        else:
            result = results[0]
            counted = [name for label in LABELS for name in result["names"][label]]
            if result["identity"] != identity:
                wrong.append("read other inputs or compiled another list")
            if [result["start"], result["stop"]] != [start, stop]:
                wrong.append("covers other rows")
            if sorted(counted) != sorted(mine):
                wrong.append("does not count each of its targets once")
            if not wrong:
                for label in LABELS:
                    for name in result["names"][label]:
                        label_of[name] = label
            if (result["slices"], result["slices_answered"]) != (SLICES, SLICES):
                wrong.append(f"{result['slices_answered']} of {SLICES} slices answered")
            if result["households_answered"] != HOUSEHOLDS:
                wrong.append(f"{result['households_answered']:,} households")
            for name, entry in result["bad"].items():
                details.append(
                    f"NaN or infinite: {name} ({entry['nan']} NaN, {entry['infinite']} "
                    f"infinite, chunk {number}, slices {entry['slices']})"
                )
            for name, reason in result["skipped_why"].items():
                details.append(f"skipped: {name} (chunk {number}): {reason[:300]}")
            for problem in result["problems"]:
                problems.append(
                    f"chunk {number}, slice {problem['slice']}: {problem['text'][:600]}"
                )
        checks.append((f"chunk {number} is whole", not wrong, "; ".join(wrong)))
        counts = {label: 0 for label in LABELS}
        for name in mine:
            counts[label_of[name]] += 1
        only = results[0] if len(results) == 1 else None
        table.append(
            [f"{number} of {len(ranges)}", f"{len(mine):,}"]
            + [f"{counts[label]:,}" for label in LABELS]
            + (
                [
                    f"{only['slices_answered']} of {SLICES}",
                    f"{only['households_answered']:,}",
                    f"{sum(only['slice_seconds']) / 60:.0f}",
                    f"{only['peak_worker_gib']}",
                ]
                if only
                else ["none", "0", "", ""]
            )
        )

    totals = {label: 0 for label in LABELS}
    for label in label_of.values():
        totals[label] += 1
    in_sample = sorted(
        {name for results in quick.values() for r in results for name in r["bad"]}
    )
    details += [f"NaN or infinite in the quick sample: {name}" for name in in_sample]
    if not full:
        problems = [
            f"quick sample, chunk {number}, slice {problem['slice']}: {problem['text'][:600]}"
            for number, results in sorted(quick.items())
            for result in results
            for problem in result["problems"]
        ]
    found = totals["nan_or_infinite"] + totals["skipped"] + totals["refused"]
    failed_checks = [(text, why) for text, passed, why in checks if not passed]
    if found or in_sample:
        code, verdict = 1, "FAIL: certification's comparison would stop on this file"
    elif totals["scored"] != len(names) or failed_checks:
        code, verdict = 2, "UNFINISHED: this is not a pass"
    else:
        code, verdict = 0, "PASS: every target has a finite value on every household"

    lines = [f"## {verdict}", ""]
    lines.append(
        f"{len(names):,} targets on the list: "
        + ", ".join(f"{totals[label]:,} {SHOWN[label]}" for label in LABELS)
        + "."
    )
    lines += ["", "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    lines += ["| " + " | ".join(row) + " |" for row in table]
    lines += ["", "Minutes are the slices' own, added up over two workers.", ""]
    lines += [f"- check failed: {text}" + (f" ({why})" if why else "") for text, why in failed_checks]
    if not failed_checks:
        lines.append(f"- all {len(checks)} checks hold")
    lines += [f"- {line}" for line in details[:400]]
    if len(details) > 400:
        lines.append(f"- {len(details) - 400:,} more are named in the kept files")
    refused = [name for name in names if label_of[name] == "refused"]
    lines += [f"- refused with its chunk: {name}" for name in refused[:20]]
    if len(refused) > 20:
        lines.append(f"- {len(refused):,} refused in all; the kept files name them")
    lines += [f"- {line}" for line in problems[:60]]
    return code, lines


def main(argv):
    code, lines = tally(argv[1])
    text = "\n".join(lines) + "\n"
    print(text, flush=True)
    if len(argv) > 2:
        # GitHub cuts a job's summary off at 1 MiB.
        with open(argv[2], "a", encoding="utf-8") as summary:
            summary.write(text[:900_000])
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
