"""Merge the raw census with its verification into census.json and a table.

The raw census (``census-raw.json``) is nine family agents' rows at the head
they read. The verification (``census-verification.json``) is one refuter per
binding or moved row, thirteen batch checkers over the rest, and three
completeness critics, one per path. Every correction a verifier returned is
applied field by field with the original kept beside it, every row carries its
verifier's verdict and evidence, and the critics' candidate rows are added as
a tenth family so nothing found is silently dropped. The markdown table is
the report's census table, one line per row.

Not a build, not a certification, not release eligible.

    python census_merge.py census-raw.json census-verification.json census.json census-table.md
"""

from __future__ import annotations

import json
import pathlib
import sys

FIELDS = (
    "constant",
    "value",
    "base_value",
    "head_value",
    "enforced_at",
    "refusal_codes",
    "encodes",
    "shape",
    "site_kind",
    "bytes_at_tenth",
    "bytes_at_full_source",
    "binds_at_tenth",
    "binds_at_full_source",
    "reachable_from",
    "reach_chain",
    "classification",
    "notes",
)


def _short(value, width):
    text = " ".join(str(value if value is not None else "").split())
    text = text.replace("|", "\\|")
    return text if len(text) <= width else text[: width - 1] + "…"


def _apply(row, verdict):
    row = dict(row)
    corrections = verdict.get("corrections") or []
    applied = []
    for correction in corrections:
        field = correction.get("field")
        if field in FIELDS and field != "constant":
            new = correction.get("corrected")
            if field in ("binds_at_tenth", "binds_at_full_source"):
                new = str(new).strip().lower() in ("true", "1", "yes")
            row["verified_" + field] = new
        applied.append(correction)
    row["verification"] = {
        "agrees": bool(verdict.get("agrees")),
        "corrections": applied,
        "evidence": verdict.get("evidence"),
        "recomputed": verdict.get("recomputed"),
        "reachable_from_confirmed": verdict.get("reachable_from_confirmed"),
        "classification_confirmed": verdict.get("classification_confirmed"),
        "binds_at_head_full_source": verdict.get("binds_at_head_full_source"),
    }
    return row


def main() -> int:
    raw_path, verification_path, out_path, table_path = map(pathlib.Path, sys.argv[1:5])
    raw = json.loads(raw_path.read_text())
    verification = json.loads(verification_path.read_text())
    verdicts = {}
    for verdict in verification.get("verified", []):
        verdicts[(verdict["family"], verdict["index"])] = verdict
    for verdict in verification.get("swept", []):
        verdicts.setdefault((verdict["family"], verdict["index"]), verdict)
    families = []
    unverified = []
    for fi, family in enumerate(raw["families"]):
        rows = []
        for ri, row in enumerate(family["rows"]):
            verdict = verdicts.get((fi, ri))
            if verdict is None:
                unverified.append((fi, ri, row["constant"]))
                row = dict(row)
                row["verification"] = None
            else:
                row = _apply(row, verdict)
            rows.append(row)
        families.append({**family, "rows": rows})
    critic_rows = []
    for critic in verification.get("critics", []):
        for row in critic.get("missing_rows", []):
            critic_rows.append(
                {
                    **row,
                    "verification": {
                        "agrees": None,
                        "found_by": f"completeness critic ({critic.get('path')})",
                        "evidence": critic.get("evidence"),
                    },
                }
            )
    if critic_rows:
        families.append(
            {
                "family": "Found by the completeness critics",
                "modules_read": [],
                "rows": critic_rows,
                "open_questions": [
                    c.get("evidence") for c in verification.get("critics", [])
                ],
            }
        )
    total = sum(len(f["rows"]) for f in families)
    agreed = sum(
        1
        for f in families
        for r in f["rows"]
        if r.get("verification") and r["verification"].get("agrees") is True
    )
    corrected = sum(
        1
        for f in families
        for r in f["rows"]
        if r.get("verification") and r["verification"].get("corrections")
    )
    binding_head = sorted(
        r["constant"]
        for f in families
        for r in f["rows"]
        if r.get("verification")
        and r["verification"].get("binds_at_head_full_source") is True
    )
    out = {
        "scope": (
            "Byte-transport census of the US native build's 19-node, 45-node "
            "and age paths at the lane head, verified row by row. Not a build, "
            "not a certification, not release eligible."
        ),
        "release_eligible": False,
        "rows": total,
        "verified_agree": agreed,
        "rows_with_corrections": corrected,
        "rows_unverified": [f"{fi}.{ri} {c}" for fi, ri, c in unverified],
        "binds_at_head_full_source_per_verifier": binding_head,
        "critics": [
            {
                "path": c.get("path"),
                "modules_swept": c.get("modules_swept"),
                "missing_rows": len(c.get("missing_rows") or []),
                "census_rows_wrongly_scoped": c.get("census_rows_wrongly_scoped"),
            }
            for c in verification.get("critics", [])
        ],
        "families": families,
    }
    out_path.write_text(json.dumps(out, indent=1) + "\n")

    lines = [
        "| # | constant | value (base → head) | encodes | shape / site | bytes 1/10 | bytes full | binds (base) | reach | class | verified |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    n = 0
    for family in families:
        lines.append(f"| | **{family['family']}** | | | | | | | | | |")
        for r in family["rows"]:
            n += 1
            v = r.get("verification") or {}
            cls = r.get("verified_classification", r.get("classification"))
            reach = r.get("verified_reachable_from", r.get("reachable_from"))
            binds = f"{'t' if r.get('binds_at_tenth') else '-'}/{'f' if r.get('binds_at_full_source') else '-'}"
            head_binds = v.get("binds_at_head_full_source")
            verified = (
                "agrees"
                if v.get("agrees") is True
                else (
                    "corrected"
                    if v.get("corrections")
                    else ("critic" if v.get("found_by") else "no")
                )
            )
            if head_binds is True:
                verified += "; binds at head"
            value = _short(r.get("value"), 60)
            if (
                r.get("base_value")
                and r.get("head_value")
                and r["base_value"] != r["head_value"]
            ):
                value = (
                    _short(r.get("base_value"), 40)
                    + " → "
                    + _short(r.get("head_value"), 40)
                )
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(n),
                        _short(r.get("constant"), 90),
                        value,
                        _short(r.get("encodes"), 90),
                        f"{r.get('shape')} / {r.get('site_kind')}",
                        _short(r.get("bytes_at_tenth"), 40),
                        _short(r.get("bytes_at_full_source"), 40),
                        binds,
                        str(reach),
                        str(cls),
                        verified,
                    ]
                )
                + " |"
            )
    table_path.write_text("\n".join(lines) + "\n")
    print(
        f"rows={total} agree={agreed} corrected={corrected} unverified={len(unverified)} "
        f"critic_rows={len(critic_rows)} binds_at_head={len(binding_head)}"
    )
    for item in binding_head:
        print("  binds at head:", item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
