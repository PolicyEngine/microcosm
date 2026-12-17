"""The survey backcast's pass rule on unrounded backcast_report rows.

docs/static-aging-survey-backcast-registration.md fixes the rule; this
function implements its text, and where they differ the text governs. It
reads the deciding pair's rows and nine pair-specific standard errors and
returns a status and its reasons. Nothing in the build or the backcast
harness imports it.
"""

from collections.abc import Iterable, Mapping
from math import fsum, isfinite, nan

PAIR = (2018, 2023)
CONTROL = "uniform_per_capita"
CANDIDATE = "static_aging"
TYPES = ("ssa_retirement", "ssa_disability", "ssa_survivors", "ssa_dependents")
ROWS = tuple((q, metric) for q in TYPES for metric in ("count", "average"))


def _finite(value):
    try:
        return type(value) in (float, int) and isfinite(value)
    except OverflowError:
        return False


def verdict(
    rows: Iterable[Mapping[str, object]], standard_errors: Mapping[tuple, object]
) -> tuple[str, tuple[str, ...]]:
    """Return (status, reasons). SE keys are (*PAIR, quantity, metric) and (*PAIR, "gain")."""
    required = {(m, *r): [] for m in (CONTROL, CANDIDATE) for r in ROWS}
    for row in rows:
        if (row.get("base_year"), row.get("target_year")) != PAIR:
            continue
        key = (row.get("method"), row.get("quantity"), row.get("metric"))
        if key in required:
            required[key].append(row)

    problems = []
    errors = {}
    for key, matches in required.items():
        label = " ".join(key)
        if len(matches) != 1:
            problems.append(f"Expected one {label} row and found {len(matches)}.")
            continue
        row = matches[0]
        value = row.get("log_growth_error")
        if (row.get("role"), row.get("actual_kind"), row.get("vintage")) != (
            "held_out",
            "outturn",
            "realized",
        ) or not _finite(value):
            problems.append(f"Invalid {label} row.")
        else:
            errors[key] = float(value)

    # The deciding pair's standard errors, keyed by the rest of the key.
    pair_errors = {
        suffix: standard_errors.get((*PAIR, *suffix)) for suffix in (*ROWS, ("gain",))
    }
    for key, se in pair_errors.items():
        if not _finite(se) or se <= 0:
            problems.append(f"Missing or invalid standard error for {' '.join(key)}.")
    if problems:
        return "incomplete", tuple(problems)

    def split(method, quantity):
        return (
            errors[method, quantity, "count"] - errors[method, quantity, "average"]
        ) / 2

    limits = {r: 2.75 * pair_errors[r] for r in ROWS}
    for row_key, limit in limits.items():
        if not isfinite(limit):
            problems.append(f"Row threshold for {' '.join(row_key)} is not finite.")
    cutoff = 3.081 * pair_errors[("gain",)]
    if not isfinite(cutoff):
        problems.append("Gain threshold is not finite.")

    pairs = [(split(CONTROL, q), split(CANDIDATE, q)) for q in TYPES]
    try:
        gain = fsum((u - s) * (u + s) for u, s in pairs) / 4
    except (OverflowError, ValueError):
        gain = nan
    if not isfinite(gain):
        problems.append("Gain is not finite.")
    if problems:
        return "incomplete", tuple(problems)

    misses = [" ".join(r) for r in ROWS if abs(errors[CONTROL, *r]) > limits[r]]
    if not misses:
        return "no_control_miss", ("No absolute control error exceeds its threshold.",)
    reason = f"Control misses {', '.join(misses)}."
    if gain > cutoff:
        return "pass", (reason, f"Gain {gain} exceeds {cutoff}.")
    return "fail", (reason, f"Gain {gain} does not exceed {cutoff}.")
