"""Interpret SOI disclosure markers before using workbook cells as evidence."""

import math
import re

_WITHHELD = {"deleted_for_disclosure", "combined_for_disclosure", "not_published"}


def validate_observation(flag: str, amount: float | None) -> None:
    if flag not in _WITHHELD and flag not in {"published", "caution"}:
        raise ValueError(f"Unknown SOI publication flag {flag!r}")
    if amount is not None and (
        flag in _WITHHELD
        or type(amount) not in (int, float)
        or not math.isfinite(amount)
    ):
        raise ValueError("Invalid SOI amount or conflict with publication flag")


def read_cell(cell) -> tuple[str, float | None]:
    """Read raw values and quoted Excel markers. A star used as fill is inert."""
    value = cell.value
    text = value.strip().lower() if isinstance(value, str) else ""
    markers = re.findall(r'"(\*{1,2})\s*"', cell.number_format or "")
    if text in {"d", "[d]"}:
        flag = "deleted_for_disclosure"
    elif text.startswith("**") or "**" in markers:
        flag = "combined_for_disclosure"
    elif text.startswith("*") or "*" in markers:
        flag = "caution"
    else:
        flag = "published"
    amount = None
    if flag not in _WITHHELD and type(value) in (int, float) and math.isfinite(value):
        amount = float(value)
    validate_observation(flag, amount)
    return flag, amount
