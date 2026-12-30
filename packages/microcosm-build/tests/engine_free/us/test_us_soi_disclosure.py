import pytest
from openpyxl import Workbook


def test_soi_workbook_publication_flags():
    from tools.us_soi_disclosure import read_cell

    cell = Workbook().active["A1"]
    for value, fmt, expected in (
        (" [d] ", "General", ("deleted_for_disclosure", None)),
        ("D", '"* "0', ("deleted_for_disclosure", None)),
        ("**", "General", ("combined_for_disclosure", None)),
        (17, '"** "#,##0', ("combined_for_disclosure", None)),
        (17, '"* "0', ("caution", 17)),
        ("*17", "General", ("caution", None)),
        (0, "General", ("published", 0)),
        (True, "General", ("published", None)),
        (float("inf"), "General", ("published", None)),
    ):
        cell.value = value
        cell.number_format = fmt
        assert read_cell(cell) == expected


def test_soi_rejects_inconsistent_evidence():
    from tools.us_soi_disclosure import validate_observation

    for flag in ("combined_for_disclosure", "deleted_for_disclosure", "unknown"):
        with pytest.raises(ValueError):
            validate_observation(flag, 17)
