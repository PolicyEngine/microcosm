"""The drift measurement command (``tools/measure_input_mass_drift.py``).

It reads one gate drift table from any JSON file, such as a US build's
``input_mass_parity.json``, and prints the values the method of
microcosm#1095 reads off it (microcosm#2088). It reads and prints ratios
only, and it refuses a file without exactly one readable drift table.
"""

from __future__ import annotations

import json

import pytest

from microcosm.build.input_mass_policy import propose_input_mass_values
from tools import measure_input_mass_drift as tool

_ROWS = [
    {"column": "casualty_loss", "class": "in_band", "drift": 5.043903789033258},
    {
        "column": "long_term_capital_gains_on_collectibles",
        "class": "in_band",
        "drift": -0.7444546049284213,
    },
    {
        "column": "miscellaneous_income",
        "class": "excluded",
        "drift": -5.567897129935888,
    },
    {"column": "thin", "class": "out_of_band", "drift": None},
    {"column": "small", "class": "below_reference_floor", "drift": None},
]


def _write(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_the_command_prints_the_proposal_of_the_one_drift_table(
    tmp_path, capsys
) -> None:
    evidence = _write(
        tmp_path / "input_mass_parity.json",
        {"export_vs_base_frame": {"passed": True, "details": {"drift_table": _ROWS}}},
    )

    assert tool.main([str(evidence)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == {
        "source": {
            "file": "input_mass_parity.json",
            "pointer": "/export_vs_base_frame/details/drift_table",
        },
        **propose_input_mass_values(_ROWS).record(),
    }
    assert (printed["relative_tolerance"], printed["maximum_relative_drop"]) == (
        5.043903789033258,
        0.8,
    )


def test_a_file_with_two_drift_tables_needs_a_pointer(tmp_path, capsys) -> None:
    evidence = _write(
        tmp_path / "two.json",
        {"a": {"drift_table": _ROWS}, "b": [{"drift_table": _ROWS[:1]}]},
    )

    assert tool.main([str(evidence)]) == 1
    assert "--pointer" in capsys.readouterr().err
    assert tool.main([str(evidence), "--pointer", "/b/0/drift_table"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["source"]["pointer"] == "/b/0/drift_table"
    assert (printed["maximum_relative_drop"], printed["drop_column"]) == (0.1, None)


@pytest.mark.parametrize(
    ("document", "pointer"),
    [
        ({"no": "table"}, None),
        ({"drift_table": "not a list"}, None),
        ({"a": {"drift_table": _ROWS}}, "/a/missing"),
        ({"a": {"drift_table": _ROWS}}, "a/drift_table"),
        ({"a": {"drift_table": _ROWS}}, "/a"),
        (
            {
                "drift_table": [
                    {"column": "a", "class": "in_band", "drift": 0.1, "total": 9}
                ]
            },
            None,
        ),
    ],
)
def test_a_file_without_one_readable_drift_table_is_refused(
    tmp_path, capsys, document, pointer
) -> None:
    evidence = _write(tmp_path / "evidence.json", document)
    argv = [str(evidence)] + ([] if pointer is None else ["--pointer", pointer])

    assert tool.main(argv) == 1
    assert capsys.readouterr().err.startswith("refused: ")


def test_a_missing_file_or_a_non_ratio_is_refused(tmp_path, capsys) -> None:
    assert tool.main([str(tmp_path / "missing.json")]) == 1
    assert capsys.readouterr().err.startswith("refused: cannot read")
    evidence = tmp_path / "nan.json"
    evidence.write_text(
        '{"drift_table": [{"column": "a", "class": "in_band", "drift": NaN}]}',
        encoding="utf-8",
    )
    assert tool.main([str(evidence)]) == 1
    assert "not a ratio" in capsys.readouterr().err
