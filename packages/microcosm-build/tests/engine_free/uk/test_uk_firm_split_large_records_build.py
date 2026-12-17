"""Tier 2 step H1: the flag-on build at test size. NOT RUN before stage 0.

The sealed text (section 8) runs no H1 flag-on build, on the fixture or on
real rows, before H1's stage 0 is sealed. Every test here is skipped by a
hard-coded module mark, with no environment toggle: the module fixture that
builds is only reached by a test, so nothing builds while the mark stands.
The pre-build reviewer reads these tests. The five builds refuse any HEAD
but the stage 0 commit, so the mark is lifted in a later commit, after stage 0
is sealed and the builds have run; only then do these tests run.

On the repo's thinned fixture build, T10p-3's ``step`` recipe at test size,
the same seed, H1 off and on. The fixture's input files are real ONS and HMRC
tables at a small sample, so no fixture figure may be pinned, printed or shown
on failure: every check is reduced to a local bool and asserted with a fixed
message. The builds are held in an opaque holder with a fixed repr, and any
error other than the tests' own asserts is re-raised without values.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_split_large_records import (
    UK_FIRM_SPLIT_FLAG,
    UK_FIRM_SPLIT_RECORD_KEY,
    UKFirmSplitStopError,
    split_uk_firm_large_records,
)
from microcosm.build.uk_runtime.firm_table import (
    UK_FIRM_SPLIT_PARENT_COLUMN,
    UK_FIRM_SPLIT_TABLE_LAYOUT,
    validate_uk_firm_table,
)
from test_support.paths import paths_for

#: Hard-coded: no flag-on build before H1's stage 0 is sealed.
pytestmark = pytest.mark.skip(
    reason="H1's stage 0 is not sealed: no flag-on build runs (sealed text, section 8)"
)

PATHS = paths_for("microcosm-build")
FIXTURES = PATHS.tests / "fixtures" / "uk"
PARENT = UK_FIRM_SPLIT_PARENT_COLUMN


def _tool():
    name = "report_uk_firm_split_large_records"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, PATHS.repository / "tools" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Paper:
    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(np.float64)
                - firms["firm_input_costs"].to_numpy(np.float64)
            ),
            provenance={"rules": "paper formula test double"},
        )


#: T10p-3's step recipe at test size.
RECIPE = {
    "paybill_dir": FIXTURES / "firm_paybill_2024",
    "employment_allowance": True,
    "public_sector_dir": FIXTURES / "firm_public_sector_2025",
    "public_headcount_by_industry_dir": FIXTURES / "firm_public_sector_industry_2025",
    "profit_dir": FIXTURES / "firm_ct_2024",
    "rateable_value_dir": FIXTURES / "firm_rateable_value_2024",
    "pay_distribution_dir": FIXTURES / "firm_pay_distribution_2024",
    "bpe_dir": FIXTURES / "firm_bpe_2025",
    "bpe_mid_headcount": True,
    "out_of_frame_no_employees": True,
    "rd_tax_credits_dir": FIXTURES / "firm_rd_tax_credits_2024_25",
    "employment_allowance_takeup_dir": FIXTURES
    / "firm_employment_allowance_takeup_2024_25",
    "consumption_dir": FIXTURES / "firm_supply_use_2024",
    "paybill_anchor_dir": FIXTURES / "firm_paybill_anchor_2024",
    "sut_industry_dir": FIXTURES / "firm_sut_industry_2024",
    "sut_input_ratio": True,
    "legal_status_counts": True,
    "pay_by_size_dir": FIXTURES / "firm_pay_by_size_2015",
    "pay_by_size_post_hoc": True,
    "headcount_turnover_pairing": True,
    "profit_net_of_rd_credit": True,
}


def _build(root: Path, name: str, **kwargs):
    rules = _Paper()
    return build_uk_firm_dataset(
        processed_dir=FIXTURES / "firm_2024_25",
        attributes_dir=FIXTURES / "firm_attributes_2025",
        output_dir=root / name,
        rules=rules,
        config=UKFirmGenerationConfig(
            seed=42,
            n_iterations=20,
            sample_window_fraction=0.02,
            sample_tail_fraction=0.005,
            firm_rules=rules,
        ).with_vintage("2024-25"),
        **{**RECIPE, **kwargs},
    )


class _Opaque(dict):
    def __repr__(self) -> str:
        return "<fixture build>"

    __str__ = __repr__


def _value_free(what: str, check, *args):
    try:
        return check(*args)
    except AssertionError as error:
        tb = error.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        if tb.tb_frame.f_code is check.__code__:
            raise
        failed = f"{what}: an assertion failed outside the test's own checks"
    except Exception as error:  # noqa: BLE001 - re-raised without values
        failed = f"{what} raised {type(error).__name__}"
    raise AssertionError(failed) from None


def _builds(root: Path) -> _Opaque:
    out = _Opaque(root=root, off=_Opaque(_build(root, "off")), on=None, error=None)
    try:
        out["on"] = _Opaque(_build(root, "on", **{UK_FIRM_SPLIT_FLAG: True}))
    except UKFirmSplitStopError:
        out["error"] = "stop"
    except Exception as error:  # noqa: BLE001 - reduced to its type
        out["error"] = type(error).__name__
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> _Opaque:
    return _value_free("the fixture builds", _builds, tmp_path_factory.mktemp("h1_on"))


def _check_table(built: _Opaque) -> None:
    ok = built["error"] is None and built["on"] is not None
    assert ok, "the flag-on build did not give a table"
    off, on = built["off"], built["on"]
    base, split = off["table"], on["table"]
    ok = tuple(split.columns) == UK_FIRM_SPLIT_TABLE_LAYOUT
    assert ok, "the flag-on table is not the split layout"
    expected, record = split_uk_firm_large_records(base)
    ok = split.equals(expected)
    assert ok, "the flag-on table is not the rule's split of the flag-off table"
    back = pd.read_parquet(on["table_path"])
    ok = back.equals(split)
    assert ok, "the written parquet differs from the returned table"
    try:
        validate_uk_firm_table(back)
        valid = True
    except ValueError:
        valid = False
    assert valid, "the written parquet does not validate"
    structure = _tool().p2_p3(base, split)
    ok = structure["P2"] and structure["P3"]
    assert ok, "P2 or P3 misses on the fixture"


def test_the_flag_on_table_is_the_split_of_the_flag_off_table(built) -> None:
    _value_free("the table check", _check_table, built)


def _check_receipt(built: _Opaque) -> None:
    """P8: every record but the new one, config and output equals the
    flag-off receipt's exactly; the two parquet-reading records included."""

    ok = built["on"] is not None
    assert ok, "the flag-on build did not give a table"
    off, on = built["off"], built["on"]
    receipt, base = on["receipt"], off["receipt"]
    added = len(on["table"]) - len(off["table"])
    got = _tool().p8(receipt, base, on["table"], receipt["output"]["sha256"], added)
    ok = got["holds"] is True
    assert ok, "P8 misses on the fixture"
    ok = receipt.get("uk_firm_profit_net_of_rd_credit") == base.get(
        "uk_firm_profit_net_of_rd_credit"
    )
    assert ok, "the R&D profit record moved with the flag on"
    ok = receipt[UK_FIRM_SPLIT_RECORD_KEY]["labels"] == list(
        _tool().UK_FIRM_SPLIT_LABELS
    )
    assert ok, "the H1 record does not carry the nine labels"
    ok = receipt["config"].get(UK_FIRM_SPLIT_FLAG) is True
    assert ok, "config.split_large_records is not true"
    ok = PARENT not in pd.read_parquet(off["table_path"]).columns
    assert ok, "the flag-off parquet has the parent column"


def test_the_flag_on_receipt_keeps_every_base_record(built) -> None:
    _value_free("the receipt check", _check_receipt, built)


def _check_lines(built: _Opaque) -> None:
    ok = built["on"] is not None
    assert ok, "the flag-on build did not give a table"
    tool = _tool()
    base, split = built["off"]["table"], built["on"]["table"]
    ok = tool.line_l1(split, base)["holds"] is True
    assert ok, "L1 misses on the fixture"
    ok = tool.line_l2(split, base, built["on"]["receipt"], built["off"]["receipt"])[
        "holds"
    ]
    assert ok, "L2 misses on the fixture"
    ok = tool.line_l3(split, base)["holds"] is True
    assert ok, "L3 misses on the fixture"


def test_the_lines_hold_on_the_fixture(built) -> None:
    _value_free("the line check", _check_lines, built)
