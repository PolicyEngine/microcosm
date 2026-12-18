"""Tier 2 step H1: split heavy 250+ records (opt-in; stage 0 not run).

The rule, its stops, the table contract, the build's flag guard, the stage 0
tool and the build checker are tested on made-up tables only; no test reads a
T10p-3 or T5-ph value. The fixture builds here run with the H1 flag off, with
the new code replaced by a tripwire: no flag-on build runs before H1's stage 0
is sealed (the flag-on fixture tests are in
``test_uk_firm_split_large_records_build.py`` and are skipped).

Every check is reduced to a local bool and asserted with a fixed message that
holds no value. Fixture builds are held in an opaque holder with a fixed
repr, and any error other than the tests' own asserts is re-raised without
values (``_value_free``).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
import microcosm.build.uk_runtime.firm_split_large_records as h1
from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_employment_allowance import (
    uk_firm_employment_allowance_flags,
)
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_headcount import uk_firm_employees
from microcosm.build.uk_runtime.firm_headcount_turnover_pairing import (
    UK_FIRM_T10P3_LABELS,
)
from microcosm.build.uk_runtime.firm_profit_net_of_rd_credit import (
    UK_FIRM_PROFIT_NET_LABEL,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_split_large_records import (
    UK_FIRM_SPLIT_ALLOWED_ARGUMENTS,
    UK_FIRM_SPLIT_FLAG,
    UK_FIRM_SPLIT_LABELS,
    UK_FIRM_SPLIT_RECORD_KEY,
    UK_FIRM_SPLIT_REFUSED_ARGUMENTS,
    UKFirmSplitStopError,
    check_uk_firm_split_arguments,
    check_uk_firm_split_changes,
    split_uk_firm_large_records,
)
from microcosm.build.uk_runtime.firm_table import (
    UK_FIRM_SPLIT_BASE_GROUPS,
    UK_FIRM_SPLIT_PARENT_COLUMN,
    UK_FIRM_SPLIT_TABLE_LAYOUT,
    UK_FIRM_TABLE_LAYOUTS,
    to_policyengine_uk_firm_table,
    validate_uk_firm_table,
)
from test_support.paths import paths_for

PATHS = paths_for("microcosm-build")
FIXTURES = PATHS.tests / "fixtures" / "uk"
TOOLS = PATHS.repository / "tools"
PARENT = UK_FIRM_SPLIT_PARENT_COLUMN
SEALED_SHA256 = "11c8c789c1c53a17abd1dca994c466b655718498ee34ed35d6d890728a8fc47d"


def _tool(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


TOOL = _tool("report_uk_firm_split_large_records")


# --- made-up tables ---------------------------------------------------------------------

#: (status, employment, weight, in_frame, region, division) of made-up rows.
_MADE_UP = (
    (1, 400, 3.4, True, "E12000007", 47),  # a parent: k = 3
    (1, 12, 5.0, True, "E12000007", 47),  # small: left alone
    (5, 600, 2.5, True, "S92000003", 84),  # a parent on a half: k = 3
    (1, 300, 1.49, True, "E12000002", 62),  # 250+ but light: left alone
    (1, 260, 7.2, False, "E12000002", 62),  # out of frame: left alone
    (1, 1200, 12.6, True, "W92000004", 10),  # a parent: k = 13
    (7, 251, 1.5, True, "E12000008", 88),  # exactly 1.5: left alone
    (1, 3, 40.0, True, "E12000009", 47),  # heavy but small: left alone
)


def _rows(spec=_MADE_UP) -> pd.DataFrame:
    """Generator rows carrying every source column of the T10p-3 ``step``
    layout's groups, consistent with each group's checks."""

    n = len(spec)
    status = np.array([r[0] for r in spec], dtype=np.int64)
    employment = np.array([r[1] for r in spec], dtype=np.int64)
    weight = np.array([r[2] for r in spec], dtype=np.float32)
    in_frame = np.array([r[3] for r in spec], dtype=bool)
    region = [r[4] for r in spec]
    division = np.array([r[5] for r in spec], dtype=np.int64)
    employees = uk_firm_employees(status, employment)
    turnover_k = 100.0 + 10.0 * np.arange(n) + employment
    flags = uk_firm_employment_allowance_flags(status, employment)
    paybill = 30_000.0 * employees
    england = np.array([code.startswith("E") for code in region])
    return pd.DataFrame(
        {
            "firm_id": np.arange(1, n + 1, dtype=np.int64),
            "sic_code": [f"{d:05d}" for d in division],
            "annual_turnover_k": turnover_k,
            "annual_input_k": 0.5 * turnover_k,
            "employment": employment,
            "firm_weight": weight,
            "vat_scope": np.ones(n, dtype=bool),
            "vat_registered": np.ones(n, dtype=bool),
            "in_frame": in_frame,
            "base_weight": (0.9 * weight).astype(np.float32) * np.arange(n) % 3,
            "data_vintage": ["2024-25"] * n,
            "source_firm_id": np.arange(1, n + 1, dtype=np.int64),
            "source_firm_key": [f"key-{i}" for i in range(n)],
            "ons_legal_status": status,
            "ons_region_code": region,
            "firm_paybill": paybill,
            **flags,
            "firm_employees_below_secondary_threshold": np.minimum(employees, 2),
            "firm_paybill_below_secondary_threshold": np.where(
                employees > 0, 1_000.0, 0.0
            ),
            "firm_taxable_trading_profit": np.where(status == 1, 5_000.0, 0.0),
            "firm_rateable_value": np.where(england, 20_000.0, 0.0),
            "firm_sic_division": division,
            "employees": employees,
            "firm_employment_allowance_rule_claims": flags[
                "firm_claims_employment_allowance"
            ],
            "firm_qualifying_rd_expenditure": np.where(status == 1, 10.0, 0.0),
            "firm_is_sme": np.ones(n, dtype=bool),
            "firm_household_sales": 600.0 * turnover_k,
            "firm_intermediate_sales": 300.0 * turnover_k,
            "firm_other_final_sales": 100.0 * turnover_k,
        }
    )


def _table(spec=_MADE_UP) -> pd.DataFrame:
    return to_policyengine_uk_firm_table(_rows(spec), threshold_k=90.0)


def _defaults() -> dict:
    return {
        name: p.default
        for name, p in inspect.signature(build_uk_firm_dataset).parameters.items()
    }


# --- the sealed constants ---------------------------------------------------------------


def test_the_sealed_constants() -> None:
    ok = h1.UK_FIRM_SPLIT_PREREGISTRATION_SHA256 == SEALED_SHA256
    assert ok, "the sealed text's sha256 is not pinned"
    ok = (h1.UK_FIRM_SPLIT_MIN_EMPLOYEES, h1.UK_FIRM_SPLIT_MIN_WEIGHT) == (250, 1.5)
    assert ok, "the parent rule's constants are not the sealed ones"
    ok = h1.UK_FIRM_SPLIT_CLONE_WEIGHT_RANGE == (0.75, 1.25)
    assert ok, "the clone weight range is not the sealed one"
    ok = h1.UK_FIRM_SPLIT_SUM_TOLERANCE == 1e-12
    assert ok, "the sum stop is not 1e-12"
    ok = (
        PARENT == "split_parent_firm_id" and UK_FIRM_SPLIT_FLAG == "split_large_records"
    )
    assert ok, "the column or the flag is misnamed"


def test_the_nine_labels() -> None:
    ok = len(UK_FIRM_SPLIT_LABELS) == 9 and len(set(UK_FIRM_SPLIT_LABELS)) == 9
    assert ok, "there are not nine distinct labels"
    ok = h1.UK_FIRM_SPLIT_INHERITED_LABELS == (
        *UK_FIRM_T10P3_LABELS,
        UK_FIRM_PROFIT_NET_LABEL,
    )
    assert ok, "the inherited labels are not T10p-3's seven, verbatim"
    ok = h1.UK_FIRM_SPLIT_OWN_LABELS[0].startswith("structure only: no value")
    assert ok, "H1's own first label is not the sealed one"


# --- the flag guard ---------------------------------------------------------------------


def test_the_guard_names_every_argument_of_the_build() -> None:
    names = set(inspect.signature(build_uk_firm_dataset).parameters)
    ok = names == UK_FIRM_SPLIT_ALLOWED_ARGUMENTS | UK_FIRM_SPLIT_REFUSED_ARGUMENTS
    assert ok, "build_uk_firm_dataset has an argument the guard does not name"
    ok = not UK_FIRM_SPLIT_ALLOWED_ARGUMENTS & UK_FIRM_SPLIT_REFUSED_ARGUMENTS
    assert ok, "an argument is both allowed and refused"


def test_the_allowed_list_is_t10p3s_step_recipe(tmp_path) -> None:
    recipe = TOOL.t10p3_recipe(42, tmp_path / "unused", flags_off=False)
    ok = set(recipe) | {UK_FIRM_SPLIT_FLAG} == UK_FIRM_SPLIT_ALLOWED_ARGUMENTS
    assert ok, "the allowed list is not the T10p-3 step recipe plus the H1 flag"
    ok = recipe.get("headcount_turnover_pairing") is True
    assert ok, "the T10p-3 step recipe does not set its flag"
    ok = not (tmp_path / "unused").exists()
    assert ok, "capturing the recipe built something"


def _arguments(**changes) -> dict:
    return {
        **_defaults(),
        "headcount_turnover_pairing": True,
        UK_FIRM_SPLIT_FLAG: True,
        **changes,
    }


def test_the_guard_passes_the_recipe_and_ignores_the_flag_off() -> None:
    check_uk_firm_split_arguments(_arguments(), _defaults())
    check_uk_firm_split_arguments(
        _arguments(**{UK_FIRM_SPLIT_FLAG: False, "tax_totals_dir": "x"}), _defaults()
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"headcount_turnover_pairing": False},
        {"tax_totals_dir": "somewhere"},
        {"vat_mix": True},
        {"bpe_section_tail": True},
        {"newtax_landfill_aggregates": True},
        {"newtax_unknown_dir": None},
    ],
)
def test_the_guard_stops(changes) -> None:
    try:
        check_uk_firm_split_arguments(_arguments(**changes), _defaults())
    except UKFirmSplitStopError:
        stopped = True
    else:
        stopped = False
    assert stopped, "the guard let an argument through"


@pytest.mark.parametrize(
    "changes",
    [{"headcount_turnover_pairing": False}, {"tax_totals_dir": "missing"}],
)
def test_the_build_stops_before_reading_anything(
    tmp_path, monkeypatch, changes
) -> None:
    """Every input folder named here does not exist: no call with the H1
    flag on names a real input."""

    def refuse(*args, **kwargs):
        raise AssertionError("the build read its inputs")

    monkeypatch.setattr(firm_build, "read_uk_firm_source_data", refuse)
    monkeypatch.setattr(firm_build, "split_uk_firm_large_records", refuse)
    missing = tmp_path / "missing"
    recipe = {
        name: missing / name if isinstance(value, Path) else value
        for name, value in _recipe().items()
    }
    changes = {
        name: missing / name if value == "missing" else value
        for name, value in changes.items()
    }
    kwargs = {**recipe, UK_FIRM_SPLIT_FLAG: True, **changes}
    rules = _Paper()
    try:
        build_uk_firm_dataset(
            processed_dir=missing / "processed",
            attributes_dir=missing / "attributes",
            output_dir=tmp_path / "x",
            rules=rules,
            config=UKFirmGenerationConfig(seed=42, firm_rules=rules),
            **kwargs,
        )
    except UKFirmSplitStopError:
        stopped = True
    else:
        stopped = False
    assert stopped, "the build did not stop on the guard"
    ok = not (tmp_path / "x").exists() and not missing.exists()
    assert ok, "a stopped build wrote something"


# --- the rule on made-up tables ---------------------------------------------------------


def test_the_made_up_table_has_the_t10p3_step_layout() -> None:
    table = _table()
    ok = tuple(table.columns) == UK_FIRM_TABLE_LAYOUTS[UK_FIRM_SPLIT_BASE_GROUPS]
    assert ok, "the made-up table is not in the T10p-3 step layout"
    ok = table["firm_weight"].dtype == np.float64
    assert ok, "the exported weight is not float64"


def test_parents_follow_definition_2() -> None:
    table = _table()
    ok = h1.uk_firm_split_parents(table).tolist() == [
        True,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
    ]
    assert ok, "the parents are not the in-frame 250+ records above 1.5"


def test_k_is_floor_w_plus_a_half() -> None:
    got = h1.uk_firm_split_counts(np.array([1.5000001, 2.4999, 2.5, 3.4, 12.6]))
    ok = got.tolist() == [2, 2, 3, 3, 13]
    assert ok, "k is not floor(w + 0.5)"


def test_the_split_follows_definitions_3_to_8() -> None:
    table = _table()
    before = table.copy()
    split, record = split_uk_firm_large_records(table)
    ok = table.equals(before)
    assert ok, "the split changed its input"
    n = len(table)
    parents = h1.uk_firm_split_parents(table)
    k = h1.uk_firm_split_counts(table["firm_weight"].to_numpy())
    added = int((k[parents] - 1).sum())
    ok = len(split) == n + added
    assert ok, "the split does not add k - 1 records per parent"
    ok = tuple(split.columns) == UK_FIRM_SPLIT_TABLE_LAYOUT
    assert ok, "the split table is not the split layout"
    ids = split["firm_id"].to_numpy()
    ok = bool(np.array_equal(ids, np.arange(1, n + added + 1)))
    assert ok, "the appended ids do not run on from the largest"
    parent_ids = table["firm_id"].to_numpy()[parents]
    expected_tail = np.repeat(parent_ids, k[parents] - 1)
    ok = bool(np.array_equal(split[PARENT].to_numpy()[n:], expected_tail))
    assert ok, "the appended records are not ordered by parent then index"
    ok = bool(np.array_equal(split[PARENT].to_numpy()[:n], table["firm_id"].to_numpy()))
    assert ok, "a base record's parent column is not its own id"
    for column in ("firm_weight", "base_weight"):
        total = split.groupby(PARENT)[column].sum().to_numpy()
        ok = bool(np.allclose(total, table[column].to_numpy(), rtol=1e-12, atol=0))
        assert ok, "a parent's weights do not sum back"
    clone = np.isin(split[PARENT].to_numpy(), parent_ids)
    w = split["firm_weight"].to_numpy()
    ok = bool(((w[clone] >= 0.75) & (w[clone] <= 1.25)).all())
    assert ok, "a clone weight is outside [0.75, 1.25]"
    ok = bool(
        np.array_equal(
            w[~clone][: (~parents).sum()], table["firm_weight"].to_numpy()[~parents]
        )
    )
    assert ok, "a record not a parent changed weight"
    copied = [c for c in table.columns if c not in h1.UK_FIRM_SPLIT_WRITTEN_COLUMNS]
    tail = split.iloc[n:][copied].reset_index(drop=True)
    source = table.set_index("firm_id").loc[expected_tail].reset_index()[copied]
    ok = tail.equals(source)
    assert ok, "a clone is not its parent's copy"
    ok = split.dtypes.drop(PARENT).equals(table.dtypes)
    assert ok, "a column changed type"
    validate_uk_firm_table(split)
    ok = record["parents"] == int(parents.sum()) and record["records_added"] == added
    assert ok, "the record's counts are wrong"
    ok = record["rule"]["random_draws"] == 0 and record["labels"] == list(
        UK_FIRM_SPLIT_LABELS
    )
    assert ok, "the record lacks the rule or the labels"
    text = json.dumps(record, default=str)
    ok = "region" not in text and "division" not in text
    assert ok, "the record has a figure by region or division"


def test_the_split_is_deterministic() -> None:
    a, ra = split_uk_firm_large_records(_table())
    b, rb = split_uk_firm_large_records(_table())
    ok = a.equals(b) and ra == rb
    assert ok, "two splits of one table differ"


def test_a_table_with_no_parent_gains_only_the_column() -> None:
    table = _table(tuple(r for r in _MADE_UP if r[1] < 250 or r[2] <= 1.5))
    split, record = split_uk_firm_large_records(table)
    ok = split.drop(columns=PARENT).equals(table) and record["parents"] == 0
    assert ok, "a table with no parent changed"


def _stops(table) -> bool:
    try:
        split_uk_firm_large_records(table)
    except UKFirmSplitStopError:
        return True
    return False


def test_the_stops_on_the_base() -> None:
    table = _table()
    ok = _stops(table.assign(**{PARENT: table["firm_id"]}))
    assert ok, "a base table with the parent column did not stop"
    ok = _stops(table.assign(firm_weight=table["firm_weight"].astype(np.float32)))
    assert ok, "a float32 weight did not stop"
    ok = _stops(table.iloc[::-1].reset_index(drop=True))
    assert ok, "a base not ascending in firm_id did not stop"


def test_the_stops_on_k_and_the_clone_weight(monkeypatch) -> None:
    table = _table()
    monkeypatch.setattr(h1, "uk_firm_split_counts", lambda w: np.ones(len(w), int))
    ok = _stops(table)
    assert ok, "k < 2 did not stop"
    monkeypatch.setattr(
        h1, "uk_firm_split_counts", lambda w: np.full(len(w), 40, dtype=np.int64)
    )
    ok = _stops(table)
    assert ok, "a clone weight outside the range did not stop"


def test_the_sum_stop(monkeypatch) -> None:
    real = np.bincount

    def off(group, weights=None, minlength=0):
        out = real(group, weights=weights, minlength=minlength)
        return out * (1 + 1e-9) if weights is not None else out

    monkeypatch.setattr(h1.np, "bincount", off)
    ok = _stops(_table())
    assert ok, "weights not summing back did not stop"


def test_any_other_change_stops() -> None:
    table = _table()
    split, _ = split_uk_firm_large_records(table)
    bad = split.copy()
    bad.loc[len(table), "firm_turnover"] += 1.0
    try:
        check_uk_firm_split_changes(table, bad)
    except UKFirmSplitStopError:
        stopped = True
    else:
        stopped = False
    assert stopped, "a changed clone did not stop"


# --- the table contract -----------------------------------------------------------------


def test_the_contract_gains_one_layout_and_keeps_the_others() -> None:
    ok = UK_FIRM_SPLIT_TABLE_LAYOUT == (
        *UK_FIRM_TABLE_LAYOUTS[UK_FIRM_SPLIT_BASE_GROUPS],
        PARENT,
    )
    assert ok, "the split layout is not T10p-3's with the column last"
    ok = UK_FIRM_SPLIT_TABLE_LAYOUT not in UK_FIRM_TABLE_LAYOUTS.values()
    assert ok, "the split layout was added to the group layouts"
    ok = all(PARENT not in layout for layout in UK_FIRM_TABLE_LAYOUTS.values())
    assert ok, "an existing layout carries the parent column"


def _refused(table) -> bool:
    try:
        validate_uk_firm_table(table)
    except ValueError:
        return True
    return False


def test_the_contract_checks_the_parent_column() -> None:
    split, _ = split_uk_firm_large_records(_table())
    n = len(_table())
    bad = split.copy()
    bad.loc[0, PARENT] = 2
    ok = _refused(bad)
    assert ok, "a parent pointer to a later record was accepted"
    bad = split.copy()
    bad.loc[n + 1, PARENT] = n + 1  # a clone, whose own parent is another
    ok = _refused(bad)
    assert ok, "a pointer to a record that is not its own parent was accepted"
    ok = _refused(split.assign(**{PARENT: split[PARENT].astype(float)}))
    assert ok, "a float parent column was accepted"
    other = (
        _table().assign(**{PARENT: _table()["firm_id"]}).drop(columns="firm_mean_pay")
    )
    ok = _refused(other)
    assert ok, "the column on another layout was accepted"


# --- the flag in the build (off only) ---------------------------------------------------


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


def _recipe() -> dict:
    """T10p-3's step recipe at test size (T5-ph's, as in T10p-3's tests, plus
    its two flags)."""

    return {
        "paybill_dir": FIXTURES / "firm_paybill_2024",
        "employment_allowance": True,
        "public_sector_dir": FIXTURES / "firm_public_sector_2025",
        "public_headcount_by_industry_dir": FIXTURES
        / "firm_public_sector_industry_2025",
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
        **kwargs,
    )


class _Opaque(dict):
    """A fixture build; its repr is a fixed text, never a table or record."""

    def __repr__(self) -> str:
        return "<fixture build>"

    __str__ = __repr__


def _value_free(what: str, check, *args):
    """Run ``check(*args)`` so that a failure shows no fixture figure: the
    test's own asserts are raised as they are; any other error becomes a
    value-free ``AssertionError`` without its traceback."""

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


def _off_builds(root: Path) -> _Opaque:
    def refuse(*args, **kwargs):
        raise AssertionError("tripwire")

    firm_build_split = firm_build.split_uk_firm_large_records
    round_trip = firm_build._parquet_round_trip
    firm_build.split_uk_firm_large_records = refuse
    firm_build._parquet_round_trip = refuse
    try:
        plain = _Opaque(_build(root, "plain", **_recipe()))
        off = _Opaque(_build(root, "off", **_recipe(), **{UK_FIRM_SPLIT_FLAG: False}))
    finally:
        firm_build.split_uk_firm_large_records = firm_build_split
        firm_build._parquet_round_trip = round_trip
    return _Opaque(root=root, plain=plain, off=off)


@pytest.fixture(scope="module")
def off_builds(tmp_path_factory) -> _Opaque:
    return _value_free(
        "the flag-off fixture builds",
        _off_builds,
        tmp_path_factory.mktemp("h1_flag_off"),
    )


def _check_default(builds: _Opaque) -> None:
    ok = _defaults()[UK_FIRM_SPLIT_FLAG] is False
    assert ok, "the H1 flag is not off by default"
    plain, off = builds["plain"], builds["off"]
    ok = plain["table"].equals(off["table"])
    assert ok, "the flag-off table differs from the default"
    ok = PARENT not in plain["table"].columns
    assert ok, "the default table has the parent column"
    ok = sha256_file(plain["table_path"]) == sha256_file(off["table_path"])
    assert ok, "the flag-off parquet differs from the default byte for byte"
    ok = plain["receipt"] == off["receipt"]
    assert ok, "the flag-off receipt differs from the default"
    ok = UK_FIRM_SPLIT_RECORD_KEY not in plain["receipt"]
    assert ok, "the default receipt has the H1 record"
    ok = UK_FIRM_SPLIT_FLAG not in plain["receipt"]["config"]
    assert ok, "the default receipt has config.split_large_records"


def test_the_default_never_enters_the_new_code_and_equals_flag_off(off_builds) -> None:
    _value_free("the flag-off check", _check_default, off_builds)


def _check_round_trip(builds: _Opaque) -> None:
    """P8's means: the table read back from a parquet in memory equals the
    table read back from the written file, so every receipt record that reads
    the parquet sees what the base saw."""

    plain = builds["plain"]
    from_file = pd.read_parquet(plain["table_path"], engine="pyarrow")
    in_memory = firm_build._parquet_round_trip(plain["table"])
    ok = from_file.equals(in_memory)
    assert ok, "the in-memory read-back differs from the file's"
    ok = list(from_file.dtypes) == list(in_memory.dtypes)
    assert ok, "the in-memory read-back changes a column type"


def test_the_receipts_parquet_reads_see_the_same_table(off_builds) -> None:
    _value_free("the round-trip check", _check_round_trip, off_builds)


def test_the_cli_flag_reaches_the_build(monkeypatch) -> None:
    tool = _tool("build_uk_firms")
    seen: list[dict] = []

    class _CalledError(Exception):
        pass

    def fake_build(**kwargs):
        seen.append(kwargs)
        raise _CalledError

    monkeypatch.setattr(tool, "_rules", lambda args: _Paper())
    monkeypatch.setattr(tool, "build_uk_firm_dataset", fake_build)
    base = [
        "--processed-dir",
        str(FIXTURES / "firm_2024_25"),
        "--attributes-dir",
        str(FIXTURES / "firm_attributes_2025"),
        "--out-dir",
        "unused",
        "--rules",
        "policyengine-uk",
    ]
    for argv, flag in ((base, False), ([*base, "--split-large-records"], True)):
        with pytest.raises(_CalledError):
            tool.main(argv)
        ok = seen[-1][UK_FIRM_SPLIT_FLAG] is flag
        assert ok, "--split-large-records did not reach the build"
    defaults = _defaults()
    ok = all(
        seen[-1][name] is defaults[name]
        for name in UK_FIRM_SPLIT_REFUSED_ARGUMENTS
        if name in seen[-1]
    )
    assert ok, "the CLI sets a refused argument by default"


# --- the tool: stage 0 on made-up saved rows ----------------------------------------------


def _made_up_receipt(table: pd.DataFrame, seed: int) -> dict:
    return {
        "seed": seed,
        "config": {"seed": seed, "headcount_turnover_pairing": True},
        "output": {
            "file": "uk_firms.parquet",
            "sha256": "x",
            "rows": len(table),
            "columns": list(table.columns),
            "weighted_firms": float(table["firm_weight"].sum()),
            "weighted_paybill_gbp": 1.0,
        },
        "target_diagnostics": [{"a": 1}],
        "calibration": {"initial_loss": 1.0, "final_loss": 0.5},
        "validation": {"overall": 0.1},
        "uk_firm_profit_net_of_rd_credit": {"x": 2},
    }


def _saved_base(root: Path) -> dict[int, tuple[str, str]]:
    """Made-up T10p-3 ``step`` folders for the three seeds, and their pins."""

    pins = {}
    for seed in TOOL.SEEDS:
        folder = root / f"seed{seed}" / "step"
        folder.mkdir(parents=True)
        table = _table()
        table.to_parquet(folder / "uk_firms.parquet", index=False)
        (folder / "uk_firms.receipt.json").write_text(
            json.dumps(_made_up_receipt(table, seed))
        )
        pins[seed] = (
            sha256_file(folder / "uk_firms.parquet"),
            sha256_file(folder / "uk_firms.receipt.json"),
        )
    return pins


def _workbook(path: Path) -> str:
    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = TOOL.BPE_TABLE
    rows = [
        ["Table 6 (UK divisions): made up"],
        ["Employee size band", "Business number"],
        ["All Industries", None],
        ["250 to 499", 9],
        ["10 Manufacture of food products", None],
        ["10 to 19", 50],
        ["50 to 99", 7],
        ["250 to 499", 3],
        ["500 or more", 1],
        ["47 Retail trade", None],
        ["20 to 49", 11],
        ["250 to 499", 2],
        ["500 or more", 2],
        ["99 Activities of extraterritorial bodies", None],
        ["250 to 499", 1],
        ["500 or more", 0],
        ["01 Crop and animal production", None],
        ["250 to 499", "c"],
        ["500 or more", 0],
    ]
    for row in rows:
        sheet.append(row)
    book.save(path)
    return sha256_file(path)


STATE = {
    "commit": "0" * 40,
    "blobs": {path: "b" for path in TOOL.PINNED_BLOBS},
    "clean": True,
    "changed or untracked paths": 0,
    "files changed since base": sorted(TOOL.SEALED_FILES),
}


def _run_stage0(root: Path):
    pins = _saved_base(root / "t10p3")
    notes = root / "notes"
    notes.mkdir()
    workbook = root / "bpe.xlsx"
    sha = _workbook(workbook)
    code = TOOL.run_stage0(
        root / "t10p3",
        root / "stage0",
        notes,
        workbook,
        pins=pins,
        bpe_sha256=sha,
        state=STATE,
    )
    return code, pins, notes, workbook, sha


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        return {str(k) for k in value} | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def test_stage0_runs_the_build_rule_and_seals_once(tmp_path) -> None:
    code, pins, notes, workbook, sha = _run_stage0(tmp_path)
    ok = code == 0
    assert ok, "stage 0 on made-up rows did not pass"
    expected = json.loads((tmp_path / "stage0" / "expected.json").read_text())
    ok = expected["outcome"] == {"stage 0": "passes"}
    assert ok, "the outcome is not passes"
    split, record = split_uk_firm_large_records(_table())
    for seed in TOOL.SEEDS:
        rows = pd.read_parquet(tmp_path / "stage0" / f"seed{seed}.parquet")
        ok = rows.equals(split)
        assert ok, "the sealed rows are not the build rule's split"
        ok = expected["seeds"][str(seed)]["record"] == json.loads(json.dumps(record))
        assert ok, "the sealed record is not the rule's"
    ok = (notes / TOOL.NOTES_EXPECTED).read_bytes() == (
        tmp_path / "stage0" / "expected.json"
    ).read_bytes()
    assert ok, "the notes copy differs"
    ok = expected["labels"] == list(UK_FIRM_SPLIT_LABELS)
    assert ok, "the labels are not carried"
    ok = not any("region" in k for k in _keys(expected))
    assert ok, "stage 0 has a key by region"
    note = (tmp_path / "stage0" / "stage0.md").read_text()
    ok = "firm_region" not in note and "LONDON" not in note and "SCOTLAND" not in note
    assert ok, "the note prints a region"
    divisions = expected["seeds"]["42"]["divisions"]
    ok = divisions["bpe_250_plus_but_no_record_before"] == [99]
    assert ok, "the empty BPE divisions are not found"
    ok = divisions["unchanged_by_h1"] is True
    assert ok, "the empty divisions changed"
    try:
        TOOL.run_stage0(
            tmp_path / "t10p3",
            tmp_path / "stage0b",
            notes,
            workbook,
            pins=pins,
            bpe_sha256=sha,
            state=STATE,
        )
    except TOOL.StopError:
        refused = True
    else:
        refused = False
    assert refused, "a second stage 0 was not refused"


def test_the_bpe_table6_reader(tmp_path) -> None:
    path = tmp_path / "bpe.xlsx"
    sha = _workbook(path)
    got = TOOL.read_bpe_table6(path, sha)
    ok = got == {10: 4, 47: 4, 99: 1, 1: None}
    assert ok, "Table 6 is not read as 250 to 499 plus 500 or more per division"
    try:
        TOOL.read_bpe_table6(path, "0" * 64)
    except TOOL.StopError:
        refused = True
    else:
        refused = False
    assert refused, "an unpinned workbook was read"


@pytest.mark.parametrize("case", ["pins", "dirty", "notes", "imported"])
def test_a_stage0_refusal_writes_nothing(tmp_path, monkeypatch, case) -> None:
    pins = _saved_base(tmp_path / "t10p3")
    notes = tmp_path / "notes"
    notes.mkdir()
    state = dict(STATE)
    if case == "pins":
        pins = {**pins, 43: ("0" * 64, pins[43][1])}
    if case == "dirty":
        state["clean"] = False
    if case == "notes":
        notes = tmp_path / "missing"
    if case == "imported":
        monkeypatch.setattr(TOOL, "imported_here", lambda: False)
    try:
        TOOL.run_stage0(
            tmp_path / "t10p3", tmp_path / "stage0", notes, None, pins=pins, state=state
        )
    except TOOL.StopError:
        refused = True
    else:
        refused = False
    assert refused, "stage 0 was not refused"
    ok = not (tmp_path / "stage0").exists() and not any(
        p.name.startswith(TOOL.STEM) for p in (tmp_path / "notes").iterdir()
    )
    assert ok, "a refusal wrote something"


def test_a_rule_stop_is_written_and_sealed(tmp_path, monkeypatch) -> None:
    def stop(table):
        raise UKFirmSplitStopError("made-up stop")

    monkeypatch.setattr(TOOL, "split_uk_firm_large_records", stop)
    code, *_ = _run_stage0(tmp_path)
    expected = json.loads((tmp_path / "stage0" / "expected.json").read_text())
    ok = code == 2 and expected["outcome"]["stage 0"] == "STOP"
    assert ok, "a rule stop was not written as a STOP"


# --- the tool: builds and the check on made-up builds --------------------------------------


def _sealed(tmp_path: Path):
    code, pins, *_ = _run_stage0(tmp_path)
    ok = code == 0
    assert ok, "stage 0 on made-up rows did not pass"
    stage0 = tmp_path / "stage0"
    return pins, stage0, sha256_file(stage0 / "expected.json")


def _write_build(folder: Path, table: pd.DataFrame, receipt: dict) -> None:
    folder.mkdir(parents=True)
    table.to_parquet(folder / "uk_firms.parquet", index=False)
    receipt = json.loads(json.dumps(receipt))
    receipt["output"]["sha256"] = sha256_file(folder / "uk_firms.parquet")
    (folder / "uk_firms.receipt.json").write_text(json.dumps(receipt))


def _made_up_builds(tmp_path: Path, pins) -> Path:
    """H1 builds as the hook makes them, and the two P6 builds as copies of
    the pinned files (the check takes their pins as arguments)."""

    builds = tmp_path / "builds"
    for seed in TOOL.SEEDS:
        base_folder = tmp_path / "t10p3" / f"seed{seed}" / "step"
        base = pd.read_parquet(base_folder / "uk_firms.parquet")
        receipt = json.loads((base_folder / "uk_firms.receipt.json").read_text())
        split, record = split_uk_firm_large_records(base)
        receipt["config"][UK_FIRM_SPLIT_FLAG] = True
        receipt[UK_FIRM_SPLIT_RECORD_KEY] = record
        receipt["output"].update(
            rows=len(split),
            columns=list(split.columns),
            weighted_firms=float(split["firm_weight"].sum()),
        )
        _write_build(builds / f"seed{seed}", split, receipt)
    base_folder = tmp_path / "t10p3" / "seed42" / "step"
    for variant in ("off-h1", "off-both"):
        folder = TOOL.build_folder(builds, 42, variant)
        folder.mkdir(parents=True)
        for name in ("uk_firms.parquet", "uk_firms.receipt.json"):
            (folder / name).write_bytes((base_folder / name).read_bytes())
    return builds


def _check_args(tmp_path: Path, stage0: Path, sha: str, builds: Path, **extra):
    import argparse

    return argparse.Namespace(
        stage0_dir=stage0,
        sealed_sha256=sha,
        builds_dir=builds,
        t10p3_builds=tmp_path / "t10p3",
        out_dir=tmp_path / "report",
        stage="microcosm",
        seeds=list(TOOL.SEEDS),
        peuk_dir=None,
        **extra,
    )


def _run_check(tmp_path, args, pins) -> tuple[int, dict]:
    code = TOOL.run_check(args, pins=pins, t5ph_pin=pins[42], state=STATE)
    result = json.loads(
        (tmp_path / "report" / f"{TOOL.STEM}-build-check-{args.stage}.json").read_text()
    )
    return code, result


def test_the_check_holds_on_made_up_builds(tmp_path) -> None:
    pins, stage0, sha = _sealed(tmp_path)
    builds = _made_up_builds(tmp_path, pins)
    code, result = _run_check(
        tmp_path, _check_args(tmp_path, stage0, sha, builds), pins
    )
    ok = code == 0 and result["all_hold"] is True
    assert ok, "the check does not hold on made-up builds made by the rule"
    seed = result["seeds"]["42"]
    ok = all(seed[n]["holds"] for n in (*TOOL.JUDGED_P, *TOOL.JUDGED_LINES))
    assert ok, "a P condition or line misses on made-up builds"
    ok = seed["report_only_record_equals_stage0"] is True
    assert ok, "the build's record differs from stage 0's"


@pytest.mark.parametrize("tamper", ["clone value", "weight", "receipt", "config"])
def test_the_check_catches_a_change(tmp_path, tamper) -> None:
    pins, stage0, sha = _sealed(tmp_path)
    builds = _made_up_builds(tmp_path, pins)
    folder = builds / "seed43"
    table = pd.read_parquet(folder / "uk_firms.parquet")
    receipt = json.loads((folder / "uk_firms.receipt.json").read_text())
    n = len(_table())
    if tamper == "clone value":
        table.loc[n, "firm_turnover"] += 1.0
    if tamper == "weight":
        table.loc[n, "firm_weight"] *= 1.01
    if tamper == "receipt":
        receipt["uk_firm_profit_net_of_rd_credit"] = {"x": 3}
    if tamper == "config":
        receipt["config"]["vat_mix"] = True
    for name in ("uk_firms.parquet", "uk_firms.receipt.json"):
        (folder / name).unlink()
    folder.rmdir()
    _write_build(folder, table, receipt)
    code, result = _run_check(
        tmp_path, _check_args(tmp_path, stage0, sha, builds), pins
    )
    ok = code == 2 and result["all_hold"] is False
    assert ok, "the check did not catch a change"


def test_p6_judges_the_two_flag_off_builds(tmp_path) -> None:
    pins, stage0, sha = _sealed(tmp_path)
    builds = _made_up_builds(tmp_path, pins)
    got = TOOL.p6(builds, pins[42], pins[42])
    ok = got["off-h1"]["holds"] is True and got["off-both"]["holds"] is True
    assert ok, "P6 misses on byte-equal builds"
    got = TOOL.p6(builds, pins[42], ("0" * 64, "0" * 64))
    ok = got["off-both"]["holds"] is False
    assert ok, "P6 holds against another pin"
    got = TOOL.p6(tmp_path / "none", pins[42], pins[42])
    ok = got["off-h1"]["holds"] is None and got["off-h1"]["waiting"] is True
    assert ok, "a missing P6 build is not reported as waiting"


def _peuk(tmp_path: Path, builds: Path, pins, *, tamper: bool = False) -> Path:
    """Made-up pe-uk outputs, as the runner must write them."""

    peuk = tmp_path / "peuk"
    rng = np.random.default_rng(0)
    for seed in TOOL.SEEDS:
        base = pd.read_parquet(
            tmp_path / "t10p3" / f"seed{seed}" / "step" / "uk_firms.parquet"
        )
        build = pd.read_parquet(builds / f"seed{seed}" / "uk_firms.parquet")
        values = {
            c: rng.uniform(0, 100, len(base)).astype(np.float32)
            for c in TOOL.FIRM_OUTPUTS
        }
        reference = pd.DataFrame({"firm_id": base["firm_id"], **values})
        pointed = TOOL.parents_of(build, base)
        out = pd.DataFrame(
            {"firm_id": build["firm_id"], **{c: v[pointed] for c, v in values.items()}}
        )
        if tamper:
            out.loc[len(base), "firm_tax"] += np.float32(1.0)
        folder = peuk / f"seed{seed}"
        folder.mkdir(parents=True)
        reference.to_parquet(folder / "reference.parquet")
        out.to_parquet(folder / "build.parquet")
        totals = {
            name: {
                c: float(np.dot(table["firm_weight"].astype(np.float32), frame[c]))
                for c in TOOL.FIRM_OUTPUTS
            }
            for name, table, frame in (
                ("reference", base, reference),
                ("build", build, out),
            )
        }
        for name in ("reference", "build"):
            (folder / f"{name}_totals.json").write_text(json.dumps(totals[name]))
        (folder / "reference_results.json").write_text(
            json.dumps({"baseline": {"a": 1.0}})
        )
        check = tmp_path / "t10p3" / f"seed{seed}" / "step" / "check"
        check.mkdir(exist_ok=True)
        (check / "results.json").write_text(json.dumps({"baseline": {"a": 1.0}}))
        side = {
            "policyengine_uk_commit": TOOL.PEUK_COMMIT_FULL,
            "peuk_tree": "/peuk",
            "period": 2024,
            "python": "3",
            "numpy": "2",
            "policyengine_core": "3",
            "interpreter": "/py",
            "session": "one-process",
        }
        meta = {
            "reference": {**side, "table_sha256": pins[seed][0]},
            "build": {
                **side,
                "table_sha256": sha256_file(
                    builds / f"seed{seed}" / "uk_firms.parquet"
                ),
            },
        }
        (folder / "meta.json").write_text(json.dumps(meta))
    return peuk


@pytest.mark.parametrize("tamper", [False, True])
def test_l4_maps_each_record_to_its_parent(tmp_path, tamper) -> None:
    pins, stage0, sha = _sealed(tmp_path)
    builds = _made_up_builds(tmp_path, pins)
    peuk = _peuk(tmp_path, builds, pins, tamper=tamper)
    args = _check_args(tmp_path, stage0, sha, builds)
    args.stage, args.peuk_dir = "full", peuk
    code, result = _run_check(tmp_path, args, pins)
    ok = result["seeds"]["42"]["P11 control"]["holds"] is True
    assert ok, "the control misses on equal baselines"
    ok = (code == 0) is (not tamper)
    assert ok, "L4 does not judge the per-record identity"


@pytest.mark.parametrize("field", ["session", "missing session"])
def test_l4_needs_one_session(tmp_path, field) -> None:
    pins, stage0, sha = _sealed(tmp_path)
    builds = _made_up_builds(tmp_path, pins)
    peuk = _peuk(tmp_path, builds, pins)
    path = peuk / "seed43" / "meta.json"
    meta = json.loads(path.read_text())
    if field == "session":
        meta["build"]["session"] = "another-process"
    else:
        del meta["reference"]["session"]
    path.write_text(json.dumps(meta))
    args = _check_args(tmp_path, stage0, sha, builds)
    args.stage, args.peuk_dir = "full", peuk
    try:
        TOOL.run_check(args, pins=pins, t5ph_pin=pins[42], state=STATE)
    except TOOL.StopError:
        stopped = True
    else:
        stopped = False
    assert stopped, "two pe-uk sides not in one session were judged"


def test_build_and_check_refuse_code_from_elsewhere(tmp_path, monkeypatch) -> None:
    import argparse

    pins, stage0, sha = _sealed(tmp_path)
    monkeypatch.setattr(TOOL, "imported_here", lambda: False)

    def fake(**kwargs):
        raise AssertionError("a build ran")

    for run in (
        lambda: TOOL.run_build(
            argparse.Namespace(
                stage0_dir=stage0,
                sealed_sha256=sha,
                builds_dir=tmp_path / "builds",
                seed=42,
                variant="h1",
            ),
            state=STATE,
            build=fake,
        ),
        lambda: TOOL.run_check(
            _check_args(tmp_path, stage0, sha, tmp_path / "builds"),
            pins=pins,
            t5ph_pin=pins[42],
            state=STATE,
        ),
    ):
        try:
            run()
        except TOOL.StopError:
            refused = True
        else:
            refused = False
        assert refused, "code imported from elsewhere was not refused"
    ok = not (tmp_path / "builds").exists() and not (tmp_path / "report").exists()
    assert ok, "a refusal wrote something"


def test_builds_need_the_sealed_stage0_and_one_folder_each(tmp_path) -> None:
    import argparse

    pins, stage0, sha = _sealed(tmp_path)
    calls: list[dict] = []

    def fake(**kwargs):
        calls.append(kwargs)
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True)
        (out / "uk_firms.parquet").write_text("t")
        (out / "uk_firms.receipt.json").write_text("r")

    expected = json.loads((stage0 / "expected.json").read_text())
    state = {**STATE, "commit": expected["commit"], "blobs": expected["blobs"]}
    builds = tmp_path / "builds"
    for seed, variant in ((42, "h1"), (43, "h1"), (42, "off-h1"), (42, "off-both")):
        args = argparse.Namespace(
            stage0_dir=stage0,
            sealed_sha256=sha,
            builds_dir=builds,
            seed=seed,
            variant=variant,
        )
        ok = TOOL.run_build(args, state=state, build=fake) == 0
        assert ok, "a build did not run"
    ok = [c.get(UK_FIRM_SPLIT_FLAG) for c in calls] == [True, True, None, None]
    assert ok, "the H1 flag is not on in the H1 builds only"
    ok = calls[2].get("headcount_turnover_pairing") is True and not calls[3].get(
        "headcount_turnover_pairing"
    )
    assert ok, "the two flag-off builds are not T10p-3's and T5-ph's recipes"
    provenance = json.loads((builds / "provenance.json").read_text())
    ok = len(provenance["builds"]) == 4
    assert ok, "provenance does not record every build"
    for change in (
        {"seed": 42, "variant": "h1"},
        {"seed": 43, "variant": "off-h1"},
        {"seed": 44, "variant": "h1", "sealed_sha256": "0" * 64},
    ):
        args = argparse.Namespace(
            **{
                "stage0_dir": stage0,
                "sealed_sha256": sha,
                "builds_dir": builds,
                **change,
            }
        )
        try:
            TOOL.run_build(args, state=state, build=fake)
        except TOOL.StopError:
            refused = True
        else:
            refused = False
        assert refused, "a build that must be refused ran"
    args = argparse.Namespace(
        stage0_dir=stage0, sealed_sha256=sha, builds_dir=builds, seed=44, variant="h1"
    )
    try:
        TOOL.run_build(args, state={**state, "commit": "1" * 40}, build=fake)
    except TOOL.StopError:
        refused = True
    else:
        refused = False
    assert refused, "a build at another commit ran"


def test_the_tool_pins() -> None:
    t10p3 = TOOL._t10p3_tool()
    ok = tuple(t10p3.REF_PINS[42]) == TOOL.T5PH_PINS_42
    assert ok, "P6's T5-ph pins are not T10p-3's"
    ok = (
        TOOL.FIRM_OUTPUTS == tuple(sorted(set(TOOL.FIRM_OUTPUTS)))
        and len(TOOL.FIRM_OUTPUTS) == 94
    )
    assert ok, "the pe-uk output list is not the 94 sorted outputs"
    ok = "region" not in " ".join(TOOL.CELL_COLUMNS[:3])
    assert ok, "the cells are misnamed"
