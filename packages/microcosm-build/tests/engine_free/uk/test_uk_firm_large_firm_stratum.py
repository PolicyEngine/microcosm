"""The opt-in UK firm large-firm stratum (re-baseline part 1), on made-up tables.

Every table the option reads here is written by the test
(``test_support.microcosm_build.uk_firm_stratum_tables``), at test size, at a
made-up spread. The repository's fixtures are read only by unit checks that
build nothing: the BPE 250+ fixture is the paper's table, and the BPE 2025
government means are the paper's. The paper-script differential is in
``test_uk_firm_large_firm_stratum_paper.py``.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from microcosm.build.uk_runtime.firm_build import (
    UK_FIRM_RECEIPT_FILE,
    build_uk_firm_dataset,
)
from microcosm.build.uk_runtime.firm_generation import (
    EMPLOYMENT_BANDS,
    HMRC_BAND_COLUMNS,
    UKFirmGenerationConfig,
    generate_uk_firm_population,
    read_uk_firm_source_data,
    uk_firm_target_values,
)
from microcosm.build.uk_runtime.firm_headcount import read_uk_firm_bpe_source
from microcosm.build.uk_runtime.firm_large_firm_stratum import (
    UK_FIRM_LARGE_FIRM_STRATUM_ID_START,
    UK_FIRM_LARGE_FIRM_STRATUM_RDEC_RATE,
    build_uk_firm_large_firm_stratum,
    hold_uk_firm_large_firm_stratum_public_staff,
    net_uk_firm_large_firm_stratum_rd_credit,
    read_uk_firm_bpe_large_source,
    uk_firm_large_firm_government_band_means,
    uk_firm_large_firm_stratum_final_stop,
    uk_firm_large_firm_stratum_input_checks,
    uk_firm_large_firm_stratum_leftover_values,
    uk_firm_large_firm_stratum_rest_ons_turnover,
    uk_firm_large_firm_stratum_stops,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_table import (
    UK_FIRM_EXPORT_GROUPS,
    UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN,
    uk_firm_table_columns,
    uk_firm_table_export_contract,
    validate_uk_firm_table,
)
from test_support.microcosm_build.uk_firm_stratum_tables import (
    LARGE_BODIES,
    PAPER_GOVERNMENT_BAND_MEANS,
    made_up_stratum_inputs,
    write_made_up_build_inputs,
)
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
#: The paper's BPE 250+ table (``paper/bpe_large.csv``), as sealed.
PAPER_BPE_LARGE_SHA256 = (
    "681d77892e2306f9f17f5903f9bc775832534757897e99a69dfb0b3b8af15b2a"
)
#: A made-up spread: the rule's own value is still open.
SPREAD = 0.85
GBP_CAP = 50_000_000.0


class _StandardRateDouble:
    """Test-only rules double, 0.20 x (turnover - inputs); not UK VAT law."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(np.float64)
                - firms["firm_input_costs"].to_numpy(np.float64)
            ),
            provenance={"rules": "standard-rate test double"},
        )


def _config(seed: int, rules=None) -> UKFirmGenerationConfig:
    return UKFirmGenerationConfig.fast(
        seed=seed, n_iterations=20, firm_rules=rules or _StandardRateDouble()
    ).with_vintage("2024-25")


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return write_made_up_build_inputs(tmp_path_factory.mktemp("tables") / "repo")


@pytest.fixture(scope="module")
def inputs(paths):
    return made_up_stratum_inputs(paths)


@pytest.fixture(scope="module")
def stratum(inputs):
    return build_uk_firm_large_firm_stratum(inputs, spread=SPREAD)


@pytest.fixture(scope="module")
def generated(paths, stratum):
    data = read_uk_firm_source_data(paths["processed"])
    return {
        seed: generate_uk_firm_population(
            data, _config(seed), large_firm_stratum=stratum
        )
        for seed in (1, 2)
    }


def _build(
    paths: dict[str, Path],
    output: Path,
    *,
    on: bool,
    seed: int = 42,
    rd: bool = False,
):
    rules = _StandardRateDouble()
    options = (
        {
            "large_firm_stratum": True,
            "large_firm_stratum_dir": paths["stratum"],
            "large_firm_stratum_spread": SPREAD,
        }
        if on
        else {}
    )
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        built = build_uk_firm_dataset(
            processed_dir=paths["processed"],
            attributes_dir=paths["attributes"],
            output_dir=output,
            rules=rules,
            config=_config(seed, rules),
            paybill_dir=paths["paybill"],
            employment_allowance=True,
            public_sector_dir=paths["public_sector"],
            profit_dir=paths["profit"],
            bpe_dir=paths["bpe"],
            sut_industry_dir=paths["sut"],
            sut_input_ratio=True,
            legal_status_counts=True,
            public_headcount_by_industry_dir=paths["public_industry"],
            bpe_mid_headcount=True,
            out_of_frame_no_employees=True,
            rd_tax_credits_dir=FIXTURES / "firm_rd_tax_credits_2024_25" if rd else None,
            **options,
        )
    built["stderr"] = stderr.getvalue()
    return built


@pytest.fixture(scope="module")
def builds(paths, tmp_path_factory):
    return {
        "on": _build(paths, tmp_path_factory.mktemp("on") / "out", on=True),
        "off": _build(paths, tmp_path_factory.mktemp("off") / "out", on=False),
    }


def _stratum_rows(frame: pd.DataFrame) -> pd.Series:
    return frame["firm_id"].to_numpy(np.int64) > UK_FIRM_LARGE_FIRM_STRATUM_ID_START


# The source fixture and the published means (unit checks, no build).


def test_the_bpe_large_fixture_is_the_paper_table() -> None:
    directory = FIXTURES / "firm_bpe_large_2025"
    payload = (directory / "bpe_large_bands.csv").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == PAPER_BPE_LARGE_SHA256
    provenance = json.loads(
        (directory / "firm_bpe_large_2025.provenance.json").read_text()
    )
    entry = provenance["files"]["bpe_large_bands.csv"]
    assert entry["sha256"] == PAPER_BPE_LARGE_SHA256
    assert entry["rows"] == 216
    source = read_uk_firm_bpe_large_source(directory)
    assert source.sha256 == PAPER_BPE_LARGE_SHA256
    assert len(source.frame) == 216
    assert set(source.frame["table"]) == {"2", "5", "6"}


def test_bpe_2025_government_means_are_the_paper_means() -> None:
    means = uk_firm_large_firm_government_band_means(
        read_uk_firm_bpe_source(FIXTURES / "firm_bpe_2025").size_bands
    )
    assert means == PAPER_GOVERNMENT_BAND_MEANS


# The stratum on made-up tables.


def test_table_12_counts_at_250_plus_are_exact(stratum) -> None:
    counts = stratum.rows.groupby(["industry_group", "ons_legal_status"]).size()
    expected = {
        (g, s + 1): n for g, row in LARGE_BODIES.items() for s, n in enumerate(row) if n
    }
    assert counts.to_dict() == expected


def test_exactly_1970_private_bodies_have_1000_staff_or_more(stratum) -> None:
    private = stratum.rows[stratum.rows["kind"] == "P"]
    top = private[private["staff"] >= 1000]
    assert len(top) == 1970
    # A cell's 1,000+ bodies average at least 1,250 staff.
    assert top.groupby(["industry_group", "division"])["staff"].mean().min() >= 1250
    assert stratum.record["top_band_private_bodies"] == 1970


def test_the_stratum_repeats_and_takes_no_seed(inputs, stratum) -> None:
    np.random.seed(12345)
    torch.manual_seed(12345)
    again = build_uk_firm_large_firm_stratum(inputs, spread=SPREAD)
    pd.testing.assert_frame_equal(again.rows, stratum.rows)
    pd.testing.assert_frame_equal(again.ons_take, stratum.ons_take)
    assert dict(again.registration_share) == dict(stratum.registration_share)


def test_every_stratum_record_has_250_staff_or_more(stratum) -> None:
    rows = stratum.rows
    assert (rows["staff"] >= 250).all()
    assert (rows["vat_base_k"] <= 50_000.0).all()
    assert (rows["vat_base_k"] <= rows["turnover_k"]).all()


def test_the_stops_and_input_checks_pass_on_the_made_up_tables(inputs, stratum):
    stops = uk_firm_large_firm_stratum_stops(stratum, inputs)
    assert stops == {
        "negative_ons_cells": [],
        "divisions_over_hmrc_traders": {},
        "groups_over_ons_50m_count": {},
    }
    checks = uk_firm_large_firm_stratum_input_checks(stratum, inputs)
    assert checks["table12_exact"] is True
    assert checks["private_top_band_bodies"] == 1970


def test_a_negative_ons_cell_stops(inputs, stratum) -> None:
    turnover = inputs.ons_turnover.copy()
    turnover.loc[turnover["SIC Code"] == "10", "5000+"] = "0"
    broken = type(inputs)(**{**inputs.__dict__, "ons_turnover": turnover})
    with pytest.raises(ValueError, match="negative"):
        uk_firm_large_firm_stratum_stops(stratum, broken)


def test_a_missing_table_12_body_fails_the_input_checks(inputs, stratum) -> None:
    short = type(stratum)(**{**stratum.__dict__, "rows": stratum.rows.iloc[1:]})
    with pytest.raises(ValueError, match="input checks"):
        uk_firm_large_firm_stratum_input_checks(short, inputs)


def test_the_rest_draws_from_ons_cells_less_the_stratum(paths, stratum) -> None:
    ons = read_uk_firm_source_data(paths["processed"]).ons_turnover
    rest = uk_firm_large_firm_stratum_rest_ons_turnover(ons, stratum.ons_take)
    bands = list(stratum.ons_take.columns)
    divisions = pd.to_numeric(ons["SIC Code"], errors="coerce")
    for band in bands:
        taken = stratum.ons_take[band].reindex(divisions.dropna().astype(int))
        np.testing.assert_array_equal(
            rest.loc[divisions.notna(), band].to_numpy(),
            ons.loc[divisions.notna(), band].to_numpy() - taken.fillna(0).to_numpy(),
        )
    total = divisions.isna()
    assert float(rest.loc[total, "Total"].iloc[0]) == float(
        ons.loc[total, "Total"].iloc[0]
    ) - len(stratum.rows)


def test_a_non_positive_leftover_target_stops() -> None:
    full = {"ons_firm_population": {"total": 10.0}}
    with pytest.raises(ValueError, match="zero or negative"):
        uk_firm_large_firm_stratum_leftover_values(
            full, {"ons_firm_population": {"total": 10.0}}
        )
    with pytest.raises(ValueError, match="lacks"):
        uk_firm_large_firm_stratum_leftover_values(full, {"other": {"x": 1.0}})


# Generation: the rest, the two target sets, ids.


def test_no_leftover_target_is_negative(generated, paths, stratum) -> None:
    result = generated[1]
    table = result.large_firm_stratum["leftover_targets"]
    assert (table.loc[table["in_solve"], "leftover"] > 0).all()
    # The 250+ employment target leaves the solve; every other stays.
    out = table[~table["in_solve"]]
    assert out[["family", "cell"]].values.tolist() == [
        ["ons_firm_employment", EMPLOYMENT_BANDS[-1]]
    ]
    full = uk_firm_target_values(
        _config(1), read_uk_firm_source_data(paths["processed"])
    )
    ons_total = table[table["family"] == "ons_firm_population"].iloc[0]
    assert ons_total["leftover"] == full["ons_firm_population"]["total"] - len(
        stratum.rows
    )
    bands = table[table["family"] == "hmrc_vat_population"]
    assert bands["cell"].tolist() == list(HMRC_BAND_COLUMNS)
    np.testing.assert_allclose(
        bands["published"] - bands["stratum"], bands["leftover"], rtol=0, atol=0
    )
    assert bands["stratum"].sum() == stratum.rows["registered"].sum()


def test_the_rest_holds_no_record_at_250_plus(generated) -> None:
    firms = generated[1].firms
    rest = firms[~_stratum_rows(firms)]
    assert (rest["employment"] < 250).all()
    assert (rest["firm_turnover_outside_vat_base"] == 0.0).all()


def test_stratum_ids_are_unique_integers(generated, stratum) -> None:
    firms = generated[1].firms
    assert firms["firm_id"].is_unique
    assert firms["source_firm_id"].is_unique
    rows = firms[_stratum_rows(firms)]
    n = len(stratum.rows)
    np.testing.assert_array_equal(
        rows["firm_id"].to_numpy(),
        UK_FIRM_LARGE_FIRM_STRATUM_ID_START + np.arange(1, n + 1),
    )
    assert rows["firm_id"].dtype == np.int64
    assert rows["source_firm_key"].iloc[0] == (
        f"2024-25:large_firm_stratum:{UK_FIRM_LARGE_FIRM_STRATUM_ID_START + 1}"
    )


def test_the_stratum_is_the_same_for_every_seed(generated, stratum) -> None:
    columns = [
        "firm_id",
        "sic_code",
        "annual_turnover_k",
        "annual_input_k",
        "employment",
        "firm_weight",
        "base_weight",
        "in_frame",
        "vat_registered",
        "vat_liability_k",
        "firm_turnover_outside_vat_base",
    ]
    first, second = (generated[s].firms for s in (1, 2))
    a = first.loc[_stratum_rows(first), columns].reset_index(drop=True)
    b = second.loc[_stratum_rows(second), columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert (a["firm_weight"] == 1.0).all()
    np.testing.assert_array_equal(
        a["vat_registered"].to_numpy(), stratum.rows["registered"].to_numpy()
    )
    # The rest differs by seed.
    assert not first.loc[~_stratum_rows(first), "firm_weight"].equals(
        second.loc[~_stratum_rows(second), "firm_weight"]
    )


def test_full_targets_score_stratum_plus_rest(generated, paths) -> None:
    result = generated[1]
    diagnostics = result.target_diagnostics.set_index("target_name")
    name = f"ons_firm_employment/{EMPLOYMENT_BANDS[-1]}"
    full = uk_firm_target_values(
        _config(1), read_uk_firm_source_data(paths["processed"])
    )
    assert diagnostics.loc[name, "target"] == pytest.approx(
        full["ons_firm_employment"][EMPLOYMENT_BANDS[-1]]
    )
    weights = result.firms["firm_weight"].to_numpy(np.float64)
    in_frame = result.firms["in_frame"].to_numpy(bool)
    large = result.firms["employment"].to_numpy() >= 250
    assert diagnostics.loc[name, "estimate"] == pytest.approx(
        weights[in_frame & large].sum(), rel=1e-6
    )
    leftover = result.large_firm_stratum["leftover_target_diagnostics"]
    assert name not in set(leftover["target_name"])


def test_the_option_off_generation_is_unchanged(paths) -> None:
    data = read_uk_firm_source_data(paths["processed"])
    default = generate_uk_firm_population(data, _config(3))
    explicit = generate_uk_firm_population(data, _config(3), large_firm_stratum=None)
    pd.testing.assert_frame_equal(default.firms, explicit.firms)
    assert UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN not in default.firms.columns
    assert default.large_firm_stratum is None
    assert (default.firms["firm_id"] < UK_FIRM_LARGE_FIRM_STRATUM_ID_START).all()


def test_generation_refuses_the_other_large_firm_options(paths, stratum) -> None:
    data = read_uk_firm_source_data(paths["processed"])
    for options in (
        {"large_employment_mean": 1000.0},
        {"calibrate_vat_liability_sector": True},
    ):
        config = UKFirmGenerationConfig.fast(
            seed=1, firm_rules=_StandardRateDouble(), **options
        ).with_vintage("2024-25")
        with pytest.raises(ValueError, match="refused"):
            generate_uk_firm_population(data, config, large_firm_stratum=stratum)


# The 250/249 hold and the final stop, on a small frame.


def _hold_frame() -> tuple[pd.DataFrame, np.ndarray, dict]:
    ids = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    stratum_ids = np.array([5, 6], dtype=np.int64)
    firms = pd.DataFrame(
        {
            "firm_id": ids,
            "sic_code": [84, 85, 10, 84, 84, 86],
            "ons_legal_status": [5, 6, 1, 5, 5, 6],
            "employment": [260.0, 100.0, 300.0, 10.0, 240.0, 900.0],
            "firm_weight": [2.0, 3.0, 1.0, 4.0, 1.0, 1.0],
        }
    )
    t4a = {
        "statuses_detail": {
            "5": {"target": 800.0, "weighted_headcount": 0.0, "pin_residual": 0.0},
            "6": {"target": 1200.0, "weighted_headcount": 0.0, "pin_residual": 0.0},
        },
        "classes": {
            c: {"target": 500.0, "weighted_headcount": 0.0, "residual": 0.0}
            for c in ("O", "P", "Q", "other")
        },
        "cells": {
            "5/O": {"rows": 3, "g": 1.02},
            "6/P": {"rows": 1, "g": 0.97},
            "6/Q": {"rows": 1, "g": 1.0},
            "5/other": {"rows": 0, "g": 0.0},
        },
    }
    return firms, stratum_ids, t4a


def test_the_hold_moves_bodies_back_across_250() -> None:
    firms, stratum_ids, t4a = _hold_frame()
    held, record, hold = hold_uk_firm_large_firm_stratum_public_staff(
        firms, stratum_ids, t4a
    )
    # Row 1 (not stratum, 260 at weight 2) goes to 249; row 5 (stratum, 240)
    # to 250; the private row and the rest keep their staff.
    assert held["employment"].tolist() == [249.0, 100.0, 300.0, 10.0, 250.0, 900.0]
    assert hold["jobs_moved"] == pytest.approx(2 * 11 + 10)
    assert hold["jobs_moved_down"] == pytest.approx(22)
    assert hold["jobs_moved_up"] == pytest.approx(10)
    assert hold["class_factors"] == {"5/O": 1.02, "6/P": 0.97, "6/Q": 1.0}
    pd.testing.assert_series_equal(held["firm_weight"], firms["firm_weight"])
    pd.testing.assert_series_equal(held["ons_legal_status"], firms["ons_legal_status"])
    # T4a's residuals are recomputed after the hold; the old ones are kept.
    five = 2 * 249 + 4 * 10 + 250
    assert record["statuses_detail"]["5"]["weighted_headcount"] == five
    assert record["statuses_detail"]["5"]["pin_residual"] == five - 800
    assert record["statuses_detail"]["5"]["before_hold"]["pin_residual"] == 0.0
    o = 2 * 249 + 4 * 10 + 250
    assert record["classes"]["O"]["residual"] == o - 500
    assert record["classes"]["P"]["weighted_headcount"] == 3 * 100
    assert record["classes"]["Q"]["weighted_headcount"] == 900
    assert t4a["classes"]["O"]["residual"] == 0.0  # the input record is not changed


def test_the_hold_stops_on_jobs_moved() -> None:
    firms, stratum_ids, t4a = _hold_frame()
    firms.loc[0, "firm_weight"] = 600.0  # 600 x 11 jobs
    with pytest.raises(ValueError, match="moves 6610 jobs"):
        hold_uk_firm_large_firm_stratum_public_staff(firms, stratum_ids, t4a)


def test_the_hold_stops_on_a_class_factor_outside_its_bounds() -> None:
    firms, stratum_ids, t4a = _hold_frame()
    t4a["cells"]["6/P"]["g"] = 0.89
    with pytest.raises(ValueError, match="class factors outside") as stop:
        hold_uk_firm_large_firm_stratum_public_staff(firms, stratum_ids, t4a)
    # A stop still reports every figure: the jobs moved and each cell's factor.
    message = str(stop.value)
    assert "Jobs moved 32 (up 10 on 1 rows, down 22 on 1 rows)" in message
    assert all(
        f"{key} " in message for key, cell in t4a["cells"].items() if cell["rows"]
    )
    t4a["cells"]["6/P"]["g"] = 1.1
    hold_uk_firm_large_firm_stratum_public_staff(firms, stratum_ids, t4a)


def test_the_final_stop(generated, stratum) -> None:
    firms = generated[1].firms.assign(
        ons_legal_status=0,
    )
    ids = UK_FIRM_LARGE_FIRM_STRATUM_ID_START + np.arange(1, len(stratum.rows) + 1)
    status = firms["ons_legal_status"].to_numpy().copy()
    status[_stratum_rows(firms)] = stratum.rows["ons_legal_status"].to_numpy()
    firms["ons_legal_status"] = status
    checks = uk_firm_large_firm_stratum_final_stop(firms, stratum, ids)
    assert all(checks.values())
    last = firms.index[-1]
    for column, value, failed in (
        ("firm_weight", 2.0, "weight_one"),
        ("ons_legal_status", 3 - firms.loc[last, "ons_legal_status"] % 2, "status"),
        ("employment", 249.0, "staff_band_250_plus"),
    ):
        broken = firms.copy()
        broken.loc[last, column] = value
        with pytest.raises(ValueError, match=failed):
            uk_firm_large_firm_stratum_final_stop(broken, stratum, ids)
    private = firms.index[_stratum_rows(firms)][
        (stratum.rows["kind"] == "P").to_numpy()
    ][0]
    broken = firms.copy()
    broken.loc[private, "employment"] += 1
    with pytest.raises(ValueError, match="non_public_staff_kept"):
        uk_firm_large_firm_stratum_final_stop(broken, stratum, ids)
    broken = firms.copy()
    broken.loc[firms.index[0], "employment"] = 250.0
    with pytest.raises(ValueError, match="other_rows_under_250"):
        uk_firm_large_firm_stratum_final_stop(broken, stratum, ids)


# The export column.


def test_the_export_group_and_contract_carry_the_column() -> None:
    group = UK_FIRM_EXPORT_GROUPS[-1]
    assert group.name == "firm_turnover_outside_vat_base"
    assert group.source_columns == (UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN,)
    assert group.microcosm_columns == (UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN,)
    assert group.policyengine_uk_columns == ()
    assert group.requires == ("attributes",)
    contract = uk_firm_table_export_contract()
    assert UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN in contract.optional
    assert UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN not in contract.required
    columns = uk_firm_table_columns(("attributes", group.name))
    assert columns[-1] == UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN
    assert UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN not in uk_firm_table_columns(
        ("attributes",)
    )


def test_the_export_validator_checks_the_column(builds) -> None:
    table = builds["on"]["table"]
    validate_uk_firm_table(table)
    column = UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN
    for bad, message in (
        (table[column].astype(np.float32), "float64"),
        (table[column].where(table.index != 0, -1.0), "non-negative"),
        (table[column].where(table.index != 0, np.inf), "finite"),
    ):
        broken = table.copy()
        broken[column] = bad
        with pytest.raises(ValueError, match=message):
            validate_uk_firm_table(broken)


# The build, on made-up inputs, with the option on and off.


def test_the_option_off_build_has_no_stratum_trace(builds) -> None:
    off = builds["off"]
    assert UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN not in off["table"].columns
    assert "uk_firm_large_firm_stratum" not in off["receipt"]
    assert "large_firm_stratum" not in off["receipt"]["config"]
    assert "bpe_large" not in off["receipt"]["inputs"]
    assert "large-firm stratum" not in off["stderr"]
    assert (off["table"]["firm_id"] < UK_FIRM_LARGE_FIRM_STRATUM_ID_START).all()
    assert off["receipt"]["data_years"] == builds["on"]["receipt"]["data_years"]


def test_the_option_on_build_keeps_the_stratum_in_place(builds, stratum) -> None:
    table = builds["on"]["table"]
    rows = table[_stratum_rows(table)].reset_index(drop=True)
    assert len(rows) == len(stratum.rows)
    assert (rows["firm_weight"] == 1.0).all()
    np.testing.assert_array_equal(
        rows["ons_legal_status"].to_numpy(),
        stratum.rows["ons_legal_status"].to_numpy(),
    )
    assert (rows["ons_employment"] >= 250).all()
    rest = table[~_stratum_rows(table)]
    assert (rest["ons_employment"] < 250).all()
    assert rows["ons_region_code"].notna().all()
    # firm_turnover is the VAT base (at most 50 million pounds); the rest of
    # full turnover is the new column.
    assert (rows["firm_turnover"] <= GBP_CAP).all()
    np.testing.assert_allclose(
        rows["firm_turnover"] + rows[UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN],
        stratum.rows["turnover_k"].to_numpy() * 1000.0,
        rtol=1e-6,
    )
    assert (rest[UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN] == 0.0).all()
    np.testing.assert_allclose(
        rows["firm_standard_rated_supplies"] + rows["firm_exempt_supplies"],
        rows["firm_turnover"],
        rtol=1e-6,
    )


def test_the_build_prints_and_records_the_hold(builds) -> None:
    built = builds["on"]
    record = built["receipt"]["uk_firm_large_firm_stratum"]
    hold = record["hold"]
    assert hold["jobs_moved"] <= 6000
    assert (
        f"large-firm stratum hold: {hold['jobs_moved']:.0f} jobs moved"
        in (built["stderr"])
    )
    for key, value in hold["class_factors"].items():
        assert 0.9 <= value <= 1.1
        assert f"{key} {value:.4f}" in built["stderr"]
    assert all(record["final_stop"].values())
    t4a = built["receipt"]["uk_firm_public_headcount_by_industry"]
    table = built["table"]
    public = table["ons_legal_status"].isin([5, 6])
    weighted = table["firm_weight"] * table["ons_employment"]
    for status in ("5", "6"):
        detail = t4a["statuses_detail"][status]
        total = weighted[table["ons_legal_status"] == int(status)].sum()
        assert detail["weighted_headcount"] == pytest.approx(total, rel=1e-9)
        assert detail["pin_residual"] == pytest.approx(
            total - detail["target"], abs=1e-6 * total
        )
    assert t4a["large_firm_stratum_hold"]
    assert weighted[public].sum() == pytest.approx(
        sum(t4a["statuses_detail"][s]["weighted_headcount"] for s in ("5", "6"))
    )


def test_the_receipt_records_the_stratum(builds, stratum, paths) -> None:
    receipt = builds["on"]["receipt"]
    receipt_path = Path(builds["on"]["receipt_path"])
    assert receipt_path.name == UK_FIRM_RECEIPT_FILE
    on_disk = json.loads(receipt_path.read_text())
    assert on_disk == receipt
    assert receipt["config"]["large_firm_stratum"] is True
    assert receipt["config"]["large_firm_stratum_spread"] == SPREAD
    digest = hashlib.sha256(
        (paths["stratum"] / "bpe_large_bands.csv").read_bytes()
    ).hexdigest()
    assert receipt["inputs"]["bpe_large"] == {"bpe_large_bands.csv": digest}
    record = receipt["uk_firm_large_firm_stratum"]
    assert record["bodies"] == len(stratum.rows)
    assert record["spread"] == SPREAD
    assert record["input_checks"]["table12_exact"] is True
    assert record["leftover_targets"]
    assert "legal_status_counts" in receipt["config"]
    assert receipt["uk_firm_legal_status_counts"]["large_firm_stratum"]


def test_the_profit_rank_reads_full_turnover(builds) -> None:
    table = builds["on"]["table"]
    full = table["firm_turnover"] + table[UK_FIRM_TURNOVER_OUTSIDE_VAT_BASE_COLUMN]
    companies = table[table["ons_legal_status"] == 1].assign(full=full)
    capped = companies[_stratum_rows(companies)]
    capped = capped[capped["firm_turnover"] >= GBP_CAP * (1 - 1e-7)]
    assert capped["full"].nunique() > 1
    # Within a section, a company with more full turnover never has less
    # profit, even where both sit at the 50 million pound VAT base.
    for _, section in capped.groupby("firm_sic_section"):
        ordered = section.sort_values("full", ascending=False)
        profit = ordered["firm_taxable_trading_profit"].to_numpy()
        assert np.all(np.diff(profit) <= 1e-6)


# Refusals.


def _refused_call(paths: dict[str, Path], tmp_path: Path, **options):
    rules = _StandardRateDouble()
    base = {
        "processed_dir": paths["processed"],
        "attributes_dir": paths["attributes"],
        "output_dir": tmp_path / "out",
        "rules": rules,
        "config": _config(1, rules),
        "paybill_dir": paths["paybill"],
        "public_sector_dir": paths["public_sector"],
        "bpe_dir": paths["bpe"],
        "sut_industry_dir": paths["sut"],
        "sut_input_ratio": True,
        "public_headcount_by_industry_dir": paths["public_industry"],
        "large_firm_stratum": True,
        "large_firm_stratum_dir": paths["stratum"],
        "large_firm_stratum_spread": SPREAD,
    }
    base.update(options)
    return build_uk_firm_dataset(**base)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"bpe_turnover": True}, "refused with bpe_turnover"),
        ({"bpe_large_headcount": True}, "refused with bpe_large_headcount"),
        (
            {"light_sample_rows": 10, "light_sample_seed": 1},
            "refused with light_sample_rows",
        ),
        ({"abs_check_dir": "abs"}, "refused with abs_check_dir"),
        ({"paye_rti_check": True}, "refused with paye_rti_check"),
        ({"rti_section_dir": "rti"}, "refused with rti_section_dir"),
        ({"tax_totals_dir": "tax"}, "refused with tax_totals_dir"),
        ({"vat_composition_dir": "vat"}, "refused with vat_composition_dir"),
        ({"large_firm_stratum_dir": None}, "needs large_firm_stratum_dir"),
        ({"large_firm_stratum_spread": None}, "needs large_firm_stratum_spread"),
        ({"bpe_dir": None}, "needs bpe_dir"),
        ({"sut_industry_dir": None}, "needs sut_industry_dir"),
        ({"public_sector_dir": None}, "needs public_sector_dir"),
        (
            {"public_headcount_by_industry_dir": None},
            "needs public_headcount_by_industry_dir",
        ),
        ({"large_firm_stratum_spread": 0.0}, "finite and positive"),
        ({"large_firm_stratum_spread": math.inf}, "finite and positive"),
        (
            {"large_firm_stratum": False, "large_firm_stratum_spread": None},
            "need large_firm_stratum",
        ),
        (
            {"large_firm_stratum": False, "large_firm_stratum_dir": None},
            "need large_firm_stratum",
        ),
    ],
)
def test_the_option_refuses_what_the_rule_refuses(
    paths, tmp_path, options, message
) -> None:
    with pytest.raises(ValueError, match=message):
        _refused_call(paths, tmp_path, **options)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "options",
    [
        {"large_employment_mean": 1000.0},
        {"calibrate_vat_liability_sector": True},
    ],
)
def test_the_option_refuses_config_large_firm_paths(paths, tmp_path, options):
    rules = _StandardRateDouble()
    config = UKFirmGenerationConfig.fast(
        seed=1, firm_rules=rules, **options
    ).with_vintage("2024-25")
    with pytest.raises(ValueError, match="refused with config"):
        _refused_call(paths, tmp_path, config=config, rules=rules)


def test_the_option_needs_table_12(paths, tmp_path) -> None:
    attributes = tmp_path / "attributes"
    attributes.mkdir()
    (attributes / "ons_region_turnover.csv").write_bytes(
        (paths["attributes"] / "ons_region_turnover.csv").read_bytes()
    )
    with pytest.raises(ValueError, match="ons_legal_status_employment.csv"):
        _refused_call(paths, tmp_path, attributes_dir=attributes)


# RB2 (rb2-seal.md, section 6): the R&D credit netted out of profit.


def test_the_rd_credit_rate_is_the_rule_copies_rate() -> None:
    from microcosm.build.uk_runtime.firm_tax_doubles import RDEC_RATE

    assert UK_FIRM_LARGE_FIRM_STRATUM_RDEC_RATE == RDEC_RATE == 0.2


def test_the_netting_formula_and_its_floor() -> None:
    firms = pd.DataFrame(
        {
            "firm_taxable_trading_profit": [1_000_000.0, 50_000.0, 0.0, 300.0],
            "firm_qualifying_rd_expenditure": [2_000_000.0, 1_000_000.0, 0.0, 0.0],
            "firm_weight": [1.0, 2.0, 5.0, 3.0],
        }
    )
    netted, record = net_uk_firm_large_firm_stratum_rd_credit(firms)
    # 1,000,000 - 0.2 x 2,000,000 = 600,000; 50,000 - 200,000 floors at 0.
    np.testing.assert_array_equal(netted, [600_000.0, 0.0, 0.0, 300.0])
    assert record["claimant_rows"] == 2
    assert record["claimants_weighted"] == 3.0
    assert record["credit_netted_gbp"] == 400_000.0 + 2 * 200_000.0
    assert record["floor_binds_rows"] == 1
    assert record["floor_binds_weighted"] == 2.0
    assert record["credit_left_taxed_gbp"] == 2 * 150_000.0
    assert record["weighted_profit_before_gbp"] == 1_000_000 + 100_000 + 900
    assert record["weighted_profit_after_gbp"] == 600_000 + 900
    # The input frame is not changed.
    assert firms["firm_taxable_trading_profit"].iloc[0] == 1_000_000.0


def test_the_netting_refuses_negative_inputs() -> None:
    firms = pd.DataFrame(
        {
            "firm_taxable_trading_profit": [-1.0],
            "firm_qualifying_rd_expenditure": [0.0],
            "firm_weight": [1.0],
        }
    )
    with pytest.raises(ValueError, match="non-negative"):
        net_uk_firm_large_firm_stratum_rd_credit(firms)


@pytest.fixture(scope="module")
def rd_builds(paths, tmp_path_factory):
    return {
        "on": _build(paths, tmp_path_factory.mktemp("rd_on") / "out", on=True, rd=True),
        "off": _build(
            paths, tmp_path_factory.mktemp("rd_off") / "out", on=False, rd=True
        ),
    }


def _by_id(table: pd.DataFrame) -> pd.DataFrame:
    return table.set_index("firm_id").sort_index()


def test_with_the_option_on_profit_is_netted_of_the_credit(builds, rd_builds):
    # Neither draw reads the other's output, so the build without R&D gives T.
    before = _by_id(builds["on"]["table"])
    after = _by_id(rd_builds["on"]["table"])
    assert before.index.equals(after.index)
    t = before["firm_taxable_trading_profit"].to_numpy(np.float64)
    rd = after["firm_qualifying_rd_expenditure"].to_numpy(np.float64)
    assert (rd > 0).any()
    expected = np.maximum(t - UK_FIRM_LARGE_FIRM_STRATUM_RDEC_RATE * rd, 0.0)
    np.testing.assert_array_equal(
        after["firm_taxable_trading_profit"].to_numpy(np.float64), expected
    )
    # Rows that are not claimants keep their profit.
    untouched = rd == 0
    np.testing.assert_array_equal(
        after["firm_taxable_trading_profit"].to_numpy(np.float64)[untouched],
        t[untouched],
    )
    record = rd_builds["on"]["receipt"]["uk_firm_large_firm_stratum_rd_netting"]
    weight = after["firm_weight"].to_numpy(np.float64)
    assert math.isclose(
        record["weighted_profit_after_gbp"], float((weight * expected).sum())
    )
    assert record["claimant_rows"] == int((rd > 0).sum())
    assert record["rdec_rate"] == 0.2
    # The stratum record itself does not move.
    assert (
        rd_builds["on"]["receipt"]["uk_firm_large_firm_stratum"]["bodies"]
        == builds["on"]["receipt"]["uk_firm_large_firm_stratum"]["bodies"]
    )


def test_with_the_option_off_profit_is_not_netted(builds, rd_builds) -> None:
    receipt = rd_builds["off"]["receipt"]
    assert "uk_firm_large_firm_stratum_rd_netting" not in receipt
    before = _by_id(builds["off"]["table"])
    after = _by_id(rd_builds["off"]["table"])
    assert before.index.equals(after.index)
    pd.testing.assert_series_equal(
        after["firm_taxable_trading_profit"], before["firm_taxable_trading_profit"]
    )
