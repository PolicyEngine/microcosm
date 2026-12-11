"""The light firm sample and the firm ``Frame`` adapter (microcosm#1705).

One thinned build with every input the sample reads runs twice, with and
without the sample, on a test-only rules double. The tests check that the
firm table and its receipt are byte for byte the same either way, that the
firm solve's targets compile from a ``Frame`` to the same matrix, and the
sample's own rules: an exact row count, always-kept firms at their parent
weight, the weight cap, one seed giving one file, and a refusal when a target
has no row to carry it.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
import microcosm.build.uk_runtime.firm_generation as firm_generation
import microcosm.build.uk_runtime.firm_light_sample as light_sample
from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_frame import (
    UK_FIRM_ENTITY,
    compile_uk_firm_targets,
    uk_firm_frame,
    uk_firm_solve_system,
)
from microcosm.build.uk_runtime.firm_generation import (
    UKFirmGenerationConfig,
    build_firm_target_matrix,
    map_to_hmrc_band_indices,
    solve_firm_weights,
)
from microcosm.build.uk_runtime.firm_light_sample import (
    UK_FIRM_LIGHT_CELL_FLOOR,
    UK_FIRM_LIGHT_COLUMNS,
    UK_FIRM_LIGHT_KEEP_SHARE,
    UK_FIRM_LIGHT_MAX_WEIGHT_RATIO,
    UK_FIRM_LIGHT_MIN_PARENT_ROWS,
    UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN,
    UK_FIRM_LIGHT_PROBABILITY_COLUMN,
    UK_FIRM_LIGHT_RECEIPT_FILE,
    UK_FIRM_LIGHT_TABLE_FILE,
    design_uk_firm_light_sample,
    draw_uk_firm_light_sample,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_table import validate_uk_firm_table
from microcosm.build.uk_runtime.firm_tax_doubles import uk_firm_tax_doubles
from microcosm.calibrate.target import Target
from test_support.paths import paths_for

PATHS = paths_for("microcosm-build")
FIXTURES = PATHS.tests / "fixtures" / "uk"
TOOLS = PATHS.repository / "tools"
ROWS = 25_000
SEED = 7
SOURCES = {
    "paybill_dir": FIXTURES / "firm_paybill_2024",
    "pay_distribution_dir": FIXTURES / "firm_pay_distribution_2024",
    "profit_dir": FIXTURES / "firm_ct_2024",
    "rateable_value_dir": FIXTURES / "firm_rateable_value_2024",
    "rd_tax_credits_dir": FIXTURES / "firm_rd_tax_credits_2024_25",
    "bpe_dir": FIXTURES / "firm_bpe_2025",
    "employment_allowance": True,
}


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StandardRateDouble:
    """Test-only rules double, 0.20 x (turnover - inputs); not UK VAT law."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(dtype=np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(dtype=np.float64)
                - firms["firm_input_costs"].to_numpy(dtype=np.float64)
            ),
            provenance={"rules": "standard-rate test double"},
        )


def _build(output: Path, **options) -> dict:
    rules = _StandardRateDouble()
    return build_uk_firm_dataset(
        processed_dir=FIXTURES / "firm_2024_25",
        attributes_dir=FIXTURES / "firm_attributes_2025",
        output_dir=output,
        rules=rules,
        config=UKFirmGenerationConfig(
            seed=42,
            n_iterations=20,
            sample_window_fraction=0.02,
            sample_tail_fraction=0.005,
            firm_rules=rules,
        ).with_vintage("2024-25"),
        **{**SOURCES, **options},
    )


@pytest.fixture(scope="module")
def solve_inputs() -> dict:
    return {}


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory, solve_inputs: dict) -> dict:
    """The build without a sample, keeping what its solve was given."""

    def matrix(*args, **kwargs):
        solve_inputs["matrix"] = (
            args,
            kwargs,
            build_firm_target_matrix(*args, **kwargs),
        )
        return solve_inputs["matrix"][2]

    def solve(*args, **kwargs):
        solve_inputs["solve"] = (args, kwargs, solve_firm_weights(*args, **kwargs))
        return solve_inputs["solve"][2]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(firm_generation, "build_firm_target_matrix", matrix)
        patch.setattr(firm_generation, "solve_firm_weights", solve)
        return _build(tmp_path_factory.mktemp("plain") / "out")


@pytest.fixture(scope="module")
def sampled(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return _build(
        tmp_path_factory.mktemp("sampled") / "out",
        light_sample_rows=ROWS,
        light_sample_seed=SEED,
    )


@pytest.fixture(scope="module")
def design(plain: dict):
    return design_uk_firm_light_sample(pd.read_parquet(plain["table_path"]), rows=ROWS)


@pytest.fixture(scope="module")
def drawn(design) -> tuple[pd.DataFrame, dict]:
    return draw_uk_firm_light_sample(design, seed=3)


# --- the Frame adapter ----------------------------------------------------------


def _adapter_system(solve_inputs: dict):
    (cfg, turnover, sic, employment_band, _), kwargs, (_, values, _, names) = (
        solve_inputs["matrix"]
    )
    band = map_to_hmrc_band_indices(
        firm_generation.torch.as_tensor(turnover, dtype=firm_generation.torch.float32),
        float(cfg.vat_threshold),
    ).numpy()
    return uk_firm_solve_system(
        target_names=names,
        target_values=values,
        turnover_band=band,
        sic_codes=sic,
        employment_band=employment_band,
        initial_weights=solve_inputs["solve"][1]["initial_weights"],
        **kwargs,
    )


def test_the_solve_targets_compile_from_a_frame_to_the_same_bits(
    plain, solve_inputs
) -> None:
    matrix, values, _, names = solve_inputs["matrix"][2]
    frame, targets, compiled, compiled_values = _adapter_system(solve_inputs)

    assert tuple(target.name for target in targets) == names
    assert frame.weights_for(UK_FIRM_ENTITY).values.tobytes() == (
        np.asarray(solve_inputs["solve"][1]["initial_weights"], float).tobytes()
    )
    assert compiled.shape == matrix.shape
    for ours, theirs in (
        (compiled.data, matrix.data),
        (compiled.indices, matrix.indices),
        (compiled.indptr, matrix.indptr),
        (compiled_values, values),
    ):
        assert ours.dtype == theirs.dtype
        assert ours.tobytes() == theirs.tobytes()


def test_the_solve_gives_the_same_weights_from_the_frame(plain, solve_inputs) -> None:
    (cfg, _, _, layout), kwargs, solved = solve_inputs["solve"]
    frame, _, compiled, values = _adapter_system(solve_inputs)
    again = solve_firm_weights(
        cfg,
        compiled,
        values,
        layout,
        initial_weights=frame.weights_for(UK_FIRM_ENTITY).values,
    )
    assert kwargs.keys() == {"initial_weights"}
    assert again.weights.numpy().tobytes() == solved.weights.numpy().tobytes()


def test_the_adapter_refuses_to_skip_a_target() -> None:
    frame = uk_firm_frame({"firm_id": np.arange(3), "x": np.ones(3)}, np.ones(3))
    targets = [
        Target(name="found", entity=UK_FIRM_ENTITY, measure="x", value=3.0),
        Target(name="lost", entity=UK_FIRM_ENTITY, measure="absent", value=1.0),
    ]
    with pytest.raises(ValueError, match="could not be compiled: lost"):
        compile_uk_firm_targets(frame, targets)


def test_the_adapter_keeps_the_callers_columns() -> None:
    columns = pd.DataFrame({"firm_id": [5, 9], "x": [1.0, 2.0]})
    frame = uk_firm_frame(columns, np.array([2.0, 3.0]))
    assert list(columns) == ["firm_id", "x"]
    assert frame.table(UK_FIRM_ENTITY)["firm_id"].tolist() == [5, 9]


# --- the build option -------------------------------------------------------------


def test_the_firm_table_and_receipt_do_not_change(plain, sampled) -> None:
    for key in ("table_path", "receipt_path"):
        assert plain[key].read_bytes() == sampled[key].read_bytes()
    assert "light_sample" not in plain
    assert not (plain["table_path"].parent / UK_FIRM_LIGHT_TABLE_FILE).exists()
    assert {path.name for path in sampled["table_path"].parent.iterdir()} == {
        path.name for path in plain["table_path"].parent.iterdir()
    } | {UK_FIRM_LIGHT_TABLE_FILE, UK_FIRM_LIGHT_RECEIPT_FILE}


def test_the_default_build_never_enters_the_step(tmp_path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the default build entered the light sample")

    monkeypatch.setattr(firm_build, "write_uk_firm_light_sample", refuse)
    _build(tmp_path / "out")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"light_sample_rows": 10}, "go together"),
        ({"light_sample_seed": 10}, "go together"),
        (
            {"light_sample_rows": 10, "light_sample_seed": 1, "profit_dir": None},
            "light_sample_rows needs profit_dir",
        ),
        (
            {
                "light_sample_rows": 10,
                "light_sample_seed": 1,
                "employment_allowance": False,
            },
            "light_sample_rows needs employment_allowance",
        ),
    ],
)
def test_the_build_refuses_a_half_set_option(tmp_path, options, message) -> None:
    with pytest.raises(ValueError, match=message):
        _build(tmp_path / "out", **options)
    assert not (tmp_path / "out").exists()


def test_the_tool_writes_the_builds_sample(sampled, tmp_path) -> None:
    tool = _tool("draw_uk_firm_light_sample")
    arguments = ["--firms", str(sampled["table_path"]), "--out-dir", str(tmp_path)]
    assert tool.main([*arguments, "--rows", str(ROWS), "--seed", str(SEED)]) == 0
    for key in ("table_path", "receipt_path"):
        written = sampled["light_sample"][key]
        assert (tmp_path / written.name).read_bytes() == written.read_bytes()


# --- the sample -----------------------------------------------------------------


def test_the_sample_has_the_asked_rows_in_the_parents_order(sampled) -> None:
    parent = pd.read_parquet(sampled["table_path"])
    written = pd.read_parquet(sampled["light_sample"]["table_path"])
    assert len(written) == ROWS
    assert written["firm_id"].is_unique and written["firm_id"].is_monotonic_increasing
    assert list(written.columns) == [
        *parent.columns,
        UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN,
        UK_FIRM_LIGHT_PROBABILITY_COLUMN,
    ]
    validate_uk_firm_table(written[list(parent.columns)])
    source = parent.set_index("firm_id").loc[written["firm_id"]].reset_index()
    pd.testing.assert_frame_equal(
        written[list(parent.columns)].drop(columns="firm_weight"),
        source[list(parent.columns)].drop(columns="firm_weight"),
    )
    assert (
        written[UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN].to_numpy().tobytes()
        == source["firm_weight"].to_numpy().tobytes()
    )


def test_always_kept_firms_keep_their_parent_weight(sampled) -> None:
    table = sampled["light_sample"]["table"]
    probability = table[UK_FIRM_LIGHT_PROBABILITY_COLUMN].to_numpy()
    parent_weight = table[UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN].to_numpy()
    weight = table["firm_weight"].to_numpy()
    kept = probability == 1.0
    assert 0 < kept.sum() < ROWS
    assert (
        kept.sum() == sampled["light_sample"]["receipt"]["output"]["always_kept_rows"]
    )
    assert weight[kept].tobytes() == parent_weight[kept].tobytes()
    assert ((probability > 0) & (probability <= 1)).all()


def test_weight_increases_stay_under_the_cap(sampled) -> None:
    table = sampled["light_sample"]["table"]
    start = (
        table[UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN]
        / table[UK_FIRM_LIGHT_PROBABILITY_COLUMN]
    )
    ratio = (table["firm_weight"] / start).to_numpy()
    assert (ratio > 0).all()
    assert ratio.max() <= UK_FIRM_LIGHT_MAX_WEIGHT_RATIO * (1 + 1e-6)


def test_one_seed_gives_one_sample_and_another_seed_another(design, drawn) -> None:
    first, first_receipt = drawn
    again, again_receipt = draw_uk_firm_light_sample(design, seed=3)
    other, _ = draw_uk_firm_light_sample(design, seed=4)
    pd.testing.assert_frame_equal(first, again, check_exact=True)
    assert first_receipt == again_receipt
    assert set(first["firm_id"]) != set(other["firm_id"])


def test_every_firm_above_the_share_is_always_kept(plain, design) -> None:
    parent = design.parent
    weighted = parent["firm_weight"] * parent["firm_paybill"]
    large = (weighted / weighted.sum() >= UK_FIRM_LIGHT_KEEP_SHARE).to_numpy()
    assert large.any()
    assert (design.probability[large] == 1.0).all()
    assert design.probability.sum() == pytest.approx(ROWS)


def test_thin_cells_are_raised_to_the_floor(design) -> None:
    by_division = pd.Series(design.probability).groupby(
        design.parent["firm_sic_division"].to_numpy()
    )
    wanted = np.minimum(UK_FIRM_LIGHT_CELL_FLOOR, by_division.size())
    assert (by_division.sum() >= 0.97 * wanted).all()


def test_targets_are_the_parents_own_totals(design) -> None:
    parent = design.parent
    weight = parent["firm_weight"].to_numpy()
    values = {target.name: target.value for target in design.targets}
    values |= {entry["name"]: entry["value"] for entry in design.dropped_targets}
    taxes = uk_firm_tax_doubles(parent)
    for family, column in (
        ("net_vat_by_turnover", taxes["firm_vat"]),
        ("ea_cost_by_employees", taxes["employment_allowance"]),
        ("paybill_by_paybill", parent["firm_paybill"].to_numpy()),
        ("firms_by_fine_turnover", np.ones(len(parent))),
    ):
        cells = [value for name, value in values.items() if name.startswith(family)]
        assert sum(cells) == pytest.approx(float(column.astype(float) @ weight)), family
    over = parent["firm_paybill"].to_numpy() > 10e6
    assert values["paybill_by_paybill/over 10,000,000"] == pytest.approx(
        float((parent["firm_paybill"].to_numpy() * weight)[over].sum())
    )


def test_targets_with_few_parent_rows_are_dropped_and_listed(design, drawn) -> None:
    assert design.dropped_targets
    for entry in design.dropped_targets:
        assert 0 < entry["parent_rows"] < UK_FIRM_LIGHT_MIN_PARENT_ROWS or (
            entry["value"] == 0
        )
    receipt = drawn[1]
    assert receipt["dropped_targets"] == [dict(e) for e in design.dropped_targets]
    assert len(receipt["targets"]) == len(design.targets)


def test_a_target_without_a_refitted_row_is_refused(design) -> None:
    """One target whose only firms have almost no chance of selection."""

    lowest = np.argsort(design.probability)[:60]
    code = np.full(len(design.parent), -1, dtype=np.int16)
    code[lowest] = 0
    columns = design.columns.assign(cell_rare=code)
    rare = Target(
        name="rare/all",
        entity=UK_FIRM_ENTITY,
        measure="amount_firms",
        filter=light_sample.in_cell("cell_rare", 0),
        value=1_000.0,
    )
    probability = design.probability.copy()
    probability[lowest] = 1e-12
    broken = dataclasses.replace(
        design,
        columns=columns,
        targets=(*design.targets, rare),
        probability=probability,
    )
    with pytest.raises(ValueError, match=r"too few rows.*rare/all"):
        draw_uk_firm_light_sample(broken, seed=SEED)


def test_the_receipt_names_the_parent_the_seed_and_the_misses(sampled) -> None:
    written = sampled["light_sample"]
    receipt = json.loads(written["receipt_path"].read_text(encoding="utf-8"))
    assert receipt == written["receipt"]
    assert receipt["seed"] == SEED
    assert receipt["parent"]["sha256"] == sha256_file(sampled["table_path"])
    assert receipt["output"]["sha256"] == sha256_file(written["table_path"])
    assert receipt["output"]["rows"] == receipt["selection"]["k"] == ROWS
    table = written["table"]
    by_name = {entry["name"]: entry for entry in receipt["targets"]}
    entry = by_name["turnover_by_section/G"]
    assert entry["estimate"] == pytest.approx(
        float(
            (table["firm_turnover"] * table["firm_weight"])[
                table["firm_sic_section"] == "G"
            ].sum()
        )
    )
    assert entry["miss"] == pytest.approx(entry["estimate"] / entry["value"] - 1)
    assert receipt["largest_target_miss"] == pytest.approx(
        max(abs(e["miss"]) for e in receipt["targets"])
    )


@pytest.mark.parametrize("rows", [0, -1, 2.5, True, 10**9])
def test_a_bad_row_count_is_refused(design, rows) -> None:
    with pytest.raises(ValueError, match="rows must be a whole number"):
        design_uk_firm_light_sample(design.parent, rows=rows)


def test_too_small_a_sample_for_the_always_kept_firms_is_refused(design) -> None:
    with pytest.raises(ValueError, match="always kept"):
        design_uk_firm_light_sample(design.parent, rows=50)


def test_a_parent_without_a_column_is_refused(design) -> None:
    for column in ("firm_paybill", "firm_qualifying_rd_expenditure"):
        assert column in UK_FIRM_LIGHT_COLUMNS
        with pytest.raises(ValueError, match=column):
            design_uk_firm_light_sample(design.parent.drop(columns=column), rows=ROWS)


# --- the acceptance rule ----------------------------------------------------------


def _judged(line: str, parent: float, estimates: list[float]) -> dict:
    """``line``'s verdict when every other output is exact."""

    tool = _tool("report_uk_firm_light_sample")
    outputs = [*tool.LINES, *tool.BREAKDOWNS]
    parents = pd.DataFrame(
        [(name, "x", "", parent if name == line else 1e9) for name in outputs],
        columns=["line", "output", "cell", "value"],
    )
    draws = [
        parents.assign(seed=seed).assign(
            value=lambda t, e=estimate: np.where(t["line"] == line, e, t["value"])
        )
        for seed, estimate in enumerate(estimates)
    ]
    return tool.judge(parents, pd.concat(draws))


def test_the_rule_judges_bias_plus_spread() -> None:
    record = _judged("1 tax totals", 100.0, [100.2, 100.6])
    line = record["lines"]["1 tax totals"]
    assert line["worst_range95"] == pytest.approx(
        0.004 + 1.96 * np.std([0.002, 0.006], ddof=1)
    )
    assert line["holds"] and record["holds"]
    assert not _judged("1 tax totals", 100.0, [99.0, 101.0])["holds"]
    assert not _judged("1 tax totals", 100.0, [102.0, 102.0])["holds"]


def test_only_small_reforms_use_the_five_million_line() -> None:
    estimates = [38e6, 42e6]
    small = _judged("3 extra reforms", 40e6, estimates)["lines"]["3 extra reforms"]
    assert small["worst_range95"] > 0.12 and not small["holds"]
    small = _judged("3 extra reforms", 40e6, [39e6, 41e6])["lines"]["3 extra reforms"]
    assert small["worst_range95"] > 0.05 and small["holds"]
    assert small["only_by_gbp_5m"] == ["x"]
    assert not _judged("2 asked reforms", 40e6, [39e6, 41e6])["holds"]


def test_a_single_draw_cannot_pass() -> None:
    assert not _judged("1 tax totals", 100.0, [100.0])["holds"]
