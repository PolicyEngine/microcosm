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
import shutil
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
from microcosm.frame import EntitySchema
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


@pytest.fixture
def few_epochs(monkeypatch) -> None:
    """A short refit, for tests that do not read its accuracy."""

    monkeypatch.setattr(light_sample, "UK_FIRM_LIGHT_EPOCHS", 10)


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
    parent = design.parent
    band = np.searchsorted([4, 9, 19, 49, 99, 249], parent["firm_employees"])
    for keys in (
        [parent["firm_sic_division"]],
        [parent["firm_region"], parent["firm_legal_form"]],
        [parent["firm_sic_section"], band],
    ):
        cells = pd.Series(design.probability).groupby([np.asarray(k) for k in keys])
        wanted = np.minimum(UK_FIRM_LIGHT_CELL_FLOOR, cells.size())
        # The passes stop near the floor, not on it.
        assert (cells.sum() >= 0.9 * wanted).all()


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


def _with_a_rare_target(design, kept_value: float):
    """``design`` plus a target carried by one always-kept firm and 60 firms
    with almost no chance of selection, worth 1,000 between them."""

    lowest = np.argsort(design.probability)[:60]
    kept = int(np.argmax(design.probability == 1.0))
    weight = design.parent["firm_weight"].to_numpy()
    amount = np.zeros(len(design.parent))
    amount[lowest] = 1_000.0 / 60 / weight[lowest]
    amount[kept] = kept_value / weight[kept]
    probability = design.probability.copy()
    probability[lowest] = 1e-12
    return dataclasses.replace(
        design,
        columns=design.columns.assign(amount_rare=amount),
        targets=(
            *design.targets,
            Target(
                name="rare/all",
                entity=UK_FIRM_ENTITY,
                measure="amount_rare",
                value=1_000.0 + kept_value,
            ),
        ),
        probability=probability,
    )


def test_a_target_without_a_refitted_row_is_refused(design) -> None:
    broken = _with_a_rare_target(design, kept_value=1_000.0)
    with pytest.raises(ValueError, match=r"too few rows.*rare/all \(missed by 50"):
        draw_uk_firm_light_sample(broken, seed=SEED)


def test_a_small_uncarried_miss_is_listed_not_refused(design, few_epochs) -> None:
    allowed = _with_a_rare_target(design, kept_value=1_000_000.0)
    _, receipt = draw_uk_firm_light_sample(allowed, seed=SEED)
    entry = receipt["targets"][-1]
    assert entry["name"] == "rare/all" and not entry["refitted"]
    assert entry["miss"] == pytest.approx(-1_000 / 1_001_000)
    assert all(other["refitted"] for other in receipt["targets"][:-1])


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


def test_the_line_six_limit_has_no_five_million_alternative() -> None:
    assert not _judged("6 between-cell reforms", 40e6, [39e6, 41e6])["holds"]


def test_the_judge_refuses_incomplete_draws() -> None:
    tool = _tool("report_uk_firm_light_sample")
    parent = pd.DataFrame(
        [("1 tax totals", name, "", 1.0) for name in "ab"],
        columns=["line", "output", "cell", "value"],
    )
    good = [parent.assign(seed=seed) for seed in (1, 2)]
    for bad in (
        [good[0], good[1].iloc[:1]],
        [good[0], good[0]],
        [good[0], good[1].assign(value=[1.0, np.nan])],
    ):
        with pytest.raises(ValueError, match="parent's outputs|not finite"):
            tool.judge(parent, pd.concat(bad))
    with pytest.raises(ValueError, match="parent's totals"):
        tool.judge(parent.assign(value=[1.0, np.nan]), pd.concat(good))


# --- the acceptance tool ------------------------------------------------------------


@pytest.fixture(scope="module")
def stored(plain: dict, tmp_path_factory) -> tuple[Path, pd.DataFrame]:
    """Stand-ins for policyengine-uk's columns: the doubles for the baseline,
    the tool's plain formulas or a scaled tax for the reforms."""

    tool = _tool("report_uk_firm_light_sample")
    parent = pd.read_parquet(plain["table_path"])
    doubles = uk_firm_tax_doubles(parent)
    names = [*tool.TAXES.values(), "firm_rd_expenditure_credit"]
    columns = {f"base.{name}": doubles[name].astype(float) for name in names}
    vat, levy, ct, allowance = tool.between_cell_formulas(parent, pd.DataFrame(columns))
    effects = {
        "vat_100k": vat(100e3),
        "levy_allow_10k": levy(10e3),
        "levy_allow_20k": levy(20e3),
        "ct_lower_limit_60k": ct(60e3, 250e3),
        "ea_10500": allowance(10.5e3),
    }
    for reform, tax in (tool.ASKED_REFORMS | tool.EXTRA_REFORMS).values():
        base = columns[f"base.{tax}"]
        columns[f"{reform}.{tax}"] = base + effects.get(reform, 0.1 * base)
    path = tmp_path_factory.mktemp("stored") / "taxes.parquet"
    pd.DataFrame(columns).to_parquet(path, index=False)
    return path, pd.DataFrame(columns)


@pytest.fixture
def accept(plain, stored, tmp_path, monkeypatch, few_epochs):
    """Run the tool as the pre-registered run, scaled down to this table."""

    tool = _tool("report_uk_firm_light_sample")
    settings = {"rows": ROWS, "first_seed": SEED, "draws": 2}
    monkeypatch.setattr(tool, "PREREGISTERED", settings)
    monkeypatch.setattr(tool, "_commit", lambda: "HEAD")
    builds = tmp_path / "builds.json"
    flags = dict.fromkeys(tool.BUILD_CHECKS, True)
    builds.write_text(json.dumps({"commit": "HEAD", "checks": flags}))

    def run(*extra: str, rows: int = ROWS) -> tuple[int, dict | None]:
        arguments = ["--firms", str(plain["table_path"]), "--rows", str(rows)]
        arguments += ["--tax-columns", str(stored[0]), "--first-seed", str(SEED)]
        arguments += ["--draws", "2", "--out", str(tmp_path / "out"), *extra]
        code = tool.main(arguments)
        path = tmp_path / "out" / "report.json"
        return code, json.loads(path.read_text()) if path.exists() else None

    def released_peuk(scale: float = 1.0) -> str:
        table = pd.read_parquet(
            tmp_path / "out" / "released" / UK_FIRM_LIGHT_TABLE_FILE
        )
        parent_id = pd.read_parquet(plain["table_path"], columns=["firm_id"])["firm_id"]
        index = np.searchsorted(parent_id, table["firm_id"])
        weight = table["firm_weight"].to_numpy()
        totals = {
            name: scale * float(stored[1][name].to_numpy()[index] @ weight)
            for name in stored[1]
        }
        path = tmp_path / "peuk.json"
        path.write_text(json.dumps({"rows": len(table), "totals": totals}))
        return str(path)

    run.tool, run.builds, run.released_peuk = tool, builds, released_peuk
    return run


def test_the_tool_needs_every_part_before_it_gives_a_verdict(
    accept, capsys, monkeypatch
) -> None:
    code, record = accept()
    assert code == 4 and record["verdict"] == "INCOMPLETE"
    assert record["missing"] == ["builds", "released_policyengine_uk"]
    assert [entry["seed"] for entry in record["draws_saved"]["draws"]] == [7, 8]

    parts = ["--report-only", "--build-checks", str(accept.builds), "--released-peuk"]
    code, record = accept(*parts, accept.released_peuk())
    assert record["missing"] == []
    assert all(check["holds"] for check in record["checks"].values())
    # Ten epochs refit poorly, so the rule's own answer is set here.
    for holds, expected in ((True, (0, "PASS")), (False, (3, "FAIL"))):
        rule = {"holds": holds, "lines": {}}
        monkeypatch.setattr(accept.tool, "judge", lambda *_, rule=rule: rule)
        code, record = accept(*parts, accept.released_peuk())
        assert (code, record["verdict"]) == expected
    rule = {"holds": True, "lines": {}}
    monkeypatch.setattr(accept.tool, "judge", lambda *_: rule)

    code, record = accept(*parts, accept.released_peuk(scale=1.00001))
    assert code == 3 and not record["checks"]["released_policyengine_uk"]["holds"]

    flags = dict.fromkeys(accept.tool.BUILD_CHECKS, True)
    for bad in (flags | {accept.tool.BUILD_CHECKS[0]: False}, {"made up": True}):
        accept.builds.write_text(json.dumps({"commit": "HEAD", "checks": bad}))
        code, record = accept(*parts, accept.released_peuk())
        assert code == 3 and not record["checks"]["builds"]["holds"]

    # Draws of another size are refused, and no old report is left behind.
    code, record = accept("--report-only", rows=ROWS + 1)
    assert code == 2 and record is None
    assert (
        "saved draws differ from what was asked in ['rows']" in capsys.readouterr().err
    )


def test_the_tool_catches_a_released_file_that_is_not_the_draw(
    accept, tmp_path
) -> None:
    assert accept()[0] == 4
    path = tmp_path / "out" / "released" / UK_FIRM_LIGHT_TABLE_FILE
    table = pd.read_parquet(path)
    table.loc[0, "firm_weight"] *= 1 + 1e-12
    table.to_parquet(path, index=False)
    _, record = accept("--report-only")
    assert not record["checks"]["released_file"]["holds"]

    # A missing file is written again from the saved draws' first seed.
    shutil.rmtree(path.parent)
    _, record = accept("--report-only")
    assert record["checks"]["released_file"]["holds"]


def test_the_tool_sees_a_changed_source(tmp_path, monkeypatch) -> None:
    tool = _tool("report_uk_firm_light_sample")
    monkeypatch.setattr(tool, "REPOSITORY", tmp_path)

    def commit(path: str, text: str) -> str:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.org"]
        for arguments in (["add", "-A"], [*identity, "commit", "-qm", "x"]):
            done = tool._git(*arguments)
            assert done.returncode == 0, done.stderr
        return tool._commit()

    assert tool._git("init", "-q").returncode == 0
    first = commit("packages/a/src/b/c.py", "1")
    commit("packages/a/tests/t.py", "1")
    assert tool._sources_unchanged_since(first)
    builds = tmp_path / "builds.json"
    flags = dict.fromkeys(tool.BUILD_CHECKS, True)
    builds.write_text(json.dumps({"commit": first, "checks": flags}))
    assert tool.check_builds(builds)["holds"]

    commit("packages/a/src/b/c.py", "2")
    assert not tool._sources_unchanged_since(first)
    assert not tool.check_builds(builds)["holds"]
    (tmp_path / "packages/a/src/b/c.py").write_text("3")
    with pytest.raises(ValueError, match="uncommitted"):
        tool._commit()


def test_a_sampler_stop_is_replaced_and_a_refusal_fails(accept, monkeypatch) -> None:
    real = accept.tool.draw_uk_firm_light_sample

    def draw(design, *, seed):
        if seed == SEED:
            raise RuntimeError("Sampford rejection sampling exhausted its budget")
        if seed == SEED + 2:
            raise ValueError("UK firm light sample: too few rows")
        return real(design, seed=seed)

    monkeypatch.setattr(accept.tool, "draw_uk_firm_light_sample", draw)
    monkeypatch.setitem(accept.tool.PREREGISTERED, "draws", 3)
    code, record = accept("--draws", "3")
    saved = record["draws_saved"]
    assert saved["sampler_stops"] == [SEED]
    assert [entry["seed"] for entry in saved["draws"]] == [8, 9, 10]
    assert "refused" in saved["draws"][1] and not saved["draws"][1]["holds"]
    assert record["released"]["seed"] == 8
    assert code == 4 and not record["checks"]["draws"]["holds"]


def test_another_error_stops_the_tool(accept, monkeypatch) -> None:
    def draw(design, *, seed):
        raise RuntimeError("something else")

    monkeypatch.setattr(accept.tool, "draw_uk_firm_light_sample", draw)
    assert accept() == (2, None)


def test_the_tool_checks_the_doubles_and_the_formulas(plain, stored) -> None:
    tool = _tool("report_uk_firm_light_sample")
    parent, taxes = pd.read_parquet(plain["table_path"]), stored[1]
    assert tool.check_doubles(parent, taxes)["holds"]
    assert tool.check_formulas(parent, taxes)["holds"]
    for check, column, scale in (
        (tool.check_doubles, "base.firm_business_rates", 1 + 1e-5),
        (tool.check_formulas, "levy_allow_10k.apprenticeship_levy", 1.01),
    ):
        assert not check(parent, taxes.assign(**{column: taxes[column] * scale}))[
            "holds"
        ]


def test_the_tool_checks_each_draw(drawn) -> None:
    tool = _tool("report_uk_firm_light_sample")
    table = drawn[0]
    assert tool.check_draw(table, ROWS)["holds"]
    assert not tool.check_draw(table, ROWS + 1)["holds"]
    kept = table[UK_FIRM_LIGHT_PROBABILITY_COLUMN] == 1.0
    moved = table["firm_weight"].where(~kept, table["firm_weight"] * (1 + 1e-12))
    assert not tool.check_draw(table.assign(firm_weight=moved), ROWS)["holds"]
    raised = table["firm_weight"].where(kept, 3 * table["firm_weight"])
    assert not tool.check_draw(table.assign(firm_weight=raised), ROWS)["holds"]
    twice = table.assign(firm_id=table["firm_id"].iloc[0])
    assert not tool.check_draw(twice, ROWS)["holds"]


def test_the_firm_frame_is_a_root_frame() -> None:
    frame = uk_firm_frame({"firm_id": np.arange(1, 4), "x": np.ones(3)}, np.ones(3))
    assert frame.schema == EntitySchema.root(UK_FIRM_ENTITY)
    assert frame.schema.is_root
    assert tuple(frame.entities) == (UK_FIRM_ENTITY,)
    assert list(frame.table(UK_FIRM_ENTITY)) == ["firm_id", "x"]
