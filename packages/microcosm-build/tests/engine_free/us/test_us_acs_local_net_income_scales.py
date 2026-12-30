"""Net income scales on the engine-free ACS local checkpoint."""

import hashlib
import importlib.util
import json
import shlex
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy import sparse

import microcosm.calibrate as calibrate_module
from microcosm.build.us_runtime.fiscal_targets import SOI_AMOUNT_MEASURE_VARIABLES
from microcosm.calibrate import TargetRegistry
from microcosm.calibrate.geography_constants import US_STATE_POSTAL_TO_NUMERIC_FIPS
from microcosm.data.us_engine_variables import SOI_NET_INCOME_LESS_LOSS_VARIABLES
from test_support.paths import paths_for

_PATHS = paths_for("microcosm-build")
_SPEC = importlib.util.spec_from_file_location(
    "loss_fixture",
    _PATHS.tests / "engine_free/us/test_us_acs_local_target_loss_weights.py",
)
fx = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fx)
tool = fx._load_tool_module()
LIST = _PATHS.repository / "tools/us_net_income_loss_scales.json"
ROWS = json.loads(LIST.read_bytes())["rows"]
RENTAL = [row for row in ROWS if row["kind"] == "rental"]


def _spec(row):
    state = f"{US_STATE_POSTAL_TO_NUMERIC_FIPS[row['state']]:02d}"
    target = row["net"] * 1.0872
    spec = fx._ledger(row["name"], "irs_soi", abs(target), "usd", state)
    return replace(spec, signed=True, value=target)


def _args(*flags):
    base = shlex.split(tool.release_refresh_recipe("state"))[3:]
    return tool._parse_args([*base, *flags])


def test_the_list_and_the_scales():
    assert (len(RENTAL), len(ROWS)) == (51, 153)
    # The returns of the 51 areas in Historic Table 2 for 2023, summed by kind.
    assert {
        kind: sum(row["returns"] for row in ROWS if row["kind"] == kind)
        for kind in ("rental", "partnership_scorp", "business")
    } == {"rental": 9_094_690, "partnership_scorp": 9_559_660, "business": 30_578_100}
    assert {
        SOI_AMOUNT_MEASURE_VARIABLES[row["name"].split(".")[-1]] for row in ROWS
    } == SOI_NET_INCOME_LESS_LOSS_VARIABLES
    specs = list(map(_spec, ROWS))
    args = _args("--net-income-scale-rows", "net_income")
    income = tool._net_income_scales(args, specs)
    for row, scale in zip(ROWS, income.scales, strict=True):
        assert scale == pytest.approx(1.0872 * (row["net"] + 2 * row["losses"]))
        if row["kind"] == "rental" and row["state"] in ("NY", "NJ", "CT"):
            expected = {"NY": 6.63, "NJ": 3.41, "CT": 1.56}[row["state"]]
            assert scale / 1e9 == pytest.approx(expected, abs=0.01)
            if row["state"] == "NY":
                assert row["net"] < 0 < scale


def test_weight_rule_then_row_caps():
    args = _args(
        "--net-income-scale-rows", "rental",
        "--net-income-scale-cap", "10",
        "--target-weight-rule", "level_family_equal_sqrt_count",
    )  # fmt: skip
    specs = list(map(_spec, reversed(ROWS)))
    income = tool._net_income_scales(args, specs)
    base, stamp = tool.release_target_loss_weights(args, specs)
    weights = income.adjust(specs, base, stamp)
    mask = np.array([row["kind"] == "rental" for row in reversed(ROWS)])
    expected = base.copy()
    expected[mask] *= np.sqrt(income.scales[mask] / income.defaults[mask])
    np.testing.assert_array_equal(weights, expected)
    assert "rule" in stamp
    names = [tool.loss_weighting.target_row_name(s) for s in specs]
    assert stamp["weights_sha256"] == tool.loss_weighting.target_loss_weights_sha256(
        names, weights
    )
    loss = tool.release_target_loss_caps(args, specs, specs, weights, income)
    caps = np.where(mask, 10.0, 1.0)
    np.testing.assert_array_equal(loss["row_caps"], caps)
    misses = np.resize([0.5, 2.0, 12.0], len(specs)) * income.scales
    direct = np.average(np.minimum(misses / income.scales, caps), weights=weights)
    solved = np.minimum(misses / loss["scales"], loss["cap"])
    assert np.average(solved, weights=loss["weights"]) == pytest.approx(direct)


@pytest.mark.parametrize(("scoped", "cap"), [(False, None), (True, None), (True, 3)])
def test_county_limits(scoped, cap):
    flags = ["--county-target-loss-cap-scope", "county_rows"] if scoped else []
    if cap:
        flags.extend(["--net-income-scale-cap", str(cap)])
    args = _args(
        "--geographies", "state,county", "--net-income-scale-rows", "net_income", *flags
    )
    county = tool.county_surface.population_spec("pop_county_01001", 1.0)
    specs = [county, *map(_spec, ROWS)]
    income = tool._net_income_scales(args, specs)
    weights = income.adjust(specs, np.ones(len(specs)), {})
    loss = tool.release_target_loss_caps(args, specs, specs, weights, income)
    assert loss["row_caps"][0] == 10
    assert np.all(loss["row_caps"][1:] == (cap or (1 if scoped else 10)))
    if not scoped:
        assert loss["cap"] == 10 and loss["receipt"] is None
        assert loss["weights"] is weights and loss["scales"] is income.scales


def _run_with_rental_rows(monkeypatch, tmp_path, rows=RENTAL):
    """Add the rental rows and optionally the other state nets."""

    surface = fx._surface
    rental = list(map(_spec, rows))

    def extended(module, **kwargs):
        registry, records, matrix, design = surface(module, **kwargs)
        for spec in rental:
            records.append({**module.cd_surface.target_record(spec), "role": "train"})
        registry = TargetRegistry((*registry.specs, *rental), country="us")
        values = np.array([s.value for s in rental], dtype=np.float32)
        values[0] *= -1000
        # A miss of 20 times the target: past 10 default scales, within 10 of
        # gains plus losses, which are 3.2 times this row's net.
        values[1] *= 21
        extra = sparse.csr_array(np.outer(values, [1, 0, 0, 0, 0]).astype(np.float32))
        return registry, records, sparse.vstack([matrix, extra], format="csr"), design

    monkeypatch.setattr(fx, "_surface", extended)
    return rental, fx._calibrate_run(monkeypatch, tmp_path)


def test_one_cap_for_every_row_and_an_accepted_resume(monkeypatch, tmp_path):
    """The county build's setting: the listed scales under the run's one cap."""

    rental, run = _run_with_rental_rows(monkeypatch, tmp_path)
    solve, calls = calibrate_module.calibrate, []

    def recorded(frame, targets, **options):
        names = [spec.name for spec in targets]
        start = options.get("warm_start_weights")
        start = None if start is None else np.array(start)
        calls.append({**options, "warm_start_weights": start, "names": names})
        return solve(frame, targets, **options)

    monkeypatch.setattr(calibrate_module, "calibrate", recorded)
    run.run(epochs=1, epoch_batch=1)
    args = fx._args(tmp_path, epochs=1, epoch_batch=1)
    args.net_income_scale_rows, args.target_loss_cap = "rental", 10.0
    run.module.do_calibrate(args)
    path = tmp_path / "calibration_summary.json"
    done = path.read_bytes()
    summary = json.loads(done)
    assert "target_loss_caps" not in summary
    report = summary["net_income_scale"]
    assert {row["cap"] for row in report["rows"].values()} == {10.0}
    assert set(report["row_cap_census"]["by_cap"]) == {"10.0"}
    assert report["row_cap_census"]["initial_past_cap"] == 1
    # The same setting again: the finished solve is taken over as it is.
    args.resume = True
    run.module.do_calibrate(args)
    assert path.read_bytes() == done
    assert len(calls) == 2
    # More steps: the solve goes on from the saved weights, one step further.
    saved = np.load(tmp_path / "weights_latest.npz")["weights"]
    args.epochs = 2
    run.module.do_calibrate(args)
    assert json.loads(path.read_text())["epochs"] == 2
    # What reaches the solver itself: one epoch from the saved weights, under
    # the run's one cap, each listed row with its own scale and the weight that
    # goes with it. The first call is the run without the option.
    plain, first, call = calls
    assert plain["names"] == first["names"] == call["names"]
    assert "target_loss_scales" not in plain
    assert call["epochs"] == 1
    assert call["target_loss_cap"] == 10.0
    np.testing.assert_array_equal(call["warm_start_weights"], saved)
    raised = np.ones(len(call["names"]))
    for name, row in report["rows"].items():
        at = call["names"].index(name)
        assert call["target_loss_scales"][at] == row["scale"] > row["default_scale"]
        raised[at] = np.sqrt(row["scale"] / row["default_scale"])
    assert (raised > 1).sum() == len(rental) == 51
    np.testing.assert_allclose(
        call["target_loss_weights"], plain["target_loss_weights"] * raised
    )
    for key in ("target_loss_scales", "target_loss_weights"):
        np.testing.assert_array_equal(call[key], first[key])


def test_switch_after_materialize_and_refuse_resume(monkeypatch, tmp_path):
    rental, run = _run_with_rental_rows(monkeypatch, tmp_path)
    args = fx._args(tmp_path, epochs=1, epoch_batch=1)
    weights = np.ones(len(rental))
    assert tool.release_target_loss_caps(args, rental, rental, weights) == {
        "cap": 1.0,
        "weights": weights,
        "scales": None,
        "receipt": None,
    }
    run.run(epochs=1, epoch_batch=1)
    path = tmp_path / "calibration_summary.json"
    plain = json.loads(path.read_text())
    assert "net_income_scale" not in plain["solver_settings"]["target_loss"]
    args.net_income_scale_rows = "rental"
    args.net_income_scale_cap = 10.0
    args.resume = True
    with pytest.raises(SystemExit, match="different solver settings"):
        run.module.do_calibrate(args)
    args.resume = False
    messages = []
    monkeypatch.setattr(run.module, "log", messages.append)
    run.module.do_calibrate(args)
    assert any(m.startswith(rental[0].name + " start=") for m in messages)
    assert "Net income starts out of reach: 1/51" in messages
    summary = json.loads(path.read_text())
    document = fx.load_strict_json(
        (tmp_path / "calibration_diagnostics.json").read_bytes()
    )
    assert fx.published_json_schema_errors(document) == []
    build = document["build"]
    report = summary["net_income_scale"]
    assert report == build["net_income_scale"]
    receipt = summary["target_loss_caps"]
    assert report["row_cap_census"] == receipt["past_cap_census"]
    assert receipt["rows_not_at_default"] == {f"{s.name}@2024": 10.0 for s in rental}
    row = report["rows"][rental[0].name]
    assert row["start"] == pytest.approx(-1000 * rental[0].value)
    assert row["out_of_reach"] and row["cap"] == 10
    near = report["rows"][rental[1].name]
    assert abs(near["start"] - near["target"]) > 10 * near["default_scale"]
    assert not near["out_of_reach"]
    assert near["weight_after"] == pytest.approx(
        near["weight_before"] * np.sqrt(near["scale"] / near["default_scale"])
    )
    assert report["row_cap_census"]["by_cap"]["10.0"]["initial_past_cap"] == 1
    stamp = summary["solver_settings"]["target_loss"]["net_income_scale"]
    assert stamp["json_sha256"] == hashlib.sha256(LIST.read_bytes()).hexdigest()
    assert stamp["n_rows"] == 51 and len(stamp["scales_sha256"]) == 64


def test_training_rows_must_match():
    args = _args("--net-income-scale-rows", "rental")
    first, *rest = map(_spec, RENTAL)
    for specs, message in [
        (rest, "Missing"),
        ([first, first, *rest], "Duplicate"),
        ([replace(first, value=first.value * 1.01), *rest], "common positive"),
        ([SimpleNamespace(name=first.name, value=np.inf), *rest], "finite"),
    ]:
        with pytest.raises(SystemExit, match=message):
            tool._net_income_scales(args, specs)
    for name in (
        first.name.replace("2023", "2024"),
        first.name.replace(f".{RENTAL[0]['state'].lower()}.", ".xx."),
        first.name.replace("historic_table_2", "historic_table_2_revised"),
    ):
        with pytest.raises(SystemExit, match="Unexpected state, tax year or table"):
            extra = SimpleNamespace(name=name, value=first.value)
            tool._net_income_scales(args, [first, *rest, extra])


@pytest.mark.parametrize(
    "bad",
    "historic_table_2_sha256 table_1_4_sha256 count duplicate net losses small".split(),
)
def test_bad_list(tmp_path, monkeypatch, bad):
    data = json.loads(LIST.read_bytes())
    rows = data["rows"]
    if bad in data:
        data[bad] = "0" * 64
    elif bad == "count":
        rows.pop()
    elif bad == "duplicate":
        rows[-1] = rows[0]
    elif bad == "small":
        rows[0]["net"] = -(10**18)
    else:
        rows[0][bad] = 0 if bad == "net" else float("nan")
    (tmp_path / LIST.name).write_text(json.dumps(data))
    monkeypatch.setattr(tool, "_TOOLS_DIR", tmp_path)
    args = _args("--net-income-scale-rows", "rental")
    with pytest.raises(SystemExit):
        tool._net_income_scales(args, list(map(_spec, RENTAL)))


def test_invalid_cap():
    with pytest.raises(SystemExit):
        _args("--net-income-scale-cap", "10")
    for bad in ("0", "-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            _args("--net-income-scale-rows", "rental", "--net-income-scale-cap", bad)


def test_the_rental_step_and_the_scales_exclude_each_other(capsys):
    assert _args("--bounded-rent").net_income_scale_rows == "none"
    for rows in ("rental", "net_income"):
        with pytest.raises(SystemExit):
            _args("--bounded-rent", "--net-income-scale-rows", rows)
        assert "--bounded-rent needs" in capsys.readouterr().err


def test_generator(tmp_path):
    import build_us_net_income_loss_scales as generator

    csv = tmp_path / "states.csv"
    csv.write_text(
        "STATE,AGI_STUB,A25870,N25870,A26270,N26270,A00900,N00900\n"
        "US,0,1,9177090,1,9590010,1,30691060\n"
        "NY,1,2,2,2,2,2,2\n"
        + "".join(f"{s},0,-1,1,2,3,4,5\n" for s in US_STATE_POSTAL_TO_NUMERIC_FIPS),
        encoding="latin-1",
    )
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    output = tmp_path / LIST.name
    generator.build(csv, output, expected_sha256=digest)
    first = json.loads(output.read_text())["rows"][0]
    assert first["net"] == -1000 and first["returns"] == 1
    assert first["losses"] == pytest.approx(53_570_273_000 / 9_177_090)
    csv.write_text("other")
    with pytest.raises(SystemExit, match="sha256"):
        generator.build(csv, output, expected_sha256=digest)


def test_cumulative_batches_and_resume(monkeypatch, tmp_path):
    run = fx._calibrate_run(monkeypatch, tmp_path)
    path = tmp_path / "calibration_summary.json"
    assert len(run.run(epochs=5, epoch_batch=2)) == 3
    summary = json.loads(path.read_bytes())
    assert type(summary["epochs_done"]) is int
    assert summary["epochs_done"] == 2 + 2 + 1
    # A completed January solve lacks the field. Resume with a lower request
    # to distinguish saved work from the current command line.
    del summary["epochs_done"]
    path.write_text(json.dumps(summary))
    assert not run.run(epochs=4, epoch_batch=2, resume=True)
    assert json.loads(path.read_bytes())["epochs_done"] == 5
    assert len(run.run(epochs=8, epoch_batch=2, resume=True)) == 2
    with np.load(tmp_path / "weights_latest.npz") as saved:
        assert json.loads(path.read_bytes())["epochs_done"] == saved["epochs_done"] == 8


def test_same_checkpoint_all_nets_and_default(monkeypatch, tmp_path):
    specs, run = _run_with_rental_rows(monkeypatch, tmp_path, ROWS)
    # Make the performance fields and hence the digest of diagnostics repeatable.
    clock = Mock(wraps=run.module.time)
    clock.time.return_value = 1.0
    monkeypatch.setattr(run.module, "time", clock)
    monkeypatch.setattr(run.module, "rss", lambda: 1.0)

    def solve(**flags):
        run.run(epochs=2, epoch_batch=2, **flags)
        summary = json.loads((tmp_path / "calibration_summary.json").read_bytes())
        diagnostics = json.loads(
            (tmp_path / "calibration_diagnostics.json").read_bytes()
        )
        with np.load(tmp_path / "weights_latest.npz") as saved:
            return summary, diagnostics, saved["weights"].tolist()

    plain, before, weights = solve()
    assert solve(net_income_scale_rows="none") == (plain, before, weights)
    assert "net_income_scale" not in json.dumps([plain, before])
    scaled, after, _ = solve(net_income_scale_rows="net_income")
    assert scaled["epochs_done"] == plain["epochs_done"] == 2
    assert scaled["run_identity_sha256"] == plain["run_identity_sha256"]
    stamp = scaled["solver_settings"]["target_loss"]["net_income_scale"]
    assert stamp["rows"] == "net_income" and stamp["n_rows"] == 153
    assert stamp["json_sha256"] == hashlib.sha256(LIST.read_bytes()).hexdigest()
    report = scaled["net_income_scale"]
    assert report == after["build"]["net_income_scale"]
    listed = {spec.name for spec in specs}
    assert set(report["rows"]) == listed
    assert len(before["targets"]) > len(listed)
    for old, new in zip(before["targets"], after["targets"], strict=True):
        for key in ("target_name", "target", "initial_estimate"):
            assert old[key] == new[key]
        name = new["target_name"]
        if name in listed:
            assert new["target_loss_scale"] == report["rows"][name]["scale"]
        else:
            assert new["target_loss_scale"] == old["target_loss_scale"]
            assert new["target_loss_weight"] == old["target_loss_weight"]
    assert stamp["scales_sha256"] == tool.loss_weighting.target_loss_weights_sha256(
        [row["name"] for row in after["targets"]],
        np.asarray([row["target_loss_scale"] for row in after["targets"]]),
    )
