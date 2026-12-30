"""The ACS local calibrate stage weights its targets like the national release.

A small checkpoint shaped like the real surface (state SOI amounts and counts,
SNAP, Medicaid enrollment, two ``state_cd`` district blocks, one held out, and
the Census ladder population rows) goes through the real ``do_calibrate``.
The tests check that the shared weights reach ``calibrate`` row-aligned with
the training targets and are not uniform, that every output records them, and
that a resume refuses weights calibrated under another weighting or none.
"""

from __future__ import annotations

import importlib.util
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

import microcosm.calibrate as calibrate_package
from microcosm.build.us_runtime import target_loss_weights as lw
from microcosm.build.us_runtime.congressional_district_vintage import (
    congressional_district_label,
)
from microcosm.calibrate import (
    CalibrationHierarchy,
    HierarchyCategory,
    HierarchyGeography,
    HierarchyNode,
    TargetRegistry,
    TargetSpec,
)
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_NAME
from test_support.microcosm_build.us_batched_target_materialization import (
    _nested_frame,
)
from test_support.microcosm_diagnostics.json_schema import (
    load_strict_json,
    published_json_schema_errors,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
#: The fixture frame's households: (id, state, district), design weights 1-5.
_HOUSEHOLDS = ((1, "06", "0601"), (2, "36", "3601"), (3, "06", "0602"))
_HOUSEHOLDS += ((4, "24", "2401"), (5, "36", "3602"))


def _load_tool_module():
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_acs_local_release_loss_weights", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _geography_label(geography_id: str) -> str:
    """The label every source gives the id, as the population targets do.

    A US registry refuses one geography id with two labels (microcosm#1335).
    """

    if geography_id.startswith("0400000US"):
        return US_STATE_FIPS_TO_NAME[geography_id.removeprefix("0400000US")]
    return congressional_district_label(geography_id)


def _hierarchy(name: str, provider: str, level: str, geography_id: str):
    return CalibrationHierarchy(
        provider=HierarchyNode(id=provider, label=provider),
        category=HierarchyCategory(
            id=f"{provider}.fixture", label="Fixture", provider_id=provider
        ),
        geography=HierarchyGeography(
            id=geography_id, label=_geography_label(geography_id), level=level
        ),
        dimensions=(),
        target=HierarchyNode(id=name, label=name),
    )


def _ledger(name, family, value, unit, state, **metadata) -> TargetSpec:
    """A ledger-compiled state row with the metadata the mapping reads."""

    return TargetSpec(
        name=name,
        entity="household",
        measure=name,
        value=value,
        period=2024,
        family=family,
        source="fixture ledger feed",
        metadata={
            "measure_mode": "sum" if unit == "usd" else "indicator_sum",
            "source_measure_id": name.split(".")[-1],
            "ledger_measure_unit": unit,
            "ledger_geography_level": "state",
            "state_fips": state,
            "ledger_fact_label": f"{name} label",
            **metadata,
        },
        hierarchy=_hierarchy(name, family, "state", f"0400000US{state}"),
    )


def _district(name, value, unit, district, parent) -> TargetSpec:
    """A ``state_cd`` district row: compiler labels and rebase stamps."""

    spec = _ledger(
        name,
        "irs_soi",
        value,
        unit,
        district[:2],
        ledger_geography_level="congressional_district",
        congressional_district_geoid=district,
        ledger_geography_id=f"5001900US{district}",
        ledger_layout_groupby_value_label=f"congressional district {district}",
        ledger_fact_label=f"Congressional District {district} {name}",
        cross_grain_parent=parent,
        cross_grain_control="historic_table_2_state_vs_district_file",
        cross_grain_value_before=repr(value * 0.97),
        cross_grain_factor="1.03",
    )
    return TargetSpec(
        **{
            **spec.__dict__,
            "hierarchy": _hierarchy(
                name, "irs_soi", "congressional_district", f"5001900US{district}"
            ),
        }
    )


def _ssa_rows(state: str, recipients: float, payments: float) -> list[TargetSpec]:
    """SSA's two state SSI rows, with the metadata the compile gives them."""

    area = f"ssa_supplement.cy2024.ssi_{{}}.by_area_category.s{state}_total"
    return [
        _ledger(
            f"{area.format('recipients')}.recipient_count",
            "ssa",
            recipients,
            "count",
            state,
            target_role="ssi_recipients",
            base_variable="ssi",
        ),
        _ledger(
            f"{area.format('payments')}.payment_amount",
            "ssa",
            payments,
            "usd",
            state,
            target_role="ssi_state_payments",
            base_variable="ssi",
        ),
    ]


def _surface(module, *, with_ssa: bool = False):
    """Specs, roles and a CSR matrix shaped like the release's checkpoint.

    Each row's measure is the household's design-weighted share of a
    geography, so every value sits within a factor of two of its design
    estimate and the solve is well posed. ``with_ssa`` adds California's
    two SSA state SSI rows (microcosm#1973).
    """

    states = np.asarray([state for _id, state, _cd in _HOUSEHOLDS])
    districts = np.asarray([cd for _id, _state, cd in _HOUSEHOLDS])
    design = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0])

    def in_state(state):
        return (states == state).astype(float)

    def in_district(district):
        return (districts == district).astype(float)

    ca_agi = "irs_soi.ca.adjusted_gross_income_amount"
    ny_returns = "irs_soi.ny.return_count"
    rows = [
        (_ledger(ca_agi, "irs_soi", 6.0e5, "usd", "06"), in_state("06") * 1.5e5),
        (
            _ledger("irs_soi.ca.return_count", "irs_soi", 8.0, "count", "06"),
            in_state("06") * 2.0,
        ),
        (
            _ledger(
                "irs_soi.ny.adjusted_gross_income_amount", "irs_soi", 9.0e5, "usd", "36"
            ),
            in_state("36") * 1.0e5,
        ),
        (_ledger(ny_returns, "irs_soi", 7.0, "count", "36"), in_state("36")),
        (
            _ledger("usda_snap.ca.total_benefits", "usda_snap", 3.0e3, "usd", "06"),
            in_state("06") * 700.0,
        ),
        (
            _ledger(
                "usda_snap.ny.average_monthly_households",
                "usda_snap",
                2.0,
                "count",
                "36",
            ),
            in_state("36") * 0.3,
        ),
        (
            _ledger(
                "cms_medicaid.ca.total_medicaid_enrollment",
                "cms_medicaid",
                3.0,
                "count",
                "06",
            ),
            in_state("06") * 0.8,
        ),
        (
            _district(
                "irs_soi.cd0601.adjusted_gross_income_amount",
                1.4e5,
                "usd",
                "0601",
                ca_agi,
            ),
            in_district("0601") * 1.5e5,
        ),
        (
            _district(
                "irs_soi.cd0602.adjusted_gross_income_amount",
                4.6e5,
                "usd",
                "0602",
                ca_agi,
            ),
            in_district("0602") * 1.5e5,
        ),
        (
            _district("irs_soi.cd3601.return_count", 2.5, "count", "3601", ny_returns),
            in_district("3601"),
        ),
        (
            _district("irs_soi.cd3602.return_count", 4.5, "count", "3602", ny_returns),
            in_district("3602"),
        ),
    ]
    if with_ssa:
        recipients, payments = _ssa_rows("06", 2.2, 9.0e3)
        rows += [
            (recipients, in_state("06") * 0.5),
            (payments, in_state("06") * 2.0e3),
        ]
    admin_specs = [spec for spec, _row in rows]
    population_names = [
        "pop_state_06", "pop_state_24", "pop_state_36",
        "pop_cd_0601", "pop_cd_0602", "pop_cd_2401", "pop_cd_3601", "pop_cd_3602",
    ]  # fmt: skip
    population_rows = [
        in_state(name[-2:]) * 2.0
        if name.startswith("pop_state_")
        else in_district(name[-4:]) * 2.0
        for name in population_names
    ]
    population_values = [float(row @ design) * 1.1 for row in population_rows]
    population_specs = module.population_target_specs(
        population_names, population_values
    )
    specs = (*admin_specs, *population_specs)
    matrix = sparse.csr_array(
        np.vstack([row for _spec, row in rows] + population_rows).astype(np.float32)
    )
    records = [module.cd_surface.target_record(spec) for spec in specs]
    for record in records:
        record["role"] = "train"
        record["holdout_unit"] = None
        if record["name"].startswith("irs_soi.cd36"):
            # The NY return-count block is held out, as a hash draw would.
            record["role"] = "holdout"
            record["holdout_unit"] = "36|return"
            record["cd_population"] = 2.0
            record["state_population"] = 4.0
    return TargetRegistry(specs, country="us"), records, matrix, design


def _args(tmp_path, **overrides):
    values = dict(
        checkpoint_dir=tmp_path,
        staging_summary=tmp_path / "staging.summary.json",
        out_h5=None,
        resume=False,
        epochs=6,
        epoch_batch=3,
        max_weight_ratio=5.0,
        target_loss_cap=1.0,
        l2_lambda=0.0,
        l2_basis="record",
        mass_parametrization="projection",
        seed=0,
        families="snap,medicaid,soi",
        geographies="state,cd",
        target_family_loss_multipliers={},
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _load_release_tool_tests():
    """The release-tool tests, for their record of a current materialization."""

    spec = importlib.util.spec_from_file_location(
        "acs_local_release_tool_tests",
        Path(__file__).with_name("test_us_acs_local_release_tool.py"),
    )
    tests = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(tests)
    return tests


@pytest.fixture
def calibrate_run(monkeypatch, tmp_path):
    return _calibrate_run(monkeypatch, tmp_path)


@pytest.fixture
def calibrate_run_with_ssa(monkeypatch, tmp_path):
    return _calibrate_run(monkeypatch, tmp_path, with_ssa=True)


def _calibrate_run(monkeypatch, tmp_path, *, with_ssa: bool = False):
    """Run ``do_calibrate`` on the fixture; record every ``calibrate`` call."""

    module = _load_tool_module()
    registry, records, matrix, design = _surface(module, with_ssa=with_ssa)
    frame = _nested_frame()
    identity = {"staging_sha256": "s", "target_roles_sha256": "r"}
    monkeypatch.setattr(module, "_verify_run_identity", lambda args: identity)
    monkeypatch.setattr(
        module,
        "load_checkpoint_surface",
        lambda *_a, **_k: (frame, design, registry, records, matrix),
    )
    calls: list[dict] = []
    real_calibrate = calibrate_package.calibrate

    def spy(frame, targets, **kwargs):
        calls.append(
            {
                "names": [target.name for target in targets],
                "target_loss_weights": kwargs.get("target_loss_weights"),
            }
        )
        return real_calibrate(frame, targets, **kwargs)

    monkeypatch.setattr(calibrate_package, "calibrate", spy)

    release_tool_tests = _load_release_tool_tests()

    def run(**overrides):
        calls.clear()
        args = _args(tmp_path, **overrides)
        # A current materialization, so the stack's pre-solve refusals pass.
        release_tool_tests._record_current_materialization(module, args, identity)
        module.do_calibrate(args)
        return calls

    return SimpleNamespace(
        module=module, registry=registry, records=records, run=run, path=tmp_path
    )


def _train_specs(run):
    held = {r["name"] for r in run.records if r["role"] == "holdout"}
    return [spec for spec in run.registry.specs if spec.name not in held]


def test_the_shared_weights_reach_calibrate_on_every_batch(calibrate_run) -> None:
    calls = calibrate_run.run()
    train = _train_specs(calibrate_run)
    expected = lw.us_acs_local_target_loss_weights(train)
    assert len(calls) == 2  # 6 epochs in batches of 3
    for call in calls:
        assert call["names"] == [spec.name for spec in train]
        assert not any(name.startswith("irs_soi.cd36") for name in call["names"])
        assert np.array_equal(call["target_loss_weights"], expected)
    # Mixed rows get mixed weights: not the equal weights of before.
    assert len(np.unique(expected)) > 5
    assert expected.max() / expected.min() > 2.0
    # The surface's bases split the weight evenly; the CA district AGI block
    # shares one budget.
    bases = [lw.acs_local_target_value_basis(spec) for spec in train]
    count = sum(w for w, b in zip(expected, bases, strict=True) if b == "count")
    assert count == pytest.approx(len(train) / 2, rel=1e-12)


def test_every_calibrate_output_records_the_weights(calibrate_run) -> None:
    calibrate_run.run()
    train = _train_specs(calibrate_run)
    weights = lw.us_acs_local_target_loss_weights(train)
    digest = lw.target_loss_weights_sha256(
        [lw.target_row_name(spec) for spec in train], weights
    )
    summary = json.loads((calibrate_run.path / "calibration_summary.json").read_text())
    stamp = {
        "weighting": lw.US_ACS_LOCAL_TARGET_LOSS_WEIGHTING,
        "row_mapping": "us_acs_local.v1",
        "family_multipliers": {},
        "n_targets": len(train),
        "weights_sha256": digest,
    }
    assert summary["solver_settings"]["target_loss"] == stamp
    recorded = summary["target_loss"]
    assert {key: recorded[key] for key in stamp} == stamp
    distribution = recorded["distribution"]
    assert distribution["row_mapping"] == "us_acs_local.v1"
    assert distribution["by_basis"]["count"]["loss_share"] == pytest.approx(0.5)
    medicaid = next(
        cell
        for cell in distribution["by_family_level_basis"]
        if cell["family"] == "cms_medicaid"
    )
    assert medicaid["equal_share"] == pytest.approx(1 / len(train))
    assert medicaid["loss_share"] == pytest.approx(
        weights[[s.family == "cms_medicaid" for s in train]].sum() / weights.sum()
    )
    # Trained district groups: the CA AGI block (the NY block is held out)
    # and one pop_cd group per state; the fixture's only MD district is a
    # group of one.
    assert distribution["concept_groups"] == {
        "n_groups": 14,
        "n_district_rows": 7,
        "n_district_groups": 4,
        "n_singleton_district_groups": 1,
        "max_district_group_size": 2,
    }
    families = {cell["family"] for cell in distribution["by_family_level_basis"]}
    assert families == {"irs_soi", "usda_snap", "cms_medicaid", "census_population"}

    saved = np.load(calibrate_run.path / "weights_latest.npz")
    assert json.loads(str(saved["solver_settings"]))["target_loss"] == stamp

    assert summary["calibration_diagnostics"]["status"] == "available"
    diagnostics = json.loads(
        (calibrate_run.path / "calibration_diagnostics.json").read_text()
    )
    build = diagnostics["build"]
    assert build["target_loss_weighting"] == lw.US_ACS_LOCAL_TARGET_LOSS_WEIGHTING
    assert build["target_loss_family_multipliers"] is None
    assert build["target_loss_cap"] == 1.0
    assert build["target_loss_row_mapping"] == "us_acs_local.v1"
    assert build["target_loss_weights_sha256"] == digest
    assert build["target_loss_distribution"] == distribution
    assert diagnostics["options"]["target_loss_weights"]["kind"] == "provided"
    by_name = {
        target["target_name"]: target["target_loss_weight"]
        for target in diagnostics["targets"]
    }
    assert [by_name[spec.name] for spec in train] == pytest.approx(
        weights.tolist(), rel=1e-15
    )


def test_calibrate_diagnostics_match_the_published_json_schema(calibrate_run) -> None:
    calibrate_run.run()
    written = calibrate_run.path / "calibration_diagnostics.json"

    assert published_json_schema_errors(load_strict_json(written.read_bytes())) == []


def test_a_family_multiplier_reaches_calibrate_and_the_stamp(calibrate_run) -> None:
    calls = calibrate_run.run(target_family_loss_multipliers={"usda_snap": 4.0})
    train = _train_specs(calibrate_run)
    base = lw.us_acs_local_target_loss_weights(train)
    boosted = calls[0]["target_loss_weights"]
    snap = np.asarray([spec.family == "usda_snap" for spec in train])
    ratio = boosted / base
    assert ratio[snap] == pytest.approx(4.0 * ratio[~snap][0], rel=1e-12)
    summary = json.loads((calibrate_run.path / "calibration_summary.json").read_text())
    assert summary["target_loss"]["family_multipliers"] == {"usda_snap": 4.0}
    with pytest.raises(SystemExit, match="'ssa' matches no compiled target"):
        calibrate_run.run(target_family_loss_multipliers={"ssa": 2.0})


def test_the_ssa_state_rows_take_the_national_basis_each_its_own_group() -> None:
    """microcosm#1973: SSA's state SSI rows classify as the national release
    classifies them, recipients as counts and payments as amounts, and each
    state row is its own concept budget."""

    specs = [*_ssa_rows("06", 1.2e6, 1.1e10), *_ssa_rows("36", 6.4e5, 5.6e9)]
    bases = [lw.acs_local_target_value_basis(spec) for spec in specs]
    assert bases == [lw.fiscal_target_value_basis(spec) for spec in specs]
    assert bases == ["count", "amount", "count", "amount"]
    keys = [lw.acs_local_target_concept_budget_key(spec) for spec in specs]
    assert len(set(keys)) == len(specs)
    weights = lw.us_acs_local_target_loss_weights(specs)
    assert np.all(np.isfinite(weights)) and np.all(weights > 0)


def test_an_ssa_multiplier_reaches_calibrate_on_the_same_checkpoint(
    calibrate_run_with_ssa,
) -> None:
    """microcosm#1973: with SSA rows in the checkpoint,
    ``--target-family-loss-multiplier ssa=<value>`` weights them when
    calibrate runs again on the same materialization, and the stamp says so."""

    run = calibrate_run_with_ssa
    plain = run.run()
    train = _train_specs(run)
    ssa = np.asarray([spec.family == "ssa" for spec in train])
    assert ssa.sum() == 2
    base = lw.us_acs_local_target_loss_weights(train)
    assert np.array_equal(plain[0]["target_loss_weights"], base)

    boosted = run.run(target_family_loss_multipliers={"ssa": 3.0})[0][
        "target_loss_weights"
    ]
    ratio = boosted / base
    assert ratio[ssa] == pytest.approx(3.0 * ratio[~ssa][0], rel=1e-12)
    summary = json.loads((run.path / "calibration_summary.json").read_text())
    assert summary["target_loss"]["family_multipliers"] == {"ssa": 3.0}
    assert summary["solver_settings"]["target_loss"]["family_multipliers"] == {
        "ssa": 3.0
    }


def test_resume_keeps_the_local_weights_from_before_income_bands(calibrate_run) -> None:
    assert len(calibrate_run.run(epochs=3)) == 1
    checkpoint = calibrate_run.path / "weights_latest.npz"
    saved = dict(np.load(checkpoint))
    settings = json.loads(str(saved["solver_settings"]))
    settings["target_loss"]["weighting"] = (
        "sqrt_value_concept_budget_weighted_mape_50_50_amount_count_target_scale_cap_100pct"
    )
    saved["solver_settings"] = np.str_(json.dumps(settings, sort_keys=True))
    np.savez(checkpoint, **saved)
    # Only the second batch of three epochs remains.
    assert len(calibrate_run.run(resume=True, epochs=6)) == 1


def test_resume_refuses_weights_from_another_loss_weighting(calibrate_run) -> None:
    calibrate_run.run()
    npz = calibrate_run.path / "weights_latest.npz"
    saved = dict(np.load(npz))
    settings = json.loads(str(saved["solver_settings"]))
    # The same run resumes (here: nothing left to do).
    calibrate_run.run(resume=True)
    # A run from before the weights: its settings carry no target_loss.
    unweighted = {key: value for key, value in settings.items() if key != "target_loss"}
    for stale in (
        unweighted,
        {**settings, "target_loss": {**settings["target_loss"], "weights_sha256": "0"}},
    ):
        np.savez(
            npz,
            **{**saved, "solver_settings": np.str_(json.dumps(stale, sort_keys=True))},
        )
        with pytest.raises(SystemExit, match="different solver settings"):
            calibrate_run.run(resume=True)
    # Other multipliers are other weights.
    np.savez(npz, **saved)
    with pytest.raises(SystemExit, match="different solver settings"):
        calibrate_run.run(
            resume=True, target_family_loss_multipliers={"cms_medicaid": 2.0}
        )


def test_the_cli_parses_family_multipliers_like_the_national_release(
    tmp_path, capsys
) -> None:
    module = _load_tool_module()
    base = [
        "--stage", "calibrate",
        "--staging-h5", str(tmp_path / "s.h5"),
        "--checkpoint-dir", str(tmp_path),
        "--out-h5", str(tmp_path / "out.h5"),
    ]  # fmt: skip
    assert module._parse_args(base).target_family_loss_multipliers == {}
    args = module._parse_args(
        [
            *base,
            "--target-family-loss-multiplier",
            "usda_snap=8",
            "--target-family-loss-multiplier",
            "cms_medicaid=0.5",
        ]
    )
    assert args.target_family_loss_multipliers == {
        "usda_snap": 8.0,
        "cms_medicaid": 0.5,
    }
    for bad in (["usda_snap"], ["usda_snap=0"], ["a=2", "a=3"]):
        argv = [*base]
        for entry in bad:
            argv += ["--target-family-loss-multiplier", entry]
        with pytest.raises(SystemExit) as raised:
            module._parse_args(argv)
        assert raised.value.code == 2
    assert "--target-family-loss-multiplier" in capsys.readouterr().err


def test_a_misaligned_target_set_is_refused(calibrate_run, monkeypatch) -> None:
    module = calibrate_run.module
    real = module.cd_surface.calibration_target_set

    def reversed_set(*args, **kwargs):
        from microcosm.calibrate.target import TargetSet

        return TargetSet(list(real(*args, **kwargs))[::-1])

    monkeypatch.setattr(module.cd_surface, "calibration_target_set", reversed_set)
    with pytest.raises(SystemExit, match="not row-aligned with the training specs"):
        calibrate_run.run()


def test_the_refresh_recipe_rebuilds_the_recorded_multipliers() -> None:
    module = _load_tool_module()
    plain = shlex.split(module.release_refresh_recipe("state"))
    assert "--target-family-loss-multiplier" not in plain
    assert module._parse_args(plain[3:]).target_family_loss_multipliers == {}
    recipe = shlex.split(
        module.release_refresh_recipe(
            "state",
            target_family_loss_multipliers={"usda_snap": 4.0, "cms_medicaid": 0.5},
        )
    )
    assert module._parse_args(recipe[3:]).target_family_loss_multipliers == {
        "cms_medicaid": 0.5,
        "usda_snap": 4.0,
    }


def test_a_weighted_solve_does_not_claim_the_reviewed_concentration() -> None:
    """Finalize's ESS entry is reviewed only for the equal-weight solve."""

    module = _load_tool_module()
    base = {
        "effective_sample_size": 14_000,
        "ess_fraction": 0.009,
        "households": 1_588_854,
        "max_weight_ratio": 5.0,
        "l2_lambda": 0.0,
        "mass_parametrization": "projection",
    }
    historical = module._ess_concentration_limitation(base)
    assert historical["status"] == "reviewed_concentration"
    weighted = module._ess_concentration_limitation(
        {
            **base,
            "target_loss": {
                "weighting": lw.US_ACS_LOCAL_TARGET_LOSS_WEIGHTING,
                "row_mapping": "us_acs_local.v1",
                "family_multipliers": {"usda_snap": 2.0},
            },
        }
    )
    assert weighted["status"] == "recorded_concentration"
    assert "us_acs_local.v1" in weighted["reason"]
    assert "usda_snap" in weighted["reason"]


def test_place_pairs_share_six_county_group_budgets():
    specs = [
        _ledger(
            f"{group}.{band}.{unit}",
            "ny_place_shares",
            10.0,
            unit,
            "36",
            ledger_geography_level="county",
            cross_grain_parent=f"ny.{band}.{unit}",
            cross_grain_members=members,
        )
        for band in (200_000, 500_000, 1_000_000)
        for unit in ("count", "usd")
        for group, members in (("city", "36005,36047"), ("rest", "36001,36003"))
    ]
    mapping = lw.us_acs_local_county_loss_row_mapping(specs)
    keys = [mapping.concept_budget_key(spec) for spec in specs]
    assert keys[::2] == keys[1::2]
    assert len(set(keys)) == 6
    assert np.all(lw.target_loss_weights(specs, row_mapping=mapping) > 0)


def test_place_shares_refuse_equal_family_budget():
    with pytest.raises(ValueError, match="ny_place_shares"):
        lw.target_loss_weights_from_rows(
            [10.0],
            [lw.COUNT_BASIS],
            ["city"],
            ["ny_place_shares"],
            rule=lw.acs_local_target_weight_rule("level_family_equal_sqrt_count"),
            levels=["county"],
        )
