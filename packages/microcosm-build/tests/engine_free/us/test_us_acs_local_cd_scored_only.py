"""The scored-only district measures of the ``state_cd`` surface (microcosm#1731).

A district row trains unless an open issue or pull request says that the row
and the household measure count different things. Otherwise it is compiled
and scored in every run, and never trained; its state row trains (ruled on 10
December 2026). The ``scored_only_district_measures`` register of
``us/fiscal_target_registers.json`` lists those measures. These tests check
the pass that gives their district rows the scored-only role before the
hold-out draw, the draw and the training target set that leave them out,
their score against the pro-rata baseline, and the evidence that says which
rows were scored only and why.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from microcosm.build.target_holdouts import ROLE_HOLDOUT, ROLE_SCORED_ONLY, ROLE_TRAIN
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

#: A register in the packaged form: measure id -> (reason, references). Its
#: income tax entry is the packaged register's before microcosm#2121 bound
#: the rows to Form 1040 line 22.
REGISTER = {
    "income_tax_liability_amount": ("line 22", ("microcosm#1539",)),
    "net_capital_gains_returns": (
        "line 7",
        ("docs/us-soi-capital-gains-concepts.md",),
    ),
    "wages_salaries_amount": ("line 1z", ("microcosm#1191",)),
}
MEASURES = (
    "adjusted_gross_income",
    "net_capital_gains_returns",
    "net_capital_gains_amount",
    "income_tax_liability_amount",
    "wages_salaries_returns",
)
DISTRICTS = (("0601", 70.0, 50.0), ("0602", 30.0, 50.0))


def _load_tool_module():
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location("build_us_acs_local_release", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def module():
    return _load_tool_module()


def _records(state: str = "06") -> list[dict]:
    """A state's row and two district rows of each measure, and a district
    population row, in California unless ``state`` names another state. The
    capital gains returns and the income tax amount are on the register; the
    capital gains amount shares the returns' concept family but is not. The
    register's wages amount has no row, and the wage returns share its family
    but are not on the register."""

    records = []
    for measure in MEASURES:
        parent = f"state_{state}_{measure}"
        records.append(
            {
                "name": parent,
                "value": 100.0,
                "family": "irs_soi",
                "geography_level": "state",
                "state_fips": state,
                "source_measure_id": measure,
            }
        )
        for district, value, population in DISTRICTS:
            geoid = state + district[2:]
            records.append(
                {
                    "name": f"cd_{geoid}_{measure}",
                    "value": value,
                    "family": "irs_soi",
                    "geography_level": "congressional_district",
                    "state_fips": state,
                    "congressional_district_geoid": geoid,
                    "source_measure_id": measure,
                    "cross_grain_parent": parent,
                    "cd_population": population,
                    "state_population": 100.0,
                }
            )
    records.append(
        {
            "name": f"pop_cd_{state}01",
            "value": 50.0,
            "family": "ladder_population",
            "geography_level": "congressional_district",
            "congressional_district_geoid": f"{state}01",
        }
    )
    return records


def _scored_names(state: str = "06") -> set[str]:
    return {
        f"cd_{state}{district[2:]}_{measure}"
        for district, _value, _population in DISTRICTS
        for measure in ("net_capital_gains_returns", "income_tax_liability_amount")
    }


def _matrix(records: list[dict]) -> sparse.csr_array:
    """Household 0 lives in 0601 and household 1 in 0602; each counts 1."""

    rows = []
    for record in records:
        district = record.get("congressional_district_geoid")
        rows.append([1, 0] if district == "0601" else [0, 1] if district else [1, 1])
    return sparse.csr_array(np.asarray(rows, dtype=np.float32))


def test_the_pass_gives_the_listed_district_rows_the_scored_only_role(
    module,
) -> None:
    records = _records()
    receipt = module.cd_surface.assign_scored_only_roles(records, REGISTER)

    by_name = {record["name"]: record for record in records}
    assert {
        record["name"] for record in records if record.get("role") == ROLE_SCORED_ONLY
    } == _scored_names()
    assert (
        by_name["cd_0601_income_tax_liability_amount"]["holdout_unit"]
        == "06|income_tax_liability"
    )
    assert (
        by_name["cd_0602_net_capital_gains_returns"]["holdout_unit"]
        == "06|net_capital_gains"
    )
    # The state rows of a listed measure, and the district rows of a measure
    # off the register, are left for the draw.
    for name in (
        "state_06_income_tax_liability_amount",
        "cd_0601_net_capital_gains_amount",
        "cd_0601_wages_salaries_returns",
    ):
        assert "role" not in by_name[name]
    assert receipt == {
        "register": "scored_only_district_measures",
        "scored_only_targets": 4,
        "scored_only_units": 2,
        "measures": {
            "income_tax_liability_amount": {
                "targets": 2,
                "units": 1,
                "reason": "line 22",
                "references": ["microcosm#1539"],
            },
            "net_capital_gains_returns": {
                "targets": 2,
                "units": 1,
                "reason": "line 7",
                "references": ["docs/us-soi-capital-gains-concepts.md"],
            },
            "wages_salaries_amount": {
                "targets": 0,
                "units": 0,
                "reason": "line 1z",
                "references": ["microcosm#1191"],
            },
        },
        "measures_without_rows": ["wages_salaries_amount"],
    }
    json.dumps(receipt)


def test_the_draw_never_sees_a_scored_only_row(module) -> None:
    # California's units of the listed measures hash above 0.5, the largest
    # fraction the district draw takes; Colorado's income tax unit hashes
    # below it.
    cd_surface = module.cd_surface
    records = _records("08")
    scored = _scored_names("08")
    cd_surface.assign_scored_only_roles(records, REGISTER)
    before = [dict(record) for record in records if record["name"] in scored]
    receipt = cd_surface.assign_target_roles(records, fraction=0.5)
    reference = _records("08")
    unscored = cd_surface.assign_target_roles(reference, fraction=0.5)

    assert [record for record in records if record["name"] in scored] == before
    # The draw is per unit, so every other row gets the role it gets without
    # the pass.
    for record, other in zip(records, reference, strict=True):
        if record["name"] not in scored:
            assert record == other
    # The income tax unit leaves the draw; the capital gains unit stays,
    # through the amount, which is not on the register. At this fraction
    # the draw holds the income tax unit when the pass has not run.
    assert "08|income_tax_liability" in unscored["held_unit_keys"]
    assert receipt["eligible_targets"] == unscored["eligible_targets"] - 4
    assert receipt["eligible_units"] == unscored["eligible_units"] - 1
    assert receipt["held_units"] == unscored["held_units"] - 1
    assert "08|income_tax_liability" not in receipt["held_unit_keys"]
    assert receipt["held_targets"] == sum(
        record["role"] == ROLE_HOLDOUT for record in records
    )


def test_the_training_target_set_leaves_the_scored_only_rows_out(module) -> None:
    cd_surface = module.cd_surface
    records = _records()
    cd_surface.assign_scored_only_roles(records, REGISTER)
    cd_surface.assign_target_roles(records, fraction=0.0)
    for record in records:
        record.setdefault("period", 2023)
        record.setdefault("source", "test")

    target_set = cd_surface.calibration_target_set(records, _matrix(records), 2)

    names = [target.name for target in target_set.targets]
    assert names == [
        record["name"] for record in records if record["role"] == ROLE_TRAIN
    ]
    assert not set(names) & _scored_names()
    assert [
        records[index]["name"] for index in cd_surface.scored_only_rows(records)
    ] == [record["name"] for record in records if record["name"] in _scored_names()]
    assert cd_surface.holdout_rows(records) == []


def test_the_scored_only_rows_are_scored_against_the_pro_rata_baseline(
    module,
) -> None:
    cd_surface = module.cd_surface
    records = _records()
    receipt = cd_surface.assign_scored_only_roles(records, REGISTER)
    cd_surface.assign_target_roles(records, fraction=0.0)
    matrix = _matrix(records)
    weights = {
        "design_weights": np.asarray([50.0, 50.0]),
        "final_weights": np.asarray([70.0, 30.0]),
        "cap": 1.0,
    }

    scored = cd_surface.score_cd_scored_only(
        records, matrix, receipt=receipt, **weights
    )

    # The receipt heads the score: which measures were scored only, and why.
    assert list(scored)[:7] == [
        "report_only",
        "register",
        "scored_only_targets",
        "scored_only_units",
        "measures",
        "measures_without_rows",
        "n_targets",
    ]
    assert scored["report_only"] is True
    assert scored["measures"]["income_tax_liability_amount"]["references"] == [
        "microcosm#1539"
    ]
    assert scored["n_targets"] == 4
    assert scored["calibrated"]["mean_abs_rel_error"] == pytest.approx(0.0)
    assert scored["pro_rata_baseline"]["mean_abs_rel_error"] == pytest.approx(
        (20 / 70 + 20 / 30) / 2
    )
    assert scored["calibrated_beats_pro_rata_share"] == 1.0
    assert set(scored["by_family"]) == {"income_tax_liability", "net_capital_gains"}
    assert {row["name"] for row in scored["targets"]} == _scored_names()
    assert {row["unit"] for row in scored["targets"]} == {
        "06|income_tax_liability",
        "06|net_capital_gains",
    }
    json.dumps(scored)
    # Apart from the random holdout, which holds nothing here.
    held = cd_surface.score_cd_holdout(records, matrix, **weights)
    assert held == {"report_only": True, "n_targets": 0}


def test_a_listed_district_row_without_a_state_parent_is_refused(module) -> None:
    records = _records()
    orphan = next(
        record
        for record in records
        if record["name"] == "cd_0602_income_tax_liability_amount"
    )
    orphan["cross_grain_parent"] = ""
    with pytest.raises(ValueError, match="names no state parent"):
        module.cd_surface.assign_scored_only_roles(records, REGISTER)


def test_the_packaged_register_is_read_when_none_is_given(module) -> None:
    from microcosm.build.us_runtime.fiscal_targets import (
        US_FISCAL_TARGET_SCORED_ONLY_DISTRICT_MEASURES,
    )

    receipt = module.cd_surface.assign_scored_only_roles(_records())
    assert set(receipt["measures"]) == set(
        US_FISCAL_TARGET_SCORED_ONLY_DISTRICT_MEASURES
    )
    # The packaged register also lists the wage returns, and not the income
    # tax amount, whose rows train since microcosm#2121.
    assert receipt["scored_only_targets"] == 4
    assert receipt["measures"]["wages_salaries_returns"]["targets"] == 2
    for entry in receipt["measures"].values():
        assert entry["reason"]
        assert entry["references"]


def test_the_limitation_names_the_scored_only_measures(module) -> None:
    receipt = module.cd_surface.assign_scored_only_roles(_records(), REGISTER)
    materialize_rss = {
        "soi_mode": "state_cd",
        "soi_surface": {"factor_by_measure": {}},
        "cd_holdout": {},
        "cd_scored_only": receipt,
    }
    limitations = {
        entry["id"]: entry
        for entry in module.state_cd_reviewed_limitations(materialize_rss)
    }
    entry = limitations["cd_soi_scored_only_measures"]
    assert entry["status"] == "reviewed_construction"
    assert entry["calibration_blocker"] is False
    assert entry["reason"].startswith("4 district SOI targets")
    assert entry["measures"] == receipt["measures"]
    # A receipt without the pass (another mode's) adds no entry.
    del materialize_rss["cd_scored_only"]
    assert "cd_soi_scored_only_measures" not in {
        entry["id"] for entry in module.state_cd_reviewed_limitations(materialize_rss)
    }


def test_later_stages_refuse_a_state_cd_checkpoint_without_the_pass(
    module, tmp_path
) -> None:
    staging = tmp_path / "staging.h5"
    staging.write_bytes(b"staging")
    identity = {
        "soi_mode": "state_cd",
        "staging_sha256": hashlib.sha256(b"staging").hexdigest(),
        "engine_versions": {"policyengine_us": module._installed_engine_version()},
    }
    (tmp_path / "run_identity.json").write_text(json.dumps(identity))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps({"output": {"sha256": identity["staging_sha256"]}})
    )
    args = SimpleNamespace(
        checkpoint_dir=tmp_path, staging_h5=staging, staging_summary=None
    )
    with pytest.raises(SystemExit, match="without cd_scored_only"):
        module._verify_run_identity(args)

    identity["cd_scored_only"] = {"register": "scored_only_district_measures"}
    (tmp_path / "run_identity.json").write_text(json.dumps(identity))
    assert module._verify_run_identity(args) == identity
    # Another mode never ran the pass, so it records none.
    (tmp_path / "run_identity.json").write_text(
        json.dumps({**identity, "soi_mode": "state", "cd_scored_only": None})
    )
    assert module._verify_run_identity(args)["cd_scored_only"] is None
    del identity["cd_scored_only"]
    (tmp_path / "run_identity.json").write_text(
        json.dumps({**identity, "soi_mode": "full"})
    )
    assert module._verify_run_identity(args)["soi_mode"] == "full"
