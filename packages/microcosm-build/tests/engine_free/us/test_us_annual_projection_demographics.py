"""Replay local projection cells, age groups and population pins."""

import json
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build import us_annual_static_aging as aging
from test_support.microcosm_build.us_annual_local import (
    CBO_GROWTH,
    LOCAL_FILE,
    install_engine_stand_ins,
    local_build_kwargs,
    read_tables,
    sha256,
    write_cbo_csv,
    write_ssa_csv,
)
from tools.us_annual_projection_demographics import check_demographics


@pytest.fixture(scope="module")
def projection(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        install_engine_stand_ins(patch)
        kwargs = local_build_kwargs(
            tmp_path_factory.mktemp("age_groups"),
            person_columns={"age": [17, 18, 64, 65, 82, 85, 9]},
        )
        manifest = aging.build_annual_static_aging(**kwargs, years=[2026])
    output = kwargs["output_dir"]
    base = read_tables(kwargs["base_artifact_root"] / LOCAL_FILE)
    annual = read_tables(output / "microcosm_us_2026_acs_local.h5")
    return base, annual, manifest, output / "projection_2026.json"


@pytest.fixture
def receipt(projection):
    return json.loads(projection[-1].read_text())


def test_age_groups_sum_both_sexes_at_the_boundaries(projection, receipt):
    base, annual, manifest, _ = projection
    evidence = {}
    check_demographics(
        base,
        base,
        manifest,
        2024,
        None,
        0,
        evidence,
        None,
        max_age_group_relative_error=0,
        require_no_skipped_cells=True,
    )
    assert evidence["no_skipped_cells"]["status"] == "not_run"
    assert evidence["age_groups"]["status"] == "passed"
    assert evidence["age_groups"]["total"] == {
        "observed": 655.5,
        "target": 655.5,
        "relative_error": 0,
    }

    args = base, annual, manifest, 2026, receipt, 0.2
    check_demographics(*args, evidence, None, max_age_group_relative_error=0.2)
    groups = evidence["age_groups"]
    assert groups["status"] == "passed"
    a, b, c, d, e = annual["household"]["household_weight"]
    for group, observed, original in (
        ("under_18", a + e, 184),
        ("18_to_64", 2 * b, 161),
        ("65_plus", c + 2 * d, 310.5),
        ("total", a + 2 * b + c + 2 * d + e, 655.5),
    ):
        target = original * 1.01**2
        assert groups[group] == pytest.approx(
            {
                "observed": observed,
                "target": target,
                "relative_error": abs(observed - target) / target,
            }
        )
    worst = max(
        row["relative_error"] for name, row in groups.items() if name != "status"
    )
    check_demographics(*args, {}, None, max_age_group_relative_error=worst)
    with pytest.raises(ValueError, match="Age group"):
        check_demographics(
            *args, evidence, None, max_age_group_relative_error=math.nextafter(worst, 0)
        )
    assert evidence["age_groups"]["status"] == "failed"


@pytest.mark.parametrize(
    ("group_limit", "failure"),
    [(None, "demographic_fit .* achieved"), (0, "Age group under_18 achieved")],
)
def test_nan_relative_error_fails(projection, monkeypatch, group_limit, failure):
    base, _, manifest, _ = projection
    args = base, base, manifest, 2024, None, 0
    monkeypatch.setattr(
        "tools.us_annual_projection_demographics._relative_error", lambda *_: math.nan
    )
    with pytest.raises(ValueError, match=failure):
        check_demographics(*args, {}, None, max_age_group_relative_error=group_limit)


def test_nan_after_a_finite_error_records_no_maximum(projection, monkeypatch):
    base, _, manifest, _ = projection
    errors = iter([0.0])
    monkeypatch.setattr(
        "tools.us_annual_projection_demographics._relative_error",
        lambda *_: next(errors, math.nan),
    )
    evidence = {}
    with pytest.raises(ValueError, match="demographic_fit .* achieved"):
        check_demographics(base, base, manifest, 2024, None, 0, evidence, None)
    assert evidence["demographic_fit"][0]["relative_error"] == 0
    assert evidence["max_relative_error"] is None


@settings(deadline=None)
@given(st.floats(0.25, 1.75), st.booleans(), st.booleans())
def test_unset_demographic_options_do_not_reject_permitted_shifts(
    projection, scale, skipped, zero_source
):
    base, _, manifest, path = projection
    receipt = json.loads(path.read_text())
    household = base["household"]
    annual = base.copy()
    annual["household"] = household.assign(
        household_weight=household["household_weight"] * scale
    )
    # Each occupied cell contains one person, so the replay stays exact.
    for row in receipt["demographic_fit"]:
        row["achieved"] = row["base"] * scale
    cells = [{"cell": "(17, False)", "margin": "demographic"}]
    receipt["skipped_cells"] = cells if skipped else []
    receipt["zero_source_cells"] = cells if zero_source else []
    evidence = {}
    check_demographics(base, annual, manifest, 2026, receipt, 1, evidence, None)
    assert evidence["age_groups"]["status"] == "not_run"
    assert evidence["no_skipped_cells"]["status"] == "not_run"


@pytest.mark.parametrize("field", ["skipped_cells", "zero_source_cells"])
def test_empty_cell_lists_required_only_when_requested(projection, receipt, field):
    base, annual, manifest, _ = projection
    args = base, annual, manifest, 2026, receipt, 0.2
    receipt.update(skipped_cells=[], zero_source_cells=[])
    receipt[field] = [{"cell": "(17, False)", "margin": "demographic"}]
    evidence = {}
    check_demographics(*args, evidence, None)
    assert evidence["age_groups"]["status"] == "not_run"
    assert evidence["no_skipped_cells"]["status"] == "not_run"
    assert evidence[field] == receipt[field]
    with pytest.raises(ValueError, match=field):
        check_demographics(*args, evidence, None, require_no_skipped_cells=True)
    assert evidence["no_skipped_cells"]["status"] == "failed"
    assert evidence[field] == receipt[field]
    receipt.pop(field)
    with pytest.raises(ValueError, match=field):
        check_demographics(*args, {}, None, require_no_skipped_cells=True)
    receipt[field] = []
    check_demographics(*args, evidence, None, require_no_skipped_cells=True)
    assert evidence["no_skipped_cells"]["status"] == "passed"
    assert evidence["skipped_cells"] == evidence["zero_source_cells"] == []


@pytest.mark.parametrize("field", ["base", "target", "achieved"])
def test_demographic_cell_replay_rejects_one_ulp(projection, receipt, field):
    base, annual, manifest, _ = projection
    args = base, annual, manifest, 2026, receipt, 0.2
    check_demographics(*args, {}, None)
    row = next(row for row in receipt["demographic_fit"] if row[field] > 0)
    row[field] = math.nextafter(row[field], math.inf)
    with pytest.raises(ValueError, match=f"demographic_fit .*receipt {field}"):
        check_demographics(*args, {}, None)


def test_cbo_marital_cells_and_their_pins(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(
        tmp_path, person_columns={"A_MARITL": [1, 1, 7, 4, 1, 1, 7]}
    )
    for key in ("epochs", "ssa_csv", "ssa_sha256"):
        del kwargs[key]

    # Substitute small files at the actual registered paths and pin their bytes.
    checkout = tmp_path / "chronicle"
    pins = aging.SS_AREA_POPULATION_PINS
    registrations = {}
    for name, write in (("ssa", write_ssa_csv), ("cbo", write_cbo_csv)):
        entry = dict(pins["registrations"][name])
        path = checkout / entry["path"]
        path.parent.mkdir(parents=True)
        write(path)
        entry.update(size_bytes=path.stat().st_size, sha256=sha256(path))
        registrations[name] = entry
        (checkout / entry["manifest_path"]).write_text(
            json.dumps({**entry, "files": {entry["file_key"]: entry}})
        )
    monkeypatch.setattr(
        aging, "SS_AREA_POPULATION_PINS", {**pins, "registrations": registrations}
    )
    monkeypatch.setattr(
        aging, "CBO_JANUARY_2026_SHA256", registrations["cbo"]["sha256"]
    )
    manifest = aging.build_annual_static_aging(
        **kwargs,
        years=[2026],
        aging_method="raking",
        chronicle_root=checkout,
        demographic_source="cbo",
        marital_margin=True,
    )
    output = kwargs["output_dir"]
    base = read_tables(kwargs["base_artifact_root"] / LOCAL_FILE)
    projected = read_tables(output / "microcosm_us_2026_acs_local.h5")
    receipt = json.loads((output / "projection_2026.json").read_text())
    moved = checkout.rename(tmp_path / "relocated")
    evidence = {}
    check_demographics(
        base,
        projected,
        manifest,
        2026,
        receipt,
        1e-8,
        evidence,
        moved,
        max_age_group_relative_error=1e-8,
    )
    assert evidence["max_relative_error"] <= 1e-8
    assert evidence["age_groups"]["total"]["target"] == pytest.approx(
        655.5 * CBO_GROWTH**2
    )
    assert set(evidence["inputs"]) == {"ssa", "cbo", "vintage_cbo"}
    # The 82-year-old woman falls in the 80-84 cell and the 75+ marital band.
    widowed = next(
        row
        for row in evidence["marital_fit"]
        if row["_ssa_marital_status"] == "widowed" and row["base"]
    )
    assert widowed["_ssa_marital_band"] == 75
    assert widowed["target"] == pytest.approx(200.0 * CBO_GROWTH**2)

    receipt["marital_fit"][0]["achieved"] += 1
    with pytest.raises(ValueError, match="marital_fit .*receipt achieved"):
        check_demographics(base, projected, manifest, 2026, receipt, 1e-8, {}, moved)

    # Even the base-year check has to authenticate and parse the population.
    cbo = moved / registrations["cbo"]["path"]
    cbo.write_bytes(b"x" + cbo.read_bytes()[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        check_demographics(base, base, manifest, 2024, None, 0, {}, moved)
