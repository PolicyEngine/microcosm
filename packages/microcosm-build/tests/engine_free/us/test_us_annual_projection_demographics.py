"""Acceptance replays a local projection from a relocated Chronicle checkout."""

import json

import pytest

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
    check_demographics(base, projected, manifest, 2026, receipt, 1e-8, evidence, moved)
    assert evidence["max_relative_error"] <= 1e-8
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
