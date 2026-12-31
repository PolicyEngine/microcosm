"""CPS person weights and calibrated household weights for issue 880."""

import hashlib
import json
import zipfile
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import large_family as lf
from microcosm.build.us_runtime.fiscal_targets import compile_us_fiscal_target_registry
from microcosm.build.us_runtime.target_loss_weights import fiscal_target_loss_weights
from microcosm.build.us_runtime.target_sets import us_target_set_declaration
from microcosm.calibrate.target_sets import select_target_set
from test_support.microcosm_build.us_fiscal_targets import packaged_reference_facts
from tools import build_us_fiscal_refresh_release as builder
from tools import count_us_large_family_children as counter


def _people():
    rows = []
    # An 18-year-old and a child together supply each positive wage total.
    for home, unit, children, wages in (
        (1, 1, 4, 0),
        (1, 2, 5, 75_001),
        (2, 3, 3, 0),
        (3, 4, 4, 30_000),
        (4, 5, 4, 75_000),
    ):
        for i in range(children):
            rows.append((home, unit, 17 - i, int(i == 0 and wages > 0), 100 * (i + 1)))
        rows.append((home, unit, 18, max(wages - 1, 0), 900))
    return pd.DataFrame(
        rows, columns=["PH_SEQ", "SPM_ID", "A_AGE", "WSAL_VAL", "MARSUPWT"]
    )


def _archive(tmp_path, monkeypatch, people):
    pin = counter.ASEC_EDUCATION_ASSISTANCE_ARCHIVES[2023]
    path = tmp_path / "asecpub24csv.zip"
    raw = people.to_csv(index=False).encode()
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(pin.member, raw)
    pin = replace(
        pin,
        member_sha256=hashlib.sha256(raw).hexdigest(),
        zip_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rows=len(people),
    )
    monkeypatch.setitem(counter.ASEC_EDUCATION_ASSISTANCE_ARCHIVES, 2023, pin)
    return path


def test_archive(tmp_path, monkeypatch):
    path = _archive(tmp_path, monkeypatch, _people())
    out = tmp_path / "counts.json"
    counter.main(["--archive", str(path), "--out", str(out)])
    data = json.loads(out.read_bytes())
    survey = data["surveys"]["2024"]
    assert survey["counts"] == data["average"] == [10, 20, 15]
    assert survey["records"] == [4, 8, 5]
    assert survey["families"] == [1, 2, 1]
    assert survey["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "field,value", [("WSAL_VAL", None), ("WSAL_VAL", -1), ("PH_SEQ", 2)]
)
def test_invalid_records(tmp_path, monkeypatch, field, value):
    people = _people()
    people.loc[0, field] = value
    with pytest.raises(ValueError, match="wage|two homes"):
        counter.count_archive(_archive(tmp_path, monkeypatch, people))


def test_pins(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="year"):
        counter.count_archive(tmp_path / "asecpub99csv.zip")
    path = _archive(tmp_path, monkeypatch, _people())
    pins = counter.ASEC_EDUCATION_ASSISTANCE_ARCHIVES
    for field, error in (("zip_sha256", "archive"), ("member_sha256", "person")):
        with monkeypatch.context() as patch:
            patch.setitem(pins, 2023, replace(pins[2023], **{field: "0" * 64}))
            with pytest.raises(ValueError, match=error):
                counter.count_archive(path)


def _compile(**options):
    return compile_us_fiscal_target_registry(packaged_reference_facts(), **options)


def test_switch_identity():
    argv = ["--ledger-facts", "facts.jsonl", "--out", "release"]
    off = builder._large_family_settings(builder._parse_args(argv))
    on = builder._large_family_settings(
        builder._parse_args([*argv, "--large-family-targets"])
    )
    assert off == {}
    assert on == {"large_family_targets": True}
    baseline = _compile(**off)
    assert (
        baseline.version
        == _compile(large_family_targets=False).version
        == "198b8978a413"
    )
    enabled = _compile(**on)
    assert enabled.version != baseline.version
    assert builder._without_opt_in_target_families(enabled).version == baseline.version
    specs = enabled.specs[-3:]
    assert [s.value for s in specs] == [2_281_052, 3_045_266, 5_006_404]
    assert all(s.metadata["geography_level"] == "country" for s in specs)
    weights = fiscal_target_loss_weights(enabled)[-3:]
    np.testing.assert_allclose(
        weights / weights[0], np.sqrt([s.value / specs[0].value for s in specs])
    )


def test_average_and_asset_identity(monkeypatch):
    old = _compile(large_family_targets=True)
    data, _ = lf.reviewed_counts()
    data["surveys"]["2024"]["counts"][0] += 3
    monkeypatch.setattr(
        lf, "ASSET", SimpleNamespace(read_bytes=lambda: json.dumps(data).encode())
    )
    with pytest.raises(ValueError, match="average"):
        _compile(large_family_targets=True)
    data["average"][0] += 1
    new = _compile(large_family_targets=True)
    assert new.specs[-3].value == 2_281_053
    assert new.version != old.version


def test_modes():
    rows = _compile(large_family_targets=True).specs[-3:]
    kept, _ = builder._select_target_surface(rows, "national_state")
    assert tuple(kept) == tuple(rows)
    for mode in ("state", "full", "state_cd", "state_county"):
        local = us_target_set_declaration("local", mode)
        assert not select_target_set(local, rows).specs


def test_households_and_tax_copies():
    people = _people()
    # A tax-file copy of home 3 has its own wages and distinct current IDs.
    copy = people[people.PH_SEQ == 3].copy()
    copy["PH_SEQ"] = 5
    copy["SPM_ID"] = 6
    copy.loc[copy.A_AGE == 18, "WSAL_VAL"] = 90_000
    people = pd.concat([people, copy], ignore_index=True)
    person = people.rename(
        columns={
            "PH_SEQ": "person_household_id",
            "SPM_ID": "person_spm_unit_id",
            "A_AGE": "age",
            "WSAL_VAL": "employment_income_before_lsr",
        }
    )
    person["person_tax_unit_id"] = person.index
    homes = [5, 1, 2, 4, 3]
    tables = {"person": person, "household": pd.DataFrame({"household_id": homes})}
    frame = SimpleNamespace(
        table=tables.__getitem__,
        weights_for=lambda entity: SimpleNamespace(values=np.array([1, 2, 3, 4, 5])),
    )
    expected = []
    for home in homes:
        counts = [0, 0, 0]
        for _, family in people[people.PH_SEQ == home].groupby("SPM_ID"):
            n = sum(age <= 17 for age in family.A_AGE)
            wages = sum(family.WSAL_VAL)
            if n >= 4:
                counts[0 if wages < 30000 else 2 if wages > 75000 else 1] += n
        expected.append(counts)
    result = lf.household_counts(frame)[lf.BANDS].to_numpy()
    np.testing.assert_array_equal(result, expected)
    assert result[1].tolist() == [4, 0, 5]
    assert result[0].tolist() == [0, 0, 4]
    for enabled in (False, True):
        registry = _compile(large_family_targets=enabled)
        summary = lf.build_summary(
            frame, registry, fiscal_target_loss_weights(registry)
        )
        assert "86.57%" in summary  # 58 qualifying children out of 67
        assert (
            "8/2281052" in summary
            and "36/3045266" in summary
            and "14/5006404" in summary
        )


@pytest.mark.parametrize("fault", ["wage", "blank", "age", "family", "column"])
def test_summary_never_stops_a_build(fault):
    person = pd.DataFrame(
        {
            "person_household_id": 1,
            "person_spm_unit_id": [1.0, 1.0],
            "age": [40, 5],
            "employment_income_before_lsr": [10.0, 0.0],
        }
    )
    if fault == "wage":
        person.loc[0, "employment_income_before_lsr"] = np.nan
    elif fault in ("blank", "age"):
        column = "age" if fault == "age" else "employment_income_before_lsr"
        person[column] = person[column].astype(object)
        person.loc[0, column] = pd.NA
    elif fault == "family":
        person.loc[0, "person_spm_unit_id"] = np.nan
    else:
        person = person.drop(columns="employment_income_before_lsr")
    tables = {"person": person, "household": pd.DataFrame({"household_id": [1]})}
    frame = SimpleNamespace(table=tables.__getitem__)
    registry = _compile()
    line = lf.build_summary(frame, registry, fiscal_target_loss_weights(registry))
    assert "not counted" in line
    with pytest.raises((KeyError, ValueError)):
        lf.household_counts(frame)


def test_reviewed_support_is_complete():
    surveys = lf.reviewed_counts()[0]["surveys"]
    for survey in surveys.values():
        assert len(survey["records"]) == len(survey["families"]) == 3
        assert all(
            r >= 4 * f > 0
            for r, f in zip(survey["records"], survey["families"], strict=True)
        )


def test_comparison_discloses_both_directions():
    from microcosm.build.us_runtime.stored_builds import national_limits

    common = dict(engine="test", diagnostics={}, loss_cap=10)
    off = SimpleNamespace(build_manifest={}, **common)
    on = SimpleNamespace(
        build_manifest={"calibration": {"large_family_targets": True}}, **common
    )
    assert national_limits(off, off, [], []) == []
    assert "reference False, candidate True" in national_limits(on, off, [], [])[0]
    assert "reference True, candidate False" in national_limits(off, on, [], [])[0]


def test_national_dispatch(monkeypatch):
    person = _people().rename(
        columns={
            "PH_SEQ": "person_household_id",
            "SPM_ID": "person_spm_unit_id",
            "A_AGE": "age",
            "WSAL_VAL": "employment_income_before_lsr",
        }
    )
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": [1, 2, 3, 4], "state_fips": 6}),
    }
    frame = SimpleNamespace(table=tables.__getitem__, n=lambda entity: 4)
    monkeypatch.setattr(builder, "SOI_VARIABLE_MAP", {})
    monkeypatch.setattr(
        builder, "_tax_unit_to_household_positions", lambda f: np.arange(4)
    )
    monkeypatch.setattr(builder, "_household_values", lambda **kwargs: np.zeros(4))

    def calculate(simulation, variable):
        return np.array(["SINGLE"] * 4) if variable == "filing_status" else np.zeros(4)

    monkeypatch.setattr(builder, "_calculate_array", calculate)
    specs = _compile(large_family_targets=True).specs[-3:]
    columns = builder._base_simulation_household_columns(
        frame, specs, simulation=object(), system=SimpleNamespace(variables={})
    )
    assert [columns[s.measure].tolist() for s in specs] == [
        [4, 0, 0, 0],
        [0, 0, 4, 4],
        [5, 0, 0, 0],
    ]
