import ast
import hashlib
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import heating_cost as cost
from test_support.microcosm_build.us_acs_local_obbba_inputs import acs_frame
from tools.build_us_heating_cost_reference import build, main


def homes(n):
    return pd.DataFrame(
        dict(state_fips=6, TEN=3, BLD=2, FS=1, HFL=1, ELEFP=1, GASFP=4, FULFP=3),
        index=range(n),
    )


def test_bills():
    h = homes(14)
    h["HFL"] = [1, 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 9]
    h["GASFP"] = [4, 2, 2, 1, 3, 4] + [3] * 8
    h.loc[[2, 6, 10, 13], "ELEFP"] = 3
    h.loc[9, "FULFP"] = 2
    survey = cost.survey(h)
    assert survey.heating.tolist() == [1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0]
    assert survey.heating_or_electricity.tolist() == survey.heating.tolist()[:-1] + [
        True
    ]


def test_chunked_reference_and_unknown_limit(tmp_path, monkeypatch):
    path = tmp_path / "csv_hus.zip"
    out = tmp_path / "shares.csv"
    h = (
        homes(202)
        .rename(columns={"state_fips": "STATE"})
        .assign(WGTP=1, NP=1, TYPEHUGQ=1)
    )
    h.loc[0, "HFL"] = np.nan
    h.loc[1, ["WGTP", "HFL", "ELEFP"]] = [198, 9, 3]
    h.loc[200, "NP"] = 0
    h.loc[201, "TYPEHUGQ"] = 2

    def archive():
        with ZipFile(path, "w") as z:
            for key, part in zip("ab", [h.iloc[:100], h.iloc[100:]], strict=True):
                z.writestr(f"psam_hus{key}.csv", part.to_csv(index=False))
        monkeypatch.setattr(
            cost, "ARCHIVE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
        )

    archive()
    build(path, out, chunksize=51)
    result = pd.read_csv(out)
    assert result["count"].tolist() == [199] * 3
    assert result.heating.tolist() == [0.5] * 3
    assert result.heating_or_electricity.tolist() == [1] * 3
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["unknown_and_occupied_by_state"]["6"] == {"size": 200, "sum": 1}
    h.loc[1, "STATE"] = 12
    archive()
    with pytest.raises(ValueError, match="0.5%"):
        build(path, out)


def test_sparse_fallback_and_draw_order():
    table = pd.DataFrame(
        [[6, 3, 2, 1, 49, 0.0], [6, 3, 0, 1, 50, 1.0], [0, 3, 0, 1, 99, 0.0]],
        columns=[*cost.KEYS, "count", "heating"],
    ).set_index(cost.KEYS)
    x = cost.survey(homes(100))
    keys = np.arange(100) % 50
    assert cost.draw(x, keys, table, "heating").all()
    table.loc[(6, 3, 0, 1), "count"] = 49
    assert not cost.draw(x, keys, table, "heating").any()
    table.loc[(6, 3, 2, 1), ["count", "heating"]] = [50, 0.5]
    values = cost.draw(x, keys, table, "heating")
    assert 0 < values.sum() < 100
    np.testing.assert_array_equal(values[:50], values[50:])
    np.testing.assert_array_equal(
        values, cost.draw(x, keys[::-1], table, "heating")[::-1]
    )


def test_settings_and_conflicts(monkeypatch, tmp_path):
    frame = acs_frame()
    monkeypatch.setattr(cost, "REFERENCE", tmp_path / "missing.csv")
    assert cost.with_heating_cost(frame, "off") is frame
    assert cost.identity("off") == {}
    for mode in cost.MODES[1:]:
        with pytest.raises(ValueError, match="build_us_heating_cost_reference.py"):
            cost.with_heating_cost(frame, mode)
        with pytest.raises(ValueError, match="Expected complete"):
            cost.validate(frame, mode)
        for old in ({}, {"heating_cost": cost.MODES[3 - cost.MODES.index(mode)]}):
            with pytest.raises(ValueError, match="checkpoint"):
                cost.require_mode(old, mode)
        for name in cost.OTHER:
            bad = frame.with_columns("spm_unit", **{name: np.zeros(48)})
            with pytest.raises(ValueError, match="Conflicting"):
                cost.with_heating_cost(bad, mode)
    with pytest.raises(ValueError, match="Unexpected"):
        cost.validate(frame.with_columns("spm_unit", **{cost.FLAG: np.ones(48)}), "off")


def test_spm_units_and_group_quarters(monkeypatch):
    f = acs_frame()
    h = f.table("household").assign(SERIALNO=lambda t: t.household_id.astype(str))
    h = h.assign(**homes(48).drop(columns="state_fips"))
    p = f.table("person").copy()
    p.loc[1, "person_spm_unit_id"] = 49
    f = f.replace_tables(
        household=h, person=p, spm_unit=pd.DataFrame({"spm_unit_id": range(1, 50)})
    )
    monkeypatch.setattr(cost, "reference", lambda: None)
    result = cost.with_heating_cost(f, "heating")
    values = result.table("spm_unit")[cost.FLAG]
    assert values.sum() == 47
    assert values.iloc[0] and values.iloc[-1]
    assert not values.iloc[[2, 8]].any()
    cost.validate(result, "heating")


def test_cps_tenure_receipt_and_group_quarters():
    f = acs_frame()
    h = f.table("household").assign(H_TENURE=np.resize([1, 1, 2, 3], 48), HRHTYPE=1)
    h.loc[5, "HRHTYPE"] = 10
    units = f.table("spm_unit").assign(
        receives_snap=True, spm_unit_tenure_type="RENTER"
    )
    units.loc[1, "spm_unit_tenure_type"] = "OWNER_WITHOUT_MORTGAGE"
    f = f.replace_tables(household=h, spm_unit=units)
    x, _, gq = cost.household_features(f)
    assert x.tenure.tolist() == [1, 2, 3, 4] + [1, 1, 3, 4] * 11
    assert x.snap.eq(1).all()
    assert gq.sum() == 1 and gq[5]


def test_unknown_draw_and_state_limit(monkeypatch):
    f = acs_frame(202)
    h = f.table("household").assign(**homes(202))
    h["SERIALNO"] = h.household_id.astype(str)
    h.loc[0, "GASFP"] = np.nan
    table = pd.DataFrame(
        [[0, 3, 0, 1, 200, 0.0]],
        columns=[*cost.KEYS, "count", "heating"],
    ).set_index(cost.KEYS)
    monkeypatch.setattr(cost, "reference", lambda: table)
    frame = f.replace_tables(household=h)
    assert (
        cost.with_heating_cost(frame, "heating").table("spm_unit")[cost.FLAG].sum()
        == 199
    )
    h = h.copy()
    h.loc[0, "state_fips"] = 36
    with pytest.raises(ValueError, match="0.5%"):
        cost.with_heating_cost(f.replace_tables(household=h), "heating")


def test_the_national_export_checks_the_calibrated_frame():
    """The check stands between the calibrated weights and the H5's write."""
    from tools import build_us_fiscal_refresh_release as national

    lines = {"weights": [], "check": [], "write": []}
    for node in ast.walk(ast.parse(Path(national.__file__).read_text())):
        if isinstance(node, ast.Assign):
            if ast.unparse(node.targets[0]) == "export_frame":
                lines["weights"].append(node.lineno)
        elif isinstance(node, ast.Call):
            call = ast.unparse(node)
            if call == "heating_cost.validate(export_frame, utility_mode)":
                lines["check"].append(node.lineno)
            elif call.startswith("release_engine.write_dataset(export_frame"):
                lines["write"].append(node.lineno)
    assert len(lines["check"]) == len(lines["write"]) == 1
    assert max(lines["weights"]) < lines["check"][0] < lines["write"][0]


def test_the_staging_parser_offers_the_module_s_settings():
    root = Path(__file__).resolve().parents[5]
    source = (root / "tools/_legacy/build_us_acs_multispine_base.py").read_text()
    choices = [
        ast.literal_eval(keyword.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and node.args
        and ast.unparse(node.args[0]) == "'--heating-cost'"
        for keyword in node.keywords
        if keyword.arg == "choices"
    ]
    assert choices == [tuple(cost.MODES)]


@pytest.mark.parametrize(
    "staged, asked", [("off", "heating"), ("heating", "off")], ids=str
)
def test_the_local_build_refuses_a_staging_file_with_another_setting(
    staged, asked, shares
):
    """Refused before the frame is read, so none is needed here."""
    from tools import build_us_acs_local_release as local

    with pytest.raises(ValueError, match="differs from staging"):
        local._checked_staging_rung(
            None, SimpleNamespace(heating_cost=asked), cost.input_list(staged)
        )


def test_the_local_build_refuses_a_staging_file_from_another_table(shares):
    from tools import build_us_acs_local_release as local

    staged = {**cost.identity("heating"), "heating_cost_sha256": "0" * 64}
    with pytest.raises(ValueError, match="table differs from staging"):
        local._checked_staging_rung(
            None, SimpleNamespace(heating_cost="heating"), staged
        )


def test_later_local_steps_refuse_a_run_from_another_table(shares, tmp_path):
    from tools import build_us_acs_local_release as local

    run = {**cost.input_list("heating"), "heating_cost_sha256": "0" * 64}
    (tmp_path / "run_identity.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="table differs from staging"):
        local._verify_run_identity(
            SimpleNamespace(heating_cost="heating", checkpoint_dir=tmp_path)
        )


def test_a_run_keeps_the_table_its_staging_file_was_drawn_from(shares):
    """The run records the summary's table, not the one on disk at its end."""
    from tools import build_us_acs_local_release as local

    summary = cost.identity("heating")
    shares.unlink()
    assert cost.recorded(summary, "off") == {}
    assert cost.recorded(summary, "heating") == {
        **summary,
        "utility_inputs": [cost.FLAG],
    }
    source = Path(local.__file__).read_text()
    [run] = [
        node.args[0].args[0]
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func)
        == "(args.checkpoint_dir / 'run_identity.json').write_text"
    ]
    assert [
        ast.unparse(value)
        for key, value in zip(run.keys, run.values, strict=True)
        if key is None and "heating_cost" in ast.unparse(value)
    ] == [
        "heating_cost.recorded(staging_summary, getattr(args, 'heating_cost', 'off'))"
    ]


def test_one_run_uses_one_table(shares):
    cost.identity("heating")
    table = cost.reference()
    table.assign(heating=0.25).to_csv(shares)
    meta = json.loads(shares.with_suffix(".json").read_text())
    meta["csv_sha256"] = hashlib.sha256(shares.read_bytes()).hexdigest()
    shares.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="changed while the program ran"):
        cost.input_list("heating")


def test_setting_is_bound_to_staging_and_export(shares):
    from tools import build_us_acs_local_release as local

    assert cost.FLAG in local._materialize_columns()["spm_unit"]
    assert cost.FLAG in local._finalize_columns()["spm_unit"]
    assert cost.FLAG in cost.contract("off").forbidden
    for mode in cost.MODES[1:]:
        assert cost.contract(mode).required == (cost.FLAG,)
        assert cost.input_list(mode) == {
            "heating_cost": mode,
            "heating_cost_sha256": hashlib.sha256(shares.read_bytes()).hexdigest(),
            "utility_inputs": [cost.FLAG],
        }
        cost.require_mode(cost.input_list(mode), mode)


def test_archive_pin_and_interrupted_publication(tmp_path, monkeypatch):
    from tools.modal_us_stage_plan import ACS_MULTISPINE_ARCHIVE_LINKS

    pins = {link.input: link.sha256 for link in ACS_MULTISPINE_ARCHIVE_LINKS}
    assert cost.ARCHIVE_SHA256 == pins["acs_household_zip"]
    path = tmp_path / "csv_hus.zip"
    out = tmp_path / "shares.csv"
    meta = out.with_suffix(".json")
    h = homes(2).assign(ST=6, WGTP=1, NP=1, TYPEHUGQ=1)
    with ZipFile(path, "w") as archive:
        for key in "ab":
            archive.writestr(f"psam_hus{key}.csv", h.to_csv(index=False))
    with pytest.raises(ValueError, match="SHA-256"):
        build(path, out)
    assert not out.exists() and not meta.exists()
    monkeypatch.setattr(
        cost, "ARCHIVE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    replace = Path.replace

    def interrupt(source, target):
        if (source.name, target) == (meta.name, meta):
            raise InterruptedError
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(InterruptedError):
        build(path, out)
    assert not out.exists() and not meta.exists()
    out.write_text("previous csv")
    meta.write_text("previous json")
    with pytest.raises(InterruptedError):
        build(path, out)
    assert out.read_text() == "previous csv"
    assert meta.read_text() == "previous json"


@pytest.fixture
def shares(tmp_path, monkeypatch):
    from microcosm.calibrate.geography_constants import US_STATE_NUMERIC_FIPS_TO_POSTAL

    path = tmp_path / "csv_hus.zip"
    out = tmp_path / "shares.csv"
    keys = pd.MultiIndex.from_product(
        [list(US_STATE_NUMERIC_FIPS_TO_POSTAL), range(1, 5), [1, 2]],
        names=["ST", "TEN", "FS"],
    ).to_frame(index=False)
    h = homes(len(keys)).assign(**keys, WGTP=1, NP=1, TYPEHUGQ=1)
    with ZipFile(path, "w") as archive:
        for key, fuel in (("a", 1), ("b", 9)):
            archive.writestr(
                f"psam_hus{key}.csv", h.assign(HFL=fuel).to_csv(index=False)
            )
    monkeypatch.setattr(
        cost, "ARCHIVE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(cost, "REFERENCE", out)
    build(path, out)
    return out


def test_verified_table_and_identity(shares):
    path = shares.with_suffix(".json")
    meta = json.loads(path.read_text())
    digest = hashlib.sha256(shares.read_bytes()).hexdigest()
    assert meta["csv_sha256"] == digest
    assert cost.input_list("off") == {}
    for mode in cost.MODES[1:]:
        assert cost.identity(mode)["heating_cost_sha256"] == digest
        for old in (
            {"heating_cost": mode},
            {**cost.input_list(mode), "heating_cost_sha256": "0" * 64},
        ):
            with pytest.raises(ValueError, match="checkpoint"):
                cost.require_mode(old, mode)
    for wrong in (dict(meta, year=2023), dict(meta, sha256="0" * 64)):
        path.write_text(json.dumps(wrong))
        with pytest.raises(ValueError, match="archive"):
            cost.reference()
    path.write_text(json.dumps(meta))
    shares.write_bytes(shares.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="CSV"):
        cost.reference()


def test_no_mixed_pair_stands_while_the_tool_replaces_one(shares, monkeypatch):
    path, meta = shares.parent / "csv_hus.zip", shares.with_suffix(".json")
    shares.write_text("old")
    meta.write_text(json.dumps({"csv_sha256": hashlib.sha256(b"old").hexdigest()}))
    replace, seen = Path.replace, []

    def watch(source, target):
        assert meta.exists() == (source == meta)
        seen.append(target.name)
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", watch)
    build(path, shares)
    kept = [f"{p.name}.previous" for p in (meta, shares)]
    assert seen == [*kept, shares.name, meta.name]
    assert not list(shares.parent.glob("*.previous"))
    assert len(cost.reference())


@pytest.mark.parametrize("last", [1, 2, 3, 4])
@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
def test_an_interrupted_replacement_keeps_the_old_pair(
    shares, monkeypatch, last, after
):
    path, meta = shares.parent / "csv_hus.zip", shares.with_suffix(".json")
    old = shares.read_bytes() + b"\n", b'{"old": true}'
    shares.write_bytes(old[0])
    meta.write_bytes(old[1])
    replace, done = Path.replace, []

    def stop(source, target):
        done.append(target)
        if len(done) != last:
            return replace(source, target)
        if after:
            replace(source, target)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        build(path, shares)
    assert (shares.read_bytes(), meta.read_bytes()) == old
    assert not list(shares.parent.glob("*.previous"))


def test_a_failed_recovery_keeps_the_old_pair_on_disk(shares, monkeypatch):
    path, meta = shares.parent / "csv_hus.zip", shares.with_suffix(".json")
    old = {p.name: p.read_bytes() for p in (shares, meta)}
    replace, done = Path.replace, []

    def fail(source, target):
        done.append(target)
        if len(done) > 2:
            raise OSError("disk")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="disk"):
            build(path, shares)
    kept = {p.name.removesuffix(".previous"): p for p in shares.parent.glob("*.prev*")}
    assert {name: p.read_bytes() for name, p in kept.items()} == old
    assert not meta.exists()
    with pytest.raises(ValueError, match="previous and remove it first"):
        build(path, shares)


def test_a_first_table_that_fails_leaves_nothing(shares, monkeypatch):
    path, meta = shares.parent / "csv_hus.zip", shares.with_suffix(".json")
    shares.unlink()
    meta.unlink()
    replace = Path.replace

    def fail(source, target):
        replace(source, target)
        if target == meta:
            raise KeyboardInterrupt

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(KeyboardInterrupt):
        build(path, shares)
    assert not shares.exists() and not meta.exists()


def test_the_tool_names_a_missing_state_row(shares, monkeypatch, capsys):
    path = shares.parent / "csv_hus.zip"
    # A table from another archive that this process has read before.
    monkeypatch.setitem(cost._FIRST_READ, shares, "another table")
    main([str(path)])
    monkeypatch.delitem(cost._FIRST_READ, shares)
    assert capsys.readouterr().out.split(" rows")[0] == str(len(cost.reference()))
    with ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    with ZipFile(path, "w") as archive:
        for name, data in parts.items():
            homes_left = pd.read_csv(BytesIO(data)).query("ST != 6 or TEN != 3")
            archive.writestr(name, homes_left.to_csv(index=False))
    monkeypatch.setattr(
        cost, "ARCHIVE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    old = shares.read_bytes(), shares.with_suffix(".json").read_bytes()
    with pytest.raises(ValueError, match=r"Missing state or national.*6, 3, 0, 1"):
        main([str(path)])
    assert (shares.read_bytes(), shares.with_suffix(".json").read_bytes()) == old


@pytest.mark.parametrize("state", [0, 6])
def test_missing_fallback_row(shares, state):
    path = shares.with_suffix(".json")
    meta = json.loads(path.read_text())
    table = cost.reference().drop(index=(state, 3, 0, 1))
    table.to_csv(shares)
    meta["csv_sha256"] = hashlib.sha256(shares.read_bytes()).hexdigest()
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Missing state or national"):
        cost.reference()


def test_heating_build_instructions():
    guide = Path(__file__).resolve().parents[5] / "docs/us-snap-heating-cost.md"
    text = " ".join(guide.read_text().split())
    assert "commit both `heating_cost_2024.csv` and `heating_cost_2024.json`" in text
    assert "cannot run in the cloud yet" in text
    assert "regenerate it for comparison" in text


@pytest.mark.parametrize("fuel", [3, 7])
@pytest.mark.parametrize("electricity", [1, 2])
def test_no_separate_electric_bill(fuel, electricity):
    observed = cost.survey(homes(1).assign(HFL=fuel, ELEFP=electricity))
    assert not observed.unknown.any()
    assert not observed.heating.any()
    assert not observed.heating_or_electricity.any()


def test_solar_payment_assumption():
    guide = Path(__file__).resolve().parents[5] / "docs/us-snap-heating-cost.md"
    text = " ".join(guide.read_text().split())
    assert "solar heat (HFL 7)" in text and "electricity bill (ELEFP 3)" in text
    assert "no code for the solar system's own cost" in text
    assert cost.survey(homes(1).assign(HFL=7, ELEFP=3)).heating.item()
