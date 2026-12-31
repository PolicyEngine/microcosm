"""Dependent filing choices travel with stored rows and comparison inputs."""

from argparse import ArgumentParser
from types import SimpleNamespace

import h5py
import pytest

from microcosm.build.us_runtime import dependent_filing
from microcosm.calibrate.target_rows import target_rows_from_household_columns
from test_support.paths import paths_for


@pytest.fixture
def release(monkeypatch):
    monkeypatch.syspath_prepend(str(paths_for("microcosm-build").repository / "tools"))
    import build_us_fiscal_refresh_release

    return build_us_fiscal_refresh_release


@pytest.mark.parametrize("bad_share", [None, "-0.01", "1.01", "nan"])
def test_separation_requires_an_explicit_probability(bad_share, capsys):
    parser = ArgumentParser()
    dependent_filing.add_arguments(parser)
    argv = ["--separate-dependent-returns"]
    if bad_share is not None:
        argv += ["--dependent-voluntary-filing-share", bad_share]
    with pytest.raises(SystemExit):
        dependent_filing.validate(parser.parse_args(argv), parser)
    assert "--dependent-voluntary-filing-share" in capsys.readouterr().err


def identity(release, share):
    return release._target_frame_checkpoint_identity(
        base_dataset_sha256="base",
        policyengine_us_version="2.247.2",
        seed=0,
        target_period=2024,
        target_registry_version="registry",
        weeks_unemployed_source_sha256="weeks",
        congressional_district_vintage_crosswalk_sha256="crosswalk",
        ssi_take_up_assignment_sha256="ssi",
        selection_identities_sha256=None,
        staged_frame_sha256="staged",
        dependent_voluntary_filing_share=share,
    )


@pytest.mark.parametrize("saved", [None, 0.0, 0.4, 1.0])
def test_stored_rows_require_same_dependent_share(
    release, small_frame, tmp_path, saved, monkeypatch
):
    monkeypatch.setattr(release, "US_SCHEMA", small_frame.schema)
    path = tmp_path / "rows.h5"
    table = small_frame.table("household").assign(returns=[1.0, 2.0])
    original = identity(release, None)
    assert "separate_dependent_returns" not in original
    assert "dependent_voluntary_filing_share" not in original
    release._write_target_frame_checkpoint(
        path,
        rows=target_rows_from_household_columns(table, ("returns",)),
        household_weights=small_frame.weights_for("household"),
        identity=identity(release, saved),
        compilation={},
        build_commit="test",
    )
    for requested in (None, 0.0, 0.4, 1.0):
        loaded = release._read_target_frame_checkpoint(
            path,
            base_frame=small_frame,
            identity=identity(release, requested),
            target_specs=(),
        )
        assert (loaded is not None) == (saved == requested)
        if loaded is not None and saved is not None:
            assert loaded[3]["separate_dependent_returns"] is True
            assert loaded[3]["dependent_voluntary_filing_share"] == saved


@pytest.mark.parametrize("share", [None, 0.0, 0.375, 1.0])
def test_certification_and_standalone_scorer_use_candidate_rule(
    release, tmp_path, share
):
    import score_us_fiscal_targets as fiscal
    import score_us_release_head_to_head as comparison

    settings = dependent_filing.settings(share)
    candidate = tmp_path / "candidate.h5"
    with h5py.File(candidate, "w") as h5:
        h5.attrs["period"] = 2024
    release._write_release_reference_person_rules(
        candidate, dependent_filing.h5_attributes(share)
    )
    command = release._head_to_head_command(
        SimpleNamespace(
            settings=settings, artifact_root=tmp_path, dataset_filename=candidate.name
        ),
        SimpleNamespace(
            dataset=tmp_path / "reference.h5",
            ledger_facts=tmp_path / "facts.jsonl",
            crosswalk=tmp_path / "crosswalk.parquet",
            age_targets=True,
            allow_unaged_dollar_targets=False,
            maximum_microsim_batch_size=100,
        ),
        out_prefix=tmp_path / "comparison",
    )
    args = comparison._parse_args(command[2:])
    assert args.soi_population == fiscal._recorded_population(candidate)
    expected = "filers" if share is None else f"filers+dependent-returns@{share}"
    assert args.soi_population == expected


@pytest.mark.parametrize("saved,requested", [(None, 0.0), (0.0, None), (0.25, 0.5)])
def test_local_stages_refuse_mismatched_filing_settings(
    release, saved, requested, tmp_path, monkeypatch
):
    import build_us_acs_local_release as local

    identity = {"soi_mode": "state", **dependent_filing.settings(saved)}
    monkeypatch.setattr(local, "_load_json", lambda path: identity)
    args = SimpleNamespace(
        checkpoint_dir=tmp_path, dependent_voluntary_filing_share=requested
    )
    with pytest.raises(SystemExit, match="Dependent return settings"):
        local._verify_run_identity(args)


@pytest.mark.parametrize("share", [None, 0.0, 0.4])
def test_candidate_overrides_reference_in_both_directions(release, tmp_path, share):
    import score_us_fiscal_targets as scorer

    candidate = tmp_path / "candidate.h5"
    reference = tmp_path / "reference.h5"
    for path, probability in ((candidate, share), (reference, 1.0)):
        with h5py.File(path, "w") as dataset:
            dataset.attrs.update(dependent_filing.h5_attributes(probability))
    expected = "filers" if share is None else f"filers+dependent-returns@{share}"
    assert scorer._scoring_population(candidate, None, None) == expected
    assert scorer._scoring_population(reference, "filers", candidate) == expected


@pytest.mark.parametrize(
    "option",
    [None, "filers", "all-tax-units", "filers+dependent-returns@0.5"],
)
def test_population_choice(release, tmp_path, monkeypatch, option):
    import score_us_fiscal_targets as fiscal
    import score_us_release_head_to_head as comparison

    args = [] if option is None else ["--soi-population", option]
    monkeypatch.setattr(
        "sys.argv", ["score", "--ledger-facts", "b", "--out", "c", *args]
    )
    requested = fiscal._parse_args().soi_population
    common = comparison._parse_args(
        ["--incumbent", "a", "--ledger-facts", "b", "--out-prefix", "c", *args]
    )
    assert common.soi_population == (option or "filers")
    for share in (None, 0.25):
        path = tmp_path / f"{share}.h5"
        with h5py.File(path, "w") as dataset:
            dataset.attrs.update(dependent_filing.h5_attributes(share))
        recorded = "filers" if share is None else "filers+dependent-returns@0.25"
        assert fiscal._scoring_population(path, requested, None) == (option or recorded)
        if option is None:
            assert fiscal._scoring_population(path, requested, path) == recorded
