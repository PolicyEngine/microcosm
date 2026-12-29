"""The canonical CLI restores declared files and preserves failure/scope semantics."""

# ruff: noqa: F403, F405
import gc
import os
import shutil
import signal
import weakref
from datetime import date
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import test_support.microcosm_build.uk_full_build_cli as support  # noqa: E402
from microcosm.build import staging_dataset
from microcosm.build.country_spec import load_country_spec
from microcosm.build.stage_resource_use import StageResourceFile
from microcosm.build.uk_runtime.geographic_expand import (
    GEOGRAPHIC_EXPAND_STAGE_NAME,
    UK_GEOGRAPHIC_CLONES,
    geographic_expand_operation_parameters,
)
from microcosm.build.uk_runtime.local_doctrine import UK_LOCAL_TARGET_WEIGHT_RULES
from microcosm.build.uk_runtime.national_doctrine import (
    UK_NATIONAL_TARGET_WEIGHT_RULE_DECLARATIONS,
)
from microcosm.frame import WeightKind
from test_support.microcosm_build.telemetry import steps_without_figures
from test_support.microcosm_build.uk_check_parts import uk_part_ids
from test_support.microcosm_build.uk_full_build_cli import *

#: The dense line's own geography and lineage flags, retired with its area
#: draw and expansion: the spine assigns the areas (microcosm#931).
_RETIRED_DENSE_FLAGS = (
    ("--geography-assignment", "atomic"),
    ("--atomic-support-ew", "supports/ew.npz"),
    ("--atomic-support-scotland", "supports/scotland.npz"),
    ("--atomic-support-ni", "supports/ni.npz"),
    ("--atomic-support-sha256-ew", "c" * 64),
    ("--atomic-support-sha256-scotland", "d" * 64),
    ("--atomic-support-sha256-ni", "e" * 64),
    ("--source-lineage-modulus", "1000"),
)


@pytest.mark.parametrize(("flag", "value"), _RETIRED_DENSE_FLAGS)
def test_the_dense_geography_flags_are_gone(tmp_path, capsys, flag, value):
    """The dense line takes its areas, clones and lineage from the spine, so
    no flag chooses an assignment, binds a support or converts a lineage
    (microcosm#931); either role's parser refuses each one by name."""
    for role in ("dense", "national"):
        with pytest.raises(SystemExit):
            if role == "dense":
                arguments(tmp_path, flag, value)
            else:
                cli.parse_args(_national_argv(tmp_path, flag, value))
        assert flag in capsys.readouterr().err


def test_the_spine_support_flags_are_a_release_check_and_bind_nothing(tmp_path):
    """A dense release candidate on a bound spine recomputes the spine's area
    definition from the three conditioned supports (microcosm#931), under
    flags of their own: not the retired ones, since they bind nothing. The
    dense parser takes them (its preparation decides who reads them), and the
    national role refuses them by name: the certifier reads them for a
    national cut."""
    from microcosm.build.uk_runtime.spine_build import SPINE_SUPPORT_FLAGS

    retired = {flag for flag, _ in _RETIRED_DENSE_FLAGS}
    for flag in SPINE_SUPPORT_FLAGS.values():
        assert flag not in retired
        dense = arguments(tmp_path, flag, "supports/conditioned.npz")
        cli.validate_cli_args(dense)
        national = cli.parse_args(
            _national_argv(tmp_path, flag, "supports/conditioned.npz")
        )
        with pytest.raises(ValueError) as refused:
            cli.validate_cli_args(national)
        assert str(refused.value) == (
            f"--release-role national refuses the dense role's arguments: {flag}"
        )


@pytest.mark.parametrize("role", ["dense", "national"])
def test_a_build_stages_its_bundle_where_its_release_names(tmp_path, role):
    """A remote build stages its bundle in the ``staged_bundle_repo`` the
    dataset registry names for its release; ``--staged-dataset-repo-id``
    names another."""
    from microcosm.data.registry import spec_for_release

    release = cli.uk_rowwise_posture(role).release_id
    named = spec_for_release(release).staged_bundle_repo

    assert arguments(tmp_path, role=role, staging=None).staged_dataset_repo_id == (
        named
    )
    elsewhere = arguments(
        tmp_path,
        "--staged-dataset-repo-id",
        "example/elsewhere",
        role=role,
        staging=None,
    )
    assert elsewhere.staged_dataset_repo_id == "example/elsewhere"


def test_the_household_land_leave_is_dense_only(tmp_path):
    """Only the dense line composes the household land leaf, so only its
    requests take the leave to build without it (microcosm#1521): the dense
    role accepts --allow-no-household-land, and the national role refuses it
    by name."""
    cli.validate_cli_args(arguments(tmp_path, "--allow-no-household-land"))
    national = cli.parse_args(_national_argv(tmp_path, "--allow-no-household-land"))
    with pytest.raises(ValueError) as refused:
        cli.validate_cli_args(national)
    assert str(refused.value) == (
        "--release-role national refuses the dense role's arguments: "
        "--allow-no-household-land"
    )


def test_the_constituency_vintage_flag_is_gone(tmp_path, capsys):
    """María's ruling of 13 Nov: the dense line takes its areas from the
    spine (microcosm#931), and no dense node read the ladder's vintage
    against --expected-constituency-vintage, so the flag is retired. Either
    role's parser refuses it by name, the posture keeps no vintage and the
    run's parameters record none."""
    from microcosm.build.uk_runtime.rowwise_cli import rowwise_parameters

    flag = ("--expected-constituency-vintage", "2024_pcon")
    for role in ("dense", "national"):
        with pytest.raises(SystemExit):
            if role == "dense":
                arguments(tmp_path, *flag)
            else:
                cli.parse_args(_national_argv(tmp_path, *flag))
        assert f"unrecognized arguments: {' '.join(flag)}" in capsys.readouterr().err
    args = arguments(tmp_path)
    assert not hasattr(args, "expected_constituency_vintage")
    assert not hasattr(cli.UK_ROWWISE_DENSE_POSTURE, "expected_constituency_vintage")
    assert "expected_constituency_vintage" not in rowwise_parameters(
        args, source_year=2024
    )


#: The two routes to the spine the dense line binds, by their request builder.
_ROUTES = ("input_h5", "spine_request")


def _route_arguments(route, tmp_path, *extra):
    """A dense request on ``route``: over a bound stand-in checkpoint, or over
    a spine request (:func:`_request_arguments`)."""
    builder = arguments if route == "input_h5" else _request_arguments
    return builder(tmp_path, *extra)


_SPINE_BOUND_REFUSALS = (
    (("--sample-fraction", "0.1"), "--sample-fraction other than 1.0", _ROUTES),
    (("--sample-seed", "5"), "--sample-seed", _ROUTES),
    (
        ("--candidate-clone-counts", "1,15"),
        "--candidate-clone-counts with --input-h5",
        ("input_h5",),
    ),
    (
        ("--candidate-clone-counts", "1,15", "--n-clones", "2"),
        "--n-clones with --candidate-clone-counts",
        _ROUTES,
    ),
)


@pytest.mark.parametrize(
    ("route", "extra", "needle"),
    [
        (route, extra, needle)
        for extra, needle, routes in _SPINE_BOUND_REFUSALS
        for route in routes
    ],
)
def test_the_dense_role_refuses_what_its_spine_binds(tmp_path, route, extra, needle):
    """The dense line takes its clones and its sampling from the spine it
    binds (microcosm#931): a dense sample and a sampling seed are refused by
    name on either route, before any input is read, as are candidate clone
    counts on a bound spine and beside an asserted --n-clones."""
    with pytest.raises(ValueError) as refused:
        cli.validate_cli_args(_route_arguments(route, tmp_path, *extra))
    message = str(refused.value)
    assert message.startswith(
        "--release-role dense takes its geographic clones and sampling from the "
        "spine it binds (microcosm#931) and refuses: "
    )
    assert needle in message
    # The spine is sampled at its own build; a dense 1.0 is the default.
    cli.validate_cli_args(_route_arguments(route, tmp_path, "--sample-fraction", "1.0"))
    if route == "spine_request":
        # Candidate clone counts plan a spine request once per count.
        cli.validate_cli_args(
            _route_arguments(route, tmp_path, "--candidate-clone-counts", "1,15")
        )


@pytest.mark.parametrize("route", _ROUTES)
def test_a_release_candidate_takes_its_clone_count_and_areas_from_the_spine(
    tmp_path, monkeypatch, route
):
    """A release candidate pins no atomic-area support and asserts no clone
    count at validation, on either route: the spine's geography binding and K
    are its, read at preparation (microcosm#931); its other release refusals
    are unchanged."""
    release = _route_arguments(route, tmp_path, "--release-candidate")
    assert release.n_clones is None
    cli.validate_cli_args(release)
    cli.validate_cli_args(
        _route_arguments(route, tmp_path, "--release-candidate", "--n-clones", "7")
    )
    with pytest.raises(ValueError, match="--epochs != doctrine 2000"):
        cli.validate_cli_args(
            _route_arguments(route, tmp_path, "--release-candidate", "--epochs", "8")
        )


def test_a_seven_clone_spine_writes_its_clone_count(tmp_path, monkeypatch):
    """The run's K is its spine's (microcosm#931): on a stand-in spine of seven
    clones, with no --n-clones asserted, the manifest records seven, in its
    parameters and beside its geography binding, not the doctrine's 4."""
    pytest.importorskip("tables")
    arguments(tmp_path)  # writes the stand-ins the prepared build pins
    status, out = run_dense_main(
        tmp_path, monkeypatch, build=prepared(tmp_path, clones=7)
    )
    assert status == 0
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["parameters"]["n_clones"] == 7
    assert manifest["geography"]["assignment"]["geographic_clone_count"] == 7


def test_the_build_id_rung_is_read_ahead_off_the_spine(tmp_path, capsys):
    """A dense attempt's build id is minted before preparation reads the
    spine, so its rung is read ahead, unauthenticated: off the bound spine's
    sidecar (beside the spine, or named), or the spine request's
    --sample-fraction, through the spine's own parser; f100 where neither can
    be read, quietly, and where the sidecar's fraction is off the ladder,
    which preparation then refuses (microcosm#931)."""
    sidecar = tmp_path / "spine.build.json"
    bound = arguments(tmp_path)
    assert cli._spine_rung_token(bound) == "f100"  # no sidecar
    for text, rung in (
        (json.dumps({"sampling": {"fraction": 0.1, "seed": 7}}), "f010"),
        (json.dumps({"sampling": {"fraction": 0.01, "seed": 7}}), "f001"),
        (json.dumps({"sampling": None}), "f100"),
        (json.dumps({"sampling": {"fraction": 0.37}}), "f100"),
        (json.dumps({"sampling": "f010"}), "f100"),
        (json.dumps({"sampling": {"fraction": 10**400}}), "f100"),
        ("{", "f100"),
        ("[" * 200_000, "f100"),
    ):
        sidecar.write_text(text)
        assert cli._spine_rung_token(bound) == rung, text
    named = tmp_path / "named.build.json"
    named.write_text(json.dumps({"sampling": {"fraction": 0.1, "seed": 7}}))
    sidecar.write_text(json.dumps({"sampling": None}))
    assert (
        cli._spine_rung_token(arguments(tmp_path, "--input-sidecar", str(named)))
        == "f010"
    )
    fixture = ("--smoke", "--synthetic-fixture-dir", str(tmp_path))
    for request, rung in (
        ((*fixture, "--sample-fraction", "0.10"), "f010"),
        ((*fixture, "--sample-fraction=0.01"), "f001"),
        (fixture, "f100"),
        # The spine's parser refuses these; preparation reports its refusal.
        ((*fixture, "--sample-fraction", "0.5"), "f100"),
        (("--sample-fraction", "0.10"), "f100"),
    ):
        args = _request_arguments(tmp_path, request_arguments=request)
        assert cli._spine_rung_token(args) == rung, request
    assert capsys.readouterr().err == ""


def test_every_scope_and_size_control_keeps_default_all(tmp_path):
    for extra in (
        (),
        ("--target-geographies", "all"),
        ("--n-clones", "1"),
        ("--dataset-households", "10"),
        ("--n-clones", "1", "--dataset-households", "10"),
    ):
        assert arguments(tmp_path, *extra).target_geographies is None
    assert arguments(
        tmp_path, "--target-geographies", "country"
    ).target_geographies == ("country",)
    with pytest.raises(SystemExit):
        arguments(tmp_path, "--target-geographies", "national")


def test_release_role_is_required_and_supplies_the_dense_posture(tmp_path):
    with pytest.raises(SystemExit):
        cli.parse_args(["--input-h5", "x.h5", "--out", str(tmp_path)])
    args = arguments(tmp_path)
    posture = cli.UK_ROWWISE_DENSE_POSTURE
    assert args._posture is posture
    assert (args.seed, args.epochs, args.learning_rate) == (
        posture.seed,
        posture.epochs,
        posture.learning_rate,
    )
    assert (posture.clone_count, args.epochs, args.learning_rate) == (5, 2000, 0.15)
    # The dense line's K is its spine's, set at preparation (microcosm#931);
    # the doctrine's clone count stays in the recorded doctrine bounds.
    assert args.n_clones is None
    assert args.target_weight_rule == "nation_nested_loss_family_sized_sqrt_count"
    assert args.sample_seed == 578
    # Staging run files are committed at the run's start, result files and
    # end, so there is no upload interval.
    assert not hasattr(args, "staging_upload_interval_seconds")
    assert args._explicit_arguments == frozenset()
    cli.validate_cli_args(args)
    explicit = arguments(tmp_path, "--epochs", "8", "--n-clones", "2")
    assert (explicit.epochs, explicit.n_clones) == (8, 2)
    assert explicit._explicit_arguments == frozenset({"epochs", "n_clones"})


#: The national role's rules that the dense role does not admit.
_NATIONAL_ONLY_RULES = tuple(
    rule
    for rule in UK_NATIONAL_TARGET_WEIGHT_RULE_DECLARATIONS
    if rule not in UK_LOCAL_TARGET_WEIGHT_RULES
)


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        (["--target-loss-cap", "5"], "--target-loss-cap"),
        (["--allow-unpinned-feed"], "--allow-unpinned-feed"),
        (["--reference-h5", "reference.h5"], "--reference-h5"),
        *(
            (["--target-weight-rule", rule], f"--target-weight-rule {rule}")
            for rule in _NATIONAL_ONLY_RULES
        ),
    ],
)
def test_dense_role_refuses_the_national_knobs(tmp_path, extra, needle):
    args = arguments(tmp_path, *extra)
    with pytest.raises(ValueError, match="--release-role dense refuses") as excinfo:
        cli.validate_cli_args(args)
    assert needle in str(excinfo.value)


def test_dense_role_admits_the_row_metadata_rules_as_candidate_overrides(tmp_path):
    """microcosm#1124: candidate-only rules; release candidates and the national role refuse them."""
    for rule in (
        "grain_family_equal",
        "grain_family_equal_sqrt_count",
        "nation_grain_family_equal",
        "nation_grain_family_equal_sqrt_count",
    ):
        args = arguments(tmp_path, "--target-weight-rule", rule)
        cli.validate_cli_args(args)
        assert args.target_weight_rule == rule
    with pytest.raises(ValueError, match="--release-candidate refuses non-release"):
        cli.validate_cli_args(
            arguments(
                tmp_path,
                "--release-candidate",
                "--target-weight-rule",
                "grain_family_equal",
            )
        )
    national = cli.parse_args(
        _national_argv(tmp_path, "--target-weight-rule", "grain_family_equal")
    )
    with pytest.raises(ValueError, match="--target-weight-rule grain_family_equal"):
        cli.validate_cli_args(national)


def test_size_stage_l2_flags_are_validated_and_recorded_only_when_on(tmp_path):
    """microcosm#1124: candidate-only, size-run-only, refused by the national role."""
    from microcosm.build.uk_runtime.rowwise_cli import rowwise_parameters

    # A sized build takes the doctrine's refit L2 unless it is turned off.
    defaulted = arguments(tmp_path, "--dataset-households", "2")
    cli.validate_cli_args(defaulted)
    assert set(rowwise_parameters(defaulted, source_year=2024)) >= {"refit_l2"}
    plain = arguments(tmp_path, "--dataset-households", "2", "--refit-l2-lambda", "0")
    cli.validate_cli_args(plain)
    assert not {"selection_l2", "refit_l2"} & set(
        rowwise_parameters(plain, source_year=2024)
    )
    on = arguments(
        tmp_path,
        "--dataset-households",
        "2",
        "--refit-l2-lambda",
        "0.03",
        "--refit-l2-anchor",
        "uniform",
        "--selection-l2-lambda",
        "1e-3",
    )
    cli.validate_cli_args(on)
    parameters = rowwise_parameters(on, source_year=2024)
    assert parameters["refit_l2"] == {
        "lambda": 0.03,
        "anchor": "uniform",
        "basis": "chi_square",
    }
    assert parameters["selection_l2"]["lambda"] == 1e-3
    with pytest.raises(
        ValueError, match="--refit-l2-lambda requires --dataset-households"
    ):
        cli.validate_cli_args(arguments(tmp_path, "--refit-l2-lambda", "0.03"))
    with pytest.raises(ValueError, match="without a positive"):
        cli.validate_cli_args(
            arguments(
                tmp_path, "--dataset-households", "2", "--refit-l2-anchor", "uniform"
            )
        )
    with pytest.raises(ValueError, match="finite number"):
        cli.validate_cli_args(
            arguments(
                tmp_path, "--dataset-households", "2", "--selection-l2-lambda", "-1"
            )
        )
    with pytest.raises(SystemExit):
        arguments(tmp_path, "--refit-l2-basis", "record")
    national = cli.parse_args(_national_argv(tmp_path, "--refit-l2-lambda", "0.03"))
    with pytest.raises(ValueError, match="--refit-l2-lambda"):
        cli.validate_cli_args(national)


def test_engine_blocks_must_be_positive_and_equal_the_clone_count(tmp_path):
    """The per-clone engine block count is either one or the clone count."""
    with pytest.raises(ValueError, match="must equal --n-clones"):
        cli.validate_cli_args(
            arguments(tmp_path, "--n-clones", "4", "--engine-blocks", "2")
        )
    with pytest.raises(ValueError, match="must be positive"):
        cli.validate_cli_args(arguments(tmp_path, "--engine-blocks", "0"))
    cli.validate_cli_args(
        arguments(tmp_path, "--n-clones", "2", "--engine-blocks", "2")
    )


def test_dense_role_requires_the_ladder_and_the_pins(tmp_path):
    argv = [
        "--release-role",
        "dense",
        "--input-h5",
        str(tmp_path / "spine.h5"),
        "--out",
        str(tmp_path / "out"),
        "--ledger-facts",
        str(tmp_path / "ledger"),
        "--ledger-facts-sha256",
        PIN,
        "--ledger-manifest-sha256",
        PIN,
    ]
    with pytest.raises(ValueError, match="requires --ladder"):
        cli.validate_cli_args(cli.parse_args(argv))
    with pytest.raises(ValueError, match="--input-sha256 and --ladder-sha256"):
        cli.validate_cli_args(
            cli.parse_args([*argv, "--ladder", str(tmp_path / "ladder.npz")])
        )
    # A spine-request build has no input H5 to pin: only the ladder pin is due.
    request = [
        "--release-role",
        "dense",
        "--spine-request",
        str(tmp_path / "request.json"),
        "--ladder",
        str(tmp_path / "ladder.npz"),
        "--ladder-sha256",
        PIN,
        "--out",
        str(tmp_path / "out"),
        "--ledger-facts",
        str(tmp_path / "ledger"),
        "--ledger-facts-sha256",
        PIN,
        "--ledger-manifest-sha256",
        PIN,
    ]
    cli.validate_cli_args(cli.parse_args(request))


def test_national_role_is_validated_then_built_through_the_graph(tmp_path, monkeypatch):
    """The national line prepares the national graph, never the dense one.

    The validated request goes to ``prepare_national_build`` /
    ``execute_national_build`` after the role tables have run; the seam's
    attempt id, the Hub pre-flight, the Logbook and the staging telemetry
    live in the driver's national envelope.
    """
    argv = _national_argv(tmp_path)
    national = cli.parse_args(argv)
    assert national._posture is cli.uk_rowwise_posture("national")
    assert national.n_clones is None
    assert (national.seed, national.epochs, national.learning_rate) == (0, 1500, 0.02)
    cli.validate_cli_args(national)
    served = []
    monkeypatch.setattr(
        cli, "preflight_staged_dataset", lambda args: served.append("preflight")
    )
    monkeypatch.setattr(
        cli,
        "prepare_national_build",
        lambda args, *, telemetry=None, attempt=None: served.append(args) or "prepared",
    )
    monkeypatch.setattr(
        cli,
        "execute_national_build",
        lambda prepared, args, *, telemetry=None, attempt=None: (
            served.append(prepared) or 7
        ),
    )
    monkeypatch.setattr(
        cli,
        "prepare_full_build",
        lambda *a, **k: pytest.fail("the national role prepared the dense graph"),
    )
    assert cli.main(argv) == 7
    assert served[0] == "preflight"
    args = served[1]
    assert args.release_role == "national"
    assert args._posture is national._posture
    assert served[2] == "prepared"
    # The dense refusal table still applies before anything is prepared.
    with pytest.raises(ValueError, match="--release-role national refuses"):
        cli.main([*argv, "--ladder", str(tmp_path / "ladder.npz")])
    assert len(served) == 3


def test_national_dry_run_plans_with_the_graph_inventory(tmp_path, monkeypatch, capsys):
    """``--dry-run`` on the national role plans through ``national_dry_run``
    with the compiled graph's inventory: no solve, no staged-dataset
    pre-flight, nothing written."""
    monkeypatch.setattr(
        cli.national_role,
        "national_dry_run",
        lambda args, *, operation_inventory=None: (
            print(
                json.dumps(
                    {
                        "dry_run": args.dry_run,
                        "role": args.release_role,
                        "graph": operation_inventory(),
                    }
                )
            )
            or 0
        ),
    )
    monkeypatch.setattr(
        cli,
        "prepare_national_build",
        lambda args, *, telemetry=None, attempt=None: SimpleNamespace(
            national=SimpleNamespace(
                operation_inventory=lambda: {"nodes": ["uk.full.national_problem"]}
            )
        ),
    )
    monkeypatch.setattr(
        cli,
        "prepare_full_build",
        lambda *a, **k: pytest.fail("the national dry run prepared the dense graph"),
    )
    monkeypatch.setattr(
        cli,
        "preflight_staged_dataset",
        lambda args: pytest.fail("a dry run reached the Hub pre-flight"),
    )
    assert cli.main(_national_argv(tmp_path, "--dry-run")) == 0
    assert json.loads(capsys.readouterr().out) == {
        "dry_run": True,
        "role": "national",
        "graph": {"nodes": ["uk.full.national_problem"]},
    }
    assert not (tmp_path / "out").exists()


def test_national_role_refuses_a_spine_request(tmp_path, monkeypatch):
    """The national line solves a bound spine; ``--spine-request`` is dense-only."""
    monkeypatch.setattr(
        cli,
        "preflight_staged_dataset",
        lambda args: pytest.fail("the refusal must precede the Hub pre-flight"),
    )
    argv = [
        "--release-role",
        "national",
        "--spine-request",
        str(tmp_path / "request.json"),
        "--out",
        str(tmp_path / "out"),
        "--ledger-facts",
        str(tmp_path / "ledger"),
        "--ledger-facts-sha256",
        PIN,
        "--ledger-manifest-sha256",
        PIN,
        "--no-staging",
    ]
    with pytest.raises(ValueError, match="bound spine checkpoint.*--input-h5"):
        cli.main(argv)
    assert not (tmp_path / "out").exists()


#: A fixed review date inside the test registers' window
#: (``NATIONAL_EXCLUSION_WINDOW``); no national preparation test reads the
#: wall clock (microcosm#931).
_NATIONAL_REVIEW = "2027-01-15"
_NATIONAL_SPINE_LEAD = (
    "The national line builds only on a geography-first spine of one "
    "geographic clone, one that assigns every household its area "
    "(microcosm#931); "
)


def _national_request(tmp_path, monkeypatch, *extra, frame=None, sidecar=None):
    """A national request over a bound checkpoint of ``frame`` (the seam's
    stand-in by default) at ``--review-date`` 2027-01-15, with ``extra``
    arguments.

    The checkpoint's sidecar records the stand-in geography-first roster and
    block at the frame's clone count, with ``sidecar``'s fields replacing any
    of them (microcosm#931). The engine freeze stands in, and any later engine
    work fails the test; ``--input-sha256`` is the stand-in pin, not the
    file's, so a refusal raised before the input is pinned is the only one
    the request can meet. Returns the parsed arguments and the H5's digest.
    """
    from microcosm.build.uk_runtime import hmrc_uprating, spine_build
    from microcosm.build.uk_runtime.geographic_clones import geographic_clone_count
    from microcosm.build.uk_runtime.national_frame import (
        load_uk_national_frame,
        write_uk_national_frame,
    )
    from test_support.microcosm_build import uk_calibration_run as seam

    pytest.importorskip("tables")
    path = write_uk_national_frame(
        seam._frame() if frame is None else frame, tmp_path / "spine.h5"
    )
    loaded, _ = load_uk_national_frame(path)
    sidecar_path, _gates, recorded = seam._bound_checkpoint(tmp_path, loaded)
    recorded.update(geography_first_sidecar_fields("frs_spine"))
    recorded["geographic_clone_count"] = geographic_clone_count(
        loaded.table("household")
    )
    recorded.update(sidecar or {})
    sidecar_path.write_text(json.dumps(recorded))
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "consumer_facts.jsonl").write_text("{}\n")
    monkeypatch.setattr(
        hmrc_uprating, "assert_installed_engine_is_pinned", lambda: "fixture"
    )
    monkeypatch.setattr(
        spine_build,
        "_rules_engine",
        lambda: pytest.fail("the national preparation reached the engine"),
    )
    args = cli.parse_args(
        _national_argv(tmp_path, "--review-date", _NATIONAL_REVIEW, *extra)
    )
    return args, hashlib.sha256(path.read_bytes()).hexdigest()


#: Where a national build writes its calibration part file, and where its
#: preparation saves the household-base stage, under ``--out``.
_CALIBRATION_PART_FILE = Path(
    "out", "build", "microcosm_uk_2024_25.calibration.check_results.json"
)
_HOUSEHOLD_BASE_SAVE = Path(
    "out", "build", ".check_runs", "calibration.household_base.json"
)


def _stopped_preparation(tmp_path, args) -> tuple[str, tuple[str, ...]]:
    """Prepare ``args``, which stage ``calibration.household_base`` must
    stop: the blocking entry and its failures, with the calibration part file
    written stopped at the stage."""
    from microcosm.build.check_run import StageBlockedError

    with pytest.raises(StageBlockedError) as stopped:
        cli.prepare_national_build(args)
    assert stopped.value.stopped_at == "calibration.household_base"
    (result,) = stopped.value.results
    (entry_id,) = result.blocking
    assert str(stopped.value).startswith(
        "Checks stopped the build at stage 'calibration.household_base'"
    )
    (part,) = json.loads((tmp_path / _CALIBRATION_PART_FILE).read_text())["parts"]
    assert (part["part"], part["stopped_at"]) == (
        "calibration",
        "calibration.household_base",
    )
    return entry_id, tuple(result.verdicts[entry_id].failures)


def test_national_preparation_stops_on_an_unsigned_exclusion(tmp_path, monkeypatch):
    """The national line builds only once the degenerate-surface register's
    area-basis exclusion is signed for the national line (microcosm#931): an
    entry on the local line alone fails its entry of the household-base
    stage on ``--review-date``, naming the exclusion, the line and the window
    alone. The stage runs once the household base is authenticated."""
    register = write_national_exclusion_register(
        tmp_path / "register.json", release_lines=("local",)
    )
    evaluated = use_national_exclusion_register(monkeypatch, register)
    args, digest = _national_request(tmp_path, monkeypatch)
    args.input_sha256 = digest
    assert _stopped_preparation(tmp_path, args) == (
        "uk_national_area_basis_exclusion_signed",
        (
            "The national line builds only once the degenerate-surface exclusion "
            "household.atomic_area_basis is signed for the national line and in "
            "force on the build's review date (microcosm#931); its entry, in force "
            "from 2026-12-01 through 2027-06-01, does not list the national line.",
        ),
    )
    assert evaluated == [date(2027, 1, 15)]


@pytest.mark.parametrize(
    ("review", "needle"),
    [
        ("2026-11-30", "its entry is not yet in force"),
        ("2027-06-02", "its entry has expired"),
    ],
)
def test_national_preparation_stops_on_an_exclusion_out_of_its_window(
    tmp_path, monkeypatch, review, needle
):
    """An entry signed for the national line fails on a review date outside
    its window, the day before it takes force or the day after it expires
    (microcosm#931)."""
    register = write_national_exclusion_register(tmp_path / "register.json")
    evaluated = use_national_exclusion_register(monkeypatch, register)
    args, digest = _national_request(tmp_path, monkeypatch)
    args.input_sha256 = digest
    args.review_date = date.fromisoformat(review)
    entry_id, (failure,) = _stopped_preparation(tmp_path, args)
    assert entry_id == "uk_national_area_basis_exclusion_signed"
    assert needle in failure
    assert evaluated == [date.fromisoformat(review)]


def test_national_preparation_stops_on_a_household_base_of_another_clone_count(
    tmp_path, monkeypatch
):
    """With the exclusion signed, a household base of three clones, whose
    sidecar records its K as the checkpoint requires, stops the build at the
    household-base stage before any engine work, naming K (microcosm#931)."""
    from test_support.microcosm_build import uk_calibration_run as seam
    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    use_national_exclusion_register(
        monkeypatch, write_national_exclusion_register(tmp_path / "register.json")
    )
    args, digest = _national_request(
        tmp_path, monkeypatch, frame=clone_first_frame(seam._frame(), 3)
    )
    args.input_sha256 = digest
    assert _stopped_preparation(tmp_path, args) == (
        "uk_household_base_national_shape",
        (_NATIONAL_SPINE_LEAD + "the bound spine's geographic clone count is K = 3.",),
    )


def test_a_bound_household_base_with_a_bad_roster_stops_at_the_household_base_stage(
    tmp_path, monkeypatch
):
    """A one-clone household base whose roster is group (b)'s, with no area
    stage, no main-residence localiser and no geography block, stops the
    build at the household-base stage, naming what its roster lacks
    (microcosm#931), in today's sentence."""
    from microcosm.build.uk_runtime.geography_first_roster import (
        GEOGRAPHY_FIRST_STAGES,
    )
    from test_support.microcosm_build import uk_calibration_run as seam
    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    use_national_exclusion_register(
        monkeypatch, write_national_exclusion_register(tmp_path / "register.json")
    )
    pre_areas = ["frs_spine", "geographic_expand", "geographic_identity", "was_wealth"]
    args, digest = _national_request(
        tmp_path,
        monkeypatch,
        frame=clone_first_frame(seam._frame(), 1),
        sidecar={
            "stages": pre_areas,
            "operations": {name: [] for name in pre_areas},
            "geography": None,
        },
    )
    args.input_sha256 = digest
    lacking = "; ".join(
        (
            *(f"stage {stage}" for stage in GEOGRAPHY_FIRST_STAGES[2:]),
            "operation derive in spi_housing_shell",
            "operation localise_main_residence_value in was_wealth",
            "geography block",
        )
    )
    assert _stopped_preparation(tmp_path, args) == (
        "uk_household_base_roster",
        (_NATIONAL_SPINE_LEAD + f"the bound spine's build sidecar lacks: {lacking}.",),
    )


def test_the_national_build_runs_the_household_base_stage_after_authentication(
    tmp_path, monkeypatch
):
    """The household-base stage reads the sidecar the checkpoint
    authentication returns, the one the build binds: one that no longer holds
    one clone stops the build there, before any engine work (microcosm#931).
    A pin that does not match the household base is refused by the
    authentication first, and the stage writes nothing."""
    use_national_exclusion_register(
        monkeypatch, write_national_exclusion_register(tmp_path / "register.json")
    )
    args, digest = _national_request(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Input digest differs from the requested pin"):
        cli.prepare_national_build(args)
    assert not (tmp_path / _CALIBRATION_PART_FILE).exists()
    args.input_sha256 = digest
    authenticated = cli.load_bound_spine_checkpoint
    monkeypatch.setattr(
        cli,
        "load_bound_spine_checkpoint",
        lambda *a, **k: {**authenticated(*a, **k), "geographic_clone_count": 2},
    )
    assert _stopped_preparation(tmp_path, args) == (
        "uk_household_base_national_shape",
        (_NATIONAL_SPINE_LEAD + "the bound spine's geographic clone count is K = 2.",),
    )


@pytest.mark.parametrize("review", ["2026-12-01", _NATIONAL_REVIEW, "2027-06-01"])
def test_national_preparation_binds_a_one_clone_geography_first_spine(
    tmp_path, monkeypatch, review
):
    """With the exclusion signed for the national line and in force on the
    review date, its window's first and last days among them, a geography-first
    household base of one clone prepares: the household-base stage passes on
    --review-date, the build's own review date, which the national gate node
    takes too, and its results are saved for the run that finishes the
    calibration part (microcosm#931)."""
    from microcosm.build.uk_runtime import spine_build
    from microcosm.build.uk_runtime.graph_national import (
        NATIONAL_GATES_NODE,
        NATIONAL_PROBLEM_NODE,
    )
    from test_support.microcosm_build import uk_calibration_run as seam
    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    evaluated = use_national_exclusion_register(
        monkeypatch, write_national_exclusion_register(tmp_path / "register.json")
    )
    args, digest = _national_request(
        tmp_path, monkeypatch, frame=clone_first_frame(seam._frame(), 1)
    )
    args.review_date = date.fromisoformat(review)
    args.input_sha256 = digest
    monkeypatch.setattr(spine_build, "_rules_engine", lambda: object())
    monkeypatch.setattr(
        spine_build, "_rules_engine_provenance", lambda: {"version": "fixture"}
    )
    prepared = cli.prepare_national_build(args)
    assert evaluated == [date.fromisoformat(review)]
    assert prepared.bindings["review_date"] == review
    assert prepared.household_base.stage == "calibration.household_base"
    assert prepared.household_base.blocking == ()
    graph = prepared.national.graph
    assert graph.node(NATIONAL_GATES_NODE).params["review_date"] == review
    assert graph.node(NATIONAL_PROBLEM_NODE).sources == ()
    (part,) = json.loads((tmp_path / _HOUSEHOLD_BASE_SAVE).read_text())["parts"]
    assert [row["stage"] for row in part["stages"]] == ["calibration.household_base"]
    assert not (tmp_path / _CALIBRATION_PART_FILE).exists()


def test_candidate_clone_counts_are_dry_run_only(tmp_path):
    """Candidate clone counts plan a spine request per count, in a dry run only;
    on a bound spine, whose K is fixed, they are refused first (microcosm#931)."""
    request = tmp_path / "request.json"
    request.write_text(json.dumps(["--smoke"]))
    common = [
        "--release-role",
        "dense",
        "--ladder",
        str(tmp_path / "missing.npz"),
        "--ladder-sha256",
        PIN,
        "--ledger-facts",
        str(tmp_path / "ledger"),
        "--ledger-facts-sha256",
        PIN,
        "--ledger-manifest-sha256",
        PIN,
        "--out",
        str(tmp_path / "out"),
        "--candidate-clone-counts",
        "1,2,4",
        "--no-staging",
    ]
    with pytest.raises(ValueError, match="only with --dry-run"):
        cli.main(["--spine-request", str(request), *common])
    with pytest.raises(ValueError, match="--candidate-clone-counts with --input-h5"):
        cli.main(
            [
                "--input-h5",
                str(tmp_path / "missing.h5"),
                "--input-sha256",
                PIN,
                *common,
            ]
        )


# ---------------------------------------------------------------------------
# microcosm#931: the dense line builds only on a geography-first spine
# ---------------------------------------------------------------------------


class _StandInStopError(Exception):
    """A recording stand-in's stop: the preparation got past the posture check."""


def _record_preparation(monkeypatch) -> list[str]:
    """Recording stand-ins for every preparation step after the posture check
    that reads an input or composes a graph. Each records its name and stops
    the preparation, so the record holds the first step the check let through,
    or nothing. The engine freeze, which runs before the check, stands in."""
    from microcosm.build.uk_runtime import calibration_run, hmrc_uprating, spine_build
    from microcosm.build.uk_runtime import graph as uk_graph

    calls: list[str] = []

    def stand_in(name):
        def record(*args, **kwargs):
            calls.append(name)
            raise _StandInStopError(name)

        return record

    monkeypatch.setattr(
        hmrc_uprating, "assert_installed_engine_is_pinned", lambda: "fixture"
    )
    for owner, name in (
        (cli, "_pin"),
        (cli, "load_uk_national_frame"),
        (cli, "bound_spine_graph"),
        (cli, "uk_full_graph"),
        (cli, "append_uk_full_gate_nodes"),
        (cli, "compile_graph"),
        (calibration_run, "load_bound_spine_checkpoint"),
        (spine_build, "parse_uk_spine_args"),
        (spine_build, "prepare_uk_spine_execution"),
        (spine_build, "uk_spine_graph"),
        # A reader that imports the spine graph's composer late meets it here.
        (uk_graph, "uk_spine_graph"),
    ):
        monkeypatch.setattr(owner, name, stand_in(name))
    return calls


def _write_sidecar(tmp_path, roster) -> None:
    """A stand-in build sidecar beside ``arguments``' stand-in spine."""
    (tmp_path / "spine.build.json").write_text(json.dumps(roster))


def _packaged_sidecar_roster() -> dict:
    """The packaged spec's stages and kinds as sidecar fields (lists), with no
    geography block: the names a spine built on this code records, without the
    block its writer adds where the spine drew its areas."""
    from microcosm.build.uk_runtime.spine_posture import spec_roster

    stages, operations = spec_roster(load_country_spec("uk"))
    return {
        "stages": list(stages),
        "operations": {stage: list(kinds) for stage, kinds in operations.items()},
    }


#: A spine built before the area stages, cut to what the posture check reads:
#: it makes and keys its clones, frs_brma draws the BRMAs, and was_wealth runs
#: without the main-residence localiser.
_PRE_GEOGRAPHY_ROSTER = {
    "stages": [
        "frs_spine",
        "geographic_expand",
        "geographic_identity",
        "frs_brma",
        "was_wealth",
    ],
    "operations": {
        "frs_spine": ["read_tables"],
        "geographic_expand": ["expand_geographic_clones"],
        "geographic_identity": ["key_households_by_clone_path"],
        "frs_brma": [
            "materialize_rules_engine_predictors",
            "sample_categorical_from_count_table",
        ],
        "was_wealth": ["derive", "fit_weighted_qrf_chain"],
    },
}


def _posture_refusal(roster, *, from_sidecar=True) -> str:
    """The posture check's own refusal of ``roster``."""
    from microcosm.build.uk_runtime.spine_posture import require_geography_first_spine

    with pytest.raises(ValueError) as refused:
        require_geography_first_spine(
            roster["stages"],
            roster["operations"],
            roster.get("geography"),
            from_sidecar=from_sidecar,
        )
    return str(refused.value)


def _request_arguments(tmp_path, *extra, request_arguments=("--smoke",)):
    """A dense request over a spine request, with staging disabled."""
    request = tmp_path / "request.json"
    request.write_text(json.dumps(list(request_arguments)))
    ladder = tmp_path / "ladder.npz"
    return cli.parse_args(
        [
            "--release-role",
            "dense",
            "--spine-request",
            str(request),
            "--ladder",
            str(ladder),
            "--ladder-sha256",
            _placeholder(ladder, b"ladder stand-in"),
            "--ledger-facts",
            str(tmp_path / "ledger"),
            "--ledger-facts-sha256",
            PIN,
            "--ledger-manifest-sha256",
            PIN,
            "--out",
            str(tmp_path / "out"),
            "--no-staging",
            *extra,
        ]
    )


def _without_geography(roster) -> dict:
    return {key: value for key, value in roster.items() if key != "geography"}


def _bound_household_base_preparation(
    tmp_path, monkeypatch, fields, *extra, part_directory=None
):
    """``arguments``' local-area preparation on its stand-in household base,
    set up to reach stage ``calibration.household_base``: the ladder and the
    household base pinned for real, a frame whose savings columns are the
    producer's layout, and the authenticated sidecar ``fields`` with a
    passing household-base part file bound, written in ``part_directory``
    (``tmp_path`` by default, beside the stand-in's own sidecar).

    Returns the steps ``_record_preparation`` records after the stage (the
    graph composer, ``bound_spine_graph``, the first) and the preparation to
    call."""
    from microcosm.build.uk_runtime import calibration_run
    from test_support.microcosm_build import uk_calibration_run as seam
    from test_support.microcosm_build.uk_household_base import (
        passing_household_base,
    )

    pin = cli._pin
    calls = _record_preparation(monkeypatch)
    monkeypatch.setattr(cli, "_pin", pin)
    frame = seam._frame()
    monkeypatch.setattr(cli, "load_uk_national_frame", lambda path: (frame, None))
    authenticated = passing_household_base(
        tmp_path if part_directory is None else part_directory,
        json.loads(json.dumps(fields)),
    )
    monkeypatch.setattr(
        calibration_run,
        "load_bound_spine_checkpoint",
        lambda *args, **kwargs: authenticated,
    )
    args = arguments(tmp_path, *extra)
    return calls, lambda: cli.prepare_full_build(args)


def _local_household_base_stop(prepare) -> dict[str, tuple[str, ...]]:
    """Call ``prepare``, which stage ``calibration.household_base`` must
    stop: each blocking entry's failures."""
    from microcosm.build.check_run import StageBlockedError

    with pytest.raises(StageBlockedError) as stopped:
        prepare()
    assert stopped.value.stopped_at == "calibration.household_base"
    (result,) = stopped.value.results
    return {
        entry_id: tuple(result.verdicts[entry_id].failures)
        for entry_id in result.blocking
    }


@pytest.mark.parametrize(
    "roster",
    [
        pytest.param(
            _packaged_sidecar_roster, id="the packaged roster but no geography block"
        ),
        pytest.param(lambda: _PRE_GEOGRAPHY_ROSTER, id="a pre-geography roster"),
        pytest.param(
            lambda: _without_geography(geography_first_sidecar_fields("frs_spine")),
            id="every stage but no geography block",
        ),
    ],
)
def test_a_bound_spine_that_does_not_assign_areas_stops_at_the_household_base_stage(
    tmp_path, monkeypatch, roster
):
    """``--input-h5``: stage ``calibration.household_base`` checks the
    authenticated sidecar's roster once the ladder and the household base
    are pinned and the checkpoint authenticated, before any graph is
    composed (microcosm#931; 2.1 · 1), and its entry's one failure is the
    posture check's own refusal, naming every missing name and nothing
    else."""
    fields = roster()
    calls, prepare = _bound_household_base_preparation(tmp_path, monkeypatch, fields)
    failures = _local_household_base_stop(prepare)
    assert failures == {"uk_household_base_roster": (_posture_refusal(fields),)}
    (message,) = failures["uk_household_base_roster"]
    assert "the bound spine's build sidecar lacks:" in message
    assert message.endswith("geography block.")
    assert calls == []


@pytest.mark.parametrize("missing", SIDECAR_GEOGRAPHY_KEYS)
def test_a_bound_spine_whose_geography_block_lacks_a_key_is_refused(
    tmp_path, monkeypatch, missing
):
    """A sidecar that records every geography-first stage and operation but
    whose block lacks one key stops the preparation at the household-base
    stage, naming that key alone, before any graph is composed."""
    roster = geography_first_sidecar_fields("frs_spine")
    del roster["geography"][missing]
    calls, prepare = _bound_household_base_preparation(tmp_path, monkeypatch, roster)
    failures = _local_household_base_stop(prepare)
    assert failures == {"uk_household_base_roster": (_posture_refusal(roster),)}
    assert failures["uk_household_base_roster"][0].endswith(
        f"lacks: geography key {missing}."
    )
    assert calls == []


def test_a_bound_spine_whose_sidecar_cannot_be_read_is_refused_before_it_is_checked(
    tmp_path, monkeypatch
):
    """An absent, malformed or non-object sidecar is refused by the bound
    loader once the inputs are pinned, as it refuses it before it reads the
    frame: the preparation no longer reads the sidecar before it pins them
    (2.1 · 1), the household-base stage never runs and no graph is
    composed."""
    from microcosm.build.uk_runtime import calibration_run

    load_bound_spine_checkpoint = calibration_run.load_bound_spine_checkpoint
    pin = cli._pin
    calls = _record_preparation(monkeypatch)
    monkeypatch.setattr(cli, "_pin", pin)
    monkeypatch.setattr(cli, "load_uk_national_frame", lambda path: (object(), None))
    monkeypatch.setattr(
        calibration_run, "load_bound_spine_checkpoint", load_bound_spine_checkpoint
    )
    args = arguments(tmp_path)
    sidecar = tmp_path / "spine.build.json"
    for text, needle in (
        (None, "absent"),
        ("{", "is invalid JSON"),
        ("[]", "must be a JSON object"),
    ):
        if text is not None:
            sidecar.write_text(text)
        with pytest.raises(ValueError, match=f"input H5 build sidecar {needle}"):
            cli.prepare_full_build(args)
    assert calls == []
    assert not list(tmp_path.rglob("*.check_results.json"))


def test_a_bound_spine_on_the_packaged_roster_goes_on_once_it_records_its_block(
    tmp_path, monkeypatch
):
    """The packaged spec's roster is geography-first (microcosm#931): a bound
    spine whose authenticated sidecar records its stages and kinds and a
    geography block passes stage ``calibration.household_base``, and the
    preparation goes on to compose its graph (2.1 · 1)."""
    roster = {**_packaged_sidecar_roster(), "geography": synthetic_spine_geography()}
    calls, prepare = _bound_household_base_preparation(tmp_path, monkeypatch, roster)
    with pytest.raises(_StandInStopError):
        prepare()
    assert calls == ["bound_spine_graph"]


def test_a_bound_spine_read_through_its_named_sidecar_goes_on_once_geography_first(
    tmp_path, monkeypatch
):
    """A geography-first household base passes the household-base stage,
    which reads the part file its sidecar binds beside ``--input-sidecar``
    where one is named (in another folder here) and beside the spine
    otherwise, and the preparation goes on to compose its graph
    (2.1 · 1)."""
    fields = geography_first_sidecar_fields("frs_spine")
    named = tmp_path / "named" / "named.build.json"
    named.parent.mkdir()
    named.write_text(json.dumps(fields))
    calls, prepare = _bound_household_base_preparation(
        tmp_path,
        monkeypatch,
        fields,
        "--input-sidecar",
        str(named),
        part_directory=named.parent,
    )
    with pytest.raises(_StandInStopError):
        prepare()
    assert calls == ["bound_spine_graph"]
    # The same roster beside the spine, where no sidecar is named, passes too.
    calls, prepare = _bound_household_base_preparation(tmp_path, monkeypatch, fields)
    with pytest.raises(_StandInStopError):
        prepare()
    assert calls == ["bound_spine_graph"]


def test_a_bound_spine_is_checked_on_the_sidecar_it_authenticates(
    tmp_path, monkeypatch
):
    """Stage ``calibration.household_base`` reads the sidecar the bound
    loader authenticates, the one the build binds, and not the file beside
    the spine: a geography-first file whose authenticated sidecar does not
    assign areas stops the preparation there, before its graph is made
    (2.1 · 1)."""
    _write_sidecar(tmp_path, geography_first_sidecar_fields("frs_spine"))
    calls, prepare = _bound_household_base_preparation(
        tmp_path, monkeypatch, _PRE_GEOGRAPHY_ROSTER
    )
    assert _local_household_base_stop(prepare) == {
        "uk_household_base_roster": (_posture_refusal(_PRE_GEOGRAPHY_ROSTER),)
    }
    assert calls == []


def test_a_dense_build_on_a_spine_without_areas_fails_before_any_graph_runs(
    tmp_path, monkeypatch, capsys
):
    """Through ``main``, stage ``calibration.household_base`` stops the build
    once the household base is pinned and authenticated (2.1 · 1): the
    attempt closes failed, with the stop as its message, naming the roster
    entry and the posture check's own refusal, and no graph composed or run;
    a dry run raises the stop and writes nothing under its ``--out``."""
    from microcosm.build.check_run import StageBlockedError
    from microcosm.build.logbook import load_spool_rows
    from microcosm.build.uk_runtime import hmrc_uprating

    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)
    monkeypatch.setattr(
        hmrc_uprating, "assert_installed_engine_is_pinned", lambda: "fixture"
    )
    roster = _packaged_sidecar_roster()
    calls, _ = _bound_household_base_preparation(tmp_path, monkeypatch, roster)
    for name in ("run_graph", "compile_graph", "uk_full_graph"):
        monkeypatch.setattr(
            cli,
            name,
            lambda *a, _name=name, **k: pytest.fail(f"{_name} ran before the refusal"),
        )
    refusal = _posture_refusal(roster)
    stopped_line = f"  - [uk_household_base_roster] {refusal}"
    args = arguments(tmp_path)
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    assert cli.main([]) == 1
    assert stopped_line in capsys.readouterr().err
    failure = json.loads((args.out / "failure.json").read_text())
    assert failure["error_type"] == "StageBlockedError"
    assert failure["message"].startswith(
        "Checks stopped the build at stage 'calibration.household_base'"
    )
    assert stopped_line in failure["message"]
    rows = load_spool_rows(args.out / "logbook-spool")
    assert len(rows) == 1 and rows[0].disposition == "failed"
    assert calls == []
    dry = arguments(tmp_path, "--dry-run", "--out", str(tmp_path / "dry"))
    monkeypatch.setattr(cli, "parse_args", lambda argv: dry)
    with pytest.raises(StageBlockedError) as stopped:
        cli.main([])
    assert stopped.value.stopped_at == "calibration.household_base"
    assert stopped_line in str(stopped.value)
    assert not (tmp_path / "dry").exists()


#: The lead of a local-area release candidate's refusal of its household base.
_RELEASE_CANDIDATE_SPINE = (
    "--release-candidate builds only on a release-candidate spine (microcosm#931): "
)


def _calibration_part(out: Path) -> dict:
    """The calibration part file a local-area build writes under ``out``."""
    (part,) = json.loads((out / f"{STEM}.calibration.check_results.json").read_text())[
        "parts"
    ]
    return part


def _outcome_statuses(part: dict) -> dict[str, str]:
    return {
        row["entry"]: row["status"]
        for stage in part["stages"]
        for row in stage["outcomes"]
    }


def test_a_release_candidate_on_a_non_release_household_base_is_a_failed_entry(
    tmp_path, monkeypatch
):
    """``--input-h5`` with ``--release-candidate``: the build's check that a
    release candidate's household base is a release's is entry
    ``uk_local_household_base_release_candidate`` of stage
    ``calibration.household_base`` (2.1 · 2), decided once the household base
    is authenticated and before any graph is composed. A household base of
    one clone that was not built as a release candidate fails it with the
    refusal's own message, which names its K beside the doctrine's and its
    posture, and the calibration part file is stopped at the stage."""
    supports, _ = release_spine_supports(monkeypatch, tmp_path / "supports")
    fields = geography_first_sidecar_fields("frs_spine")
    calls, prepare = _bound_household_base_preparation(
        tmp_path, monkeypatch, fields, "--release-candidate", *supports
    )
    failures = _local_household_base_stop(prepare)
    assert set(failures) == {"uk_local_household_base_release_candidate"}
    (message,) = failures["uk_local_household_base_release_candidate"]
    assert message.startswith(_RELEASE_CANDIDATE_SPINE)
    assert "its geographic clone count is K = 1, not the doctrine's K = 5" in message
    assert "it was not built as a release candidate" in message
    assert calls == []
    part = _calibration_part(tmp_path / "out")
    assert part["stopped_at"] == "calibration.household_base"
    assert part["run"]["release_candidate"] is True
    # Not a release candidate, the same household base passes the entry.
    calls, prepare = _bound_household_base_preparation(tmp_path, monkeypatch, fields)
    with pytest.raises(_StandInStopError):
        prepare()
    assert calls == ["bound_spine_graph"]


def _composed_spine_request(monkeypatch, roster) -> list[str]:
    """A spine request's preparation with its composed spine standing in:
    ``roster`` (sidecar fields ``stages`` and ``operations``) is the composed
    spine's, at the request's ``--n-clones`` (1 if it names none), and it
    composes no geography block. The ladder is pinned for real, and the
    committed Chronicle feed stands in with the request's pins, so the first
    step after stage ``calibration.household_base`` that the recording
    stand-ins hold is the full graph's composer (``uk_full_graph``)."""
    from microcosm.build.uk_runtime import graph as uk_graph
    from microcosm.build.uk_runtime import spine_build

    pin = cli._pin
    calls = _record_preparation(monkeypatch)
    monkeypatch.setattr(cli, "_pin", pin)

    def parse(argv):
        clones = int(argv[argv.index("--n-clones") + 1]) if "--n-clones" in argv else 1
        return SimpleNamespace(
            n_clones=clones,
            sample_fraction=1.0,
            sample_seed=None,
            smoke="--smoke" in argv,
            release_candidate=False,
        )

    composed = SimpleNamespace(
        graph=None,
        kernels=None,
        sources={},
        stages=tuple(
            SimpleNamespace(
                stage=name,
                operations=tuple(
                    SimpleNamespace(kind=kind)
                    for kind in roster["operations"].get(name, ())
                ),
            )
            for name in roster["stages"]
        ),
        stage_names=tuple(roster["stages"]),
        engine_identity="fixture",
        frs_release=SimpleNamespace(time_period="2023"),
        geography=None,
    )
    monkeypatch.setattr(spine_build, "parse_uk_spine_args", parse)
    monkeypatch.setattr(spine_build, "prepare_uk_spine_execution", lambda raw: composed)
    monkeypatch.setattr(
        uk_graph,
        "uk_spine_endpoint",
        lambda graph: SimpleNamespace(population="uk.spine.population"),
    )
    monkeypatch.setattr(
        cli,
        "load_uk_chronicle_feed",
        lambda: SimpleNamespace(facts_sha256=PIN, manifest_sha256=PIN),
    )
    return calls


def test_a_spine_request_decides_the_household_base_stage_in_the_preparation(
    tmp_path, monkeypatch
):
    """``--spine-request``: stage ``calibration.household_base`` is decided in
    the preparation on the roster of the spine the request composes, before
    any graph is composed or run (2.1 · 2). A composed roster without the
    area stages stops the preparation there: the roster entry's one failure
    is the posture check's own refusal of a spine request's roster, and the
    calibration part file under ``--out`` is stopped at the stage, with the
    two checks of a household-base file not applicable. A geography-first
    roster passes the stage, which is saved for the part the build finishes
    after the graph, and the preparation goes on to compose its graph."""
    from microcosm.build.check_run import StageBlockedError

    pre = _PRE_GEOGRAPHY_ROSTER
    calls = _composed_spine_request(monkeypatch, pre)
    args = _request_arguments(tmp_path)
    with pytest.raises(StageBlockedError) as stopped:
        cli.prepare_full_build(args)
    assert stopped.value.stopped_at == "calibration.household_base"
    (result,) = stopped.value.results
    assert result.blocking == ("uk_household_base_roster",)
    refusal = _posture_refusal(pre, from_sidecar=False)
    assert "the spine request's stage roster lacks:" in refusal
    assert result.verdicts["uk_household_base_roster"].failures == (refusal,)
    assert calls == []
    part = _calibration_part(args.out)
    assert part["stopped_at"] == "calibration.household_base"
    assert part["run"]["conditions"] == {
        "uk_household_base_from_file": False,
        "uk_national_role": False,
    }
    statuses = _outcome_statuses(part)
    for entry_id in (
        "uk_household_base_spine_checks_passed",
        "uk_household_base_isa_income_contract",
    ):
        assert statuses[entry_id] == "not_applicable"
    first = _without_geography(geography_first_sidecar_fields("frs_spine"))
    calls = _composed_spine_request(monkeypatch, first)
    (tmp_path / "passing").mkdir()
    passing = _request_arguments(tmp_path / "passing")
    with pytest.raises(_StandInStopError):
        cli.prepare_full_build(passing)
    assert calls == ["uk_full_graph"]
    saved = passing.out / ".check_runs" / "calibration.household_base.json"
    (part,) = json.loads(saved.read_text())["parts"]
    assert [stage["stage"] for stage in part["stages"]] == [
        "calibration.household_base"
    ]
    assert part["stages"][0]["status"] == "passed"


def test_a_spine_request_stopped_at_the_household_base_stage_writes_its_calibration_part(
    tmp_path, monkeypatch, capsys
):
    """Through ``main``, a spine request whose composed roster does not assign
    areas is stopped in its preparation by stage
    ``calibration.household_base`` (2.1 · 2): the attempt closes failed, with
    the stop as its message, as a refused household-base file does
    (2.1 · 1), the calibration part file under ``--out`` is stopped at the
    stage, and no graph is composed or run."""
    from microcosm.build.logbook import load_spool_rows

    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)
    pre = _PRE_GEOGRAPHY_ROSTER
    calls = _composed_spine_request(monkeypatch, pre)
    monkeypatch.setattr(
        cli, "run_graph", lambda *a, **k: pytest.fail("run_graph ran before the stop")
    )
    stopped_line = (
        f"  - [uk_household_base_roster] {_posture_refusal(pre, from_sidecar=False)}"
    )
    args = _request_arguments(tmp_path)
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    assert cli.main([]) == 1
    assert stopped_line in capsys.readouterr().err
    failure = json.loads((args.out / "failure.json").read_text())
    assert failure["error_type"] == "StageBlockedError"
    assert stopped_line in failure["message"]
    rows = load_spool_rows(args.out / "logbook-spool")
    assert len(rows) == 1 and rows[0].disposition == "failed"
    assert _calibration_part(args.out)["stopped_at"] == "calibration.household_base"
    assert calls == []


@pytest.mark.parametrize(
    ("request_arguments", "dense_arguments"),
    [
        pytest.param(("--smoke", "--n-clones", "1"), (), id="n-clones"),
        pytest.param(
            ("--smoke",),
            ("--candidate-clone-counts", "1"),
            id="candidate-clone-counts",
        ),
    ],
)
def test_a_spine_request_release_candidate_dry_run_is_still_refused(
    tmp_path, monkeypatch, request_arguments, dense_arguments
):
    """A release candidate on a spine request at K = 1 was refused in a dry
    run, before the graph, and still is (2.1 · 2): stage
    ``calibration.household_base`` runs in the preparation, in a temporary
    folder, and its release-candidate entry fails with the refusal's own
    message, naming every failure; so does the same request planned over
    candidate clone count 1. The dry run writes nothing under ``--out``."""
    from microcosm.build.check_run import StageBlockedError

    first = _without_geography(geography_first_sidecar_fields("frs_spine"))
    calls = _composed_spine_request(monkeypatch, first)
    args = _request_arguments(
        tmp_path,
        "--release-candidate",
        "--dry-run",
        *dense_arguments,
        request_arguments=request_arguments,
    )
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    with pytest.raises(StageBlockedError) as stopped:
        cli.main([])
    assert stopped.value.stopped_at == "calibration.household_base"
    (result,) = stopped.value.results
    assert result.blocking == ("uk_local_household_base_release_candidate",)
    assert result.verdicts["uk_local_household_base_release_candidate"].failures == (
        _RELEASE_CANDIDATE_SPINE
        + "; ".join(
            [
                "its geographic clone count is K = 1, not the doctrine's K = 5",
                "its FRS years are ['2024_25'], not the doctrine's "
                "['2022_23', '2023_24', '2024_25']",
                "it was not built as a release candidate",
                "it records no geography binding (a spine that runs no area "
                "draw writes none)",
            ]
        )
        + ".",
    )
    assert calls == []
    assert not args.out.exists()


#: The parts a local-area build finishes after its graph, and their stages.
_BUILD_PARTS = {
    "calibration": ["calibration.household_base", "calibration.end"],
    "national": ["national.preflight", "national.end"],
    "local": ["local.end"],
    "local_diagnostic": ["local_diagnostic.end"],
}


def test_uk_dense_build_writes_its_parts(tmp_path, monkeypatch):
    """The local-area build finishes its four parts after the graph (2.1 · 2):
    ``calibration`` with the household-base stage its preparation saved and
    the calibrated check node's ``calibration.end``, ``national`` with the
    source preflight's stage, recorded from its report's outcomes, and the
    calibrated node's, ``local`` and ``local_diagnostic``. Each part file is
    written beside the dataset, finished in a run that enforces, every stage
    passed, and listed in the candidate manifest's outputs with its SHA-256
    and size."""
    pytest.importorskip("tables")
    status, out = run_dense_main(tmp_path, monkeypatch)
    assert status == 0
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    for part, stages in _BUILD_PARTS.items():
        path = out / f"{STEM}.{part}.check_results.json"
        data = path.read_bytes()
        assert manifest["outputs"][f"{part}_check_results"] == {
            "path": str(out.resolve() / path.name),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
        (result,) = json.loads(data)["parts"]
        assert result["part"] == part
        assert (result["finished"], result["stopped_at"]) == (True, None)
        assert result["run"]["mode"] == "enforce"
        assert result["run"]["release_candidate"] is False
        assert [stage["stage"] for stage in result["stages"]] == stages
        assert {stage["status"] for stage in result["stages"]} == {"passed"}


def test_dense_local_fit_failures_still_export(tmp_path, monkeypatch):
    """The three local fit entries never stop the export
    (``classify_full_gate_outcomes``): a full-sample build whose local fit
    entries fail still exports its candidate, the gate report permitting the
    artifact, while its local part file records the failures, stopped at
    ``local.end`` in the part's run, which enforces (2.1 · 2)."""
    from microcosm.build.uk_runtime.full_gates import _LOCAL_FIT_GATES

    pytest.importorskip("tables")
    failed = tuple(
        (entry_id, "synthetic local fit failure")
        for entry_id in sorted(_LOCAL_FIT_GATES)
    )
    _, out = run_dense_main(tmp_path, monkeypatch, failed=failed)
    report = json.loads((out / cli.FULL_GATE_REPORT_FILENAME).read_text())
    assert report["enforcement"]["artifact_permitted"] is True
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert (out / Path(manifest["outputs"]["dataset"]["path"]).name).exists()
    (local,) = json.loads((out / f"{STEM}.local.check_results.json").read_text())[
        "parts"
    ]
    assert local["stopped_at"] == "local.end"
    statuses = _outcome_statuses(local)
    assert {entry_id: statuses[entry_id] for entry_id in _LOCAL_FIT_GATES} == {
        entry_id: "failed" for entry_id in _LOCAL_FIT_GATES
    }


def test_the_full_build_samples_nothing_of_its_own():
    """The config's rung is the spine's: no field samples the pool again, and
    none chooses an assignment, a vintage or a lineage conversion
    (microcosm#931)."""
    import dataclasses

    config = UKFullBuildConfig(calibration_year=2025, source_sample_fraction=0.1)
    assert config.effective_sample_fraction == 0.1
    assert {field.name for field in dataclasses.fields(config)}.isdisjoint(
        {
            "sample_fraction",
            "sample_seed",
            "geography_assignment",
            "source_vintage",
            "constituency_vintage",
            "source_lineage_modulus",
        }
    )


def test_households_only_binds_the_census_family_on_the_selection_node():
    config = UKFullBuildConfig(
        calibration_year=2025, target_families=("census_households/constituency",)
    )
    assert config.target_families == ("census_households/constituency",)
    with pytest.raises(ValueError, match="target families"):
        UKFullBuildConfig(calibration_year=2025, target_families=())


def test_cli_cold_and_required_replay_recreate_dataset_and_sidecars(
    tmp_path, monkeypatch
):
    pytest.importorskip("tables")
    args = arguments(tmp_path)
    first = prepared(tmp_path)
    assert cli.execute_full_build(first, args) == 0
    out = args.out
    expected = json.loads((out / "build.json").read_text())
    assert expected["readback_passed"] is True
    assert expected["release_authorized"] is False
    assert expected["release_role"] == "dense"
    from microcosm.graph import (
        ContentStore,
        collect_execution_evidence,
        load_run_evidence,
    )
    from microcosm.graph.execution_overlay import load_execution_overlay

    schema = json.loads((out / "graph.schema.json").read_bytes())
    store = ContentStore(out / ".graph-store", create=False)
    overlay = collect_execution_evidence(
        schema,
        runs=load_run_evidence(out / "execution.evidence.json", store=store),
        store=store,
    )
    assert any(
        node["id"] == "uk.full.export.readback" for node in schema["graph"]["nodes"]
    )
    assert [phase["phase"] for phase in overlay["phases"]][-2:] == ["export", "final"]
    # The build writes the overlay the collector projects; it projects nothing.
    assert load_execution_overlay(out / "graph.execution.json") == overlay
    assert not (out / "graph.orrery.json").exists()
    assert (out / f"{STEM}.targets.csv").read_text().startswith("name,target_name")
    cold = json.loads((out / cli.MANIFEST_FILENAME).read_text())["execution"]
    assert cold["nodes_total"] > 0 and cold["nodes_reused"] == 0
    assert cold["nodes_computed"] == cold["nodes_total"]
    assert cold["earlier_attempts"] == []
    # An attempt of another request on the same store is counted, not listed.
    attempts = Path(cold["attempt_directory"]).parent
    (attempts / "unrelated").mkdir()
    (attempts / "unrelated" / "request.json").write_text(
        json.dumps({"schema": "other-request", "attempt": {"build_id": "x"}})
    )
    for path in out.iterdir():
        if path.is_file():
            path.unlink()

    def forbidden(*args):
        raise AssertionError(
            "Required replay repeated a completed numerical/evidence node"
        )

    for kernel in (Fixture, Evidence, Holdout, Targets):
        monkeypatch.setattr(kernel, "run", forbidden)
    args.resume = "require"
    assert cli.execute_full_build(prepared(tmp_path), args) == 0
    actual = json.loads((out / "build.json").read_text())
    assert actual["content_sha256"] == expected["content_sha256"]
    # The replay records that it reused the cold attempt's work and names it.
    replay = json.loads((out / cli.MANIFEST_FILENAME).read_text())["execution"]
    assert replay["nodes_reused"] > 0
    assert replay["nodes_total"] == replay["nodes_reused"] + replay["nodes_computed"]
    assert [Path(item["directory"]) for item in replay["earlier_attempts"]] == [
        Path(cold["attempt_directory"])
    ]
    assert replay["earlier_attempts_on_store"] == 2
    assert replay["earlier_attempts_same_request"] == 1
    assert replay["graph_store"] == cold["graph_store"]
    # The output names come from the dense posture and the FRS vintage.
    assert (out / f"{STEM}.h5").is_file()
    assert (out / f"{STEM}.holdout.json").is_file()
    assert (out / f"{STEM}.local_gates.json").is_file()
    assert not (out / "microcosm_uk_2025.h5").exists()


@pytest.mark.parametrize("sized", (False, True), ids=("unsized", "sized"))
def test_each_graph_phase_keeps_only_the_versions_it_reads(
    tmp_path, monkeypatch, sized
):
    """Only the export phase keeps a population: the one the H5 is written from.

    A graph run frees every version its caller does not name (#931). A sized
    request writes the size checkpoint, but this graph runs no size search, so
    the numerical phase keeps no pool. The build drops the numerical manifest,
    which can hold the pool, before the export run starts.
    """
    pytest.importorskip("tables")
    extra = ("--dataset-households", "2") if sized else ()
    args = arguments(tmp_path, *extra)
    build = prepared(tmp_path, size_households=2 if sized else None)
    runs = []
    manifests = []
    run_graph = cli.run_graph

    def recorded(compiled, **kwargs):
        alive = [manifest() is not None for manifest in manifests]
        manifest = run_graph(compiled, **kwargs)
        runs.append((kwargs["retain_populations"], set(manifest.populations), alive))
        manifests.append(weakref.ref(manifest))
        return manifest

    monkeypatch.setattr(cli, "run_graph", recorded)
    # Reference counting alone must free the manifest; no collection may help.
    gc.disable()
    try:
        assert cli.execute_full_build(build, args) == 0
    finally:
        gc.enable()
    assert cli._writes_size_checkpoint(args) is sized
    # The preflight, the numerical phase, the export and the certification run.
    assert [retained for retained, _, _ in runs] == [
        (),
        (),
        (build.full.population,),
        (),
    ]
    assert all(set(retained) == attached for retained, attached, _ in runs)
    # The export run, the third, starts with the second run's manifest gone.
    _, _, alive_at_export = runs[2]
    assert alive_at_export[1] is False


@pytest.mark.parametrize(
    ("extra", "searched", "kept"),
    [
        (("--dataset-households", "2"), True, ("uk.full.pool",)),
        (("--dataset-households", "2"), False, ()),
        (("--dataset-households", "2", "--no-size-checkpoint"), True, ()),
        ((), True, ()),
    ],
    ids=("checkpointed", "no-size-search", "no-checkpoint", "unsized"),
)
def test_the_numerical_phase_keeps_the_pool_only_for_the_size_checkpoint(
    tmp_path, extra, searched, kept
):
    """The size checkpoint reads the pool, so that phase keeps it when it runs."""
    args = arguments(tmp_path, *extra)
    compiled = SimpleNamespace(
        order=("uk.full.pool", *(("uk.full.size_search",) if searched else ()))
    )
    assert cli._size_checkpoint_populations(args, compiled) == kept


def test_the_kept_pool_is_the_version_the_declared_size_search_reads(tmp_path):
    """The name the numerical phase keeps is a version of that phase's graph.

    ``run_graph`` refuses a name that is not, but only when the numerical
    phase starts, after the preflight. So the real dense declarations are
    checked here: the size search reads the pool the checkpoint is built from.
    """
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.graph import uk_spine_endpoint, uk_spine_graph
    from microcosm.build.uk_runtime.graph_build import UKFullBuildConfig, uk_full_graph
    from microcosm.build.uk_runtime.graph_calibration import UKGraphCalibrationConfig
    from microcosm.build.uk_runtime.graph_evidence import add_uk_spine_gate_nodes
    from microcosm.build.uk_runtime.graph_terminal import append_uk_full_gate_nodes
    from microcosm.graph import compile_graph

    spine = add_uk_spine_gate_nodes(
        uk_spine_graph(source_mode="split"),
        spec=load_country_spec("uk"),
        engine_identity="declaration-only",
    )
    full = uk_full_graph(
        UKFullBuildConfig(
            calibration_year=2025,
            calibration=UKGraphCalibrationConfig(dataset_households=100),
        ),
        spine=spine,
    )
    graph = append_uk_full_gate_nodes(
        full.graph,
        calibration=full.calibration,
        spine_stage_names=uk_spine_endpoint(spine).stage_names,
        engine_identity="declaration-only",
        review_date="2026-10-08",
    )
    numerical = compile_graph(cli._through(graph, "uk.full.gates.calibrated"))
    kept = cli._size_checkpoint_populations(
        arguments(tmp_path, "--dataset-households", "100"), numerical
    )
    assert kept == (numerical.versions[cli._SIZE_SEARCH],)
    assert set(kept) <= set(numerical.versions.values())


def test_the_dense_gate_replay_binds_an_attempt_the_contract_accepts(tmp_path):
    """The six local outcomes of the graph's terminal document become a
    battery report bound to the attempt, which the dense contract accepts."""
    from microcosm.build.uk_runtime.graph_national import replay_uk_dense_gate_battery
    from microcosm.data.contract import _check_uk_dense_gate_report

    document = json.loads(gate_payload("end", release_candidate=True))
    path = tmp_path / f"{STEM}.local_gates.json"
    report = replay_uk_dense_gate_battery(
        document,
        report_path=path,
        release_id="uk-local-candidate-f100-s0-test",
        release_candidate=True,
    )
    assert json.loads(path.read_text()) == report
    assert set(report["gates"]) == set(uk_part_ids("local"))
    # The replay runs only on a build whose selection claims local fit.
    assert report["conditions"] == {"uk_local_targets_selected": True}
    assert report["posture"] == "local_candidate"
    assert report["shippable"] is True
    failures: list[str] = []
    _check_uk_dense_gate_report(
        report, failures=failures, attempt_id="uk-local-candidate-f100-s0-test"
    )
    assert failures == []
    # A dev-posture document cannot be replayed as a release candidate.
    with pytest.raises(ValueError, match="another release posture"):
        replay_uk_dense_gate_battery(
            json.loads(gate_payload("end")),
            report_path=path,
            release_id="uk-local-candidate-f100-s0-test",
            release_candidate=True,
        )


def test_the_dense_gate_replay_needs_no_key_and_an_unbound_one_never_ships(
    tmp_path, monkeypatch
):
    """The local report carries no signature; only the attempt binding decides
    whether a release candidate's report may ship."""
    from microcosm.build.uk_runtime.graph_national import (
        UK_DENSE_UNBOUND_RELEASE_ID,
        replay_uk_dense_gate_battery,
    )
    from microcosm.data.contract import _check_uk_dense_gate_report

    monkeypatch.delenv(SIGNING_KEY_ENV, raising=False)
    document = json.loads(gate_payload("end", release_candidate=True))
    unbound = replay_uk_dense_gate_battery(
        document,
        report_path=tmp_path / "unbound.local_gates.json",
        release_id=None,
        release_candidate=True,
    )
    assert unbound["release_id"] == UK_DENSE_UNBOUND_RELEASE_ID
    assert unbound["shippable"] is False
    bound = replay_uk_dense_gate_battery(
        document,
        report_path=tmp_path / "bound.local_gates.json",
        release_id="uk-local-candidate-f100-s0-test",
        release_candidate=True,
    )
    signature_fields = {"signature", "signing_key_sha256", "signing_error"}
    assert not signature_fields & set(bound["attestation"])
    assert bound["shippable"] is True and bound["posture"] == "local_candidate"
    failures: list[str] = []
    _check_uk_dense_gate_report(bound, failures=failures)
    assert failures == []


def test_the_build_records_whether_it_wrote_the_local_report():
    assert cli._local_gate_report_state(None) == "not_written"
    assert cli._local_gate_report_state({"attestation": {}}) == "written"


def test_a_release_candidate_needs_no_signing_key(tmp_path, monkeypatch):
    monkeypatch.delenv(SIGNING_KEY_ENV, raising=False)
    try:
        cli.validate_cli_args(arguments(tmp_path, "--release-candidate"))
    except ValueError as error:
        pytest.fail(f"a release candidate asked for a signing key: {error}")


def test_the_national_role_checks_no_signing_key():
    from microcosm.build.uk_runtime import national_role

    assert not hasattr(national_role, "require_signing_key")


def test_a_filtered_build_writes_no_local_gate_report(tmp_path, monkeypatch):
    """No local targets, no local fit claim: the replay writes nothing rather
    than filling the excluded local gates in as not applicable."""
    from microcosm.build.uk_runtime.graph_national import replay_uk_dense_gate_battery

    national_only = {
        **support.SELECTION,
        "selector": {"geography_levels": ["country"], "explicit": False},
        "included": [{"name": "count", "period": 2025, "geography_level": "country"}],
    }
    monkeypatch.setattr(support, "SELECTION", national_only)
    path = tmp_path / f"{STEM}.local_gates.json"
    assert (
        replay_uk_dense_gate_battery(
            json.loads(gate_payload("end")),
            report_path=path,
            release_id="uk-local-candidate-f100-s0-test",
            release_candidate=False,
        )
        is None
    )
    assert not path.exists()


def test_a_filtered_build_lists_no_inapplicable_entry_as_failing(tmp_path, monkeypatch):
    """A build without local targets records the three local fit entries
    not_applicable; its candidate manifest neither lists them as failing nor
    holds them in its local scope, as when the build left them out."""
    pytest.importorskip("tables")
    national_only = {
        **support.SELECTION,
        "selector": {"geography_levels": ["country"], "explicit": False},
        "included": [{"name": "count", "period": 2025, "geography_level": "country"}],
    }
    monkeypatch.setattr(support, "SELECTION", national_only)
    args = arguments(tmp_path)
    assert cli.execute_full_build(prepared(tmp_path), args) == 0
    manifest = json.loads((args.out / "rowwise_candidate_manifest.json").read_text())
    local_fit_entries = {
        "uk_local_area_support",
        "uk_local_target_fit",
        "uk_local_per_family_fit",
    }
    assert manifest["failing_gate_ids"] == []
    assert manifest["local_gate_scope"] == sorted(
        set(uk_part_ids("local")) - local_fit_entries
    )


def test_a_release_candidate_needs_local_targets(tmp_path):
    cli.validate_cli_args(arguments(tmp_path, "--release-candidate"))
    with pytest.raises(ValueError, match="--target-geographies without"):
        cli.validate_cli_args(
            arguments(
                tmp_path,
                "--release-candidate",
                "--target-geographies",
                "country,region",
            )
        )
    cli.validate_cli_args(
        arguments(tmp_path, "--release-candidate", "--target-geographies", "la")
    )


def test_a_thin_brma_row_projects_with_its_figures(tmp_path, monkeypatch):
    """María's ruling of 2026-10-26: a row resting on fewer than ten source
    households carries its figures, so the manifest's error summaries and
    family fit cover it, and the solve block counts nothing as withheld."""
    pytest.importorskip("tables")
    monkeypatch.setattr(support, "THIN_BRMA_ROW", True)
    args = arguments(tmp_path, "--release-candidate")
    assert cli.execute_full_build(prepared(tmp_path, release_candidate=True), args) == 0
    manifest = json.loads((args.out / "rowwise_candidate_manifest.json").read_text())
    solve = manifest["solve"]
    assert solve["n_targets"] == 2
    assert "model_figures_withheld" not in solve
    assert solve["max_abs_relative_error"] == pytest.approx(0.1)
    assert solve["median_abs_relative_error"] == pytest.approx(0.05)
    assert sorted(row["family"] for row in manifest["fit"]["local_by_family"]) == [
        "census_households",
        "private_rent",
    ]


def test_dense_run_projects_the_rowwise_candidate_manifest(tmp_path):
    pytest.importorskip("tables")
    args = arguments(tmp_path, "--release-candidate")
    build = prepared(tmp_path, release_candidate=True)
    bind_synthetic_spine(args, build)
    assert cli.execute_full_build(build, args) == 0
    out = args.out
    manifest = json.loads((out / "rowwise_candidate_manifest.json").read_text())
    assert manifest["schema_version"] == 4
    assert manifest["build_kind"] == "uk_rowwise_calibrated_candidate"
    # The support block counts areas and states the minima (María's ruling
    # of 2026-10-26 dropped their withholding, microcosm#1301).
    support = manifest["support"]
    assert (support["areas_checked"], support["min_nonzero_households"]) == (4, 1)
    assert (
        support["by_geography_level"]["constituency"]["min_nonzero_source_households"]
        == 1
    )
    assert manifest["release_role"] == "dense"
    assert manifest["release_id"] == UK_DENSE_RELEASE_ID
    assert manifest["parameters"]["release_role"] == "dense"
    assert manifest["parameters"]["release_candidate"] is True
    assert (
        manifest["parameters"]["doctrine"]
        == cli.UK_ROWWISE_DENSE_POSTURE.doctrine_bounds()
    )
    assert (manifest["parameters"]["n_clones"], manifest["parameters"]["epochs"]) == (
        5,
        2000,
    )
    # The doctrine block names the local line's pooled FRS years
    # (microcosm#1765).
    assert manifest["parameters"]["doctrine"]["frs_vintages"] == [
        "2022_23",
        "2023_24",
        "2024_25",
    ]
    # The pool's clone count, sampling and areas are the spine's
    # (microcosm#931): the manifest reads them from the request's spine
    # binding, and its ladder gate from the export descriptor.
    spine = build.bindings["spine"]
    assert manifest["sampling"] == spine["sampling"]
    assert manifest["identity"]["sampling"] == spine["sampling"]
    assert manifest["geography"]["assignment"] == synthetic_geography_binding(5)
    assert manifest["geography"]["ladder_gate"]["phase"] == "post_calibration"
    assert manifest["geography"]["ladder_gate"]["passed"] is True
    assert manifest["gate"] == manifest["geography"]["ladder_gate"]
    assert "uk.full.export.prepare" in manifest["graph"]["artifacts"]
    assert not {"uk.full.sample", "uk.full.geography_gate"} & set(
        manifest["graph"]["artifacts"]
    )
    for key in (
        "solve",
        "fit",
        "weights",
        "cross_grain",
        "census_household_uprating",
        "outputs",
        "releasable",
        "identity",
        "bound_target_families",
        "binding_adjudications",
        "measure_exclusions",
        "blocked_at_f100",
        "blocking_failures",
        "diagnostic_failures",
        "release_gate_failures_not_enforced",
        "failing_gate_ids",
        "sampling",
        "rung_surface",
        "support",
        "geography",
        "vintages",
        "graph",
    ):
        assert key in manifest, key
    assert set(manifest["identity"]) >= {
        "code",
        "ladder",
        "runtime",
        "spine",
        "targets",
    }
    assert manifest["identity"]["spine"]["pin_verified"] is True
    assert manifest["identity"]["ladder"]["pin_verified"] is True
    assert manifest["identity"]["targets"]["paired_ladder_sha256"] == PIN
    assert manifest["solve"]["n_targets_by_kind"] == {
        "local": 0,
        "ladder": 1,
        "national": 0,
    }
    assert manifest["solve"]["measure_resolution"] == {"blocks": 1}
    assert manifest["solve"]["target_weight_rule_override"] == {}
    assert manifest["solve"]["n_households"] == 2
    assert manifest["solve"]["pool_households"] == 2
    # The rotated holdout is an opt-in diagnostic (microcosm#1301): a release
    # candidate that did not request it records the skip marker.
    assert manifest["parameters"]["skip_holdout"] is True
    assert manifest["fit"]["rotated_holdout"]["skipped"] is True
    assert manifest["diagnostics"]["rotated_holdout"] == {"skipped": True}
    assert manifest["fit"]["local_by_family"][0]["family"] == "census_households"
    assert manifest["weights"]["realized_max_weight_ratio_vs_design"] == 1.0
    assert manifest["weights"]["household_weight_kind"] == "calibrated"
    assert manifest["census_household_uprating"]["applied"] is True
    assert manifest["releasable"] is True and manifest["blocked_at_f100"] is False
    assert manifest["release_posture"]["release_blocking_gates_passed"] is True
    dataset = manifest["outputs"]["dataset"]
    assert Path(dataset["path"]) == out / f"{STEM}.h5"
    assert (
        dataset["sha256"]
        == hashlib.sha256((out / f"{STEM}.h5").read_bytes()).hexdigest()
    )
    assert Path(manifest["outputs"]["local_gate_report"]["path"]).name == (
        f"{STEM}.local_gates.json"
    )
    assert manifest["graph"]["epoch_rows"] == "dense_solve,size_search,size_refit"
    assert "uk.full.problem" in manifest["graph"]["artifacts"]
    # The staged bundle is every registered output plus the manifest; each
    # registered file is on disk beside it with its recorded digest.
    for entry in manifest["outputs"].values():
        path = Path(entry["path"])
        assert path.parent == out and path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]


def _spine_weight_kinds_in_graph_order() -> tuple[str, str]:
    """The kinds the spine's household weights take before and after its SPI
    support channel, read from its declarations (microcosm#931): the spine
    samples its root, its first stage, and makes its geographic clones on
    design weights, the only kind geographic_expand takes and gives, before
    the channel, whose packaged gate holds its weights to importance
    weights."""

    roster = [stage.stage for stage in load_country_spec("uk").sources.stages]
    assert roster[0] == "frs_spine"
    assert roster.index(GEOGRAPHIC_EXPAND_STAGE_NAME) < roster.index(
        "spi_support_channel"
    )
    assert UK_GEOGRAPHIC_CLONES.weight_kinds == frozenset({WeightKind.DESIGN})
    ((_, operation),) = geographic_expand_operation_parameters()
    assert operation["weight_kind_out"] == WeightKind.DESIGN.value
    gates = json.loads(files("microcosm.build.uk").joinpath("checks.json").read_text())
    (channel,) = (
        gate["parameters"]
        for gate in gates["checks"]
        if gate["id"] == "uk_stage_spi_support_channel_mass"
    )
    return WeightKind.DESIGN.value, channel["household_weight_kind"]


@pytest.mark.parametrize("fraction", [1.0, 0.1])
def test_the_dense_manifest_chains_the_weight_kinds_in_graph_order(tmp_path, fraction):
    """The dense candidate manifest's household weight kind chain lists the
    spine's sample (below f100) and geographic clones first, on design
    weights, then the staged spine's importance weights and the calibration
    (microcosm#931): both run at the start of the spine, before its SPI
    support channel, and the dense line samples and clones nothing of its
    own."""

    pytest.importorskip("tables")
    design, importance = _spine_weight_kinds_in_graph_order()
    assert (design, importance) == ("design", "importance")
    args = arguments(tmp_path)
    build = prepared(tmp_path, spine_fraction=fraction)
    bind_synthetic_spine(args, build)
    assert cli.execute_full_build(build, args) == 0
    manifest = json.loads((args.out / "rowwise_candidate_manifest.json").read_text())

    weights = manifest["weights"]
    assert weights["household_weight_kind"] == WeightKind.CALIBRATED.value
    assert weights["household_weight_kind_chain"] == [
        *([] if fraction == 1.0 else [{"stage": "sample", "kind": design}]),
        {"stage": GEOGRAPHIC_EXPAND_STAGE_NAME, "kind": design},
        {"stage": "staging", "kind": importance},
        {"stage": "rowwise_calibration", "kind": WeightKind.CALIBRATED.value},
    ]
    assert manifest["sampling"]["fraction"] == fraction


def test_release_candidate_holdout_is_opt_in(tmp_path, monkeypatch):
    """microcosm#1301: a release candidate validates without the holdout and
    records that it was not requested; --rotated-holdout runs it."""
    from microcosm.build.uk_runtime.rowwise_cli import rowwise_parameters

    release = arguments(tmp_path, "--release-candidate")
    cli.validate_cli_args(release)
    assert release.skip_holdout is True
    assert rowwise_parameters(release, source_year=2024)["skip_holdout"] is True
    rotated = arguments(tmp_path, "--release-candidate", "--rotated-holdout")
    cli.validate_cli_args(rotated)
    assert rotated.skip_holdout is False
    assert rowwise_parameters(rotated, source_year=2024)["skip_holdout"] is False
    national = cli.parse_args(_national_argv(tmp_path))
    assert national.skip_holdout is False
    assert rowwise_parameters(national, source_year=2024)["skip_holdout"] is False
    with pytest.raises(SystemExit):
        arguments(tmp_path, "--skip-holdout")


def test_a_requested_holdout_projects_its_measured_folds(tmp_path):
    pytest.importorskip("tables")
    args = arguments(tmp_path, "--release-candidate", "--rotated-holdout")
    build = prepared(tmp_path, release_candidate=True, rotated_holdout=True)
    assert cli.execute_full_build(build, args) == 0
    manifest = json.loads((args.out / "rowwise_candidate_manifest.json").read_text())
    assert manifest["parameters"]["skip_holdout"] is False
    assert manifest["fit"]["rotated_holdout"]["n_folds"] == 5
    assert "skipped" not in manifest["fit"]["rotated_holdout"]
    assert manifest["diagnostics"]["rotated_holdout"]["n_folds"] == 5


def test_blocked_gate_projects_an_unreleasable_manifest(tmp_path):
    pytest.importorskip("tables")
    args = arguments(tmp_path)
    build = prepared(tmp_path, "uk_local_target_fit")
    assert cli.execute_full_build(build, args) == 1
    manifest = json.loads((args.out / "rowwise_candidate_manifest.json").read_text())
    assert manifest["releasable"] is False
    assert manifest["blocked_at_f100"] is True
    assert manifest["blocking_failures"] == ["[uk_local_target_fit] synthetic failure"]
    assert manifest["failing_gate_ids"] == ["uk_local_target_fit"]


@pytest.mark.parametrize(
    "failure,exported",
    [
        ("uk_local_geography_ladder_post_calibration", False),
        ("uk_local_target_fit", True),
    ],
)
def test_cli_retains_failed_evidence_and_correct_status(tmp_path, failure, exported):
    if exported:
        pytest.importorskip("tables")
    args = arguments(tmp_path)
    build = prepared(tmp_path, failure)
    assert cli.execute_full_build(build, args) == 1
    assert (args.out / "uk.full.gates.calibrated.gate_report.json").is_file()
    assert (args.out / f"{STEM}.h5").exists() == exported


def test_dry_run_has_no_files_or_kernel_execution(tmp_path, monkeypatch, capsys):
    args = arguments(tmp_path, "--dry-run")
    build = prepared(tmp_path)
    monkeypatch.setattr(
        cli, "run_graph", lambda *a, **k: pytest.fail("dry run executed graph")
    )
    assert cli.execute_full_build(build, args) == 0
    assert json.loads(capsys.readouterr().out)["default_scope"] == "all_geographies"
    assert not args.out.exists()


def test_dense_dry_run_starts_and_finishes_hosted_telemetry(tmp_path, monkeypatch):
    args = arguments(tmp_path, "--dry-run")
    events = []

    class FakeEmitter:
        available = True

        def transition_stage(self, stage_id, **details):
            events.append(("stage", stage_id, details))

        def complete(self):
            events.append(("complete",))

        def close(self):
            events.append(("close",))

    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(
        cli,
        "start_telemetry_emitter",
        lambda requested, *, build_id, run_kind, **options: (
            events.append(("start", build_id, run_kind)) or FakeEmitter()
        ),
    )
    monkeypatch.setattr(
        cli, "_dry_run", lambda requested: events.append(("plan",)) or 0
    )
    monkeypatch.setattr(
        cli,
        "finalize_staging_run_bundle",
        lambda requested, telemetry: None,
    )

    assert cli.main([]) == 0
    assert [event[0] for event in events] == [
        "start",
        "stage",
        "plan",
        "complete",
        "close",
    ]
    assert events[0][2] == "dry_run"


def test_dense_preflight_failure_is_reported_by_early_emitter(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    events = []

    class FakeEmitter:
        available = True

        def transition_stage(self, stage_id, **details):
            events.append(("stage", stage_id, details))

        def fail(self, error, **classification):
            events.append(("failed", None, str(error), classification))

        def close(self):
            events.append(("close",))

    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(
        cli,
        "start_telemetry_emitter",
        lambda requested, *, build_id, run_kind, **options: (
            events.append(("start", build_id, run_kind)) or FakeEmitter()
        ),
    )

    def refuse_preflight(requested):
        events.append(("preflight",))
        raise RuntimeError("staging credential unavailable")

    monkeypatch.setattr(cli, "preflight_staged_dataset", refuse_preflight)
    monkeypatch.setattr(
        cli,
        "fail_staging_run_bundle",
        lambda telemetry, error: None,
    )
    monkeypatch.setattr(
        cli,
        "create_staging_run_bundle",
        lambda *args, **kwargs: pytest.fail("preflight failure reached staging setup"),
    )

    with pytest.raises(RuntimeError, match="staging credential unavailable"):
        cli.main([])
    assert [event[0] for event in events] == [
        "start",
        "stage",
        "preflight",
        "failed",
        "close",
    ]
    assert events[-2][1] is None
    # Raised before the attempt took over, the error is classified all the same.
    assert events[-2][3] == {"failure_class": "error", "error_code": "BUILD_FAILED"}


def test_hosted_stage_reporting_survives_staging_bundle_refusal(monkeypatch, capsys):
    from microcosm.build.staging_v2 import StagingContentError
    from microcosm.build.uk_runtime import rowwise_staging

    events = []

    class RefusingBundle:
        def stage(self, *args, **kwargs):
            raise StagingContentError("synthetic staging bundle refusal")

    class Emitter:
        def transition_stage(self, stage_id, **details):
            events.append((stage_id, details))

    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", Emitter())

    rowwise_staging.stage(
        RefusingBundle(),
        "target_compilation",
        "started",
        selected_target_count=10,
    )

    assert events == [
        (
            "target_compilation",
            {"status": "started", "message": None, "selected_target_count": 10},
        )
    ]
    assert "synthetic staging bundle refusal" in capsys.readouterr().err


def test_rejected_output_inside_source_never_writes_failure_sidecar(
    tmp_path, monkeypatch
):
    args = arguments(tmp_path)
    build = prepared(tmp_path)
    build = replace(build, sources={"fixture": tmp_path})
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "prepare_full_build", lambda args, **kwargs: build)
    assert cli.main([]) == 1
    assert not args.out.exists()


def test_input_inside_the_output_directory_is_refused_before_anything_is_written(
    tmp_path, monkeypatch
):
    """An input that would collide with a published file keeps its bytes.

    The candidate tool refused a ladder named as the manifest inside the
    output directory; the graph driver refuses any input source under the
    output directory before it writes, and the colliding file is untouched.
    """
    args = arguments(tmp_path)
    args.out.mkdir()
    collision = args.out / cli.MANIFEST_FILENAME
    collision.write_bytes(b"ladder stand-in living where the manifest goes")
    build = prepared(tmp_path)
    build = replace(build, sources={"fixture": collision})
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "prepare_full_build", lambda args, **kwargs: build)
    assert cli.main([]) == 1
    assert collision.read_bytes() == b"ladder stand-in living where the manifest goes"
    assert list(args.out.iterdir()) == [collision]


def test_main_runs_the_logbook_envelope_around_a_dense_build(tmp_path, monkeypatch):
    pytest.importorskip("tables")
    from microcosm.build.logbook import load_spool_rows

    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)
    args = arguments(tmp_path, "--seed", "7")
    build = prepared(tmp_path)
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "prepare_full_build", lambda args, **kwargs: build)
    assert cli.main([]) == 0
    rows = load_spool_rows(args.out / "logbook-spool")
    assert len(rows) == 1
    row = rows[0]
    assert row.pipeline == "uk-local-candidate"
    assert row.build_id.startswith("uk-local-candidate-f100-s7-")
    assert row.rung == "f100" and row.seed == 7
    assert row.disposition == "iterating"
    assert row.artifact_location.endswith(f"{STEM}.h5")
    assert "published" in row.phases_reached
    # The six local gates resolve in the local report; every other
    # gate in the graph's full document, by its outcome position.
    assert row.gate_verdicts and all(
        item["verdict"] == "passed" for item in row.gate_verdicts.values()
    )
    for gate_id, item in row.gate_verdicts.items():
        if gate_id in uk_part_ids("local"):
            assert item["receipt"].endswith(f".local_gates.json#/gates/{gate_id}")
        else:
            assert (
                f"{cli.FULL_GATE_REPORT_FILENAME}#/stage_reports/" in (item["receipt"])
            )
    manifest = json.loads((args.out / "rowwise_candidate_manifest.json").read_text())
    assert manifest["staging_delivery"]["enabled"] is False
    assert "staged_dataset" not in manifest


def test_main_records_a_failed_attempt_when_the_build_raises(tmp_path, monkeypatch):
    from microcosm.build.logbook import load_spool_rows

    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)
    args = arguments(tmp_path)
    build = prepared(tmp_path)
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "prepare_full_build", lambda args, **kwargs: build)
    monkeypatch.setattr(
        cli,
        "run_graph",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("synthetic refusal")),
    )
    assert cli.main([]) == 1
    failure = json.loads((args.out / "failure.json").read_text())
    assert failure["message"] == "synthetic refusal"
    rows = load_spool_rows(args.out / "logbook-spool")
    assert len(rows) == 1 and rows[0].disposition == "failed"
    receipts = list((args.out / "logbook-receipts").rglob("error.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["error_type"].endswith("RuntimeError")


@pytest.mark.parametrize("resume", ["auto", "require"])
def test_source_phase_evidence_survives_later_exception(tmp_path, monkeypatch, resume):
    args = arguments(tmp_path)
    build = prepared(tmp_path)
    assembled = Node(
        "spine.gates.assembled",
        Evidence.ref,
        population="uk.full.calibrated",
        params={"phase": "preflight", "failed": None},
        artifact_outputs=(ArtifactOutput("gate_report", FULL_GATE_REPORT_TYPE),),
    )
    transferred = replace(assembled, id="spine.gates.transferred")
    graph = replace(
        build.full.graph, nodes=(*build.full.graph.nodes, assembled, transferred)
    )
    build = replace(build, full=replace(build.full, graph=graph))
    args.out.mkdir()
    previous = b'{"kind":"previous-complete-build"}'
    (args.out / "build.json").write_bytes(previous)
    args.resume = resume
    original_run = cli.run_graph
    if resume == "require":
        original_run(
            cli.compile_graph(cli._through(graph, assembled.id)),
            sources=build.sources,
            store=cli.ContentStore(args.out / ".graph-store"),
            kernels=build.kernels,
        )
        monkeypatch.setattr(
            Fixture, "run", lambda *a: pytest.fail("Checkpoint replay reran the source")
        )
        monkeypatch.setattr(
            Evidence, "run", lambda *a: pytest.fail("Checkpoint replay reran the gate")
        )

    def refuse_transferred(compiled, **kwargs):
        if transferred.id in {node.id for node in compiled.graph.nodes}:
            raise RuntimeError("downstream source donor bin is empty")
        return original_run(compiled, **kwargs)

    monkeypatch.setattr(cli, "run_graph", refuse_transferred)
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "prepare_full_build", lambda args, **kwargs: build)
    assert cli.main([]) == 1
    assert (args.out / "build.json").read_bytes() == previous
    failure = json.loads((args.out / "failure.json").read_bytes())
    durable = Path(failure["evidence_directory"])
    assert (durable / "spine.gates.assembled.graph.json").is_file()
    assert not (durable / "spine.gates.transferred.graph.json").exists()
    gate_bytes = (durable / "spine.gates.assembled.gate_report.json").read_bytes()
    assert gate_bytes == gate_payload("preflight")
    index = json.loads((durable / "evidence-index.json").read_bytes())
    assert (
        index["artifacts"]["spine.gates.assembled/gate_report"]["sha256"]
        == hashlib.sha256(gate_bytes).hexdigest()
    )


def test_a_blocked_attempt_stages_its_bundle_locally_with_staging_local_only(
    tmp_path, monkeypatch, capsys
):
    """``--staging-local-only`` writes and validates the v2 bundle, uploads nothing.

    Only an attempt its checks blocked stages its own bundle; a finished one
    leaves it to ``run_uk_cut.py local``.

    The second half restores the candidate tool's bundle-inventory contract on
    the graph driver: the stdout manifest is the on-disk one, the run id is
    the build id, the staged inventory names every output with its digest, the
    local sums verify the directory, and the sidecars are never outputs.
    """

    pytest.importorskip("tables")
    from microcosm.build.staging_dataset import (
        SHA256SUMS_FILENAME,
        STAGED_MANIFEST_FILENAME,
    )
    from microcosm.build.staging_v2 import validate_v2_bundle

    staging_dir = tmp_path / "staging-bundle"
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--staging-dir",
        str(staging_dir),
        staging="--staging-local-only",
        failed=BLOCKED_AT_AREA_SUPPORT,
    )
    assert status == 1
    manifest = json.loads((out / "rowwise_candidate_manifest.json").read_text())
    assert manifest["staging_delivery"]["mode"] == "local_only"
    assert manifest["staging_delivery"]["upload_attempts"] == 0
    assert manifest["staged_dataset"]["mode"] == "local_only"
    assert manifest["staged_dataset"]["status"] == "skipped"
    assert manifest["staged_dataset"]["repository"] is None
    # The published bundle carries its own inventory beside the manifest.
    assert (out / STAGED_MANIFEST_FILENAME).is_file()
    assert (out / SHA256SUMS_FILENAME).is_file()

    runs = sorted(path.name for path in (staging_dir / "runs").iterdir())
    assert len(runs) == 1
    bundle = validate_v2_bundle(staging_dir, runs[0])
    assert bundle["progress"]["status"] == "blocked"
    assert bundle["run_manifest"]["run_kind"] == "calibration"
    transitions = [
        event["status"]
        for event in bundle["events"]
        if event["stage_id"] == "dataset_staging"
    ]
    assert transitions == ["started", "completed"]
    artifacts = staging_dir / "runs" / runs[0] / "artifacts"
    staged = json.loads((artifacts / "staged_dataset.json").read_text())
    assert staged["mode"] == "local_only" and staged["status"] == "skipped"
    assert (artifacts / "fit_summary.json").is_file()

    captured = capsys.readouterr()
    # The stdout manifest is the on-disk manifest, evidence blocks included.
    assert json.loads(captured.out)["staged_dataset"] == manifest["staged_dataset"]
    assert "staged dataset: skipped (local_only)" in captured.err
    run_id = runs[0]
    rows = spool_rows(out)
    assert rows[0].build_id == run_id
    run_manifest = bundle["run_manifest"]
    assert run_manifest["operation_id"] == "uk_rowwise_candidate"
    assert run_manifest["pipeline"]["id"] == "uk-local-candidate"
    assert run_manifest["non_release"] is True
    # The f100 rung stages the contract's one sampling statement, as the
    # candidate tool wrote after its sampling step (receipts R5, row 18).
    assert run_manifest["sample"] == {"mode": "full"}
    assert bundle["progress"]["sample"] == {"mode": "full"}
    assert run_manifest["delivery"]["mode"] == "local_only"
    assert run_manifest["delivery"]["upload_attempts"] == 0
    assert {a["logical_name"] for a in run_manifest["artifacts"]} == {
        "fit_summary",
        "staged_dataset",
    }
    fit_summary = json.loads((artifacts / "fit_summary.json").read_text())
    assert fit_summary["run_id"] == run_id
    assert fit_summary["gates"]["uk_local_target_fit"] == "passed"
    assert fit_summary["loss"]["final"] == manifest["solve"]["final_loss"]
    assert staged == manifest["staged_dataset"]
    # Every graph phase reports started then completed, in build order. The
    # synthetic preflight gate binds no selection node, so target compilation
    # only starts here; on the real graph it completes with the selected count.
    events = bundle["events"]
    completed = [e["stage_id"] for e in events if e["status"] == "completed"]
    assert completed == [
        "calibration",
        "gate_battery",
        "output_bundle",
        "graph_execution",
        "dataset_staging",
    ]
    assert [e["status"] for e in events if e["stage_id"] == "target_compilation"] == [
        "started"
    ]
    for stage in ("calibration", "output_bundle"):
        transitions = [e["status"] for e in events if e["stage_id"] == stage]
        assert transitions == ["started", "completed"], stage
    # The manifest carries both receipts; the bundle inventory is the outputs.
    assert manifest["staging_delivery"]["run_id"] == run_id
    assert staged["prefix"] == f"staged/{run_id}"
    assert set(staged["files"]) == {
        Path(entry["path"]).name for entry in manifest["outputs"].values()
    }
    for entry in manifest["outputs"].values():
        assert staged["files"][Path(entry["path"]).name]["sha256"] == entry["sha256"]
    # The local sums verify the directory as it is, evidence blocks included.
    for line in (out / SHA256SUMS_FILENAME).read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name
    inventory = json.loads((out / STAGED_MANIFEST_FILENAME).read_text())
    assert inventory["run_id"] == run_id and inventory["files"] == staged["files"]
    assert inventory["summary"]["releasable"] is False
    assert inventory["telemetry"] == {
        "repository": None,
        "prefix": f"runs/{run_id}",
        "mode": "local_only",
    }
    # The sidecars are evidence about the outputs, never outputs themselves.
    assert "sha256sums" not in manifest["outputs"]
    assert "staged_manifest" not in manifest["outputs"]


def test_an_attempt_refused_before_its_spine_is_bound_records_the_spines_rung(
    tmp_path, monkeypatch
):
    """A failed attempt's Logbook row carries its build id's rung, the
    spine's, read ahead of preparation, even where preparation refused before
    it bound the spine (microcosm#931)."""
    pytest.importorskip("tables")
    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)
    args = arguments(tmp_path)
    (tmp_path / "spine.build.json").write_text(
        json.dumps({"sampling": {"fraction": 0.1, "seed": 7}})
    )

    def refuse(args, **kwargs):
        raise ValueError("the stand-in spine is refused")

    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "prepare_full_build", refuse)
    assert cli.main([]) == 1
    (row,) = spool_rows(args.out)
    assert row.disposition == "failed"
    assert row.build_id.startswith("uk-local-candidate-f010-")
    assert row.rung == "f010"
    # The run itself bound nothing of the spine.
    assert (args.n_clones, args.sample_fraction) == (None, 1.0)


def test_sampled_run_stages_a_null_sample_block(tmp_path, monkeypatch):
    """A rung below f100 stages ``sample: null``, as the candidate tool did.

    The contract's only sampling statement is ``{"mode": "full"}``. The dense
    line samples nothing of its own: its rung is its spine's (microcosm#931),
    read from the prepared build's configuration, so a build on an f010 spine
    stages no sample block, while its build id, its Logbook row, its recorded
    parameters and its manifest carry the f010 rung.
    """

    pytest.importorskip("tables")
    from microcosm.build.staging_v2 import validate_v2_bundle

    arguments(tmp_path)  # writes the stand-ins the prepared build pins
    # The stand-in spine's sidecar, which the build id's rung is read off
    # before preparation (microcosm#931).
    (tmp_path / "spine.build.json").write_text(
        json.dumps({"sampling": {"fraction": 0.1, "seed": 578}})
    )
    sampled = prepared(tmp_path, spine_fraction=0.1)
    assert sampled.full.config.effective_sample_fraction == 0.1
    staging_dir = tmp_path / "staging-bundle"
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--staging-dir",
        str(staging_dir),
        staging="--staging-local-only",
        build=sampled,
    )
    assert status == 0
    runs = sorted(path.name for path in (staging_dir / "runs").iterdir())
    assert len(runs) == 1
    bundle = validate_v2_bundle(staging_dir, runs[0])
    assert bundle["progress"]["status"] == "completed"
    assert bundle["run_manifest"]["sample"] is None
    assert bundle["progress"]["sample"] is None
    (row,) = spool_rows(out)
    assert row.rung == "f010"
    # The build id, the staging run's id with it, carries the spine's rung.
    assert row.build_id.startswith("uk-local-candidate-f010-")
    assert runs == [row.build_id]
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["parameters"]["sample_fraction"] == 0.1
    assert manifest["sampling"]["rung_token"] == "f010"
    assert (manifest["rung_surface"]["rung"], manifest["rung_surface"]["fraction"]) == (
        "f010",
        0.1,
    )
    assert manifest["release_posture"]["full_rung"] is False
    assert manifest["releasable"] is False


# ---------------------------------------------------------------------------
# Delivery-side resilience and refusal receipts on the graph driver. These
# restore the in-process candidate tool's contracts (retired in af01b990d;
# mapping in experiments/901-uk-main-rebase-receipts.md, R5) against
# ``full_build_cli.main`` over the synthetic dense build: a delivery-side
# problem must never fail a good build, and a refusal must leave its receipt
# pointers on the Logbook row.
# ---------------------------------------------------------------------------


def _drive_epochs(args, telemetry, epochs: int = 2) -> None:
    """Feed synthetic dense-solve epochs through the driver's own observer.

    The synthetic graph has no calibration kernel, so the thinned staging rows
    the real solve would forward are produced here through the very callback
    ``prepare_full_build`` hands the kernels.
    """
    observer = cli._solve_observer(args, telemetry)
    for epoch in range(1, epochs + 1):
        observer(
            {
                "kind": "calibration_epoch",
                "epoch": epoch,
                "epochs": epochs,
                "loss": 0.5 / epoch,
            }
        )


def test_no_staging_records_both_opt_outs(tmp_path, monkeypatch):
    """A blocked attempt, the one kind that stages its own bundle, records
    both opt-outs."""
    pytest.importorskip("tables")
    status, out = run_dense_main(
        tmp_path, monkeypatch, staging="--no-staging", failed=BLOCKED_AT_AREA_SUPPORT
    )
    assert status == 1
    assert not (out / "staging").exists()
    assert not (out / "sha256sums.txt").exists()
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["staging_delivery"]["mode"] == "disabled"
    assert manifest["staging_delivery"]["opt_out_reason"] == "--no-staging"
    assert manifest["staged_dataset"] == {
        "contract_version": 1,
        "mode": "disabled",
        "repository": None,
        "prefix": None,
        "run_id": None,
        "revision": None,
        "status": "skipped",
        "error_code": None,
        "opt_out_reason": "--no-staging",
        "files": {},
    }
    rows = spool_rows(out)
    assert "dataset_stage_skipped" in rows[0].phases_reached


def test_invalid_local_telemetry_bundle_is_a_warning_not_the_runs_failure(
    tmp_path, monkeypatch, capsys
):
    pytest.importorskip("tables")
    from microcosm.build.staging_v2 import StagingContractError
    from microcosm.build.uk_runtime import rowwise_staging

    class Invalid(rowwise_staging.StagingRunBundleWriterV2):
        def validate_local_bundle(self):
            raise StagingContractError("synthetic bundle defect")

    monkeypatch.setattr(rowwise_staging, "StagingRunBundleWriterV2", Invalid)
    status, out = run_dense_main(tmp_path, monkeypatch, staging="--staging-local-only")
    assert status == 0
    err = capsys.readouterr().err
    assert "does not validate" in err and "synthetic bundle defect" in err
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["staging_delivery"]["mode"] == "local_only"
    rows = spool_rows(out)
    assert rows and rows[0].disposition == "iterating"


def _staged_epoch_rows(out) -> list[dict]:
    run_id = single_run_id(out)
    path = out / "staging" / "runs" / run_id / "calibration_progress.json"
    rows: list[dict] = []

    def walk(value):
        if isinstance(value, dict):
            if "epoch" in value and "loss" in value:
                rows.append(value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(json.loads(path.read_text()))
    return rows


@pytest.mark.parametrize("extra", [(), ("--target-geographies", "la")])
def test_every_request_stages_its_epochs_with_their_loss(
    tmp_path, monkeypatch, capsys, extra
):
    """María's ruling of 2026-10-26 dropped the withholding of microcosm#1262,
    so the staged epochs and the emitter carry each epoch's loss again."""
    pytest.importorskip("tables")
    emitted: list[dict] = []
    monkeypatch.setattr(
        cli, "emit_calibration_progress", lambda event: emitted.append(dict(event))
    )
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        *extra,
        staging="--staging-local-only",
        on_prepare=_drive_epochs,
    )
    assert status == 0
    rows = _staged_epoch_rows(out)
    assert rows and emitted
    losses = {row["loss"] for row in rows} | {event["loss"] for event in emitted}
    assert losses == {0.5, 0.25}
    assert "loss 0.25" in capsys.readouterr().err


def test_a_national_request_stages_its_epochs_with_their_loss(tmp_path, monkeypatch):
    args = cli.parse_args(_national_argv(tmp_path))
    emitted: list[dict] = []
    monkeypatch.setattr(
        cli, "emit_calibration_progress", lambda event: emitted.append(dict(event))
    )
    observer = cli._solve_observer(args, None)
    observer({"kind": "calibration_epoch", "epoch": 1, "epochs": 1, "loss": 0.25})
    assert [event["loss"] for event in emitted] == [0.25]


def test_telemetry_content_refusal_never_aborts_the_solve(
    tmp_path, monkeypatch, capsys
):
    pytest.importorskip("tables")
    from microcosm.build.staging_v2 import StagingContentError, validate_v2_bundle
    from microcosm.build.uk_runtime import rowwise_staging

    class Refusing(rowwise_staging.StagingRunBundleWriterV2):
        def calibration_progress(self, event):
            raise StagingContentError("Staging file exceeds the 5242880-byte limit.")

    monkeypatch.setattr(rowwise_staging, "StagingRunBundleWriterV2", Refusing)
    status, out = run_dense_main(
        tmp_path, monkeypatch, staging="--staging-local-only", on_prepare=_drive_epochs
    )
    assert status == 0
    err = capsys.readouterr().err
    assert err.count("no longer forwarded") == 1
    run_id = single_run_id(out)
    bundle = validate_v2_bundle(out / "staging", run_id)
    assert bundle["run_manifest"]["status"] == "completed"
    assert not (
        out / "staging" / "runs" / run_id / "calibration_progress.json"
    ).exists()
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["staging_delivery"]["mode"] == "local_only"
    assert spool_rows(out)[0].disposition == "iterating"


def test_a_blocked_attempt_uploads_telemetry_and_its_bundle_in_one_commit(
    tmp_path, monkeypatch, capsys, fake_telemetry_emitters
):
    pytest.importorskip("tables")
    hub = _remote_hub(monkeypatch)
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        staging=None,
        on_prepare=_drive_epochs,
        failed=BLOCKED_AT_AREA_SUPPORT,
    )
    assert status == 1
    err = capsys.readouterr().err
    run_id = single_run_id(out)
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())

    # Telemetry went to runs/<run_id>/ of the staging repository, artifacts
    # included, under the fixed prefix and nothing else. The build's emitter
    # committed it: the build itself uploaded nothing to the Hub.
    assert hub.uploads == []
    telemetry_paths = uk_staging_paths(hub, "runs")
    assert telemetry_paths == sorted(
        f"runs/{run_id}/{name}"
        for name in (
            "run_manifest.json",
            "progress.json",
            "events.ndjson",
            "calibration_progress.json",
            "artifacts/fit_summary.json",
            "artifacts/staged_dataset.json",
        )
    )
    delivery = manifest["staging_delivery"]
    assert delivery["mode"] == "local_and_remote"
    assert delivery["configured_repository"] == "policyengine/populace-uk-staging"
    assert delivery["upload_successes"] == delivery["upload_attempts"] > 0
    remote_progress = json.loads(
        hub.files[("policyengine/populace-uk-staging", f"runs/{run_id}/progress.json")]
    )
    assert remote_progress["status"] == "blocked"

    # The bundle went to staged/<run_id>/ of the UK staging repository, beside
    # the run files, in one commit: every output, the manifest as built, and the two sidecars.
    assert len(hub.commits) == 1
    commit = hub.commits[0]
    assert commit["repo_id"] == UK_STAGING_REPOSITORY
    expected = {Path(e["path"]).name for e in manifest["outputs"].values()} | {
        cli.MANIFEST_FILENAME,
        "staged_manifest.json",
        "sha256sums.txt",
    }
    assert commit["paths"] == sorted(f"staged/{run_id}/{name}" for name in expected)
    assert uk_staging_paths(hub, "staged") == commit["paths"]
    staged = manifest["staged_dataset"]
    assert staged["status"] == "uploaded"
    assert staged["repository"] == UK_STAGING_REPOSITORY
    assert staged["prefix"] == f"staged/{run_id}"
    assert staged["revision"] == hub.sha
    assert f"staged dataset: uploaded at {UK_STAGING_REPOSITORY}/staged/{run_id}" in err
    dataset_name = Path(manifest["outputs"]["dataset"]["path"]).name
    remote_h5 = hub.files[(UK_STAGING_REPOSITORY, f"staged/{run_id}/{dataset_name}")]
    assert remote_h5 == (out / dataset_name).read_bytes()
    # The uploaded manifest is the one the bundle was built from; the local
    # copy gained the two evidence blocks afterwards.
    remote_manifest = json.loads(
        hub.files[
            (
                UK_STAGING_REPOSITORY,
                f"staged/{run_id}/{cli.MANIFEST_FILENAME}",
            )
        ]
    )
    assert (
        "staged_dataset" not in remote_manifest
        and "staging_delivery" not in remote_manifest
    )
    assert remote_manifest["outputs"] == manifest["outputs"]
    rows = spool_rows(out)
    assert "dataset_staged" in rows[0].phases_reached
    assert rows[0].disposition == "failed"

    # The build handed the bundle to its own emitter: every file by path,
    # with its role, and with the SHA-256 and size of the bytes committed.
    (client,) = [emitter.client for emitter in fake_telemetry_emitters]
    (request,) = client.bundle_requests
    assert (request.repository, request.run_id, request.prefix) == (
        UK_STAGING_REPOSITORY,
        run_id,
        "staged",
    )
    from microcosm.build.staging_dataset import output_role

    roles = {item.name: item.role for item in request.files}
    assert roles == {
        **{
            Path(entry["path"]).name: output_role(key)
            for key, entry in manifest["outputs"].items()
        },
        cli.MANIFEST_FILENAME: "build_manifest",
        "staged_manifest.json": "staged_manifest",
        "sha256sums.txt": "checksums",
    }
    assert roles[dataset_name] == "dataset"
    # The graph schema, its execution overlay and the upstream files it links
    # carry the interface's Orrery input roles, so the emitter submits them
    # to the collector as one orrery-inputs submission.
    assert roles["graph.schema.json"] == "orrery_schema"
    assert roles["graph.execution.json"] == "execution_overlay"
    upstream = {name for name in roles if name.startswith("upstream-")}
    assert {roles[name] for name in upstream} <= {"orrery_upstream"}
    assert "graph.orrery.json" not in roles
    for item in request.files:
        assert Path(item.local_path) == out / item.name
        committed = hub.files[(UK_STAGING_REPOSITORY, f"staged/{run_id}/{item.name}")]
        assert (item.sha256, item.bytes) == (
            hashlib.sha256(committed).hexdigest(),
            len(committed),
        )
    # The files the build rewrote after staging were all copied at hand-over.
    copied = set(next(iter(client.copied_bundle_files.values())))
    assert {cli.MANIFEST_FILENAME, "sha256sums.txt"} <= copied
    # The manifest names the hand-over, so a re-stage can ask for its outcome.
    assert manifest["staged_dataset_handover"] == {
        "handover_id": request.handover_id(),
        "repository": UK_STAGING_REPOSITORY,
        "run_id": run_id,
        "run_dir": str(out.resolve()),
        "files": staged["files"],
    }
    # What the build recorded in its staging run, which re-stages keep.
    assert manifest["staged_dataset_at_build"] == {
        "mode": "local_and_remote",
        "status": "uploaded",
        "error_code": None,
    }

    def sums_verify() -> None:
        for line in (out / "sha256sums.txt").read_text().splitlines():
            digest, name = line.split("  ")
            assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name

    # Re-staging a directory whose record already says these outputs are
    # uploaded touches nothing: the driver's record and revision stand, the
    # sidecars keep their bytes, and no commit is made.
    stager = load_tool("stage_uk_rowwise_candidate")
    monkeypatch.setattr(stager, "_start_bundle_emitter", _bundle_emitter_for(hub))
    sidecar_bytes = (out / "staged_manifest.json").read_bytes()
    capsys.readouterr()
    assert stager.main(["--run-dir", str(out)]) == 0
    assert "nothing to do" in capsys.readouterr().err
    restaged = json.loads((out / cli.MANIFEST_FILENAME).read_text())["staged_dataset"]
    assert restaged == staged
    assert (out / "staged_manifest.json").read_bytes() == sidecar_bytes
    sums_verify()
    assert len(hub.commits) == 1

    # A record that says the upload failed while the Hub already holds these
    # outputs: the re-stage finds the bundle and records its own commit, not
    # the repository head, which has moved on since.
    manifest_path = out / cli.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    manifest["staged_dataset"] = {
        **staged,
        "status": "failed",
        "revision": None,
        "error_code": "UPLOAD_FAILED",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    hub.sha = "e" * 40
    assert stager.main(["--run-dir", str(out)]) == 0
    recovered = json.loads(manifest_path.read_text())["staged_dataset"]
    assert recovered["status"] == "already_staged"
    assert recovered["revision"] == staged["revision"] != hub.sha
    assert len(hub.commits) == 1
    sums_verify()

    # Consumers fetch by release and run id, the release's registry entry
    # naming the repository, and get digest-verified local files.
    fetcher = load_tool("fetch_staged_bundle")
    monkeypatch.setattr(fetcher, "_hub_api", lambda: hub)
    dest = tmp_path / "fetched"
    capsys.readouterr()
    argv = ["--release", "microcosm-uk-2024-25-dense", "--run-id", run_id]
    assert fetcher.main([*argv, "--dest", str(dest)]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert str(dest / dataset_name) in listed
    assert (dest / "sha256sums.txt").is_file()
    assert (dest / dataset_name).read_bytes() == remote_h5


def test_a_blocked_attempts_staging_failure_is_recorded_and_its_outcome_stands(
    tmp_path, monkeypatch, capsys
):
    pytest.importorskip("tables")
    hub = _remote_hub(monkeypatch, fail_commit=True)
    status, out = run_dense_main(
        tmp_path, monkeypatch, staging=None, failed=BLOCKED_AT_AREA_SUPPORT
    )
    assert status == 1
    err = capsys.readouterr().err
    assert "staged dataset upload failed" in err and "do-not-record" not in err
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    staged = manifest["staged_dataset"]
    assert staged["status"] == "failed" and staged["error_code"] == "UPLOAD_FAILED"
    assert staged["revision"] is None and staged["files"]
    assert "do-not-record" not in json.dumps(manifest)
    assert uk_staging_paths(hub, "staged") == []
    # Telemetry still closed as blocked and recorded the outcome.
    run_id = single_run_id(out)
    progress = json.loads(
        hub.files[("policyengine/populace-uk-staging", f"runs/{run_id}/progress.json")]
    )
    assert progress["status"] == "blocked"
    events = [
        json.loads(line)
        for line in hub.files[
            ("policyengine/populace-uk-staging", f"runs/{run_id}/events.ndjson")
        ]
        .decode()
        .splitlines()
        if line
    ]
    done = next(
        e
        for e in events
        if e["stage_id"] == "dataset_staging" and e["status"] == "completed"
    )
    assert done["details"]["status"] == "failed"
    assert done["details"]["error_code"] == "UPLOAD_FAILED"
    rows = spool_rows(out)
    assert rows[0].disposition == "failed"
    assert "dataset_stage_failed" in rows[0].phases_reached
    # The sidecars are in place for a later re-stage.
    assert (out / "sha256sums.txt").is_file() and (
        out / "staged_manifest.json"
    ).is_file()


def test_a_bundle_file_the_emitter_did_not_copy_stays_as_handed_over(
    tmp_path, monkeypatch, capsys
):
    """The emitter uploads an uncopied file from disk later, so the build
    leaves it unchanged: here the manifest keeps its handed-over bytes and
    the sums still verify, and the delivery record is printed instead."""
    pytest.importorskip("tables")
    hub = _remote_hub(
        monkeypatch, client_options={"never_copy": {cli.MANIFEST_FILENAME}}
    )
    status, out = run_dense_main(
        tmp_path, monkeypatch, staging=None, failed=BLOCKED_AT_AREA_SUPPORT
    )
    assert status == 1
    captured = capsys.readouterr()
    run_id = single_run_id(out)
    remote_manifest = hub.files[
        (UK_STAGING_REPOSITORY, f"staged/{run_id}/{cli.MANIFEST_FILENAME}")
    ]
    assert (out / cli.MANIFEST_FILENAME).read_bytes() == remote_manifest
    assert "staged_dataset" not in json.loads(remote_manifest)
    assert f"{cli.MANIFEST_FILENAME} stays as handed over" in captured.err
    printed = json.loads(captured.out[captured.out.index("{") :])
    assert printed["staged_dataset"]["status"] == "uploaded"
    for line in (out / "sha256sums.txt").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name
    assert "dataset_staged" in spool_rows(out)[0].phases_reached


def test_a_finished_local_area_attempt_leaves_staging_to_the_driver(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    """A finished attempt hands its emitter no bundle and writes no staging
    sidecars: ``run_uk_cut.py local``'s ``stage`` step stages it once, with
    its verification report. It still uploads its run files and records
    their delivery, which the assembler requires, and ``build.json`` binds
    the manifest that records it."""
    pytest.importorskip("tables")
    hub = _remote_hub(monkeypatch)
    status, out = run_dense_main(tmp_path, monkeypatch, staging=None)
    assert status == 0
    (client,) = [emitter.client for emitter in fake_telemetry_emitters]
    assert client.bundle_requests == []
    assert uk_staging_paths(hub, "staged") == []
    assert uk_staging_paths(hub, "runs")
    manifest_path = out / cli.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    assert manifest["staging_delivery"]["mode"] == "local_and_remote"
    for key in ("staged_dataset", "staged_dataset_at_build", "staged_dataset_handover"):
        assert key not in manifest, key
    assert not (out / "staged_manifest.json").exists()
    assert not (out / "sha256sums.txt").exists()
    (row,) = spool_rows(out)
    assert row.disposition == "iterating"
    assert not [phase for phase in row.phases_reached if phase.startswith("dataset_")]
    completion = json.loads((out / "build.json").read_text())
    assert completion["rowwise_candidate_manifest"]["sha256"] == (
        hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    )


def test_a_build_with_the_hub_switched_off_hands_its_emitter_no_bundle(
    tmp_path, monkeypatch, capsys, fake_telemetry_emitters
):
    """The Modal runner sets ``HF_HUB_OFFLINE=1`` for every build it runs, so
    a blocked attempt there uploads nothing from its container: the bundle is
    verified, its sidecars are written, and it is recorded as local, to be
    staged from the workstation once the outputs are copied back."""
    pytest.importorskip("tables")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    hub = _remote_hub(monkeypatch)
    status, out = run_dense_main(
        tmp_path, monkeypatch, staging=None, failed=BLOCKED_AT_AREA_SUPPORT
    )
    assert status == 1
    (client,) = [emitter.client for emitter in fake_telemetry_emitters]
    assert "stage_dataset_bundle" not in client.calls
    assert "check_write_access" not in client.calls
    assert uk_staging_paths(hub, "staged") == []
    staged = json.loads((out / cli.MANIFEST_FILENAME).read_text())["staged_dataset"]
    assert (staged["mode"], staged["status"], staged["repository"]) == (
        "local_only",
        "skipped",
        None,
    )
    assert staged["prefix"] == f"staged/{single_run_id(out)}"
    assert (out / "staged_manifest.json").is_file()
    assert (out / "sha256sums.txt").is_file()
    assert "HF_HUB_OFFLINE" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error_code", "says", "never_says"),
    [
        ("UPLOAD_PENDING", "keeps the bundle queued", "stay local"),
        ("CREDENTIAL_MISSING", "keeps the bundle queued", "stay local"),
        ("REMOTE_DIFFERS", "another run id", "can be re-staged"),
        ("EMITTER_UNAVAILABLE", "stay local", "queued"),
        ("RECEIPT_UNRECOGNIZED", "stay local", "queued"),
    ],
)
def test_the_staged_dataset_status_says_where_a_failed_bundle_is(
    error_code, says, never_says
):
    from microcosm.build.uk_runtime import rowwise_staging

    line = rowwise_staging._staged_dataset_line(
        {
            "status": "failed",
            "error_code": error_code,
            "repository": "policyengine/populace-uk-private",
            "prefix": "staged/uk-attempt",
            "mode": "local_and_remote",
            "revision": None,
        }
    )
    assert error_code in line
    assert says in line
    assert never_says not in line


def test_a_staged_dense_bundle_names_its_build_and_candidate_release_for_the_collector(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    """The hand-over carries the collector's provenance: the country, the
    build's attempt ID (which its release build keeps, whatever run ID the
    staging used), licensed data, and the release the build is a candidate
    for, so the collector labels the staging tree with that release."""
    pytest.importorskip("tables")
    from microcosm_emitter_interface import CollectorProvenance

    _remote_hub(monkeypatch)
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--staging-run-id",
        "uk-dense-staging-run",
        staging=None,
        on_prepare=_drive_epochs,
        failed=BLOCKED_AT_AREA_SUPPORT,
    )
    assert status == 1
    (row,) = spool_rows(out)
    assert row.build_id.startswith("uk-local-candidate-")
    (client,) = [emitter.client for emitter in fake_telemetry_emitters]
    (request,) = client.bundle_requests
    assert request.run_id == "uk-dense-staging-run"
    assert request.collector == CollectorProvenance(
        country_code="UK",
        build_id=row.build_id,
        licensed_data=True,
        release="microcosm-uk-2024-25-dense",
    )


def _one_bundle_run(
    tmp_path,
    monkeypatch,
    manifest_extra,
    *,
    logbook_rows=None,
    gate_report_release_id=None,
):
    """A one-output run directory and the re-stage command, with its emitters.

    ``logbook_rows`` maps Logbook spool file names to the build ID each row
    names; ``gate_report_release_id`` registers a dense local gate report
    recording that ``release_id``. Returns the directory, the command module
    and the list of emitters it starts.
    """
    from test_support.microcosm_build.emitter import FakeEmitterClient
    from test_support.microcosm_build.uk_rowwise_candidate import _FakeHub

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outputs = {}
    files = {"dataset": ("microcosm_uk_2024_25_local.h5", b"synthetic rows")}
    if gate_report_release_id is not None:
        files["local_gate_report"] = (
            "microcosm_uk_2024_25_local.local_gates.json",
            json.dumps({"release_id": gate_report_release_id}).encode(),
        )
    for key, (name, data) in files.items():
        (run_dir / name).write_bytes(data)
        outputs[key] = {
            "path": str(run_dir / name),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
    if logbook_rows:
        (run_dir / "logbook-spool").mkdir()
        for name, build_id in logbook_rows.items():
            (run_dir / "logbook-spool" / name).write_text(
                json.dumps({"build_id": build_id})
            )
    manifest = {"outputs": outputs, **manifest_extra}
    (run_dir / cli.MANIFEST_FILENAME).write_text(json.dumps(manifest))
    stager = load_tool("stage_uk_rowwise_candidate")
    hub = _FakeHub()
    started: list[FakeEmitterClient] = []

    def start():
        started.append(FakeEmitterClient(hub_files=hub.files, hub_api=hub))
        return started[-1]

    monkeypatch.setattr(stager, "_start_bundle_emitter", start)
    return run_dir, stager, started


def _restage_one_bundle(
    tmp_path,
    monkeypatch,
    manifest_extra,
    argv_extra=(),
    *,
    logbook_build_id=None,
    **run_options,
):
    """Re-stage a one-output run directory; return the bundle request it handed over.

    ``logbook_build_id`` writes a Logbook spool row naming that build.
    """
    if logbook_build_id is not None:
        run_options["logbook_rows"] = {"row.json": logbook_build_id}
    run_dir, stager, started = _one_bundle_run(
        tmp_path, monkeypatch, manifest_extra, **run_options
    )
    assert stager.main(["--run-dir", str(run_dir), *argv_extra]) == 0
    (client,) = started
    (request,) = client.bundle_requests
    return run_dir, request


def _restage_outcome(stager, argv) -> str:
    """``staged`` when the command returns, else the message it exits with."""
    try:
        stager.main(argv)
    except SystemExit as refusal:
        return str(refusal)
    return "staged"


#: Two attempts' Logbook rows in one output directory. The spool names each
#: row by its digest, so file-name order says nothing about which came first;
#: here the earlier attempt's row sorts last.
TWO_ATTEMPTS = {
    "0aaa.json": "uk-local-candidate-f100-s42-20261112T100000Z-0000000b",
    "ffff.json": "uk-local-candidate-f100-s42-20261112T090000Z-0000000a",
}


def test_the_restage_tool_takes_a_dense_build_id_from_its_gate_report(
    tmp_path, monkeypatch, capsys
):
    """A dense build's local gate report records its attempt ID, as the
    dense release assembler reads it; a retried output directory's earlier
    Logbook row does not name the build."""
    _run_dir, request = _restage_one_bundle(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        ("--run-id", "uk-restaged-run"),
        logbook_rows=TWO_ATTEMPTS,
        gate_report_release_id=TWO_ATTEMPTS["0aaa.json"],
    )
    assert request.collector.build_id == TWO_ATTEMPTS["0aaa.json"]


def test_the_restage_tool_refuses_logbook_rows_that_name_two_builds(
    tmp_path, monkeypatch, capsys
):
    """Without a record of its own, a directory whose Logbook rows name two
    builds does not say which built the bundle: the command stops before it
    starts an emitter and asks for ``--build-id``."""
    run_dir, stager, started = _one_bundle_run(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        logbook_rows=TWO_ATTEMPTS,
    )
    outcome = _restage_outcome(
        stager, ["--run-dir", str(run_dir), "--run-id", "uk-restaged-run"]
    )
    assert "name more than one build" in outcome
    assert "--build-id" in outcome
    assert started == []


def test_the_restage_tool_names_the_build_given_with_build_id(
    tmp_path, monkeypatch, capsys
):
    """``--build-id`` names the build when the directory's records cannot."""
    run_dir, stager, started = _one_bundle_run(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        logbook_rows=TWO_ATTEMPTS,
    )
    chosen = TWO_ATTEMPTS["ffff.json"]
    outcome = _restage_outcome(
        stager,
        [
            "--run-dir",
            str(run_dir),
            "--run-id",
            "uk-restaged-run",
            "--build-id",
            chosen,
        ],
    )
    assert outcome == "staged"
    (client,) = started
    (request,) = client.bundle_requests
    assert request.collector.build_id == chosen


@pytest.mark.parametrize(
    "manifest_extra",
    [{"build_id": "not a build id"}, {"build_id": "-starts-with-a-hyphen"}],
)
def test_the_restage_tool_refuses_a_build_id_before_starting_an_emitter(
    tmp_path, monkeypatch, capsys, manifest_extra
):
    run_dir, stager, started = _one_bundle_run(tmp_path, monkeypatch, manifest_extra)
    outcome = _restage_outcome(
        stager,
        [
            "--run-dir",
            str(run_dir),
            "--run-id",
            "uk-attempt",
            "--repo-id",
            "policyengine/populace-uk-private",
        ],
    )
    assert "is not one the collector accepts" in outcome
    assert started == []


def test_the_restage_tool_stages_a_retried_directory_under_its_recorded_build(
    tmp_path, monkeypatch, capsys
):
    """Without ``--run-id`` or a staged record, the run ID is the build the
    directory records, not whichever Logbook row sorts last."""
    _run_dir, request = _restage_one_bundle(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        logbook_rows=TWO_ATTEMPTS,
        gate_report_release_id=TWO_ATTEMPTS["0aaa.json"],
    )
    assert request.run_id == TWO_ATTEMPTS["0aaa.json"]
    assert request.collector.build_id == TWO_ATTEMPTS["0aaa.json"]


def test_the_restage_tool_refuses_a_build_id_the_directory_contradicts(
    tmp_path, monkeypatch, capsys
):
    """``--build-id`` names a build only where the directory records none."""
    recorded = "uk-frs-calibration-attempt-20261112T090000Z-0badcafe"
    run_dir, stager, started = _one_bundle_run(
        tmp_path,
        monkeypatch,
        {"build_id": recorded, "release_id": "microcosm-uk-2024-25-national"},
    )
    outcome = _restage_outcome(
        stager,
        [
            "--run-dir",
            str(run_dir),
            "--build-id",
            "uk-frs-calibration-attempt-20261112T100000Z-0000000b",
        ],
    )
    assert "is not the build this directory records" in outcome
    assert recorded in outcome
    assert started == []


@pytest.mark.parametrize(
    "report", [b"not json", b"[]", b'{"release_id": ""}'], ids=["text", "list", "empty"]
)
def test_an_unusable_gate_report_leaves_the_build_id_to_the_logbook_row(
    tmp_path, monkeypatch, capsys, report
):
    build = TWO_ATTEMPTS["ffff.json"]
    run_dir, stager, started = _one_bundle_run(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        logbook_rows={"ffff.json": build},
        gate_report_release_id="placeholder",
    )
    report_path = run_dir / "microcosm_uk_2024_25_local.local_gates.json"
    report_path.write_bytes(report)
    manifest_path = run_dir / cli.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"]["local_gate_report"].update(
        sha256=hashlib.sha256(report).hexdigest(), bytes=len(report)
    )
    manifest_path.write_text(json.dumps(manifest))
    outcome = _restage_outcome(stager, ["--run-dir", str(run_dir)])
    assert outcome == "staged"
    (client,) = started
    (request,) = client.bundle_requests
    assert request.collector.build_id == build


def test_the_restage_tool_notes_a_build_named_by_its_run_id(
    tmp_path, monkeypatch, capsys
):
    _restage_one_bundle(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        ("--run-id", "uk-attempt"),
    )
    assert "names the build by its run ID, uk-attempt" in capsys.readouterr().err


def test_the_restage_tool_keeps_the_staging_run_id_its_sidecar_records(
    tmp_path, monkeypatch, capsys
):
    """A build staged under ``--staging-run-id`` whose manifest has no staged
    record (interrupted during its upload wait) still names that run in its
    ``staged_manifest.json``; a re-stage keeps it, and names the build by its
    attempt ID."""
    attempt = TWO_ATTEMPTS["0aaa.json"]
    run_dir, stager, started = _one_bundle_run(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        logbook_rows={"0aaa.json": attempt},
        gate_report_release_id=attempt,
    )
    (run_dir / "staged_manifest.json").write_text(
        json.dumps(
            {
                "schema_name": "microcosm.staged-dataset.manifest",
                "run_id": "uk-dense-staging-run",
            }
        )
    )
    assert _restage_outcome(stager, ["--run-dir", str(run_dir)]) == "staged"
    (client,) = started
    (request,) = client.bundle_requests
    assert request.run_id == "uk-dense-staging-run"
    assert request.collector.build_id == attempt


def test_local_only_also_stops_on_rows_that_name_two_builds(
    tmp_path, monkeypatch, capsys
):
    """Without a run ID or a recorded build, the run ID is unknown even for a
    local-only re-stage; ``--run-id`` names it."""
    run_dir, stager, started = _one_bundle_run(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        logbook_rows=TWO_ATTEMPTS,
    )
    outcome = _restage_outcome(stager, ["--run-dir", str(run_dir), "--local-only"])
    assert "name more than one build" in outcome and "--run-id" in outcome
    named = _restage_outcome(
        stager,
        ["--run-dir", str(run_dir), "--local-only", "--run-id", "uk-attempt"],
    )
    assert named == "staged"
    assert started == []


def test_the_restage_tool_accepts_a_build_id_equal_to_the_recorded_one(
    tmp_path, monkeypatch, capsys
):
    recorded = "uk-frs-calibration-attempt-20261112T090000Z-0badcafe"
    _run_dir, request = _restage_one_bundle(
        tmp_path,
        monkeypatch,
        {"build_id": recorded, "release_id": "microcosm-uk-2024-25-national"},
        ("--build-id", recorded),
    )
    assert request.collector.build_id == recorded
    assert request.run_id == recorded


def test_a_build_id_the_interface_refuses_leaves_the_bundle_unnamed_with_a_warning(
    capsys,
):
    """A build's staging never raises: an unusable build ID hands the bundle
    over without provenance, and says so."""
    from microcosm.build.uk_runtime import rowwise_staging

    assert (
        rowwise_staging.bundle_provenance(
            {"release_id": "microcosm-uk-2024-25-dense"}, build_id="not a build id"
        )
        is None
    )
    assert "is not one the collector accepts" in capsys.readouterr().err


def test_the_restage_tool_names_a_national_build_and_its_release_for_the_collector(
    tmp_path, monkeypatch, capsys
):
    """A national manifest records its build ID: a re-stage under another run
    ID still names that build, and the release the manifest is a candidate for."""
    from microcosm_emitter_interface import CollectorProvenance

    _run_dir, request = _restage_one_bundle(
        tmp_path,
        monkeypatch,
        {
            "build_id": "uk-frs-calibration-attempt-20261112T090000Z-0badcafe",
            "release_id": "microcosm-uk-2024-25-national",
        },
        ("--run-id", "uk-restaged-run"),
    )
    assert request.run_id == "uk-restaged-run"
    assert request.collector == CollectorProvenance(
        country_code="UK",
        build_id="uk-frs-calibration-attempt-20261112T090000Z-0badcafe",
        licensed_data=True,
        release="microcosm-uk-2024-25-national",
    )


def test_the_restage_tool_takes_a_dense_build_id_from_its_logbook_row(
    tmp_path, monkeypatch, capsys
):
    """A dense manifest records no build ID; its Logbook row does."""
    from microcosm_emitter_interface import CollectorProvenance

    _run_dir, request = _restage_one_bundle(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        ("--run-id", "uk-restaged-run"),
        logbook_build_id="uk-local-candidate-f100-s42-20261112T090000Z-0badcafe",
    )
    assert request.run_id == "uk-restaged-run"
    assert request.collector == CollectorProvenance(
        country_code="UK",
        build_id="uk-local-candidate-f100-s42-20261112T090000Z-0badcafe",
        licensed_data=True,
        release="microcosm-uk-2024-25-dense",
    )


@pytest.mark.parametrize(
    ("manifest_extra", "repository", "destination"),
    [
        (
            {},
            ("--repo-id", "policyengine/populace-uk-private"),
            "policyengine/populace-uk-private",
        ),
        # Without --repo-id, the registry's UK entry names the destination.
        ({"release_id": "populace-uk-2023"}, (), UK_STAGING_REPOSITORY),
        (
            {"release_id": "microcosm-us-2024-national"},
            ("--repo-id", "policyengine/populace-uk-private"),
            "policyengine/populace-uk-private",
        ),
    ],
    ids=["no release", "tagged release", "another country's release"],
)
def test_the_restage_tool_names_no_release_a_uk_build_cannot_publish_into(
    tmp_path, monkeypatch, capsys, manifest_extra, repository, destination
):
    """Only a UK release that publishes into build folders is a candidate
    release; otherwise the provenance names none, and the collector labels
    the staging tree with the run ID. The build ID falls back to the run ID."""
    from microcosm_emitter_interface import CollectorProvenance

    _run_dir, request = _restage_one_bundle(
        tmp_path, monkeypatch, manifest_extra, ("--run-id", "uk-attempt", *repository)
    )
    assert request.collector == CollectorProvenance(
        country_code="UK", build_id="uk-attempt", licensed_data=True, release=None
    )
    assert request.repository == destination


@pytest.mark.parametrize(
    "release_id",
    ["microcosm-uk-2024-25-national", "microcosm-uk-2024-25-dense", "populace-uk-2023"],
)
def test_the_restage_tool_stages_in_the_repository_the_release_names(
    tmp_path, monkeypatch, capsys, release_id
):
    """Without ``--repo-id``, the bundle goes to the ``staged_bundle_repo``
    the dataset registry names for the manifest's release."""
    from microcosm.data.registry import spec_for_release

    _run_dir, request = _restage_one_bundle(
        tmp_path, monkeypatch, {"release_id": release_id}, ("--run-id", "uk-attempt")
    )
    assert request.repository == spec_for_release(release_id).staged_bundle_repo
    assert request.prefix == "staged"


@pytest.mark.parametrize(
    ("error_code", "argv_extra"),
    [
        ("REMOTE_DIFFERS", ("--run-id", "uk-restaged-run")),
        ("EMITTER_UNAVAILABLE", ("--run-id", "uk-attempt")),
    ],
    ids=["another run ID after REMOTE_DIFFERS", "no hand-over record"],
)
def test_the_restage_tool_stages_in_the_registry_repository_when_no_record_is_reused(
    tmp_path, monkeypatch, capsys, error_code, argv_extra
):
    """A failed record of an earlier staging in the UK release repository
    saves no upload when the run is staged under another run ID, or when no
    hand-over was recorded: the new bundle goes to the repository the
    registry names, where it expires and is deleted."""
    data = b"synthetic rows"
    earlier = {
        "contract_version": 1,
        "mode": "local_and_remote",
        "repository": "policyengine/populace-uk-private",
        "prefix": "staged/uk-attempt",
        "run_id": "uk-attempt",
        "revision": None,
        "status": "failed",
        "error_code": error_code,
        "opt_out_reason": None,
        "files": {
            "microcosm_uk_2024_25_local.h5": {
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        },
    }

    _run_dir, request = _restage_one_bundle(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense", "staged_dataset": earlier},
        argv_extra,
    )

    assert request.repository == UK_STAGING_REPOSITORY


def test_the_restage_tool_stages_where_repo_id_names(tmp_path, monkeypatch, capsys):
    _run_dir, request = _restage_one_bundle(
        tmp_path,
        monkeypatch,
        {"release_id": "microcosm-uk-2024-25-dense"},
        ("--run-id", "uk-attempt", "--repo-id", "policyengine/populace-uk-elsewhere"),
    )
    assert request.repository == "policyengine/populace-uk-elsewhere"


@pytest.mark.parametrize(
    ("manifest_extra", "named"),
    [
        ({}, "records no release_id"),
        ({"release_id": "microcosm-uk-2099-national"}, "no entry"),
        ({"release_id": "microcosm-us-2024-national"}, "is a US release"),
    ],
    ids=["no release", "unregistered release", "another country's release"],
)
def test_the_restage_tool_asks_for_repo_id_when_the_registry_names_no_uk_repository(
    tmp_path, monkeypatch, capsys, manifest_extra, named
):
    """A UK bundle never goes to another country's repository, or anywhere
    the registry does not name, by default: the command stops before it
    starts an emitter and asks for ``--repo-id``. A local-only re-stage
    needs no repository."""
    run_dir, stager, started = _one_bundle_run(tmp_path, monkeypatch, manifest_extra)
    argv = ["--run-dir", str(run_dir), "--run-id", "uk-attempt"]
    outcome = _restage_outcome(stager, argv)
    assert named in outcome
    assert "pass --repo-id" in outcome
    assert started == []
    assert _restage_outcome(stager, [*argv, "--local-only"]) == "staged"
    assert started == []


def test_the_restage_tool_hands_the_bundle_to_its_own_emitter(
    tmp_path, monkeypatch, capsys
):
    """The re-stage command starts a short-lived emitter, refuses a stage
    that emitter could not complete, and always closes it."""
    from test_support.microcosm_build.emitter import FakeEmitterClient
    from test_support.microcosm_build.uk_rowwise_candidate import _FakeHub

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    dataset = run_dir / "microcosm_uk_2024_25_local.h5"
    dataset.write_bytes(b"synthetic rows")
    manifest = {
        "outputs": {
            "dataset": {
                "path": str(dataset),
                "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "bytes": dataset.stat().st_size,
            }
        }
    }
    (run_dir / cli.MANIFEST_FILENAME).write_text(json.dumps(manifest))
    stager = load_tool("stage_uk_rowwise_candidate")
    argv = [
        "--run-dir",
        str(run_dir),
        "--run-id",
        "uk-attempt",
        "--repo-id",
        "policyengine/populace-uk-private",
    ]
    started: list[FakeEmitterClient] = []

    def emitter(**options):
        def start():
            started.append(FakeEmitterClient(**options))
            return started[-1]

        return start

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(stager, "_start_bundle_emitter", emitter())
    with pytest.raises(SystemExit, match="HF_HUB_OFFLINE"):
        stager.main(argv)
    assert started == []
    monkeypatch.delenv("HF_HUB_OFFLINE")

    read_only = {
        "status": "checked",
        "credential": "present",
        "reachable": True,
        "can_write": False,
        "error_type": None,
    }
    monkeypatch.setattr(
        stager, "_start_bundle_emitter", emitter(write_access=read_only)
    )
    with pytest.raises(SystemExit, match="read-only"):
        stager.main(argv)
    assert started[-1].closed and started[-1].bundle_requests == []

    hub = _FakeHub()
    monkeypatch.setattr(
        stager, "_start_bundle_emitter", emitter(hub_files=hub.files, hub_api=hub)
    )
    waits: list[float] = []
    real_stage_bundle = stager.stage_bundle

    def stage_bundle(*args, **options):
        waits.append(options["wait_seconds"])
        return real_stage_bundle(*args, **options)

    monkeypatch.setattr(stager, "stage_bundle", stage_bundle)
    capsys.readouterr()
    assert stager.main(argv) == 0
    # The command waits longer than a build: finishing the upload is its job.
    assert waits == [staging_dataset.RESTAGE_WAIT_SECONDS]
    assert started[-1].closed
    (request,) = started[-1].bundle_requests
    assert {item.name: item.role for item in request.files}[dataset.name] == "dataset"
    staged = json.loads((run_dir / cli.MANIFEST_FILENAME).read_text())["staged_dataset"]
    assert staged["status"] == "uploaded" and staged["revision"] == hub.sha
    assert json.loads(capsys.readouterr().out) == staged
    for line in (run_dir / "sha256sums.txt").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((run_dir / name).read_bytes()).hexdigest() == digest


def _pending_dense_build(tmp_path, monkeypatch, queue):
    """A remote dense build whose emitter takes the hand-over and stops.

    The emitter leaves the H5 on disk, as it does a real one of hundreds of
    megabytes, and uploads it from there.
    """
    hub = _remote_hub(
        monkeypatch,
        client_options={
            "queue": queue,
            "deliver": False,
            "answer_receipts": False,
            "never_copy": {f"{STEM}.h5"},
        },
    )
    status, out = run_dense_main(
        tmp_path, monkeypatch, staging=None, failed=BLOCKED_AT_AREA_SUPPORT
    )
    assert status == 1
    staged = json.loads((out / cli.MANIFEST_FILENAME).read_text())["staged_dataset"]
    assert staged["error_code"] == "UPLOAD_PENDING"
    return hub, out


def test_a_moved_run_directory_is_handed_over_again_not_resumed(
    tmp_path, monkeypatch, capsys
):
    """The build's queued job names its files at their old paths and can
    never finish there, so the re-stage hands the moved directory over as a
    new job; the emitter keeps retrying the old one."""
    from test_support.microcosm_build.emitter import (
        FakeEmitterClient,
        FakeHandoverQueue,
    )

    queue = FakeHandoverQueue()
    hub, out = _pending_dense_build(tmp_path, monkeypatch, queue)
    (first,) = queue.jobs
    moved = tmp_path / "moved"
    shutil.move(str(out), str(moved))
    stager = load_tool("stage_uk_rowwise_candidate")
    monkeypatch.setattr(
        stager,
        "_start_bundle_emitter",
        lambda: FakeEmitterClient(hub_files=hub.files, hub_api=hub, queue=queue),
    )
    capsys.readouterr()
    assert stager.main(["--run-dir", str(moved)]) == 0
    manifest = json.loads((moved / cli.MANIFEST_FILENAME).read_text())
    assert manifest["staged_dataset"]["status"] == "uploaded"
    assert manifest["staged_dataset"]["revision"] == hub.sha
    record = manifest["staged_dataset_handover"]
    assert record["handover_id"] != first
    assert record["run_dir"] == str(moved.resolve())
    assert manifest["staged_dataset_at_build"]["error_code"] == "UPLOAD_PENDING"
    assert len(hub.commits) == 1
    assert queue.jobs[first]["receipt"]["status"] == "pending"


def test_the_restage_note_names_the_code_the_build_recorded(
    tmp_path, monkeypatch, capsys
):
    """An earlier re-stage replaced the manifest's code; the build's staging
    run and Logbook row still hold the build's own record."""
    from test_support.microcosm_build.emitter import (
        FakeEmitterClient,
        FakeHandoverQueue,
    )

    queue = FakeHandoverQueue()
    hub, out = _pending_dense_build(tmp_path, monkeypatch, queue)
    stager = load_tool("stage_uk_rowwise_candidate")
    # A first re-stage, by a user whose emitter finds no credential.
    monkeypatch.setattr(
        stager,
        "_start_bundle_emitter",
        lambda: FakeEmitterClient(hub_files=hub.files, queue=queue),
    )
    assert stager.main(["--run-dir", str(out)]) == 1
    staged = json.loads((out / cli.MANIFEST_FILENAME).read_text())["staged_dataset"]
    assert staged["error_code"] == "CREDENTIAL_MISSING"
    monkeypatch.setattr(
        stager,
        "_start_bundle_emitter",
        lambda: FakeEmitterClient(hub_files=hub.files, hub_api=hub, queue=queue),
    )
    capsys.readouterr()
    assert stager.main(["--run-dir", str(out), "--wait-seconds", "60"]) == 0
    err = capsys.readouterr().err
    assert "still records failed (UPLOAD_PENDING)" in err
    assert "CREDENTIAL_MISSING" not in err
    assert "phase dataset_stage_failed" in err


def _landed_dense_build(tmp_path, monkeypatch):
    hub = _remote_hub(monkeypatch)
    status, out = run_dense_main(
        tmp_path, monkeypatch, staging=None, failed=BLOCKED_AT_AREA_SUPPORT
    )
    assert status == 1
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["staged_dataset"]["status"] == "uploaded"
    return hub, out


@pytest.mark.parametrize(
    ("case", "expected_status"),
    [
        ("an output edited after landing", 1),
        ("a stage to another repository that fails", 1),
        ("a local-only re-stage", 0),
    ],
)
def test_a_landed_record_stays_and_a_failed_attempt_still_exits_1(
    tmp_path, monkeypatch, capsys, case, expected_status
):
    """A landed record is never replaced, but only an attempt that changed
    nothing exits 0: a directory whose bytes differ from the remote bundle, or
    a stage elsewhere that fails, is a failure the operator must see."""
    from test_support.microcosm_build.emitter import FakeEmitterClient

    pytest.importorskip("tables")
    hub, out = _landed_dense_build(tmp_path, monkeypatch)
    manifest_path = out / cli.MANIFEST_FILENAME
    landed = json.loads(manifest_path.read_text())["staged_dataset"]
    stager = load_tool("stage_uk_rowwise_candidate")
    argv = ["--run-dir", str(out), "--wait-seconds", "60"]
    if case == "an output edited after landing":
        _edit_an_output(out)
        monkeypatch.setattr(stager, "_start_bundle_emitter", _bundle_emitter_for(hub))
    elif case == "a stage to another repository that fails":
        argv += ["--repo-id", "policyengine/another-private"]
        monkeypatch.setattr(
            stager,
            "_start_bundle_emitter",
            lambda: FakeEmitterClient(hub_files=hub.files),
        )
    else:
        argv += ["--local-only"]
    capsys.readouterr()
    assert stager.main(argv) == expected_status
    assert json.loads(manifest_path.read_text())["staged_dataset"] == landed
    assert "record stays" in capsys.readouterr().err
    assert len(hub.commits) == 1


def test_the_restage_note_names_what_a_local_only_build_recorded(
    tmp_path, monkeypatch, capsys
):
    """A build that kept its bundle local recorded a skipped stage and the
    phase dataset_stage_skipped; a re-stage's own failure never takes their
    place in the note."""
    from test_support.microcosm_build.emitter import (
        FakeEmitterClient,
        FakeHandoverQueue,
    )
    from test_support.microcosm_build.uk_rowwise_candidate import _FakeHub

    pytest.importorskip("tables")
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        staging="--staging-local-only",
        failed=BLOCKED_AT_AREA_SUPPORT,
    )
    assert status == 1
    hub = _FakeHub()
    queue = FakeHandoverQueue()
    stager = load_tool("stage_uk_rowwise_candidate")
    # A first re-stage, by a user whose emitter finds no credential.
    monkeypatch.setattr(
        stager,
        "_start_bundle_emitter",
        lambda: FakeEmitterClient(hub_files=hub.files, queue=queue),
    )
    assert stager.main(["--run-dir", str(out), "--wait-seconds", "0"]) == 1
    monkeypatch.setattr(
        stager,
        "_start_bundle_emitter",
        lambda: FakeEmitterClient(hub_files=hub.files, hub_api=hub, queue=queue),
    )
    capsys.readouterr()
    assert stager.main(["--run-dir", str(out), "--wait-seconds", "60"]) == 0
    err = capsys.readouterr().err
    assert "still records skipped" in err
    assert "phase dataset_stage_skipped" in err
    assert "CREDENTIAL_MISSING" not in err and "dataset_stage_failed" not in err


def test_the_restage_tool_waits_three_hours_unless_told_otherwise():
    """At 2 Mbit/s a 2.4 GB bundle takes about 2 hours 40 minutes."""
    stager = load_tool("stage_uk_rowwise_candidate")
    assert staging_dataset.RESTAGE_WAIT_SECONDS == 10_800.0
    assert staging_dataset.RESTAGE_WAIT_SECONDS > (2.4e9 * 8 / 2e6)
    parse = stager._parse_args
    assert parse(["--run-dir", "run"]).wait_seconds == 10_800.0
    assert parse(["--run-dir", "run", "--wait-seconds", "60"]).wait_seconds == 60.0
    for value in ("-1", "nan", "soon"):
        with pytest.raises(SystemExit):
            parse(["--run-dir", "run", "--wait-seconds", value])


def test_a_failed_refresh_after_a_passed_read_back_still_records_the_attempt(
    tmp_path, monkeypatch, capsys
):
    """A best-effort refresh that fails after read-back passed fails nothing.

    Read-back's verdict owns the delivery's error code (microcosm#1301), so
    the run closes as built: no failure receipt, the manifest gains its
    verified staging delivery, and the Logbook row is spooled.
    """

    pytest.importorskip("tables")
    from test_support.microcosm_build import telemetry as telemetry_support
    from test_support.microcosm_build.emitter import FakeEmitterClient

    class RefreshFails(FakeEmitterClient):
        """The emitter stops accepting run files once read-back has passed."""

        read_back_started = False

        def read_back_run_files(self, repository, run_id, *, wait_seconds=30.0):
            answer = super().read_back_run_files(
                repository, run_id, wait_seconds=wait_seconds
            )
            RefreshFails.read_back_started = True
            self.accept_run_files = False
            return answer

    hub = _remote_hub(monkeypatch)
    monkeypatch.setattr(
        telemetry_support,
        "client_factory",
        lambda: RefreshFails(hub_files=hub.files, hub_api=hub),
    )
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--staging-read-back",
        staging=None,
    )

    assert status == 0
    assert RefreshFails.read_back_started
    assert not (out / "failure.json").exists()
    assert "staging hand-over failed" in capsys.readouterr().err
    delivery = json.loads((out / cli.MANIFEST_FILENAME).read_text())["staging_delivery"]
    assert delivery["read_back"] == "passed"
    assert delivery["last_error_code"] is None
    assert delivery["upload_attempts"] > delivery["upload_successes"] > 0
    rows = spool_rows(out)
    assert len(rows) == 1 and rows[0].disposition == "iterating"


def test_no_staged_dataset_keeps_telemetry_remote_and_the_bundle_local(
    tmp_path, monkeypatch
):
    pytest.importorskip("tables")
    hub = _remote_hub(monkeypatch)
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--no-staged-dataset",
        staging=None,
        failed=BLOCKED_AT_AREA_SUPPORT,
    )
    assert status == 1
    assert uk_staging_paths(hub, "staged") == []
    assert hub.commits == []
    assert uk_staging_paths(hub, "runs")
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["staging_delivery"]["mode"] == "local_and_remote"
    assert manifest["staged_dataset"]["mode"] == "disabled"
    assert manifest["staged_dataset"]["opt_out_reason"] == "--no-staged-dataset"
    assert not (out / "sha256sums.txt").exists()


def test_refusal_records_the_gate_and_error_receipt_pointers(tmp_path, monkeypatch):
    """A refusal leaves its receipt pointer on the failed Logbook row.

    The candidate tool re-raised a blocking gate and recorded both the gate
    verdict and a pipeline error; the graph driver returns the block as a
    non-zero status and records the failed gate's receipt pointer, and a run
    that raises records the error receipt pointer.
    """
    pytest.importorskip("tables")
    geography = "uk_local_geography_ladder_post_calibration"
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    status, out = run_dense_main(blocked, monkeypatch, failed=geography)
    assert status == 1
    gate_report_path = out / f"{STEM}.local_gates.json"
    assert gate_report_path.exists()
    rows = spool_rows(out)
    assert len(rows) == 1
    row = rows[0]
    assert row.disposition == "failed"
    assert row.gate_verdicts[geography] == {
        "verdict": "failed",
        "receipt": f"{local_ref(gate_report_path)}#/gates/{geography}",
    }
    assert "pipeline_error" not in row.gate_verdicts

    # A refusal after the targets are bound (the binding adjudication's
    # place on the candidate tool) and before the solve completes.
    raised = tmp_path / "raised"
    raised.mkdir()
    original_run = cli.run_graph

    def refuse_numerical(compiled, **kwargs):
        if "uk.full.gates.calibrated" in {node.id for node in compiled.graph.nodes}:
            raise ValueError("census_disclosure_control_noise is not adjudicated")
        return original_run(compiled, **kwargs)

    monkeypatch.setattr(cli, "run_graph", refuse_numerical)
    status, out = run_dense_main(raised, monkeypatch)
    assert status == 1
    rows = spool_rows(out)
    assert len(rows) == 1
    row = rows[0]
    assert row.disposition == "failed"
    assert "targets_bound" in row.phases_reached
    assert "solved" not in row.phases_reached
    receipts = list((out / "logbook-receipts").rglob("error.json"))
    assert len(receipts) == 1
    assert row.gate_verdicts["pipeline_error"] == {
        "verdict": "error",
        "receipt": f"{local_ref(receipts[0])}#/error_type",
    }
    assert not (out / cli.MANIFEST_FILENAME).exists()

    # A pre-graph setup failure (the ladder load's place on the candidate
    # tool) still spools a failed row with its error receipt pointer.
    setup = tmp_path / "setup"
    setup.mkdir()
    monkeypatch.setattr(cli, "run_graph", original_run)

    def refuse_setup(args, telemetry):
        raise RuntimeError("ladder artifact refused to parse")

    status, out = run_dense_main(setup, monkeypatch, on_prepare=refuse_setup)
    assert status == 1
    rows = spool_rows(out)
    assert len(rows) == 1
    row = rows[0]
    assert row.disposition == "failed"
    assert "targets_bound" not in row.phases_reached
    receipts = list((out / "logbook-receipts").rglob("error.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["message"] == (
        "ladder artifact refused to parse"
    )
    assert row.gate_verdicts["pipeline_error"] == {
        "verdict": "error",
        "receipt": f"{local_ref(receipts[0])}#/error_type",
    }
    assert not (out / cli.MANIFEST_FILENAME).exists()


def test_blocked_gates_partition_failures_by_criticality(tmp_path, monkeypatch, capsys):
    """Two release-blocking local failures are both enforced and none is diagnostic."""
    pytest.importorskip("tables")
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        failed=(
            ("uk_local_area_support", "ESS 42.3 < 50"),
            ("uk_local_weight_ratio", "ratio 578 > 100"),
        ),
    )
    assert status == 1
    assert "artifact unreleasable" in capsys.readouterr().err
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["failing_gate_ids"] == [
        "uk_local_area_support",
        "uk_local_weight_ratio",
    ]
    assert manifest["blocked_at_f100"] is True
    assert manifest["blocking_failures"] == [
        "[uk_local_area_support] ESS 42.3 < 50",
        "[uk_local_weight_ratio] ratio 578 > 100",
    ]
    assert manifest["diagnostic_failures"] == []
    assert manifest["releasable"] is False
    report = json.loads(
        Path(manifest["outputs"]["local_gate_report"]["path"]).read_text()
    )
    # The local battery report carries the graph's outcomes for its six
    # gates, blocked ones included, and is never shippable.
    assert set(report["gates"]) == set(uk_part_ids("local"))
    for gate_id in ("uk_local_area_support", "uk_local_weight_ratio"):
        assert report["gates"][gate_id]["criticality"] == "release_blocking"
        assert report["gates"][gate_id]["status"] == "failed"
    assert report["shippable"] is False
    assert spool_rows(out)[0].disposition == "failed"


def test_multi_block_engine_run_is_releasable_when_its_blocks_represent_the_pool(
    tmp_path, monkeypatch
):
    """End to end: ``--engine-blocks K`` on f100 with every block an identical
    copy scaled to the pool writes ``releasable: true``; the manifest names the
    legs (``single_block_engine`` false, ``engine_population_exact`` true).
    """
    pytest.importorskip("tables")
    status, out = run_dense_main(
        tmp_path, monkeypatch, "--n-clones", "2", "--engine-blocks", "2"
    )
    assert status == 0
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["parameters"]["engine_blocks"] == 2
    assert manifest["blocking_failures"] == []
    assert manifest["releasable"] is True
    posture = manifest["release_posture"]
    assert posture["full_rung"] is True
    assert posture["single_block_engine"] is False
    assert posture["engine_population_exact"] is True
    assert posture["release_blocking_gates_passed"] is True


def test_multi_block_engine_run_without_an_exact_representation_is_never_releasable(
    tmp_path, monkeypatch
):
    """The blocks were not identical copies: the scaling is approximate, the
    measures receipt keeps its caveat, and the posture alone withholds the
    verdict with every release-blocking gate passed (#736 erratum).
    """
    pytest.importorskip("tables")
    monkeypatch.setattr(support, "ENGINE_POPULATION_EXACT", False)
    status, out = run_dense_main(
        tmp_path, monkeypatch, "--n-clones", "2", "--engine-blocks", "2"
    )
    assert status == 0
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["blocking_failures"] == []
    assert manifest["releasable"] is False
    posture = manifest["release_posture"]
    assert posture["single_block_engine"] is False
    assert posture["engine_population_exact"] is False
    assert posture["release_blocking_gates_passed"] is True


def test_every_typed_edge_of_the_full_graph_has_a_compatible_consumer(tmp_path):
    """Amendment 19 refuses a typed artifact whose consumer claims a stronger
    numeric class than its producer; the first licensed graph build found the
    calibrated gate battery reading a platform-bitwise holdout report. Every
    typed edge of the composed graph is checked here, on the synthetic spec."""
    from microcosm.graph.artifact_edges import numeric_scope, require_compatible_scope

    build = prepared(tmp_path)
    graph, kernels = build.full.graph, build.kernels
    incompatible = []
    typed_edges = 0
    for node in graph.nodes:
        consumer = kernels.get(node.kernel).capabilities
        for binding in node.artifact_inputs:
            typed_edges += 1
            producer = kernels.get(graph.node(binding.producer).kernel).capabilities
            try:
                require_compatible_scope(numeric_scope(producer), consumer)
            except Exception as error:  # noqa: BLE001 - the message is the finding
                incompatible.append(
                    (node.id, binding.producer, binding.name, str(error))
                )
    producers = {b.producer for n in graph.nodes for b in n.artifact_inputs}
    assert {"uk.full.holdout", "uk.full.gates.calibrated"} <= producers
    assert typed_edges > 0
    assert incompatible == []


def test_gate_battery_recorded_exception_is_named_not_a_missing_artifact():
    """A GATE kernel keeps a failure inside its receipt and completes with no
    artifacts; the driver names the node and the exception (first licensed
    graph build: a bare KeyError on the missing diagnostics artifact)."""
    from types import SimpleNamespace

    import pytest

    failed = SimpleNamespace(
        nodes={
            "uk.full.gates.calibrated": SimpleNamespace(
                receipt={
                    "outcome": "fail",
                    "evidence": {
                        "exception_type": "ValueError",
                        "message": "registry must exactly partition",
                    },
                }
            )
        }
    )
    with pytest.raises(RuntimeError, match="uk.full.gates.calibrated failed inside"):
        cli._require_gate_kernel_completed(failed, "uk.full.gates.calibrated")
    passed = SimpleNamespace(
        nodes={
            "uk.full.gates.calibrated": SimpleNamespace(
                receipt={"outcome": "fail", "evidence": {"blocking": ["a_gate"]}}
            )
        }
    )
    cli._require_gate_kernel_completed(passed, "uk.full.gates.calibrated")


def test_dense_completion_marker_binds_the_closed_manifest(tmp_path, monkeypatch):
    """``build.json`` is re-issued after the close step appends the staging
    receipts to the manifest, so its digest is the manifest's final bytes."""
    status, out = run_dense_main(tmp_path, monkeypatch)
    assert status == 0
    completion = json.loads((out / "build.json").read_text())
    entry = completion["rowwise_candidate_manifest"]
    manifest_path = out / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert "staging_delivery" in manifest
    assert entry["sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert entry["size_bytes"] == manifest_path.stat().st_size
    assert "note" not in entry


def test_national_interrupt_records_a_discarded_row_and_re_raises(
    tmp_path, monkeypatch
):
    """A Ctrl-C during the national build is a discarded attempt, not a failed
    one: the seam's terminal-disposition contract, kept by the driver (the
    failure sidecar names the interrupt, the row says ``discarded``, the
    interrupt propagates)."""
    argv = _national_argv(tmp_path)
    monkeypatch.setattr(cli, "preflight_staged_dataset", lambda args: None)
    monkeypatch.setattr(
        cli,
        "prepare_national_build",
        lambda args, *, telemetry=None, attempt=None: "prepared",
    )

    def interrupted(prepared, args, *, telemetry=None, attempt=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "execute_national_build", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cli.main(argv)
    # The failure files are in the build folder's build/, beside the files
    # the build would have written there.
    out = tmp_path / "out"
    files = out / "build"
    assert (files / "failure.json").is_file()
    assert not (out / "failure.json").exists()
    failure = json.loads((files / "failure.json").read_text())
    assert failure["error_type"] == "KeyboardInterrupt"
    assert (files / "logbook-spool").is_dir()
    rows = load_spool_rows(files / "logbook-spool")
    assert [row.disposition for row in rows] == ["discarded"]
    assert rows[0].pipeline == "uk-frs-calibration"


def test_dense_interrupt_records_a_discarded_row_and_re_raises(tmp_path, monkeypatch):
    """The dense line closes an interrupted attempt the same way."""
    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)
    args = arguments(tmp_path)
    build = prepared(tmp_path)
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(
        cli, "prepare_full_build", lambda args, *, telemetry=None, attempt=None: build
    )

    def interrupted(prepared, args, *, telemetry=None, attempt=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "execute_full_build", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cli.main([])
    failure = json.loads((args.out / "failure.json").read_text())
    assert failure["error_type"] == "KeyboardInterrupt"
    rows = load_spool_rows(args.out / "logbook-spool")
    assert [row.disposition for row in rows] == ["discarded"]


@pytest.mark.parametrize("failed", [None, "uk_local_geography_ladder_post_calibration"])
def test_dense_validation_result_matches_emitted_run_status(
    tmp_path, monkeypatch, fake_telemetry_emitters, failed
):
    status, _ = run_dense_main(tmp_path, monkeypatch, failed=failed)
    assert status == (1 if failed else 0)
    events = [
        event
        for event in fake_telemetry_emitters[-1].events
        if event["event_type"] == "run"
    ]
    # A candidate the gates refused is a blocked run, not a failed one.
    assert [event["status"] for event in events] == [
        "blocked" if failed else "completed"
    ]


def _spine_record(tmp_path, **fields) -> None:
    """Write the stand-in spine's build record, beside ``spine.h5``."""
    (tmp_path / "spine.build.json").write_text(json.dumps(fields))


def test_a_dense_build_records_each_step_s_memory_and_cpu_figures(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    """Tracker task 3.2 · 2: the local-area calibration plans its run with
    the survey years and copies its spine's record names, read before the
    run starts, and records each step's memory and CPU figures on its end
    event, in the figures file in its --out folder and in its manifest."""
    _spine_record(
        tmp_path,
        geographic_clone_count=5,
        frs_vintages=["2022_23", "2023_24", "2024_25"],
        sampling={"fraction": 1.0, "seed": None},
    )

    status, out = run_dense_main(tmp_path, monkeypatch)

    assert status == 0
    [emitter] = fake_telemetry_emitters
    assert emitter.start_options["record_stage_resources"] is True
    plan = emitter.start_options["resource_plan"]
    assert plan["household_recipe"] == {"survey_years": 3, "household_copies": 5}
    assert "sample" not in plan
    assert steps_without_figures(emitter.events) == []
    ended = emitter.completed_stage_resource_use()
    assert "preflight" in [entry["stage_id"] for entry in ended]
    manifest = json.loads((out / cli.MANIFEST_FILENAME).read_text())
    assert manifest["resource_plan"] == plan
    block = manifest["stage_resource_use"]
    recorded = block["stages"]
    # Rewritten once the staging run closed; the step open then ends later.
    assert recorded and recorded == ended[: len(recorded)]
    assert block["run_tree_peak_footprint_bytes"] >= max(
        entry["tree_peak_footprint_bytes"] for entry in recorded
    )
    [figures] = (out / "stage-resource-use").iterdir()
    assert figures.name == f"{emitter.run.run_id}.json"
    assert json.loads(figures.read_text()) == ended


def test_the_calibration_plans_its_run_from_its_spine_s_record(tmp_path):
    from microcosm.build import host_resources

    args = arguments(tmp_path)
    _spine_record(
        tmp_path,
        geographic_clone_count=15,
        frs_vintages=["2023_24", "2024_25"],
        sampling={"fraction": 0.1, "seed": 7},
    )
    budget = host_resources.resource_budget(
        {}, total_memory_bytes=32 * 2**30, usable_cores=6
    )

    binding = cli._early_spine_binding(args)
    plan = cli._calibration_resource_plan(args, budget)

    assert binding["geographic_clone_count"] == 15
    assert binding["frs_vintages"] == ["2023_24", "2024_25"]
    assert binding["sampling"]["fraction"] == 0.1
    assert plan["household_recipe"] == {"survey_years": 2, "household_copies": 15}
    assert plan["sample"] == {"fraction": 0.1, "households": None}


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(None, id="no record"),
        pytest.param("{not json", id="not JSON"),
        pytest.param("[]", id="no object"),
        pytest.param('{"geographic_clone_count": "five"}', id="copies in words"),
        pytest.param('{"geographic_clone_count": 1e999}', id="infinite copies"),
        pytest.param(
            '{"sampling": {"fraction": 0.1, "seed": 1e999}}', id="infinite seed"
        ),
        pytest.param(
            '{"sampling": {"fraction": 1%s}}' % ("0" * 400),
            id="fraction too large for a float",
        ),
        pytest.param("[" * 200_000, id="nested too deeply"),
    ],
)
def test_a_spine_record_the_calibration_cannot_read_early_plans_no_recipe(
    tmp_path, record
):
    """The build goes on: the spine's authentication refuses the record
    later, as it does today."""
    from microcosm.build import host_resources

    args = arguments(tmp_path)
    if record is not None:
        (tmp_path / "spine.build.json").write_text(record)
    budget = host_resources.resource_budget(
        {}, total_memory_bytes=32 * 2**30, usable_cores=6
    )

    assert cli._early_spine_binding(args) is None
    plan = cli._calibration_resource_plan(args, budget)
    assert "household_recipe" not in plan and "sample" not in plan


def test_a_spine_record_naming_no_copies_plans_no_recipe(tmp_path):
    from microcosm.build import host_resources

    args = arguments(tmp_path)
    _spine_record(tmp_path, geographic_clone_count=0)
    budget = host_resources.resource_budget(
        {}, total_memory_bytes=32 * 2**30, usable_cores=6
    )

    plan = cli._calibration_resource_plan(args, budget)

    assert "household_recipe" not in plan


def test_a_calibration_from_a_spine_request_plans_no_recipe(tmp_path):
    """It builds its own households in its own graph, so no record exists
    before the run starts."""
    request = SimpleNamespace(input_h5=None, input_sidecar=None)

    assert cli._early_spine_binding(request) is None


def test_a_refused_memory_budget_stops_a_calibration_before_its_first_step(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    monkeypatch.setenv("MICROCOSM_MEMORY_BUDGET", "lots")

    with pytest.raises(SystemExit) as refused:
        run_dense_main(tmp_path, monkeypatch)

    assert "MICROCOSM_MEMORY_BUDGET" in str(refused.value)
    assert fake_telemetry_emitters == []


@pytest.mark.parametrize("role", ["dense", "national"])
@pytest.mark.parametrize("outcome", [0, "error", "interrupt"])
def test_an_unavailable_emitter_still_ends_the_open_step(
    tmp_path, monkeypatch, fake_telemetry_emitters, role, outcome
):
    """Every outcome reaches the adapter whether or not its emitter runs,
    so the step open when the build ends gets its figures."""
    from test_support.microcosm_build.telemetry import configure_fake_emitter

    configure_fake_emitter(monkeypatch, modules=())
    args = (
        arguments(tmp_path)
        if role == "dense"
        else cli.parse_args(_national_argv(tmp_path))
    )
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "_record_failure", lambda *args, **kwargs: None)
    prepare_name = "prepare_full_build" if role == "dense" else "prepare_national_build"
    execute_name = "execute_full_build" if role == "dense" else "execute_national_build"
    monkeypatch.setattr(cli, prepare_name, lambda *args, **kwargs: object())

    def execute(*args, **kwargs):
        if outcome == "error":
            raise ValueError("synthetic build error")
        if outcome == "interrupt":
            raise KeyboardInterrupt("synthetic interrupt")
        return 0

    monkeypatch.setattr(cli, execute_name, execute)
    if outcome == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            cli.main([])
    else:
        cli.main([])

    [emitter] = fake_telemetry_emitters
    assert not emitter.available
    assert [
        (entry["stage_id"], entry["status"])
        for entry in emitter.completed_stage_resource_use()
    ] == [("preflight", "completed" if outcome == 0 else "failed")]


def test_an_unavailable_emitter_still_ends_a_refused_step(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    from microcosm.build.gate_battery import GateBatteryBlockedError
    from microcosm.build.uk_runtime import rowwise_staging
    from test_support.microcosm_build.telemetry import configure_fake_emitter

    configure_fake_emitter(monkeypatch, modules=())
    args = arguments(tmp_path)
    emitter = rowwise_staging.start_telemetry_emitter(
        args,
        build_id="refused-attempt",
        pipeline=cli.posture_of(args).pipeline,
        run_kind="calibration",
        resource_plan=None,
    )
    emitter.transition_stage("release_check_evaluation")
    refusal = GateBatteryBlockedError(
        "national.end",
        ["[uk_aggregate_admin] refused"],
        tmp_path / "absent-report.json",
        blocking_gate_ids=["uk_aggregate_admin"],
    )

    rowwise_staging.fail_staging_run_bundle(None, refusal)

    assert [
        (entry["stage_id"], entry["status"])
        for entry in emitter.completed_stage_resource_use()
    ] == [("release_check_evaluation", "completed")]


def test_an_unavailable_emitter_still_ends_a_failed_staging_step(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    from microcosm.build.uk_runtime import rowwise_staging
    from test_support.microcosm_build.telemetry import configure_fake_emitter

    configure_fake_emitter(monkeypatch, modules=())
    args = arguments(tmp_path)
    emitter = rowwise_staging.start_telemetry_emitter(
        args,
        build_id="failed-attempt",
        pipeline=cli.posture_of(args).pipeline,
        run_kind="calibration",
        resource_plan=None,
    )
    emitter.transition_stage("output_bundle")

    rowwise_staging.fail_staging_run_bundle(None, MemoryError("out of memory"))

    assert [
        (entry["stage_id"], entry["status"])
        for entry in emitter.completed_stage_resource_use()
    ] == [("output_bundle", "failed")]
    assert rowwise_staging.active_emitter() is emitter


@pytest.mark.parametrize("role", ["dense", "national"])
@pytest.mark.parametrize(
    "check",
    ["preflight_staged_dataset", "resolve_predecessor", "create_staging_run_bundle"],
)
def test_a_refused_preflight_check_writes_nothing_into_out(
    tmp_path, monkeypatch, fake_telemetry_emitters, role, check
):
    """Write access, the predecessor row and the staging run are checked
    before anything is written into --out, figures file included, so a
    refused attempt leaves --out as it was and a rerun is no retry
    (``run_uk_cut``'s national step takes a ``build/`` folder for an
    unfinished attempt). The refused step's figures are in its telemetry."""
    args = (
        arguments(tmp_path)
        if role == "dense"
        else cli.parse_args(_national_argv(tmp_path))
    )
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)

    def refuse(*positional, **options):
        raise ValueError(f"synthetic refusal by {check}")

    monkeypatch.setattr(cli, check, refuse)

    with pytest.raises(ValueError, match="synthetic refusal"):
        cli.main([])

    out = Path(args.out)
    assert not out.exists() or list(out.iterdir()) == []
    [emitter] = fake_telemetry_emitters
    assert [
        (entry["stage_id"], entry["status"])
        for entry in emitter.completed_stage_resource_use()
    ] == [("preflight", "failed")]


@pytest.mark.parametrize("role", ["dense", "national"])
def test_an_out_inside_a_source_folder_gets_no_figures_file(
    tmp_path, monkeypatch, fake_telemetry_emitters, role
):
    """A build whose --out would alter a declared source folder is refused
    and writes nothing there, figures file included: a new file would change
    the folder's content key. The refused step's figures are in its
    telemetry."""
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "consumer_facts.jsonl").write_text("{}\n")
    out = ledger / "out"
    if role == "national":
        args = cli.parse_args(_national_argv(tmp_path, "--out", str(out)))
        monkeypatch.setattr(cli, "prepare_national_build", lambda args, **options: None)
    else:
        args = arguments(tmp_path, "--out", str(out), "--ledger-facts", str(ledger))
        build = replace(prepared(tmp_path), sources={"ledger": ledger})
        monkeypatch.setattr(cli, "prepare_full_build", lambda args, **options: build)
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)

    assert cli.main([]) == 1

    assert [entry.name for entry in ledger.iterdir()] == ["consumer_facts.jsonl"]
    [emitter] = fake_telemetry_emitters
    assert emitter.completed_stage_resource_use()[-1]["status"] == "failed"


@pytest.mark.parametrize("role", ["dense", "national"])
def test_a_build_that_fails_while_it_prepares_keeps_its_step_figures(
    tmp_path, monkeypatch, fake_telemetry_emitters, role
):
    args = (
        arguments(tmp_path)
        if role == "dense"
        else cli.parse_args(_national_argv(tmp_path))
    )
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)

    def refuse(*positional, **options):
        raise ValueError("synthetic refusal while preparing")

    monkeypatch.setattr(cli, "prepare_full_build", refuse)
    monkeypatch.setattr(cli, "prepare_national_build", refuse)

    assert cli.main([]) == 1

    files = Path(args.out) / "build" if role == "national" else Path(args.out)
    assert (files / "failure.json").is_file()
    [figures] = (files / "stage-resource-use").iterdir()
    [emitter] = fake_telemetry_emitters
    entries = json.loads(figures.read_text())
    assert entries == emitter.completed_stage_resource_use()
    assert [(entry["stage_id"], entry["status"]) for entry in entries] == [
        ("preflight", "failed")
    ]


def test_the_national_build_keeps_its_figures_file_while_it_prepares(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    """Its output check reads the arguments alone, so a national build stopped
    for lack of memory while it loads its input leaves its figures too."""
    args = cli.parse_args(_national_argv(tmp_path))
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    kept = []

    def prepare(*positional, **options):
        [emitter] = fake_telemetry_emitters
        emitter.transition_stage("input_pinning")
        [figures] = (Path(args.out) / "build" / "stage-resource-use").iterdir()
        kept.extend(entry["stage_id"] for entry in json.loads(figures.read_text()))
        raise ValueError("synthetic refusal while preparing")

    monkeypatch.setattr(cli, "prepare_national_build", prepare)

    assert cli.main([]) == 1
    assert kept == ["preflight"]


def test_the_local_area_build_keeps_its_figures_file_while_its_graph_runs(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    """A local-area build stopped for lack of memory while its graph runs
    writes no record: the steps that ended by then are in its figures file."""
    original_run = cli.run_graph
    kept = []

    def run_graph(*positional, **options):
        [figures] = (tmp_path / "out" / "stage-resource-use").iterdir()
        [emitter] = fake_telemetry_emitters
        kept.append(
            (json.loads(figures.read_text()), emitter.completed_stage_resource_use())
        )
        return original_run(*positional, **options)

    monkeypatch.setattr(cli, "run_graph", run_graph)

    status, _ = run_dense_main(tmp_path, monkeypatch)

    assert status == 0
    assert kept
    for in_file, ended in kept:
        assert ended and in_file == ended


@pytest.mark.parametrize("interrupted", ["first write", "before the attempt holds it"])
def test_an_interrupt_while_the_figures_file_opens_repeats_no_step(
    tmp_path, monkeypatch, fake_telemetry_emitters, interrupted
):
    """The failure path opens the file again when an interrupt stopped the
    build while it opened it; each step that ended is still there once."""
    args = arguments(tmp_path)
    build = prepared(tmp_path)
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)

    def prepare(*positional, **options):
        [emitter] = fake_telemetry_emitters
        for stage_id in ("input_pinning", "graph_compilation", "sampling"):
            emitter.transition_stage(stage_id)
        return build

    monkeypatch.setattr(cli, "prepare_full_build", prepare)
    owner, name = (
        (StageResourceFile, "_write")
        if interrupted == "first write"
        else (cli, "keep_stage_resource_file")
    )
    original = getattr(owner, name)
    calls = []

    def interrupt_the_first_call(*positional, **options):
        result = original(*positional, **options)
        calls.append(name)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(owner, name, interrupt_the_first_call)

    with pytest.raises(KeyboardInterrupt):
        cli.main([])

    [figures] = (Path(args.out) / "stage-resource-use").iterdir()
    [emitter] = fake_telemetry_emitters
    entries = json.loads(figures.read_text())
    assert entries == emitter.completed_stage_resource_use()
    assert [(entry["stage_id"], entry["status"]) for entry in entries] == [
        ("preflight", "completed"),
        ("input_pinning", "completed"),
        ("graph_compilation", "completed"),
        ("sampling", "failed"),
    ]


def test_a_calibration_resumed_from_a_stored_size_search_plans_no_recipe(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    """With ``--resume-size-checkpoint`` the calibration imports a stored
    size search and skips the dense solve and the search, so its figures are
    not a whole build's: its plan names no household recipe, and the
    per-stage cost model's readings skip the run for that (tracker task
    3.2 · 1). The sample its spine's record names is still recorded."""
    _spine_record(
        tmp_path,
        geographic_clone_count=5,
        frs_vintages=["2022_23", "2023_24", "2024_25"],
        sampling={"fraction": 0.1, "seed": 7},
    )
    args = arguments(
        tmp_path,
        "--dataset-households",
        "1000",
        "--resume-size-checkpoint",
        str(tmp_path / "size-checkpoint"),
    )
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "prepare_full_build", lambda *args, **kwargs: object())
    monkeypatch.setattr(cli, "execute_full_build", lambda *args, **kwargs: 0)

    assert cli.main([]) == 0

    [emitter] = fake_telemetry_emitters
    plan = emitter.start_options["resource_plan"]
    assert "household_recipe" not in plan
    assert plan["sample"] == {"fraction": 0.1, "households": None}
    assert args._resource_plan == plan


@pytest.mark.parametrize("role", ["dense", "national"])
@pytest.mark.parametrize("outcome", [0, 7, "error", "interrupt"])
def test_build_lifecycle_handles_returned_errors_and_exceptions(
    tmp_path, monkeypatch, fake_telemetry_emitters, role, outcome
):
    args = (
        arguments(tmp_path)
        if role == "dense"
        else cli.parse_args(_national_argv(tmp_path))
    )
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "_record_failure", lambda *args, **kwargs: None)
    prepare_name = "prepare_full_build" if role == "dense" else "prepare_national_build"
    execute_name = "execute_full_build" if role == "dense" else "execute_national_build"
    monkeypatch.setattr(cli, prepare_name, lambda *args, **kwargs: object())
    error = ValueError("synthetic build error")
    interrupt = KeyboardInterrupt("synthetic interrupt")

    def execute(*args, **kwargs):
        if outcome == "error":
            raise error
        if outcome == "interrupt":
            raise interrupt
        return outcome

    monkeypatch.setattr(cli, execute_name, execute)
    if outcome == "interrupt":
        with pytest.raises(KeyboardInterrupt) as caught:
            cli.main([])
        assert caught.value is interrupt
    else:
        assert cli.main([]) == (1 if outcome == "error" else outcome)
    emitter = fake_telemetry_emitters[-1]
    events = [event for event in emitter.events if event["event_type"] == "run"]
    assert [event["status"] for event in events] == [
        "completed" if outcome == 0 else "failed"
    ]
    if outcome == "error":
        assert events[0]["message"] == str(error)
    if outcome == 7:
        # A non-zero return with no recorded block: the close-outs' vocabulary.
        assert events[0]["details"]["error_code"] == "BUILD_REFUSED"
        assert events[0]["details"]["failure_class"] == "refused"
    assert not emitter.available


@pytest.mark.parametrize("role", ["dense", "national"])
def test_dry_run_nonzero_result_emits_failure(
    tmp_path, monkeypatch, fake_telemetry_emitters, role
):
    args = (
        arguments(tmp_path, "--dry-run")
        if role == "dense"
        else cli.parse_args(_national_argv(tmp_path, "--dry-run"))
    )
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    if role == "dense":
        monkeypatch.setattr(cli, "_dry_run", lambda *args, **kwargs: 7)
    else:
        monkeypatch.setattr(
            cli.national_role, "national_dry_run", lambda *args, **kwargs: 7
        )
    assert cli.main([]) == 7
    events = [
        event
        for event in fake_telemetry_emitters[-1].events
        if event["event_type"] == "run"
    ]
    assert [event["status"] for event in events] == ["failed"]


def test_staging_bundle_finalization_does_not_complete_hosted_run(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    from microcosm.build.uk_runtime import rowwise_staging

    args = arguments(tmp_path)
    emitter = rowwise_staging.start_telemetry_emitter(
        args,
        build_id="cleanup-only",
        pipeline=cli.posture_of(args).pipeline,
        run_kind="calibration",
        resource_plan=None,
    )
    rowwise_staging.finalize_staging_run_bundle(args, None)
    assert emitter.events == []
    assert emitter.available


def test_an_attempt_names_itself_and_reports_its_graph_reuse(tmp_path, monkeypatch):
    """The attempt's request evidence carries its Logbook and staging ids, and
    the staging run gets the attempt's reuse counts before it closes."""
    pytest.importorskip("tables")
    staging_dir = tmp_path / "staging-bundle"
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--staging-dir",
        str(staging_dir),
        staging="--staging-local-only",
    )
    assert status == 0
    row = spool_rows(out)[0]
    execution = json.loads((out / cli.MANIFEST_FILENAME).read_text())["execution"]
    request = json.loads(
        (Path(execution["attempt_directory"]) / "request.json").read_text()
    )
    bundle = _only_staging_run(staging_dir)
    assert request["attempt"] == {
        "build_id": row.build_id,
        "run_id": bundle["run_manifest"]["run_id"],
    }
    events = [
        event
        for event in bundle["events"]
        if (event["stage_id"], event["status"]) == ("graph_execution", "completed")
    ]
    assert len(events) == 1
    assert events[0]["details"] == {
        key: execution[key] for key in ("nodes_total", "nodes_reused", "nodes_computed")
    }


def test_a_block_the_staging_contract_refuses_closes_both_destinations_failed(
    tmp_path,
):
    """A gate block whose details the staging content policy rejects (a gate id
    that reads as a sensitive key) must not leave the run ``running``: the
    staging run and the hosted emitter both close ``failed`` with the
    unrecorded-block class, and a recordable block still closes both ``blocked``
    with the gate statuses."""
    from microcosm.build.run_outcome import UNRECORDED_GATE_BLOCK, GateBlock
    from microcosm.build.staging_v2 import StagingRunBundleWriterV2
    from microcosm.build.telemetry_emitter import TelemetryRun
    from microcosm.build.uk_runtime import rowwise_staging
    from test_support.microcosm_build.telemetry import FakeTelemetryEmitter

    def bundle(name):
        return StagingRunBundleWriterV2(
            run_id=name,
            country_code="GB",
            operation_id="uk_full_build",
            pipeline_id="uk_local_candidate",
            pipeline_version="2026.10",
            candidate_id=name,
            local_dir=tmp_path / name,
            release_id=None,
            run_kind="smoke",
            delivery_mode="local_only",
            repo_id=None,
        )

    def emitter(name):
        return FakeTelemetryEmitter(
            TelemetryRun(
                run_id=name,
                country_code="GB",
                pipeline="uk_local_candidate",
                candidate_id=name,
                producer_id="producer-a",
            )
        )

    def run_events(fake):
        return [event for event in fake.events if event["event_type"] == "run"]

    refused_bundle, refused_emitter = bundle("refused"), emitter("refused")
    rowwise_staging.close_run_blocked(
        refused_bundle,
        refused_emitter,
        GateBlock.of("local.end", ["token"], gate_statuses={"token": "failed"}),
    )
    failure = refused_bundle.validate_local_bundle()["progress"]["failure"]
    assert (failure["error_code"], failure["failure_class"]) == (
        UNRECORDED_GATE_BLOCK.error_code,
        UNRECORDED_GATE_BLOCK.failure_class,
    )
    events = run_events(refused_emitter)
    assert [event["status"] for event in events] == ["failed"]
    assert events[0]["details"]["error_code"] == UNRECORDED_GATE_BLOCK.error_code

    blocked_bundle, blocked_emitter = bundle("blocked"), emitter("blocked")
    rowwise_staging.close_run_blocked(
        blocked_bundle,
        blocked_emitter,
        GateBlock.of(
            "local.end",
            ["uk_local_target_fit"],
            gate_statuses={"uk_local_target_fit": "failed"},
        ),
    )
    assert blocked_bundle.validate_local_bundle()["progress"]["status"] == "blocked"
    events = run_events(blocked_emitter)
    assert [event["status"] for event in events] == ["blocked"]
    assert events[0]["details"]["gate_statuses"] == {"uk_local_target_fit": "failed"}


def _only_staging_run(staging_dir: Path):
    from microcosm.build.staging_v2 import validate_staging_bundle

    runs = sorted(path.name for path in (staging_dir / "runs").iterdir())
    assert len(runs) == 1
    return validate_staging_bundle(staging_dir, runs[0])


def test_a_gate_block_closes_the_staging_run_as_blocked(tmp_path, monkeypatch):
    """The terminal battery's refusal is a ``blocked`` run, not a completed one,
    and the Logbook row records the same end as ``failed``."""
    pytest.importorskip("tables")
    staging_dir = tmp_path / "staging-bundle"
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--staging-dir",
        str(staging_dir),
        staging="--staging-local-only",
        failed=(("uk_local_area_support", "ESS 42.3 < 50"),),
    )
    assert status == 1
    bundle = _only_staging_run(staging_dir)
    assert bundle["progress"]["status"] == "blocked"
    assert bundle["progress"]["failure"] is None
    assert bundle["progress"]["block"] == {
        "phase": "local.end",
        "blocking_failure_count": 1,
        "blocking_gate_ids": ["uk_local_area_support"],
    }
    terminal = bundle["events"][-1]
    assert (terminal["stage_id"], terminal["status"]) == ("blocked", "blocked")
    assert terminal["details"]["gate_statuses"]["uk_local_area_support"] == "failed"
    assert spool_rows(out)[0].disposition == "failed"


def test_a_preflight_refusal_is_blocked_at_preflight_not_passed(tmp_path, monkeypatch):
    """Refused before solving, the run closes ``blocked`` at ``national.preflight``
    with the refusing gate, and its Logbook receipts resolve in the preflight
    gate document. The ``national`` part file records the refusal: the
    preflight's outcomes, recorded from its report (2.1 · 2), stop the part
    at that stage with the refusing entry failed."""
    pytest.importorskip("tables")
    gate = "uk_target_surface_local_default_2025"
    staging_dir = tmp_path / "staging-bundle"
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--staging-dir",
        str(staging_dir),
        staging="--staging-local-only",
        failed=gate,
    )
    assert status == 1
    bundle = _only_staging_run(staging_dir)
    assert bundle["progress"]["status"] == "blocked"
    assert bundle["progress"]["block"]["phase"] == "national.preflight"
    assert bundle["progress"]["block"]["blocking_gate_ids"] == [gate]
    stages = [event["stage_id"] for event in bundle["events"]]
    assert "preflight_gates" in stages and "calibration" not in stages
    row = spool_rows(out)[0]
    assert row.disposition == "failed"
    assert "candidate_blocked_at_preflight" in row.phases_reached
    report_path = out / "uk.full.gates.preflight.gate_report.json"
    assert report_path.is_file()
    receipt = row.gate_verdicts[gate]["receipt"]
    assert receipt.startswith(local_ref(report_path))
    index = int(receipt.rsplit("/", 1)[1])
    (stage_report,) = json.loads(report_path.read_text())["stage_reports"]
    assert receipt.endswith(f"#/stage_reports/0/outcomes/{index}")
    outcome = stage_report["outcomes"][index]
    assert outcome["id"] == gate and row.gate_verdicts[gate]["verdict"] == "failed"
    (national,) = json.loads((out / f"{STEM}.national.check_results.json").read_text())[
        "parts"
    ]
    assert (national["finished"], national["stopped_at"]) == (
        True,
        "national.preflight",
    )
    (preflight,) = [
        stage for stage in national["stages"] if stage["stage"] == "national.preflight"
    ]
    failed = {
        row["entry"] for row in preflight["outcomes"] if row["status"] == "failed"
    }
    assert failed == {gate}


def _check_document(upstream: dict[str, list[str]], own: dict[str, list[str]]) -> dict:
    """A full check document holding these check ids under these stages."""

    def stage_report(stage: str, check_ids: list[str]) -> dict:
        return {
            "phase": stage,
            "outcomes": [{"id": check_id} for check_id in check_ids],
        }

    return {
        "upstream_phase_reports": {
            f"report_{position}": stage_report(stage, check_ids)
            for position, (stage, check_ids) in enumerate(upstream.items())
        },
        "stage_reports": [
            stage_report(stage, check_ids) for stage, check_ids in own.items()
        ],
    }


@pytest.mark.parametrize(
    ("blocking", "expected_stage"),
    [
        (["uk_local_target_fit"], "local.end"),
        (["uk_local_target_fit", "uk_target_fit"], "calibration.end"),
        (["uk_target_fit", "uk_spine_check"], "spine.assembled"),
        (["a_check_no_report_holds"], "calibration.end"),
    ],
    ids=["one-stage", "two-stages", "upstream-spine-report", "held-by-no-report"],
)
def test_a_block_names_the_earliest_declared_stage_holding_a_blocking_check(
    blocking, expected_stage
):
    # The document lists local.end before national.end, so the order comes from
    # uk/checks.json and not from the document.
    document = _check_document(
        upstream={
            "national.preflight": ["uk_preflight_check"],
            "spine.assembled": ["uk_spine_check"],
        },
        own={
            "calibration.end": ["uk_target_fit"],
            "local.end": ["uk_local_target_fit"],
            "national.end": ["uk_national_check"],
        },
    )
    assert cli._earliest_blocking_stage(document, blocking) == expected_stage


def test_a_raised_error_is_classified_in_the_staging_run(tmp_path, monkeypatch):
    """A build that raises closes ``failed`` with a mapped code and class."""
    pytest.importorskip("tables")
    staging_dir = tmp_path / "staging-bundle"
    original_run = cli.run_graph

    def run_out_of_memory(compiled, **kwargs):
        if "uk.full.gates.calibrated" in {node.id for node in compiled.graph.nodes}:
            raise MemoryError("pool too large")
        return original_run(compiled, **kwargs)

    monkeypatch.setattr(cli, "run_graph", run_out_of_memory)
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--staging-dir",
        str(staging_dir),
        staging="--staging-local-only",
    )
    assert status == 1
    failure = _only_staging_run(staging_dir)["progress"]["failure"]
    assert (failure["error_code"], failure["failure_class"]) == (
        "OUT_OF_MEMORY",
        "out_of_memory",
    )
    assert spool_rows(out)[0].disposition == "failed"


def test_a_sigterm_closes_the_dense_run_as_terminated_and_exits_143(
    tmp_path, monkeypatch
):
    """A supervisor's SIGTERM is recorded like Ctrl-C (a discarded row, a
    failed staging run) with its own class, and the command exits 143."""
    pytest.importorskip("tables")
    staging_dir = tmp_path / "staging-bundle"
    original_run = cli.run_graph

    def terminated(compiled, **kwargs):
        if "uk.full.gates.calibrated" in {node.id for node in compiled.graph.nodes}:
            os.kill(os.getpid(), signal.SIGTERM)
        return original_run(compiled, **kwargs)

    monkeypatch.setattr(cli, "run_graph", terminated)
    previous_handler = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as raised:
        run_dense_main(
            tmp_path,
            monkeypatch,
            "--staging-dir",
            str(staging_dir),
            staging="--staging-local-only",
        )
    assert raised.value.code == 143
    assert signal.getsignal(signal.SIGTERM) == previous_handler
    out = tmp_path / "out"
    failure = _only_staging_run(staging_dir)["progress"]["failure"]
    assert (failure["error_code"], failure["failure_class"]) == (
        "TERMINATED",
        "terminated",
    )
    assert json.loads((out / "failure.json").read_text())["error_type"] == (
        "BuildTerminatedError"
    )
    assert spool_rows(out)[0].disposition == "discarded"


def test_a_sigterm_during_the_national_build_records_a_discarded_row(
    tmp_path, monkeypatch
):
    """The national line routes a SIGTERM through its interrupt arm too."""
    argv = _national_argv(tmp_path)
    monkeypatch.setattr(cli, "preflight_staged_dataset", lambda args: None)
    monkeypatch.setattr(
        cli,
        "prepare_national_build",
        lambda args, *, telemetry=None, attempt=None: "prepared",
    )

    def terminated(prepared, args, *, telemetry=None, attempt=None):
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("SIGTERM did not stop the build")

    monkeypatch.setattr(cli, "execute_national_build", terminated)
    with pytest.raises(SystemExit) as raised:
        cli.main(argv)
    assert raised.value.code == 143
    files = tmp_path / "out" / "build"
    assert (files / "failure.json").is_file()
    assert json.loads((files / "failure.json").read_text())["error_type"] == (
        "BuildTerminatedError"
    )
    assert (files / "logbook-spool").is_dir()
    rows = load_spool_rows(files / "logbook-spool")
    assert [row.disposition for row in rows] == ["discarded"]


def test_inspection_export_is_candidate_only_and_dense_only(tmp_path):
    args = arguments(tmp_path, "--inspection-export")
    cli.validate_cli_args(args)
    assert args.inspection_export
    assert not arguments(tmp_path).inspection_export
    with pytest.raises(ValueError, match="--inspection-export is candidate-only"):
        cli.validate_cli_args(
            arguments(tmp_path, "--release-candidate", "--inspection-export")
        )
    national = cli.parse_args(_national_argv(tmp_path, "--inspection-export"))
    with pytest.raises(ValueError, match="--inspection-export"):
        cli.validate_cli_args(national)


def test_inspection_export_swaps_only_the_export_node():
    from dataclasses import dataclass, field

    from microcosm.build.uk_runtime import inspection_export
    from microcosm.build.uk_runtime.graph_terminal import UKExportPrepareKernel

    @dataclass(frozen=True)
    class Node:
        id: str
        kernel: str
        params: dict = field(default_factory=dict)

    @dataclass(frozen=True)
    class Graph:
        nodes: tuple

    export = Node(
        "uk.full.export.prepare", UKExportPrepareKernel.ref, {"bindings": "{}"}
    )
    other = Node("uk.full.gates.calibrated", "gate@1")
    swapped = inspection_export.use_inspection_export(Graph((other, export)))
    nodes = {node.id: node for node in swapped.nodes}
    assert nodes["uk.full.gates.calibrated"] is other
    assert nodes["uk.full.export.prepare"].kernel == (
        inspection_export.UKInspectionExportPrepareKernel.ref
    )
    assert nodes["uk.full.export.prepare"].params == {
        "bindings": "{}",
        "inspection_export": True,
    }
    assert export.params == {"bindings": "{}"}
    with pytest.raises(ValueError, match="Expected one"):
        inspection_export.use_inspection_export(Graph((other,)))


def test_inspection_kernel_describes_past_a_gate_block_only_when_requested(monkeypatch):
    from unittest import mock

    from microcosm.build.uk_runtime import inspection_export

    monkeypatch.setattr(inspection_export, "context_frame", lambda context: "frame")
    # The stand-in keeps the description's own signature, so a call without
    # an argument it requires, the solve year among them, fails here as it
    # would on the real one.
    describe = mock.create_autospec(
        inspection_export.graph_terminal.describe_uk_export,
        side_effect=lambda frame, *, bindings, solve_year: {
            "frame": frame,
            "bindings": bindings,
            "solve_year": solve_year,
        },
    )
    monkeypatch.setattr(
        inspection_export.graph_terminal, "describe_uk_export", describe
    )
    kernel = inspection_export.UKInspectionExportPrepareKernel()
    gate = SimpleNamespace(key="g" * 64)

    def context(params):
        return SimpleNamespace(
            params={"solve_year": 2025, **params}, artifacts={"full_gates": gate}
        )

    result = kernel.run(
        context({"bindings": '{"inspection_export":true}', "inspection_export": True})
    )
    descriptor = json.loads(result.artifacts["export_descriptor"])
    assert descriptor["bindings"]["inspection_export"] is True
    assert descriptor["bindings"]["artifacts"] == {"full_gates": "g" * 64}
    # The node's solve year, as the export kernel passes it.
    assert descriptor["solve_year"] == 2025
    with pytest.raises(ValueError, match="requires inspection_export"):
        kernel.run(context({"bindings": '{"inspection_export":true}'}))
    with pytest.raises(ValueError, match="must record inspection_export"):
        kernel.run(context({"bindings": "{}", "inspection_export": True}))


def test_sized_dense_builds_take_the_doctrine_size_defaults(tmp_path):
    """microcosm#1124: draw ceiling, refit floor and refit L2 default only when sized."""
    from microcosm.build.uk_runtime import local_doctrine as doctrine

    unsized = arguments(tmp_path)
    cli.validate_cli_args(unsized)
    assert (unsized.selection_pi_hi, unsized.baseline_pi_floor) == (1.0, 0.0)
    assert unsized.refit_l2_lambda is None
    assert cli.cli_size_l2(unsized, "refit") is None

    sized = arguments(
        tmp_path, "--dataset-households", str(doctrine.UK_LOCAL_DATASET_HOUSEHOLDS)
    )
    cli.validate_cli_args(sized)
    assert sized.selection_pi_hi == doctrine.UK_LOCAL_SIZE_SELECTION_PI_HI == 0.5
    assert sized.baseline_pi_floor == doctrine.UK_LOCAL_SIZE_BASELINE_PI_FLOOR == 0.5
    l2 = cli.cli_size_l2(sized, "refit")
    assert l2.l2_lambda == doctrine.UK_LOCAL_SIZE_REFIT_L2_LAMBDA
    assert (l2.anchor, l2.basis) == ("uniform", "chi_square")
    assert cli.cli_size_l2(sized, "selection") is None

    explicit = arguments(
        tmp_path,
        "--dataset-households",
        str(doctrine.UK_LOCAL_DATASET_HOUSEHOLDS),
        "--selection-pi-hi",
        "0.95",
        "--baseline-pi-floor",
        "0",
        "--refit-l2-lambda",
        "0",
    )
    cli.validate_cli_args(explicit)
    assert (explicit.selection_pi_hi, explicit.baseline_pi_floor) == (0.95, 0.0)
    assert cli.cli_size_l2(explicit, "refit") is None


def test_the_doctrine_is_k5_on_three_frs_years_2000_epochs_nation_grain():
    from microcosm.build.uk_runtime import local_doctrine as doctrine

    assert doctrine.UK_LOCAL_CLONE_COUNT == 5
    assert doctrine.UK_LOCAL_FRS_YEARS == ("2022_23", "2023_24", "2024_25")
    assert doctrine.UK_LOCAL_SOLVE_EPOCHS == 2000
    assert doctrine.UK_LOCAL_SOLVE_DOCTRINE.target_weight_rule == (
        "nation_nested_loss_family_sized_sqrt_count"
    )
    assert doctrine.UK_LOCAL_MAX_WEIGHT_RATIO == 10.0


# ---------------------------------------------------------------------------
# microcosm#1301: the gate clock and the solve-reuse guard of a second build
# ---------------------------------------------------------------------------


def test_the_gate_clock_lies_between_the_solve_clock_and_today(tmp_path):
    from datetime import date, timedelta

    today = date.today()
    solve = (today - timedelta(days=3)).isoformat()
    args = arguments(
        tmp_path, "--review-date", solve, "--gate-review-date", today.isoformat()
    )
    cli.validate_cli_args(args)
    assert cli._gate_review_date(args) == today
    unsplit = arguments(tmp_path, "--review-date", solve)
    cli.validate_cli_args(unsplit)
    assert cli._gate_review_date(unsplit) == date.fromisoformat(solve)
    early = (today - timedelta(days=4)).isoformat()
    with pytest.raises(ValueError, match=f"--gate-review-date {early} precedes"):
        cli.validate_cli_args(
            arguments(tmp_path, "--review-date", solve, "--gate-review-date", early)
        )
    future = (today + timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="later than today"):
        cli.validate_cli_args(
            arguments(tmp_path, "--review-date", solve, "--gate-review-date", future)
        )
    # A future solve clock on its own stays admitted: a build that does not
    # split the clocks may still evaluate on a planned sign-off date.
    cli.validate_cli_args(arguments(tmp_path, "--review-date", future))


def _signed(approved_on, *lines, expires_on=None):
    """A synthetic sign-off approved on ``approved_on``, scoped to ``lines``,
    expiring 28 days later unless ``expires_on`` says otherwise."""
    from datetime import timedelta

    from microcosm.build.uk_runtime.weighted_integrity import UKReviewedExclusion

    expires_on = approved_on + timedelta(days=28) if expires_on is None else expires_on
    return UKReviewedExclusion(
        reason="Synthetic sign-off.",
        approved_by="reviewer",
        adjudication="microcosm#1301",
        approved_on=approved_on.isoformat(),
        expires_on=expires_on.isoformat(),
        release_lines=lines or None,
    )


def _measure(name, approved_on, expires_on):
    """A synthetic calibration measure exclusion, as the register loads it."""
    return {
        "name": name,
        "reason": "Synthetic measure exclusion.",
        "tracking": "microcosm#1301",
        "approved_by": "reviewer",
        "adjudication": "microcosm#1301",
        "approved_on": approved_on.isoformat(),
        "expires_on": expires_on.isoformat(),
    }


def _stand_in_registers(
    monkeypatch,
    *,
    target_fit=None,
    local=None,
    input_mass=None,
    areas=None,
    bound=None,
    degenerate=None,
    measures=(),
):
    """Stand synthetic registers in for the committed ones the solve-reuse
    guard reads, so a solve-reuse test never depends on what is signed on the
    day it runs: the gate-only registers, the degenerate register and the
    calibration measure exclusions."""
    from microcosm.build.uk_runtime import (
        measure_simulation,
        terminal_gates,
        weighted_integrity,
    )

    monkeypatch.setattr(
        terminal_gates,
        "uk_default_degenerate_reviewed_exclusions",
        lambda: dict(degenerate or {}),
    )
    monkeypatch.setattr(
        measure_simulation,
        "load_uk_calibration_measure_exclusions",
        lambda path=None: tuple(measures),
    )
    monkeypatch.setattr(
        terminal_gates,
        "uk_default_target_fit_reviewed_exclusions",
        lambda: dict(target_fit or {}),
    )
    monkeypatch.setattr(
        terminal_gates,
        "uk_default_local_target_fit_reviewed_exclusions",
        lambda: dict(local or {}),
    )
    monkeypatch.setattr(
        weighted_integrity,
        "uk_default_input_mass_reviewed_exclusions",
        lambda: dict(input_mass or {}),
    )
    monkeypatch.setattr(
        weighted_integrity,
        "load_uk_local_area_support_exclusion_register",
        lambda source, *, resource="local_area_support_exclusions.json": {
            "exclusions": dict(areas or {}),
            "bound_despite_support_floor": dict(bound or {}),
        },
    )


@pytest.fixture
def unsigned_registers(monkeypatch):
    _stand_in_registers(monkeypatch)


def _build_1_store(tmp_path) -> Path:
    """Build 1's graph store, outside its --out, as the two-build recipe names it."""
    store = tmp_path / "store"
    store.mkdir(exist_ok=True)
    return store


def test_solve_reuse_is_refused_with_resume_forbid(tmp_path, unsigned_registers):
    store = str(_build_1_store(tmp_path))
    for extra in ((), ("--resume", "require")):
        args = arguments(
            tmp_path, "--require-solve-reuse", "--graph-store", store, *extra
        )
        cli.validate_cli_args(args)
        assert args.require_solve_reuse is True
    assert arguments(tmp_path).require_solve_reuse is False
    with pytest.raises(ValueError, match="--resume forbid"):
        cli.validate_cli_args(
            arguments(
                tmp_path,
                "--require-solve-reuse",
                "--graph-store",
                store,
                "--resume",
                "forbid",
            )
        )


def test_solve_reuse_names_build_1s_graph_store(tmp_path, unsigned_registers):
    """The default store lies under --out, which a second build gives a new
    directory, so it would hold no solve (microcosm#1301)."""
    with pytest.raises(ValueError, match="needs --graph-store naming build 1's"):
        cli.validate_cli_args(arguments(tmp_path, "--require-solve-reuse"))
    missing = tmp_path / "no-such-store"
    with pytest.raises(ValueError, match="is not a directory"):
        cli.validate_cli_args(
            arguments(tmp_path, "--require-solve-reuse", "--graph-store", str(missing))
        )
    assert not missing.exists()
    # Build 1 may still take the default store.
    cli.validate_cli_args(arguments(tmp_path))


def test_solve_reuse_refuses_a_gate_clock_before_an_in_line_sign_off(
    tmp_path, monkeypatch
):
    """A second build left on build 1's clock would replay the solve and then
    fail every sign-off approved since as premature. It is refused before
    anything runs, with the clock that puts them all in force (microcosm#1301)."""
    from datetime import date, timedelta

    from microcosm.build.uk_runtime import rowwise_cli

    solve = date.today() - timedelta(days=10)

    def day(offset):
        return solve + timedelta(days=offset)

    _stand_in_registers(
        monkeypatch,
        target_fit={
            # In force from before the solve clock through day 8.
            "national.in_force@2025": _signed(day(-20)),
            # Scoped to the national line, so the local gates set it aside.
            "national.scoped@2025": _signed(day(9), "national"),
        },
        local={"family/E06999999/metric": _signed(day(3), "local")},
        input_mass={"efrs-post-calibration": {"column": _signed(day(1))}},
        areas={"local_authority/E06999999": _signed(day(2), "local")},
        # The area-support gate window-checks these whatever the line.
        bound={"census_households": _signed(day(5), "national")},
    )
    signoffs = rowwise_cli.gate_only_signoffs()
    assert set(signoffs["target_fit_reviewed_exclusions.json"]) == {
        "national.in_force@2025"
    }
    windows = rowwise_cli.solve_reuse_windows()
    assert rowwise_cli.gate_clock_conflicts(solve, windows) == {
        "premature": {
            "input_mass_reviewed_exclusions.json": {
                "efrs-post-calibration/column": day(1).isoformat()
            },
            "local_area_support_exclusions.json": {
                "bound_despite_support_floor/census_households": day(5).isoformat(),
                "exclusions/local_authority/E06999999": day(2).isoformat(),
            },
            "local_target_fit_reviewed_exclusions.json": {
                "family/E06999999/metric": day(3).isoformat()
            },
        },
        "expired": {},
    }
    reuse = (
        "--require-solve-reuse",
        "--graph-store",
        str(_build_1_store(tmp_path)),
        "--review-date",
        solve.isoformat(),
    )
    with pytest.raises(ValueError) as refused:
        cli.validate_cli_args(arguments(tmp_path, *reuse))
    message = str(refused.value)
    assert f"on {solve.isoformat()} (--review-date; no --gate-review-date" in message
    assert "before 4 in-line sign-off(s) take force" in message
    assert (
        f"Pass --gate-review-date on or after {day(5).isoformat()} and on or "
        f"before {day(8).isoformat()}, the latest usable gate clock, when "
        "target_fit_reviewed_exclusions.json:national.in_force@2025 expires."
    ) in message
    with pytest.raises(ValueError, match=f"on or after {day(5).isoformat()}"):
        cli.validate_cli_args(
            arguments(tmp_path, *reuse, "--gate-review-date", day(4).isoformat())
        )
    cli.validate_cli_args(
        arguments(tmp_path, *reuse, "--gate-review-date", day(5).isoformat())
    )
    # A build that reuses no solve keeps its unsplit clock as before.
    cli.validate_cli_args(arguments(tmp_path, "--review-date", solve.isoformat()))


def _reuse_from(tmp_path, solve):
    """A second build's arguments: build 1's store and solve clock."""
    return (
        "--require-solve-reuse",
        "--graph-store",
        str(_build_1_store(tmp_path)),
        "--review-date",
        solve.isoformat(),
    )


#: One entry per register the solve-reuse guard reads: (stand-in keyword, entry
#: name, release lines, the refusal's label). The area-support gate
#: window-checks its bound families whatever the line.
_GUARDED_ENTRIES = (
    (
        "target_fit",
        "national.lapsing@2025",
        (),
        "target_fit_reviewed_exclusions.json:national.lapsing@2025",
    ),
    (
        "local",
        "family/E06999999/metric",
        ("local",),
        "local_target_fit_reviewed_exclusions.json:family/E06999999/metric",
    ),
    (
        "input_mass",
        "column",
        (),
        "input_mass_reviewed_exclusions.json:efrs-post-calibration/column",
    ),
    (
        "areas",
        "local_authority/E06999999",
        ("local",),
        "local_area_support_exclusions.json:exclusions/local_authority/E06999999",
    ),
    (
        "bound",
        "census_households",
        ("national",),
        "local_area_support_exclusions.json:"
        "bound_despite_support_floor/census_households",
    ),
    (
        "degenerate",
        "household.synthetic_constant",
        ("local",),
        "degenerate_reviewed_exclusions.json:household.synthetic_constant",
    ),
    (
        "measures",
        "obr.synthetic@2025",
        None,
        "calibration_measure_exclusions.json:obr.synthetic@2025",
    ),
)


def _stand_in_one(monkeypatch, register, name, entry):
    """Stand in registers holding ``entry`` alone, under ``name``."""
    if register == "input_mass":
        _stand_in_registers(
            monkeypatch, input_mass={"efrs-post-calibration": {name: entry}}
        )
    elif register == "measures":
        _stand_in_registers(monkeypatch, measures=[entry])
    else:
        _stand_in_registers(monkeypatch, **{register: {name: entry}})


@pytest.mark.parametrize(("register", "name", "lines", "label"), _GUARDED_ENTRIES)
def test_solve_reuse_refuses_a_gate_clock_past_an_expiry_it_depends_on(
    tmp_path, monkeypatch, register, name, lines, label
):
    """An entry in force on build 1's clock may expire before build 2's: the
    calibrated gates would fail it, or assembly refuse an expired measure
    exclusion, after the solve replay. The gate clock is refused before it,
    and the refusal names the entry and the latest usable gate clock, the end
    of the range the sign-off drafter prints (microcosm#1301)."""
    from datetime import date, timedelta

    solve = date.today() - timedelta(days=10)

    def day(offset):
        return solve + timedelta(days=offset)

    entry = (
        _measure(name, day(-5), day(3))
        if register == "measures"
        else _signed(day(-5), *lines, expires_on=day(3))
    )
    _stand_in_one(monkeypatch, register, name, entry)
    reuse = _reuse_from(tmp_path, solve)
    # On build 1's clock and on the expiry itself, the entry is in force.
    for clock in (day(0), day(3)):
        cli.validate_cli_args(
            arguments(tmp_path, *reuse, "--gate-review-date", clock.isoformat())
        )
    with pytest.raises(ValueError) as refused:
        cli.validate_cli_args(
            arguments(tmp_path, *reuse, "--gate-review-date", day(4).isoformat())
        )
    message = str(refused.value)
    assert f"on {day(4).isoformat()} (--gate-review-date)" in message
    assert (
        "after 1 sign-off(s) the release depends on expired "
        f"({label} ({day(3).isoformat()}))"
    ) in message
    assert (
        f"Pass --gate-review-date on or after {solve.isoformat()} and on or "
        f"before {day(3).isoformat()}, the latest usable gate clock, when "
        f"{label} expires."
    ) in message
    solve_scoped = register in ("degenerate", "measures")
    assert ("changes the solve and needs a third build" in message) is solve_scoped


#: The registers whose line rule the guard shares with the calibrated gates
#: (``battery_bindings._in_line``): (stand-in keyword, entry name).
_LINE_SCOPED_ENTRIES = (
    ("target_fit", "national.synthetic@2025"),
    ("local", "family/E06999999/metric"),
    ("input_mass", "column"),
    ("areas", "local_authority/E06999999"),
    ("degenerate", "household.synthetic_constant"),
)


@pytest.mark.parametrize("window", ["premature", "expired"])
@pytest.mark.parametrize(("register", "name"), _LINE_SCOPED_ENTRIES)
def test_the_solve_reuse_guard_holds_each_register_to_the_local_line(
    tmp_path, monkeypatch, register, name, window
):
    """An entry out of its window on the gate clock refuses it only where the
    calibrated gates evaluate it: an entry scoped to the national line stands
    aside, as those gates set it aside, and the same entry on the local line,
    or on every line, refuses the gate clock. Dropping the line rule for any
    register the guard reads fails this test (microcosm#1301)."""
    from datetime import date, timedelta

    solve = date.today() - timedelta(days=10)
    clock = solve + timedelta(days=5)
    approved, expires = (
        (clock + timedelta(days=1), clock + timedelta(days=29))
        if window == "premature"
        else (solve - timedelta(days=20), clock - timedelta(days=1))
    )
    reuse = (*_reuse_from(tmp_path, solve), "--gate-review-date", clock.isoformat())
    _stand_in_one(
        monkeypatch, register, name, _signed(approved, "national", expires_on=expires)
    )
    cli.validate_cli_args(arguments(tmp_path, *reuse))
    phrase = "take force" if window == "premature" else "the release depends on expired"
    for lines in (("local",), ()):
        _stand_in_one(
            monkeypatch, register, name, _signed(approved, *lines, expires_on=expires)
        )
        with pytest.raises(ValueError, match=phrase):
            cli.validate_cli_args(arguments(tmp_path, *reuse))


def test_solve_reuse_names_no_usable_gate_clock_when_the_windows_part(
    tmp_path, monkeypatch
):
    from datetime import date, timedelta

    solve = date.today() - timedelta(days=10)

    def day(offset):
        return solve + timedelta(days=offset)

    _stand_in_registers(
        monkeypatch,
        local={"family/E06999999/metric": _signed(day(5), "local")},
        degenerate={
            "household.synthetic_constant": _signed(
                day(-30), "local", expires_on=day(3)
            )
        },
    )
    with pytest.raises(ValueError) as refused:
        cli.validate_cli_args(
            arguments(
                tmp_path,
                *_reuse_from(tmp_path, solve),
                "--gate-review-date",
                day(4).isoformat(),
            )
        )
    message = str(refused.value)
    assert (
        "before 1 in-line sign-off(s) take force (local_target_fit_reviewed_"
        f"exclusions.json:family/E06999999/metric ({day(5).isoformat()})) and "
        "after 1 sign-off(s) the release depends on expired (degenerate_"
        "reviewed_exclusions.json:household.synthetic_constant "
        f"({day(3).isoformat()}))"
    ) in message
    assert (
        f"No gate clock is usable: the latest approval, {day(5).isoformat()}, "
        f"is after the earliest expiry, {day(3).isoformat()}, when "
        "degenerate_reviewed_exclusions.json:household.synthetic_constant "
        "expires."
    ) in message
    assert "changes the solve and needs a third build" in message


def test_the_solve_reuse_guard_reads_the_measure_exclusions_the_solve_applies(
    tmp_path, monkeypatch
):
    from microcosm.build.uk_runtime import measure_simulation

    _stand_in_registers(monkeypatch)
    read = []
    monkeypatch.setattr(
        measure_simulation,
        "load_uk_calibration_measure_exclusions",
        lambda path=None: read.append(path) or (),
    )
    store = str(_build_1_store(tmp_path))
    cli.validate_cli_args(
        arguments(tmp_path, "--require-solve-reuse", "--graph-store", store)
    )
    override = tmp_path / "measure_exclusions.json"
    cli.validate_cli_args(
        arguments(
            tmp_path,
            "--require-solve-reuse",
            "--graph-store",
            store,
            "--measure-exclusions",
            str(override),
        )
    )
    assert read == [None, override]


@pytest.mark.parametrize(
    "extra",
    [("--gate-review-date", "today"), ("--require-solve-reuse",)],
)
def test_national_role_refuses_the_gate_clock_and_the_reuse_guard(tmp_path, extra):
    from datetime import date

    extra = tuple(date.today().isoformat() if x == "today" else x for x in extra)
    national = cli.parse_args(_national_argv(tmp_path, *extra))
    with pytest.raises(ValueError, match=extra[0]):
        cli.validate_cli_args(national)


def _with_calibrated_params(build, **params):
    """The synthetic build with the calibrated gate node re-parameterised."""
    graph = build.full.graph
    nodes = tuple(
        replace(node, params={**node.params, **params})
        if node.id == "uk.full.gates.calibrated"
        else node
        for node in graph.nodes
    )
    return replace(build, full=replace(build.full, graph=replace(graph, nodes=nodes)))


def test_the_solve_subgraph_is_every_strict_ancestor_of_the_calibrated_gates(
    tmp_path,
):
    graph = prepared(tmp_path, size_households=2).full.graph
    solve = {node.id for node in cli._solve_subgraph(graph).nodes}
    assert solve == {
        node.id for node in cli._through(graph, "uk.full.gates.calibrated").nodes
    } - {"uk.full.gates.calibrated"}
    assert {
        "uk.full.calibrated",
        "uk.full.gates.preflight",
        "uk.full.holdout",
        "uk.full.problem",
    } <= solve
    assert not solve & {"uk.full.export.prepare", "uk.full.gates.calibrated"}


def test_required_solve_reuse_reruns_only_the_calibrated_gates(tmp_path, monkeypatch):
    """A second build at a gate-only sign-off, into a new --out on build 1's
    store: the gates re-run on a later clock while every solve node replays
    from the store, and build 1's bundle stays as it was (microcosm#1301)."""
    pytest.importorskip("tables")
    store = str(_build_1_store(tmp_path))
    first = arguments(tmp_path, "--dataset-households", "2", "--graph-store", store)
    assert cli.execute_full_build(prepared(tmp_path, size_households=2), first) == 0
    marker = (first.out / "build.json").read_bytes()

    def forbidden(*args):
        raise AssertionError("A required solve replay recomputed a solve node")

    for kernel in (Fixture, Holdout, Targets, SizeReceipt):
        monkeypatch.setattr(kernel, "run", forbidden)
    evaluated = []
    original = Evidence.run

    def gates_only(self, context):
        evaluated.append(context.params["phase"])
        return original(self, context)

    monkeypatch.setattr(Evidence, "run", gates_only)
    args = arguments(
        tmp_path,
        "--dataset-households",
        "2",
        "--graph-store",
        store,
        "--require-solve-reuse",
        "--out",
        str(tmp_path / "build-2"),
    )
    second = _with_calibrated_params(
        prepared(tmp_path, size_households=2), review_date="2026-10-16"
    )
    assert cli.execute_full_build(second, args) == 0
    assert evaluated == ["end"]
    assert (args.out / "build.json").is_file()
    assert (first.out / "build.json").read_bytes() == marker
    execution = json.loads((args.out / cli.MANIFEST_FILENAME).read_text())["execution"]
    assert execution["nodes_reused"] > 0 and execution["nodes_computed"] > 0


def test_required_solve_reuse_fails_before_the_gates_on_a_store_miss(
    tmp_path, monkeypatch, unsigned_registers
):
    """The preflight is stored but the solve is not: the build stops with a
    SolveReuseError naming what is missing, and neither solves nor gates."""
    build = prepared(tmp_path)
    graph = build.full.graph
    store = _build_1_store(tmp_path)
    cli.run_graph(
        cli.compile_graph(cli._through(graph, "uk.full.gates.preflight")),
        sources=build.sources,
        store=cli.ContentStore(store),
        kernels=build.kernels,
    )

    def forbidden(*args):
        raise AssertionError("A required solve replay computed a node")

    for kernel in (Fixture, Evidence, Holdout, Targets):
        monkeypatch.setattr(kernel, "run", forbidden)
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--require-solve-reuse",
        "--graph-store",
        str(store),
        build=build,
    )
    assert status == 1
    failure = json.loads((out / "failure.json").read_text())
    assert failure["error_type"] == "SolveReuseError"
    assert "'uk.full.holdout'" in failure["message"]
    assert "'uk.full.gates.calibrated'" not in failure["message"]
    assert "target_fit_reviewed_exclusions.json" in failure["message"]
    assert not (out / cli.FULL_GATE_REPORT_FILENAME).exists()


def test_required_solve_reuse_on_an_empty_store_fails_at_the_preflight(
    tmp_path, monkeypatch, unsigned_registers
):
    def forbidden(*args):
        raise AssertionError("A required solve replay computed a node")

    for kernel in (Fixture, Evidence, Holdout, Targets):
        monkeypatch.setattr(kernel, "run", forbidden)
    status, out = run_dense_main(
        tmp_path,
        monkeypatch,
        "--require-solve-reuse",
        "--graph-store",
        str(_build_1_store(tmp_path)),
    )
    assert status == 1
    failure = json.loads((out / "failure.json").read_text())
    assert failure["error_type"] == "SolveReuseError"
    assert "'uk.full.gates.preflight'" in failure["message"]


def _files(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize(
    "marker", ["build.json", "failure.json", "logbook-spool/row.json"]
)
def test_solve_reuse_refuses_an_out_that_holds_any_attempt(tmp_path, marker):
    """A published bundle, a failed attempt's sidecar or any Logbook spool row
    each refuse a second build's --out: a retry beside a failed attempt would
    spool a second attempt's row there (microcosm#1301)."""
    store = str(_build_1_store(tmp_path))
    args = arguments(tmp_path, "--require-solve-reuse", "--graph-store", store)
    out = Path(args.out)
    # Other files, and a spool without rows, hold no attempt.
    (out / "logbook-spool").mkdir(parents=True)
    (out / "logbook-spool" / "row.json.tmp").write_text("{}")
    (out / "notes.txt").write_text("operator notes")
    cli.refuse_occupied_solve_reuse_output(args)
    (out / marker).write_text("{}")
    with pytest.raises(FileExistsError) as refused:
        cli.refuse_occupied_solve_reuse_output(args)
    assert f"already holds a build attempt ({marker})" in str(refused.value)
    # A build that reuses no solve keeps the occupied-output rules it had.
    cli.refuse_occupied_solve_reuse_output(arguments(tmp_path))


def test_solve_reuse_refuses_a_retry_into_a_failed_attempts_out(
    tmp_path, monkeypatch, unsigned_registers
):
    """A failed second build leaves failure.json and a Logbook row in its
    --out. A retry into it is refused before its attempt opens, so the
    directory keeps one attempt, as --verify and the assembler need."""

    def forbidden(*args):
        raise AssertionError("A required solve replay computed a node")

    for kernel in (Fixture, Evidence, Holdout, Targets):
        monkeypatch.setattr(kernel, "run", forbidden)
    reuse = ("--require-solve-reuse", "--graph-store", str(_build_1_store(tmp_path)))
    status, out = run_dense_main(tmp_path, monkeypatch, *reuse)
    assert status == 1
    assert (out / "failure.json").is_file()
    (row,) = sorted((out / "logbook-spool").glob("*.json"))
    before = _files(out)
    with pytest.raises(FileExistsError) as refused:
        run_dense_main(tmp_path, monkeypatch, *reuse)
    assert (
        f"already holds a build attempt (failure.json, logbook-spool/{row.name})"
        in str(refused.value)
    )
    assert _files(out) == before


def test_solve_reuse_refuses_an_out_that_holds_a_bundle(
    tmp_path, monkeypatch, unsigned_registers
):
    """Build 2 into build 1's --out would replace the bundle its sign-off was
    drafted from. It is refused before the attempt opens and writes nothing
    there; a dry run is not refused, and a new --out runs (microcosm#1301)."""
    pytest.importorskip("tables")
    store = str(_build_1_store(tmp_path))
    status, out = run_dense_main(tmp_path, monkeypatch, "--graph-store", store)
    assert status == 0
    before = _files(out)
    reuse = ("--require-solve-reuse", "--graph-store", store)
    with pytest.raises(
        FileExistsError, match=r"already holds a build attempt \(build\.json"
    ):
        run_dense_main(tmp_path, monkeypatch, *reuse)
    assert _files(out) == before
    assert run_dense_main(tmp_path, monkeypatch, *reuse, "--dry-run")[0] == 0
    assert _files(out) == before
    second = tmp_path / "build-2"
    status, written = run_dense_main(
        tmp_path, monkeypatch, *reuse, "--out", str(second)
    )
    assert (status, written) == (0, second)
    assert (second / "build.json").is_file()
    assert _files(out) == before


def test_target_geographies_can_name_the_brma_rows(tmp_path):
    assert arguments(
        tmp_path, "--target-geographies", "la,brma"
    ).target_geographies == (
        "la",
        "brma",
    )
    with pytest.raises(SystemExit):
        arguments(tmp_path, "--target-geographies", "la,ward")


def test_the_thin_rows_only_switch_is_gone(tmp_path):
    """María's ruling of 2026-10-26 dropped the withholding, and with it
    --withhold-thin-rows-only; a script that still passes it is refused."""

    with pytest.raises(SystemExit):
        arguments(tmp_path, "--withhold-thin-rows-only")


#: The dense line's localisation flags and their resource overrides, retired
#: with the property, BRMA, private-rent and fuel-relief nodes (#931).
_RETIRED_LOCALISATION_FLAGS = (
    "--property-localisation",
    "--price-paid-quantiles",
    "--price-paid-quantiles-sha256",
    "--voa-band-mix",
    "--voa-band-mix-sha256",
    "--scotgov-band-mix",
    "--scotgov-band-mix-sha256",
    "--brma-localisation",
    "--brma-area-layer",
    "--brma-area-layer-sha256",
    "--private-rent-localisation",
    "--brma-rent-quantiles",
    "--brma-rent-quantiles-sha256",
    "--rfdr-localisation",
    "--rfdr-area-layer",
    "--rfdr-area-layer-sha256",
)


@pytest.mark.parametrize("flag", _RETIRED_LOCALISATION_FLAGS)
def test_the_dense_localisation_flags_are_gone(tmp_path, capsys, flag):
    """The dense line takes its home values, BRMAs, private rents and
    fuel-relief flags from the spine (#931), so a script that still passes a
    retired localisation flag is refused, neither ignored nor read as an
    abbreviation of a live flag."""

    with pytest.raises(SystemExit):
        arguments(tmp_path, flag, "none")
    assert f"unrecognized arguments: {flag} none" in capsys.readouterr().err


def test_a_dense_build_that_must_send_telemetry_stops_before_any_input_without_an_emitter(
    tmp_path, monkeypatch
):
    """MICROCOSM_TELEMETRY_REQUIRED=1 and no emitter: the full build stops first.

    It starts its emitter after reading and checking its arguments, so with
    the real adapter (not the shared fixture's in-memory one) it stops before
    its attempt reads an input or writes anything.
    """
    from microcosm.build import telemetry_emitter
    from test_support.microcosm_build.telemetry import ADAPTER_START

    monkeypatch.setattr(
        telemetry_emitter.LocalTelemetryEmitter, "start", classmethod(ADAPTER_START)
    )
    monkeypatch.setenv("MICROCOSM_TELEMETRY_REQUIRED", "1")
    monkeypatch.setenv(
        "MICROCOSM_EMITTER_COMMAND", str(tmp_path / "missing" / "microcosm-emitter")
    )
    args = arguments(tmp_path)
    monkeypatch.setattr(cli, "parse_args", lambda argv: args)

    def went_on(*positional, **named):
        pytest.fail("the build went on without the emitter it must use")

    # The build's next step after starting its emitter.
    monkeypatch.setattr(cli, "_dense_attempt", went_on)
    before = sorted(tmp_path.rglob("*"))

    with pytest.raises(telemetry_emitter.TelemetryRequiredError) as raised:
        cli.main([])

    assert raised.value.reason == "command_not_found"
    assert sorted(tmp_path.rglob("*")) == before


def _remote_uk_run(tmp_path, name, client=None):
    """A remote UK staging run and the build's emitter, on one in-memory client.

    The emitter stays open after the run's outcome, as the full build's does.
    """
    from microcosm.build.staging_v2 import StagingRunBundleWriterV2
    from microcosm.build.telemetry_emitter import TelemetryRun
    from test_support.microcosm_build.emitter import FakeEmitterClient
    from test_support.microcosm_build.telemetry import FakeTelemetryEmitter

    client = client if client is not None else FakeEmitterClient()
    emitter = FakeTelemetryEmitter(
        TelemetryRun(
            run_id=name,
            country_code="GB",
            pipeline="uk_local_candidate",
            candidate_id=name,
            producer_id="producer-a",
        ),
        client=client,
        close_service_on_finish=False,
    )
    bundle = StagingRunBundleWriterV2(
        run_id=name,
        country_code="GB",
        operation_id="uk_full_build",
        pipeline_id="uk_local_candidate",
        pipeline_version="2026.10",
        candidate_id=name,
        local_dir=tmp_path / name,
        release_id=None,
        run_kind="smoke",
        delivery_mode="local_and_remote",
        repo_id="policyengine/populace-uk-staging",
        emitter_client=client,
    )
    return bundle, emitter, client


def _final_commit_events(emitter):
    """The final-commit check's reports: progress events outside any stage."""
    events = [
        event
        for event in emitter.events
        if event["details"].get("check") == "staging_final_commit"
    ]
    assert all(
        (event["event_type"], event["stage_id"]) == ("progress", None)
        for event in events
    )
    return events


def _final_commit_statuses(emitter):
    return [event["status"] for event in _final_commit_events(emitter)]


def _run_statuses(emitter):
    return [event["status"] for event in emitter.events if event["event_type"] == "run"]


def test_a_finalized_remote_run_confirms_its_final_commit_without_the_flag(
    tmp_path, monkeypatch
):
    from microcosm.build.uk_runtime import rowwise_staging

    bundle, emitter, client = _remote_uk_run(tmp_path, "uk-final-ok")
    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", emitter)

    rowwise_staging.finalize_staging_run_bundle(
        SimpleNamespace(staging_read_back=False), bundle
    )

    assert client.read_back_waits == [120.0]
    assert _final_commit_statuses(emitter) == ["completed"]
    # Without --staging-read-back the run's own documents keep that record.
    assert bundle.delivery_summary["read_back"] == "not_requested"


def test_an_unconfirmed_final_commit_warns_and_the_build_goes_on(
    tmp_path, monkeypatch, capsys
):
    from microcosm.build.uk_runtime import rowwise_staging

    bundle, emitter, client = _remote_uk_run(tmp_path, "uk-final-missing")
    client.read_back_answer = {
        "status": "failed",
        "files": 0,
        "mismatched_paths": [],
        "error_code": "NO_COMMITTED_FILES",
    }
    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", emitter)

    rowwise_staging.finalize_staging_run_bundle(
        SimpleNamespace(staging_read_back=False), bundle
    )

    assert _final_commit_statuses(emitter) == ["failed"]
    (failed,) = _final_commit_events(emitter)
    assert failed["details"]["reason"] == "NO_COMMITTED_FILES"
    assert bundle.validate_local_bundle()["progress"]["status"] == "completed"
    assert "not confirmed" in capsys.readouterr().err


def test_a_failed_run_confirms_its_final_commit_before_its_outcome(
    tmp_path, monkeypatch
):
    """The emitter drops events after a run's outcome, so the check goes first."""
    from microcosm.build.uk_runtime import rowwise_staging

    bundle, emitter, client = _remote_uk_run(tmp_path, "uk-final-failed")
    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", emitter)

    rowwise_staging.fail_staging_run_bundle(bundle, RuntimeError("solver exploded"))

    assert client.read_back_waits == [120.0]
    assert _final_commit_statuses(emitter) == ["completed"]
    assert _run_statuses(emitter) == ["failed"]


def test_a_terminated_run_checks_its_final_commit_by_receipt_only(
    tmp_path, monkeypatch
):
    """The Hub comparison can take up to 60 seconds, past the grace a
    supervisor gives after SIGTERM, so the check reads the receipt."""
    from microcosm.build.termination import BuildTerminatedError
    from microcosm.build.uk_runtime import rowwise_staging

    bundle, emitter, client = _remote_uk_run(tmp_path, "uk-final-terminated")
    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", emitter)

    rowwise_staging.fail_staging_run_bundle(bundle, BuildTerminatedError())

    assert "read_back_run_files" not in client.calls
    (report,) = _final_commit_events(emitter)
    assert (report["status"], report["details"]["method"]) == (
        "completed",
        "receipt",
    )
    assert _run_statuses(emitter) == ["failed"]


def test_a_failed_uk_run_keeps_the_stage_it_failed_in(tmp_path, monkeypatch):
    """The check's report must not end the build's stage or take its place."""
    from microcosm.build.uk_runtime import rowwise_staging

    bundle, emitter, client = _remote_uk_run(tmp_path, "uk-final-stage")
    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", emitter)
    emitter.transition_stage("calibration", message="Solving.")

    rowwise_staging.fail_staging_run_bundle(bundle, RuntimeError("solver exploded"))

    (failure,) = [event for event in emitter.events if event["event_type"] == "run"]
    assert failure["details"]["failed_during"] == "calibration"
    assert [
        event["status"]
        for event in emitter.events
        if event["stage_id"] == "calibration"
    ] == ["started", "failed"]


def test_an_interrupt_during_the_check_still_records_the_failure(tmp_path, monkeypatch):
    from microcosm.build.uk_runtime import rowwise_staging
    from test_support.microcosm_build.emitter import FakeEmitterClient

    class InterruptedReadBack(FakeEmitterClient):
        def read_back_run_files(self, repository, run_id, *, wait_seconds=30.0):
            raise KeyboardInterrupt

    bundle, emitter, client = _remote_uk_run(
        tmp_path, "uk-final-interrupted", client=InterruptedReadBack()
    )
    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", emitter)

    try:
        rowwise_staging.fail_staging_run_bundle(bundle, RuntimeError("solver exploded"))
    except KeyboardInterrupt:
        pytest.fail("the interrupt escaped the build's close-out")

    assert _run_statuses(emitter) == ["failed"]
    (report,) = _final_commit_events(emitter)
    assert report["details"]["reason"] == "interrupted"


def test_a_blocked_run_confirms_its_final_commit_before_its_outcome(tmp_path):
    from microcosm.build.run_outcome import GateBlock
    from microcosm.build.uk_runtime import rowwise_staging

    bundle, emitter, client = _remote_uk_run(tmp_path, "uk-final-blocked")

    rowwise_staging.close_run_blocked(
        bundle,
        emitter,
        GateBlock.of(
            "local.end",
            ["uk_local_target_fit"],
            gate_statuses={"uk_local_target_fit": "failed"},
        ),
    )

    assert client.read_back_waits == [120.0]
    assert _final_commit_statuses(emitter) == ["completed"]
    assert _run_statuses(emitter) == ["blocked"]


def test_an_interrupt_during_a_refusal_checks_by_receipt_only(tmp_path, monkeypatch):
    """A SIGTERM that lands while a refusal unwinds closes the run blocked, and
    its check must still fit the grace before SIGKILL."""
    from microcosm.build.gate_battery import GateBatteryBlockedError
    from microcosm.build.termination import BuildTerminatedError
    from microcosm.build.uk_runtime import rowwise_staging

    bundle, emitter, client = _remote_uk_run(tmp_path, "uk-final-refused")
    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", emitter)
    terminated = BuildTerminatedError()
    terminated.__context__ = GateBatteryBlockedError(
        "local.end",
        ["[uk_local_target_fit] missed"],
        tmp_path / "missing-report.json",
        blocking_gate_ids=["uk_local_target_fit"],
    )

    rowwise_staging.fail_staging_run_bundle(bundle, terminated)

    assert _run_statuses(emitter) == ["blocked"]
    assert "read_back_run_files" not in client.calls
    (report,) = _final_commit_events(emitter)
    assert report["details"]["method"] == "receipt"


def test_a_failure_whose_final_write_fails_is_not_reported_confirmed(
    tmp_path, monkeypatch
):
    """Nothing new reached the emitter, so the run's earlier hand-over must
    not pass for its final state."""
    from microcosm.build.uk_runtime import rowwise_staging

    bundle, emitter, client = _remote_uk_run(tmp_path, "uk-final-write-failed")
    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", emitter)

    def disk_full():
        raise OSError("No space left on device")

    monkeypatch.setattr(bundle, "_persist_bundle", disk_full)

    rowwise_staging.fail_staging_run_bundle(bundle, RuntimeError("solver exploded"))

    assert "read_back_run_files" not in client.calls
    assert [
        report["details"]["confirmed"] for report in _final_commit_events(emitter)
    ] == [False]
    assert _run_statuses(emitter) == ["failed"]


def test_a_finished_attempt_leaves_staging_to_the_driver(tmp_path, monkeypatch):
    """A finished national attempt stages no bundle of its own: the UK
    driver's stage step stages the verified release folder with its report
    (``tools/run_uk_cut.py``). The attempt still closes its staging run and
    writes the final staging delivery into its build record and manifest,
    which certification and the release assembler read."""

    from microcosm.build.logbook_adoption import AttemptState

    args = cli.parse_args(_national_argv(tmp_path))
    args._frs_vintage = "2024_25"
    output = tmp_path / "build-folder"
    paths = cli.output_paths(
        output, posture=cli.posture_of(args), vintage=args._frs_vintage
    )
    files = cli.build_files_directory(output, posture=cli.posture_of(args))
    for written in paths.values():
        written.parent.mkdir(parents=True, exist_ok=True)
    paths["build_record"].write_text("{}")
    paths["manifest"].write_text("{}")
    (files / "build.json").write_text("{}")
    closed = []
    monkeypatch.setattr(
        cli,
        "stage_dataset",
        lambda *args, **kwargs: pytest.fail("a finished attempt staged its bundle"),
    )
    monkeypatch.setattr(
        cli.national_role,
        "evaluate_against_reference",
        lambda *args, **kwargs: {"status": "skipped"},
    )
    monkeypatch.setattr(
        cli,
        "_close_staging",
        lambda args, telemetry, classified, record: closed.append(classified.outcome),
    )
    monkeypatch.setattr(
        cli, "record_candidate_attempt", lambda **kwargs: files / "logbook-spool"
    )
    state = AttemptState(
        build_id="uk-frs-calibration-attempt-20261127T000000Z-0123abcd",
        identity_digest="0" * 64,
        input_pins_digest="0" * 64,
        phases_reached=[],
        gate_verdicts={},
    )
    attempt = {
        "state": state,
        "started_at": "2026-11-27T00:00:00Z",
        "started_ts": 0.0,
        "code_pin": "a" * 40,
        "predecessor": None,
    }
    record = {
        "manifest": {"outputs": {}},
        "gate_report": {"gates": {}},
        "inputs": {"calibration_year": 2025},
        "reference": None,
    }

    cli._close_national_attempt(
        args, attempt, output=output, status=0, record=record, telemetry=None
    )

    assert closed == [cli.RunOutcome.COMPLETED]
    assert "published" in state.phases_reached
    assert not {
        "dataset_staged",
        "dataset_stage_failed",
        "dataset_stage_skipped",
    } & set(state.phases_reached)
    manifest = json.loads(paths["manifest"].read_text())
    build_record = json.loads(paths["build_record"].read_text())
    delivery = cli.staging_delivery(None)
    assert manifest["staging_delivery"] == delivery
    assert build_record["staging_delivery"] == delivery
    assert "staged_dataset" not in manifest
