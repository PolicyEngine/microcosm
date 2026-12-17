"""The UK rowwise command surface on the graph full-build driver (microcosm#823).

The dense role's synthetic end-to-end contract is pinned by
``test_uk_full_build_cli.py``; here are the release-role tables, the pure-CLI
refusals, the shared command helpers and the staged-dataset pre-flight, as
the retired rowwise tool pinned them, plus the tool's stub.
"""

# ruff: noqa: F403, F405
from microcosm.build.calibration_epoch_telemetry import CALIBRATION_MAX_EPOCH_ROWS
from microcosm.build.uk_runtime.local_doctrine import UK_LOCAL_TARGET_WEIGHT_RULES
from microcosm.build.uk_runtime.national_doctrine import (
    UK_NATIONAL_TARGET_WEIGHT_RULE_DECLARATIONS,
)
from test_support.microcosm_build.uk_full_build_cli import (
    early_support_check_calls,  # noqa: F401 - an autouse fixture
)
from test_support.microcosm_build.uk_rowwise_candidate import *


def test_rowwise_candidate_tool_is_a_stub_over_the_graph_driver() -> None:
    """Both release roles are served by the graph driver's ``main``."""

    spec = importlib.util.spec_from_file_location(
        "build_uk_rowwise_candidate",
        _TEST_PATHS.repository / "tools" / "build_uk_rowwise_candidate.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.main is _load_builder_module().main


def test_graph_driver_dry_run_prints_the_operation_inventory(
    monkeypatch, capsys, tmp_path
) -> None:
    """The graph driver's dry run plans the same request without solving.

    The tool's dry run (above) prints the fenced clone/matrix plan it computes
    in process; the graph driver prints the compiled operation inventory of
    the same request. Both refuse to write. A bound spine checkpoint stands
    in for the tool's sidecar-free households-only path, and the Ledger pins
    are the committed feed's because the graph refuses any other.
    """

    pytest.importorskip("tables")
    pytest.importorskip("h5py")
    from microcosm.build.uk_runtime import full_build_cli as cli
    from microcosm.build.uk_runtime import spine_build
    from microcosm.build.uk_runtime.chronicle_feed import load_uk_chronicle_feed
    from microcosm.build.uk_runtime.national_frame import load_uk_national_frame
    from test_support.microcosm_build.uk_calibration_run import _bound_checkpoint
    from test_support.microcosm_build.uk_full_build_cli import (
        geography_first_sidecar_fields,
    )

    input_h5 = tmp_path / "spine.h5"
    ladder_path = tmp_path / "ladder.npz"
    output_dir = tmp_path / "dry-run-output"
    _write_staging_h5(input_h5)
    _write_ladder(ladder_path)
    frame, _ = load_uk_national_frame(input_h5)
    sidecar_path, gates_path, sidecar = _bound_checkpoint(tmp_path, frame)
    # The dense line plans only on a geography-first spine (microcosm#931).
    sidecar.update(geography_first_sidecar_fields("frs_spine"))
    sidecar["sampling"] = {"fraction": 1.0, "seed": 578}
    sidecar_path.write_text(json.dumps(sidecar))
    monkeypatch.setattr(spine_build, "_rules_engine", lambda: object())
    monkeypatch.setattr(
        spine_build, "_rules_engine_provenance", lambda: {"version": "fixture"}
    )
    monkeypatch.setattr(
        cli, "run_graph", lambda *a, **k: pytest.fail("dry run executed graph")
    )
    feed = load_uk_chronicle_feed()
    argv = [
        "--release-role",
        "dense",
        "--input-h5",
        str(input_h5),
        "--input-sidecar",
        str(sidecar_path),
        "--input-spine-gates",
        str(gates_path),
        "--input-sha256",
        hashlib.sha256(input_h5.read_bytes()).hexdigest(),
        "--ladder",
        str(ladder_path),
        "--ladder-sha256",
        hashlib.sha256(ladder_path.read_bytes()).hexdigest(),
        "--ledger-facts",
        str(tmp_path / "ledger"),
        "--ledger-facts-sha256",
        feed.facts_sha256,
        "--ledger-manifest-sha256",
        feed.manifest_sha256,
        "--out",
        str(output_dir),
        "--seed",
        "7",
        "--dry-run",
        "--no-staging",
        # The staging stand-in has no WAS stage, so it lacks the area home
        # values' keyed point: the dense line plans it only without the
        # household land leaf (microcosm#1521).
        "--allow-no-household-land",
    ]
    assert cli.main(argv) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["default_scope"] == "all_geographies"
    # The spine's clone count, one for a spine without the clone index
    # (microcosm#931).
    assert plan["configuration"]["n_clones"] == 1
    assert plan["configuration"]["seed"] == 7
    assert plan["configuration"]["calibration"]["epochs"] == 2000
    assert plan["configuration"]["target_families"] is None
    assert {node["id"] for node in plan["nodes"]} >= {
        "uk.full.dense",
        "uk.full.target_selection",
        "uk.full.gates.calibrated",
    }
    assert not output_dir.exists()
    assert not (output_dir / "logbook-spool").exists()
    # A bound spine's K is fixed: candidate clone counts plan spine requests
    # only (microcosm#931), and --n-clones only asserts the spine's K.
    with pytest.raises(ValueError, match="--candidate-clone-counts with --input-h5"):
        cli.main([*argv, "--candidate-clone-counts", "1,2"])
    with pytest.raises(ValueError, match="differs from the bound spine's"):
        cli.main([*argv, "--n-clones", "2"])
    capsys.readouterr()
    # --households-only narrows the selection node to the census family.
    assert cli.main([*argv, "--households-only"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["configuration"]["target_families"] == [
        "census_households/constituency"
    ]
    # microcosm#1301: a sized request warm-started below the solver's default
    # floor plans its size nodes under the doctrine's L0 floor.
    sized = ["--dataset-households", "150000", "--selection-initial-lambda", "2.5e-8"]
    assert cli.main([*argv, *sized]) == 0
    plan = json.loads(capsys.readouterr().out)
    calibration = plan["configuration"]["calibration"]
    assert calibration["selection_initial_lambda"] == 2.5e-8
    assert calibration["selection_l0_search_floor"] == 1e-10
    assert any(node["id"].endswith(".size_search") for node in plan["nodes"])
    assert not output_dir.exists()


def test_candidate_clone_count_planning_is_dry_run_only(tmp_path) -> None:
    """Candidate clone counts plan spine requests, in a dry run only; a bound
    spine's K is fixed, so they are refused on one (microcosm#931)."""
    builder = _load_builder_module()
    request = tmp_path / "request.json"
    request.write_text(json.dumps(["--smoke"]))
    common = [
        "--release-role",
        "dense",
        "--ladder",
        str(tmp_path / "missing.npz"),
        "--out",
        str(tmp_path / "out"),
        "--candidate-clone-counts",
        "1,2,4",
        "--ladder-sha256",
        "0" * 64,
        "--ledger-facts",
        str(tmp_path / "ledger"),
        "--ledger-facts-sha256",
        "0" * 64,
        "--ledger-manifest-sha256",
        "0" * 64,
    ]
    with pytest.raises(ValueError, match="only with --dry-run"):
        builder.main(["--spine-request", str(request), *common])
    with pytest.raises(ValueError, match="--candidate-clone-counts with --input-h5"):
        builder.main(
            [
                "--input-h5",
                str(tmp_path / "missing.h5"),
                "--input-sha256",
                "0" * 64,
                *common,
            ]
        )


def test_national_outputs_follow_the_build_folder_layout(tmp_path) -> None:
    """The national role's ``--out`` is a build folder laid out as the US
    builder's: the build record at its top, the dataset in ``artifacts/`` and
    every other file in ``build/``. The dense role keeps one folder."""

    from microcosm.build.uk_runtime.rowwise_posture import (
        UK_ROWWISE_DENSE_POSTURE,
        UK_ROWWISE_NATIONAL_POSTURE,
    )

    folder = tmp_path / "build-folder"
    national = rowwise_cli.output_paths(
        folder, posture=UK_ROWWISE_NATIONAL_POSTURE, vintage="2024_25"
    )
    files = folder / "build"
    assert national == {
        "dataset": folder / "artifacts" / "microcosm_uk_2024_25.h5",
        "manifest": files / "rowwise_candidate_manifest.json",
        "calibration_diagnostics": files / "calibration_diagnostics.json",
        "build_record": folder / "build_record.json",
        "terminal_gates": files / "microcosm_uk_2024_25.terminal_gates.json",
        "national_registry": files / "national_target_registry.json",
        "contract_registry": files / "national_contract_registry.json",
        "score_receipt": files / "score_vs_reference.json",
    }
    dense = rowwise_cli.output_paths(
        folder, posture=UK_ROWWISE_DENSE_POSTURE, vintage="2024_25"
    )
    assert {path.parent for path in dense.values()} == {folder}


def test_candidate_publication_rolls_back_on_interrupt(
    monkeypatch,
    tmp_path,
) -> None:
    builder = _load_builder_module()
    staging_dir = tmp_path / "staging"
    output_dir = tmp_path / "candidate"
    staging_dir.mkdir()
    output_paths = rowwise_cli.output_paths(
        output_dir,
        posture=builder.UK_ROWWISE_DENSE_POSTURE,
        vintage="2024_25",
    )
    staged = {key: staging_dir / path.name for key, path in output_paths.items()}
    for path in staged.values():
        path.write_text("complete staged artifact\n")

    original_replace = Path.replace

    def interrupt_support(self, target):
        if Path(target) == output_paths["support"]:
            raise KeyboardInterrupt
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", interrupt_support)
    with pytest.raises(KeyboardInterrupt):
        rowwise_staging.publish_staged_files(staged, output_paths)

    assert not output_dir.exists()


def test_release_verdict_requires_an_exact_engine_population() -> None:
    builder = rowwise_cli
    releasable, posture = builder._release_verdict(
        sample_fraction=1.0, engine_blocks=1, release_blocking_gates_passed=True
    )
    assert releasable is True and all(posture.values())
    # A per-block engine resolution whose blocks are not shown to represent the
    # pool exactly never writes a releasable artifact, even with every
    # release-blocking gate passed on the full rung (#736 erratum).
    releasable, posture = builder._release_verdict(
        sample_fraction=1.0, engine_blocks=15, release_blocking_gates_passed=True
    )
    assert releasable is False
    assert posture == {
        "full_rung": True,
        "single_block_engine": False,
        "engine_population_exact": False,
        "release_blocking_gates_passed": True,
    }
    # The measures loop's record that every block is an identical copy scaled
    # to the pool makes the per-block resolution exact, and releasable.
    releasable, posture = builder._release_verdict(
        sample_fraction=1.0,
        engine_blocks=15,
        release_blocking_gates_passed=True,
        engine_population_exact=True,
    )
    assert releasable is True
    assert posture["single_block_engine"] is False
    assert posture["engine_population_exact"] is True
    assert (
        builder._release_verdict(
            sample_fraction=0.1, engine_blocks=1, release_blocking_gates_passed=True
        )[0]
        is False
    )


def test_gate_criticality_reads_fail_closed() -> None:
    builder = rowwise_cli
    assert builder._is_release_blocking({"criticality": "release_blocking"}) is True
    assert builder._is_release_blocking({"criticality": "diagnostic"}) is False
    # Missing or unknown criticality vetoes: schema drift on one entry cannot
    # drop a failed gate out of both the blocking list and all_gates_passed.
    assert builder._is_release_blocking({}) is True
    assert builder._is_release_blocking({"criticality": "advisory"}) is True
    blocking, diagnostic = builder._gate_failures_by_criticality(
        {
            "gates": {
                "uk_local_area_support": {
                    "status": "failed",
                    "failures": ["ESS 42.3 < 50"],
                },
                "uk_local_weight_ratio": {
                    "status": "failed",
                    "criticality": "diagnostic",
                    "failures": ["ratio 578 > 100"],
                },
                "uk_local_target_fit": {
                    "status": "passed",
                    "criticality": "diagnostic",
                },
            }
        }
    )
    assert blocking == ["[uk_local_area_support] ESS 42.3 < 50"]
    assert diagnostic == ["[uk_local_weight_ratio] ratio 578 > 100"]


def test_release_candidate_refuses_non_doctrine_solve_settings(tmp_path) -> None:
    builder = _load_builder_module()
    pin = "0" * 64
    base = [
        "--input-h5",
        str(tmp_path / "spine.h5"),
        "--release-role",
        "dense",
        "--input-sha256",
        pin,
        "--ladder",
        str(tmp_path / "ladder.npz"),
        "--ladder-sha256",
        pin,
        "--ledger-facts",
        str(tmp_path / "ledger"),
        "--ledger-facts-sha256",
        pin,
        "--ledger-manifest-sha256",
        pin,
        "--out",
        str(tmp_path / "out"),
        "--release-candidate",
    ]
    # The doctrine defaults are the release posture: nothing to refuse.
    args = builder._parse_args(base)
    builder._validate_cli_args(args)
    # The clone count is the spine's, read at preparation (microcosm#931);
    # the doctrine's stays in the recorded bounds.
    assert args.n_clones is None
    assert builder.UK_ROWWISE_DENSE_POSTURE.clone_count == 5
    assert args.epochs == builder.UK_ROWWISE_DENSE_POSTURE.epochs == 2000
    assert args.target_weight_rule == "nation_nested_loss_family_sized_sqrt_count"

    with pytest.raises(ValueError, match=r"--epochs != doctrine 2000"):
        builder._validate_cli_args(builder._parse_args([*base, "--epochs", "512"]))
    with pytest.raises(ValueError, match=r"--target-weight-rule"):
        builder._validate_cli_args(
            builder._parse_args([*base, "--target-weight-rule", "uniform"])
        )


def test_candidate_requires_pinned_ledger_inputs(tmp_path) -> None:
    builder = _load_builder_module()
    args = builder._parse_args(
        [
            "--input-h5",
            str(tmp_path / "spine.h5"),
            "--release-role",
            "dense",
            "--input-sha256",
            "0" * 64,
            "--ladder",
            str(tmp_path / "ladder.npz"),
            "--ladder-sha256",
            "0" * 64,
            "--out",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="mandatory"):
        builder._validate_cli_args(args)


def test_selection_seed_requires_a_dataset_size(tmp_path):
    builder = _load_builder_module()
    args = builder._parse_args(
        [
            "--input-h5",
            str(tmp_path / "spine.h5"),
            "--release-role",
            "dense",
            "--ladder",
            str(tmp_path / "ladder.npz"),
            "--out",
            str(tmp_path / "out"),
            "--selection-seed",
            "11",
        ]
    )
    with pytest.raises(ValueError, match="requires --dataset-households"):
        builder._validate_cli_args(args)


@pytest.mark.parametrize(
    ("argv_tail", "message"),
    [
        (["--selection-pi-hi", "0.95"], "requires --dataset-households"),
        (["--dataset-households", "10", "--selection-pi-hi", "0"], r"in \(0, 1\]"),
        (["--dataset-households", "10", "--selection-pi-hi", "1.5"], r"in \(0, 1\]"),
        (["--baseline-pi-floor", "0.01"], "requires --dataset-households"),
        (["--dataset-households", "10", "--baseline-pi-floor", "-0.1"], r"in \[0, 1\]"),
        (["--dataset-households", "10", "--baseline-pi-floor", "1.5"], r"in \[0, 1\]"),
    ],
)
def test_selection_pi_hi_is_candidate_only_and_bounded(tmp_path, argv_tail, message):
    builder = _load_builder_module()
    args = builder._parse_args(
        [
            "--input-h5",
            str(tmp_path / "spine.h5"),
            "--release-role",
            "dense",
            "--ladder",
            str(tmp_path / "ladder.npz"),
            "--out",
            str(tmp_path / "out"),
            *argv_tail,
        ]
    )
    with pytest.raises(ValueError, match=message):
        builder._validate_cli_args(args)


def test_dense_candidate_manifest_has_no_size_sidecars(tmp_path):
    builder = rowwise_cli
    paths = builder._output_paths(
        tmp_path, posture=builder.UK_ROWWISE_DENSE_POSTURE, vintage="2024_25"
    )
    assert paths["dataset"].name == "microcosm_uk_2024_25_local.h5"
    assert paths["dense_reference"].name == builder.DENSE_REFERENCE_DIAGNOSTICS_FILENAME
    assert paths["selection"].name == builder.DATASET_SIZE_SELECTION_FILENAME
    assert builder._SIZE_RUN_ONLY_OUTPUTS == {"dense_reference", "selection"}


_DOCTRINE_SIZE = "150000"


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        (["--dataset-households", "50000"], "dataset_households 50000"),
        # microcosm#1301: the amended doctrine refuses the old size.
        (
            ["--dataset-households", "100000"],
            "dataset_households 100000 != doctrine 150000",
        ),
        (
            ["--dataset-households", _DOCTRINE_SIZE, "--selection-pi-hi", "0.9"],
            "selection_pi_hi 0.9",
        ),
        (
            ["--dataset-households", _DOCTRINE_SIZE, "--refit-l2-lambda", "0"],
            "refit_l2_lambda",
        ),
        (
            ["--dataset-households", _DOCTRINE_SIZE, "--selection-seed", "7"],
            "selection_seed 7",
        ),
    ],
)
def test_a_sized_release_candidate_must_carry_the_size_doctrine(
    tmp_path, extra, needle
):
    builder = _load_builder_module()
    args = builder._parse_args(
        [
            "--input-h5",
            str(tmp_path / "spine.h5"),
            "--release-role",
            "dense",
            "--ladder",
            str(tmp_path / "ladder.npz"),
            "--out",
            str(tmp_path / "out"),
            *extra,
            "--release-candidate",
        ]
    )
    with pytest.raises(ValueError, match="local size doctrine") as refused:
        builder._validate_cli_args(args)
    assert needle in str(refused.value)


def test_the_doctrine_size_is_a_release_size_and_any_other_a_candidate(tmp_path):
    from microcosm.build.uk_runtime.local_doctrine import UK_LOCAL_DATASET_HOUSEHOLDS
    from microcosm.build.uk_runtime.rowwise_cli import size_doctrine_drift

    builder = _load_builder_module()

    def parsed(*extra):
        return builder._parse_args(
            [
                "--input-h5",
                str(tmp_path / "spine.h5"),
                "--release-role",
                "dense",
                "--ladder",
                str(tmp_path / "ladder.npz"),
                "--out",
                str(tmp_path / "out"),
                *extra,
            ]
        )

    assert str(UK_LOCAL_DATASET_HOUSEHOLDS) == _DOCTRINE_SIZE
    # The role fills the size doctrine, so the bare request carries it.
    assert size_doctrine_drift(parsed("--dataset-households", _DOCTRINE_SIZE)) == []
    assert size_doctrine_drift(parsed()) == []
    assert size_doctrine_drift(parsed("--dataset-households", "60000"))
    # A selection penalty or a resumed selection is not the doctrine's draw.
    with_selection_l2 = size_doctrine_drift(
        parsed(
            "--dataset-households",
            _DOCTRINE_SIZE,
            "--selection-l2-lambda",
            "0.5",
            "--selection-l2-anchor",
            "uniform",
            "--selection-l2-basis",
            "chi_square",
        )
    )
    assert any("selection L2 penalty" in item for item in with_selection_l2)
    resumed = parsed("--dataset-households", _DOCTRINE_SIZE)
    resumed.resume_size_checkpoint = tmp_path / "checkpoint"
    assert any(
        "resume_size_checkpoint" in item for item in size_doctrine_drift(resumed)
    )
    # Off the doctrine a sized build is still a candidate request: whatever
    # else the bare request lacks, the size doctrine is not what refuses it.
    try:
        builder._validate_cli_args(parsed("--dataset-households", "60000"))
    except ValueError as error:
        assert "size doctrine" not in str(error)


@pytest.mark.parametrize(
    ("argv_tail", "message"),
    [
        # microcosm#1301: refused at parse time, never clamped in the search.
        (
            ["--selection-initial-lambda", "2.5e-8"],
            "--selection-initial-lambda requires --dataset-households",
        ),
        (
            ["--dataset-households", "10", "--selection-initial-lambda", "1e-11"],
            "--selection-initial-lambda: .*outside the size search's L0 bracket",
        ),
        (
            ["--dataset-households", "10", "--selection-initial-lambda", "20"],
            "--selection-initial-lambda: .*outside the size search's L0 bracket",
        ),
        (
            ["--dataset-households", "10", "--selection-initial-lambda", "0"],
            "--selection-initial-lambda: initial_lambda must be",
        ),
    ],
)
def test_selection_initial_lambda_is_sized_and_inside_the_search_bracket(
    tmp_path, argv_tail, message
):
    builder = _load_builder_module()
    args = builder._parse_args(
        [
            "--input-h5",
            str(tmp_path / "spine.h5"),
            "--release-role",
            "dense",
            "--ladder",
            str(tmp_path / "ladder.npz"),
            "--out",
            str(tmp_path / "out"),
            *argv_tail,
        ]
    )
    with pytest.raises(ValueError, match=message):
        builder._validate_cli_args(args)


def test_the_release_warm_start_below_the_default_floor_is_admitted(tmp_path):
    """2.5e-8, the release builds' warm start, is below the solver's default
    floor but inside the size search's bracket, so the CLI admits it."""
    builder = _load_builder_module()
    args = builder._parse_args(
        _dense_argv(
            tmp_path,
            "--dataset-households",
            _DOCTRINE_SIZE,
            "--selection-initial-lambda",
            "2.5e-8",
        )
    )
    builder._validate_cli_args(args)
    assert args.selection_initial_lambda == 2.5e-8


def test_staging_epoch_stride_keeps_the_forwarded_rows_bounded():
    builder = rowwise_staging

    def stride(epochs, households):
        return builder._staging_epoch_every(
            SimpleNamespace(epochs=epochs, dataset_households=households)
        )

    assert stride(2, None) == 10 and stride(2, 300) == 10
    assert stride(2000, None) == 10
    # dense + ten probes + refit at 2,000 epochs: 24,000 epochs -> 2,400 rows
    # on the stride, plus each of the twelve solves' first epoch
    assert stride(2000, 55000) == 10
    assert stride(10000, 55000) == 50
    assert stride(100000, None) == 42
    for epochs, households in ((2000, 55000), (10000, 55000), (100000, None)):
        solves = 1 if households is None else 2 + rowwise_cli.BUDGET_ITERS
        assert (
            epochs * solves / stride(epochs, households) <= CALIBRATION_MAX_EPOCH_ROWS
        )


def test_uk_thinned_epochs_forward_each_solve_first_epoch():
    """A UK size run no longer than the stride keeps its solves apart.

    The dense solve, each budget-search probe and the refit all run
    ``--epochs`` and restart the epoch counter at 1. Forwarding each solve's
    first epoch beside its last makes the epoch fall at every boundary, which
    is how the calibration-diagnostics build monitor starts a new solver pass
    (microcosm#1292).
    """

    epochs = 5
    forwarded_rows: list[dict[str, object]] = []
    observer = rowwise_staging.thinned_epochs(
        forwarded_rows.append,
        every=rowwise_staging.staging_epoch_every(
            SimpleNamespace(epochs=epochs, dataset_households=55000)
        ),
    )
    # The dense solve's reports carry no phase; probe epochs are flagged.
    solve_contexts = [
        {},
        {"phase": "size_search", "budget_search": True},
        {"phase": "size_search", "budget_search": True},
        {"phase": "size_refit"},
    ]

    for solve_context in solve_contexts:
        for epoch in range(1, epochs + 1):
            observer(
                {
                    **solve_context,
                    "kind": "calibration_epoch",
                    "epoch": epoch,
                    "epochs": epochs,
                    "loss": 1.0 / epoch,
                }
            )

    assert [(row.get("phase"), row["epoch"]) for row in forwarded_rows] == [
        (solve_context.get("phase"), epoch)
        for solve_context in solve_contexts
        for epoch in (1, epochs)
    ]
    # The staging contract records the probe flag as 1 or null.
    assert [row.get("budget_search") for row in forwarded_rows] == [
        None,
        None,
        1,
        1,
        1,
        1,
        None,
        None,
    ]


def test_remote_dataset_staging_is_refused_up_front_without_credential_or_repo(
    monkeypatch, tmp_path, capsys
):
    """The build's emitter checks the credential and the repository before
    the spine is read, so a stage it could not complete costs nothing."""
    from test_support.microcosm_build.telemetry import configure_fake_emitter

    builder = _load_builder_module()
    input_h5, ladder_path, flags = _staging_run_setup(
        builder, monkeypatch, tmp_path, remote=True
    )
    out = tmp_path / "refused"

    def access(**answer):
        return {
            "status": "checked",
            "credential": "present",
            "reachable": True,
            "can_write": True,
            "error_type": None,
            **answer,
        }

    # The emitter uploads the bundle: a build whose emitter cannot take it
    # (none installed, or one without the Hugging Face module) is refused.
    configure_fake_emitter(monkeypatch, modules={"telemetry", "orrery"})
    with pytest.raises(ValueError, match="emitter"):
        builder.main(_build_args(input_h5, ladder_path, flags, out))
    assert not out.exists()

    configure_fake_emitter(
        monkeypatch,
        write_access=access(credential="missing", reachable=None, can_write=None),
    )
    with pytest.raises(ValueError, match="write credential"):
        builder.main(_build_args(input_h5, ladder_path, flags, out))
    assert not out.exists()

    configure_fake_emitter(
        monkeypatch,
        write_access=access(reachable=False, can_write=None, error_type="HTTPError"),
    )
    with pytest.raises(ValueError, match=r"cannot reach .*\(HTTPError\)"):
        builder.main(_build_args(input_h5, ladder_path, flags, out))
    assert not out.exists()

    # A read token, or a fine-grained token scoped elsewhere, sees the private
    # repository but cannot upload: refused before the spine is read, not
    # after the solve (the Hub answers 403).
    configure_fake_emitter(monkeypatch, write_access=access(can_write=False))
    with pytest.raises(ValueError, match="read-only") as info:
        builder.main(_build_args(input_h5, ladder_path, flags, out))
    assert "repo.write" in str(info.value)
    assert not out.exists()

    # A credential that can write, or whose scope the Hub does not describe,
    # passes the pre-flight; the synthetic spine carries no bound checkpoint
    # sidecar, so the graph driver refuses later, on its inputs, never on the
    # credential.
    for answer, warned in ((access(), False), (access(can_write=None), True)):
        configure_fake_emitter(monkeypatch, write_access=answer)
        status = builder.main(
            _build_args(input_h5, ladder_path, flags, tmp_path / f"passes-{warned}")
        )
        assert status == 1
        err = capsys.readouterr().err
        assert "sidecar absent" in err
        assert ("write scope could not be read" in err) is warned

    # Argument refusals cost nothing and come first: a missing credential is
    # never the reported reason when the arguments are wrong.
    configure_fake_emitter(
        monkeypatch,
        write_access=access(credential="missing", reachable=None, can_write=None),
    )
    with pytest.raises(ValueError, match="--candidate-clone-counts with --input-h5"):
        builder.main(
            _build_args(
                input_h5, ladder_path, flags, out, "--candidate-clone-counts", "2,3"
            )
        )
    assert not out.exists()


def test_release_role_is_required(tmp_path) -> None:
    builder = _load_builder_module()
    argv = _dense_argv(tmp_path)
    argv.remove("--release-role")
    argv.remove("dense")
    with pytest.raises(SystemExit):
        builder._parse_args(argv)
    with pytest.raises(SystemExit):
        builder._parse_args([*argv, "--release-role", "local"])


def test_release_role_supplies_the_solve_defaults(tmp_path) -> None:
    builder = _load_builder_module()
    dense = builder._parse_args(_dense_argv(tmp_path))
    posture = builder.UK_ROWWISE_DENSE_POSTURE
    assert (dense.seed, dense.epochs, dense.learning_rate) == (
        posture.seed,
        posture.epochs,
        posture.learning_rate,
    )
    # The dense line's clone count is its spine's (microcosm#931).
    assert dense.n_clones is None
    assert dense.target_weight_rule == "nation_nested_loss_family_sized_sqrt_count"
    assert not hasattr(dense, "staging_upload_interval_seconds")
    assert dense._explicit_arguments == frozenset()
    builder._validate_cli_args(dense)

    national = builder._parse_args(_role_argv(tmp_path, "national"))
    posture = builder.uk_rowwise_posture("national")
    assert national._posture is posture
    assert national.n_clones is None
    assert (national.seed, national.epochs, national.learning_rate) == (0, 1500, 0.02)
    assert national.target_weight_rule == "loss_family_sized"
    builder._validate_cli_args(national)
    explicit = builder._parse_args(_role_argv(tmp_path, "national", "--epochs", "5"))
    assert explicit.epochs == 5
    assert explicit._explicit_arguments == frozenset({"epochs"})
    # The doctrine's own seed may be spelled out; only another seed is refused.
    builder._validate_cli_args(
        builder._parse_args(_role_argv(tmp_path, "national", "--seed", "0"))
    )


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
        *(
            (["--target-weight-rule", rule], f"--target-weight-rule {rule}")
            for rule in _NATIONAL_ONLY_RULES
        ),
    ],
)
def test_dense_role_refusal_table(tmp_path, extra, needle) -> None:
    builder = _load_builder_module()
    args = builder._parse_args(_dense_argv(tmp_path, *extra))
    with pytest.raises(ValueError, match="--release-role dense refuses") as excinfo:
        builder._validate_cli_args(args)
    assert needle in str(excinfo.value)


def test_dense_role_requires_the_ladder(tmp_path) -> None:
    builder = _load_builder_module()
    argv = _role_argv(tmp_path, "dense", "--ladder-sha256", "3" * 64)
    with pytest.raises(ValueError, match="requires --ladder"):
        builder._validate_cli_args(builder._parse_args(argv))


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        (["--ladder", "ladder.npz"], "--ladder"),
        (["--ladder-sha256", "3" * 64], "--ladder-sha256"),
        (["--source-year", "2023"], "--source-year"),
        (["--n-clones", "15"], "--n-clones"),
        (["--candidate-clone-counts", "2,4", "--dry-run"], "--candidate-clone-counts"),
        (["--engine-blocks", "2"], "--engine-blocks"),
        (["--households-only"], "--households-only"),
        (["--rotated-holdout"], "--rotated-holdout"),
        (["--dataset-households", "10"], "--dataset-households"),
        (["--selection-seed", "3"], "--selection-seed"),
        (["--selection-initial-lambda", "2.5e-8"], "--selection-initial-lambda"),
        (["--selection-pi-hi", "0.5"], "--selection-pi-hi"),
        (["--baseline-pi-floor", "0.1"], "--baseline-pi-floor"),
        (["--no-size-checkpoint"], "--no-size-checkpoint"),
        (["--resume-size-checkpoint", "dir"], "--resume-size-checkpoint"),
        (["--sample-fraction", "0.1"], "--sample-fraction"),
        (["--sample-seed", "9"], "--sample-seed"),
        (["--seed", "7"], "--seed != doctrine 0"),
        (["--target-weight-rule", "grain_equal"], "--target-weight-rule grain_equal"),
    ],
)
def test_national_role_refusal_table(tmp_path, extra, needle) -> None:
    builder = _load_builder_module()
    args = builder._parse_args(_role_argv(tmp_path, "national", *extra))
    with pytest.raises(ValueError, match="--release-role national refuses") as excinfo:
        builder._validate_cli_args(args)
    assert needle in str(excinfo.value)


def test_the_rotated_holdout_is_an_opt_in_on_the_dense_line(tmp_path) -> None:
    """microcosm#1301: dense skips the holdout unless --rotated-holdout asks;
    the national line has no holdout and keeps recording false."""
    builder = _load_builder_module()
    dense = builder._parse_args(_dense_argv(tmp_path))
    assert dense.skip_holdout is True
    rotated = builder._parse_args(_dense_argv(tmp_path, "--rotated-holdout"))
    assert rotated.skip_holdout is False
    builder._validate_cli_args(rotated)
    national = builder._parse_args(_role_argv(tmp_path, "national"))
    assert national.skip_holdout is False
    # The old spelling is gone, not aliased: a launcher that still passes it
    # fails at parse.
    with pytest.raises(SystemExit):
        builder._parse_args(_dense_argv(tmp_path, "--skip-holdout"))


def test_national_role_refuses_release_candidate_with_the_seam_reason(tmp_path):
    builder = _load_builder_module()
    args = builder._parse_args(_role_argv(tmp_path, "national", "--release-candidate"))
    with pytest.raises(ValueError, match="cannot claim shippability"):
        builder._validate_cli_args(args)
