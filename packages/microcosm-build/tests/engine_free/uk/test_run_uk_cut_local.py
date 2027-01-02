"""``run_uk_cut.py local``: the UK local-area build from its inputs to upload.

Every tool the command runs is replaced by :class:`FakeLocal` on the
``Runner.execute`` seam, which writes what each tool writes; the reference
comes from the stand-in Hub. Nothing here builds anything.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import pytest

from tools import draft_uk_dense_signoff as drafter
from tools import run_uk_cut as cut

LABEL = "test"
COMMIT = "a" * 40
LATER_COMMIT = "b" * 40
REFERENCE_BUILD = "uk-local-candidate-f100-s42-20261201T000000Z-0123abcd"
#: Each fake build's attempt ID and Logbook row digest, by build number.
ATTEMPT = {
    1: "uk-local-candidate-f100-s42-20261227T000000Z-aaaa1111",
    2: "uk-local-candidate-f100-s42-20261228T000000Z-bbbb2222",
}
ROW = {1: "1" * 64, 2: "2" * 64}
#: The verification time the fake verification records, as the run ID shows it.
VERIFIED_AT = "20261228T120000Z"
REVIEW_DATE = "2026-12-27"
GATE_CLOCK = "2026-12-28"
STEM = cut.LOCAL_CANDIDATE_NAME
PARTS = ("calibration", "national", "local", "local_diagnostic")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _option(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _build_number(folder: Path) -> int:
    return int(folder.name.rsplit("-", 1)[-1])


class FakeLocal:
    """Stands in for every tool ``local`` runs: writes what each one writes.

    ``blocking`` holds each build's blocking check failures, by build number;
    a build in ``no_report`` stops before its full gate report, as one
    refused at ``national.preflight`` does, and one in ``killed`` is stopped
    from outside before it writes its Logbook row. ``build_verdict`` is the
    build group's verdict the fake verification reports, and ``current``
    whether the fake upload made the build current. With
    ``collector_accepts`` false, the collector has no record of a build the
    upload made current, so an upload with ``--require-collector-record``
    exits 3, as the publisher does. ``upload_exits`` gives the codes the
    first uploads exit with after they list the build, as a publisher whose
    check after the hand-over failed exits 1. With ``lists_uploads`` false,
    an upload exits as it otherwise would but ``releases.json`` doesn't
    list the build.

    The fake verification records the modes ``--checks`` names in its
    report's groups, and a skipped promotion group fails, as
    ``microcosm-verify-release-build`` reports it. Each report it writes
    carries its own count, so it differs from the last, as a real report's
    ``verified_at`` makes it differ. The fake upload makes a build current
    only when the report it uploaded passed, as the publisher does.
    """

    def __init__(
        self,
        paths: cut.CutPaths,
        *,
        blocking: dict[int, list[str]] | None = None,
        no_report: tuple[int, ...] = (),
        killed: tuple[int, ...] = (),
        build_verdict: str = "passed",
        current: bool = True,
        collector_accepts: bool = True,
        upload_exits: tuple[int, ...] = (),
        lists_uploads: bool = True,
    ) -> None:
        self.paths = paths
        self.blocking = blocking or {}
        self.no_report = set(no_report)
        self.killed = set(killed)
        self.build_verdict = build_verdict
        self.current = current
        self.collector_accepts = collector_accepts
        self.upload_exits = list(upload_exits)
        self.lists_uploads = lists_uploads
        self.calls: list[str] = []
        self.argv: dict[str, list[str]] = {}
        #: The run IDs the fake staging staged, and the builds it uploaded.
        self.staged: set[str] = set()
        self.published: list[str] = []
        #: The verdict of the report each build was uploaded with.
        self.uploaded_verdicts: dict[str, str] = {}
        #: How many reports the fake verification has written.
        self.verifications = 0

    def __call__(
        self, argv: list[str], cwd: Path, log_path: Path, env: dict[str, str]
    ) -> int:
        tool = argv[2] if argv[1] == "-m" else Path(argv[1]).name
        if tool == "build_uk_full.py":
            step = f"local-build-{_build_number(Path(_option(argv, '--out')))}"
        elif tool == "preflight_uk_local_release_candidate.py":
            step = (
                "local-env-preflight"
                if "--env" in argv
                else "local-candidate-preflight"
            )
        else:
            step = {
                "build_uk_oa_ladder_artifact.py": "ladder",
                "build_uk_frs_spine.py": "dense-spine",
                "draft_uk_dense_signoff.py": "local-signoff-verify",
                "assemble_uk_dense_release_dir.py": "local-assembly",
                "microcosm.build.build_verification": "verify",
                "microcosm.build.build_folder_staging": "stage",
                "microcosm.build.release_publication": "upload",
            }[tool]
        self.calls.append(step)
        self.argv[step] = argv
        if step.startswith("local-build-"):
            return self.local_build(argv)
        return getattr(self, step.replace("-", "_"))(argv, log_path)

    def ladder(self, argv, log_path) -> int:
        out = Path(_option(argv, "--out"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"ladder")
        out.with_suffix(".summary.json").write_text(
            json.dumps({"output_sha256": _sha(b"ladder")})
        )
        return 0

    def dense_spine(self, argv, log_path) -> int:
        h5 = Path(_option(argv, "--spine-h5"))
        h5.write_bytes(b"dense spine")
        h5.with_name(h5.name + ".sha256").write_text(
            f"{_sha(b'dense spine')}  {h5.name}\n"
        )
        h5.with_suffix(".build.json").write_text("{}")
        h5.with_suffix(".spine_gates.json").write_text("{}")
        h5.with_suffix(".spine.check_results.json").write_text(
            json.dumps(
                {"parts": [{"part": "spine", "finished": True, "stopped_at": None}]}
            )
        )
        return 0

    def local_env_preflight(self, argv, log_path) -> int:
        return 0

    def local_build(self, argv) -> int:
        out = Path(_option(argv, "--out"))
        number = _build_number(out)
        # The command never builds into a stopped attempt's folder.
        assert not out.exists() or not any(out.iterdir()), out
        out.mkdir(parents=True, exist_ok=True)
        if number in self.killed:
            (out / "failure.json").write_text("{}")
            return 137
        (out / "build.json").write_text("{}")
        spool = out / "logbook-spool"
        spool.mkdir()
        (spool / f"{ROW[number]}.json").write_text(
            json.dumps({"row_digest": ROW[number], "build_id": ATTEMPT[number]})
        )
        if number in self.no_report:
            return 1
        blocking = list(self.blocking.get(number, ()))
        (out / cut.LOCAL_GATE_REPORT_NAME).write_text(
            json.dumps(
                {
                    "enforcement": {
                        "enforced_blocking": blocking,
                        "unenforced_release_failures": [],
                    }
                }
            )
        )
        dataset = out / f"{STEM}.h5"
        dataset.write_bytes(f"local build {number}".encode())
        for part in PARTS:
            (out / f"{STEM}.{part}.check_results.json").write_text("{}")
        (out / "rowwise_candidate_manifest.json").write_text(
            json.dumps(
                {
                    "outputs": {
                        "dataset": {
                            "path": str(dataset),
                            "sha256": _sha(dataset.read_bytes()),
                        }
                    }
                }
            )
        )
        return 1 if blocking else 0

    def local_signoff_verify(self, argv, log_path) -> int:
        out = Path(_option(argv, "--out"))
        out.mkdir(parents=True, exist_ok=True)
        (out / "signoff_verify.json").write_text(
            json.dumps({"ok": True, "build_2": {"run_dir": _option(argv, "--verify")}})
        )
        return 0

    def local_candidate_preflight(self, argv, log_path) -> int:
        candidate = Path(_option(argv, "--candidate-dir"))
        (candidate / "local_release.check_results.json").write_text("{}")
        return 0

    def local_assembly(self, argv, log_path) -> int:
        candidate = Path(_option(argv, "--candidate-dir"))
        release_dir = Path(_option(argv, "--out-dir")) / cut.LOCAL_RELEASE_ID
        release_dir.mkdir(parents=True)
        (release_dir / "release_manifest.json").write_text("{}")
        log_path.write_text(
            "assembling...\n"
            + json.dumps(
                {
                    "release_id": cut.LOCAL_RELEASE_ID,
                    "release": cut.LOCAL_RELEASE_ID,
                    "build": ATTEMPT[_build_number(candidate)],
                    "release_dir": str(release_dir),
                    "dataset": {
                        "path": str(candidate / "microcosm_uk_2024_25_dense.h5"),
                        "sha256": "f" * 64,
                    },
                    "warnings": [],
                },
                indent=2,
            )
        )
        return 0

    def _build_in(self, release_dir: Path) -> str:
        summary = json.loads(self.paths.local_assembly_summary.read_text())
        assert Path(summary["release_dir"]) == release_dir
        return summary["build"]

    def verify(self, argv, log_path) -> int:
        """What ``microcosm-verify-release-build`` writes: the report in the
        release folder, listed in its release manifest; exit 1 when it fails."""

        from microcosm.build.build_verification import parse_check_group_modes

        release_dir = Path(argv[3])
        build = self._build_in(release_dir)
        checks = argv[argv.index("--checks") + 1 :] if "--checks" in argv else []
        modes = parse_check_group_modes(checks)
        promotion_verdict = "failed" if modes.promotion == "skip" else "passed"
        passed = self.build_verdict == "passed" and promotion_verdict == "passed"
        self.verifications += 1
        report = json.dumps(
            {
                "release": cut.LOCAL_RELEASE_ID,
                "build": build,
                "verified_at": "2026-12-28T12:00:00Z",
                "fixture_verification": self.verifications,
                "verdict": "passed" if passed else "failed",
                "release_candidate": True,
                "groups": {
                    "build": {
                        "mode": modes.build or "enforce",
                        "verdict": self.build_verdict,
                    },
                    "promotion": {
                        "mode": modes.promotion,
                        "verdict": promotion_verdict,
                    },
                },
            }
        )
        (release_dir / "verification_report.json").write_text(report)
        (release_dir / "release_manifest.json").write_text(
            json.dumps(
                {
                    "release": cut.LOCAL_RELEASE_ID,
                    "build": build,
                    "artifacts": {
                        "verification_report": {
                            "role": "verification_report",
                            "path": "verification_report.json",
                            "sha256": _sha(report.encode()),
                            "repo_id": cut.PUBLISH_REPO,
                        }
                    },
                }
            )
        )
        return 0 if passed else 1

    def stage(self, argv, log_path) -> int:
        self.staged.add(f"{self._build_in(Path(argv[3]))}-v{VERIFIED_AT}")
        return 0

    def upload(self, argv, log_path) -> int:
        release_dir = Path(argv[3])
        build = self._build_in(release_dir)
        if self.lists_uploads and build not in self.published:
            self.published.append(build)
        report = json.loads((release_dir / "verification_report.json").read_text())
        self.uploaded_verdicts[build] = report["verdict"]
        if self.upload_exits:
            return self.upload_exits.pop(0)
        if (
            "--require-collector-record" in argv
            and self.current
            and not self.collector_accepts
        ):
            return 3
        return 0


def _stub_evidence(reference, h5_path, output_dir):
    from test_support.microcosm_build.uk_cut_reference import stub_reference_evidence

    return stub_reference_evidence(reference, h5_path, output_dir)


def _dense_reference_hub(tmp_path):
    """The stand-in Hub, whose UK local-area release's current build is
    :data:`REFERENCE_BUILD`."""

    from test_support.microcosm_build.uk_cut_reference import (
        UK_DENSE_RELEASE,
        UKReferenceHub,
    )

    hub = UKReferenceHub(tmp_path / "hub-root")
    hub.publish(UK_DENSE_RELEASE, REFERENCE_BUILD, dataset=b"current local build")
    return hub


def _paths(tmp_path: Path, commit: str = COMMIT) -> cut.CutPaths:
    return cut.CutPaths(tmp_path / "work", LABEL, commit)


@pytest.fixture
def local_run(tmp_path, monkeypatch, capsys):
    """Run ``local`` on the fake tools: ``local_run(*options, fake=...)``
    returns the exit code and what the command printed.

    The preflight passes; the staging and upload done-checks read the fake's
    own record of what it staged and uploaded, and the upload makes the build
    current when the report it uploaded passed, unless the fake says
    otherwise.
    """

    from microcosm.build import build_folder_staging

    hub = _dense_reference_hub(tmp_path)
    sources = {source.key: source for source in cut.load_input_sources()}
    fakes: list[FakeLocal] = []
    monkeypatch.setattr(cut, "local_preflight", lambda args, paths: [])

    def staged_report_state(folder, *, run_id, repository=None):
        return "same_report" if run_id in fakes[-1].staged else "absent"

    def release_upload_state(build, *, release, hub_download=None):
        assert release == cut.LOCAL_RELEASE_ID
        fake = fakes[-1]
        uploaded = build in fake.published
        passed = fake.uploaded_verdicts.get(build) == "passed"
        return uploaded, uploaded and fake.current and passed

    monkeypatch.setattr(
        build_folder_staging, "staged_report_state", staged_report_state
    )
    monkeypatch.setattr(cut, "release_upload_state", release_upload_state)

    def run(
        *options,
        fake: FakeLocal,
        paths: cut.CutPaths | None = None,
        head: str | None = None,
    ):
        fakes.append(fake)
        paths = fake.paths if paths is None else paths
        args = cut._parse(
            [
                "local",
                "--label",
                LABEL,
                "--work-dir",
                str(paths.work_dir),
                *options,
            ]
        )
        runner = cut.Runner(
            paths=paths,
            sources=sources,
            python="py",
            execute=fake,
            log=lambda _: None,
        )
        capsys.readouterr()
        code = cut.local_command(
            args,
            paths,
            sources,
            runner=runner,
            hub_download=hub,
            write_evidence=_stub_evidence,
            head=head,
        )
        captured = capsys.readouterr()
        return code, captured.out + captured.err

    run.hub = hub
    return run


def _write_signoff_receipt(
    paths: cut.CutPaths,
    *,
    registers: dict | None = None,
    signable: bool = True,
    full_gate_report: str | None = None,
) -> Path:
    """A draft receipt in the run folder's sign-off folder, as the drafter
    writes it from build 1."""

    report = paths.local_build(1) / cut.LOCAL_GATE_REPORT_NAME
    receipt = paths.local_signoff / "signoff_draft.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(
        json.dumps(
            {
                "schema": "microcosm.uk.dense-signoff-draft.v1",
                "build_1": {
                    "run_dir": str(paths.local_build(1)),
                    "attempt_id": ATTEMPT[1],
                    "sha256": {
                        "full_gate_report": full_gate_report
                        or _sha(report.read_bytes())
                    },
                },
                "window": {"gate_clock": GATE_CLOCK},
                "gate_clock_range": [REVIEW_DATE, None],
                "signable": signable,
                "registers": registers or {},
            }
        )
    )
    return receipt


def _committed_key(gate_id: str) -> str:
    """An entry this checkout's register for ``gate_id`` holds."""

    spec = next(spec for spec in drafter.REGISTERS if spec.gate_id == gate_id)
    return next(
        iter(json.loads((drafter.REPO_ROOT / spec.path).read_text())[spec.block])
    )


def _empty_register() -> dict:
    return {"add": [], "renew": [], "remove": [], "rescope": []}


# --------------------------------------------------------------------------- #
# Every step, in order, each once                                              #
# --------------------------------------------------------------------------- #

WITHOUT_A_SIGNOFF = [
    "ladder",
    "dense-spine",
    "local-env-preflight",
    "local-build-1",
    "local-candidate-preflight",
    "local-assembly",
    "verify",
    "stage",
    "upload",
]


def test_local_runs_every_step_in_order_without_a_signoff(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths)

    code, printed = local_run("--review-date", REVIEW_DATE, fake=fake)

    assert code == 0, printed
    assert fake.calls == WITHOUT_A_SIGNOFF
    # The reference is the UK local-area release's current build, kept in
    # the run folder.
    assert cut.reference_done(paths, release=cut.LOCAL_RELEASE_ID)[0]
    build_1 = fake.argv["local-build-1"]
    assert build_1[:2] == ["py", str(cut.REPO_ROOT / "tools/build_uk_full.py")]
    assert _option(build_1, "--release-role") == "dense"
    assert "--release-candidate" in build_1
    assert _option(build_1, "--input-h5") == str(paths.dense_spine_h5)
    assert _option(build_1, "--input-sha256") == _sha(b"dense spine")
    assert _option(build_1, "--ladder") == str(paths.ladder)
    assert _option(build_1, "--ladder-sha256") == _sha(b"ladder")
    assert _option(build_1, "--seed") == "42"
    assert _option(build_1, "--input-mass-reference") == str(
        paths.local_reference_dir / "input_mass_reference.json"
    )
    assert _option(build_1, "--reference-surface") == str(
        paths.local_reference_dir / "reference_surface.json"
    )
    assert _option(build_1, "--review-date") == REVIEW_DATE
    assert _option(build_1, "--graph-store") == str(paths.local_graph_store)
    assert _option(build_1, "--out") == str(paths.local_build(1))
    for flag in (
        "--spine-support-ew",
        "--spine-support-scotland",
        "--spine-support-ni",
    ):
        assert Path(_option(build_1, flag)).parent == (
            paths.inputs / cut.CONDITIONED_SUPPORTS_DIRECTORY
        )
    for flag in ("--gate-review-date", "--require-solve-reuse"):
        assert flag not in build_1
    ladder = fake.argv["ladder"]
    assert _option(ladder, "--out") == str(paths.ladder)
    assert _option(ladder, "--cache-dir") == str(
        paths.work_dir / "cache" / "uk-geography"
    )
    environment = fake.argv["local-env-preflight"]
    assert _option(environment, "--pins") == str(paths.local_pins)
    pins = dict(token.split("=", 1) for token in paths.local_pins.read_text().split())
    assert pins["spine"] == _sha(b"dense spine")
    assert pins["ladder"] == _sha(b"ladder")
    assert _option(fake.argv["local-candidate-preflight"], "--candidate-dir") == str(
        paths.local_build(1)
    )
    assembly = fake.argv["local-assembly"]
    assert _option(assembly, "--candidate-dir") == str(paths.local_build(1))
    assert _option(assembly, "--spine-h5") == str(paths.dense_spine_h5)
    assert _option(assembly, "--out-dir") == str(paths.cut / "releases")
    state = json.loads(paths.state.read_text())["steps"]["local-build-1"]
    assert state["commit"] == COMMIT
    assert state["review_date"] == REVIEW_DATE


def test_each_step_is_skipped_when_done(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths)
    assert local_run(fake=fake)[0] == 0
    fake.calls.clear()

    code, printed = local_run(fake=fake)

    assert code == 0, printed
    assert fake.calls == []


def test_local_ends_in_verify_stage_and_upload(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths)

    code, printed = local_run(fake=fake)

    assert code == 0, printed
    release_dir = paths.local_release_dir
    final = paths.local_build(1)
    verify = fake.argv["verify"]
    assert verify[:4] == [
        "py",
        "-m",
        "microcosm.build.build_verification",
        str(release_dir),
    ]
    assert _option(verify, "--artifact-root") == str(final)
    parts = [
        Path(verify[index + 1])
        for index, flag in enumerate(verify)
        if flag == "--part-results"
    ]
    assert parts == [
        *(final / f"{STEM}.{part}.check_results.json" for part in PARTS),
        final / "local_release.check_results.json",
        paths.dense_spine_h5.with_suffix(".spine.check_results.json"),
    ]
    stage = fake.argv["stage"]
    assert stage[:4] == [
        "py",
        "-m",
        "microcosm.build.build_folder_staging",
        str(release_dir),
    ]
    assert _option(stage, "--artifact-root") == str(final)
    upload = fake.argv["upload"]
    assert upload[:4] == ["py", "-m", cut.PUBLISHER_MODULE, str(release_dir)]
    assert _option(upload, "--repo-id") == cut.PUBLISH_REPO
    assert _option(upload, "--artifact-root") == str(final)
    assert "--make-current" not in upload and "--promote" not in upload
    assert "--require-collector-record" not in upload
    assert fake.published == [ATTEMPT[1]]


def test_a_current_build_the_collector_has_no_record_of_stops_the_run(
    tmp_path, local_run
):
    """With --require-collector-record, as the national command takes it: the
    upload made the build current, but the collector has no record of it,
    which a run on Modal can't send again once its container is gone."""

    paths = _paths(tmp_path)
    fake = FakeLocal(paths, collector_accepts=False)

    with pytest.raises(cut.CutError) as stopped:
        local_run("--require-collector-record", fake=fake)

    assert "--require-collector-record" in fake.argv["upload"]
    assert fake.published == [ATTEMPT[1]]
    message = str(stopped.value)
    assert "collector hasn't accepted" in message
    assert (
        f"microcosm-promote-release-build {cut.PUBLISH_REPO} "
        f"{cut.LOCAL_RELEASE_ID} {ATTEMPT[1]}"
    ) in message
    # A resumed run reads how the upload ended, and stops again.
    fake.calls.clear()
    with pytest.raises(cut.CutError, match="collector hasn't accepted"):
        local_run("--require-collector-record", fake=fake)
    assert fake.calls == []


def test_a_listed_build_whose_upload_failed_is_uploaded_again(tmp_path, local_run):
    """The publisher listed the build, then its check after the hand-over
    failed (exit 1): a resumed run doesn't take the upload as done, so the
    publisher checks it again and, with --require-collector-record, the
    collector's record of it, as 3.1 · 6's national upload does."""

    fake = FakeLocal(_paths(tmp_path), collector_accepts=False, upload_exits=(1,))
    with pytest.raises(cut.CutError, match="upload exited 1"):
        local_run("--require-collector-record", fake=fake)
    assert fake.published == [ATTEMPT[1]]
    fake.calls.clear()

    with pytest.raises(cut.CutError, match="collector hasn't accepted"):
        local_run("--require-collector-record", fake=fake)

    assert fake.calls == ["upload"]


def test_a_listed_build_whose_upload_was_stopped_is_uploaded_again(tmp_path, local_run):
    """A Modal run's time limit stopped the publisher while it waited for the
    collector: the step records no exit code, and a resumed run uploads
    again rather than finish with exit 0."""

    paths = _paths(tmp_path)
    fake = FakeLocal(paths)
    assert local_run("--require-collector-record", fake=fake)[0] == 0
    runner = cut.Runner(paths=paths, sources={}, log=lambda _: None)
    runner.record("upload", status="running", exit_code=None)
    fake.collector_accepts = False
    fake.calls.clear()

    with pytest.raises(cut.CutError, match="collector hasn't accepted"):
        local_run("--require-collector-record", fake=fake)

    assert fake.calls == ["upload"]


def test_an_upload_that_leaves_the_build_unlisted_is_recorded_as_failed(
    tmp_path, local_run
):
    """The upload exited 0, but ``releases.json`` doesn't list the build:
    the run stops and the upload step is recorded as failed, as ``all``'s
    is, so a rerun that then finds the build listed runs the upload again,
    which checks it again, rather than take it as done."""

    paths = _paths(tmp_path)
    fake = FakeLocal(paths, lists_uploads=False)
    with pytest.raises(cut.CutError) as stopped:
        local_run(fake=fake)
    assert "upload exited 0, but releases.json does not list" in str(stopped.value)
    upload_step = json.loads(paths.state.read_text())["steps"]["upload"]
    assert upload_step["status"] == "failed"
    # A later read of releases.json lists the build.
    fake.lists_uploads = True
    fake.published.append(ATTEMPT[1])
    fake.calls.clear()

    code, printed = local_run(fake=fake)

    assert code == 0, printed
    assert fake.calls == ["upload"]


def test_an_unexpected_error_reading_the_staged_folder_refuses_the_run(
    tmp_path, local_run, monkeypatch
):
    """The stage step's done check reads ``staged/<run ID>/``. An error
    other than the staged folder's own refusal stops the run as a refusal
    (``CutError``, which the command prints as ``REFUSED:`` with exit 2),
    as ``all``'s stage step does, rather than with a traceback."""

    from microcosm.build import build_folder_staging

    def unreadable(folder, *, run_id, repository=None):
        raise RuntimeError("an unexpected answer from the Hub")

    monkeypatch.setattr(build_folder_staging, "staged_report_state", unreadable)
    fake = FakeLocal(_paths(tmp_path))

    with pytest.raises(Exception) as stopped:
        local_run(fake=fake)

    assert isinstance(stopped.value, cut.CutError), repr(stopped.value)
    assert "cannot read staged/" in str(stopped.value)
    assert "an unexpected answer from the Hub" in str(stopped.value)
    assert "stage" not in fake.calls and fake.published == []


def test_a_releases_record_that_cannot_be_read_refuses_the_run():
    def unreadable(**kwargs):
        raise OSError("connection reset")

    with pytest.raises(cut.CutError, match="cannot read"):
        cut.release_upload_state(
            ATTEMPT[1], release=cut.LOCAL_RELEASE_ID, hub_download=unreadable
        )


def test_a_current_build_with_its_collector_record_finishes(tmp_path, local_run):
    fake = FakeLocal(_paths(tmp_path))

    code, printed = local_run("--require-collector-record", fake=fake)

    assert code == 0, printed
    assert "--require-collector-record" in fake.argv["upload"]


def test_an_upload_that_is_not_made_current_exits_5(tmp_path, local_run):
    fake = FakeLocal(_paths(tmp_path), current=False)

    code, printed = local_run(fake=fake)

    assert code == 5, printed
    assert fake.published == [ATTEMPT[1]]


def test_a_failed_local_report_is_staged_and_not_uploaded(tmp_path, local_run):
    fake = FakeLocal(_paths(tmp_path), build_verdict="failed")

    code, printed = local_run(fake=fake)

    assert code == 3, printed
    assert fake.calls[-2:] == ["verify", "stage"]
    assert "upload" not in fake.calls and fake.published == []


def test_the_local_stage_step_stages_under_the_default_run_id(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths)

    code, printed = local_run(fake=fake)

    assert code == 0, printed
    assert "--run-id" not in fake.argv["stage"]
    run_id = f"{ATTEMPT[1]}-v{VERIFIED_AT}"
    assert fake.staged == {run_id}
    state = json.loads(paths.state.read_text())["steps"]["stage"]
    assert state["staged_run_id"] == run_id


def test_no_staging_skips_only_the_stage_step(tmp_path, local_run):
    fake = FakeLocal(_paths(tmp_path))

    code, printed = local_run("--no-staging", fake=fake)

    assert code == 0, printed
    assert fake.calls == [step for step in WITHOUT_A_SIGNOFF if step != "stage"]


def test_checks_reach_the_verification(tmp_path, local_run):
    fake = FakeLocal(_paths(tmp_path))

    code, printed = local_run("--checks", "promotion=report", fake=fake)

    assert code == 0, printed
    verify = fake.argv["verify"]
    assert verify[verify.index("--checks") :][:2] == ["--checks", "promotion=report"]


def test_a_rerun_with_another_promotion_mode_verifies_again(tmp_path, local_run):
    """Run 1 verified with the promotion checks enforced, and its upload
    failed before the publisher listed the build. A rerun with
    ``--checks promotion=skip`` doesn't reuse run 1's report: it verifies
    again, uploads the report whose promotion group was skipped, and the
    build isn't made current (exit 5)."""

    paths = _paths(tmp_path)
    fake = FakeLocal(paths, upload_exits=(1,))
    with pytest.raises(cut.CutError, match="upload exited 1"):
        local_run(fake=fake)
    # The upload failed before the publisher listed the build.
    fake.published.clear()
    fake.uploaded_verdicts.clear()
    fake.calls.clear()

    code, printed = local_run("--checks", "promotion=skip", fake=fake)

    assert code == 5, printed
    assert "verify" in fake.calls and fake.calls[-1] == "upload"
    verify = fake.argv["verify"]
    assert verify[verify.index("--checks") :][:2] == ["--checks", "promotion=skip"]
    release_dir = Path(fake.argv["upload"][3])
    report = json.loads((release_dir / "verification_report.json").read_text())
    assert report["groups"]["promotion"]["mode"] == "skip"
    assert fake.uploaded_verdicts == {ATTEMPT[1]: "failed"}


def test_a_rerun_with_the_same_check_modes_reuses_the_report(tmp_path, local_run):
    """``--checks promotion=enforce`` names the default modes: the report
    run 1 wrote, with no ``--checks``, is this run's, so verification
    doesn't run again."""

    fake = FakeLocal(_paths(tmp_path), upload_exits=(1,))
    with pytest.raises(cut.CutError, match="upload exited 1"):
        local_run(fake=fake)
    fake.calls.clear()

    code, printed = local_run("--checks", "promotion=enforce", fake=fake)

    assert code == 0, printed
    assert fake.calls == ["upload"]


def test_another_promotion_mode_after_the_upload_is_refused(tmp_path, local_run):
    """The build is uploaded with run 1's report: verifying it again with
    other modes would leave the folder holding a report the uploaded build
    doesn't have, so the rerun is refused and nothing runs."""

    fake = FakeLocal(_paths(tmp_path))
    assert local_run(fake=fake)[0] == 0
    fake.calls.clear()

    with pytest.raises(cut.CutError, match="already uploaded"):
        local_run("--checks", "promotion=skip", fake=fake)

    assert fake.calls == []


def test_another_promotion_mode_on_a_listed_build_is_refused(tmp_path, local_run):
    """The publisher listed the build, then its check after the hand-over
    failed (exit 1), so the upload step isn't done. The listed build never
    changes, so verifying it again with other modes is refused as it is
    after a finished upload, and nothing runs."""

    fake = FakeLocal(_paths(tmp_path), upload_exits=(1,))
    with pytest.raises(cut.CutError, match="upload exited 1"):
        local_run(fake=fake)
    assert fake.published == [ATTEMPT[1]]
    fake.calls.clear()

    with pytest.raises(cut.CutError, match="already uploaded"):
        local_run("--checks", "promotion=skip", fake=fake)

    assert fake.calls == []


def test_a_verification_that_writes_no_report_does_not_reuse_the_earlier_one(
    tmp_path, local_run
):
    """A rerun with ``--checks promotion=skip`` verifies again, and the
    verification stops before it writes its report (exit 1, as when its
    token lookup fails). The earlier report, left in the folder, ran its
    promotion checks in another mode, so it isn't taken as this run's: the
    run stops, and nothing is uploaded or made current."""

    fake = FakeLocal(_paths(tmp_path), upload_exits=(1,))
    with pytest.raises(cut.CutError, match="upload exited 1"):
        local_run(fake=fake)
    # The upload failed before the publisher listed the build.
    fake.published.clear()
    fake.uploaded_verdicts.clear()
    fake.calls.clear()
    fake.verify = lambda argv, log_path: 1

    with pytest.raises(cut.CutError, match="wrote no new verification report"):
        local_run("--checks", "promotion=skip", fake=fake)

    assert fake.calls == ["verify"]
    assert fake.published == []


def test_a_rerun_whose_part_results_changed_verifies_again(tmp_path, local_run):
    """Run 1's upload failed before the publisher listed the build, and a
    part file of check results changed since run 1 verified the folder. The
    folder's report doesn't stand for the part file the rerun gives, so the
    rerun verifies again, as ``all`` does, and uploads the new report."""

    paths = _paths(tmp_path)
    fake = FakeLocal(paths, upload_exits=(1,))
    with pytest.raises(cut.CutError, match="upload exited 1"):
        local_run(fake=fake)
    fake.published.clear()
    fake.uploaded_verdicts.clear()
    fake.calls.clear()
    part = paths.local_build(1) / f"{STEM}.calibration.check_results.json"
    part.write_text('{"changed": true}')

    code, printed = local_run(fake=fake)

    assert code == 0, printed
    assert fake.calls == ["verify", "upload"]
    assert fake.verifications == 2


def test_a_changed_part_file_on_a_listed_build_is_refused(tmp_path, local_run):
    """The publisher listed the build, then its check after the hand-over
    failed. A part file changed since, so the folder's report no longer
    stands for what the rerun gives verification; the listed build keeps
    the report it was uploaded with, so the rerun is refused and nothing
    runs."""

    paths = _paths(tmp_path)
    fake = FakeLocal(paths, upload_exits=(1,))
    with pytest.raises(cut.CutError, match="upload exited 1"):
        local_run(fake=fake)
    fake.calls.clear()
    part = paths.local_build(1) / f"{STEM}.calibration.check_results.json"
    part.write_text('{"changed": true}')

    with pytest.raises(cut.CutError, match="already uploaded") as stopped:
        local_run(fake=fake)

    assert "changed since it was verified" in str(stopped.value)
    assert fake.calls == []


def test_the_local_preflight_checks_write_access_to_the_local_area_release(
    tmp_path, monkeypatch
):
    """``local`` uploads to the local-area release, so its preflight asks
    the emitter for write access to that release's repositories."""

    asked: list[str] = []

    def hub_checks(release=cut.RELEASE_ID):
        asked.append(release)
        return []

    passing = cut.Check("stand-in", True, "passes")
    monkeypatch.setattr(cut, "hub_checks", hub_checks)
    for name in ("git_checks", "environment_checks", "host_checks"):
        monkeypatch.setattr(cut, name, lambda *arguments, **options: [])
    for name in ("register_expiry_check", "memory_check", "contract_pin_check"):
        monkeypatch.setattr(cut, name, lambda *arguments, **options: passing)
    args = cut._parse(
        [
            "local",
            "--label",
            LABEL,
            "--work-dir",
            str(tmp_path / "work"),
            "--skip-surface-check",
        ]
    )

    cut.local_preflight(args, _paths(tmp_path))

    assert asked == [cut.LOCAL_RELEASE_ID]


def test_a_build_mode_other_than_enforce_is_refused():
    with pytest.raises(SystemExit):
        cut._parse(["local", "--label", LABEL, "--checks", "report"])


# --------------------------------------------------------------------------- #
# The sign-off between the two builds                                          #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "failing",
    [
        ["uk_local_target_fit", "uk_target_fit"],
        ["uk_input_mass_parity"],
        ["uk_input_mass_parity", "uk_local_area_support"],
    ],
    ids=["drafted-checks", "a-hand-signed-check", "hand-signed-and-drafted"],
)
def test_signable_failures_stop_for_the_signoff(failing, tmp_path, local_run):
    """The drafted checks' failures, and ``uk_input_mass_parity``'s, whose
    entries the sign-off PR signs by hand, stop for the sign-off."""

    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: failing})

    code, printed = local_run(fake=fake)

    assert code == cut.SIGNOFF_EXIT_CODE == 6, printed
    assert fake.calls == WITHOUT_A_SIGNOFF[:4]
    assert "tools/draft_uk_dense_signoff.py" in printed
    assert f"--run-dir {paths.local_build(1)}" in printed
    assert f"--out {paths.local_signoff}" in printed
    assert all(name in printed for name in failing)
    # Each hand-signed check is named with what the PR signs by hand.
    hand_signed = "uk_input_mass_parity" in failing
    assert ("_UK_GATE_BATTERY_INPUT_MASS_EVIDENCE_SHA256" in printed) is hand_signed


def test_unsignable_failures_stop_the_build(tmp_path, local_run):
    fake = FakeLocal(
        _paths(tmp_path),
        blocking={1: ["uk_local_target_fit", "uk_local_weight_ratio"]},
    )

    code, printed = local_run(fake=fake)

    assert code == 1, printed
    assert fake.calls == WITHOUT_A_SIGNOFF[:4]
    assert "uk_local_weight_ratio" in printed
    assert "draft_uk_dense_signoff.py" not in printed


def test_a_rerun_after_a_signoff_of_a_hand_signed_failure_runs_build_2(
    tmp_path, monkeypatch, local_run
):
    """The drafter drafts no input-mass entries, so its receipt drafts none
    for ``uk_input_mass_parity``: build 2 runs once the receipt is in place
    and the input-mass register differs from the one build 1 stopped with,
    which the sign-off PR changes by hand. Until then the rerun stops again,
    even at build 1's own commit."""

    register = tmp_path / "input_mass_reviewed_exclusions.json"
    register.write_text("{}")
    monkeypatch.setattr(cut._signoff_drafter(), "INPUT_MASS_REGISTER", register)
    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_input_mass_parity"]})
    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE
    _write_signoff_receipt(paths)
    fake.calls.clear()

    early, printed = local_run(fake=fake)

    assert early == cut.SIGNOFF_EXIT_CODE, printed
    assert "local-build-2" not in fake.calls
    assert f"not yet: {register} is unchanged" in printed
    register.write_text('{"signed": "by hand"}')

    code, printed = local_run(fake=fake)

    assert code == 0, printed
    assert fake.calls[:2] == ["local-build-2", "local-signoff-verify"]
    assert fake.published == [ATTEMPT[2]]


def test_a_build_1_without_its_gate_report_stops_with_exit_1(tmp_path, local_run):
    fake = FakeLocal(_paths(tmp_path), no_report=(1,))

    code, printed = local_run(fake=fake)

    assert code == 1, printed
    assert fake.calls == WITHOUT_A_SIGNOFF[:4]
    assert cut.LOCAL_GATE_REPORT_NAME in printed


def test_a_rerun_after_the_signoff_runs_build_2_and_its_check(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_local_target_fit"]})
    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE
    committed = _committed_key("uk_local_target_fit")
    _write_signoff_receipt(
        paths,
        registers={
            "uk_local_target_fit": {
                **_empty_register(),
                "add": [committed],
            }
        },
    )
    fake.calls.clear()

    code, printed = local_run(fake=fake)

    assert code == 0, printed
    assert fake.calls == [
        "local-build-2",
        "local-signoff-verify",
        "local-candidate-preflight",
        "local-assembly",
        "verify",
        "stage",
        "upload",
    ]
    build_1, build_2 = (
        json.loads(paths.state.read_text())["steps"]["local-build-1"]["argv"],
        fake.argv["local-build-2"],
    )
    # Build 2 repeats build 1 with the same review date and graph store, at
    # a new folder, chained on build 1's Logbook row.
    assert _option(build_2, "--review-date") == _option(build_1, "--review-date")
    assert _option(build_2, "--graph-store") == _option(build_1, "--graph-store")
    assert _option(build_2, "--out") == str(paths.local_build(2))
    assert _option(build_2, "--logbook-prev-row-digest") == ROW[1]
    assert _option(build_2, "--gate-review-date") == GATE_CLOCK
    assert "--require-solve-reuse" in build_2
    verify = fake.argv["local-signoff-verify"]
    assert _option(verify, "--verify") == str(paths.local_build(2))
    assert _option(verify, "--build-1") == str(paths.local_build(1))
    assert _option(verify, "--draft-receipt") == str(
        paths.local_signoff / "signoff_draft.json"
    )
    assert _option(fake.argv["local-assembly"], "--candidate-dir") == str(
        paths.local_build(2)
    )
    assert fake.published == [ATTEMPT[2]]


def test_the_gate_review_date_option_overrides_the_drafts(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_local_area_support"]})
    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE
    _write_signoff_receipt(paths)

    code, printed = local_run("--gate-review-date", "2026-12-29", fake=fake)

    assert code == 0, printed
    assert _option(fake.argv["local-build-2"], "--gate-review-date") == "2026-12-29"


@pytest.mark.parametrize(
    "receipt",
    ["missing", "uncommitted entries", "not signable", "another build 1"],
)
def test_a_rerun_before_the_signoff_merges_stops_again(tmp_path, local_run, receipt):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_local_target_fit"]})
    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE
    if receipt == "uncommitted entries":
        _write_signoff_receipt(
            paths,
            registers={
                "uk_local_target_fit": {
                    **_empty_register(),
                    "add": ["age_structure/NOT_AN_AREA/age/20_30"],
                }
            },
        )
    elif receipt == "not signable":
        _write_signoff_receipt(paths, signable=False)
    elif receipt == "another build 1":
        _write_signoff_receipt(paths, full_gate_report="0" * 64)
    fake.calls.clear()

    code, printed = local_run(fake=fake)

    assert code == cut.SIGNOFF_EXIT_CODE, printed
    assert fake.calls == []
    assert "draft_uk_dense_signoff.py" in printed
    expected = {
        "missing": "no draft receipt",
        "uncommitted entries": "drafted entries not committed",
        "not signable": "not signable",
        "another build 1": "another build 1",
    }[receipt]
    assert expected in printed


def _earlier_run(work: Path, label: str, commit: str, **steps) -> cut.CutPaths:
    """A run folder whose ``state.json`` records build 1 at ``commit``."""

    paths = cut.CutPaths(work, label, commit)
    paths.cut.mkdir(parents=True)
    paths.state.write_text(
        json.dumps({"steps": {"local-build-1": {"commit": commit}, **steps}})
    )
    return paths


#: What ``local`` records when build 1 stops for a sign-off.
WAITING_FOR_A_SIGNOFF = {"local-signoff": {"failing": ["uk_local_target_fit"]}}


def _descends(ancestor: str, descendant: str) -> bool:
    """The history of these tests: every commit descends from COMMIT."""

    return ancestor == COMMIT or ancestor == descendant


def test_a_rerun_after_a_signoff_at_a_later_commit_uses_build_1s_folder(tmp_path):
    work = tmp_path / "work"
    earlier = _earlier_run(work, LABEL, COMMIT, **WAITING_FOR_A_SIGNOFF)
    # A folder of another label is never taken.
    _earlier_run(work, "other", COMMIT, **WAITING_FOR_A_SIGNOFF)

    found = cut.local_cut_paths(work, LABEL, LATER_COMMIT, is_ancestor=_descends)

    assert found.cut == earlier.cut
    # A commit that does not descend from build 1's starts a new folder.
    fresh = cut.local_cut_paths(
        work, LABEL, "c" * 40, is_ancestor=lambda ancestor, descendant: False
    )
    assert fresh.cut == cut.CutPaths(work, LABEL, "c" * 40).cut


def test_a_later_commit_starts_its_own_folder_unless_build_1_waits_for_a_signoff(
    tmp_path,
):
    """Every later commit on main descends from build 1's, so only a run
    stopped for a sign-off is continued at one."""

    work = tmp_path / "work"
    _earlier_run(work, LABEL, COMMIT)

    found = cut.local_cut_paths(work, LABEL, LATER_COMMIT, is_ancestor=_descends)

    assert found.cut == cut.CutPaths(work, LABEL, LATER_COMMIT).cut


def test_an_uploaded_run_is_continued_only_at_its_build_2s_commit(tmp_path):
    work = tmp_path / "work"
    earlier = _earlier_run(
        work,
        LABEL,
        COMMIT,
        **WAITING_FOR_A_SIGNOFF,
        **{
            "local-build-2": {"checkout_commit": LATER_COMMIT, "status": "done"},
            "upload": {"status": "done"},
        },
    )

    again = cut.local_cut_paths(work, LABEL, LATER_COMMIT, is_ancestor=_descends)
    newer = cut.local_cut_paths(work, LABEL, "e" * 40, is_ancestor=_descends)

    assert again.cut == earlier.cut
    assert newer.cut == cut.CutPaths(work, LABEL, "e" * 40).cut


def test_a_run_whose_build_2_finished_is_continued_only_at_build_2s_commit(tmp_path):
    """A finished build 2 ties the run to the commit it ran at: after its
    report did not allow the upload, a later commit starts a new run."""

    work = tmp_path / "work"
    earlier = _earlier_run(
        work,
        LABEL,
        COMMIT,
        **WAITING_FOR_A_SIGNOFF,
        **{
            "local-build-2": {"checkout_commit": LATER_COMMIT, "status": "done"},
            "verify": {"status": "done"},
        },
    )

    again = cut.local_cut_paths(work, LABEL, LATER_COMMIT, is_ancestor=_descends)
    newer = cut.local_cut_paths(work, LABEL, "e" * 40, is_ancestor=_descends)

    assert again.cut == earlier.cut
    assert newer.cut == cut.CutPaths(work, LABEL, "e" * 40).cut


@pytest.mark.parametrize("build_2_status", ["stopped", "failed", "running"])
def test_a_build_2_stopped_at_another_commit_is_named_not_left_behind(
    tmp_path, build_2_status
):
    """Build 2 started at a commit other than this checkout and didn't
    finish: a rerun here would silently start a new reference, ladder, spine
    and build 1, so it is refused, naming the folder and build 2's commit;
    --retry-local-build retries build 2 at this checkout instead."""

    work = tmp_path / "work"
    earlier = _earlier_run(
        work,
        LABEL,
        COMMIT,
        **WAITING_FOR_A_SIGNOFF,
        **{
            "local-build-2": {
                "checkout_commit": LATER_COMMIT,
                "status": build_2_status,
            }
        },
    )

    with pytest.raises(cut.CutError) as refused:
        cut.local_cut_paths(work, LABEL, "e" * 40, is_ancestor=_descends)
    retried = cut.local_cut_paths(
        work, LABEL, "e" * 40, is_ancestor=_descends, retry=True
    )

    message = str(refused.value)
    assert str(earlier.cut) in message
    assert LATER_COMMIT[:9] in message
    assert "--retry-local-build" in message
    assert "another --label" in message
    assert retried.cut == earlier.cut


def test_a_build_2_stopped_at_another_commit_and_a_new_run_are_two_folders(
    tmp_path,
):
    work = tmp_path / "work"
    _earlier_run(
        work,
        LABEL,
        COMMIT,
        **WAITING_FOR_A_SIGNOFF,
        **{"local-build-2": {"checkout_commit": LATER_COMMIT, "status": "failed"}},
    )
    _earlier_run(work, LABEL, "d" * 40, **WAITING_FOR_A_SIGNOFF)

    with pytest.raises(cut.CutError, match="more than one run folder"):
        cut.local_cut_paths(
            work,
            LABEL,
            "e" * 40,
            is_ancestor=lambda ancestor, descendant: True,
            retry=True,
        )


def test_a_continued_run_names_its_folder_and_how_to_start_a_new_one(
    tmp_path, local_run
):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_local_target_fit"]})
    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE

    code, printed = local_run(fake=fake, head=LATER_COMMIT)

    assert code == cut.SIGNOFF_EXIT_CODE, printed
    assert f"continuing {paths.cut}" in printed
    assert COMMIT[:9] in printed
    assert "another --label" in printed


def test_two_folders_build_1_ran_in_stop_the_rerun(tmp_path):
    work = tmp_path / "work"
    for commit in (COMMIT, "d" * 40):
        _earlier_run(work, LABEL, commit, **WAITING_FOR_A_SIGNOFF)

    with pytest.raises(cut.CutError, match="more than one run folder"):
        cut.local_cut_paths(
            work, LABEL, LATER_COMMIT, is_ancestor=lambda ancestor, descendant: True
        )


def test_a_stop_for_the_signoff_is_recorded_for_the_rerun(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_local_target_fit"]})

    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE

    found = cut.local_cut_paths(
        paths.work_dir, LABEL, LATER_COMMIT, is_ancestor=_descends
    )
    assert found.cut == paths.cut


def test_re_resolve_reference_is_refused_with_local():
    with pytest.raises(SystemExit):
        cut._parse(["local", "--label", LABEL, "--re-resolve-reference"])


# --------------------------------------------------------------------------- #
# The reference                                                                #
# --------------------------------------------------------------------------- #


def test_the_local_reference_is_the_dense_releases_current_build(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths)

    assert local_run(fake=fake)[0] == 0

    reference = cut.read_uk_cut_reference(
        paths.local_reference_dir / cut.UK_CUT_REFERENCE_RECORD_NAME
    )
    assert (reference.release, reference.build) == (
        cut.LOCAL_RELEASE_ID,
        REFERENCE_BUILD,
    )
    assert (paths.local_reference_dir / reference.filename).read_bytes() == (
        b"current local build"
    )
    # The national reference folder is not touched.
    assert not paths.reference_dir.exists()
    state = json.loads(paths.state.read_text())["steps"]["local-reference"]
    assert state["status"] == "done" and state["reference"] == reference.label
    # A promotion after the fetch moves nothing in this run.
    local_run.hub.publish(
        cut.LOCAL_RELEASE_ID, "uk-local-candidate-later", dataset=b"newer"
    )
    assert (
        cut.run_reference(
            cut.Runner(paths=paths, sources={}, log=lambda _: None),
            release=cut.LOCAL_RELEASE_ID,
            hub_download=local_run.hub,
            write_evidence=_stub_evidence,
        ).build
        == REFERENCE_BUILD
    )


# --------------------------------------------------------------------------- #
# A build stopped from outside                                                 #
# --------------------------------------------------------------------------- #


def _stopped_attempt(folder: Path, *rows: str) -> None:
    """What a build killed part-way leaves: its own files, and the Logbook
    rows it spooled, if any."""

    folder.mkdir(parents=True)
    (folder / "failure.json").write_text("{}")
    if rows:
        (folder / "logbook-spool").mkdir()
        for row in rows:
            (folder / "logbook-spool" / f"{row}.json").write_text("{}")


def _record_build_1(paths: cut.CutPaths, **fields) -> None:
    runner = cut.Runner(paths=paths, sources={}, log=lambda _: None)
    recorded = {
        "status": "running",
        "commit": COMMIT,
        "review_date": REVIEW_DATE,
        "graph_store": str(paths.local_graph_store),
    }
    runner.record("local-build-1", **{**recorded, **fields})


def _through_the_spine(paths: cut.CutPaths, local_run) -> FakeLocal:
    """A run whose steps before build 1 are done: its build 1, stopped
    before its gate report, is removed again."""

    fake = FakeLocal(paths, no_report=(1,))
    assert local_run(fake=fake)[0] == 1
    shutil.rmtree(paths.local_build(1))
    return fake


def test_a_stopped_build_1_is_refused_without_retry(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = _through_the_spine(paths, local_run)
    _stopped_attempt(paths.local_build(1))
    fake.calls.clear()

    with pytest.raises(cut.CutError, match="--retry-local-build"):
        local_run(fake=FakeLocal(paths))

    assert (paths.local_build(1) / "failure.json").is_file()
    assert not list(paths.cut.glob("local-build-1.failed-*"))


def test_retry_moves_build_1_aside_and_chains_its_logbook_row(tmp_path, local_run):
    paths = _paths(tmp_path)
    _through_the_spine(paths, local_run)
    stopped_row = "9" * 64
    _stopped_attempt(paths.local_build(1), stopped_row)
    _record_build_1(paths, review_date="2026-12-20")
    fake = FakeLocal(paths)

    code, printed = local_run("--retry-local-build", fake=fake)

    assert code == 0, printed
    (aside,) = paths.cut.glob("local-build-1.failed-*")
    assert (aside / "failure.json").is_file()
    assert (aside / "logbook-spool" / f"{stopped_row}.json").is_file()
    build_1 = fake.argv["local-build-1"]
    assert _option(build_1, "--logbook-prev-row-digest") == stopped_row
    # The retry repeats the stopped attempt's review date and graph store.
    assert _option(build_1, "--review-date") == "2026-12-20"
    assert _option(build_1, "--graph-store") == str(paths.local_graph_store)


def test_a_review_date_other_than_build_1s_is_refused(tmp_path, local_run):
    paths = _paths(tmp_path)
    _through_the_spine(paths, local_run)
    _record_build_1(paths, review_date="2026-12-20")

    with pytest.raises(cut.CutError, match="2026-12-20"):
        local_run("--review-date", REVIEW_DATE, fake=FakeLocal(paths))


def test_a_retry_of_a_build_1_that_spooled_no_row_keeps_its_predecessor(
    tmp_path, local_run
):
    paths = _paths(tmp_path)
    _through_the_spine(paths, local_run)
    _stopped_attempt(paths.local_build(1))
    _record_build_1(paths, logbook_prev_row_digest="7" * 64)
    fake = FakeLocal(paths)

    code, printed = local_run("--retry-local-build", fake=fake)

    assert code == 0, printed
    assert _option(fake.argv["local-build-1"], "--logbook-prev-row-digest") == "7" * 64


def test_retry_moves_build_2_aside(tmp_path, local_run):
    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_local_target_fit"]})
    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE
    _write_signoff_receipt(paths)
    _stopped_attempt(paths.local_build(2))

    with pytest.raises(cut.CutError, match="--retry-local-build"):
        local_run(fake=fake)
    fake.calls.clear()
    code, printed = local_run("--retry-local-build", fake=fake)

    assert code == 0, printed
    (aside,) = paths.cut.glob("local-build-2.failed-*")
    assert (aside / "failure.json").is_file()
    build_2 = fake.argv["local-build-2"]
    # The stopped build 2 spooled no row, so build 1's is still the tail.
    assert _option(build_2, "--logbook-prev-row-digest") == ROW[1]
    assert _option(build_2, "--out") == str(paths.local_build(2))


def test_a_spool_with_two_rows_stops_the_retry(tmp_path, local_run):
    paths = _paths(tmp_path)
    _through_the_spine(paths, local_run)
    rows = ("8" * 64, "9" * 64)
    _stopped_attempt(paths.local_build(1), *rows)
    fake = FakeLocal(paths)

    with pytest.raises(cut.CutError) as refused:
        local_run("--retry-local-build", fake=fake)

    assert all(row in str(refused.value) for row in rows)
    assert "local-build-1" not in fake.calls
    assert (paths.local_build(1) / "failure.json").is_file()


def test_repeating_the_logbook_option_chains_build_2_on_build_1s_row(
    tmp_path, local_run
):
    """The rerun after a sign-off is the same command, so it repeats build 1's
    --logbook-prev-row-digest; build 2 still chains on build 1's row."""

    paths = _paths(tmp_path)
    tail = "7" * 64
    fake = FakeLocal(paths, blocking={1: ["uk_local_target_fit"]})
    first = local_run("--logbook-prev-row-digest", tail, fake=fake)
    assert first[0] == cut.SIGNOFF_EXIT_CODE
    assert _option(fake.argv["local-build-1"], "--logbook-prev-row-digest") == tail
    _write_signoff_receipt(paths)

    code, printed = local_run("--logbook-prev-row-digest", tail, fake=fake)

    assert code == 0, printed
    assert _option(fake.argv["local-build-2"], "--logbook-prev-row-digest") == ROW[1]


def test_a_tail_named_on_a_retry_is_repeated_by_the_rerun_after_the_signoff(
    tmp_path, local_run
):
    """Build 1's first attempt is stopped and its folder moved aside by hand;
    the retry names the tail, as the runbook says. The rerun after the
    sign-off is the same command, so it repeats that value, and build 2
    still chains on build 1's row."""

    paths = _paths(tmp_path)
    signoff = ["uk_local_target_fit"]
    with pytest.raises(cut.CutError, match="local-build-1 exited 137"):
        local_run(fake=FakeLocal(paths, killed=(1,)))
    folder = paths.local_build(1)
    folder.rename(folder.with_name(f"{folder.name}.moved-by-hand"))
    tail = "9" * 64
    fake = FakeLocal(paths, blocking={1: signoff})
    first = local_run("--logbook-prev-row-digest", tail, fake=fake)
    assert first[0] == cut.SIGNOFF_EXIT_CODE, first[1]
    assert _option(fake.argv["local-build-1"], "--logbook-prev-row-digest") == tail
    _write_signoff_receipt(paths)

    code, printed = local_run("--logbook-prev-row-digest", tail, fake=fake)

    assert code == 0, printed
    assert _option(fake.argv["local-build-2"], "--logbook-prev-row-digest") == ROW[1]


def test_the_first_tail_repeated_after_a_retry_named_another_is_no_new_choice(
    tmp_path, local_run
):
    """The first run names tail X; its stopped build 1 attempt is moved aside
    by hand and the retry names tail Y. Rerunning the first command, with X,
    after the sign-off repeats a value given before, so build 2 chains on
    build 1's row, not on X, which an attempt started with X may already
    have chained a row on."""

    paths = _paths(tmp_path)
    signoff = ["uk_local_target_fit"]
    first_tail, retry_tail = "7" * 64, "9" * 64
    with pytest.raises(cut.CutError, match="local-build-1 exited 137"):
        local_run(
            "--logbook-prev-row-digest", first_tail, fake=FakeLocal(paths, killed=(1,))
        )
    folder = paths.local_build(1)
    folder.rename(folder.with_name(f"{folder.name}.moved-by-hand"))
    fake = FakeLocal(paths, blocking={1: signoff})
    retried = local_run("--logbook-prev-row-digest", retry_tail, fake=fake)
    assert retried[0] == cut.SIGNOFF_EXIT_CODE, retried[1]
    assert (
        _option(fake.argv["local-build-1"], "--logbook-prev-row-digest") == retry_tail
    )
    _write_signoff_receipt(paths)

    code, printed = local_run("--logbook-prev-row-digest", first_tail, fake=fake)

    assert code == 0, printed
    assert _option(fake.argv["local-build-2"], "--logbook-prev-row-digest") == ROW[1]


def test_a_tail_named_after_moving_build_2_aside_by_hand_is_its_predecessor(
    tmp_path, local_run
):
    """A build 2 folder with two rows is moved aside by hand, and the tail
    named: that choice, unlike the repeated command, names the predecessor."""

    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_local_target_fit"]})
    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE
    _write_signoff_receipt(paths)
    tail = "9" * 64

    code, printed = local_run("--logbook-prev-row-digest", tail, fake=fake)

    assert code == 0, printed
    assert _option(fake.argv["local-build-2"], "--logbook-prev-row-digest") == tail


def test_a_second_build_2_retry_chains_on_the_earlier_attempts_row(tmp_path, local_run):
    """Attempt A of build 2 fails a check and writes its row; attempt B,
    chained on it, is stopped before it writes one; attempt C chains on A's
    row, as B did, not on build 1's."""

    paths = _paths(tmp_path)
    signoff = ["uk_local_target_fit"]
    assert (
        local_run(fake=FakeLocal(paths, blocking={1: signoff}))[0]
        == cut.SIGNOFF_EXIT_CODE
    )
    _write_signoff_receipt(paths)
    # Build 2 must pass, so a failed check is a failed step.
    with pytest.raises(cut.CutError, match="local-build-2 exited 1"):
        local_run(fake=FakeLocal(paths, blocking={1: signoff, 2: signoff}))
    attempt_b = FakeLocal(paths, blocking={1: signoff}, killed=(2,))
    with pytest.raises(cut.CutError, match="local-build-2 exited 137"):
        local_run("--retry-local-build", fake=attempt_b)
    assert (
        _option(attempt_b.argv["local-build-2"], "--logbook-prev-row-digest")
        == (ROW[2])
    )
    attempt_c = FakeLocal(paths, blocking={1: signoff})

    code, printed = local_run("--retry-local-build", fake=attempt_c)

    assert code == 0, printed
    assert (
        _option(attempt_c.argv["local-build-2"], "--logbook-prev-row-digest")
        == (ROW[2])
    )


def test_the_signoff_check_is_skipped_once_build_2_is_done(tmp_path, local_run):
    """Build 2 already stood on the sign-off; a later change to the receipt
    or the registers doesn't stop the run's later steps."""

    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_local_target_fit"]})
    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE
    _write_signoff_receipt(paths)
    assert local_run(fake=fake)[0] == 0
    _write_signoff_receipt(
        paths,
        registers={
            "uk_local_target_fit": {
                **_empty_register(),
                "add": ["age_structure/NOT_AN_AREA/age/20_30"],
            }
        },
    )
    fake.calls.clear()

    code, printed = local_run(fake=fake)

    assert code == 0, printed
    assert fake.calls == []


def test_local_refuses_a_run_folder_of_the_national_build(tmp_path, local_run):
    """``all`` and ``local`` name their run folders alike and both record
    ``verify``, ``stage`` and ``upload``: one folder holds one of them."""

    paths = _paths(tmp_path)
    runner = cut.Runner(paths=paths, sources={}, log=lambda _: None)
    runner.record("national", status="done")
    fake = FakeLocal(paths)

    with pytest.raises(cut.CutError, match="another --label"):
        local_run(fake=fake)

    assert fake.calls == []


def test_the_national_build_refuses_a_run_folder_of_local(tmp_path, monkeypatch):
    """The other direction: ``all`` at the label and commit of a local-area
    run would write its steps into that run's folder."""

    paths = _paths(tmp_path)
    runner = cut.Runner(paths=paths, sources={}, log=lambda _: None)
    runner.record("local-build-1", status="done", commit=COMMIT)
    monkeypatch.setattr(cut, "_git", lambda *arguments: COMMIT)
    args = cut._parse(["all", "--label", LABEL, "--work-dir", str(paths.work_dir)])

    with pytest.raises(cut.CutError, match="another --label"):
        cut._cut_paths(args)
    status = cut._parse(["status", "--label", LABEL, "--work-dir", str(paths.work_dir)])
    assert cut._cut_paths(status).cut == paths.cut


def test_a_withdrawn_reference_stops_the_run_before_verify(tmp_path, local_run):
    from test_support.microcosm_build.uk_cut_reference import UK_DENSE_RELEASE

    paths = _paths(tmp_path)
    fake = FakeLocal(paths, blocking={1: ["uk_local_target_fit"]})
    assert local_run(fake=fake)[0] == cut.SIGNOFF_EXIT_CODE
    _write_signoff_receipt(paths)
    local_run.hub.withdraw(UK_DENSE_RELEASE, REFERENCE_BUILD)
    fake.calls.clear()

    with pytest.raises(cut.CutError, match="withdrawn"):
        local_run(fake=fake)

    assert "verify" not in fake.calls
    assert fake.published == []


@pytest.mark.parametrize(
    "options",
    [
        ("--re-resolve-reference",),
        ("--reference-build", REFERENCE_BUILD),
        ("--publish",),
        ("--retry-national",),
        ("--previous-h5", "previous.h5"),
        ("--spine-telemetry",),
    ],
)
def test_local_refuses_the_national_only_options(options, capsys):
    with pytest.raises(SystemExit):
        cut._parse(["local", "--label", LABEL, *options])

    assert options[0] in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        ("--review-date", REVIEW_DATE),
        ("--gate-review-date", GATE_CLOCK),
        ("--retry-local-build",),
    ],
)
def test_the_local_only_options_are_refused_elsewhere(options, capsys):
    with pytest.raises(SystemExit):
        cut._parse(["all", "--label", LABEL, *options])

    assert options[0] in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# A finished build assembles without a staging override                       #
# --------------------------------------------------------------------------- #


def _assembled_finished_build(tmp_path, monkeypatch, capsys, fake_telemetry_emitters):
    """A finished synthetic local-area build, assembled: its build folder,
    its manifest, and the assembler's printed summary. The build stages its
    run files but not its own bundle."""

    pytest.importorskip("tables")
    import pandas as pd

    from microcosm.build.gates import area_support_gate
    from microcosm.build.uk_runtime import full_build_cli as build_cli
    from microcosm.build.uk_runtime.battery_bindings import uk_area_support_floors
    from test_support.microcosm_build import uk_full_build_cli as harness
    from tools import assemble_uk_dense_release_dir as assembler

    # As the assembler's own test of a graph-built candidate sets it up: the
    # synthetic spine binds the synthetic support pins, which the release
    # pre-flight checks against the register, and every synthetic area is
    # below the floors under a reviewed exclusion.
    harness.patch_support_register(monkeypatch)
    support = pd.read_csv(io.BytesIO(harness.SUPPORT_CSV))
    support_gate = area_support_gate(
        support,
        area_roster={
            level: tuple(rows["area_code"])
            for level, rows in support.groupby("geography_level")
        },
        geography_levels=("constituency", "local_authority"),
        reviewed_exclusions={
            f"{row.geography_level}/{row.area_code}": {"reason": "synthetic review"}
            for row in support.itertuples(index=False)
        },
        **uk_area_support_floors(),
    )
    monkeypatch.setattr(harness, "AREA_SUPPORT_DETAILS", dict(support_gate.details))
    hub = harness._remote_hub(monkeypatch)
    monkeypatch.setattr(build_cli, "git_commit", lambda: "b" * 40)
    monkeypatch.setattr(build_cli, "git_dirty", lambda: False)
    status, candidate = harness.run_dense_main(
        tmp_path, monkeypatch, "--release-candidate", staging=None
    )
    assert status == 0
    (client,) = [emitter.client for emitter in fake_telemetry_emitters]
    assert client.bundle_requests == []
    assert hub.commits == []
    manifest = json.loads((candidate / "rowwise_candidate_manifest.json").read_text())
    assert manifest["staging_delivery"]["mode"] == "local_and_remote"
    assert "staged_dataset" not in manifest
    capsys.readouterr()

    code = assembler.main(
        [
            "--candidate-dir",
            str(candidate),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--out-dir",
            str(tmp_path / "releases"),
        ]
    )

    assert code == 0
    return candidate, manifest, json.loads(capsys.readouterr().out)


def test_a_finished_local_area_build_assembles_without_allow_missing_staging(
    tmp_path, monkeypatch, capsys, fake_telemetry_emitters
):
    """The build still records its staging delivery, which the assembler
    requires: the folder assembles without ``--allow-missing-staging``."""

    _, _, summary = _assembled_finished_build(
        tmp_path, monkeypatch, capsys, fake_telemetry_emitters
    )

    assert "publish_command" not in summary and "promote_command" not in summary


def test_a_finished_builds_staged_bundle_holds_its_orrery_inputs(
    tmp_path, monkeypatch, capsys, fake_telemetry_emitters
):
    """The bundle ``local``'s stage step hands over, built from the
    assembled folder as ``microcosm-stage-release-build`` builds it: the
    graph schema, the execution overlay and each upstream file the build
    registered carry the Orrery input roles, so the emitter submits them to
    the collector, naming the release and the build."""

    from microcosm.build.staging_dataset import StagedDatasetBundle, output_role

    candidate, manifest, summary = _assembled_finished_build(
        tmp_path, monkeypatch, capsys, fake_telemetry_emitters
    )
    bundle = StagedDatasetBundle.from_build_folder(
        summary["release_dir"],
        run_id="orrery-inputs-check",
        sidecar_dir=tmp_path / "sidecars",
        artifact_root=Path(summary["dataset"]["path"]).parent,
    )

    roles = {item.name: item.role for item in bundle.files}
    inputs = {
        Path(key).name: output_role(key)
        for key in manifest["outputs"]
        if key.startswith("orrery/")
        and output_role(key)
        in {"orrery_schema", "execution_overlay", "orrery_upstream"}
    }
    assert inputs["graph.schema.json"] == "orrery_schema"
    assert inputs["graph.execution.json"] == "execution_overlay"
    assert {name: roles.get(name) for name in inputs} == inputs
    for item in bundle.files:
        if item.name in inputs:
            recorded = manifest["outputs"][f"orrery/{item.name}"]["sha256"]
            assert item.sha256 == recorded == _sha((candidate / item.name).read_bytes())


def test_the_driver_names_the_build_commands_files():
    """The driver reads build 1's report and dataset by these names, copied
    so it needn't import the build command; a rename there must fail here."""

    from microcosm.build.uk_runtime import load_uk_frs_release
    from microcosm.build.uk_runtime.full_build_cli import FULL_GATE_REPORT_FILENAME
    from microcosm.build.uk_runtime.rowwise_posture import UK_ROWWISE_DENSE_POSTURE

    vintage = load_uk_frs_release().vintage
    assert cut.LOCAL_GATE_REPORT_NAME == FULL_GATE_REPORT_FILENAME
    assert (
        f"{cut.LOCAL_CANDIDATE_NAME}.h5"
        == UK_ROWWISE_DENSE_POSTURE.dataset_filename(vintage)
    )
    assert UK_ROWWISE_DENSE_POSTURE.release_id == cut.LOCAL_RELEASE_ID
