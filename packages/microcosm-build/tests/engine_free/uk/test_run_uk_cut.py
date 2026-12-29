"""The one-command UK cut runner: pins, fetching, argv and resumability."""

from __future__ import annotations

import hashlib
import io
import json
import re
import shlex
import zipfile
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.build import (
    build_verification,
    host_resources,
    release_publication,
    telemetry_emitter,
)
from test_support.microcosm_build.uk_reform_validation import (
    write_complete_uk_reform_validation,
)
from tools import run_uk_cut as cut

REPO = Path(cut.__file__).resolve().parents[1]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- #
# Pins: the runner accepts exactly what the build checks                        #
# --------------------------------------------------------------------------- #


def test_every_declared_input_resolves_to_a_committed_pin():
    sources = {source.key: source for source in cut.load_input_sources()}
    assert set(sources) == {
        "frs_2022_23",
        "frs_2023_24",
        "frs_2024_25",
        "spi_2023_24",
        "was_round_8",
        "etb_1977_2024",
        "nts_2002_2024",
        "lcfs_2024_25",
        "aps_2024_25",
        "hmrc_personal_incomes_ods",
        "chronicle_uk",
        "atomic_area_supports",
    }
    for source in sources.values():
        assert source.files
        for pin in source.files:
            assert len(pin.sha256) == 64 and int(pin.sha256, 16) >= 0


def test_every_hosted_archive_is_pinned_to_a_revision_and_digest():
    """Each zip is read at a fixed commit and checked whole before any member."""

    for source in cut.load_input_sources():
        if source.kind != "hf_zip_members":
            continue
        assert re.fullmatch(r"[0-9a-f]{40}", source.revision or ""), source.key
        assert re.fullmatch(r"[0-9a-f]{64}", source.archive_sha256 or ""), source.key


def test_the_runner_pins_are_the_build_pins():
    """Lockstep with the files the build itself reads its pins from."""

    sources = {source.key: source for source in cut.load_input_sources()}
    feed = json.loads((cut.UK_DIR / "chronicle_feed.json").read_text())
    chronicle = {pin.name: pin.sha256 for pin in sources["chronicle_uk"].files}
    assert chronicle == {
        "manifest.json": feed["manifest_sha256"],
        "consumer_facts.jsonl": feed["facts_sha256"],
    }
    assert (
        sources["chronicle_uk"].path_in_repo == f"chronicle-uk/{feed['source_commit']}"
    )
    releases = json.loads((cut.UK_DIR / "frs_release.json").read_text())["releases"]
    frs_keys = []
    for release in releases:
        key = f"frs_{release['vintage']}"
        frs_keys.append(key)
        frs = release["acquisition"]
        assert sources[key].revision == frs["huggingface_revision"]
        assert sources[key].archive_sha256 == frs["zip_sha256"]
        assert sources[key].filename == frs["zip_filename"]
    assert frs_keys == ["frs_2022_23", "frs_2023_24", "frs_2024_25"]
    stage_pins = cut.committed_source_pins()
    for key in (
        *frs_keys,
        "spi_2023_24",
        "was_round_8",
        "etb_1977_2024",
        "nts_2002_2024",
        "lcfs_2024_25",
        "aps_2024_25",
    ):
        # An FRS tab's pin is named under its vintage (microcosm#1765).
        vintage = key.removeprefix("frs_") if key in frs_keys else None
        for pin in sources[key].files:
            name = f"{vintage}/{pin.name}" if vintage else pin.name
            assert pin.sha256 == stage_pins[name]["sha256"]
            assert pin.size_bytes == stage_pins[name]["size_bytes"]


def test_the_conditioned_supports_are_pinned_to_the_register_the_spine_reads():
    """The spine requires the three conditioned atomic-area supports whenever
    atomic_area_assign runs, which the packaged roster always schedules, and
    holds each file to sources.yaml's conditioned register (microcosm#931).
    The runner pins them to that register and passes each under its flag."""

    from microcosm.build.uk_runtime import spine_build
    from microcosm.build.uk_runtime.country_adapter import (
        uk_atomic_support_register,
    )

    register = uk_atomic_support_register(conditioned=True)
    supports = {s.key: s for s in cut.load_input_sources()}["atomic_area_supports"]
    assert dict(cut.CONDITIONED_SUPPORT_FLAGS) == dict(
        spine_build._ATOMIC_SUPPORT_FLAGS
    )
    assert [(pin.name, pin.sha256, pin.size_bytes) for pin in supports.files] == [
        (
            cut.conditioned_support_file(system),
            register[system]["sha256"],
            register[system]["size_bytes"],
        )
        for system in cut.CONDITIONED_SUPPORT_FLAGS
    ]
    paths = cut.CutPaths(Path("/w"), "t", "a" * 40)
    args = spine_build._parse_args(
        cut.spine_argv(paths, python="py", staging_local_only=True)[2:]
    )
    for system, flag in cut.CONDITIONED_SUPPORT_FLAGS.items():
        assert getattr(
            args, spine_build._atomic_support_argument(flag)
        ) == paths.input_file(supports.directory, cut.conditioned_support_file(system))


def test_a_member_outside_the_conditioned_register_is_refused(tmp_path):
    manifest = json.loads(cut.CUT_INPUTS.read_text())
    (raw,) = [s for s in manifest["sources"] if s["key"] == "atomic_area_supports"]
    raw["members"] = [*raw["members"], "uk_ew_output_area_2021_support.npz"]
    path = tmp_path / "uk_cut_inputs.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(cut.CutError, match="not a conditioned atomic-area support"):
        cut.load_input_sources(path)


def test_the_chronicle_path_follows_the_feed_pin(tmp_path):
    """A re-pin of chronicle_feed.json needs no edit to the inputs manifest."""

    for name in ("source_stages.json", "frs_release.json", "checks.json"):
        (tmp_path / name).write_bytes((cut.UK_DIR / name).read_bytes())
    feed = json.loads((cut.UK_DIR / "chronicle_feed.json").read_text())
    feed["source_commit"] = "f" * 40
    (tmp_path / "chronicle_feed.json").write_text(json.dumps(feed))
    sources = {s.key: s for s in cut.load_input_sources(cut.CUT_INPUTS, tmp_path)}
    assert sources["chronicle_uk"].path_in_repo == "chronicle-uk/" + "f" * 40
    raw = next(
        s
        for s in json.loads(cut.CUT_INPUTS.read_text())["sources"]
        if s["key"] == "chronicle_uk"
    )
    assert raw["revision"] is None
    assert not re.search(r"[0-9a-f]{40}", json.dumps(raw))


def test_an_unknown_pin_selector_is_refused(tmp_path):
    manifest = json.loads(cut.CUT_INPUTS.read_text())
    manifest["sources"][0]["revison_pin"] = "frs_release"
    path = tmp_path / "uk_cut_inputs.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(cut.CutError, match="unknown pin selector"):
        cut.load_input_sources(path)


def test_every_spine_tab_flag_has_a_pinned_input():
    """The spine's licensed tabs are all fetched, under the names it reads."""

    paths = cut.CutPaths(Path("/w"), "t", "0" * 40)
    argv = cut.spine_argv(paths, python="py", staging_local_only=True)
    sources = {s.key: s for s in cut.load_input_sources()}
    fetched = {
        str(paths.input_file(s.directory, pin.name))
        for s in sources.values()
        for pin in s.files
    }
    values = [a for a in argv[2:] if a.startswith("/w/inputs/")]
    assert values
    for value in values:
        assert value in fetched or value == str(paths.inputs / "frs_2024_25")


def test_every_pinned_microdata_tab_reaches_the_spine():
    """A tab a stage pins is fetched and passed, so a new one cannot be missed.

    The spine refuses a scheduled stage whose tab is absent, but only after
    preflight and the fetch; this catches it before anyone starts a cut.
    """

    stages = json.loads((cut.UK_DIR / "source_stages.json").read_text())
    pinned = {
        str(artifact["filename"])
        for artifact in cut._walk_artifacts(stages)
        if artifact.get("kind") == "private_microdata"
    }
    assert pinned
    paths = cut.CutPaths(Path("/w"), "t", "0" * 40)
    passed = {
        Path(a).name
        for a in cut.spine_argv(paths, python="py", staging_local_only=True)[2:]
        if a.startswith("/w/inputs/")
    }
    fetched = {pin.name for s in cut.load_input_sources() for pin in s.files}
    assert pinned <= fetched, sorted(pinned - fetched)
    assert pinned <= passed, sorted(pinned - passed)


# --------------------------------------------------------------------------- #
# Every argv is accepted by the tool's own parser                               #
# --------------------------------------------------------------------------- #


def _paths(tmp_path: Path) -> cut.CutPaths:
    return cut.CutPaths(tmp_path, "test", "a" * 40)


REFERENCE_BUILD = "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e"
#: The build the fake assembler reports, as the real one names it.
ASSEMBLED_BUILD = "uk-frs-calibration-attempt-20261126T000000Z-0123abcd"


def _reference(paths: cut.CutPaths, *, build: str = REFERENCE_BUILD, data=b"ref"):
    """Put a reference and its record in the cut, as the reference step does."""

    from microcosm.build.uk_runtime.cut_reference import (
        UKCutReference,
        write_uk_cut_reference,
    )

    reference = UKCutReference(
        release=cut.RELEASE_ID,
        build=build,
        repo_id=cut.PUBLISH_REPO,
        path_in_repo=f"releases/{cut.RELEASE_ID}/{build}/microcosm_uk_2024_25.h5",
        filename="microcosm_uk_2024_25.h5",
        sha256=_sha(data),
        size_bytes=len(data),
        built_with_model_package={"name": "policyengine-uk", "version": "2.174.1"},
        built_with_core_package={"name": "policyengine-core", "version": "3.33.3"},
        evidence={
            "key": "release_certification",
            "filename": "release_certification.json",
            "sha256": "1" * 64,
        },
        resolved_at="2026-11-10T12:00:00Z",
    )
    from microcosm.build.uk_runtime.cut_reference import (
        UK_CUT_REFERENCE_EVIDENCE_NAME,
    )
    from test_support.microcosm_build.uk_cut_reference import stub_reference_evidence

    paths.reference_dir.mkdir(parents=True, exist_ok=True)
    paths.reference_h5(reference).write_bytes(data)
    write_uk_cut_reference(paths.reference_record, reference)
    # The reference's own certification, which the fetch keeps beside it.
    (paths.reference_dir / UK_CUT_REFERENCE_EVIDENCE_NAME).write_text(
        json.dumps({"kind": "uk_release_certification"})
    )
    stub_reference_evidence(
        reference, paths.reference_h5(reference), paths.reference_dir
    )
    return reference


def test_spine_argv_parses():
    from microcosm.build.uk_runtime import spine_build

    paths = cut.CutPaths(Path("/w"), "t", "a" * 40)
    args = spine_build._parse_args(
        cut.spine_argv(paths, python="py", staging_local_only=True)[2:]
    )
    assert args.release_candidate is True
    assert str(args.spine_h5) == str(paths.spine_h5)


@pytest.mark.parametrize("dry_run", [True, False])
def test_national_argv_parses(tmp_path, dry_run):
    from microcosm.build.uk_runtime import full_build_cli

    sources = {s.key: s for s in cut.load_input_sources()}
    paths = _paths(tmp_path)
    reference = _reference(paths)
    argv = cut.national_argv(
        paths,
        python="py",
        spine_sha256="b" * 64,
        sources=sources,
        reference=reference,
        dry_run=dry_run,
        logbook_prev_row_digest="c" * 64,
    )
    args = full_build_cli.parse_args(argv[2:])
    assert args.release_role == "national"
    assert args.dry_run is dry_run
    assert args.input_sha256 == "b" * 64
    # The build compares its candidate with the cut's own reference.
    assert args.reference_h5 == paths.reference_h5(reference)
    assert args.reference_record == paths.reference_record


@pytest.mark.parametrize("dry_run", [True, False])
def test_the_national_build_passes_no_orrery_upload_flag(tmp_path, dry_run):
    """The build has no upload to the public Orrery to ask for or refuse."""

    from microcosm.build.uk_runtime import full_build_cli

    sources = {s.key: s for s in cut.load_input_sources()}
    paths = _paths(tmp_path)
    argv = cut.national_argv(
        paths,
        python="py",
        spine_sha256="b" * 64,
        sources=sources,
        reference=_reference(paths),
        dry_run=dry_run,
    )
    assert not [
        option for option in argv if option.startswith("--") and "orrery" in option
    ]
    assert not hasattr(full_build_cli.parse_args(argv[2:]), "publish_orrery")


def _tool(name: str):
    import importlib

    return importlib.import_module(f"tools.{name}")


def test_the_certify_step_runs_the_one_certification_command_on_the_cut(tmp_path):
    """The certify step hands ``tools/certify_build.py`` the build folder
    alone: the command takes every input from it and the work dir's inputs,
    certifies the build and assembles its release folder."""

    paths = _paths(tmp_path)
    argv = cut.certify_argv(paths, python="py")
    assert argv == ["py", str(cut.REPO_ROOT / "tools/certify_build.py"), str(paths.cut)]
    assert _tool("certify_build")._parser().parse_args(argv[2:]).build_folder == (
        paths.cut
    )


def test_the_reform_validation_argv_parses(tmp_path):
    """The reform validation is written into ``build/``, where the
    certification command reads it."""

    paths = _paths(tmp_path)
    parsed = _tool("validate_uk_reforms")._parse_args(
        cut.reform_validation_argv(paths, python="py", candidate_sha256="d" * 64)[2:]
    )
    assert parsed.candidate_h5 == paths.candidate_h5
    assert parsed.candidate_sha256 == "d" * 64
    assert parsed.release_id == cut.RELEASE_ID
    assert (
        parsed.output_json
        == paths.reform_validation
        == (paths.cut / "build" / "reform_validation.json")
    )


def test_the_national_step_builds_into_the_folder_with_the_us_layout(tmp_path):
    """The national step's ``--out`` is ``paths.cut`` itself: the build record
    at its top, the dataset in ``artifacts/``, every other file in ``build/``
    and the assembled release in ``releases/<release>/``."""

    sources = {s.key: s for s in cut.load_input_sources()}
    paths = _paths(tmp_path)
    argv = cut.national_argv(
        paths,
        python="py",
        spine_sha256="b" * 64,
        sources=sources,
        reference=_reference(paths),
        dry_run=False,
    )
    assert argv[argv.index("--out") + 1] == str(paths.cut)
    assert paths.candidate_h5 == paths.cut / "artifacts" / f"{cut.CANDIDATE_NAME}.h5"
    assert paths.score_receipt == paths.cut / "build" / "score_vs_reference.json"
    assert paths.release_dir == paths.cut / "releases" / cut.RELEASE_ID


def test_score_argv_names_only_flags_the_scorer_declares(tmp_path, capsys):
    paths = _paths(tmp_path)
    argv = cut.score_argv(
        paths, python="py", candidate_sha256="f" * 64, reference=_reference(paths)
    )
    with pytest.raises(SystemExit):
        _tool("score_uk_national_candidate").main(["--help"])
    help_text = capsys.readouterr().out
    for flag in (a for a in argv[2:] if a.startswith("--")):
        assert flag in help_text


def test_the_upload_step_hands_the_build_to_the_publication_command(tmp_path):
    """The upload is the build-folder publisher, which decides from the
    build's verification report whether it becomes current; the driver names
    no --make-current and no --promote."""

    paths = _paths(tmp_path)
    for required in (False, True):
        argv = cut.upload_argv(paths, python="py", require_collector_record=required)
        assert argv[:3] == ["py", "-m", "microcosm.build.release_publication"]
        args = release_publication._parser().parse_args(argv[3:])
        assert args.release_dir == paths.release_dir
        assert args.repo_id == cut.PUBLISH_REPO
        # The assembler leaves the dataset and its calibration in the build
        # folder's artifacts/, outside the release directory.
        assert args.artifact_root == paths.cut / "artifacts"
        assert not args.make_current and not args.promote
        assert not args.preflight_only
        assert args.require_collector_record is required


def test_next_steps_text_names_py_certify_build(tmp_path):
    """After a build, the runner names policyengine.py's own certification
    command, run from a policyengine.py checkout, and no Microcosm tool; the
    driver uploads and promotes the build itself, so it prints no promotion."""

    paths = _paths(tmp_path)
    text = cut.next_steps_text(paths, ASSEMBLED_BUILD)

    assert (
        "python scripts/bundle.py certify-build --country uk "
        f"--national-build {ASSEMBLED_BUILD} --local-area-build <local-area build>"
    ) in text
    assert "from a policyengine.py checkout" in text
    assert "promote" not in text
    assert "tools/certify_uk" not in text


def _releases_json(
    tmp_path: Path, builds: Mapping[str, bool], *, current: str | None = None
) -> Path:
    """A ``releases.json`` listing ``builds`` (name: withdrawn) of the release,
    with ``current`` as its current build."""

    path = tmp_path / "releases.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "default": cut.RELEASE_ID,
                "releases": {
                    cut.RELEASE_ID: {
                        "role": "national",
                        "current": current,
                        "builds": {
                            build: {
                                "published_at": "2026-11-26T00:00:00Z",
                                "withdrawn": withdrawn,
                            }
                            for build, withdrawn in builds.items()
                        },
                    }
                },
            }
        )
    )
    return path


@pytest.mark.parametrize(
    ("listed", "current", "state"),
    [
        ({}, None, (False, False)),
        ({"uk-frs-calibration-attempt-other": False}, None, (False, False)),
        ({ASSEMBLED_BUILD: False}, None, (True, False)),
        ({ASSEMBLED_BUILD: False}, ASSEMBLED_BUILD, (True, True)),
        # A withdrawn build stays listed, and uploading it again changes nothing.
        ({ASSEMBLED_BUILD: True}, None, (True, False)),
    ],
)
def test_a_build_is_uploaded_once_releases_json_lists_it(
    tmp_path, listed, current, state
):
    """The upload step's done-check, and whether the upload made the build
    current: what the release's ``releases.json`` says of the build."""

    record = _releases_json(tmp_path, listed, current=current)
    requests = []

    def hub_download(**request):
        requests.append(request)
        return str(record)

    assert cut.upload_state(ASSEMBLED_BUILD, hub_download=hub_download) == state
    assert requests == [
        {
            "repo_id": cut.PUBLISH_REPO,
            "filename": "releases.json",
            "repo_type": "dataset",
        }
    ]


# --------------------------------------------------------------------------- #
# Fetching: verified or absent, and idempotent                                  #
# --------------------------------------------------------------------------- #


class FakeHub:
    """Serves files and zips from memory and counts downloads."""

    def __init__(self, root: Path, files: dict[str, bytes]) -> None:
        self.root = root
        self.files = files
        self.downloads = 0

    def hf_file(self, *, repo_id, repo_type, filename, revision, local_dir=None):
        self.downloads += 1
        if filename not in self.files:
            raise FileNotFoundError(f"404 {filename}")
        path = (local_dir or self.root / "hub") / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[filename])
        return path

    def url(self, url, dest):
        self.downloads += 1
        dest.write_bytes(self.files[url])
        return dest


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(f"UKDA-0000-tab/tab/{name}", data)
    return buffer.getvalue()


def _zip_source(members: dict[str, bytes], *, pins=None) -> cut.InputSource:
    pins = pins or {name: _sha(data) for name, data in members.items()}
    return cut.InputSource(
        key="survey",
        kind="hf_zip_members",
        directory="survey",
        files=tuple(cut.PinnedFile(name, pins[name]) for name in members),
        repo_id="org/repo",
        repo_type="model",
        revision="r",
        filename="survey.zip",
    )


member_maps = st.dictionaries(
    st.from_regex(r"[a-z]{1,8}\.tab", fullmatch=True),
    st.binary(max_size=256),
    min_size=1,
    max_size=4,
)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)
@given(members=member_maps)
def test_a_matching_archive_installs_once(tmp_path_factory, members):
    root = tmp_path_factory.mktemp("fetch")
    hub = FakeHub(root, {"survey.zip": _zip(members)})
    source = _zip_source(members)
    first = cut.fetch_inputs([source], root / "inputs", downloader=hub)
    assert [r.status for r in first] == ["fetched"]
    for name, data in members.items():
        assert (root / "inputs/survey" / name).read_bytes() == data
    downloads = hub.downloads
    second = cut.fetch_inputs([source], root / "inputs", downloader=hub)
    assert [r.status for r in second] == ["present"]
    assert hub.downloads == downloads


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)
@given(members=member_maps, data=st.data())
def test_a_file_that_misses_its_pin_is_never_installed(tmp_path_factory, members, data):
    root = tmp_path_factory.mktemp("fetch")
    victim = data.draw(st.sampled_from(sorted(members)))
    pins = {name: _sha(value) for name, value in members.items()}
    pins[victim] = _sha(members[victim] + b"tampered")
    hub = FakeHub(root, {"survey.zip": _zip(members)})
    result = cut.fetch_inputs(
        [_zip_source(members, pins=pins)], root / "inputs", downloader=hub
    )
    assert result[0].status == "refused"
    assert not (root / "inputs/survey" / victim).exists()
    assert not list((root / "inputs").rglob("*.partial"))


def test_a_corrupted_installed_file_is_replaced_not_trusted(tmp_path):
    members = {"a.tab": b"alpha", "b.tab": b"beta"}
    hub = FakeHub(tmp_path, {"survey.zip": _zip(members)})
    source = _zip_source(members)
    cut.fetch_inputs([source], tmp_path / "inputs", downloader=hub)
    installed = tmp_path / "inputs/survey/a.tab"
    installed.write_bytes(b"ALPHA")  # same size, different bytes and mtime
    result = cut.fetch_inputs([source], tmp_path / "inputs", downloader=hub)
    assert result[0].status == "fetched"
    assert installed.read_bytes() == b"alpha"


def test_a_missing_upload_is_reported_with_its_note(tmp_path):
    source = cut.InputSource(
        key="nts",
        kind="hf_zip_members",
        directory="nts",
        files=(cut.PinnedFile("trip.tab", "0" * 64),),
        repo_id="org/repo",
        repo_type="model",
        filename="nts.zip",
        upload_note="upload nts.zip",
    )
    result = cut.fetch_inputs(
        [source], tmp_path / "inputs", downloader=FakeHub(tmp_path, {})
    )
    assert result[0].status == "missing"
    assert "upload nts.zip" in result[0].detail


def test_files_hosted_nowhere_yet_are_refused_unless_placed_by_hand(tmp_path):
    """A source pinned but hosted nowhere yet, as the conditioned supports
    were before the build-inputs repository held them (microcosm#931): fetch
    refuses it with its note, and keeps files an operator placed in the
    inputs once they match their pins."""

    data = {"a.npz": b"alpha support", "b.npz": b"beta support"}
    source = cut.InputSource(
        key="atomic_area_supports",
        kind="hf_files",
        directory="atomic_area_supports",
        files=tuple(
            cut.PinnedFile(name, _sha(value), len(value))
            for name, value in data.items()
        ),
        upload_note="the location is named later",
    )
    hub = FakeHub(tmp_path, {})
    (refused,) = cut.fetch_inputs([source], tmp_path / "inputs", downloader=hub)
    assert refused.status == "refused"
    assert "no repository is named for these files yet" in refused.detail
    assert "the location is named later" in refused.detail
    assert hub.downloads == 0
    placed = tmp_path / "inputs/atomic_area_supports"
    placed.mkdir(parents=True)
    (placed / "a.npz").write_bytes(data["a.npz"])
    (placed / "b.npz").write_bytes(b"not the pinned support")
    (still,) = cut.fetch_inputs([source], tmp_path / "inputs", downloader=hub)
    assert still.status == "refused"
    (placed / "b.npz").write_bytes(data["b.npz"])
    (present,) = cut.fetch_inputs([source], tmp_path / "inputs", downloader=hub)
    assert present.status == "present"
    assert hub.downloads == 0


def test_the_archive_digest_is_checked_when_pinned(tmp_path):
    members = {"a.tab": b"alpha"}
    source = _zip_source(members)
    pinned = cut.InputSource(**{**source.__dict__, "archive_sha256": "0" * 64})
    hub = FakeHub(tmp_path, {"survey.zip": _zip(members)})
    result = cut.fetch_inputs([pinned], tmp_path / "inputs", downloader=hub)
    assert result[0].status == "refused"
    assert "survey.zip hashes to" in result[0].detail


# --------------------------------------------------------------------------- #
# Resumability: each step runs once, and nothing is overwritten                 #
# --------------------------------------------------------------------------- #


BUILD_ROW = "d" * 64


def _spine_part(*, stopped_at: str | None = None) -> str:
    """The household base's own part file, as the spine build writes it beside
    its H5 (2.1 · 1): finished, stopped at ``stopped_at`` or not stopped."""

    return json.dumps(
        {"parts": [{"part": "spine", "finished": True, "stopped_at": stopped_at}]}
    )


def _spine_part_path(h5: Path) -> Path:
    return h5.with_suffix(".spine.check_results.json")


class FakeBuild:
    """Stands in for the five tools: writes what each step writes."""

    def __init__(
        self,
        paths: cut.CutPaths,
        fail: set[str] | None = None,
    ) -> None:
        self.paths = paths
        self.calls: list[str] = []
        self.argv: dict[str, list[str]] = {}
        self.env: dict[str, dict[str, str]] = {}
        self.fail = fail or set()
        #: Builds the fake publisher listed, as ``releases.json`` would.
        self.published: list[str] = []
        #: The build the fake publisher made current, as ``releases.json``
        #: would name it.
        self.current: str | None = None
        #: The run IDs the fake stage command staged the build under.
        self.staged: list[str] = []
        #: The verification report's groups, and whether it names a release
        #: candidate.
        self.build_group = "passed"
        self.promotion_group = "passed"
        self.release_candidate = True
        #: The upload's exit code: 3 stands for an upload that made the build
        #: current while the collector didn't accept its releases-record.
        self.upload_code = 0
        #: Whether the upload leaves releases.json listing the build.
        self.upload_lists = True
        #: Whether verification exits 1 without writing a report, as a crash
        #: does.
        self.verify_writes_nothing = False

    def _report(self, **payload) -> str:
        """A gate report."""

        return json.dumps(payload)

    def __call__(
        self, argv: list[str], cwd: Path, log_path: Path, env: dict[str, str]
    ) -> int:
        tool = Path(argv[1]).name if argv[1] != "-m" else argv[2]
        step = {
            "build_uk_frs_spine.py": "spine",
            "build_uk_full.py": "national-dry-run"
            if "--dry-run" in argv
            else "national",
            "score_uk_national_candidate.py": "score",
            "validate_uk_reforms.py": "reform-validation",
            "certify_build.py": "certify",
            "microcosm.build.build_verification": "verify",
            "microcosm.build.build_folder_staging": "stage",
            "microcosm.build.release_publication": "upload",
        }[tool]
        self.calls.append(step)
        self.argv[step] = argv
        self.env[step] = env
        if step in self.fail:
            return 1
        return getattr(self, step.replace("-", "_"))(log_path) or 0

    def spine(self, log_path):
        h5 = self.paths.spine_h5
        h5.write_bytes(b"spine")
        h5.with_name(h5.name + ".sha256").write_text(f"{_sha(b'spine')}  {h5.name}\n")
        h5.with_suffix(".build.json").write_text("{}")
        h5.with_suffix(".spine_gates.json").write_text(self._report(shippable=True))
        _spine_part_path(h5).write_text(_spine_part())

    def national_dry_run(self, log_path):
        log_path.write_text('{"dry_run": true}')

    def national(self, log_path):
        # The build folder the national step is given as --out: the dataset
        # in artifacts/, the build record at the top, every other file in
        # build/.
        argv = self.argv["national"]
        folder = Path(argv[argv.index("--out") + 1])
        files = folder / "build"
        (folder / "artifacts").mkdir(parents=True)
        files.mkdir(parents=True)
        (folder / "artifacts" / f"{cut.CANDIDATE_NAME}.h5").write_bytes(b"candidate")
        for name in (
            "calibration_diagnostics.json",
            "national_target_registry.json",
            "national_contract_registry.json",
        ):
            (files / name).write_text("{}")
        (files / f"{cut.CANDIDATE_NAME}.terminal_gates.json").write_text(self._report())
        (files / f"{cut.CANDIDATE_NAME}.calibration.check_results.json").write_text(
            "{}"
        )
        (folder / "build_record.json").write_text(
            json.dumps({"artifacts": {"staging_h5": {"sha256": _sha(b"candidate")}}})
        )
        (files / "logbook-spool").mkdir()
        (files / "logbook-spool" / f"{BUILD_ROW}.json").write_text("{}")

    def _reference(self) -> dict:
        record = json.loads(self.paths.reference_record.read_text())
        return {key: record[key] for key in ("release", "build", "sha256")}

    def score(self, log_path):
        self.paths.score_receipt.write_text(
            json.dumps(
                {
                    "artifacts": {"candidate": {"sha256": _sha(b"candidate")}},
                    "reference": self._reference(),
                    "evaluation": {"schema_version": 2},
                }
            )
        )

    def reform_validation(self, log_path):
        write_complete_uk_reform_validation(
            self.paths.reform_validation, dataset_sha256=_sha(b"candidate")
        )

    def certify(self, log_path):
        # What tools/certify_build.py writes for a UK build: the release-cut
        # report and the certification record in build/, then the assembled
        # release folder with the record in it. It prints the certification's
        # summary, then the assembly's, never a tag.
        argv = self.argv["certify"]
        assert argv[2:] == [str(self.paths.cut)]
        self.paths.release_cut_gates.write_text(self._report(shippable=True))
        validation = self.paths.reform_validation
        record = json.dumps(
            {
                "kind": "microcosm_release_certification",
                "certified": True,
                "dataset": {"sha256": _sha(b"candidate")},
                "comparison": {"reference": self._reference()},
                "reform_validation": {
                    "filename": validation.name,
                    "sha256": _sha(validation.read_bytes())
                    if validation.exists()
                    else None,
                },
            }
        )
        self.paths.certification.write_text(record)
        self.paths.release_dir.mkdir(parents=True)
        (self.paths.release_dir / "release_manifest.json").write_text("{}")
        (self.paths.release_dir / "release_certification.json").write_text(record)
        log_path.write_text(
            json.dumps({"certified": True, "build": ASSEMBLED_BUILD})
            + "\nassembling...\n"
            + json.dumps(
                {
                    "release_id": cut.RELEASE_ID,
                    "release": cut.RELEASE_ID,
                    "build": ASSEMBLED_BUILD,
                    "release_dir": str(self.paths.release_dir),
                },
                indent=2,
            )
        )

    def verify(self, log_path):
        """What ``microcosm-verify-release-build`` writes: the report in the
        release folder, listed in its release manifest; exit 1 when it fails."""

        argv = self.argv["verify"]
        if self.verify_writes_nothing:
            return 1
        checks = argv[argv.index("--checks") + 1 :] if "--checks" in argv else []
        promotion_mode = build_verification.parse_check_group_modes(checks).promotion
        # The report names the part files it read, as a real report's check
        # results do.
        given = {
            argv[index + 1]: _sha(Path(argv[index + 1]).read_bytes())
            for index, word in enumerate(argv)
            if word == "--part-results"
        }
        promotion_group = "failed" if promotion_mode == "skip" else self.promotion_group
        verdict = (
            "passed"
            if self.build_group == promotion_group == "passed"
            and self.release_candidate
            else "failed"
        )
        report = {
            "release": cut.RELEASE_ID,
            "build": ASSEMBLED_BUILD,
            "fixture_given": given,
            "verified_at": VERIFIED_AT,
            "verdict": verdict,
            "release_candidate": self.release_candidate,
            "groups": {
                "build": {
                    "mode": "enforce",
                    "verdict": self.build_group,
                    "blocking": [],
                },
                "promotion": {
                    "mode": promotion_mode,
                    "verdict": promotion_group,
                    "blocking": [],
                },
            },
        }
        text = json.dumps(report)
        release_dir = self.paths.release_dir
        (release_dir / "verification_report.json").write_text(text)
        (release_dir / "release_manifest.json").write_text(
            json.dumps(
                {
                    "release": cut.RELEASE_ID,
                    "build": ASSEMBLED_BUILD,
                    "artifacts": {
                        "verification_report": {
                            "role": "verification_report",
                            "path": "verification_report.json",
                            "sha256": _sha(text.encode()),
                            "repo_id": cut.PUBLISH_REPO,
                        }
                    },
                }
            )
        )
        return 0 if verdict == "passed" else 1

    def stage(self, log_path):
        argv = self.argv["stage"]
        assert "--run-id" not in argv
        self.staged.append(f"{ASSEMBLED_BUILD}-v{VERIFIED_RUN_STAMP}")

    def upload(self, log_path):
        if not self.upload_lists:
            return self.upload_code
        self.published.append(ASSEMBLED_BUILD)
        report = json.loads(
            (self.paths.release_dir / "verification_report.json").read_text()
        )
        if report["verdict"] == "passed":
            self.current = ASSEMBLED_BUILD
        return self.upload_code


@pytest.fixture(autouse=True)
def _recorded_reference_stands(monkeypatch):
    """The certify step and status re-read the recorded build's standing on
    the Hub; it stands unless a test withdraws it."""

    monkeypatch.setattr(cut, "uk_cut_reference_withdrawal", lambda reference: None)


#: When the fake verification verified the build, and the staged run ID's
#: stamp it gives.
VERIFIED_AT = "2026-11-26T12:00:00Z"
VERIFIED_RUN_STAMP = "20261126T120000Z"


@pytest.fixture
def fake_hub(monkeypatch):
    """The Hub as the fake stage and upload commands left it: the staged
    bundle's report and ``releases.json``. Returns a setter for the fake."""

    from microcosm.build import build_folder_staging

    holder: dict[str, FakeBuild] = {}

    def staged_report_state(folder, *, run_id, repository=None):
        return "same_report" if run_id in holder["fake"].staged else "absent"

    def upload_state(build, *, hub_download=None):
        fake = holder["fake"]
        return build in fake.published, fake.current == build

    monkeypatch.setattr(
        build_folder_staging, "staged_report_state", staged_report_state
    )
    monkeypatch.setattr(cut, "upload_state", upload_state)
    return lambda fake: holder.__setitem__("fake", fake)


def _runner(tmp_path, fake=None, *, reference=True):
    paths = _paths(tmp_path)
    if reference:
        _reference(paths)
    fake = fake or FakeBuild(paths)
    sources = {s.key: s for s in cut.load_input_sources()}
    runner = cut.Runner(
        paths=paths, sources=sources, python="py", execute=fake, log=lambda _: None
    )
    return runner, fake


def _all(runner):
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    cut.run_score(runner)
    cut.run_reform_validation(runner)
    return cut.run_certify(runner)


def test_certification_chains_on_the_national_build_row(tmp_path):
    """The national build chains on the given row; certification, run on the
    build folder, chains on the build's own row, which certification rows
    beside it never replace."""
    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest="a" * 64)
    cut.run_score(runner)
    national = fake.argv["national"]
    assert national[national.index("--logbook-prev-row-digest") + 1] == "a" * 64
    spool = runner.paths.cut / "build" / "logbook-spool"
    for index in range(2):
        (spool / f"{index:064x}.json").write_text(
            json.dumps({"pipeline": "uk-frs-release-certification"})
        )
    assert cut.national_logbook_row(runner.paths) == BUILD_ROW
    cut.run_reform_validation(runner)
    cut.run_certify(runner)
    assert fake.argv["certify"][2:] == [str(runner.paths.cut)]


@pytest.mark.parametrize("rows", [0, 2])
def test_certification_needs_exactly_one_build_row(tmp_path, rows):
    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    cut.run_score(runner)
    spool = runner.paths.cut / "build" / "logbook-spool"
    for row in spool.glob("*.json"):
        row.unlink()
    for index in range(rows):
        (spool / f"{index:064x}.json").write_text("{}")
    with pytest.raises(cut.CutError, match=f"holds {rows} Logbook rows of the build"):
        cut.run_certify(runner)
    assert "certify" not in fake.calls


def test_a_complete_run_executes_each_step_once_and_resumes_to_nothing(tmp_path):
    runner, fake = _runner(tmp_path)
    summary = _all(runner)
    assert summary["build"] == ASSEMBLED_BUILD
    assert summary["release"] == cut.RELEASE_ID
    assert fake.calls == [
        "spine",
        "national-dry-run",
        "national",
        "score",
        "reform-validation",
        "certify",
    ]
    assert json.loads((runner.paths.cut / "assemble_summary.json").read_text()) == (
        summary
    )
    _all(runner)  # every done-check now passes
    assert len(fake.calls) == 6
    state = json.loads(runner.paths.state.read_text())
    assert {step: s["status"] for step, s in state["steps"].items()} == {
        step: "done"
        for step in (
            "spine",
            "national-dry-run",
            "national",
            "score",
            "reform-validation",
            "certify",
        )
    }


def _release_steps(runner, *, checks=(), staging=True, required=False):
    """The run's last steps, after certification, as ``all`` runs them."""

    return cut.run_release_steps(
        runner,
        ASSEMBLED_BUILD,
        checks=list(checks),
        staging=staging,
        require_collector_record=required,
    )


def test_all_ends_in_verify_stage_and_upload(tmp_path, monkeypatch, fake_hub, capsys):
    """``all`` runs, after certification, ``verify``, ``stage`` and ``upload``,
    with the builder's token, and records the outcome in its receipt; a rerun
    finds each done."""

    monkeypatch.setenv("HF_TOKEN", "hf-builder")
    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _main_runs_on(monkeypatch, runner)

    assert cut.main(["all", "--label", "test"]) == 0

    assert fake.calls[-3:] == ["verify", "stage", "upload"]
    verify = fake.argv["verify"]
    paths = runner.paths
    assert verify[:4] == [
        "py",
        "-m",
        "microcosm.build.build_verification",
        str(paths.release_dir),
    ]
    assert verify[verify.index("--artifact-root") + 1] == str(paths.artifacts)
    assert "--checks" not in verify
    assert fake.argv["stage"][:4] == [
        "py",
        "-m",
        "microcosm.build.build_folder_staging",
        str(paths.release_dir),
    ]
    assert "--require-collector-record" not in fake.argv["upload"]
    for step in ("verify", "stage", "upload"):
        assert fake.env[step]["HF_TOKEN"] == "hf-builder"
    receipt = json.loads(paths.receipt.read_text())
    assert receipt["build"] == ASSEMBLED_BUILD
    assert receipt["verdict"] == "passed"
    assert receipt["staged_run_id"] == f"{ASSEMBLED_BUILD}-v{VERIFIED_RUN_STAMP}"
    assert receipt["uploaded"] is True
    assert receipt["made_current"] is True
    assert "published" not in receipt
    state = json.loads(paths.state.read_text())["steps"]
    assert state["verify"]["status"] == "done"
    assert state["upload"]["status"] == "done"

    # A rerun finds every step done and runs none of them again.
    calls = len(fake.calls)
    assert cut.main(["all", "--label", "test"]) == 0
    assert len(fake.calls) == calls
    assert "made current" in capsys.readouterr().out


def _main_runs_on(monkeypatch, runner):
    """``main`` runs ``all`` with ``runner`` and its fake tools: nothing is
    fetched, the preflight passes, the reference is the recorded one, and the
    stage-1 comparison has nothing to compare."""

    monkeypatch.setattr(cut, "fetch_inputs", lambda *args, **kwargs: [])
    monkeypatch.setattr(cut, "_cut_paths", lambda args: runner.paths)
    monkeypatch.setattr(cut, "preflight", lambda args, paths: [])
    monkeypatch.setattr(cut, "Runner", lambda **kwargs: runner)
    monkeypatch.setattr(cut, "run_reference", lambda *args, **kwargs: None)
    monkeypatch.setattr(cut, "run_stage1", lambda *args, **kwargs: None)


def test_publish_option_is_refused(capsys):
    """Every run that finishes its build verifies, stages and uploads it, so
    the old option is refused by name, not taken as a request to publish."""

    with pytest.raises(SystemExit) as refused:
        cut._parse(["all", "--label", "test", "--publish"])
    assert refused.value.code == 2
    error = capsys.readouterr().err
    assert "--publish" in error
    assert "uploads" in error


@pytest.mark.parametrize(
    ("checks", "refused"),
    [
        ([], False),
        (["enforce"], False),
        (["promotion=skip"], False),
        (["build=enforce", "promotion=report"], False),
        (["report"], True),
        (["skip"], True),
        (["build=report"], True),
        (["build=skip", "promotion=enforce"], True),
    ],
)
def test_the_checks_option_needs_an_enforcing_build_mode(checks, refused, capsys):
    """UK builds always enforce their build checks; the promotion mode is
    any."""

    argv = ["all", "--label", "test", *(["--checks", *checks] if checks else [])]
    if refused:
        with pytest.raises(SystemExit):
            cut._parse(argv)
        assert "enforce" in capsys.readouterr().err
    else:
        assert cut._parse(argv).checks == checks


def test_a_failed_build_group_is_staged_and_not_uploaded(tmp_path, fake_hub):
    """Verification exits 1 when its report fails; the run goes on to stage
    the build with its report, and uploads nothing."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    fake.build_group = "failed"
    _all(runner)

    outcome = _release_steps(runner)

    assert fake.calls[-2:] == ["verify", "stage"]
    assert "upload" not in fake.calls
    assert outcome == {
        "verdict": "failed",
        "staged_run_id": f"{ASSEMBLED_BUILD}-v{VERIFIED_RUN_STAMP}",
        "uploaded": False,
        "made_current": False,
    }
    state = json.loads(runner.paths.state.read_text())["steps"]
    assert state["verify"] == {**state["verify"], "status": "done", "exit_code": 1}


def test_a_failed_report_is_staged_and_not_uploaded(tmp_path, fake_hub):
    """A report whose build group passed but names no release candidate is
    staged and not uploaded either."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    fake.release_candidate = False
    _all(runner)

    outcome = _release_steps(runner)

    assert "stage" in fake.calls and "upload" not in fake.calls
    assert outcome["uploaded"] is False and outcome["verdict"] == "failed"


def test_no_staging_still_uploads(tmp_path, fake_hub):
    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)

    outcome = _release_steps(runner, staging=False)

    assert fake.calls[-2:] == ["verify", "upload"]
    assert "stage" not in fake.calls
    assert outcome["staged_run_id"] is None
    assert outcome["uploaded"] is True and outcome["made_current"] is True


def test_a_skipped_promotion_is_uploaded_and_not_current(tmp_path, fake_hub):
    """``--checks promotion=skip`` reaches verification, whose report's
    promotion group then fails: the build is uploaded and not made current."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)

    outcome = _release_steps(runner, checks=["promotion=skip"])

    verify = fake.argv["verify"]
    assert verify[verify.index("--checks") + 1 :][:1] == ["promotion=skip"]
    assert fake.calls[-3:] == ["verify", "stage", "upload"]
    assert outcome["uploaded"] is True
    assert outcome["made_current"] is False


def _after_a_failed_upload(tmp_path, fake_hub):
    """A run whose upload failed after verification and staging."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)
    fake.fail = {"upload"}
    with pytest.raises(cut.CutError, match="upload exited 1"):
        _release_steps(runner)
    fake.fail = set()
    return runner, fake


def test_a_resumed_run_verifies_again_when_its_checks_change(tmp_path, fake_hub):
    """A run whose upload failed, resumed with ``--checks promotion=skip``,
    verifies the build again in that mode and uploads it, not current. Its
    first report, which ran the promotion checks, is not reused (review of
    tracker task 3.1 · 6, finding 1)."""

    runner, fake = _after_a_failed_upload(tmp_path, fake_hub)

    outcome = _release_steps(runner, checks=["promotion=skip"])

    assert fake.calls.count("verify") == 2
    verify = fake.argv["verify"]
    assert verify[verify.index("--checks") + 1 :] == ["promotion=skip"]
    assert outcome["uploaded"] is True
    assert outcome["made_current"] is False
    report = cut.verification_report(runner.paths)
    assert report["groups"]["promotion"]["mode"] == "skip"


def test_a_resumed_run_verifies_again_when_a_part_file_changes(tmp_path, fake_hub):
    """A part file whose bytes changed since verification read it is read
    again."""

    runner, fake = _after_a_failed_upload(tmp_path, fake_hub)
    part = (
        runner.paths.build_files
        / f"{cut.CANDIDATE_NAME}.calibration.check_results.json"
    )
    part.write_text('{"parts": []}')

    _release_steps(runner)

    assert fake.calls.count("verify") == 2
    assert cut.verification_report(runner.paths)["fixture_given"][str(part)] == _sha(
        b'{"parts": []}'
    )


def test_an_unchanged_resumed_run_keeps_its_verification(tmp_path, fake_hub):
    """Resumed with the same checks and part files, a run keeps its
    verification and only runs the upload again."""

    runner, fake = _after_a_failed_upload(tmp_path, fake_hub)

    outcome = _release_steps(runner)

    assert fake.calls.count("verify") == 1
    assert fake.calls.count("upload") == 2
    assert outcome["made_current"] is True


def test_an_uploaded_build_is_not_verified_again(tmp_path, fake_hub):
    """Once the build is uploaded, with the report its upload carries, a run
    resumed with other checks stops instead of verifying it again, and says
    why."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)
    _release_steps(runner)

    with pytest.raises(cut.CutError) as stopped:
        _release_steps(runner, checks=["promotion=skip"])

    assert f"build {ASSEMBLED_BUILD} is already uploaded" in str(stopped.value)
    assert "promotion checks: enforce when verified, skip now" in str(stopped.value)
    assert fake.calls.count("verify") == 1


def test_a_listed_build_whose_upload_failed_is_not_verified_again(tmp_path, fake_hub):
    """An upload that listed the build in releases.json and then failed its
    own check has still uploaded it: a run resumed with other checks is
    refused (exit 2) instead of verifying the listed build again, as the
    local-area build is (tracker task 3.1 · 7)."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)
    fake.upload_code = 1
    with pytest.raises(cut.CutError, match="upload exited 1"):
        _release_steps(runner)
    assert ASSEMBLED_BUILD in fake.published
    assert runner.state()["steps"]["upload"]["status"] == "failed"

    with pytest.raises(cut.CutError) as stopped:
        _release_steps(runner, checks=["promotion=skip"])

    assert f"build {ASSEMBLED_BUILD} is already uploaded" in str(stopped.value)
    assert fake.calls.count("verify") == 1


def test_a_verification_again_that_wrote_no_report_keeps_no_earlier_report(
    tmp_path, fake_hub
):
    """Verified again, a step that exits 1 without writing leaves the
    earlier report in the folder; it is not taken as the new one, so nothing
    is uploaded on it, and a rerun verifies again (review of tracker task
    3.1 · 6, finding 2)."""

    runner, fake = _after_a_failed_upload(tmp_path, fake_hub)
    fake.verify_writes_nothing = True

    with pytest.raises(cut.CutError, match="wrote no new verification report"):
        _release_steps(runner, checks=["promotion=skip"])
    assert fake.calls.count("upload") == 1

    fake.verify_writes_nothing = False
    outcome = _release_steps(runner, checks=["promotion=skip"])

    assert fake.calls.count("verify") == 3
    assert outcome["uploaded"] is True and outcome["made_current"] is False


def test_an_upload_that_leaves_the_build_unlisted_stops_the_run(tmp_path, fake_hub):
    """An upload that exits 0 while releases.json doesn't list the build stops
    the run saying so, not that the report kept the build from upload
    (review of tracker task 3.1 · 6, finding 3)."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)
    fake.upload_lists = False

    with pytest.raises(cut.CutError) as stopped:
        _release_steps(runner)

    assert f"releases.json does not list {ASSEMBLED_BUILD}" in str(stopped.value)
    assert "upload.log" in str(stopped.value)


def test_the_stage_step_stages_under_the_default_run_id(tmp_path, fake_hub):
    """No ``--run-id``: the bundle goes under ``<build>-v<verified_at>``, and a
    resumed run whose bundle is staged with this report skips the step."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)

    outcome = _release_steps(runner)

    assert "--run-id" not in fake.argv["stage"]
    assert outcome["staged_run_id"] == f"{ASSEMBLED_BUILD}-v{VERIFIED_RUN_STAMP}"
    assert fake.staged == [outcome["staged_run_id"]]
    _release_steps(runner)
    assert fake.calls.count("stage") == 1
    assert fake.calls.count("verify") == 1
    assert fake.calls.count("upload") == 1


def test_verification_reads_every_part_file_the_run_wrote(tmp_path, fake_hub):
    """The national build's, certification's and the spine's part files, as
    each step wrote them."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)
    paths = runner.paths
    for part in ("national_feed", "national", "national_release"):
        (
            paths.build_files / f"{cut.CANDIDATE_NAME}.{part}.check_results.json"
        ).write_text("{}")

    _release_steps(runner)

    verify = fake.argv["verify"]
    given = [
        verify[index + 1]
        for index, word in enumerate(verify)
        if word == "--part-results"
    ]
    assert given == [
        str(paths.build_files / f"{cut.CANDIDATE_NAME}.{part}.check_results.json")
        for part in ("calibration", "national_feed", "national", "national_release")
    ] + [str(cut.spine_check_results(paths.spine_h5))]


def test_an_unaccepted_releases_record_stops_a_modal_run(
    tmp_path, monkeypatch, fake_hub, capsys
):
    """With ``--require-collector-record`` (a run on Modal), an upload that made
    the build current while the collector didn't accept its releases-record
    exits 3: the step is done, the receipt says so, and the run exits 2,
    naming the command that resends the record from a build machine."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    fake.upload_code = 3
    _main_runs_on(monkeypatch, runner)

    code = cut.main(["all", "--label", "test", "--require-collector-record"])

    assert code == 2
    assert "--require-collector-record" in fake.argv["upload"]
    error = capsys.readouterr().err
    assert (
        f"microcosm-promote-release-build {cut.PUBLISH_REPO} {cut.RELEASE_ID} "
        f"{ASSEMBLED_BUILD}"
    ) in error
    state = json.loads(runner.paths.state.read_text())["steps"]
    assert state["upload"]["status"] == "done"
    assert state["upload"]["exit_code"] == 3
    receipt = json.loads(runner.paths.receipt.read_text())
    assert receipt["collector_record_accepted"] is False
    assert receipt["uploaded"] is True and receipt["made_current"] is True


@pytest.mark.parametrize(
    ("recorded", "required"),
    [
        # A Modal run stopped at its time limit while the upload waited for
        # the collector, after its commit made the build current.
        ({"status": "running", "argv": ["py"]}, True),
        # An upload whose check after the hand-over failed.
        ({"status": "failed", "exit_code": 1}, False),
        # A build that releases.json lists with no upload step recorded.
        (None, False),
    ],
    ids=["stopped", "failed", "not-recorded"],
)
def test_a_listed_build_whose_upload_did_not_finish_is_uploaded_again(
    tmp_path, fake_hub, recorded, required
):
    """A resumed run counts its upload done only once the upload step
    finished with an accepted code. A build that releases.json lists after an
    upload that stopped or failed goes to the upload command again, which
    checks it again and, on Modal, the collector's record of it (review round
    2 of tracker task 3.1 · 6)."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)
    fake.published.append(ASSEMBLED_BUILD)
    fake.current = ASSEMBLED_BUILD
    if recorded is not None:
        runner.record("upload", **recorded)
    fake.upload_code = 3 if required else 0

    outcome = _release_steps(runner, required=required)

    assert "upload" in fake.calls
    assert runner.state()["steps"]["upload"]["status"] == "done"
    assert outcome["uploaded"] is True and outcome["made_current"] is True
    assert ("collector_record_accepted" in outcome) is required


def test_a_finished_upload_is_not_run_again(tmp_path, fake_hub):
    """An upload step recorded done with a listed build is not run again, and
    one that ended with exit 3 keeps ``collector_record_accepted: False``."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)
    fake.published.append(ASSEMBLED_BUILD)
    fake.current = ASSEMBLED_BUILD
    runner.record("upload", status="done", exit_code=3)

    outcome = _release_steps(runner, required=True)

    assert "upload" not in fake.calls
    assert outcome["collector_record_accepted"] is False


def test_an_unread_releases_record_is_refused_with_its_reason():
    """A Hub read that fails, such as a dropped connection, stops the run with
    the driver's refusal naming the repository's releases.json, not with a
    traceback (review round 2 of tracker task 3.1 · 6)."""

    def hub_download(**_request):
        raise OSError("the connection dropped")

    with pytest.raises(cut.CutError, match="releases.json") as raised:
        cut.upload_state(ASSEMBLED_BUILD, hub_download=hub_download)
    assert cut.PUBLISH_REPO in str(raised.value)
    assert "the connection dropped" in str(raised.value)


def test_an_unread_staged_run_is_refused_with_its_reason(tmp_path, monkeypatch):
    """The stage step's done-check reads the staged-bundle repository; a read
    that fails stops the run with the driver's refusal (review round 2 of
    tracker task 3.1 · 6)."""

    from microcosm.build import build_folder_staging

    def staged_report_state(folder, *, run_id, repository=None):
        raise OSError("the connection dropped")

    monkeypatch.setattr(cut, "staged_run_id", lambda paths: "run-fixture")
    monkeypatch.setattr(
        build_folder_staging, "staged_report_state", staged_report_state
    )

    with pytest.raises(cut.CutError, match="staged/run-fixture/") as raised:
        cut.stage_done(_paths(tmp_path))
    assert "the connection dropped" in str(raised.value)


def test_a_build_machine_run_does_not_wait_for_the_collector(tmp_path, fake_hub):
    """Without the option the upload is given none and exit 3 is a failure of
    the step, as any code but 0; a build machine's event queue file retries
    a submission the collector didn't accept, and the upload command exits 0
    then."""

    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    _all(runner)

    outcome = _release_steps(runner)

    assert "--require-collector-record" not in fake.argv["upload"]
    assert "collector_record_accepted" not in outcome

    runner, fake = _runner(tmp_path / "again")
    fake_hub(fake)
    fake.upload_code = 3
    _all(runner)
    with pytest.raises(cut.CutError, match="upload exited 3"):
        _release_steps(runner)


@pytest.mark.parametrize(
    "failing", ["spine", "national", "score", "reform-validation", "certify"]
)
def test_a_failed_step_stops_the_run_and_a_rerun_resumes_there(tmp_path, failing):
    runner, fake = _runner(tmp_path)
    fake.fail = {failing}
    with pytest.raises(cut.CutError, match=f"{failing} exited 1"):
        _all(runner)
    assert json.loads(runner.paths.state.read_text())["steps"][failing]["status"] == (
        "failed"
    )
    before = list(fake.calls)
    fake.fail = set()
    if failing == "national":
        # The tool refuses an occupied --out; the runner moves the failed
        # attempt aside only when asked.
        (runner.paths.cut / "build").mkdir(parents=True, exist_ok=True)
        with pytest.raises(cut.CutError, match="--retry-national"):
            _all(runner)
        cut.run_national(runner, retry=True, logbook_prev_row_digest=None)
    _all(runner)
    assert fake.calls.count(failing) == before.count(failing) + 1
    # Steps that finished before the failure are not repeated.
    for done in fake.calls[: before.index(failing)]:
        assert fake.calls.count(done) == 1


def test_an_incomplete_spine_is_never_rebuilt_over(tmp_path):
    runner, fake = _runner(tmp_path)
    runner.paths.spine_dir.mkdir(parents=True)
    runner.paths.spine_h5.write_bytes(b"half a spine")
    with pytest.raises(cut.CutError, match="--retry-spine"):
        cut.run_spine(runner, staging_local_only=True)
    assert fake.calls == []
    assert runner.paths.spine_h5.read_bytes() == b"half a spine"


def test_retrying_the_national_run_keeps_the_failed_attempt(tmp_path):
    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    folder = runner.paths.cut
    (folder / "artifacts").mkdir()
    (folder / "artifacts" / f"{cut.CANDIDATE_NAME}.h5").write_bytes(b"half")
    (folder / "build").mkdir()
    (folder / "build" / "evidence.json").write_text("kept")
    (folder / "build_record.json").write_text("{}")
    with pytest.raises(cut.CutError, match="--retry-national"):
        cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    cut.run_national(runner, retry=True, logbook_prev_row_digest=None)
    aside = list(folder.glob("national.failed-*"))
    assert len(aside) == 1
    assert (aside[0] / "build" / "evidence.json").read_text() == "kept"
    assert (aside[0] / "artifacts" / f"{cut.CANDIDATE_NAME}.h5").read_bytes() == (
        b"half"
    )
    assert (aside[0] / "build_record.json").read_text() == "{}"
    # The spine and the reference stay; the fresh run fills the folder again.
    assert cut.spine_done(runner.paths)[0]
    assert runner.paths.reference_record.is_file()
    assert (folder / "artifacts" / f"{cut.CANDIDATE_NAME}.h5").read_bytes() == (
        b"candidate"
    )


def test_a_candidate_that_fits_worse_than_its_reference_is_certified(tmp_path):
    """The comparison is a report (microcosm#1095): no loss decides the cut."""

    runner, fake = _runner(tmp_path)
    original_score = fake.score

    def worse_score(log_path):
        original_score(log_path)
        receipt = json.loads(runner.paths.score_receipt.read_text())
        receipt["evaluation"]["losses"] = {
            "candidate_full_loss": 0.5,
            "reference_full_loss": 0.01,
        }
        runner.paths.score_receipt.write_text(json.dumps(receipt))

    _all(runner)
    runner.paths.score_receipt.unlink()
    fake.score = worse_score
    cut.run_score(runner)
    assert cut.score_done(runner.paths)[0]


def test_a_comparison_with_another_reference_is_redone_then_refused(tmp_path):
    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)

    def other_reference_score(log_path):
        runner.paths.score_receipt.write_text(
            json.dumps(
                {
                    "artifacts": {"candidate": {"sha256": _sha(b"candidate")}},
                    "reference": {
                        "release": cut.RELEASE_ID,
                        "build": "x",
                        "sha256": "0" * 64,
                    },
                    "evaluation": {"schema_version": 2},
                }
            )
        )

    fake.score = other_reference_score
    with pytest.raises(cut.CutError, match="another reference"):
        cut.run_score(runner)
    assert "certify" not in fake.calls


def test_a_cut_without_a_reference_builds_nothing_that_compares(tmp_path):
    runner, fake = _runner(tmp_path, reference=False)
    cut.run_spine(runner, staging_local_only=True)
    with pytest.raises(cut.CutError, match="no usable reference"):
        cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    assert fake.calls == ["spine"]


@given(
    prefix=st.lists(st.text(alphabet=st.characters(blacklist_characters="{}"))),
    tag=st.from_regex(r"[a-z0-9-]{1,40}", fullmatch=True),
)
def test_the_assembly_summary_is_found_after_any_log_noise(prefix, tag):
    text = "\n".join(prefix) + "\n" + json.dumps({"cut_tag": tag, "nested": {"a": 1}})
    assert cut._last_json_object(text)["cut_tag"] == tag


def test_status_reads_without_running_anything(tmp_path):
    paths = _paths(tmp_path)
    out = io.StringIO()
    with redirect_stdout(out):
        cut.status(paths)
    assert "todo spine" in out.getvalue()


def test_a_hosted_file_is_moved_into_place_not_copied(tmp_path):
    """A multi-gigabyte input must not occupy the disk twice."""

    data = b"facts"
    source = cut.InputSource(
        key="chronicle",
        kind="hf_files",
        directory="chronicle",
        files=(cut.PinnedFile("consumer_facts.jsonl", _sha(data)),),
        repo_id="org/inputs",
        repo_type="dataset",
        path_in_repo="chronicle-uk/abc",
    )
    hub = FakeHub(tmp_path, {"chronicle-uk/abc/consumer_facts.jsonl": data})
    result = cut.fetch_inputs([source], tmp_path / "inputs", downloader=hub)
    assert result[0].status == "fetched"
    installed = tmp_path / "inputs/chronicle/consumer_facts.jsonl"
    assert installed.read_bytes() == data
    leftovers = [
        p
        for p in (tmp_path / "inputs").rglob("*")
        if p.is_file() and p != installed and p.name != ".verified.json"
    ]
    assert leftovers == []


def test_a_failed_dry_run_is_rerun(tmp_path):
    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    fake.fail = {"national-dry-run"}
    with pytest.raises(cut.CutError, match="national-dry-run exited 1"):
        cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    fake.fail = set()
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    assert fake.calls.count("national-dry-run") == 2
    assert fake.calls.count("national") == 1


def test_a_retried_spine_keeps_the_failure_report(tmp_path):
    """A gate-blocked spine writes its report before any H5; the
    builder deletes sidecars on start, so a retry must move the attempt."""

    runner, fake = _runner(tmp_path)
    paths = runner.paths
    paths.spine_dir.mkdir(parents=True)
    report = paths.spine_h5.with_suffix(".spine_gates.json")
    report.write_text('{"shippable": false}')
    with pytest.raises(cut.CutError, match="--retry-spine"):
        cut.run_spine(runner, staging_local_only=True)
    assert fake.calls == [] and report.exists()
    cut.run_spine(runner, staging_local_only=True, retry=True)
    kept = list(paths.cut.glob("spine.failed-*/" + report.name))
    assert len(kept) == 1 and '"shippable": false' in kept[0].read_text()
    assert cut.spine_done(paths)[0]


def test_a_spine_is_done_once_its_own_checks_finished_without_a_stop(tmp_path):
    """The spine step's completion reads the household base's own part file
    (2.1 · 1) in place of ``spine_gates.json``'s verdict: a spine whose part
    file is missing, or stopped at a stage, is not done, whatever its
    ``spine_gates.json`` says."""
    runner, _ = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    paths = runner.paths
    part = _spine_part_path(paths.spine_h5)
    assert cut.spine_done(paths)[0]
    part.write_text(_spine_part(stopped_at="spine.transferred"))
    assert cut.spine_done(paths) == (False, "spine checks stopped at spine.transferred")
    part.write_text(json.dumps({"parts": [{"part": "spine", "finished": False}]}))
    assert cut.spine_done(paths) == (False, "spine checks did not finish")
    part.unlink()
    assert cut.spine_done(paths) == (
        False,
        f"spine check results {part.name} are missing",
    )


def test_a_national_build_is_done_once_its_calibration_part_file_exists(tmp_path):
    """The national step's completion reads the calibration part file the
    national build writes (2.1 · 1) in place of ``terminal_gates.json``."""
    runner, _ = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    files = runner.paths.build_files
    (files / f"{cut.CANDIDATE_NAME}.terminal_gates.json").unlink()
    assert cut.national_done(runner.paths)[0]
    part = files / f"{cut.CANDIDATE_NAME}.calibration.check_results.json"
    part.unlink()
    done, detail = cut.national_done(runner.paths)
    assert not done
    assert detail == f"{part.relative_to(runner.paths.cut)} is missing"


def test_retried_score_and_certification_keep_the_earlier_evidence(tmp_path):
    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    receipt = runner.paths.score_receipt
    receipt.write_text('{"evaluation": {"schema_version": 1, "verdict": "failed"}}')
    cut.run_score(runner)
    files = runner.paths.cut / "build"
    kept = list(files.glob("score_vs_reference.json.superseded-*"))
    assert len(kept) == 1 and "failed" in kept[0].read_text()
    certification = files / f"{cut.CANDIDATE_NAME}.release_certification.json"
    certification.write_text('{"shippable": false}')
    cut.run_reform_validation(runner)
    cut.run_certify(runner)
    kept = list(files.glob(f"{certification.name}.superseded-*"))
    assert len(kept) == 1 and "false" in kept[0].read_text()
    assert cut.certify_done(runner.paths)[0]


def _through_the_score(runner) -> None:
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    cut.run_score(runner)


def test_an_incomplete_reform_validation_is_redone_and_kept(tmp_path):
    runner, fake = _runner(tmp_path)
    _through_the_score(runner)
    validation = runner.paths.reform_validation
    validation.write_text('{"schema_version": 1, "reforms": []}')
    assert not cut.reform_validation_done(runner.paths)[0]
    cut.run_reform_validation(runner)
    kept = list(validation.parent.glob("reform_validation.json.superseded-*"))
    assert len(kept) == 1 and '"reforms": []' in kept[0].read_text()
    assert cut.reform_validation_done(runner.paths)[0]
    assert fake.calls.count("reform-validation") == 1
    cut.run_reform_validation(runner)  # done: not run again
    assert fake.calls.count("reform-validation") == 1


def test_a_reform_validation_of_another_candidate_is_not_done(tmp_path):
    runner, _ = _runner(tmp_path)
    _through_the_score(runner)
    write_complete_uk_reform_validation(
        runner.paths.reform_validation, dataset_sha256="0" * 64
    )
    done, detail = cut.reform_validation_done(runner.paths)
    assert not done and "0" * 64 in detail


def test_a_reform_validation_of_another_release_is_not_done(tmp_path):
    runner, _ = _runner(tmp_path)
    _through_the_score(runner)
    write_complete_uk_reform_validation(
        runner.paths.reform_validation,
        dataset_sha256=_sha(b"candidate"),
        release_id="another-release",
    )
    done, detail = cut.reform_validation_done(runner.paths)
    assert not done and "another-release" in detail


def test_a_reform_validation_that_stays_incomplete_stops_the_cut(tmp_path):
    runner, fake = _runner(tmp_path)
    _through_the_score(runner)

    def incomplete(log_path):
        runner.paths.reform_validation.write_text('{"schema_version": 1}')

    fake.reform_validation = incomplete
    with pytest.raises(cut.CutError, match="reform validation is not complete"):
        cut.run_reform_validation(runner)
    with pytest.raises(cut.CutError):
        _all(runner)
    assert "certify" not in fake.calls


def test_a_certification_of_another_reform_validation_is_not_done(tmp_path):
    """A reform validation redone after assembly names other bytes than the
    certified release's record; certification assembles the release folder
    and refuses an existing one, so the step refuses before it runs."""
    runner, fake = _runner(tmp_path)
    _all(runner)
    assert cut.certify_done(runner.paths)[0]
    write_complete_uk_reform_validation(
        runner.paths.reform_validation,
        dataset_sha256=_sha(b"candidate"),
        dataset_filename="renamed.h5",
    )
    assert cut.reform_validation_done(runner.paths)[0]
    assert cut.certify_done(runner.paths) == (
        False,
        "certification names another reform validation",
    )
    with pytest.raises(
        cut.CutError, match="certification names another reform validation"
    ):
        cut.run_certify(runner)
    assert fake.calls.count("certify") == 1


def test_status_reports_the_reform_validation(tmp_path):
    runner, _ = _runner(tmp_path)
    _all(runner)
    out = io.StringIO()
    with redirect_stdout(out):
        cut.status(runner.paths)
    assert "done reform-validation: 7 reforms scored on the candidate" in (
        out.getvalue()
    )


def test_a_relative_work_dir_is_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = cut._parse(["status", "--label", "x", "--work-dir", "work",
                       "--previous-h5", "prev.h5"])  # fmt: skip
    assert args.work_dir == tmp_path.resolve() / "work"
    assert args.previous_h5 == tmp_path.resolve() / "prev.h5"


def test_a_stale_stage1_comparison_is_redone_and_kept(tmp_path):
    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    previous = tmp_path / "previous.h5"
    previous.write_bytes(b"previous")
    output = runner.paths.diagnostics / "stage1_comparison.json"

    def stage1(argv, cwd, log_path, env):
        fake.calls.append("stage1")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "artifacts": {
                        "candidate": {"sha256": _sha(b"candidate")},
                        "previous": {"sha256": _sha(previous.read_bytes())},
                    }
                }
            )
        )
        return 0

    runner.execute = stage1
    cut.run_stage1(runner, previous)
    cut.run_stage1(runner, previous)  # current: not rerun
    assert fake.calls.count("stage1") == 1
    previous.write_bytes(b"another promoted cut")
    cut.run_stage1(runner, previous)
    assert fake.calls.count("stage1") == 2
    assert len(list(output.parent.glob("stage1_comparison.json.superseded-*"))) == 1


def test_the_cache_never_trusts_bytes_it_did_not_hash(tmp_path):
    """Equal-length replacement with the mtime restored is still re-hashed."""

    import os

    data = b"original-bytes"
    path = tmp_path / "input.tab"
    path.write_bytes(data)
    pin = cut.PinnedFile("input.tab", _sha(data), len(data))
    cache = cut.VerifiedFiles(tmp_path / ".verified.json")
    assert cache.matches(path, pin)
    stat = path.stat()
    path.write_bytes(b"tampered-bytes")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_mtime_ns == stat.st_mtime_ns
    assert not cache.matches(path, pin)


# --------------------------------------------------------------------------- #
# The receipt                                                                  #
# --------------------------------------------------------------------------- #


def test_the_receipt_records_no_signing_key(tmp_path):
    """Reports are tied to the build by SHA-256, so a cut has no signer."""

    runner, _ = _runner(tmp_path)
    _all(runner)
    cut.write_receipt(runner, {"build": ASSEMBLED_BUILD, "uploaded": False})
    receipt = json.loads(runner.paths.receipt.read_text())
    assert "signing_key_sha256" not in receipt


# --------------------------------------------------------------------------- #
# Host checks: nothing specific to one machine unless the operator asks         #
# --------------------------------------------------------------------------- #


def test_no_reservation_is_checked_unless_configured(tmp_path):
    names = [check.name for check in cut.host_checks(tmp_path, min_free_gb=0)]
    assert "host reservation" not in names


def test_a_configured_reservation_tool_that_is_missing_fails(tmp_path):
    checks = cut.host_checks(
        tmp_path,
        min_free_gb=0,
        reservation_tool=tmp_path / "missing.py",
        reservation_caller="builder",
    )
    reservation = next(check for check in checks if check.name == "host reservation")
    assert not reservation.ok and reservation.blocking


@pytest.mark.parametrize("caller, allowed", [("builder", True), ("other", False)])
def test_the_reservation_tool_is_asked_about_the_caller(tmp_path, caller, allowed):
    tool = tmp_path / "reservation.py"
    tool.write_text(
        "import sys\n"
        "raise SystemExit(0 if sys.argv[1:] == ['allowed', 'builder'] else 1)\n"
    )
    checks = cut.host_checks(
        tmp_path, min_free_gb=0, reservation_tool=tool, reservation_caller=caller
    )
    reservation = next(check for check in checks if check.name == "host reservation")
    assert reservation.ok is allowed


@pytest.mark.parametrize(
    "flags", [["--reservation-tool", "r.py"], ["--reservation-caller", "builder"]]
)
def test_a_reservation_needs_both_its_tool_and_its_caller(flags):
    with pytest.raises(SystemExit):
        cut._parse(["preflight", "--label", "t", *flags])


def test_every_step_gets_the_hub_token(tmp_path, monkeypatch, fake_hub):
    monkeypatch.setenv("HF_TOKEN", "hf-under-test")
    runner, fake = _runner(tmp_path)
    fake_hub(fake)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    # Make the score step run, so its environment is seen too.
    runner.paths.score_receipt.unlink(missing_ok=True)
    cut.run_score(runner)
    cut.run_reform_validation(runner)
    cut.run_certify(runner)
    _release_steps(runner)
    assert {
        "spine",
        "national-dry-run",
        "national",
        "score",
        "reform-validation",
        "certify",
        "verify",
        "stage",
        "upload",
    } <= set(fake.env)
    assert all(env["HF_TOKEN"] == "hf-under-test" for env in fake.env.values())


def test_the_surface_check_is_told_where_the_facts_are(monkeypatch):
    seen = []
    monkeypatch.setattr(
        cut.subprocess,
        "run",
        lambda argv, **kw: (
            seen.append(kw["env"]) or cut.subprocess.CompletedProcess(argv, 0, "", "")
        ),
    )
    cut.contract_pin_check("py")
    cut.surfaces_check("py", Path("/facts"))
    assert len(seen) == 2
    assert seen[1]["CHRONICLE_UK_FACTS"] == "/facts"


# --------------------------------------------------------------------------- #
# Hub checks: the build's own emitter, with the real write-access check        #
# --------------------------------------------------------------------------- #


@pytest.fixture
def hub(monkeypatch):
    """A token and the Hub online. The checks ask the emitter, never ``HfApi``."""

    import huggingface_hub

    def no_hub_client(*args, **kwargs):
        raise AssertionError("the Hub checks list nothing on the Hub themselves")

    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(huggingface_hub, "HfApi", no_hub_client)


def _with_emitter(monkeypatch, emitter):
    started = []

    def start():
        started.append(True)
        return emitter

    # Where the build's own code has it, so a rename there fails here.
    monkeypatch.setattr(telemetry_emitter, "start_bundle_emitter", start)
    return started


def test_the_hub_checks_ask_the_builds_emitter(hub, monkeypatch):
    from test_support.microcosm_build.emitter import FakeEmitterClient

    emitter = FakeEmitterClient()
    started = _with_emitter(monkeypatch, emitter)
    checks = cut.hub_checks()
    # The emitter's publisher uses no release-staging branch, so none is checked.
    assert [c.name for c in checks] == [
        f"write {cut.PUBLISH_REPO}",
        f"write {cut.TELEMETRY_REPO}",
    ]
    assert all(c.ok for c in checks), checks
    assert emitter.calls.count("check_write_access") == 2 and emitter.closed
    assert started == [True]


def _read_only():
    from test_support.microcosm_build.emitter import FakeEmitterClient

    return FakeEmitterClient(
        write_access={
            "status": "checked",
            "credential": "present",
            "reachable": True,
            "can_write": False,
            "error_type": None,
        }
    )


def _outdated():
    from microcosm.build.telemetry_emitter import OutdatedEmitterClient

    return OutdatedEmitterClient("0.5.1")


@pytest.mark.parametrize(
    ("emitter", "message"),
    [(_read_only, "read-only"), (_outdated, "uv tool install --upgrade")],
)
def test_an_emitter_that_cannot_upload_refuses_preflight(
    hub, monkeypatch, emitter, message
):
    _with_emitter(monkeypatch, emitter())
    refused = [c for c in cut.hub_checks() if not c.ok]
    assert refused and all(message in c.detail for c in refused), refused


def test_an_offline_hub_refuses_before_any_emitter_starts(hub, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    started = _with_emitter(monkeypatch, None)
    (check,) = cut.hub_checks()
    assert not check.ok and "HF_HUB_OFFLINE" in check.detail
    assert started == []


def test_an_unexpected_hub_error_says_what_it_was(hub, monkeypatch):
    def start():
        raise RuntimeError("the emitter's spool is locked")

    monkeypatch.setattr(telemetry_emitter, "start_bundle_emitter", start)
    (check,) = cut.hub_checks()
    assert not check.ok
    assert check.detail == "RuntimeError: the emitter's spool is locked"


# --------------------------------------------------------------------------- #
# The reference: the current national build, resolved once per cut            #
# --------------------------------------------------------------------------- #


def _stub_evidence(reference, h5_path, output_dir):
    from test_support.microcosm_build.uk_cut_reference import stub_reference_evidence

    return stub_reference_evidence(reference, h5_path, output_dir)


def _reference_hub(tmp_path):
    from test_support.microcosm_build.uk_cut_reference import (
        UK_NATIONAL_RELEASE,
        UKReferenceHub,
    )

    hub = UKReferenceHub(tmp_path / "hub-root")
    hub.publish(UK_NATIONAL_RELEASE, REFERENCE_BUILD, dataset=b"current build")
    return hub


def test_the_reference_is_resolved_once_and_kept(tmp_path):
    runner, _ = _runner(tmp_path, reference=False)
    hub = _reference_hub(tmp_path)

    reference = cut.run_reference(
        runner, hub_download=hub, write_evidence=_stub_evidence
    )

    assert reference.build == REFERENCE_BUILD
    assert runner.paths.reference_h5(reference).read_bytes() == b"current build"
    assert cut.reference_done(runner.paths)[0]
    state = json.loads(runner.paths.state.read_text())["steps"]["reference"]
    assert state["status"] == "done" and state["reference"] == reference.label
    # A promotion after the fetch moves nothing in this cut.
    hub.publish(cut.RELEASE_ID, "uk-frs-calibration-attempt-later", dataset=b"newer")
    calls = len(hub.calls)
    assert (
        cut.run_reference(runner, hub_download=hub, write_evidence=_stub_evidence).build
        == REFERENCE_BUILD
    )
    assert len(hub.calls) == calls


def test_re_resolving_sets_the_reference_aside_and_moves_to_the_current_build(
    tmp_path,
):
    runner, _ = _runner(tmp_path, reference=False)
    hub = _reference_hub(tmp_path)
    cut.run_reference(runner, hub_download=hub, write_evidence=_stub_evidence)
    hub.publish(cut.RELEASE_ID, "uk-frs-calibration-attempt-later", dataset=b"newer")

    reference = cut.run_reference(
        runner, re_resolve=True, hub_download=hub, write_evidence=_stub_evidence
    )

    assert reference.build == "uk-frs-calibration-attempt-later"
    kept = list(runner.paths.cut.glob("reference.superseded-*"))
    assert len(kept) == 1 and (kept[0] / "reference.json").exists()


def test_an_unusable_reference_is_never_resolved_over(tmp_path):
    runner, _ = _runner(tmp_path)
    runner.paths.reference_h5(cut.cut_reference(runner.paths)).write_bytes(b"x")
    with pytest.raises(cut.CutError, match="--re-resolve-reference"):
        cut.run_reference(
            runner, hub_download=_reference_hub(tmp_path), write_evidence=_stub_evidence
        )


def test_a_hub_without_a_certified_current_build_stops_the_cut(tmp_path):
    from test_support.microcosm_build.uk_cut_reference import UKReferenceHub

    runner, _ = _runner(tmp_path, reference=False)
    hub = UKReferenceHub(tmp_path / "hub-root")
    hub.publish(
        cut.RELEASE_ID,
        REFERENCE_BUILD,
        dataset=b"current build",
        evidence={"kind": "uk_release_certification", "shippable": False},
    )
    with pytest.raises(cut.CutError, match="no reference to compare with"):
        cut.run_reference(runner, hub_download=hub, write_evidence=_stub_evidence)
    state = json.loads(runner.paths.state.read_text())["steps"]["reference"]
    assert state["status"] == "failed"


def test_a_certification_against_another_reference_is_not_done(tmp_path):
    runner, _ = _runner(tmp_path)
    _all(runner)
    assert cut.certify_done(runner.paths)[0]
    _reference(runner.paths, build="uk-frs-calibration-attempt-later", data=b"other")
    assert cut.score_done(runner.paths) == (
        False,
        "score receipt compared with another reference",
    )
    assert cut.certify_done(runner.paths) == (
        False,
        "certification names another reference",
    )


def test_a_cut_re_resolved_after_assembly_refuses_to_certify_over_its_release(
    tmp_path,
):
    """Once the build folder records another reference, its assembled release
    certifies the earlier comparison; certification assembles the release
    folder and refuses an existing one, so the step refuses before it runs
    and names what to move aside."""
    runner, fake = _runner(tmp_path)
    _all(runner)
    _reference(runner.paths, build="uk-frs-calibration-attempt-later", data=b"other")
    with pytest.raises(cut.CutError, match="certification names another reference"):
        cut.run_certify(runner)
    assert fake.calls.count("certify") == 1


def test_status_reads_a_state_that_recorded_the_old_assembly_step(tmp_path):
    """A state.json written when assembly was a step of its own still reads:
    status lists the certify step, which now assembles, and no assembly
    step."""
    runner, _ = _runner(tmp_path)
    _all(runner)
    state = json.loads(runner.paths.state.read_text())
    state["steps"]["assemble"] = {"status": "done", "argv": ["py", "assemble"]}
    runner.paths.state.write_text(json.dumps(state))
    out = io.StringIO()
    with redirect_stdout(out):
        cut.status(
            runner.paths, check_current=lambda release: {"build": REFERENCE_BUILD}
        )
    text = out.getvalue()
    assert f"done certify: certified and assembled {ASSEMBLED_BUILD}" in text
    assert "assemble:" not in text


def test_stage1_compares_with_the_cut_reference_by_default(tmp_path):
    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    seen = {}

    def stage1(argv, cwd, log_path, env):
        seen["argv"] = argv
        return 0

    runner.execute = stage1
    cut.run_stage1(runner, None)
    reference = cut.cut_reference(runner.paths)
    assert f"previous={runner.paths.reference_h5(reference)}" in seen["argv"]


def test_status_says_when_the_current_build_has_moved(tmp_path):
    runner, _ = _runner(tmp_path)
    out = io.StringIO()
    with redirect_stdout(out):
        cut.status(runner.paths, check_current=lambda release: {"build": "later"})
    text = out.getvalue()
    assert f"done reference: compared with {cut.RELEASE_ID}@{REFERENCE_BUILD}" in text
    assert "the current national build is now later" in text
    out = io.StringIO()
    with redirect_stdout(out):
        cut.status(
            runner.paths, check_current=lambda release: {"build": REFERENCE_BUILD}
        )
    assert "still the current national build" in out.getvalue()


def test_the_receipt_records_the_reference(tmp_path):
    runner, _ = _runner(tmp_path)
    _all(runner)
    cut.write_receipt(runner, {"build": ASSEMBLED_BUILD, "uploaded": False})
    receipt = json.loads(runner.paths.receipt.read_text())
    assert receipt["reference"]["build"] == REFERENCE_BUILD
    assert "incumbent_efrs" not in receipt["inputs"]


def test_the_cut_takes_its_input_mass_reference_from_its_own_reference(tmp_path):
    """The hosted enhanced-FRS totals are gone; certify reads the totals the
    reference step wrote from the cut's reference build (microcosm#1095)."""

    manifest = json.loads(cut.CUT_INPUTS.read_text())
    assert "input_mass_reference" not in {s["key"] for s in manifest["sources"]}
    assert "file_pins" not in manifest
    runner, _ = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    certify_build = _tool("certify_build")
    inputs = certify_build.uk_certification_inputs(
        certify_build.uk_cut_paths(runner.paths.cut)
    )
    assert inputs.input_mass_reference == runner.paths.reference_input_mass.resolve()


def test_a_reference_without_its_evidence_gets_it_written_not_re_resolved(tmp_path):
    runner, _ = _runner(tmp_path)
    runner.paths.reference_input_mass.unlink()
    assert not cut.reference_done(runner.paths)[0]

    reference = cut.run_reference(
        runner, hub_download=None, write_evidence=_stub_evidence
    )

    assert reference.build == REFERENCE_BUILD
    assert cut.reference_done(runner.paths)[0]


def test_a_resumed_cut_keeps_its_reference_s_own_evidence_again(tmp_path):
    """Round 2 of the review of microcosm#1574: a cut resolved before the
    record since the baseline began never kept its reference's evidence, and
    without it the chain would restart without a trace."""

    from microcosm.build.uk_runtime.cut_reference import (
        UK_CUT_REFERENCE_EVIDENCE_NAME,
    )
    from test_support.microcosm_build.uk_cut_reference import national_certification

    runner, _ = _runner(tmp_path, reference=False)
    hub = _reference_hub(tmp_path)
    reference = cut.run_reference(
        runner, hub_download=hub, write_evidence=_stub_evidence
    )
    kept = runner.paths.reference_dir / UK_CUT_REFERENCE_EVIDENCE_NAME
    original = kept.read_bytes()
    kept.unlink()
    runner.paths.reference_input_mass.unlink()

    again = cut.run_reference(runner, hub_download=hub, write_evidence=_stub_evidence)

    assert again.build == reference.build
    assert kept.read_bytes() == original
    assert cut.reference_done(runner.paths)[0]
    # A copy that no longer matches what the fetch checked is refused.
    kept.unlink()
    runner.paths.reference_input_mass.unlink()
    hub.publish(
        cut.RELEASE_ID,
        REFERENCE_BUILD,
        dataset=b"current build",
        evidence=national_certification(b"current build", note="rewritten"),
    )
    with pytest.raises(cut.CutError, match="no longer has the sha256"):
        cut.run_reference(runner, hub_download=hub, write_evidence=_stub_evidence)
    assert not kept.exists()


def test_a_reference_withdrawn_after_certification_stops_the_cut(tmp_path, monkeypatch):
    """Round 2 of the review of microcosm#1574: once the certification
    existed, a resumed cut skipped the check and went on to publish."""

    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    cut.run_score(runner)
    cut.run_reform_validation(runner)
    cut.run_certify(runner)
    assert cut.certify_done(runner.paths)[0]
    monkeypatch.setattr(
        cut,
        "uk_cut_reference_withdrawal",
        lambda reference: (
            f"{reference.label} has been withdrawn since the cut resolved it"
        ),
    )
    with pytest.raises(cut.CutError, match="withdrawn since the cut resolved it"):
        cut.run_certify(runner)
    with pytest.raises(cut.CutError, match="withdrawn since the cut resolved it"):
        _release_steps(runner)
    assert not {"verify", "stage", "upload"} & set(fake.calls)


def test_a_reference_withdrawn_since_the_fetch_stops_certification(
    tmp_path, monkeypatch
):
    """The review of microcosm#1574 (S2): the cut keeps its record, and a
    build withdrawn since it resolved it does not certify."""

    runner, fake = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    cut.run_score(runner)
    monkeypatch.setattr(
        cut,
        "uk_cut_reference_withdrawal",
        lambda reference: (
            f"{reference.label} has been withdrawn since the cut resolved it"
        ),
    )
    with pytest.raises(cut.CutError, match="withdrawn since the cut resolved it"):
        cut.run_certify(runner)
    assert "certify" not in fake.calls
    out = io.StringIO()
    with redirect_stdout(out):
        cut.status(
            runner.paths, check_current=lambda release: {"build": REFERENCE_BUILD}
        )
    assert "has been withdrawn since the cut resolved it" in out.getvalue()


def test_re_resolving_refuses_the_cut_s_own_candidate(tmp_path):
    """The review of microcosm#1574 (S1): after the cut's own promotion the
    line's current build is this candidate."""

    from test_support.microcosm_build.uk_cut_reference import UKReferenceHub

    runner, _ = _runner(tmp_path)
    cut.run_spine(runner, staging_local_only=True)
    cut.run_national(runner, retry=False, logbook_prev_row_digest=None)
    hub = UKReferenceHub(tmp_path / "hub-root")
    hub.publish(cut.RELEASE_ID, "uk-frs-calibration-attempt-mine", dataset=b"candidate")
    before = runner.paths.reference_record.read_text()
    with pytest.raises(cut.CutError, match="own candidate"):
        cut.run_reference(
            runner, re_resolve=True, hub_download=hub, write_evidence=_stub_evidence
        )
    # The recorded reference never moved.
    assert runner.paths.reference_record.read_text() == before
    assert not list(runner.paths.cut.glob("reference.superseded-*"))


def test_the_receipt_says_when_the_build_time_evaluation_is_superseded(tmp_path):
    """The review of microcosm#1574 (N8): after --re-resolve-reference the
    national step is not rerun, so its own comparison names the old build."""

    runner, _ = _runner(tmp_path)
    paths = runner.paths
    assert cut._build_time_evaluation(paths) is None
    (paths.cut / "build").mkdir(parents=True)
    recorded = cut.read_uk_cut_reference(paths.reference_record).label
    manifest = paths.cut / "build" / "rowwise_candidate_manifest.json"
    manifest.write_text(json.dumps({"evaluation": {"reference": recorded}}))
    assert cut._build_time_evaluation(paths) == {
        "reference": recorded,
        "superseded": False,
    }
    manifest.write_text(
        json.dumps({"evaluation": {"reference": f"{cut.RELEASE_ID}@earlier"}})
    )
    assert cut._build_time_evaluation(paths) == {
        "reference": f"{cut.RELEASE_ID}@earlier",
        "superseded": True,
    }


def test_a_pinned_reference_build_is_fetched_and_never_silently_moved(tmp_path):
    """The review of microcosm#1574 (S4): --reference-build pins a listed
    build; a cut that already compares with another keeps it unless the
    operator re-resolves."""

    from test_support.microcosm_build.uk_cut_reference import UKReferenceHub

    runner, _ = _runner(tmp_path, reference=False)
    hub = UKReferenceHub(tmp_path / "hub-root")
    hub.publish(cut.RELEASE_ID, "uk-frs-calibration-attempt-older", dataset=b"older")
    hub.publish(cut.RELEASE_ID, REFERENCE_BUILD, dataset=b"current build")
    reference = cut.run_reference(
        runner,
        build="uk-frs-calibration-attempt-older",
        hub_download=hub,
        write_evidence=_stub_evidence,
    )
    assert (reference.build, reference.selection) == (
        "uk-frs-calibration-attempt-older",
        "pinned",
    )
    with pytest.raises(
        cut.CutError, match="--re-resolve-reference with --reference-build"
    ):
        cut.run_reference(
            runner,
            build=REFERENCE_BUILD,
            hub_download=hub,
            write_evidence=_stub_evidence,
        )
    moved = cut.run_reference(
        runner,
        re_resolve=True,
        build=REFERENCE_BUILD,
        hub_download=hub,
        write_evidence=_stub_evidence,
    )
    assert (moved.build, moved.selection) == (REFERENCE_BUILD, "pinned")


# --------------------------------------------------------------------------- #
# The dense line's spine, built alone (microcosm#931)                           #
# --------------------------------------------------------------------------- #


def test_the_supports_path_follows_the_conditioned_register(monkeypatch):
    """The supports are hosted under their pins' fingerprint, so a re-pin of
    sources.yaml's conditioned register moves the path with no edit to the
    inputs manifest, and an older checkout still finds the files it pins."""

    supports = {s.key: s for s in cut.load_input_sources()}["atomic_area_supports"]
    pins = cut.conditioned_support_pins()
    fingerprint = _sha(
        json.dumps(pins, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    assert (supports.repo_id, supports.repo_type, supports.revision) == (
        cut.BUILD_INPUTS_REPO,
        "dataset",
        None,
    )
    assert supports.path_in_repo == f"atomic-area-supports/{fingerprint}"
    raw = next(
        s
        for s in json.loads(cut.CUT_INPUTS.read_text())["sources"]
        if s["key"] == "atomic_area_supports"
    )
    assert not re.search(r"[0-9a-f]{64}", json.dumps(raw))
    repinned = {name: {**pin, "sha256": "f" * 64} for name, pin in pins.items()}
    monkeypatch.setattr(cut, "conditioned_support_pins", lambda: repinned)
    moved = {s.key: s for s in cut.load_input_sources()}["atomic_area_supports"]
    assert moved.path_in_repo != supports.path_in_repo
    assert [pin.sha256 for pin in moved.files] == ["f" * 64] * 3


def test_the_dense_spine_is_a_release_candidate_at_the_doctrine_clones():
    """It parses under the spine's own parser, which refuses a release
    candidate at any count but one or the doctrine's on a roster that does
    not assign areas; the national cut's spine keeps one clone."""

    from microcosm.build.uk_runtime import spine_build
    from microcosm.build.uk_runtime.local_doctrine import UK_LOCAL_CLONE_COUNT

    paths = cut.CutPaths(Path("/w"), "t", "a" * 40)
    args = spine_build._parse_args(cut.dense_spine_argv(paths, python="py")[2:])
    assert args.release_candidate is True
    assert args.n_clones == UK_LOCAL_CLONE_COUNT
    assert str(args.spine_h5) == str(paths.dense_spine_h5)
    assert args.staging_local_only is True
    national = cut.spine_argv(paths, python="py", staging_local_only=True)
    assert "--n-clones" not in national
    assert paths.dense_spine_dir != paths.spine_dir


def test_no_spine_command_asks_for_the_old_per_node_profile():
    """Each step's memory and CPU figures are in the spine's figures file
    and its record (tracker task 3.2 · 2), so neither spine command passes
    the per-node profile option the spine build no longer takes."""

    paths = cut.CutPaths(Path("/w"), "t", "a" * 40)
    for argv in (
        cut.dense_spine_argv(paths, python="py"),
        cut.spine_argv(paths, python="py", staging_local_only=True),
    ):
        assert not any("profile" in argument for argument in argv)
    assert [name for name in dir(cut.CutPaths) if "profile" in name] == []


def test_the_dense_spine_fetches_every_input_but_the_chronicle_artifact():
    keys = {s.key for s in cut.load_input_sources()}
    assert cut.SPINE_INPUT_KEYS == keys - {"chronicle_uk"}
    paths = cut.CutPaths(Path("/w"), "t", "0" * 40)
    fetched = {
        str(paths.input_file(s.directory, pin.name))
        for s in cut.load_input_sources()
        if s.key in cut.SPINE_INPUT_KEYS
        for pin in s.files
    }
    values = [
        a
        for a in cut.dense_spine_argv(paths, python="py")[2:]
        if a.startswith("/w/inputs/")
    ]
    assert values
    for value in values:
        assert value in fetched or value == str(paths.inputs / "frs_2024_25")


#: The dense spine's figures file, as the cut hands it over.
DENSE_SPINE_FIGURES = "uk_frs_spine_2024_25.stage_resource_use.json"


def _spine_figures_directory(h5: Path) -> Path:
    """Where the spine build keeps its figures file: in its checkpoint
    folder, which is beside the H5 when no --checkpoint-dir is given."""

    return h5.parent / f".{h5.stem}.checkpoints" / "stage-resource-use"


class FakeDenseSpine:
    """Stands in for the spine tool: writes a dense spine where it is told,
    and its figures file where the spine build keeps it."""

    def __init__(self, *, fail: bool = False) -> None:
        self.calls = 0
        self.argv: list[str] = []
        self.env: dict[str, str] = {}
        self.fail = fail

    def __call__(self, argv, cwd, log_path, env) -> int:
        self.calls += 1
        self.argv, self.env = argv, env
        h5 = Path(argv[argv.index("--spine-h5") + 1])
        report = {"shippable": not self.fail}
        h5.with_suffix(".spine_gates.json").write_text(json.dumps(report))
        _spine_part_path(h5).write_text(
            _spine_part(stopped_at="spine.assembled" if self.fail else None)
        )
        figures = _spine_figures_directory(h5)
        figures.mkdir(parents=True, exist_ok=True)
        (figures / f"uk-frs-spine-2026121{self.calls}T000000Z.json").write_text("[]")
        if self.fail:
            return 1
        h5.write_bytes(b"dense spine")
        h5.with_name(h5.name + ".sha256").write_text(
            f"{_sha(b'dense spine')}  {h5.name}\n"
        )
        h5.with_suffix(".build.json").write_text("{}")
        h5.with_suffix(".hmrc_replay.json").write_text("{}")
        return 0


def _dense_runner(tmp_path: Path, fake: FakeDenseSpine):
    paths = _paths(tmp_path)
    runner = cut.Runner(
        paths=paths, sources={}, python="py", execute=fake, log=lambda _: None
    )
    return runner, paths


def test_a_dense_spine_hands_over_its_own_check_results(tmp_path):
    """A local-area build given the dense spine reads the household base's
    own part file beside its sidecar (stage ``calibration.household_base``,
    2.1 · 1), so the handover carries it with the files the build binds."""
    fake = FakeDenseSpine()
    runner, paths = _dense_runner(tmp_path, fake)
    cut.run_dense_spine(runner)
    part = _spine_part_path(paths.dense_spine_h5).name
    assert part in cut.DENSE_SPINE_BOUND_FILES
    assert part in [file.name for file in cut.dense_spine_handoff(paths)]


def test_a_dense_spine_is_built_once_then_handed_over(tmp_path):
    fake = FakeDenseSpine()
    runner, paths = _dense_runner(tmp_path, fake)
    cut.run_dense_spine(runner)
    cut.run_dense_spine(runner)
    assert fake.calls == 1
    assert not paths.spine_dir.exists()
    files = cut.dense_spine_handoff(paths)
    assert [file.name for file in files] == [
        *cut.DENSE_SPINE_BOUND_FILES,
        *cut.DENSE_SPINE_EXTRA_FILES,
        DENSE_SPINE_FIGURES,
    ]
    for file in files:
        assert file.parent == paths.dense_spine_handoff
        origin = (
            _spine_figures_directory(paths.dense_spine_h5)
            / "uk-frs-spine-20261211T000000Z.json"
            if file.name == DENSE_SPINE_FIGURES
            else paths.dense_spine_dir / file.name
        )
        assert file.samefile(origin)
    assert cut.dense_spine_handoff(paths) == files
    command = shlex.split(cut.dense_spine_upload_command(paths))
    assert command[:6] == [
        "uv",
        "run",
        "--no-sync",
        "hf",
        "upload",
        cut.BUILD_INPUTS_REPO,
    ]
    assert command[6:8] == [str(paths.dense_spine_handoff), "spines/test-" + "a" * 9]
    assert command[command.index("--repo-type") + 1] == "dataset"


def test_an_unfinished_dense_spine_is_kept_and_moved_aside_only_on_retry(tmp_path):
    fake = FakeDenseSpine(fail=True)
    runner, paths = _dense_runner(tmp_path, fake)
    with pytest.raises(cut.CutError, match="dense-spine exited 1"):
        cut.run_dense_spine(runner)
    with pytest.raises(cut.CutError, match="--retry-spine"):
        cut.run_dense_spine(runner)
    assert fake.calls == 1
    with pytest.raises(cut.CutError, match="no dense spine to hand over"):
        cut.dense_spine_handoff(paths)
    fake.fail = False
    cut.run_dense_spine(runner, retry=True)
    assert fake.calls == 2
    kept = sorted(p.name.split(".failed-")[0] for p in paths.cut.glob("*.failed-*"))
    # The failed attempt's figures file moved aside inside its spine folder.
    assert kept == ["dense-spine"]
    [aside] = paths.cut.glob("dense-spine.failed-*")
    assert [
        path.name for path in _spine_figures_directory(aside / cut.SPINE_NAME).iterdir()
    ] == ["uk-frs-spine-20261211T000000Z.json"]
    assert cut.spine_done(paths, paths.dense_spine_h5)[0]
    handed = cut.dense_spine_handoff(paths)[-1]
    assert handed.name == DENSE_SPINE_FIGURES
    assert handed.samefile(
        _spine_figures_directory(paths.dense_spine_h5)
        / "uk-frs-spine-20261212T000000Z.json"
    )


def test_the_handoff_takes_the_newest_figures_file_and_needs_none(tmp_path):
    fake = FakeDenseSpine()
    runner, paths = _dense_runner(tmp_path, fake)
    cut.run_dense_spine(runner)
    figures = _spine_figures_directory(paths.dense_spine_h5)
    # A spine build run again by hand in the same folder: its own build id.
    (figures / "uk-frs-spine-20261215T093000Z.json").write_text('[{"stage_id": "x"}]')

    handed = cut.dense_spine_handoff(paths)[-1]

    assert handed.name == DENSE_SPINE_FIGURES
    assert handed.read_text() == '[{"stage_id": "x"}]'
    for path in figures.iterdir():
        path.unlink()
    names = [file.name for file in cut.dense_spine_handoff(paths)]
    assert names == [*cut.DENSE_SPINE_BOUND_FILES, *cut.DENSE_SPINE_EXTRA_FILES]


def test_the_dense_spine_checks_what_it_needs_and_nothing_else(tmp_path, monkeypatch):
    """Git, the environment, the registers, a larger disk floor and
    a memory floor; never the reference, the Hub's write access, the contract
    pins or the target surfaces, which only a national cut needs."""

    def passing(name):
        return lambda *a, **k: [cut.Check(name, True, "ok")]

    seen = {}

    def host(work_dir, **kwargs):
        seen.update(kwargs)
        return [cut.Check("host", True, "ok")]

    monkeypatch.setattr(cut, "git_checks", passing("git"))
    monkeypatch.setattr(cut, "environment_checks", passing("environment"))
    monkeypatch.setattr(
        cut, "register_expiry_check", lambda today: cut.Check("registers", True, "")
    )
    monkeypatch.setattr(cut, "host_checks", host)
    # Never this machine's memory: a CI runner holds far less than the floor.
    monkeypatch.setattr(cut, "usable_memory", lambda: _memory(_LARGE_ENOUGH_GIB))
    for name in (
        "hub_checks",
        "contract_pin_check",
        "surfaces_check",
        "run_reference",
        "run_spine",
        "run_national",
    ):
        monkeypatch.setattr(
            cut, name, lambda *a, _name=name, **k: pytest.fail(f"called {_name}")
        )
    args = cut._parse(["dense-spine", "--label", "test", "--work-dir", str(tmp_path)])
    assert args.min_free_gb == cut.DENSE_SPINE_MIN_FREE_GB
    fake = FakeDenseSpine()
    runner, paths = _dense_runner(tmp_path, fake)
    with redirect_stdout(io.StringIO()) as out:
        assert cut.dense_spine_command(args, paths, {}, runner=runner) == 0
    assert seen["min_free_gb"] == cut.DENSE_SPINE_MIN_FREE_GB
    assert cut.dense_spine_upload_command(paths) in out.getvalue()
    monkeypatch.setattr(
        cut, "host_checks", lambda work_dir, **k: [cut.Check("free disk", False, "")]
    )
    unbuilt = FakeDenseSpine()
    second, second_paths = _dense_runner(tmp_path / "second", unbuilt)
    with redirect_stdout(io.StringIO()):
        assert cut.dense_spine_command(args, second_paths, {}, runner=second) == 1
    assert unbuilt.calls == 0
    assert cut._parse(["all", "--label", "x"]).min_free_gb == 60.0
    assert (
        cut._parse(["dense-spine", "--label", "x", "--min-free-gb", "10"]).min_free_gb
        == 10.0
    )


def _memory(gib: float, source: str = "physical_memory") -> tuple[int, str]:
    """A reading of the memory a process may use: bytes and the source."""

    return int(gib * 2**30), source


_PHYSICAL = "this machine's physical memory"
#: Machines below and above the floor, whatever build it was measured on.
_TOO_SMALL_GIB = cut.DENSE_SPINE_MIN_MEMORY_GIB - 8.0
_LARGE_ENOUGH_GIB = cut.DENSE_SPINE_MIN_MEMORY_GIB + 24.0


@pytest.mark.parametrize(
    "physical, ok",
    [
        (_TOO_SMALL_GIB, False),
        (cut.DENSE_SPINE_MIN_MEMORY_GIB - 0.5, False),
        (cut.DENSE_SPINE_MIN_MEMORY_GIB, True),
        (_LARGE_ENOUGH_GIB, True),
    ],
)
def test_the_memory_check_holds_the_host_to_its_floor(physical, ok):
    floor = cut.DENSE_SPINE_MIN_MEMORY_GIB
    check = cut.memory_check(floor, reading=_memory(physical))
    assert check.name == "memory"
    assert check.ok is ok and check.blocking
    assert check.detail.startswith(
        f"{physical:.1f} GiB ({_PHYSICAL}); floor {floor:g} GiB"
    )
    assert ("--min-memory-gib" in check.detail) is not ok
    # Only this host's figure and the floor, and in a refusal the survey years
    # and copies of the build the floor was measured on.
    assert re.findall(r"\d+(?:\.\d+)?", check.detail) == [
        f"{physical:.1f}",
        f"{floor:g}",
        *([] if ok else ["3", "5"]),
    ]


@pytest.mark.parametrize(
    "source, text",
    [
        ("physical_memory", "this machine's physical memory"),
        ("cgroup_limit", "a control group's memory limit"),
        ("modal_request", "the Modal container's requested memory"),
    ],
)
def test_the_memory_check_names_where_its_figure_comes_from(source, text):
    """A container's limit does not read as the machine's memory
    (microcosm#1815): the check's sentence names the figure's source."""

    floor = cut.DENSE_SPINE_MIN_MEMORY_GIB
    check = cut.memory_check(floor, reading=_memory(_TOO_SMALL_GIB, source))
    assert not check.ok
    assert check.detail.startswith(
        f"{_TOO_SMALL_GIB:.1f} GiB ({text}); floor {floor:g} GiB"
    )


def test_the_cut_tools_floor_is_the_spine_builds_own():
    from microcosm.build.uk_runtime import spine_memory_floor

    assert (
        cut.DENSE_SPINE_MIN_MEMORY_GIB
        == spine_memory_floor.UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB
    )


def test_a_memory_that_cannot_be_read_blocks_unless_there_is_no_floor(monkeypatch):
    monkeypatch.setattr(cut, "usable_memory", lambda: None)
    unread = cut.memory_check(cut.DENSE_SPINE_MIN_MEMORY_GIB)
    assert not unread.ok and unread.blocking
    assert "could not be read" in unread.detail
    assert "--min-memory-gib 0" in unread.detail
    assert cut.memory_check(0).ok


def test_the_host_memory_is_the_builds_memory_ceiling(monkeypatch):
    """The memory check reads the machine the one way the build does
    (``microcosm.build.host_resources.memory_ceiling``), whose tests hold
    the sysconf and cgroup cases; a machine whose memory cannot be read reads
    as None."""

    monkeypatch.setattr(host_resources, "memory_ceiling", lambda: _memory(96.0))
    assert cut.usable_memory() == _memory(96.0)

    def unreadable():
        raise host_resources.HostResourcesError("no physical memory")

    monkeypatch.setattr(host_resources, "memory_ceiling", unreadable)
    assert cut.usable_memory() is None


def test_a_container_limit_below_the_host_is_the_memory_the_floor_reads(monkeypatch):
    """In a container whose limit is below the host's physical memory, the
    floor reads the limit, so a build there stops before it starts and not
    in the SPI income stage (microcosm#931), and the check says the figure
    is a control group's limit (microcosm#1815)."""

    monkeypatch.delenv("MICROCOSM_MODAL_RESOURCES", raising=False)
    monkeypatch.setattr(host_resources, "machine_memory_bytes", lambda: 96 * 2**30)
    monkeypatch.setattr(
        host_resources,
        "lowest_cgroup_memory_limit_bytes",
        lambda cgroup_root=None, process_cgroup=None: 32 * 2**30,
    )
    assert cut.usable_memory() == _memory(32.0, "cgroup_limit")
    refused = cut.memory_check(cut.DENSE_SPINE_MIN_MEMORY_GIB)
    assert not refused.ok
    assert "a control group's memory limit" in refused.detail
    monkeypatch.setattr(
        host_resources,
        "lowest_cgroup_memory_limit_bytes",
        lambda cgroup_root=None, process_cgroup=None: 128 * 2**30,
    )
    assert cut.usable_memory() == _memory(96.0)


def test_the_dense_spine_command_hands_its_floor_to_the_spine_build(tmp_path):
    """The spine build holds the floor too (microcosm#1815), so a floor the
    operator sets on this command reaches it; without one the spine build
    holds its own default."""

    from microcosm.build.uk_runtime import spine_build

    paths = cut.CutPaths(tmp_path, "test", "a" * 40)
    default = spine_build._parse_args(cut.dense_spine_argv(paths, python="py")[2:])
    assert default.min_memory_gib == cut.DENSE_SPINE_MIN_MEMORY_GIB
    lowered = cut.dense_spine_argv(paths, python="py", min_memory_gib=60.0)
    assert lowered[-2:] == ["--min-memory-gib", "60"]
    assert spine_build._parse_args(lowered[2:]).min_memory_gib == 60.0
    none = cut.dense_spine_argv(paths, python="py", min_memory_gib=0.0)
    assert spine_build._parse_args(none[2:]).min_memory_gib == 0.0


def test_a_floor_that_is_not_a_finite_number_is_refused(tmp_path):
    """``--min-memory-gib nan`` would compare false against every host and so
    turn the floor off; the flag and the check both refuse it."""

    argv = ["dense-spine", "--label", "test", "--work-dir", str(tmp_path)]
    for value in ("nan", "inf", "-inf"):
        with pytest.raises(SystemExit), redirect_stderr(io.StringIO()):
            cut._parse([*argv, "--min-memory-gib", value])
    check = cut.memory_check(float("nan"), reading=_memory(96.0))
    assert not check.ok and check.blocking
    assert "--min-memory-gib 0" in check.detail


def test_a_host_under_the_memory_floor_fetches_nothing(tmp_path, monkeypatch):
    """dense-spine checks the memory floor before it fetches the spine's
    inputs, so a host too small for the spine's peak downloads nothing; a
    lower floor lets it on to the fetch (microcosm#931)."""

    class _FetchedError(Exception):
        pass

    def fetch(*args, **kwargs):
        raise _FetchedError

    monkeypatch.setattr(cut, "usable_memory", lambda: _memory(_TOO_SMALL_GIB))
    monkeypatch.setattr(cut, "fetch_inputs", fetch)
    argv = ["dense-spine", "--label", "test", "--work-dir", str(tmp_path)]
    with redirect_stdout(io.StringIO()) as out:
        assert cut.main(argv) == 1
    floor = f"floor {cut.DENSE_SPINE_MIN_MEMORY_GIB:g} GiB"
    assert (
        f"FAIL memory: {_TOO_SMALL_GIB:.1f} GiB ({_PHYSICAL}); {floor}"
        in out.getvalue()
    )
    assert "nothing was fetched or built" in out.getvalue()
    assert "inputs:" not in out.getvalue()
    with redirect_stdout(io.StringIO()), pytest.raises(_FetchedError):
        cut.main([*argv, "--min-memory-gib", f"{_TOO_SMALL_GIB - 4:g}"])


def test_a_host_under_the_memory_floor_builds_no_dense_spine(tmp_path, monkeypatch):
    """The dense-spine preflight holds the memory the host gives to the
    floor in one blocking check; ``--min-memory-gib`` sets another floor."""

    for name in ("git_checks", "environment_checks", "host_checks"):
        monkeypatch.setattr(cut, name, lambda *a, **k: [])
    monkeypatch.setattr(
        cut, "register_expiry_check", lambda today: cut.Check("registers", True, "")
    )
    monkeypatch.setattr(cut, "usable_memory", lambda: _memory(_TOO_SMALL_GIB))
    argv = ["dense-spine", "--label", "test", "--work-dir", str(tmp_path)]
    args = cut._parse(argv)
    lowered_floor = _TOO_SMALL_GIB - 4
    lowered = cut._parse([*argv, "--min-memory-gib", f"{lowered_floor:g}"])
    assert args.min_memory_gib == cut.DENSE_SPINE_MIN_MEMORY_GIB
    assert lowered.min_memory_gib == lowered_floor
    fake = FakeDenseSpine()
    runner, paths = _dense_runner(tmp_path, fake)

    def memory(parsed):
        (check,) = [
            check
            for check in cut.dense_spine_preflight(parsed, paths)
            if check.name == "memory"
        ]
        return check

    refused = memory(args)
    assert refused.blocking and not refused.ok
    with redirect_stdout(io.StringIO()) as out:
        assert cut.dense_spine_command(args, paths, {}, runner=runner) == 1
    assert fake.calls == 0
    floor = f"floor {cut.DENSE_SPINE_MIN_MEMORY_GIB:g} GiB"
    assert (
        f"FAIL memory: {_TOO_SMALL_GIB:.1f} GiB ({_PHYSICAL}); {floor}"
        in out.getvalue()
    )
    allowed = memory(lowered)
    assert allowed.blocking and allowed.ok
    assert allowed.detail == (
        f"{_TOO_SMALL_GIB:.1f} GiB ({_PHYSICAL}); floor {lowered_floor:g} GiB"
    )


def test_the_dense_spine_command_fetches_only_the_spine_inputs(tmp_path, monkeypatch):
    seen = {}

    def fetch(sources, inputs_dir, *, downloader, reverify, only):
        seen["only"] = only
        return []

    monkeypatch.setattr(cut, "fetch_inputs", fetch)
    monkeypatch.setattr(cut, "dense_spine_command", lambda args, paths, sources: 0)
    # Never this machine's memory, which the command checks before the fetch.
    monkeypatch.setattr(cut, "usable_memory", lambda: _memory(_LARGE_ENOUGH_GIB))
    work = ["--label", "t", "--work-dir", str(tmp_path)]
    assert cut.main(["dense-spine", *work]) == 0
    assert seen["only"] == set(cut.SPINE_INPUT_KEYS)
    assert cut.main(["dense-spine", *work, "--only", "spi_2023_24"]) == 0
    assert seen["only"] == {"spi_2023_24"}
    assert cut.main(["dense-spine", *work, "--only", "chronicle_uk"]) == 2


def test_the_national_cut_fetches_its_recipes_frs_year_alone(tmp_path, monkeypatch):
    """fetch and all read the national recipe, the anchor's FRS year alone, so
    an older year's zip is never fetched and cannot stop a national cut; the
    dense spine fetches its recipe's three years; --only still fetches any
    input it names (microcosm#1765)."""
    seen = {}

    def fetch(sources, inputs_dir, *, downloader, reverify, only):
        seen["only"] = only
        return []

    monkeypatch.setattr(cut, "fetch_inputs", fetch)
    work = ["--work-dir", str(tmp_path)]
    older = {"frs_2022_23", "frs_2023_24"}
    assert cut.main(["fetch", *work]) == 0
    assert "frs_2024_25" in seen["only"]
    assert not older & seen["only"]
    sources = {source.key: source for source in cut.load_input_sources()}
    assert seen["only"] == set(sources) - older
    assert cut.main(["fetch", *work, "--only", "frs_2022_23"]) == 0
    assert seen["only"] == {"frs_2022_23"}
    assert older | {"frs_2024_25"} <= cut.recipe_input_keys(
        sources.values(), ("2022_23", "2023_24", "2024_25")
    )


def test_the_spine_command_names_pooled_years_and_each_years_directory():
    """The national cut's spine reads the anchor FRS year alone, as before;
    the dense spine reads the local recipe's three years at its K, each older
    year from its own inputs directory (microcosm#1765)."""

    paths = cut.CutPaths(Path("/w"), "t", "0" * 40)
    national = cut.spine_argv(paths, python="py", staging_local_only=True)
    assert "--frs-years" not in national
    assert national[national.index("--frs-raw-dir") + 1] == "/w/inputs/frs_2024_25"

    dense = cut.dense_spine_argv(paths, python="py")

    assert dense[dense.index("--n-clones") + 1] == "5"

    start = dense.index("--frs-years")
    assert dense[start + 1 : start + 4] == ["2022_23", "2023_24", "2024_25"]
    assert "--frs-raw-dir=2022_23=/w/inputs/frs_2022_23" in dense
    assert "--frs-raw-dir=2023_24=/w/inputs/frs_2023_24" in dense
    assert dense[dense.index("--frs-raw-dir") + 1] == "/w/inputs/frs_2024_25"
