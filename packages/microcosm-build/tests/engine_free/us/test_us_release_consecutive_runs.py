"""A release invocation may only close out its own telemetry (issue #751)."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from microcosm.build.telemetry_emitter import TelemetryRun
from test_support.microcosm_build.telemetry import FakeTelemetryEmitter
from test_support.microcosm_build.us_fiscal_refresh_builder import load_builder_module


@pytest.fixture
def release(tmp_path):
    builder = load_builder_module()
    emitter = FakeTelemetryEmitter(
        TelemetryRun("first", "US", "us_fiscal_refresh"),
        close_service_on_finish=False,
    )

    def build(argv):
        builder._ACTIVE_EMITTER = emitter
        progress = builder._build_progress(
            SimpleNamespace(
                no_staging=False,
                staging_dir=tmp_path,
                staging_repo_id=None,
                staging_run_id=None,
            ),
            release_root=tmp_path,
            release_id="first",
            emitter=emitter,
            epoch_every=1,
        )
        progress.stage("target_compilation")
        if argv == ["fail"]:
            raise RuntimeError("first build failed")
        progress.complete()

    return builder, emitter, build


@pytest.mark.parametrize("early_exit", ["parser", "resource_plan"])
def test_early_exit_leaves_completed_release_alone(release, monkeypatch, early_exit):
    builder, emitter, build = release
    # Only stand in for the first build. The next call runs the real _main.
    with monkeypatch.context() as first:
        first.setattr(builder, "_main", build)
        builder.main([])

    bundle = builder._ACTIVE_PROGRESS.staging_bundle
    assert builder._ACTIVE_EMITTER is emitter
    assert bundle.status == "completed"
    assert emitter.events[-1]["status"] == "completed"
    # The event viewer ignores messages after completion. Check the raw
    # messages too, so even an attempted failure is visible.
    messages = deepcopy(emitter.client.telemetry_messages)
    events = emitter.events

    if early_exit == "parser":
        with pytest.raises(SystemExit) as refused:
            builder.main(["--unknown-release-option"])
        assert refused.value.code == 2
    else:

        def fail_plan(*args, **kwargs):
            raise RuntimeError("cannot plan release")

        monkeypatch.setattr(builder, "_release_resource_plan", fail_plan)
        with pytest.raises(RuntimeError, match="cannot plan release"):
            builder.main(["--ledger-facts", "facts.jsonl", "--out", "unused"])

    assert emitter.client.telemetry_messages == messages
    assert emitter.events == events
    assert bundle.status == "completed"
    assert builder._ACTIVE_EMITTER is None
    assert builder._ACTIVE_PROGRESS is None


def test_failed_release_records_its_own_failure(release, monkeypatch):
    builder, emitter, build = release
    monkeypatch.setattr(builder, "_main", build)
    with pytest.raises(RuntimeError, match="first build failed"):
        builder.main(["fail"])

    assert builder._ACTIVE_PROGRESS.staging_bundle.status == "failed"
    assert emitter.events[-1]["status"] == "failed"
