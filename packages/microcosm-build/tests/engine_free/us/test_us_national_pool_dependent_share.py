"""Check the actual startup arguments without launching an engine worker."""

from inspect import signature
from types import SimpleNamespace

import pytest

from test_support.paths import paths_for


@pytest.mark.parametrize("share", [None, 0.0, 0.375, 1.0])
def test_national_worker_share(monkeypatch, small_frame, tmp_path, share):
    monkeypatch.syspath_prepend(str(paths_for("microcosm-build").repository / "tools"))
    import build_us_fiscal_refresh_release as release

    class PoolReachedError(Exception):
        pass

    def capture(settings, *, initializer, initargs, **kwargs):
        assert initializer is release.start_release_tool_worker
        assert initargs[4] == "_TargetCompilationWorker"
        worker = signature(release._TargetCompilationWorker).bind(*initargs[5:])
        worker.apply_defaults()
        assert worker.arguments["dependent_voluntary_filing_share"] == share
        raise PoolReachedError

    monkeypatch.setattr(release, "WorkerPool", capture)
    monkeypatch.setattr(
        release, "_release_pool_settings", lambda settings, units: settings
    )
    plan = SimpleNamespace(pool_settings=lambda: SimpleNamespace(workers=1))
    with pytest.raises(PoolReachedError):
        release._compile_targets_in_pool(
            small_frame,
            (),
            dependent_voluntary_filing_share=share,
            pooling=release._TargetCompilationPooling(tmp_path),
            plan=plan,
            maximum_microsim_batch_size=None,
            refuse_population_aggregates=None,
            reforms=(),
            reform_compiled=None,
            target_rows=None,
        )
