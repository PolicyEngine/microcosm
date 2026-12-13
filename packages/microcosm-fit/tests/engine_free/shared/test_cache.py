from __future__ import annotations

import pytest

from microcosm.fit import cache as cache_module
from microcosm.fit.cache import (
    QRFCacheKey,
    load_fitted_qrf_cache,
    save_fitted_qrf_cache,
)


def _key(seed: int = 0) -> QRFCacheKey:
    return QRFCacheKey(
        donor_sha256="a" * 64,
        predictors=("x",),
        targets=("y",),
        seed=seed,
        weight_kind="explicit",
        package_versions={"microcosm-fit": "test"},
    )


def test_qrf_cache_save_load_and_miss(tmp_path) -> None:
    model = {"fitted": True}
    path = save_fitted_qrf_cache(model, tmp_path, _key())

    assert path.exists()
    assert load_fitted_qrf_cache(tmp_path, _key()) == model
    assert load_fitted_qrf_cache(tmp_path, _key(seed=1)) is None


@pytest.mark.parametrize("earlier_schema", [1, 2])
def test_entry_from_an_earlier_schema_is_a_cache_miss(
    earlier_schema: int, tmp_path, monkeypatch
) -> None:
    """An entry written under an earlier schema is ignored, not unpickled.

    Schema 1 entries hold forests of quantile-forest's own class from before
    ``microcosm.fit.qrf._InPlaceLeafQRF``; schema 2 entries hold forests of
    that subclass, which no longer exists, so unpickling one would fail. The
    schema version is part of the key, so such an entry has another file name
    and is never opened.
    """
    with monkeypatch.context() as earlier:
        earlier.setattr(cache_module, "SCHEMA_VERSION", earlier_schema)
        earlier_path = save_fitted_qrf_cache(
            {"written_under_schema": earlier_schema}, tmp_path, _key()
        )

    assert earlier_path.exists()
    assert load_fitted_qrf_cache(tmp_path, _key()) is None
