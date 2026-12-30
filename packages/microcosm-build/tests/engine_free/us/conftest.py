"""Distribution metadata for the ACS stand-in engines, including spawned workers."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

from microcosm.build.us_runtime.local_engine import _us_core


@pytest.fixture(scope="module", autouse=True)
def acs_core_metadata(request, tmp_path_factory):
    if not request.path.name.startswith("test_us_acs_"):
        yield
        return
    try:
        version("policyengine-core")
    except PackageNotFoundError:
        root = tmp_path_factory.mktemp("acs-engine")
        pin = _us_core((Path(__file__).resolve().parents[5] / "uv.lock").read_bytes())
        dist = root / f"policyengine_core-{pin}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Name: policyengine-core\nVersion: {pin}\n")
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(str(root))
            yield
    else:
        yield
