"""Evidence used by the US tax-unit constructor."""

import tomllib
from pathlib import Path


def test_microunit_floors():
    packages = Path(__file__).resolve().parents[4]
    for package, groups in (
        ("microcosm-build", ("us",)),
        ("microcosm-frame", ("us", "policyengine", "dev")),
    ):
        project = tomllib.loads((packages / package / "pyproject.toml").read_text())
        extras = project["project"]["optional-dependencies"]
        for group in groups:
            deps = project["dependency-groups"] if group == "dev" else extras
            assert "microunit>=0.1.7" in deps[group]
