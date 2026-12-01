"""Placeholder for tracker task 1.8 · 1: loads ``host_resources`` from its
file; the next commit adds the command."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HOST_RESOURCES_PATH = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "microcosm-build"
    / "src"
    / "microcosm"
    / "build"
    / "host_resources.py"
)
MODULE_NAME = "microcosm_host_resources_from_file"


def load_host_resources():
    loaded = sys.modules.get(MODULE_NAME)
    if loaded is not None:
        return loaded
    specification = importlib.util.spec_from_file_location(
        MODULE_NAME, HOST_RESOURCES_PATH
    )
    module = importlib.util.module_from_spec(specification)
    sys.modules[MODULE_NAME] = module
    specification.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
