"""Load ``microcosm.build.host_resources`` from its file, without its package.

``host_resources`` is the one place the build reads the machine's memory and
CPU count. Importing it as ``microcosm.build.host_resources`` first runs the
``microcosm.build`` package, which loads numpy and pandas: about a second and
155 MB of resident memory. The build commands set their thread variables
before numpy loads, and the Route A driver, supervisor and sampler have no
other use for those libraries, so they load the module from its file instead.
It imports only the standard library, which makes that safe. The module
loaded here is a separate copy from ``microcosm.build.host_resources``: compare
its exceptions and classes only with its own.

Run as a command, it prints one figure as a whole number, for the Route A
driver::

    python tools/load_host_resources.py available-memory-bytes
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

#: The module's file in this checkout.
HOST_RESOURCES_PATH = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "microcosm-build"
    / "src"
    / "microcosm"
    / "build"
    / "host_resources.py"
)
#: The name the loaded module is kept under in ``sys.modules``: not
#: ``microcosm.build.host_resources``, which a later import of the package
#: would then skip without making it an attribute of ``microcosm.build``.
MODULE_NAME = "microcosm_host_resources_from_file"

#: The figures the command prints.
FIGURES: dict[str, Callable[[ModuleType], int]] = {
    "available-memory-bytes": lambda module: module.available_memory_bytes(),
    "total-memory-bytes": lambda module: module.total_memory_bytes(),
    "usable-cores": lambda module: module.usable_cores(),
}


def load_host_resources() -> ModuleType:
    """``host_resources`` loaded from :data:`HOST_RESOURCES_PATH`, once per
    process."""
    loaded = sys.modules.get(MODULE_NAME)
    if loaded is not None:
        return loaded
    specification = importlib.util.spec_from_file_location(
        MODULE_NAME, HOST_RESOURCES_PATH
    )
    if specification is None or specification.loader is None:
        raise ImportError(f"cannot load {HOST_RESOURCES_PATH}")
    module = importlib.util.module_from_spec(specification)
    # Dataclasses look their module up in sys.modules while they are made.
    sys.modules[MODULE_NAME] = module
    try:
        specification.loader.exec_module(module)
    except BaseException:
        del sys.modules[MODULE_NAME]
        raise
    return module


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1 or arguments[0] not in FIGURES:
        print(
            f"usage: load_host_resources.py {{{','.join(FIGURES)}}}",
            file=sys.stderr,
        )
        return 2
    module = load_host_resources()
    try:
        figure = FIGURES[arguments[0]](module)
    except module.HostResourcesError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
