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

:func:`load_build_module` loads any other ``microcosm.build`` module that
imports only the standard library the same way: the supervisor and the sampler
read each process's memory footprint with ``worker_pool``'s
``process_memory_bytes``, and ``tools/route_a/stage_memory.py`` plans stages
with ``pool_planner`` and ``stage_cost_model``.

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

#: The ``microcosm.build`` modules' directory below a checkout.
BUILD_MODULES_RELATIVE = (
    Path("packages") / "microcosm-build" / "src" / "microcosm" / "build"
)
#: The ``microcosm.build`` modules' directory in this checkout.
BUILD_MODULES = Path(__file__).resolve().parents[1] / BUILD_MODULES_RELATIVE
#: The module's file in this checkout.
HOST_RESOURCES_PATH = BUILD_MODULES / "host_resources.py"

#: The figures the command prints.
FIGURES: dict[str, Callable[[ModuleType], int]] = {
    "available-memory-bytes": lambda module: module.available_memory_bytes(),
    "total-memory-bytes": lambda module: module.total_memory_bytes(),
    "usable-cores": lambda module: module.usable_cores(),
}


def load_build_module(name: str, directory: Path = BUILD_MODULES) -> ModuleType:
    """``microcosm.build.<name>`` loaded from its file in ``directory``, once
    per process, and kept in ``sys.modules`` as ``microcosm_<name>_from_file``.

    The module must import only the standard library. ``directory`` is another
    checkout's ``microcosm.build`` directory for a module of that checkout.

    Raises:
        ImportError: For a module this process already loaded from another
            directory, or one that cannot be loaded.
    """
    path = Path(directory).resolve() / f"{name}.py"
    # Not microcosm.build.<name>, which a later import of the package would
    # then skip without making it an attribute of microcosm.build.
    module_name = f"microcosm_{name}_from_file"
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        if Path(loaded.__file__ or "").resolve() != path:
            raise ImportError(
                f"{module_name} is already loaded from {loaded.__file__}, not {path}"
            )
        return loaded
    specification = importlib.util.spec_from_file_location(module_name, path)
    if specification is None or specification.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(specification)
    # Dataclasses look their module up in sys.modules while they are made.
    sys.modules[module_name] = module
    try:
        specification.loader.exec_module(module)
    except BaseException:
        del sys.modules[module_name]
        raise
    return module


def load_host_resources() -> ModuleType:
    """``host_resources`` loaded from :data:`HOST_RESOURCES_PATH`, once per
    process."""
    return load_build_module("host_resources")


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
