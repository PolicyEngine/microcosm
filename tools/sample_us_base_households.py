#!/usr/bin/env python3
"""Write a sample of a US base H5.

Placeholder: draws base households one by one through the export sampler
(``tools/sample_us_export_households.py``).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent


def _load_export_sampler():
    name = "sample_us_export_households"
    if name in sys.modules:
        return sys.modules[name]
    path = _TOOLS / "sample_us_export_households.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


export_sampler = _load_export_sampler()


def sample_base(base_path, out_dir, *, fraction, seed=0, **options):
    return export_sampler.sample_export(
        base_path, out_dir, fraction=fraction, seed=seed, **options
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    sample_base(args.base, args.out, fraction=args.fraction, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
