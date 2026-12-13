"""CLI worker for one primary PUF QRF target checkpoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

_TORCH_BACKEND_AUTOLOAD_ENVIRONMENT = "TORCH_DEVICE_BACKEND_AUTOLOAD"
# The authenticated launcher sets this before interpreter startup. Loading this
# module's parent packages no longer imports torch, but anything that imports it
# later in this process must see device-backend autoloading off, so keep the
# bootstrap override as defense in depth.
os.environ[_TORCH_BACKEND_AUTOLOAD_ENVIRONMENT] = "0"

from microcosm.build.us_runtime.puf_qrf_chain import (  # noqa: E402
    run_primary_puf_qrf_target,
)
from microcosm.build.us_runtime.take_up_contract import (  # noqa: E402
    check_us_engine_abi_lock,
)

# A worker refuses to start when the policyengine-us lock file or the installed
# policyengine-us differs from the record of its parent's check. The check runs
# on import, so the clean import trace behind the worker identity
# (worker_identity._clean_worker_import_trace) also opens the files it reads.
check_us_engine_abi_lock()


def main(argv: list[str] | None = None) -> None:
    """Fit, draw, and checkpoint one target in a fresh interpreter."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--target-index", required=True, type=int)
    args = parser.parse_args(argv)
    run_primary_puf_qrf_target(args.checkpoint_dir, args.target_index)


if __name__ == "__main__":
    main()
