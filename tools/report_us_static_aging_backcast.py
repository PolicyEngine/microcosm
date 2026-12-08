#!/usr/bin/env python3
"""Score future-year projection methods on a US base H5 against published actuals.

Each method (uniform growth per capita or in aggregate, static aging, and any
static-aging variant) projects the base H5 from ``--base-year`` to
``--target-year``. The tool scores each projection's growth in counts, amounts
and averages against Census, SSA, FNS and (with ``--chronicle-facts``) SOI
actuals, and writes ``backcast.json`` and ``backcast.md`` to ``--output-dir``.
See docs/static-aging-backcast.md.

Projecting a full release H5 is a heavy run: it goes through the heavy-run
wrapper with an authorization, never as an ad hoc local job.

    uv run python tools/report_us_static_aging_backcast.py \\
        --base-h5 populace_us_2024.h5 --base-year 2024 --target-year 2025 \\
        --vintage realized --series-from-engine --output-dir backcast-2024-2025
"""

from __future__ import annotations

import sys

from microcosm.build.us_runtime.static_aging_backcast import main

if __name__ == "__main__":
    sys.exit(main())
