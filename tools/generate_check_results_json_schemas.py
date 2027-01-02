"""Regenerate or check the committed check results and verification report
JSON Schemas.

The tool writes both committed files: ``check_results.v1.schema.json`` and
``verification_report.v1.schema.json``. ``--check`` writes nothing and exits 1
when either file differs from what the models generate. ``--out-dir`` writes or
checks the two files, under the same names, in another directory.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from microcosm.diagnostics import (
    assert_check_results_v1_json_schema_current,
    assert_verification_report_v1_json_schema_current,
    committed_check_results_v1_json_schema_path,
    committed_verification_report_v1_json_schema_path,
    write_check_results_v1_json_schema,
    write_verification_report_v1_json_schema,
)

#: Each schema's committed path, its check and its writer.
_SCHEMAS: tuple[
    tuple[
        Callable[[], Path],
        Callable[[str | Path | None], None],
        Callable[[str | Path | None], Path],
    ],
    ...,
] = (
    (
        committed_check_results_v1_json_schema_path,
        assert_check_results_v1_json_schema_current,
        write_check_results_v1_json_schema,
    ),
    (
        committed_verification_report_v1_json_schema_path,
        assert_verification_report_v1_json_schema_current,
        write_verification_report_v1_json_schema,
    ),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="write or check the two files in this directory instead",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 unless each file equals freshly generated output",
    )
    args = parser.parse_args(argv)
    exit_code = 0
    for committed_path, assert_current, write in _SCHEMAS:
        schema_file = (
            committed_path()
            if args.out_dir is None
            else args.out_dir / committed_path().name
        )
        if args.check:
            try:
                assert_current(schema_file)
            except (OSError, ValueError) as error:
                print(f"stale: {error}", file=sys.stderr)
                exit_code = 1
                continue
            print(f"current: {schema_file}")
            continue
        print(write(schema_file))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
