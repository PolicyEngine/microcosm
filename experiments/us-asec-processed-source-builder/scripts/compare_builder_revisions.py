"""Compare the builder's tax units with an earlier revision's, person by person.

    uv run python experiments/us-asec-processed-source-builder/scripts/compare_builder_revisions.py \\
        --receipt /tmp/builder_revisions.json

``receipts/tax_unit_differential.json`` shows that the builder as of
``b46a644b4`` agrees with the archived construction. Its archived side needs a
PolicyEngine-US wheel that is no longer on PyPI, so that run cannot simply be
repeated for a later builder. This script carries the result forward instead:
it takes the builder module from ``--revision`` (``git show``), runs it and
the checkout's module on the differential's own households (same generator,
count and seed), and counts the people whose ``TAX_ID`` and role are equal. It
also checks the tax-unit and role counts against the differential's, and that
both modules refuse the two precondition probes with the recorded message. It
refuses to run unless the differential was equal and used the installed pandas
and microunit versions, since both modules share those.

The earlier module runs with the checkout's other modules and the installed
microunit, as the current one does. It exits 1 unless everything is equal. The
receipt must be a new file. No survey data is read.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from types import ModuleType

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import differential_tax_units  # noqa: E402
from count_family_keys import _git, _refuse_receipt, _write_receipt  # noqa: E402
from household_cases import generate_cases, probe_cases  # noqa: E402

from microcosm.build.us_runtime import asec_processed_source  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DIFFERENTIAL = (
    Path(__file__).resolve().parents[1] / "receipts/tax_unit_differential.json"
)
MODULE = (
    "packages/microcosm-build/src/microcosm/build/us_runtime/asec_processed_source.py"
)
DIFFERENTIAL_REVISION = "b46a644b4"


def _module_at(revision: str) -> tuple[ModuleType, str]:
    """Load the builder module as committed in ``revision``."""

    shown = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{revision}:{MODULE}"], capture_output=True
    )
    if shown.returncode:
        raise SystemExit(f"error: git show {revision}: {shown.stderr.decode().strip()}")
    source = shown.stdout
    name = f"{asec_processed_source.__package__}._asec_processed_source_earlier"
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "earlier.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module, hashlib.sha256(source).hexdigest()


def _assignments(module: ModuleType, cases: pd.DataFrame) -> pd.DataFrame:
    """``TAX_ID`` and role by year, from ``module``'s construction."""

    differential_tax_units.construct_asec_tax_units = module.construct_asec_tax_units
    return differential_tax_units._builder_assignments(cases)


def _refusal(module: ModuleType, probe: pd.DataFrame) -> str | None:
    try:
        module.construct_asec_tax_units(probe.copy(), 2024)
    except ValueError as error:
        return str(error)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", default=DIFFERENTIAL_REVISION)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = args.receipt.expanduser()
    inputs = {"tax-unit differential's receipt": DIFFERENTIAL}
    _refuse_receipt(receipt, inputs)

    imported = Path(asec_processed_source.__file__).resolve()
    if imported != (ROOT / MODULE).resolve():
        raise SystemExit(
            f"error: the builder is imported from {imported}, not this checkout."
        )
    recorded = json.loads(DIFFERENTIAL.read_text(encoding="utf-8"))
    versions = {name: metadata.version(name) for name in ("pandas", "microunit")}
    if not recorded["equal"] or versions != recorded["builder"]:
        raise SystemExit(
            "error: the differential must be equal and have run with the installed "
            f"{versions}; its receipt records equal={recorded['equal']} and "
            f"{recorded['builder']}."
        )
    earlier_module, earlier_sha256 = _module_at(args.revision)
    cases = generate_cases(recorded["households"], recorded["seed"])
    earlier = _assignments(earlier_module, cases)
    current = _assignments(asec_processed_source, cases)

    years = {}
    for year in differential_tax_units.YEARS:
        tax_ids, roles = current[f"TAX_ID_{year}"], current[f"ROLE_{year}"]
        expected = recorded["years"][str(year)]
        years[str(year)] = {
            "tax_id_rows_equal": int(
                (tax_ids.to_numpy() == earlier[f"TAX_ID_{year}"].to_numpy()).sum()
            ),
            "role_rows_equal": int(
                (roles.to_numpy() == earlier[f"ROLE_{year}"].to_numpy()).sum()
            ),
            "counts_equal_the_differentials": (
                int(tax_ids.nunique()) == expected["tax_units"]
                and roles.value_counts().to_dict() == expected["roles"]
            ),
        }
    probes = {
        name: {
            "earlier": _refusal(earlier_module, probe),
            "current": _refusal(asec_processed_source, probe),
            "differential": recorded["precondition_probes"][name]["builder"]["message"],
        }
        for name, probe in probe_cases().items()
    }
    persons = len(cases)
    equal = (
        persons == recorded["persons"]
        and all(
            row["tax_id_rows_equal"] == row["role_rows_equal"] == persons
            and row["counts_equal_the_differentials"]
            for row in years.values()
        )
        and all(len(set(messages.values())) == 1 for messages in probes.values())
        and all(messages["current"] for messages in probes.values())
    )
    status = _git("status", "--porcelain")
    report = {
        "purpose": (
            "Row-by-row agreement of TAX_ID and role between the builder at an "
            "earlier revision and at this checkout, on the households of "
            "tax_unit_differential.json."
        ),
        "equal": equal,
        "households": int(cases["PH_SEQ"].nunique()),
        "persons": persons,
        "seed": recorded["seed"],
        "earlier": {
            "revision": _git("rev-parse", args.revision),
            "module_sha256": earlier_sha256,
        },
        "current": {
            "microcosm_commit": _git("rev-parse", "HEAD"),
            "microcosm_tree_dirty": None if status is None else bool(status),
            "module_sha256": hashlib.sha256((ROOT / MODULE).read_bytes()).hexdigest(),
        },
        "environment": {
            "python": platform.python_version(),
            **{
                name: metadata.version(name)
                for name in ("numpy", "pandas", "microunit")
            },
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "years": years,
        "precondition_probes": probes,
    }
    _refuse_receipt(receipt, inputs)
    _write_receipt(receipt, json.dumps(report, indent=1) + "\n")
    return 0 if equal else 1


if __name__ == "__main__":
    raise SystemExit(main())
