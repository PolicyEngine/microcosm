#!/usr/bin/env python
"""Build uk/hmrc_spi_scotland_property_band_shares.json from the SPI 2023-24 tape.

Scotland's taxpayers with property income, and their net property income,
split by SPI Table 3.7's ranges of total income (microcosm#1999). The method
is ``uk_runtime/scottish_property_bands.py``'s. The tool reads:

- the SPI 2023-24 Public Use Tape (UK Data Service SN 9638), checked against
  its reviewed SHA-256 (``spi_income.verify_spi_donor_identity``);
- HMRC's SPI collated tables 3.1 to 3.11 for 2023-24, checked against theirs
  (``hmrc_income.verify_hmrc_spi_collated_ods``), for the UK Table 3.7
  property cells each band is set to;
- the contract's UK Table 3.7 property rows, for the uprating indices the
  split moves by, applied through the runtime's own appliers
  (``uk_runtime.ledger_targets.apply_declared_uk_uprating``).

It writes the shares of the merged bands and, with ``--write-contract``, the
contract's band rows and their registry parity entries, each band row next to
its total row, and the band rows' subset relations in the cross-grain
declarations (``scottish_property_bands.scottish_property_band_relations``).
``--check`` writes nothing and fails when the committed resource, contract or
declarations are not what the inputs give.

The tape is licensed (UK Data Service End User Licence). The tool prints its
audit, record counts and effective sizes by merged band, to the terminal and
never to a file; the resource holds shares only.

    uv run --no-sync python tools/build_uk_scottish_property_band_shares.py \\
        --spi-tab <dir>/put2324uk.tab \\
        --hmrc-ods <dir>/Collated_Tables_3_1_to_3_11_2324.ods \\
        --built-on YYYY-MM-DD --write-contract
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from microcosm.build.derived_resource import render_json, stale_reasons
from microcosm.build.ledger_targets import LedgerTargetReference
from microcosm.build.uk_runtime.cross_grain_declarations import (
    UK_CROSS_GRAIN_DECLARATIONS_RESOURCE,
)
from microcosm.build.uk_runtime.hmrc_income import (
    HMRC_SPI_BUILD_PERIOD,
    HMRC_SPI_COLLATED_ODS_FILENAME,
    HMRC_SPI_COLLATED_ODS_URL,
    materialize_hmrc_spi_income_band_targets,
    verify_hmrc_spi_collated_ods,
)
from microcosm.build.uk_runtime.hmrc_uprating import UK_HMRC_TAXPAYER_COUNTS_RESOURCE
from microcosm.build.uk_runtime.ledger_targets import apply_declared_uk_uprating
from microcosm.build.uk_runtime.scottish_property_bands import (
    BAND_TARGET_MEASURES,
    MINIMUM_EFFECTIVE_SIZE,
    SCOTTISH_PROPERTY_BAND_RESOURCE,
    SCOTTISH_PROPERTY_TOTAL_TARGETS,
    UK_PROPERTY_BAND_TARGETS,
    ScottishPropertyBandShares,
    contract_with_scottish_property_bands,
    declarations_with_scottish_property_band_relations,
    render_contract,
    render_declarations,
    scottish_property_band_payload,
    tabulate_scottish_property_bands,
)
from microcosm.build.uk_runtime.spi_income import (
    SPI_DONOR_DOI,
    SPI_DONOR_FILENAME,
    SPI_DONOR_INCOME_YEAR,
    SPI_DONOR_RELEASE,
    SPI_DONOR_UKDS_STUDY,
    read_spi_donor_tape,
    verify_spi_donor_identity,
)
from microcosm.calibrate.registry import TargetRegistry, TargetSpec

PACKAGE = (
    Path(__file__).resolve().parents[1]
    / "packages/microcosm-build/src/microcosm/build/uk"
)
DEFAULT_OUT = PACKAGE / SCOTTISH_PROPERTY_BAND_RESOURCE
DEFAULT_CONTRACT = PACKAGE / "uk_population_targets.json"
DEFAULT_DECLARATIONS = PACKAGE / UK_CROSS_GRAIN_DECLARATIONS_RESOURCE
#: The SPI Table 3.7 component whose cells each band is set to.
TABLE_3_7_PROPERTY_COMPONENT = "property_income"
TABLE_3_7_SHEET = "Table_3_7"


def published_property_cells(
    ods: Path,
) -> tuple[dict[str, dict[int, float]], dict[str, Any]]:
    """UK Table 3.7's property cells by lower edge, and the ODS's identity."""

    identity = verify_hmrc_spi_collated_ods(ods)
    surface = materialize_hmrc_spi_income_band_targets(
        identity, build_period=HMRC_SPI_BUILD_PERIOD
    )
    cells: dict[str, dict[int, float]] = {
        measure: {} for measure in BAND_TARGET_MEASURES
    }
    for record in surface.targets:
        if record.component != TABLE_3_7_PROPERTY_COMPONENT:
            continue
        if record.measure not in cells:
            raise ValueError(
                f"Unexpected Table 3.7 property measure {record.measure!r}."
            )
        edge = int(record.total_income_lower_bound)
        if edge in cells[record.measure]:
            raise ValueError(
                f"Two Table 3.7 property {record.measure} cells open at {edge}."
            )
        cells[record.measure][edge] = float(record.value)
    if not cells["count"] or set(cells["count"]) != set(cells["amount"]):
        raise ValueError(
            "Table 3.7's property counts and amounts must name the same bands."
        )
    source = {
        "filename": HMRC_SPI_COLLATED_ODS_FILENAME,
        "url": HMRC_SPI_COLLATED_ODS_URL,
        "sha256": identity.sha256,
        "table": TABLE_3_7_SHEET,
        "component": TABLE_3_7_PROPERTY_COMPONENT,
    }
    return cells, source


def band_growth(
    contract: Mapping[str, Any], edges: Sequence[int], calibration_year: int
) -> tuple[dict[str, dict[int, float]], dict[str, str]]:
    """Each Table 3.7 band's factor to the calibration year, per measure.

    The factor is the one the runtime gives the contract's UK Table 3.7
    property row for the band: the row's declared ``uprating_index`` applied
    to a unit value opening in the tape's tax year.
    """

    targets = {target["target_id"]: target for target in contract["targets"]}
    growth: dict[str, dict[int, float]] = {}
    indices: dict[str, str] = {}
    for measure in BAND_TARGET_MEASURES:
        row_id = UK_PROPERTY_BAND_TARGETS[measure]
        index = str(targets[row_id].get("uprating_index") or "")
        if not index:
            raise ValueError(f"{row_id} declares no uprating_index.")
        specs = [
            TargetSpec(
                name=f"{row_id}_{edge}",
                entity="person",
                value=1.0,
                measure=measure,
                period=calibration_year,
                source=f"SPI Table 3.7 property band from {edge}",
                metadata={
                    "ledger_period_type": "tax_year",
                    "ledger_fact_period": str(SPI_DONOR_INCOME_YEAR),
                    "ledger_filter_total_income_lower_bound": str(edge),
                },
            )
            for edge in edges
        ]
        reference = LedgerTargetReference(
            name=row_id,
            ledger_selector={"source_name": "hmrc"},
            entity="person",
            measure=measure,
            period=calibration_year,
            uprating_index=index,
        )
        aligned = apply_declared_uk_uprating(
            reference, TargetRegistry(specs, country="uk")
        )
        growth[measure] = {
            edge: float(spec.value)
            for edge, spec in zip(edges, aligned.specs, strict=True)
        }
        indices[measure] = index
    return growth, indices


def _resource_sha256(name: str) -> str:
    data = resources.files("microcosm.build.uk").joinpath(name).read_bytes()
    return hashlib.sha256(data).hexdigest()


def build(
    *,
    spi_tab: Path,
    hmrc_ods: Path,
    contract: Mapping[str, Any],
    calibration_year: int,
    built_on: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The resource payload and the private audit."""

    tape_identity = verify_spi_donor_identity(spi_tab)
    tape = read_spi_donor_tape(tape_identity.path)
    published, table_source = published_property_cells(hmrc_ods)
    edges = sorted(published["count"])
    growth, indices = band_growth(contract, edges, calibration_year)
    bands, audit = tabulate_scottish_property_bands(tape, published, growth)
    inputs = {
        "spi_tape": {
            "release": SPI_DONOR_RELEASE,
            "ukds_study": SPI_DONOR_UKDS_STUDY,
            "doi": SPI_DONOR_DOI,
            "filename": SPI_DONOR_FILENAME,
            "sha256": tape_identity.sha256,
        },
        "hmrc_spi_table_3_7": table_source,
        "uprating": {
            "resource": UK_HMRC_TAXPAYER_COUNTS_RESOURCE,
            "sha256": _resource_sha256(UK_HMRC_TAXPAYER_COUNTS_RESOURCE),
            "rows": dict(UK_PROPERTY_BAND_TARGETS),
            "indices": indices,
        },
    }
    parameters = {
        "calibration_year": calibration_year,
        "minimum_effective_size": MINIMUM_EFFECTIVE_SIZE,
        "universe": (
            "Taxpayers (TAXPAYER 1) with INCPROP above zero, weighted by FACT; "
            "Scottish where SCOT_TXP is 1. Bands on TI."
        ),
        "table_3_7_lower_edges": list(edges),
        "growth_by_table_3_7_band": {
            measure: [growth[measure][edge] for edge in edges]
            for measure in BAND_TARGET_MEASURES
        },
        "total_rows": dict(SCOTTISH_PROPERTY_TOTAL_TARGETS),
    }
    payload = scottish_property_band_payload(
        bands, inputs=inputs, parameters=parameters, built_on=built_on
    )
    return payload, audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spi-tab", type=Path, required=True, help=SPI_DONOR_FILENAME)
    parser.add_argument(
        "--hmrc-ods", type=Path, required=True, help=HMRC_SPI_COLLATED_ODS_FILENAME
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--declarations", type=Path, default=DEFAULT_DECLARATIONS)
    parser.add_argument("--calibration-year", type=int, default=2025)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--built-on", required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--write-contract",
        action="store_true",
        help=(
            "Also write the band rows and their parity entries into --contract, "
            "and their subset relations into --declarations."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Write nothing; fail when the committed files are not current.",
    )
    args = parser.parse_args(argv)

    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    payload, audit = build(
        spi_tab=args.spi_tab,
        hmrc_ods=args.hmrc_ods,
        contract=contract,
        calibration_year=args.calibration_year,
        built_on=args.built_on,
    )
    print("PRIVATE audit (licensed tape; never publish or commit):", file=sys.stderr)
    print(json.dumps(audit, indent=1), file=sys.stderr)

    shares = ScottishPropertyBandShares.from_payload(payload)
    banded = contract_with_scottish_property_bands(contract, shares)
    contract_text = render_contract(banded)
    declarations_text = render_declarations(
        declarations_with_scottish_property_band_relations(
            json.loads(args.declarations.read_text(encoding="utf-8")), banded
        )
    )
    if args.check:
        reasons = stale_reasons(args.out, payload)
        if (
            args.write_contract
            and args.contract.read_text(encoding="utf-8") != contract_text
        ):
            reasons.append(f"{args.contract.name}: the band rows are not current")
        if (
            args.write_contract
            and args.declarations.read_text(encoding="utf-8") != declarations_text
        ):
            reasons.append(
                f"{args.declarations.name}: the band rows' relations are not current"
            )
        for reason in reasons:
            print(reason, file=sys.stderr)
        return 1 if reasons else 0
    args.out.write_text(render_json(payload), encoding="utf-8")
    print(f"Wrote {args.out}")
    if args.write_contract:
        args.contract.write_text(contract_text, encoding="utf-8")
        print(f"Wrote the band rows into {args.contract}")
        args.declarations.write_text(declarations_text, encoding="utf-8")
        print(f"Wrote the band rows' relations into {args.declarations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
