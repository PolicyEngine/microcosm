"""The result files a US staging run carries, and its content policy.

The US national release tool (``tools/build_us_fiscal_refresh_release.py``)
and the US local-area release tool (``tools/build_us_acs_local_release.py``)
stage their runs' files under one content policy: version 2's content checks,
with the US result files that were reviewed to hold rows of aggregates
allowed up to their size limits. A file attached under a name this table does
not list stays out of the run.
"""

from __future__ import annotations

from collections.abc import Mapping

from microcosm.build.staging_v2 import EMITTER_MAX_FILE_BYTES, StagingContentPolicy
from microcosm.data.contract import US_STORED_INPUTS_EVIDENCE_KEY

__all__ = [
    "US_AGGREGATE_ROWS_BYTES",
    "US_STAGING_CONTENT_POLICY",
    "US_STAGING_RESULT_FILES",
    "StagedResultFile",
]

#: The size limit of a US result file reviewed to hold rows of aggregates
#: (lists of objects, one per state, age band, program, reform or target),
#: as version 2 allows a file of no rows.
US_AGGREGATE_ROWS_BYTES = 5 * 1024 * 1024


class StagedResultFile:
    """How a US staging run carries one result file: its version 2 fields.

    ``aggregate_rows_bytes`` is set for a file reviewed to hold rows of
    aggregates, and is then its size limit; a file without it may hold no
    lists of objects and keeps version 2's 5 MiB limit.
    """

    __slots__ = ("aggregate_rows_bytes", "artifact_kind", "classification")

    def __init__(
        self,
        artifact_kind: str,
        classification: str = "aggregate",
        aggregate_rows_bytes: int | None = None,
    ) -> None:
        self.artifact_kind = artifact_kind
        self.classification = classification
        self.aggregate_rows_bytes = aggregate_rows_bytes


_AGGREGATE_ROWS = US_AGGREGATE_ROWS_BYTES
#: The result files a US staging run carries, by logical name (microcosm#1135).
#: Each was checked against version 2's content rules on real US runs: none
#: holds a sensitive or row-level field, an individual record or a row
#: collection, and those that hold rows hold aggregates. A file attached under
#: any other name stays out of the run, with a warning, as does one the
#: content checks refuse.
US_STAGING_RESULT_FILES: Mapping[str, StagedResultFile] = {
    "build_manifest": StagedResultFile(
        "build_metadata", "non_row_level", _AGGREGATE_ROWS
    ),
    "build_record": StagedResultFile(
        "build_metadata", "non_row_level", _AGGREGATE_ROWS
    ),
    # Per-target rows, which the dashboard's calibration view reads: 33.4 MB
    # for the national build in October 2026, up to the emitter's own limit.
    # The local-area build's file was 23.5 MB in October 2026.
    "calibration_diagnostics": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=EMITTER_MAX_FILE_BYTES
    ),
    "demographics": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "esi_premiums": StagedResultFile("validation_summary"),
    "input_coverage": StagedResultFile("validation_summary"),
    "input_mass_parity": StagedResultFile("validation_summary"),
    "qrf_tail_concentration": StagedResultFile("validation_summary"),
    "reform_coverage_smoke": StagedResultFile(
        "validation_summary", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "reform_validation": StagedResultFile(
        "validation_summary", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "release_manifest": StagedResultFile(
        "build_metadata", "non_row_level", _AGGREGATE_ROWS
    ),
    US_STORED_INPUTS_EVIDENCE_KEY: StagedResultFile("validation_summary"),
    "us_aca_take_up": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "us_medicaid_take_up": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "us_medicare_irmaa_holdout": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "us_population_structure_holdout": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "us_snap_caseload_composition_holdout": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "us_snap_state_take_up": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "us_source_coverage": StagedResultFile(
        "validation_summary", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "us_ssi_social_security_holdout": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "us_ssi_take_up": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
    "us_take_up_participation": StagedResultFile(
        "aggregate_diagnostics", aggregate_rows_bytes=_AGGREGATE_ROWS
    ),
}
#: Version 2's content checks with the US files reviewed to hold rows.
US_STAGING_CONTENT_POLICY = StagingContentPolicy(
    aggregate_tables={
        name: result_file.aggregate_rows_bytes
        for name, result_file in US_STAGING_RESULT_FILES.items()
        if result_file.aggregate_rows_bytes is not None
    }
)
