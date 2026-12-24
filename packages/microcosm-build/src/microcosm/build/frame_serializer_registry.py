"""Inventory of production serializers that can encounter Frame dtypes.

This registry is deliberately code, rather than review prose.  Its test scans
every production Python source for writable HDF handles and fails when a new
physical sink has not been classified.  A serializer entry denotes a logical
Frame/table-collection sink; an exclusion denotes an HDF mutation that cannot
receive a Frame column (raw arrays or root attributes only).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HdfWriteSite:
    """One function that opens an HDF file for mutation."""

    path: str
    function: str

    @property
    def key(self) -> str:
        return f"{self.path}::{self.function}"


@dataclass(frozen=True)
class FrameSerializerSpec:
    """A physical serializer whose input includes one or more Frame tables."""

    serializer_id: str
    writer: HdfWriteSite
    backend: str
    routes: tuple[str, ...]
    version_owner: str
    nullable_boolean_storage: str
    direct_hdf_open: bool = True


@dataclass(frozen=True)
class HdfWriteExclusion:
    """A writable HDF site that provably does not serialize Frame columns."""

    exclusion_id: str
    writer: HdfWriteSite
    reason: str


FRAME_TABLE_SERIALIZERS = (
    FrameSerializerSpec(
        serializer_id="frame_checkpoint",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/frame_checkpoint.py",
            "write_frame_checkpoint",
        ),
        backend="h5py",
        routes=("generic Frame checkpoints", "US pool stage checkpoints"),
        version_owner="FRAME_CHECKPOINT_SCHEMA_VERSION",
        nullable_boolean_storage="bool_values_optional_uint8_mask",
    ),
    FrameSerializerSpec(
        serializer_id="nullable_us_h5",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/us_runtime/h5_io.py",
            "_write_nullable_us_h5_file",
        ),
        backend="pandas.HDFStore fixed",
        routes=(
            "stacked terminal pool publication",
            "current legacy two-spine publication facade",
            "US L0 refit export",
        ),
        version_owner="US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION",
        nullable_boolean_storage="numpy_bool_or_object_pd_na_v1",
    ),
    FrameSerializerSpec(
        serializer_id="streamed_nullable_us_h5",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/us_runtime/h5_io.py",
            "write_streamed_nullable_us_h5",
        ),
        backend="pandas.HDFStore fixed, written in row ranges",
        routes=(
            "US ACS calibrated release",
            "US ACS local-area staging H5 (legacy two-spine builder)",
        ),
        version_owner="US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION",
        nullable_boolean_storage="numpy_bool_or_object_pd_na_v1",
    ),
    FrameSerializerSpec(
        serializer_id="uk_single_year_h5",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/uk_runtime/national_frame.py",
            "_write_uk_single_year_tables",
        ),
        backend="pandas.HDFStore table",
        routes=(
            "UK national publication",
            "UK rowwise publication",
            "UK ladder-rowwise publication",
        ),
        version_owner="UK single-year payload contract",
        nullable_boolean_storage="numpy_bool_or_object_pd_na_v1",
    ),
    FrameSerializerSpec(
        serializer_id="axiom_entity_tables",
        writer=HdfWriteSite(
            "packages/microcosm-frame/src/microcosm/frame/adapters/axiom.py",
            "save",
        ),
        backend="pandas.HDFStore table",
        routes=("Axiom adapter entity-table dataset",),
        version_owner="AxiomEntityTableDataset payload contract",
        nullable_boolean_storage="numpy_bool_or_object_pd_na_v1",
    ),
    FrameSerializerSpec(
        serializer_id="policyengine_us_single_year",
        writer=HdfWriteSite(
            "packages/microcosm-frame/src/microcosm/frame/adapters/policyengine_us.py",
            "_write_and_verify",
        ),
        backend="pandas.HDFStore table",
        routes=("PolicyEngine-US adapter export",),
        version_owner="PolicyEngineUSAdapter payload contract",
        nullable_boolean_storage="numpy_bool_or_object_pd_na_v1",
    ),
    FrameSerializerSpec(
        serializer_id="us_annual_static_aging",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/us_annual_static_aging.py",
            "_write_year",
        ),
        backend="pandas.HDFStore table with direct fields",
        routes=("US annual static-aging candidate",),
        version_owner="schema-1 annual static-aging candidate native layout",
        nullable_boolean_storage="numpy_bool_missing_rejected_v1",
    ),
    FrameSerializerSpec(
        serializer_id="legacy_us_two_spine",
        writer=HdfWriteSite(
            "tools/_legacy/build_us_acs_multispine_base.py",
            "_write_dataset",
        ),
        backend=(
            "pandas.HDFStore fixed, written in row ranges through "
            "write_streamed_nullable_us_h5"
        ),
        routes=("preserved directly executable legacy two-spine builder",),
        version_owner="legacy schema-4 publication contract",
        nullable_boolean_storage="numpy_bool_or_object_pd_na_v1",
        # Since tracker task 2.5 · 3 the file is opened by
        # write_streamed_nullable_us_h5, not by _write_dataset itself.
        direct_hdf_open=False,
    ),
    FrameSerializerSpec(
        serializer_id="acs_local_lean_checkpoint",
        writer=HdfWriteSite(
            "tools/build_us_acs_local_release.py",
            "write_lean_checkpoint",
        ),
        backend="pandas.HDFStore fixed",
        routes=("US ACS local lean target-frame checkpoint",),
        version_owner="ACS local checkpoint payload contract",
        nullable_boolean_storage="numpy_bool_or_object_pd_na_v1",
    ),
    FrameSerializerSpec(
        serializer_id="spm_role_derivation_projection",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/us_runtime/"
            "spm_independence_role.py",
            "_write_role_projection",
        ),
        backend="pandas.HDFStore fixed",
        routes=(
            "US SPM independence role stage: scratch parent H5 handed to the "
            "certified derive_spm_role_source",
        ),
        version_owner="derive_spm_role_source parent person/spm_unit contract",
        nullable_boolean_storage="numpy_bool_or_object_pd_na_v1",
    ),
)


HDF_WRITE_EXCLUSIONS = (
    HdfWriteExclusion(
        exclusion_id="native_spm_role_raw_enrichment",
        writer=HdfWriteSite(
            "packages/microcosm-data/src/microcosm/data/h5_enrichment.py",
            "append_native_spm_role",
        ),
        reason=(
            "Copies existing HDF compound-record bytes and appends one validated "
            "non-nullable Boolean array; accepts no Frame or table collection."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="l0_refit_root_attrs",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/us_runtime/"
            "l0_refit_export.py",
            "copy_microcosm_root_attrs",
        ),
        reason="Copies Microcosm-owned root attributes only.",
    ),
    HdfWriteExclusion(
        exclusion_id="us_target_cache_rows",
        writer=HdfWriteSite(
            "tools/build_us_fiscal_refresh_release.py",
            "_write_target_frame_checkpoint",
        ),
        reason=(
            "Writes the US target cache file: target rows as float64 values "
            "with int32 household positions and row offsets, their names and "
            "household IDs, and the household weights; accepts no "
            "Frame or table collection (decision 1.1 · 3)."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="us_release_location_root_attrs",
        writer=HdfWriteSite(
            "tools/build_us_fiscal_refresh_release.py",
            "_write_release_location_attributes",
        ),
        reason=(
            "Copies the base's household-location rule root attributes onto "
            "the release H5 only (microcosm#1047, microcosm#1647)."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="us_release_reference_person_rule_root_attrs",
        writer=HdfWriteSite(
            "tools/build_us_fiscal_refresh_release.py",
            "_write_release_reference_person_rules",
        ),
        reason=(
            "Adds the root attributes that name the rules behind the student debt "
            "and vehicle draws only."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="acs_transfer_raw_draw_bank",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/us_runtime/"
            "acs_transfer_bank.py",
            "write_target",
        ),
        reason="Writes canonical JSON bytes and raw numeric draw bits only.",
    ),
    HdfWriteExclusion(
        exclusion_id="puf_qrf_raw_draw_checkpoint",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/us_runtime/puf_qrf_chain.py",
            "_write_target_checkpoint",
        ),
        reason="Writes canonical JSON bytes and raw numeric draw bits only.",
    ),
    HdfWriteExclusion(
        exclusion_id="uk_weight_root_attrs",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/uk_runtime/national_frame.py",
            "_write_weight_metadata",
        ),
        reason="Adds weight-kind and mass-log root attributes only.",
    ),
    HdfWriteExclusion(
        exclusion_id="uk_energy_price_basis_root_attr",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/uk_runtime/national_frame.py",
            "_write_energy_price_basis",
        ),
        reason=(
            "Adds the energy spending's price-period root attribute only (pe-uk#2571)."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="uk_isa_income_contract_root_attr",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/uk_runtime/national_frame.py",
            "_write_isa_income_contract",
        ),
        reason=(
            "Adds the frame's ISA income contract root attribute only "
            "(policyengine-uk 2.162.2; microcosm#1095, microcosm#1360)."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="uk_savings_income_projection_root_attr",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/uk_runtime/national_frame.py",
            "_write_savings_income_projection",
        ),
        reason=(
            "Adds the savings income projection rule's root attribute only "
            "(policyengine-uk 2.165.2; microcosm#1095, microcosm#1418)."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="uk_smoke_non_release_root_attrs",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/uk_runtime/spine_build.py",
            "_mark_non_release_h5",
        ),
        reason="Adds non-release smoke metadata to existing root attributes only.",
    ),
    HdfWriteExclusion(
        exclusion_id="puf_equivalence_raw_draw_observer",
        writer=HdfWriteSite(
            "tools/build_us_puf_support_base.py",
            "observe_primary_qrf",
        ),
        reason="Optional equivalence observer writes float draw bits and attrs only.",
    ),
    HdfWriteExclusion(
        exclusion_id="puf_monolith_geography_attrs",
        writer=HdfWriteSite(
            "tools/build_us_puf_support_base.py",
            "_run_all_steps",
        ),
        reason="Adds geography provenance root attributes only.",
    ),
    HdfWriteExclusion(
        exclusion_id="puf_staged_geography_attrs",
        writer=HdfWriteSite(
            "tools/build_us_puf_support_base.py",
            "_export_staged_result",
        ),
        reason="Adds geography provenance root attributes only.",
    ),
    HdfWriteExclusion(
        exclusion_id="us_base_sample_root_attrs",
        writer=HdfWriteSite(
            "tools/sample_us_base_households.py",
            "write_root_attributes",
        ),
        reason=(
            "Copies the base H5's root attributes onto its seeded sample only "
            "(microcosm#1859)."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="acs_donor_receipt_qualification_raw_append",
        writer=HdfWriteSite(
            "tools/build_us_acs_donor_receipt_qualification.py",
            "append_boolean_fields",
        ),
        reason=(
            "Copies existing HDF compound-record bytes and appends validated "
            "non-nullable Boolean arrays to the person and spm_unit tables; "
            "accepts no Frame or table collection."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="us_processed_asec_source",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/us_runtime/"
            "asec_processed_source.py",
            "write_asec_processed_store",
        ),
        reason=(
            "Writes a processed CPS ASEC source file (census_cps_YYYY.h5) in "
            "the archived loader's format: the Census person, family, "
            "household, tax_unit and spm_unit tables as fixed-format pandas "
            "frames. It accepts only an AsecProcessedTables, and refuses any "
            "other object, a mapping of tables included. The container does "
            "not vouch for its tables, so before writing anything it refuses "
            "any table with an extension dtype (the nullable string, Int64 "
            "and boolean dtypes a Frame uses, categoricals and Arrow "
            "included; only pandas 3's default str is converted, to object "
            "text), a missing value in a column or the index, or object "
            "values other than str and int. No Frame dtype reaches the file "
            "(microcosm#1204)."
        ),
    ),
    HdfWriteExclusion(
        exclusion_id="release_simulation_household_sample",
        writer=HdfWriteSite(
            "packages/microcosm-build/src/microcosm/build/release_simulation_script.py",
            "write_sample",
        ),
        reason=(
            "Writes a seeded household sample of a published dataset file, in "
            "the throwaway environment that simulates it before an upload or a "
            "promotion: the tables pandas reads from that file, in their stored "
            "formats, with weight columns scaled, and its root attributes and "
            "other nodes copied; only the country model's loader reads it, and "
            "it is never published. Accepts no Frame (microcosm#1976)."
        ),
    ),
)


__all__ = [
    "FRAME_TABLE_SERIALIZERS",
    "HDF_WRITE_EXCLUSIONS",
    "FrameSerializerSpec",
    "HdfWriteExclusion",
    "HdfWriteSite",
]
