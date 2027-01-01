"""Orchestrate optional ACS augmentation of an ASEC-by-PUF base pool.

This is the narrow integration seam between the independently testable ACS
stages.  It deliberately does not own acquisition, native mappings, transfer
models, or pool-mass policy: it invokes those stages in order and gathers
their provenance for a build manifest.

The disabled path is an identity contract.  When ``source`` is ``None`` no
option is validated and no ACS stage is called; the result carries the exact
same base :class:`~microcosm.frame.Frame` object.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import FitWeightRecord
from microcosm.build.us_runtime.acs_inputs import (
    map_acs_native_inputs,
    with_acs_spm_independence_role,
    without_acs_group_quarters_children,
)
from microcosm.build.us_runtime.acs_local_auto_loans import (
    with_acs_local_auto_loans,
)
from microcosm.build.us_runtime.acs_local_coverage_anchors import (
    with_acs_local_coverage_anchors,
)
from microcosm.build.us_runtime.acs_local_cps_predictors import (
    AcsLocalDonor,
    acs_cps_race_predictors,
    require_acs_local_obbba_input_universes,
)
from microcosm.build.us_runtime.acs_local_dependent_income import (
    ACS_LOCAL_DEPENDENT_INCOME_KEY,
    with_acs_local_dependent_income,
)
from microcosm.build.us_runtime.acs_local_esi_premiums import (
    acs_local_esi_premium_transfer_target_families,
    with_acs_local_esi_premium_anchor,
)
from microcosm.build.us_runtime.acs_local_farm_rent_holders import (
    ACS_LOCAL_FARM_RENT_HOLDERS_KEY,
    farm_rent_returns,
    with_acs_local_farm_rent_holders,
)
from microcosm.build.us_runtime.acs_local_group_quarters_housing import (
    with_acs_local_group_quarters_housing,
)
from microcosm.build.us_runtime.acs_local_hours import (
    acs_local_hours_transfer_target_families,
    complete_acs_local_under15_hours,
    require_acs_local_hours_fallback_universe,
)
from microcosm.build.us_runtime.acs_local_income import (
    ACS_LOCAL_INCOME_DONOR_CHANNEL,
    ACS_LOCAL_INCOME_PREDICTOR_EXTENSIONS,
    acs_local_income_transfer_target_families,
    map_acs_local_other_income,
    record_acs_local_income_transfer,
    require_acs_local_income_donor,
    without_acs_local_other_income,
)
from microcosm.build.us_runtime.acs_local_overtime import (
    with_acs_local_overtime,
)
from microcosm.build.us_runtime.acs_local_receipt_anchors import (
    require_acs_receipt_anchor_sources,
    with_acs_local_snap_receipt_anchor,
)
from microcosm.build.us_runtime.acs_local_se_health_premiums import (
    with_acs_local_se_health_premiums,
)
from microcosm.build.us_runtime.acs_local_snap_asset_predictors import (
    ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY,
    require_acs_snap_asset_donor,
    transfer_acs_snap_asset_draws,
)
from microcosm.build.us_runtime.acs_local_spm_units import (
    split_acs_adult_nonrelative_spm_units,
)
from microcosm.build.us_runtime.acs_local_status_inputs import (
    map_acs_local_status_inputs,
)
from microcosm.build.us_runtime.acs_local_student_flag import (
    with_acs_local_student_flag,
    with_acs_own_children,
)
from microcosm.build.us_runtime.acs_local_tax_scale_predictors import (
    ACS_LOCAL_TAX_SCALE_PREDICTORS_KEY,
    transfer_acs_inputs_on_tax_scale,
)
from microcosm.build.us_runtime.acs_local_tips import with_acs_local_tips
from microcosm.build.us_runtime.acs_local_weeks_deferrals import (
    with_acs_local_weeks_deferrals,
)
from microcosm.build.us_runtime.acs_local_wic_take_up import (
    require_complete_us_wic_take_up,
    with_acs_local_wic_take_up,
)
from microcosm.build.us_runtime.acs_local_work_disability import (
    map_acs_local_work_disability_inputs,
    record_acs_local_work_disability_transfer,
)
from microcosm.build.us_runtime.acs_own_investment import (
    with_own_investment,
    with_own_investment_and_farm_rent_holders,
)
from microcosm.build.us_runtime.acs_pums import (
    DEFAULT_CHUNKSIZE,
    AcsPumsSource,
    build_acs_pums_unit_frame,
)
from microcosm.build.us_runtime.acs_transfer import (
    ACS_DONOR_CHANNEL_AUTO,
    ASEC_PUF_DONOR_SPINE,
    DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
    TargetFamilies,
    normalize_acs_pension_donor,
    transfer_acs_inputs,
)
from microcosm.build.us_runtime.base_pool import (
    ACS_POOL_BLOCK_LOCATION_METADATA_KEY,
    preflight_pooled_ladder_geography,
    validate_pool_location_options,
    with_optional_acs_spine,
)
from microcosm.build.us_runtime.block_location import (
    US_BLOCK_LOCATION_RULE_ID,
    US_LOCATION_RULE_BLOCK_V1,
    US_LOCATION_RULE_LEGACY,
    UsLocationLadder,
    location_geography_columns,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
)
from microcosm.build.us_runtime.educational_attainment import (
    US_CPS_EDUCATIONAL_ATTAINMENT_STAGE_COLUMNS,
)
from microcosm.build.us_runtime.puma_ladder import (
    UsPumaLadder,
    us_puma_ladder_assignment_summary,
)
from microcosm.build.us_runtime.relationship_inputs import (
    US_UNMARRIED_PARTNER_FLAG,
)
from microcosm.build.us_runtime.spm_role_source import NATIVE_SPM_ROLE
from microcosm.build.us_runtime.ssdi_medicare_months import (
    US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.support_provenance import BASE_ASEC_SUPPORT_CHANNEL
from microcosm.frame import Frame

__all__ = ["AcsMultispineResult", "build_optional_acs_multispine"]


@dataclass(frozen=True)
class AcsMultispineResult:
    """A base-pool frame plus ACS build and fit provenance.

    ``fit_records`` remains typed so the caller can pass it directly to the
    build-level weights audit. ``provenance`` contains the same fit evidence,
    along with loader, native-input, and imputed-input records, converted to
    values accepted by strict ``json.dumps(..., allow_nan=False)``.
    ``provenance["withheld_native_inputs"]`` maps each ACS native column
    left off the ACS spine, because the base lacks it, to the reason.
    ``provenance["spm_independence_role"]`` is the ACS role receipt, or
    ``None`` when the base carries no role for the ACS spine to match.
    ``provenance["acs_group_quarters_children"]`` is the interim drop's
    receipt, or ``None`` when the caller kept those records.
    """

    frame: Frame
    fit_records: tuple[FitWeightRecord, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)


def build_optional_acs_multispine(
    base: Frame,
    source: AcsPumsSource | None = None,
    *,
    chunksize: int = DEFAULT_CHUNKSIZE,
    acs_share: float = 0.5,
    target_families: TargetFamilies | None = None,
    hours_donor: Frame | None = None,
    hours_donor_factory: Callable[[Frame], tuple[Frame, Frame, dict[str, object]]]
    | None = None,
    hours_under15_policy: str | None = None,
    esi_premium_donor_factory: Callable[[Frame], tuple[Frame, dict[str, object]]]
    | None = None,
    work_disability_inputs: bool = False,
    status_inputs: bool = False,
    family_links: bool = False,
    income_transfer: bool = False,
    se_health_premiums: bool = False,
    weeks_deferrals: bool = False,
    group_quarters_housing: bool = False,
    coverage_anchors: bool = False,
    student_rule: bool = False,
    own_children_from_relationship: bool = False,
    native_receipt_anchors: bool = False,
    wic_take_up: bool = False,
    semp_covers_partnership_income: bool = False,
    tax_scale_predictors: bool = False,
    snap_asset_predictors: bool = False,
    dependent_income: bool = False,
    own_investment: bool = False,
    farm_rent_holders: bool = False,
    tips_donor: AcsLocalDonor | None = None,
    overtime_donor: AcsLocalDonor | None = None,
    auto_loans_donor: AcsLocalDonor | None = None,
    split_adult_nonrelative_spm_units: bool = False,
    donor_spine: str = ASEC_PUF_DONOR_SPINE,
    donor_channel: str | None = ACS_DONOR_CHANNEL_AUTO,
    seed: int = 0,
    n_estimators: int = 100,
    max_targets_per_fit: int = DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
    puma_ladder: UsPumaLadder | None = None,
    geography_seed: int = 0,
    expected_congressional_district_vintage: str | None = (
        CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
    ),
    drop_group_quarters_children: bool = False,
    location_rule: str = US_LOCATION_RULE_LEGACY,
    block_ladder: UsLocationLadder | None = None,
    location_seed: int = 0,
    location_clones: int = 1,
    donor_location_rule: str | None = None,
) -> AcsMultispineResult:
    """Optionally build, transfer, and append the ACS 2024 1-year spine.

    The already-built ``base`` is both the ASEC-by-PUF transfer donor and the
    pool being augmented.  Calibration is intentionally outside this seam.
    When provided, ``hours_donor`` supplies a separately qualified ASEC-only
    fallback for usual-hours cells unresolved by the native WKHP mapping.
    Alternatively, ``hours_donor_factory`` qualifies that donor lazily: a
    source-complete ACS spine never needs its raw ASEC fields opened.
    ``work_disability_inputs`` (the ACS local lane, microcosm#1021) writes
    native ``is_disabled``/``is_blind``/``weeks_worked`` on every ACS row
    before any transfer, so the null-only transfer leaves them alone; its
    receipt is ``provenance["acs_local_work_disability"]``.
    ``status_inputs`` (the ACS local lane, microcosm#1720) writes
    ``is_separated``/``is_surviving_spouse`` from ``A_MARITL`` and the four
    ``POCCU2`` occupation flags from ``detailed_occupation_recode`` under the
    donor's own rules, and ``is_military`` from ACS ``MIL`` == 1, on every ACS
    row before any transfer; no transfer plan names them. Its receipt is
    ``provenance["acs_local_status_inputs"]``.
    ``income_transfer`` (the ACS local lane, microcosm#1022) runs a separate
    ASEC-channel QRF pass for the SNAP-relevant income leaves the shared plan
    does not carry, with its own local-only plan and two opt-in predictor
    extensions for that call alone (ACS ``OIP`` for child support, an
    ACS-aligned ``RETP`` analog for disability and account distributions);
    the shared transfer and its execution contract are unchanged. Its receipt
    is ``provenance["acs_local_income_transfer"]``.
    ``weeks_deferrals`` (the ACS local lane, microcosm#1720) runs a separate
    ASEC-channel QRF pass for ``weeks_unemployed`` and three retirement
    deferrals right after the shared transfer, whose
    ``unemployment_compensation`` the weeks family reads through a predictor
    extension of that call alone; every earlier fit has drawn by then, so
    their draws are unchanged. Its receipt is
    ``provenance["acs_local_weeks_deferrals"]``.
    ``coverage_anchors`` (the ACS local lane, microcosm#1720) writes ACS
    ``HINS1`` over the transferred ``has_esi`` and applies ``HINS2`` to the
    two transferred direct-purchase flags, after every transfer (so the
    shared plan's chain and every other draw are unchanged) and before the
    self-employed premium attribution, which reads ``has_esi``. Its receipt
    is ``provenance["acs_local_coverage_anchors"]``.
    ``se_health_premiums`` (the ACS local lane, microcosm#1720) runs the
    donor's self-employed premium attribution
    (:func:`~.other_health_insurance.attribute_us_se_health_premiums`) on the
    ACS rows after the shared transfer, whose post-transfer structure has
    settled the self-employment components it reads, and before pooling; it
    fills only missing ``is_self_employed`` and ``health_insurance_premiums``
    cells. Its receipt is ``provenance["acs_local_se_health_premiums"]``.
    ``group_quarters_housing`` (the ACS local lane, microcosm#975 and
    microcosm#1720) sets the transferred
    ``takes_up_housing_assistance_if_eligible`` False on every ACS SPM unit
    in group quarters (``TYPEHUGQ`` 2/3) after the shared transfer, whose
    plan is unchanged, and before pooling. Its receipt is
    ``provenance["acs_local_group_quarters_housing"]``.
    ``native_receipt_anchors`` (the ACS local lane, microcosm#1022) replaces
    the transferred ``receives_snap`` with native household ``FS`` on every
    ACS SPM unit after the shared transfer, whose plan is unchanged, and
    before pooling, so no donor row reaches it; its receipt (with the ``PAP``
    public-assistance counts it records against ``receives_tanf``) is
    ``provenance["acs_local_receipt_anchors"]``. The source is checked before
    any fit.
    ``wic_take_up`` (the ACS local lane, microcosm#1154, the design of
    microcosm#1156) draws the ACS rows' ``takes_up_wic_if_eligible`` with the
    national generator after the shared transfer, which completes the
    pregnancy and own-children inputs it reads, and before pooling, while the
    loader's source identity keys each draw. The donor's decisions are kept:
    they must be complete before the ACS spine is loaded, and the pooled frame
    after assembly. Its receipt is ``provenance["wic_take_up"]``.
    ``semp_covers_partnership_income`` (the ACS local lane, microcosm#1387)
    tells the shared transfer that ACS ``SEMP`` already includes
    own-partnership income, so a ``partnership_income`` draw is kept at zero
    where the row's or its tax unit's SEMP accounts for it (see
    :func:`~microcosm.build.us_runtime.acs_transfer.keep_semp_covered_partnership_income`).
    Only the shared call receives it; the hours, income and ESI passes do
    not draw ``partnership_income``.
    ``tax_scale_predictors`` (the ACS local lane, microcosm#2022, tax-only)
    makes the shared transfer two calls
    (:func:`~microcosm.build.us_runtime.acs_local_tax_scale_predictors.transfer_acs_inputs_on_tax_scale`).
    The tax call fits the plan's person and tax-unit ``puf_tax_itemization``
    families on every donor row, the person family reading the ACS ``RETP``
    and ``INTP`` answers on that donor's scale (by weighted rank within
    state, age band and tax-unit role) in place of the shared retirement and
    investment predictors. The other call fits every other family as without
    the switch, on ``donor_channel`` with the shared predictors. The hours,
    income and ESI passes before them and the weeks pass after them see the
    frame they see without it, the temporary columns are dropped before the
    other call, the receipt is ``provenance["acs_local_tax_scale_predictors"]``
    and the tax call's resolved channel is
    ``fit_configuration["tax_families_donor_channel"]``.
    ``snap_asset_predictors`` (the ACS local lane, microcosm#1712) draws
    ``bank_account_assets``, ``bond_assets`` and ``stock_assets`` again after
    the shared transfer, in a call of their own whose person family also
    reads household SNAP receipt (donor ``receives_snap``, ACS ``FS``)
    (:func:`~microcosm.build.us_runtime.acs_local_snap_asset_predictors.transfer_acs_snap_asset_draws`).
    The shared calls run as without the switch, so every other target keeps
    its draws; the asset call fits on ``donor_channel``, the rows of the
    shared call that drew the three, with the same seed. It requires
    ``native_receipt_anchors``, whose source check reads ``FS`` before any
    fit and whose anchor keeps ``receives_snap`` consistent with it, and the
    donor's SPM units must carry a readable ``receives_snap`` (checked before
    the ACS spine is loaded). The weeks pass after it reads no asset. Its
    receipt is ``provenance["acs_local_snap_asset_predictors"]`` and its
    resolved channel ``fit_configuration["snap_asset_donor_channel"]``.
    ``dependent_income`` sets ACS dependents' income to their own answers
    after all tax items have been drawn, before pooling. Its receipt is
    ``provenance["acs_local_dependent_income"]``.
    ``farm_rent_holders`` (the ACS local lane) takes farm rent off ACS returns
    after the dependents' step, until gains and losses are each as common as on
    ``base``'s returns, by the national base's own rule. ``base`` is read before
    any fit. No later step reads farm rent, so no other column changes. Its
    receipt is ``provenance["acs_local_farm_rent_holders"]``. With
    ``own_investment`` too, each person's INTP answer is split before and after
    it, so what a return loses in farm rent goes to its other investment income.
    ``tips_donor``, ``overtime_donor`` and ``auto_loans_donor`` (the ACS
    local lane, microcosm#1720) run the donor release's own SIPP tip, CPS ORG
    wage and FLSA premium, and SCF car-loan functions on the ACS rows, in
    that order, after every other ACS-only step and before pooling; each
    fills only missing cells of the three OBBBA inputs (``tip_income`` and
    ``treasury_tipped_occupation_code``; ``fsla_overtime_premium`` and its
    ORG inputs; ``qualified_passenger_vehicle_loan_interest`` and the two
    SCF amounts), and runs only when its donor is given. The overtime step
    reads reference-week hours from the shared transfer and the exemption
    flags ``status_inputs`` writes, so it requires that step; ACS ``RAC1P``
    and ``HISP``, which the overtime and car-loan models read through the
    release predictor crosswalk, are checked before any fit. So are native
    wages, which all three steps read, and weeks worked, which the overtime
    step reads: once the native mappings have landed, the same reads refuse
    a blank inside either item's universe. The car-loan
    share of qualifying interest is computed on the ACS rows' own design
    weights, and the receipt records the donor release's own share beside it.
    Their receipts are ``provenance["acs_local_tips"]``,
    ``provenance["acs_local_overtime"]`` and
    ``provenance["acs_local_auto_loans"]``.
    ``esi_premium_donor_factory`` (the ACS local lane, microcosm#454)
    qualifies the base as the donor of the employer premium and returns its
    ASEC observation role. The premium then reaches the ACS rows through its
    own ASEC-only pass, after the income pass and immediately before the
    shared transfer, so the hours and income passes see the frame they saw
    without it. After pooling, the frame is held to the donor rows' premium
    per unit of household mass
    (:func:`~.acs_local_esi_premiums.with_acs_local_esi_premium_anchor`). Its
    receipt is ``provenance["local_esi_premiums"]``.
    ``split_adult_nonrelative_spm_units`` (the ACS local lane, microcosm#1023)
    gives every ACS roommate and other nonrelative aged 15 or over an SPM unit
    of their own, per the Census SPM unit definition, on the loader frame
    before any mapping or transfer; its receipt is
    ``provenance["acs_local_spm_units"]``. The default keeps the loader's one
    SPM unit per ACS household, which the pool lane still uses.
    Where ``base`` carries ``months_receiving_social_security_disability``
    (microcosm#876), every ACS row gets 0 months, and
    ``provenance["zeroed_acs_person_columns"]`` names the column.

    Large intermediate frames are released as soon as the next stage has
    materialized its own frame.  This cannot make the final dense pool small,
    but it avoids retaining the raw, mapped, transferred, and pooled versions
    together for the rest of the build.

    ``location_rule`` defaults to ``"legacy"``: the PUMA-ladder assignment
    above, unchanged. ``"block_v1"`` (microcosm#696) locates every pooled
    household on one 2020 block from ``block_ladder`` instead
    (:func:`~microcosm.build.us_runtime.base_pool.with_optional_acs_spine`);
    its record lands in ``provenance["household_location"]``.
    ``donor_location_rule`` is the location rule ``base`` recorded;
    ``block_v1`` keeps each donor's block, so it refuses a base located under
    any other rule. The location options are validated before the ACS spine
    is loaded.
    """

    if source is None:
        return AcsMultispineResult(
            frame=base,
            provenance={"enabled": False},
        )
    block_location = location_rule != US_LOCATION_RULE_LEGACY
    if (
        block_location
        or block_ladder is not None
        or location_seed != 0
        or location_clones != 1
        or donor_location_rule is not None
    ):
        validate_pool_location_options(
            location_rule,
            block_ladder=block_ladder,
            location_seed=location_seed,
            location_clones=location_clones,
            geography_seed=geography_seed,
            donor_location_rule=donor_location_rule,
        )

    if wic_take_up:
        # microcosm#1154: the donor's WIC decisions are kept, never redrawn,
        # so they must be complete before any ACS record is loaded.
        require_complete_us_wic_take_up(base.table("person"), what="ACS pool donor")
    if overtime_donor is not None and not status_inputs:
        raise ValueError(
            "The ACS local overtime step reads the exemption flags the "
            "status-inputs step writes; pass status_inputs=True (microcosm#1720)."
        )
    if snap_asset_predictors:
        # Local lane only (microcosm#1712): ACS FS is read through the
        # receipt anchor's source check before any fit, and the anchor keeps
        # receives_snap consistent with it after the asset call.
        if not native_receipt_anchors:
            raise ValueError(
                "The SNAP asset predictor reads ACS FS, which the receipt anchor "
                "checks and applies; pass native_receipt_anchors=True "
                "(microcosm#1712)."
            )
        require_acs_snap_asset_donor(base)
    farm_rent_donor = farm_rent_returns(base) if farm_rent_holders else None
    family_link_tables: dict[str, pd.DataFrame] = {}
    loader_rules: dict[str, Any] = {}
    if student_rule:
        loader_rules["student_rule"] = True
    if family_links:
        loader_rules.update(family_links=True, family_link_tables=family_link_tables)
    raw_acs, loader_metadata = build_acs_pums_unit_frame(
        source, chunksize=chunksize, **loader_rules
    )
    loader_provenance = _json_ready_mapping(loader_metadata)
    if native_receipt_anchors:
        # Local lane only (microcosm#1022): refuse a source whose FS or PAP
        # the post-transfer anchor cannot read before any fit runs.
        require_acs_receipt_anchor_sources(raw_acs)
    if overtime_donor is not None or auto_loans_donor is not None:
        # Local lane only (microcosm#1720): refuse a source whose RAC1P or
        # HISP the ORG and SCF models cannot read before any fit runs.
        acs_cps_race_predictors(raw_acs.table("person"))

    # Interim (microcosm#1263, d1484): a group-quarters child under 15 can
    # have no classified SPM adult, and an engine that measures every unit
    # refuses the whole population's SPM measurement for one. The caller
    # decides from its engine. The drop runs on the raw PUMS frame, before
    # the native mapping, so every receipt from here on (native coverage, the
    # hours completion, the role) counts exactly the staged rows.
    group_quarters_children_provenance = None
    if drop_group_quarters_children:
        dropped = without_acs_group_quarters_children(raw_acs, age_column="AGEP")
        raw_acs = dropped.frame
        group_quarters_children_provenance = _json_ready_mapping(dropped.provenance)
        del dropped
    spm_units = None
    if split_adult_nonrelative_spm_units:
        # Local lane only (microcosm#1023): the loader is shared with the pool
        # and keeps one SPM unit per household. The split lands before the
        # native mapping, so tenure maps through the new SPM membership, and
        # before the transfers, so SPM-unit targets are fit to the new units.
        # It follows the group-quarters drop above, so its receipt counts the
        # staged rows too; a group-quarters record never holds a mover.
        raw_acs, spm_units = split_acs_adult_nonrelative_spm_units(raw_acs)
    mapped = (
        map_acs_native_inputs(raw_acs, family_links=True)
        if family_links
        else map_acs_native_inputs(raw_acs)
    )
    del raw_acs
    native_provenance = _json_ready_mapping(mapped.native_inputs)
    mapped_frame = mapped.frame
    del mapped
    # A pooled column must be complete on both spines (see the SPM role
    # below). A base gets the unmarried-partner flag from Census PERRP only
    # from microcosm#38 on. For an older base the ACS spine withholds its
    # RELSHIPP 22/24 flag, so neither spine carries the column, as before #38.
    # Otherwise the base rows would reach the reviewed-fill gate as nulls,
    # which refuses the package only after every fit has run.
    withheld_native_inputs: dict[str, str] = {}
    if US_UNMARRIED_PARTNER_FLAG in native_provenance:
        base_person = base.table("person")
        if US_UNMARRIED_PARTNER_FLAG not in base_person.columns:
            mapped_frame = _without_person_column(
                mapped_frame, US_UNMARRIED_PARTNER_FLAG
            )
            del native_provenance[US_UNMARRIED_PARTNER_FLAG]
            withheld_native_inputs[US_UNMARRIED_PARTNER_FLAG] = (
                "the base carries no such column"
            )
        else:
            donor_partner = base_person[US_UNMARRIED_PARTNER_FLAG]
            if donor_partner.isna().any() or (
                not pd.api.types.is_bool_dtype(donor_partner.dtype)
                and any(
                    not isinstance(value, (bool, np.bool_)) for value in donor_partner
                )
            ):
                raise ValueError(
                    "Base donor column 'is_unmarried_partner_of_household_head' "
                    "must carry complete Boolean values without nulls."
                )
    work_disability = None
    if work_disability_inputs:
        # Local lane only: map_acs_native_inputs is shared with the pool and
        # stays unchanged. Native values must land before the transfers below,
        # which fill only missing cells (microcosm#1021).
        local = map_acs_local_work_disability_inputs(mapped_frame)
        overlap = sorted(set(native_provenance) & set(local.native_inputs))
        if overlap:
            raise ValueError(
                f"ACS local work/disability inputs would overwrite native {overlap}."
            )
        native_provenance.update(_json_ready_mapping(local.native_inputs))
        mapped_frame = local.frame
        work_disability = local.receipt
        del local
    status_inputs_receipt = None
    if status_inputs:
        # Local lane only (microcosm#1720): ACS MAR, MIL and OCCP under the
        # donor's rules. No transfer plan names these columns, so they land
        # before the transfers like the other native mappings.
        status = map_acs_local_status_inputs(mapped_frame)
        overlap = sorted(set(native_provenance) & set(status.native_inputs))
        if overlap:
            raise ValueError(
                f"ACS local status inputs would overwrite native {overlap}."
            )
        native_provenance.update(_json_ready_mapping(status.native_inputs))
        mapped_frame = status.frame
        status_inputs_receipt = _json_ready_mapping(status.receipt)
        del status
    if (
        tips_donor is not None
        or overtime_donor is not None
        or auto_loans_donor is not None
    ):
        # Local lane only (microcosm#1720): the tip, overtime and car-loan
        # steps run after every fit and read native wages, and the overtime
        # step weeks worked, which nothing from here on writes. The same reads
        # now refuse a source those steps would refuse, before any fit runs.
        require_acs_local_obbba_input_universes(
            mapped_frame, weeks_worked=overtime_donor is not None
        )
    modeled_hours = None
    if hours_under15_policy is not None:
        mapped_frame, modeled_hours = complete_acs_local_under15_hours(
            mapped_frame, policy=hours_under15_policy
        )
    # The engine's one declared dataset source input may not be defaulted, so
    # a pooled column must be complete on both spines. Derive it for the ACS
    # spine exactly when the base delivers it; before the transfer, so a
    # structural refusal costs no fits.
    spm_role_provenance = None
    if NATIVE_SPM_ROLE in base.table("person").columns:
        spm_role = with_acs_spm_independence_role(mapped_frame)
        mapped_frame = spm_role.frame
        spm_role_provenance = _json_ready_mapping(spm_role.provenance)
        del spm_role

    # Geography preflight BEFORE the expensive transfer: an unmapped donor
    # tract, incoherent preserved geography, or an unknown ACS PUMA must
    # fail here, not after the QRF fits have run.
    donor_geography: str | None = None
    if block_location:
        donor_geography = preflight_pooled_ladder_geography(
            base.table("household"),
            mapped_frame.table("household"),
            puma_ladder,
            location_rule=location_rule,
            block_ladder=block_ladder,
            donor_location_rule=donor_location_rule,
        )
    elif puma_ladder is not None:
        donor_geography = preflight_pooled_ladder_geography(
            base.table("household"),
            mapped_frame.table("household"),
            puma_ladder,
        )

    hours_fit_records = ()
    hours_imputed_inputs = ()
    hours_donor_channel = None
    hours_source = None
    usual_hours = "weekly_hours_worked_before_lsr"
    hours_donor_given = hours_donor is not None or hours_donor_factory is not None
    needs_hours = hours_donor_given and (
        usual_hours not in mapped_frame.person
        or mapped_frame.person[usual_hours].isna().any()
    )
    if hours_donor is not None and hours_donor_factory is not None:
        raise ValueError("Supply a qualified hours donor or a donor factory, not both.")
    if needs_hours:
        require_acs_local_hours_fallback_universe(mapped_frame)
    if needs_hours and hours_donor_factory is not None:
        base, hours_donor, hours_source = hours_donor_factory(base)
    if needs_hours and hours_donor is not None:
        # Tax details retain the original donor role. Usual hours use only
        # the separately qualified ASEC observations; existing ACS cells
        # remain observed inputs through the shared null-only merge.
        hours_transfer = transfer_acs_inputs(
            mapped_frame,
            hours_donor,
            target_families=acs_local_hours_transfer_target_families(),
            donor_spine=donor_spine,
            donor_channel=BASE_ASEC_SUPPORT_CHANNEL,
            seed=seed,
            n_estimators=n_estimators,
            max_targets_per_fit=max_targets_per_fit,
        )
        mapped_frame = hours_transfer.frame
        hours_fit_records = tuple(hours_transfer.fit_records)
        hours_imputed_inputs = tuple(hours_transfer.imputed_inputs)
        hours_donor_channel = hours_transfer.resolved_donor_channel
        del hours_transfer
    # The hours donor serves the hours fit alone; let it go before the join.
    hours_donor = None
    income_fit_records = ()
    income_imputed_inputs = ()
    income_receipt = None
    if income_transfer:
        # Local lane only (microcosm#1022): measured ASEC amounts, a plan
        # disjoint from the shared declaration, and the shared null-only merge.
        # ACS OIP and an ACS-aligned RETP analog enter as opt-in predictor
        # extensions of this call alone (microcosm#1056 review), so the shared
        # transfer below keeps its predictors, draws and execution contract.
        income_donor = require_acs_local_income_donor(base)
        acs_persons = mapped_frame.n("person")
        other_income = map_acs_local_other_income(mapped_frame)
        other_income_coverage = other_income.coverage
        mapped_frame = other_income.frame
        del other_income
        income = transfer_acs_inputs(
            mapped_frame,
            base,
            target_families=acs_local_income_transfer_target_families(),
            donor_spine=donor_spine,
            donor_channel=ACS_LOCAL_INCOME_DONOR_CHANNEL,
            seed=seed,
            n_estimators=n_estimators,
            max_targets_per_fit=max_targets_per_fit,
            person_predictor_extensions=ACS_LOCAL_INCOME_PREDICTOR_EXTENSIONS,
        )
        # The mapped OIP is this pass's predictor source only: it never
        # reaches the shared transfer, the pool or the release.
        mapped_frame = without_acs_local_other_income(income.frame)
        income_fit_records = tuple(income.fit_records)
        income_imputed_inputs = tuple(income.imputed_inputs)
        income_receipt = record_acs_local_income_transfer(
            income_donor,
            _json_ready_sequence(income_imputed_inputs),
            acs_persons=acs_persons,
            other_income=other_income_coverage,
        )
        income_receipt["resolved_donor_channel"] = income.resolved_donor_channel
        del income
    esi_fit_records = ()
    esi_imputed_inputs = ()
    esi_donor_channel = None
    esi_source = None
    if esi_premium_donor_factory is not None:
        # Local lane only (microcosm#454). The premium follows measured wages,
        # so it fits on the ASEC observation role like usual hours, not on the
        # PUF-detail role the tax details use: that role's wages are
        # PUF-imputed. It runs last before the shared transfer, so the hours
        # and income passes see exactly the frame they see without it.
        esi_donor, esi_source = esi_premium_donor_factory(base)
        esi_transfer = transfer_acs_inputs(
            mapped_frame,
            esi_donor,
            target_families=acs_local_esi_premium_transfer_target_families(),
            donor_spine=donor_spine,
            donor_channel=BASE_ASEC_SUPPORT_CHANNEL,
            seed=seed,
            n_estimators=n_estimators,
            max_targets_per_fit=max_targets_per_fit,
        )
        mapped_frame = esi_transfer.frame
        esi_fit_records = tuple(esi_transfer.fit_records)
        esi_imputed_inputs = tuple(esi_transfer.imputed_inputs)
        esi_donor_channel = esi_transfer.resolved_donor_channel
        del esi_transfer, esi_donor
    # The donor also supplies the base rows of the pool. Keep the synthetic
    # federal zeros on both sides of the transfer, including the tax-scale call.
    if target_families is None or any(
        "taxable_public_pension_income" in columns
        for columns in target_families.get("person", {}).values()
    ):
        base = normalize_acs_pension_donor(base)
    tax_scale_receipt = None
    if tax_scale_predictors:
        # Local lane only (microcosm#2022, tax-only): the shared plan in two
        # calls. Its tax families fit on every donor row and read the ACS
        # answers on that donor's scale; every other family fits as without
        # the switch, on donor_channel with the shared predictors. Every
        # earlier pass has drawn, so its draws cannot move.
        on_tax_scale = transfer_acs_inputs_on_tax_scale(
            mapped_frame,
            base,
            seed=seed,
            target_families=target_families,
            donor_spine=donor_spine,
            donor_channel=donor_channel,
            n_estimators=n_estimators,
            max_targets_per_fit=max_targets_per_fit,
            semp_covers_partnership_income=semp_covers_partnership_income,
        )
        transferred = on_tax_scale.transfer
        tax_scale_receipt = on_tax_scale.receipt
        del on_tax_scale
    else:
        transferred = transfer_acs_inputs(
            mapped_frame,
            base,
            target_families=target_families,
            donor_spine=donor_spine,
            donor_channel=donor_channel,
            seed=seed,
            n_estimators=n_estimators,
            max_targets_per_fit=max_targets_per_fit,
            **(
                {"semp_covers_partnership_income": True}
                if semp_covers_partnership_income
                else {}
            ),
        )
    del mapped_frame
    snap_asset_receipt = None
    if snap_asset_predictors:
        # Local lane only (microcosm#1712): the shared calls have drawn every
        # target as without the switch; the three liquid assets are drawn
        # again in a call of their own that reads household SNAP receipt, on
        # the rows of the shared call that drew them. Before the weeks pass,
        # which reads no asset, and before pooling, so no donor row is drawn.
        snap_assets = transfer_acs_snap_asset_draws(
            transferred,
            base,
            seed=seed,
            target_families=target_families,
            donor_spine=donor_spine,
            donor_channel=donor_channel,
            n_estimators=n_estimators,
            max_targets_per_fit=max_targets_per_fit,
        )
        transferred = snap_assets.transfer
        snap_asset_receipt = snap_assets.receipt
        del snap_assets
    dependent_income_receipt = None
    if dependent_income:
        # Both passes' pension parts are now present on the ACS-only frame.
        adjusted, dependent_income_receipt = with_acs_local_dependent_income(
            transferred.frame
        )
        transferred = replace(transferred, frame=adjusted)
        del adjusted
    own_investment_receipt = farm_rent_receipt = None
    # Local lane only. Both come after the dependents' step, the last one that
    # changes farm rent. The draw gives farm rent to too many ACS returns.
    if own_investment and farm_rent_donor is not None:
        adjusted, own_investment_receipt, farm_rent_receipt = (
            with_own_investment_and_farm_rent_holders(
                transferred.frame, farm_rent_donor
            )
        )
    elif own_investment:
        adjusted, own_investment_receipt = with_own_investment(transferred.frame)
    elif farm_rent_donor is not None:
        adjusted, farm_rent_receipt = with_acs_local_farm_rent_holders(
            transferred.frame, farm_rent_donor
        )
    if own_investment or farm_rent_donor is not None:
        transferred = replace(transferred, frame=adjusted)
        del adjusted
    del farm_rent_donor
    adult_care_gate = _require_recipient_adult_care_structure(transferred.frame)
    weeks_deferrals_frame = None
    weeks_deferrals_fit_records = ()
    weeks_deferrals_imputed_inputs = ()
    weeks_deferrals_receipt = None
    if weeks_deferrals:
        # Local lane only (microcosm#1720): after the shared transfer, so the
        # weeks family reads its unemployment_compensation, and after every
        # other fit, whose draws therefore cannot move. ASEC observations,
        # a plan disjoint from every other transfer, null cells only.
        late = with_acs_local_weeks_deferrals(
            transferred.frame,
            base,
            seed=seed,
            n_estimators=n_estimators,
            max_targets_per_fit=max_targets_per_fit,
            donor_spine=donor_spine,
        )
        weeks_deferrals_frame = late.frame
        weeks_deferrals_fit_records = late.fit_records
        weeks_deferrals_imputed_inputs = late.imputed_inputs
        weeks_deferrals_receipt = late.receipt
        del late
    fit_records = (
        hours_fit_records
        + income_fit_records
        + esi_fit_records
        + tuple(transferred.fit_records)
        + weeks_deferrals_fit_records
    )
    imputed_provenance = _json_ready_sequence(
        hours_imputed_inputs
        + income_imputed_inputs
        + esi_imputed_inputs
        + tuple(transferred.imputed_inputs)
        + weeks_deferrals_imputed_inputs
    )
    deferred_inputs = tuple(transferred.deferred_inputs)
    if block_location:
        # The block resolves every geography the transfer defers (block,
        # tract, county, congressional district).
        assert block_ladder is not None
        located = set(location_geography_columns(block_ladder))
        deferred_inputs = tuple(
            column for column in deferred_inputs if column not in located
        )
    elif puma_ladder is not None:
        deferred_inputs = tuple(
            column
            for column in deferred_inputs
            if column not in {"congressional_district_geoid", "county_fips"}
        )
    deferred_provenance = _json_ready_sequence(deferred_inputs)
    resolved_donor_channel = transferred.resolved_donor_channel
    fit_provenance = _json_ready_sequence(fit_records)
    transferred_frame = (
        transferred.frame if weeks_deferrals_frame is None else weeks_deferrals_frame
    )
    del transferred, weeks_deferrals_frame
    coverage_receipt = None
    if coverage_anchors:
        # Local lane only (microcosm#1720): native HINS1/HINS2 over the
        # shared transfer's coverage draws. After every transfer, so no other
        # draw moves; before the premium attribution, which reads has_esi.
        transferred_frame, coverage_receipt = with_acs_local_coverage_anchors(
            transferred_frame, base, seed=seed
        )
    student_receipt = None
    if student_rule:
        transferred_frame, student_receipt = with_acs_local_student_flag(
            transferred_frame, base, seed=seed
        )
    if family_links:
        # Wait for all transfers so no fit sees an override. WIC reads the
        # revised counts before pooling changes the ACS source identities.
        transferred_frame = _with_linked_own_children(
            transferred_frame, family_link_tables["members"]
        )
        del family_link_tables
    se_health_receipt = None
    if se_health_premiums:
        # Local lane only (microcosm#1720): the donor's rule, unchanged, after
        # the post-transfer structure has kept the drawn self-employment
        # components at zero where SEMP stands; before pooling, so donor rows
        # keep their own attribution.
        transferred_frame, se_health_receipt = with_acs_local_se_health_premiums(
            transferred_frame
        )
    group_quarters_housing_receipt = None
    if group_quarters_housing:
        # Local lane only (microcosm#975): group quarters have no housing
        # unit. The shared plan still draws the flag; this lane-own step
        # overrides it there, before pooling, so donor rows are never seen.
        transferred_frame, group_quarters_housing_receipt = (
            with_acs_local_group_quarters_housing(transferred_frame)
        )
    receipt_anchors = None
    if native_receipt_anchors:
        # Local lane only (microcosm#1022): after the shared transfer, so the
        # declared plan still fits receives_snap and the receipt can count
        # what the measured FS overrides; before pooling, so the frame holds
        # ACS rows only and the donor's ASEC receipt is never touched.
        transferred_frame, receipt_anchors = with_acs_local_snap_receipt_anchor(
            transferred_frame
        )
    # microcosm#1154 (the design of microcosm#1156): the transfer has completed
    # the pregnancy and own-children inputs, and the frame still holds ACS
    # rows only with the loader's source identity, so the national generator
    # draws the ACS rows' WIC decisions here, before pooling.
    children_receipt = None
    if own_children_from_relationship:
        transferred_frame, children_receipt = with_acs_own_children(transferred_frame)
    wic_take_up_receipt = None
    if wic_take_up:
        transferred_frame, wic_take_up_receipt = with_acs_local_wic_take_up(
            transferred_frame, seed=seed, time_period=source.vintage
        )
    # microcosm#1720: the donor release's own tip, overtime and car-loan
    # functions on the ACS rows. After every other ACS-only step, so they read
    # the final wages, hours, flags and income; before pooling, so the frame
    # holds ACS rows only and its household weights are the ACS design
    # weights the car-loan share is computed on.
    tips_receipt = None
    if tips_donor is not None:
        transferred_frame, tips_receipt = with_acs_local_tips(
            transferred_frame,
            sipp_donor=tips_donor.table,
            donor_identity=tips_donor.identity,
            seed=seed,
        )
    overtime_receipt = None
    if overtime_donor is not None:
        transferred_frame, overtime_receipt = with_acs_local_overtime(
            transferred_frame,
            org_donor=overtime_donor.table,
            donor_identity=overtime_donor.identity,
            seed=seed,
            time_period=source.vintage,
        )
    auto_loans_receipt = None
    if auto_loans_donor is not None:
        transferred_frame, auto_loans_receipt = with_acs_local_auto_loans(
            transferred_frame,
            scf_donor=auto_loans_donor.table,
            donor_identity=auto_loans_donor.identity,
            seed=seed,
            donor_release=base,
        )

    pool_options: dict[str, Any] = {"acs_share": acs_share}
    if block_location:
        pool_options.update(
            {
                "geography_seed": geography_seed,
                "expected_congressional_district_vintage": (
                    expected_congressional_district_vintage
                ),
                "location_rule": location_rule,
                "block_ladder": block_ladder,
                "location_seed": location_seed,
                "location_clones": location_clones,
                "donor_location_rule": donor_location_rule,
            }
        )
    elif puma_ladder is not None:
        pool_options.update(
            {
                "puma_ladder": puma_ladder,
                "geography_seed": geography_seed,
                "expected_congressional_district_vintage": (
                    expected_congressional_district_vintage
                ),
            }
        )
    # Only ASEC rows carry the attainment stage's A_HGA and auxiliary class
    # (microcosm#297), and no ACS transfer target fills them, so pooling would
    # leave both missing on every ACS row. The pool leaves them out where it
    # aligns its tables, so its memory preflight sees the base as it is, and
    # the provenance names them.
    base_person = base.table("person")
    dropped_base_columns = [
        column
        for column in US_CPS_EDUCATIONAL_ATTAINMENT_STAGE_COLUMNS
        if column in base_person.columns
    ]
    if dropped_base_columns:
        pool_options["dropped_base_person_columns"] = dropped_base_columns
    # The disability months come from ASEC reports of Medicare and Social Security
    # (microcosm#876), so the national stage gives every ACS row 0. No ACS
    # transfer fills the column either, so a base that carries it would leave every
    # ACS row blank. A base without it leaves the column off both spines.
    zeroed_acs_columns = [
        column
        for column in US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS
        if column in base_person.columns
    ]
    if zeroed_acs_columns:
        zeros = np.zeros(transferred_frame.n("person"), dtype=np.int64)
        transferred_frame = transferred_frame.with_columns(
            "person", **dict.fromkeys(zeroed_acs_columns, zeros)
        )
    pooled = with_optional_acs_spine(base, transferred_frame, **pool_options)
    del transferred_frame
    esi_anchor = None
    if esi_premium_donor_factory is not None:
        # Pooling has set each spine's share of household mass; the anchor
        # reads it from the live frame.
        pooled, esi_anchor = with_acs_local_esi_premium_anchor(pooled)
    if wic_take_up:
        require_complete_us_wic_take_up(pooled.table("person"), what="ACS pool")

    provenance = {
        "enabled": True,
        "acs_share": _json_ready(acs_share),
        "loader": loader_provenance,
        "native_inputs": native_provenance,
        "withheld_native_inputs": withheld_native_inputs,
        "spm_independence_role": spm_role_provenance,
        "acs_group_quarters_children": group_quarters_children_provenance,
        "imputed_inputs": imputed_provenance,
        "deferred_inputs": deferred_provenance,
        "adult_care_recipient_gate": _json_ready(adult_care_gate)
        if adult_care_gate is not None
        else None,
        "fit_records": fit_provenance,
        "fit_configuration": {
            "donor_spine": donor_spine,
            "requested_donor_channel": donor_channel,
            "resolved_donor_channel": resolved_donor_channel,
            "seed": seed,
            "n_estimators": n_estimators,
            "max_targets_per_fit": max_targets_per_fit,
        },
    }
    if wic_take_up_receipt is not None:
        provenance["wic_take_up"] = _json_ready(wic_take_up_receipt)
    for key, receipt in (
        (ACS_LOCAL_DEPENDENT_INCOME_KEY, dependent_income_receipt),
        ("own_investment", own_investment_receipt),
        ("student_flag", student_receipt),
        ("own_children", children_receipt),
        (ACS_LOCAL_FARM_RENT_HOLDERS_KEY, farm_rent_receipt),
        ("acs_local_tips", tips_receipt),
        ("acs_local_overtime", overtime_receipt),
        ("acs_local_auto_loans", auto_loans_receipt),
    ):
        if receipt is not None:
            provenance[key] = _json_ready_mapping(receipt)
    if status_inputs_receipt is not None:
        provenance["acs_local_status_inputs"] = status_inputs_receipt
    if coverage_receipt is not None:
        provenance["acs_local_coverage_anchors"] = _json_ready_mapping(coverage_receipt)
    if se_health_receipt is not None:
        provenance["acs_local_se_health_premiums"] = _json_ready_mapping(
            se_health_receipt
        )
    if group_quarters_housing_receipt is not None:
        provenance["acs_local_group_quarters_housing"] = _json_ready_mapping(
            group_quarters_housing_receipt
        )
    if weeks_deferrals_receipt is not None:
        provenance["fit_configuration"]["weeks_deferrals_donor_channel"] = (
            weeks_deferrals_receipt["resolved_donor_channel"]
        )
        provenance["acs_local_weeks_deferrals"] = _json_ready_mapping(
            weeks_deferrals_receipt
        )
    if hours_donor_given:
        provenance["fit_configuration"]["hours_donor_channel"] = hours_donor_channel
        provenance["local_hours_source"] = hours_source
    if modeled_hours is not None:
        provenance["hours_modeled_completion"] = modeled_hours
    if dropped_base_columns:
        provenance["dropped_base_person_columns"] = dropped_base_columns
    if zeroed_acs_columns:
        provenance["zeroed_acs_person_columns"] = zeroed_acs_columns
    if esi_premium_donor_factory is not None:
        provenance["fit_configuration"]["esi_premium_donor_channel"] = esi_donor_channel
        provenance["local_esi_premiums"] = _json_ready_mapping(
            {"source": esi_source, "anchor": esi_anchor}
        )
    if income_receipt is not None:
        provenance["fit_configuration"]["income_donor_channel"] = income_receipt[
            "resolved_donor_channel"
        ]
        provenance["acs_local_income_transfer"] = _json_ready_mapping(income_receipt)
    if tax_scale_receipt is not None:
        # The shared plan's tax families fit on their own donor rows; the
        # resolved_donor_channel above is the other families' call.
        provenance["fit_configuration"]["tax_families_donor_channel"] = (
            tax_scale_receipt["split"]["tax"]["resolved_donor_channel"]
        )
        provenance[ACS_LOCAL_TAX_SCALE_PREDICTORS_KEY] = _json_ready_mapping(
            tax_scale_receipt
        )
    if snap_asset_receipt is not None:
        # The three liquid assets' rows; the shared call that drew them
        # first fitted on the same rows, which the receipt checks.
        provenance["fit_configuration"]["snap_asset_donor_channel"] = (
            snap_asset_receipt["resolved_donor_channel"]
        )
        provenance[ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY] = _json_ready_mapping(
            snap_asset_receipt
        )
    if receipt_anchors is not None:
        provenance["acs_local_receipt_anchors"] = _json_ready_mapping(receipt_anchors)
    if spm_units is not None:
        provenance["acs_local_spm_units"] = _json_ready_mapping(spm_units)
    if work_disability is not None:
        provenance["acs_local_work_disability"] = _json_ready_mapping(
            record_acs_local_work_disability_transfer(
                work_disability, imputed_provenance
            )
        )
    if block_location:
        assert block_ladder is not None
        provenance["household_location"] = _json_ready_mapping(
            _thawed_metadata(pooled.metadata[ACS_POOL_BLOCK_LOCATION_METADATA_KEY])
        )
        provenance["geography_ladder"] = _block_geography_provenance(
            pooled,
            block_ladder,
            puma_ladder,
            location_seed=location_seed,
            donor_geography=donor_geography,
            expected_congressional_district_vintage=(
                expected_congressional_district_vintage
            ),
        )
    elif puma_ladder is not None:
        geography = us_puma_ladder_assignment_summary(
            pooled.table("household"),
            puma_ladder,
            weight_values=pooled.weights_for("household").values,
        )
        geography.update(
            {
                "seed": geography_seed,
                "expected_congressional_district_vintage": (
                    expected_congressional_district_vintage
                ),
                # How ASEC-by-PUF rows got their geography: a base-O-line
                # donor keeps its certified block-ladder assignment
                # ("preserved_assigned"); a buildl-line donor draws within
                # state ("ladder_drawn"). ACS rows always anchor on their
                # observed PUMA.
                "donor_geography": donor_geography,
                "resolved_model_inputs": [
                    "congressional_district_geoid",
                    "county_fips",
                ],
                # Sub-PUMA geography stays unresolved for the ACS spine;
                # a preserved donor carries its own block/tract columns.
                "unresolved_sub_puma_inputs": [
                    "block_geoid",
                    "tract_geoid",
                ],
            }
        )
        provenance["geography_ladder"] = _json_ready_mapping(geography)
    return AcsMultispineResult(
        frame=pooled,
        fit_records=fit_records,
        provenance=provenance,
    )


def _block_geography_provenance(
    pooled: Frame,
    block_ladder: UsLocationLadder,
    puma_ladder: UsPumaLadder | None,
    *,
    location_seed: int,
    donor_geography: str | None,
    expected_congressional_district_vintage: str | None,
) -> dict[str, Any]:
    """The ``geography_ladder`` provenance of a ``block_v1`` pool.

    It keeps the legacy record's shape (coverage of the PUMA-ladder columns,
    which ``block_v1`` still writes, from
    :func:`~microcosm.build.us_runtime.puma_ladder.us_puma_ladder_assignment_summary`
    when a PUMA ladder is supplied) and states the block rule: every
    geography column is resolved from the drawn or preserved block, so no
    sub-PUMA input stays unresolved.
    """

    household = pooled.table("household")
    columns = list(location_geography_columns(block_ladder))
    if puma_ladder is not None:
        geography = us_puma_ladder_assignment_summary(
            household,
            puma_ladder,
            weight_values=pooled.weights_for("household").values,
        )
    else:
        geography = {
            "applied": all(column in household.columns for column in columns),
            "household_rows": int(len(household)),
        }
    geography.update(
        {
            "location_rule": US_LOCATION_RULE_BLOCK_V1,
            "assignment_rule": US_BLOCK_LOCATION_RULE_ID,
            "seed": location_seed,
            "block_ladder_sha256": block_ladder.sha256,
            "block_layer_vintages": block_ladder.layer_vintages,
            "expected_congressional_district_vintage": (
                expected_congressional_district_vintage
            ),
            # ACS rows draw a block within their observed PUMA; donor rows
            # keep the block their block_v1 base drew.
            "donor_geography": donor_geography,
            "resolved_model_inputs": columns,
            "unresolved_sub_puma_inputs": [],
        }
    )
    return _json_ready_mapping(geography)


def _require_recipient_adult_care_structure(
    frame: Frame,
) -> dict[str, Any] | None:
    """Hard-gate the transferred ACS adult-care surface when it exists.

    Runs on the recipient (ACS-only) frame, where the raw ASEC source column
    is absent by construction so the gate's measured-identity check scopes
    itself out; the statute-structure certificate and plausibility bands
    bind. A transfer that never produced the adult-care columns (custom test
    plans) is not gated.
    """

    from microcosm.build.us_runtime.adult_care import (
        US_ADULT_CARE_OUTPUT_COLUMNS,
        us_adult_care_signal_gate,
    )

    person = frame.table("person")
    if any(column not in person.columns for column in US_ADULT_CARE_OUTPUT_COLUMNS):
        return None
    gate = us_adult_care_signal_gate(frame)
    if not gate.passed:
        raise ValueError(
            "Transferred ACS adult-care surface failed the statute-structure "
            "gate:\n  " + "\n  ".join(gate.failures)
        )
    return {"passed": True, "details": dict(gate.details)}


def _thawed_metadata(value: Any) -> Any:
    """A plain-container copy of frozen :class:`Frame` metadata.

    Frame metadata freezes mappings and sequences into its own immutable
    types; the manifest wants plain dicts and lists.
    """

    if isinstance(value, Mapping):
        return {key: _thawed_metadata(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thawed_metadata(item) for item in value]
    return value


def _with_linked_own_children(frame: Frame, members: pd.DataFrame) -> Frame:
    """Replace linked adults' draws, keeping larger draws for incomplete counts."""

    person = frame.table("person")
    column = "own_children_in_household"
    if members.empty or column not in person:
        # A reduced transfer plan may omit this target entirely.
        return frame
    counts = person["source_row_id"].map(members["own_children"])
    # Mapping introduces floating-point blanks for everyone else. Cast only
    # the linked adults' counts to the transfer's original dtype.
    linked = counts.notna()
    corrected = person[column].copy()
    lower_bound = person["source_row_id"].isin(members.index[members["lower_bound"]])
    linked &= ~(lower_bound & corrected.gt(counts))
    corrected.loc[linked] = counts.loc[linked].astype(corrected.dtype)
    return frame.with_columns("person", own_children_in_household=corrected)


def _without_person_column(frame: Frame, column: str) -> Frame:
    # Shallow copies under copy-on-write: the full ACS spine is not duplicated.
    return frame.replace_tables(person=frame.table("person").drop(columns=[column]))


def _json_ready_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    converted = _json_ready(value)
    if not isinstance(converted, dict):  # pragma: no cover - type contract
        raise TypeError("Expected JSON-ready mapping conversion to return a dict.")
    return converted


def _json_ready_sequence(value: Sequence[Any]) -> list[Any]:
    converted = _json_ready(value)
    if not isinstance(converted, list):  # pragma: no cover - type contract
        raise TypeError("Expected JSON-ready sequence conversion to return a list.")
    return converted


def _json_ready(value: Any) -> Any:
    """Recursively detach and normalize one manifest value."""

    if is_dataclass(value) and not isinstance(value, type):
        return _json_ready(asdict(value))
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _json_ready(value.value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                "ACS multispine provenance cannot contain NaN or infinity."
            )
        return value
    if isinstance(value, Mapping):
        converted: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    "ACS multispine provenance mapping keys must be strings; "
                    f"got {type(key).__name__}."
                )
            if key == "target_regimes" and not item:
                # The opt-in stacked audit field did not exist on legacy ACS
                # multispine pattern provenance. Keep default callers' JSON
                # schema byte-compatible when the audit selection is empty.
                continue
            converted[key] = _json_ready(item)
        return converted
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_ready(item) for item in value]
    raise TypeError(
        "ACS multispine provenance contains a non-JSON value of type "
        f"{type(value).__name__}."
    )
