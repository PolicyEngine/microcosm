"""The clone-first UK spine at four geographic clones on the H2 fixture.

microcosm#931 groups (b) to (e). The H2 fixture's invented sources run the
whole spine in this process twice, through the real engine: at one geographic
clone, the fixture's own config, and at four, the same config with
``geographic_clones`` 4, so the graph's geographic_expand node, the transform
that makes the clones and the engine all take K = 4. Each run records, per
graph node, the simulations each engine call ran, the population's mass, its
clone-index invariant and each stage's outputs as weighted shares, and keeps
the populations the exact checks compare.

Too slow for every pull request, the module runs after merge only, in the
engine-uk-after-merge job on pushes to main.

- **Every stage runs**, and at K = 4 every engine call from geographic_expand
  on runs four simulations, one per clone, in as many calls per stage as at
  one clone: no stage calls the engine per clone. private_school_attendance
  restates attendance over the pool, the batched route.
- **The clone-index invariant** holds at every node's population from
  geographic_expand on.
- **Exact:** clone 0 after geographic_expand and geographic_identity is the
  one-clone frame on every column, at K x its weight bitwise. Through
  area_brma it is still the one-clone frame on every column: the area draw
  (atomic_area_assign) keys each row's draw on its geography key, which
  clone 0 shares with one clone, and picks its fallback level from its
  source's own inputs, the local authority and the fuel-relief flag read the
  drawn area, frs_take_up's anchored residual and frs_person_draws'
  apprentice walk count within each clone, the walk on prefixes that 1/4
  scales exactly, every other draw is keyed on the row's own id, and
  area_brma reads each Great Britain household's BRMA off its drawn area (the
  fixture holds no Northern Ireland household, whose BRMA would read the
  LHA_category the engine computes for clone 0 from that clone's rows).
  spi_support_channel copies K = 1's households in clone 0, at nesting
  weights, spi_income_band_donors seats K = 1's households in K = 1's bands
  with K = 1's carriers, and spi_copy_areas gives clone 0's copies K = 1's
  keys, and K = 1's areas where a copy's drawn band is K = 1's
  (microcosm#931).
- **Every node, every column:** after every node from geographic_expand on,
  clone 0's rows, columns and four-times weights are compared with the
  one-clone frame's, bit for bit. The nodes after which something newly
  differs are the stages that pool the clones by design
  (``_POOLS_THE_CLONES``, microcosm#1815): each meets a total, a rate or a
  share with the frame's weights. The test holds the list both ways.
- **The band donors' weights:** each clone takes the mass scale its own
  regions allow, so clone 0 is funded as one clone is (microcosm#1815): K x
  its weights after spi_income_band_donors are one clone's, bit for bit apart
  from a row an exact-total correction moved. The receipt's mass scale is the
  least any clone takes; on this fixture's capped rung it is below one
  clone's at K = 4, which no longer reaches clone 0.
- **Tolerance classes:** the draws keep their K-invariant receipt fields, and
  the area stages, private_rent and council_tax_localise every receipt field
  but K; from frs_take_up on, every output every clone carries, at a weighted
  share near one clone's (private_rent's ranks and scales pool over the clones, so its
  rents nest only so, and so do the main residences the WAS chain's area home
  values read at a keyed point inside each owner's weighted slice of its
  rank group and clone, G8: the cell readers of its region, IMD decile and
  band, or every owner of its fallback constituency,
  and the regional uprating that divides by their kept draw), and every node
  keeps K = 1's household mass.
- **Receipts:** the clone count in geographic_expand's, spi_support_channel's
  and spi_income_band_donors' receipts and, at K = 4 only, the support clips'
  and property components' (was_wealth's area home values block carries its
  own at every K); the six fits' receipts of how their records' clones vary
  at K = 4, and none at one clone. Each fit trains on clone 0's rows alone.
- **Areas and keys, at one clone and at four:** from area_brma on every
  household carries its area, ladder, local authority, fuel-relief flag and
  BRMA; the geography keys are unique through area_brma, the SPI copies and
  band donors repeat the key they copy until spi_copy_areas gives each its
  own, high_value_home_support gives each of its copies its own too, and
  every later copy carries its parent's key; private_rent
  re-draws Great Britain's private renters' rents and leaves every other
  row's, and H2's root households all own their homes, so it re-draws none
  here (microcosm#931).
- **Home values, at one clone and at four:** after was_wealth every England
  and Wales owner with a positive draw holds the value the area home values
  read from its cell or fallback constituency, with the draw beside it.
  Every other row keeps the draw bit for bit and the draw reaches the spine's last population and
  the release boundary drops it. was_wealth's values are the area home values
  on the frame the stage ran on, bit for bit; regional_property_uprating
  returns each localised home to its knot within one rounding, and a home at
  the knots' cap to the cap or a few roundings below; and every high-value
  support copy reads its home again when its lookup key changes, at its
  parent's slice point (microcosm#1815, microcosm#1521).
- **Council tax, at one clone and at four:** council_tax_localise gives every
  row on a ratio path its bill from before the stage times the ratio of its
  own draw cell: one wherever the cell holds one toy authority (Wales's and
  the North East's rows, and every decile cell), and other than one for some
  London and Scotland rows in region-level cells, SPI-channel rows among
  them. Household 12, a paying zero, and the households whose ids are
  multiples of 21, each a reduction of unknown size, all with observed
  bands, take the 2024-25 statute, and no other row does. Every SPI-channel
  row, whose bill the housing shell prices by the 2024-25 statute at its
  region's expected Band D, holds after the stage the statute at its own
  authority, nation and band within four units in the last place. Every
  reduction and rebate lies within its new bill, and the kept bill, which
  was_wealth's council-tax predictor reads, is the paid bill from before the
  stage.
  Clone 0's FRS rows at four clones hold one clone's bill,
  rebate, reduction and kept bill, bit for bit (microcosm#931).

It cannot catch within-batch int32 collisions: ids past 2**31 reach the engine
at K = 1 already, and these households are too few. The adapter's rank rule
handles them (microcosm.frame.adapters.engine_identifiers): an entity whose
ids would repeat once stored takes 1 plus each id's rank within its batch,
and microcosm-frame's test_engine_identifiers.py and
test_policyengine_uk_identifiers.py pin that on invented frames, so a
licensed build's per-batch int32 count is no longer the only check. Invented
data only;
assertion messages give K, stages, columns, counts and booleans, never a
weight, a value or an id.
"""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import copy_id_table, spi_band_donors, spi_support
from microcosm.build.uk_runtime import private_rent_localisation as prl
from microcosm.build.uk_runtime.area_home_values import (
    AREA_HOME_VALUES_STREAM,
    BAND_COLUMN,
    BAND_OBSERVED_COLUMN,
    FRS_REGION_TO_KNOTS_REGION,
    MSOA_COLUMN,
    cell_rank_groups,
    home_value_band_available,
    home_value_keys,
    load_committed_area_home_values_resources,
    localise_area_home_values,
    quotients_the_uprating_returns,
    read_home_values,
)
from microcosm.build.uk_runtime.council_tax_band_d import uk_statutory_council_tax
from microcosm.build.uk_runtime.council_tax_constants import UK_NATION_BY_REGION
from microcosm.build.uk_runtime.frs_council_tax import (
    FRS_COUNCIL_TAX_BILL_MISSING,
    FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN,
    FRS_COUNCIL_TAX_BILL_UNKNOWN_REDUCTION,
)
from microcosm.build.uk_runtime.geographic_clones import (
    GEOGRAPHY_HOUSEHOLD_KEY_COLUMN,
    ladder_clone_index_column,
)
from microcosm.build.uk_runtime.geographic_expand import (
    GEOGRAPHIC_EXPAND_STAGE_NAME,
    UK_GEOGRAPHIC_EXPAND_OUTPUT_COLUMNS,
)
from microcosm.build.uk_runtime.geographic_identity import (
    GEOGRAPHIC_IDENTITY_STAGE_NAME,
)
from microcosm.build.uk_runtime.graph import uk_registry, uk_spine_graph
from microcosm.build.uk_runtime.graph_evidence import load_spine_stage_artifacts
from microcosm.build.uk_runtime.graph_kernels import fixture_stage_plan_inputs
from microcosm.build.uk_runtime.high_value_home_support import (
    HIGH_VALUE_SUPPORT_COPIES_COLUMN,
    HIGH_VALUE_SUPPORT_COPY_ID_FIELD,
    HIGH_VALUE_SUPPORT_STAGE_NAME,
    UK_HIGH_VALUE_SUPPORT_REWRITES,
)
from microcosm.build.uk_runtime.household_lineage import (
    GEOGRAPHIC_FOLD_EVIDENCE,
    HIGH_VALUE_SUPPORT_COPY_COLUMN,
    HIGH_VALUE_SUPPORT_INDEX_COLUMN,
)
from microcosm.build.uk_runtime.national_frame import (
    UK_NATIONAL_SCHEMA,
    uk_release_export_frame,
)
from microcosm.build.uk_runtime.private_school_attendance import (
    PRIVATE_SCHOOL_ATTENDANCE_ENGINE_ROUTE,
    PRIVATE_SCHOOL_ATTENDANCE_POOLED_ROUTE,
)
from microcosm.build.uk_runtime.property_localisation import (
    RANK_BASIS_COLUMN,
    SLICE_POINT_COLUMN,
    owner_mask,
    owner_slice_uniforms,
)
from microcosm.build.uk_runtime.receipt_counts import (
    distinct_carriers,
    rounded_count,
    source_household_ids,
)
from microcosm.build.uk_runtime.regional_uprating import regional_reference_factors
from microcosm.build.uk_runtime.spi_band_donors import (
    HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
    PERSON_IS_SPI_INCOME_BAND_CARRIER,
    SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
    UK_SPI_INCOME_BAND_DONORS_STAGE_NAME,
)
from microcosm.build.uk_runtime.spi_housing_council_tax import (
    UK_SPI_HOUSING_COUNCIL_TAX_GREAT_BRITAIN_REGIONS,
)
from microcosm.build.uk_runtime.spi_support import (
    BASE_FRS_SUPPORT_CHANNEL,
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    UK_SPI_SUPPORT_STAGE_NAME,
    support_channel_column,
    support_source_id_column,
)
from microcosm.build.uk_runtime.spine_council_tax import (
    COUNCIL_TAX_FRS_BILL_COLUMN,
    COUNCIL_TAX_LOCALISE_STAGE_NAME,
    uk_council_tax_references,
)
from microcosm.build.uk_runtime.spine_geography import (
    AREA_BRMA_STAGE_NAME,
    ATOMIC_AREA_ASSIGN_STAGE_NAME,
    LOCAL_AUTHORITY_STAGE_NAME,
    RFDR_STAGE_NAME,
    SPI_COPY_AREAS_STAGE_NAME,
    UK_SPI_COPY_AREAS_REWRITE_COLUMNS,
)
from microcosm.build.uk_runtime.spine_private_rent import PRIVATE_RENT_STAGE_NAME
from microcosm.build.uk_runtime.was_wealth import (
    AREA_HOME_VALUES_EVIDENCE,
    UK_WAS_ENGINE_PREDICTOR_ENTITIES,
    UK_WAS_WEALTH_STAGE_NAME,
    recipient_predictors,
)
from microcosm.frame import Frame
from microcosm.frame.adapters.policyengine_uk import PolicyEngineUKEngine
from microcosm.graph import ContentStore, compile_graph, run_graph
from test_support.microcosm_graph.acceptance_h_parity import UK_SPINE_PARITY, _require
from tools.graph_uk_spine_fixture import H2_SUITE_CLONES

#: The clone count held to the fixture's one clone. The fixture tool sizes the
#: purchase targets to every clone at it (microcosm#1815).
_CLONES = H2_SUITE_CLONES
G1 = GEOGRAPHIC_EXPAND_STAGE_NAME
G1B = GEOGRAPHIC_IDENTITY_STAGE_NAME
SPI = UK_SPI_SUPPORT_STAGE_NAME
DONORS = UK_SPI_INCOME_BAND_DONORS_STAGE_NAME
COPY_AREAS = SPI_COPY_AREAS_STAGE_NAME
COUNCIL_TAX = COUNCIL_TAX_LOCALISE_STAGE_NAME
#: The packaged spine's stage count (microcosm#931): 68. The area stages G1,
#: G1b, atomic_area_assign, local_authority, rfdr, spi_copy_areas,
#: private_rent, area_brma (in frs_brma's place) and council_tax_localise are
#: among them, regional_home_values is not (the WAS chain reads England and
#: Wales home values), and main's uc_new_claimant_draw (microcosm#1687) runs
#: last, with its uc_housing_costs_claim (B1 of microcosm#1710) after
#: uc_limited_capability. The FRS year ager (frs_year_aging) and the Scottish
#: council tax level (scottish_council_tax_level) run before G1 at every
#: year count (microcosm#1765), and the TV licence draw (tv_licence_holding)
#: right after pension_credit_take_up (microcosm#2040).
_STAGE_COUNT = 68
#: The area stages before the draws, which key each row's area on its
#: geography key, as G1b left it.
_AREA_STAGES = (
    ATOMIC_AREA_ASSIGN_STAGE_NAME,
    LOCAL_AUTHORITY_STAGE_NAME,
    RFDR_STAGE_NAME,
)
#: The first stage after the area stages, and the last before
#: spi_support_channel, which is the first engine call after G1.
_FIRST_DRAW = "frs_take_up"
_LAST_DRAW = AREA_BRMA_STAGE_NAME
#: The draws that count within each geographic clone before
#: spi_support_channel: frs_take_up's anchored residual takes
#: ``int(rate x units)`` of each clone's units, and frs_person_draws'
#: apprentice walk meets the rate times each clone's weight aged 21 to 24, so
#: clone 0's draws are one clone's (microcosm#931). Every other draw from
#: frs_take_up to area_brma is keyed on the row's own id, which clone 0
#: shares with one clone.
_COUNTED_WITHIN_EACH_CLONE = {
    ("benunit", "would_claim_child_benefit"),
    ("benunit", "would_claim_pc"),
    ("benunit", "would_claim_uc"),
    ("person", "is_apprentice"),
}
#: area_brma's BRMA: Great Britain's off the drawn area, Northern Ireland's
#: from a count-table cell that reads the engine's LHA_category.
_BRMA = ("household", "brma")
#: The stages whose every receipt field but K is one clone's: the area
#: stages and the council-tax localisation count their sources over every
#: clone where each is the same at every K, and among clone-0 rows where a
#: union could grow with K (microcosm#931).
_K_INVARIANT_RECEIPTS = (
    *_AREA_STAGES,
    _LAST_DRAW,
    COPY_AREAS,
    PRIVATE_RENT_STAGE_NAME,
    COUNCIL_TAX,
)
#: The housing shell, whose rents private_rent reads.
_HOUSING = "spi_housing_shell"
#: The WAS stage, whose chain reads England and Wales home values off each
#: owner's cell or fallback constituency (G8, microcosm#1521).
_WAS = UK_WAS_WEALTH_STAGE_NAME
#: The regional property uprating, which divides by the draw the WAS stage
#: keeps, and the high-value support, whose copies draw areas of their own
#: and read their homes again when their lookup keys change.
_UPRATING = "regional_property_uprating"
_HIGH_VALUE = HIGH_VALUE_SUPPORT_STAGE_NAME
#: The populations the exact checks and the area and key checks read, by
#: stage.
_KEPT = (
    G1,
    G1B,
    _LAST_DRAW,
    SPI,
    DONORS,
    COPY_AREAS,
    _HOUSING,
    PRIVATE_RENT_STAGE_NAME,
    COUNCIL_TAX,
    _WAS,
    _UPRATING,
    _HIGH_VALUE,
)
#: The label of the spine's last population, which the key checks read too.
_FINAL = "the last node"
#: The fits that train on geographic clone 0's rows (microcosm#1815), each
#: receipting at K > 1 how many of its records' clones differ on what it reads
#: (hmrc_spi_income_spine's two forests share one receipt).
_FOLDING_STAGES = frozenset(
    {
        "hmrc_spi_income_spine",
        "spi_employment_shell",
        "spi_housing_shell",
        "uc_reporter_redraw",
        "uc_capital_coherence",
        "salary_sacrifice",
    }
)
#: The six support-clip stages and property components, whose receipts carry
#: the clone count their gates scale by only at K > 1.
_CLONE_SCALED_RECEIPTS = frozenset(
    {
        "was_wealth",
        "was_lisa",
        "nts_bus_travel",
        "lcfs_consumption",
        "etb_vat",
        "etb_services",
        "property_components",
    }
)
#: Each stage's exact-total correction, whose inputs the runs record so the
#: rows it moved are where the stage's output weights differ from them.
_CORRECTIONS = {
    SPI: (spi_support, "_importance_weights_with_exact_total"),
    DONORS: (spi_band_donors, "_exact_incumbent_total"),
}
#: Machine epsilon, the 2.2e-16 of the corrected rows' tolerance.
_EPSILON = float(np.finfo(np.float64).eps)
#: How far a share over every clone may sit from one clone's. The clones draw
#: on their own keyed uniforms, and from spi_income_band_donors on at its
#: common mass scale, so a weighted share over all four differs from one
#: clone's by the draws' sampling error on the fixture's 135 households, which
#: stays under 0.15 on every output here. The bound still catches a stage that
#: leaves three clones of four unset wherever one clone's share passes 0.27,
#: and the presence check catches it at any share.
_SHARE_TOLERANCE = 0.2
#: Below this many rows a value of one clone's draws can be missing from
#: another clone's own draws by chance, so the presence check reads only
#: outputs that one clone gives at least this many rows.
_PRESENCE_ROWS = 3
#: The relative tolerance of a float a stage sums in another order at K: a
#: household mass, or a receipt target over the clones' rows.
_SUM_RTOL = 1e-12


@dataclass(frozen=True)
class _Run:
    """One clone count's run of the whole spine, as each node left it."""

    clones: int
    order: tuple[str, ...]
    stage_names: tuple[str, ...]
    hits: Mapping[str, bool]
    calls: Mapping[str, tuple[int, ...]]
    masses: Mapping[str, float]
    problems: Mapping[str, tuple[str, ...]]
    shares: Mapping[tuple[str, str], tuple[float, tuple[int, ...]]]
    frames: Mapping[str, Frame]
    clone_zero: Mapping[str, Mapping[str, pd.DataFrame]]
    handed: Mapping[str, tuple[np.ndarray, ...]]
    evidence: Mapping[str, Mapping[str, object]]


def _sources(directory: Path, clones: int) -> Path:
    """The H2 fixture's sources, at ``clones`` geographic clones."""

    source = _require(UK_SPINE_PARITY / "sources", "tools/graph_uk_spine_fixture.py")
    if clones == 1:
        return source
    target = directory / "sources"
    shutil.copytree(source, target)
    descriptor = json.loads((target / "fixture.json").read_text(encoding="utf-8"))
    assert descriptor["config"]["geographic_clones"] == 1
    descriptor["config"]["geographic_clones"] = clones
    (target / "fixture.json").write_text(
        json.dumps(descriptor, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def _output_node(nodes: set[str], stage: str) -> str:
    """The node whose population holds ``stage``'s outputs."""

    if stage == "frs_spine":
        return "create_uk_frs"
    return f"{stage}.owned" if f"{stage}.owned" in nodes else stage


def _entity_weights(frame: Frame, entity: str) -> np.ndarray:
    """Each row's household weight: a person's household's, a benefit unit's
    members' household's."""

    household = frame.table("household")
    weights = pd.Series(
        np.asarray(frame.weights_for("household").values, dtype=float),
        index=household["household_id"].to_numpy(),
    )
    if entity == "household":
        return weights.to_numpy()
    person = frame.table("person")
    homes = person["person_household_id"]
    if entity == "person":
        return weights.loc[homes.to_numpy()].to_numpy()
    unit_homes = homes.groupby(person["person_benunit_id"].to_numpy()).first()
    units = frame.table("benunit")["benunit_id"].to_numpy()
    return weights.loc[unit_homes.loc[units].to_numpy()].to_numpy()


def _nonzero(values: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(values.dtype):
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        return (numbers != 0.0) & ~np.isnan(numbers)
    return values.fillna("").astype(str).ne("").to_numpy()


#: The stages that pool the geographic clones by design (María's ruling of
#: 4 December 2026, microcosm#1815), in graph order, each with what it meets
#: over every clone. After such a stage clone 0 differs from the one-clone
#: frame on the stage's columns: the stage rakes, walks, solves, ranks or
#: scales against a total, a rate or a share that it reads with the frame's
#: weights, and K clones at 1/K of each weight sum to one clone's weight. So
#: the whole frame meets each figure at every K, and one clone alone need
#: not. None of these stages fits a model on cloned rows, and no floor among
#: them counts rows: each counts distinct source households, or weight. A
#: stage that takes its statistics within each clone is not listed: the band
#: donors' mass scale, the gift anchor, the high-value stratum, the benefit
#: coherence residual, the rental walk, the purchase threshold, and the six
#: FRS-trained fits, which train on clone 0's rows.
_POOLS_THE_CLONES: Mapping[str, str] = {
    "lcfs_consumption": (
        "rakes household energy to the NEED cell means and the published "
        "levels, walks gas connections to the published meter shares, levels "
        "road fuel, the COICOP divisions and the excise quantities to "
        "published totals, and tops gambling participation up to its shares"
    ),
    "etb_services": (
        "divides each published NHS cell total by the frame's weighted "
        "people of the cell"
    ),
    "tv_licence_holding": (
        "shifts the LCFS licence gate by one logit so that the weighted paid "
        "licences meet the BBC's (microcosm#2040)"
    ),
    "hmrc_cgt_gains_spine": (
        "rakes the gainers' cells to HMRC's Tables 3, 5 and 6 and walks each "
        "cell's gainers in rank order to the published gain-band masses and "
        "means"
    ),
    "cgt_residential_split": (
        "solves one logistic over every liable gainer so that the expected "
        "residential count and gains meet Table 8a, and puts the exact-total "
        "remainder on one household of the frame"
    ),
    "hmrc_cgt_asset_type_spine": (
        "solves each Table 4.1 band's BADR logistic, rakes the type weights "
        "to Table 7's shares and walks the gainers in gain order; it also "
        "reads the residential arms' weights"
    ),
    "carers_allowance_take_up": (
        "places each take-up stratum's records in one balanced order, so "
        "that the contract rate's share of the stratum's weight claims"
    ),
    "isa_subscriptions": (
        "rakes subscriber cells to HMRC's Tables 9.7 to 9.9, walks them in "
        "keyed order and scales the amounts to Table 9.4's totals"
    ),
    "uc_new_claimant_draw": (
        "stores each unit's weighted rank among every unit of the frame, "
        "after a draw from the frame's own donors"
    ),
}
#: Eight more stages pool the clones by design, for the same reasons, and the
#: fixture's households do not show it (private_rent re-draws no rent on it,
#: for one). On a larger fixture a stage of this list would differ after its
#: node; it then moves to :data:`_POOLS_THE_CLONES`. A listed stage that the
#: fixture's households stop showing moves here, as salary_sacrifice did.
_POOLS_THE_CLONES_UNSEEN_HERE: Mapping[str, str] = {
    "private_rent": (
        "ranks each renter in the weighted distribution of FRS rents of its "
        "region and bedroom count, and scales each region to its FRS mean"
    ),
    "uc_take_up": (
        "walks each pool's units to DWP's caseload and solves the odds "
        "ratios so that weighted claims meet DWP's counts"
    ),
    "uc_legacy_closure_take_up": (
        "takes each legacy combination's weighted share that already claims, "
        "to set the probability that meets DWP's rate"
    ),
    "pension_credit_take_up": (
        "takes each band's residual rate from the entitled and the reporter "
        "weights, so that the band meets its take-up rate"
    ),
    "child_benefit_take_up": (
        "solves the non-reporters' claim rates so that each age meets HMRC's "
        "rate, and fills the opt-out pools to the published share"
    ),
    "cgt_support_split": (
        "walks households by wealth to the published support mass of each "
        "income band, and puts the exact-total remainder on one household"
    ),
    "salary_sacrifice": (
        "converts adults at one rate that meets the headcount target, cuts "
        "the bonus pay cells at weighted quantiles of every clone's donors, "
        "and walks candidates in keyed order to the OBR base"
    ),
    "private_school_attendance": (
        "ranks every person's household net income over the whole frame "
        "where the engine runs clone by clone (the pooled route)"
    ),
}
#: Beside clone 0's rows, each row's household weight times the clone count:
#: one clone's weight, bit for bit, where the clones split it at a power of two.
_SCALED_WEIGHT = "<household weight x K>"


def _clone_zero_tables(frame: Frame, clones: int) -> dict[str, pd.DataFrame]:
    """Clone 0's rows of every table, in id order, each with its household
    weight times the clone count beside it."""

    tables: dict[str, pd.DataFrame] = {}
    for entity in frame.entities:
        table = frame.table(entity)
        zero = table[ladder_clone_index_column(entity)].eq(0).to_numpy()
        kept = table.loc[zero].copy()
        kept[_SCALED_WEIGHT] = _entity_weights(frame, entity)[zero] * clones
        tables[entity] = kept.sort_values(f"{entity}_id", kind="stable").reset_index(
            drop=True
        )
    return tables


def _clone_zero_differing(
    one: Mapping[str, pd.DataFrame], many: Mapping[str, pd.DataFrame]
) -> set[str]:
    """Where clone 0's tables differ from one clone's: a table's rows, and
    each column on the rows both hold."""

    differing: set[str] = set()
    for entity, reference in one.items():
        other = many[entity]
        ids = f"{entity}_id"
        if not other[ids].equals(reference[ids]):
            differing.add(f"{entity}: rows")
            common = np.intersect1d(reference[ids].to_numpy(), other[ids].to_numpy())
            reference = reference.loc[reference[ids].isin(common)].reset_index(
                drop=True
            )
            other = other.loc[other[ids].isin(common)].reset_index(drop=True)
        for column in dict.fromkeys((*reference.columns, *other.columns)):
            if column not in reference.columns or column not in other.columns:
                differing.add(f"{entity}.{column}: at one K only")
            elif not _same_to_rounding(other[column], reference[column]):
                differing.add(f"{entity}.{column}")
    return differing


#: How far a float of clone 0 may sit from the one-clone frame's, relative to
#: it. A stage's exact-total correction lands on one row of the whole frame,
#: which it moves by about an ulp of the frame's total, so that row's weight,
#: and the numbers later stages make from sums of weights, are one clone's to
#: rounding, not bit for bit (microcosm#1815). A statistic taken over every
#: clone moves a value by many orders more.
_ROUNDING_RTOL = 1e-9


def _same_to_rounding(left: pd.Series, right: pd.Series) -> bool:
    """Whether two columns agree: a float column to :data:`_ROUNDING_RTOL`,
    with its missing values in the same rows, every other column exactly."""

    if left.dtype != right.dtype:
        return False
    if not pd.api.types.is_float_dtype(left.dtype):
        return bool(left.equals(right))
    ours = left.to_numpy(dtype=float)
    theirs = right.to_numpy(dtype=float)
    return bool(
        np.isclose(ours, theirs, rtol=_ROUNDING_RTOL, atol=0.0, equal_nan=True).all()
    )


def _clone_zero_report(one: _Run, many: _Run) -> dict[str, tuple[str, ...]]:
    """Per node, in graph order, what differs there on clone 0 and did not at
    the node before."""

    report: dict[str, tuple[str, ...]] = {}
    before: set[str] = set()
    for node in many.order:
        if node not in many.clone_zero or node not in one.clone_zero:
            continue
        found = _clone_zero_differing(one.clone_zero[node], many.clone_zero[node])
        new = tuple(sorted(found - before))
        if new:
            report[node] = new
        before = found
    return report


def _clone_index_problems(frame: Frame, clones: int) -> tuple[str, ...]:
    """Where ``frame`` breaks the clone-index invariant: a table without its
    index, an index of another dtype or other values than exactly 0 to
    K - 1, and members whose index is not their household's and benefit
    unit's."""

    problems = []
    for entity in UK_NATIONAL_SCHEMA.entities:
        column = ladder_clone_index_column(entity)
        table = frame.table(entity)
        if column not in table.columns:
            problems.append(f"the {entity} table lacks {column!r}")
            continue
        if table[column].dtype != np.dtype("int64"):
            problems.append(f"{column!r} is not int64")
        if sorted(pd.unique(table[column]).tolist()) != list(range(clones)):
            problems.append(f"{column!r} does not take exactly the values 0 to K - 1")
    if problems:
        return tuple(problems)
    person = frame.table("person")
    own = person[ladder_clone_index_column("person")].to_numpy()
    for group in UK_NATIONAL_SCHEMA.group_entities:
        units = frame.table(group).set_index(UK_NATIONAL_SCHEMA.id_column(group))
        theirs = person[UK_NATIONAL_SCHEMA.membership_column(group)].map(
            units[ladder_clone_index_column(group)]
        )
        off = int((theirs.to_numpy() != own).sum())
        if off:
            problems.append(
                f"{off} person row(s) carry another index than their {group}"
            )
    return tuple(problems)


def _run(directory: Path, clones: int, pending: Mapping[str, list]) -> _Run:
    source = _sources(directory, clones)
    stages, implementations = fixture_stage_plan_inputs(source)
    stage_names = tuple(stage.stage for stage in stages)
    by_name = {stage.stage: stage for stage in stages}
    graph = uk_spine_graph(geographic_clones=clones)
    compiled = compile_graph(graph)
    order = tuple(compiled.order)
    nodes = set(order)
    first_clone_node = order.index(G1)
    outputs = {
        _output_node(nodes, stage): stage
        for stage in stage_names[stage_names.index(_FIRST_DRAW) :]
    }
    kept = {_output_node(nodes, stage): stage for stage in _KEPT}
    assert order[-1] not in kept
    kept[order[-1]] = _FINAL
    calls: dict[str, tuple[int, ...]] = {}
    masses: dict[str, float] = {}
    problems: dict[str, tuple[str, ...]] = {}
    shares: dict[tuple[str, str], tuple[float, tuple[int, ...]]] = {}
    frames: dict[str, Frame] = {}
    clone_zero: dict[str, dict[str, pd.DataFrame]] = {}
    handed: dict[str, tuple[np.ndarray, ...]] = {}

    def observe(node_id: str, population) -> None:
        frame = population.frame
        calls[node_id] = tuple(pending["calls"])
        pending["calls"].clear()
        for stage in _CORRECTIONS:
            if pending[stage]:
                handed[node_id] = tuple(pending[stage])
                pending[stage].clear()
        masses[node_id] = math.fsum(frame.weights_for("household").values)
        if order.index(node_id) >= first_clone_node:
            problems[node_id] = _clone_index_problems(frame, clones)
            clone_zero[node_id] = _clone_zero_tables(frame, clones)
        else:
            problems[node_id] = tuple(
                f"the {entity} table carries its clone index before {G1}"
                for entity in frame.entities
                if ladder_clone_index_column(entity) in frame.table(entity).columns
            )
        if node_id in outputs:
            stage = by_name[outputs[node_id]]
            for column in (*stage.outputs, *stage.rewrites):
                holders = [
                    entity
                    for entity in frame.entities
                    if column in frame.table(entity).columns
                ]
                if not holders:
                    # Recorded so the share test names it; no stage drops
                    # a column it declares.
                    shares[(stage.stage, column)] = (math.nan, ())
                    continue
                (entity,) = holders
                table = frame.table(entity)
                present = _nonzero(table[column])
                weights = _entity_weights(frame, entity)
                index = table[ladder_clone_index_column(entity)].to_numpy()
                shares[(stage.stage, column)] = (
                    float(weights[present].sum() / weights.sum()),
                    tuple(
                        int(present[index == clone].sum()) for clone in range(clones)
                    ),
                )
        if node_id in kept:
            frames[kept[node_id]] = frame

    store = ContentStore(directory / "store")
    manifest = run_graph(
        compiled,
        sources={"frs": source},
        store=store,
        # Built against the graph the run is handed, as the spine build does.
        kernels=uk_registry(dict(implementations), graph=graph),
        resume="forbid",
        decisions=(),
        retain_populations=(compiled.versions[order[-1]],),
        _population_observer=observe,
    )
    artifacts = load_spine_stage_artifacts(manifest, store, stage_names=stage_names)
    return _Run(
        clones=clones,
        order=order,
        stage_names=stage_names,
        hits={node: receipt.hit for node, receipt in manifest.nodes.items()},
        calls=calls,
        masses=masses,
        problems=problems,
        shares=shares,
        frames=frames,
        clone_zero=clone_zero,
        handed=handed,
        evidence={stage: document["evidence"] for stage, document in artifacts.items()},
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[int, _Run]:
    """The H2 fixture's whole spine at one clone and at four, each engine
    call's simulations and each exact-total correction's inputs recorded."""

    pending: dict[str, list] = {"calls": [], **{stage: [] for stage in _CORRECTIONS}}
    materialize = PolicyEngineUKEngine.materialize

    def counted(self, bundle, variables, period, **kwargs):
        pending["calls"].append(self.simulation_batches(bundle))
        return materialize(self, bundle, variables, period, **kwargs)

    def recording(function, stage: str):
        def recorded(values, *args, **kwargs):
            pending[stage].append(np.array(values, dtype=float, copy=True))
            return function(values, *args, **kwargs)

        return recorded

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(PolicyEngineUKEngine, "materialize", counted)
        for stage, (module, name) in _CORRECTIONS.items():
            patch.setattr(module, name, recording(getattr(module, name), stage))
        return {
            clones: _run(tmp_path_factory.mktemp(f"k{clones}"), clones, pending)
            for clones in (1, _CLONES)
        }


# --- helpers -------------------------------------------------------------------------


def _weights(frame: Frame) -> pd.Series:
    return pd.Series(
        np.asarray(frame.weights_for("household").values, dtype=float),
        index=frame.table("household")["household_id"].to_numpy(),
    )


def _clone_zero(frame: Frame, entity: str) -> pd.DataFrame:
    table = frame.table(entity)
    return table.loc[table[ladder_clone_index_column(entity)].eq(0)]


def _clone_zero_ids(frame: Frame) -> set[int]:
    return set(_clone_zero(frame, "household")["household_id"].tolist())


def _copied(frame: Frame, clone: int) -> set[int]:
    """The households spi_support_channel copied in ``clone``, by the copies'
    source ids."""

    household = frame.table("household")
    rows = household[support_channel_column("household")].eq(
        SPI_SYNTHETIC_SUPPORT_CHANNEL
    ) & household[ladder_clone_index_column("household")].eq(clone)
    return set(household.loc[rows, support_source_id_column("household")].tolist())


def _seating(frame: Frame, clone: int) -> dict[int, float]:
    """The band donors' seats in ``clone``: each donor's source household, and
    its band."""

    household = frame.table("household")
    donors = household.loc[
        household[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR]
        & household[ladder_clone_index_column("household")].eq(clone)
    ]
    return dict(
        zip(
            donors[support_source_id_column("household")].tolist(),
            donors[SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN].tolist(),
            strict=True,
        )
    )


def _carriers(frame: Frame, clone: int) -> set[int]:
    """The band donors' carriers in ``clone``, by the person each copy was made
    from."""

    person = frame.table("person")
    carriers = person.loc[
        person[PERSON_IS_SPI_INCOME_BAND_CARRIER]
        & person[ladder_clone_index_column("person")].eq(clone)
    ]
    return set(carriers[support_source_id_column("person")].tolist())


def _copies_off_their_parents_clone(frame: Frame) -> int:
    """How many households carry another clone index than the household
    their support lineage names, which spi_support_channel and
    spi_income_band_donors keep beside their copies (a household that is no
    copy names itself)."""

    household = frame.table("household")
    index = ladder_clone_index_column("household")
    by_id = household.set_index("household_id")[index]
    parents = household[support_source_id_column("household")].map(by_id)
    return int((parents.isna() | (parents.to_numpy() != household[index])).sum())


def _moved(run: _Run, stage: str) -> frozenset[int]:
    """The households ``stage``'s exact-total correction moved: where its
    output weights differ from the weights it was handed."""

    (values,) = run.handed[stage]
    weights = _weights(run.frames[stage])
    return frozenset(weights.index[weights.to_numpy() != values].tolist())


def _corrected(one: _Run, many: _Run, stage: str) -> set[int]:
    """The households an exact-total correction moved, by spi_support_channel
    or ``stage``, at either clone count."""

    return {
        household_id
        for run in (one, many)
        for earlier in (SPI, stage)
        if earlier in run.handed
        for household_id in _moved(run, earlier)
    }


def _nesting_failures(one: _Run, many: _Run, stage: str) -> tuple[Counter, Counter]:
    """K x each clone-0 weight against one clone's, at ``stage``'s version, in
    two classes at a power-of-two K: rows an exact-total correction moved
    (``_corrected``) within ``rows x K x 2.2e-16`` relative, every other row
    bitwise. Returns the classes' counts and their failures'."""

    reference = _weights(one.frames[stage])
    clone_zero = _clone_zero_ids(many.frames[stage])
    assert clone_zero == set(reference.index), (
        f"Clone 0 at K={many.clones} after {stage} is not the one-clone "
        "frame's households."
    )
    scaled = _weights(many.frames[stage]).loc[reference.index]
    corrected = _corrected(one, many, stage)
    bound = Fraction(len(reference) * many.clones) * Fraction(_EPSILON)
    classes: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    for household_id, weight, expected in zip(
        reference.index.tolist(), scaled.tolist(), reference.tolist(), strict=True
    ):
        difference = abs(Fraction(weight) * many.clones - Fraction(expected))
        if household_id in corrected:
            classes["corrected"] += 1
            if difference > bound * Fraction(expected):
                failures["corrected rows beyond rows x K x 2.2e-16 relative"] += 1
        else:
            classes["bitwise"] += 1
            if difference:
                failures["uncorrected rows not bitwise at a power-of-two K"] += 1
    return classes, failures


# --- every stage, every engine call ---------------------------------------------------


def test_every_stage_runs_and_every_engine_call_after_g1_runs_clone_by_clone(
    runs,
) -> None:
    one, many = runs[1], runs[_CLONES]
    assert one.stage_names == many.stage_names
    assert len(many.stage_names) == _STAGE_COUNT
    assert one.order == many.order
    for run in (one, many):
        assert set(run.hits) == set(run.order) == set(run.calls)
        assert not any(run.hits.values()), f"A node hit its record at K={run.clones}."
    first = many.order.index(G1)
    called = [node for node in many.order if many.calls[node]]
    after = [node for node in called if many.order.index(node) >= first]
    assert {_LAST_DRAW, "private_school_attendance"} <= set(after)
    # The area stages before the draws, private_rent and council_tax_localise
    # call no engine, and neither does spi_copy_areas on a fixture without a
    # Northern Ireland copy, the one its call reads.
    assert not {*_AREA_STAGES, COPY_AREAS, PRIVATE_RENT_STAGE_NAME, COUNCIL_TAX} & (
        set(called)
    )
    for node in called:
        # As many calls as at one clone: no stage calls the engine per clone.
        assert len(many.calls[node]) == len(one.calls[node]), node
        assert set(one.calls[node]) == {1}, node
        expected = _CLONES if many.order.index(node) >= first else 1
        assert set(many.calls[node]) == {expected}, (node, expected)
    assert set(called) == {node for node in one.order if one.calls[node]}
    # private_school_attendance restates attendance over the pool when its
    # call runs in batches, and keeps the engine's own at one clone.
    routes = {
        run.clones: run.evidence["private_school_attendance"]["rank_route"]
        for run in (one, many)
    }
    assert routes == {
        1: PRIVATE_SCHOOL_ATTENDANCE_ENGINE_ROUTE,
        _CLONES: PRIVATE_SCHOOL_ATTENDANCE_POOLED_ROUTE,
    }


def test_every_population_keeps_the_clone_index_invariant(runs) -> None:
    for run in runs.values():
        broken = {node: found for node, found in run.problems.items() if found}
        assert not broken, f"At K={run.clones}: {broken}."
        for stage in (SPI, DONORS):
            off = _copies_off_their_parents_clone(run.frames[stage])
            assert off == 0, (
                f"{off} household(s) after {stage} at K={run.clones} carry another "
                "clone index than the household their support lineage names."
            )


def test_every_node_keeps_the_one_clone_household_mass(runs) -> None:
    """The clones split each household's weight, and every later stage
    conserves or reallocates mass as at one clone: each node's household
    mass is K = 1's, summed in another order."""

    one, many = runs[1], runs[_CLONES]
    off = [
        node
        for node in many.order
        if not math.isclose(many.masses[node], one.masses[node], rel_tol=_SUM_RTOL)
    ]
    assert not off, f"{len(off)} node(s) at K={_CLONES} change the household mass."


# --- exact ------------------------------------------------------------------------------


@pytest.mark.parametrize("stage", (G1, G1B))
def test_clone_zero_after_the_clones_is_the_one_clone_frame(runs, stage: str) -> None:
    """Clone-major: clone 0 is the frame's first rows, every column and dtype
    as at one clone (the ids, G1's columns and G1b's key among them), at K
    times its weight bit for bit, since 1/4 splits exactly."""

    one, many = runs[1].frames[stage], runs[_CLONES].frames[stage]
    written = {*UK_GEOGRAPHIC_EXPAND_OUTPUT_COLUMNS, GEOGRAPHY_HOUSEHOLD_KEY_COLUMN}
    for entity in UK_NATIONAL_SCHEMA.entities:
        clone_zero = _clone_zero(many, entity)
        assert clone_zero.index.tolist() == list(range(len(one.table(entity))))
        pd.testing.assert_frame_equal(clone_zero, one.table(entity), check_exact=True)
        written -= set(one.table(entity).columns)
    if stage == G1:
        written.discard(GEOGRAPHY_HOUSEHOLD_KEY_COLUMN)
    assert not written, f"Some of {stage}'s columns were not compared."
    weights = _weights(many).loc[_weights(one).index].to_numpy()
    assert (weights * _CLONES).tobytes() == _weights(one).to_numpy().tobytes()


def test_clone_zero_through_area_brma_is_the_one_clone_frame(runs) -> None:
    """Through area_brma clone 0 is the one-clone frame on every column, every
    area and every draw from atomic_area_assign to area_brma among them:

    - atomic_area_assign keys each row's draw on its geography key, which
      clone 0 shares with one clone, at the fallback level its source's own
      decile and band give it; local_authority and rfdr read the drawn area.
    - frs_take_up's anchored residual and frs_person_draws' apprentice walk
      count within each clone (``_COUNTED_WITHIN_EACH_CLONE``); the walk
      compares prefixes of clone 0's weights, one clone's over 4, which the
      split scales exactly.
    - Every other draw is keyed on the row's own id, which clone 0 shares
      with one clone.
    - area_brma reads each Great Britain household's BRMA off its drawn area;
      a Northern Ireland household's would take its count-table cell from the
      engine's LHA_category, which the batched engine computes for clone 0
      from that clone's rows alone, which are one clone's.
    """

    one, many = runs[1].frames[_LAST_DRAW], runs[_CLONES].frames[_LAST_DRAW]
    compared: set[tuple[str, str]] = set()
    differing: list[str] = []
    for entity in UK_NATIONAL_SCHEMA.entities:
        reference = one.table(entity).reset_index(drop=True)
        clone_zero = _clone_zero(many, entity).reset_index(drop=True)
        assert list(clone_zero.columns) == list(reference.columns), entity
        for column in reference.columns:
            compared.add((entity, column))
            if not clone_zero[column].equals(reference[column]):
                differing.append(f"{entity}.{column}")
    assert not differing, f"Clone 0 after {_LAST_DRAW} differs on {differing}."
    stages = runs[1].stage_names
    drawn = {
        (entity, column)
        for stage in (
            *_AREA_STAGES,
            _FIRST_DRAW,
            "frs_person_draws",
            "frs_household_draws",
            _LAST_DRAW,
        )
        for column in _stage_outputs(stages, stage)
        for entity in UK_NATIONAL_SCHEMA.entities
        if column in one.table(entity).columns
    }
    areas = {
        ("household", column)
        for stage in _AREA_STAGES
        for column in _stage_outputs(stages, stage)
    }
    assert areas
    assert _COUNTED_WITHIN_EACH_CLONE | {_BRMA} | areas <= drawn <= compared


def test_clone_zero_is_the_one_clone_frame_after_every_node_that_does_not_pool(
    runs,
) -> None:
    """After every node from geographic_expand on, clone 0 at four clones is
    held to the one-clone frame: the same rows of every table, and every
    column of them. A column that is not a float is held bit for bit: ids,
    areas, flags and categories. A float, four times each row's household
    weight among them, is held to a relative 1e-9: a stage's exact-total
    correction moves one row of the whole frame by about an ulp of its total,
    so weights, and numbers made from sums of weights, are one clone's to
    rounding. test_the_band_donors_fund_clone_zero_as_one_clone holds the
    weights bit for bit where no correction moved them.

    Something differs after a node that did not differ after the node before
    only where the node's stage pools the clones by design
    (:data:`_POOLS_THE_CLONES`, in graph order; María's ruling of 4 December
    2026, microcosm#1815). The test holds that list both ways: a node that
    starts to differ fails here until its stage is listed with what it meets
    over every clone, and so does a listed node that no longer differs. A new
    fit on cloned rows or a count of rows against a floor is no such reason:
    it is fixed, not listed. The failure names nodes and columns, never a
    value.

    :data:`_POOLS_THE_CLONES_UNSEEN_HERE` names the stages that pool the same
    way where this fixture does not show it; both lists name stages of the
    spine, each with its reason, and no stage twice.
    """

    many = runs[_CLONES]
    listed = (*_POOLS_THE_CLONES, *_POOLS_THE_CLONES_UNSEEN_HERE)
    assert len(set(listed)) == len(listed)
    assert set(listed) <= set(many.stage_names)
    assert all(
        reason.strip()
        for reason in (
            *_POOLS_THE_CLONES.values(),
            *_POOLS_THE_CLONES_UNSEEN_HERE.values(),
        )
    )
    report = _clone_zero_report(runs[1], many)
    assert tuple(report) == tuple(_POOLS_THE_CLONES), "\n" + "\n".join(
        f"{node}: {', '.join(new)}" for node, new in report.items()
    )


def test_clone_zero_s_copies_take_the_one_clone_copies_keys_and_areas(runs) -> None:
    """spi_copy_areas keys each SPI copy over its own path, which clone 0's
    copies share with one clone's, and draws its area on that key from the
    band the housing shell drew for it (María's ruling of 2026-11-25). The
    shell's draws on the copies nest on one clone's only to the share class,
    so clone 0's households carry K = 1's key on every row, and K = 1's
    areas, local authority, BRMA and fuel-relief flag on every FRS row and
    every copy whose drawn band is K = 1's; and some other clone's copies
    take other keys."""

    one, many = runs[1].frames[COPY_AREAS], runs[_CLONES].frames[COPY_AREAS]
    reference = one.table("household").set_index("household_id")
    clone_zero = _clone_zero(many, "household").set_index("household_id")
    assert set(clone_zero.index) == set(reference.index)
    copied = reference[support_channel_column("household")].eq(
        SPI_SYNTHETIC_SUPPORT_CHANNEL
    )
    copies = reference.index[copied]
    assert len(copies)
    key = "geography_household_key"
    assert clone_zero.loc[reference.index, key].equals(reference[key])
    same_band = (
        clone_zero.loc[copies, "council_tax_band"]
        .astype(str)
        .eq(reference.loc[copies, "council_tax_band"].astype(str))
    )
    assert same_band.any()
    held = reference.index[~copied].append(copies[same_band.to_numpy()])
    differing = [
        column
        for column in UK_SPI_COPY_AREAS_REWRITE_COLUMNS
        if not clone_zero.loc[held, column].equals(reference.loc[held, column])
    ]
    assert not differing, f"Clone 0 after {COPY_AREAS} differs on {differing}."
    household = many.table("household")
    keys = household.set_index("household_id")["geography_household_key"]
    assert keys.is_unique
    later = household.loc[
        household[support_channel_column("household")].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
        & household[ladder_clone_index_column("household")].gt(0),
        "geography_household_key",
    ]
    assert not set(later) & set(reference.loc[copies, "geography_household_key"])


def _stage_outputs(stage_names: tuple[str, ...], stage: str) -> tuple[str, ...]:
    from microcosm.build.country_spec import load_country_spec

    assert stage in stage_names
    declared = load_country_spec("uk").sources.stage_map()[stage]
    return (*declared.outputs, *declared.rewrites)


def test_the_support_channel_copies_the_one_clone_households_in_clone_zero(
    runs,
) -> None:
    one, many = runs[1], runs[_CLONES]
    reference = _copied(one.frames[SPI], 0)
    assert reference
    assert _copied(many.frames[SPI], 0) == reference
    assert any(
        _copied(many.frames[SPI], clone) != reference for clone in range(1, _CLONES)
    )
    classes, failures = _nesting_failures(one, many, SPI)
    assert not failures, f"After {SPI} at K={_CLONES} ({dict(classes)}): {failures}."


def test_the_band_donors_seat_the_one_clone_households_in_clone_zero(runs) -> None:
    one, many = runs[1].frames[DONORS], runs[_CLONES].frames[DONORS]
    # Clone 0 holds exactly the one-clone frame's households, the support
    # channel's copies and the donors among them.
    assert _clone_zero_ids(many) == set(_weights(one).index)
    seating = _seating(one, 0)
    assert seating
    assert _seating(many, 0) == seating
    assert _carriers(many, 0) == _carriers(one, 0)
    seats = Counter(seating.values())
    for clone in range(_CLONES):
        assert Counter(_seating(many, clone).values()) == seats, clone


# --- the band donors' weights ---------------------------------------------------------


def _mass_scales(runs) -> tuple[float, float, str]:
    one = float(runs[1].evidence[DONORS]["mass_scale"])
    many = float(runs[_CLONES].evidence[DONORS]["mass_scale"])
    report = (
        f"{DONORS}'s mass scale at K={_CLONES}: equal to K=1's {many == one}, "
        f"below it {many < one}"
    )
    return one, many, report


def test_the_band_donors_fund_clone_zero_as_one_clone(runs) -> None:
    """Each clone takes the mass scale its own regions allow
    (microcosm#1815), so clone 0 is funded as the one-clone frame is: K x
    each clone-0 weight after spi_income_band_donors is one clone's, bit for
    bit, apart from the rows an exact-total correction moved, which stay
    within rows x K x 2.2e-16 relative. The receipt's mass scale is the least
    any clone takes, so it is at most one clone's; on the H2 fixture's capped
    rung another clone's region binds lower, which no longer reaches clone 0.
    """

    one, many = runs[1], runs[_CLONES]
    scale_one, scale_many, report = _mass_scales(runs)
    assert scale_many <= scale_one, report
    classes, failures = _nesting_failures(one, many, DONORS)
    assert classes["bitwise"], report
    assert not failures, f"After {DONORS} at K={_CLONES}: {dict(failures)}; {report}."


# --- tolerance classes ---------------------------------------------------------------


def test_the_draws_keep_their_k_invariant_receipt_fields(runs) -> None:
    """frs_take_up and frs_person_draws count each flag's population in true
    sources, and frs_person_draws' apprentice walk its target, masses and
    supports, so these are one clone's at K = 4; the flagged support too,
    counted in clone 0, whose walk is one clone's. Each target and mass,
    summed over the clones' rows, is one clone's to its summation order. The
    realized shares and mass are left to the share class: the other clones
    flag their own employees. The two main-home purchase flags are not here:
    property_purchases draws them from each clone's own rates
    (microcosm#1521), so their target, the mean of those rates, moves with
    the other clones' homes and is left to the share class too."""

    one, many = runs[1].evidence, runs[_CLONES].evidence
    for stage in (_FIRST_DRAW, "frs_person_draws"):
        flags = {
            run: {
                row["output"]: row for row in evidence[stage]["take_up_signal"]["flags"]
            }
            for run, evidence in (("one", one), ("many", many))
        }
        assert set(flags["one"]) == set(flags["many"]), stage
        for output, row in flags["one"].items():
            other = flags["many"][output]
            for field in ("population_support", "distinct_values", "rate_key"):
                assert other.get(field) == row.get(field), (stage, output, field)
            if "target" in row:
                assert math.isclose(other["target"], row["target"], rel_tol=_SUM_RTOL)
    apprentices = {
        run: evidence["frs_person_draws"]["apprentice_receipt"]
        for run, evidence in (("one", one), ("many", many))
    }
    for field in (
        "target",
        "rate",
        "population_mass",
        "eligible_mass",
        "population_support",
        "eligible_support",
        "flagged_support",
        "cap_bound",
    ):
        expected, found = apprentices["one"][field], apprentices["many"][field]
        if isinstance(expected, float) and isinstance(found, float):
            assert math.isclose(found, expected, rel_tol=_SUM_RTOL), field
        else:
            assert found == expected, field


def test_the_area_stages_receipts_are_one_clone_s_but_for_k(runs) -> None:
    """The area stages, the SPI copies' areas, the private rents and the
    council-tax localisation count distinct true sources, over every clone
    where each count is the same at every K and among clone-0 rows where a
    union could grow with K (microcosm#931), so every field of their receipts
    but the clone count is one clone's at K = 4: the counts, the levels and
    fallback reasons, the paths, the booleans, the digests, the seed and the
    stream."""

    one, many = runs[1].evidence, runs[_CLONES].evidence
    for stage in _K_INVARIANT_RECEIPTS:
        assert one[stage]["clone_count"] == 1, stage
        assert many[stage]["clone_count"] == _CLONES, stage
        same = {
            name: value for name, value in many[stage].items() if name != "clone_count"
        }
        reference = {
            name: value for name, value in one[stage].items() if name != "clone_count"
        }
        differing = sorted(
            name
            for name in set(same) | set(reference)
            if same.get(name) != reference.get(name)
        )
        assert not differing, (
            f"{stage}'s receipt at K={_CLONES} differs on {differing}."
        )


def test_every_later_output_is_carried_by_every_clone_at_a_nearby_share(
    runs,
) -> None:
    """From frs_take_up on, every stage's declared outputs (frs_take_up's
    residual, frs_person_draws' walk, cgt_support_split and everything
    downstream of an engine call among them) at K = 4: a weighted share over
    the clones within
    ``_SHARE_TOLERANCE`` of one clone's, and on every clone wherever one
    clone gives it ``_PRESENCE_ROWS`` rows or more."""

    one, many = runs[1].shares, runs[_CLONES].shares
    assert set(one) == set(many)
    assert {stage for stage, _ in one} >= {
        _FIRST_DRAW,
        "frs_person_draws",
        "cgt_support_split",
        "private_school_attendance",
    }
    apart = sorted(
        f"{stage}.{column}"
        for (stage, column), (share, _) in one.items()
        if abs(many[(stage, column)][0] - share) > _SHARE_TOLERANCE
    )
    assert not apart, f"Outputs whose share at K={_CLONES} is apart: {apart}."
    absent = sorted(
        f"{stage}.{column}"
        for (stage, column), (_, (rows,)) in one.items()
        if rows >= _PRESENCE_ROWS and min(many[(stage, column)][1]) == 0
    )
    assert not absent, f"Outputs a clone at K={_CLONES} does not carry: {absent}."


# --- areas and keys ---------------------------------------------------------------------


def _area_columns(stage_names: tuple[str, ...]) -> tuple[str, ...]:
    """The household columns the area stages and area_brma write."""

    return tuple(
        column
        for stage in (*_AREA_STAGES, _LAST_DRAW)
        for column in _stage_outputs(stage_names, stage)
    )


def _keys_by_id(frame: Frame) -> pd.Series:
    household = frame.table("household")
    return pd.Series(
        household[GEOGRAPHY_HOUSEHOLD_KEY_COLUMN].to_numpy(dtype=object),
        index=household["household_id"].to_numpy(),
    )


@pytest.mark.parametrize("clones", (1, _CLONES))
def test_on_h2_every_household_has_an_area_from_area_brma_on(runs, clones) -> None:
    """After area_brma, after spi_copy_areas and in the spine's last
    population, every household row, the SPI copies, the band donors and
    every later stage's copies among them, carries a drawn area and its
    ladder, a local authority, a fuel-relief flag and a BRMA (microcosm#931)."""

    run = runs[clones]
    columns = _area_columns(run.stage_names)
    assert {
        "atomic_area_code",
        "local_authority",
        "in_rural_fuel_duty_relief_area",
        "brma",
    } <= set(columns)
    for stage in (_LAST_DRAW, COPY_AREAS, _FINAL):
        household = run.frames[stage].table("household")
        lacking = sorted(
            column
            for column in columns
            if column not in household.columns
            or household[column].isna().any()
            or (
                not pd.api.types.is_bool_dtype(household[column].dtype)
                and household[column].astype(str).eq("").any()
            )
        )
        assert not lacking, f"After {stage} at K={clones} a household lacks {lacking}."


@pytest.mark.parametrize("clones", (1, _CLONES))
def test_on_h2_every_spi_channel_row_takes_a_key_of_its_own(runs, clones) -> None:
    """The geography keys are unique from geographic_identity through
    area_brma. spi_support_channel's copies and the band donors carry the key
    of the household they copy until spi_copy_areas gives every SPI-channel
    row a key of its own and leaves every other row's, so the keys are unique
    again after it. high_value_home_support gives each of its copies a key of
    its own too (María's ruling of 2026-11-25). Later stages keep each row's
    key and give their copies their parents' (microcosm#931)."""

    run = runs[clones]
    for stage in (G1B, _LAST_DRAW):
        assert _keys_by_id(run.frames[stage]).is_unique, f"{stage} at K={clones}"
    base = set(_keys_by_id(run.frames[_LAST_DRAW]))
    household = run.frames[DONORS].table("household")
    channel = (
        household[support_channel_column("household")]
        .eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
        .to_numpy()
    )
    assert channel.any() and not channel.all()
    ids = household["household_id"].to_numpy()
    before = _keys_by_id(run.frames[DONORS])
    after = _keys_by_id(run.frames[COPY_AREAS])
    assert set(after.index) == set(ids)
    # Before the copy stage each SPI-channel row repeats a key the geography
    # identity gave a household it copies.
    assert set(before.loc[ids[channel]]) <= base
    # After it every SPI-channel row has a key of its own, every other row
    # keeps its key, and the keys are unique.
    assert after.is_unique, f"K={clones}"
    assert not set(after.loc[ids[channel]]) & base, f"K={clones}"
    assert after.loc[ids[~channel]].equals(before.loc[ids[~channel]]), f"K={clones}"
    # The high-value support keeps every earlier row's key and gives each of
    # its copies a key of its own, so the keys stay unique.
    high_value = _keys_by_id(run.frames[_HIGH_VALUE])
    assert high_value.is_unique, f"K={clones}"
    assert high_value.loc[after.index].equals(after), f"K={clones}"
    copies = ~high_value.index.isin(after.index)
    assert copies.any() and not set(high_value[copies]) & set(after), f"K={clones}"
    # Later stages keep each row's key; their copies carry keys the earlier
    # stages gave.
    final = _keys_by_id(run.frames[_FINAL])
    earlier = final.index.isin(high_value.index)
    assert final[earlier].equals(high_value.loc[final.index[earlier]]), f"K={clones}"
    assert set(final[~earlier]) <= set(high_value), f"K={clones}"


@pytest.mark.parametrize("clones", (1, _CLONES))
def test_on_h2_private_rent_rewrites_only_great_britain_private_renters(
    runs, clones
) -> None:
    """private_rent re-draws the rent of every row it reads as a Great
    Britain private renter with a rent, and leaves every other row's bit for
    bit; its receipt counts the re-drawn rows' clone-0 sources
    (microcosm#931). H2's root households all own their homes, so the stage
    re-draws no row here: test_uk_spine_three_systems.py re-draws renters on
    the BRMAs the spine's own stages give them."""

    run = runs[clones]
    before = run.frames[_HOUSING].table("household")
    after = run.frames[PRIVATE_RENT_STAGE_NAME].table("household")
    assert after["household_id"].tolist() == before["household_id"].tolist()
    redrawn = prl.redraw_mask(
        before["region"].to_numpy(dtype=object),
        before["tenure_type"].to_numpy(dtype=object),
        before["rent"].to_numpy(dtype=float),
    )
    old = before["rent"].to_numpy(dtype=np.float64).view(np.int64)
    same = old == after["rent"].to_numpy(dtype=np.float64).view(np.int64)
    assert same[~redrawn].all(), f"K={clones}"
    assert not same[redrawn].any(), f"K={clones}"
    # The housing shell draws the SPI copies' tenures from a classifier it
    # trains on the FRS households, all owners on H2, so H2 holds no row to
    # re-draw; a fixture that gains one gets its re-draw checked above.
    assert not redrawn.any(), f"H2 now holds a private renter to re-draw (K={clones})."
    clone_zero = before[ladder_clone_index_column("household")].eq(0).to_numpy()
    sources = source_household_ids(before, stage=PRIVATE_RENT_STAGE_NAME)
    assert run.evidence[PRIVATE_RENT_STAGE_NAME]["source_households_redrawn"] == (
        rounded_count(distinct_carriers(sources[redrawn & clone_zero].tolist()))
    )


@pytest.fixture(scope="module")
def localiser():
    """council_tax_localise's transform as the H2 fixture's registry builds it:
    G2's definition at seed 0, the fixture's toy supports decoded, and the
    committed 2024-25 Band D (microcosm#931)."""

    _, implementations = fixture_stage_plan_inputs(
        _require(UK_SPINE_PARITY / "sources", "tools/graph_uk_spine_fixture.py")
    )
    return implementations[COUNCIL_TAX]


def _frs_rows(household: pd.DataFrame) -> np.ndarray:
    return (
        household[support_channel_column("household")]
        .eq(BASE_FRS_SUPPORT_CHANNEL)
        .to_numpy()
    )


def _statute_rows(household: pd.DataFrame) -> np.ndarray:
    """The FRS-channel rows whose gross bill frs_council_tax did not observe,
    a missing bill or a reduction of unknown size, and whose band it did: the
    rows council_tax_localise prices at the statute (microcosm#931)."""

    provenance = household[FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN].astype(str)
    unobserved = provenance.isin(
        (FRS_COUNCIL_TAX_BILL_MISSING, FRS_COUNCIL_TAX_BILL_UNKNOWN_REDUCTION)
    ).to_numpy()
    observed = household["council_tax_band_observed"].to_numpy(dtype=bool)
    return _frs_rows(household) & unobserved & observed


@pytest.mark.parametrize("clones", (1, _CLONES))
def test_on_h2_council_tax_localise_scales_each_ratio_row_by_its_cells_ratio(
    runs, localiser, clones
) -> None:
    """Every row on a ratio path takes its bill from before the stage times
    the ratio of its own draw cell, bit for bit. The ratio is one wherever the
    cell holds one toy authority: Wales's and the North East's rows, and every
    row drawn in a decile cell (L0 or L1). It is other than one for some
    London and Scotland rows in region-level cells (L2 or L3), SPI-channel
    rows among them (microcosm#931). H2 holds no Northern Ireland household,
    so every row is Great Britain's; test_uk_spine_three_systems.py carries
    Northern Ireland."""

    run = runs[clones]
    before = run.frames[PRIVATE_RENT_STAGE_NAME].table("household")
    after = run.frames[COUNCIL_TAX].table("household")
    assert after["household_id"].tolist() == before["household_id"].tolist()
    references = uk_council_tax_references(
        before,
        definition=localiser.definition,
        supports=localiser.decoded_supports,
        band_d=localiser.band_d,
    )
    assert np.asarray(references.great_britain, dtype=bool).all(), f"K={clones}"
    ratio = ~_statute_rows(before)
    ratios = np.asarray(references.ratios, dtype=np.float64)
    old = before["council_tax"].to_numpy(dtype=np.float64)
    new = after["council_tax"].to_numpy(dtype=np.float64)
    assert np.array_equal(
        new[ratio].view(np.int64), (ratios[ratio] * old[ratio]).view(np.int64)
    ), f"After {COUNCIL_TAX} at K={clones} a ratio row's bill is off its ratio."
    region = before["region"].astype(str).to_numpy()
    levels = np.asarray(references.levels, dtype=object)
    one_authority = np.isin(region, ["WALES", "NORTH_EAST"]) | np.isin(
        levels, ["L0", "L1"]
    )
    assert one_authority.any(), f"K={clones}"
    assert (ratios[one_authority] == 1.0).all(), f"K={clones}"
    moved = np.isin(levels, ["L2", "L3"]) & (ratios != 1.0)
    spi_channel = ~_frs_rows(before)
    for name in ("LONDON", "SCOTLAND"):
        assert (moved & (region == name)).any(), f"{name} at K={clones}"
        assert (moved & spi_channel & (region == name)).any(), (
            f"{name} SPI channel at K={clones}"
        )


@pytest.mark.parametrize("clones", (1, _CLONES))
def test_on_h2_council_tax_localise_prices_unobserved_gross_bills_at_the_statute(
    runs, localiser, clones
) -> None:
    """Household 12 pays its council tax on a bill of zero, a missing bill,
    and the households whose ids are multiples of 21 report a reduction with
    no amount, an unknown reduction. Their bands were observed, so every
    clone of each takes the 2024-25 statute at its own authority, nation and
    band, as a single adult (the fixture's ADULTH), and no other row does
    (microcosm#931)."""

    run = runs[clones]
    before = run.frames[PRIVATE_RENT_STAGE_NAME].table("household")
    after = run.frames[COUNCIL_TAX].table("household")
    frs = _frs_rows(before)
    sources = before["source_household_id"].to_numpy(dtype=np.int64)
    provenance = before[FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN].astype(str).to_numpy()
    paying_zero = frs & (sources == 12)
    unknown = frs & (sources % 21 == 0)
    assert int(paying_zero.sum()) == clones and unknown.any(), f"K={clones}"
    assert (provenance[paying_zero] == FRS_COUNCIL_TAX_BILL_MISSING).all()
    assert (provenance[unknown] == FRS_COUNCIL_TAX_BILL_UNKNOWN_REDUCTION).all()
    statute = _statute_rows(before)
    assert np.array_equal(statute, paying_zero | unknown), f"K={clones}"
    rows = before.loc[statute]
    assert rows["council_tax_single_adult_raw"].eq(1).all()
    band_d = localiser.band_d.band_d
    expected = np.asarray(
        [
            float(
                uk_statutory_council_tax(
                    band_d[authority],
                    UK_NATION_BY_REGION[region],
                    band,
                    single_adult=bool(adults == 1),
                )
            )
            for authority, region, band, adults in zip(
                rows["local_authority_code"].astype(str),
                rows["region"].astype(str),
                rows["council_tax_band"].astype(str),
                rows["council_tax_single_adult_raw"],
                strict=True,
            )
        ],
        dtype=np.float64,
    )
    new = after["council_tax"].to_numpy(dtype=np.float64)
    assert np.array_equal(new[statute].view(np.int64), expected.view(np.int64)), (
        f"After {COUNCIL_TAX} at K={clones} a statute row is off the statute."
    )


#: How far, in units in the last place, a Great Britain SPI-channel row's
#: localised bill may lie from the statute at its own authority: the housing
#: shell's statute at its region's expected Band D, times the localisation's
#: ratio of the authority's Band D over that reference, rounds twice
#: (microcosm#931).
_STATUTE_ULPS = 4


@pytest.mark.parametrize("clones", (1, _CLONES))
def test_on_h2_every_spi_channel_bill_is_the_statute_at_its_own_authority(
    runs, localiser, clones
) -> None:
    """The housing shell prices each Great Britain SPI-channel row's bill by
    the 2024-25 statute at its region's expected Band D, and
    council_tax_localise multiplies it by the row's drawn authority's Band D
    over that reference. So after the localisation every such bill is the
    statute at the row's own authority, nation and band, less the
    single-adult discount where council_tax_single_adult_raw is 1, within
    four units in the last place (microcosm#931). H2 holds no Northern
    Ireland household, so every SPI-channel row is Great Britain's."""

    run = runs[clones]
    household = run.frames[COUNCIL_TAX].table("household")
    spi = (
        household[support_channel_column("household")]
        .eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
        .to_numpy()
    )
    assert spi.any(), f"K={clones}"
    rows = household.loc[spi]
    regions = rows["region"].astype(str)
    assert regions.isin(UK_SPI_HOUSING_COUNCIL_TAX_GREAT_BRITAIN_REGIONS).all(), (
        f"K={clones}"
    )
    band_d = localiser.band_d.band_d
    expected = np.asarray(
        [
            float(
                uk_statutory_council_tax(
                    band_d[authority],
                    UK_NATION_BY_REGION[region],
                    band,
                    single_adult=bool(adults == 1),
                )
            )
            for authority, region, band, adults in zip(
                rows["local_authority_code"].astype(str),
                rows["region"].astype(str),
                rows["council_tax_band"].astype(str),
                rows["council_tax_single_adult_raw"],
                strict=True,
            )
        ],
        dtype=np.float64,
    )
    assert (expected > 0.0).all(), f"K={clones}"
    bills = np.ascontiguousarray(rows["council_tax"].to_numpy(dtype=np.float64))
    distance = np.abs(bills.view(np.int64) - expected.view(np.int64))
    assert (distance <= _STATUTE_ULPS).all(), (
        f"After {COUNCIL_TAX} at K={clones} an SPI-channel row's bill is off "
        "the statute at its own authority."
    )


class _ZeroPredictorEngine:
    """An engine whose WAS predictors are all zero, each at the entity
    was_wealth declares for it: the bill predictor reads the frame alone."""

    def variable_metadata(self, variable: str) -> SimpleNamespace:
        return SimpleNamespace(entity=UK_WAS_ENGINE_PREDICTOR_ENTITIES[variable])

    def materialize(self, frame: Frame, variables, period) -> dict[str, np.ndarray]:
        return {
            variable: np.zeros(
                len(frame.table(UK_WAS_ENGINE_PREDICTOR_ENTITIES[variable]))
            )
            for variable in variables
        }


@pytest.mark.parametrize("clones", (1, _CLONES))
def test_on_h2_council_tax_localise_keeps_the_paid_bill_and_bounds_reductions(
    runs, clones
) -> None:
    """The kept bill is the paid bill from before the stage, max(council tax
    - rebate, 0), bit for bit, and was_wealth's council-tax predictor on the
    stage's output is that bill, bit for bit. After the stage every rebate
    and every person's reported reduction lies within its household's new
    bill, as the stage's own checks say. The kept bill and the bill's
    provenance reach the spine's last population, and the release boundary
    drops both (microcosm#931)."""

    run = runs[clones]
    before = run.frames[PRIVATE_RENT_STAGE_NAME].table("household")
    after = run.frames[COUNCIL_TAX]
    household = after.table("household")
    paid = np.maximum(
        before["council_tax"].to_numpy(dtype=np.float64)
        - before["council_tax_rebate"].to_numpy(dtype=np.float64),
        0.0,
    )
    kept = household[COUNCIL_TAX_FRS_BILL_COLUMN].to_numpy(dtype=np.float64)
    assert np.array_equal(kept.view(np.int64), paid.view(np.int64)), f"K={clones}"
    predictor = recipient_predictors(after, _ZeroPredictorEngine())["council_tax"]
    assert np.array_equal(
        predictor.to_numpy(dtype=np.float64).view(np.int64), paid.view(np.int64)
    ), f"K={clones}"
    bill = household["council_tax"].to_numpy(dtype=np.float64)
    rebate = household["council_tax_rebate"].to_numpy(dtype=np.float64)
    assert np.isfinite(bill).all() and (bill >= 0.0).all(), f"K={clones}"
    assert ((rebate >= 0.0) & (rebate <= bill)).all(), f"K={clones}"
    person = after.table("person")
    bills = pd.Series(bill, index=household["household_id"].to_numpy())
    reduction = person["council_tax_benefit_reported"].to_numpy(dtype=np.float64)
    within = person["person_household_id"].map(bills).to_numpy(dtype=np.float64)
    assert (reduction > 0.0).any(), f"K={clones}"
    assert ((reduction >= 0.0) & (reduction <= within)).all(), f"K={clones}"
    checks = run.evidence[COUNCIL_TAX]["checks"]
    for name in (
        "reduction_within_bill",
        "rebate_within_bill",
        "rebate_equals_reduction",
        "northern_ireland_unchanged",
    ):
        assert checks[name] is True, (name, clones)
    carriers = {COUNCIL_TAX_FRS_BILL_COLUMN, FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN}
    final = run.frames[_FINAL]
    assert carriers <= set(final.table("household").columns), f"K={clones}"
    released = uk_release_export_frame(final).table("household")
    assert not carriers & set(released.columns), f"K={clones}"


def test_clone_zero_s_frs_rows_take_the_one_clone_council_tax(runs) -> None:
    """council_tax_localise prices an FRS row from the bill frs_council_tax
    gave it, its provenance and its draw cell, which clone 0 shares with one
    clone, so clone 0's FRS rows at K = 4 hold one clone's bill, rebate, kept
    bill and reported reductions, bit for bit (microcosm#931). The SPI-channel
    rows, whose council tax the housing shell draws, nest only to the share
    class."""

    one, many = runs[1].frames[COUNCIL_TAX], runs[_CLONES].frames[COUNCIL_TAX]
    reference = one.table("household").set_index("household_id")
    clone_zero = _clone_zero(many, "household").set_index("household_id")
    frs = reference.index[_frs_rows(one.table("household"))]
    assert len(frs) and set(frs) <= set(clone_zero.index)
    differing = [
        column
        for column in ("council_tax", "council_tax_rebate", COUNCIL_TAX_FRS_BILL_COLUMN)
        if not np.array_equal(
            clone_zero.loc[frs, column].to_numpy(dtype=np.float64).view(np.int64),
            reference.loc[frs, column].to_numpy(dtype=np.float64).view(np.int64),
        )
    ]
    people = one.table("person")
    people = people.loc[people["person_household_id"].isin(frs)].set_index("person_id")
    clone_zero_people = _clone_zero(many, "person").set_index("person_id")
    reduction = "council_tax_benefit_reported"
    if not np.array_equal(
        clone_zero_people.loc[people.index, reduction]
        .to_numpy(dtype=np.float64)
        .view(np.int64),
        people[reduction].to_numpy(dtype=np.float64).view(np.int64),
    ):
        differing.append(reduction)
    assert not differing, (
        f"Clone 0's FRS rows after {COUNCIL_TAX} differ on {differing}."
    )


@pytest.mark.parametrize("clones", (1, _CLONES))
def test_on_h2_the_wealth_chain_localises_every_england_and_wales_owner(
    runs, clones
) -> None:
    """After was_wealth every England and Wales owner with a positive draw
    holds the value read from its cell or fallback constituency,
    with the draw kept beside it, and every other row keeps the draw bit for
    bit (G8, form F); the stage's block counts the rewritten sources of each
    knots region H2 holds, at its clone count. The draw reaches the spine's
    last population and the release boundary drops it (microcosm#931). H2's
    root holds Scottish owners, whose draws stay. Each clone ranks separately."""

    run = runs[clones]
    household = run.frames[_WAS].table("household")
    basis = household[RANK_BASIS_COLUMN].to_numpy(dtype=np.float64)
    value = household["main_residence_value"].to_numpy(dtype=np.float64)
    region = household["region"].astype(str).to_numpy()
    england_wales = np.isin(region, list(FRS_REGION_TO_KNOTS_REGION))
    owners = owner_mask(household["tenure_type"].to_numpy()) & (basis > 0)
    localised = owners & england_wales
    assert localised.any() and (owners & ~england_wales).any(), f"K={clones}"
    moved = value.view(np.int64) != basis.view(np.int64)
    assert np.array_equal(moved, localised), (
        f"After {_WAS} at K={clones} the rows whose main residence moved off "
        "the draw are not England and Wales's owners."
    )
    block = run.evidence[_WAS][AREA_HOME_VALUES_EVIDENCE]
    assert block["clone_count"] == clones
    assert block["knots_level"] == "constituency"
    assert block["cells_level"] == "msoa_council_tax_band"
    assert set(block["sources_rewritten_by_region"]) == {
        FRS_REGION_TO_KNOTS_REGION[name] for name in set(region[localised])
    }
    final = run.frames[_FINAL]
    released = uk_release_export_frame(final).table("household")
    assert BAND_OBSERVED_COLUMN in released.columns
    # The draw and the point kept beside it (microcosm#1815) reach the
    # spine's last population, and the release boundary drops both.
    for column in (RANK_BASIS_COLUMN, SLICE_POINT_COLUMN):
        assert column in final.table("household").columns, column
        assert column not in released.columns, column


def _same_column(left: pd.Series, right: pd.Series) -> bool:
    """Whether two columns hold the same values row for row, by position:
    floats bit for bit (or equal, missing values alike), anything else as
    objects with a missing value as None."""

    if pd.api.types.is_float_dtype(left.dtype) and pd.api.types.is_float_dtype(
        right.dtype
    ):
        a = left.to_numpy(dtype=np.float64)
        b = right.to_numpy(dtype=np.float64)
        return bool(
            np.array_equal(a.view(np.int64), b.view(np.int64))
            or np.array_equal(a, b, equal_nan=True)
        )
    a = left.astype(object).where(left.notna(), None).to_numpy()
    b = right.astype(object).where(right.notna(), None).to_numpy()
    return bool((a == b).all())


@pytest.mark.parametrize("clones", (1, _CLONES))
def test_on_h2_the_uprating_lands_localised_homes_and_copies_keep_them(
    runs, clones
) -> None:
    """At one clone and at four (microcosm#931): was_wealth's main residences
    are the area home values on the frame the stage ran on, at its household
    weights and the draw it kept, bit for bit; regional_property_uprating,
    dividing by that draw, returns each localised home to the knot its
    owner's rank reads, within one rounding, and a home at the knots' cap to
    the cap or a few roundings below, never above; and every high-value
    support copy equals the row the copy-id table names its parent on every
    column but its ids, the stage's own three and the place, council tax and
    home the stage draws or reads again for it (María's rulings of
    2026-11-25 and 2026-11-30), its kept draw and kept point among them
    (C-19), while its geography key is its own. A copy whose home's key
    moved (its (MSOA, band) cell where it reads one, else its England and
    Wales constituency; microcosm#1521) holds that key's knots at its
    parent's kept point, under the uprating's factor, and every other copy
    its parent's home and property total bit for bit (microcosm#1815). H2
    parity cannot see these laws: its oracle and the graph run the same
    code."""

    run = runs[clones]
    resources = load_committed_area_home_values_resources()
    # The frame was_wealth ran on: council_tax_localise's (microcosm#931).
    before = run.frames[COUNCIL_TAX]
    household = before.table("household").reset_index(drop=True)
    order = household["household_id"].to_numpy()
    weights = np.asarray(before.weights_for("household").values, dtype=np.float64)
    was = run.frames[_WAS].table("household").set_index("household_id")
    drawn = was.loc[order, RANK_BASIS_COLUMN].to_numpy(dtype=np.float64)
    stored = was.loc[order, "main_residence_value"].to_numpy(dtype=np.float64)
    direct = localise_area_home_values(household, weights, drawn, resources=resources)
    assert np.array_equal(stored.view(np.int64), direct.value.view(np.int64)), (
        f"{_WAS} at K={clones} does not hold the area home values on its input."
    )
    tenure = household["tenure_type"].to_numpy()
    # Method v3 (microcosm#1521): an England and Wales owner reads its (MSOA,
    # band) cell at its rank among the owners that read a cell in its region,
    # IMD decile and band (the area draw's cell; María's review of
    # microcosm#2117), else its constituency at its rank among every owner
    # there, in its clone.
    codes = household["constituency_code"].to_numpy(dtype=object).astype(str)
    msoa = household[MSOA_COLUMN].astype(object).to_numpy(dtype=object).astype(str)
    band = household[BAND_COLUMN].astype(object).to_numpy(dtype=object).astype(str)
    available = home_value_band_available(household)
    cell_row, _ = home_value_keys(
        msoa_code=msoa,
        council_tax_band=band,
        band_available=available,
        cells=resources.cells,
    )
    stratum = (
        household["household_clone_index"].to_numpy(dtype=np.int64)
        if "household_clone_index" in household.columns
        else np.zeros(len(household), dtype=np.int64)
    )
    ranked = {
        "key": household["household_id"].astype(str).to_numpy(dtype=object),
        "stratum": stratum,
        "tenure_type": tenure,
        "value": drawn,
        "weight": weights,
        "stream": AREA_HOME_VALUES_STREAM,
    }
    seat_rank, _ = owner_slice_uniforms(cell=codes, **ranked)
    reads_cell = (
        owner_mask(tenure)
        & (drawn > 0)
        & (np.char.startswith(codes, "E") | np.char.startswith(codes, "W"))
        & (cell_row >= 0)
    )
    cell_rank, _ = owner_slice_uniforms(
        cell=cell_rank_groups(household, reads_cell), **ranked
    )
    rank = np.where(reads_cell, cell_rank, seat_rank)
    read = read_home_values(
        rank,
        constituency_code=codes,
        msoa_code=msoa,
        council_tax_band=band,
        band_available=available,
        tenure_type=tenure,
        value=drawn,
        knots=resources.knots,
        cells=resources.cells,
    )
    knot, rewritten = read.value, read.rows
    assert rewritten.any() and np.array_equal(rewritten, direct.rewritten)
    uprated = (
        run.frames[_UPRATING]
        .table("household")
        .set_index("household_id")
        .loc[order, "main_residence_value"]
        .to_numpy(dtype=np.float64)
    )
    capped = rewritten & (knot >= read.cap)
    plain = rewritten & ~capped
    assert np.all(np.abs(uprated[plain] - knot[plain]) <= np.spacing(knot[plain])), (
        f"{_UPRATING} at K={clones} leaves a localised home off its knot."
    )
    assert np.all(uprated[capped] <= knot[capped]) and np.all(
        uprated[capped] >= knot[capped] - 4 * np.spacing(knot[capped])
    ), f"{_UPRATING} at K={clones} returns a home at the cap past it."
    split = (
        run.frames[_HIGH_VALUE].table("household").set_index("household_id", drop=False)
    )
    copies = split[split[HIGH_VALUE_SUPPORT_COPY_COLUMN].astype(bool)]
    assert len(copies), f"H2 holds no high-value support copy at K={clones}."
    parents = copy_id_table.parent(
        copies["household_id"].to_numpy(np.int64), HIGH_VALUE_SUPPORT_COPY_ID_FIELD
    )
    owned = {
        "household_id",
        HIGH_VALUE_SUPPORT_COPY_COLUMN,
        HIGH_VALUE_SUPPORT_INDEX_COLUMN,
        HIGH_VALUE_SUPPORT_COPIES_COLUMN,
    }
    off = [
        column
        for column in split.columns
        if column not in owned | set(UK_HIGH_VALUE_SUPPORT_REWRITES)
        and not _same_column(copies[column], split.loc[parents, column])
    ]
    assert not off, (
        f"High-value support copies at K={clones} differ from their parents on {off}."
    )
    for column in (RANK_BASIS_COLUMN, SLICE_POINT_COLUMN):
        assert _same_column(copies[column], split.loc[parents, column]), column
    seat = np.asarray(copies["constituency_code"].astype(str).to_numpy(), dtype=str)
    copy_msoa = np.asarray(copies[MSOA_COLUMN].astype(str).to_numpy(), dtype=str)
    copy_band = np.asarray(copies[BAND_COLUMN].astype(str).to_numpy(), dtype=str)
    copy_available = home_value_band_available(copies)

    def home_key(constituency: np.ndarray, msoa_codes: np.ndarray) -> np.ndarray:
        # A copy keeps its parent's band and flag; its key is its cell where
        # it reads one, else its constituency (microcosm#1521).
        row, _ = home_value_keys(
            msoa_code=msoa_codes,
            council_tax_band=copy_band,
            band_available=copy_available,
            cells=resources.cells,
        )
        return np.where(
            row >= 0,
            np.char.add("cell:", row.astype(str)),
            np.char.add("constituency:", constituency),
        )

    former = np.asarray(
        split.loc[parents, "constituency_code"].astype(str).to_numpy(), dtype=str
    )
    former_msoa = np.asarray(
        split.loc[parents, MSOA_COLUMN].astype(str).to_numpy(), dtype=str
    )
    moved = (np.char.startswith(seat, "E") | np.char.startswith(seat, "W")) & (
        home_key(seat, copy_msoa) != home_key(former, former_msoa)
    )
    for column in ("main_residence_value", "property_wealth"):
        held = copies[column].to_numpy(dtype=np.float64)
        parents_held = split.loc[parents, column].to_numpy(dtype=np.float64)
        assert np.array_equal(
            held[~moved].view(np.int64), parents_held[~moved].view(np.int64)
        ), f"A copy at K={clones} that kept its home's key moved its {column}."
    if moved.any():
        factors = regional_reference_factors(
            run.frames[_UPRATING].table("household"),
            resources.regional_reference,
            denominator_column=RANK_BASIS_COLUMN,
        )
        parent_value = split.loc[parents, "main_residence_value"].to_numpy(
            dtype=np.float64
        )
        moved_read = read_home_values(
            copies[SLICE_POINT_COLUMN].to_numpy(dtype=np.float64)[moved],
            constituency_code=seat[moved],
            msoa_code=copy_msoa[moved],
            council_tax_band=copy_band[moved],
            band_available=copy_available[moved],
            tenure_type=copies["tenure_type"].to_numpy()[moved],
            value=parent_value[moved],
            knots=resources.knots,
            cells=resources.cells,
        )
        moved_region = copies["region"].astype(str).to_numpy()[moved]
        expected = quotients_the_uprating_returns(
            moved_read.value,
            np.ones(len(moved_read.value), dtype=bool),
            moved_region,
            factors,
            cap=moved_read.cap,
        )
        for name, factor in factors.items():
            expected[moved_region == name] = expected[moved_region == name] * factor
        read_again = copies["main_residence_value"].to_numpy(dtype=np.float64)[moved]
        assert np.array_equal(read_again.view(np.int64), expected.view(np.int64)), (
            f"A copy at K={clones} placed at another key does not hold the home "
            "its kept point reads there."
        )
    assert (
        copies["geography_household_key"].to_numpy(dtype=object)
        != split.loc[parents, "geography_household_key"].to_numpy(dtype=object)
    ).all(), f"A high-value support copy at K={clones} keeps its parent's key."


# --- receipts ---------------------------------------------------------------------------


def _found(value: object, key: str) -> list[object]:
    """Every value stored under ``key`` anywhere in ``value``."""

    found: list[object] = []
    if isinstance(value, Mapping):
        for name, item in value.items():
            if name == key:
                found.append(item)
            found.extend(_found(item, key))
    elif isinstance(value, list | tuple):
        for item in value:
            found.extend(_found(item, key))
    return found


def test_the_receipts_carry_the_clone_count_and_the_fold_receipts(runs) -> None:
    one, many = runs[1].evidence, runs[_CLONES].evidence
    for stage in (G1, SPI, DONORS):
        assert one[stage]["clone_count"] == 1, stage
        assert many[stage]["clone_count"] == _CLONES, stage
    # The counts in true sources are one clone's.
    assert many[G1]["source_households"] == one[G1]["source_households"]
    for field in ("expected_spi_households", "source_households"):
        assert many[SPI][field] == one[SPI][field], field
    for field in ("eligible_households", "seating_scale"):
        assert many[DONORS][field] == one[DONORS][field], field
    for evidence in (one, many):
        assert evidence[DONORS]["funding_within_share"] is True
        assert evidence[DONORS]["funding_matches_bands"] is True
    # The area home values' block in was_wealth's receipt carries its clone
    # count at every K, as the area stages' receipts do (microcosm#931), so the
    # support clip's count is read beside it.
    counted = {
        clones: {
            stage
            for stage, document in evidence.items()
            if document is not None
            and _found(
                {
                    name: item
                    for name, item in document.items()
                    if name != AREA_HOME_VALUES_EVIDENCE
                },
                "clone_count",
            )
        }
        for clones, evidence in ((1, one), (_CLONES, many))
    }
    for clones, evidence in ((1, one), (_CLONES, many)):
        assert evidence[_WAS][AREA_HOME_VALUES_EVIDENCE]["clone_count"] == clones
    assert counted[_CLONES] - counted[1] >= _CLONE_SCALED_RECEIPTS | _FOLDING_STAGES
    assert not counted[1] & (_CLONE_SCALED_RECEIPTS | _FOLDING_STAGES)
    for stage in counted[_CLONES]:
        assert set(_found(many[stage], "clone_count")) == {_CLONES}, stage
    folds = {
        clones: {
            stage: _found(document, GEOGRAPHIC_FOLD_EVIDENCE)
            for stage, document in evidence.items()
            if document is not None and _found(document, GEOGRAPHIC_FOLD_EVIDENCE)
        }
        for clones, evidence in ((1, one), (_CLONES, many))
    }
    assert folds[1] == {}
    assert set(folds[_CLONES]) == _FOLDING_STAGES
    for stage, receipts in folds[_CLONES].items():
        for receipt in receipts:
            assert receipt["clone_count"] == _CLONES, stage
            assert {"records", "varied_records", "varied_share"} <= set(receipt), stage
