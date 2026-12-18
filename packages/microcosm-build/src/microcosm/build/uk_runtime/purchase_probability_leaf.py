"""The main-home purchase probability leaf of the dense UK build
(microcosm#1521, workstream 6).

After the weight solve and before the release boundary, the leaf gives each
household the chance that it buys its main home in a year and the share of
such purchases that are first purchases. It reads the solved household
table and each household's reference person, calls
:func:`~microcosm.build.uk_runtime.purchase_probability.main_residence_purchases`
and writes the two columns
``main_residence_purchase_probability`` and
``main_residence_first_purchase_share``. The leaf holds no rule of its own:
the bands, the pooling floor, the cap and the claim window are that
module's, and the rate fitting is :mod:`microcosm.build.margin_rates`.

The leaf changes no weight and no column already on the frame. The flat
purchase draw (``property_purchased``) and the ``obr.sdlt`` target are as
they were, so the weight solve does not move. It owns two columns that no
node before the export reads, and it is no ancestor of the calibrated gates:
a change to the probability reruns the leaf and the export and reuses the
solve.

A household in Wales or Scotland, a renter, and an owner whose home is below
HMRC's GBP 40,000 floor take 0 in both columns. There is no second flag: the
tables cover England and Northern Ireland whole, so a zero there is a
computed zero, and ``region`` tells the two other countries apart.

The report is the function's, and nothing in it blocks the build or its
publication. Its receipts checks charge each home at the rules engine's own
main-home schedule for the facts' year, which the kernel reads from the
installed engine (:mod:`~microcosm.build.uk_runtime.sdlt_main_home_charges`)
and the report records. The node binds the engine's identity, so another
engine re-keys the leaf. A graph composed without an engine identity, and a
run whose engine gives no schedule, record those checks as not evaluated:
a missing schedule never fails the leaf after the solve.

The dense line composes the leaf on its population, which must carry every
column the leaf reads. A population without one of them is refused when the
graph is composed, unless the request allows a build without the leaves that
read the home (``--allow-no-household-land``, which the test stand-ins
pass): the build then has no purchase columns, and its request records the
leave. Everything else the leaf can refuse from its inputs alone it refuses
at the same point, before any node runs: a reference person flag that is
not boolean, and HMRC facts that leave a price band without purchases. The
national line does not compose the leaf.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np
import pandas as pd

from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN
from microcosm.graph import (
    ArtifactOutput,
    ArtifactType,
    Capabilities,
    Determinism,
    Graph,
    KernelBase,
    KernelContext,
    KernelRegistry,
    KernelResult,
    Node,
    Numeric,
    Owned,
    SeedSource,
    Slice,
    source_hash,
)
from microcosm.graph import canonical as graph_canonical
from microcosm.graph.canonical import canonical_json

from .. import chronicle_epoch, margin_rates, source_lineage
from . import (
    chronicle_feed,
    household_lineage,
    ledger_fact_vendoring,
    national_frame,
    property_localisation,
    property_purchases,
    purchase_probability,
    receipt_counts,
    rowwise_geography,
    sdlt_main_home_charges,
    tenure_constants,
)
from .graph_population import population_columns
from .national_frame import UK_NATIONAL_SCHEMA
from .purchase_probability import (
    ADDITIONAL_DWELLINGS,
    CHARGES_PERIOD,
    CHECK_THRESHOLDS,
    DEFAULT_COLUMNS,
    FIRST_PURCHASE_CLAIM_WINDOW,
    FIRST_PURCHASE_SHARE_COLUMN,
    METHOD_VERSION,
    MINIMUM_SOURCE_HOUSEHOLDS,
    PROBABILITY_CAP,
    PROBABILITY_COLUMN,
    MainResidencePurchases,
    PurchaseCheckThresholds,
    PurchaseColumns,
    PurchaserFacts,
    load_purchaser_facts,
    main_residence_purchases,
    reference_person_ages,
)
from .receipt_counts import UK_DISCLOSURE_FLOOR, source_household_ids
from .sdlt_main_home_charges import (
    MainHomeChargeSchedule,
    engine_main_home_charge_schedule,
)

__all__ = [
    "KERNEL_REF",
    "NODE_ID",
    "REPORT_TYPE",
    "UKPurchaseProbabilityKernel",
    "add_uk_purchase_probability_leaf",
    "household_purchases",
    "packaged_purchaser_facts",
    "purchase_probability_input_columns",
    "purchase_probability_optional_columns",
    "register_uk_purchase_probability_kernel",
    "uk_purchase_probability_applies",
]

NODE_ID = "uk.full.purchase_probability"
KERNEL_REF = "uk.full-purchase-probability@1"
REPORT_TYPE = ArtifactType("microcosm.uk.purchase-probability-report", 1)

_HOUSEHOLD = "household"
_PERSON = "person"
_HOUSEHOLD_ID = UK_NATIONAL_SCHEMA.entity_id_column(_HOUSEHOLD)
_PERSON_HOUSEHOLD = UK_NATIONAL_SCHEMA.membership_column(_HOUSEHOLD)
_BOOL_TOKENS = frozenset({"bool", "boolean"})


@functools.cache
def packaged_purchaser_facts() -> PurchaserFacts:
    """The packaged HMRC facts, loaded once per process."""

    return load_purchaser_facts()


def purchase_probability_input_columns(
    columns: PurchaseColumns = DEFAULT_COLUMNS,
) -> dict[str, tuple[str, ...]]:
    """The columns the leaf needs, by entity, beside the entity ids: the
    household's region, tenure, home value and source household, and each
    person's age and reference person flag."""

    return {
        _HOUSEHOLD: tuple(
            sorted(
                {
                    columns.region,
                    columns.tenure,
                    columns.value,
                    SOURCE_HOUSEHOLD_ID_COLUMN,
                }
            )
        ),
        _PERSON: tuple(sorted({columns.age, columns.reference_person})),
    }


def purchase_probability_optional_columns(
    columns: PurchaseColumns = DEFAULT_COLUMNS,
) -> tuple[str, ...]:
    """The household columns the leaf reads where the population carries
    both: the flat purchase draw and its first-home flag, which the report
    compares the expected SDLT with."""

    return tuple(sorted({columns.purchased, columns.first_home}))


def _missing_inputs(
    columns: Mapping[tuple[str, str], str], purchase_columns: PurchaseColumns
) -> list[str]:
    return [
        f"{entity}.{name}"
        for entity, names in purchase_probability_input_columns(
            purchase_columns
        ).items()
        for name in names
        if (entity, name) not in columns
    ]


def uk_purchase_probability_applies(
    columns: Mapping[tuple[str, str], str],
    purchase_columns: PurchaseColumns = DEFAULT_COLUMNS,
) -> bool:
    """Whether a population carries every column the leaf reads. A spine
    with no WAS stage has no home value, so none of its owners has a price
    band."""

    return not _missing_inputs(columns, purchase_columns)


def _facts_param(facts: PurchaserFacts) -> tuple[str, ...]:
    """The facts' resource digests as a node parameter."""

    if not facts.digests:
        raise ValueError(
            "The HMRC facts carry no digest, so the purchase probability "
            "leaf's node cannot bind them."
        )
    return tuple(f"{name}:{digest}" for name, digest in sorted(facts.digests.items()))


def add_uk_purchase_probability_leaf(
    graph: Graph,
    *,
    population: str,
    columns: Mapping[tuple[str, str], str] | None = None,
    facts: PurchaserFacts | None = None,
    engine_identity: str | None = None,
    thresholds: PurchaseCheckThresholds = CHECK_THRESHOLDS,
    required: bool = True,
) -> Graph:
    """Append the leaf to ``population``.

    A population without a column the leaf reads is refused: without the
    refusal its export would carry neither column and pass every gate, since
    the columns are allowed extra ones. Only ``required=False`` (the dense
    line's ``--allow-no-household-land``) returns ``graph`` unchanged for it.

    The static refusals run here, before any node runs: the columns the leaf
    reads, the reference person flag's type and the facts (each price band
    must keep purchases once the additional dwellings are taken out). The
    node's parameters bind the facts' digests, every declared constant, the
    thresholds and ``engine_identity``, the engine whose main-home schedule
    the receipts checks charge at (None for no such checks), so a change to
    any of them re-keys the leaf, and the export after it, and no node of
    the solve.
    """

    if columns is None:
        columns = population_columns(graph, population)
    missing = _missing_inputs(columns, DEFAULT_COLUMNS)
    if missing:
        if not required:
            return graph
        raise ValueError(
            f"Population {population!r} lacks {missing}, which the purchase "
            "probability leaf reads, so the export would carry neither "
            f"{_HOUSEHOLD}.{PROBABILITY_COLUMN} nor "
            f"{_HOUSEHOLD}.{FIRST_PURCHASE_SHARE_COLUMN} (microcosm#1521). A "
            "dense request builds without the leaf only with "
            "--allow-no-household-land."
        )
    token = columns[(_PERSON, DEFAULT_COLUMNS.reference_person)]
    if token not in _BOOL_TOKENS:
        raise ValueError(
            f"{_PERSON}.{DEFAULT_COLUMNS.reference_person} is {token!r}; the "
            "purchase probability leaf reads it as a boolean."
        )
    facts = packaged_purchaser_facts() if facts is None else facts
    facts.main_home_purchases(ADDITIONAL_DWELLINGS)
    required_columns = purchase_probability_input_columns(DEFAULT_COLUMNS)
    optional = purchase_probability_optional_columns(DEFAULT_COLUMNS)
    draws = optional if all((_HOUSEHOLD, name) in columns for name in optional) else ()
    node = Node(
        id=NODE_ID,
        kernel=KERNEL_REF,
        population=population,
        inputs=(
            Slice(_HOUSEHOLD, tuple(sorted({*required_columns[_HOUSEHOLD], *draws}))),
            Slice(_PERSON, required_columns[_PERSON]),
        ),
        outputs=(
            Owned(_HOUSEHOLD, PROBABILITY_COLUMN, "float64"),
            Owned(_HOUSEHOLD, FIRST_PURCHASE_SHARE_COLUMN, "float64"),
        ),
        params={
            "facts_sha256": _facts_param(facts),
            "minimum_source_households": MINIMUM_SOURCE_HOUSEHOLDS,
            "probability_cap": PROBABILITY_CAP,
            "additional_dwellings": ADDITIONAL_DWELLINGS,
            "first_purchase_claim_window": FIRST_PURCHASE_CLAIM_WINDOW,
            "disclosure_floor": UK_DISCLOSURE_FLOOR,
            "margin_gap": thresholds.margin_gap,
            "drift_gap": thresholds.drift_gap,
            "receipts_cell_gap": thresholds.receipts_cell_gap,
            "receipts_total_gap": thresholds.receipts_total_gap,
            "engine_identity": engine_identity,
            "charges_period": None if engine_identity is None else CHARGES_PERIOD,
        },
        artifact_outputs=(ArtifactOutput("report", REPORT_TYPE),),
        description=(
            "Give each owner household in England and Northern Ireland a "
            "yearly purchase probability for its main home and a first "
            "purchase share, from HMRC's Stamp Tax tables on the solved frame "
            "(microcosm#1521), with report-only checks."
        ),
    )
    return replace(graph, nodes=(*graph.nodes, node))


def household_purchases(
    households: pd.DataFrame,
    people: pd.DataFrame,
    weights: np.ndarray,
    facts: PurchaserFacts,
    *,
    columns: PurchaseColumns = DEFAULT_COLUMNS,
    charge_schedule: MainHomeChargeSchedule | None = None,
    thresholds: PurchaseCheckThresholds = CHECK_THRESHOLDS,
    minimum_sources: int = MINIMUM_SOURCE_HOUSEHOLDS,
    cap: float = PROBABILITY_CAP,
    additional_dwellings: str = ADDITIONAL_DWELLINGS,
    claim_window: tuple[float, float] = FIRST_PURCHASE_CLAIM_WINDOW,
) -> MainResidencePurchases:
    """The leaf on one household table and its people.

    ``households`` holds the household id, the source household and the
    household columns ``columns`` names, one row per household; ``people``
    holds each person's household, age and reference person flag;
    ``weights`` are the solved household weights in the households' row
    order. The report records ``charge_schedule``, the schedule its receipts
    checks charged at.
    """

    ids = households[_HOUSEHOLD_ID].to_numpy()
    if pd.Index(ids).has_duplicates:
        raise ValueError("A household id repeats; the columns are keyed by it.")
    result = main_residence_purchases(
        households,
        reference_person_ages(
            ids,
            people[_PERSON_HOUSEHOLD].to_numpy(),
            people[columns.age].to_numpy(),
            people[columns.reference_person].to_numpy(),
        ),
        weights,
        source_household_ids(households, stage=NODE_ID),
        facts,
        columns=columns,
        minimum_sources=minimum_sources,
        cap=cap,
        additional_dwellings=additional_dwellings,
        claim_window=claim_window,
        charges=None if charge_schedule is None else charge_schedule.charges,
        thresholds=thresholds,
    )
    result.report["parameters"]["charge_schedule"] = (
        None if charge_schedule is None else charge_schedule.payload()
    )
    return result


class UKPurchaseProbabilityKernel(KernelBase):
    """The leaf's kernel: the purchase probability on the solved frame."""

    ref = KERNEL_REF
    capabilities = Capabilities(
        Determinism.DETERMINISTIC, numeric=Numeric.BITWISE, seed_source=SeedSource.NONE
    )

    def __init__(
        self,
        facts: Callable[[], PurchaserFacts] | None = None,
        charge_schedule: Callable[[int], MainHomeChargeSchedule] | None = None,
    ) -> None:
        self._facts = packaged_purchaser_facts if facts is None else facts
        self._charge_schedule = (
            engine_main_home_charge_schedule
            if charge_schedule is None
            else charge_schedule
        )

    def _schedule(
        self, params: Mapping[str, object]
    ) -> tuple[MainHomeChargeSchedule | None, str | None]:
        """The engine's schedule for the node's period, or why there is
        none. The schedule feeds report-only checks, so a failure to read it
        is recorded and never raised."""

        if params["engine_identity"] is None:
            return None, None
        period = int(params["charges_period"])
        try:
            schedule = self._charge_schedule(period)
        except (ImportError, ValueError) as error:
            return None, f"{type(error).__name__}: {error}"
        if schedule.period != period:
            return None, f"the schedule is for {schedule.period}, not {period}"
        return schedule, None

    def implementation_hash(self) -> str:
        # The facts' bytes enter the key through the node's digests, and the
        # charge schedule through the engine identity. Every module the kernel
        # computes through enters here, as test_uk_graph's kernel rule holds
        # (microcosm#931): the probability and its rate fitting, the charges'
        # arithmetic, the facts' loader (the vendored rows' reader, which
        # checks the feed pin and filters by the fiscal year), the property
        # purchases stage's allocation, price bands, regions and floor, the
        # owner and region vocabularies, the counts' copy lineage on the
        # national schema and the report's canonical JSON.
        return source_hash(
            sys.modules[__name__],
            purchase_probability,
            margin_rates,
            sdlt_main_home_charges,
            ledger_fact_vendoring,
            chronicle_feed,
            chronicle_epoch,
            property_purchases,
            property_localisation,
            tenure_constants,
            rowwise_geography,
            receipt_counts,
            source_lineage,
            household_lineage,
            national_frame,
            graph_canonical,
        )

    def run(self, context: KernelContext) -> KernelResult:
        facts = self._facts()
        params = context.params
        if _facts_param(facts) != tuple(params["facts_sha256"]):
            raise ValueError(
                "The HMRC facts differ from the ones the purchase probability "
                "leaf was composed on."
            )
        table = context.tables[_HOUSEHOLD]
        households = pd.DataFrame(
            {column: table[column].copy(deep=True) for column in table.columns}
        )
        person = context.tables[_PERSON]
        people = pd.DataFrame(
            {column: person[column].copy(deep=True) for column in person.columns}
        )
        schedule, unavailable = self._schedule(params)
        result = household_purchases(
            households,
            people,
            context.weights[_HOUSEHOLD].values,
            facts,
            charge_schedule=schedule,
            thresholds=PurchaseCheckThresholds(
                margin_gap=params["margin_gap"],
                drift_gap=params["drift_gap"],
                receipts_cell_gap=params["receipts_cell_gap"],
                receipts_total_gap=params["receipts_total_gap"],
            ),
            minimum_sources=int(params["minimum_source_households"]),
            cap=float(params["probability_cap"]),
            additional_dwellings=str(params["additional_dwellings"]),
            claim_window=tuple(params["first_purchase_claim_window"]),
        )
        ids = households[_HOUSEHOLD_ID].to_numpy(copy=True)
        columns = {
            (_HOUSEHOLD, name): pd.Series(
                np.array(values, dtype=np.float64, copy=True),
                index=pd.Index(ids.copy(), name=_HOUSEHOLD_ID),
                name=name,
                dtype="float64",
            )
            for name, values in (
                (PROBABILITY_COLUMN, result.probability),
                (FIRST_PURCHASE_SHARE_COLUMN, result.first_purchase_share),
            )
        }
        if unavailable is not None:
            result.report["parameters"]["charge_schedule_unavailable"] = unavailable
        checks = result.report["checks"]
        return KernelResult(
            columns=columns,
            artifacts={"report": canonical_json(result.report)},
            receipt={
                "method": METHOD_VERSION,
                "checks": {name: check["status"] for name, check in checks.items()},
                "report_only": True,
            },
        )


def register_uk_purchase_probability_kernel(
    registry: KernelRegistry,
    *,
    facts: Callable[[], PurchaserFacts] | None = None,
    charge_schedule: Callable[[int], MainHomeChargeSchedule] | None = None,
) -> None:
    registry.register(UKPurchaseProbabilityKernel(facts, charge_schedule))
