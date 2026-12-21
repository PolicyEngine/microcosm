"""The main-home purchase report of the dense UK build (microcosm#1521,
workstream 6).

The property purchases spine stage gives each owner household a yearly
purchase probability for its main home and a first purchase share, fitted to
HMRC's Stamp Tax tables at the spine's weights, and draws the two purchase
flags from them (:mod:`~microcosm.build.uk_runtime.purchase_probability`).
The weight solve then moves the weights, so the purchases the solved frame
expects drift from HMRC's. After the solve and before the release boundary,
this leaf measures that drift: it reads the solved household table and each
household's reference person and calls
:func:`~microcosm.build.uk_runtime.purchase_probability.main_residence_purchase_report`
at the solved weights. It holds no rule of its own.

The leaf writes one artifact, the report, and no column. It changes no
weight, and it is no ancestor of the calibrated gates: a change to it reruns
the leaf and reuses the solve. Nothing in the report blocks the build or its
publication (``report_only``).

The report compares, in England and Northern Ireland:

* the expected purchases (weight × probability) with HMRC's main-home
  purchases by price band, held to the stated drift threshold, and by age
  band and by region within a price band, measured only;
* the expected main-home SDLT with HMRC's receipts, by price band and by
  region. Each home is charged at the rules engine's own main-home schedule
  for the facts' year, which the kernel reads from the installed engine
  (:mod:`~microcosm.build.uk_runtime.sdlt_main_home_charges`) and the report
  records;
* the purchases and the SDLT of the drawn flag with the expected ones.

It also measures what the first purchase share decides in the price bands at
or below the claim window, where HMRC's claims do not observe it: the
expected main-home SDLT there at the calibration year's schedule (the year
the weight solve's SDLT target is charged at), with the fitted share, with no
first purchase and with first purchases only.

The node binds the engine's identity, so another engine re-keys the leaf. A
graph composed without an engine identity, and a run whose engine gives no
schedule, record the receipts checks as not evaluated: a missing schedule
never fails the leaf after the solve.

The dense line composes the leaf on its population, which must carry every
column the leaf reads. A population without one of them is refused when the
graph is composed, unless the request allows a build without the leaves that
read the home (``--allow-no-household-land``, which the test stand-ins
pass): the build then has no report, and its request records the leave.
Everything else the leaf can refuse from its inputs alone it refuses at the
same point, before any node runs: a reference person flag that is not
boolean, and HMRC facts that leave a price band without purchases. The
national line does not compose the leaf.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace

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
    PROBABILITY_COLUMN,
    PurchaseCheckThresholds,
    PurchaseColumns,
    PurchaserFacts,
    load_purchaser_facts,
    main_residence_purchase_report,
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
    "UKPurchaseReportKernel",
    "add_uk_purchase_report_leaf",
    "household_purchase_report",
    "packaged_purchaser_facts",
    "purchase_report_input_columns",
    "register_uk_purchase_report_kernel",
    "uk_purchase_report_applies",
]

NODE_ID = "uk.full.main_residence_purchase_report"
KERNEL_REF = "uk.full-main-residence-purchase-report@1"
REPORT_TYPE = ArtifactType("microcosm.uk.main-residence-purchase-report", 1)
#: What the report's ``weights`` field reads on the dense line.
SOLVED_WEIGHTS = "solved household weights"

_HOUSEHOLD = "household"
_PERSON = "person"
_HOUSEHOLD_ID = UK_NATIONAL_SCHEMA.entity_id_column(_HOUSEHOLD)
_PERSON_HOUSEHOLD = UK_NATIONAL_SCHEMA.membership_column(_HOUSEHOLD)
_BOOL_TOKENS = frozenset({"bool", "boolean"})


@functools.cache
def packaged_purchaser_facts() -> PurchaserFacts:
    """The packaged HMRC facts, loaded once per process."""

    return load_purchaser_facts()


def purchase_report_input_columns(
    columns: PurchaseColumns = DEFAULT_COLUMNS,
) -> dict[str, tuple[str, ...]]:
    """The columns the leaf needs, by entity, beside the entity ids: the
    household's region, tenure, home value and source household, the two
    rates and the two flags the property purchases stage wrote, and each
    person's age and reference person flag."""

    return {
        _HOUSEHOLD: tuple(
            sorted(
                {
                    columns.region,
                    columns.tenure,
                    columns.value,
                    SOURCE_HOUSEHOLD_ID_COLUMN,
                    PROBABILITY_COLUMN,
                    FIRST_PURCHASE_SHARE_COLUMN,
                    columns.purchased,
                    columns.first_home,
                }
            )
        ),
        _PERSON: tuple(sorted({columns.age, columns.reference_person})),
    }


def _missing_inputs(
    columns: Mapping[tuple[str, str], str], purchase_columns: PurchaseColumns
) -> list[str]:
    return [
        f"{entity}.{name}"
        for entity, names in purchase_report_input_columns(purchase_columns).items()
        for name in names
        if (entity, name) not in columns
    ]


def uk_purchase_report_applies(
    columns: Mapping[tuple[str, str], str],
    purchase_columns: PurchaseColumns = DEFAULT_COLUMNS,
) -> bool:
    """Whether a population carries every column the leaf reads. A spine
    with no WAS stage has no home value, and one with no property purchases
    stage has no purchase rate."""

    return not _missing_inputs(columns, purchase_columns)


def _facts_param(facts: PurchaserFacts) -> tuple[str, ...]:
    """The facts' resource digests as a node parameter."""

    if not facts.digests:
        raise ValueError(
            "The HMRC facts carry no digest, so the main-home purchase "
            "report's node cannot bind them."
        )
    return tuple(f"{name}:{digest}" for name, digest in sorted(facts.digests.items()))


def add_uk_purchase_report_leaf(
    graph: Graph,
    *,
    population: str,
    columns: Mapping[tuple[str, str], str] | None = None,
    facts: PurchaserFacts | None = None,
    engine_identity: str | None = None,
    calibration_year: int | None = None,
    thresholds: PurchaseCheckThresholds = CHECK_THRESHOLDS,
    required: bool = True,
) -> Graph:
    """Append the leaf to ``population``.

    A population without a column the leaf reads is refused, so that a dense
    build cannot lose the report unnoticed. Only ``required=False`` (the
    dense line's ``--allow-no-household-land``) returns ``graph`` unchanged
    for it.

    The static refusals run here, before any node runs: the columns the leaf
    reads, the reference person flag's type and the facts (each price band
    must keep purchases once the additional dwellings are taken out). The
    node's parameters bind the facts' digests, every declared constant, the
    thresholds and ``engine_identity``, the engine whose main-home schedule
    the receipts checks charge at (None for no such checks), so a change to
    any of them re-keys the leaf and no node of the solve. With
    ``calibration_year``, the year the weight solve's SDLT target is charged
    at, the report also charges the price bands at or below the claim window
    at that year's schedule.
    """

    if calibration_year is not None and type(calibration_year) is not int:
        raise ValueError(
            "The main-home purchase report's calibration year must be a year."
        )
    if columns is None:
        columns = population_columns(graph, population)
    missing = _missing_inputs(columns, DEFAULT_COLUMNS)
    if missing:
        if not required:
            return graph
        raise ValueError(
            f"Population {population!r} lacks {missing}, which the main-home "
            "purchase report reads (microcosm#1521). A dense request builds "
            "without the report only with --allow-no-household-land."
        )
    token = columns[(_PERSON, DEFAULT_COLUMNS.reference_person)]
    if token not in _BOOL_TOKENS:
        raise ValueError(
            f"{_PERSON}.{DEFAULT_COLUMNS.reference_person} is {token!r}; the "
            "main-home purchase report reads it as a boolean."
        )
    facts = packaged_purchaser_facts() if facts is None else facts
    facts.main_home_purchases(ADDITIONAL_DWELLINGS)
    inputs = purchase_report_input_columns(DEFAULT_COLUMNS)
    node = Node(
        id=NODE_ID,
        kernel=KERNEL_REF,
        population=population,
        inputs=(Slice(_HOUSEHOLD, inputs[_HOUSEHOLD]), Slice(_PERSON, inputs[_PERSON])),
        outputs=(),
        params={
            "facts_sha256": _facts_param(facts),
            "additional_dwellings": ADDITIONAL_DWELLINGS,
            "first_purchase_claim_window": FIRST_PURCHASE_CLAIM_WINDOW,
            "disclosure_floor": UK_DISCLOSURE_FLOOR,
            "drift_gap": thresholds.drift_gap,
            "receipts_cell_gap": thresholds.receipts_cell_gap,
            "receipts_total_gap": thresholds.receipts_total_gap,
            "engine_identity": engine_identity,
            "charges_period": None if engine_identity is None else CHARGES_PERIOD,
            "calibration_year": None if engine_identity is None else calibration_year,
        },
        artifact_outputs=(ArtifactOutput("report", REPORT_TYPE),),
        description=(
            "Report the solved frame's expected and drawn main-home purchases "
            "and SDLT against HMRC's Stamp Tax tables (microcosm#1521): "
            "report-only checks, no column."
        ),
    )
    return replace(graph, nodes=(*graph.nodes, node))


def household_purchase_report(
    households: pd.DataFrame,
    people: pd.DataFrame,
    weights,
    facts: PurchaserFacts,
    *,
    columns: PurchaseColumns = DEFAULT_COLUMNS,
    charge_schedule: MainHomeChargeSchedule | None = None,
    calibration_charge_schedule: MainHomeChargeSchedule | None = None,
    thresholds: PurchaseCheckThresholds = CHECK_THRESHOLDS,
    additional_dwellings: str = ADDITIONAL_DWELLINGS,
    claim_window: tuple[float, float] = FIRST_PURCHASE_CLAIM_WINDOW,
) -> dict[str, object]:
    """The report on one household table and its people.

    ``households`` holds the household id, the source household and the
    household columns ``columns`` names, with the two rates and the two
    flags, one row per household; ``people`` holds each person's household,
    age and reference person flag; ``weights`` are the solved household
    weights in the households' row order. The report records
    ``charge_schedule``, the schedule its receipts checks charged at, and
    ``calibration_charge_schedule``, the calibration year's.
    """

    ids = households[_HOUSEHOLD_ID].to_numpy()
    if pd.Index(ids).has_duplicates:
        raise ValueError("A household id repeats; the report reads one row for each.")
    report = main_residence_purchase_report(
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
        households[PROBABILITY_COLUMN].to_numpy(dtype=float),
        households[FIRST_PURCHASE_SHARE_COLUMN].to_numpy(dtype=float),
        columns=columns,
        additional_dwellings=additional_dwellings,
        claim_window=claim_window,
        charges=None if charge_schedule is None else charge_schedule.charges,
        calibration_charges=None
        if calibration_charge_schedule is None
        else calibration_charge_schedule.charges,
        calibration_year=None
        if calibration_charge_schedule is None
        else calibration_charge_schedule.period,
        thresholds=thresholds,
    )
    report["weights"] = SOLVED_WEIGHTS
    report["parameters"]["charge_schedule"] = (
        None if charge_schedule is None else charge_schedule.payload()
    )
    report["parameters"]["calibration_charge_schedule"] = (
        None
        if calibration_charge_schedule is None
        else calibration_charge_schedule.payload()
    )
    return report


class UKPurchaseReportKernel(KernelBase):
    """The leaf's kernel: the main-home purchase report on the solved frame."""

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
        self, params: Mapping[str, object], key: str
    ) -> tuple[MainHomeChargeSchedule | None, str | None]:
        """The engine's schedule for the node's period under ``key``, or why
        there is none. The schedule feeds report-only checks, so a failure to
        read it is recorded and never raised."""

        if params["engine_identity"] is None or params.get(key) is None:
            return None, None
        period = int(params[key])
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
        # (microcosm#931): the report and the rule it reads, the charges'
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
                "The HMRC facts differ from the ones the main-home purchase "
                "report was composed on."
            )
        table = context.tables[_HOUSEHOLD]
        households = pd.DataFrame(
            {column: table[column].copy(deep=True) for column in table.columns}
        )
        person = context.tables[_PERSON]
        people = pd.DataFrame(
            {column: person[column].copy(deep=True) for column in person.columns}
        )
        schedule, unavailable = self._schedule(params, "charges_period")
        calibration, calibration_unavailable = self._schedule(
            params, "calibration_year"
        )
        report = household_purchase_report(
            households,
            people,
            context.weights[_HOUSEHOLD].values,
            facts,
            charge_schedule=schedule,
            calibration_charge_schedule=calibration,
            thresholds=PurchaseCheckThresholds(
                drift_gap=params["drift_gap"],
                receipts_cell_gap=params["receipts_cell_gap"],
                receipts_total_gap=params["receipts_total_gap"],
            ),
            additional_dwellings=str(params["additional_dwellings"]),
            claim_window=tuple(params["first_purchase_claim_window"]),
        )
        if unavailable is not None:
            report["parameters"]["charge_schedule_unavailable"] = unavailable
        if calibration_unavailable is not None:
            report["parameters"]["calibration_charge_schedule_unavailable"] = (
                calibration_unavailable
            )
        return KernelResult(
            columns={},
            artifacts={"report": canonical_json(report)},
            receipt={
                "method": METHOD_VERSION,
                "checks": {
                    name: check["status"] for name, check in report["checks"].items()
                },
                "report_only": True,
            },
        )


def register_uk_purchase_report_kernel(
    registry: KernelRegistry,
    *,
    facts: Callable[[], PurchaserFacts] | None = None,
    charge_schedule: Callable[[int], MainHomeChargeSchedule] | None = None,
) -> None:
    registry.register(UKPurchaseReportKernel(facts, charge_schedule))
