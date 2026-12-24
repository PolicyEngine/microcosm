"""UK ETB services and NHS allocation stage."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.donor_aging import DonorAgingPlan
from microcosm.build.gates import FitWeightRecord
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import (
    integer_record_keys,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime.bus_support_pricing import (
    PRICE_BUS_SUPPORT_KIND,
    bus_support_pricing_operation,
    price_bus_support,
)
from microcosm.build.uk_runtime.donor_aging import (
    age_uk_donor,
    declared_plan_name,
    donor_aging_columns_view,
    resolve_uk_donor_aging_plan,
)
from microcosm.build.uk_runtime.etb_vat import UK_ETB_FAMILY_ROLE_COUNTS
from microcosm.build.uk_runtime.frs_spine import read_pinned_tab
from microcosm.build.uk_runtime.geographic_clones import geographic_clone_count
from microcosm.build.uk_runtime.household_income import (
    UK_HBAI_NET_INCOME_PREDICTOR,
    UK_HBAI_NET_INCOME_VARIABLE,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_mass_conservation_receipt,
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.qrf_gates import (
    UK_DEFAULT_GATE_CALIBRATION,
    UK_GATE_OUTCOMES_EVIDENCE,
    declared_gate_calibration,
    gate_outcomes,
)
from microcosm.build.uk_runtime.support_clip import (
    UKSupportClipReceipt,
    UKSupportClipResult,
    support_clip_to_donor_with_receipt,
)
from microcosm.build.uk_runtime.uc_relationships import household_family_role_counts
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.rules import assert_rules_engine_country

ETB_SERVICES_WEEKS_IN_YEAR = 52
#: ``donor.attrs`` key of the donor aging receipt.
UK_ETB_SERVICES_DONOR_AGING_RECEIPT = "donor_aging"
UK_ETB_SERVICES_PREDICTORS = (
    "is_adult",
    "is_child",
    "is_SP_age",
    "count_primary_education",
    "count_secondary_education",
    "count_further_education",
    "dla",
    "pip",
    "hbai_household_net_income",
)
# The education counts are not engine variables: the incumbent derives them
# from person current_education (etb.py:180-186), and the adult and child
# counts are the household's FRS family roles (``UK_ETB_FAMILY_ROLE_COUNTS``).
# Only these materialize.
UK_ETB_SERVICES_ENGINE_VARIABLES = (
    "is_SP_age",
    "dla",
    "pip",
    UK_HBAI_NET_INCOME_VARIABLE,
    "current_education",
)
#: Predictors read from an engine variable of another name: the HBAI net income
#: is read before the reset to zero (policyengine-uk 2.132.4), since the
#: donor's ``disinc`` is not reset.
_ETB_SERVICES_PREDICTOR_VARIABLES = {
    UK_HBAI_NET_INCOME_PREDICTOR: UK_HBAI_NET_INCOME_VARIABLE,
}
UK_ETB_SERVICES_EDUCATION_COUNTS = {
    "count_primary_education": ("PRIMARY",),
    "count_secondary_education": ("LOWER_SECONDARY",),
    "count_further_education": ("UPPER_SECONDARY", "TERTIARY"),
}
UK_ETB_SERVICES_HOUSEHOLD_OUTPUT_COLUMNS = (
    "dfe_education_spending",
    "rail_subsidy_spending",
    "bus_subsidy_spending",
    "rail_usage",
)
UK_NHS_OUTPUT_COLUMNS = (
    "a_and_e_visits",
    "admitted_patient_visits",
    "outpatient_visits",
    "nhs_a_and_e_spending",
    "nhs_admitted_patient_spending",
    "nhs_outpatient_spending",
)
UK_ETB_SERVICES_OUTPUT_COLUMNS = (
    *UK_ETB_SERVICES_HOUSEHOLD_OUTPUT_COLUMNS,
    *UK_NHS_OUTPUT_COLUMNS,
)
#: The NHS budget anchor is published as one total; this stage carries the
#: spend split across the three points of delivery it imputes. Summing them is
#: the translation from the published concept to ours — declared beside the
#: columns so it cannot drift from what the stage actually produces.
UK_NHS_SPENDING_COMPONENT_COLUMNS = (
    "nhs_a_and_e_spending",
    "nhs_admitted_patient_spending",
    "nhs_outpatient_spending",
)
UK_ETB_SERVICES_NONNEGATIVE_OUTPUT_COLUMNS = UK_ETB_SERVICES_OUTPUT_COLUMNS
UK_ETB_SERVICES_FIT_NAME = "uk_etb_2024_services"
UK_ETB_SERVICES_STAGE_NAME = "etb_services"
#: Vendored Chronicle resources the declared donor uprating may read (the vendor
#: register lists this module as their consumer).
UK_ETB_SERVICES_VENDORED_RESOURCES = (
    "orr_rail_facts.json",
    "dft_bus_value_anchors.json",
    "devolved_bus_finance.json",
    "dft_bus_journeys.json",
)


@dataclass
class UKETBServicesResult:
    """Transformed frame and donor-support clip receipt."""

    frame: Frame
    support_clip: UKSupportClipReceipt
    nhs_cells: dict[str, object] = field(default_factory=dict)
    donor_aging: dict[str, object] | None = None
    bus_support_pricing: dict[str, object] | None = None
    gate_outcomes: dict[str, str] = field(default_factory=dict)

    def evidence(self) -> dict[str, object]:
        evidence: dict[str, object] = {
            "stage": UK_ETB_SERVICES_STAGE_NAME,
            "support_clip": self.support_clip.evidence(),
            "nhs_cells": dict(self.nhs_cells),
        }
        if self.donor_aging is not None:
            evidence["donor_aging"] = dict(self.donor_aging)
        if self.bus_support_pricing is not None:
            evidence["bus_support_pricing"] = dict(self.bus_support_pricing)
        if self.gate_outcomes:
            evidence[UK_GATE_OUTCOMES_EVIDENCE] = dict(self.gate_outcomes)
        return evidence


#: The household-mass receipt this stage records (the manifest's
#: ``record_mass_conservation_receipt`` operation repeats it): the terminal
#: family gate requires exactly this reason on a valid mass-conserving record.
UK_ETB_SERVICES_MASS_CONSERVATION_REASON = "ETB public-services imputation on the source spine: household weights pass through unchanged and total household mass is conserved."


@dataclass
class UKETBServicesStageTransform:
    stage: SourceStageSpec
    engine: object
    etb_tab_path: str | Path | None = None
    donor: pd.DataFrame | None = None
    nhs_table: pd.DataFrame | None = None
    last_fit_weight_records: tuple[FitWeightRecord, ...] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    last_result: UKETBServicesResult | None = field(default=None, init=False)

    @property
    def fit_weight_records(self) -> tuple[FitWeightRecord, ...]:
        return (
            () if self.last_fit_weight_records is None else self.last_fit_weight_records
        )

    @fragmentation_warnings_silenced()
    def __call__(self, frame: Frame) -> Frame:
        assert_rules_engine_country(self.engine, "uk")
        config = etb_services_configuration(self.stage)
        raw = (
            self.donor
            if self.donor is not None
            else read_pinned_tab(
                _require_path(self.etb_tab_path), self.stage.artifacts[0]
            )
        )
        aging = etb_donor_aging_plan(self.stage)
        donor = clean_etb_services_table(
            raw,
            year=config["year"],
            weeks_in_year=config["weeks_in_year"],
            aging=aging,
        )
        predictors = recipient_predictors(frame, self.engine)
        outcomes: dict[str, str] = {}
        draws, records = impute_etb_services(
            donor,
            predictors,
            seed=_qrf_seed(self.stage),
            record_ids=frame.table("household")["household_id"].to_numpy(),
            gate_calibration=declared_gate_calibration(
                self.stage, "fit_weighted_qrf_chain"
            ),
            outcomes=outcomes,
        )
        clip_result = support_clip_to_donor(
            draws,
            donor,
            exempt=support_clip_exempt(self.stage),
            clone_count=geographic_clone_count(
                frame.table("household"), stage=UK_ETB_SERVICES_STAGE_NAME
            ),
        )
        draws = clip_result.clipped
        household = copy_for_pandas_writes(frame.table("household"))
        draws, pricing_receipt = etb_bus_support_pricing(
            self.stage,
            draws,
            frame=frame,
            household=household,
            weights=frame.weights_for("household").values,
        )
        draws["rail_usage"] = draws["rail_subsidy_spending"] / config["rail_fare_index"]
        for column in UK_ETB_SERVICES_HOUSEHOLD_OUTPUT_COLUMNS:
            household[column] = draws[column].to_numpy()
        person = copy_for_pandas_writes(frame.table("person"))
        nhs, nhs_cells = allocate_nhs_by_age_gender(
            person,
            household_weights=frame.weights_for("household").values,
            household=household,
            nhs_table=self.nhs_table,
            nhs_budget=config["nhs_budget"],
            with_receipt=True,
        )
        for column in UK_NHS_OUTPUT_COLUMNS:
            person[column] = nhs[column].to_numpy()
        result = uk_national_frame(
            person=person,
            benunit=frame.table("benunit"),
            household=household,
            time_period=uk_time_period(frame),
            weight_kind=uk_household_weight_kind(frame),
            household_weights=frame.weights_for("household").values,
            mass_log=(
                *frame.mass_log,
                uk_household_mass_conservation_receipt(
                    frame, UK_ETB_SERVICES_MASS_CONSERVATION_REASON
                ),
            ),
        )
        validate_uk_national_frame(result)
        self.last_fit_weight_records = records
        self.last_result = UKETBServicesResult(
            frame=result,
            support_clip=clip_result.receipt,
            nhs_cells=nhs_cells,
            donor_aging=donor.attrs.get(UK_ETB_SERVICES_DONOR_AGING_RECEIPT),
            bus_support_pricing=pricing_receipt,
            gate_outcomes=outcomes,
        )
        return result

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return UK_ETB_SERVICES_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": self.last_result.evidence()}


def etb_donor_aging_plan(stage: SourceStageSpec) -> DonorAgingPlan | None:
    """The stage's declared donor aging plan, resolved (none if undeclared)."""

    parameters = donor_aging_columns_view(stage)
    if parameters is None:
        return None
    declared = {
        str(spec.get("resource"))
        for spec in parameters["columns"].values()
        if spec.get("resource")
    }
    if declared - set(UK_ETB_SERVICES_VENDORED_RESOURCES):
        raise ValueError(
            "etb_services donor aging may only read "
            f"{sorted(UK_ETB_SERVICES_VENDORED_RESOURCES)}; declared {sorted(declared)}."
        )
    return resolve_uk_donor_aging_plan(str(declared_plan_name(stage)))


def clean_etb_services_table(
    raw: pd.DataFrame,
    *,
    year: int | str | None = None,
    weeks_in_year: int = ETB_SERVICES_WEEKS_IN_YEAR,
    aging: DonorAgingPlan | None = None,
) -> pd.DataFrame:
    """Return the ETB services donor, aged by ``aging`` when it is given.

    ``aging`` must declare every column but the weight; its receipt is under
    ``attrs[UK_ETB_SERVICES_DONOR_AGING_RECEIPT]``.
    """
    data = raw.replace(r"^\s*$", np.nan, regex=True).copy()
    if "year" not in data:
        raise ValueError("ETB services donor is missing 'year'.")
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    selected_year = data["year"].max() if year in (None, "max") else year
    if not np.isfinite(selected_year):
        raise ValueError("ETB services donor has no finite year to select.")
    data = data[data["year"] == int(selected_year)].copy()
    required = [
        "adults",
        "childs",
        "disinc",
        "educ",
        "rail",
        "bussub",
        "hhold_adj_weight",
        "noretd",
        "primed",
        "secoed",
        "furted",
        "disliv",
        "pips",
    ]
    missing = [column for column in required if column not in data]
    if missing:
        raise ValueError(
            f"ETB services donor is missing required column(s): {missing}."
        )
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=required)
    train = pd.DataFrame()
    train["is_adult"] = data["adults"]
    train["is_child"] = data["childs"]
    train["hbai_household_net_income"] = data["disinc"] * weeks_in_year
    train["is_SP_age"] = data["noretd"]
    train["count_primary_education"] = data["primed"]
    train["count_secondary_education"] = data["secoed"]
    train["count_further_education"] = data["furted"]
    train["dla"] = data["disliv"]
    train["pip"] = data["pips"]
    train["weight"] = data["hhold_adj_weight"]
    train["dfe_education_spending"] = data["educ"] * weeks_in_year
    train["rail_subsidy_spending"] = data["rail"] * weeks_in_year
    train["bus_subsidy_spending"] = data["bussub"] * weeks_in_year
    if aging is not None:
        train, receipt = age_uk_donor(
            train,
            plan=aging,
            weights=train["weight"].to_numpy(dtype=float),
            columns=[column for column in train.columns if column != "weight"],
        )
        train.attrs[UK_ETB_SERVICES_DONOR_AGING_RECEIPT] = receipt
    return train


def load_etb_services_anchors() -> dict:
    return json.loads(
        files("microcosm.build.uk")
        .joinpath("etb_services_anchors.json")
        .read_text(encoding="utf-8")
    )


def etb_services_configuration(stage: SourceStageSpec | None = None) -> dict:
    """Load service anchors and derive settings from the committed manifest."""

    anchors = load_etb_services_anchors()
    denominator_key = rail_fare_index_denominator_key(stage)
    config = {
        "year": "max",
        "weeks_in_year": ETB_SERVICES_WEEKS_IN_YEAR,
        "rail_fare_index": float(anchors[denominator_key]["value"]),
        "rail_fare_index_key": denominator_key,
        "nhs_budget": float(anchors["nhs_budget_2025_26"]["value"]),
    }
    if stage is not None:
        derive = next(
            operation for operation in stage.operations if operation.kind == "derive"
        )
        if "year" in derive.parameters:
            config["year"] = derive.parameters["year"]
        if "annualization_weeks" in derive.parameters:
            config["weeks_in_year"] = int(derive.parameters["annualization_weeks"])
        if config["year"] != "max":
            raise ValueError("ETB services must select the manifest's maximum year.")
    return config


def rail_fare_index_denominator_key(stage: SourceStageSpec | None = None) -> str:
    """The anchor key the declared ``compute_ratio`` divides rail support by.

    The declaration is authoritative; when no stage is given the committed
    UK manifest's ``etb_services`` stage is read, so tools and receipts that
    recompute ``rail_usage`` use the same denominator as the build.
    """

    if stage is None:
        from microcosm.build.country_spec import load_country_spec

        spec = load_country_spec("uk")
        assert spec.sources is not None
        stage = spec.sources.stage_map()[UK_ETB_SERVICES_STAGE_NAME]
    for operation in stage.operations:
        if operation.kind == "compute_ratio" and (
            operation.parameters.get("output") == "rail_usage"
        ):
            key = operation.parameters.get("denominator_key")
            if isinstance(key, str) and key:
                return key
    raise ValueError(
        "etb_services declares no compute_ratio for rail_usage with a denominator_key."
    )


def household_grain_services_predictors(person_level: pd.DataFrame) -> pd.DataFrame:
    grouped = person_level.groupby("household_id", sort=False).sum(numeric_only=True)
    return grouped.loc[:, list(UK_ETB_SERVICES_PREDICTORS)]


def recipient_predictors(frame: Frame, engine: object) -> pd.DataFrame:
    """Materialize ETB services recipient predictors at household grain.

    The three education counts derive from person current_education (the
    incumbent's construction, etb.py:180-186) — they are not engine
    variables. Everything else materializes at its native entity and
    aggregates to household by person_household_id.
    """

    materialized = engine.materialize(
        frame, UK_ETB_SERVICES_ENGINE_VARIABLES, uk_time_period(frame)
    )
    household = frame.table("household")
    person = frame.table("person")
    group_keys = person["person_household_id"].to_numpy()
    household_ids = household["household_id"]

    def person_sum(values: np.ndarray) -> np.ndarray:
        summed = pd.Series(values.astype(float)).groupby(group_keys).sum()
        return summed.reindex(household_ids).fillna(0.0).to_numpy()

    result = pd.DataFrame(index=household.index)
    education = np.asarray(materialized["current_education"]).astype(str)
    adults, children = household_family_role_counts(person, household)
    for predictor in UK_ETB_SERVICES_PREDICTORS:
        if predictor in UK_ETB_FAMILY_ROLE_COUNTS:
            result[predictor] = adults if predictor == "is_adult" else children
            continue
        if predictor in UK_ETB_SERVICES_EDUCATION_COUNTS:
            labels = UK_ETB_SERVICES_EDUCATION_COUNTS[predictor]
            result[predictor] = person_sum(np.isin(education, labels))
            continue
        variable = _ETB_SERVICES_PREDICTOR_VARIABLES.get(predictor, predictor)
        values = np.asarray(materialized[variable])
        entity = str(engine.variable_metadata(variable).entity)
        if entity == "household":
            result[predictor] = values
        elif entity == "person":
            result[predictor] = person_sum(values)
        else:
            raise ValueError(f"unsupported ETB services predictor entity {entity!r}.")
    return result


def impute_etb_services(
    donor: pd.DataFrame,
    recipient: pd.DataFrame,
    *,
    seed: int,
    record_ids: Sequence[object] | np.ndarray,
    n_estimators: int = 100,
    gate_calibration: str = UK_DEFAULT_GATE_CALIBRATION,
    outcomes: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, tuple[FitWeightRecord, ...]]:
    """Chain-draw the ETB services targets from household-keyed uniforms.

    Each draw reads uniforms keyed on the household's own id (``record_ids``,
    in recipient row order) and the target, so a household's draws move only
    when its own predictors do, whatever happens to the other recipients.
    ``gate_calibration`` is the chain's declared
    :class:`~microcosm.fit.GateCalibration`; when it is not the in-sample
    gate, ``outcomes`` (if given) is filled with each target's gate outcome.
    """

    from microcosm.fit import RegimeGatedQRF

    targets = UK_ETB_SERVICES_HOUSEHOLD_OUTPUT_COLUMNS[:3]
    ids = integer_record_keys(record_ids, label="ETB record_ids")
    if ids.shape != (len(recipient),) or pd.Series(ids).duplicated().any():
        raise ValueError(
            "ETB record_ids must name every recipient once, in recipient row order."
        )
    model = RegimeGatedQRF(
        n_estimators=n_estimators, seed=seed, gate_calibration=gate_calibration
    )
    state = model.start_chain(
        donor,
        list(UK_ETB_SERVICES_PREDICTORS),
        list(targets),
        weights="weight",
    )
    raw = pd.DataFrame(index=recipient.index)
    records: list[FitWeightRecord] = []
    for target in targets:
        salt = f"{UK_ETB_SERVICES_FIT_NAME}:{target}"
        result = model.fit_draw_next(
            donor,
            recipient.loc[:, list(UK_ETB_SERVICES_PREDICTORS)],
            raw,
            state=state,
            weights="weight",
            quantiles=stable_identity_uniforms(ids, seed=seed, salt=salt),
            sign_uniforms=stable_identity_uniforms(ids, seed=seed, salt=f"{salt}:sign"),
        )
        raw[target] = result.raw_draw
        records.append(
            FitWeightRecord(f"{UK_ETB_SERVICES_FIT_NAME}:{target}", result.weight_kind)
        )
        if outcomes is not None and gate_calibration != UK_DEFAULT_GATE_CALIBRATION:
            outcomes.update(gate_outcomes(UK_ETB_SERVICES_FIT_NAME, result.fitted))
        state = result.state
    return raw, tuple(records)


def support_clip_to_donor(
    draws: pd.DataFrame,
    donor: pd.DataFrame,
    *,
    exempt: set[str] | None = None,
    clone_count: int = 1,
) -> UKSupportClipResult:
    return support_clip_to_donor_with_receipt(
        draws,
        donor,
        columns=UK_ETB_SERVICES_HOUSEHOLD_OUTPUT_COLUMNS[:3],
        stage=UK_ETB_SERVICES_STAGE_NAME,
        exempt=exempt,
        clone_count=clone_count,
    )


def support_clip_exempt(stage: SourceStageSpec) -> set[str]:
    """Columns the declared ``support_clip`` exempts (none since microcosm#930)."""

    for operation in stage.operations:
        if operation.kind == "support_clip":
            declared = operation.parameters.get("exempt")
            if declared:
                return {str(column) for column in declared}
    return set()


def etb_bus_support_pricing(
    stage: SourceStageSpec,
    draws: pd.DataFrame,
    *,
    frame: Frame,
    household: pd.DataFrame,
    weights: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, object] | None]:
    """Price bus support from the frame's journeys where declared (microcosm#930).

    The chain's clipped raw draw stands in the declared ``raw_draw_regions``
    (Wales, Northern Ireland); every other household's ``bus_subsidy_spending``
    is the published support per boarding times its persons' boardings. The
    chain drew the column last, so nothing downstream conditioned on it.
    """

    parameters = bus_support_pricing_operation(stage)
    if parameters is None:
        return draws, None
    column = str(parameters["support_column"])
    if column not in draws:
        raise KeyError(
            f"{PRICE_BUS_SUPPORT_KIND} names {column!r}, not a drawn column."
        )
    values, _priced, receipt = price_bus_support(
        parameters,
        person=frame.table("person"),
        household=household,
        household_weights=np.asarray(weights, dtype=float),
        raw_support=draws[column].to_numpy(dtype=float),
        allowed_resources=UK_ETB_SERVICES_VENDORED_RESOURCES,
    )
    priced = draws.copy()
    priced[column] = values
    return priced, receipt


#: The declared pricing sets bus support from journeys; the committed support
#: bounds leave the column alone (the clip still bounds the raw draw first).
UK_ETB_SERVICES_PRICED_COLUMNS = frozenset({"bus_subsidy_spending"})


def donor_realized_ranges(donor: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Donor support per clipped column; the priced column carries no bounds."""

    ranges = {}
    for column in UK_ETB_SERVICES_HOUSEHOLD_OUTPUT_COLUMNS[:3]:
        if column in UK_ETB_SERVICES_PRICED_COLUMNS:
            continue
        values = donor[column]
        finite = values[np.isfinite(values)]
        if not finite.empty:
            ranges[column] = (float(finite.min()), float(finite.max()))
    return ranges


def parse_nhs_age_bounds(age_group: str) -> tuple[int, int]:
    if age_group == "0 years":
        return 0, 1
    if age_group == "95 years or older":
        return 95, 120
    # Banded labels read "01-04 years": strip the unit suffix before
    # splitting (the incumbent slices the first five characters).
    stripped = age_group.removesuffix(" years").strip()
    if "-" in stripped:
        lo, hi = stripped.split("-", maxsplit=1)
        return int(lo.strip()), int(hi.strip()) + 1
    raise ValueError(f"unsupported NHS age group {age_group!r}")


def build_nhs_cell_table(
    raw: pd.DataFrame,
    person: pd.DataFrame,
    household: pd.DataFrame,
    *,
    nhs_budget: float | None = None,
) -> pd.DataFrame:
    if nhs_budget is None:
        nhs_budget = float(load_etb_services_anchors()["nhs_budget_2025_26"]["value"])
    nhs = raw.copy()
    bounds = nhs["Age group"].map(parse_nhs_age_bounds)
    nhs["Lower age"] = [lo for lo, _ in bounds]
    nhs["Upper age"] = [hi for _, hi in bounds]
    nhs["Gender"] = nhs["Gender"].str.upper()
    pivot = nhs.pivot_table(
        index=["Lower age", "Upper age", "Gender", "Service"],
        columns="Metric",
        values="Total",
        aggfunc="sum",
    ).reset_index()
    counts = _weighted_person_counts(person, household)
    pivot["Total people"] = [
        counts((row["Lower age"], row["Upper age"]), row["Gender"])
        for _, row in pivot.iterrows()
    ]
    # An empty cell reaches nobody whatever its per-person value; keep the
    # count honest (0, not a 1.0 placeholder) so nhs_cell_receipt can name it,
    # and give it a zero rate rather than dividing by zero.
    people = pivot["Total people"].where(pivot["Total people"] > 0, np.nan)
    pivot["Per-person average units"] = (pivot["Activity Count"] / people).fillna(0.0)
    factor = nhs_budget / pivot["Total Cost"].sum()
    pivot["Per-person average spending"] = (
        pivot["Total Cost"] / people * factor
    ).fillna(0.0)
    return pivot


def nhs_cell_receipt(cells: pd.DataFrame) -> dict[str, object]:
    """Name the donor cells no recipient occupies and the cost they drop.

    The budget factor normalizes the donor cost table, not the realized
    allocation, so an empty (gender, age band) cell silently loses its share
    of the budget. Under the FRS 80 top-code the 85+ cells were empty by
    construction; with age_tail ahead of this stage every band should be
    occupied, and this receipt is how a thinly populated one stays visible.
    """

    total_cost = float(cells["Total Cost"].sum())
    empty = cells[cells["Total people"] <= 0]
    dropped = float(empty["Total Cost"].sum())
    grouped = empty.groupby(["Gender", "Lower age", "Upper age"], sort=True)
    return {
        "empty_cells": [
            {
                "gender": str(gender),
                "lower_age": int(lower),
                "upper_age": int(upper),
                "services": sorted(str(service) for service in rows["Service"]),
            }
            for (gender, lower, upper), rows in grouped
        ],
        "empty_cell_count": int(len(empty)),
        "unallocated_cost_share": (dropped / total_cost) if total_cost > 0 else 0.0,
    }


def allocate_nhs_by_age_gender(
    person: pd.DataFrame,
    *,
    household_weights: np.ndarray,
    household: pd.DataFrame,
    nhs_table: pd.DataFrame | None,
    nhs_budget: float | None = None,
    with_receipt: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, object]]:
    if nhs_table is None:
        path = (
            Path(__file__).resolve().parents[1]
            / "uk/nhs_consumption_by_age_gender.json"
        )
        nhs_table = pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["rows"])
    # The frame keeps weights in the typed vector, not as a table column —
    # thread the caller-supplied weights onto the household table the
    # weighted person counts read.
    household = household.assign(
        household_weight=np.asarray(household_weights, dtype=float)
    )
    cells = build_nhs_cell_table(nhs_table, person, household, nhs_budget=nhs_budget)
    output = pd.DataFrame(0.0, index=person.index, columns=UK_NHS_OUTPUT_COLUMNS)
    service_to_columns = {
        "A&E": ("a_and_e_visits", "nhs_a_and_e_spending"),
        "AE": ("a_and_e_visits", "nhs_a_and_e_spending"),
        "Admitted Patient": (
            "admitted_patient_visits",
            "nhs_admitted_patient_spending",
        ),
        "APC": (
            "admitted_patient_visits",
            "nhs_admitted_patient_spending",
        ),
        "Outpatient": ("outpatient_visits", "nhs_outpatient_spending"),
        "OP": ("outpatient_visits", "nhs_outpatient_spending"),
    }
    ages = pd.to_numeric(person["age"], errors="coerce").fillna(0)
    genders = person["gender"].map(_enum_name).str.upper()
    for _, row in cells.iterrows():
        visit_col, spending_col = service_to_columns[row["Service"]]
        mask = (
            (ages >= row["Lower age"])
            & (ages < row["Upper age"])
            & (genders == row["Gender"])
        )
        output.loc[mask, visit_col] = row["Per-person average units"]
        output.loc[mask, spending_col] = row["Per-person average spending"]
    if with_receipt:
        return output, nhs_cell_receipt(cells)
    return output


def _weighted_person_counts(person: pd.DataFrame, household: pd.DataFrame):
    weight_by_household = household.set_index("household_id")["household_weight"]
    person_weights = person["person_household_id"].map(weight_by_household).fillna(0.0)
    ages = pd.to_numeric(person["age"], errors="coerce").fillna(0)
    genders = person["gender"].map(_enum_name).str.upper()

    def count(age_bounds: tuple[int, int], gender: str) -> float:
        lo, hi = age_bounds
        mask = (ages >= lo) & (ages < hi) & (genders == gender)
        return float(person_weights[mask].sum())

    return count


def _qrf_seed(stage: SourceStageSpec) -> int:
    for operation in stage.operations:
        if operation.kind == "fit_weighted_qrf_chain":
            return int(operation.parameters.get("seed", 0))
    return 0


def _require_path(path: str | Path | None) -> Path:
    if path is None:
        raise ValueError("ETB services stage requires a caller-supplied ETB tab path.")
    return Path(path).expanduser().resolve()


def _enum_name(value: object) -> str:
    name = getattr(value, "name", None)
    return str(name if name is not None else value)
