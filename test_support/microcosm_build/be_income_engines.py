"""Run Belgium's income nodes on made-up people, with or without the rules engine.

CI installs no rules engine, so ``stand_ins`` gives three small ones: self-employed
contributions, income tax and the article 289ter credit. They hold 2025 amounts by
hand. They are test stand-ins, and nothing in the build may import them.

Each keeps the pinned rule's behaviour, the fault included. The contribution rule
charges income less costs, and never takes contributions off by itself. The tax rule
works out contributions again from its own income and costs, and takes them off once.
It never reads the contribution node's column, and never deducts the costs. It leaves
out pay, so for someone with pay only contributions, activity income and the credit
mean anything.

``run_node`` runs one declared node through its real kernel. ``supply`` runs the
nodes that make the rules' inputs, and ``run_rules`` the nodes after them.
"""

from hashlib import sha256

import numpy as np
import pandas as pd

from microcosm.build.transport.artifact_types import CALIBRATION_PREPARATION_TYPE
from microcosm.build.transport.column_kernels import CONCEPTS_ENCODE, GROUP_COLUMNS
from microcosm.build.transport.compose import TransportGraphConfig, _param
from microcosm.build.transport.entitlement import _bind_data
from microcosm.build.transport.registry import build_transport_registry
from microcosm.build.transport.target_kernels import CALIBRATION_PREPARE
from microcosm.build.transport.unit_declarations import create_unit_declaration
from microcosm.frame import ExportContract, VariableMetadata, WeightKind, Weights
from microcosm.frame.adapters.axiom import BE_SCHEMA
from microcosm.frame.rules_kernels import (
    SimulateCounterfactualKernel,
    SimulateRulesByRefKernel,
    SimulateSolveZeroKernel,
)
from microcosm.graph import ArtifactOutput, KernelContext, Node, Owned, Slice
from microcosm.graph.canonical import canonical_json
from tools import build_be_transport_graph as builder

WORK_NODES = [
    "be.work.flags",
    "be.work.rate_bands",
    "be.work.rates",
    "be.encode.work",
    "be.work.contribution_costs",
    "be.rules.worker_contributions",
    "be.rules.self_employed_contributions",
    "be.work.credit_income",
    "be.rules.low_income_credit",
    "be.work.credit_input",
    "be.rules.individual_income_tax",
    "be.work.before_corrections",
]
#: The nodes that make the rules' inputs. The rest need the rules.
SUPPLY_NODES = WORK_NODES[:4]
RULE_NODES = WORK_NODES[4:]

PROFIT = "belgium_self_employed_gross_professional_income"
STARTER = "belgium_self_employed_is_starter_main_activity"
INDEX = "belgium_self_employed_article_14_index_factor"
PROVEN = "belgium_pit_self_employment_actual_professional_expenses_are_justified"
PROVEN_COSTS = "belgium_pit_self_employment_justified_professional_expenses_excluding_social_contribution_and_purchase_costs"
STATE_TAX = "belgium_pit_self_employment_reduced_state_tax_after_autonomy_factor"
REGIONAL_TAX = "belgium_pit_self_employment_regional_additional_tax"
LOCAL_TAX = "belgium_pit_self_employment_local_additional_tax"
CREDIT_INCOMES = ACTIVITY, NET, TOTAL = list(builder.CREDIT_INCOME)[:3]
ACTIVITY_OUT, NET_OUT, TOTAL_OUT = list(builder.CREDIT_INCOME.values())[:3]
SPOUSE = "belgium_pit_article_289ter_is_assisting_spouse"
PUBLIC = "belgium_pit_article_289ter_is_covered_public_worker_without_contract"

RATES = {"first": 0.205, "second": 0.1416, "pensioner": 0.147}
#: The amounts in the law, before the index.
LAW = {
    "first_limit": 15_831.12,
    "second_limit": 23_330.06,
    "main_minimum": 3_666.15,
    "starter_minimum": 1_893.22,
    "secondary_threshold": 405.60,
    "pensioner_threshold": 811.20,
}
BRACKETS = ((0, 0.25), (16_320, 0.40), (28_800, 0.45), (49_840, 0.50))
TAX_FREE = 10_910
FEDERAL_SHARE = 0.75043


def contributions(person):
    """The pinned rule on 2025 amounts: it charges income less costs."""
    base = np.maximum(0, person[PROFIT] - person[builder.COSTS]).to_numpy(float)
    law = {name: amount * person[INDEX].to_numpy() for name, amount in LAW.items()}

    def charge(income, first=RATES["first"]):
        above = np.minimum(income, law["second_limit"]) - law["first_limit"]
        return (
            np.minimum(income, law["first_limit"]) * first
            + np.maximum(0, above) * RATES["second"]
        )

    pensioner = person[builder.PENSION_AGE] & person[builder.RECEIPT]
    return np.select(
        [
            person[builder.SECONDARY],
            pensioner,
            person[STARTER] & ~person[builder.PENSION_AGE],
        ],
        [
            np.where(base < law["secondary_threshold"], 0, charge(base)),
            np.where(
                base < law["pensioner_threshold"], 0, charge(base, RATES["pensioner"])
            ),
            charge(np.maximum(base, law["starter_minimum"])),
        ],
        charge(np.maximum(base, law["main_minimum"])),
    )


class StandIn:
    """One rules engine: its inputs, its variables and how it works them out."""

    def __init__(self, inputs, outputs, work_out):
        self.inputs, self.outputs, self.work_out = set(inputs), set(outputs), work_out
        self.calls = 0

    def entity_schema(self):
        return BE_SCHEMA

    def variables(self):
        return tuple(sorted(self.inputs))

    def variable_metadata(self, name):
        if name not in self.outputs:
            raise ValueError(f"{name} is not an output of this stand-in.")
        return VariableMetadata(
            name=name, entity="person", dtype="float", period="year"
        )

    def export_contract(self):
        return ExportContract.empty()

    def write_dataset(self, bundle, path, period):
        return None

    def materialize(self, bundle, variables, period):
        assert period == "2025"
        self.calls += 1
        person = bundle.table("person")
        if missing := sorted(self.inputs - set(person.columns)):
            raise ValueError(f"The stand-in needs {missing}.")
        found = self.work_out(person)
        return {name: np.asarray(found[name], float) for name in variables}


CONTRIBUTION_INPUTS = {
    PROFIT,
    builder.COSTS,
    INDEX,
    builder.SECONDARY,
    builder.PENSION_AGE,
    builder.RECEIPT,
    STARTER,
}


def _tax(person):
    proven = np.where(person[PROVEN], np.maximum(0, person[PROVEN_COSTS]), np.nan)
    activity = person[PROFIT] - contributions(person) - proven
    total = np.maximum(0, activity)
    limits = [limit for limit, _ in BRACKETS[1:]] + [np.inf]
    tax = sum(
        np.clip(total, lower, upper) * rate - lower * rate
        for (lower, rate), upper in zip(BRACKETS, limits, strict=True)
    )
    state = np.maximum(0, tax - TAX_FREE * BRACKETS[0][1]) * FEDERAL_SHARE
    regional = state * person[builder.REGIONAL_RATE]
    local = (state + regional) * person[builder.COMMUNAL_RATE]
    return {
        ACTIVITY_OUT: activity,
        NET_OUT: activity,
        TOTAL_OUT: total,
        STATE_TAX: state,
        REGIONAL_TAX: regional,
        LOCAL_TAX: local,
        builder.FINAL_TAX: state
        + regional
        + local
        - np.maximum(0, person[builder.CREDIT_INPUT]),
    }


def _credit(person):
    most = np.select([person[SPOUSE], person[PUBLIC]], [400, 970], 880)
    activity, net, total = (
        person[name].to_numpy(float) for name in (ACTIVITY, NET, TOTAL)
    )
    rise = np.maximum(0, activity - 6_550) / (8_740 - 6_550)
    fall = np.maximum(0, 28_420 - activity) / (28_420 - 21_860)
    by_income = most * np.minimum(1, np.minimum(rise, fall))
    share = np.where(net > 0, np.minimum(1, activity / np.where(net > 0, net, 1)), 0)
    cap = most * np.clip((28_420 - total) / (28_420 - 21_860), 0, 1)
    credit = np.minimum(by_income * np.maximum(0, share), cap)
    return {builder.CREDIT: np.where(person[builder.CREDIT_CONDITIONS], credit, 0)}


def stand_ins():
    """A fresh stand-in for each rule but the worker contributions."""
    return {
        builder.CONTRIBUTION_RULE: StandIn(
            CONTRIBUTION_INPUTS,
            {builder.SELF_EMPLOYED},
            lambda person: {builder.SELF_EMPLOYED: contributions(person)},
        ),
        builder.TAX_RULE: StandIn(
            CONTRIBUTION_INPUTS
            | {
                PROVEN,
                PROVEN_COSTS,
                builder.REGIONAL_RATE,
                builder.COMMUNAL_RATE,
                builder.CREDIT_INPUT,
            },
            {*builder.CREDIT_INCOME.values(), STATE_TAX, REGIONAL_TAX, LOCAL_TAX},
            _tax,
        ),
        builder.CREDIT_RULE: StandIn(
            {ACTIVITY, NET, TOTAL, builder.CREDIT_CONDITIONS, SPOUSE, PUBLIC},
            {builder.CREDIT},
            _credit,
        ),
    }


def real_engines(rulespec):
    """The pinned engine's adapter for each income rule, as a build prepares them."""
    bindings = builder.read(builder.RULES_BINDINGS)
    bindings["bindings"] = builder.other_bindings(bindings)
    registry = build_transport_registry(
        bindings,
        rulespec,
        unit_rule=create_unit_declaration(
            "transport.create@2", builder.read("unit_declarations")
        ),
    )
    return {name: registry.engines[ref] for name, ref in registry.engine_refs.items()}


def nodes_by_id(documents):
    return {row["id"]: row for row in documents["transport_graph.json"]["nodes"]}


def people(rows):
    """rows: age, pay, nonfarm profit, farm profit, commune, region."""
    count = len(rows)
    age, pay, nonfarm, farm, commune, region = map(list, zip(*rows, strict=True))
    ids = np.arange(1, count + 1)
    return {
        "person": pd.DataFrame(
            {
                "person_id": ids,
                "person_household_id": ids,
                "person_family_benefit_unit_id": ids,
                "age": np.array(age, "int64"),
                "employment_income": np.array(pay, float),
                "nonfarm_self_employment_income": np.array(nonfarm, float),
                "farm_self_employment_income": np.array(farm, float),
                "commune_nis": pd.array(commune, "string"),
                "region_nuts1": pd.array(region, "string"),
                "has_disability": np.zeros(count, bool),
                "parent_1_person_id": pd.array([None] * count, "Int64"),
                "parent_2_person_id": pd.array([None] * count, "Int64"),
            }
        ),
        "household": pd.DataFrame(
            {
                "household_id": ids,
                "source_household_id": pd.array(ids.astype(str), "string"),
            }
        ),
    }


_KERNELS = {
    "transport.group_columns@1": GROUP_COLUMNS,
    "calibration.prepare@1": CALIBRATION_PREPARE,
    "concepts.encode@1": CONCEPTS_ENCODE,
}
_RULES_KERNELS = {
    kernel.ref: kernel
    for kernel in (
        SimulateRulesByRefKernel,
        SimulateCounterfactualKernel,
        SimulateSolveZeroKernel,
    )
}
_IDS = {
    "person": ["person_id", "person_household_id", "person_family_benefit_unit_id"],
    "household": ["household_id"],
}


def _params(row, documents, refs):
    """The node's parameters as the composer resolves them."""
    spec = {
        "resources": {
            name.removesuffix(".json"): value for name, value in documents.items()
        }
    }
    config = TransportGraphConfig(
        engine_refs=refs, create_outputs=(Owned("person", "age", "int64"),)
    )
    params = {}
    for name, value in row["params"].items():
        if isinstance(value, dict) and "resource" in value:
            raw = canonical_json(documents[f"{value['resource']}.json"])
            value = (
                raw.decode() if value["encoding"] == "json" else sha256(raw).hexdigest()
            )
        elif row["kernel"] == "simulate.counterfactual@1" and name in (
            "components",
            "output_coefficients",
            "input_overrides",
        ):
            value = canonical_json(_bind_data(spec, config, value)).decode()
        else:
            value = _param(spec, value, refs)
        params[name] = value
    # The composer adds both when a node names its binding.
    if name := row.get("rules_binding"):
        (binding,) = (
            item
            for item in documents["axiom_rules_bindings.json"]["bindings"]
            if item["id"] == name
        )
        params |= {"engine_ref": refs[name], "period": binding["period"]}
    return params


def run_node(row, tables, documents, engines=None):
    """Run one declared node on in-memory tables and add its columns to them.

    Returns the kernel's receipt.
    """
    engines = engines or {}
    refs = {name: f"test:{name}" for name in engines}
    prepares = row["kernel"] == "calibration.prepare@1"
    node = Node(
        row["id"],
        row["kernel"],
        population=row["population"],
        params=_params(row, documents, refs),
        inputs=tuple(Slice(i["entity"], tuple(i["columns"])) for i in row["inputs"]),
        outputs=tuple(
            Owned(o["entity"], o["column"], o["dtype"]) for o in row["outputs"]
        ),
        artifact_outputs=(ArtifactOutput("preparation", CALIBRATION_PREPARATION_TYPE),)
        if prepares
        else (),
    )
    runs_rules = row["kernel"] in _RULES_KERNELS
    kernel = (
        _RULES_KERNELS[row["kernel"]]({refs[name]: engines[name] for name in engines})
        if runs_rules
        else _KERNELS[row["kernel"]]
    )
    count = len(tables["household"])
    result = kernel.run(
        KernelContext(
            node=node,
            tables={
                item["entity"]: tables[item["entity"]][
                    [*_IDS[item["entity"]], *item["columns"]]
                ].copy()
                for item in row["inputs"]
            },
            weights={"household": Weights(np.ones(count), WeightKind.DESIGN)}
            if runs_rules
            else {},
            strata=pd.Series(["s"] * len(tables["person"]), name="stratum")
            if runs_rules
            else pd.Series([], dtype=object),
            params=node.params,
            rng=np.random.default_rng(0),
            sources={},
            artifacts={},
        )
    )
    declared = {(o["entity"], o["column"]): o["dtype"] for o in row["outputs"]}
    assert set(result.columns) == set(declared)
    made = {}
    for (entity, name), values in result.columns.items():
        assert str(values.dtype) == declared[entity, name], name
        made.setdefault(entity, {})[name] = np.asarray(values)
    for entity, columns in made.items():
        assert not columns.keys() & set(tables[entity])
        tables[entity] = pd.concat([tables[entity], pd.DataFrame(columns)], axis=1)
    return result.receipt


def supply(rows, documents, receipt="all_past_pension_age", state=builder.SELF_OFF):
    """The first four work nodes on in-memory people.

    ``state`` is that of the self-employment step in these documents.
    """
    tables = people(rows)
    nodes = nodes_by_id(documents)
    for row in (
        builder.work_flags_node(2025, receipt, state=state),
        *(nodes[name] for name in SUPPLY_NODES[1:]),
    ):
        run_node(row, tables, documents)
    return tables


def run_rules(tables, documents, engines):
    """The solver, the rules and the counterfactuals, in the graph's order.

    Returns each node's receipt. A rule without an engine is left out: the stand-ins
    have none for worker contributions.
    """
    nodes = nodes_by_id(documents)
    return {
        name: run_node(nodes[name], tables, documents, engines)
        for name in sorted(RULE_NODES, key=list(nodes).index)
        if nodes[name].get("rules_binding", builder.TAX_RULE) in engines
    }
