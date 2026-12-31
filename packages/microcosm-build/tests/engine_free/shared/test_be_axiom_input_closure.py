"""Belgium's input closure, against the committed engine surface.

``build/be/axiom_rules_bindings.json`` binds fifteen rulespec-be modules. Four
compute contributions, income tax and a credit on ``Person``, with some couples' inputs on
``Household``; ``INCOME_MODULES`` holds their counts. The rest of this text covers
the eleven family-benefit modules, whose programs run on the engine entity ``Child``, and
``build/be/axiom_input_closure.json`` decides how each of their 170 ``Child``
root inputs is fed: a ``person_role`` binding of the ``axiom:be`` concept
mapping encodes 25, and the other 145 take a default with a reason and a
citation. The surface's twelfth ``Child`` module, the regional router, stays
unbound because its rules start in 2026. No frame entity maps to ``Child``, so each binding declares a
binding-local view on it (``docs/transport-declared-units.md``).

Belgium's transport skeleton includes export and leaves execution of the
family-benefit bindings for PR 4b. These tests call
:func:`~microcosm.build.transport.evidence_contract.closure_partition`, the
closure kernel's own partition code, on the committed surface, the mapping,
the bindings and the closure. They take ``mapped_entities`` from the
bindings' ``entity_names`` as the kernel does, so ``Child`` counts as live
only through each binding's view. ``frame_columns`` stays ``None`` until the
family-benefit graph supplies the producer's frame slice.
"""

import copy
import json
import re
from collections import Counter

import pytest

from microcosm.build.transport.evidence_contract import (
    binding_view_entities,
    closure_partition,
    partition_counts,
)
from microcosm.frame.adapters.axiom import BE_SCHEMA, axiom_concept_mapping
from microcosm.frame.adapters.axiom_input_surface import load_axiom_input_surface
from microcosm.frame.concept_mapping import ConceptMapping, GroupRule, Predicate
from microcosm.frame.concepts import AlignmentRelation, ContentBasis
from microcosm.frame.input_closure import ClosureClass, EncodedBy, InputClosure
from test_support.microcosm_build.be_pensions_on import turn_pensions_on
from test_support.microcosm_build.be_self_employment_on import (
    park,
    turn_income_on,
    turn_self_employment_on,
)
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder

_BUILD = paths_for("microcosm-build")
_FRAME = paths_for("microcosm-frame")
_BE = _BUILD.package / "src/microcosm/build/be"
CLOSURE_PATH = _BE / "axiom_input_closure.json"
BINDINGS_PATH = _BE / "axiom_rules_bindings.json"
GATES_PATH = _BE / "checks.json"
SURFACE_PATH = _FRAME.tests / "fixtures/axiom_input_surfaces/be.json"

LOGICAL_ENTITY = "Child"
# The family-benefit modules' own counts.
MODULES = 11
ROOTS = 170
ENCODED = 25
DEFAULTED = 145
#: The income modules: roots, encoded and defaulted. No view: they run on Person.
#: The credit module's other 36 roots are declared unreached.
INCOME_MODULES = {
    "be/regulations/social_security/workers/employee_contributions.yaml": (4, 2, 2),
    "be/regulations/social_security/self_employed/contributions.yaml": (20, 5, 15),
    "be/statutes/income_tax/individual/self_employed_oracle_pipeline.yaml": (
        59,
        12,
        47,
    ),
    "be/statutes/income_tax/individual/tax_reductions_and_credits.yaml": (42, 4, 2),
}
INCOME_BINDINGS = {
    "worker_contributions",
    "self_employed_contributions",
    "individual_income_tax",
    "low_income_credit",
}
#: The roots that no bound output reads, per binding. They have no closure entry.
UNREACHED = {"low_income_credit": 36}
#: The same sums over all fifteen modules.
ALL_ROOTS = 295
ALL_ENTRIES = 259
ALL_ENCODED = 48
ALL_DEFAULTED = 211
#: The one module on Child that no binding names. Its rules start on
#: 2026-01-01, so it can't run in 2025. The surface and the mapping keep it.
UNBOUND_MODULE = "be/statutes/family_benefits/regional_routing.yaml"
#: Roots, encoded and defaulted per module, in rulespec_path order.
PER_MODULE = {
    "be-bru/statutes/family_benefits/basic_amounts.yaml": (3, 2, 1),
    "be-bru/statutes/family_benefits/eligibility.yaml": (19, 5, 14),
    "be-bru/statutes/family_benefits/selected_amount.yaml": (8, 3, 5),
    "be-bru/statutes/family_benefits/social_supplements.yaml": (5, 1, 4),
    "be-dg/statutes/family_benefits/amounts.yaml": (12, 0, 12),
    "be-dg/statutes/family_benefits/eligibility.yaml": (31, 2, 29),
    "be-vlg/statutes/family_benefits/amounts.yaml": (7, 1, 6),
    "be-vlg/statutes/family_benefits/eligibility.yaml": (23, 3, 20),
    "be-wal/statutes/family_benefits/amounts.yaml": (11, 2, 9),
    "be-wal/statutes/family_benefits/eligibility.yaml": (33, 4, 29),
    "be/statutes/family_benefits/lgaf_amounts.yaml": (18, 2, 16),
}

#: Each binding's module, the selector column of its Child view, and the
#: variables it requests with their outside values. A selector keeps other
#: regions' residents out of a scheme, and the closure's domicile defaults
#: rely on that: neither the registry nor the adapter refuses a scheme that
#: runs behind another's column. The variables are the choice each binding's
#: notes state, and an outside value keeps its output's type: 0.0 for Money and
#: 0 for a Count. The surface's engine (753ce7d9) gives a Count a decimal
#: dtype, which takes either, but ``_outside_values`` refuses a float for an
#: integer output, so an integer 0 stays valid if a Count becomes one (the
#: bindings' views_note).
BINDINGS = {
    "brussels_family_benefits_basic_amounts": (
        "be-bru/statutes/family_benefits/basic_amounts.yaml",
        "brussels_family_benefits_child_candidate",
        {
            "brussels_family_benefits_article_7_base_monthly_amount": 0.0,
        },
    ),
    "brussels_family_benefits_eligibility": (
        "be-bru/statutes/family_benefits/eligibility.yaml",
        "brussels_family_benefits_child_candidate",
        {
            "brussels_family_benefits_eligible_monthly_amount": 0.0,
            "brussels_family_benefits_child_entitlement": 0,
        },
    ),
    "brussels_family_benefits_selected_amount": (
        "be-bru/statutes/family_benefits/selected_amount.yaml",
        "brussels_family_benefits_child_candidate",
        {
            "brussels_family_benefits_selected_monthly_amount": 0.0,
        },
    ),
    "brussels_family_benefits_social_supplements": (
        "be-bru/statutes/family_benefits/social_supplements.yaml",
        "brussels_family_benefits_child_candidate",
        {
            "brussels_family_benefits_article_9_social_supplement_monthly_amount": 0.0,
        },
    ),
    "german_speaking_community_family_benefits_amounts": (
        "be-dg/statutes/family_benefits/amounts.yaml",
        "german_speaking_community_family_benefits_child_candidate",
        {
            "german_speaking_community_family_benefits_selected_monthly_amount": 0.0,
        },
    ),
    "german_speaking_community_family_benefits_eligibility": (
        "be-dg/statutes/family_benefits/eligibility.yaml",
        "german_speaking_community_family_benefits_child_candidate",
        {
            "german_speaking_community_family_benefits_eligible_monthly_amount": 0.0,
            "german_speaking_community_family_benefits_statutory_base_entitlement": 0,
        },
    ),
    "flanders_family_benefits_amounts": (
        "be-vlg/statutes/family_benefits/amounts.yaml",
        "flanders_family_benefits_child_candidate",
        {
            "flanders_family_benefits_selected_monthly_amount": 0.0,
        },
    ),
    "flanders_family_benefits_eligibility": (
        "be-vlg/statutes/family_benefits/eligibility.yaml",
        "flanders_family_benefits_child_candidate",
        {
            "flanders_family_benefits_eligible_monthly_amount": 0.0,
            "flanders_family_benefits_child_entitlement": 0,
        },
    ),
    "wallonia_family_benefits_amounts": (
        "be-wal/statutes/family_benefits/amounts.yaml",
        "wallonia_family_benefits_child_candidate",
        {
            "wallonia_family_benefits_selected_monthly_amount": 0.0,
        },
    ),
    "wallonia_family_benefits_eligibility": (
        "be-wal/statutes/family_benefits/eligibility.yaml",
        "wallonia_family_benefits_child_candidate",
        {
            "wallonia_family_benefits_eligible_monthly_amount": 0.0,
            "wallonia_family_benefits_child_entitlement": 0,
        },
    ),
    "belgium_lgaf_amounts": (
        "be/statutes/family_benefits/lgaf_amounts.yaml",
        "belgium_lgaf_child_candidate",
        {
            "belgium_lgaf_selected_monthly_indexed_amount": 0.0,
        },
    ),
}

SURFACE = load_axiom_input_surface(SURFACE_PATH)
MAPPING = axiom_concept_mapping("be")


def _closure_payload() -> dict:
    return json.loads(CLOSURE_PATH.read_text(encoding="utf-8"))


def _bindings_payload() -> dict:
    return json.loads(BINDINGS_PATH.read_text(encoding="utf-8"))


def _family_rows(bindings_payload: dict) -> list:
    """The bindings on Child: every one that isn't named as an income rule."""

    return [
        row for row in bindings_payload["bindings"] if row["id"] not in INCOME_BINDINGS
    ]


def _partition(closure_payload: dict, bindings_payload: dict, mapping=MAPPING) -> dict:
    """The closure kernel's partition, fed from the surface and the bindings.

    The closure, the mapping, the binding rows and ``mapped_entities`` (the
    bindings' ``entity_names`` values) reach ``closure_partition`` as the
    kernel passes them. Three arguments stand in for values the kernel takes
    from its prepared engines and the module bytes: ``roots`` and
    ``module_sha256`` come from the committed surface, and ``module_imports``
    from each binding's ``imports_declared``. The kernel also passes
    ``entity_names`` and ``person_entity``; they matter only to relations and
    to the frame-slice checks, and these bindings declare no relation.
    """

    rows = bindings_payload["bindings"]
    modules = {row["id"]: SURFACE.modules[row["rulespec_path"]] for row in rows}
    return closure_partition(
        InputClosure.from_dict(closure_payload),
        mapping,
        rows,
        {binding: dict(module.inputs) for binding, module in modules.items()},
        module_sha256={binding: module.sha256 for binding, module in modules.items()},
        module_imports={row["id"]: row["imports_declared"] for row in rows},
        mapped_entities=bindings_payload["entity_names"].values(),
    )


@pytest.fixture(scope="module")
def partition() -> dict:
    return _partition(_closure_payload(), _bindings_payload())


class TestPartition:
    def test_the_income_bindings_are_the_four_that_run_on_person(self) -> None:
        rows = _bindings_payload()["bindings"]
        assert len(rows) == MODULES + len(INCOME_BINDINGS)
        income = [row for row in rows if row["id"] in INCOME_BINDINGS]
        assert [row["rulespec_path"] for row in income] == list(INCOME_MODULES)
        assert not any("views" in row for row in income)
        assert all(
            LOGICAL_ENTITY not in SURFACE.modules[path].inputs
            for path in INCOME_MODULES
        )

    def test_the_bindings_cover_every_child_module_but_the_router(self) -> None:
        rows = _family_rows(_bindings_payload())
        assert len(rows) == MODULES
        assert len({row["id"] for row in rows}) == MODULES
        assert {row["id"]: row["rulespec_path"] for row in rows} == {
            binding: path for binding, (path, _, _) in BINDINGS.items()
        }
        assert {row["rulespec_path"] for row in rows} == set(PER_MODULE)
        # The surface holds one other module with a root on Child.
        assert {
            path
            for path, module in SURFACE.modules.items()
            if LOGICAL_ENTITY in module.inputs
        } == {*PER_MODULE, UNBOUND_MODULE}

    def test_every_root_is_encoded_or_defaulted(self, partition: dict) -> None:
        rows = partition["modules"]
        assert len(rows) == MODULES + len(INCOME_MODULES)
        totals: Counter[str] = Counter()
        family: Counter[str] = Counter()
        by_node = {}
        for row in rows:
            counts = partition_counts(row)
            assert sum(counts.values()) == len(row["roots"])
            assert (
                len(row["roots"]),
                counts["encoded"],
                counts["defaulted"],
            ) == {**PER_MODULE, **INCOME_MODULES}[row["rulespec_path"]]
            # Child is the only entity of a family-benefit module's inputs. The
            # surface also lists an empty Scalar entity for some modules.
            inputs = {
                entity: names
                for entity, names in SURFACE.modules[
                    row["rulespec_path"]
                ].inputs.items()
                if names
            }
            assert set(inputs) <= (
                {LOGICAL_ENTITY}
                if row["rulespec_path"] in PER_MODULE
                else {"Person", "Household"}
            )
            assert row["roots"] == sorted(
                f"{entity}.{name}" for entity, names in inputs.items() for name in names
            )
            encoded = {kind: names for kind, names in row["encoded"].items() if names}
            if row["rulespec_path"] in PER_MODULE:
                assert encoded.keys() <= {EncodedBy.CONCEPT_BINDING.value}
                family.update(counts)
                family["roots"] += len(row["roots"])
            else:
                by_node[row["rulespec_path"]] = len(
                    encoded.get(EncodedBy.GRAPH_NODE.value, ())
                )
            assert row["sha256"] == row["reviewed_sha256"]
            for name in ("gap", "unexpected", "unmapped_entity"):
                assert row[name] == [], (row["binding"], name)
            for name in ("engine_optional", "knob_targeted", "relation"):
                assert row[name] == [], (row["binding"], name)
            assert len(row["unreached"]) == UNREACHED.get(row["binding"], 0)
            totals.update(counts)
            totals["roots"] += len(row["roots"])
        assert [family[name] for name in ("roots", "encoded", "defaulted")] == [
            ROOTS,
            ENCODED,
            DEFAULTED,
        ]
        assert [totals[name] for name in ("roots", "encoded", "defaulted")] == [
            ALL_ROOTS,
            ALL_ENCODED,
            ALL_DEFAULTED,
        ]
        assert ALL_ENTRIES == ALL_ROOTS - sum(UNREACHED.values())
        # Graph nodes write 15 of the income modules' 23 encoded inputs.
        assert by_node.keys() == INCOME_MODULES.keys()
        assert sum(by_node.values()) == 15

    def test_the_closure_check_is_empty(self, partition: dict) -> None:
        assert partition["check"] == []

    def test_child_is_live_only_through_each_view(self) -> None:
        # Without the views, Child sits outside mapped_entities, and the
        # partition reports every root unmapped instead of checking it.
        bindings = _bindings_payload()
        assert LOGICAL_ENTITY not in bindings["entity_names"].values()
        for row in _family_rows(bindings):
            del row["views"]
        rows = _partition(_closure_payload(), bindings)["modules"]
        assert sum(len(row["unmapped_entity"]) for row in rows) == ROOTS
        # The income modules need no view, so they keep their roots.
        for row in rows:
            assert (row["roots"] == []) == (row["rulespec_path"] in PER_MODULE)

    def test_dropping_any_default_leaves_a_gap_that_names_it(self) -> None:
        payload = _closure_payload()
        bindings = _bindings_payload()
        by_path = {row["rulespec_path"]: row["id"] for row in bindings["bindings"]}
        defaults = [
            index
            for index, entry in enumerate(payload["entries"])
            if entry["class"] == ClosureClass.DEFAULTED.value
        ]
        assert len(defaults) == ALL_DEFAULTED
        for index in defaults:
            mutant = copy.deepcopy(payload)
            dropped = mutant["entries"].pop(index)
            label = f"{dropped['entity']}.{dropped['input']}"
            result = _partition(mutant, bindings)
            gaps = {
                row["binding"]: row["gap"] for row in result["modules"] if row["gap"]
            }
            assert gaps == {by_path[dropped["rulespec_path"]]: [label]}
            assert any(
                dropped["input"] in problem and "not closed" in problem
                for problem in result["check"]
            )

    def test_an_entry_for_no_root_is_unexpected(self) -> None:
        payload = _closure_payload()
        extra = copy.deepcopy(
            next(
                entry
                for entry in payload["entries"]
                if entry["class"] == ClosureClass.DEFAULTED.value
            )
        )
        extra["input"] = "belgium_family_benefits_no_such_root"
        payload["entries"].append(extra)
        result = _partition(payload, _bindings_payload())
        unexpected = [
            row["unexpected"] for row in result["modules"] if row["unexpected"]
        ]
        assert unexpected == [[f"{LOGICAL_ENTITY}.{extra['input']}"]]

    def test_defaulting_an_encoded_root_fails_the_check(self) -> None:
        payload = _closure_payload()
        entry = next(
            entry
            for entry in payload["entries"]
            if entry["class"] == ClosureClass.ENCODED.value
        )
        del entry["encoded_by"]
        entry.update(
            {
                "class": ClosureClass.DEFAULTED.value,
                "value": 0,
                "reason": "A mutant.",
                "citation": "None.",
            }
        )
        result = _partition(payload, _bindings_payload())
        assert any(
            entry["input"] in problem and "bound by the mapping" in problem
            for problem in result["check"]
        )


class TestClosure:
    def test_it_closes_child_and_income_roots_and_each_once(self) -> None:
        closure = InputClosure.from_dict(_closure_payload())
        assert closure.country == "be"
        assert closure.content_basis is ContentBasis.TRANSPORT
        assert Counter(entry.entity for entry in closure.entries) == {
            LOGICAL_ENTITY: ROOTS,
            "Person": 78,
            "Household": 11,
        }
        assert len(closure.entries) == ALL_ENTRIES
        child = {row.module for row in closure.entries if row.entity == LOGICAL_ENTITY}
        assert child == set(PER_MODULE)
        assert closure.modules == {
            path: SURFACE.modules[path].sha256
            for path in (*PER_MODULE, *INCOME_MODULES)
        }
        assert closure.knobs == ()

    def test_it_was_reviewed_with_the_committed_mapping_and_surface(self) -> None:
        closure = InputClosure.from_dict(_closure_payload())
        assert closure.mapping_engine == MAPPING.engine
        assert closure.mapping_engine_version == MAPPING.engine_version
        assert closure.surface_rulespec_commit == SURFACE.rulespec_commit
        assert closure.surface_engine_commit == SURFACE.engine_commit

    def test_every_default_is_cited_and_says_who_set_it(self) -> None:
        payload = _closure_payload()
        closure = InputClosure.from_dict(payload)
        defaults = [
            entry
            for entry in closure.entries
            if entry.closure_class is ClosureClass.DEFAULTED
        ]
        assert len(defaults) == ALL_DEFAULTED
        family = [entry for entry in defaults if entry.entity == LOGICAL_ENTITY]
        assert (len(family), len(defaults) - len(family)) == (DEFAULTED, 66)
        assert closure.new_defaults() == tuple(defaults)
        # ClosureEntry refuses an empty reason or citation; a stub is no better.
        assert all(len(entry.reason) > 40 for entry in defaults)
        assert all(len(entry.citation) > 20 for entry in defaults)
        # METHOD-CARD-BE row BE-MC13 (d2865) adopted the family-benefit default
        # directions; every default still lists itself as new. The session set the
        # income modules' defaults, and the text must not lend them that ruling.
        assert (
            "The Belgium session set the 66 defaults of the four income modules: "
            "BE-MC13 doesn't cover them, and Max hasn't ruled on them."
        ) in payload["status"]
        assert "BE-MC13" in payload["status"]
        assert "d2865" in payload["status"]
        assert "new_default" in payload["status"]

    def test_the_mapping_encodes_the_rest_by_person_role(self) -> None:
        closure = InputClosure.from_dict(_closure_payload())
        assert all(
            binding.group_rule is GroupRule.PERSON_ROLE
            for binding in MAPPING.bindings
            if binding.ref.entity == LOGICAL_ENTITY
        )
        entries = [
            entry
            for entry in closure.entries
            if entry.closure_class is ClosureClass.ENCODED
        ]
        encoded = {entry.ref for entry in entries if entry.entity == LOGICAL_ENTITY}
        assert all(
            entry.encoded_by is EncodedBy.CONCEPT_BINDING
            for entry in entries
            if entry.entity == LOGICAL_ENTITY
        )
        bound = {
            binding.ref
            for binding in MAPPING.bindings
            if binding.ref.entity == LOGICAL_ENTITY and binding.module in PER_MODULE
        }
        assert encoded == bound
        assert len(encoded) == ENCODED
        # The mapping writes eight income inputs, and graph nodes write the other 15.
        income = [entry for entry in entries if entry.entity != LOGICAL_ENTITY]
        assert Counter(entry.encoded_by for entry in income) == {
            EncodedBy.CONCEPT_BINDING: 8,
            EncodedBy.GRAPH_NODE: 15,
        }
        # The mapping also binds the pension receipt, from the donor's pension. That
        # column is dropped at CREATE, so a graph node writes the declared scenario.
        bound = {
            binding.ref
            for binding in MAPPING.bindings
            if binding.module in INCOME_MODULES
        }
        mapped = {
            entry.ref
            for entry in income
            if entry.encoded_by is EncodedBy.CONCEPT_BINDING
        }
        assert mapped < bound
        assert {ref.name for ref in bound - mapped} == {
            "belgium_self_employed_receives_retirement_or_survivor_pension"
        }
        assert bound - mapped <= {
            entry.ref for entry in income if entry.encoded_by is EncodedBy.GRAPH_NODE
        }

    def test_the_post_18_education_flags_read_one_enrolment_predicate(self) -> None:
        # Each scheme extends entitlement past 18 for a child in education
        # (Brussels article 25, Flanders article 8 section 2 item 3, the
        # German-speaking Community and Wallonia). Each flag is bound in its
        # scheme's eligibility module and in the routing bridge, which imports
        # that module, and every binding counts the same enrolled bands.
        flags = {
            "brussels_family_benefits_child_in_qualifying_education_training_or_stage": "be-bru",
            "flanders_family_benefits_child_is_pupil_student_intern_or_school_leaver": "be-vlg",
            "german_speaking_community_family_benefits_child_in_training": "be-dg",
            "wallonia_family_benefits_child_in_qualifying_courses_or_stage": "be-wal",
        }
        enrolment = "fact:person.education_enrollment"
        enrolled = (
            "early_childhood",
            "primary",
            "lower_secondary",
            "upper_secondary",
            "post_secondary_non_tertiary",
            "tertiary",
        )
        bindings = [
            binding for binding in MAPPING.bindings if binding.engine_input in flags
        ]
        assert sorted((b.engine_input, b.module) for b in bindings) == sorted(
            (name, module)
            for name, unit in flags.items()
            for module in (
                f"{unit}/statutes/family_benefits/eligibility.yaml",
                UNBOUND_MODULE,
            )
        )
        for binding in bindings:
            assert binding.engine_entity == LOGICAL_ENTITY
            assert binding.group_rule is GroupRule.PERSON_ROLE
            assert binding.relation is AlignmentRelation.APPROXIMATE
            assert binding.concepts == (enrolment,)
            assert isinstance(binding.transform, Predicate)
            assert binding.transform.clauses == ((enrolment, enrolled),)
        closure = InputClosure.from_dict(_closure_payload())
        classes = {
            (entry.input, entry.closure_class)
            for entry in closure.entries
            if entry.input in flags
        }
        assert classes == {(name, ClosureClass.ENCODED) for name in flags}

    def test_a_name_keeps_one_default_across_modules(self) -> None:
        # An eligibility module reads its amounts module's roots through its
        # imports, so one name must not take two values.
        closure = InputClosure.from_dict(_closure_payload())
        values: dict[str, set] = {}
        for entry in closure.entries:
            if entry.closure_class is ClosureClass.DEFAULTED:
                values.setdefault(entry.input, set()).add(
                    (type(entry.value).__name__, entry.value)
                )
        assert {name: found for name, found in values.items() if len(found) > 1} == {}

    def test_every_engine_line_citation_is_pinned_at_the_surface_engine(self) -> None:
        # A line citation into axiom-rules-engine names one file version only
        # when a pin records that file at input_surface.engine's commit.
        payload = _closure_payload()
        engine = payload["input_surface"]["engine"]
        assert engine["commit"] == SURFACE.engine_commit
        pins = payload["engine_source_pins"]["pins"]
        pinned = {pin["path"] for pin in pins}
        assert all(
            pin["repository"] == engine["repository"]
            and pin["commit"] == engine["commit"]
            for pin in pins
        )
        cited = set(re.findall(r"((?:[\w-]+/)*[\w-]+\.rs):\d", json.dumps(payload)))
        assert cited, "the closure cites engine source lines"
        assert cited <= pinned
        assert pinned <= cited, "every pin is cited"


class TestBindings:
    def test_each_binding_pins_its_module_as_the_surface_does(self) -> None:
        payload = _bindings_payload()
        assert payload["country"] == "be"
        # The registry needs the unit entity too, once a benefit unit rule
        # declares one (entity_names_note), so the mapping's two are a floor.
        assert MAPPING.entity_correspondence.items() <= payload["entity_names"].items()
        assert len(payload["entity_names_note"]) > 40
        for row in payload["bindings"]:
            module = SURFACE.modules[row["rulespec_path"]]
            assert module.status == "compiled"
            assert row["sha256"] == module.sha256
            assert row["root_input_count"] == sum(
                len(names) for names in module.inputs.values()
            )
            assert row["entity"] == "person"
            assert row["engine_entity"] == payload["entity_names"]["person"]
            assert row["period"] in payload["periods"]
            assert row["relations_declared"] is False
            assert isinstance(row["imports_declared"], bool)
            assert "relations" not in row

    def test_each_binding_has_one_child_view_over_its_variables(self) -> None:
        payload = _bindings_payload()
        # The adapter's default schema refuses its structural columns as a
        # selector. The registry's transport schema adds the membership column
        # of each unit a benefit unit rule declares, so a selector also avoids
        # every person_<group>_id name, whatever the unit is called.
        structural = {BE_SCHEMA.person_id_column} | {
            BE_SCHEMA.membership_column(group) for group in BE_SCHEMA.group_entities
        }
        assert structural == {"person_id", "person_household_id"}
        membership = re.compile(r"person(?:_\w+)?_id")
        for row in payload["bindings"]:
            if row["id"] in INCOME_BINDINGS:
                assert "views" not in row and not binding_view_entities(row)
        for row in _family_rows(payload):
            assert binding_view_entities(row) == {LOGICAL_ENTITY}
            (view,) = row["views"]
            assert set(view) == {"logical_entity", "selector", "outside"}
            assert set(view["selector"]) == {"column"}
            selector = view["selector"]["column"]
            variables = row["variables"]
            _, expected_selector, expected_outside = BINDINGS[row["id"]]
            assert variables and len(variables) == len(set(variables))
            assert variables == list(expected_outside)
            assert set(view["outside"]) == set(variables)
            # Outside the view a person gets no amount and no entitlement...
            assert all(
                value == 0 and not isinstance(value, bool)
                for value in view["outside"].values()
            )
            # ...as a value of the output's own type.
            assert {
                name: (type(value), value) for name, value in view["outside"].items()
            } == {
                name: (type(value), value) for name, value in expected_outside.items()
            }
            assert selector == expected_selector
            assert selector not in variables
            assert selector not in structural
            assert not membership.fullmatch(selector)
            # A view input reads the person column of the same name, so a
            # selector must not shadow a root input either.
            module = SURFACE.modules[row["rulespec_path"]]
            assert selector not in module.inputs[LOGICAL_ENTITY]
        # The selectors block describes each column in use and no other.
        assert set(payload["selectors"]) == {
            selector for _, selector, _ in BINDINGS.values()
        }
        assert all(len(text) > 40 for text in payload["selectors"].values())

    def test_the_engine_pin_is_the_engine_that_generated_the_surface(
        self,
    ) -> None:
        # The bindings pin the engine commit the committed surface and the
        # closure record, so every root input above is the pinned engine's.
        # axiom_engine_ref records the wheel digest as declared; no test here
        # can hash a wheel.
        engine = _bindings_payload()["engine"]
        assert engine["commit"] == SURFACE.engine_commit
        assert (
            engine["commit"] == _closure_payload()["input_surface"]["engine"]["commit"]
        )
        assert re.fullmatch(r"[0-9a-f]{64}", engine["wheel_sha256"])
        assert engine["status"]

    def test_the_rulespec_pin_names_the_surface_commit_it_was_checked_against(
        self,
    ) -> None:
        # The surface is generated at the pin or at an ancestor of it. While
        # the two commits differ, the verification note must name the
        # surface's, since the sha256 values above were compared at both. The
        # byte check itself needs a rulespec-be tree, which this test doesn't
        # have.
        payload = _bindings_payload()
        if payload["rulespec"]["commit"] != SURFACE.rulespec_commit:
            assert SURFACE.rulespec_commit in payload["rulespec"]["verification"]
        closure = _closure_payload()
        assert closure["rulespec_pin"]["commit"] == payload["rulespec"]["commit"]


class TestGate:
    def test_release_input_coverage_never_lets_an_engine_default_close(self) -> None:
        gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))["checks"]
        (gate,) = (gate for gate in gates if gate["check"] == "release_input_coverage")
        assert gate["id"] == "release_input_coverage"
        assert gate["criticality"] == "release_blocking"
        assert gate["parameters"] == {"allow_engine_optional": False}
        assert gate["evidence_absent_blocks"] is True


def test_the_pension_step_leaves_the_packaged_closure_alone(monkeypatch, tmp_path):
    """Its entries come on top, and only four reasons change."""
    turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    packaged = _closure_payload()
    closure = builder.documents()["axiom_input_closure.json"]
    entries = closure["entries"]
    kept = entries[: len(packaged["entries"])]
    reworded = {
        old["input"]
        for old, new in zip(packaged["entries"], kept, strict=True)
        if old != new
    }
    assert reworded == {
        "belgium_self_employed_early_retirement_pension_suspended_for_income_ceiling",
        "belgium_self_employed_receives_retirement_or_survivor_pension",
        # Nobody with a pension gets the low-income credit.
        "belgium_pit_article_289ter_low_activity_credit_conditions_met",
        "belgium_pit_article_289ter_total_net_income",
    }
    added = entries[len(kept) :]
    assert Counter(row.get("encoded_by", "default") for row in added) == {
        "graph_node": 9,
        "concept_binding": 4,
        "default": 73,
    }
    assert {row["rulespec_path"] for row in added} == {builder.PENSIONER_FILE}
    assert set(closure["rulespec_paths"]) - set(packaged["rulespec_paths"]) == {
        builder.PENSIONER_FILE
    }


#: Defaults, and encoded inputs by what writes them, while the draw of main
#: self-employment is off and while it says who is self-employed.
STATES = {"off": (211, 33, 15), "who": (213, 31, 15), "income": (211, 31, 17)}
GROSS = "belgium_self_employed_gross_professional_income"
GROSS_MODULES = [
    "be/regulations/social_security/self_employed/contributions.yaml",
    "be/statutes/income_tax/individual/self_employed_oracle_pipeline.yaml",
]


@pytest.fixture(scope="module")
def made_states(tmp_path_factory):
    """The closure and the mapping that documents() returns in each state.

    The shared mapping keeps both bindings of gross income. While the draw is on, only
    the returned copy is right, so the closure is compared with that one.
    """
    found = {}
    for state in STATES:
        with pytest.MonkeyPatch.context() as patch:
            turn_on = turn_income_on if state == "income" else turn_self_employment_on
            served = turn_on(patch, tmp_path_factory.mktemp(state))
            if state == "off":
                park(served)
            made = builder.documents()
            found[state] = (
                made["axiom_input_closure.json"],
                made["concept_mapping.json"],
            )
    return found


@pytest.mark.parametrize("state", STATES)
def test_the_closure_fits_the_returned_mapping_in_each_state(made_states, state):
    closure, mapping = made_states[state]
    result = _partition(closure, _bindings_payload(), ConceptMapping.from_dict(mapping))
    assert result["check"] == []
    for row in result["modules"]:
        for name in ("gap", "unexpected", "unmapped_entity"):
            assert row[name] == [], (row["binding"], name)
    kinds = Counter(row.get("encoded_by", "default") for row in closure["entries"])
    assert (kinds["default"], kinds["concept_binding"], kinds["graph_node"]) == (
        STATES[state]
    )
    assert sum(kinds.values()) == ALL_ENTRIES
    # The texts count the defaults, so they follow.
    income = STATES[state][0] - DEFAULTED
    assert f"This closure holds {STATES[state][0]} defaults" in closure["status"]
    assert f"set the {income} defaults of the four income modules" in closure["status"]
    assert f"89 entries, {income} of them defaults" in closure["description"]


def test_both_gross_suppliers_change_together(made_states):
    packaged = _closure_payload()
    assert made_states["off"][0] == packaged
    closure, mapping = made_states["who"]
    changed = [
        (old["rulespec_path"], old["input"])
        for old, new in zip(packaged["entries"], closure["entries"], strict=True)
        if old != new
    ]
    assert changed == [(path, GROSS) for path in GROSS_MODULES]
    entries = [row for row in closure["entries"] if row["input"] == GROSS]
    assert [(row["class"], row["value"]) for row in entries] == [("defaulted", 0.0)] * 2
    assert all(type(row["value"]) is float for row in entries)
    assert all(len(row["reason"]) > 40 and len(row["citation"]) > 20 for row in entries)
    assert {row["reason"] for row in entries} == {entries[0]["reason"]}

    shared = json.loads(builder.MAPPING.read_text())
    gone = [row for row in shared["bindings"] if row not in mapping["bindings"]]
    assert [(row["module"], row["engine_input"]) for row in gone] == changed
    assert set(mapping["unmapped"]) - set(shared["unmapped"]) == {
        "fact:person.farm_self_employment_income",
        "fact:person.nonfarm_self_employment_income",
    }
    # With the shared mapping the same closure is refused, in both modules.
    problems = _partition(closure, _bindings_payload())["check"]
    for path in GROSS_MODULES:
        assert any(
            GROSS in problem and path in problem and "bound by the mapping" in problem
            for problem in problems
        )


def test_the_state_sets_the_closure_from_any_state(made_states):
    """In every direction, and twice in a row. Off gives the packaged bytes back."""
    packaged = CLOSURE_PATH.read_text(encoding="utf-8")
    shared = json.loads(builder.MAPPING.read_text())
    for before in STATES:
        for after in STATES:
            closure, mapping = builder.set_gross_income(
                after, made_states[before][0], shared
            )
            assert (closure, mapping) == made_states[after]
            again = builder.set_gross_income(after, closure, mapping)
            assert again == (closure, mapping)
            rendered = json.dumps(closure, indent=2, ensure_ascii=False) + "\n"
            assert (rendered == packaged) == (after == "off")
    with pytest.raises(ValueError, match="No closure is declared .*'other'"):
        builder.set_gross_income("other", made_states["off"][0], shared)
    short = copy.deepcopy(made_states["off"][0])
    short["entries"] = [
        row
        for row in short["entries"]
        if (row["rulespec_path"], row["input"]) != (GROSS_MODULES[0], GROSS)
    ]
    with pytest.raises(ValueError, match="must close .* once in each file"):
        builder.set_gross_income("who", short, shared)


def test_one_changed_gross_entry_is_a_conflict(made_states):
    closure, mapping = copy.deepcopy(made_states["who"])
    entry = next(row for row in closure["entries"] if row["input"] == GROSS)
    entry["value"] = 1.0
    with pytest.raises(ValueError, match=f"Conflicting .* entries for {GROSS}"):
        builder.closure_dtypes_and_inputs(closure["entries"], mapping)
