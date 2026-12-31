"""One check registry: every check name unique across countries, one binding each.

``microcosm.build.check_registry`` is the one lookup from check name to
binding. A US check is ``us_<check>`` (``us_local_<check>`` where the
local-area tool's check differs from the other parts'), a UK check
``uk_<name>`` (``uk_stage_<check>`` for a stage receipt check), and the
checks Belgium, New Zealand, Armenia and Canada share keep their plain names.
"""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from microcosm.build import check_registry
from microcosm.build.check_registry import (
    SHARED_CHECK_COUNTRIES,
    all_check_bindings,
    check_bindings,
    shared_check_bindings,
)
from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.gates import FitWeightRecord, GateResult
from microcosm.build.transport.gate_bindings import (
    SHARED_CHECK_BINDINGS,
    validate_required_gate_parameters,
)
from microcosm.build.uk_runtime.battery_bindings import (
    UK_CHECK_BINDINGS,
    UK_STAGE_RECEIPT_CHECKS,
    UKStageReceiptBinding,
)
from microcosm.build.uk_runtime.stage_health import (
    ATOMIC_AREA_SUPPORTS_ARTIFACT,
    SPINE_GEOGRAPHY_ARTIFACT,
)
from microcosm.build.us_runtime.battery_bindings import US_CHECK_SPECS

#: Every country with a check file.
COUNTRIES = ("us", "uk", *sorted(SHARED_CHECK_COUNTRIES))
#: The one applicable entry no binding serves: Belgium's macro realism check,
#: whose evidence is not packaged yet.
UNBOUND_APPLICABLE_ENTRIES = frozenset({"macro_realism_nbb"})


def _entries():
    for country in COUNTRIES:
        for entry in load_country_spec(country).gates.gates:
            yield country, entry


class TestTheCheckFiles:
    def test_every_applicable_entry_names_a_bound_check_that_takes_its_parameters(
        self,
    ) -> None:
        unbound, untaken = [], []
        for country, entry in _entries():
            if entry.not_applicable is not None:
                continue
            binding = check_bindings(country).get(entry.gate)
            if binding is None:
                if entry.id not in UNBOUND_APPLICABLE_ENTRIES:
                    unbound.append((country, entry.id, entry.gate))
                continue
            extra = sorted(set(entry.parameters) - set(binding.parameter_keys))
            if extra:
                untaken.append((country, entry.id, extra))
        assert unbound == []
        assert untaken == []

    def test_no_entry_names_the_old_shared_receipt_check_or_a_check_parameter(
        self,
    ) -> None:
        assert [
            (country, entry.id)
            for country, entry in _entries()
            if entry.gate == "stage_health" or "check" in entry.parameters
        ] == []

    def test_us_and_uk_check_names_carry_their_country_prefix(self) -> None:
        for country, entry in _entries():
            if country in {"us", "uk"}:
                assert entry.gate.startswith(f"{country}_"), (country, entry.id)
            else:
                assert not entry.gate.startswith(("us_", "uk_")), (country, entry.id)

    def test_uk_stage_entries_name_their_receipt_check(self) -> None:
        stage_checks = {
            entry.gate
            for country, entry in _entries()
            if country == "uk" and entry.gate.startswith("uk_stage_")
        }
        assert stage_checks == {
            f"uk_stage_{check}" for check in UK_STAGE_RECEIPT_CHECKS
        }


class TestUniqueness:
    def test_every_check_name_has_exactly_one_binding_across_countries(self) -> None:
        everything = all_check_bindings()
        countries = [
            check_bindings("us"),
            check_bindings("uk"),
            shared_check_bindings(),
        ]
        assert len(everything) == sum(len(bindings) for bindings in countries)
        for bindings in countries:
            for name, binding in bindings.items():
                assert binding.name == name
                assert name in everything

    def test_the_counts(self) -> None:
        # 3.1 · 16 binds BE's three checks that run after the graph.
        assert len(SHARED_CHECK_BINDINGS) == 21
        # 2.1 · 1 binds ten checks: the household-base stage's five and the
        # certifier's five; 2.1 · 2 the candidate pre-flight's six and the
        # local-area release candidate's household-base check; 2.1 · 4 the
        # national build's feed pin check; 2.1 · 5 uk_current_build_comparison;
        # 3.1 · 1 uk_build_commit_on_main and uk_reference_is_current_build.
        assert len(UK_CHECK_BINDINGS) == 98
        assert len(US_CHECK_SPECS) == len(check_bindings("us"))
        assert all(name.startswith("us_") for name in US_CHECK_SPECS)

    def test_a_name_two_countries_bind_is_refused(self, monkeypatch) -> None:
        shared = check_registry._shared_bindings
        uk = check_bindings("uk")

        def with_a_uk_name():
            return {**shared(), "uk_weight_ess": uk["uk_weight_ess"]}

        monkeypatch.setattr(check_registry, "_shared_bindings", with_a_uk_name)
        with pytest.raises(ValueError, match=r"bound twice: \['uk_weight_ess'\]"):
            all_check_bindings()

    def test_a_name_one_country_binds_twice_is_refused(self) -> None:
        binding = SimpleNamespace(name="uk_support")
        with pytest.raises(ValueError, match="'uk_support' is bound twice"):
            check_registry._by_name((binding, binding), "UK")


class TestLookup:
    def test_each_country_gets_its_own_bindings(self) -> None:
        assert set(check_bindings("uk")) == {
            binding.name for binding in UK_CHECK_BINDINGS
        }
        assert set(check_bindings("us")) == set(US_CHECK_SPECS)
        for country in SHARED_CHECK_COUNTRIES:
            assert set(check_bindings(country)) == {
                binding.name for binding in SHARED_CHECK_BINDINGS
            }

    def test_each_call_returns_a_new_read_only_mapping(self) -> None:
        first, second = check_bindings("uk"), check_bindings("uk")
        assert first is not second
        with pytest.raises(TypeError):
            first["uk_support"] = first["uk_weight_ess"]  # type: ignore[index]

    def test_checks_limits_the_result(self) -> None:
        assert set(check_bindings("nz", checks={"support", "weight_ess"})) == {
            "support",
            "weight_ess",
        }
        assert set(check_bindings("us", checks=["us_weights_audit"])) == {
            "us_weights_audit"
        }

    def test_an_unknown_country_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no check bindings for country 'xx'"):
            check_bindings("xx")

    @pytest.mark.parametrize("country", ["us", "uk", "nz"])
    def test_a_check_the_country_does_not_bind_is_refused(self, country) -> None:
        with pytest.raises(ValueError, match=r"binds no check named \['vibes'\]"):
            check_bindings(country, checks={"vibes"})

    def test_another_countrys_check_is_refused(self) -> None:
        with pytest.raises(ValueError, match="uk_support"):
            check_bindings("nz", checks={"uk_support"})

    def test_one_name_is_not_a_collection_of_names(self) -> None:
        with pytest.raises(TypeError, match="not one name"):
            check_bindings("uk", checks="uk_support")

    @pytest.mark.parametrize("country", ["uk", "be"])
    def test_a_tool_is_for_the_us_only(self, country) -> None:
        with pytest.raises(ValueError, match="takes none"):
            check_bindings(country, tool={})

    def test_a_us_tool_reference_without_a_tool_raises_when_it_evaluates(
        self,
    ) -> None:
        name = next(
            name
            for name, spec in sorted(US_CHECK_SPECS.items())
            if spec.gate.startswith("tool:")
        )
        binding = check_bindings("us")[name]
        with pytest.raises(ValueError, match=f"check {name!r} calls"):
            binding.evaluate(EvidenceContext(), {})

    def test_a_tool_without_the_reference_is_refused(self) -> None:
        name = next(
            name
            for name, spec in sorted(US_CHECK_SPECS.items())
            if spec.gate.startswith("tool:")
        )
        with pytest.raises(ValueError, match=f"{name}: unresolved references"):
            check_bindings("us", checks={name}, tool={})

    def test_a_lookup_imports_only_its_countrys_bindings(self) -> None:
        script = (
            "import sys\n"
            "from microcosm.build.check_registry import check_bindings\n"
            "check_bindings('nz')\n"
            "loaded = {\n"
            "    name for name in sys.modules\n"
            "    if name.endswith(('uk_runtime.battery_bindings',\n"
            "                      'us_runtime.battery_bindings'))\n"
            "}\n"
            "assert not loaded, loaded\n"
            "check_bindings('us')\n"
            "assert 'microcosm.build.uk_runtime.battery_bindings' not in sys.modules\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env={**os.environ},
            check=False,
        )
        assert completed.returncode == 0, completed.stderr


class TestTheMovedSharedChecks:
    def test_the_shared_bindings_hold_the_three_checks_the_runner_defaulted_to(
        self,
    ) -> None:
        shared = shared_check_bindings()
        for name in ("column_implication", "input_mass_parity", "tail_concentration"):
            assert shared[name].name == name

    def test_required_parameters_are_checked_against_the_given_registry(self) -> None:
        gates = load_country_spec("nz").gates
        validate_required_gate_parameters(gates, shared_check_bindings())
        with pytest.raises(TypeError, match="registry"):
            validate_required_gate_parameters(gates)  # type: ignore[call-arg]


class TestUKCoverageChecks:
    def test_the_preflight_check_reads_the_engine_alone(self, monkeypatch) -> None:
        from microcosm.build.uk_runtime import battery_bindings

        binding = check_bindings("uk")["uk_release_input_coverage_manifest_current"]
        assert binding.required_artifacts({}) == {"coverage_engine"}
        assert binding.requires_frame({}) is False
        seen = {}
        monkeypatch.setattr(
            battery_bindings,
            "assert_uk_release_input_coverage_manifest_current",
            lambda *, engine, manifest: seen.update(engine=engine, manifest=manifest),
        )
        result = binding.evaluate(
            EvidenceContext(artifacts={"coverage_engine": "engine"}), {}
        )
        assert seen == {"engine": "engine", "manifest": None}
        assert result == GateResult(
            name="uk_release_input_coverage_manifest_current",
            passed=True,
            details={"check": "manifest_current"},
        )

    def test_the_main_check_needs_the_spine_state_and_the_frame(self) -> None:
        binding = check_bindings("uk")["uk_release_input_coverage"]
        assert binding.required_artifacts({}) == {
            "coverage_engine",
            "spine_frame",
            "reference_surface",
        }
        assert binding.requires_frame({}) is True
        assert binding.parameter_keys == frozenset()


class TestUKStageReceiptBinding:
    def test_each_receipt_check_has_one_binding_named_for_it(self) -> None:
        uk = check_bindings("uk")
        for check in UK_STAGE_RECEIPT_CHECKS:
            binding = uk[f"uk_stage_{check}"]
            assert isinstance(binding, UKStageReceiptBinding)
            assert binding.check == check
            assert "check" not in binding.parameter_keys
            assert "stage" in binding.parameter_keys

    def test_the_mapping_check_reads_the_geography_and_the_frame(self) -> None:
        binding = UKStageReceiptBinding(
            name="uk_stage_atomic_mapping_integrity", check="atomic_mapping_integrity"
        )
        assert binding.required_artifacts({}) == {
            "stage_evidence",
            SPINE_GEOGRAPHY_ARTIFACT,
            ATOMIC_AREA_SUPPORTS_ARTIFACT,
        }
        assert binding.requires_frame({}) is True
        other = UKStageReceiptBinding(name="uk_stage_uc_take_up", check="uc_take_up")
        assert other.required_artifacts({}) == {"stage_evidence"}
        assert other.requires_frame({}) is False

    @pytest.mark.parametrize(
        ("returned", "recorded"),
        [("stage_health", "uk_stage_uc_take_up"), ("another", "another")],
    )
    def test_it_evaluates_its_check_and_re_mints_the_receipt_result(
        self, monkeypatch, returned, recorded
    ) -> None:
        from microcosm.build.uk_runtime import battery_bindings

        calls = []

        def receipt_gate(evidence, *, stage, check, parameters, **_):
            calls.append((evidence, stage, check, parameters))
            return GateResult(name=returned, passed=True)

        monkeypatch.setattr(battery_bindings, "uk_stage_health_gate", receipt_gate)
        binding = UKStageReceiptBinding(name="uk_stage_uc_take_up", check="uc_take_up")
        receipt = {"stage": "uc_take_up"}
        context = EvidenceContext(
            artifacts={"stage_evidence": {"uc_take_up": receipt, "other": {}}}
        )
        parameters = {"stage": "uc_take_up"}
        result = binding.evaluate(context, parameters)
        assert calls == [(receipt, "uc_take_up", "uc_take_up", parameters)]
        # Only the receipt gate's own name is re-minted: any other passes
        # through, and the runner's name check fails it closed.
        assert result.name == recorded
        assert binding.evidence_payload(context, parameters) == {"uc_take_up": receipt}


class TestUSWeightsAudit:
    def test_it_runs_the_shared_audit_and_re_mints_its_result(self) -> None:
        binding = check_bindings("us", checks={"us_weights_audit"})["us_weights_audit"]
        assert binding.required_artifacts({}) == {"fit_weight_records"}
        assert binding.parameter_keys == {"allowed_unweighted"}
        weighted = EvidenceContext(
            artifacts={"fit_weight_records": [FitWeightRecord("fit", "design")]}
        )
        assert binding.evaluate(weighted, {}).name == "us_weights_audit"
        assert binding.evaluate(weighted, {}).passed is True
        unweighted = EvidenceContext(
            artifacts={"fit_weight_records": [FitWeightRecord("fit", "none")]}
        )
        failed = binding.evaluate(unweighted, {})
        assert failed.name == "us_weights_audit"
        assert failed.passed is False
        assert binding.evaluate(
            unweighted, {"allowed_unweighted": {"fit": "test"}}
        ).passed
