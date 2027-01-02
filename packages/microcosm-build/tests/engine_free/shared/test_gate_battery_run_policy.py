"""Run conditions and waivers in the shared gate battery (microcosm#1585 item 11).

An entry may apply only under a run condition (``applies_when``) and may be
declared ``waivable``. A run states the conditions its manifest uses and the
entries it waives: an entry whose condition is false resolves
``not_applicable`` with its reviewed reason and never evaluates, and a waived
entry's measured failure is recorded without blocking. Entries that declare
neither keep their digests, outcomes and reports.
"""

from __future__ import annotations

import json

import pytest

from microcosm.build import GateResult
from microcosm.build.country_spec import GateCondition, GateSelectionSpec, GatesManifest
from microcosm.build.gate_battery import (
    BlockingMode,
    EvidenceContext,
    FunctionBinding,
    GateBatteryBlockedError,
    GateBatteryRun,
    GateStatus,
    _gates_manifest_payload,
    assemble_phase_report,
    blocking_outcomes,
    evaluate_entries,
    evaluate_phase,
    gate_phase_report_from_payload,
    gate_phase_report_payload,
    run_conditions,
)

_EXACT_K = {
    "condition": "exact_k",
    "otherwise": "the exact-k gates run on the exact-k arm only",
}


def _manifest(checks: list[dict]) -> GatesManifest:
    return GatesManifest.from_mapping(
        {
            "version": 1,
            "country": "xx",
            "policy": "test battery",
            "stages": [{"name": "build.preflight"}, {"name": "build.end"}],
            "checks": checks,
        }
    )


def _entry(id_: str, **overrides) -> dict:
    entry = {
        "id": id_,
        "check": "exported_nonzero",
        "stage": "build.end",
        "criticality": "release_blocking",
    }
    entry.update(overrides)
    return entry


def _binding(
    gate_name: str,
    *,
    passes: bool = True,
    raises: Exception | None = None,
    calls: list[str] | None = None,
) -> FunctionBinding:
    def gate(**kwargs) -> GateResult:
        if calls is not None:
            calls.append(gate_name)
        if raises is not None:
            raise raises
        if passes:
            return GateResult(name=gate_name, passed=True)
        return GateResult(
            name=gate_name, passed=False, failures=(f"{gate_name} failed",)
        )

    return FunctionBinding(name=gate_name, gate=gate)


def _unattestable(context, parameters) -> object:
    raise RuntimeError("cannot attest")


def _run(tmp_path, manifest: GatesManifest, registry, **kwargs) -> GateBatteryRun:
    kwargs.setdefault("release_candidate", True)
    return GateBatteryRun(
        manifest,
        release_id="xx-test-build",
        report_path=tmp_path / "report.json",
        registry=registry,
        **kwargs,
    )


def _report(tmp_path) -> dict:
    return json.loads((tmp_path / "report.json").read_text())


# ---------------------------------------------------------------------------
# The check file
# ---------------------------------------------------------------------------


class TestCheckFile:
    def test_applies_when_parses_into_a_condition(self):
        manifest = _manifest([_entry("t_exact_k", applies_when=_EXACT_K)])

        (entry,) = manifest.gates
        assert entry.applies_when == GateCondition(
            condition="exact_k",
            otherwise="the exact-k gates run on the exact-k arm only",
        )
        assert entry.waivable is False

    @pytest.mark.parametrize(
        ("applies_when", "message"),
        [
            ("exact_k", "must be a JSON object"),
            ({"condition": "exact_k"}, "missing \\['otherwise'\\]"),
            ({**_EXACT_K, "when": "always"}, "unknown \\['when'\\]"),
            ({**_EXACT_K, "condition": "Exact-K"}, "lowercase snake_case"),
            ({**_EXACT_K, "condition": "1k"}, "lowercase snake_case"),
            ({**_EXACT_K, "condition": 1}, "lowercase snake_case"),
            ({**_EXACT_K, "otherwise": "  "}, "non-empty string"),
        ],
    )
    def test_applies_when_refuses_a_malformed_object(self, applies_when, message):
        with pytest.raises(ValueError, match=message):
            _manifest([_entry("t_exact_k", applies_when=applies_when)])

    def test_applies_when_excludes_not_applicable(self):
        with pytest.raises(ValueError, match="applies_when and not_applicable"):
            _manifest(
                [_entry("t_exact_k", applies_when=_EXACT_K, not_applicable="never")]
            )

    def test_applies_when_keeps_parameters_and_evidence_absent_blocks(self):
        manifest = _manifest(
            [
                _entry(
                    "t_exact_k",
                    applies_when=_EXACT_K,
                    parameters={"columns": ["x"]},
                    evidence_absent_blocks=True,
                )
            ]
        )

        (entry,) = manifest.gates
        assert entry.applies_when is not None
        assert entry.evidence_absent_blocks is True
        assert dict(entry.parameters) == {"columns": ("x",)}

    def test_waivable_must_be_a_boolean(self):
        with pytest.raises(ValueError, match="waivable must be a JSON boolean"):
            _manifest([_entry("t_gate", waivable="yes")])

    def test_waivable_excludes_not_applicable(self):
        with pytest.raises(ValueError, match="waivable and not_applicable"):
            _manifest([_entry("t_gate", waivable=True, not_applicable="never")])

    def test_the_dataclass_refuses_the_same_contradictions(self):
        with pytest.raises(ValueError, match="not_applicable excludes"):
            GateSelectionSpec(
                id="t_gate",
                gate="exported_nonzero",
                phase="build.end",
                criticality="release_blocking",
                not_applicable="never",
                waivable=True,
            )
        with pytest.raises(TypeError, match="applies_when must be a GateCondition"):
            GateSelectionSpec(
                id="t_gate",
                gate="exported_nonzero",
                phase="build.end",
                criticality="release_blocking",
                applies_when="exact_k",
            )
        with pytest.raises(ValueError, match="lowercase snake_case"):
            GateCondition(condition="Exact K", otherwise="never")


class TestDigests:
    def test_an_entry_declaring_neither_keeps_its_serialized_form(self):
        payload = _gates_manifest_payload(_manifest([_entry("t_gate")]))

        assert set(payload["gates"][0]) == {
            "id",
            "gate",
            "phase",
            "criticality",
            "parameters",
            "not_applicable",
            "notes",
        }

    def test_each_declared_key_moves_both_digests(self, tmp_path):
        def digests(entry: dict, **kwargs) -> tuple[str, str]:
            run = _run(tmp_path, _manifest([entry]), {}, **kwargs)
            return run.gates_manifest_sha256, run.policy_sha256

        plain = digests(_entry("t_gate"))
        conditional = digests(
            _entry("t_gate", applies_when=_EXACT_K), conditions={"exact_k": True}
        )
        waivable = digests(_entry("t_gate", waivable=True))
        reasoned = digests(
            _entry("t_gate", applies_when={**_EXACT_K, "otherwise": "another"}),
            conditions={"exact_k": True},
        )

        for manifest_sha, policy_sha in (conditional, waivable, reasoned):
            assert manifest_sha != plain[0]
            assert policy_sha != plain[1]
        assert len({conditional, waivable, reasoned}) == 3

    def test_the_digested_payload_states_the_declared_run_policy(self):
        manifest = _manifest(
            [_entry("t_exact_k", applies_when=_EXACT_K, waivable=True)]
        )

        (entry,) = _gates_manifest_payload(manifest)["gates"]
        assert entry["applies_when"] == _EXACT_K
        assert entry["waivable"] is True


# ---------------------------------------------------------------------------
# Run conditions
# ---------------------------------------------------------------------------


class TestRunConditions:
    def _conditional(self) -> GatesManifest:
        return _manifest(
            [
                _entry("t_exact_k", applies_when=_EXACT_K),
                _entry(
                    "t_frozen",
                    check="support",
                    applies_when={
                        "condition": "frozen_support",
                        "otherwise": "no frozen-support selection source",
                    },
                ),
                _entry("t_always", check="nonconstant_columns"),
            ]
        )

    def test_a_run_states_exactly_the_conditions_its_manifest_uses(self, tmp_path):
        manifest = self._conditional()

        assert run_conditions(manifest, {"frozen_support": True, "exact_k": False}) == {
            "exact_k": False,
            "frozen_support": True,
        }
        with pytest.raises(
            ValueError, match="\\['frozen_support'\\].*\\['t_frozen'\\]"
        ):
            run_conditions(manifest, {"exact_k": False})
        with pytest.raises(ValueError, match="\\['exact_k', 'frozen_support'\\]"):
            run_conditions(manifest, None)
        with pytest.raises(ValueError, match="\\['sample'\\] are not used"):
            run_conditions(
                manifest, {"exact_k": False, "frozen_support": True, "sample": True}
            )
        with pytest.raises(TypeError, match="to bools"):
            run_conditions(manifest, {"exact_k": "no", "frozen_support": True})
        with pytest.raises(TypeError, match="to bools"):
            run_conditions(manifest, [("exact_k", False)])
        with pytest.raises(ValueError, match="states no value"):
            _run(tmp_path, manifest, {})

    def test_a_manifest_using_none_takes_none_or_nothing(self):
        manifest = _manifest([_entry("t_gate")])

        assert run_conditions(manifest, None) == {}
        assert run_conditions(manifest, {}) == {}

    def test_an_entry_whose_condition_is_false_never_runs(self, tmp_path):
        calls: list[str] = []
        registry = {
            "exported_nonzero": _binding("exported_nonzero", calls=calls),
            "support": _binding("support", passes=False, calls=calls),
            "nonconstant_columns": _binding("nonconstant_columns", calls=calls),
        }
        run = _run(
            tmp_path,
            self._conditional(),
            registry,
            conditions={"exact_k": False, "frozen_support": True},
        )

        run.run_phase("build.preflight", EvidenceContext())
        report = run.run_phase("build.end", EvidenceContext())

        statuses = {outcome.entry.id: outcome.status for outcome in report.outcomes}
        assert statuses == {
            "t_exact_k": GateStatus.NOT_APPLICABLE,
            "t_frozen": GateStatus.FAILED,
            "t_always": GateStatus.PASSED,
        }
        assert report.outcomes[0].reason == _EXACT_K["otherwise"]
        assert calls == ["support", "nonconstant_columns"]

    def test_an_entry_whose_condition_is_true_runs_and_blocks_as_any_other(
        self, tmp_path
    ):
        # No binding for exported_nonzero: absent evidence, which blocks a
        # release candidate once the entry applies.
        run = _run(
            tmp_path,
            self._conditional(),
            {
                "support": _binding("support"),
                "nonconstant_columns": _binding("nonconstant_columns"),
            },
            conditions={"exact_k": True, "frozen_support": True},
        )

        run.run_phase("build.preflight", EvidenceContext())
        run.run_phase("build.end", EvidenceContext())

        with pytest.raises(GateBatteryBlockedError) as blocked:
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("t_exact_k",)

    def test_the_same_run_ships_when_the_condition_is_false(self, tmp_path):
        run = _run(
            tmp_path,
            self._conditional(),
            {
                "support": _binding("support"),
                "nonconstant_columns": _binding("nonconstant_columns"),
            },
            conditions={"exact_k": False, "frozen_support": True},
        )

        for phase in ("build.preflight", "build.end"):
            run.run_phase(phase, EvidenceContext())
            assert run.enforce(phase, mode=BlockingMode.BLOCKS_ARTIFACT) is False

        report = _report(tmp_path)
        assert report["shippable"] is True
        assert report["gates"]["t_exact_k"]["status"] == "not_applicable"
        assert report["gates"]["t_exact_k"]["reason"] == _EXACT_K["otherwise"]

    def test_an_exempt_entry_reads_not_applicable_before_its_phase_runs(self, tmp_path):
        run = _run(
            tmp_path,
            self._conditional(),
            {},
            conditions={"exact_k": False, "frozen_support": True},
        )

        run.run_phase("build.preflight", EvidenceContext())

        gates = _report(tmp_path)["gates"]
        assert gates["t_exact_k"]["status"] == "not_applicable"
        assert gates["t_frozen"]["status"] == "unreached"

    def test_module_level_evaluation_refuses_unstated_conditions(self):
        manifest = self._conditional()

        with pytest.raises(ValueError, match="states no value"):
            evaluate_phase(manifest, "build.end", EvidenceContext(), registry={})
        with pytest.raises(ValueError, match="states no value"):
            evaluate_entries(manifest, ["t_always"], EvidenceContext(), registry={})
        with pytest.raises(ValueError, match="states no value"):
            assemble_phase_report(manifest, "build.preflight", [])

    def test_stage_evaluation_and_assembly_honour_the_conditions(self):
        manifest = self._conditional()
        conditions = {"exact_k": False, "frozen_support": True}
        registry = {
            "support": _binding("support"),
            "nonconstant_columns": _binding("nonconstant_columns"),
        }

        exact_k, frozen, always = evaluate_entries(
            manifest,
            ["t_exact_k", "t_frozen", "t_always"],
            EvidenceContext(),
            registry=registry,
            conditions=conditions,
        )
        assert exact_k.status is GateStatus.NOT_APPLICABLE
        assert exact_k.reason == _EXACT_K["otherwise"]
        assert frozen.status is GateStatus.PASSED

        # Without its outcome, the exempt entry is filled in with its reason.
        report = assemble_phase_report(
            manifest, "build.end", [frozen, always], conditions=conditions
        )
        assert [outcome.status for outcome in report.outcomes] == [
            GateStatus.NOT_APPLICABLE,
            GateStatus.PASSED,
            GateStatus.PASSED,
        ]
        assert report.outcomes[0].reason == _EXACT_K["otherwise"]

    def test_assembly_refuses_an_outcome_that_disagrees_with_the_conditions(self):
        manifest = self._conditional()
        registry = {"exported_nonzero": _binding("exported_nonzero")}
        (ran,) = evaluate_entries(
            manifest,
            ["t_exact_k"],
            EvidenceContext(),
            registry=registry,
            conditions={"exact_k": True, "frozen_support": True},
        )
        (exempt,) = evaluate_entries(
            manifest,
            ["t_exact_k"],
            EvidenceContext(),
            registry=registry,
            conditions={"exact_k": False, "frozen_support": True},
        )

        with pytest.raises(ValueError, match="does not apply on this run"):
            assemble_phase_report(
                manifest,
                "build.end",
                [ran],
                conditions={"exact_k": False, "frozen_support": False},
            )
        with pytest.raises(ValueError, match="applies on this run"):
            assemble_phase_report(
                manifest,
                "build.end",
                [exempt],
                conditions={"exact_k": True, "frozen_support": False},
            )

    def test_unreached_cannot_name_an_exempt_entry(self):
        manifest = self._conditional()
        registry = {"support": _binding("support", passes=False)}
        conditions = {"exact_k": False, "frozen_support": True}
        (blocker,) = evaluate_entries(
            manifest,
            ["t_frozen"],
            EvidenceContext(),
            registry=registry,
            conditions=conditions,
        )

        with pytest.raises(ValueError, match="does not apply on this run"):
            assemble_phase_report(
                manifest,
                "build.end",
                [blocker],
                blocked_by="t_frozen",
                unreached=["t_exact_k", "t_always"],
                release_candidate=True,
                conditions=conditions,
            )
        report = assemble_phase_report(
            manifest,
            "build.end",
            [blocker],
            blocked_by="t_frozen",
            unreached=["t_always"],
            release_candidate=True,
            conditions=conditions,
        )
        assert [outcome.status for outcome in report.outcomes] == [
            GateStatus.NOT_APPLICABLE,
            GateStatus.FAILED,
            GateStatus.UNREACHED,
        ]

    def test_record_phase_refuses_a_carried_phase_under_other_conditions(
        self, tmp_path
    ):
        manifest = self._conditional()
        registry = {
            "exported_nonzero": _binding("exported_nonzero"),
            "support": _binding("support"),
            "nonconstant_columns": _binding("nonconstant_columns"),
        }
        carried = gate_phase_report_payload(
            evaluate_phase(
                manifest,
                "build.end",
                EvidenceContext(),
                registry=registry,
                conditions={"exact_k": True, "frozen_support": True},
            ),
            gates=manifest,
        )
        run = _run(
            tmp_path,
            manifest,
            registry,
            conditions={"exact_k": False, "frozen_support": True},
        )
        run.run_phase("build.preflight", EvidenceContext())

        with pytest.raises(ValueError, match="does not apply on this run"):
            run.record_phase(gate_phase_report_from_payload(carried, gates=manifest))

    def test_carried_outcomes_must_agree_with_the_runs_conditions(self, tmp_path):
        manifest = self._conditional()
        registry = {"exported_nonzero": _binding("exported_nonzero")}
        (ran,) = evaluate_entries(
            manifest,
            ["t_exact_k"],
            EvidenceContext(),
            registry=registry,
            conditions={"exact_k": True, "frozen_support": True},
        )
        (exempt,) = evaluate_entries(
            manifest,
            ["t_exact_k"],
            EvidenceContext(),
            registry=registry,
            conditions={"exact_k": False, "frozen_support": True},
        )
        without = _run(
            tmp_path,
            manifest,
            registry,
            conditions={"exact_k": False, "frozen_support": True},
        )
        with_exact_k = _run(
            tmp_path,
            manifest,
            registry,
            conditions={"exact_k": True, "frozen_support": True},
        )

        with pytest.raises(ValueError, match="does not apply on this run"):
            without.carry_outcomes([ran])
        with pytest.raises(ValueError, match="applies on this run"):
            with_exact_k.carry_outcomes([exempt])
        assert dict(without.stage_outcomes) == {}
        assert dict(with_exact_k.stage_outcomes) == {}
        # An outcome that agrees with the run is held.
        assert without.carry_outcomes([exempt]) == (exempt,)
        assert with_exact_k.carry_outcomes([ran]) == (ran,)

    def test_the_report_and_attestation_record_the_conditions(self, tmp_path):
        run = _run(
            tmp_path,
            self._conditional(),
            {},
            conditions={"frozen_support": False, "exact_k": False},
        )
        assert dict(run.conditions) == {"exact_k": False, "frozen_support": False}

        run.run_phase("build.preflight", EvidenceContext())

        report = _report(tmp_path)
        assert report["conditions"] == {"exact_k": False, "frozen_support": False}
        assert report["attestation"]["conditions"] == report["conditions"]
        assert "waivers" not in report
        assert "waivers" not in report["attestation"]

    def test_a_run_without_conditions_keeps_its_report_shape(self, tmp_path):
        run = _run(
            tmp_path,
            _manifest([_entry("t_gate")]),
            {"exported_nonzero": _binding("exported_nonzero")},
        )

        run.run_phase("build.preflight", EvidenceContext())

        report = _report(tmp_path)
        for record in (report, report["attestation"]):
            assert "conditions" not in record
            assert "waivers" not in record


# ---------------------------------------------------------------------------
# Waivers
# ---------------------------------------------------------------------------


class TestWaivers:
    def _waivable(self) -> GatesManifest:
        return _manifest(
            [
                _entry("t_waivable", waivable=True),
                _entry("t_strict", check="nonconstant_columns"),
                _entry(
                    "t_diagnostic",
                    check="support",
                    criticality="diagnostic",
                    waivable=True,
                ),
            ]
        )

    @pytest.mark.parametrize(
        ("waivers", "error", "message"),
        [
            ({"t_unknown": ["--allow-x"]}, ValueError, "does not declare"),
            ({"t_strict": ["--allow-x"]}, ValueError, "not declared waivable"),
            ({"t_waivable": []}, ValueError, "at least one non-empty"),
            ({"t_waivable": ["--allow-x", " "]}, ValueError, "at least one non-empty"),
            ({"t_waivable": "--allow-x"}, TypeError, "sequence of flags"),
            ([("t_waivable", ["--allow-x"])], TypeError, "map entry ids"),
        ],
    )
    def test_a_waiver_names_a_waivable_entry_with_its_flags(
        self, tmp_path, waivers, error, message
    ):
        with pytest.raises(error, match=message):
            _run(tmp_path, self._waivable(), {}, waivers=waivers)

    def test_a_waived_measured_failure_is_recorded_and_does_not_block(self, tmp_path):
        run = _run(
            tmp_path,
            self._waivable(),
            {
                "exported_nonzero": _binding("exported_nonzero", passes=False),
                "nonconstant_columns": _binding("nonconstant_columns"),
                "support": _binding("support"),
            },
            waivers={"t_waivable": ("--allow-x",)},
        )
        assert dict(run.waivers) == {"t_waivable": ("--allow-x",)}

        run.run_phase("build.preflight", EvidenceContext())
        run.run_phase("build.end", EvidenceContext())

        assert run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT) is False
        report = _report(tmp_path)
        assert report["gates"]["t_waivable"]["status"] == "failed"
        assert report["gates"]["t_waivable"]["failures"] == ["exported_nonzero failed"]
        # Recorded as failed, and the waiver lets the report ship, as an allow
        # flag lets a build go on today.
        assert report["shippable"] is True
        assert report["blocked_at_phase"] is None
        assert report["waivers"] == {"t_waivable": ["--allow-x"]}
        assert report["attestation"]["waivers"] == report["waivers"]

    @pytest.mark.parametrize(
        "binding",
        [
            _binding("exported_nonzero", raises=RuntimeError("no column")),
            FunctionBinding(
                name="exported_nonzero",
                gate=lambda: GateResult(name="other", passed=False, failures=("x",)),
            ),
            FunctionBinding(name="exported_nonzero", gate=lambda: "not a result"),
            FunctionBinding(
                name="exported_nonzero",
                gate=lambda: GateResult(name="exported_nonzero", passed=True),
                evidence=_unattestable,
            ),
            FunctionBinding(
                name="exported_nonzero",
                gate=lambda: GateResult(
                    name="exported_nonzero", passed=False, failures=("measured",)
                ),
                evidence=_unattestable,
            ),
        ],
        ids=[
            "raises",
            "misnamed",
            "not_a_result",
            "passed_unattestable_evidence",
            "failed_unattestable_evidence",
        ],
    )
    def test_a_waived_gate_that_could_not_measure_still_blocks(self, tmp_path, binding):
        run = _run(
            tmp_path,
            self._waivable(),
            {
                "exported_nonzero": binding,
                "nonconstant_columns": _binding("nonconstant_columns"),
                "support": _binding("support"),
            },
            waivers={"t_waivable": ("--allow-x",)},
        )
        run.run_phase("build.preflight", EvidenceContext())
        run.run_phase("build.end", EvidenceContext())

        with pytest.raises(GateBatteryBlockedError) as blocked:
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("t_waivable",)
        assert _report(tmp_path)["shippable"] is False

    def test_a_failed_gate_whose_evidence_cannot_be_hashed_says_so(self, tmp_path):
        # The canonical JSON refuses NaN, so this evidence has no digest.
        binding = FunctionBinding(
            name="exported_nonzero",
            gate=lambda: GateResult(
                name="exported_nonzero",
                passed=False,
                failures=("2 columns are all zero",),
                details={"zero_columns": ["x", "y"]},
            ),
            evidence=lambda context, parameters: {"total": float("nan")},
        )
        run = _run(
            tmp_path,
            self._waivable(),
            {
                "exported_nonzero": binding,
                "nonconstant_columns": _binding("nonconstant_columns"),
                "support": _binding("support"),
            },
        )
        run.run_phase("build.preflight", EvidenceContext())
        report = run.run_phase("build.end", EvidenceContext())

        outcome = report.outcomes[0]
        assert outcome.status is GateStatus.FAILED
        assert outcome.evidence_sha256 is None
        details = dict(outcome.result.details)
        assert details["zero_columns"] == ["x", "y"]
        assert details["evidence_error"]["type"] == "ValueError"
        assert outcome.result.failures[0] == "2 columns are all zero"
        assert outcome.result.failures[1].startswith(
            "Gate failed and its evidence could not be attested: ValueError"
        )
        with pytest.raises(GateBatteryBlockedError) as blocked:
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("t_waivable",)
        written = _report(tmp_path)
        assert written["shippable"] is False
        assert written["gates"]["t_waivable"]["status"] == "failed"
        assert "evidence_error" in written["gates"]["t_waivable"]["details"]
        assert "t_waivable" not in written["evidence_sha256"]

    def test_a_waived_failure_ships_only_once_its_phase_is_recorded(self, tmp_path):
        manifest = _manifest([_entry("t_waivable", waivable=True)])
        run = _run(
            tmp_path,
            manifest,
            {"exported_nonzero": _binding("exported_nonzero", passes=False)},
            waivers={"t_waivable": ("--allow-x",)},
        )
        run.run_phase("build.preflight", EvidenceContext())
        (waived,) = run.evaluate_entries(["t_waivable"], EvidenceContext())
        assert waived.status is GateStatus.FAILED
        assert run.report_payload()["shippable"] is False

        run.record_phase(assemble_phase_report(manifest, "build.end", [waived]))

        assert run.report_payload()["shippable"] is True

    def test_a_failure_on_a_waivable_entry_the_run_does_not_waive_blocks(
        self, tmp_path
    ):
        run = _run(
            tmp_path,
            self._waivable(),
            {
                "exported_nonzero": _binding("exported_nonzero", passes=False),
                "nonconstant_columns": _binding("nonconstant_columns"),
                "support": _binding("support"),
            },
        )
        run.run_phase("build.preflight", EvidenceContext())
        run.run_phase("build.end", EvidenceContext())

        with pytest.raises(GateBatteryBlockedError) as blocked:
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("t_waivable",)
        assert _report(tmp_path)["shippable"] is False

    def test_a_waiver_does_not_excuse_absent_evidence(self, tmp_path):
        run = _run(
            tmp_path,
            self._waivable(),
            {
                "nonconstant_columns": _binding("nonconstant_columns"),
                "support": _binding("support"),
            },
            waivers={"t_waivable": ("--allow-x",)},
        )
        run.run_phase("build.preflight", EvidenceContext())
        run.run_phase("build.end", EvidenceContext())

        with pytest.raises(GateBatteryBlockedError) as blocked:
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("t_waivable",)

    def test_an_unwaived_failure_still_blocks_beside_a_waived_one(self, tmp_path):
        run = _run(
            tmp_path,
            self._waivable(),
            {
                "exported_nonzero": _binding("exported_nonzero", passes=False),
                "nonconstant_columns": _binding("nonconstant_columns", passes=False),
                "support": _binding("support", passes=False),
            },
            waivers={"t_waivable": ("--allow-x",), "t_diagnostic": ("--allow-y",)},
        )
        run.run_phase("build.preflight", EvidenceContext())
        run.run_phase("build.end", EvidenceContext())

        with pytest.raises(GateBatteryBlockedError) as blocked:
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("t_strict",)

    def test_blocking_outcomes_take_the_waived_entries(self):
        manifest = self._waivable()
        outcomes = evaluate_phase(
            manifest,
            "build.end",
            EvidenceContext(),
            registry={
                "exported_nonzero": _binding("exported_nonzero", passes=False),
                "nonconstant_columns": _binding("nonconstant_columns", passes=False),
            },
        ).outcomes

        def ids(**kwargs) -> list[str]:
            return [
                outcome.entry.id
                for outcome in blocking_outcomes(
                    outcomes, release_candidate=False, **kwargs
                )
            ]

        assert ids() == ["t_waivable", "t_strict"]
        assert ids(waived=("t_waivable",)) == ["t_strict"]
        with pytest.raises(TypeError, match="not one string"):
            ids(waived="t_waivable")

    def test_the_run_blocks_stage_outcomes_under_its_own_waivers(self, tmp_path):
        run = _run(
            tmp_path,
            self._waivable(),
            {
                "exported_nonzero": _binding("exported_nonzero", passes=False),
                "nonconstant_columns": _binding("nonconstant_columns"),
            },
            waivers={"t_waivable": ("--allow-x",)},
        )

        outcomes = run.evaluate_entries(["t_waivable", "t_strict"], EvidenceContext())

        assert run.blocking_outcomes(outcomes) == ()

    def test_an_early_block_cannot_name_a_waived_entry(self):
        manifest = self._waivable()
        (waived,) = evaluate_entries(
            manifest,
            ["t_waivable"],
            EvidenceContext(),
            registry={"exported_nonzero": _binding("exported_nonzero", passes=False)},
        )

        with pytest.raises(ValueError, match="the run waives it"):
            assemble_phase_report(
                manifest,
                "build.end",
                [waived],
                blocked_by="t_waivable",
                unreached=["t_strict", "t_diagnostic"],
                release_candidate=True,
                waived=("t_waivable",),
            )

    def test_record_phase_refuses_a_stop_named_for_a_waived_entry(self, tmp_path):
        manifest = self._waivable()
        registry = {"exported_nonzero": _binding("exported_nonzero", passes=False)}
        run = _run(tmp_path, manifest, registry, waivers={"t_waivable": ("--allow-x",)})
        run.run_phase("build.preflight", EvidenceContext())
        (waived,) = run.evaluate_entries(["t_waivable"], EvidenceContext())
        # Assembled as an unwaived run would have stopped.
        stopped = assemble_phase_report(
            manifest,
            "build.end",
            [waived],
            blocked_by="t_waivable",
            unreached=["t_strict", "t_diagnostic"],
            release_candidate=True,
        )

        with pytest.raises(ValueError, match="none of its outcomes blocks"):
            run.record_phase(stopped)


# ---------------------------------------------------------------------------
# Waivers of entries the run's conditions exempt
# ---------------------------------------------------------------------------


class TestWaiversOfExemptEntries:
    """A waiver of an entry that does not apply on the run excuses nothing, so
    the run checks it and then drops it: it neither acts nor is recorded."""

    def _conditional_waivable(self) -> GatesManifest:
        return _manifest(
            [
                _entry("t_exact_k", applies_when=_EXACT_K, waivable=True),
                _entry("t_exact_k_strict", check="support", applies_when=_EXACT_K),
                _entry("t_waivable", check="nonconstant_columns", waivable=True),
            ]
        )

    def _registry(self, *, failing: tuple[str, ...] = ()) -> dict:
        return {
            gate: _binding(gate, passes=gate not in failing)
            for gate in ("exported_nonzero", "support", "nonconstant_columns")
        }

    def test_a_waiver_of_an_entry_whose_condition_is_false_is_dropped(self, tmp_path):
        run = _run(
            tmp_path,
            self._conditional_waivable(),
            self._registry(),
            conditions={"exact_k": False},
            waivers={"t_exact_k": ("--allow-x",)},
        )
        assert dict(run.waivers) == {}

        for phase in ("build.preflight", "build.end"):
            run.run_phase(phase, EvidenceContext())
            assert run.enforce(phase, mode=BlockingMode.BLOCKS_ARTIFACT) is False

        report = _report(tmp_path)
        assert report["gates"]["t_exact_k"]["status"] == "not_applicable"
        assert report["shippable"] is True
        assert report["conditions"] == {"exact_k": False}
        # Every waiver was dropped, so neither record carries the key.
        assert "waivers" not in report
        assert "waivers" not in report["attestation"]

    def test_the_same_waiver_is_kept_when_the_condition_is_true(self, tmp_path):
        run = _run(
            tmp_path,
            self._conditional_waivable(),
            self._registry(failing=("exported_nonzero",)),
            conditions={"exact_k": True},
            waivers={"t_exact_k": ("--allow-x",)},
        )
        assert dict(run.waivers) == {"t_exact_k": ("--allow-x",)}

        for phase in ("build.preflight", "build.end"):
            run.run_phase(phase, EvidenceContext())
            assert run.enforce(phase, mode=BlockingMode.BLOCKS_ARTIFACT) is False

        report = _report(tmp_path)
        assert report["gates"]["t_exact_k"]["status"] == "failed"
        assert report["shippable"] is True
        assert report["waivers"] == {"t_exact_k": ["--allow-x"]}
        assert report["attestation"]["waivers"] == report["waivers"]

    def test_only_the_waivers_whose_entry_applies_are_recorded(self, tmp_path):
        run = _run(
            tmp_path,
            self._conditional_waivable(),
            self._registry(failing=("nonconstant_columns",)),
            conditions={"exact_k": False},
            waivers={"t_exact_k": ("--allow-x",), "t_waivable": ("--allow-y",)},
        )
        assert dict(run.waivers) == {"t_waivable": ("--allow-y",)}

        run.run_phase("build.preflight", EvidenceContext())
        run.run_phase("build.end", EvidenceContext())

        assert run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT) is False
        report = _report(tmp_path)
        assert report["waivers"] == {"t_waivable": ["--allow-y"]}
        assert report["attestation"]["waivers"] == report["waivers"]

    def test_dropping_a_waiver_changes_no_verdict_and_no_report(self, tmp_path):
        # t_waivable fails unwaived and blocks; the dropped waiver of the
        # exempt entry changes neither that nor anything in the report.
        def blocked_report(directory, **kwargs) -> dict:
            run = _run(
                directory,
                self._conditional_waivable(),
                self._registry(failing=("nonconstant_columns",)),
                conditions={"exact_k": False},
                **kwargs,
            )
            run.run_phase("build.preflight", EvidenceContext())
            run.run_phase("build.end", EvidenceContext())
            with pytest.raises(GateBatteryBlockedError) as blocked:
                run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
            assert blocked.value.blocking_gate_ids == ("t_waivable",)
            return _report(directory)

        dropped = blocked_report(
            tmp_path / "dropped", waivers={"t_exact_k": ("--allow-x",)}
        )
        unwaived = blocked_report(tmp_path / "unwaived")

        assert dropped == unwaived
        assert dropped["shippable"] is False

    @pytest.mark.parametrize(
        ("waivers", "message"),
        [
            ({"t_exact_k_strict": ("--allow-x",)}, "not declared waivable"),
            ({"t_unknown": ("--allow-x",)}, "does not declare"),
            ({"t_exact_k": ()}, "at least one non-empty"),
        ],
    )
    def test_a_waiver_is_checked_before_it_is_dropped(self, tmp_path, waivers, message):
        with pytest.raises(ValueError, match=message):
            _run(
                tmp_path,
                self._conditional_waivable(),
                self._registry(),
                conditions={"exact_k": False},
                waivers=waivers,
            )
