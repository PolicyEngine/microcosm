"""Tests split from packages/microcosm-build/tests/test_us_stored_input_register.py."""

# ruff: noqa: F403, F405
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from microcosm.build.us_runtime import acs_local_coverage_anchors
from microcosm.build.us_runtime.acs_local_coverage_anchors import (
    acs_local_aca_reported_true_anchor,
)
from microcosm.build.us_runtime.county_vintage import COUNTY_FIPS_2023_COLUMN
from microcosm.data import contract  # noqa: E402
from microcosm.data.contract import (  # noqa: E402
    US_FISCAL_STORED_INPUTS_STAGE,
    US_STORED_INPUTS_EVIDENCE_FILE,
    US_STORED_INPUTS_EVIDENCE_KEY,
    stored_input_evidence_manifest_block,
)
from microcosm.data.stored_inputs import (  # noqa: E402
    _US_ENTITIES,
    CertifiedEngine,
    undefined_stored_inputs,
)
from test_support.microcosm_build.us_stored_input_register import *


def _aca_anchors() -> dict[str, str]:
    """The ACA take-up flag -> the anchor column the ACS local lane's staging
    writes for it, named from the manifest (microcosm#1720, #1985)."""

    return {
        flag: acs_local_aca_reported_true_anchor(flag)
        for flag in (
            acs_local_coverage_anchors._ANCHOR_OUTPUT,
            acs_local_coverage_anchors._UNSUBSIDIZED_OUTPUT,
        )
    }


def test_the_register_spells_the_us_entities_in_schema_order():
    assert _US_ENTITIES == tuple(US_SCHEMA.entities)


def test_every_register_entry_is_a_named_producer_column():
    """The register is exactly the four support provenance columns and the
    base-spine tag of every US entity, the pooled-source provenance columns,
    microunit's filing-status construction column, the PUF capital-gains tail
    provenance columns, the ACS-native acs_ amounts and acs_pums's puma_geoid
    alias, the auxiliary attainment class, and the two ACA take-up anchors the
    ACS local lane's staging writes. policyengine-us 2.145.3 defines the
    tax-unit role, the parent ids and the federal student loan inputs as
    engine inputs, so they left it."""

    support = {
        column(entity)
        for entity in US_SCHEMA.entities
        for column in (
            support_source_id_column,
            support_channel_column,
            support_clone_index_column,
            spine_source_id_column,
            spine_column,
        )
    }
    tail = {
        puf_tail.PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_DONOR_SYNTHETIC_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_DONOR_FILING_STATUS_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_DONOR_AGI_BAND_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_TRANSFER_WEIGHT_COLUMN,
    }
    construction = {TAX_UNIT_FILING_STATUS_COLUMN}

    assert set(US_STORED_NON_VARIABLE_COLUMNS) == (
        support
        | set(_POOLED_SOURCE_PROVENANCE_COLUMNS)
        | construction
        | tail
        | _ACS_NATIVE_AMOUNTS
        | {"puma_geoid"}
        | {COUNTY_FIPS_2023_COLUMN}
        | {US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN}
        | set(_aca_anchors().values())
    )
    assert not set(US_STORED_NON_VARIABLE_COLUMNS) & {
        _TAX_UNIT_ROLE_COLUMN,
        *US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS,
        *US_SCF_EDUCATION_DEBT_OUTPUT_COLUMNS,
    }
    assert len(_ACS_NATIVE_AMOUNTS) == 6
    # 56 entries before policyengine-us 2.145.3 defined seven of them
    # (the role, the two parent ids, the four student loan inputs), plus
    # the auxiliary attainment class and the two ACA take-up anchors.
    assert len(US_STORED_NON_VARIABLE_COLUMNS) == 56 - 7 + 1 + 2


def test_every_register_reason_names_where_its_column_comes_from():
    expected_owner = {
        **{
            column(entity): "microcosm.build.us_runtime.support_provenance"
            for entity in US_SCHEMA.entities
            for column in (
                support_source_id_column,
                support_channel_column,
                support_clone_index_column,
                spine_source_id_column,
            )
        },
        **{
            spine_column(entity): "microcosm.build.us_runtime.base_pool.spine_column"
            for entity in US_SCHEMA.entities
        },
        **{
            column: "_POOLED_SOURCE_PROVENANCE_COLUMNS"
            for column in _POOLED_SOURCE_PROVENANCE_COLUMNS
        },
        **{column: "_ACS_NATIVE_INPUT_CONTRACTS" for column in _ACS_NATIVE_AMOUNTS},
        "puma_geoid": "microcosm.build.us_runtime.acs_pums",
        COUNTY_FIPS_2023_COLUMN: "microcosm.build.us_runtime.county_vintage",
        TAX_UNIT_FILING_STATUS_COLUMN: (
            "microcosm.frame.units.TAX_UNIT_FILING_STATUS_COLUMN"
        ),
        US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN: (
            "microcosm.build.us_runtime.educational_attainment"
        ),
        **{
            anchor: "microcosm.build.us_runtime.acs_local_coverage_anchors"
            for anchor in _aca_anchors().values()
        },
    }
    for column, owner in expected_owner.items():
        assert owner in US_STORED_NON_VARIABLE_COLUMNS[column], column
    for column in US_STORED_NON_VARIABLE_COLUMNS:
        if column.startswith("puf_capital_gains_tail_"):
            assert (
                "microcosm.build.us_runtime.puf_capital_gains_tail"
                in US_STORED_NON_VARIABLE_COLUMNS[column]
            )


def test_the_aca_anchor_reasons_name_the_take_up_each_anchors():
    """Each ACA anchor's reason names the take-up flag the manifest assigns
    from it, the materialize stage that reads it, and the ACS items it comes
    from; the two flags have two distinct anchors."""

    anchors = _aca_anchors()
    assert set(anchors) == {
        "takes_up_aca_if_eligible",
        "takes_up_unsubsidized_aca_marketplace",
    }
    assert len(set(anchors.values())) == 2
    for flag, anchor in anchors.items():
        reason = US_STORED_NON_VARIABLE_COLUMNS[anchor]
        assert f"the anchor of {flag}." in reason, anchor
        assert f"aca_marketplace_inputs manifest stage's {flag}" in reason, anchor
        assert "microcosm.build.us_runtime.acs_local_aca_take_up" in reason, anchor
        assert "ACS HINS2" in reason and "HIMRKS" in reason, anchor
        assert "donor rows are not written" in reason, anchor


def test_the_acs_native_reasons_name_what_the_build_does_with_them():
    """A combined ACS amount's reason lists exactly the engine inputs the ACS
    transfer predicts from it; a housing amount's reason names the inputs the
    build fills instead, and the build fills them that way."""

    by_source = {
        source: feature
        for feature, source in acs_transfer._RECIPIENT_COMBINED_SOURCES.items()
    }
    for column in _ACS_NATIVE_AMOUNTS:
        reason = US_STORED_NON_VARIABLE_COLUMNS[column]
        source_columns = _ACS_NATIVE_INPUT_CONTRACTS[column][1]
        assert f"ACS {source_columns[0]} " in reason
        assert f"times {source_columns[1]}" in reason
        if column in by_source:
            components = acs_transfer._DONOR_COMBINED_COMPONENTS[by_source[column]]
            (named,) = re.findall(r"several inputs \(([^)]*)\)", reason)
            assert sorted(named.replace(" and ", ", ").split(", ")) == sorted(
                components
            )
        else:
            assert _ACS_NATIVE_INPUT_CONTRACTS[column][0] == "household"
            assert "pre_subsidy_rent" in reason
            assert "real_estate_taxes" in reason
    assert set(by_source) < _ACS_NATIVE_AMOUNTS
    assert "pre_subsidy_rent" in acs_transfer._HOUSING_TRANSFER_TARGETS
    assert _ACS_NATIVE_INPUT_CONTRACTS["real_estate_taxes"][1][0] == "TAXAMT"


def test_puma_geoid_is_the_alias_acs_pums_writes_for_puma():
    source = Path(acs_pums.__file__).read_text()

    assert 'household["puma_geoid"] = household["ST"] + household["PUMA"]' in source
    assert 'household["puma"] = household["puma_geoid"].to_numpy()' in source


def test_the_modeled_stored_tables_add_only_the_household_weight(builder):
    stored = builder._export_stored_tables(_frame())

    assert stored["household"] == ("household_id", "household_weight")
    assert stored["person"][-1] == "age"
    assert set(stored) == set(US_SCHEMA.entities)
    assert all(
        stored[entity] == tuple(_frame().table(entity).columns)
        for entity in US_SCHEMA.entities
        if entity != "household"
    )


def test_the_frame_hdf_boundary_fallback_is_read_from_metadata(tmp_path):
    """``put_frame_table`` falls back to pandas' fixed format for a nullable
    Boolean with missing values; the check reads that layout's columns too."""

    pytest.importorskip("tables")
    from microcosm.frame.materialize import put_frame_table

    path = tmp_path / "populace_us_2024.h5"
    spm_unit = pd.DataFrame(
        {
            "spm_unit_id": [1, 2],
            "stale_flag": pd.array([True, None], dtype="boolean"),
        }
    )
    person = pd.DataFrame({"person_id": [1, 2]}, index=pd.Index([5, 6], name="x"))
    with pd.HDFStore(path, mode="w") as store:
        put_frame_table(
            store, "spm_unit", spm_unit, preferred_format="table", data_columns=True
        )
        put_frame_table(
            store, "person", person, preferred_format="table", data_columns=True
        )

    assert h5_stored_tables(path) == {
        "person": ("person_id",),
        "spm_unit": ("spm_unit_id", "stale_flag"),
    }


def test_the_modeled_stored_tables_skip_an_empty_table_like_the_writer(builder):
    tables = {
        "person": pd.DataFrame({"person_id": [1]}),
        "household": pd.DataFrame({"household_id": [1], "household_weight": [2.0]}),
        "family": pd.DataFrame({"family_id": pd.Series([], dtype="int64")}),
    }
    frame = SimpleNamespace(entities=tuple(tables), table=tables.__getitem__)

    assert builder._export_stored_tables(frame) == {
        "person": ("person_id",),
        "household": ("household_id", "household_weight"),
    }


def test_the_gate_refuses_would_claim_wic_by_name(builder, monkeypatch):
    engine = _engine(*_STRUCTURAL)
    monkeypatch.setattr(builder, "installed_us_engine", lambda: engine)

    failures, details = builder._stored_input_gate_failures(
        _frame(would_claim_wic=[True, False], person_source_id=[7, 8]),
        stage="export frame",
    )

    assert len(failures) == 1
    assert failures[0].startswith(
        "Stored model inputs failed (export frame): stored column "
        "'would_claim_wic' (person table)"
    )
    assert details["evaluated"] is True
    assert details["refused"] == ["would_claim_wic"]
    assert details["registered_non_variables"] == ["person_source_id"]
    assert details["engine"] == "policyengine-us 2.2.1"
    assert len(details["register_sha256"]) == 64


def test_the_gate_passes_the_live_name(builder, monkeypatch):
    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))

    failures, details = builder._stored_input_gate_failures(
        _frame(takes_up_wic_if_eligible=[True, False]), stage="export frame"
    )

    assert failures == []
    assert details["refused"] == []


def test_the_gate_grades_the_materialized_household_weight(builder, monkeypatch):
    """The gate grades what the writer stores, not only the frame's columns:
    an engine without ``household_weight`` refuses the column the writer adds."""

    engine = _engine(*(name for name in _STRUCTURAL if name != "household_weight"))
    monkeypatch.setattr(builder, "installed_us_engine", lambda: engine)

    failures, _ = builder._stored_input_gate_failures(_frame(), stage="export frame")

    assert [line.split("'")[1] for line in failures] == ["household_weight"]


def test_the_gate_fails_closed_without_an_engine(builder, monkeypatch):
    def missing():
        raise ImportError("No module named 'policyengine_us'")

    monkeypatch.setattr(builder, "installed_us_engine", missing)

    failures, details = builder._stored_input_gate_failures(
        _frame(), stage="export frame"
    )

    assert len(failures) == 1
    assert "cannot be imported" in failures[0]
    assert details["evaluated"] is False


def test_the_post_write_check_passes_the_verdict_the_gate_reached(
    builder, monkeypatch, tmp_path
):
    """Equal refused sets pass: a stale column the gate refused (and evidence
    mode then owned) or a clean file the gate passed."""

    refused = {"evaluated": True, "refused": ["would_claim_wic"]}
    passed = {"evaluated": True, "refused": []}

    assert _post_write_check(builder, monkeypatch, tmp_path, _STALE, refused) is None
    assert _post_write_check(builder, monkeypatch, tmp_path, _CLEAN, passed) is None


@pytest.mark.parametrize(
    ("written", "gate_refused", "named"),
    [
        # The written file refuses a column the gate never refused.
        (_STALE, [], "would_claim_wic"),
        # The gate refused a column the written file does not store, so the
        # written file refuses less: the model no longer matches the writer.
        (_CLEAN, ["would_claim_wic"], "would_claim_wic"),
        # The two refuse different columns.
        (_STALE, ["medicare_part_b_premiums"], "medicare_part_b_premiums"),
    ],
)
def test_the_post_write_check_reports_a_verdict_the_gate_did_not_reach(
    builder, monkeypatch, tmp_path, written, gate_refused, named
):
    mismatch = _post_write_check(
        builder,
        monkeypatch,
        tmp_path,
        written,
        {"evaluated": True, "refused": gate_refused},
    )

    assert mismatch is not None
    assert mismatch.startswith("Stored-input gate premise failed")
    assert named in mismatch
    assert "_export_stored_tables no longer matches" in mismatch
    # A premise failure is not a gate verdict: evidence mode cannot convert it
    # (test_evidence_mode_conversion_is_pinned_structurally keys on this text).
    assert "Release gates failed" not in mismatch


def test_the_post_write_check_grades_the_file_when_the_gate_could_not(
    builder, monkeypatch, tmp_path
):
    """In evidence mode an owned "could not evaluate" line lets the write
    happen. The written file is graded anyway: it must refuse nothing, since
    no refusal of any column was reviewed."""

    unevaluated = {"evaluated": False, "error": "KeyError: 'household'"}

    assert (
        _post_write_check(builder, monkeypatch, tmp_path, _CLEAN, unevaluated) is None
    )
    mismatch = _post_write_check(builder, monkeypatch, tmp_path, _STALE, unevaluated)
    assert mismatch is not None
    assert mismatch.startswith("Stored-input gate premise failed")
    assert "['would_claim_wic']" in mismatch
    assert "never graded them" in mismatch
    assert "KeyError: 'household'" in mismatch
    assert "Release gates failed" not in mismatch


@pytest.mark.parametrize("evaluated", [True, False])
def test_the_post_write_check_reports_a_file_it_cannot_grade(
    builder, monkeypatch, tmp_path, evaluated
):
    """An H5 the check cannot list, or an engine it cannot import, is reported
    rather than passed, whatever the gate reached."""

    from microcosm.data.stored_inputs import StoredTableLayoutError

    def unreadable(path):
        raise StoredTableLayoutError("table 'person' stores ['values_block_0']")

    def missing():
        raise ImportError("No module named 'policyengine_us'")

    pre_export = {"evaluated": evaluated, "refused": [], "error": "no engine"}
    path = tmp_path / "populace_us_2024.h5"
    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))
    monkeypatch.setattr(builder, "h5_stored_tables", unreadable)
    layout = builder._written_stored_input_verdict_mismatch(path, pre_export)
    monkeypatch.setattr(builder, "installed_us_engine", missing)
    engine = builder._written_stored_input_verdict_mismatch(path, pre_export)

    for mismatch, reason in (
        (layout, "StoredTableLayoutError"),
        (engine, "ImportError"),
    ):
        assert mismatch is not None
        assert mismatch.startswith("Stored-input gate premise failed")
        assert "cannot be graded" in mismatch
        assert reason in mismatch


def test_main_runs_the_gate_in_the_batch_and_checks_the_written_h5(builder):
    """The wiring in ``_main``, by AST structure: the gate's stage
    (``national.stored_inputs``) runs once, and its failures, when its entry
    blocks, join ``terminal_gate_failures`` unconditionally (statements of
    ``_main``'s own body, under no ``if``, loop or ``try``), before the
    batched raise's ``if terminal_gate_failures:`` block. The H5 write comes
    after that block; the written file's stage (``national.end``, run by
    ``_decide_national_checks``) and its failure lines (on a green build; a
    failed build records the failure with its release gate failures) come
    right after the write and before the build record, the only way into
    certification, where the post-export scorer opens (microcosm#1585 item
    11, PR 4a). The two entries' bindings call ``_stored_input_gate_failures``
    and ``_written_stored_input_verdict_mismatch`` (PR 3d). The behaviour of both aborts is pinned through ``_main`` itself by
    the ``stored_input_*`` modes of
    ``test_main_writes_diagnostics_before_post_calibration_gate_failure``."""

    source = Path(builder.__file__).read_text()
    tree = ast.parse(source)
    main = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )
    body = main.body

    def position(predicate, description):
        matches = [index for index, node in enumerate(body) if predicate(node)]
        assert len(matches) == 1, f"{description}: {matches}"
        return matches[0]

    def calls(node, name):
        return any(
            isinstance(inner, ast.Call)
            and (
                (isinstance(inner.func, ast.Name) and inner.func.id == name)
                or (isinstance(inner.func, ast.Attribute) and inner.func.attr == name)
            )
            for inner in ast.walk(node)
        )

    def assigned_from(node, name):
        return isinstance(node, ast.Assign) and calls(node.value, name)

    def runs_the_gates_stage(node):
        # ``<name> = _national_waiting_check("<stage>", EvidenceContext(...), ...)``
        return (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "_national_waiting_check"
            and isinstance(node.value.args[0], ast.Constant)
            and node.value.args[0].value == "national.stored_inputs"
        )

    def checks_the_written_file(node):
        # ``<lines>, <block> = _decide_national_checks(EvidenceContext(...))``
        return (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "_decide_national_checks"
        )

    def artifacts(site):
        context = body[site].value.args[-1]
        assert ast.unparse(context.func) == "EvidenceContext"
        keywords = {keyword.arg: keyword.value for keyword in context.keywords}
        mapping = keywords.pop("artifacts")
        return keywords, {
            ast.unparse(key): ast.unparse(value)
            for key, value in zip(mapping.keys, mapping.values, strict=True)
        }

    gate = position(runs_the_gates_stage, "stored-input gate stage")
    (verdict_target,) = body[gate].targets
    verdict_name = verdict_target.id
    frame, gate_artifacts = artifacts(gate)
    assert {key: ast.unparse(value) for key, value in frame.items()} == {
        "frame": "export_frame"
    }
    assert gate_artifacts["'stored_inputs_stage'"] == "US_FISCAL_STORED_INPUTS_STAGE"
    value_name = gate_artifacts["GATE_RETURN_VALUE"]
    gate_keywords = {kw.arg: ast.unparse(kw.value) for kw in body[gate].value.keywords}
    assert gate_keywords["degraded"] == "False"

    details = position(
        lambda node: (
            isinstance(node, ast.Assign)
            # Under --checks skip the stage evaluates nothing and returns no
            # details, so the build records it as skipped.
            and ast.unparse(node.value)
            == (
                f"{value_name}.value[1] if {value_name}.returned "
                "else {'evaluated': False, 'reason': 'skipped'}"
            )
        ),
        "the gate's details",
    )
    (details_target,) = body[details].targets
    details_name = details_target.id
    failures = position(
        lambda node: (
            isinstance(node, ast.Assign)
            and ast.unparse(node.value)
            == f"list({verdict_name}.verdict.failures) if {verdict_name}.blocks else []"
        ),
        "the gate's failures when its entry blocks",
    )
    (failures_target,) = body[failures].targets
    failures_name = failures_target.id

    joined = position(
        lambda node: (
            isinstance(node, ast.Expr)
            and ast.unparse(node) == f"terminal_gate_failures.extend({failures_name})"
        ),
        "unconditional join of the gate's failures",
    )
    batched = position(
        lambda node: (
            isinstance(node, ast.If)
            and ast.unparse(node.test) == "terminal_gate_failures"
            # The refusal carries its failures and writes the "Release gates
            # failed: " message itself (microcosm#1135).
            and "_BuildFailedReleaseGatesError(terminal_gate_failures)"
            in (ast.get_source_segment(source, node) or "")
        ),
        "batched pre-export raise",
    )
    write = position(
        lambda node: (
            isinstance(node, ast.Expr)
            and ast.unparse(node)
            == "release_engine.write_dataset(export_frame, dataset_path, period=PERIOD)"
        ),
        "H5 write",
    )
    premise = position(checks_the_written_file, "post-write check")
    (premise_targets,) = body[premise].targets
    premise_name = premise_targets.elts[0].id
    no_frame, premise_artifacts = artifacts(premise)
    assert not no_frame
    assert premise_artifacts == {
        "'dataset_path'": "dataset_path",
        "'pre_export_stored_inputs'": details_name,
    }
    # Green build or not, the written file's premise failure is recorded with
    # the release-gate failures, so the record is still written, marks the
    # H5 failed and the refusal names it (microcosm#1585 item 11, PR 4a; review
    # of #1672). It is listed apart as well, since no tier certifies it.
    kept = [ast.unparse(statement) for statement in body[premise + 1 : premise + 3]]
    assert kept == [
        f"artifact_integrity_failures.extend({premise_name})",
        f"terminal_gate_failures.extend({premise_name})",
    ]
    scorer = position(
        lambda node: assigned_from(node, "_write_us_build_record"),
        "build record",
    )
    assert not any(calls(node, "_open_post_export_scorer") for node in body)
    certify = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_certify_us_build"
    )
    assert calls(certify, "_open_post_export_scorer")

    assert gate < details < failures < joined < batched
    assert batched < write < premise < scorer
    assert premise == write + 1
    for runs in (runs_the_gates_stage, checks_the_written_file):
        assert sum(runs(node) for node in ast.walk(main)) == 1
    assert not calls(main, "_stored_input_gate_failures")
    assert not calls(main, "_written_stored_input_verdict_mismatch")

    # microcosm#1034: the verdict is written as gate evidence by one
    # unconditional statement right after the stale-evidence clear (so the
    # file is this run's own) and before the batched raise (so a refused run
    # keeps it too), from exactly the gate's failures and details.
    clear = position(
        lambda node: (
            isinstance(node, ast.For)
            and ast.unparse(node.iter) == "US_RELEASE_GATE_EVIDENCE_FILES.values()"
        ),
        "stale gate-evidence clear",
    )
    evidence = position(
        lambda node: (
            isinstance(node, ast.Expr)
            and calls(node, "_record_stored_inputs_gate_evidence")
        ),
        "stored-input gate evidence",
    )
    evidence_call = body[evidence].value
    assert [ast.unparse(arg) for arg in evidence_call.args] == ["release_dir"]
    assert {kw.arg: ast.unparse(kw.value) for kw in evidence_call.keywords} == {
        "failures": failures_name,
        "details": details_name,
        "telemetry": "terminal_batch_telemetry",
    }
    assert gate < joined < clear < evidence < batched
    assert evidence == clear + 1
    assert sum(calls(node, "_record_stored_inputs_gate_evidence") for node in body) == 1


# ---------------------------------------------------------------------------
# The verdict as release evidence (microcosm#1034)
# ---------------------------------------------------------------------------


class _Telemetry:
    """A telemetry sink that records attached artifacts."""

    def __init__(self):
        self.attached: list[tuple[str, Path]] = []

    def attach_artifact(self, label, path):
        self.attached.append((label, Path(path)))


def test_the_tool_binds_the_contracts_evidence_file(builder):
    """Lockstep: the registry entry the tool binds and uploads is the key and
    file the publisher requires."""
    assert (
        builder.US_RELEASE_GATE_EVIDENCE_FILES[US_STORED_INPUTS_EVIDENCE_KEY]
        == US_STORED_INPUTS_EVIDENCE_FILE
    )


@pytest.mark.parametrize(
    ("failures", "details"),
    [
        ([], {"evaluated": True, "engine": "policyengine-us 2.2.1", "refused": []}),
        (
            ["Stored model inputs failed (export frame): stored column 'x_y' ..."],
            {"evaluated": True, "engine": "policyengine-us 2.2.1", "refused": ["x_y"]},
        ),
        (
            ["Stored model inputs failed (export frame): no engine"],
            {"evaluated": False},
        ),
    ],
    ids=["passed", "refused", "not-evaluated"],
)
def test_the_evidence_file_is_the_gates_verdict(builder, tmp_path, failures, details):
    """The file carries the gate's lines and details verbatim, passes exactly
    when there are no lines, is never waived, names its stage, is written
    deterministically, and is attached to the run's telemetry."""
    telemetry = _Telemetry()

    payload = builder._record_stored_inputs_gate_evidence(
        tmp_path, failures=failures, details=details, telemetry=telemetry
    )

    path = tmp_path / US_STORED_INPUTS_EVIDENCE_FILE
    assert payload == {
        "schema_version": 1,
        "enforced": True,
        "checked_at_stage": US_FISCAL_STORED_INPUTS_STAGE,
        "stored_inputs": {
            "passed": failures == [],
            "failures": failures,
            "details": details,
        },
    }
    assert path.read_text() == json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert telemetry.attached == [(US_STORED_INPUTS_EVIDENCE_KEY, path)]
    assert builder._stored_inputs_manifest_block(
        tmp_path, dataset_sha256="d" * 64
    ) == stored_input_evidence_manifest_block(payload, dataset_sha256="d" * 64)


def _hypothesis():
    pytest.importorskip("hypothesis")
    import hypothesis
    from hypothesis import strategies as st

    return hypothesis, st


#: Columns a writer might store: engine variables, register entries, stale
#: inputs no engine here defines, and names outside the naming convention.
_ENGINE_POOL = ("age", "person_id", "household_weight", "takes_up_wic_if_eligible")
_COLUMN_POOL = (
    *_ENGINE_POOL,
    "person_source_id",
    "source_year",
    "would_claim_wic",
    "medicare_part_b_premiums",
    "A_AGE",
    "_scratch",
)


def test_property_the_publisher_accepts_the_gates_evidence_exactly_when_it_should(
    builder, tmp_path_factory
):
    """For all stored tables and engines, the evidence the tool writes from
    its own gate is a verdict the publisher accepts at the evidence tier, is
    accepted at the certified tier if and only if the gate evaluated and
    refused nothing, names as refused exactly the rule's refusal
    (undefined_stored_inputs), and projects to the manifests' block for the
    pinned H5: producer and contract agree."""
    hypothesis, st = _hypothesis()
    tables = st.dictionaries(
        st.sampled_from(_US_ENTITIES),
        st.lists(st.sampled_from(_COLUMN_POOL), max_size=5, unique=True).map(tuple),
        max_size=3,
    )

    @hypothesis.settings(max_examples=150, deadline=None)
    @hypothesis.given(
        stored=tables,
        variables=st.sets(st.sampled_from(_ENGINE_POOL)),
        version=st.sampled_from(["2.2.1", "2.3.0", "1.764.6"]),
        listable=st.booleans(),
    )
    def check(stored, variables, version, listable):
        engine = CertifiedEngine(
            label=f"policyengine-us {version}", variables=frozenset(variables)
        )

        def export_tables(frame):
            if not listable:
                raise KeyError("person")
            return stored

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(builder, "installed_us_engine", lambda: engine)
            patch.setattr(builder, "_export_stored_tables", export_tables)
            failures, details = builder._stored_input_gate_failures(
                None, stage=US_FISCAL_STORED_INPUTS_STAGE
            )
        release_dir = tmp_path_factory.mktemp("evidence")
        payload = builder._record_stored_inputs_gate_evidence(
            release_dir, failures=failures, details=details, telemetry=_Telemetry()
        )
        written = json.loads((release_dir / US_STORED_INPUTS_EVIDENCE_FILE).read_text())
        assert written == payload

        certified = contract._stored_input_evidence_payload_failures(
            written, engine_label=engine.label, evidence_tier=False
        )
        evidence = contract._stored_input_evidence_payload_failures(
            written, engine_label=engine.label, evidence_tier=True
        )

        columns = {column for names in stored.values() for column in names}
        refused = list(
            undefined_stored_inputs(columns, engine_variables=engine.variables)
        )
        assert evidence == []
        assert (certified == []) == (listable and refused == [])
        if listable:
            assert written["stored_inputs"]["details"]["refused"] == refused
        block = builder._stored_inputs_manifest_block(
            release_dir, dataset_sha256="d" * 64
        )
        assert block == stored_input_evidence_manifest_block(
            written, dataset_sha256="d" * 64
        )

    check()


def test_property_evidence_names_another_engine_and_is_refused(
    builder, tmp_path_factory
):
    """For all gate verdicts, evidence graded against one engine is refused
    against a release whose built-with engine is another: the verdict counts
    only for the engine the release records."""
    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=60, deadline=None)
    @hypothesis.given(
        graded=st.sampled_from(["2.2.1", "2.3.0"]),
        built_with=st.sampled_from(["2.2.1", "2.3.0", "1.764.6"]),
    )
    def check(graded, built_with):
        engine = CertifiedEngine(
            label=f"policyengine-us {graded}", variables=frozenset(_ENGINE_POOL)
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(builder, "installed_us_engine", lambda: engine)
            patch.setattr(builder, "_export_stored_tables", lambda frame: {})
            failures, details = builder._stored_input_gate_failures(
                None, stage=US_FISCAL_STORED_INPUTS_STAGE
            )
        payload = builder._record_stored_inputs_gate_evidence(
            tmp_path_factory.mktemp("engine"),
            failures=failures,
            details=details,
            telemetry=_Telemetry(),
        )

        verdict = contract._stored_input_evidence_payload_failures(
            payload,
            engine_label=f"policyengine-us {built_with}",
            evidence_tier=False,
        )

        assert (verdict == []) == (graded == built_with)

    check()


@pytest.mark.parametrize("error", [ImportError(), ValueError("")])
def test_an_ungraded_gate_names_its_reason_even_without_a_message(
    builder, tmp_path, error
):
    """A gate that cannot evaluate records the exception's type with its
    message, so an empty message still leaves evidence the evidence-tier
    contract accepts (it requires a non-empty reason) rather than a release
    refused on its own evidence."""

    def fail(*args, **kwargs):
        raise error

    with pytest.MonkeyPatch.context() as patch:
        if isinstance(error, ImportError):
            patch.setattr(builder, "installed_us_engine", fail)
            patch.setattr(builder, "_export_stored_tables", lambda frame: {})
        else:
            patch.setattr(builder, "_export_stored_tables", fail)
        failures, details = builder._stored_input_gate_failures(
            None, stage=US_FISCAL_STORED_INPUTS_STAGE
        )
    payload = builder._record_stored_inputs_gate_evidence(
        tmp_path, failures=failures, details=details, telemetry=_Telemetry()
    )

    assert details == {"evaluated": False, "error": f"{type(error).__name__}: "}
    assert (
        contract._stored_input_evidence_payload_failures(
            payload, engine_label="policyengine-us 2.2.1", evidence_tier=True
        )
        == []
    )


def test_the_auxiliary_columns_are_flagged_and_registered():
    """microcosm#297: an auxiliary column is a register entry whose reason says
    so, and the attainment class is the only one."""

    assert set(US_AUXILIARY_STORED_COLUMNS) == {US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN}
    for column, reason in US_AUXILIARY_STORED_COLUMNS.items():
        assert US_STORED_NON_VARIABLE_COLUMNS[column] == reason
        assert reason.startswith("Auxiliary: ")
        assert "no rule reads it" in reason
    non_auxiliary = set(US_STORED_NON_VARIABLE_COLUMNS) - set(
        US_AUXILIARY_STORED_COLUMNS
    )
    assert not any(
        US_STORED_NON_VARIABLE_COLUMNS[column].startswith("Auxiliary")
        for column in non_auxiliary
    )


_OLD_SOCIAL_SECURITY_NAMES = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
)
#: An engine that defines both names of each amount, as policyengine-us 2.180.7
#: does: an old name is refused by Microcosm's rule, not by the engine's.
_ENGINE_WITH_BOTH_NAMES = (
    *_STRUCTURAL,
    *_OLD_SOCIAL_SECURITY_NAMES,
    *(f"{name}_reported" for name in _OLD_SOCIAL_SECURITY_NAMES),
)


def _load_local_release_tool():
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location("build_us_acs_local_release", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_release_with_an_old_name(path: Path) -> Path:
    """A release H5 in the table layout, storing one old Social Security name."""

    with pd.HDFStore(path, mode="w") as store:
        store.put(
            "person",
            pd.DataFrame(
                {
                    "person_id": [1, 2],
                    "person_household_id": [1, 2],
                    "social_security_retirement": [18_000.0, 0.0],
                    "social_security_disability_reported": [0.0, 9_600.0],
                }
            ),
            format="table",
            data_columns=True,
        )
        store.put(
            "household",
            pd.DataFrame({"household_id": [1, 2], "household_weight": [1.0, 2.0]}),
            format="table",
            data_columns=True,
        )
        store.put("_time_period", pd.Series([2024]), format="table")
    return path


@pytest.mark.parametrize("check", ["national", "local"])
def test_an_old_social_security_name_is_refused(builder, monkeypatch, tmp_path, check):
    """The national release's check of its written H5 and the local-area
    release's package step refuse a file storing an old Social Security name,
    naming the ``_reported`` column to store, though the engine defines both."""

    from microcosm.data import stored_inputs

    path = _write_release_with_an_old_name(tmp_path / "release.h5")
    engine = _engine(*_ENGINE_WITH_BOTH_NAMES)
    if check == "national":
        monkeypatch.setattr(builder, "installed_us_engine", lambda: engine)
        mismatch = builder._written_stored_input_verdict_mismatch(
            path, {"evaluated": True, "refused": []}
        )
        assert mismatch is not None
        assert mismatch.startswith("Stored-input gate premise failed")
        assert "social_security_retirement" in mismatch
        assert "social_security_disability_reported" not in mismatch
    else:
        local = _load_local_release_tool()
        monkeypatch.setattr(stored_inputs, "installed_us_engine", lambda: engine)
        with pytest.raises(SystemExit) as refusal:
            local._require_stored_inputs(path)
        message = str(refusal.value)
        assert message.startswith("Refusing to package:")
        assert "'social_security_retirement' (person table)" in message
        assert "'social_security_retirement_reported'" in message


def test_the_gate_refuses_an_old_name_outside_the_person_table(builder, monkeypatch):
    """The writer renames the four amounts on the person table only; the gate
    refuses an old name stored on another table, with one line that quotes it,
    as the publisher's check of the evidence file requires."""

    monkeypatch.setattr(
        builder, "installed_us_engine", lambda: _engine(*_ENGINE_WITH_BOTH_NAMES)
    )
    frame = _frame(social_security_survivors=[0.0, 7_200.0])
    frame = Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "household": frame.table("household").assign(
                social_security_dependents=[0.0, 1.0]
            ),
        },
        US_SCHEMA,
        {"household": frame.weights_for("household")},
    )

    failures, details = builder._stored_input_gate_failures(frame, stage="export frame")

    assert details["refused"] == ["social_security_dependents"]
    assert len(failures) == 1
    assert failures[0].startswith(
        "Stored model inputs failed (export frame): stored column "
        "'social_security_dependents' (household table)"
    )
    assert "'social_security_dependents_reported'" in failures[0]
    assert (
        "social_security_survivors_reported"
        in builder._export_stored_tables(frame)["person"]
    )


def test_the_publisher_accepts_the_evidence_of_an_old_name_refusal(
    builder, monkeypatch, tmp_path
):
    """The national check's evidence file, written as the release writes it,
    passes the publisher's check of an evidence release when the check refuses
    an old name that the engine does not define either: each refused column is
    listed once, in order, with one failure line that quotes it."""

    from types import SimpleNamespace

    engine = _engine(*_STRUCTURAL)
    monkeypatch.setattr(builder, "installed_us_engine", lambda: engine)
    frame = _frame(
        would_claim_wic=[True, False], social_security_survivors=[0.0, 7_200.0]
    )
    frame = Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "household": frame.table("household").assign(
                social_security_dependents=[0.0, 1.0]
            ),
        },
        US_SCHEMA,
        {"household": frame.weights_for("household")},
    )

    failures, details = builder._stored_input_gate_failures(frame, stage="export frame")
    payload = builder._record_stored_inputs_gate_evidence(
        tmp_path,
        failures=failures,
        details=details,
        telemetry=SimpleNamespace(attach_artifact=lambda key, path: None),
    )

    assert details["refused"] == [
        "social_security_dependents",
        "social_security_survivors_reported",
        "would_claim_wic",
    ]
    assert len(failures) == 3
    assert (
        contract._stored_input_evidence_payload_failures(
            payload, engine_label=engine.label, evidence_tier=True
        )
        == []
    )


def test_the_build_lists_of_the_four_social_security_names_hold_the_same_names():
    """Three build modules list the four amounts in the order their outputs
    use; each holds exactly the names Microcosm stores as ``_reported``."""

    from microcosm.build.us_runtime import puf_support
    from microcosm.build.us_runtime.population_structure_holdout import (
        SOCIAL_SECURITY_COMPONENTS,
    )
    from microcosm.build.us_runtime.social_security_erasure_check import (
        US_SOCIAL_SECURITY_COMPONENTS,
    )
    from microcosm.data.us_stored_names import REPORTED_SOCIAL_SECURITY_NAMES

    for names in (
        SOCIAL_SECURITY_COMPONENTS,
        US_SOCIAL_SECURITY_COMPONENTS,
        puf_support.PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS,
    ):
        assert sorted(names) == sorted(REPORTED_SOCIAL_SECURITY_NAMES)
