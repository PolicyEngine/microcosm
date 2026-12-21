"""UK weighted-integrity gates: input-mass parity + QRF tail concentration.

Increment 4 of the UK parity plan (#609): both gates reuse the shared
implementations in ``microcosm.build.gates`` and add the national-table
evidence plumbing plus the universal reviewed-exclusion discipline
(mandatory reason, dormant reported, stale fails).
"""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from microcosm.build import input_mass_policy
from microcosm.build.uk_runtime.national_frame import (
    UK_LINEAGE_IDENTIFIER_COLUMNS,
    uk_national_frame,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.spi_support import (
    FRS_ONLY_SPI_FILL_PERSON_COLUMNS,
    SPI_INCOME_QRF_OUTPUT_COLUMNS,
)
from microcosm.build.uk_runtime.weighted_integrity import (
    UK_CURRENT_BUILD_REFERENCE,
    UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
    UK_INPUT_MASS_REFERENCE_REGISTRY,
    UK_INPUT_MASS_SKIPPED_COLUMNS,
    UKInputMassParityPolicy,
    UKInputMassReference,
    UKInputMassReferenceDescriptor,
    UKReviewedExclusion,
    coerce_input_mass_reference_registry,
    coerce_reviewed_exclusions,
    load_uk_input_mass_reference,
    load_uk_local_area_support_exclusion_register,
    load_uk_reference_scoped_exclusion_register,
    load_uk_reviewed_exclusion_register,
    uk_default_input_mass_reviewed_exclusions,
    uk_input_mass_carriers,
    uk_input_mass_parity_gate,
    uk_input_mass_totals,
    uk_qrf_tail_concentration_columns,
)
from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN

#: A synthetic approval window. The gates compare it with the real date when a
#: test passes no ``now``, so a real-looking window (it was 2026-08-10 to
#: 2027-02-10) would fail those tests once it lapsed, as the UK build
#: fixture's did on 2026-10-04 (microcosm#1103). Expiry itself is tested with
#: explicit dates.
SYNTHETIC_EXPIRY = "2099-12-31"


def _entry(reason: str, *, expires_on: str = SYNTHETIC_EXPIRY) -> dict[str, str]:
    """A valid schema-2 approval receipt around the fixture's reason."""

    return {
        "reason": reason,
        "approved_by": "test-reviewer",
        "adjudication": "microcosm#610",
        "approved_on": "2026-08-10",
        "expires_on": expires_on,
    }


def _frame(
    *,
    n: int = 4,
    weights: list[float] | np.ndarray | None = None,
    person_columns: dict[str, object] | None = None,
):
    if weights is None:
        weights = np.ones(n, dtype=float)
    household_ids = np.arange(1, n + 1, dtype=np.int64)
    person = {
        "person_id": np.arange(101, 101 + n, dtype=np.int64),
        "person_household_id": household_ids,
        "person_benunit_id": np.arange(201, 201 + n, dtype=np.int64),
        "employment_income": np.arange(1, n + 1, dtype=float),
    }
    person.update(person_columns or {})
    return uk_national_frame(
        person=pd.DataFrame(person),
        benunit=pd.DataFrame({"benunit_id": np.arange(201, 201 + n, dtype=np.int64)}),
        household=pd.DataFrame(
            {
                "household_id": household_ids,
                "household_weight": np.asarray(weights, dtype=float),
                "council_tax": np.full(n, 10.0),
            }
        ),
        time_period="2023",
    )


REFERENCE_BUILD = "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e"
REFERENCE_LABEL = f"microcosm-uk-2024-25-national@{REFERENCE_BUILD}"


def _reference(totals, **overrides) -> UKInputMassReference:
    fields = {
        "filename": "microcosm_uk_2024_25.h5",
        "revision": REFERENCE_BUILD,
        "sha256": "9" * 64,
        "vintage": "2024_25",
        "label": REFERENCE_LABEL,
    }
    fields.update(overrides)
    return UKInputMassReference(totals=totals, **fields)


def _descriptor(**overrides) -> UKInputMassReferenceDescriptor:
    fields = {
        "name": "current_build",
        "filename": "microcosm_uk_2024_25.h5",
        "revision": REFERENCE_BUILD,
        "sha256": "9" * 64,
        "vintage": "2024_25",
        "totals_sha256": "8" * 64,
        "scope_note": "Seeded scoped-reference note.",
    }
    fields.update(overrides)
    return UKInputMassReferenceDescriptor(**fields)


def _policy(**overrides) -> UKInputMassParityPolicy:
    fields = {
        "relative_tolerance": 0.5,
        "minimum_reference_total": 0.0,
        # Within a 0.5 tolerance a drop past 0.5 already fails; 1.0 adds none.
        "maximum_relative_drop": 1.0,
    }
    fields.update(overrides)
    return UKInputMassParityPolicy(**fields)


def _synthetic_input_mass_gate(*args, **kwargs):
    """Exercise gate semantics with small totals, outside the licensed pin."""

    kwargs.setdefault("descriptor", _descriptor())
    with patch.object(
        input_mass_policy,
        "validate_input_mass_reference_for_descriptor",
        return_value=None,
    ):
        return uk_input_mass_parity_gate(*args, **kwargs)


def test_frame_totals_broadcast_household_weights_by_membership() -> None:
    frame = _frame(weights=[2.0, 1.0, 1.0, 1.0])

    totals = uk_input_mass_totals(frame)

    # person values 1..4 under weights [2,1,1,1] -> 2 + 2 + 3 + 4.
    assert totals["employment_income"] == 11.0
    assert totals["council_tax"] == 50.0
    assert "household_weight" not in totals
    assert "person_household_id" not in totals


def test_memberless_benunits_are_refused_at_frame_construction() -> None:
    """The old table helper refused memberless benunits itself; that refusal
    moved to the construction seam (#611 A4) — a benunit no person references
    is unrepresentable as a Frame, so the totals can never see one."""

    with pytest.raises(ValueError, match="referenced by no person"):
        uk_national_frame(
            person=pd.DataFrame(
                {
                    "person_id": [101],
                    "person_household_id": [1],
                    "person_benunit_id": [201],
                }
            ),
            benunit=pd.DataFrame({"benunit_id": [201, 999]}),
            household=pd.DataFrame({"household_id": [1], "household_weight": [1.0]}),
            time_period="2023",
        )


def test_benunit_spans_are_refused_at_frame_construction() -> None:
    """A benunit's members must share a household, regardless of weights."""

    def spanning_frame(household_weights: list[float]):
        return uk_national_frame(
            person=pd.DataFrame(
                {
                    "person_id": [101, 102],
                    "person_household_id": [1, 2],
                    "person_benunit_id": [201, 201],
                    "employment_income": [1.0, 2.0],
                }
            ),
            benunit=pd.DataFrame({"benunit_id": [201]}),
            household=pd.DataFrame(
                {
                    "household_id": [1, 2],
                    "household_weight": household_weights,
                }
            ),
            time_period="2023",
        )

    for household_weights in ([2.0, 3.0], [2.0, 2.0]):
        with pytest.raises(
            ValueError,
            match=(
                r"each benunit must belong to exactly one household; "
                r"split benunit id\(s\): \[201\]"
            ),
        ):
            spanning_frame(household_weights)


def test_validate_uk_national_frame_rechecks_benunit_nesting() -> None:
    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [101, 102, 103],
                "person_household_id": [1, 1, 2],
                "person_benunit_id": [201, 201, 202],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [201, 202]}),
        household=pd.DataFrame(
            {"household_id": [1, 2], "household_weight": [1.0, 1.0]}
        ),
        time_period="2023",
    )
    person = frame.table("person")
    person.loc[1, "person_household_id"] = 2
    frame = frame.replace_tables(person=person)

    with pytest.raises(
        ValueError,
        match=(
            r"each benunit must belong to exactly one household; "
            r"split benunit id\(s\): \[201\]"
        ),
    ):
        validate_uk_national_frame(frame)


def test_zeroed_input_column_fails_by_name_at_any_tolerance() -> None:
    frame = _frame(person_columns={"employment_income": [0.0, 0.0, 0.0, 0.0]})
    reference = _reference({"employment_income": 10.0})

    gate = _synthetic_input_mass_gate(
        uk_input_mass_totals(frame),
        reference,
        policy=_policy(relative_tolerance=1e9),
    )

    assert gate.name == "input_mass_parity"
    assert not gate.passed
    assert "employment_income" in gate.failures[0]
    assert "mass is zero" in gate.failures[0]


def test_material_mass_loss_fails_and_within_tolerance_passes() -> None:
    reference = _reference({"employment_income": 10.0})
    lost = _synthetic_input_mass_gate(
        {"employment_income": 0.01},
        reference,
        policy=_policy(),
    )
    kept = _synthetic_input_mass_gate(
        {"employment_income": 9.0, "pension_income": 5.0},
        reference,
        policy=_policy(),
    )

    assert not lost.passed
    assert "-99.9%" in lost.failures[0]
    assert kept.passed
    # Candidate-only columns are reported, never failed.
    assert kept.details["candidate_only_columns"] == ["pension_income"]


def test_input_mass_reference_identity_is_recorded() -> None:
    reference = _reference({"employment_income": 10.0})

    gate = _synthetic_input_mass_gate(
        {"employment_income": 10.0},
        reference,
        policy=_policy(),
    )

    assert gate.details["reference_identity"] == {
        "filename": "microcosm_uk_2024_25.h5",
        "revision": REFERENCE_BUILD,
        "sha256": "9" * 64,
        "vintage": "2024_25",
    }
    assert gate.details["reference_label"] == REFERENCE_LABEL


def test_the_descriptor_is_made_from_the_reference_itself() -> None:
    """The spec names the kind; the identity and totals digest the gate checks
    are the reference build's own (microcosm#1095)."""

    reference = _reference({"employment_income": 1.0})
    descriptor = UK_CURRENT_BUILD_REFERENCE.descriptor_for(reference)

    assert descriptor.identity == reference.identity
    gate = uk_input_mass_parity_gate(
        {"employment_income": 1.0}, reference, descriptor=descriptor, policy=_policy()
    )
    assert gate.passed
    other = _reference({"employment_income": 2.0})
    with pytest.raises(ValueError, match="reference totals must match the reviewed"):
        uk_input_mass_parity_gate(
            {"employment_income": 1.0}, other, descriptor=descriptor, policy=_policy()
        )
    with pytest.raises(ValueError, match="names no build"):
        UK_CURRENT_BUILD_REFERENCE.descriptor_for(
            _reference({"employment_income": 1.0}, label=None)
        )


def test_input_mass_exclusion_discipline_live_stale_dormant() -> None:
    reason = "Seeded reviewed loss for the fixture."
    reference = _reference({"employment_income": 10.0, "tiny_layer": 0.5})
    policy = _policy(
        minimum_reference_total=1.0,
        reviewed_exclusions={
            "employment_income": _entry(reason),
            "tiny_layer": _entry(reason),
            "never_shipped": _entry(reason),
        },
    )

    live = _synthetic_input_mass_gate(
        {"employment_income": 0.0},
        reference,
        policy=policy,
    )
    stale = _synthetic_input_mass_gate(
        {"employment_income": 10.0},
        reference,
        policy=policy,
    )

    # A live exclusion suppresses the zeroed-column failure and is recorded.
    assert live.passed
    assert live.details["reviewed_exclusions"]["employment_income"] == reason
    # Below-floor and absent-from-reference entries are dormant, not failing.
    assert live.details["dormant_exclusions"] == [
        "never_shipped",
        "tiny_layer",
    ]
    # A column now within tolerance is a rotted register entry and fails.
    assert not stale.passed
    assert stale.details["stale_exclusions"] == ["employment_income"]
    assert "Stale reviewed input-mass exclusions" in stale.failures[0]


def test_input_mass_policy_and_reference_validation() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        _policy(relative_tolerance=-0.1)
    with pytest.raises(ValueError, match="reason must be a non-empty string"):
        _policy(reviewed_exclusions={"employment_income": _entry("  ")})
    with pytest.raises(ValueError, match="lowercase sha256"):
        _reference({"employment_income": 1.0}, sha256="nope")
    with pytest.raises(ValueError, match="non-empty mapping"):
        _reference({})
    with pytest.raises(ValueError, match="finite"):
        _reference({"employment_income": float("nan")})
    with pytest.raises(ValueError, match="non-empty, trimmed column names"):
        _policy(reviewed_exclusions={1: _entry("Seeded invalid name.")})
    with pytest.raises(TypeError, match="must be an object with fields"):
        _policy(reviewed_exclusions={"employment_income": None})


def test_input_mass_reference_registry_coercion_is_closed_world() -> None:
    coerced = coerce_input_mass_reference_registry(
        {"current_build": UK_CURRENT_BUILD_REFERENCE.spec_payload()}, label="fixture"
    )

    assert coerced == dict(UK_INPUT_MASS_REFERENCE_REGISTRY)
    extra = {**UK_CURRENT_BUILD_REFERENCE.spec_payload(), "unexpected": "x"}
    with pytest.raises(ValueError, match="must be exactly"):
        coerce_input_mass_reference_registry({"current_build": extra}, label="fixture")
    # A reference pinned by file identity, as the enhanced FRS was, is refused.
    pinned = {
        "identity": {
            "filename": "a.h5",
            "revision": "r",
            "sha256": "0" * 64,
            "vintage": "v",
        },
        "totals_sha256": "0" * 64,
        "scope_note": "pinned",
    }
    with pytest.raises(ValueError, match="no longer accepted"):
        coerce_input_mass_reference_registry(
            {"efrs-post-calibration": pinned}, label="fixture"
        )


def test_qrf_surface_is_derived_from_the_source_manifest() -> None:
    from microcosm.build.uk_runtime.hmrc_source_contract import (
        uk_hmrc_weighted_qrf_output_columns,
    )

    declared = uk_hmrc_weighted_qrf_output_columns()

    # Stage-1 outputs come first and match the executable runtime surface;
    # stage-2 declares the FRS-only fill columns minus reviewed absences.
    assert declared[: len(SPI_INCOME_QRF_OUTPUT_COLUMNS)] == (
        SPI_INCOME_QRF_OUTPUT_COLUMNS
    )
    assert set(declared[len(SPI_INCOME_QRF_OUTPUT_COLUMNS) :]) <= set(
        FRS_ONLY_SPI_FILL_PERSON_COLUMNS
    )
    assert len(declared) == len(set(declared))


def test_qrf_columns_check_every_declared_output_regardless_of_density() -> None:
    n = 6
    dense = np.full(n, 5.0)  # 100% nonzero: the US 5% cutoff would skip it.
    frame = _frame(n=n, person_columns={"self_employment_income": dense})

    values, weights, surface = uk_qrf_tail_concentration_columns(frame)

    assert "self_employment_income" in values
    assert values["self_employment_income"].shape == (n,)
    assert weights["self_employment_income"].shape == (n,)
    assert surface["checked_columns"] == ["self_employment_income"]
    assert "density_filter" in surface
    # Declared outputs the fixture does not carry are reported, not invented.
    assert "dividend_income" in surface["absent_columns"]
    # The 59 declared outputs (since microcosm#1095, stage 2's trading_loss and
    # six owner-manager inputs, and stage 1's two loss draws, which the stage
    # moves into loss_relief and drops, so a frame never carries them), less
    # the thirteen spi_benefit_coherence replaces on every SPI-channel row
    # (microcosm#1100; contributory ESA since B10); they hold no forest draw.
    assert surface["declared_qrf_outputs"] == 46
    assert surface["superseded_by_spi_benefit_coherence"] == [
        "income_support_reported",
        "working_tax_credit_reported",
        "child_tax_credit_reported",
        "sda_reported",
        "iidb_reported",
        "afcs_reported",
        "bsp_reported",
        "war_widows_pension_reported",
        "widowed_parents_allowance_reported",
        "jsa_contrib_reported",
        "jsa_income_reported",
        "esa_contrib_reported",
        "esa_income_reported",
    ]
    assert not set(surface["superseded_by_spi_benefit_coherence"]) & set(values)


def test_the_superseded_columns_are_the_coherence_stage_declaration() -> None:
    """The gate reads the stage's declaration, which names the same columns
    the stage's transform zeroes and restores."""

    from microcosm.build.uk_runtime.hmrc_source_contract import (
        uk_spi_coherence_superseded_columns,
    )
    from microcosm.build.uk_runtime.spi_benefit_coherence import (
        SPI_RESTORED_REPORT_COLUMNS,
        SPI_WITHIN_LIMIT_REPORT_COLUMNS,
        SPI_ZEROED_REPORT_COLUMNS,
    )

    assert uk_spi_coherence_superseded_columns() == (
        *SPI_ZEROED_REPORT_COLUMNS,
        *SPI_RESTORED_REPORT_COLUMNS,
        *SPI_WITHIN_LIMIT_REPORT_COLUMNS,
    )


def test_release_lines_scope_a_receipt_without_moving_unscoped_payloads() -> None:
    plain = coerce_reviewed_exclusions({"x": _entry("r")}, label="t")["x"]
    # Unscoped receipts keep the pre-scope payload, so pinned digests hold.
    assert set(plain.policy_payload()) == set(_entry("r"))
    assert plain.applies_on("local") and plain.applies_on(None)

    scoped = coerce_reviewed_exclusions(
        {"x": {**_entry("r"), "release_lines": ["national"]}}, label="t"
    )["x"]
    assert scoped.policy_payload()["release_lines"] == ["national"]
    assert scoped.applies_on("national") and not scoped.applies_on("local")
    # A scoped entry fails closed where no line is declared.
    assert not scoped.applies_on(None)

    for bad in ([], ["regional"], ["local", "local"], "national"):
        with pytest.raises(ValueError, match="release_lines"):
            coerce_reviewed_exclusions(
                {"x": {**_entry("r"), "release_lines": bad}}, label="t"
            )
    with pytest.raises(ValueError, match="optionally with"):
        coerce_reviewed_exclusions({"x": {**_entry("r"), "scope": "x"}}, label="t")


def test_committed_exclusion_registers_load() -> None:
    input_mass = load_uk_reference_scoped_exclusion_register(
        None,
        resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
    )

    # The enhanced-FRS reference's three entries (dfe_education_spending,
    # property_wealth, tax_free_savings_income) retired with it
    # (microcosm#1095); entries are now signed for one reference build: the
    # gross receipts microcosm#1550 stops writing, against both current builds.
    assert {label: set(entries) for label, entries in input_mass.items()} == {
        "microcosm-uk-2024-25-dense@uk-local-candidate-f100-s42-20261107T173210Z-38605444": {
            "self_employment_gross_receipts"
        },
        "microcosm-uk-2024-25-national@uk-frs-calibration-attempt-20261107T020434Z-eeb6093e": {
            "self_employment_gross_receipts"
        },
        # microcosm#1765: the pooled local line's reported tax credits, and
        # the lineage ids whose skip in input mass (microcosm#931) this
        # reference predates.
        "microcosm-uk-2024-25-dense@uk-local-candidate-f100-s42-20261123T075147Z-7081d968": {
            "benunit_build_id",
            "benunit_source_id",
            "child_tax_credit_reported",
            "household_build_id",
            "household_source_id",
            "person_build_id",
            "person_source_id",
            "source_household_id",
            "working_tax_credit_reported",
        },
    }
    assert uk_default_input_mass_reviewed_exclusions() is (
        uk_default_input_mass_reviewed_exclusions()
    )


def test_local_area_support_register_loads_both_schema3_blocks() -> None:
    loaded = load_uk_local_area_support_exclusion_register(None)
    assert set(loaded["exclusions"]) == {
        "constituency/S14000027",
        "local_authority/E06000053",
        "local_authority/E09000001",
        "local_authority/S12000013",
        "local_authority/S12000023",
        "local_authority/S12000027",
    }
    assert set(loaded["bound_despite_support_floor"]) == {"census_households"}
    approval = loaded["bound_despite_support_floor"]["census_households"]
    assert approval.approved_by == "juaristi22"
    # Renewed on 2026-11-27 with the two areas' exclusions (microcosm#1736).
    assert approval.approved_on == "2026-11-27"
    assert approval.expires_on == "2027-02-27"


@pytest.mark.parametrize(
    ("code", "name"),
    [("S12000023", "Orkney Islands"), ("S12000027", "Shetland Islands")],
)
def test_the_islands_are_pre_signed_gate_only_on_the_local_line(
    code: str, name: str
) -> None:
    # microcosm#1301: Orkney and Shetland missed the local-authority support
    # floor on every build measured for the release, so they are signed before
    # the first build. The entries are gate-only (the generator defers nothing
    # for them) and scoped to the local line, the evidence that earned them.
    record = load_uk_local_area_support_exclusion_register(None)["exclusions"][
        f"local_authority/{code}"
    ]
    assert record.release_lines == ("local",)
    assert record.applies_on("local") is True
    assert record.applies_on("national") is False
    assert record.approved_by == "juaristi22"
    assert record.approved_on == "2026-10-16"
    assert record.expires_on == "2027-02-15"
    assert "microcosm#1301" in record.adjudication
    assert f"{name} ({code})" in record.reason
    assert "Gate-only" in record.reason
    assert "signed-deferred" not in record.reason
    # The reason names the builds, never the area's support figures: once the
    # code and the cited builds are taken out no number is left.
    residue = record.reason
    for cited in (code, "K=25", "K=15", "60,000", "100,000", "95,000", "#1301"):
        residue = residue.replace(cited, "")
    assert not any(character.isdigit() for character in residue), residue


def test_local_area_support_register_refuses_schema2(tmp_path) -> None:
    path = tmp_path / "local-area.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "description": "stale shape",
                "exclusions": {},
                "bound_despite_support_floor": {},
            }
        )
    )
    with pytest.raises(ValueError, match="schema_version must be 3"):
        load_uk_local_area_support_exclusion_register(path)


def test_register_loader_rejects_missing_reasons_and_bad_schema(tmp_path) -> None:
    bad_reason = tmp_path / "register.json"
    bad_reason.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "description": "Seeded register.",
                "exclusions": {"person.x": _entry("")},
            }
        )
    )
    legacy_schema = tmp_path / "schema.json"
    legacy_schema.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "description": "Seeded register.",
                "exclusions": {},
            }
        )
    )
    bad_expiry = tmp_path / "expiry.json"
    bad_expiry.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "description": "Seeded register.",
                "exclusions": {
                    "person.x": _entry(
                        "Seeded reversed dates.", expires_on="2026-08-09"
                    )
                },
            }
        )
    )
    bad_date = tmp_path / "date.json"
    bad_date.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "description": "Seeded register.",
                "exclusions": {
                    "person.x": _entry("Seeded bad date.", expires_on="soon")
                },
            }
        )
    )

    with pytest.raises(ValueError, match="reason must be a non-empty string"):
        load_uk_reviewed_exclusion_register(
            bad_reason,
            resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
        )
    with pytest.raises(ValueError, match="schema_version must be 2"):
        load_uk_reviewed_exclusion_register(
            legacy_schema,
            resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
        )
    with pytest.raises(ValueError, match="expires_on must be after approved_on"):
        load_uk_reviewed_exclusion_register(
            bad_expiry,
            resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
        )
    with pytest.raises(ValueError, match="must be an ISO date"):
        load_uk_reviewed_exclusion_register(
            bad_date,
            resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
        )


def test_reference_scoped_register_loader_validates_schema3(tmp_path) -> None:
    good = tmp_path / "schema3.json"
    good.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "description": "Seeded scoped register.",
                "references": {
                    "efrs-post-calibration": {
                        "person.x": _entry("Seeded scoped reason.")
                    },
                    "future-reference": {},
                },
            }
        )
    )

    loaded = load_uk_reference_scoped_exclusion_register(
        good, resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE
    )

    assert set(loaded) == {"efrs-post-calibration", "future-reference"}
    assert loaded["efrs-post-calibration"]["person.x"].reason == (
        "Seeded scoped reason."
    )

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(
        '{"schema_version":3,"description":"x","references":'
        '{"efrs-post-calibration":{},"efrs-post-calibration":{}}}'
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_uk_reference_scoped_exclusion_register(
            duplicate, resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE
        )

    bad_receipt = tmp_path / "bad-receipt.json"
    bad_receipt.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "description": "Seeded scoped register.",
                "references": {
                    "efrs-post-calibration": {"person.x": _entry("")},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="reason must be a non-empty string"):
        load_uk_reference_scoped_exclusion_register(
            bad_receipt, resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE
        )


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (
            '{"schema_version":2,"description":"x","exclusions":'
            '{"person.x":"first","person.x":null}}',
            "duplicate JSON key",
        ),
        (
            '{"schema_version":2,"description":"x","exclusions":{"person.x":null}}',
            "must be an object with fields",
        ),
        (
            '{"schema_version":2,"description":"x",'
            '"exclusions":{"person.x":{"ticket":"610"}}}',
            "fields must be exactly",
        ),
        (
            '{"schema_version":2,"description":"x","exclusions":'
            '{"person.x":"a plain schema-1 reason"}}',
            "must be an object with fields",
        ),
        (
            '{"schema_version":2,"description":"x","exclusions":{"person.x":7}}',
            "must be an object with fields",
        ),
        (
            '{"schema_version":2,"description":"x","exclusions":[[1,"reason"]]}',
            "'exclusions' object",
        ),
        ("null", "JSON object"),
        ('{"schema_version":2', "malformed JSON"),
    ],
)
def test_register_loader_rejects_malformed_or_coerced_entries(
    tmp_path,
    raw: str,
    match: str,
) -> None:
    path = tmp_path / "register.json"
    path.write_text(raw, encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=match):
        load_uk_reviewed_exclusion_register(
            path,
            resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
        )


def test_uk_totals_are_the_shared_helper_minus_exported_weight_columns() -> None:
    """The UK wrapper must not reinvent the shared numeric semantics.

    One frame through both helpers: per-column weighted totals must be
    identical. The in-build UK carrier no longer persists the exported
    ``household_weight`` column, so the wrapper's removal is a compatibility
    no-op on carrier Frames; export materialization remains the boundary that
    writes the column from the typed vector.
    Anchored to a hand computation once, so the wrapper is pinned to the
    shared semantics rather than merely to itself.
    """

    from microcosm.build.input_mass import input_mass_totals

    weights = np.array([2.0, 5.0])
    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [101, 102, 103],
                "person_household_id": [1, 1, 2],
                "person_benunit_id": [201, 201, 202],
                "employment_income": [30_000.0, np.nan, 12_000.0],
                "is_disabled": pd.array([True, False, pd.NA], dtype="boolean"),
                "occupation": ["a", "b", "c"],  # strings are skipped
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [201, 202]}),
        household=pd.DataFrame(
            {
                "household_id": [1, 2],
                "household_weight": weights,
                "council_tax": [900.0, 1_500.0],
            }
        ),
        time_period="2023",
    )

    shared_totals = input_mass_totals(frame)
    uk_totals = uk_input_mass_totals(frame)

    assert "household_weight" not in frame.table("household")
    assert "household_weight" not in shared_totals
    assert uk_totals == shared_totals
    # NaN fills to 0, booleans total weighted True mass, weights broadcast
    # through membership — asserted against hand computation once.
    assert uk_totals["employment_income"] == 30_000.0 * 2.0 + 12_000.0 * 5.0
    assert uk_totals["is_disabled"] == 2.0
    assert uk_totals["council_tax"] == 900.0 * 2.0 + 1_500.0 * 5.0
    assert "occupation" not in uk_totals


def test_uk_input_mass_gate_is_the_shared_gate_plus_recorded_identity() -> None:
    """Without exclusions the UK wrapper must reproduce the US gate verbatim.

    Same failure lines, same verdict, same details — the UK result may only
    add the reference identity, the (empty) stale/dormant register fields
    the #609 discipline requires, and the drop limit (microcosm#1095), which
    at 1.0 adds no failure on top of the shared gate. The UK declares the
    columns its input mass never totals (microcosm#931).
    """

    from microcosm.build.gates import input_mass_parity_gate

    candidate = {
        "employment_income": 0.0,  # the #278 signature
        "pension_income": 4.0,  # -60% drift
        "new_layer": 7.0,  # candidate-only
    }
    reference = _reference(
        {
            "employment_income": 10.0,
            "pension_income": 10.0,
            "tiny": 0.5,  # below the floor
        }
    )
    policy = _policy(relative_tolerance=0.5, minimum_reference_total=1.0)

    shared = input_mass_parity_gate(
        candidate,
        reference.totals,
        candidate_name="uk_release_candidate",
        reference_name=reference.filename,
        relative_tolerance=policy.relative_tolerance,
        minimum_reference_total=policy.minimum_reference_total,
        structural_columns=UK_INPUT_MASS_SKIPPED_COLUMNS,
    )
    ported = _synthetic_input_mass_gate(candidate, reference, policy=policy)

    assert ported.name == shared.name == "input_mass_parity"
    assert ported.passed == shared.passed
    assert ported.failures == shared.failures
    shared_details = dict(shared.details)
    assert {
        key: value for key, value in ported.details.items() if key in shared_details
    } == shared_details
    assert set(ported.details) - set(shared_details) == {
        "stale_exclusions",
        "dormant_exclusions",
        "expired_exclusions",
        "premature_exclusions",
        "exclusions_evaluated_on",
        "reference",
        "reference_scope_note",
        "reference_identity",
        "reference_label",
        "withheld_thin_columns",
        "unjudged_thin_reference_columns",
        "maximum_relative_drop",
        "excess_drops",
    }
    assert ported.details["excess_drops"] == []


def test_input_mass_reference_round_trips_the_cut_schema(tmp_path) -> None:
    path = tmp_path / "input_mass_reference.json"
    payload = {
        "schema_version": 2,
        "kind": "uk_input_mass_reference",
        "label": REFERENCE_LABEL,
        "identity": {
            "filename": "microcosm_uk_2024_25.h5",
            "revision": REFERENCE_BUILD,
            "sha256": "9" * 64,
            "vintage": "2024_25",
        },
        "totals": {"employment_income": 10.5},
        "carriers": {"employment_income": 7},
    }
    path.write_text(json.dumps(payload))

    reference = load_uk_input_mass_reference(path)

    assert reference.label == REFERENCE_LABEL
    assert reference.revision == REFERENCE_BUILD
    assert dict(reference.totals) == {"employment_income": 10.5}
    assert dict(reference.carriers) == {"employment_income": 7}
    for broken, message in (
        ({"schema_version": 1}, "retired with microcosm#1095"),
        ({"label": "microcosm-uk-2024-25-national@other"}, "does not name the build"),
        ({"carriers": None}, "'carriers' objects"),
    ):
        path.write_text(json.dumps({**payload, **broken}))
        with pytest.raises(ValueError, match=message):
            load_uk_input_mass_reference(path)


def test_input_mass_reference_reads_the_record_since_the_baseline(tmp_path) -> None:
    """Round 2 of the review of microcosm#1574: the columns that left the
    chain come with it, each with why, its last ratio and its last build."""

    path = tmp_path / "input_mass_reference.json"
    gone = {"reason": "thin", "last_ratio": 0.4, "last_build": REFERENCE_LABEL}
    since = {
        "baseline": REFERENCE_LABEL,
        "ratios": {"employment_income": 1.0},
        "left": {"gift_aid": gone},
    }
    payload = {
        "schema_version": 2,
        "kind": "uk_input_mass_reference",
        "label": REFERENCE_LABEL,
        "identity": {
            "filename": "microcosm_uk_2024_25.h5",
            "revision": REFERENCE_BUILD,
            "sha256": "9" * 64,
            "vintage": "2024_25",
        },
        "totals": {"employment_income": 10.5},
        "carriers": {"employment_income": 7},
        "since_baseline": since,
    }
    path.write_text(json.dumps(payload))

    assert load_uk_input_mass_reference(path).since_baseline == since
    for left in (
        {"gift_aid": {**gone, "reason": "vanished"}},
        {"gift_aid": {**gone, "last_ratio": -1.0}},
        # A column is in the chain or has left it, never both.
        {"employment_income": gone},
        None,
    ):
        broken = {**since, "left": left}
        path.write_text(json.dumps({**payload, "since_baseline": broken}))
        with pytest.raises(ValueError, match="columns that left the chain"):
            load_uk_input_mass_reference(path)


def test_carriers_count_source_households_not_rows() -> None:
    """Clones repeat their source household; a person counts its household's."""

    household_ids = np.arange(1, 5, dtype=np.int64)
    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": np.arange(101, 105, dtype=np.int64),
                "person_household_id": household_ids,
                "person_benunit_id": np.arange(201, 205, dtype=np.int64),
                "employment_income": np.arange(1, 5, dtype=float),
                "rare_flag": np.array([True, True, False, False]),
            }
        ),
        benunit=pd.DataFrame({"benunit_id": np.arange(201, 205, dtype=np.int64)}),
        household=pd.DataFrame(
            {
                "household_id": household_ids,
                "household_weight": np.ones(4),
                "council_tax": np.full(4, 10.0),
                # Two clones of one source household, and two others.
                "household_source_id": np.array([7, 7, 8, 9], dtype=np.int64),
                # The true source each floor counts (microcosm#931).
                "source_household_id": np.array([7, 7, 8, 9], dtype=np.int64),
            }
        ),
        time_period="2023",
    )

    carriers = uk_input_mass_carriers(frame)

    assert carriers["rare_flag"] == 1
    assert carriers["employment_income"] == 3
    assert carriers["council_tax"] == 3


def test_lineage_identifiers_are_not_input_mass() -> None:
    """Renumbering copy rows moves no total and no carrier count (microcosm#931).

    The copy id table renumbers copy rows, so a weighted sum of their build
    ids, source ids or true sources means nothing. The shared helper skips
    the true source for every country and sums the UK's own build and source
    ids unless told; the UK names those, so it skips each of them as it skips
    entity ids.
    """

    from microcosm.build.input_mass import input_mass_totals

    def frame(offset: int):
        household_ids = np.arange(1, 5, dtype=np.int64)
        person_ids = np.arange(101, 105, dtype=np.int64)
        benunit_ids = np.arange(201, 205, dtype=np.int64)
        return uk_national_frame(
            person=pd.DataFrame(
                {
                    "person_id": person_ids,
                    "person_household_id": household_ids,
                    "person_benunit_id": benunit_ids,
                    "person_build_id": person_ids + offset,
                    "person_source_id": person_ids + offset,
                    "employment_income": np.arange(1, 5, dtype=float),
                }
            ),
            benunit=pd.DataFrame(
                {
                    "benunit_id": benunit_ids,
                    "benunit_build_id": benunit_ids + offset,
                    "benunit_source_id": benunit_ids + offset,
                }
            ),
            household=pd.DataFrame(
                {
                    "household_id": household_ids,
                    "household_weight": np.full(4, 2.0),
                    "council_tax": np.full(4, 10.0),
                    "household_build_id": household_ids + offset,
                    "household_source_id": household_ids + offset,
                    "source_household_id": np.array([7, 7, 8, 9], dtype=np.int64),
                }
            ),
            time_period="2023",
        )

    identifiers = set(UK_LINEAGE_IDENTIFIER_COLUMNS)
    base, renumbered = frame(0), frame(10**11)

    assert len(identifiers) == 6
    shared = set(input_mass_totals(base))
    assert identifiers <= shared
    assert "source_household_id" not in shared
    for helper in (uk_input_mass_totals, uk_input_mass_carriers):
        assert not (identifiers | {"source_household_id"}) & set(helper(base))
        assert helper(renumbered) == helper(base)
    totals = uk_input_mass_totals(base)
    assert totals == {"employment_income": 2.0 * 10.0, "council_tax": 4 * 2.0 * 10.0}
    assert uk_input_mass_carriers(base) == {"employment_income": 3, "council_tax": 3}


#: The lineage columns a reference resolved before input mass skipped them
#: (29 Nov 2026) still totals and counts: each entity's build id and source
#: id, and the true source.
_PRE_SKIP_LINEAGE_COLUMNS = (*UK_LINEAGE_IDENTIFIER_COLUMNS, SOURCE_HOUSEHOLD_ID_COLUMN)
_SKIPPED = sorted(UK_INPUT_MASS_SKIPPED_COLUMNS)
_MASS = st.floats(min_value=-1e15, max_value=1e15)


@example(
    # The dense build of 4-5 Dec 2026 against a dense reference resolved on
    # 23 Nov: the candidate's totals and carriers leave the lineage columns
    # out, the reference's hold all seven, and the gate failed each as absent.
    candidate_skipped={},
    reference_skipped=dict.fromkeys(_PRE_SKIP_LINEAGE_COLUMNS, 1e15),
    candidate_skipped_carriers={},
    reference_skipped_carriers=dict.fromkeys(_PRE_SKIP_LINEAGE_COLUMNS, 40),
    excluded=frozenset(),
)
@given(
    candidate_skipped=st.dictionaries(st.sampled_from(_SKIPPED), _MASS),
    reference_skipped=st.dictionaries(st.sampled_from(_SKIPPED), _MASS),
    candidate_skipped_carriers=st.dictionaries(
        st.sampled_from(_SKIPPED), st.integers(0, 4)
    ),
    reference_skipped_carriers=st.dictionaries(
        st.sampled_from(_SKIPPED), st.integers(0, 4)
    ),
    excluded=st.frozensets(st.sampled_from(_SKIPPED)),
)
def test_no_check_compares_a_column_uk_input_mass_skips(
    candidate_skipped,
    reference_skipped,
    candidate_skipped_carriers,
    reference_skipped_carriers,
    excluded,
) -> None:
    """A column UK input mass never totals is no finding, on either side.

    The candidate's totals leave out ``UK_INPUT_MASS_SKIPPED_COLUMNS``; a
    reference resolved before the lineage columns joined them still holds
    theirs (microcosm#931). Whichever side carries one, with any total, any
    carrier count and any exclusion naming it, the gate passes as it does
    with neither side carrying it. Only ``skipped_structural_columns``
    names it. A baseline chain that holds one records it as left, absent.
    """

    measured = {"employment_income": 10.0, "council_tax": 40.0}
    measured_carriers = {"employment_income": 9, "council_tax": 9}
    chain = {
        "baseline": REFERENCE_LABEL,
        "ratios": dict.fromkeys((*measured, *_PRE_SKIP_LINEAGE_COLUMNS), 1.0),
        "left": {},
    }
    # A zero drop limit fails any loss of a compared column.
    policy = _policy(
        maximum_relative_drop=0.0,
        reviewed_exclusions={name: _entry("Seeded exclusion.") for name in excluded},
    )

    def gate(skipped, reference_extra, carriers, reference_carriers):
        return _synthetic_input_mass_gate(
            {**measured, **skipped},
            _reference(
                {**measured, **reference_extra},
                carriers={**measured_carriers, **reference_carriers},
                since_baseline=chain,
            ),
            policy=policy,
            candidate_carriers={**measured_carriers, **carriers},
        )

    carried = gate(
        candidate_skipped,
        reference_skipped,
        candidate_skipped_carriers,
        reference_skipped_carriers,
    )
    neither = gate({}, {}, {}, {})

    assert carried.passed and not carried.failures
    assert carried.details["skipped_structural_columns"] == sorted(
        {*candidate_skipped, *reference_skipped}
    )
    assert neither.details["skipped_structural_columns"] == []
    for details in (carried.details, neither.details):
        left = details["since_baseline"]["left"]
        assert set(left) == set(_PRE_SKIP_LINEAGE_COLUMNS)
        assert {entry["reason"] for entry in left.values()} == {"absent"}

    def without_names(details):
        return {
            key: value
            for key, value in details.items()
            if key != "skipped_structural_columns"
        }

    assert without_names(carried.details) == without_names(neither.details)


def test_expired_exclusion_stops_suppressing_and_names_its_receipt() -> None:
    """Honored through expires_on; strictly after it, renew-or-remove fails."""

    from datetime import date

    reason = "Seeded reviewed loss for the fixture."
    reference = _reference({"employment_income": 10.0})
    policy = _policy(
        minimum_reference_total=1.0,
        reviewed_exclusions={
            "employment_income": _entry(reason, expires_on="2027-02-10")
        },
    )
    candidate = {"employment_income": 0.0}

    honored = _synthetic_input_mass_gate(
        candidate, reference, policy=policy, now=date(2027, 2, 10)
    )
    expired = _synthetic_input_mass_gate(
        candidate, reference, policy=policy, now=date(2027, 2, 11)
    )

    assert honored.passed
    assert honored.details["expired_exclusions"] == []
    assert honored.details["exclusions_evaluated_on"] == "2027-02-10"
    assert not expired.passed
    assert expired.details["expired_exclusions"] == ["employment_income"]
    assert any(
        "renew the adjudication or remove the entries" in failure
        and "test-reviewer" in failure
        and "microcosm#610" in failure
        for failure in expired.failures
    )


def test_premature_exclusion_never_suppresses_and_names_its_receipt() -> None:
    """A receipt approved in the future is not yet an approval: before its
    approved_on the entry must not suppress (adversarial-review finding — a
    typo'd future year would have silently suppressed for years)."""

    from datetime import date

    reason = "Seeded reviewed loss for the fixture."
    reference = _reference({"employment_income": 10.0})
    policy = _policy(
        minimum_reference_total=1.0,
        reviewed_exclusions={"employment_income": _entry(reason)},
    )
    candidate = {"employment_income": 0.0}

    premature = _synthetic_input_mass_gate(
        candidate, reference, policy=policy, now=date(2026, 8, 9)
    )
    in_force = _synthetic_input_mass_gate(
        candidate, reference, policy=policy, now=date(2026, 8, 10)
    )

    assert in_force.passed
    assert in_force.details["premature_exclusions"] == []
    assert not premature.passed
    assert premature.details["premature_exclusions"] == ["employment_income"]
    # The underlying zero-mass failure fires (no suppression) AND the
    # receipt-context failure names the effective date.
    assert any(
        "not yet in force" in failure and "takes force 2026-08-10" in failure
        for failure in premature.failures
    )
    assert len(premature.failures) >= 2


def test_receipt_dates_must_be_canonical_and_fields_trimmed() -> None:
    """fromisoformat also accepts compact and week-date forms, and padded
    strings pass a bare non-empty check — but the raw values are sealed
    into the policy digest, so two spellings of one receipt must not mint
    two digests (adversarial-review finding, verified on Python 3.13)."""

    for compact in ("20270210", "2027-W06-3"):
        with pytest.raises(ValueError, match="must be an ISO date"):
            UKReviewedExclusion(
                reason="r",
                approved_by="a",
                adjudication="microcosm#610",
                approved_on="2026-08-10",
                expires_on=compact,
            )
    with pytest.raises(ValueError, match="surrounding whitespace"):
        UKReviewedExclusion(
            reason="r",
            approved_by=" padded ",
            adjudication="microcosm#610",
            approved_on="2026-08-10",
            expires_on="2027-02-10",
        )
