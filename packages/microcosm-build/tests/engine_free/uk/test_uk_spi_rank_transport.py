"""The twin-conditional transport of the SPI stage-1 draw (microcosm#840)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime import spi_rank_transport as transport
from microcosm.build.uk_runtime.receipt_counts import rounded_count
from microcosm.build.uk_runtime.spi_rank_transport import (
    SPI_STAGE1_ANALOGUE_COLUMNS,
    analogue_source_columns,
    analogue_targets,
    assert_analogue_map_covers,
    cell_fold_ids,
    cross_fit_transport,
    identity_uniforms,
    observed_analogues,
    transport_uniforms,
)
from microcosm.build.uk_runtime.spi_support import SPI_INCOME_QRF_OUTPUT_COLUMNS
from microcosm.fit import fit


def test_analogue_map_names_every_stage1_output_and_refuses_drift() -> None:
    assert_analogue_map_covers(SPI_INCOME_QRF_OUTPUT_COLUMNS)
    assert set(SPI_STAGE1_ANALOGUE_COLUMNS) == set(SPI_INCOME_QRF_OUTPUT_COLUMNS)
    assert analogue_targets() == tuple(
        target
        for target in SPI_INCOME_QRF_OUTPUT_COLUMNS
        if SPI_STAGE1_ANALOGUE_COLUMNS[target] is not None
    )
    with pytest.raises(ValueError, match=r"unmapped \['hmrc_spi_new_leaf'\]"):
        assert_analogue_map_covers(
            (*SPI_INCOME_QRF_OUTPUT_COLUMNS, "hmrc_spi_new_leaf")
        )
    with pytest.raises(ValueError, match="stale"):
        assert_analogue_map_covers(SPI_INCOME_QRF_OUTPUT_COLUMNS[1:])


def test_observed_analogues_read_the_twin_and_derive_taxable_interest() -> None:
    person = pd.DataFrame(
        {column: [0.0, 5.0] for column in analogue_source_columns()},
        index=[10, 11],
    )
    # Interest outside ISAs, floored at zero (microcosm#1360).
    person["savings_interest_income"] = [70.0, -30.0]
    person["dividend_income"] = [7.0, 0.0]
    observed = observed_analogues(person)
    assert list(observed.columns) == list(analogue_targets())
    assert observed.index.tolist() == [10, 11]
    assert observed["savings_interest_income"].tolist() == [70.0, 0.0]
    assert observed["dividend_income"].tolist() == [7.0, 0.0]
    with pytest.raises(ValueError, match="missing column"):
        observed_analogues(person.drop(columns=["miscellaneous_income"]))
    person.loc[10, "property_income"] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        observed_analogues(person)


def _synthetic_frs(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encoded predictors and observed analogues of ``n`` FRS-like adults."""

    rng = np.random.default_rng(seed)
    age = rng.integers(20, 80, n).astype(float)
    has_pay = (rng.random(n) < 0.6).astype(float)
    predictors = pd.DataFrame({"age": age, "has_pay": has_pay})
    observed = pd.DataFrame(index=predictors.index)
    for target in analogue_targets():
        observed[target] = 0.0
    observed["hmrc_spi_pay"] = np.where(has_pay > 0, 15_000.0 + 400.0 * age, 0.0)
    observed["hmrc_spi_pay"] += np.where(has_pay > 0, rng.normal(0, 2_000, n), 0.0)
    observed["self_employment_income"] = np.where(
        rng.random(n) < 0.2, rng.gamma(2.0, 4_000.0, n), 0.0
    )
    observed["savings_interest_income"] = np.where(
        rng.random(n) < 0.5, rng.gamma(1.5, 300.0, n), 0.0
    )
    observed["dividend_income"] = np.where(
        rng.random(n) < 0.15, rng.gamma(2.0, 1_000.0, n), 0.0
    )
    observed["private_pension_income"] = np.where(
        age >= 60, rng.gamma(3.0, 3_000.0, n), 0.0
    )
    observed["property_income"] = np.where(
        rng.random(n) < 0.1, rng.gamma(2.0, 2_500.0, n), 0.0
    )
    observed["hmrc_spi_state_pension_income"] = np.where(age >= 66, 10_000.0, 0.0)
    observed["hmrc_spi_unemployment_benefit_income"] = np.where(
        rng.random(n) < 0.05, 2_000.0, 0.0
    )
    observed["hmrc_spi_other_social_security_income"] = np.where(
        rng.random(n) < 0.05, 1_500.0, 0.0
    )
    observed["hmrc_spi_other_income"] = np.where(rng.random(n) < 0.05, 800.0, 0.0)
    # Incapacity benefit is all zero on the FRS rows: a degenerate analogue.
    return predictors, observed


@pytest.fixture(scope="module")
def reference():
    predictors, observed = _synthetic_frs(400, seed=3)
    donor = pd.concat([predictors, observed], axis=1)
    return fit(
        donor,
        list(predictors.columns),
        list(analogue_targets()),
        weights="none",
        n_estimators=4,
        seed=5,
    )


def test_transport_locates_twins_and_keys_the_rest_on_identity(reference) -> None:
    predictors, observed = _synthetic_frs(120, seed=4)
    predictors.index = observed.index = pd.RangeIndex(500, 620)
    identities = np.arange(9_000, 9_120)
    groups = np.where(predictors["has_pay"].to_numpy() > 0, "pay", "other")
    groups[:5] = "trade"  # a group too small to report
    result = transport_uniforms(
        reference,
        encoded_recipients=predictors,
        observed=observed,
        identities=identities,
        groups=groups,
        seed=42,
    )
    outputs = set(SPI_INCOME_QRF_OUTPUT_COLUMNS)
    assert set(result.quantiles) == outputs == set(result.sign_uniforms)
    for mapping in (result.quantiles, result.sign_uniforms):
        for values in mapping.values():
            assert values.shape == (120,)
            assert ((values >= 0.0) & (values < 1.0)).all()
    # Leaves without an FRS analogue draw at the identity-keyed uniforms.
    for target in result.receipt["identity_targets"]:
        assert SPI_STAGE1_ANALOGUE_COLUMNS[target] is None
        np.testing.assert_array_equal(
            result.quantiles[target],
            identity_uniforms(identities, target=target, part="quantile", seed=42),
        )
        np.testing.assert_array_equal(
            result.sign_uniforms[target],
            identity_uniforms(identities, target=target, part="sign", seed=42),
        )
    assert "gift_aid" in result.receipt["identity_targets"]
    # The all-zero FRS analogue is degenerate and falls back to identity.
    incapacity = "hmrc_spi_incapacity_benefit_income"
    assert incapacity in result.receipt["degenerate_targets"]
    assert result.receipt["targets"][incapacity]["source"] == (
        "identity_degenerate_analogue"
    )
    assert result.receipt["targets"]["hmrc_spi_pay"]["source"] == "twin_conditional"
    assert result.receipt["targets"]["hmrc_spi_pay"]["reference_regime"] == (
        "zero_inflated_positive"
    )
    # Drawing the reference at the located uniforms gives the twins back: the
    # transport carries each twin's own standing, not a random one.
    located = {target: result.quantiles[target] for target in reference.targets}
    signs = {target: result.sign_uniforms[target] for target in reference.targets}
    drawn = reference.predict_from_uniforms(
        predictors, quantiles=located, sign_uniforms=signs
    )
    # In-sample atoms are exact; held-out values sit between atoms, so the
    # draw at the located quantile is the twin's value where the conditional
    # is strictly increasing and the nearest atom where it is flat.
    pay = observed["hmrc_spi_pay"].to_numpy()
    assert ((drawn["hmrc_spi_pay"].to_numpy() > 0) == (pay > 0)).all()
    assert np.corrcoef(drawn["hmrc_spi_pay"][pay > 0], pay[pay > 0])[0, 1] > 0.95
    # The receipt reports uniformity overall and by group, never on a group
    # under ten rows.
    kolmogorov = result.receipt["targets"]["hmrc_spi_pay"]["kolmogorov"]
    assert 0.0 <= kolmogorov["sign"] <= 1.0 and 0.0 <= kolmogorov["quantile"] <= 1.0
    # The count is rounded as every receipt count is (receipt_counts).
    assert kolmogorov["positive_rows"] == rounded_count(int((pay > 0).sum()))
    by_group = result.receipt["targets"]["hmrc_spi_pay"]["by_group"]
    assert by_group["trade"] is None
    assert by_group["pay"]["rows"] == int((groups == "pay").sum())
    assert result.receipt["draw"] == "twin_conditional_quantiles"
    assert result.receipt["recipients_sharing_a_twin"] == 0


def test_the_uniformity_receipt_reads_clone_zero_in_source_households(
    reference,
) -> None:
    """Three geographic clones that repeat clone 0's recipients give clone 0's
    uniformity receipt: it measures clone 0's rows, counts their positive rows
    in distinct source households, and reports a group only on the statistical
    floor of clone 0's rows and the disclosure floor of source households
    (microcosm#931)."""

    predictors, observed = _synthetic_frs(120, seed=5)
    identities = np.arange(1_000, 1_120)
    groups = np.where(predictors["has_pay"].to_numpy() > 0, "pay", "other")
    # Twelve rows of one source household: past the statistical floor of
    # rows, under the disclosure floor of households.
    groups[:12] = "trade"
    sources = np.r_[np.zeros(12, dtype=np.int64), np.arange(1, 109) // 2 + 1]
    receipts = {}
    for clones in (1, 3):
        receipts[clones] = transport_uniforms(
            reference,
            encoded_recipients=pd.concat([predictors] * clones, ignore_index=True),
            observed=pd.concat([observed] * clones, ignore_index=True),
            identities=np.tile(identities, clones),
            groups=np.tile(groups, clones),
            seed=42,
            sources=np.tile(sources, clones),
            counted=np.arange(120 * clones) < 120,
        ).receipt
    pay = {clones: receipts[clones]["targets"]["hmrc_spi_pay"] for clones in (1, 3)}
    assert pay[3]["kolmogorov"] == pay[1]["kolmogorov"]
    assert pay[3]["by_group"] == pay[1]["by_group"]
    assert pay[1]["by_group"]["trade"] is None
    positive = observed["hmrc_spi_pay"].to_numpy() > 0
    assert pay[1]["kolmogorov"]["positive_rows"] == rounded_count(
        len(set(sources[positive].tolist()))
    )


def test_transport_is_row_order_invariant_and_shares_twins(reference) -> None:
    predictors, observed = _synthetic_frs(40, seed=6)
    identities = np.arange(100, 140)
    first = transport_uniforms(
        reference,
        encoded_recipients=predictors,
        observed=observed,
        identities=identities,
        groups=None,
        seed=1,
    )
    order = np.random.default_rng(2).permutation(40)
    shuffled = transport_uniforms(
        reference,
        encoded_recipients=predictors.iloc[order],
        observed=observed.iloc[order],
        identities=identities[order],
        groups=None,
        seed=1,
    )
    for target in SPI_INCOME_QRF_OUTPUT_COLUMNS:
        np.testing.assert_array_equal(
            first.quantiles[target][order], shuffled.quantiles[target]
        )
        np.testing.assert_array_equal(
            first.sign_uniforms[target][order], shuffled.sign_uniforms[target]
        )
    assert first.receipt["targets"]["hmrc_spi_pay"]["by_group"] is None
    # Two copies of one twin share their uniforms, and the receipt says so.
    doubled = transport_uniforms(
        reference,
        encoded_recipients=pd.concat([predictors, predictors], ignore_index=True),
        observed=pd.concat([observed, observed], ignore_index=True),
        identities=np.r_[identities, identities],
        groups=None,
        seed=1,
    )
    assert doubled.receipt["recipients_sharing_a_twin"] == 40
    np.testing.assert_array_equal(
        doubled.quantiles["hmrc_spi_pay"][:40], doubled.quantiles["hmrc_spi_pay"][40:]
    )


def test_transport_refuses_misaligned_inputs(reference) -> None:
    predictors, observed = _synthetic_frs(12, seed=7)
    identities = np.arange(12)
    with pytest.raises(ValueError, match="one entry per recipient"):
        transport_uniforms(
            reference,
            encoded_recipients=predictors,
            observed=observed,
            identities=identities[:-1],
            groups=None,
            seed=1,
        )
    with pytest.raises(ValueError, match="align to recipients"):
        transport_uniforms(
            reference,
            encoded_recipients=predictors,
            observed=observed.iloc[::-1],
            identities=identities,
            groups=None,
            seed=1,
        )

    class Drifted:
        targets = ("hmrc_spi_pay",)

    with pytest.raises(ValueError, match="targets drifted"):
        transport_uniforms(
            Drifted(),
            encoded_recipients=predictors,
            observed=observed,
            identities=identities,
            groups=None,
            seed=1,
        )
    with pytest.raises(ValueError, match="part must be"):
        identity_uniforms(identities, target="hmrc_spi_pay", part="sign_", seed=1)
    assert transport.SPI_TRANSPORT_SEED_OFFSET == 3


def test_cell_folds_share_a_cell_between_twins_and_copies() -> None:
    from microcosm.build.uk_runtime.spi_rank_transport import cell_fold_ids

    predictors = pd.DataFrame(
        {
            "gender": ["MALE", "MALE", "FEMALE", "FEMALE", "MALE"],
            "region": ["LONDON"] * 5,
            "spi_age_band": [2.0, 2.0, 3.0, 3.0, 4.0],
            "main_source": ["pay", "pay", "pension", "pension", "trade"],
            "has_pay": [1.0, 1.0, 0.0, 0.0, 0.0],
            "has_trade": [0.0, 0.0, 0.0, 0.0, 1.0],
            "at_or_over_spa": [0.0] * 5,
        }
    )
    folds, used = cell_fold_ids(predictors, folds=5, seed=42)
    assert used == 3  # three distinct cells
    assert folds[0] == folds[1] and folds[2] == folds[3]
    assert ((folds >= 0) & (folds < used)).all()
    # A copy with the twin's predictors lands in the twin's fold, whatever
    # frame it sits in and however many cells that frame has.
    copies, _ = cell_fold_ids(predictors.iloc[[4, 0]], folds=5, seed=42, used=used)
    assert copies.tolist() == [folds[4], folds[0]]
    with pytest.raises(ValueError, match="fold cells need"):
        cell_fold_ids(predictors.drop(columns=["main_source"]), folds=5, seed=42)
    with pytest.raises(ValueError, match="positive integer"):
        cell_fold_ids(predictors, folds=0, seed=42)


def test_cross_fit_locates_a_copy_on_a_forest_that_never_saw_its_twin() -> None:
    """Cross-fitting by cell: the twin is held out, and ranks survive within a cell.

    Rows of one predictor cell share a fold, so a copy is located by a forest
    fitted without its twin; the forest never holds the twin's own value as an
    atom, and within a cell the located quantiles are monotone in the twin's
    value. The fit callable records which rows each forest saw.
    """
    from microcosm.build.uk_runtime.spi_rank_transport import (
        cell_fold_ids,
        cross_fit_transport,
    )

    rng = np.random.default_rng(21)
    n = 600
    ages = rng.integers(25, 60, n).astype(float) + 0.5
    # The stage's age predictor is the SPI band (uk-data#628): codes 2 to 5.
    bands = np.floor((ages - 5.0) / 10.0)
    # Band cells are coarse, so the frame spans regions to fill all five folds.
    regions = np.array(["LONDON", "WALES", "SCOTLAND", "NORTH_EAST", "SOUTH_WEST"])
    raw = pd.DataFrame(
        {
            "gender": np.where(rng.random(n) < 0.5, "MALE", "FEMALE"),
            "region": regions[rng.integers(0, len(regions), n)],
            "spi_age_band": bands,
            "main_source": "pay",
            "has_pay": 1.0,
            "has_trade": 0.0,
            "at_or_over_spa": 0.0,
        }
    )
    encoded = pd.DataFrame(
        {
            "spi_age_band": bands,
            "gender_MALE": (raw.gender == "MALE").astype(float),
            "gender_FEMALE": (raw.gender == "FEMALE").astype(float),
        }
    )
    observed = pd.DataFrame(index=encoded.index)
    for target in analogue_targets():
        observed[target] = 0.0
    observed["hmrc_spi_pay"] = 12_000.0 + 500.0 * (ages - 25) + rng.normal(0, 4_000, n)
    observed["hmrc_spi_pay"] = observed["hmrc_spi_pay"].clip(lower=1_000.0)
    # Pay is chained on the earlier leaves, so they stay at zero here: the
    # monotonicity below is within a cell *and* the same earlier leaves.
    seen: list[set[int]] = []

    def fit_reference(encoded_train, observed_train):
        seen.append(set(encoded_train.index.tolist()))
        donor = pd.concat([encoded_train, observed_train], axis=1)
        return fit(
            donor,
            list(encoded_train.columns),
            list(analogue_targets()),
            weights="none",
            n_estimators=30,
            seed=3,
        )

    folds, used = cell_fold_ids(raw, folds=5, seed=42)
    assert used == 5
    # The recipients are copies of the first 200 rows: same cells, same values.
    copies = np.arange(200)
    training_identities = np.arange(10_000, 10_000 + len(raw))
    result = cross_fit_transport(
        fit_reference,
        training_predictors=raw,
        encoded_training=encoded,
        training_observed=observed,
        training_folds=folds,
        training_identities=training_identities,
        used=used,
        recipient_predictors=raw.iloc[copies].reset_index(drop=True),
        encoded_recipients=encoded.iloc[copies].reset_index(drop=True),
        observed=observed.iloc[copies].reset_index(drop=True),
        identities=np.arange(10_000, 10_200),
        groups=None,
        seed=42,
        folds=5,
    )
    receipt = result.receipt
    assert receipt["folds"] == 5 and receipt["cross_fitted"] is True
    assert receipt["in_sample_folds"] == []
    assert sum(r["scored_recipients"] for r in receipt["fold_receipts"].values()) == 200
    # Every forest was fitted without the rows it located.
    for fold, rows_seen in enumerate(seen):
        located = copies[folds[copies] == fold]
        assert not (set(located.tolist()) & rows_seen)
        assert len(rows_seen) == int((folds != fold).sum())
    # Within a cell (same SPI age band, gender and region, and here the same
    # earlier leaves) the located pay quantiles are monotone in the twin's
    # pay: one forest locates the whole cell and holds no twin's own value.
    pay = observed["hmrc_spi_pay"].to_numpy()[copies]
    located = result.quantiles["hmrc_spi_pay"]
    cells = pd.DataFrame(
        {
            "cell": (
                bands[copies].astype(int).astype(str)
                + raw.gender.to_numpy()[copies]
                + raw.region.to_numpy()[copies]
            ),
            "pay": pay,
            "u": located,
        }
    )
    # A value beyond the ends of its conditional is placed inside the end
    # interval by the placement uniform, a tie-break rather than a rank, so
    # the check runs over the rows the conditional covers.
    interior = (cells.u > 1e-4) & (cells.u < 1 - 1e-4)
    assert interior.mean() > 0.8
    checked = 0
    for _, group in cells[interior].groupby("cell"):
        if len(group) >= 3:
            order = np.argsort(group.pay.to_numpy())
            assert (np.diff(group.u.to_numpy()[order]) >= 0).all()
            checked += 1
    assert checked > 0
    assert receipt["targets"]["hmrc_spi_pay"]["source"] == "twin_conditional"
    assert receipt["targets"]["hmrc_spi_pay"]["reference_regime"] == ["positive_only"]
    # The folds agree on the sign classes, which the receipt reports for the
    # tape-side check.
    assert receipt["targets"]["hmrc_spi_pay"]["reference_classes"] == [1]
    assert receipt["targets"]["gift_aid"]["reference_classes"] is None
    # A copy whose fold-key cell moved away from its twin's is refused: the
    # forest that located it could have seen the twin.
    moved = raw.iloc[copies].reset_index(drop=True)
    moved["spi_age_band"] = moved["spi_age_band"] + 1.0
    with pytest.raises(ValueError, match="differs from its twin's"):
        cross_fit_transport(
            fit_reference,
            training_predictors=raw,
            encoded_training=encoded,
            training_observed=observed,
            training_folds=folds,
            training_identities=training_identities,
            used=used,
            recipient_predictors=moved,
            encoded_recipients=encoded.iloc[copies].reset_index(drop=True),
            observed=observed.iloc[copies].reset_index(drop=True),
            identities=np.arange(10_000, 10_200),
            groups=None,
            seed=42,
            folds=5,
        )
    # A frame of one cell cannot hold anything out: refused unless the caller
    # is a sampled rung or a synthetic fixture, and then the receipt says so.
    one_cell = raw.iloc[:10].assign(spi_age_band=2.0, gender="MALE", region="LONDON")
    one_encoded = encoded.iloc[:10].assign(
        spi_age_band=2.0, gender_MALE=1.0, gender_FEMALE=0.0
    )
    folds_one, used_one = cell_fold_ids(one_cell, folds=5, seed=42)
    assert used_one == 1
    one_cell_call = dict(
        training_predictors=one_cell,
        encoded_training=one_encoded,
        training_observed=observed.iloc[:10],
        training_folds=folds_one,
        training_identities=training_identities[:10],
        used=used_one,
        recipient_predictors=one_cell.reset_index(drop=True),
        encoded_recipients=one_encoded.reset_index(drop=True),
        observed=observed.iloc[:10].reset_index(drop=True),
        identities=np.arange(10_000, 10_010),
        groups=None,
        seed=42,
        folds=5,
    )
    with pytest.raises(ValueError, match="cannot be cross-fitted"):
        cross_fit_transport(fit_reference, **one_cell_call)
    single = cross_fit_transport(fit_reference, allow_in_sample=True, **one_cell_call)
    assert single.receipt["folds"] == 1 and single.receipt["cross_fitted"] is False
    # A positive-row count is rounded as every receipt count is: one or two
    # rows read "<3", three to nine "3-9".
    assert single.receipt["targets"]["dividend_income"]["kolmogorov"][
        "positive_rows"
    ] in (0, "<3", "3-9", 10)


class _ClassReference:
    """A fitted reference whose sign classes depend on the fold it was fitted on."""

    def __init__(self, classes_by_call: list[tuple[int, ...]], targets) -> None:
        self.targets = tuple(targets)
        self._classes = classes_by_call
        self._fits = 0

    def regimes(self) -> dict[str, str]:
        return dict.fromkeys(self.targets, "zero_inflated_positive")

    def sign_classes(self, target: str) -> tuple[int, ...]:
        return self._classes[min(self._fits - 1, len(self._classes) - 1)]

    def conditional_uniforms(self, frame, *, sign_placement, quantile_placement):
        from microcosm.fit import ConditionalUniforms

        return ConditionalUniforms(
            quantiles={t: np.asarray(quantile_placement[t]) for t in self.targets},
            sign_uniforms={t: np.asarray(sign_placement[t]) for t in self.targets},
            degenerate=frozenset(),
            ungated=frozenset(),
        )


def test_cross_fit_refuses_folds_that_disagree_on_sign_classes() -> None:
    """One forest per fold locates a cell; folds whose gates order different
    sign classes would read the same uniform two ways, so they are refused."""
    from microcosm.build.uk_runtime.spi_rank_transport import (
        cell_fold_ids,
        cross_fit_transport,
    )

    rng = np.random.default_rng(5)
    n = 400
    ages = rng.integers(25, 60, n).astype(float) + 0.5
    # The stage's age predictor is the SPI band (uk-data#628): codes 2 to 5.
    bands = np.floor((ages - 5.0) / 10.0)
    raw = pd.DataFrame(
        {
            "gender": np.where(rng.random(n) < 0.5, "MALE", "FEMALE"),
            "region": "LONDON",
            "spi_age_band": bands,
            "main_source": "pay",
            "has_pay": 1.0,
            "has_trade": 0.0,
            "at_or_over_spa": 0.0,
        }
    )
    encoded = pd.DataFrame(
        {
            "spi_age_band": bands,
            "gender_MALE": (raw.gender == "MALE").astype(float),
            "gender_FEMALE": (raw.gender == "FEMALE").astype(float),
        }
    )
    observed = pd.DataFrame(index=encoded.index)
    for target in analogue_targets():
        observed[target] = 1_000.0
    folds, used = cell_fold_ids(raw, folds=5, seed=42)
    assert used == 5
    reference = _ClassReference([(0, 1), (1,)], analogue_targets())

    def fit_reference(encoded_train, observed_train):
        reference._fits += 1
        return reference

    copies = np.arange(100)
    with pytest.raises(ValueError, match="disagree on the sign classes"):
        cross_fit_transport(
            fit_reference,
            training_predictors=raw,
            encoded_training=encoded,
            training_observed=observed,
            training_folds=folds,
            training_identities=np.arange(1, n + 1),
            used=used,
            recipient_predictors=raw.iloc[copies].reset_index(drop=True),
            encoded_recipients=encoded.iloc[copies].reset_index(drop=True),
            observed=observed.iloc[copies].reset_index(drop=True),
            identities=np.arange(1, 101),
            groups=None,
            seed=42,
            folds=5,
        )


def _two_clone_call() -> tuple[dict[str, object], np.ndarray]:
    """A cross-fit call over the copies of two geographic clones.

    The training rows are clone 0's FRS rows, since the stage folds each
    record's clone 1 onto its clone 0 where they agree. The first forty
    rows have a copy in each clone; each copy's identity is its own twin's
    id, clone 1's minted in the copy-id table's ``geographic_support``
    field, so clone 1's twins are not among the training rows. Returns the
    call and each copy's twin identity: the training row that holds its twin.
    """

    rng = np.random.default_rng(13)
    n = 300
    regions = np.array(["LONDON", "WALES", "SCOTLAND", "NORTH_EAST", "SOUTH_WEST"])
    raw = pd.DataFrame(
        {
            "gender": np.where(rng.random(n) < 0.5, "MALE", "FEMALE"),
            "region": regions[rng.integers(0, len(regions), n)],
            "spi_age_band": rng.integers(2, 6, n).astype(float),
            "main_source": "pay",
            "has_pay": 1.0,
            "has_trade": 0.0,
            "at_or_over_spa": 0.0,
        }
    )
    encoded = pd.DataFrame({"spi_age_band": raw["spi_age_band"]})
    observed = pd.DataFrame(index=encoded.index)
    for target in analogue_targets():
        observed[target] = 1_000.0
    training_folds, used = cell_fold_ids(raw, folds=5, seed=42)
    assert used == 5
    twins = np.arange(10_000, 10_000 + n, dtype=np.int64)
    copied = np.r_[np.arange(40), np.arange(40)]
    call = {
        "training_predictors": raw,
        "encoded_training": encoded,
        "training_observed": observed,
        "training_folds": training_folds,
        "training_identities": twins,
        "used": used,
        "recipient_predictors": raw.iloc[copied].reset_index(drop=True),
        "encoded_recipients": encoded.iloc[copied].reset_index(drop=True),
        "observed": observed.iloc[copied].reset_index(drop=True),
        "identities": np.r_[
            twins[:40], copy_id_table.mint(twins[:40], "geographic_support", 1)
        ],
        "groups": None,
        "seed": 42,
        "folds": 5,
    }
    return call, twins[copied]


def _placing_reference():
    """A reference forest that locates nothing: it hands the placements back."""

    reference = _ClassReference([(0, 1)], analogue_targets())

    def fit_reference(encoded_train, observed_train):
        reference._fits += 1
        return reference

    return fit_reference


def _same_result(first, second) -> bool:
    return (
        all(
            first.quantiles[target].tobytes() == second.quantiles[target].tobytes()
            and first.sign_uniforms[target].tobytes()
            == second.sign_uniforms[target].tobytes()
            for target in SPI_INCOME_QRF_OUTPUT_COLUMNS
        )
        and first.receipt == second.receipt
    )


def test_twin_identities_reach_every_clones_copies_and_key_no_uniform() -> None:
    """The twin check finds each copy's twin by its twin identity, which the
    SPI income stage translates through its geographic fold, so the copies
    of clone 1, whose twins folded into clone 0's rows, are checked too.
    Every copy's uniforms stay keyed on its own identity, so clone 1's copies
    draw apart from clone 0's (microcosm#931)."""

    call, twin_identities = _two_clone_call()
    identities = call["identities"]
    fit_reference = _placing_reference()
    default = cross_fit_transport(fit_reference, **call)
    # Without folded twins the two arrays are equal, and nothing changes.
    same = cross_fit_transport(fit_reference, **call, twin_identities=identities)
    assert _same_result(same, default)
    translated = cross_fit_transport(
        fit_reference, **call, twin_identities=twin_identities
    )
    assert _same_result(translated, default)
    for target in translated.receipt["identity_targets"]:
        np.testing.assert_array_equal(
            translated.quantiles[target],
            identity_uniforms(identities, target=target, part="quantile", seed=42),
        )
        assert (
            translated.quantiles[target][40:] != translated.quantiles[target][:40]
        ).all()
    # A fold-key cell of a clone-1 copy that moves the copy off its twin's
    # fold: the check misses it without the translation, which leaves the
    # copy's twin unknown, and refuses it with the translation.
    folds, _ = cell_fold_ids(
        call["recipient_predictors"], folds=5, seed=42, used=call["used"]
    )
    moved = call["recipient_predictors"].copy()
    row = 40
    for region in ("EAST_MIDLANDS", "WEST_MIDLANDS", "YORKSHIRE", "EAST_OF_ENGLAND"):
        moved.loc[row, "region"] = region
        shifted, _ = cell_fold_ids(moved, folds=5, seed=42, used=call["used"])
        if shifted[row] != folds[row]:
            break
    assert shifted[row] != folds[row]
    mutated = {**call, "recipient_predictors": moved}
    cross_fit_transport(fit_reference, **mutated)
    with pytest.raises(ValueError, match="differs from its twin's"):
        cross_fit_transport(fit_reference, **mutated, twin_identities=twin_identities)
    with pytest.raises(ValueError, match="twin identities must have one entry"):
        cross_fit_transport(fit_reference, **call, twin_identities=twin_identities[:-1])


# The dominant identity-draw redraw (microcosm#1765). Every frame below is
# synthetic: the draws are functions of their uniforms, so a stub forest can
# draw them again from the uniforms it is given.

_LOSSES = "spi_losses_brought_forward_draw"
_RULE = transport.SPIDominantDrawRule(
    maximum_copy_share=0.5, minimum_carrying_copies=20, tries=8
)


def _heavy(uniforms: np.ndarray) -> np.ndarray:
    """A heavy-tailed draw at ``uniforms``: Pareto with shape 0.8."""

    return (1.0 - np.asarray(uniforms, dtype=np.float64)) ** (-1.0 / 0.8)


def _draw(quantiles: dict[str, np.ndarray]) -> pd.DataFrame:
    """The stub forest: identity leaves heavy-tailed, located ones the
    uniform itself, every stage-1 output in stage-1 order."""

    identity = set(transport.identity_targets())
    return pd.DataFrame(
        {
            target: (
                _heavy(quantiles[target])
                if target in identity
                else np.asarray(quantiles[target], dtype=np.float64)
            )
            for target in SPI_INCOME_QRF_OUTPUT_COLUMNS
        }
    )


def _dominance_frame(
    *,
    n_sources: int = 40,
    n_clones: int = 2,
    adults: int = 1,
    seed: int = 0,
):
    """``adults`` recipients for each of ``n_sources`` source households in
    each of ``n_clones`` clones, keyed on ids of their own clone, each clone
    at ``1 / n_clones`` of the weight."""

    rng = np.random.default_rng(seed)
    sources = np.tile(np.repeat(np.arange(n_sources), adults), n_clones)
    clones = np.repeat(np.arange(n_clones), n_sources * adults)
    n = len(sources)
    identities = clones * 1_000_000 + np.arange(n) + 1
    quantiles = {
        target: rng.uniform(0.0, 0.9, n) for target in SPI_INCOME_QRF_OUTPUT_COLUMNS
    }
    signs = {
        target: rng.uniform(0.0, 1.0, n) for target in SPI_INCOME_QRF_OUTPUT_COLUMNS
    }
    draws = _draw(quantiles)
    draws.index = np.arange(500, 500 + n)
    weights = rng.uniform(0.5, 1.5, n) / n_clones
    return draws, quantiles, signs, identities, weights, sources, clones


def _run(draws, quantiles, signs, identities, weights, sources, clones, **overrides):
    calls: list[tuple[np.ndarray, dict, dict]] = []

    def redraw(rows, new_quantiles, new_signs):
        calls.append((rows.copy(), dict(new_quantiles), dict(new_signs)))
        return _draw(new_quantiles)

    arguments = {
        "redraw": redraw,
        "quantiles": quantiles,
        "sign_uniforms": signs,
        "identities": identities,
        "weights": weights,
        "sources": sources,
        "clones": clones,
        "eligible": np.ones(len(draws), dtype=bool),
        "seed": 42,
        "rule": _RULE,
        **overrides,
    }
    out, receipt = transport.redraw_dominant_identity_draws(draws, **arguments)
    return out, receipt, calls


def _dominant_copies(out, weights, sources, clones, eligible, rule=_RULE):
    """The (clone, source, leaf) triples a judged copy dominates."""

    found = []
    for target in transport.identity_targets():
        mass = pd.Series(
            np.where(eligible, np.abs(out[target].to_numpy()) * weights, 0.0)
        )
        frame = pd.DataFrame({"clone": clones, "source": sources, "mass": mass})
        copies = frame.groupby(["clone", "source"])["mass"].sum()
        for clone, group in copies.groupby(level="clone"):
            if int((group > 0).sum()) < rule.minimum_carrying_copies:
                continue
            share = group / group.sum()
            found += [
                (clone, source, target)
                for (_, source), value in share.items()
                if value > rule.maximum_copy_share
            ]
    return found


def _plant(draws, quantiles, rows, target=_LOSSES, uniform=0.999999):
    """Give ``rows`` an extreme identity draw at an extreme uniform."""

    quantiles[target] = quantiles[target].copy()
    quantiles[target][rows] = uniform
    draws.loc[draws.index[rows], target] = _heavy(np.full(int(rows.sum()), uniform))


def test_identity_targets_are_the_leaves_without_an_analogue() -> None:
    assert transport.identity_targets() == tuple(
        target
        for target in SPI_INCOME_QRF_OUTPUT_COLUMNS
        if SPI_STAGE1_ANALOGUE_COLUMNS[target] is None
    )
    assert _LOSSES in transport.identity_targets()


def test_a_dominant_identity_draw_is_drawn_again_at_new_identity_uniforms() -> None:
    frame = _dominance_frame()
    draws, quantiles, signs, identities, weights, sources, clones = frame
    extreme = (clones == 1) & (sources == 7)
    _plant(draws, quantiles, extreme)

    out, receipt, calls = _run(*frame)

    # One try draws clone 1's copy of source 7 again, and only it: its
    # identity leaves at new quantile uniforms keyed on its own identity, its
    # sign uniforms and its located leaves' uniforms as they were.
    assert len(calls) == 1
    rows, new_quantiles, new_signs = calls[0]
    np.testing.assert_array_equal(rows, extreme)
    for target in SPI_INCOME_QRF_OUTPUT_COLUMNS:
        np.testing.assert_array_equal(new_signs[target], signs[target][extreme])
        if target in transport.identity_targets():
            np.testing.assert_array_equal(
                new_quantiles[target],
                stable_identity_uniforms(
                    identities[extreme],
                    seed=42,
                    salt=f"spi_stage1:{target}:quantile:redraw1",
                ),
            )
        else:
            np.testing.assert_array_equal(
                new_quantiles[target], quantiles[target][extreme]
            )
    # The copy takes the new joint vector whole; every other row keeps its own.
    np.testing.assert_array_equal(
        out.loc[extreme].to_numpy(), _draw(new_quantiles).to_numpy()
    )
    pd.testing.assert_frame_equal(out.loc[~extreme], draws.loc[~extreme])
    assert not _dominant_copies(out, weights, sources, clones, np.ones(len(out), bool))
    assert receipt["dominant_leaves"] == [_LOSSES]
    assert receipt["tries_used"] == 1
    assert receipt["source_households_drawn_again"] == rounded_count(1)
    assert receipt["source_households_still_dominant"] == 0
    assert receipt["salt"] == "spi_stage1:<target>:quantile:redraw<n>"
    assert receipt["leaves"] == list(transport.identity_targets())


def test_draws_without_a_dominant_copy_are_returned_as_they_are() -> None:
    frame = _dominance_frame(seed=3)
    draws, quantiles, signs, identities, weights, sources, clones = frame
    # Every identity leaf drawn below its tail: no copy holds half a clone.
    for target in transport.identity_targets():
        quantiles[target] = quantiles[target] * 0.5
        draws[target] = _heavy(quantiles[target])
    assert not _dominant_copies(
        draws, weights, sources, clones, np.ones(len(draws), bool)
    )

    out, receipt, calls = _run(*frame)

    assert calls == []
    pd.testing.assert_frame_equal(out, draws)
    assert receipt["tries_used"] == 0
    assert receipt["dominant_leaves"] == []
    assert receipt["source_households_drawn_again"] == 0


def test_a_thin_clone_is_not_judged_and_band_carriers_are_left_out() -> None:
    frame = _dominance_frame()
    draws, quantiles, signs, identities, weights, sources, clones = frame
    # In clone 0 only three copies carry the losses leaf, one of them most of
    # it: below the minimum of carrying copies, so the clone is not judged.
    clone_zero = clones == 0
    draws.loc[clone_zero & (sources >= 3), _LOSSES] = 0.0
    _plant(draws, quantiles, clone_zero & (sources == 0))
    # In clone 1 a band carrier draws an extreme loss: it is not eligible, so
    # it adds nothing to the clone's mass and is never drawn again.
    carrier = (clones == 1) & (sources == 11)
    _plant(draws, quantiles, carrier)
    eligible = ~carrier

    out, receipt, calls = _run(*frame, eligible=eligible)

    assert calls == []
    pd.testing.assert_frame_equal(out, draws)
    assert receipt["source_households_drawn_again"] == 0


def test_clone_zero_draws_again_as_a_one_clone_frame_does() -> None:
    n_clones = 3
    frame = _dominance_frame(n_clones=n_clones, adults=2, seed=5)
    draws, quantiles, signs, identities, weights, sources, clones = frame
    _plant(draws, quantiles, (clones == 0) & (sources == 3))
    _plant(draws, quantiles, (clones == 2) & (sources == 9))

    zero = clones == 0
    full, full_receipt, _ = _run(*frame, counted=zero)
    one, one_receipt, _ = _run(
        draws.loc[zero],
        {target: values[zero] for target, values in quantiles.items()},
        {target: values[zero] for target, values in signs.items()},
        identities[zero],
        weights[zero] * n_clones,
        sources[zero],
        clones[zero],
        eligible=np.ones(int(zero.sum()), dtype=bool),
    )

    pd.testing.assert_frame_equal(full.loc[zero], one)
    assert not full.loc[zero].equals(draws.loc[zero])
    # The receipt reads clone 0's copies, so it is the one-clone frame's
    # (microcosm#1815).
    assert full_receipt == one_receipt


@pytest.mark.parametrize("seed", range(6))
def test_clone_zeros_draws_and_receipt_are_a_one_clone_frames(seed: int) -> None:
    """Clone 0 of a K-clone frame, whatever the later clones draw, draws as a
    one-clone frame of its rows does, and its receipt, which reads clone 0's
    copies, is that frame's (microcosm#1815)."""

    rng = np.random.default_rng(seed)
    n_clones = int(rng.integers(2, 5))
    frame = _dominance_frame(
        n_sources=int(rng.integers(25, 60)),
        n_clones=n_clones,
        adults=int(rng.integers(1, 3)),
        seed=seed,
    )
    draws, quantiles, signs, identities, weights, sources, clones = frame
    # Heavy tails at every uniform: some copies dominate by chance.
    for target in transport.identity_targets():
        quantiles[target] = rng.uniform(0.0, 1.0, len(draws))
        draws[target] = _heavy(quantiles[target])
    eligible = rng.uniform(size=len(draws)) > 0.1
    zero = clones == 0

    full, full_receipt, _ = _run(*frame, eligible=eligible, counted=zero)
    one, one_receipt, _ = _run(
        draws.loc[zero],
        {target: values[zero] for target, values in quantiles.items()},
        {target: values[zero] for target, values in signs.items()},
        identities[zero],
        weights[zero] * n_clones,
        sources[zero],
        clones[zero],
        eligible=eligible[zero],
    )

    pd.testing.assert_frame_equal(full.loc[zero], one)
    assert full_receipt == one_receipt


def test_a_copy_still_dominant_after_the_last_try_keeps_its_best_draw() -> None:
    frame = _dominance_frame()
    draws, quantiles, signs, identities, weights, sources, clones = frame
    extreme = (clones == 1) & (sources == 7)
    _plant(draws, quantiles, extreme, uniform=0.9999999)
    # Every try draws the copy's loss leaf at a tail uniform again: the second
    # try's is the least extreme, and every one still holds most of the clone.
    tail = iter((0.999999, 0.99999, 0.9999995))
    calls = []

    def redraw(rows, new_quantiles, new_signs):
        calls.append(rows)
        forced = dict(new_quantiles)
        forced[_LOSSES] = np.full(int(rows.sum()), next(tail))
        return _draw(forced)

    rule = transport.SPIDominantDrawRule(
        maximum_copy_share=0.5, minimum_carrying_copies=20, tries=3
    )
    out, receipt, _ = _run(*frame, redraw=redraw, rule=rule)

    assert len(calls) == 3
    assert out.loc[extreme, _LOSSES].tolist() == [_heavy(np.asarray([0.99999]))[0]]
    assert receipt["tries_used"] == 3
    assert receipt["source_households_still_dominant"] == rounded_count(1)


@pytest.mark.parametrize("seed", range(6))
def test_the_rule_moves_only_dominant_clones_and_counts_what_still_dominates(
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    n_clones = int(rng.integers(1, 4))
    frame = _dominance_frame(
        n_sources=int(rng.integers(25, 60)),
        n_clones=n_clones,
        adults=int(rng.integers(1, 3)),
        seed=seed,
    )
    draws, quantiles, signs, identities, weights, sources, clones = frame
    # Heavy tails at every uniform: some copies dominate by chance.
    for target in transport.identity_targets():
        quantiles[target] = rng.uniform(0.0, 1.0, len(draws))
        draws[target] = _heavy(quantiles[target])
    eligible = rng.uniform(size=len(draws)) > 0.1
    before = _dominant_copies(draws, weights, sources, clones, eligible)

    out, receipt, calls = _run(*frame, eligible=eligible)

    after = _dominant_copies(out, weights, sources, clones, eligible)
    # The rule runs only when a judged copy dominates, and the receipt counts
    # the copies that still dominate in the frame it returns.
    assert bool(calls) == bool(before)
    assert len(calls) <= _RULE.tries
    assert receipt["source_households_still_dominant"] == rounded_count(
        len({source for _, source, _ in after})
    )
    # Only eligible rows of a clone that held a dominant copy move, and the
    # stub forest's located leaves keep their uniforms' draws.
    moved = ~np.isclose(out.to_numpy(), draws.to_numpy()).all(axis=1)
    assert not (moved & ~eligible).any()
    assert not (moved & ~np.isin(clones, [clone for clone, _, _ in before])).any()
    located = [
        target
        for target in SPI_INCOME_QRF_OUTPUT_COLUMNS
        if target not in transport.identity_targets()
    ]
    pd.testing.assert_frame_equal(out[located], draws[located])


def test_the_rule_and_its_inputs_are_checked() -> None:
    for share in (0.0, 1.0, -0.1, float("nan"), True):
        with pytest.raises(ValueError, match="maximum_copy_share"):
            transport.SPIDominantDrawRule(
                maximum_copy_share=share, minimum_carrying_copies=20, tries=8
            )
    for value in (0, -1, 2.0, True):
        with pytest.raises(ValueError, match="tries"):
            transport.SPIDominantDrawRule(
                maximum_copy_share=0.5, minimum_carrying_copies=20, tries=value
            )
        with pytest.raises(ValueError, match="minimum_carrying_copies"):
            transport.SPIDominantDrawRule(
                maximum_copy_share=0.5, minimum_carrying_copies=value, tries=8
            )
    frame = _dominance_frame()
    draws, quantiles, signs, identities, weights, sources, clones = frame
    with pytest.raises(ValueError, match="weights must have one entry"):
        _run(*frame[:4], weights[:-1], *frame[5:])
    with pytest.raises(ValueError, match="quantiles must hold one uniform"):
        _run(draws, {**quantiles, _LOSSES: quantiles[_LOSSES][:-1]}, *frame[2:])
