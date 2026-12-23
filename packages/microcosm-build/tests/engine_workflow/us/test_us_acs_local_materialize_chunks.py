"""The ACS local release's materialize step gives one target matrix at several chunk sizes.

``materialize_chunked`` (``tools/build_us_acs_local_release.py``) runs
policyengine-us over contiguous household chunks (``--hh-chunk``), each in
engine batches (``--batch``), and assembles the targets-by-households CSR
float32 matrix of the targets it compiles. This test runs it with the real
engine on six households. Nothing in it is replaced: the input projection, the
reviewed-null fill, the population-aggregate refusal that several chunks turn
on, and chunk 0's direct check of one district row of each concept all run. The
test only wraps the release tool's ``_dataset_from_frame`` to record how many
households each engine batch holds.

Every layout must give the one-chunk, one-batch run's compiled target names
and matrix bit for bit. So, on these six households and layouts, no formula
these targets reach changed a stored value by reading another household. That
is not a proof for other households: the run-time refusal covers the listed
population-aggregate variables, the source scan in
``test_us_batched_target_materialization.py`` keeps that list in step with
the engine's sources, and neither proves that every formula stays within a
household.

The targets are of three of the local build's families, SNAP, Medicaid and
SOI (its default before microcosm#1528; the default now adds ``age`` and
``aca``, and this test has no row of either): SNAP amounts and household
counts, Medicaid enrollment, and IRS SOI state rows with district rows split
from their state parents, beside district rows that name no parent and are
materialized directly.
``engine_free/us/test_us_acs_local_sparse_cd.py`` checks the same comparison
over more layouts with a fake engine.

``test_us_acs_local_materialize_pool_chunks.py`` runs the same households in
the shared worker pool, and
``test_support.microcosm_build.us_local_materialize_households`` holds the
households, targets and summary both use.
"""

from __future__ import annotations

import numpy as np

from test_support.microcosm_build.us_acs_local_release_tool import (
    materialize_chunked_from_staging,
)
from test_support.microcosm_build.us_acs_local_reviewed_nulls import load_tool_module
from test_support.microcosm_build.us_local_materialize_chunks import (
    assert_same_surface,
)
from test_support.microcosm_build.us_local_materialize_households import (
    _DISTRICTS,
    _frame,
    _specs,
    _summary,
)

#: (hh_chunk, batch, chunk sizes, households of each engine batch, the
#: district of the rows chunk 0 materializes directly). Chunk 0 checks the
#: district with the most households in it, the first declared on a tie.
_REFERENCE_LAYOUT = (6, 6, (6,), (6,), "602")
_LAYOUTS = (
    # Two equal chunks, each in batches of 2 and 1.
    (3, 2, (3, 3), (2, 1, 2, 1), "601"),
    # An uneven last chunk.
    (4, 4, (4, 2), (4, 2), "602"),
    # One household per chunk.
    (1, 1, (1,) * 6, (1,) * 6, "601"),
)


def _directly_checked_districts(materialized) -> set[str]:
    """Districts of the rows chunk 0 materialized directly, one per concept."""

    return {
        entry["target"].split("_")[1]
        for entry in materialized.district_split_check["checked"]
    }


def test_every_chunk_and_batch_size_gives_the_one_chunk_target_matrix(
    monkeypatch, tmp_path
) -> None:
    module = load_tool_module()
    import build_us_fiscal_refresh_release as release

    summary = _summary(tmp_path)
    # Each engine batch builds one dataset; record its households, nothing else.
    batch_households: list[int] = []
    own_dataset_from_frame = release._dataset_from_frame

    def recording_dataset_from_frame(frame, **options):
        batch_households.append(frame.n("household"))
        return own_dataset_from_frame(frame, **options)

    monkeypatch.setattr(release, "_dataset_from_frame", recording_dataset_from_frame)

    def materialize(hh_chunk, batch, chunk_sizes, batches, checked_district, label):
        batch_households.clear()
        # The chunks read their columns from the frame written as the staging
        # H5 (tracker task 3.1 · 8).
        materialized = materialize_chunked_from_staging(
            module,
            _frame(),
            _specs(),
            tmp_path,
            hh_chunk=hh_chunk,
            batch=batch,
            summary_path=summary,
        )
        assert [stat["households"] for stat in materialized.chunk_stats] == list(
            chunk_sizes
        ), label
        assert batch_households == list(batches), label
        assert _directly_checked_districts(materialized) == {checked_district}, label
        check = materialized.district_split_check
        assert check["all_equal"] is True, label
        # The AGI and return-count rows of every district, under three state
        # AGI and three state return-count parents.
        assert check["district_rows_split"] == 2 * len(_DISTRICTS), label
        assert check["parents"] == 6, label
        return materialized

    reference = materialize(*_REFERENCE_LAYOUT, label="reference")
    # Every declared target compiled, in declared order.
    assert [spec.name for spec in reference.compiled_specs] == [
        spec.name for spec in _specs()
    ]
    # The fixture reaches real engine output in each family.
    dense = dict(zip(reference.names, reference.matrix.toarray(), strict=True))
    for name in (
        "snap_ca",
        "snap_households_ny",
        "medicaid_enrollment_ca",
        "state_06_agi",
        "state_36_returns",
        "cd_601_eitc",
        "cd_602_joint_wages",
        "cd_3601_agi_under_50k_returns",
        "cd_3602_eitc",
    ):
        assert dense[name].any(), name
    for _state, district in _DISTRICTS:
        assert dense[f"cd_{district}_agi"].any(), district
    # Some stored values are not whole numbers (the EITC of household 6, in
    # the credit's phase-out range), so float32 rounding is compared too.
    assert np.any(reference.matrix.data % 1 != 0)
    assert reference.district_split_check[
        "district_rows_materialized_directly"
    ] == 3 * len(_DISTRICTS)

    save = module.cd_surface.save_target_matrix
    reference_sha256 = save(tmp_path / "reference.npz", reference.matrix)
    for layout in _LAYOUTS:
        hh_chunk, batch = layout[:2]
        label = f"hh_chunk={hh_chunk}, batch={batch}"
        materialized = materialize(*layout, label=label)
        assert_same_surface(reference, materialized, label=label)
        assert save(tmp_path / f"{hh_chunk}-{batch}.npz", materialized.matrix) == (
            reference_sha256
        ), label
