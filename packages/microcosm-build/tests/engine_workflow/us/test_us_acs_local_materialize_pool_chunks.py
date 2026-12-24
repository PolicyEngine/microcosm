"""The ACS local release's materialize step gives one target matrix in the worker pool.

This test runs the chunks in the shared worker pool, as materialize does
unless ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS`` is ``serial``: each spawned
worker loads policyengine-us and the release tools itself and reads only its
chunks' file. One and three workers must give the serial run's matrix and
district split counts byte for byte.

Split from ``test_us_acs_local_materialize_chunks.py``, which compares chunk
and batch sizes on the same six households, so the US engine job can run the
two side by side.
"""

from __future__ import annotations

import os

from test_support.microcosm_build.us_acs_local_release_tool import (
    materialize_chunked_from_staging,
)
from test_support.microcosm_build.us_acs_local_reviewed_nulls import load_tool_module
from test_support.microcosm_build.us_local_materialize_chunks import (
    assert_same_surface,
)
from test_support.microcosm_build.us_local_materialize_households import (
    _frame,
    _specs,
    _summary,
)
from test_support.microcosm_build.worker_pool_identity import (
    assert_identical_across_worker_counts,
)


def test_pooled_chunks_give_the_serial_target_matrix_with_the_real_engine(
    tmp_path,
) -> None:
    module = load_tool_module()
    summary = _summary(tmp_path)
    hh_chunk, batch, chunk_sizes = 2, 2, (2, 2, 2)
    # The chunks read their columns from the frame written as the staging H5
    # (tracker task 3.1 · 8).
    serial = materialize_chunked_from_staging(
        module,
        _frame(),
        _specs(),
        tmp_path,
        hh_chunk=hh_chunk,
        batch=batch,
        summary_path=summary,
    )
    assert [stat["households"] for stat in serial.chunk_stats] == list(chunk_sizes)

    def run(workers: int) -> dict:
        batch_parent = tmp_path / f"chunks-{workers}"
        materialized = materialize_chunked_from_staging(
            module,
            _frame(),
            _specs(),
            tmp_path,
            hh_chunk=hh_chunk,
            batch=batch,
            summary_path=summary,
            # The materialize stage's request to plan its pools when each
            # starts (tracker task 3.1 · 2).
            workers=module._LocalPoolPlanning(
                {"MICROCOSM_LOCAL_MATERIALIZE_WORKERS": str(workers)},
                total_memory_bytes=64 * 2**30,
                usable_cores=8,
            ),
            batch_parent=batch_parent,
        )
        label = f"{workers} pool worker(s)"
        record = materialized.workers or {}
        assert record.get("mode") == "pooled", label
        assert record["pool"]["units_completed"] == len(chunk_sizes), label
        assert not batch_parent.exists(), label
        assert [stat["households"] for stat in materialized.chunk_stats] == list(
            chunk_sizes
        ), label
        assert os.getpid() not in {
            stat["worker_pid"] for stat in materialized.chunk_stats
        }, label
        assert_same_surface(serial, materialized, label=label)
        matrix = materialized.matrix
        return {
            "names": [spec.name for spec in materialized.compiled_specs],
            "shape": tuple(int(size) for size in matrix.shape),
            "data": matrix.data,
            "indices": matrix.indices,
            "indptr": matrix.indptr,
            "district_split_check": materialized.district_split_check,
        }

    pooled = assert_identical_across_worker_counts(run, worker_counts=(1, 3))
    # Keys in order, as the run records them.
    assert list(pooled["district_split_check"].items()) == list(
        serial.district_split_check.items()
    )
