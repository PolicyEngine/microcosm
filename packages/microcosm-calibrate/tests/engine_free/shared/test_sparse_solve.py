"""The sparse SpMM path: same answers as dense, engaged only when it pays.

The solver must never *require* densifying the constraint matrix — at national
scale (3M+ records) the dense tensor is tens of GB. These tests pin: (1) the
automatic policy (small/dense problems stay dense; large sparse ones go
sparse-CSR), (2) numerical equivalence of the two paths on the same problem,
and (3) the options record builds use for release manifests (including the
max_weight_ratio bound and the realized matrix format), and (4) the cached
transpose: built once per solve, with ``torch.mv``'s exact products and
gradients, and the plain CSR tensor's exact products, gradients and solves
where torch has no MKL. Where torch has MKL, the solves' weights must be within
1e-5 of each of the plain tensor's and their loss histories within 1e-5 of its
largest value, and the products' and gradients' differences are recorded.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pytest
import torch
from scipy import sparse

from microcosm.calibrate import Target, TargetSet, calibrate
from microcosm.calibrate import solve as solve_module
from microcosm.calibrate.solve import (
    _SPARSE_MIN_CELLS,
    _apply_constraint,
    _CachedTransposeCSR,
    _torch_constraint_matrix,
)
from test_support.microcosm_calibrate.sparse_products import (
    SPARSE_PRODUCTS_USE_MKL,
    assert_matches_the_one_column_product,
    largest_relative_difference,
)


def _targets(truths: dict[str, float], factor: float) -> TargetSet:
    return TargetSet(
        (
            Target(
                name="population",
                entity="household",
                value=truths["population"] * factor,
                measure="household_count",
            ),
            Target(
                name="income",
                entity="household",
                value=truths["income"] * factor,
                measure="income",
            ),
        )
    )


class TestMatrixPolicy:
    def test_small_problem_stays_dense(self) -> None:
        matrix = sparse.csr_array(np.eye(4))
        out = _torch_constraint_matrix(matrix)
        assert out.layout == torch.strided

    def test_large_sparse_problem_goes_csr(self) -> None:
        n = _SPARSE_MIN_CELLS // 100 + 1  # 100 x n crosses the cell floor
        matrix = sparse.random(100, n, density=0.01, format="csr", random_state=0)
        out = _torch_constraint_matrix(sparse.csr_array(matrix))
        assert out.layout == torch.sparse_csr
        assert out.shape == (100, n)

    def test_large_dense_problem_stays_dense(self) -> None:
        n = _SPARSE_MIN_CELLS // 100 + 1
        rng = np.random.default_rng(0)
        matrix = sparse.csr_array(rng.random((100, n)))  # density ~1
        out = _torch_constraint_matrix(matrix)
        assert out.layout == torch.strided

    def test_apply_constraint_matches_dense_matmul(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.random((6, 9))
        a[a < 0.6] = 0.0
        w = rng.random(9)
        dense = torch.tensor(a, dtype=torch.float32)
        csr = _torch_constraint_matrix(sparse.csr_array(a))
        # force the sparse layout regardless of the size policy
        if csr.layout != torch.sparse_csr:
            csr = dense.to_sparse_csr()
        w_t = torch.tensor(w, dtype=torch.float32)
        np.testing.assert_allclose(
            _apply_constraint(csr, w_t).numpy(),
            _apply_constraint(dense, w_t).numpy(),
            rtol=1e-5,
        )

    def test_sparse_spmm_autograds_to_weights(self) -> None:
        a = torch.tensor(
            [[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=torch.float32
        ).to_sparse_csr()
        w = torch.ones(3, requires_grad=True)
        out = _apply_constraint(a, w).sum()
        out.backward()
        np.testing.assert_allclose(w.grad.numpy(), [1.0, 3.0, 2.0])


class TestPathEquivalence:
    def test_sparse_and_dense_paths_agree(self, feasible_frame, monkeypatch) -> None:
        """The same problem solved on both paths lands on the same weights."""
        frame, truths = feasible_frame(n=120)
        targets = _targets(truths, 1.3)

        result_dense = calibrate(frame, targets, epochs=150, seed=0)
        assert result_dense.options["matrix_format"] == "dense"

        # Drop the size floor and density cutoff so the same small problem
        # takes the sparse path (its count/sum rows are fully dense).
        monkeypatch.setattr("microcosm.calibrate.solve._SPARSE_MIN_CELLS", 0)
        monkeypatch.setattr("microcosm.calibrate.solve._SPARSE_DENSITY_CUTOFF", 1.0)
        result_sparse = calibrate(frame, targets, epochs=150, seed=0)
        assert result_sparse.options["matrix_format"] == "sparse_csr"

        np.testing.assert_allclose(
            result_sparse.weights, result_dense.weights, rtol=1e-4
        )
        assert result_sparse.final_loss < result_sparse.initial_loss * 1e-2

    def test_sparse_path_respects_ratio_bound(
        self, landmine_frame, monkeypatch
    ) -> None:
        frame, donor_index, donor_value = landmine_frame()
        targets = TargetSet(
            (
                Target(
                    name="capital_gains",
                    entity="household",
                    value=donor_value * 50.0,
                    measure="capital_gains",
                ),
            )
        )
        monkeypatch.setattr("microcosm.calibrate.solve._SPARSE_MIN_CELLS", 0)
        monkeypatch.setattr("microcosm.calibrate.solve._SPARSE_DENSITY_CUTOFF", 1.0)
        result = calibrate(frame, targets, epochs=200, seed=0, max_weight_ratio=5.0)
        assert result.options["matrix_format"] == "sparse_csr"
        assert result.weights[donor_index] <= 5.0 * 1.0 + 1e-6


def _csr(indptr, indices, data, shape) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        torch.tensor(indptr, dtype=torch.int64),
        torch.tensor(indices, dtype=torch.int64),
        torch.tensor(data, dtype=torch.float32),
        size=shape,
    )


def _random_csr() -> torch.Tensor:
    m = sparse.random(40, 300, density=0.05, format="csr", random_state=3)
    return _csr(m.indptr, m.indices, m.data * 1e4 - 3e3, m.shape)


def _long_rows_csr() -> torch.Tensor:
    """About 1,000 nonzeros per row and 120 per column, of mixed sign."""

    scipy_matrix = sparse.random(600, 5_000, density=0.2, format="csr", random_state=4)
    return _csr(
        scipy_matrix.indptr,
        scipy_matrix.indices,
        scipy_matrix.data * 1e4 - 3e3,
        scipy_matrix.shape,
    )


def _scipy_transpose(matrix: torch.Tensor) -> torch.Tensor:
    """``matrix``'s transpose as CSR, built by SciPy rather than torch."""

    scipy_matrix = sparse.csr_matrix(
        (
            matrix.values().numpy(),
            matrix.col_indices().numpy(),
            matrix.crow_indices().numpy(),
        ),
        shape=tuple(matrix.shape),
    )
    transpose = scipy_matrix.T.tocsr()
    return _csr(transpose.indptr, transpose.indices, transpose.data, transpose.shape)


@contextlib.contextmanager
def _torch_thread_count(thread_count: int):
    previous_thread_count = torch.get_num_threads()
    torch.set_num_threads(thread_count)
    try:
        yield
    finally:
        torch.set_num_threads(previous_thread_count)


_CSR_CASES = {
    "random": _random_csr,
    "long_rows": _long_rows_csr,
    # Row 1 and columns 0 and 3 hold nothing.
    "empty_row_and_columns": lambda: _csr(
        [0, 2, 2, 3], [1, 2, 2], [1.5, -2.0, 3.0], (3, 4)
    ),
    "explicit_zero": lambda: _csr([0, 2, 3], [0, 1, 1], [0.0, 2.0, 5.0], (2, 2)),
    "one_row": lambda: _csr([0, 2], [0, 2], [1.0, 4.0], (1, 3)),
    "one_column": lambda: _csr([0, 1, 1, 2], [0, 0], [2.0, -7.0], (3, 1)),
    "no_nonzeros": lambda: _csr([0, 0, 0], [], [], (2, 3)),
}


class TestCachedTranspose:
    @pytest.mark.parametrize("case_id", sorted(_CSR_CASES))
    def test_product_and_gradient_equal_the_plain_tensor_bytes(
        self, case_id, record_property
    ) -> None:
        """At one thread and at four, as builds solve with several threads.

        The cached operator's product and gradient equal ``torch.mv`` on the
        plain tensor and on a transpose that SciPy builds, byte for byte. Where
        torch has no MKL, they also equal the plain tensor's one-column product
        byte for byte. Where it has MKL (Linux x86_64), whose thread count
        follows ``torch.set_num_threads`` whatever ``MKL_NUM_THREADS`` says,
        the one-column product adds a row's terms in another order, and the
        JUnit report records how far apart they are.
        """
        plain = _CSR_CASES[case_id]()
        transpose = _scipy_transpose(plain)
        cached = _CachedTransposeCSR(plain, transpose)
        rng = np.random.default_rng(5)
        start = rng.uniform(0.1, 3.0, plain.shape[1])
        pull = torch.tensor(rng.normal(size=plain.shape[0]), dtype=torch.float32)
        for thread_count in (1, 4):
            outputs = {}
            with _torch_thread_count(thread_count):
                for name, matrix in (("plain", plain), ("cached", cached)):
                    log_w = torch.tensor(
                        np.log(start), dtype=torch.float32, requires_grad=True
                    )
                    out = _apply_constraint(matrix, torch.exp(log_w))
                    (out * pull).sum().backward()
                    outputs[name] = (out.detach().numpy(), log_w.grad.numpy())
                weights = torch.exp(torch.tensor(np.log(start), dtype=torch.float32))
                outputs["vector"] = (
                    torch.mv(plain, weights).numpy(),
                    # The gradient through exp() is the weights' gradient
                    # times the weights.
                    (torch.mv(transpose, pull) * weights).numpy(),
                )
            for position, quantity in enumerate(("product", "gradient")):
                label = f"{quantity}, {thread_count} threads"
                cached_value = outputs["cached"][position]
                plain_value = outputs["plain"][position]
                assert (
                    cached_value.tobytes() == outputs["vector"][position].tobytes()
                ), label
                if SPARSE_PRODUCTS_USE_MKL:
                    record_property(
                        f"{quantity}_{thread_count}_threads_largest_relative_difference",
                        repr(largest_relative_difference(cached_value, plain_value)),
                    )
                else:
                    assert cached_value.tobytes() == plain_value.tobytes(), label

    @pytest.mark.parametrize("case_id", sorted(_CSR_CASES))
    def test_the_transpose_is_built_by_scipy_with_torch_s_bytes(
        self, case_id, monkeypatch
    ) -> None:
        """The operator's transpose comes from SciPy, not from torch.

        Torch's conversion to CSR is made to fail while the operator is built,
        and the transpose SciPy builds must have the row pointers, column
        indices and values that torch's own conversion gives, byte for byte.
        Its arrays are NumPy's memory rather than torch's, so the backward
        product it gives (``torch.mv``, at one thread and at four) must also
        equal the product with torch's conversion, byte for byte: where torch
        multiplies through MKL (Linux x86_64), this checks that the product
        doesn't depend on where the arrays were allocated.
        """
        plain = _CSR_CASES[case_id]()
        scipy_matrix = sparse.csr_array(
            (
                plain.values().numpy(),
                plain.col_indices().numpy(),
                plain.crow_indices().numpy(),
            ),
            shape=tuple(plain.shape),
        )
        monkeypatch.setattr(solve_module, "_SPARSE_MIN_CELLS", 0)
        monkeypatch.setattr(solve_module, "_SPARSE_DENSITY_CUTOFF", 1.0)

        def refuse_torch_conversion(*args, **kwargs):
            raise AssertionError("torch built the transpose")

        with monkeypatch.context() as during_build:
            during_build.setattr(torch.Tensor, "to_sparse_csr", refuse_torch_conversion)
            operator = _torch_constraint_matrix(scipy_matrix)
        torch_transpose = operator.matrix.t().to_sparse_csr()
        for part in ("crow_indices", "col_indices", "values"):
            built = getattr(operator.transpose, part)()
            expected = getattr(torch_transpose, part)()
            assert built.dtype == expected.dtype, part
            assert built.numpy().tobytes() == expected.numpy().tobytes(), part
        assert operator.transpose.shape == torch_transpose.shape
        pull = torch.tensor(
            np.random.default_rng(6).normal(size=plain.shape[0]), dtype=torch.float32
        )
        for thread_count in (1, 4):
            with _torch_thread_count(thread_count):
                built_product = torch.mv(operator.transpose, pull)
                torch_product = torch.mv(torch_transpose, pull)
            assert built_product.numpy().tobytes() == torch_product.numpy().tobytes(), (
                f"backward product, {thread_count} threads"
            )

    def test_backward_multiplies_by_the_stored_transpose(self) -> None:
        plain = _CSR_CASES["empty_row_and_columns"]()
        cached = _CachedTransposeCSR(plain, _scipy_transpose(plain))
        cached.transpose = 2.0 * cached.transpose
        w = torch.ones(4, requires_grad=True)
        _apply_constraint(cached, w).sum().backward()
        assert w.grad.tolist() == [0.0, 3.0, 2.0, 0.0]

    def test_gradients_accumulate_and_a_no_grad_product_records_none(self) -> None:
        plain = _CSR_CASES["empty_row_and_columns"]()
        cached = _CachedTransposeCSR(plain, _scipy_transpose(plain))
        w = torch.ones(4, requires_grad=True)
        with torch.no_grad():
            assert not _apply_constraint(cached, w).requires_grad
        for _ in range(2):
            _apply_constraint(cached, w).sum().backward()
        assert w.grad.tolist() == [0.0, 3.0, 2.0, 0.0]

    @pytest.mark.parametrize(
        "options",
        [
            dict(mass="conserve", max_weight_ratio=5.0),
            dict(mass="conserve", max_weight_ratio=5.0, mass_parametrization="softmax"),
            dict(method="prox", l1_lambda=0.01),
            dict(target_records=60, budget_iters=3),
        ],
        ids=["projection", "softmax", "prox", "l0_budget_search"],
    )
    def test_solve_builds_one_transpose_and_keeps_the_plain_solve_bytes(
        self, options, feasible_frame, monkeypatch, record_property
    ) -> None:
        """Each solver path, against the plain CSR tensor it used before.

        Same bytes where torch has no MKL. Where it has, weights within 1e-5 of
        each entry and loss histories within 1e-5 of their largest value, with
        the measured differences in the JUnit report.
        ``test_l2_basis.py`` holds the default paths to the frozen optimizer.
        """
        frame, truths = feasible_frame(n=120)
        targets = _targets(truths, 1.3)
        monkeypatch.setattr(solve_module, "_SPARSE_MIN_CELLS", 0)
        monkeypatch.setattr(solve_module, "_SPARSE_DENSITY_CUTOFF", 1.0)
        built = []

        def build(matrix, transpose):
            built.append(_CachedTransposeCSR(matrix, transpose))
            return built[-1]

        results = []
        for operator in (build, lambda matrix, transpose: matrix):
            monkeypatch.setattr(solve_module, "_CachedTransposeCSR", operator)
            results.append(calibrate(frame, targets, epochs=40, seed=0, **options))
        cached, plain = results
        assert len(built) == 1
        assert cached.options["matrix_format"] == "sparse_csr"
        assert plain.options["matrix_format"] == "sparse_csr"
        for name in ("weights", "loss_trajectory"):
            assert_matches_the_one_column_product(
                getattr(cached, name),
                getattr(plain, name),
                name=name,
                record_property=record_property,
                against_largest_value=name == "loss_trajectory",
            )


class TestOptionsRecord:
    def test_options_capture_manifest_fields(self, feasible_frame) -> None:
        frame, truths = feasible_frame(n=60)
        targets = _targets(truths, 1.1)
        result = calibrate(
            frame,
            targets,
            epochs=50,
            learning_rate=0.2,
            mass="conserve",
            max_weight_ratio=50.0,
            l2_lambda=0.001,
            seed=7,
        )
        opts = result.options
        assert opts["max_weight_ratio"] == 50.0
        assert opts["l2_lambda"] == 0.001
        assert opts["l2_penalty"] == "mean_initial_pre_gate_weight_ratio_squared"
        assert opts["mass"] == "conserve"
        assert opts["epochs"] == 50
        assert opts["learning_rate"] == 0.2
        assert opts["seed"] == 7
        assert opts["matrix_format"] in ("dense", "sparse_csr")
