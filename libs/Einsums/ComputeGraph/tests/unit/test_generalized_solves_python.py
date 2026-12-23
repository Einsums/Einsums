# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""``sygv``/``hegv`` and ``gels``, eagerly and through a graph, against numpy."""

from __future__ import annotations

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums import linalg as la
from einsums.testing import ALL_DTYPES, assert_close

captured = pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
every_dtype = pytest.mark.parametrize("dtype", ALL_DTYPES)


def _random(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def _run(captured, body):
    if not captured:
        body()
        return
    g = cg.Graph("generalized")
    with cg.capture(g):
        body()
    g.execute()


@every_dtype
@captured
@pytest.mark.parametrize("vectors", [True, False])
def test_generalized_eigenproblem(dtype, captured, vectors):
    n = 5
    a, m = _random((n, n), dtype, 1), _random((n, n), dtype, 2)
    A = ((a + a.conj().T) / 2).astype(dtype)
    S = (m @ m.conj().T + n * np.eye(n)).astype(dtype)
    solve = la.hegv if np.dtype(dtype).kind == "c" else la.sygv
    F, B = einsums.asarray(A), einsums.asarray(S)
    W = einsums.asarray(np.zeros(n, dtype=A.real.dtype))
    _run(captured, lambda: solve(F, B, W, compute_eigenvectors=vectors))

    Linv = np.linalg.inv(np.linalg.cholesky(S))
    w = np.asarray(W)
    assert_close(w, np.linalg.eigvalsh(Linv @ A @ Linv.conj().T), dtype=dtype)
    assert_close(np.asarray(B), np.linalg.cholesky(S), dtype=dtype)
    if vectors:
        C = np.asarray(F)
        assert_close(A @ C, S @ C * w, dtype=dtype)
        assert_close(C.conj().T @ S @ C, np.eye(n), dtype=dtype)


@every_dtype
@captured
@pytest.mark.parametrize("shape", [(6, 3), (3, 6), (4, 4)], ids=str)
@pytest.mark.parametrize("columns", [None, 2], ids=["vector", "matrix"])
def test_gels(dtype, captured, shape, columns):
    m, n = shape
    A = _random(shape, dtype, 3)
    A[np.diag_indices(min(m, n))] += 4
    b = _random((m,) if columns is None else (m, columns), dtype, 4)
    room = np.zeros((max(m, n), *b.shape[1:]), dtype=dtype)
    room[:m] = b
    Ta, Tb = einsums.asarray(A), einsums.asarray(room)
    _run(captured, lambda: la.gels(Ta, Tb))
    assert_close(np.asarray(Tb)[:n], np.linalg.lstsq(A, b, rcond=None)[0], dtype=dtype)


def test_a_view_is_an_operand():
    A = _random((4, 2), "float64", 5)
    big, b = einsums.asarray(np.pad(A, 1)), _random((4,), "float64", 6)
    Tb = einsums.asarray(b)
    la.gels(big[1:5, 1:3], Tb)
    assert_close(np.asarray(Tb)[:2], np.linalg.lstsq(A, b, rcond=None)[0], dtype="float64")
