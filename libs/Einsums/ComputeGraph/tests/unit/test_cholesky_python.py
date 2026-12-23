# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""The Cholesky and triangular solves from Python, under their LAPACK and their SciPy names.

SciPy is not a dependency, so its conventions are written out here: ``cholesky``
returns the UPPER factor unless told otherwise, and each routine reads only the
triangle it was told to. The unused triangle is filled with garbage throughout,
so a wrapper that read the wrong one gets a wrong answer rather than a lucky one.
"""

from __future__ import annotations

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums import linalg as la
from einsums.testing import ALL_DTYPES, assert_close

N = 5


def _random(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def _definite(dtype, seed=1):
    m = _random((N, N), dtype, seed)
    return (m @ m.conj().T + N * np.eye(N)).astype(dtype)


def _only(A, lower):
    """``A`` with garbage in the triangle a routine should not read."""
    keep = np.tril(np.ones((N, N), bool)) if lower else np.triu(np.ones((N, N), bool))
    return np.where(keep, A, np.asarray(99, dtype=A.dtype))


def _run(captured, body):
    """``body()``, eagerly or through a graph; returns what it returned, filled in either way."""
    if not captured:
        return body()
    g = cg.Graph("cholesky")
    with cg.capture(g):
        out = body()
    g.execute()
    return out


captured = pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
either_triangle = pytest.mark.parametrize("lower", [False, True], ids=["upper", "lower"])
every_dtype = pytest.mark.parametrize("dtype", ALL_DTYPES)


@every_dtype
@captured
def test_lapack_names(dtype, captured):
    A, B = _definite(dtype), _random((N, 3), dtype, 2)
    want = np.linalg.solve(A, B)
    P, L = einsums.asarray(_only(A, True)), einsums.asarray(_only(A, True))
    X, Y, Z = (einsums.asarray(B) for _ in range(3))

    def body():
        la.posv(P, X)
        la.potrf(L)
        la.potrs(L, Y)
        la.trtrs(L, Z)
        la.trtrs(L, Z, trans=la.Transpose.C)

    _run(captured, body)
    for got in (X, Y, Z):
        assert_close(np.asarray(got), want, dtype=dtype)
    assert_close(np.asarray(L), np.linalg.cholesky(A), dtype=dtype)


@every_dtype
def test_views_are_operands(dtype):
    A, B = _definite(dtype), _random((3, N), dtype, 2)
    big = einsums.asarray(np.pad(A, 1))
    rows = einsums.asarray(B)
    la.posv(big[1:N + 1, 1:N + 1], rows[1, :])
    got = np.asarray(rows)
    assert_close(got[1], np.linalg.solve(A, B[1]), dtype=dtype)
    np.testing.assert_array_equal(got[[0, 2]], B[[0, 2]])


@every_dtype
@either_triangle
@captured
def test_cholesky_follows_scipy(dtype, lower, captured):
    A = _definite(dtype)
    T = einsums.asarray(_only(A, lower))
    before = np.array(T)
    c = np.asarray(_run(captured, lambda: la.cholesky(T, lower=lower)))
    L = np.linalg.cholesky(A)
    assert_close(c, L if lower else L.conj().T, dtype=dtype)
    np.testing.assert_array_equal(np.asarray(T), before)


def test_cholesky_defaults_to_the_upper_factor():
    c = np.asarray(la.cholesky(einsums.asarray(_definite("float64"))))
    np.testing.assert_array_equal(np.tril(c, -1), 0)


@every_dtype
@either_triangle
@captured
@pytest.mark.parametrize("shape", [(N,), (N, 2)], ids=["vector", "matrix"])
def test_cho_factor_and_cho_solve(dtype, lower, captured, shape):
    A, B = _definite(dtype), _random(shape, dtype, 3)
    Ta, Tb = einsums.asarray(_only(A, lower)), einsums.asarray(B)
    x = _run(captured, lambda: la.cho_solve(la.cho_factor(Ta, lower=lower), Tb))
    assert_close(np.asarray(x), np.linalg.solve(A, B), dtype=dtype)
    np.testing.assert_array_equal(np.asarray(Tb), B)


@every_dtype
@either_triangle
@captured
@pytest.mark.parametrize("unit", [False, True])
@pytest.mark.parametrize("trans", [0, 1, 2, "N", "T", "C"])
def test_solve_triangular(dtype, lower, captured, unit, trans):
    A = _random((N, N), dtype, 4) * np.asarray(0.2, dtype=dtype)
    np.fill_diagonal(A, np.arange(2, N + 2))
    B = _random((N, 2), dtype, 5)
    tri = np.tril(A) if lower else np.triu(A)
    if unit:
        np.fill_diagonal(tri, 1)
    op = {0: tri, 1: tri.T, 2: tri.conj().T, "N": tri, "T": tri.T, "C": tri.conj().T}[trans]
    Ta, Tb = einsums.asarray(A), einsums.asarray(B)
    x = _run(captured, lambda: la.solve_triangular(Ta, Tb, trans=trans, lower=lower, unit_diagonal=unit))
    assert_close(np.asarray(x), np.linalg.solve(op, B), dtype=dtype)
    np.testing.assert_array_equal(np.asarray(Tb), B)


def test_overwrite_flags_reuse_the_operand():
    A, B = _definite("float64"), _random((N, 2), "float64", 6)
    Ta, Tb = einsums.asarray(A), einsums.asarray(B)
    assert la.cholesky(Ta, lower=True, overwrite_a=True) is Ta
    assert la.cho_solve((Ta, True), Tb, overwrite_b=True) is Tb
    assert_close(np.asarray(Tb), np.linalg.solve(A, B), dtype="float64")


def test_arrays_are_accepted_eagerly_and_refused_in_a_capture():
    A = _definite("float64")
    assert_close(np.asarray(la.cholesky(A, lower=True)), np.linalg.cholesky(A), dtype="float64")
    with cg.capture(cg.Graph("arrays")), pytest.raises(TypeError, match="must be an einsums tensor"):
        la.cholesky(A)


def test_failures_raise_what_scipy_raises():
    bad = np.diag([1.0, -1.0, 1.0])
    with pytest.raises(np.linalg.LinAlgError, match="2-th leading minor"):
        la.cholesky(bad)
    with pytest.raises(np.linalg.LinAlgError, match="singular matrix"):
        la.solve_triangular(np.diag([1.0, 0.0]), np.ones(2))
    with pytest.raises(ValueError, match="infs or NaNs"):
        la.cholesky(np.full((2, 2), np.nan))
    with pytest.raises(ValueError, match="trans must be"):
        la.solve_triangular(np.eye(2), np.ones(2), trans="Q")


def test_a_replay_of_an_indefinite_matrix_names_it():
    T = einsums.create_zero_tensor("metric", [2, 2])
    np.asarray(T)[...] = np.diag([1.0, -1.0])
    g = cg.Graph("indefinite")
    with cg.capture(g):
        la.potrf(T)
    with pytest.raises(RuntimeError, match="'metric' is not positive definite"):
        g.execute()
