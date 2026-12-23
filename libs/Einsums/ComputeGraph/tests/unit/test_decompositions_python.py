# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""``pow``, ``qr``, ``svd`` and ``det`` into given tensors, eagerly and through a graph, against numpy."""

from __future__ import annotations

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums import linalg as la
from einsums.testing import ALL_DTYPES, assert_close

captured = pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
every_dtype = pytest.mark.parametrize("dtype", ALL_DTYPES)
shapes = pytest.mark.parametrize("shape", [(5, 3), (3, 5), (4, 4)], ids=str)


def _random(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def _zeros(shape, dtype):
    return einsums.asarray(np.zeros(shape, dtype=dtype))


def _real(dtype):
    return np.zeros(0, dtype=dtype).real.dtype


def _run(captured, body):
    if not captured:
        body()
        return
    g = cg.Graph("decompositions")
    with cg.capture(g):
        body()
    g.execute()


@every_dtype
@captured
@pytest.mark.parametrize("alpha", [0.5, -0.5, -1.0, 2.0])
def test_pow(dtype, captured, alpha):
    m = _random((4, 4), dtype, 1)
    A = (m @ m.conj().T + 4 * np.eye(4)).astype(dtype)
    w, V = np.linalg.eigh(A)
    want = (V * w**alpha) @ V.conj().T
    T, out = einsums.asarray(A), _zeros((4, 4), dtype)
    _run(captured, lambda: la.pow(out, T, alpha))
    assert_close(np.asarray(out), want, dtype=dtype)
    assert_close(np.asarray(la.pow(T, alpha)), want, dtype=dtype)
    np.testing.assert_array_equal(np.asarray(T), A)


@every_dtype
@captured
@shapes
@pytest.mark.parametrize("full", [False, True], ids=["thin", "full"])
def test_qr_and_svd(dtype, captured, shape, full):
    (m, n), k = shape, min(shape)
    A = _random(shape, dtype, 2)
    T = einsums.asarray(A)
    Q, R = _zeros((m, m if full else k), dtype), _zeros((m if full else k, n), dtype)
    U, S, Vt = _zeros((m, m if full else k), dtype), _zeros((k,), _real(dtype)), _zeros((n if full else k, n), dtype)

    def body():
        la.qr(Q, R, T)
        la.svd(U, S, Vt, T)

    _run(captured, body)
    q, r, u, s, vt = (np.asarray(x) for x in (Q, R, U, S, Vt))
    assert_close(q @ r, A, dtype=dtype)
    assert_close(q.conj().T @ q, np.eye(q.shape[1]), dtype=dtype)
    np.testing.assert_array_equal(np.tril(r, -1), 0)
    assert_close((u[:, :k] * s) @ vt[:k], A, dtype=dtype)
    assert_close(s, np.linalg.svd(A, compute_uv=False), dtype=dtype)
    np.testing.assert_array_equal(np.asarray(T), A)


@every_dtype
@captured
def test_det_with_its_sign(dtype, captured):
    # Swapping two rows flips the sign, so one of the pair has an odd permutation whatever LAPACK chose.
    A = _random((4, 4), dtype, 3)
    for matrix in (A, A[[1, 0, 2, 3]]):
        T, d = einsums.asarray(matrix), _zeros((1,), dtype)
        _run(captured, lambda T=T, d=d: la.det(d, T))
        assert_close(np.asarray(d)[0], np.linalg.det(matrix), dtype=dtype)
        assert_close(la.det(T), np.linalg.det(matrix), dtype=dtype)


@every_dtype
def test_a_view_is_an_operand(dtype):
    A = _random((3, 3), dtype, 4)
    big = einsums.asarray(np.pad(A, 1))
    Q, R = _zeros((3, 3), dtype), _zeros((3, 3), dtype)
    la.qr(Q, R, big[1:4, 1:4])
    assert_close(np.asarray(Q) @ np.asarray(R), A, dtype=dtype)


def test_a_returning_form_names_the_one_a_capture_records():
    T = einsums.asarray(np.eye(3))
    with cg.capture(cg.Graph("returning")):
        for name, args in (("pow", (0.5,)), ("qr", ()), ("svd", ()), ("det", ())):
            with pytest.raises(Exception, match=rf"Use cg::{name}\(&"):
                getattr(la, name)(T, *args)
