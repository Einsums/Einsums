# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.

"""Hypothesis differential: LAPACK family vs numpy.linalg.

Covers gesv (solve), posv, potrf, trtrs, sygv/hegv, gels, invert, det, trace, pow, eig (syev real / heev complex), svd and
qr across real/complex dtypes, square and (for svd/qr) rectangular shapes, and
the degenerate N=1 boundary. Matrix DATA is varied via a drawn seed.

Sign/phase ambiguity is dodged by comparing invariants: eigenvalues for eig,
singular values for svd, the reconstruction A == Q @ R for qr, and direct values
for solve / invert / det / trace. Solve/invert/det use diagonally dominant inputs
so the comparison isn't swamped by conditioning noise.

This surface was clean when added (no bug found); the test guards it against
regressions on the degenerate / complex / rectangular cases.

Every op is drawn over all four dtypes and judged at the rounding of the drawn
dtype, scaled the way each routine's error bound is: by the norm of the result
for the backward-stable factorizations, and by the condition number as well for
solve, invert and det, whose forward error carries it.
"""
from __future__ import annotations


import numpy as np
from hypothesis import HealthCheck, example, given, settings
from _sanitizer_scaling import sanitizer_examples
from hypothesis import strategies as st

import einsums
from _dtype_draws import DTYPES, assert_rounding_close, is_complex, random_array, real_of, rounded, wide



def _rnd(shape, dt, rng):
    return random_array(shape, dt, rng)


def _spd(n, dt, rng):
    """Hermitian positive definite, with eigenvalues no smaller than one."""
    m = _rnd((n, n), dt, rng)
    return rounded(m @ m.conj().T + np.eye(n), dt)


def _dom(n, dt, rng):
    """Diagonally dominant -> invertible, well-conditioned."""
    m = _rnd((n, n), dt, rng)
    m[np.diag_indices(n)] = m[np.diag_indices(n)] + (n + 2.0)
    return rounded(m, dt)


@given(op=st.sampled_from(["gesv", "posv", "potrf", "trtrs", "sygv", "gels", "invert", "det", "trace", "pow", "eig", "svd", "qr"]),
       n=st.integers(1, 5), m=st.integers(1, 5), nrhs=st.integers(1, 3),
       dt=DTYPES, seed=st.integers(0, 2**31 - 1))
@settings(max_examples=sanitizer_examples(300), deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.filter_too_much])
@example(op="invert", n=1, m=1, nrhs=1, dt="float64", seed=0)   # degenerate 1x1 inverse
@example(op="eig", n=1, m=1, nrhs=1, dt="complex128", seed=0)   # degenerate 1x1 Hermitian eig
@example(op="svd", n=1, m=3, nrhs=1, dt="float64", seed=0)      # rectangular svd
@example(op="eig", n=1, m=1, nrhs=1, dt="complex64", seed=0)    # degenerate 1x1 Hermitian eig, single precision
def test_hyp_lapack_diff(op, n, m, nrhs, dt, seed):
    rng = np.random.default_rng(seed)
    cplx = is_complex(dt)
    if op == "gesv":
        A0 = _dom(n, dt, rng)
        B0 = _rnd((n, nrhs), dt, rng)
        X = np.linalg.solve(A0, B0)
        Bt = einsums.asarray(B0, dtype=dt)
        einsums.linalg.gesv(einsums.asarray(A0, dtype=dt), Bt)
        assert_rounding_close(Bt, X, dt, np.abs(X).max(), factor=np.linalg.cond(A0),
                              err_msg=f"gesv n={n} nrhs={nrhs} {dt} s={seed}")
    elif op == "posv":
        A0 = _spd(n, dt, rng)
        B0 = _rnd((n, nrhs), dt, rng)
        X = np.linalg.solve(A0, B0)
        Bt = einsums.asarray(B0, dtype=dt)
        einsums.linalg.posv(einsums.asarray(A0, dtype=dt), Bt)
        assert_rounding_close(Bt, X, dt, np.abs(X).max(), factor=np.linalg.cond(A0),
                              err_msg=f"posv n={n} nrhs={nrhs} {dt} s={seed}")
    elif op == "potrf":
        A0 = _spd(n, dt, rng)
        At = einsums.asarray(A0, dtype=dt)
        assert einsums.linalg.potrf(At) == 0
        L = np.asarray(At).astype(wide(dt))
        assert np.all(np.triu(L, 1) == 0)
        assert_rounding_close(L @ L.conj().T, A0, dt, np.linalg.norm(A0, 2), factor=n, err_msg=f"potrf n={n} {dt} s={seed}")
    elif op == "trtrs":
        A0 = _dom(n, dt, rng)
        B0 = _rnd((n, nrhs), dt, rng)
        lower, unit = bool(rng.integers(2)), bool(rng.integers(2))
        trans = "NTC"[rng.integers(3)]
        # The whole matrix is handed over, so reading the other triangle or a unit diagonal shows up.
        tri = np.tril(A0) if lower else np.triu(A0)
        if unit:
            np.fill_diagonal(tri, 1.0)
        op_tri = {"N": tri, "T": tri.T, "C": tri.conj().T}[trans]
        X = np.linalg.solve(op_tri, B0)
        Bt = einsums.asarray(B0, dtype=dt)
        einsums.linalg.trtrs(einsums.asarray(A0, dtype=dt), Bt, lower=lower,
                             trans=getattr(einsums.linalg.Transpose, trans), unit=unit)
        assert_rounding_close(Bt, X, dt, np.abs(X).max(), factor=np.linalg.cond(op_tri),
                              err_msg=f"trtrs n={n} nrhs={nrhs} lower={lower} trans={trans} unit={unit} {dt} s={seed}")
    elif op == "sygv":
        mat = _rnd((n, n), dt, rng)
        A0, S0 = rounded((mat + mat.conj().T) / 2.0, dt), _spd(n, dt, rng)
        Linv = np.linalg.inv(np.linalg.cholesky(S0))
        reduced = Linv @ A0 @ Linv.conj().T
        w = np.linalg.eigvalsh((reduced + reduced.conj().T) / 2.0)
        At, Wt = einsums.asarray(A0, dtype=dt), einsums.asarray(np.zeros(n), dtype=real_of(dt))
        (einsums.linalg.hegv if cplx else einsums.linalg.sygv)(At, einsums.asarray(S0, dtype=dt), Wt)
        scale = np.linalg.norm(A0, 2) * np.linalg.norm(Linv, 2)**2
        got, V = np.asarray(Wt).astype(np.float64), np.asarray(At).astype(wide(dt))
        assert_rounding_close(got, w, dt, scale, factor=n * np.linalg.cond(S0), err_msg=f"sygv n={n} {dt} s={seed}")
        assert_rounding_close(V.conj().T @ S0 @ V, np.eye(n), dt, 1.0, factor=n * np.linalg.cond(S0),
                              err_msg=f"sygv metric n={n} {dt} s={seed}")
    elif op == "gels":
        # Singular values between one and two, so the problem is well conditioned at any shape.
        k = min(m, n)
        U, _ = np.linalg.qr(_rnd((m, k), dt, rng))
        V, _ = np.linalg.qr(_rnd((n, k), dt, rng))
        A0 = rounded((U * rng.uniform(1.0, 2.0, k)) @ V.conj().T, dt)
        B0 = _rnd((m, nrhs), dt, rng)
        X = np.linalg.pinv(A0) @ B0
        Bt = einsums.asarray(np.vstack([B0, np.zeros((max(m, n) - m, nrhs))]), dtype=dt)
        einsums.linalg.gels(einsums.asarray(A0, dtype=dt), Bt)
        assert_rounding_close(np.asarray(Bt)[:n], X, dt, np.linalg.norm(B0), factor=4 * max(m, n),
                              err_msg=f"gels m={m} n={n} nrhs={nrhs} {dt} s={seed}")
    elif op == "invert":
        A0 = _dom(n, dt, rng)
        At = einsums.asarray(A0, dtype=dt)
        einsums.linalg.invert(At)
        inv = np.linalg.inv(A0)
        assert_rounding_close(At, inv, dt, np.abs(inv).max(), factor=np.linalg.cond(A0),
                              err_msg=f"invert n={n} {dt} s={seed}")
    elif op == "det":
        A0 = _dom(n, dt, rng)
        # Rows shuffled, so the permutation of the factorization has either parity.
        A0 = A0[rng.permutation(n)]
        # A perturbation dA moves det(A) by det(A) tr(A^-1 dA), so the relative
        # error is bounded by n times the condition number times the rounding.
        want = np.linalg.det(A0)
        assert_rounding_close(einsums.linalg.det(einsums.asarray(A0, dtype=dt)), want, dt, np.abs(want), factor=n * np.linalg.cond(A0),
                              err_msg=f"det n={n} {dt} s={seed}")
    elif op == "trace":
        A0 = _rnd((n, n), dt, rng)
        assert_rounding_close(einsums.linalg.trace(einsums.asarray(A0, dtype=dt)), np.trace(A0), dt, np.abs(np.diag(A0)).sum(),
                              err_msg=f"trace n={n} {dt} s={seed}")
    elif op == "pow":
        A0 = _spd(n, dt, rng)
        alpha = (0.5, -0.5, -1.0, 2.0)[rng.integers(4)]
        w, V = np.linalg.eigh(A0)
        want = (V * w**alpha) @ V.conj().T
        out = einsums.asarray(np.zeros((n, n)), dtype=dt)
        einsums.linalg.pow(out, einsums.asarray(A0, dtype=dt), alpha)
        assert_rounding_close(out, want, dt, np.linalg.norm(want, 2), factor=n * np.linalg.cond(A0),
                              err_msg=f"pow n={n} alpha={alpha} {dt} s={seed}")
    elif op == "eig":
        mat = _rnd((n, n), dt, rng)
        A0 = rounded((mat + mat.conj().T) / 2.0, dt)
        w = np.linalg.eigvalsh(A0)
        Wt = einsums.asarray(np.zeros(n), dtype=real_of(dt))
        (einsums.linalg.heev if cplx else einsums.linalg.syev)(einsums.asarray(A0, dtype=dt), Wt)
        # Each eigenvalue of a Hermitian matrix is good to a small multiple of eps * ||A||.
        assert_rounding_close(np.sort(np.asarray(Wt).astype(np.float64)), np.sort(w), dt, np.linalg.norm(A0, 2), factor=n,
                              err_msg=f"eig n={n} {dt} s={seed}")
    elif op == "svd":
        A0 = _rnd((m, n), dt, rng)
        s = np.linalg.svd(A0, compute_uv=False)
        full = bool(rng.integers(2))
        k = min(m, n)
        U = einsums.asarray(np.zeros((m, m if full else k)), dtype=dt)
        S = einsums.asarray(np.zeros(k), dtype=real_of(dt))
        Vt = einsums.asarray(np.zeros((n if full else k, n)), dtype=dt)
        einsums.linalg.svd(U, S, Vt, einsums.asarray(A0, dtype=dt))
        rebuilt = (np.asarray(U).astype(wide(dt))[:, :k] * np.asarray(S)) @ np.asarray(Vt).astype(wide(dt))[:k]
        assert_rounding_close(rebuilt, A0, dt, s.max(), factor=max(m, n), err_msg=f"svd product m={m} n={n} full={full} {dt} s={seed}")
        assert_rounding_close(np.sort(np.asarray(S).astype(np.float64))[::-1], np.sort(s)[::-1], dt, s.max(), factor=max(m, n),
                              err_msg=f"svd m={m} n={n} {dt} s={seed}")
    else:  # qr -> A == Q @ R
        A0 = _rnd((m, n), dt, rng)
        k = m if rng.integers(2) else min(m, n)
        Q, R = einsums.asarray(np.zeros((m, k)), dtype=dt), einsums.asarray(np.zeros((k, n)), dtype=dt)
        einsums.linalg.qr(Q, R, einsums.asarray(A0, dtype=dt))
        QR = np.asarray(Q).astype(wide(dt)) @ np.asarray(R).astype(wide(dt))
        assert_rounding_close(QR, A0, dt, np.linalg.norm(A0, 2), factor=max(m, n),
                              err_msg=f"qr m={m} n={n} {dt} s={seed}")
