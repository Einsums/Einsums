# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""``einsums.graph.add_davidson``: the solve node from Python, against numpy.

The Hypothesis case draws the operator's size, coupling and element type, how many roots, how many
vectors the body takes, whether there is a diagonal, and how small the basis is.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import einsums
import einsums.graph as cg
from _dtype_draws import DTYPES, is_complex
from _sanitizer_scaling import sanitizer_examples

_REAL = {"float32": "float32", "float64": "float64", "complex64": "float32", "complex128": "float64"}


def _hermitian(rng, n, coupling, dtype):
    a = rng.uniform(-coupling, coupling, size=(n, n))
    if is_complex(dtype):
        a = a + 1j * rng.uniform(-coupling, coupling, size=(n, n))
    a = (a + a.conj().T) / 2 + np.diag(0.4 * np.arange(n) + rng.uniform(-1, 1, size=n))
    return a.astype(dtype)


def _solve(a, roots, block, diagonal=True, optimize=False, **options):
    n, dtype = a.shape[0], str(a.dtype)
    shape = [n] if block == 0 else [n, block]
    r, s = einsums.create_zero_tensor("r", shape, dtype=dtype), einsums.create_zero_tensor("s", shape, dtype=dtype)
    w = einsums.create_zero_tensor("w", [roots], dtype=_REAL[dtype])
    x = einsums.create_zero_tensor("x", [n, roots], dtype=dtype)
    A = einsums.asarray(a)
    d = [einsums.asarray(np.ascontiguousarray(np.diag(a).real))] if diagonal else None
    g = cg.Graph("davidson")
    solve = cg.add_davidson(g, "roots", [r], [s], w, [x], d, **options)
    with cg.capture(solve.body):
        einsums.einsum("ij;j->i" if block == 0 else "ij;jb->ib", s, A, r)
    if optimize:
        g.apply(cg.default_pass_manager())
    g.execute()
    return solve, np.array(w), np.array(x)


@given(seed=st.integers(0, 2**31), n=st.integers(1, 70), dt=DTYPES, coupling=st.sampled_from([0.0, 0.05, 0.5, 3.0]), data=st.data(),
       diagonal=st.booleans(), optimize=st.booleans())
@settings(max_examples=sanitizer_examples(80), deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_hyp_davidson_diff(seed, n, dt, coupling, data, diagonal, optimize):
    roots = data.draw(st.integers(1, min(n, 5)), label="roots")
    block = data.draw(st.integers(0, 4), label="block")
    space = data.draw(st.sampled_from([0, min(n, 2 * roots), min(n, 3 * roots + 2)]), label="space")
    a = _hermitian(np.random.default_rng(seed), n, coupling, dt)
    tolerance = 1e-8 if dt in ("float64", "complex128") else 1e-3
    solve, w, x = _solve(a, roots, block, diagonal, optimize, tolerance=tolerance, max_space=space, max_iterations=2000,
                         allow_unconverged=True)
    # How fast a restricted space converges depends on the gap above the wanted roots, which the draw
    # does not bound: two vectors and no diagonal is steepest descent, and a gap of 0.0015 in a spread
    # of 22 takes it tens of thousands of iterations. Such a solve may stop early, but must say so.
    assert solve.converged or space != 0
    wide = a.astype(np.complex128 if is_complex(dt) else np.float64)
    slack = 100 * np.finfo(dt).eps * max(1.0, np.abs(wide).sum(axis=0).max()) * np.sqrt(n)
    x = x.astype(wide.dtype)
    exact = np.linalg.eigvalsh(wide)[:roots]
    residuals = np.linalg.norm(wide @ x - x * w, axis=0)
    np.testing.assert_allclose(x.conj().T @ x, np.eye(roots), atol=slack)
    if not solve.converged:
        # The residuals it reports are the true ones, and the values bound the lowest ones from above.
        assert max(solve.residuals) > tolerance
        np.testing.assert_allclose(solve.residuals, residuals, atol=slack)
        assert (w >= exact - slack).all()
        return
    # Each pair satisfies the eigenvalue equation, and the pairs are the lowest ones.
    assert residuals.max() <= tolerance + slack
    np.testing.assert_allclose(w, exact, atol=tolerance + slack)


def test_a_solve_that_does_not_converge_raises_unless_told_not_to():
    a = _hermitian(np.random.default_rng(1), 80, 0.5, "float64")
    with pytest.raises(RuntimeError, match="not converged after 2 iteration"):
        _solve(a, 2, 0, max_iterations=2)
    solve, w, _ = _solve(a, 2, 0, max_iterations=2, allow_unconverged=True)
    assert not solve.converged and solve.iterations == 2 and len(solve.residuals) == 2
    assert w[0] >= np.linalg.eigvalsh(a)[0] - 1e-12


def test_a_correction_body_projects_the_search():
    a = _hermitian(np.random.default_rng(2), 20, 0.3, "float64")
    a[::2, 1::2] = a[1::2, ::2] = 0
    r, s = einsums.create_zero_tensor("r", [20]), einsums.create_zero_tensor("s", [20])
    w, x = einsums.create_zero_tensor("w", [2]), einsums.create_zero_tensor("x", [20, 2])
    A, keep = einsums.asarray(a), einsums.asarray(np.arange(20) % 2 * 1.0)
    g = cg.Graph("projected")
    solve = cg.add_davidson(g, "roots", [r], [s], w, [x], correction=True)
    with cg.capture(solve.body):
        einsums.einsum("ij;j->i", s, A, r)
    with cg.capture(solve.correction):
        einsums.linalg.elementwise("i <- r * k", r, r=r, k=keep)
    g.execute()
    np.testing.assert_allclose(np.asarray(w), np.linalg.eigvalsh(a[1::2, 1::2])[:2], atol=1e-8)
