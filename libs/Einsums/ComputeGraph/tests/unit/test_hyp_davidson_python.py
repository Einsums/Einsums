# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""The solve node from Python, against numpy: ``add_davidson``, ``add_lanczos_exp`` and ``add_lanczos``.

The Davidson case draws the operator's size, coupling and element type, how many roots, how many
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


@given(seed=st.integers(0, 2**31), n=st.integers(1, 50), dt=DTYPES, coupling=st.sampled_from([0.0, 0.05, 0.5]),
       length=st.sampled_from([0.0, 1e-6, 0.1, 1.0, 10.0]), angle=st.floats(0, 2 * np.pi), vectors=st.integers(0, 3),
       space=st.sampled_from([6, 12, 40]), in_place=st.booleans(), optimize=st.booleans())
@settings(max_examples=sanitizer_examples(80), deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_hyp_lanczos_exponential_diff(seed, n, dt, coupling, length, angle, vectors, space, in_place, optimize):
    rng = np.random.default_rng(seed)
    a = _hermitian(rng, n, coupling, dt)
    a = a / max(1.0, 0.05 * n)
    factor = length * np.exp(1j * angle) if is_complex(dt) else length * np.sign(np.cos(angle))
    shape = [n] if vectors == 0 else [n, vectors]
    c0 = rng.uniform(-1, 1, size=shape) + (1j * rng.uniform(-1, 1, size=shape) if is_complex(dt) else 0)
    c0 = np.asfortranarray(c0.astype(dt))
    c = einsums.asarray(c0)
    r, s, out = (einsums.create_zero_tensor(name, shape, dtype=dt) for name in ("r", "s", "out"))
    y = c if in_place else out
    A = einsums.asarray(a)
    g = cg.Graph("exponential")
    # The parts a small basis needs grow steeply as the tolerance falls: six vectors take thousands here for 1e-12.
    tolerance = 1e-6 if space == 6 else 1e-12
    step = cg.add_lanczos_exp(g, "step", [r], [s], [c], [y], factor, tolerance=tolerance, max_space=space, several=vectors > 0)
    with cg.capture(step.body):
        einsums.einsum("ij;j->i" if vectors == 0 else "ij;jb->ib", s, A, r)
    if optimize:
        g.apply(cg.default_pass_manager())
    g.execute()
    wide = np.complex128 if is_complex(dt) else np.float64
    w, u = np.linalg.eigh(a.astype(wide))
    inner = u.conj().T @ c0.astype(wide)
    expected = (u * np.exp(factor * w)) @ inner
    # Round-off is relative to the largest amplification, which the result may not contain.
    size = np.exp((np.real(factor) * w).max()) * np.linalg.norm(c0, axis=0).max()
    slack = 200 * np.finfo(dt).eps * (1 + length * np.abs(w).max()) * np.sqrt(n) * max(step.iterations, 1)
    assert np.linalg.norm(np.asarray(y) - expected, axis=0).max() <= (slack + 10 * tolerance) * size


def test_lanczos_coefficients_give_the_spectrum():
    rng = np.random.default_rng(4)
    a, c0 = _hermitian(rng, 15, 0.3, "float64"), rng.uniform(-1, 1, size=15)
    A, c = einsums.asarray(a), einsums.asarray(c0)
    r, s = einsums.create_zero_tensor("r", [15]), einsums.create_zero_tensor("s", [15])
    al, be = einsums.create_zero_tensor("al", [20]), einsums.create_zero_tensor("be", [20])
    g = cg.Graph("spectrum")
    solve = cg.add_lanczos(g, "spectrum", [r], [s], [c], al, be, orthogonalize=True)
    with cg.capture(solve.body):
        einsums.einsum("ij;j->i", s, A, r)
    g.execute()
    # Twenty steps in a space of fifteen: the rest is zero and carries no weight.
    assert solve.products == 15
    alphas, betas = np.array(al), np.array(be)
    assert not alphas[15:].any() and not betas[15:].any()
    energies, vectors = np.linalg.eigh(np.diag(alphas) + np.diag(betas[1:], 1) + np.diag(betas[1:], -1))
    weights = betas[0] ** 2 * vectors[0] ** 2
    w, u = np.linalg.eigh(a)
    keep = weights > 1e-20
    np.testing.assert_allclose(energies[keep], w, atol=1e-11)
    np.testing.assert_allclose(weights[keep], (u.T @ c0) ** 2, atol=1e-11)
