#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------
"""CROP through ``cg.accelerate``, against the published algorithm and its own theory.

The oracle stores what Algorithm 2.2 of arXiv:2410.03970 stores, the vectors ``x`` and
their residuals ``f``, and solves its least-squares problem on the vectors. The
accelerator stores ``x + f`` and ``f`` and solves the normal equations, so the two share
no arithmetic but the inputs.
"""

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums import linalg as la
from einsums.testing import ALL_DTYPES, assert_close, tolerance_for


class PaperCrop:
    """Algorithm 2.2 with a depth of ``k - 1``, and the accelerator's options around it."""

    def __init__(self, k=3, start=1, evict="oldest", restart=None, beta=0.0, weights=(1.0,)):
        self.k, self.start, self.evict, self.restart, self.beta, self.weights = k, start, evict, restart, beta, weights
        self.x, self.f, self.norms, self.taken = [], [], [], 0

    def flat(self, f):
        v = np.concatenate([np.sqrt(w) * np.ravel(c).astype(complex) for w, c in zip(self.weights, f, strict=True)])
        return np.concatenate([v.real, v.imag])

    def step(self, ts, es):
        """``ts`` already hold ``x + f`` for the trial ``x`` whose residual is ``es``."""
        x, f = [t - e for t, e in zip(ts, es)], [e.copy() for e in es]
        if len(self.x) == self.k:
            victim = 0 if self.evict == "oldest" else int(np.argmax([np.linalg.norm(self.flat(old)) for old in self.f]))
            del self.x[victim], self.f[victim]
        norm = np.linalg.norm(self.flat(f))
        if self.restart is not None and self.norms and norm > self.restart * min(self.norms):
            self.x, self.f, self.norms = [], [], []
        self.norms.append(norm)
        if self.taken >= self.start and self.x:
            newest = self.flat(f)
            gamma = np.linalg.lstsq(np.stack([self.flat(old) - newest for old in self.f], axis=1), -newest, rcond=None)[0]
            c = [*gamma, 1.0 - gamma.sum()]
            x = [sum(ci * xi for ci, xi in zip(c, xs)) for xs in zip(*self.x, x)]
            f = [sum(ci * fi for ci, fi in zip(c, fs)) for fs in zip(*self.f, f)]
        self.x.append(x)
        self.f.append(f)
        self.taken += 1
        for t, xi, fi in zip(ts, x, f):
            t[...] = xi + (1.0 + self.beta) * fi


def _random(rng, shape, dtype):
    return rng.standard_normal(shape) + (1j * rng.standard_normal(shape) if dtype.startswith("complex") else 0.0)


OPTION_SETS = [
    {},
    {"k": 2},
    {"k": 5},
    {"start": 4},
    {"evict": "largest_error"},
    {"restart": 2.0},
    {"beta": -0.3},
    {"beta": 0.5},
    {"start": 3, "evict": "largest_error", "restart": 2.5, "beta": -0.4},
]


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("options", OPTION_SETS, ids=str)
def test_crop_matches_the_published_algorithm(dtype, options):
    """Two weighted pairs and a carried one, on errors that fall, creep back and jump so that every option acts."""
    rng = np.random.default_rng(77)
    shapes, weights = [(4, 3), (7,), (2, 5)], [2.0, 0.5]
    ts, ss = ([einsums.zeros(shape, dtype=dtype) for shape in shapes] for _ in range(2))
    pairs = list(zip(ts, ss))
    acc = cg.accelerate(pairs[:2], method="crop", weights=weights, carry=pairs[2:], **options)
    oracle = PaperCrop(weights=[*weights, 0.0], **options)
    want = [np.zeros(shape, dtype=np.result_type(dtype, np.complex128 if dtype.startswith("complex") else np.float64)) for shape in shapes]
    rtol, atol = tolerance_for(dtype)
    restarted = False
    for length in [1.0, 0.6, 0.9, 0.3, 0.5, 0.2, 0.9, 0.8, 0.4, 0.7, 0.1, 0.15]:
        steps = [(length * _random(rng, shape, dtype)).astype(dtype) for shape in shapes]
        for t, s, step in zip(ts, ss, steps):
            np.asarray(s)[...] = step
            la.axpby(1.0, s, 1.0, t)
        acc.step()
        restarted |= acc.diagnostics.restarted
        for w, step in zip(want, steps):
            w += step
        oracle.step(want, steps)
        for t, w in zip(ts, want):
            assert_close(t, w.astype(dtype), rtol=200 * rtol, atol=200 * atol)
        assert acc.history_size <= options.get("k", 3)
    assert restarted == ("restart" in options)


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_three_snapshots_do_what_a_full_history_does_on_a_hermitian_problem(dtype):
    """The theory of the method: truncating CROP loses nothing there, and truncating DIIS does."""
    rng = np.random.default_rng(5)
    n = 20
    q, _ = np.linalg.qr(_random(rng, (n, n), dtype))
    A = (q * np.linspace(0.05, 1.6, n)) @ q.conj().T
    b = _random(rng, n, dtype)

    def run(method, k):
        t, s = einsums.zeros((n,), dtype=dtype), einsums.zeros((n,), dtype=dtype)
        acc, trace = cg.accelerate([(t, s)], method=method, k=k), []
        for _ in range(9):
            np.asarray(s)[...] = b - A @ np.asarray(t)
            la.axpby(1.0, s, 1.0, t)
            acc.step()
            trace.append(np.asarray(t).copy())
        return np.array(trace)

    full = run("diis", 20)
    np.testing.assert_allclose(run("crop", 3), full, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(run("crop", 20), full, rtol=1e-8, atol=1e-8)
    assert np.abs(run("diis", 3) - full).max() > 1e-3
    assert np.abs(run("crop", 2) - full).max() > 1e-3


def test_crop_in_a_captured_loop_and_after_loading(tmp_path):
    rng = np.random.default_rng(9)
    n = 16
    A = rng.standard_normal((n, n))
    A = 0.02 * (A + A.T) + np.diag(np.linspace(0.3, 1.5, n))
    exact = rng.standard_normal(n)

    a, b = einsums.zeros((n, n), name="a"), einsums.zeros((n,), name="b")
    np.asarray(a)[...] = A
    np.asarray(b)[...] = A @ exact
    t, s = einsums.zeros((n,), name="t"), einsums.zeros((n,), name="s")
    acc = cg.accelerate([(t, s)], method="crop")
    g = cg.Graph("crop")
    with cg.capture(g):
        la.axpby(1.0, b, 0.0, s)
        einsums.einsum("ij;j->i", s, a, t, c_pf=1.0, ab_pf=-1.0)
        la.axpby(1.0, s, 1.0, t)
        cg.accelerator_step(acc)
    path = str(tmp_path / "crop.eig.json")
    cg.save_graph(g, path)

    def solve(graph):
        np.asarray(t)[...] = 0.0
        for _ in range(40):
            graph.execute()
        return np.asarray(t).copy()

    first = solve(g)
    np.testing.assert_allclose(first, exact, atol=1e-10)
    loaded = cg.load_graph(path)
    (again,) = cg.accelerators(loaded)
    assert again.method == "crop" and again.history_size == 0
    cg.bind(loaded, {"a": a, "b": b, "t": t, "s": s})
    np.testing.assert_array_equal(solve(loaded), first)


def test_the_factory():
    t, s = einsums.zeros((3,)), einsums.zeros((3,))
    assert [cg.accelerate([(t, s)], method=m)._acc.max_history for m in ("diis", "crop")] == [8, 3]
    assert cg.accelerate([(t, s)]).method == "diis"
    assert isinstance(cg.diis([(t, s)]), cg.Accelerator) and cg.DIISAccelerator is cg.Accelerator
    with pytest.raises(ValueError, match="'crop', 'diis'"):
        cg.accelerate([(t, s)], method="broyden")
    with pytest.raises(ValueError, match="history of at least 2"):
        cg.accelerate([(t, s)], method="crop", k=1)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("method, k", [("diis", 8), ("crop", 3)])
def test_history_bytes_ramp_to_k_copies(dtype, method, k):
    t, s, c, d = (einsums.zeros(shape, dtype=dtype) for shape in [(2, 3), (2, 3), (4,), (4,)])
    acc = cg.accelerate([(t, s)], method=method, carry=[(c, d)])
    assert acc.history_bytes == 0
    rng = np.random.default_rng(3)
    for it in range(k + 2):
        np.asarray(s)[...] = _random(rng, (2, 3), dtype)
        acc.step()
        assert acc.history_bytes == min(it + 1, k) * (6 + 6 + 4) * np.dtype(dtype).itemsize
    acc.reset()
    assert acc.history_bytes == 0
