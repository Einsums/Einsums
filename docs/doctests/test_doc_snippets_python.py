# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------
"""The Python examples from the manual, run as written.

Its companion ``check_doc_claims.py`` settles whether a documented name exists. This file settles
whether documented *behaviour* is real, which is the half a name check cannot reach: the manual
claimed for some time that "All Einsums functions exposed to Python can also consume NumPy
arrays", and every one of them raises ``TypeError`` on a raw array. No spelling was wrong, so
nothing but running the code could have caught it.
"""

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums import linalg


@pytest.fixture
def ab():
    """A deterministic operand pair, so value assertions mean something."""
    a = einsums.create_random_tensor("A", [6, 6])
    b = einsums.create_random_tensor("B", [6, 6])
    return a, b


# ── howto/from_numpy.rst ────────────────────────────────────────────────────


def test_einsum_matches_numpy(ab):
    a, b = ab
    c = einsums.zeros([6, 6])
    einsums.einsum("ik;kj->ij", c, a, b)
    assert np.allclose(np.asarray(c), np.asarray(a) @ np.asarray(b))


def test_spec_separator_is_a_semicolon(ab):
    """NumPy's comma is rejected. The page says so; this keeps it true."""
    a, b = ab
    c = einsums.zeros([6, 6])
    with pytest.raises(ValueError):
        einsums.einsum("ik,kj->ij", c, a, b)


def test_arrow_left_spelling_is_equivalent(ab):
    a, b = ab
    lhs, rhs = einsums.zeros([6, 6]), einsums.zeros([6, 6])
    einsums.einsum("ik;kj->ij", lhs, a, b)
    einsums.einsum("ij <- ik ; kj", rhs, a, b)
    assert np.allclose(np.asarray(lhs), np.asarray(rhs))


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda a, b, c: einsums.einsum("ik;kj->ij", c, a, b), id="einsum"),
        pytest.param(lambda a, b, c: einsums.permute("ij->ji", c, a), id="permute"),
        pytest.param(lambda a, b, c: linalg.dot(a, b), id="dot"),
        pytest.param(lambda a, b, c: linalg.sum(einsums.zeros([]), a), id="sum"),
    ],
)
def test_operations_reject_raw_numpy_arrays(call):
    """The correction to a claim that stood in the manual: they do not accept them.

    If this ever starts passing raw arrays, the porting page is the thing to update.
    """
    a, b, c = np.random.rand(4, 4), np.random.rand(4, 4), np.zeros((4, 4))
    with pytest.raises(TypeError):
        call(a, b, c)


def test_conversion_in_copies_and_conversion_out_aliases():
    """The asymmetry the porting page warns about, which is the one that causes real bugs."""
    source = np.random.rand(4, 4)
    tensor = einsums.asarray(source)

    source[0, 0] = 777.0
    assert np.asarray(tensor)[0, 0] != 777.0, "einsums.asarray should copy"

    view = np.asarray(tensor)
    view[1, 1] = -5.0
    assert np.asarray(tensor)[1, 1] == -5.0, "np.asarray should alias"


def test_tensors_are_column_major():
    a = np.ascontiguousarray(np.random.rand(3, 4))
    back = np.asarray(einsums.asarray(a))
    assert back.flags["F_CONTIGUOUS"]
    assert np.allclose(back, a)


@pytest.mark.parametrize(
    "fn,ref",
    [
        (lambda: einsums.zeros([3, 3]), np.zeros((3, 3))),
        (lambda: einsums.ones([3, 3]), np.ones((3, 3))),
        (lambda: einsums.eye(3), np.eye(3)),
    ],
)
def test_constructors_match_numpy(fn, ref):
    assert np.allclose(np.asarray(fn()), ref)


def test_operators_match_numpy(ab):
    a, b = ab
    an, bn = np.asarray(a), np.asarray(b)
    assert np.allclose(np.asarray(a + b), an + bn)
    assert np.allclose(np.asarray(a @ b), an @ bn)


def test_linalg_needs_a_from_import():
    """``import einsums.linalg`` fails because linalg is extension-only, with no module file."""
    with pytest.raises(ModuleNotFoundError):
        __import__("einsums.linalg")
    from einsums import linalg as _ok  # noqa: F401


# ── howto/views.rst ─────────────────────────────────────────────────────────


def test_slicing_returns_a_view_that_writes_through():
    a = einsums.create_random_tensor("A", [6, 6])
    block = a[0:3, 0:3]
    block[0, 0] = 999.0
    assert a[0, 0] == 999.0


def test_orbital_blocks_have_the_documented_shapes():
    nocc, nmo = 2, 5
    f = einsums.zeros([nmo, nmo])
    assert np.asarray(f[:nocc, :nocc]).shape == (nocc, nocc)
    assert np.asarray(f[:nocc, nocc:]).shape == (nocc, nmo - nocc)
    assert np.asarray(f[nocc:, nocc:]).shape == (nmo - nocc, nmo - nocc)


# ── howto/graphs.rst ────────────────────────────────────────────────────────


def test_declared_result_survives_optimize(ab):
    a, b = ab
    reference = np.asarray(a) @ np.asarray(b)

    g = cg.Graph("demo")
    c = g.create_tensor("C", [6, 6], intermediate=False)
    with cg.capture(g):
        einsums.einsum("ik;kj->ij", c, a, b)
    g.optimize()
    g.execute()

    assert np.allclose(np.asarray(c), reference)


def test_scratch_result_is_pruned_and_reported(ab):
    """The trap the page documents, pinned in both directions."""
    a, b = ab
    g = cg.Graph("scratch_result")
    c = g.create_tensor("C", [6, 6])  # scratch by default
    with cg.capture(g):
        einsums.einsum("ik;kj->ij", c, a, b)
    g.optimize()
    g.execute()

    # The graph may have freed C or reused its memory, so a read from Python is refused and names
    # the remedy rather than handing back whatever the buffer held.
    with pytest.raises(BufferError) as refused:
        np.asarray(c)
    assert "tensor 'C' is an intermediate of graph 'scratch_result'" in str(refused.value.__cause__)
    assert "intermediate=False" in str(refused.value.__cause__)
    assert "'C'" in g.explain
    assert "intermediate=false" in g.explain


def test_graph_explain_is_a_property_and_pass_manager_explain_is_a_method(ab):
    """Documented because the inconsistency trips people; asserted so the doc stays right."""
    a, b = ab
    g = cg.Graph("explain_shape")
    c = g.create_tensor("C", [6, 6], intermediate=False)
    with cg.capture(g):
        einsums.einsum("ik;kj->ij", c, a, b)
    g.optimize()

    assert isinstance(g.explain, str)
    assert callable(cg.default_pass_manager().explain)


def test_returning_forms_throw_during_capture(ab):
    a, b = ab
    g = cg.Graph("returning_form")
    with pytest.raises(RuntimeError):
        with cg.capture(g):
            linalg.dot(a, b)


# ── howto/files.rst ─────────────────────────────────────────────────────────


def _tiled_doc(name, grid, stored, rng):
    t = einsums.TiledRuntimeTensorD(name, grid)
    for co in stored:
        t.add_tile(list(co))
        tile = np.asarray(t.tile_view(list(co)), copy=False)
        tile[...] = rng.standard_normal(tile.shape)
    return t


def _stored_dense(path, entry):
    """The tiled entry gathered into a dense array, absent tiles as zeros."""
    f = einsums.io.TensorFile(path, einsums.io.TensorFile.Mode.Read)
    back = einsums.TiledRuntimeTensorD("back", [[1], [1]])
    f.read(entry, back)
    del f
    sizes, offsets = back.tile_sizes(), back.tile_offsets()
    out = np.zeros((sum(sizes[0]), sum(sizes[1])))
    for i in range(len(sizes[0])):
        for j in range(len(sizes[1])):
            if back.has_tile([i, j]):
                out[offsets[0][i] : offsets[0][i] + sizes[0][i], offsets[1][j] : offsets[1][j] + sizes[1][j]] = np.asarray(
                    back.tile_view([i, j]), copy=False
                )
    return out


def test_files_a_tiled_entry_holds_the_grid_and_only_the_stored_tiles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    V = _tiled_doc("V", [[3, 2], [3, 2]], [(0, 0), (1, 1)], np.random.default_rng(5))
    f = einsums.io.TensorFile("ints.etn", einsums.io.TensorFile.Mode.Write)
    f.write("V", V)
    del f

    f = einsums.io.TensorFile("ints.etn", einsums.io.TensorFile.Mode.Read)
    assert f.is_tiled("V")
    assert f.tile_sizes("V") == [[3, 2], [3, 2]]
    assert f.tiles("V") == [[0, 0], [1, 1]]
    one = einsums.create_zero_tensor("one", [1], dtype="float64")
    f.read_tile("V", [1, 1], one)
    assert np.asarray(one).shape == (2, 2)


def test_files_a_loop_reads_updates_and_writes_backed_tiled_tensors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(7)
    grid = [[3, 2], [3, 2]]
    diagonal = [(0, 0), (1, 1)]
    v0 = _tiled_doc("V", grid, diagonal, rng)
    for co in diagonal:
        np.asarray(v0.tile_view(list(co)), copy=False)[...] *= 0.1
    t0 = _tiled_doc("T", grid, diagonal, rng)
    for name, path, t in (("V", "ints.etn", v0), ("T", "amps.etn", t0)):
        f = einsums.io.TensorFile(path, einsums.io.TensorFile.Mode.Write)
        f.write(name, t)
        del f
    v, t = _stored_dense("ints.etn", "V"), _stored_dense("amps.etn", "T")

    # As on the page.
    iterations = 3
    ints = einsums.io.EtnFile("ints.etn")
    amps = einsums.io.EtnFile("amps.etn")

    g = cg.Graph("amplitudes")
    V = einsums.TiledRuntimeTensorD("V", grid)
    cg.annotate(V, backing=ints.entry("V"), graph=g)
    T = einsums.TiledRuntimeTensorD("T", grid)
    cg.annotate(T, backing=amps.entry("T", update=True), graph=g)
    R = g.declare_zero_tiled_tensor("R", grid)
    cg.annotate(R, backing=amps.entry("R", write=True), graph=g)

    body = g.add_loop("iterate", iterations, lambda it: it < iterations - 1)
    with cg.capture(body):
        einsums.einsum("ij <- ik ; kj", R, V, T, c_pf=0.0, ab_pf=1.0)
        einsums.linalg.axpy(1.0, R, T)
    g.apply(cg.default_pass_manager())

    for _ in range(2):  # the second replay continues from what the first published
        g.execute()
        for _ in range(iterations):
            r = v @ t
            t = t + r
        np.testing.assert_allclose(_stored_dense("amps.etn", "T"), t, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_stored_dense("amps.etn", "R"), r, rtol=1e-12, atol=1e-12)
    f = einsums.io.TensorFile("amps.etn", einsums.io.TensorFile.Mode.Read)
    assert f.tiles("T") == [[0, 0], [1, 1]]
    assert f.tiles("R") == [[0, 0], [1, 1]]


# ── ComputeGraph/docs/operations.rst ────────────────────────────────────────


def test_named_element_transforms_and_clip():
    values = np.array([0.25, 0.5, 2.0])
    for name, param, expected in (
        ("exp", None, np.exp(values)),
        ("power", 1.5, values**1.5),
        ("sin", None, np.sin(values)),
        ("log1p", None, np.log1p(values)),
        ("erf", None, [0.2763263901682369, 0.5204998778130465, 0.9953222650189527]),
    ):
        C = einsums.asarray(values)
        linalg.element_transform(C, name, *([] if param is None else [param]))
        assert np.allclose(np.asarray(C), expected), name
    with pytest.raises(ValueError):
        linalg.element_transform(einsums.asarray(values), "power")

    values = np.array([-3.0, 0.5, 4.0, np.nan])
    for bounds, keywords, expected in (
        ((-1.0, 1.0), {}, [-1.0, 0.5, 1.0, np.nan]),
        ((0.0,), {}, [0.0, 0.5, 4.0, np.nan]),
        ((), {"high": 1.0}, [-3.0, 0.5, 1.0, np.nan]),
    ):
        C = einsums.asarray(values)
        linalg.clip(C, *bounds, **keywords)
        assert np.array_equal(np.asarray(C), expected, equal_nan=True)


def test_elementwise_formulas():
    rng = np.random.default_rng(1)
    g, e, v = rng.uniform(size=(2, 2, 3, 3)), -rng.uniform(1, 2, size=2), rng.uniform(1, 2, size=3)
    T = einsums.zeros([2, 2, 3, 3])
    G, eps_occ, eps_vir = einsums.asarray(g), einsums.asarray(e), einsums.asarray(v)
    linalg.elementwise("i,j,a,b <- g / (e[i] + e[j] - v[a] - v[b])", T, g=G, e=eps_occ, v=eps_vir)
    d = e[:, None, None, None] + e[None, :, None, None] - v[None, None, :, None] - v[None, None, None, :]
    assert np.allclose(np.asarray(T), g / d)

    D = einsums.asarray(d)
    linalg.elementwise("i,j,a,b <- -g * expm1(-s * D^2) / D", T, g=G, D=D, s=0.5)
    assert np.allclose(np.asarray(T), -g * np.expm1(-0.5 * d**2) / d)

    # howto/from_numpy.rst
    a, b, w = rng.uniform(size=(4, 5)), rng.uniform(size=(4, 5)), rng.uniform(size=4)
    C = einsums.zeros([4, 5])
    linalg.elementwise("i,j <- a * exp(-b) + v[i]", C, a=einsums.asarray(a), b=einsums.asarray(b), v=einsums.asarray(w))
    assert np.allclose(np.asarray(C), a * np.exp(-b) + w[:, None])


def test_trtrs():
    l, b = np.array([[2.0, 0.0], [1.0, 3.0]]), np.array([1.0, 2.0])
    L, B = einsums.asarray(l), einsums.asarray(b)
    linalg.trtrs(L, B)
    assert np.allclose(np.asarray(B), np.linalg.solve(l, b))
    B = einsums.asarray(b)
    linalg.trtrs(L, B, lower=True, trans=linalg.Transpose.C)
    assert np.allclose(np.asarray(B), np.linalg.solve(l.T, b))


# ── user/python.rst ─────────────────────────────────────────────────────────


def test_numpy_cannot_read_a_result_the_capture_has_not_computed():
    A = einsums.ones([3])
    C = einsums.zeros([3])
    g = cg.Graph("pending")
    with cg.capture(g):
        linalg.axpy(1.0, A, C)
        for read in (np.exp, memoryview, list):
            with pytest.raises((BufferError, RuntimeError), match="pending" if read is list else None):
                read(C)
        assert tuple(C.shape) == (3,)
        assert np.array_equal(np.asarray(A), np.ones(3))
        linalg.element_transform(C, "exp")
    np.asarray(C)[...] = 1.0  # A starting value, set between capture and execute
    g.execute()
    assert np.allclose(np.asarray(C), np.exp(2.0))


# ── ComputeGraph/docs/solvers.rst ───────────────────────────────────────────
# The complete programs on that page are run where they live, in ComputeGraph/examples. These are the
# short forms, on a matrix small enough to check.


@pytest.fixture
def operator():
    n = 30
    rng = np.random.default_rng(3)
    a = rng.uniform(-0.1, 0.1, size=(n, n))
    return a + a.T + np.diag(1.0 + np.arange(n))


def _vectors(shape, count, dtype="float64"):
    return [einsums.create_zero_tensor(f"t{i}", shape, dtype=dtype) for i in range(count)]


def test_davidson_one_vector_and_a_block_of_them(operator):
    n = len(operator)
    A, d = einsums.asarray(operator), einsums.asarray(np.diag(operator).copy())
    for block, spec in ((None, "ij;j->i"), (4, "ij;jb->ib")):
        r, Ar = _vectors([n] if block is None else [n, block], 2)
        w, X = einsums.zeros([3]), einsums.zeros([n, 3])
        g = cg.Graph("davidson")
        solve = cg.add_davidson(g, "roots", [r], [Ar], w, [X], [d], tolerance=1e-8)
        with cg.capture(solve.body):
            einsums.einsum(spec, Ar, A, r)
        g.execute()
        assert np.allclose(np.asarray(w), np.linalg.eigvalsh(operator)[:3])
        assert max(solve.residuals) <= 1e-8 and solve.iterations > 0


def test_davidson_with_vectors_of_two_tensors():
    o, v = 2, 3
    rng = np.random.default_rng(4)
    singles, doubles = (rng.uniform(1, 9, size=s) for s in ((o, v), (o, o, v)))
    d1, d2 = einsums.asarray(singles), einsums.asarray(doubles)
    (r1, s1), (r2, s2) = _vectors([o, v], 2), _vectors([o, o, v], 2)
    w, x1, x2 = einsums.zeros([2]), einsums.zeros([o, v, 2]), einsums.zeros([o, o, v, 2])
    g = cg.Graph("two parts")
    solve = cg.add_davidson(g, "excitations", [r1, r2], [s1, s2], w, [x1, x2], [d1, d2])
    with cg.capture(solve.body):
        linalg.elementwise("i,a <- d * r", s1, d=d1, r=r1)
        linalg.elementwise("i,j,a <- d * r", s2, d=d2, r=r2)
    g.execute()
    assert np.allclose(np.asarray(w), np.sort(np.concatenate([singles.ravel(), doubles.ravel()]))[:2])


def test_davidson_stays_where_its_correction_keeps_it(operator):
    n = len(operator)
    a = operator.copy()
    a[0, 1:] = a[1:, 0] = 0.0  # The lowest state now has a symmetry of its own
    kept = np.ones(n)
    kept[0] = 0.0
    A, d, keep = einsums.asarray(a), einsums.asarray(np.diag(a).copy()), einsums.asarray(kept)
    r, s = _vectors([n], 2)
    w, X = einsums.zeros([1]), einsums.zeros([n, 1])
    g = cg.Graph("symmetry")
    solve = cg.add_davidson(g, "singlets", [r], [s], w, [X], [d], correction=True)
    with cg.capture(solve.body):
        einsums.einsum("ij;j->i", s, A, r)
    with cg.capture(solve.correction):
        linalg.elementwise("i <- r * keep", r, r=r, keep=keep)
    g.execute()
    assert np.asarray(w)[0] == pytest.approx(np.linalg.eigvalsh(a[1:, 1:])[0])


def test_davidson_for_an_operator_that_is_not_hermitian(operator):
    n = len(operator)
    a = operator + np.triu(np.full((n, n), 0.05), 1)
    A, d = einsums.asarray(a), einsums.asarray(np.diag(a).copy())
    r, s = _vectors([n], 2)
    w, R, L = einsums.zeros([3]), einsums.zeros([n, 3]), einsums.zeros([n, 3])
    g = cg.Graph("not hermitian")
    solve = cg.add_davidson(g, "roots", [r], [s], w, [R], [d], [L], hermitian=False)
    with cg.capture(solve.body):
        einsums.einsum("ij;j->i", s, A, r)
    with cg.capture(solve.adjoint):
        einsums.einsum("ji;j->i", s, A, r)
    g.execute()
    values = np.linalg.eigvals(a)
    values = values[np.argsort(values.real)][:3]
    assert np.allclose(values.imag, 0.0)
    assert np.allclose(np.asarray(w), values.real)
    left, right = np.asarray(L), np.asarray(R)
    assert np.allclose(left.T @ right, np.eye(3))
    assert np.allclose(left.T @ a, np.asarray(w)[:, None] * left.T, atol=1e-6)


def test_lanczos_step_and_spectrum(operator):
    n, dt = len(operator), 0.05
    values, vectors = np.linalg.eigh(operator)
    start = np.random.default_rng(5).uniform(-1, 1, size=n)

    H, c = einsums.asarray(operator.astype(complex)), einsums.asarray(start.astype(complex))
    r, Hr = _vectors([n], 2, "complex128")
    g = cg.Graph("propagation")
    step = cg.add_lanczos_exp(g, "step", [r], [Hr], [c], [c], -1j * dt)
    with cg.capture(step.body):
        einsums.einsum("ij;j->i", Hr, H, r)
    for _ in range(3):
        g.execute()
    assert np.allclose(np.asarray(c), vectors @ (np.exp(-3j * dt * values) * (vectors.T @ start)))

    H, mu_c = einsums.asarray(operator), einsums.asarray(start)
    r, Hr = _vectors([n], 2)
    alphas, betas = einsums.zeros([200]), einsums.zeros([200])
    g = cg.Graph("spectrum")
    solve = cg.add_lanczos(g, "spectrum", [r], [Hr], [mu_c], alphas, betas)
    with cg.capture(solve.body):
        einsums.einsum("ij;j->i", Hr, H, r)
    g.execute()
    a, b = np.array(alphas), np.array(betas)
    energies, s = np.linalg.eigh(np.diag(a) + np.diag(b[1:], 1) + np.diag(b[1:], -1))
    weights = b[0] ** 2 * s[0] ** 2
    for power in range(4):
        assert weights @ energies**power == pytest.approx(start @ np.linalg.matrix_power(operator, power) @ start)


def test_linear_solves_and_a_newton_step(operator):
    n = len(operator)
    rhs = np.random.default_rng(6).uniform(-1, 1, size=n)
    A, b, d = einsums.asarray(operator), einsums.asarray(rhs), einsums.asarray(np.diag(operator).copy())
    for add in (cg.add_cg, cg.add_gmres):
        r, Ar, x = _vectors([n], 3)
        g = cg.Graph("linear")
        solve = add(g, "amplitudes", [r], [Ar], [b], [x], [d], tolerance=1e-10)
        with cg.capture(solve.body):
            einsums.einsum("ij;j->i", Ar, A, r)
        g.execute()
        assert np.allclose(np.asarray(x), np.linalg.solve(operator, rhs))

    r, Jr, dx = _vectors([n], 3)
    g = cg.Graph("newton")
    step = cg.add_gmres(g, "newton", [r], [Jr], [b], [dx], max_iterations=10, allow_unconverged=True)
    with cg.capture(step.body):
        einsums.einsum("ij;j->i", Jr, A, r)
    g.execute()
    assert step.iterations == 10 and not step.converged and step.residuals[0] < 1.0
