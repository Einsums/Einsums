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
