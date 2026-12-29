#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------
"""``cg.accelerate(..., history="disk")``, against NumPy and against a history in memory."""

import gc
import os
import pathlib
import tempfile

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, assert_close, tolerance_for

LEAST = 4 * 32768  # Elements in the smallest buffer for k=3.


def _random(rng, shape, dtype):
    x = rng.normal(size=shape)
    return (x + 1j * rng.normal(size=shape) if dtype.startswith("complex") else x).astype(dtype)


def _oracle(history, method):
    """The amplitudes one step makes of ``history``, a list of ``[t, e]``, and what CROP then keeps."""
    n = len(history)
    gram = np.array([[np.vdot(p, q).real for _, q in history] for _, p in history], dtype=float)
    system = np.block([[gram / gram.max(), -np.ones((n, 1))], [-np.ones((1, n)), np.zeros((1, 1))]])
    c = np.linalg.solve(system, np.append(np.zeros(n), -1.0))[:n]
    t, e = (sum(w * snap[part] for w, snap in zip(c, history)) for part in (0, 1))
    if method == "crop":
        history[-1] = [t, e]
    return t


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("method", ["diis", "crop"])
def test_against_numpy_over_several_blocks(dtype, method):
    rng = np.random.default_rng(11)
    shape = (300, 251)
    t, s = einsums.zeros(shape, dtype=dtype), einsums.zeros(shape, dtype=dtype)
    size = np.dtype(dtype).itemsize
    acc = cg.accelerate([(t, s)], method=method, k=3, history="disk", buffer=LEAST * size)
    history = []
    wide = np.complex128 if dtype.startswith("complex") else np.float64
    rtol, atol = tolerance_for(dtype)
    for it in range(6):
        step, amplitude = 0.5**it * _random(rng, shape, dtype), _random(rng, shape, dtype)
        np.asarray(s)[...], np.asarray(t)[...] = step, amplitude
        acc.step()
        history = history[-2:] + [[np.asarray(amplitude, dtype=wide), np.asarray(step, dtype=wide)]]
        want = _oracle(history, method) if len(history) > 1 else history[0][0]
        assert_close(t, want.astype(dtype), rtol=1000 * rtol, atol=1000 * atol)
    assert acc.history_bytes == LEAST * size
    assert acc.history_disk_bytes == 3 * 2 * 300 * 251 * size


@pytest.mark.parametrize("method", ["diis", "crop"])
def test_a_captured_loop_converges_to_the_same_answer(method):
    n = 12
    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    matrix, right = (q * np.linspace(-0.9, 0.85, n)) @ q.T, rng.normal(size=n)
    exact = np.linalg.solve(np.eye(n) - matrix, right)
    counts = []
    for where in ("memory", "disk"):
        a, b = einsums.zeros((n, n), name="a"), einsums.zeros((n,), name="b")
        t, s = einsums.zeros((n,), name="t"), einsums.zeros((n,), name="s")
        np.asarray(a)[...], np.asarray(b)[...] = matrix, right
        acc = cg.accelerate([(t, s)], method=method, history=where)
        g = cg.Graph("spilled")
        body = g.add_loop("iterate", 60, lambda it: np.linalg.norm(np.asarray(s)) > 1e-12)
        with cg.capture(body):
            einsums.linalg.gemv(1.0, a, t, 0.0, s)
            einsums.linalg.axpy(1.0, b, s)
            einsums.linalg.axpy(-1.0, t, s)
            einsums.linalg.axpy(1.0, s, t)
            cg.accelerator_step(acc)
        g.execute()
        np.testing.assert_allclose(np.asarray(t), exact, atol=1e-11)
        counts.append(np.linalg.norm(np.asarray(s)))
    assert max(counts) <= 1e-12


def test_the_file_goes_with_the_accelerator():
    def files():
        return sorted(pathlib.Path(tempfile.gettempdir()).glob(f"einsums.{os.getpid()}.history.*.etn"))

    t, s = einsums.zeros((3,)), einsums.zeros((3,))
    np.asarray(s)[0] = 1.0
    acc = cg.diis([(t, s)], k=2, history="disk", buffer="2MB")
    assert acc.history_disk_bytes == 0
    acc.step()
    assert acc.history_disk_bytes == 2 * 2 * 3 * 8
    assert len(files()) == 1
    acc.reset()
    assert acc.history_disk_bytes == 0 and not files()
    acc.step()
    assert len(files()) == 1
    del acc
    gc.collect()
    assert not files()


@pytest.mark.parametrize(
    "options, error, text",
    [
        ({"history": "tape"}, ValueError, "history must be one of"),
        ({"buffer": "1GB"}, ValueError, "needs history="),
        ({"history": "disk", "buffer": 1000}, ValueError, "at least"),
        ({"history": "disk", "buffer": -1}, ValueError, "negative"),
        ({"history": "disk", "buffer": 1.5}, TypeError, "not float"),
        ({"history": "disk", "buffer": "lots"}, ValueError, "not a size"),
    ],
)
def test_options_are_validated(options, error, text):
    t, s = einsums.zeros((3,)), einsums.zeros((3,))
    with pytest.raises(error, match=text):
        cg.accelerate([(t, s)], **options)


def test_tiled_pairs_are_refused():
    t, s = (einsums.TiledRuntimeTensorD(name, [[2, 2]]) for name in "ts")
    with pytest.raises(ValueError, match="dense"):
        cg.accelerate([(t, s)], history="disk")
