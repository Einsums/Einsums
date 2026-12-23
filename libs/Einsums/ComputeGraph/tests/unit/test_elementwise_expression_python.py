# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.

"""``einsums.linalg.elementwise``: the Python call, checked against numpy."""
from __future__ import annotations

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, assert_close


def _values(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, 2.0, size=shape)
    if dtype.startswith("complex"):
        x = x + 1j * rng.uniform(-0.5, 0.5, size=shape)
    return x.astype(dtype)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("captured", [False, True])
def test_energy_denominator_is_never_stored(dtype, captured):
    g, e, v = _values((3, 4, 5, 6), dtype, 1), _values((3,), dtype, 2), _values((5,), dtype, 3)
    f, w = _values((4,), dtype, 4), _values((6,), dtype, 5)
    out = einsums.create_zero_tensor("t", [3, 4, 5, 6], dtype=dtype)
    # A view and owning tensors in one call.
    gt = einsums.asarray(np.ascontiguousarray(g.transpose(3, 2, 1, 0))).permute_view([3, 2, 1, 0])
    operands = dict(g=gt, e=einsums.asarray(e), f=einsums.asarray(f), v=einsums.asarray(v), w=einsums.asarray(w), s=0.5)
    spec = "i,j,a,b <- s * g / (e[i] + f[j] + v[a] + w[b])"
    if captured:
        graph = cg.Graph("denominator")
        with cg.capture(graph):
            einsums.linalg.elementwise(spec, out, **operands)
        assert graph.num_nodes() == 1
        graph.execute()
    else:
        einsums.linalg.elementwise(spec, out, **operands)
    assert_close(out, 0.5 * g / (e[:, None, None, None] + f[None, :, None, None] + v[None, None, :, None] + w))


def test_a_complex_number_and_operands_named_like_the_parameters():
    x = _values((4,), "complex128", 1)
    out = einsums.create_zero_tensor("out", [4], dtype="complex128")
    einsums.linalg.elementwise("i <- exp(spec * out)", out, spec=-1j, out=einsums.asarray(x))
    assert_close(out, np.exp(-1j * x))


def test_numpy_scalars_are_numbers():
    out = einsums.create_zero_tensor("out", [2])
    einsums.linalg.elementwise("i <- a + b", out, a=np.float32(0.5), b=np.int64(2))
    np.testing.assert_array_equal(np.asarray(out), [2.5, 2.5])


def test_operands_a_formula_cannot_read_are_refused_by_name():
    out = einsums.create_zero_tensor("out", [2])
    with pytest.raises(TypeError, match="'x' is a ndarray.*einsums.asarray"):
        einsums.linalg.elementwise("i <- x", out, x=np.ones(2))
    with pytest.raises(TypeError, match="'x' holds float32 and the output float64"):
        einsums.linalg.elementwise("i <- x", out, x=einsums.create_zero_tensor("x", [2], dtype="float32"))
    with pytest.raises(ValueError, match="column 6: 'y' is not the name of an operand"):
        einsums.linalg.elementwise("i <- y", out)
    with pytest.raises(ValueError, match="'x' is not used"):
        einsums.linalg.elementwise("i <- 1", out, x=2.0)
