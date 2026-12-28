# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""``grouped_batched_gemm_blocked`` from Python.

The function was marked for Python but named no element types, so the module had no such attribute.
Members of three shapes write column blocks of two tensors here, against numpy.
"""

from __future__ import annotations

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, assert_close

# Per member: the base its block lives in, the block's first column, its columns, and the link extent.
_MEMBERS = [(0, 0, 2, 3), (1, 1, 3, 4), (0, 2, 2, 3), (1, 4, 1, 2)]
_BASES = [(5, 6), (3, 5)]  # Column 4 onwards of the first and column 0 of the second are written by no member.


def _tensor(rng, name, shape, dtype):
    t = einsums.create_zero_tensor(name, list(shape), dtype=dtype)
    values = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        values = values + 1j * rng.standard_normal(shape)
    np.asarray(t)[...] = values
    return t


def _operand(rng, name, shape, dtype, view):
    """A tensor of its own, or a slice of one with two more rows, whose leading dimension is wider."""
    if not view:
        return _tensor(rng, name, shape, dtype)
    return _tensor(rng, name, (shape[0] + 2, shape[1]), dtype)[1:1 + shape[0], :]


@pytest.mark.parametrize("mode", ["eager", "graph"])
@pytest.mark.parametrize("beta", [0.0, 0.5])
@pytest.mark.parametrize("trans", [(False, False), (True, True)])
@pytest.mark.parametrize("views", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_blocks_of_two_bases(dtype, views, trans, beta, mode):
    rng = np.random.default_rng(7)
    bases = [_tensor(rng, f"C{i}", shape, dtype) for i, shape in enumerate(_BASES)]
    a_list, b_list = [], []
    for i, (base, _, cols, link) in enumerate(_MEMBERS):
        rows = _BASES[base][0]
        a_list.append(_operand(rng, f"A{i}", (link, rows) if trans[0] else (rows, link), dtype, views[0]))
        b_list.append(_operand(rng, f"B{i}", (cols, link) if trans[1] else (link, cols), dtype, views[1]))
    # Offsets count elements, and the tensors are column-major.
    offsets = [first * _BASES[base][0] for base, first, _, _ in _MEMBERS]

    expected = [np.array(np.asarray(c)) for c in bases]
    for (base, first, cols, _), a, b in zip(_MEMBERS, a_list, b_list):
        left = np.asarray(a).T if trans[0] else np.asarray(a)
        right = np.asarray(b).T if trans[1] else np.asarray(b)
        block = expected[base][:, first:first + cols]
        block[...] = 1.5 * (left @ right) + beta * block

    def call():
        cg.grouped_batched_gemm_blocked(1.5, a_list, b_list, beta, [bases[m[0]] for m in _MEMBERS], offsets,
                                        trans_a=trans[0], trans_b=trans[1])

    if mode == "eager":
        call()
    else:
        graph = cg.Graph("blocks")
        with cg.capture(graph):
            call()
        graph.execute()

    for got, want in zip(bases, expected):
        assert_close(np.asarray(got), want)


def test_blocks_that_overlap_are_refused():
    rng = np.random.default_rng(7)
    a, b, c = (_tensor(rng, name, (4, 4), "float64") for name in "ABC")
    base = _tensor(rng, "base", (4, 8), "float64")
    with pytest.raises(ValueError, match="overlap"):
        cg.grouped_batched_gemm_blocked(1.0, [a, b], [b, c], 0.0, [base, base], [0, 12])
