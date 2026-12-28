# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""An output that is also an input raises ValueError where the operation cannot compute it.

These returned wrong numbers. tests/unit/OperandOverlap.cpp slides the output over the input; this
file checks that the refusal reaches Python as an exception, eagerly and from a graph, and leaves
the operands alone.
"""

from __future__ import annotations

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES

_CALLS = {
    "gemm": lambda A, B, x: einsums.linalg.gemm(1.0, A, B, 0.0, A),
    "gemv": lambda A, B, x: einsums.linalg.gemv(1.0, A, x, 0.0, x),
    "ger": lambda A, B, x: einsums.linalg.ger(1.0, A[:, 0], x, A),
    "symm_gemm": lambda A, B, x: einsums.linalg.symm_gemm(A, B, A),
    "batched_gemm": lambda A, B, x: cg.batched_gemm(1.0, [A], [B], 0.0, [A]),
    "grouped_batched_gemm": lambda A, B, x: cg.grouped_batched_gemm(1.0, [B], [A], 0.0, [A]),
    "batched_gemm_blocked": lambda A, B, x: cg.batched_gemm_blocked(1.0, [A], [B], 0.0, A, [0], 4, 4),
    "grouped_batched_gemm_blocked": lambda A, B, x: cg.grouped_batched_gemm_blocked(1.0, [B], [A], 0.0, [A], [0]),
    "batched_gemm sharing an output": lambda A, B, x: cg.batched_gemm(1.0, [B, B], [B, B], 1.0, [A, A]),
    "grouped_permute": lambda A, B, x: einsums.linalg.grouped_permute("ij <- ij", [A, B], [B, A], [0.0, 0.0], [1.0, 1.0]),
    "permute": lambda A, B, x: einsums.permute("ij <- ji", A, A),
    "sum_axes": lambda A, B, x: einsums.linalg.sum_axes(A, A, []),
}


@pytest.mark.parametrize("mode", ["eager", "graph"])
@pytest.mark.parametrize("call", list(_CALLS))
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_output_that_is_an_input_is_refused(dtype, call, mode):
    A = einsums.create_zero_tensor("A", [4, 4], dtype=dtype)
    B = einsums.create_zero_tensor("B", [4, 4], dtype=dtype)
    x = einsums.create_zero_tensor("x", [4], dtype=dtype)
    np.asarray(A)[...] = np.arange(1, 17).reshape(4, 4)
    np.asarray(B)[...] = np.arange(3, 19).reshape(4, 4)
    np.asarray(x)[...] = np.arange(1, 5)
    before = [np.asarray(t).copy() for t in (A, B, x)]

    def run():
        if mode == "eager":
            _CALLS[call](A, B, x)
            return
        graph = cg.Graph("overlap")
        with cg.capture(graph):
            _CALLS[call](A, B, x)
        graph.execute()

    with pytest.raises(ValueError, match="overlap"):
        run()
    for tensor, values in zip((A, B, x), before):
        np.testing.assert_array_equal(np.asarray(tensor), values)
