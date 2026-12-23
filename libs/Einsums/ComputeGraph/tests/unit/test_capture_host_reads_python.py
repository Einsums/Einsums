# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""NumPy must not read a tensor that the graph being captured has yet to write.

A NumPy function called on a tensor inside ``cg.capture`` is not recorded: it runs
at once. On a tensor a recorded node writes, it used to read storage the graph had
not filled and return a wrong answer with no error. Such a read is now refused.
Inputs, tensors no node writes, and every tensor outside a capture stay readable.
"""

from __future__ import annotations

import contextlib
import re

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, assert_close


@contextlib.contextmanager
def _refused(match="still being captured"):
    """Expect the refusal. A buffer export reports it as the cause of a ``BufferError``."""
    with pytest.raises((RuntimeError, BufferError)) as caught:
        yield
    message = f"{caught.value} {caught.value.__cause__}"
    assert re.search(match, message), message


def _half_identity(dtype="float64", n=4):
    return einsums.array(0.5 * np.eye(n), dtype=dtype, name="A")


# ── Reads that must be refused ───────────────────────────────────────────────

READS = {
    "exp": lambda C: np.exp(C),
    "norm": lambda C: np.linalg.norm(C),
    "add": lambda C: np.add(C, 1.0),
    "asarray": lambda C: np.asarray(C),
    "array": lambda C: np.array(C),
    "memoryview": lambda C: memoryview(C),
    "ndarray_matmul": lambda C: np.ones((4, 4)) @ C,
    "ndarray_add": lambda C: np.ones((4, 4)) + C,
    "einsums_array": lambda C: einsums.array(C),
    "transpose": lambda C: np.asarray(C.T),
    "slice": lambda C: np.asarray(C[0:2, 0:2]),
    "element": lambda C: np.asarray(C[0, 0]),
}


@pytest.mark.parametrize("read", READS.values(), ids=READS.keys())
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_read_of_a_pending_result_is_refused(dtype, read):
    A = _half_identity(dtype)
    g = cg.Graph("pending")
    with cg.capture(g):
        C = A @ A
        with _refused():
            read(C)
    g.execute()
    assert_close(np.asarray(C), 0.25 * np.eye(4), dtype=dtype)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_read_of_a_callers_output_is_refused(dtype):
    """The written tensor may be the caller's own, not one the graph made."""
    A = _half_identity(dtype)
    C = einsums.create_zero_tensor("C", [4, 4], dtype=dtype)
    g = cg.Graph("callers-output")
    with cg.capture(g):
        np.asarray(C)  # nothing writes it yet
        einsums.linalg.gemm(1.0, A, A, 0.0, C)
        with _refused():
            np.exp(C)
    np.asarray(C)
    g.execute()
    assert_close(np.asarray(C), 0.25 * np.eye(4), dtype=dtype)


def test_iteration_over_a_pending_vector_is_refused():
    A = _half_identity()
    x = einsums.ones([4])
    y = einsums.create_zero_tensor("y", [4])
    g = cg.Graph("iterate")
    with cg.capture(g):
        einsums.linalg.gemv(1.0, A, x, 0.0, y)
        with _refused():
            list(y)
    g.execute()
    assert list(y) == [0.5] * 4


def test_the_message_names_the_tensor_and_the_graph():
    C = einsums.create_zero_tensor("the_result", [4, 4])
    g = cg.Graph("the_graph")
    with cg.capture(g):
        einsums.linalg.scale(2.0, C)
        with _refused(r"the_result.*the_graph"):
            memoryview(C)


# ── Views taken outside the capture ──────────────────────────────────────────


def test_write_through_an_earlier_view_makes_the_parent_pending():
    C = einsums.ones([4, 4])
    V = C[0:2, 0:4]
    g = cg.Graph("write-through-view")
    with cg.capture(g):
        einsums.linalg.scale(2.0, V)
        with _refused():
            np.asarray(C)
        with _refused():
            np.asarray(V)


def test_write_to_the_parent_makes_an_earlier_view_pending():
    C = einsums.ones([4, 4])
    V = C[0:2, 0:4]
    g = cg.Graph("read-through-view")
    with cg.capture(g):
        einsums.linalg.scale(2.0, C)
        with _refused():
            np.asarray(V)
        with _refused():
            np.asarray(V[0, 0])


def test_a_disjoint_slice_of_a_written_buffer_stays_readable():
    """Columns 2 and 3 are not touched by a write to columns 0 and 1."""
    C = einsums.ones([4, 4])
    left, right = C[0:4, 0:2], C[0:4, 2:4]
    g = cg.Graph("disjoint")
    with cg.capture(g):
        einsums.linalg.scale(2.0, left)
        np.testing.assert_array_equal(np.asarray(right), np.ones((4, 2)))
        with _refused():
            np.asarray(left)
    # Ending a capture links the views to C; what each covers must survive that.
    with cg.capture(g):
        np.asarray(right)
        with _refused():
            np.asarray(left)


# ── Loops and tiled tensors ──────────────────────────────────────────────────


def test_a_write_inside_a_loop_body_is_seen_after_the_loop():
    C = einsums.ones([4, 4])
    other = einsums.ones([4, 4])
    g = cg.Graph("loop")
    body = g.add_loop("twice", 2, lambda it: it < 1)
    with cg.capture(body):
        einsums.linalg.scale(2.0, C)
    with cg.capture(g):
        with _refused():
            np.asarray(C)
        np.asarray(other)
    g.execute()
    np.testing.assert_array_equal(np.asarray(C), 4.0 * np.ones((4, 4)))


def test_a_tile_of_a_pending_tiled_tensor_is_refused():
    grid = [[2, 3], [2, 3]]
    A, C = einsums.TiledRuntimeTensorD("A", grid), einsums.TiledRuntimeTensorD("C", grid)
    for h in range(2):
        np.asarray(A.tile_view([h, h]))[...] = np.eye(grid[0][h])
        np.asarray(C.tile_view([h, h]))[...] = 0.0
    g = cg.Graph("tiled")
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", C, A, A)
        np.asarray(A.tile_view([0, 0]))
        with _refused():
            np.asarray(C.tile_view([0, 0]))
    g.execute()
    np.testing.assert_array_equal(np.asarray(C.tile_view([1, 1])), np.eye(3))


# ── Reads that must keep working ─────────────────────────────────────────────


def test_inputs_and_new_tensors_stay_readable_during_capture():
    A = _half_identity()
    g = cg.Graph("inputs")
    with cg.capture(g):
        C = A @ A
        assert np.exp(A)[0, 0] == pytest.approx(np.exp(0.5))
        assert np.asarray(A[0, 1:]).tolist() == [0.0, 0.0, 0.0]
        # These allocate in the graph and fill through NumPy.
        B = einsums.asarray(2.0 * np.eye(4))
        einsums.eye(4)
        D = C @ B
    g.execute()
    assert_close(np.asarray(D), 0.5 * np.eye(4), dtype="float64")


def test_shape_and_dtype_of_a_pending_tensor_are_available():
    A = _half_identity()
    g = cg.Graph("metadata")
    with cg.capture(g):
        C = A @ A
        assert C.shape == (4, 4)
        assert C.dtype == np.float64
        assert C.ndim == 2 and len(C) == 4
        assert "shape=(4, 4)" in repr(C)


def test_a_starting_guess_can_be_filled_between_capture_and_execute():
    C = einsums.create_zero_tensor("C", [4, 4])
    g = cg.Graph("guess")
    with cg.capture(g):
        einsums.linalg.scale(2.0, C)
    np.asarray(C)[...] = 3.0
    g.execute()
    np.testing.assert_array_equal(np.asarray(C), 6.0 * np.ones((4, 4)))


def test_the_guard_ends_with_a_capture_that_raises():
    C = einsums.ones([4, 4])
    with pytest.raises(ValueError, match="boom"):
        with cg.capture(cg.Graph("raises")):
            einsums.linalg.scale(2.0, C)
            raise ValueError("boom")
    np.testing.assert_array_equal(np.asarray(C), np.ones((4, 4)))


def test_a_graph_captured_elsewhere_does_not_make_a_tensor_pending():
    """Only the graph being captured counts; another graph's writers do not."""
    C = einsums.ones([4, 4])
    with cg.capture(cg.Graph("first")):
        einsums.linalg.scale(2.0, C)
    with cg.capture(cg.Graph("second")):
        np.testing.assert_array_equal(np.asarray(C), np.ones((4, 4)))
