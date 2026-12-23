# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""Python coverage for cg::element_transform bindings.

Verifies ``einsums.linalg.element_transform(tensor, callable)`` applies a Python
callable element-wise across all four bound dtypes, both eagerly and when
recorded inside ``with cg.capture(g):``. The eager and captured paths must
agree.

This binding unblocks graph-only SCF/MP2 paths that need unary maps such as
``1/sqrt(x)`` for symmetric orthogonalization and ``1/x`` for MP2 energy
denominators.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, REAL_DTYPES, assert_close


# ──────────────────────────────────────────────────────────────────────────
# Eager mode: callable runs against every element immediately
# ──────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_element_transform_eager_doubles(dtype):
    A = einsums.create_random_tensor("A", [3, 4], dtype=dtype)
    before = np.asarray(A).copy()
    einsums.linalg.element_transform(A, lambda x: 2 * x)
    assert_close(A, 2 * before)


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_element_transform_eager_reciprocal_sqrt(dtype):
    """The S^{-1/2} use case: f(x) = 1 / sqrt(x) on positive eigenvalues."""
    # Build a strictly-positive vector (eigenvalue-shaped).
    s = einsums.create_random_tensor("s", [6], dtype=dtype)
    arr = np.asarray(s)
    arr[:] = np.abs(arr) + 0.5  # bump above zero
    before = arr.copy()

    einsums.linalg.element_transform(s, lambda x: 1.0 / math.sqrt(x))

    expected = 1.0 / np.sqrt(before)
    np.testing.assert_allclose(np.asarray(s), expected, rtol=1e-5)


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_element_transform_eager_mp2_denominator_pattern(dtype):
    """The MP2 use case: f(x) = 1 / x on a precomputed denominator tensor."""
    delta = einsums.create_random_tensor("delta", [3, 3, 4, 4], dtype=dtype)
    arr = np.asarray(delta)
    # Avoid zeros so 1/x is well-defined; sign doesn't matter.
    arr[:] = np.where(np.abs(arr) < 0.1, 0.5, arr)
    before = arr.copy()

    einsums.linalg.element_transform(delta, lambda x: 1.0 / x)

    np.testing.assert_allclose(np.asarray(delta), 1.0 / before, rtol=1e-5)


# ──────────────────────────────────────────────────────────────────────────
# Capture mode: records a graph node; lambda runs at execute()
# ──────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_element_transform_captured_records_node(dtype):
    A = einsums.create_random_tensor("A", [3, 3], dtype=dtype)
    g = cg.Graph("et")
    with cg.capture(g):
        einsums.linalg.element_transform(A, lambda x: x + 1.0)

    # One node, one tensor.
    assert g.num_nodes() == 1
    assert g.num_tensors() == 1


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_element_transform_captured_matches_eager(dtype):
    """Eager and captured-then-executed each apply the function, checked against numpy."""
    eager = einsums.create_random_tensor("A", [4, 5], dtype=dtype)
    capt = einsums.create_random_tensor("A", [4, 5], dtype=dtype)
    # Same starting data on both.
    np.asarray(capt)[...] = np.asarray(eager)

    fn = lambda x: x * x - 0.25  # noqa: E731, exercising an arbitrary nonlinear unary
    expected = fn(np.asarray(eager).copy())

    # Eager
    einsums.linalg.element_transform(eager, fn)

    # Captured
    g = cg.Graph("et-vs-eager")
    with cg.capture(g):
        einsums.linalg.element_transform(capt, fn)
    g.execute()

    assert_close(eager, expected)
    assert_close(capt, expected)
    assert_close(capt, eager)


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_element_transform_deferred_until_execute(dtype):
    """Recording into a graph must NOT mutate the tensor, only execute() does."""
    A = einsums.create_random_tensor("A", [3, 3], dtype=dtype)
    before = np.asarray(A).copy()

    g = cg.Graph("deferred")
    with cg.capture(g):
        einsums.linalg.element_transform(A, lambda x: 99.0)

    # Tensor unchanged after capture exits, the lambda has not run yet.
    np.testing.assert_array_equal(np.asarray(A), before)

    g.execute()
    np.testing.assert_array_equal(np.asarray(A), np.full_like(before, 99.0))


# ──────────────────────────────────────────────────────────────────────────
# Higher-rank coverage
# ──────────────────────────────────────────────────────────────────────────


def test_element_transform_rank3():
    A = einsums.create_random_tensor("A", [2, 3, 4])
    before = np.asarray(A).copy()
    einsums.linalg.element_transform(A, lambda x: -x)
    np.testing.assert_allclose(np.asarray(A), -before, rtol=1e-12)


def test_element_transform_rank1():
    A = einsums.create_random_tensor("A", [7])
    before = np.asarray(A).copy()
    einsums.linalg.element_transform(A, lambda x: x + 10.0)
    np.testing.assert_allclose(np.asarray(A), before + 10.0, rtol=1e-12)


# ──────────────────────────────────────────────────────────────────────────
# Named elementary ops against numpy, and against math for the error functions
# ──────────────────────────────────────────────────────────────────────────

_ELEMENTARY = {
    "exp": np.exp,
    "log": np.log,
    "log1p": np.log1p,
    "expm1": np.expm1,
    "sign": np.sign,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
    # numpy has no error function, and math works one double at a time.
    "erf": lambda x: np.vectorize(math.erf)(x).astype(x.dtype),
    "erfc": lambda x: np.vectorize(math.erfc)(x).astype(x.dtype),
}
_REAL_ONLY = {"abs", "log1p", "expm1", "sign", "erf", "erfc"}


def _elementary_cases():
    for name in _ELEMENTARY:
        for dtype in ALL_DTYPES:
            if name in _REAL_ONLY and dtype.startswith("complex"):
                continue
            yield name, dtype


def _elementary_input(name, shape, dtype):
    """Values inside the op's domain: the logs get positive real parts, sign gets both signs."""
    rng = np.random.default_rng(7)
    x = rng.uniform(0.1, 2.0, size=shape)
    if name == "sign":
        x = x * rng.choice([-1.0, 1.0], size=shape)
    if dtype.startswith("complex"):
        x = x + 1j * rng.uniform(-1.0, 1.0, size=shape)
    return x.astype(dtype)


@pytest.mark.parametrize("name,dtype", list(_elementary_cases()))
@pytest.mark.parametrize("captured", [False, True])
def test_named_elementary_op_matches_numpy(name, dtype, captured):
    x = _elementary_input(name, (3, 4, 2), dtype)
    A = einsums.asarray(x, dtype=dtype)
    expected = _ELEMENTARY[name](x)
    if captured:
        g = cg.Graph(f"elementary_{name}")
        with cg.capture(g):
            einsums.linalg.element_transform(A, name)
        g.execute()
    else:
        einsums.linalg.element_transform(A, name)
    assert_close(A, expected)


@pytest.mark.parametrize("name,dtype", list(_elementary_cases()))
def test_named_elementary_op_on_a_transposed_view(name, dtype):
    """A permuted view walks by stride; the parent's other layout must not leak in."""
    x = _elementary_input(name, (4, 3), dtype)
    parent = einsums.asarray(np.ascontiguousarray(x.T), dtype=dtype)
    view = parent.permute_view([1, 0])
    g = cg.Graph(f"elementary_view_{name}")
    with cg.capture(g):
        einsums.linalg.element_transform(view, name)
    g.execute()
    assert_close(view, _ELEMENTARY[name](x))


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_named_log_and_sign_keep_non_finite_values(dtype):
    """log is unguarded and sign follows numpy, NaN included."""
    x = np.array([-1.0, 0.0, np.inf, np.nan, -0.0, 2.0], dtype=dtype)
    with np.errstate(invalid="ignore", divide="ignore"):
        for name in ("log", "sign", "log1p"):
            A = einsums.asarray(x.copy(), dtype=dtype)
            einsums.linalg.element_transform(A, name)
            got, expected = np.asarray(A), _ELEMENTARY[name](x)
            # The non-finite results and the zeros are exact. The other finite ones come from the
            # platform's libm, which need not round as numpy's does: log1p(2) is 1 ulp apart on
            # x86-64 Linux.
            special = ~np.isfinite(expected) | (expected == 0)
            np.testing.assert_array_equal(got[special], expected[special], err_msg=name)
            assert_close(got[~special], expected[~special])


@pytest.mark.parametrize("name", sorted(_REAL_ONLY))
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_named_real_only_elementary_op_refuses_complex(name, dtype):
    A = einsums.create_random_tensor("A", [2, 2], dtype=dtype)
    with pytest.raises(ValueError, match=name):
        einsums.linalg.element_transform(A, name)


# ──────────────────────────────────────────────────────────────────────────
# Named ops that take a number: power, clip_min, clip_max, inv_sqrt_or_zero
# ──────────────────────────────────────────────────────────────────────────


def _run(captured, body):
    if not captured:
        body()
        return
    g = cg.Graph("parameterized")
    with cg.capture(g):
        body()
    g.execute()


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("exponent", [3.0, 0.5, -1.5, 0.0])
@pytest.mark.parametrize("captured", [False, True])
def test_named_power_matches_numpy(dtype, exponent, captured):
    x = _elementary_input("power", (3, 4), dtype)
    A = einsums.asarray(x, dtype=dtype)
    _run(captured, lambda: einsums.linalg.element_transform(A, "power", exponent))
    assert_close(A, np.power(x, exponent))


@pytest.mark.parametrize("dtype", REAL_DTYPES)
@pytest.mark.parametrize("low,high", [(-0.5, 0.75), (None, 0.75), (-0.5, None), (0.5, -0.5)])
@pytest.mark.parametrize("captured", [False, True])
def test_clip_matches_numpy(dtype, low, high, captured):
    x = _elementary_input("sign", (4, 3), dtype)
    x[0, 0] = np.nan
    view = einsums.asarray(np.ascontiguousarray(x.T), dtype=dtype).permute_view([1, 0])
    _run(captured, lambda: einsums.linalg.clip(view, low=low, high=high))
    np.testing.assert_array_equal(np.asarray(view), np.clip(x, low, high))


def test_a_threshold_reaches_inv_sqrt_or_zero():
    A = einsums.asarray(np.array([4.0, 1e-12, -1.0]))
    einsums.linalg.element_transform(A, "inv_sqrt_or_zero", 1e-10)
    np.testing.assert_array_equal(np.asarray(A), [0.5, 0.0, 0.0])


def test_a_missing_or_unwanted_number_is_refused():
    A = einsums.create_random_tensor("A", [2, 2])
    with pytest.raises(ValueError, match="'power' needs a parameter"):
        einsums.linalg.element_transform(A, "power")
    with pytest.raises(ValueError, match="'exp' takes no parameter"):
        einsums.linalg.element_transform(A, "exp", 2.0)
    with pytest.raises(ValueError, match="lower bound"):
        einsums.linalg.clip(A)
