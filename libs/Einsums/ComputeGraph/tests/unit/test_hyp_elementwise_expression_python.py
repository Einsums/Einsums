# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.

"""Hypothesis differential: random ``einsums.linalg.elementwise`` formulas against numpy.

A formula is drawn as text together with its numpy value and a bound on the rounding a computation
in the tested dtype may add, carried operation by operation in units of the dtype's epsilon. Operands
are drawn as same-shaped tensors, transposes named by index, spread vectors, a rank-0 tensor and
numbers, owning or viewed, so every way an operand reaches the kernel is covered.
"""
from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import einsums
import einsums.graph as cg
from _dtype_draws import DTYPES, is_complex
from _sanitizer_scaling import sanitizer_examples


class _Drawn:
    """One subformula: its text, its value in double precision, and its error bound in epsilons."""

    def __init__(self, text, value, error):
        self.text, self.value, self.error = text, value, error + np.abs(value)


def _leaf(name, tensors):
    text, value = tensors[name]
    return _Drawn(text, value, 0.0)


def _combine(op, a, b):
    text = f"({a.text} {op} {b.text})"
    if op == "+":
        return _Drawn(text, a.value + b.value, a.error + b.error)
    if op == "-":
        return _Drawn(text, a.value - b.value, a.error + b.error)
    if op == "*":
        return _Drawn(text, a.value * b.value, np.abs(a.value) * b.error + np.abs(b.value) * a.error)
    q = a.value / b.value  # b is a leaf, of magnitude at least 1
    return _Drawn(text, q, a.error + np.abs(q) * b.error)


# Real functions whose slope is at most 1 everywhere, so an error does not grow through them.
_FUNCTIONS = {"sin": np.sin, "cos": np.cos, "tanh": np.tanh, "abs": np.abs}
_COMPARE = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal}


def _apart(a, b, eps):
    """Comparisons are only checked where rounding cannot change the answer."""
    return bool(np.all(np.abs(a.value - b.value) > 16 * eps * (a.error + b.error)))


def _formula(data, tensors, real, eps, depth):
    names = st.sampled_from(sorted(tensors))
    if depth == 0:
        return _leaf(data.draw(names), tensors)
    kinds = ["+", "-", "*", "/", "square", "negate"] + (["function", "min", "max", "where"] if real else ["conj"])
    kind = data.draw(st.sampled_from(kinds))
    a = _formula(data, tensors, real, eps, depth - 1)
    if kind == "square":
        return _Drawn(f"(({a.text})^2)", a.value * a.value, 2 * np.abs(a.value) * a.error)
    if kind == "negate":
        return _Drawn(f"(-{a.text})", -a.value, a.error)
    if kind == "conj":
        return _Drawn(f"conj({a.text})", np.conj(a.value), a.error)
    if kind == "/":
        return _combine("/", a, _leaf(data.draw(names), tensors))
    if kind == "function":
        name = data.draw(st.sampled_from(sorted(_FUNCTIONS)))
        return _Drawn(f"{name}({a.text})", _FUNCTIONS[name](a.value), a.error)
    b = _formula(data, tensors, real, eps, depth - 1)
    if kind in ("min", "max"):
        return _Drawn(f"{kind}({a.text}, {b.text})", (np.minimum if kind == "min" else np.maximum)(a.value, b.value),
                      np.maximum(a.error, b.error))
    if kind == "where":
        x, y = _leaf(data.draw(names), tensors), _leaf(data.draw(names), tensors)
        assume(_apart(a, b, eps))
        op = data.draw(st.sampled_from(sorted(_COMPARE)))
        chosen = _COMPARE[op](a.value, b.value)
        return _Drawn(f"where({a.text} {op} {b.text}, {x.text}, {y.text})", np.where(chosen, x.value, y.value),
                      np.where(chosen, x.error, y.error))
    return _combine(kind, a, b)


def _tensor(array, view):
    """``array`` as an einsums tensor, owning or a transposed view of its transpose."""
    if not view or array.ndim < 2:
        return einsums.asarray(array)
    return einsums.asarray(np.ascontiguousarray(array.T)).permute_view([1, 0])


@given(data=st.data(), m=st.integers(0, 40), n=st.integers(1, 40), dt=DTYPES, views=st.integers(0, 7), depth=st.integers(0, 3),
       mode=st.sampled_from(["eager", "captured", "optimized"]))
@settings(max_examples=sanitizer_examples(200), deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.filter_too_much])
def test_hyp_elementwise_expression_diff(data, m, n, dt, views, depth, mode):
    rng = np.random.default_rng(m * 41 + n)
    real = not is_complex(dt)

    def draw(*shape):
        x = rng.uniform(1.0, 2.0, size=shape) * rng.choice([-1.0, 1.0], size=shape)
        return np.asarray(x if real else x * np.exp(1j * rng.uniform(0, 6, size=shape))).astype(dt)

    arrays = {"x": draw(m, n), "y": draw(n, m), "e": draw(m), "v": draw(n), "k": draw()}
    wide = {name: a.astype(np.float64 if real else np.complex128) for name, a in arrays.items()}
    number = float(rng.choice([1.5, -2.0, 1.0]))
    values = {"x": ("x", wide["x"]), "y": ("y[j,i]", wide["y"].T), "e": ("e[i]", np.broadcast_to(wide["e"][:, None], (m, n))),
              "v": ("v[j]", np.broadcast_to(wide["v"][None, :], (m, n))), "k": ("k[]", np.broadcast_to(wide["k"], (m, n))),
              "c": ("c", np.broadcast_to(np.asarray(number), (m, n)))}
    eps = float(np.finfo(dt).eps)
    drawn = _formula(data, values, real, eps, depth)

    # Every keyword has to be used, so only what the text names is passed.
    used = _names(drawn.text)
    named = {name: _tensor(a, bool(views & (1 << i))) for i, (name, a) in enumerate(arrays.items()) if name in used}
    if "c" in used:
        named["c"] = number

    out = einsums.create_zero_tensor("out", [n, m] if views & 4 else [m, n], dtype=dt)
    target = out.permute_view([1, 0]) if views & 4 else out
    spec = f"i,j <- {drawn.text}"
    if mode == "eager":
        einsums.linalg.elementwise(spec, target, **named)
    else:
        g = cg.Graph("hyp_elementwise_expression")
        with cg.capture(g):
            einsums.linalg.elementwise(spec, target, **named)
        if mode == "optimized":
            g.apply(cg.default_pass_manager())
        g.execute()
        g.execute()
    if m == 0:
        return
    got = np.asarray(target)
    bound = 16 * eps * drawn.error
    assert np.all(np.abs(got - drawn.value) <= bound), f"{spec} dt={dt} shape={(m, n)} views={views} mode={mode}"


def _names(text):
    """The identifiers in ``text``."""
    out, current = set(), ""
    for ch in text + " ":
        if ch.isalnum():
            current += ch
        else:
            out.add(current)
            current = ""
    return out
