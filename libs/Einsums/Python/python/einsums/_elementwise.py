#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

"""``einsums.linalg.elementwise``: a formula over several tensors, named by keyword."""

import numbers as _numbers

import einsums as _einsums


def elementwise(spec, out, /, **operands):
    """Compute a formula for each element of ``out``, in one pass over memory.

    The text left of the arrow names the indices of ``out``, and every other name
    in it is a keyword argument, a tensor or a number::

        einsums.linalg.elementwise("i,j <- x * exp(-s * y^2)", out, x=X, y=Y, s=0.5)

    A bare name has the shape of ``out``. A name with brackets states its indices
    and is repeated along the others, so an energy denominator is never stored::

        einsums.linalg.elementwise("i,j,a,b <- g / (e[i] + e[j] - v[a] - v[b])", t, g=g, e=e_occ, v=e_vir)

    The formula has ``+ - * /``, ``^`` with a real constant exponent,
    ``min(a, b)``, ``max(a, b)``, ``conj(a)``, and the operations
    :func:`einsums.linalg.element_transform` takes by name, with their number
    second: ``sqrt(x)``, ``clip_min(x, 0)``. The comparisons ``< <= > >= == !=``
    give 1 or 0, and ``where(condition, a, b)`` chooses. Comparisons, ``min``,
    ``max`` and ``where`` need a real dtype. Nothing is summed; that is
    :func:`einsums.einsum`.

    ``out`` is overwritten, and may be an operand read with its own indices.
    Inside ``cg.capture`` this records one node. The numbers are fixed there; one
    that changes between replays can be a rank-0 tensor, read as ``s[]``.

    All tensors must have the dtype of ``out``. Tiled tensors are not supported.
    """
    kinds = {"owning": ([], []), "view": ([], []), "number": ([], [])}
    for name, value in operands.items():
        kind = "number" if isinstance(value, _numbers.Number) else _kind(name, value, out)
        kinds[kind][0].append(name)
        kinds[kind][1].append(value)
    _kind("out", out, out)
    _einsums._core.linalg._elementwise(spec, out, *kinds["owning"], *kinds["view"], *kinds["number"])


def _kind(name, tensor, out):
    """``"owning"`` or ``"view"``; TypeError for anything a formula cannot read into ``out``."""
    if not _einsums._is_einsums_tensor(tensor):
        what = type(tensor).__name__
        hint = "tiled tensors are not supported" if what.startswith("Tiled") else "convert an array with einsums.asarray"
        raise TypeError(f"elementwise: '{name}' is a {what}, not a dense einsums tensor or a number; {hint}")
    if _einsums._is_einsums_tensor(out) and tensor.dtype != out.dtype:
        raise TypeError(f"elementwise: '{name}' holds {tensor.dtype} and the output {out.dtype}; they must agree")
    return "view" if "View" in type(tensor).__name__ else "owning"


def install(linalg):
    """Attach :func:`elementwise` to the compiled ``linalg`` module."""
    linalg.elementwise = elementwise
