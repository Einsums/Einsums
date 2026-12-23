#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

"""SciPy spellings of the Cholesky and triangular solves, installed on ``einsums.linalg``.

The LAPACK names (``potrf``, ``potrs``, ``trtrs``) are the API. These four exist
so that code written against ``scipy.linalg`` ports by changing its import, and
each is a few calls to the LAPACK ones. Signatures, defaults and return values
are SciPy's; in particular ``lower`` defaults to False here, where the LAPACK
calls work on the lower triangle.

All of them record under ``cg.capture``. Two checks need values a capture does
not have yet, so they run only eagerly: ``check_finite``, and the
``numpy.linalg.LinAlgError`` for a matrix that cannot be factored. A captured
graph reports the second as a ``RuntimeError`` when it executes.
"""

import einsums as _einsums


def _operand(x, what):
    """``x`` as an einsums tensor, converting an array only where nothing is being recorded."""
    if _einsums._is_einsums_tensor(x):
        return x
    if _einsums._is_capturing():
        raise TypeError(f"{what} must be an einsums tensor inside cg.capture; got {type(x).__name__}")
    return _einsums.asarray(x)


def _check_finite(*tensors):
    """Raise ValueError for a NaN or an infinity, as SciPy does; skipped in a capture, which has no values."""
    if _einsums._is_capturing():
        return
    np = _einsums._np()
    for tensor in tensors:
        if not np.isfinite(np.asarray(tensor)).all():
            raise ValueError("array must not contain infs or NaNs")


def _lower_factor(a, lower, overwrite_a, check_finite):
    """The lower Cholesky factor of ``a``, read from the triangle ``lower`` names."""
    a = _operand(a, "a")
    if check_finite:
        _check_finite(a)
    # potrf reads the lower triangle, and the lower triangle of a^H is the upper one of a.
    if not lower:
        factor = a.H
    elif overwrite_a:
        factor = a
    else:
        factor = a.copy()
    info = _einsums._core.linalg.potrf(factor)
    if info > 0:
        raise _einsums._np().linalg.LinAlgError(f"{info}-th leading minor of the array is not positive definite")
    return factor


def cholesky(a, lower=False, overwrite_a=False, check_finite=True):
    """Cholesky factor of a positive-definite matrix, like ``scipy.linalg.cholesky``.

    Returns ``U`` with ``a = U^H U``, or ``L`` with ``a = L L^H`` when ``lower``.
    Only that triangle of ``a`` is read, and the other triangle of the result is
    zero. ``overwrite_a`` lets the lower factor replace ``a``; the upper one
    always takes a fresh tensor."""
    factor = _lower_factor(a, lower, overwrite_a, check_finite)
    return factor if lower else factor.H


def cho_factor(a, lower=False, overwrite_a=False, check_finite=True):
    """Cholesky factor and its ``lower`` flag for :func:`cho_solve`, like ``scipy.linalg.cho_factor``.

    SciPy leaves arbitrary values in the triangle it does not use; here it is zero."""
    return cholesky(a, lower=lower, overwrite_a=overwrite_a, check_finite=check_finite), lower


def cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True):
    """Solve ``a x = b`` from the pair :func:`cho_factor` returned, like ``scipy.linalg.cho_solve``."""
    c, lower = c_and_lower
    c, b = _operand(c, "c"), _operand(b, "b")
    if check_finite:
        _check_finite(c, b)
    x = b if overwrite_b else b.copy()
    _einsums._core.linalg.potrs(c if lower else c.H, x)
    return x


def solve_triangular(a, b, trans=0, lower=False, unit_diagonal=False, overwrite_b=False, check_finite=True):
    """Solve ``op(a) x = b`` for a triangular ``a``, like ``scipy.linalg.solve_triangular``.

    ``trans`` is 0 or ``'N'`` for ``a``, 1 or ``'T'`` for its transpose, and 2 or
    ``'C'`` for its conjugate transpose."""
    la = _einsums._core.linalg
    ops = {0: la.Transpose.N, 1: la.Transpose.T, 2: la.Transpose.C, "N": la.Transpose.N, "T": la.Transpose.T, "C": la.Transpose.C}
    if trans not in ops:
        raise ValueError(f"trans must be 0, 1, 2, 'N', 'T' or 'C'; got {trans!r}")
    a, b = _operand(a, "a"), _operand(b, "b")
    if check_finite:
        _check_finite(a, b)
    if not _einsums._is_capturing() and not unit_diagonal:
        np = _einsums._np()
        zeros = np.flatnonzero(np.diagonal(np.asarray(a)) == 0)
        if zeros.size:
            raise np.linalg.LinAlgError(f"singular matrix: resolution failed at diagonal {zeros[0]}")
    x = b if overwrite_b else b.copy()
    la.trtrs(a, x, lower=bool(lower), trans=ops[trans], unit=bool(unit_diagonal))
    return x


def install(linalg):
    """Attach the SciPy names to the compiled ``linalg`` module."""
    for function in (cholesky, cho_factor, cho_solve, solve_triangular):
        setattr(linalg, function.__name__, function)
