# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""How two particles on a line respond to a push: conjugate gradients and GMRES.

The Hamiltonian is the one of solver_davidson.py, applied to a state c[x1, x2] as
``h c + c h^T + V * c``. The response to a push b that oscillates at frequency w is

    (H - E - w - i g) y = b

At rest and with E below every energy of H the operator is positive definite, which
suits conjugate gradients. The damping g makes it complex and not Hermitian, which
takes GMRES. Run with::

    PYTHONPATH=<einsums-build>/lib python solver_linear.py
"""

import numpy as np

import einsums
import einsums.graph as cg
from einsums import linalg

n = 16

x = np.linspace(-4.0, 4.0, n)
step = x[1] - x[0]
h_np = np.diag(1.0 / step**2 + 0.5 * x**2) - 0.5 / step**2 * (np.eye(n, k=1) + np.eye(n, k=-1))
v_np = 1.0 / (1.0 + np.abs(x[:, None] - x[None, :]))
push_np = (x[:, None] + x[None, :]) * np.exp(-0.5 * (x[:, None] ** 2 + x[None, :] ** 2))
dense = np.kron(h_np, np.eye(n)) + np.kron(np.eye(n), h_np) + np.diag(v_np.ravel())


def respond(shift, add_solver, dtype):
    """Solve (H - shift) y = push without building H."""
    h, v = einsums.asarray(h_np.astype(dtype)), einsums.asarray(v_np.astype(dtype))
    push = einsums.asarray(push_np.astype(dtype))
    # What a residual is divided by, which shortens the solve.
    diagonal = einsums.asarray((np.diag(h_np)[:, None] + np.diag(h_np)[None, :] + v_np - shift).astype(dtype))
    y, c, Hc = (einsums.create_zero_tensor(name, [n, n], dtype=dtype) for name in ("y", "c", "Hc"))

    graph = cg.Graph("response")
    solve = add_solver(graph, "response", [c], [Hc], [push], [y], [diagonal], tolerance=1e-10)
    with cg.capture(solve.body):
        einsums.einsum("ij <- ik ; kj", Hc, h, c)
        einsums.einsum("ij <- ik ; jk", Hc, c, h, c_pf=1.0)
        # The shift is a number, which the graph keeps as it is here.
        linalg.elementwise("i,j <- s + (v - e) * c", Hc, s=Hc, v=v, c=c, e=shift)

    graph.optimize()
    graph.execute()
    print(f"shift {shift}: {solve.iterations} iterations, relative residual {solve.residuals[0]:.1e}")

    exact = np.linalg.solve(dense - shift * np.eye(n * n), push_np.ravel()).reshape(n, n)
    if not np.allclose(np.array(y), exact, atol=1e-8):
        raise SystemExit("the response is wrong")
    return np.sum(push_np * np.array(y))


print("at rest:", respond(1.0, cg.add_cg, "float64"))
for w in (0.5, 1.0, 1.5):
    print("driven: ", respond(1.0 + w + 0.1j, cg.add_gmres, "complex128"))
