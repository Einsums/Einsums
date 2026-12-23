# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""The lowest states of two particles on a line, with a Davidson solver.

A state is the matrix c[x1, x2], and the Hamiltonian acts on it without ever being
written down as a matrix of n^2 rows::

    H c = h c + c h^T + V * c

Run with::

    PYTHONPATH=<einsums-build>/lib python solver_davidson.py
"""

import numpy as np

import einsums
import einsums.graph as cg
from einsums import linalg

n, states = 16, 3

# Kinetic energy and a harmonic trap for one particle, and a repulsion between the two.
x = np.linspace(-4.0, 4.0, n)
step = x[1] - x[0]
h_np = np.diag(1.0 / step**2 + 0.5 * x**2) - 0.5 / step**2 * (np.eye(n, k=1) + np.eye(n, k=-1))
v_np = 1.0 / (1.0 + np.abs(x[:, None] - x[None, :]))

h, v = einsums.asarray(h_np), einsums.asarray(v_np)
diagonal = einsums.asarray(np.diag(h_np)[:, None] + np.diag(h_np)[None, :] + v_np)

c = einsums.zeros([n, n])  # A trial vector, which the solver fills
Hc = einsums.zeros([n, n])  # H times it, which the body computes
energies = einsums.zeros([states])
vectors = einsums.zeros([n, n, states])

graph = cg.Graph("two particles")
solve = cg.add_davidson(graph, "states", [c], [Hc], energies, [vectors], [diagonal], tolerance=1e-9)
with cg.capture(solve.body):
    einsums.einsum("ij <- ik ; kj", Hc, h, c)
    einsums.einsum("ij <- ik ; jk", Hc, c, h, c_pf=1.0)
    linalg.elementwise("i,j <- s + v * c", Hc, s=Hc, v=v, c=c)

graph.optimize()
graph.execute()

print(f"{solve.iterations} iterations, {solve.products} products with H")
print("energies:", np.array(energies))

# n is small enough here to build the matrix after all and check.
dense = np.kron(h_np, np.eye(n)) + np.kron(np.eye(n), h_np) + np.diag(v_np.ravel())
exact = np.linalg.eigvalsh(dense)[:states]
if not np.allclose(np.array(energies), exact, atol=1e-8):
    raise SystemExit(f"the energies should be {exact}")
