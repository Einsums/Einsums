# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""The lowest states of a Hamiltonian that is not Hermitian, with a Davidson solver.

The Hamiltonian H is the one of solver_davidson.py. Writing its states as exp(J) c, with
a function J[x1, x2] that keeps the particles apart, turns it into another operator::

    exp(-J) H exp(J)

It has the energies of H and is not Hermitian, so its left and right eigenvectors differ.
An expectation value takes one of each.

Run with::

    PYTHONPATH=<einsums-build>/lib python solver_general.py
"""

import numpy as np

import einsums
import einsums.graph as cg
from einsums import linalg

n, states = 16, 3

# Kinetic energy and a harmonic trap for one particle, a repulsion between the two, and J.
x = np.linspace(-4.0, 4.0, n)
step = x[1] - x[0]
h_np = np.diag(1.0 / step**2 + 0.5 * x**2) - 0.5 / step**2 * (np.eye(n, k=1) + np.eye(n, k=-1))
apart = np.abs(x[:, None] - x[None, :])
v_np = 1.0 / (1.0 + apart)

h, v, j = einsums.asarray(h_np), einsums.asarray(v_np), einsums.asarray(0.5 * apart / (1.0 + apart))
diagonal = einsums.asarray(np.diag(h_np)[:, None] + np.diag(h_np)[None, :] + v_np)

c = einsums.zeros([n, n])  # A trial vector, which the solver fills
Hc = einsums.zeros([n, n])  # The operator times it, which a body computes
scaled = einsums.zeros([n, n])  # exp(J) c, or exp(-J) c
energies = einsums.zeros([states])
right, left = einsums.zeros([n, n, states]), einsums.zeros([n, n, states])

graph = cg.Graph("two correlated particles")
solve = cg.add_davidson(graph, "states", [c], [Hc], energies, [right], [diagonal], [left], hermitian=False, tolerance=1e-9)


def capture_product(before, after):
    """Hc = after * (H (before * c)), in whichever body is being captured."""
    linalg.elementwise(f"i,j <- {before} * c", scaled, j=j, c=c)
    einsums.einsum("ij <- ik ; kj", Hc, h, scaled)
    einsums.einsum("ij <- ik ; jk", Hc, scaled, h, c_pf=1.0)
    linalg.elementwise(f"i,j <- {after} * (s + v * t)", Hc, j=j, s=Hc, v=v, t=scaled)


with cg.capture(solve.body):
    capture_product("exp(j)", "exp(-j)")
with cg.capture(solve.adjoint):
    capture_product("exp(-j)", "exp(j)")

graph.optimize()
graph.execute()

L, R = np.array(left), np.array(right)
repulsion = np.einsum("ijs,ij,ijs->s", L, v_np, R)
print(f"{solve.iterations} iterations, {solve.products} products")
print("energies: ", np.array(energies))
print("repulsion:", repulsion)

# n is small enough here to build H after all and check.
dense = np.kron(h_np, np.eye(n)) + np.kron(np.eye(n), h_np) + np.diag(v_np.ravel())
exact, vectors = np.linalg.eigh(dense)
if not np.allclose(np.array(energies), exact[:states], atol=1e-8):
    raise SystemExit(f"the energies should be {exact[:states]}")
expected = v_np.ravel() @ vectors[:, :states] ** 2
if not np.allclose(repulsion, expected, atol=1e-7):
    raise SystemExit(f"the repulsion should be {expected}")
