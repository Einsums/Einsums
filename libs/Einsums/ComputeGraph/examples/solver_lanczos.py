# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""Two particles on a line, moving: a Lanczos propagation and the spectrum of its start.

The Hamiltonian is the one of solver_davidson.py, applied to a state c[x1, x2] as
``h c + c h^T + V * c``. Run with::

    PYTHONPATH=<einsums-build>/lib python solver_lanczos.py
"""

import numpy as np

import einsums
import einsums.graph as cg
from einsums import linalg

n, dt, steps = 16, 0.05, 20

x = np.linspace(-4.0, 4.0, n)
step = x[1] - x[0]
h_np = np.diag(1.0 / step**2 + 0.5 * x**2) - 0.5 / step**2 * (np.eye(n, k=1) + np.eye(n, k=-1))
v_np = 1.0 / (1.0 + np.abs(x[:, None] - x[None, :]))

# One particle starts left of the middle and the other right of it.
start = np.exp(-((x[:, None] + 1.0) ** 2) - (x[None, :] - 1.5) ** 2).astype(complex)
start /= np.linalg.norm(start)

# Every tensor of the product has the element type of the state, which is complex.
h, v = einsums.asarray(h_np.astype(complex)), einsums.asarray(v_np.astype(complex))
state = einsums.asarray(start)
c = einsums.create_zero_tensor("c", [n, n], dtype="complex128")
Hc = einsums.create_zero_tensor("Hc", [n, n], dtype="complex128")


def capture_product(solve):
    """H times c, for either solver."""
    with cg.capture(solve.body):
        einsums.einsum("ij <- ik ; kj", Hc, h, c)
        einsums.einsum("ij <- ik ; jk", Hc, c, h, c_pf=1.0)
        linalg.elementwise("i,j <- s + v * c", Hc, s=Hc, v=v, c=c)


# The spectrum of the start: at which energies it has weight.
alphas, betas = einsums.zeros([80]), einsums.zeros([80])
spectrum = cg.Graph("spectrum")
capture_product(cg.add_lanczos(spectrum, "coefficients", [c], [Hc], [state], alphas, betas))
spectrum.execute()

a, b = np.array(alphas), np.array(betas)
energies, s = np.linalg.eigh(np.diag(a) + np.diag(b[1:], 1) + np.diag(b[1:], -1))
weights = b[0] ** 2 * s[0] ** 2
print(f"mean energy {weights @ energies:.6f}, the weights sum to {weights.sum():.6f}")

# The propagation: every run of the graph moves the state on by dt.
propagation = cg.Graph("propagation")
capture_product(cg.add_lanczos_exp(propagation, "step", [c], [Hc], [state], [state], -1j * dt))
propagation.optimize()

for i in range(1, steps + 1):
    propagation.execute()
    now = np.array(state)
    overlap = np.vdot(start, now)
    if i % 5 == 0:
        print(f"t = {i * dt:.2f}   <x1> = {np.sum(np.abs(now) ** 2 * x[:, None]):8.5f}   |<start|now>| = {abs(overlap):.5f}")

    # The spectrum predicts the same overlap, by a different route.
    predicted = weights @ np.exp(-1j * energies * i * dt)
    if abs(overlap - predicted) > 1e-8 or abs(np.linalg.norm(now) - 1.0) > 1e-10:
        raise SystemExit(f"step {i}: the overlap is {overlap}, and the spectrum gives {predicted}")
