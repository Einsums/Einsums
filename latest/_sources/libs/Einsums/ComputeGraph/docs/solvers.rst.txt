.. Copyright (c) The Einsums Developers. All rights reserved.
   Licensed under the MIT License. See LICENSE.txt in the project root for license information.

=================
Iterative Solvers
=================

Some problems are too large to write their matrix down, and are solved from products of the matrix with
vectors alone.
An iterative solver is one graph node that holds such a product as a captured body, the way a loop holds
its body.
The solver decides which vectors to multiply; everything the product does is ordinary captured work, which
the optimization passes plan, reorder and stream like any other.

These solvers share that shape: ``add_davidson`` for the lowest eigenpairs, ``add_lanczos_exp`` for the
exponential, ``add_lanczos`` for a spectrum, and ``add_cg`` and ``add_gmres`` for linear equations.

The short examples on this page leave out the tensors they use.
Each kind of solver also has a complete program, all of them about two particles on a line: a state is a
matrix ``c[x1, x2]``, and the Hamiltonian acts on it as ``h c + c h^T + V * c``.
Written out as a matrix it would have as many rows as ``c`` has elements.
The programs are in ``libs/Einsums/ComputeGraph/examples``, and the tests run them.

Davidson
========

``add_davidson`` finds the lowest eigenpairs of a Hermitian operator, and of any other one when it is told so
(see `Operators that are not Hermitian`_).

.. code-block:: cpp

   RuntimeTensor<double> r("r", {n}), Ar("Ar", {n});      // One vector, and the operator times it
   RuntimeTensor<double> w("w", {3}), X("X", {n, 3});     // Three eigenvalues and eigenvectors

   auto solve = cg::add_davidson(graph, "roots",
                                 {.trials = {r}, .images = {Ar}, .values = w, .vectors = {X}, .diagonal = {d}},
                                 {.tolerance = 1e-8});
   {
       cg::CaptureGuard guard(solve.body());
       cg::einsum("i <- i,j ; j", &Ar, A, r);
   }
   graph.optimize();
   graph.execute();

   solve.iterations();    // How the last run went
   solve.residuals();

.. code-block:: python

   solve = cg.add_davidson(g, "roots", [r], [Ar], w, [X], [d], tolerance=1e-8)
   with cg.capture(solve.body):
       einsums.einsum("ij;j->i", Ar, A, r)
   g.execute()
   print(solve.iterations, solve.residuals)

A complete program, ``solver_davidson.py``:

.. literalinclude:: /examples/solvers/solver_davidson.py
   :language: python
   :start-at: import numpy

The body reads the trial tensors and overwrites the images.
Both belong to the solver while it runs, and hold nothing useful afterwards.
The number of roots is the extent of the eigenvalue tensor, and the last extent of the eigenvector tensors.
The operator has to be Hermitian unless ``hermitian`` is false, which is not checked.

Vectors of several tensors
--------------------------

A vector may be several tensors of different shapes, singles and doubles for example.
Name them in the same order everywhere; inner products run over all of them.

.. code-block:: python

   solve = cg.add_davidson(g, "excitations", [r1, r2], [s1, s2], w, [x1, x2], [d1, d2])

Here ``r1`` of shape ``[o, v]`` goes with ``x1`` of shape ``[o, v, roots]``.

Several vectors at once
-----------------------

Give the trial and image tensors one more axis, last, and the body receives that many vectors in one replay.
A matrix-matrix product usually costs less than the matrix-vector products it stands for.

.. code-block:: python

   r, Ar = einsums.zeros([n, 4]), einsums.zeros([n, 4])
   solve = cg.add_davidson(g, "roots", [r], [Ar], w, [X], [d])
   with cg.capture(solve.body):
       einsums.einsum("ij;jb->ib", Ar, A, r)

When a step has fewer vectors than the axis holds, the rest are zero.

The diagonal and the starting vectors
-------------------------------------

The diagonal of the operator is optional.
With it, a residual is divided by the distance between the eigenvalue and the diagonal before it joins the
basis, and the solve starts from unit vectors at the smallest diagonal entries.
Without it a solve works, and usually takes more iterations.

``guess`` starts from what the eigenvector tensors hold, which shortens a solve whose operator has changed a
little since the last one.

One pseudo-random vector, the same in every run, always joins the start.
An operator with a symmetry never leads out of the symmetry of the vectors it is applied to, so without that
vector a solve could miss the lowest state and report success.

Staying in a symmetry
---------------------

To search in one symmetry on purpose, ask for a correction body.
It edits each new direction, in the trial tensors, before the solver uses it:

.. code-block:: python

   solve = cg.add_davidson(g, "singlets", [r], [s], w, [X], [d], correction=True)
   with cg.capture(solve.correction):
       einsums.linalg.elementwise("i <- r * keep", r, r=r, keep=keep)

The starting vectors pass through it too.
It is also the place for a preconditioner that a diagonal cannot express.

Convergence
-----------

A solve has converged when the norm of every residual, :math:`\lVert A x - \lambda x \rVert`, is at most
``tolerance``.
The tolerance is not taken below the round-off of a product, which grows with the size of the vectors.

A solve that has not converged after ``max_iterations`` throws ``std::runtime_error`` (``RuntimeError`` in
Python), and the message gives the residuals.
``allow_unconverged`` makes it return instead.
The best vectors are in the outputs either way.

The smallest basis without a diagonal can take tens of thousands of iterations when two eigenvalues are close.

Operators that are not Hermitian
--------------------------------

With ``hermitian`` set to false the operator may be any, such as the similarity-transformed Hamiltonian of
equation-of-motion coupled cluster.
The roots are the eigenvalues with the smallest real parts, in that order.
The eigenvalue tensor then has the element type of the vectors, and each right eigenvector has norm one.
A small residual proves that a root is one, and not that no other lies lower, so the solver also follows the root
after the last one you ask for, loosely.
That makes a missed root rare, not impossible.

Such an operator has left eigenvectors too, :math:`L^\dagger A = \lambda L^\dagger`, which properties and
transition moments need.
Name tensors for them, shaped like the right ones, and capture the product with the adjoint of the operator
into a body of its own, over the same trial and image tensors:

.. code-block:: python

   solve = cg.add_davidson(g, "roots", [r], [s], w, [R], [d], [L], hermitian=False)
   with cg.capture(solve.body):
       einsums.einsum("ij;j->i", s, A, r)
   with cg.capture(solve.adjoint):
       einsums.einsum("ji;j->i", s, A, r)    # For complex tensors, conjugate A as well

.. code-block:: cpp

   auto solve = cg::add_davidson(
       graph, "roots",
       {.trials = {r}, .images = {Ar}, .values = w, .vectors = {R}, .diagonal = {d}, .left_vectors = {L}},
       {.hermitian = false});
   {
       cg::CaptureGuard guard(solve.body());
       cg::einsum("i <- i,j ; j", &Ar, A, r);
   }
   {
       cg::CaptureGuard guard(solve.adjoint());
       cg::einsum("i <- j,i ; j", &Ar, A, r);
   }

The left vectors come after the right ones have converged, and start from them.
They are paired with the right ones, equal eigenvalues included, and scaled so that :math:`L^\dagger R` is the
identity.
``residuals()`` gives the larger one of the two sides for each root, ``max_iterations`` holds for each side, and
a correction body is applied to both.
An adjoint body that does not compute the adjoint is refused when the graph runs.
An operator can also have fewer eigenvectors than eigenvalues; a root where that happens has no left vector to
pair, and the solve throws.
When it nearly happens, a smaller ``tolerance`` can tell the roots apart.

A real operator can have complex eigenvalues.
When one is among the roots asked for and the tensors are real, the solve throws and names the root, whatever
``allow_unconverged`` says.
Complex tensors hold it.

A complete program, ``solver_general.py``, moves the repulsion's effect on the wave function into the
Hamiltonian, which leaves the energies as they were and the operator not Hermitian:

.. literalinclude:: /examples/solvers/solver_general.py
   :language: python
   :start-at: import numpy

Memory
------

The solver keeps ``max_space`` basis vectors and as many products, the larger of 24 and 8 per root unless you
say otherwise, and one more vector per root.
When the basis is full it is replaced by the best vectors in it.
This storage is allocated by the first run and kept for the next one.
``Graph::resident_bytes`` and memory planning count it.
A smaller ``max_space`` saves memory and can cost iterations; it has to be at least twice the number of roots.
For an operator that is not Hermitian it has to be at least twice two more than the number of roots.
Its solve keeps two more vectors, and a copy of the eigenvectors it found, on both sides when there are two.

The exponential
===============

``add_lanczos_exp`` computes :math:`e^{zA} x` for a Hermitian operator :math:`A`.
With :math:`z = -i\,\Delta t` and complex vectors that is one step of time propagation:

.. code-block:: cpp

   auto step = cg::add_lanczos_exp(graph, "step", {.trials = {r}, .images = {Hr}, .start = {c}}, {c}, {0.0, -dt});
   {
       cg::CaptureGuard guard(step.body());
       cg::einsum("i <- i,j ; j", &Hr, H, r);
   }
   for (int i = 0; i < steps; ++i) {
       graph.execute();    // c advances by dt
   }

.. code-block:: python

   step = cg.add_lanczos_exp(g, "step", [r], [Hr], [c], [c], -1j * dt)
   with cg.capture(step.body):
       einsums.einsum("ij;j->i", Hr, H, r)

The result may be the starting tensor, as here, or another one.
A real factor works for vectors of any type; a complex one needs complex vectors.
The factor is fixed when the node is added.

The basis grows until the estimated error, relative to the result, is below ``tolerance``.
When ``max_space`` vectors do not reach over the whole factor, the longest part they do reach is applied and
a new basis starts there, so a long step costs more products and is not less accurate.
A very small basis is a poor bargain: at a tight tolerance each part becomes tiny, and a handful of vectors can
need thousands of times the products that a few dozen do.
``iterations()`` is the number of parts, and ``residuals()`` the error estimates.
An exponential that needs more than ``max_iterations`` parts throws, unless ``allow_unconverged`` is set.

Set ``several`` when the last axis of every tensor counts separate vectors, orbitals for example.
They are propagated side by side, each with a basis of its own, and one replay of the body serves them all.

A correction body is applied to the start and to every product.

A spectrum
==========

``add_lanczos`` computes the coefficients of the Lanczos recurrence, a tridiagonal matrix whose eigenvalues and
eigenvectors give the spectrum of the starting vector:

.. code-block:: python

   alphas, betas = einsums.zeros([200]), einsums.zeros([200])
   solve = cg.add_lanczos(g, "spectrum", [r], [Hr], [mu_c], alphas, betas)
   with cg.capture(solve.body):
       einsums.einsum("ij;j->i", Hr, H, r)
   g.execute()

   a, b = np.array(alphas), np.array(betas)
   energies, s = np.linalg.eigh(np.diag(a) + np.diag(b[1:], 1) + np.diag(b[1:], -1))
   weights = b[0] ** 2 * s[0] ** 2

A complete program, ``solver_lanczos.py``, computes a spectrum, propagates the same start, and compares the two:

.. literalinclude:: /examples/solvers/solver_lanczos.py
   :language: python
   :start-at: import numpy

The extent of ``alphas`` and ``betas`` is the number of steps.
``betas[0]`` is the norm of the start.
When the space is exhausted early the remaining coefficients are zero, and add only zero weights.

Two basis vectors are held, whatever the number of steps.
Round-off then lets an energy that has converged appear more than once, sharing its weight among the copies.
``orthogonalize`` prevents that, and holds the whole basis.

Linear equations
================

``add_cg`` and ``add_gmres`` solve :math:`A x = b`.

.. code-block:: cpp

   auto solve = cg::add_cg(graph, "response", {.trials = {r}, .images = {Ar}, .rhs = {b}, .solution = {x}, .diagonal = {d}});
   {
       cg::CaptureGuard guard(solve.body());
       cg::einsum("i <- i,j ; j", &Ar, A, r);
   }
   graph.execute();

.. code-block:: python

   solve = cg.add_gmres(g, "amplitudes", [r], [Ar], [b], [x], [d], tolerance=1e-10)
   with cg.capture(solve.body):
       einsums.einsum("ij;j->i", Ar, A, r)
   g.execute()

A complete program, ``solver_linear.py``, uses conjugate gradients for a response at rest and GMRES for a damped one:

.. literalinclude:: /examples/solvers/solver_linear.py
   :language: python
   :start-at: import numpy

Conjugate gradients need a Hermitian positive definite operator, and hold six vectors whatever happens.
When a step shows that the operator is not positive definite the solve throws, but it cannot show every such
operator, nor one that is not Hermitian.
GMRES takes any operator that can be inverted, and holds a basis of ``max_space`` vectors, 30 unless you say
otherwise, after which it restarts.
A restarted GMRES can stop making progress; a larger basis or a preconditioner is the remedy.

A solve has converged when the norm of :math:`b - A x` is at most ``tolerance`` times that of :math:`b`.
Both methods track that residual by a recurrence, which drifts, so they compute it once more before they finish,
and ``residuals()`` gives those values.
As for Davidson, a solve that has not converged throws and leaves the best vectors in the outputs.

``guess`` starts from what the solution tensors hold.
The solution may be the same tensors as the right-hand side, which it then replaces.
``several`` solves for as many right-hand sides as the last axis of the tensors counts, with one replay of the
body for all; the diagonal has no such axis.

The diagonal of the operator is a simple preconditioner.
A better one goes into the correction body, which replaces a residual in the trial tensors by an approximate
solution for it.
It has to be linear, and for conjugate gradients Hermitian and positive definite.

A Newton step often wants one short cycle, whatever it reaches:

.. code-block:: python

   step = cg.add_gmres(g, "newton", [r], [Jr], [f], [dx], max_iterations=10, allow_unconverged=True)

A complete C++ program
======================

``IterativeSolvers.cpp`` finds the lowest states, propagates one of them, and solves a linear equation:

.. literalinclude:: /examples/solvers/IterativeSolvers.cpp
   :language: cpp
   :start-at: #include <Einsums/ComputeGraph.hpp>

What passes do with a solve
===========================

- Passes run inside the body as they do inside a loop's.
- ``LoopInvariantHoisting`` moves work that does not depend on the trial vector out in front of the solve.
- A solve is saved with its bodies, and a loaded one starts with no record of earlier runs.
