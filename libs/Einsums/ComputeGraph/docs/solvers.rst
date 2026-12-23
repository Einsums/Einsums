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

Davidson
========

``add_davidson`` finds the lowest eigenpairs of a Hermitian operator.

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

The body reads the trial tensors and overwrites the images.
Both belong to the solver while it runs, and hold nothing useful afterwards.
The number of roots is the extent of the eigenvalue tensor, and the last extent of the eigenvector tensors.
The operator has to be Hermitian, which is not checked.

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

Memory
------

The solver keeps ``max_space`` basis vectors and as many products, the larger of 24 and 8 per root unless you
say otherwise, and one more vector per root.
When the basis is full it is replaced by the best vectors in it.
This storage is allocated by the first run and kept for the next one.
``Graph::resident_bytes`` and memory planning count it.
A smaller ``max_space`` saves memory and can cost iterations; it has to be at least twice the number of roots.

What passes do with a solve
---------------------------

- Passes run inside the body as they do inside a loop's.
- ``LoopInvariantHoisting`` moves work that does not depend on the trial vector out in front of the solve.
- A solve is saved with its bodies, and a loaded one starts with no record of earlier runs.
