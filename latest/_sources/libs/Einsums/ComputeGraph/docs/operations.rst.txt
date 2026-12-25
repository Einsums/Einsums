.. Copyright (c) The Einsums Developers. All rights reserved.
   Licensed under the MIT License. See LICENSE.txt in the project root for license information.

==========================
Graph-Aware Operations
==========================

All graph-aware operation wrappers live in the ``einsums::compute_graph`` namespace.
They mirror the signatures of their eager counterparts. When capture is active, they
record a node; when not capturing, they delegate directly to the real function.

TensorAlgebra Operations
========================

einsum
------

.. code-block:: cpp

   // With explicit prefactors: C = c_pf * C + ab_pf * A * B
   cg::einsum("ik;kj->ij", c_pf, &C, ab_pf, A, B);

   // With default prefactors (c_pf=0, ab_pf=1): C = A * B
   cg::einsum("ik;kj->ij", &C, A, B);

   // With conjugation: a conj(...) wrapper in the spec, or the conj_a / conj_b
   // arguments after the operands (a no-op on a real operand).
   cg::einsum("ij <- conj(ik) ; kj", &C, A, B);
   cg::einsum("ik;kj->ij", 0.0, &C, 1.0, A, B, /*conj_a=*/true, /*conj_b=*/false);

Records an ``OpKind::Einsum`` node with ``EinsumDescriptor`` metadata containing
the contraction pattern, prefactors, and conjugation flags.

permute
-------

.. code-block:: cpp

   // C = beta * C + alpha * permute(A)
   cg::permute("ji <- ij", beta, &C, alpha, A);

transpose
---------

.. code-block:: cpp

   cg::transpose(&C, A);

element_transform
-----------------

.. code-block:: cpp

   cg::element_transform(&T, [](double x) { return x * x; });   // T has a compile-time rank
   cg::element_transform(&C, "exp");          // A named kernel
   cg::element_transform(&C, "power", 1.5);   // A named kernel that takes a number

.. code-block:: python

   einsums.linalg.element_transform(C, "exp")
   einsums.linalg.element_transform(C, "power", 1.5)

A lambda needs a tensor whose rank is known at compile time, ``Tensor<T, Rank>`` or a view of one, or a
tiled tensor; a name works for a ``RuntimeTensor`` too.
A graph that holds a lambda replays but cannot be saved; one that holds a name
can. The names the library registers:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Every element type
     - Real element types only
   * - ``recip``, ``square``, ``negate``
     - ``sqrt_or_zero``, ``inv_sqrt_or_zero``, ``is_zero``
   * - ``sqrt``
     - ``abs``
   * - ``exp``, ``log``
     - ``log1p``, ``expm1``, ``sign``
   * - ``sin``, ``cos``, ``tanh``
     - ``erf``, ``erfc``
   * - ``power`` (exponent)
     - ``clip_min`` (bound), ``clip_max`` (bound)

``power``, ``clip_min`` and ``clip_max`` throw without their number.
``inv_sqrt_or_zero`` takes an optional threshold, and gives zero for an element at
or below it. Register your own kernel with ``cg::element_ops::register_op``.

clip
----

.. code-block:: cpp

   cg::clip(&C, -1.0, 1.0);            // Limit to [-1, 1]
   cg::clip(&C, 0.0);                  // Lower bound only
   cg::clip(&C, std::nullopt, 1.0);    // Upper bound only

.. code-block:: python

   einsums.linalg.clip(C, -1.0, 1.0)
   einsums.linalg.clip(C, 0.0)
   einsums.linalg.clip(C, high=1.0)

NaN stays NaN, and the upper bound wins where the two cross, as in NumPy.

elementwise
-----------

A formula over several tensors, computed for each element of the output in one
pass over memory:

.. code-block:: cpp

   // Regularized amplitudes from a stored denominator
   cg::elementwise("i,j,a,b <- -g * expm1(-s * D^2) / D", &T, {{"g", G}, {"D", D}}, {{"s", 0.5}});

   // The denominator from the energies, never stored
   cg::elementwise("i,j,a,b <- g / (e[i] + e[j] - v[a] - v[b])", &T,
                   {{"g", G}, {"e", eps_occ}, {"v", eps_vir}});

.. code-block:: python

   einsums.linalg.elementwise("i,j,a,b <- g / (e[i] + e[j] - v[a] - v[b])", T, g=G, e=eps_occ, v=eps_vir)

Left of the arrow are the output's indices. Right of it:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Written
     - Meaning
   * - ``g``
     - An operand with the output's shape
   * - ``e[i]``, ``A[j,i]``, ``k[]``
     - An operand with its indices stated, repeated along the output's other
       axes; ``k[]`` is a rank-0 tensor
   * - ``+ - * /``
     - Arithmetic
   * - ``x^1.5``
     - A power, whose exponent is a real constant; ``-x^2`` is ``-(x^2)`` and
       ``x^2^3`` is ``x^(2^3)``
   * - ``min(a, b)``, ``max(a, b)``
     - The smaller and the larger; NaN if either is
   * - ``conj(a)``
     - The complex conjugate
   * - ``exp(a)``, ``clip_min(a, 0)``
     - Any name ``element_transform`` takes, with its number second
   * - ``< <= > >= == !=``
     - 1 where the comparison holds, else 0
   * - ``where(c, a, b)``
     - ``a`` where ``c`` is not zero, else ``b``; both are computed

Comparisons, ``min``, ``max`` and ``where`` need a real element type. To require
two conditions, multiply them: ``where((x > 0) * (x < 1), x, 0)``.

Nothing is summed, so every index in brackets is one of the output's. All tensors
share the output's element type, and tiled tensors are not supported. The output
may appear in its own formula when it is read with its own indices.

A capture records one ``Elementwise`` node, which can be saved. The numbers passed
by name are fixed in it. For one that changes between replays, pass a rank-0
tensor and read it as ``k[]``.

.. note::

   The optimization passes do not look inside a formula. ``LaplaceTransform``
   recognizes a denominator built with ``outer_sum`` and ``recip``, not one written
   here.

LinearAlgebra - BLAS Level
==========================

scale
-----

.. code-block:: cpp

   cg::scale(2.5, &A);   // A *= 2.5

shift
-----

.. code-block:: cpp

   cg::shift(3.0, &A);   // A += 3.0 (adds a scalar to every element)

The additive complement of ``scale``. It is a tight compiled loop rather than a
Python-callback ``element_transform``, so it backs the Python numpy-style
scalar ``+`` and ``-`` operators, such as ``A + c`` and ``A += c``. Records an
opaque ``OpKind::Custom`` node when capturing.

gemm
----

.. code-block:: cpp

   // C = alpha * op(A) * op(B) + beta * C
   cg::gemm<false, false>(alpha, A, B, beta, &C);   // TransA=N, TransB=N
   cg::gemm<true, false>(alpha, A, B, beta, &C);    // TransA=T, TransB=N

gemv
----

.. code-block:: cpp

   // y = alpha * op(A) * z + beta * y
   cg::gemv<false>(alpha, A, z, beta, &y);

ger
---

.. code-block:: cpp

   // A += alpha * X * Y^T
   cg::ger(alpha, X, Y, &A);

axpy / axpby
-------------

.. code-block:: cpp

   cg::axpy(alpha, X, &Y);            // Y += alpha * X
   cg::axpby(alpha, X, beta, &Y);     // Y = alpha * X + beta * Y

dot
---

.. code-block:: cpp

   // Eager (outside capture): returns the scalar inner product.
   auto result = cg::dot(A, B);   // the scalar-return form throws during capture

   // Recorded (inside capture): writes the scalar through a pointer at
   // execute time (also accepts cg::view operands).
   double result = 0.0;
   cg::dot(&result, A, B);

In the graph's interface the result is called ``dot_result``, the name
``bind_scalar`` takes. A second dot in the same graph writes ``dot_result_2``, a
third ``dot_result_3``, in capture order. ``norm``, ``trace`` and ``det`` name
their results the same way.

norm
----

.. code-block:: cpp

   // Eager (outside capture): returns the norm. Throws during capture.
   auto n = cg::norm(linear_algebra::Norm::FROBENIUS, A);

   // Recorded (inside capture): writes the norm through a pointer.
   double r = 0.0;
   cg::norm(&r, linear_algebra::Norm::FROBENIUS, A);

trace
-----

.. code-block:: cpp

   // Eager (outside capture): returns the diagonal sum.
   auto t = cg::trace(A);

   // Recorded (inside capture): writes the result into a pre-allocated scalar
   // at execute time. Required form for graph-resident traces — like cg::dot
   // / cg::norm, the eager scalar-return form throws during capture.
   double tr = 0.0;
   cg::trace(&tr, A);         // A must be square
   cg::trace(&tr, slice);     // also works on cg::view results

Records an ``OpKind::Trace`` node with an empty ``TraceDescriptor``. The executor body is just a
diagonal-sum loop, with no special pass treatment.

sum / max
---------

.. code-block:: cpp

   // Reduce every element to a scalar, written into result->data()[0].
   // Like dot/trace: recorded into the graph when capturing, eager otherwise.
   cg::sum_python(&result, A);   // result[0] = Σ A_i   (any dtype)
   cg::max_python(&result, A);   // result[0] = max A_i (real dtypes only)

``result`` is a pre-allocated rank-1 ``[1]`` tensor, a graph-native scalar
handle, as for Python's ``linalg.dot`` (C++ ``cg::dot`` and ``cg::trace`` write
through a scalar pointer instead). Both are
stride-correct, so they reduce slice and transpose views, not just contiguous
storage. They back the Python ``A.sum()`` / ``A.mean()`` / ``A.max()``
methods. ``max`` is real-only, since complex has no natural ordering, so use
``cg::norm(MAXABS, A)`` for the largest magnitude. Each records an opaque
``OpKind::Custom`` node when capturing.

direct_product
--------------

.. code-block:: cpp

   cg::direct_product(alpha, A, B, beta, &C);   // C = alpha * (A ⊙ B) + beta * C

symm_gemm
----------

.. code-block:: cpp

   cg::symm_gemm<false, false>(A, B, &C);   // C = B^T * A * B

LinearAlgebra - LAPACK Level
=============================

The output-argument forms (``syev(&A, &W)``, ``heev``, ``gesv``, ``getrf``,
``getrs``, ``posv``, ``potrf``, ``potrs``, ``trtrs``, ``sygv``,
``hegv``, ``gels``, ``invert``,
``svd(&U, &S, &Vt, A)``, ``qr(&Q, &R, A)``, ``pow(&C, A, alpha)``,
``det(&d, A)``) are recorded during capture and run at execute time. The solves and factorizations return 0
while capturing, since nothing has been solved yet; a matrix they cannot handle
throws when the graph executes. The returning forms
(``syev(A)``, ``svd``, ``svd_dd``, ``truncated_svd``, ``qr``, ``pow``, ``det``)
are eager only and throw ``std::logic_error`` during capture. ``svd_dd`` and
``truncated_svd`` have no recorded form, so call them outside the capture.

syev
----

.. code-block:: cpp

   // In-place form: A → eigenvectors, W → eigenvalues
   cg::syev(&A, &W);

   // Returning form: returns (eigenvectors, eigenvalues). Eager only.
   auto [evecs, evals] = cg::syev(A);

heev
----

.. code-block:: cpp

   cg::heev(&A, &W);   // Hermitian eigendecomposition (complex types)

gesv
----

.. code-block:: cpp

   cg::gesv(&A, &B);   // Solve AX = B: B becomes X, A its LU factors

A singular ``A`` throws. ``B`` may be a matrix or a single vector.

getrf / getrs
-------------

.. code-block:: cpp

   cg::LuPivots pivots;
   cg::getrf(&A, &pivots);      // A becomes its LU factors
   cg::getrs(A, pivots, &B);    // Solve against them, as often as needed

An eager ``getrf`` returns a positive code for a singular matrix; a replay throws.

posv
----

.. code-block:: cpp

   cg::posv(&A, &B);   // Solve AX = B for a positive-definite A

The counterpart of ``gesv`` for a symmetric or Hermitian positive-definite
matrix, at about half the arithmetic. Only the lower triangle of ``A`` is read,
and ``A`` becomes its Cholesky factor. A matrix that is not positive definite
throws, naming the tensor, and leaves ``B`` alone.

potrf / potrs
-------------

.. code-block:: cpp

   int info = cg::potrf(&A);   // A = L L^H; A becomes L
   cg::potrs(A, &B);           // Solve against L, as often as needed

``potrf`` reads the lower triangle and sets the strict upper triangle to zero,
so ``A`` holds ``L`` itself and a later contraction may read it. An eager call
returns the order of the first leading minor that is not positive, or 0; a
replay throws instead. A symmetry declared on ``A`` is dropped, because the
factor does not have it.

A row-major ``A`` or ``B`` is factored and solved where it lies, in any
combination with a column-major one. Only a view whose rows and columns both
have gaps is copied. ``trtrs`` works the same way.

trtrs
-----

.. code-block:: cpp

   using linear_algebra::Transpose;
   cg::trtrs(L, &B);                                // L X = B, L lower triangular
   cg::trtrs(L, &B, /*lower=*/true, Transpose::C);  // L^H X = B
   cg::trtrs(U, &B, /*lower=*/false);               // U X = B, U upper triangular

.. code-block:: python

   from einsums.linalg import Transpose
   einsums.linalg.trtrs(L, B)
   einsums.linalg.trtrs(L, B, lower=True, trans=Transpose.C)

A fifth argument takes the diagonal to be one without reading it. The other
triangle is never read. A zero on the diagonal throws.

invert
------

.. code-block:: cpp

   cg::invert(&A);   // In-place matrix inverse

sygv / hegv
-----------

.. code-block:: cpp

   cg::sygv(&A, &B, &W);          // A V = B V diag(W): A becomes V, B its Cholesky factor
   cg::sygv(&A, &B, &W, false);   // Eigenvalues only
   cg::hegv(&A, &B, &W);          // Complex Hermitian A and B, real W

The generalized eigenproblem, which the Roothaan-Hall equations
:math:`\mathbf{FC} = \mathbf{SC}\boldsymbol\epsilon` are. ``B`` is positive
definite; one that is not throws and is named. Only the lower triangles are
read. The eigenvectors satisfy :math:`\mathbf{V}^H\mathbf{BV} = \mathbf{1}`.

gels
----

.. code-block:: cpp

   cg::gels(&A, &B);   // The X that minimizes ||A X - B||; the first n rows of B become X

``A`` is ``m`` by ``n`` with full rank. For ``m < n`` the result is the exact
solution of smallest norm. ``B`` has ``max(m, n)`` rows, since it holds the
right-hand sides on entry (the first ``m`` rows) and the solutions on return
(the first ``n``). ``A`` becomes its factorization.

svd / svd_dd / truncated_svd
------------------------------

.. code-block:: cpp

   cg::svd(&U, &S, &Vt, A);              // Into given tensors; recorded in a capture

   auto [U1, S1, Vt1] = cg::svd(A);      // Returning forms, eager only
   auto [U2, S2, Vt2] = cg::svd_dd(A);
   auto [U3, S3, Vt3] = cg::truncated_svd(A, k);

For an ``m`` by ``n`` matrix and ``k = min(m, n)``, ``S`` has ``k`` elements and
is real. ``U`` is ``m`` by ``k`` or ``m`` by ``m``, and ``Vt`` is ``k`` by ``n``
or ``n`` by ``n``: the shape you pass chooses the thin or the full form. The
returning ``svd`` gives the full one. ``truncated_svd`` keeps the ``k`` you ask
for, approximately, and needs at least ``k + 5`` rows. ``A`` is not modified.

qr
--

.. code-block:: cpp

   cg::qr(&Q, &R, A);          // Into given tensors; recorded in a capture
   auto [Q1, R1] = cg::qr(A);  // Returning form, eager only

``Q`` is ``m`` by ``k`` with ``R`` ``k`` by ``n``, the thin form, or ``Q`` is
``m`` by ``m`` with ``R`` ``m`` by ``n``, the full one that the returning form
gives. ``A`` is not modified.

pow
---

.. code-block:: cpp

   cg::pow(&A_half, A, 0.5);         // Matrix square root; recorded in a capture
   cg::pow(&A, A, -0.5, 1.0e-10);    // In place, dropping small eigenvalues
   auto A_half2 = cg::pow(A, 0.5);   // Returning form, eager only

``A`` is symmetric or Hermitian. With a negative power, an eigenvalue smaller
than the cutoff times the largest one contributes nothing. Neither does one
whose power is not a finite real number, such as the square root of a negative
eigenvalue.

det
---

.. code-block:: cpp

   double d;
   cg::det(&d, A);         // Into a scalar or a one-element tensor; recorded in a capture
   auto e = cg::det(A);    // Returning form, eager only

Iterative Solvers
=================

``add_davidson`` adds a node that finds the lowest eigenpairs of an operator
given as a captured body, Hermitian or not, ``add_lanczos_exp`` one that applies the operator's
exponential, and ``add_lanczos`` one that computes its Lanczos coefficients.
``add_cg`` and ``add_gmres`` solve linear equations with one.
See :doc:`solvers`.

Custom Operations
=================

custom
------

Record a user-defined operation with typed tensor inputs/outputs for
dependency tracking:

.. code-block:: cpp

   cg::custom("compute_ERI", [&]() {
       compute_two_electron_integrals(basis, ERI);
   }, &ERI);

   // Full form with explicit input/output tuples:
   cg::custom("fock_build",
       std::make_tuple(std::cref(D), std::cref(ERI)),
       std::make_tuple(std::ref(F)),
       [&]() { build_fock_matrix(D, ERI, F); });

The graph cannot see inside the closure, so a custom node is never hoisted out
of a loop, never removed because nothing reads its outputs, and keeps its place
relative to other custom nodes, parameter writes, and disk reads and writes.
When the closure reads only the tensors it lists and does nothing but write the
tensors it lists, pass ``cg::pure`` first (or ``pure=True`` from Python) and the
optimizer treats it like a built-in operation:

.. code-block:: cpp

   cg::custom(cg::pure, "fock_build", std::tie(D, ERI), std::tie(F),
       [&]() { build_fock_matrix(D, ERI, F); });

Disk I/O Operations
===================

read / write (synchronous)
--------------------------

.. code-block:: cpp

   cg::read("load integrals", "integrals.h5", "/eri", &ERI, [&]() {
       h5file.read("/eri", ERI);
   });

   cg::write("checkpoint F", "checkpoint.h5", "/fock", &F, [&]() {
       h5file.write("/fock", F);
   });

The graph tracks input/output dependencies so that downstream operations
wait for the read to complete, and the write waits for its input tensor
to be computed.

read_async / write_async (asynchronous)
----------------------------------------

For I/O-compute overlap, use the async variants. They accept three lambdas:

- **start_fn**: Begins the I/O operation (should return quickly)
- **finish_fn**: Waits for the I/O to complete and finalizes the tensor
- **sync_fn**: Synchronous fallback for Sequential/OpenMP executors

.. code-block:: cpp

   std::future<void> io_future;

   cg::read_async("load ERI", "integrals.h5", "/eri", &ERI,
       /*start*/  [&]() { io_future = std::async(std::launch::async,
                      [&] { load_from_disk(ERI); }); },
       /*finish*/ [&]() { io_future.get(); },
       /*sync*/   [&]() { load_from_disk(ERI); }
   );

How async I/O works with executors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **SequentialExecutor / OpenMPExecutor**: Call ``sync_fn`` directly (no overlap).
- **DataflowExecutor**: Calls ``start_fn`` as soon as predecessors complete,
  then submits ``finish_fn`` as a separate task. Independent compute nodes
  can execute between start and finish, overlapping I/O with computation.

Combine with IOPrefetch for maximum overlap
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``IOPrefetch`` pass moves ``DiskRead`` nodes to the earliest legal position
in the schedule, maximizing the window between ``async_start`` and the first
consumer.

.. code-block:: cpp

   auto pm = cg::PassManager::create_default();  // Includes IOPrefetch
   graph.apply(pm);

   cg::DataflowExecutor df;
   graph.execute(df);  // Async reads overlap with independent compute

Deferred Tensor Operations
============================

declare_tensor / declare_zero_tensor
--------------------------------------

Declare tensors with deferred allocation on Workspace, Pipeline, or Graph:

.. code-block:: cpp

   cg::Workspace ws("calc");
   auto &A = ws.declare_tensor<double, 2>("A", 1000, 1000);
   auto &B = ws.declare_zero_tensor<double, 2>("B", 500, 500);

   cg::Pipeline pipeline("scf");
   auto &F = pipeline.declare_zero_tensor<double, 2>("F", n, n);

   cg::Graph graph("work");
   auto &tmp = graph.declare_tensor<double, 2>("tmp", m, n);

Memory is allocated by the ``MaterializationPass`` during ``apply(pm)``.
See :doc:`workspace` for the full lifecycle.

Internal Node Types
====================

These ``OpKind`` values are inserted by passes, not directly by users:

- ``Materialize``: allocates storage for a deferred tensor
- ``Initialize``: fills tensor with zeros or random values after materialization
- ``HostToDevice`` / ``DeviceToHost``: GPU data transfers
- ``Allreduce``: sums partial results across MPI ranks
