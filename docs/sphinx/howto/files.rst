..
    ----------------------------------------------------------------------------------------------
     Copyright (c) The Einsums Developers. All rights reserved.
     Licensed under the MIT License. See LICENSE.txt in the project root for license information.
    ----------------------------------------------------------------------------------------------

.. _howto-files:

***************************
Keep tiled tensors in files
***************************

How to store a tiled tensor in an ``.etn`` file, and how to let a graph read, update and write its tiles there one at a time instead of holding the whole tensor in memory.
:ref:`optimizer-backed-tensors` covers backings for dense tensors; this page is the tiled side.

.. contents:: On this page
    :local:
    :depth: 1

Write and read a tiled tensor
=============================

A tiled tensor is stored as a tiled entry: its grid of tile sizes, and only the tiles it holds.
A tile the tensor does not hold is not in the file, and reads back as absent rather than as zeros.

.. tab-set::

    .. tab-item:: C++
        :sync: cpp

        .. code-block:: cpp

            TiledRuntimeTensor<double> V("V", {{3, 2}, {3, 2}});  // two blocks on each axis
            V.add_tile({0, 0});                                   // block diagonal: two of four tiles
            V.add_tile({1, 1});
            // ... fill the tiles ...
            {
                tensor_io::TensorFile file("ints.etn", tensor_io::TensorFile::Mode::Write);
                file.write("V", V);
            }

            tensor_io::TensorFile const file("ints.etn", tensor_io::TensorFile::Mode::Read);
            file.is_tiled("V");    // true
            file.tile_sizes("V");  // {{3, 2}, {3, 2}}
            file.tiles("V");       // {{0, 0}, {1, 1}}

    .. tab-item:: Python
        :sync: python

        .. code-block:: python

            V = einsums.TiledRuntimeTensorD("V", [[3, 2], [3, 2]])  # two blocks on each axis
            V.add_tile([0, 0])                                      # block diagonal: two of four tiles
            V.add_tile([1, 1])
            # ... fill the tiles ...
            f = einsums.io.TensorFile("ints.etn", einsums.io.TensorFile.Mode.Write)
            f.write("V", V)
            del f

            f = einsums.io.TensorFile("ints.etn", einsums.io.TensorFile.Mode.Read)
            f.is_tiled("V")    # True
            f.tile_sizes("V")  # [[3, 2], [3, 2]]
            f.tiles("V")       # [[0, 0], [1, 1]]

``read`` fills a tiled tensor with the file's grid and tiles, replacing what it held.
``read_tile`` reads one tile into a dense tensor, resized to fit, and ``write_tile`` stores one tile into an entry whose grid is already written, so a tensor too large to hold can be built and read back a tile at a time:

.. code-block:: python

    one = einsums.create_zero_tensor("one", [1], dtype="float64")
    f.read_tile("V", [1, 1], one)   # one is now 2 x 2

Let a graph read, update and write tiles
========================================

A backing on a tiled tensor says its tiles live in a file entry.
The three kinds are the ones dense tensors have:

* A **read** backing fills each tile from the entry when a node first needs it, at every replay.
  Integrals are the usual case.
* An **update** backing does the same, and writes the tensor's tiles back when the replay ends, in one commit of the file.
  The amplitudes of an iterative method are the case it is for.
* A **write** backing stores each tile the graph writes; at the end of a replay the entry holds exactly those tiles.
  A tiled result declared with ``declare_zero_tiled_tensor`` starts at zero, as it does without a backing.

The example below iterates :math:`R = V T,\ T \leftarrow T + R` inside a loop, with the integrals read from one file, and the amplitudes carried from replay to replay in another, beside the last residual:

.. tab-set::

    .. tab-item:: C++
        :sync: cpp

        .. code-block:: cpp

            std::vector<std::vector<int>> const grid{{3, 2}, {3, 2}};
            size_t const                        iterations = 3;

            cg::Graph                  g("amplitudes");
            TiledRuntimeTensor<double> V("V", grid), T("T", grid);
            g.annotate_backing(V, tensor_io::etn_backing("ints.etn", "V"));                    // read
            g.annotate_backing(T, tensor_io::etn_backing("amps.etn", "T", false, {}, true));   // read, then written back
            auto &R = g.declare_zero_tiled_tensor<double>("R", grid);
            g.annotate_backing(R, tensor_io::etn_backing("amps.etn", "R", true));              // written

            auto &body = g.add_loop("iterate", iterations, [&](size_t it) { return it + 1 < iterations; });
            {
                cg::CaptureGuard const guard(body);
                cg::einsum("ij <- ik ; kj", 0.0, &R, 1.0, V, T);  // R = V T
                cg::axpy(1.0, R, &T);                             // T = T + R
            }
            auto manager = cg::PassManager::create_default();
            g.apply(manager);
            g.execute();

    .. tab-item:: Python
        :sync: python

        .. code-block:: python

            grid = [[3, 2], [3, 2]]
            iterations = 3
            ints = einsums.io.EtnFile("ints.etn")
            amps = einsums.io.EtnFile("amps.etn")

            g = cg.Graph("amplitudes")
            V = einsums.TiledRuntimeTensorD("V", grid)
            cg.annotate(V, backing=ints.entry("V"), graph=g)                  # read
            T = einsums.TiledRuntimeTensorD("T", grid)
            cg.annotate(T, backing=amps.entry("T", update=True), graph=g)     # read, then written back
            R = g.declare_zero_tiled_tensor("R", grid)
            cg.annotate(R, backing=amps.entry("R", write=True), graph=g)      # written

            body = g.add_loop("iterate", iterations, lambda it: it < iterations - 1)
            with cg.capture(body):
                einsums.einsum("ij <- ik ; kj", R, V, T, c_pf=0.0, ab_pf=1.0)  # R = V T
                einsums.linalg.axpy(1.0, R, T)                                 # T = T + R
            g.apply(cg.default_pass_manager())
            g.execute()

Each replay starts ``T`` from what ``amps.etn`` holds, runs the three iterations with ``T`` carried from one to the next in memory, and publishes the new ``T`` once, when the replay ends.
A second ``execute()`` continues from there.
After it, ``amps.etn`` holds ``T`` and ``R`` with the two diagonal tiles each: ``V`` holds no other tiles, so no node writes any other.

A tensor annotated for reading or updating takes its grid from the entry and comes back holding the entry's tiles, so the graph knows which tiles exist before it runs.
Annotating a write backing writes the tensor's grid to the entry straight away, with no tiles, replacing whatever the entry held and leaving the file's other entries alone.

What a backing needs from the graph
===================================

A backed tiled tensor is never held whole.
The ``TiledExpansion`` pass, which the default pipeline runs, splits each operation on it into one node per tile, and each tile then moves between the file and memory on its own.
A node that would use such a tensor whole, because ``TiledExpansion`` was not run or declined it, is refused when the graph executes, with a message that names the node, the tensor and the backing:

.. code-block:: text

    Graph 'amplitudes': node 'tiled einsum: C[i,j] = A[i,k] * B[k,j]' uses tiled tensor 'V' whole,
    and its tiles live in storage (tensor_io.etn (entry=V, path=ints.etn)), ...

``TiledExpansion`` plans each graph on its own, a loop body apart from the graph around it.
A tiled tensor that one of them writes and the other uses stays whole in both, and so does every operation on it; a backed tensor in one of those operations is then refused.
Writing ``R`` before the loop and reading it inside would do that.
Keep each tiled tensor written and read on one side of the loop boundary, as the example does, or make it the caller's own tensor without a backing.

A tiled tensor declared as scratch (``intermediate=True``) cannot be backed at all; its tiles are freed after their last reader instead.
A backing with ``order=`` is refused for a tiled tensor, since each tile is stored as it is.

Save and restore a graph's tensors
==================================

A checkpoint saves every tensor a graph holds to one ``.etn`` file, and restores them later, a tiled tensor as a tiled entry.
Checkpoints are available from C++ only.

.. code-block:: cpp

    #include <Einsums/TensorIO/Checkpoint.hpp>

    graph.execute();
    einsums::tensor_io::checkpoint::save("iteration_5.etn", graph);  // or save(path, graph, {"T", "R"})
    // ...
    einsums::tensor_io::checkpoint::restore("iteration_5.etn", graph);

``restore`` fills a tiled tensor in place, so the per-tile nodes the graph built still name the same tiles: each tile the file holds is read into the tensor's own, and a tile the tensor holds that the file does not is zeroed.
It refuses a file that holds the tensor dense, or on another grid of tiles.
``save`` passes over a tiled tensor any of whose tiles has been freed, as it passes over a dense tensor with no storage; that is what scratch tiles are once their last reader has run, so a tensor wanted in a checkpoint is declared as a result.

A checkpoint finds each tensor by its name, so ``save`` throws ``std::invalid_argument`` when two different tensors it would write share one, and leaves any earlier file as it was.
Rename one of them, or list the tensors to save and leave both out.
A view needs no name of its own: its elements are saved with the tensor it is a view of.

Next
====

* :ref:`optimizer-backed-tensors` for backings of dense tensors, streaming, and the memory budget.
* :ref:`howto-graphs` for ``declare_zero_tiled_tensor`` and the tensors a graph owns.
