//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/ComputeGraph/AcceleratorOptions.hpp>
#include <Einsums/ComputeGraphTypes/Ids.hpp>
#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Config/ExportDefinitions.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/PackedGemm/ContractionKey.hpp>
#include <Einsums/Python/Annotations.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

class Graph;

/**
 * @brief What a convergence accelerator did in its last step.
 *
 * Everything here describes the most recent step alone; a caller that wants totals adds them up as it goes. Before the first step, and
 * after a reset, every field holds its default.
 * @versionadded{2.0.0}
 */
struct APIARY_EXPOSE APIARY_MODULE("graph") AcceleratorDiagnostics {
    /// The extrapolation coefficients, oldest snapshot first. They sum to 1. A step that does not extrapolate has the single coefficient 1,
    /// for the newest snapshot.
    APIARY_EXPOSE APIARY_READONLY std::vector<double> coefficients;
    /// The 2-norm of the newest error vector, over every registered pair together, each counted with its weight.
    APIARY_EXPOSE APIARY_READONLY double error_norm{0.0};
    /// How independent the error vectors that were extrapolated are, from 1 (fully) to 0 (dependent). It is the reciprocal condition
    /// number of the Gram matrix of their differences, each difference scaled to unit length.
    APIARY_EXPOSE APIARY_READONLY double rcond{1.0};
    /// Snapshots held at the end of the step.
    APIARY_EXPOSE APIARY_READONLY std::size_t history_size{0};
    /// Whether a snapshot was let go because the history was full.
    APIARY_EXPOSE APIARY_READONLY bool evicted{false};
    /// Whether the error had grown enough to start the history over, from the newest snapshot alone.
    APIARY_EXPOSE APIARY_READONLY bool restarted{false};
    /// Snapshots dropped because the solve found the subspace exactly singular.
    APIARY_EXPOSE APIARY_READONLY std::size_t dropped_singular{0};
    /// Snapshots dropped because @ref rcond was below the accelerator's threshold.
    APIARY_EXPOSE APIARY_READONLY std::size_t dropped_ill_conditioned{0};
};

/**
 * @brief The tensors one accelerator step reads and writes, pair by pair.
 *
 * A dense tensor is one component and a tiled one is a component per tile, in the order of the tiles' coordinates. Tiles are matched by
 * coordinate, so a tile one tensor lacks counts as zero there.
 * @versionadded{2.0.0}
 */
template <typename T>
class AcceleratorOperands {
  public:
    /// Which part of which pair a component is; the coordinate is empty for a dense tensor.
    struct Key {
        size_t           pair{0};
        std::vector<int> tile;

        auto operator<=>(Key const &) const = default;
    };

    struct Component {
        Key                  key;
        RuntimeTensorView<T> view;
    };

    /// Add a pair of dense tensors. The step may be left out when the accelerator does not read it.
    void add_pair(RuntimeTensorView<T> amplitude, std::optional<RuntimeTensorView<T>> step);

    /// Add a pair of tiled tensors, allocating the tiles they declare and do not hold yet. The step may be null, as above.
    void add_pair(TiledRuntimeTensor<T> &amplitude, TiledRuntimeTensor<T> *step);

    [[nodiscard]] size_t                  num_pairs() const { return _num_pairs; }
    [[nodiscard]] std::vector<Component> &amplitudes() { return _amplitudes; }
    [[nodiscard]] std::vector<Component> &steps() { return _steps; }

  private:
    size_t                 _num_pairs{0};
    std::vector<Component> _amplitudes; ///< In the order of their keys, as the steps are.
    std::vector<Component> _steps;
};

/**
 * @brief What every convergence accelerator shares: the (amplitude, step) pairs, their history, and the least-squares extrapolation.
 *
 * Accelerates the ``t <- t + step`` update a fixed-point iteration performs by keeping a short history of (amplitude, step) snapshots
 * and replacing the amplitudes with the combination of them whose error is smallest, the coefficients summing to 1. The error vector is
 * the update step itself, the standard coupled-cluster choice, so an iteration whose step the body computes anyway is accelerated for the
 * cost of a K-sized host-side solve. What a method then does with its history is its own: see @ref DiisAccelerator and
 * @ref CropAccelerator. @ref make_accelerator makes one by name.
 *
 * One @ref step call does the whole update: the snapshot copies, the one new row of the B matrix, the normalized bordered solve, and the
 * extrapolation. The amplitudes update IN PLACE, so pointers a graph captured stay valid; the B entries are conjugated inner products,
 * so complex dtypes are exact and the coefficients are real; and the (K+1)-sized system solves with ``gesv``.
 *
 * @par Why the interior is BLAS and memcpy rather than tensor operations
 * A DLPNO-(T) step is near ten thousand operations on operands of a few thousand elements, where the eager layer's per-call overhead
 * (profiling, shape checks, dispatch) costs more than the arithmetic. So contiguous operands go straight to the same BLAS calls the eager
 * layer would reach (@c scal + @c axpy, @c dot / @c dotc), keeping results bitwise identical. An operand whose elements are not laid out
 * as its snapshot's are, a strided or a transposed view, keeps the eager path.
 *
 * The B entries are CACHED across steps, keyed by snapshot identity: a step adds one snapshot, so only one row is new. Each entry sums
 * its components in registration order, one @c dot per component, which is what the cross-implementation bit-identity gate rests on: one
 * dot over the concatenated components would reduce in a different order. The per-solve copy of B is normalized by its largest element
 * before the solve, and a singular B drops the oldest history pair and retries.
 *
 * @par The conditioning guard
 * A nearly dependent history solves without complaint and gives large coefficients of opposite sign, so the extrapolant is a small
 * difference of large terms. A positive @c rcond threshold drops the oldest snapshot, and retries, while the history measures below it.
 * The measure is taken on the DIFFERENCES of the error vectors, each scaled to unit length, and not on B: the error shrinks with every
 * iteration, so B is badly conditioned on a run that is converging well, and the coefficients are fixed by the differences alone. The
 * guard is off by default, because dropping a snapshot changes the trajectory; the measure is reported either way.
 *
 * @par Weights and carried pairs
 * Each pair counts in B with its weight, 1 unless @ref add_pair is told otherwise: the error's squared norm is the weighted sum of the
 * pairs' own. A pair of weight 0 is CARRIED. It is extrapolated with the coefficients the other pairs fixed, and has no say in them. Its
 * step is then neither read nor kept, unless a nonzero @c beta mixes it in, so it holds half the history of a pair that counts.
 *
 * @par Mixing
 * With coefficients @c c the amplitudes become the sum over the snapshots of ``c_s (t_s + beta e_s)``, Anderson's form. A snapshot is
 * taken after ``t += step``, so a @c beta of zero is Pulay's extrapolant. A step that does not extrapolate, because the history has not
 * started or holds one snapshot, mixes too: it leaves ``t + beta e``, which is the plain update damped by ``1 + beta``. A history of one
 * therefore gives plain damping.
 *
 * @par Where the operands come from
 * @ref step steps over the tensors @ref add_pair was given. It binds a dense one to the storage it holds AT THAT MOMENT, the way a view
 * does, so rebinding or resizing it afterwards leaves the accelerator reading the old buffer. A tiled one is looked at again every step,
 * since writing it may add tiles. Both must outlive the accelerator. Adding a pair once a history exists is rejected, because the existing
 * snapshots are shaped for the old pair list.
 *
 * A graph node does not use those. It finds its operands through the graph and hands them to @ref step_over, so it follows a rebind. Both
 * ways of stepping share one history.
 *
 * @tparam T Element type of the amplitudes. The coefficients are real regardless.
 */
template <typename T>
// clang-format off
class APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_NOCOPY
APIARY_NOMOVE
APIARY_HOLDER(std::shared_ptr)
APIARY_INSTANTIATE_AS("AcceleratorF", Accelerator<float>)
APIARY_INSTANTIATE_AS("AcceleratorD", Accelerator<double>)
APIARY_INSTANTIATE_AS("AcceleratorC", Accelerator<std::complex<float>>)
APIARY_INSTANTIATE_AS("AcceleratorZ", Accelerator<std::complex<double>>)
    Accelerator {
    // clang-format on
  public:
    using ValueType = T;

    /// Throws @c std::invalid_argument for an option outside the range @ref AcceleratorOptions gives it.
    explicit Accelerator(AcceleratorOptions const &options);

    /// An accelerator with no tensors of its own, for a node that finds them through its graph: one pair per weight.
    Accelerator(AcceleratorOptions const &options, std::vector<double> weights);

    Accelerator(Accelerator const &)            = delete;
    Accelerator &operator=(Accelerator const &) = delete;
    virtual ~Accelerator()                      = default;

    /// What it does with its history.
    APIARY_EXPOSE APIARY_GETTER("method") [[nodiscard]] virtual AcceleratorMethod method() const = 0;

    /**
     * @brief Register one ``(amplitude, step)`` pair.
     *
     * @param amplitude The tensor the iteration updates, written in place by @ref step.
     * @param step      The update the body computed, which is also the error vector.
     * @param amp_id    Capture-time registrar returning the amplitude's TensorId, for @ref accelerator_step to order its node on.
     * @param step_id   Capture-time registrar for the step tensor's TensorId.
     * @param weight    How much the pair's error counts, finite and at least 0. Zero carries the pair.
     */
    void add_pair(RuntimeTensorView<T> amplitude, RuntimeTensorView<T> step, std::function<TensorId()> amp_id,
                  std::function<TensorId()> step_id, double weight = 1.0);

    /// Register a pair of tiled tensors, which must outlive the accelerator.
    void add_pair(TiledRuntimeTensor<T> *amplitude, TiledRuntimeTensor<T> *step, std::function<TensorId()> amp_id,
                  std::function<TensorId()> step_id, double weight = 1.0);

    /// Push the current (amplitudes, steps) onto the history and extrapolate the amplitudes in place.
    APIARY_EXPOSE void step();

    /// Take the step over @p operands instead, which hold a pair for every registered one, in the same order. A pair's step may be left out
    /// when @ref reads_step says it is not read.
    /// @throws std::logic_error When a tensor's shape is not the one the history was taken with; see @ref reset.
    void step_over(AcceleratorOperands<T> &operands);

    /// Snapshots currently held, which ramps to @ref max_history and can drop on a singular subspace or a restart.
    APIARY_EXPOSE APIARY_GETTER("history_size") [[nodiscard]] size_t history_size() const { return _history.size(); }

    /// The bytes the snapshots hold now. A full history of dense tensors holds @ref max_history copies of every amplitude and of every
    /// step that is read; see @ref reads_step.
    APIARY_EXPOSE APIARY_GETTER("history_bytes") [[nodiscard]] size_t history_bytes() const;

    /// The history depth the accelerator was constructed with.
    APIARY_EXPOSE APIARY_GETTER("max_history") [[nodiscard]] size_t max_history() const { return static_cast<size_t>(_options.k); }

    /// The conditioning guard's threshold; zero when the guard is off.
    APIARY_EXPOSE APIARY_GETTER("rcond") [[nodiscard]] double rcond() const { return _options.rcond; }

    /// How the accelerator was asked to run.
    [[nodiscard]] AcceleratorOptions const &options() const { return _options; }

    /// What the last step did: its coefficients, its error norm, how well conditioned the history was, and what was dropped.
    APIARY_EXPOSE APIARY_GETTER("diagnostics") [[nodiscard]] AcceleratorDiagnostics diagnostics() const { return _diagnostics; }

    /// The number of registered ``(amplitude, step)`` pairs.
    APIARY_EXPOSE APIARY_GETTER("num_pairs") [[nodiscard]] size_t num_pairs() const { return _weights.size(); }

    /// Every pair's weight, in registration order; 0 for a carried pair.
    [[nodiscard]] std::vector<double> const &weights() const { return _weights; }

    /// Whether any registered pair is tiled.
    [[nodiscard]] bool has_tiled() const { return _has_tiled; }

    /// Whether a step reads the step tensor of the pair registered as number @p pair. It does not for a carried pair, unless it mixes.
    [[nodiscard]] bool reads_step(size_t pair) const { return _weights[pair] > 0.0 || _options.beta != 0.0; }

    /// Forget every snapshot, keeping the registered pairs. The next step is the first again, for @ref AcceleratorOptions::start too.
    APIARY_EXPOSE void reset() {
        _history.clear();
        _dot_cache.clear();
        _diagnostics    = {};
        _steps_taken    = 0;
        _smallest_error = std::numeric_limits<double>::infinity();
    }

    /// Capture-time registrars for the amplitudes, in registration order.
    [[nodiscard]] std::vector<std::function<TensorId()>> const &amplitude_ids() const { return _amplitude_ids; }

    /// Capture-time registrars for the step tensors, in registration order.
    [[nodiscard]] std::vector<std::function<TensorId()>> const &step_ids() const { return _step_ids; }

  protected:
    using Key = typename AcceleratorOperands<T>::Key;

    /// A copy of one component.
    struct Stored {
        Key                               key;
        std::unique_ptr<RuntimeTensor<T>> data;
    };

    /// One history entry: a copy of every pair's amplitude and step, plus the identity the B cache keys on. A step that is not read has no
    /// copy; see @ref reads_step.
    struct Snapshot {
        std::vector<Stored> t;
        std::vector<Stored> e;
        uint64_t            id{0};
    };

    /// Called at the end of a step that extrapolated, with the snapshots its @p coefficients belong to, oldest first. A method that keeps
    /// something else than what the iteration handed it overwrites the newest one here, and gives it a @ref fresh_id.
    virtual void after_extrapolation(std::vector<Snapshot> & /*history*/, std::vector<double> const & /*coefficients*/) {}

    /// An identity no snapshot has had, so that no cached inner product is taken for the ones of a snapshot that was overwritten.
    [[nodiscard]] uint64_t fresh_id() { return _next_id++; }

  private:
    using Component = typename AcceleratorOperands<T>::Component;

    /// A registered pair, as @ref step has to find it again: two views, or two tiled tensors.
    struct Registered {
        std::optional<RuntimeTensorView<T>> amplitude;
        std::optional<RuntimeTensorView<T>> step;
        TiledRuntimeTensor<T>              *tiled_amplitude{nullptr};
        TiledRuntimeTensor<T>              *tiled_step{nullptr};
    };

    /// Record a pair's weight and registrars, after checking that it may still be added.
    void register_pair(std::function<TensorId()> amp_id, std::function<TensorId()> step_id, double weight);

    /// Throw if the operands do not fit the registered pairs, the history or, when the step mixes, one another.
    void check_operands(AcceleratorOperands<T> &operands) const;

    /// ``conj(a) . b`` over two snapshot buffers, which are always contiguous because this object allocated them.
    static T snapshot_dot(RuntimeTensor<T> const &a, RuntimeTensor<T> const &b);

    /// Copy the live (amplitudes, steps) into a new history entry, evicting and RECYCLING one when the history is full.
    void snapshot(AcceleratorOperands<T> &operands);

    /// The history index a full history lets go.
    [[nodiscard]] size_t eviction_index();

    /// Keep only the newest snapshot when the error has grown past the restart factor.
    void restart_if_growing();

    [[nodiscard]] bool is_live(uint64_t id) const;

    /// ``B[p,q] = sum over components of weight * Re<e_p, e_q>``, from the cache where it can be.
    double inner_product(size_t p, size_t q);

    /// Solve the bordered least-squares system and write the extrapolant over the amplitudes. False when the history was too short.
    bool extrapolate(AcceleratorOperands<T> &operands);

    /// Add ``beta`` times the extrapolated error to the amplitudes, with the coefficients the step just used.
    void mix(AcceleratorOperands<T> &operands);

    AcceleratorOptions     _options;
    AcceleratorDiagnostics _diagnostics;

    /// Steps since construction or the last @ref reset; a restart does not count as one.
    size_t _steps_taken{0};
    /// The smallest error norm since the history was last started, which need not belong to a snapshot still held.
    double _smallest_error{std::numeric_limits<double>::infinity()};

    std::vector<Registered>                _registered;
    std::optional<AcceleratorOperands<T>>  _operands; ///< Of the registered pairs. Kept between steps when none is tiled.
    bool                                   _has_tiled{false};
    std::vector<double>                    _weights;
    std::vector<std::function<TensorId()>> _amplitude_ids;
    std::vector<std::function<TensorId()>> _step_ids;

    std::vector<Snapshot> _history;
    uint64_t              _next_id{0};

    /// Inner products of live snapshots, keyed by the pair of snapshot identities. Rebuilding these from scratch every step was measured
    /// as most of the accelerator's cost; a step adds one snapshot, so only its row is new.
    std::map<std::pair<uint64_t, uint64_t>, double> _dot_cache;
};

/**
 * @brief Pulay's DIIS: every snapshot is kept as the iteration left it, until the history is full.
 * @versionadded{2.0.0}
 */
template <typename T>
class DiisAccelerator final : public Accelerator<T> {
  public:
    using Accelerator<T>::Accelerator;

    explicit DiisAccelerator(int k = 8) : Accelerator<T>(AcceleratorOptions{.k = k}) {}

    [[nodiscard]] AcceleratorMethod method() const override { return AcceleratorMethod::Diis; }
};

/**
 * @brief CROP, the conjugate residual method with optimal trial vectors: DIIS that remembers what it extrapolated to.
 *
 * Every step ends by replacing the newest snapshot with the combination the step chose, amplitude and error alike. For a linear problem
 * with a symmetric operator, two such vectors carry everything that a DIIS history of any length does, which is why a short history goes
 * further here: the default is 3. Each option means what it does for DIIS, and @c k counts the same thing: the most snapshots held, the
 * newest one included. That makes a history of @c k the CROP(k - 1) of the papers that count only the vectors kept from one step to the
 * next.
 *
 * The error of a combination is the combination of the errors, which is the true one only when the problem is linear. It steers the
 * coefficients and nothing else: @ref AcceleratorDiagnostics::error_norm is the norm of the step the iteration itself computed.
 *
 * P. Ettenhuber and P. Jorgensen, J. Chem. Theory Comput. 11, 1518 (2015); the algorithm as written out by N. Wan and A. Miedlar,
 * arXiv:2410.03970, Algorithm 2.2.
 * @versionadded{2.0.0}
 */
template <typename T>
class CropAccelerator final : public Accelerator<T> {
  public:
    using Accelerator<T>::Accelerator;

    explicit CropAccelerator(int k = 3) : Accelerator<T>(AcceleratorOptions{.k = k}) {}

    [[nodiscard]] AcceleratorMethod method() const override { return AcceleratorMethod::Crop; }

  protected:
    using typename Accelerator<T>::Snapshot;
    using typename Accelerator<T>::Stored;

    void after_extrapolation(std::vector<Snapshot> &history, std::vector<double> const &coefficients) override;
};

/// An accelerator that runs @p method, to add pairs to.
/// @throws std::invalid_argument For an option outside the range @ref AcceleratorOptions gives it.
/// @versionadded{2.0.0}
template <typename T>
[[nodiscard]] std::shared_ptr<Accelerator<T>> make_accelerator(AcceleratorMethod method, AcceleratorOptions const &options);

/// The same, with the options one by one.
/// @versionadded{2.0.0}
template <typename T>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_INSTANTIATE_AS("_make_accelerator_f", float)
APIARY_INSTANTIATE_AS("_make_accelerator_d", double)
APIARY_INSTANTIATE_AS("_make_accelerator_c", std::complex<float>)
APIARY_INSTANTIATE_AS("_make_accelerator_z", std::complex<double>)
// clang-format on
std::shared_ptr<Accelerator<T>> make_accelerator(AcceleratorMethod method, int k, double rcond, int start, AcceleratorEviction evict,
                                                 double restart, double beta) {
    return make_accelerator<T>(
        method, AcceleratorOptions{.k = k, .rcond = rcond, .start = start, .evict = evict, .restart = restart, .beta = beta});
}

/**
 * @brief The accelerators the nodes of @p graph and of its bodies step, of element type @p T, in node order.
 *
 * What reaches a loaded graph's accelerators, for their diagnostics or to reset them. A loaded one starts with an empty history.
 * @versionadded{2.0.0}
 */
template <typename T>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_INSTANTIATE_AS("_accelerators_f", float)
APIARY_INSTANTIATE_AS("_accelerators_d", double)
APIARY_INSTANTIATE_AS("_accelerators_c", std::complex<float>)
APIARY_INSTANTIATE_AS("_accelerators_z", std::complex<double>)
// clang-format on
std::vector<std::shared_ptr<Accelerator<T>>> accelerators(Graph const &graph);

/// An accelerator of element type @p dtype with one pair per weight and no tensors of its own, for a node to step.
/// @versionadded{2.0.0}
[[nodiscard]] EINSUMS_EXPORT AnyAccelerator make_accelerator(packed_gemm::ScalarType dtype, AcceleratorMethod method,
                                                             AcceleratorOptions const &options, std::vector<double> const &weights);

// Compiled once, in the library, for the element types a graph takes.
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT AcceleratorOperands<float>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT AcceleratorOperands<double>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT AcceleratorOperands<std::complex<float>>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT AcceleratorOperands<std::complex<double>>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT Accelerator<float>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT Accelerator<double>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT Accelerator<std::complex<float>>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT Accelerator<std::complex<double>>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT DiisAccelerator<float>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT DiisAccelerator<double>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT DiisAccelerator<std::complex<float>>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT DiisAccelerator<std::complex<double>>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT CropAccelerator<float>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT CropAccelerator<double>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT CropAccelerator<std::complex<float>>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT CropAccelerator<std::complex<double>>;

EINSUMS_NAMESPACE_END(compute_graph)
