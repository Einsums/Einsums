//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/BLAS.hpp>
#include <Einsums/ComputeGraphTypes/Ids.hpp>
#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Config/ExportDefinitions.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Python/Annotations.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

/// @brief Which snapshot a full history lets go to make room for the newest.
/// @versionadded{2.0.0}
enum class APIARY_EXPOSE APIARY_MODULE("graph") DiisEviction : std::uint8_t{
    /// The one that has been held longest.
    Oldest,
    /// The one with the largest error norm, and the oldest of those that tie.
    LargestError,
};

/// How a @ref DiisAccelerator runs. The defaults are plain Pulay DIIS.
/// @versionadded{2.0.0}
struct DiisOptions {
    /// The most snapshots to hold. A history of 1 has nothing to extrapolate between, so it needs a nonzero @ref beta to do anything.
    int k{8};
    /// The conditioning guard's threshold, at least 0 and below 1; 0 turns the guard off.
    double rcond{0.0};
    /// The first step that extrapolates, counting from 0 and at least 1. The steps before it only collect snapshots.
    int start{1};
    /// Which snapshot a full history lets go.
    DiisEviction evict{DiisEviction::Oldest};
    /// Start the history over when the newest error norm is more than this many times the smallest since it was last started. Above 1; 0
    /// never does.
    double restart{0.0};
    /// How much of the extrapolated error to add to the extrapolated amplitudes. The amplitudes already hold their step, so 0 takes the
    /// whole step, -1 takes none of it, and alpha - 1 damps it by alpha.
    double beta{0.0};
};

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
 * @brief Pulay DIIS extrapolation over a set of (amplitude, step) tensor pairs.
 *
 * Accelerates the ``t <- t + step`` update a fixed-point iteration performs by keeping a short history of (amplitude, step) snapshots
 * and replacing the amplitudes with the least-squares extrapolant. The error vector is the update step itself, the standard
 * coupled-cluster choice, so an iteration whose step the body computes anyway gets DIIS for the cost of a K-sized host-side solve.
 *
 * One @ref step call does the whole update: the snapshot copies, the one new row of the B matrix, the normalized bordered solve, and the
 * extrapolation. The amplitudes update IN PLACE, so pointers a graph captured stay valid; the B entries are conjugated inner products,
 * so complex dtypes are exact and the coefficients are real; and the (K+1)-sized system solves with ``gesv``.
 *
 * @par Why the interior is BLAS and memcpy rather than tensor operations
 * A DLPNO-(T) step is near ten thousand operations on operands of a few thousand elements, where the eager layer's per-call overhead
 * (profiling, shape checks, dispatch) costs more than the arithmetic. So contiguous operands go straight to the same BLAS calls the eager
 * layer would reach (@c scal + @c axpy, @c dot / @c dotc), keeping results bitwise identical; a strided view keeps the eager path.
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
 * @par Operand binding
 * @ref add_pair binds to the storage the operand holds AT THAT MOMENT, the way a view does. Rebinding or resizing an amplitude or a step
 * tensor afterwards leaves the accelerator reading the old buffer; the caller must add pairs whose storage outlives the accelerator.
 * Adding a pair once a history exists is rejected, because the existing snapshots are shaped for the old pair list.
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
APIARY_INSTANTIATE_AS("DiisAcceleratorF", DiisAccelerator<float>)
APIARY_INSTANTIATE_AS("DiisAcceleratorD", DiisAccelerator<double>)
APIARY_INSTANTIATE_AS("DiisAcceleratorC", DiisAccelerator<std::complex<float>>)
APIARY_INSTANTIATE_AS("DiisAcceleratorZ", DiisAccelerator<std::complex<double>>)
    DiisAccelerator {
    // clang-format on
  public:
    /// Throws @c std::invalid_argument for an option outside the range @ref DiisOptions gives it.
    explicit DiisAccelerator(DiisOptions const &options);

    /// The options one by one; @ref DiisOptions says what each means.
    APIARY_EXPOSE explicit DiisAccelerator(int k = 8, double rcond = 0.0, int start = 1, DiisEviction evict = DiisEviction::Oldest,
                                           double restart = 0.0, double beta = 0.0)
        : DiisAccelerator(DiisOptions{.k = k, .rcond = rcond, .start = start, .evict = evict, .restart = restart, .beta = beta}) {}

    DiisAccelerator(DiisAccelerator const &)            = delete;
    DiisAccelerator &operator=(DiisAccelerator const &) = delete;

    /**
     * @brief Register one ``(amplitude, step)`` pair.
     *
     * @param amplitude The tensor the iteration updates, written in place by @ref step.
     * @param step      The update the body computed, which is also the error vector.
     * @param amp_id    Capture-time registrar returning the amplitude's TensorId, for @ref diis_step to order its node on.
     * @param step_id   Capture-time registrar for the step tensor's TensorId.
     * @param weight    How much the pair's error counts, finite and at least 0. Zero carries the pair.
     */
    void add_pair(RuntimeTensorView<T> amplitude, RuntimeTensorView<T> step, std::function<TensorId()> amp_id,
                  std::function<TensorId()> step_id, double weight = 1.0);

    /// Push the current (amplitudes, steps) onto the history and extrapolate the amplitudes in place.
    APIARY_EXPOSE void step();

    /// Snapshots currently held, which ramps to @ref max_history and can drop on a singular subspace or a restart.
    APIARY_EXPOSE APIARY_GETTER("history_size") [[nodiscard]] size_t history_size() const { return _history.size(); }

    /// The history depth the accelerator was constructed with.
    APIARY_EXPOSE APIARY_GETTER("max_history") [[nodiscard]] size_t max_history() const { return static_cast<size_t>(_options.k); }

    /// The conditioning guard's threshold; zero when the guard is off.
    APIARY_EXPOSE APIARY_GETTER("rcond") [[nodiscard]] double rcond() const { return _options.rcond; }

    /// How the accelerator was asked to run.
    [[nodiscard]] DiisOptions const &options() const { return _options; }

    /// What the last step did: its coefficients, its error norm, how well conditioned the history was, and what was dropped.
    APIARY_EXPOSE APIARY_GETTER("diagnostics") [[nodiscard]] AcceleratorDiagnostics diagnostics() const { return _diagnostics; }

    /// The number of registered ``(amplitude, step)`` pairs.
    APIARY_EXPOSE APIARY_GETTER("num_pairs") [[nodiscard]] size_t num_pairs() const { return _amplitudes.size(); }

    /// Whether a step reads the step tensor of the pair registered as number @p pair. It does not for a carried pair, unless it mixes.
    [[nodiscard]] bool reads_step(size_t pair) const { return _weights[pair] > 0.0 || _options.beta != 0.0; }

    /// Forget every snapshot, keeping the registered pairs. The next step is the first again, for @ref DiisOptions::start too.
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

  private:
    /// What the hot path needs to reach a registered operand without asking the tensor layer again.
    ///
    /// @c flat means the whole tensor is one unit-stride run, which is what lets a BLAS call or a @c memcpy stand in for a tensor
    /// operation; a strided view is not flat and keeps the eager path, for which the parallel view vectors hold the tensor object. This
    /// is deliberately trivial: it is copied whenever its vector grows, and a tensor view inside it would make that copy a throwing one.
    /// @c data points into the operand's STORAGE, so it survives the view vectors reallocating.
    struct Operand {
        T     *data{nullptr};
        size_t size{0};
        bool   flat{false};
    };

    /// One history entry: a copy of every pair's amplitude and step, plus the identity the B cache keys on. The step is null for a pair
    /// whose step is not read; see @ref reads_step.
    struct Snapshot {
        std::vector<std::unique_ptr<RuntimeTensor<T>>> t;
        std::vector<std::unique_ptr<RuntimeTensor<T>>> e;
        uint64_t                                       id{0};
    };

    /// Whether the raw-pointer paths may be used at all for this element type.
    static constexpr bool kRawPathAvailable = blas::IsBlasableV<T>;

    static Operand bind_operand(RuntimeTensorView<T> &view);

    /// ``dst := src``. The eager form was ``axpby(1, src, 0, dst)``, which lowers to a zero fill and an ``axpy`` by one.
    static void copy_operand(Operand const &src, RuntimeTensorView<T> const &src_view, RuntimeTensor<T> &dst);

    /// ``conj(a) . b`` over two snapshot buffers, which are always contiguous because this object allocated them.
    static T snapshot_dot(RuntimeTensor<T> const &a, RuntimeTensor<T> const &b);

    /// Copy the live (amplitudes, steps) into a new history entry, evicting and RECYCLING one when the history is full.
    void snapshot();

    /// The history index a full history lets go.
    [[nodiscard]] size_t eviction_index();

    /// Keep only the newest snapshot when the error has grown past the restart factor.
    void restart_if_growing();

    [[nodiscard]] bool is_live(uint64_t id) const;

    /// ``B[p,q] = sum over components of weight * Re<e_p, e_q>``, from the cache where it can be.
    double inner_product(size_t p, size_t q);

    /// Solve the bordered least-squares system and write the extrapolant over the amplitudes.
    void extrapolate();

    /// Add ``beta`` times the extrapolated error to the amplitudes, with the coefficients the step just used.
    void mix();

    DiisOptions            _options;
    AcceleratorDiagnostics _diagnostics;

    /// Steps since construction or the last @ref reset; a restart does not count as one.
    size_t _steps_taken{0};
    /// The smallest error norm since the history was last started, which need not belong to a snapshot still held.
    double _smallest_error{std::numeric_limits<double>::infinity()};

    std::vector<RuntimeTensorView<T>>      _amplitude_views;
    std::vector<RuntimeTensorView<T>>      _step_views;
    std::vector<Operand>                   _amplitudes;
    std::vector<Operand>                   _steps;
    std::vector<double>                    _weights;
    std::vector<std::function<TensorId()>> _amplitude_ids;
    std::vector<std::function<TensorId()>> _step_ids;

    std::vector<Snapshot> _history;
    uint64_t              _next_id{0};

    /// Inner products of live snapshots, keyed by the pair of snapshot identities. Rebuilding these from scratch every step was measured
    /// as most of the accelerator's cost; a step adds one snapshot, so only its row is new.
    std::map<std::pair<uint64_t, uint64_t>, double> _dot_cache;
};

// Compiled once, in the library, for the element types a graph takes.
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT DiisAccelerator<float>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT DiisAccelerator<double>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT DiisAccelerator<std::complex<float>>;
extern template class EINSUMS_EXTERN_TEMPLATE_EXPORT DiisAccelerator<std::complex<double>>;

EINSUMS_NAMESPACE_END(compute_graph)
