//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/BLAS.hpp>
#include <Einsums/BLAS/ThreadControl.hpp>
#include <Einsums/ComputeGraph/Accelerator.hpp>
#include <Einsums/ComputeGraph/Detail/ScalarDispatch.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/HistoryStore.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Profile.hpp>
#include <Einsums/StringUtil/MemoryString.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

namespace {
template <typename T>
double real_part(T const &v) {
    if constexpr (IsComplexV<T>) {
        return static_cast<double>(v.real());
    } else {
        return static_cast<double>(v);
    }
}

template <typename Tensor>
std::vector<size_t> dims_of(Tensor const &t) {
    std::vector<size_t> dims(t.rank());
    for (size_t d = 0; d < dims.size(); d++) {
        dims[d] = t.dim(static_cast<int>(d));
    }
    return dims;
}

/// Whether @p view lays its elements out as the snapshot tensor @p stored does, so that the two walk in step as flat arrays. A unit
/// increment is not enough: a transposed view has one too.
template <typename T>
bool same_layout(RuntimeTensorView<T> const &view, RuntimeTensor<T> const &stored) {
    for (size_t d = 0; d < stored.rank(); d++) {
        auto const axis = static_cast<int>(d);
        if (stored.dim(axis) > 1 && view.stride(axis) != stored.stride(axis)) {
            return false;
        }
    }
    return true;
}

/// The entry of @p list with @p key, or null. The list is in key order, and @p hint is where the entry is when no tile is missing.
template <typename List, typename Key>
auto *find_key(List &list, Key const &key, size_t hint) {
    if (hint < list.size() && list[hint].key == key) {
        return &list[hint];
    }
    auto const at = std::ranges::lower_bound(list, key, {}, [](auto const &entry) -> Key const & { return entry.key; });
    return at != list.end() && at->key == key ? &*at : nullptr;
}

void check_weight(double weight) {
    if (!(weight >= 0.0 && std::isfinite(weight))) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "an accelerator pair's weight must be finite and at least 0, got {}", weight);
    }
}

/// ``y := alpha * x``, one rounding per element, which is what ``axpby(alpha, x, 0, y)`` produced.
template <typename T>
void assign_scaled(T alpha, T const *x, T *y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        y[i] = alpha * x[i];
    }
}

/// The reciprocal condition number, in the 1-norm, of a small symmetric matrix; 0 when it is singular. The matrix is at most as wide as
/// the history, so the inverse is formed outright and the number is exact up to rounding, not an estimate.
double reciprocal_condition(std::vector<double> a, size_t n) {
    auto one_norm = [n](std::vector<double> const &m) {
        double worst = 0.0;
        for (size_t col = 0; col < n; col++) {
            double sum = 0.0;
            for (size_t row = 0; row < n; row++) {
                sum += std::abs(m[col * n + row]);
            }
            worst = std::max(worst, sum);
        }
        return worst;
    };

    double const             norm  = one_norm(a);
    auto const               order = static_cast<blas::int_t>(n);
    std::vector<blas::int_t> pivots(n);
    if (blas::getrf(order, order, a.data(), order, pivots.data()) != 0 || blas::getri(order, a.data(), order, pivots.data()) != 0) {
        return 0.0;
    }
    double const rcond = 1.0 / (norm * one_norm(a));
    return std::isfinite(rcond) ? rcond : 0.0;
}

/// The conditioning of the differences ``e_i - e_newest``, each scaled to unit length, from the inner products ``gram(p, q)`` of @p m
/// error vectors. The extrapolant is the newest vector plus a combination of these differences, so they alone fix the coefficients.
template <typename Gram>
double difference_rcond(Gram const &gram, size_t m) {
    size_t const        last = m - 1;
    std::vector<double> d(last * last);
    for (size_t i = 0; i < last; i++) {
        for (size_t j = 0; j < last; j++) {
            d[i * last + j] = gram(i, j) - gram(i, last) - gram(last, j) + gram(last, last);
        }
    }
    std::vector<double> length(last);
    for (size_t i = 0; i < last; i++) {
        double const squared = d[i * last + i];
        // Two equal vectors, whose difference may round to either side of zero.
        if (!(squared > 0.0)) {
            return 0.0;
        }
        length[i] = std::sqrt(squared);
    }
    for (size_t i = 0; i < last; i++) {
        for (size_t j = 0; j < last; j++) {
            d[i * last + j] /= length[i] * length[j];
        }
    }
    return reciprocal_condition(std::move(d), last);
}
} // namespace

std::size_t detail::history_buffer_elements(AcceleratorOptions const &options, std::size_t element_size, std::size_t largest) {
    std::size_t const parts = static_cast<std::size_t>(options.k) + 1;
    return std::min(options.buffer_bytes / (parts * element_size) / history_chunk * history_chunk, largest);
}

namespace detail {

/// Call ``f(pointer, stride, at, length)`` for each run along the first axis of the elements ``[first, first + count)`` of @p view, taken
/// in column-major order, with @c at the run's place among them.
template <typename T, typename F>
void for_runs(RuntimeTensorView<T> const &view, size_t first, size_t count, F const &f) {
    size_t const        rank = view.rank();
    std::vector<size_t> at(rank);
    size_t              rest = first;
    for (size_t d = 0; d < rank; d++) {
        at[d] = rest % view.dim(static_cast<int>(d));
        rest /= view.dim(static_cast<int>(d));
    }
    size_t done = 0;
    while (done < count) {
        size_t offset = 0;
        for (size_t d = 0; d < rank; d++) {
            offset += at[d] * view.stride(static_cast<int>(d));
        }
        size_t const length = rank == 0 ? 1 : std::min(view.dim(0) - at[0], count - done);
        f(const_cast<T *>(view.data()) + offset, rank == 0 ? size_t{1} : static_cast<size_t>(view.stride(0)), done, length);
        done += length;
        if (rank != 0) {
            at[0] += length;
        }
        for (size_t d = 0; d + 1 < rank && at[d] == view.dim(static_cast<int>(d)); d++) {
            at[d] = 0;
            at[d + 1]++;
        }
    }
}

/// Whether @p view is one run of memory in column-major order.
template <typename T>
bool is_packed(RuntimeTensorView<T> const &view) {
    size_t stride = 1;
    for (size_t d = 0; d < view.rank(); d++) {
        auto const axis = static_cast<int>(d);
        if (view.dim(axis) > 1 && static_cast<size_t>(view.stride(axis)) != stride) {
            return false;
        }
        stride *= view.dim(axis);
    }
    return true;
}

/// Call ``f(at, length)`` for each fixed-length piece of @p count elements. Every sum and every BLAS call is over one of these.
template <typename F>
void for_chunks(size_t count, F const &f) {
    for (size_t at = 0; at < count; at += history_chunk) {
        f(at, std::min(history_chunk, count - at));
    }
}

/// ``sums[s] += conj(x[s]) . y``.
template <typename T>
void add_dots(std::vector<T *> const &x, T const *y, size_t count, std::vector<T> &sums) {
    for_chunks(count, [&](size_t at, size_t length) {
        auto const n = static_cast<blas::int_t>(length);
        for (size_t s = 0; s < x.size(); s++) {
            if constexpr (IsComplexV<T>) {
                sums[s] += blas::dotc(n, x[s] + at, 1, y + at, 1);
            } else {
                sums[s] += blas::dot(n, x[s] + at, 1, y + at, 1);
            }
        }
    });
}

/// ``out = sum over s of coeff[s] * x[s]``.
template <typename T>
void combine(std::vector<double> const &coeff, std::vector<T *> const &x, size_t count, T *out) {
    for_chunks(count, [&](size_t at, size_t length) {
        assign_scaled(static_cast<T>(coeff[0]), x[0] + at, out + at, length);
        for (size_t s = 1; s < x.size(); s++) {
            blas::axpy(static_cast<blas::int_t>(length), static_cast<T>(coeff[s]), x[s] + at, 1, out + at, 1);
        }
    });
}

/// Add ``alpha * x`` to the elements ``[first, first + count)`` of @p view.
template <typename T>
void add_scaled(T alpha, T const *x, RuntimeTensorView<T> &view, size_t first, size_t count) {
    if (is_packed(view)) {
        for_chunks(count, [&](size_t at, size_t length) {
            blas::axpy(static_cast<blas::int_t>(length), alpha, x + at, 1, view.data() + first + at, 1);
        });
        return;
    }
    for_runs(view, first, count, [&](T *live, size_t stride, size_t at, size_t length) {
        for (size_t i = 0; i < length; i++) {
            live[i * stride] += alpha * x[at + i];
        }
    });
}

/// The file of a history on disk and the buffer it goes through. The store's vectors are the amplitudes and then the steps that are read,
/// each as its elements in column-major order.
template <typename T>
struct DiskHistory {
    using Component = typename AcceleratorOperands<T>::Component;

    std::vector<std::vector<size_t>> dims; ///< Of every vector.
    size_t                           stored_elements{0};
    size_t                           width{0}; ///< The elements of one part of the buffer.
    RuntimeTensor<T>                 buffer;   ///< Parts for the snapshots, the newest gathered into the last of these, and for a result.
    std::unique_ptr<HistoryStore>    store;

    DiskHistory(AcceleratorOptions const &options, AcceleratorOperands<T> &operands) {
        std::vector<size_t> lengths;
        for (auto const *part : {&operands.amplitudes(), &operands.steps()}) {
            for (Component const &component : *part) {
                if (!component.key.tile.empty()) {
                    EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                            "Accelerator::step: a history on disk takes dense tensors, not tiled ones");
                }
                dims.push_back(dims_of(component.view));
                lengths.push_back(component.view.size());
            }
        }
        auto const slots = static_cast<size_t>(options.k);
        for (size_t const length : lengths) {
            stored_elements += slots * length;
        }
        width  = history_buffer_elements(options, sizeof(T), std::ranges::max(lengths));
        buffer = RuntimeTensor<T>("accelerator buffer", std::vector<size_t>{width, slots + 1});
        store  = open_history_store(packed_gemm::get_scalar_type<T>(), slots, lengths);
    }

    [[nodiscard]] T *part(size_t index) { return buffer.data() + index * width; }

    /// Throw if a tensor is not of the shape the file was made for.
    void check_shapes(AcceleratorOperands<T> &operands) const {
        size_t v = 0;
        for (auto const *part : {&operands.amplitudes(), &operands.steps()}) {
            for (Component const &component : *part) {
                if (v >= dims.size() || !component.key.tile.empty() || dims[v++] != dims_of(component.view)) {
                    EINSUMS_THROW_EXCEPTION(std::logic_error,
                                            "Accelerator::step: a tensor of pair {} has changed shape since the history was started; "
                                            "reset the accelerator first",
                                            component.key.pair);
                }
            }
        }
    }

    /// The elements ``[first, first + count)`` of @p view as one run of memory: its own if it is packed, or a copy in @p into.
    static T *gather(RuntimeTensorView<T> const &view, size_t first, size_t count, T *into) {
        if (is_packed(view)) {
            return const_cast<T *>(view.data()) + first;
        }
        for_runs(view, first, count, [&](T const *live, size_t stride, size_t at, size_t length) {
            for (size_t i = 0; i < length; i++) {
                into[at + i] = live[i * stride];
            }
        });
        return into;
    }

    /// Call ``f(first, count, parts)`` for one bufferful after another of vector @p vector, with a part from each slot of @p older and
    /// then the live one, @p newest.
    template <typename F>
    void sweep(size_t vector, RuntimeTensorView<T> const &newest, std::vector<size_t> const &older, F const &f) {
        std::vector<T *> parts(older.size() + 1);
        for (size_t first = 0; first < newest.size(); first += width) {
            size_t const count = std::min(width, newest.size() - first);
            for (size_t s = 0; s < older.size(); s++) {
                parts[s] = part(s);
                store->read(older[s], vector, first, count, parts[s]);
            }
            parts.back() = gather(newest, first, count, part(older.size()));
            f(first, count, parts);
        }
    }

    /// Write a live tensor to vector @p vector of @p slot.
    void store_live(size_t slot, size_t vector, RuntimeTensorView<T> const &live) {
        sweep(vector, live, {},
              [&](size_t first, size_t count, std::vector<T *> const &parts) { store->write(slot, vector, first, count, parts.front()); });
    }
};

} // namespace detail

template <typename T>
Accelerator<T>::Accelerator(AcceleratorOptions const &options) : _options{options} {
    // Written so that a NaN fails each of them.
    if (options.k < 1 || (options.k == 1 && options.beta == 0.0)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "an accelerator needs a history of at least 2, or of 1 with a nonzero beta for plain damping, got k={}",
                                options.k);
    }
    if (!(options.rcond >= 0.0 && options.rcond < 1.0)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "the accelerator's conditioning threshold must be in [0, 1), got rcond={}",
                                options.rcond);
    }
    if (options.start < 1) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "an accelerator can extrapolate from step 1 at the earliest, got start={}",
                                options.start);
    }
    if (options.restart != 0.0 && !(options.restart > 1.0 && std::isfinite(options.restart))) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "the accelerator's restart factor must be finite and above 1, or 0 for never, got restart={}",
                                options.restart);
    }
    if (!std::isfinite(options.beta)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "the accelerator's mixing parameter must be finite, got beta={}", options.beta);
    }
    if (std::size_t const least = (max_history() + 1) * detail::history_chunk * sizeof(T);
        options.history == AcceleratorHistory::Disk && options.buffer_bytes < least) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "a history on disk with k={} is read through a buffer of at least {} bytes for this element type, got {}",
                                options.k, least, options.buffer_bytes);
    }
}

template <typename T>
Accelerator<T>::~Accelerator() = default;

template <typename T>
void Accelerator<T>::reset() {
    _history.clear();
    _dot_cache.clear();
    _disk.reset();
    _diagnostics    = {};
    _steps_taken    = 0;
    _smallest_error = std::numeric_limits<double>::infinity();
}

template <typename T>
Accelerator<T>::Accelerator(AcceleratorOptions const &options, std::vector<double> weights) : Accelerator(options) {
    std::ranges::for_each(weights, check_weight);
    _weights = std::move(weights);
}

template <typename T>
void AcceleratorOperands<T>::add_pair(RuntimeTensorView<T> amplitude, std::optional<RuntimeTensorView<T>> step) {
    _amplitudes.push_back(Component{.key = {.pair = _num_pairs, .tile = {}}, .view = std::move(amplitude)});
    if (step.has_value()) {
        _steps.push_back(Component{.key = {.pair = _num_pairs, .tile = {}}, .view = std::move(*step)});
    }
    _num_pairs++;
}

template <typename T>
void AcceleratorOperands<T>::add_pair(TiledRuntimeTensor<T> &amplitude, TiledRuntimeTensor<T> *step) {
    auto const add = [pair = _num_pairs](TiledRuntimeTensor<T> &tensor, std::vector<Component> &out) {
        tensor.materialize();
        // The tiles are hashed, and the order the B entries are summed in must not depend on that.
        std::vector<std::vector<int>> coordinates;
        for (auto const &[coordinate, tile] : tensor.tiles()) {
            coordinates.push_back(coordinate);
        }
        std::ranges::sort(coordinates);
        for (auto &coordinate : coordinates) {
            RuntimeTensorView<T> view(tensor.tile(coordinate));
            out.push_back(Component{.key = {.pair = pair, .tile = std::move(coordinate)}, .view = std::move(view)});
        }
    };
    add(amplitude, _amplitudes);
    if (step != nullptr) {
        add(*step, _steps);
    }
    _num_pairs++;
}

template <typename T>
void Accelerator<T>::register_pair(std::function<TensorId()> amp_id, std::function<TensorId()> step_id, double weight) {
    check_weight(weight);
    if (!_history.empty()) {
        EINSUMS_THROW_EXCEPTION(std::logic_error,
                                "Accelerator::add_pair: the history already holds {} snapshots shaped for the "
                                "current pair list; add every pair before the first step",
                                _history.size());
    }
    if (_registered.size() != _weights.size()) {
        EINSUMS_THROW_EXCEPTION(std::logic_error, "Accelerator::add_pair: this accelerator finds its pairs through a graph's node");
    }
    _amplitude_ids.push_back(std::move(amp_id));
    _step_ids.push_back(std::move(step_id));
    _weights.push_back(weight);
    _operands.reset();
}

template <typename T>
void Accelerator<T>::add_pair(RuntimeTensorView<T> amplitude, RuntimeTensorView<T> step, std::function<TensorId()> amp_id,
                              std::function<TensorId()> step_id, double weight) {
    register_pair(std::move(amp_id), std::move(step_id), weight);
    Registered pair;
    pair.amplitude.emplace(std::move(amplitude));
    pair.step.emplace(std::move(step));
    _registered.push_back(std::move(pair));
}

template <typename T>
void Accelerator<T>::add_pair(TiledRuntimeTensor<T> *amplitude, TiledRuntimeTensor<T> *step, std::function<TensorId()> amp_id,
                              std::function<TensorId()> step_id, double weight) {
    if (_options.history == AcceleratorHistory::Disk) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Accelerator::add_pair: a history on disk takes dense tensors, not tiled ones");
    }
    register_pair(std::move(amp_id), std::move(step_id), weight);
    Registered pair;
    pair.tiled_amplitude = amplitude;
    pair.tiled_step      = step;
    _registered.push_back(std::move(pair));
    _has_tiled = true;
}

template <typename T>
void Accelerator<T>::step() {
    if (_weights.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Accelerator::step: no (amplitude, step) pairs were registered");
    }
    if (_registered.size() != _weights.size()) {
        EINSUMS_THROW_EXCEPTION(std::logic_error,
                                "Accelerator::step: this accelerator belongs to a graph's node, which finds its tensors through the "
                                "graph; execute the graph to step it");
    }
    if (!_operands.has_value() || _has_tiled) {
        _operands.emplace();
        for (size_t c = 0; c < _registered.size(); c++) {
            Registered &pair = _registered[c];
            if (pair.tiled_amplitude != nullptr) {
                _operands->add_pair(*pair.tiled_amplitude, reads_step(c) ? pair.tiled_step : nullptr);
            } else {
                _operands->add_pair(*pair.amplitude, reads_step(c) ? pair.step : std::nullopt);
            }
        }
    }
    step_over(*_operands);
}

template <typename T>
void Accelerator<T>::check_operands(AcceleratorOperands<T> &operands) const {
    if (operands.num_pairs() != _weights.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Accelerator::step: got {} pairs and has {} registered", operands.num_pairs(),
                                _weights.size());
    }
    if (std::ranges::none_of(_weights, [](double weight) { return weight > 0.0; })) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Accelerator::step: every pair is carried, so there is no error to minimize");
    }
    if (_disk != nullptr) {
        _disk->check_shapes(operands);
    } else if (!_history.empty()) {
        auto const same_shapes = [](std::vector<Component> const &live, std::vector<Stored> const &stored) {
            for (size_t i = 0; i < live.size(); i++) {
                auto const *old = find_key(stored, live[i].key, i);
                if (old != nullptr && dims_of(live[i].view) != dims_of(*old->data)) {
                    EINSUMS_THROW_EXCEPTION(std::logic_error,
                                            "Accelerator::step: a tensor of pair {} has changed shape since the history was started; "
                                            "reset the accelerator first",
                                            live[i].key.pair);
                }
            }
        };
        same_shapes(operands.amplitudes(), _history.back().t);
        same_shapes(operands.steps(), _history.back().e);
    }
    if (_options.beta != 0.0) {
        auto const &steps = operands.steps();
        for (size_t i = 0; i < steps.size(); i++) {
            auto const *amplitude = find_key(operands.amplitudes(), steps[i].key, i);
            if (amplitude == nullptr || dims_of(amplitude->view) != dims_of(steps[i].view)) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                        "Accelerator::step: beta adds the step of pair {} to its amplitude, and the two differ in shape "
                                        "or the step has a tile the amplitude lacks",
                                        steps[i].key.pair);
            }
        }
    }
}

template <typename T>
void Accelerator<T>::step_over(AcceleratorOperands<T> &operands) {
    WAGGLE_ZONE("Accelerator::step");
    check_operands(operands);
    if (_options.history == AcceleratorHistory::Memory) {
        take_step(operands);
        return;
    }
    if (_disk == nullptr) {
        _disk = std::make_unique<detail::DiskHistory<T>>(_options, operands);
    }
    try {
        take_step(operands);
    } catch (...) {
        // The snapshot the step was writing may be half of one.
        reset();
        throw;
    }
}

template <typename T>
void Accelerator<T>::take_step(AcceleratorOperands<T> &operands) {
    // Small BLAS-1 calls lose to a per-call thread team (measured 8x at (T) scale), and serial also fixes the reduction order of the
    // B entries, so the coefficients do not depend on the thread count.
    blas::SerialVendorScope const serial;
    _diagnostics         = {};
    _diagnostics.evicted = _history.size() >= max_history();
    if (_disk != nullptr) {
        snapshot_on_disk(operands);
    } else {
        snapshot(operands);
    }
    // The entry is cached, so the B assembly reads it back instead of computing it twice.
    _diagnostics.error_norm = std::sqrt(inner_product(_history.size() - 1, _history.size() - 1));
    // What holds if nothing below extrapolates: the newest snapshot stands as it is.
    _diagnostics.coefficients = {1.0};
    restart_if_growing();
    bool const extrapolated = _steps_taken >= static_cast<size_t>(_options.start) && solve();
    if (_disk != nullptr) {
        finish_on_disk(operands, extrapolated);
    } else {
        if (extrapolated) {
            extrapolate(operands);
        }
        // Mixing reads the snapshots the coefficients belong to, so it comes before the newest may be overwritten.
        if (_options.beta != 0.0) {
            mix(operands);
        }
        if (extrapolated && keeps_extrapolant()) {
            keep_extrapolant();
        }
    }
    _steps_taken++;
    _diagnostics.history_size = _history.size();
}

template <typename T>
size_t Accelerator<T>::history_bytes() const {
    if (_disk != nullptr) {
        return _disk->buffer.size() * sizeof(T);
    }
    size_t elements = 0;
    for (Snapshot const &snapshot : _history) {
        for (auto const *part : {&snapshot.t, &snapshot.e}) {
            for (Stored const &entry : *part) {
                elements += entry.data->size();
            }
        }
    }
    return elements * sizeof(T);
}

template <typename T>
size_t Accelerator<T>::history_disk_bytes() const {
    return _disk != nullptr ? _disk->stored_elements * sizeof(T) : 0;
}

template <typename T>
size_t Accelerator<T>::eviction_index() {
    if (_options.evict == AcceleratorEviction::Oldest) {
        return 0;
    }
    size_t worst = 0;
    for (size_t s = 1; s < _history.size(); s++) {
        if (inner_product(s, s) > inner_product(worst, worst)) {
            worst = s;
        }
    }
    return worst;
}

template <typename T>
void Accelerator<T>::restart_if_growing() {
    if (_options.restart == 0.0) {
        return;
    }
    if (_diagnostics.error_norm > _options.restart * _smallest_error) {
        _history.erase(_history.begin(), _history.end() - 1);
        _smallest_error        = _diagnostics.error_norm;
        _diagnostics.restarted = true;
    } else {
        _smallest_error = std::min(_smallest_error, _diagnostics.error_norm);
    }
}

template <typename T>
T Accelerator<T>::snapshot_dot(RuntimeTensor<T> const &a, RuntimeTensor<T> const &b) {
    auto const n = static_cast<blas::int_t>(a.size());
    if constexpr (IsComplexV<T>) {
        return blas::dotc(n, a.data(), 1, b.data(), 1);
    } else {
        return blas::dot(n, a.data(), 1, b.data(), 1);
    }
}

template <typename T>
typename Accelerator<T>::Snapshot Accelerator<T>::make_room() {
    Snapshot gone;
    if (_history.size() >= max_history()) {
        auto const victim = _history.begin() + static_cast<std::ptrdiff_t>(eviction_index());
        gone              = std::move(*victim);
        _history.erase(victim);
    }
    return gone;
}

template <typename T>
void Accelerator<T>::snapshot(AcceleratorOperands<T> &operands) {
    // A full history hands its evicted tensors to the new snapshot instead of allocating: the copy below overwrites every element,
    // so a fresh allocation would pay for a zero fill nothing reads.
    Snapshot recycled = make_room();

    auto const copy = [](std::vector<Component> const &live, std::vector<Stored> &spare, char const *name) {
        std::vector<Stored> out;
        out.reserve(live.size());
        for (size_t i = 0; i < live.size(); i++) {
            auto const &[key, view] = live[i];
            auto  *old              = find_key(spare, key, i);
            Stored entry{.key  = key,
                         .data = old != nullptr ? std::move(old->data) : std::make_unique<RuntimeTensor<T>>(name, dims_of(view))};
            if (same_layout(view, *entry.data)) {
                std::copy_n(view.data(), view.size(), entry.data->data());
            } else {
                linear_algebra::axpby(static_cast<T>(1.0), view, static_cast<T>(0.0), entry.data.get());
            }
            out.push_back(std::move(entry));
        }
        return out;
    };
    Snapshot snap;
    snap.t  = copy(operands.amplitudes(), recycled.t, "accelerator amplitude");
    snap.e  = copy(operands.steps(), recycled.e, "accelerator step");
    snap.id = _next_id++;
    _history.push_back(std::move(snap));
    prune_dot_cache();
}

template <typename T>
void Accelerator<T>::prune_dot_cache() {
    for (auto it = _dot_cache.begin(); it != _dot_cache.end();) {
        if (!is_live(it->first.first) || !is_live(it->first.second)) {
            it = _dot_cache.erase(it);
        } else {
            ++it;
        }
    }
}

template <typename T>
bool Accelerator<T>::is_live(uint64_t id) const {
    for (auto const &snap : _history) {
        if (snap.id == id) {
            return true;
        }
    }
    return false;
}

template <typename T>
double Accelerator<T>::inner_product(size_t p, size_t q) {
    auto key = std::make_pair(_history[p].id, _history[q].id);
    if (auto it = _dot_cache.find(key); it != _dot_cache.end()) {
        return it->second;
    }
    double v = 0.0;
    for (size_t i = 0; i < _history[p].e.size(); i++) {
        Stored const &left   = _history[p].e[i];
        double const  weight = _weights[left.key.pair];
        if (weight > 0.0) {
            if (auto const *right = find_key(_history[q].e, left.key, i); right != nullptr) {
                v += weight * real_part(snapshot_dot(*left.data, *right->data));
            }
        }
    }
    _dot_cache.emplace(key, v);
    return v;
}

template <typename T>
bool Accelerator<T>::solve() {
    while (_history.size() >= 2) {
        size_t const m = _history.size();

        // The augmented matrix is symmetric all the way through the border, so the fill is layout-agnostic: element (p,q) and (q,p)
        // get the same value whichever of the two the storage order names first.
        RuntimeTensor<double> B("accelerator B", std::vector<size_t>{m + 1, m + 1});
        double               *b_data = B.data();
        auto                  at     = [&](size_t p, size_t q) -> double                      &{ return b_data[p * (m + 1) + q]; };

        double scale = 0.0;
        for (size_t p = 0; p < m; p++) {
            for (size_t q = p; q < m; q++) {
                double const v = inner_product(p, q);
                at(p, q) = at(q, p) = v;
                scale               = std::max(scale, std::abs(v));
            }
        }
        if (scale > 0.0) {
            for (size_t p = 0; p < m; p++) {
                for (size_t q = 0; q < m; q++) {
                    at(p, q) /= scale;
                }
            }
        }

        double const rcond = difference_rcond(at, m);
        if (rcond < _options.rcond) {
            _history.erase(_history.begin());
            _diagnostics.dropped_ill_conditioned++;
            continue;
        }

        for (size_t p = 0; p < m; p++) {
            at(p, m) = at(m, p) = -1.0;
        }
        at(m, m) = 0.0;

        RuntimeTensor<double> rhs("accelerator rhs", std::vector<size_t>{m + 1});
        rhs.zero();
        rhs.data()[m] = -1.0;

        try {
            std::ignore = linear_algebra::gesv(&B, &rhs);
        } catch (std::runtime_error const &) {
            // Singular subspace: forget the oldest pair and retry on what is left.
            _history.erase(_history.begin());
            _diagnostics.dropped_singular++;
            continue;
        }

        double const *coeff       = rhs.data();
        _diagnostics.rcond        = rcond;
        _diagnostics.coefficients = std::vector<double>(coeff, coeff + m);
        return true;
    }
    return false;
}

template <typename T>
void Accelerator<T>::extrapolate(AcceleratorOperands<T> &operands) {
    std::vector<double> const &coeff = _diagnostics.coefficients;
    for (size_t c = 0; c < operands.amplitudes().size(); c++) {
        auto &[key, view] = operands.amplitudes()[c];
        // The first snapshot that holds the component overwrites it, and the rest add to it.
        bool started = false;
        for (size_t s = 0; s < coeff.size(); s++) {
            auto const *stored = find_key(_history[s].t, key, c);
            if (stored == nullptr) {
                continue;
            }
            RuntimeTensor<T> const &t     = *stored->data;
            auto const              scale = static_cast<T>(coeff[s]);
            if (!same_layout(view, t)) {
                linear_algebra::axpby(scale, t, static_cast<T>(started ? 1.0 : 0.0), &view);
            } else if (started) {
                blas::axpy(static_cast<blas::int_t>(view.size()), scale, t.data(), 1, view.data(), 1);
            } else {
                assign_scaled(scale, t.data(), view.data(), view.size());
            }
            started = true;
        }
    }
}

template <typename T>
void Accelerator<T>::keep_extrapolant() {
    std::vector<double> const &coefficients = _diagnostics.coefficients;
    Snapshot                  &newest       = _history.back();
    for (auto const part : {&Snapshot::t, &Snapshot::e}) {
        std::vector<Stored> &kept = newest.*part;
        for (Stored &entry : kept) {
            blas::scal(static_cast<blas::int_t>(entry.data->size()), static_cast<T>(coefficients.back()), entry.data->data(), 1);
        }
        for (size_t s = 0; s + 1 < _history.size(); s++) {
            std::vector<Stored> const &older = _history[s].*part;
            for (size_t i = 0; i < older.size(); i++) {
                auto const &[key, data] = older[i];
                Stored *into            = find_key(kept, key, i);
                if (into == nullptr) {
                    // A tile the newest amplitudes do not hold, which counts as zero there.
                    auto const at = std::ranges::lower_bound(kept, key, {}, [](Stored const &entry) -> auto const & { return entry.key; });
                    auto       zero = std::make_unique<RuntimeTensor<T>>(data->name(), dims_of(*data));
                    zero->zero();
                    into = &*kept.insert(at, Stored{.key = key, .data = std::move(zero)});
                }
                blas::axpy(static_cast<blas::int_t>(data->size()), static_cast<T>(coefficients[s]), data->data(), 1, into->data->data(), 1);
            }
        }
    }
    // An identity no snapshot has had, so that no cached inner product is taken for one of what this was.
    newest.id = _next_id++;
}

template <typename T>
void Accelerator<T>::mix(AcceleratorOperands<T> &operands) {
    // A step that did not extrapolate has one coefficient, for the newest snapshot, however many the history holds.
    std::vector<double> const &coeff = _diagnostics.coefficients;
    size_t const               first = _history.size() - coeff.size();
    for (size_t c = 0; c < operands.amplitudes().size(); c++) {
        auto &[key, view] = operands.amplitudes()[c];
        for (size_t s = 0; s < coeff.size(); s++) {
            auto const *stored = find_key(_history[first + s].e, key, c);
            if (stored == nullptr) {
                continue;
            }
            auto const scale = static_cast<T>(_options.beta * coeff[s]);
            if (same_layout(view, *stored->data)) {
                blas::axpy(static_cast<blas::int_t>(view.size()), scale, stored->data->data(), 1, view.data(), 1);
            } else {
                linear_algebra::axpby(scale, *stored->data, static_cast<T>(1.0), &view);
            }
        }
    }
}

template <typename T>
void Accelerator<T>::snapshot_on_disk(AcceleratorOperands<T> &operands) {
    make_room();
    Snapshot snap;
    snap.id = _next_id++;
    while (std::ranges::any_of(_history, [&](Snapshot const &held) { return held.slot == snap.slot; })) {
        snap.slot++;
    }
    std::vector<size_t> older;
    for (Snapshot const &held : _history) {
        older.push_back(held.slot);
    }
    _history.push_back(std::move(snap));
    prune_dot_cache();

    // The live steps are the newest error vector, so only the older ones are read.
    size_t const        m = _history.size();
    std::vector<double> row(m, 0.0);
    for (size_t c = 0; c < operands.steps().size(); c++) {
        auto const &[key, view] = operands.steps()[c];
        double const weight     = _weights[key.pair];
        if (weight == 0.0) {
            continue;
        }
        std::vector<T> sums(m, T{0});
        _disk->sweep(operands.amplitudes().size() + c, view, older,
                     [&](size_t, size_t count, std::vector<T *> const &e) { detail::add_dots(e, e.back(), count, sums); });
        for (size_t s = 0; s < m; s++) {
            row[s] += weight * real_part(sums[s]);
        }
    }
    for (size_t s = 0; s < m; s++) {
        _dot_cache.emplace(std::make_pair(_history[s].id, _history.back().id), row[s]);
    }
}

template <typename T>
void Accelerator<T>::finish_on_disk(AcceleratorOperands<T> &operands, bool extrapolated) {
    std::vector<double> const &coeff      = _diagnostics.coefficients;
    Snapshot                  &newest     = _history.back();
    bool const                 keep       = extrapolated && keeps_extrapolant();
    size_t const               amplitudes = operands.amplitudes().size();
    T *const                   out        = _disk->part(max_history());

    // The slots the coefficients belong to, but for the newest's, which the live tensors still hold.
    std::vector<size_t> older;
    for (size_t s = _history.size() - coeff.size(); s + 1 < _history.size(); s++) {
        older.push_back(_history[s].slot);
    }

    // Before the amplitudes are overwritten.
    if (!keep) {
        for (size_t c = 0; c < amplitudes; c++) {
            _disk->store_live(newest.slot, c, operands.amplitudes()[c].view);
        }
        for (size_t c = 0; c < operands.steps().size(); c++) {
            _disk->store_live(newest.slot, amplitudes + c, operands.steps()[c].view);
        }
    }

    if (extrapolated) {
        for (size_t c = 0; c < amplitudes; c++) {
            RuntimeTensorView<T> &view = operands.amplitudes()[c].view;
            _disk->sweep(c, view, older, [&](size_t first, size_t count, std::vector<T *> const &t) {
                detail::combine(coeff, t, count, out);
                if (keep) {
                    _disk->store->write(newest.slot, c, first, count, out);
                }
                detail::for_runs(view, first, count, [&](T *live, size_t stride, size_t at, size_t length) {
                    for (size_t i = 0; i < length; i++) {
                        live[i * stride] = out[at + i];
                    }
                });
            });
        }
    }

    if (_options.beta == 0.0 && !keep) {
        return;
    }
    std::vector<double> row(_history.size(), 0.0);
    for (size_t c = 0; c < operands.steps().size(); c++) {
        auto const &[key, view]         = operands.steps()[c];
        RuntimeTensorView<T> &amplitude = operands.amplitudes()[key.pair].view;
        double const          weight    = _weights[key.pair];
        std::vector<T>        sums(row.size(), T{0});
        _disk->sweep(amplitudes + c, view, older, [&](size_t first, size_t count, std::vector<T *> const &e) {
            for (size_t s = 0; _options.beta != 0.0 && s < e.size(); s++) {
                detail::add_scaled(static_cast<T>(_options.beta * coeff[s]), e[s], amplitude, first, count);
            }
            if (keep) {
                detail::combine(coeff, e, count, out);
                _disk->store->write(newest.slot, amplitudes + c, first, count, out);
                if (weight != 0.0) {
                    // While the older error vectors are here: the next step would have to read them again for these.
                    std::vector<T *> kept = e;
                    kept.back()           = out;
                    detail::add_dots(kept, out, count, sums);
                }
            }
        });
        for (size_t s = 0; s < row.size(); s++) {
            row[s] += weight * real_part(sums[s]);
        }
    }
    if (keep) {
        newest.id = _next_id++;
        for (size_t s = 0; s < row.size(); s++) {
            _dot_cache.emplace(std::make_pair(_history[s].id, newest.id), row[s]);
        }
    }
}

std::size_t accelerator_buffer_bytes(std::string const &size) {
    return string_util::memory_string(size);
}

template <typename T>
std::vector<std::shared_ptr<Accelerator<T>>> accelerators(Graph const &graph) {
    std::vector<std::shared_ptr<Accelerator<T>>> found;
    // NOLINTNEXTLINE(misc-no-recursion): bodies nest.
    auto const visit = [&found](auto const &self, Graph const &current) -> void {
        for (Node const &node : current.nodes()) {
            if (auto const *desc = node.op_data.get_if<AcceleratorDescriptor>(); desc != nullptr) {
                auto const *held = std::get_if<std::shared_ptr<Accelerator<T>>>(&desc->accelerator);
                if (held != nullptr && *held != nullptr && std::ranges::find(found, *held) == found.end()) {
                    found.push_back(*held);
                }
            }
            for_each_child_graph(node, [&](Graph const &child) { self(self, child); });
        }
    };
    visit(visit, graph);
    return found;
}

namespace {
template <typename T, typename... Args>
std::shared_ptr<Accelerator<T>> make_with(AcceleratorMethod method, Args const &...args) {
    switch (method) {
    case AcceleratorMethod::Diis:
        return std::make_shared<DiisAccelerator<T>>(args...);
    case AcceleratorMethod::Crop:
        return std::make_shared<CropAccelerator<T>>(args...);
    }
    EINSUMS_THROW_EXCEPTION(std::invalid_argument, "unknown accelerator method {}", static_cast<int>(method));
}
} // namespace

template <typename T>
std::shared_ptr<Accelerator<T>> make_accelerator(AcceleratorMethod method, AcceleratorOptions const &options) {
    return make_with<T>(method, options);
}

AnyAccelerator make_accelerator(packed_gemm::ScalarType dtype, AcceleratorMethod method, AcceleratorOptions const &options,
                                std::vector<double> const &weights) {
    return detail::dispatch_scalar_type(dtype,
                                        [&]<typename T>(T /*tag*/) -> AnyAccelerator { return make_with<T>(method, options, weights); });
}

#define EINSUMS_ACCELERATORS(T)                                                                                                            \
    template EINSUMS_EXPORT std::vector<std::shared_ptr<Accelerator<T>>> accelerators<T>(Graph const &);                                   \
    template EINSUMS_EXPORT std::shared_ptr<Accelerator<T>> make_accelerator<T>(AcceleratorMethod, AcceleratorOptions const &)
EINSUMS_ACCELERATORS(float);
EINSUMS_ACCELERATORS(double);
EINSUMS_ACCELERATORS(std::complex<float>);
EINSUMS_ACCELERATORS(std::complex<double>);
#undef EINSUMS_ACCELERATORS

template class EINSUMS_EXPORT AcceleratorOperands<float>;
template class EINSUMS_EXPORT AcceleratorOperands<double>;
template class EINSUMS_EXPORT AcceleratorOperands<std::complex<float>>;
template class EINSUMS_EXPORT AcceleratorOperands<std::complex<double>>;
template class EINSUMS_EXPORT Accelerator<float>;
template class EINSUMS_EXPORT Accelerator<double>;
template class EINSUMS_EXPORT Accelerator<std::complex<float>>;
template class EINSUMS_EXPORT Accelerator<std::complex<double>>;
template class EINSUMS_EXPORT DiisAccelerator<float>;
template class EINSUMS_EXPORT DiisAccelerator<double>;
template class EINSUMS_EXPORT DiisAccelerator<std::complex<float>>;
template class EINSUMS_EXPORT DiisAccelerator<std::complex<double>>;
template class EINSUMS_EXPORT CropAccelerator<float>;
template class EINSUMS_EXPORT CropAccelerator<double>;
template class EINSUMS_EXPORT CropAccelerator<std::complex<float>>;
template class EINSUMS_EXPORT CropAccelerator<std::complex<double>>;

EINSUMS_NAMESPACE_END(compute_graph)
