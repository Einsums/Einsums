//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/BLAS.hpp>
#include <Einsums/BLAS/ThreadControl.hpp>
#include <Einsums/ComputeGraph/Diis.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Profile.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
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

template <typename T>
std::vector<size_t> dims_of(RuntimeTensorView<T> const &t) {
    std::vector<size_t> dims(t.rank());
    for (size_t d = 0; d < dims.size(); d++) {
        dims[d] = t.dim(static_cast<int>(d));
    }
    return dims;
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

template <typename T>
DiisAccelerator<T>::DiisAccelerator(DiisOptions const &options) : _options{options} {
    // Written so that a NaN fails each of them.
    if (options.k < 1 || (options.k == 1 && options.beta == 0.0)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "DIIS needs a history of at least 2, or of 1 with a nonzero beta for plain damping, got k={}", options.k);
    }
    if (!(options.rcond >= 0.0 && options.rcond < 1.0)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "the DIIS conditioning threshold must be in [0, 1), got rcond={}", options.rcond);
    }
    if (options.start < 1) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "DIIS can extrapolate from step 1 at the earliest, got start={}", options.start);
    }
    if (options.restart != 0.0 && !(options.restart > 1.0 && std::isfinite(options.restart))) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "the DIIS restart factor must be finite and above 1, or 0 for never, got restart={}",
                                options.restart);
    }
    if (!std::isfinite(options.beta)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "the DIIS mixing parameter must be finite, got beta={}", options.beta);
    }
}

template <typename T>
void DiisAccelerator<T>::add_pair(RuntimeTensorView<T> amplitude, RuntimeTensorView<T> step, std::function<TensorId()> amp_id,
                                  std::function<TensorId()> step_id, double weight) {
    if (!(weight >= 0.0 && std::isfinite(weight))) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "a DIIS pair's weight must be finite and at least 0, got {}", weight);
    }
    if (!_history.empty()) {
        EINSUMS_THROW_EXCEPTION(std::logic_error,
                                "DiisAccelerator::add_pair: the history already holds {} snapshots shaped for the "
                                "current pair list; add every pair before the first step",
                                _history.size());
    }
    // The views are the general-path objects and the operands the flat-path handles; both are bound now so the hot path never asks
    // the tensor layer for either again.
    _amplitude_views.push_back(std::move(amplitude));
    _step_views.push_back(std::move(step));
    _amplitudes.push_back(bind_operand(_amplitude_views.back()));
    _steps.push_back(bind_operand(_step_views.back()));
    _amplitude_ids.push_back(std::move(amp_id));
    _step_ids.push_back(std::move(step_id));
    _weights.push_back(weight);
}

template <typename T>
void DiisAccelerator<T>::step() {
    WAGGLE_ZONE("DiisAccelerator::step");
    if (_amplitudes.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "DiisAccelerator::step: no (amplitude, step) pairs were registered");
    }
    if (std::ranges::none_of(_weights, [](double weight) { return weight > 0.0; })) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "DiisAccelerator::step: every pair is carried, so there is no error to minimize");
    }

    // Small BLAS-1 calls lose to a per-call thread team (measured 8x at (T) scale), and serial also fixes the reduction order of the
    // B entries, so the coefficients do not depend on the thread count.
    blas::SerialVendorScope const serial;
    _diagnostics         = {};
    _diagnostics.evicted = _history.size() >= max_history();
    snapshot();
    // The entry is cached, so the B assembly reads it back instead of computing it twice.
    _diagnostics.error_norm = std::sqrt(inner_product(_history.size() - 1, _history.size() - 1));
    // What holds if nothing below extrapolates: the newest snapshot stands as it is.
    _diagnostics.coefficients = {1.0};
    restart_if_growing();
    if (_steps_taken >= static_cast<size_t>(_options.start)) {
        extrapolate();
    }
    if (_options.beta != 0.0) {
        mix();
    }
    _steps_taken++;
    _diagnostics.history_size = _history.size();
}

template <typename T>
size_t DiisAccelerator<T>::eviction_index() {
    if (_options.evict == DiisEviction::Oldest) {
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
void DiisAccelerator<T>::restart_if_growing() {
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
auto DiisAccelerator<T>::bind_operand(RuntimeTensorView<T> &view) -> Operand {
    Operand operand;
    operand.size = view.size();
    size_t inc   = 1;
    // A unit increment is what both the copy and the BLAS calls below assume; a vectorable-but-strided operand is rare enough that
    // sending it down the eager path costs nothing worth the second code path.
    operand.flat = kRawPathAvailable && view.impl().is_totally_vectorable(&inc) && inc == 1;
    if (operand.flat) {
        operand.data = view.data();
    }
    return operand;
}

template <typename T>
void DiisAccelerator<T>::copy_operand(Operand const &src, RuntimeTensorView<T> const &src_view, RuntimeTensor<T> &dst) {
    if (src.flat) {
        std::copy_n(src.data, src.size, dst.data());
    } else {
        linear_algebra::axpby(static_cast<T>(1.0), src_view, static_cast<T>(0.0), &dst);
    }
}

template <typename T>
T DiisAccelerator<T>::snapshot_dot(RuntimeTensor<T> const &a, RuntimeTensor<T> const &b) {
    if constexpr (kRawPathAvailable) {
        auto const n = static_cast<blas::int_t>(a.size());
        if constexpr (IsComplexV<T>) {
            return blas::dotc(n, a.data(), 1, b.data(), 1);
        } else {
            return blas::dot(n, a.data(), 1, b.data(), 1);
        }
    } else {
        return linear_algebra::true_dot(a, b);
    }
}

template <typename T>
void DiisAccelerator<T>::snapshot() {
    size_t const n = _amplitudes.size();

    // A full history hands its evicted tensors to the new snapshot instead of allocating: the copy below overwrites every element,
    // so a fresh allocation would pay for a zero fill nothing reads.
    std::vector<std::unique_ptr<RuntimeTensor<T>>> recycled_t, recycled_e;
    if (_history.size() >= max_history()) {
        auto const victim = _history.begin() + static_cast<std::ptrdiff_t>(eviction_index());
        recycled_t        = std::move(victim->t);
        recycled_e        = std::move(victim->e);
        _history.erase(victim);
    }

    Snapshot snap;
    snap.t.reserve(n);
    snap.e.reserve(n);
    for (size_t c = 0; c < n; c++) {
        auto st = recycled_t.empty() ? std::make_unique<RuntimeTensor<T>>("diis amplitude", dims_of(_amplitude_views[c]))
                                     : std::move(recycled_t[c]);
        copy_operand(_amplitudes[c], _amplitude_views[c], *st);
        snap.t.push_back(std::move(st));
        if (!reads_step(c)) {
            snap.e.push_back(nullptr);
            continue;
        }
        auto se = recycled_e.empty() ? std::make_unique<RuntimeTensor<T>>("diis step", dims_of(_step_views[c])) : std::move(recycled_e[c]);
        copy_operand(_steps[c], _step_views[c], *se);
        snap.e.push_back(std::move(se));
    }
    snap.id = _next_id++;
    _history.push_back(std::move(snap));

    for (auto it = _dot_cache.begin(); it != _dot_cache.end();) {
        if (!is_live(it->first.first) || !is_live(it->first.second)) {
            it = _dot_cache.erase(it);
        } else {
            ++it;
        }
    }
}

template <typename T>
bool DiisAccelerator<T>::is_live(uint64_t id) const {
    for (auto const &snap : _history) {
        if (snap.id == id) {
            return true;
        }
    }
    return false;
}

template <typename T>
double DiisAccelerator<T>::inner_product(size_t p, size_t q) {
    auto key = std::make_pair(_history[p].id, _history[q].id);
    if (auto it = _dot_cache.find(key); it != _dot_cache.end()) {
        return it->second;
    }
    double v = 0.0;
    for (size_t c = 0; c < _weights.size(); c++) {
        if (_weights[c] > 0.0) {
            v += _weights[c] * real_part(snapshot_dot(*_history[p].e[c], *_history[q].e[c]));
        }
    }
    _dot_cache.emplace(key, v);
    return v;
}

template <typename T>
void DiisAccelerator<T>::extrapolate() {
    while (_history.size() >= 2) {
        size_t const m = _history.size();

        // The augmented matrix is symmetric all the way through the border, so the fill is layout-agnostic: element (p,q) and (q,p)
        // get the same value whichever of the two the storage order names first.
        RuntimeTensor<double> B("diis B", std::vector<size_t>{m + 1, m + 1});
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

        RuntimeTensor<double> rhs("diis rhs", std::vector<size_t>{m + 1});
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
        for (size_t c = 0; c < _amplitudes.size(); c++) {
            Operand const &amplitude = _amplitudes[c];
            if (amplitude.flat) {
                auto const n = static_cast<blas::int_t>(amplitude.size);
                assign_scaled(static_cast<T>(coeff[0]), _history[0].t[c]->data(), amplitude.data, amplitude.size);
                for (size_t s = 1; s < m; s++) {
                    blas::axpy(n, static_cast<T>(coeff[s]), _history[s].t[c]->data(), 1, amplitude.data, 1);
                }
            } else {
                linear_algebra::axpby(static_cast<T>(coeff[0]), *_history[0].t[c], static_cast<T>(0.0), &_amplitude_views[c]);
                for (size_t s = 1; s < m; s++) {
                    linear_algebra::axpby(static_cast<T>(coeff[s]), *_history[s].t[c], static_cast<T>(1.0), &_amplitude_views[c]);
                }
            }
        }
        return;
    }
}

template <typename T>
void DiisAccelerator<T>::mix() {
    // A step that did not extrapolate has one coefficient, for the newest snapshot, however many the history holds.
    std::vector<double> const &coeff = _diagnostics.coefficients;
    size_t const               first = _history.size() - coeff.size();
    for (size_t c = 0; c < _amplitudes.size(); c++) {
        Operand const &amplitude = _amplitudes[c];
        for (size_t s = 0; s < coeff.size(); s++) {
            auto const              scale = static_cast<T>(_options.beta * coeff[s]);
            RuntimeTensor<T> const &error = *_history[first + s].e[c];
            if (amplitude.flat) {
                blas::axpy(static_cast<blas::int_t>(amplitude.size), scale, error.data(), 1, amplitude.data, 1);
            } else {
                linear_algebra::axpby(scale, error, static_cast<T>(1.0), &_amplitude_views[c]);
            }
        }
    }
}

template class EINSUMS_EXPORT DiisAccelerator<float>;
template class EINSUMS_EXPORT DiisAccelerator<double>;
template class EINSUMS_EXPORT DiisAccelerator<std::complex<float>>;
template class EINSUMS_EXPORT DiisAccelerator<std::complex<double>>;

EINSUMS_NAMESPACE_END(compute_graph)
