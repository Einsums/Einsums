//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file LanczosKernel.hpp
/// @brief The exponential of a Hermitian operator known only through its products, and its Lanczos
///        coefficients.

#include <Einsums/BLAS.hpp>
#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/// What a Lanczos exponential did.
struct LanczosOutcome {
    std::size_t         steps{0};    ///< Pieces the factor was applied in.
    std::size_t         products{0}; ///< Vectors the operator was applied to.
    std::vector<double> errors;      ///< Each vector's accumulated error estimate, relative to it.
    bool                converged{false};
};

/// Elements of the solver's own storage: the basis of every vector, and three blocks of vectors.
[[nodiscard]] inline std::size_t lanczos_workspace(std::size_t size, std::size_t held, std::size_t count) {
    return size * count * (held + 3);
}

/**
 * @brief Lanczos over ``count`` vectors at once, held as columns of length ``size``.
 *
 * The vectors do not mix: each has a basis and a tridiagonal matrix of its own, and they share only the
 * calls of the operator.
 *
 * @tparam T The element type.
 */
template <typename T>
class Lanczos {
  public:
    using Real = RemoveComplexT<T>;
    /// Reads @p count columns and writes as many: ``f(columns, images, count)``.
    using Product = std::function<void(T const *, T *, std::size_t)>;
    /// Edits @p count columns in place.
    using Correct = std::function<void(T *, std::size_t)>;

    /**
     * @brief ``x <- exp(factor A) x`` for every column of @ref vectors.
     *
     * When the basis is full before the factor is covered, the longest part of it the basis does
     * support is applied, since the projected matrix does not depend on the factor, and a new basis
     * starts from there. No product is repeated.
     *
     * @param[in] factor    Real when the vectors are.
     * @param[in] tolerance On the error, relative to the result.
     * @param[in] space     Basis vectors held for each column.
     * @param[in] max_steps Parts the factor may be split into.
     * @param[in] product   The operator.
     * @param[in] correct   Applied to the start and to every product; may be empty.
     */
    LanczosOutcome exponential(std::complex<double> factor, double tolerance, std::size_t space, std::size_t max_steps,
                               Product const &product, Correct const &correct) {
        LanczosOutcome out;
        out.errors.assign(_count, 0.0);
        space = std::min(space, _n);
        _v.resize(_n * _count * space);
        if (correct) {
            correct(_x.data(), _count);
        }
        double const size = std::abs(factor);
        double       left = 1.0;
        while (left > 0.0 && out.steps < max_steps) {
            begin(space);
            double part = 0.0;
            for (std::size_t j = 0; j < space && part == 0.0; ++j) {
                advance(j, true, space, product, correct, out);
                // Diagonalizing every time costs little beside a product of any size.
                if (fits(factor, left, size, tolerance)) {
                    part = left;
                }
            }
            for (double shorter = left / 2; part == 0.0 && shorter > left * 1e-12; shorter /= 2) {
                if (fits(factor, shorter, size, tolerance)) {
                    part = shorter;
                }
            }
            if (part == 0.0) {
                break;
            }
            apply(space);
            for (std::size_t c = 0; c < _count; ++c) {
                out.errors[c] += _columns[c].error;
            }
            left -= part;
            ++out.steps;
        }
        out.converged = left <= 0.0;
        return out;
    }

    /**
     * @brief The coefficients of the Lanczos recurrence started from @ref vectors.
     *
     * @param[in]  steps         How many.
     * @param[in]  orthogonalize Against the whole basis, which is then held, and not only through the
     *                           recurrence.
     * @param[in]  product       The operator.
     * @param[in]  correct       As for @ref exponential.
     * @param[out] alphas        ``steps`` by ``count``: the diagonal.
     * @param[out] betas         Likewise: the norm of the start, then the couplings. Zero from where a
     *                           vector's space is exhausted.
     */
    LanczosOutcome coefficients(std::size_t steps, bool orthogonalize, Product const &product, Correct const &correct, Real *alphas,
                                Real *betas) {
        LanczosOutcome    out;
        std::size_t const held = orthogonalize ? std::min(steps, _n) : std::min<std::size_t>(steps, 2);
        _v.resize(_n * _count * held);
        std::fill_n(alphas, steps * _count, Real{0});
        std::fill_n(betas, steps * _count, Real{0});
        if (correct) {
            correct(_x.data(), _count);
        }
        begin(held);
        for (std::size_t j = 0; j < steps && std::ranges::any_of(_columns, [](Column const &c) { return c.open; }); ++j) {
            advance(j, orthogonalize, held, product, correct, out);
            ++out.steps;
        }
        for (std::size_t c = 0; c < _count; ++c) {
            Column const &column = _columns[c];
            if (steps > 0) {
                betas[c * steps] = static_cast<Real>(column.norm);
            }
            for (std::size_t j = 0; j < column.alpha.size(); ++j) {
                alphas[j + c * steps] = static_cast<Real>(column.alpha[j]);
                if (j + 1 < column.alpha.size()) {
                    betas[j + 1 + c * steps] = static_cast<Real>(column.beta[j]);
                }
            }
        }
        out.converged = true;
        return out;
    }

    /// Size the solver and return where the ``count`` starting columns go.
    T *start(std::size_t size, std::size_t count) {
        _n     = size;
        _count = count;
        _x.resize(size * count);
        _w.resize(size * count);
        return _x.data();
    }

    /// The columns: the result of the last @ref exponential.
    [[nodiscard]] T const *vectors() const { return _x.data(); }

  private:
    static constexpr double kEpsilon = static_cast<double>(std::numeric_limits<Real>::epsilon());
    static constexpr char   kAdjoint = IsComplexV<T> ? 'c' : 't';

    /// One vector's recurrence.
    struct Column {
        double              norm{0};    ///< Of the vector the basis starts from.
        double              scale{0};   ///< The largest coefficient, for what counts as zero.
        double              error{0};   ///< Of the coefficients in @ref weights.
        bool                open{true}; ///< Whether its space may still grow.
        std::vector<double> alpha, beta;
        std::vector<T>      weights; ///< The result in the basis.
    };

    static double norm(T const *x, std::size_t n) {
        double const out = static_cast<double>(blas::nrm2(static_cast<blas::int_t>(n), x, 1));
        if (!std::isfinite(out)) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "lanczos: a vector or its product is not finite");
        }
        return out;
    }

    static void gemv(char trans, std::size_t m, std::size_t k, T alpha, T const *a, T const *x, T beta, T *y) {
        // As a product with one column, which has a single spelling for a transposed first operand.
        using blas::int_t;
        std::size_t const rows = trans == 'n' ? m : k, inner = trans == 'n' ? k : m;
        blas::gemm(trans, 'n', static_cast<int_t>(rows), int_t{1}, static_cast<int_t>(inner), alpha, a, static_cast<int_t>(m), x,
                   static_cast<int_t>(inner), beta, y, static_cast<int_t>(rows));
    }

    T *basis(std::size_t c, std::size_t j, std::size_t held) { return _v.data() + (c * held + j % held) * _n; }

    /// Start every basis from the vectors.
    void begin(std::size_t held) {
        _columns.assign(_count, Column{});
        for (std::size_t c = 0; c < _count; ++c) {
            Column  &column = _columns[c];
            T const *x      = _x.data() + c * _n;
            column.norm     = norm(x, _n);
            column.open     = column.norm > 0.0;
            T *v            = basis(c, 0, held);
            for (std::size_t i = 0; i < _n; ++i) {
                v[i] = column.open ? x[i] * static_cast<Real>(1.0 / column.norm) : T{0};
            }
        }
    }

    /// Multiply basis vector @p j of every column and make the next one.
    void advance(std::size_t j, bool orthogonalize, std::size_t held, Product const &product, Correct const &correct, LanczosOutcome &out) {
        if (std::ranges::none_of(_columns, [](Column const &c) { return c.open; })) {
            return;
        }
        _q.resize(_n * _count);
        for (std::size_t c = 0; c < _count; ++c) {
            // A column that has ended still has its place in the block; zero leaves nothing to compute.
            if (_columns[c].open) {
                std::copy_n(basis(c, j, held), _n, _q.data() + c * _n);
                ++out.products;
            } else {
                std::fill_n(_q.data() + c * _n, _n, T{0});
            }
        }
        product(_q.data(), _w.data(), _count);
        if (correct) {
            correct(_w.data(), _count);
        }
        for (std::size_t c = 0; c < _count; ++c) {
            Column &column = _columns[c];
            if (!column.open) {
                continue;
            }
            T *const w = _w.data() + c * _n;
            T const *v = basis(c, j, held);
            T        overlap{0};
            gemv(kAdjoint, _n, 1, T{1}, v, w, T{0}, &overlap);
            double const alpha = static_cast<double>(std::real(overlap));
            for (std::size_t i = 0; i < _n; ++i) {
                w[i] -= static_cast<Real>(alpha) * v[i];
            }
            if (j > 0) {
                T const   *before = basis(c, j - 1, held);
                Real const beta   = static_cast<Real>(column.beta[j - 1]);
                for (std::size_t i = 0; i < _n; ++i) {
                    w[i] -= beta * before[i];
                }
            }
            if (orthogonalize) {
                _overlaps.resize(j + 1);
                for (int pass = 0; pass < 2; ++pass) {
                    gemv(kAdjoint, _n, j + 1, T{1}, basis(c, 0, held), w, T{0}, _overlaps.data());
                    gemv('n', _n, j + 1, T{-1}, basis(c, 0, held), _overlaps.data(), T{1}, w);
                }
            }
            double const beta = norm(w, _n);
            column.scale      = std::max({column.scale, std::abs(alpha), beta});
            column.alpha.push_back(alpha);
            column.beta.push_back(beta);
            // Nothing is left outside the space, or only the round-off of the product.
            if (beta <= 100 * kEpsilon * column.scale || (orthogonalize && j + 1 >= _n)) {
                column.beta.back() = 0.0;
                column.open        = false;
            } else if (!orthogonalize || j + 1 < held) {
                T *next = basis(c, j + 1, held);
                for (std::size_t i = 0; i < _n; ++i) {
                    next[i] = w[i] * static_cast<Real>(1.0 / beta);
                }
            }
        }
    }

    /// Whether @p part of the factor can be applied within the tolerance from the bases as they are.
    /// Leaves each column's result, in its basis, behind.
    bool fits(std::complex<double> factor, double part, double size, double tolerance) {
        for (Column &column : _columns) {
            std::size_t const m = column.alpha.size();
            if (m == 0) {
                column.weights.clear();
                continue;
            }
            std::vector<double> s(m * m, 0.0), theta(m);
            for (std::size_t j = 0; j < m; ++j) {
                s[j + j * m] = column.alpha[j];
                if (j + 1 < m) {
                    s[j + 1 + j * m] = s[j + (j + 1) * m] = column.beta[j];
                }
            }
            einsums::detail::TensorImpl<double> matrix(s.data(), {m, m}, {std::size_t{1}, m});
            einsums::detail::TensorImpl<double> values(theta.data(), {m}, {std::size_t{1}});
            linear_algebra::detail::syev<true>(&matrix, &values);

            std::vector<std::complex<double>> u(m, 0.0);
            std::complex<double>              tail = 0.0;
            for (std::size_t k = 0; k < m; ++k) {
                std::complex<double> const z     = factor * part * theta[k];
                std::complex<double> const e     = std::exp(z);
                double const               first = s[k * m];
                for (std::size_t j = 0; j < m; ++j) {
                    u[j] += s[j + k * m] * e * first;
                }
                // (e^z - 1) / z, by its series where the difference would cancel.
                std::complex<double> const mean = std::abs(z) < 1e-3 ? 1.0 + z / 2.0 + z * z / 6.0 : (e - 1.0) / z;
                tail += s[m - 1 + k * m] * mean * first;
            }
            double result = 0.0;
            for (auto const &x : u) {
                result += std::norm(x);
            }
            result = std::sqrt(result);
            if (!std::isfinite(result)) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "lanczos: the exponential overflows; shift the operator");
            }
            // The leading term of the error is the coupling out of the basis times the mean of the last
            // coefficient over the step. That mean can vanish by accident, so its end value counts too.
            double const reach = size * part * column.beta.back();
            double const error = reach * std::max(std::abs(tail), std::abs(u[m - 1]) / static_cast<double>(m));
            double const floor = 10 * kEpsilon * (1.0 + size * part * column.scale);
            if (error > std::max(tolerance * part, floor) * result) {
                return false;
            }
            column.error = result > 0.0 ? error / result : 0.0;
            column.weights.resize(m);
            for (std::size_t j = 0; j < m; ++j) {
                if constexpr (IsComplexV<T>) {
                    column.weights[j] = static_cast<T>(u[j] * column.norm);
                } else {
                    column.weights[j] = static_cast<T>(u[j].real() * column.norm);
                }
            }
        }
        return true;
    }

    /// Replace the vectors by what @ref fits found.
    void apply(std::size_t held) {
        for (std::size_t c = 0; c < _count; ++c) {
            if (!_columns[c].weights.empty()) {
                gemv('n', _n, _columns[c].weights.size(), T{1}, basis(c, 0, held), _columns[c].weights.data(), T{0}, _x.data() + c * _n);
            }
        }
    }

    std::size_t         _n{0}, _count{0};
    std::vector<T>      _x, _w, _v; ///< The vectors, their products, and every basis.
    std::vector<T>      _q;         ///< The basis vectors being multiplied, side by side.
    std::vector<T>      _overlaps;
    std::vector<Column> _columns;
};

EINSUMS_NAMESPACE_END(compute_graph::detail)
