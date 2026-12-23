//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file DavidsonKernel.hpp
/// @brief The lowest eigenpairs of a Hermitian operator known only through its products.

#include <Einsums/BLAS.hpp>
#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Profile.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/// What a Davidson solve is asked for.
struct DavidsonProblem {
    std::size_t size{0};             ///< The length of a vector.
    std::size_t roots{0};            ///< How many of the lowest eigenpairs.
    std::size_t max_space{0};        ///< Basis vectors held at once, from @ref davidson_space.
    std::size_t max_iterations{100}; ///< Rayleigh-Ritz steps before giving up.
    double      tolerance{1e-8};     ///< On each residual's norm.
};

/// What a Davidson solve did.
struct DavidsonOutcome {
    std::size_t         iterations{0}; ///< Rayleigh-Ritz steps taken.
    std::size_t         products{0};   ///< Vectors the operator was applied to.
    std::vector<double> residuals;     ///< Each root's residual norm.
    bool                converged{false};
};

/// How many basis vectors a solve holds: @p asked, or a default when it is zero, and never more than
/// @p size.
[[nodiscard]] inline std::size_t davidson_space(std::size_t asked, std::size_t roots, std::size_t size) {
    return std::min(size, asked != 0 ? asked : std::max<std::size_t>(24, 8 * roots));
}

/// Elements of the solver's own storage: the basis, its images, and one block of residuals.
[[nodiscard]] inline std::size_t davidson_workspace(std::size_t size, std::size_t space, std::size_t roots) {
    return size * (2 * space + roots);
}

/**
 * @brief Block Davidson with a thick restart, over vectors held as columns of length ``size``.
 *
 * The operator is applied to new directions only. What is not textbook here is there for a reason:
 *
 * - One pseudo-random vector joins the starting guesses. An operator that keeps a symmetry never leaves
 *   the symmetry of the vectors it is started from, so without it the lowest state of another one is
 *   missed in silence.
 * - The tolerance is not taken below the round-off of a product, which on a large space a residual
 *   cannot get under.
 * - A correction is normalized before it is orthogonalized: near convergence it is as small as the
 *   residual, and only its direction says whether the basis already holds it.
 * - When no correction leaves the basis, a random direction is tried before the solve ends.
 *
 * @tparam T The element type.
 */
template <typename T>
class Davidson {
  public:
    using Real = RemoveComplexT<T>;
    /// Reads @p count columns and writes as many: ``f(columns, images, count)``.
    using Product = std::function<void(T const *, T *, std::size_t)>;
    /// Edits @p count columns in place.
    using Correct = std::function<void(T *, std::size_t)>;

    /**
     * @brief Solve. Afterwards @ref vectors holds the best eigenvectors, converged or not.
     * @param[in]  problem  Checked by the caller.
     * @param[in]  diagonal The operator's diagonal, or null. It preconditions and picks the guesses.
     * @param[in]  guess    ``roots`` columns to start from, or null. A zero column is skipped.
     * @param[in]  product  The operator.
     * @param[in]  correct  Applied to every guess and correction before it is used; may be empty.
     * @param[out] values   ``roots`` eigenvalues, lowest first.
     * @throws std::runtime_error When a product is not finite, or fewer than ``roots`` independent
     *         directions exist.
     */
    DavidsonOutcome solve(DavidsonProblem const &problem, Real const *diagonal, T const *guess, Product const &product,
                          Correct const &correct, Real *values) {
        _n       = problem.size;
        _k       = problem.roots;
        _m       = problem.max_space;
        _size    = 0;
        _applied = 0;
        _random  = 0;
        _outcome = {};
        _product = &product;
        _correct = &correct;
        _v.resize(_n * _m);
        _w.resize(_n * _m);
        _r.resize(_n * _k);
        _h.assign(_m * _m, T{0});
        _s.resize(_m * _m);
        _theta.resize(_m);

        start(diagonal, guess);

        double scale = 0.0;
        for (std::size_t i = 0; diagonal != nullptr && i < _n; ++i) {
            scale = std::max(scale, std::abs(static_cast<double>(diagonal[i])));
        }
        while (true) {
            project();
            rayleigh_ritz();
            ++_outcome.iterations;
            scale = std::max({scale, std::abs(static_cast<double>(_theta[0])), std::abs(static_cast<double>(_theta[_size - 1]))});

            residuals();
            double const floor     = kEpsilon * scale * std::sqrt(static_cast<double>(_n));
            double const tolerance = std::max(problem.tolerance, floor);
            double const worst     = *std::ranges::max_element(_outcome.residuals);
            if (worst <= tolerance) {
                _outcome.converged = true;
                break;
            }
            if (_outcome.iterations >= problem.max_iterations) {
                break;
            }

            std::size_t active = 0;
            for (std::size_t j = 0; j < _k; ++j) {
                if (_outcome.residuals[j] <= tolerance) {
                    continue;
                }
                T *const from = _r.data() + j * _n;
                T *const to   = _r.data() + active * _n;
                for (std::size_t i = 0; i < _n; ++i) {
                    to[i] = diagonal == nullptr ? from[i] : from[i] / denominator(_theta[j], diagonal[i]);
                }
                ++active;
            }
            // A space as large as the vectors never fills: nothing is independent of all of it.
            if (_m < _n && _size + active > _m) {
                restart(std::min(_size, std::max(_k, std::min(_m / 2, _m - active))));
            }
            std::size_t const before = _size;
            extend(active);
            if (_size == before && !try_random()) {
                // The basis holds every direction the guesses and corrections can reach, so what is
                // left of a residual is the product's round-off, or the product is not Hermitian.
                _outcome.converged = worst <= std::max(tolerance, kIndependent * scale);
                break;
            }
        }

        for (std::size_t j = 0; j < _k; ++j) {
            values[j] = _theta[j];
        }
        gemm('n', _n, _k, _size, T{1}, _v.data(), _n, _s.data(), _size, T{0}, _r.data(), _n);
        return std::move(_outcome);
    }

    /// The eigenvectors of the last solve: ``roots`` columns.
    [[nodiscard]] T const *vectors() const { return _r.data(); }

  private:
    static constexpr double kEpsilon = static_cast<double>(std::numeric_limits<Real>::epsilon());
    /// What must remain of a normalized direction outside the basis for it to be a new one.
    static constexpr double kIndependent = std::max(1e-8, 100 * kEpsilon);

    static void gemm(char trans, std::size_t m, std::size_t n, std::size_t k, T alpha, T const *a, std::size_t lda, T const *b,
                     std::size_t ldb, T beta, T *c, std::size_t ldc) {
        using blas::int_t;
        blas::gemm(trans, 'n', static_cast<int_t>(m), static_cast<int_t>(n), static_cast<int_t>(k), alpha, a, static_cast<int_t>(lda), b,
                   static_cast<int_t>(ldb), beta, c, static_cast<int_t>(ldc));
    }

    static double norm(T const *x, std::size_t n) { return static_cast<double>(blas::nrm2(static_cast<blas::int_t>(n), x, 1)); }

    /// theta - d, kept away from zero.
    static Real denominator(Real theta, Real d) {
        Real const gap  = theta - d;
        Real const tiny = static_cast<Real>(1e-8) * std::max(Real{1}, std::abs(theta));
        return std::abs(gap) < tiny ? tiny : gap;
    }

    /// Fill a column with a reproducible direction, the same on every platform.
    void random_column(T *x) {
        // splitmix64, since the standard library leaves its distributions to the implementation.
        auto const next = [this]() {
            std::uint64_t z = (_random += 0x9E3779B97F4A7C15ULL);
            z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return static_cast<Real>(static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1.0p-52 - 1.0);
        };
        for (std::size_t i = 0; i < _n; ++i) {
            if constexpr (IsComplexV<T>) {
                Real const re = next();
                x[i]          = T{re, next()};
            } else {
                x[i] = next();
            }
        }
    }

    bool try_random() {
        for (int attempt = 0; attempt < 3 && _size < _m; ++attempt) {
            random_column(_r.data());
            std::size_t const before = _size;
            extend(1);
            if (_size > before) {
                return true;
            }
        }
        return false;
    }

    void start(Real const *diagonal, T const *guess) {
        if (guess != nullptr) {
            std::copy(guess, guess + _n * _k, _r.data());
            extend(_k);
        }
        if (diagonal != nullptr && _size < _k) {
            // More than are wanted, since a correction may reject some.
            std::size_t const        count = std::min(_n, 8 * _k + 16);
            std::vector<std::size_t> lowest(_n);
            std::iota(lowest.begin(), lowest.end(), std::size_t{0});
            std::partial_sort(lowest.begin(), lowest.begin() + static_cast<std::ptrdiff_t>(count), lowest.end(),
                              [&](std::size_t a, std::size_t b) { return diagonal[a] != diagonal[b] ? diagonal[a] < diagonal[b] : a < b; });
            for (std::size_t c = 0; c < count && _size < _k; ++c) {
                std::fill_n(_r.data(), _n, T{0});
                _r[lowest[c]] = T{1};
                extend(1);
            }
        }
        (void)try_random();
        while (_size < _k) {
            if (!try_random()) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "davidson: {} root(s) asked for and only {} independent direction(s) found", _k,
                                        _size);
            }
        }
    }

    /// Append what is new in the first @p count columns of the residual block to the basis.
    void extend(std::size_t count) {
        if (*_correct) {
            (*_correct)(_r.data(), count);
        }
        std::vector<T> overlap(_m);
        for (std::size_t j = 0; j < count && _size < _m; ++j) {
            T *const     t      = _r.data() + j * _n;
            double const length = norm(t, _n);
            if (!std::isfinite(length)) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "davidson: a search direction is not finite");
            }
            if (length == 0.0) {
                continue;
            }
            rescale(t, length);
            double remains = 1.0;
            // Twice is enough unless the second pass still removed much, which says the first left
            // round-off that points back into the basis.
            for (int pass = 0; pass < 3 && _size > 0; ++pass) {
                gemm(kAdjoint, _size, 1, _n, T{1}, _v.data(), _n, t, _n, T{0}, overlap.data(), _size);
                gemm('n', _n, 1, _size, T{-1}, _v.data(), _n, overlap.data(), _size, T{1}, t, _n);
                double const left = norm(t, _n);
                bool const   done = pass > 0 && left > 0.5 * remains;
                remains           = left;
                if (done || remains <= kIndependent) {
                    break;
                }
            }
            if (remains <= kIndependent) {
                continue;
            }
            rescale(t, remains);
            std::copy(t, t + _n, _v.data() + _size * _n);
            ++_size;
        }
    }

    static constexpr char kAdjoint = IsComplexV<T> ? 'c' : 't';

    void rescale(T *x, double by) const {
        Real const inverse = static_cast<Real>(1.0 / by);
        for (std::size_t i = 0; i < _n; ++i) {
            x[i] *= inverse;
        }
    }

    /// Apply the operator to the basis vectors it has not seen, and extend the projected matrix.
    void project() {
        std::size_t const fresh = _size - _applied;
        if (fresh == 0) {
            return;
        }
        (*_product)(_v.data() + _applied * _n, _w.data() + _applied * _n, fresh);
        _outcome.products += fresh;
        gemm(kAdjoint, _size, fresh, _n, T{1}, _v.data(), _n, _w.data() + _applied * _n, _n, T{0}, _h.data() + _applied * _m, _m);
        for (std::size_t j = _applied; j < _size; ++j) {
            for (std::size_t i = 0; i < _size; ++i) {
                T const h = _h[i + j * _m];
                if (!std::isfinite(std::abs(h))) {
                    EINSUMS_THROW_EXCEPTION(std::runtime_error, "davidson: the product of a finite vector is not finite");
                }
                if (i < j) {
                    _h[j + i * _m] = conjugate(h);
                } else if (i == j) {
                    _h[i + j * _m] = T{std::real(h)};
                }
            }
        }
        _applied = _size;
    }

    static T conjugate(T x) {
        if constexpr (IsComplexV<T>) {
            return std::conj(x);
        } else {
            return x;
        }
    }

    void rayleigh_ritz() {
        for (std::size_t j = 0; j < _size; ++j) {
            std::copy_n(_h.data() + j * _m, _size, _s.data() + j * _size);
        }
        einsums::detail::TensorImpl<T>    matrix(_s.data(), {_size, _size}, {std::size_t{1}, _size});
        einsums::detail::TensorImpl<Real> values(_theta.data(), {_size}, {std::size_t{1}});
        linear_algebra::detail::syev<true>(&matrix, &values);
    }

    /// The first ``roots`` residuals, into the residual block, and their norms.
    void residuals() {
        gemm('n', _n, _k, _size, T{1}, _w.data(), _n, _s.data(), _size, T{0}, _r.data(), _n);
        std::vector<T> scaled(_s.begin(), _s.begin() + static_cast<std::ptrdiff_t>(_size * _k));
        for (std::size_t j = 0; j < _k; ++j) {
            for (std::size_t i = 0; i < _size; ++i) {
                scaled[i + j * _size] *= _theta[j];
            }
        }
        gemm('n', _n, _k, _size, T{-1}, _v.data(), _n, scaled.data(), _size, T{1}, _r.data(), _n);
        _outcome.residuals.resize(_k);
        for (std::size_t j = 0; j < _k; ++j) {
            _outcome.residuals[j] = norm(_r.data() + j * _n, _n);
            if (!std::isfinite(_outcome.residuals[j])) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "davidson: the product of a finite vector is not finite");
            }
        }
    }

    /// Replace the basis by its first @p keep Ritz vectors. The images follow without a product.
    void restart(std::size_t keep) {
        rotate(_v, keep);
        rotate(_w, keep);
        // The Ritz vectors are now the basis itself. Their coefficients have to say so too, since the
        // solve may end before another diagonalization.
        std::ranges::fill(_h, T{0});
        std::ranges::fill(_s, T{0});
        for (std::size_t j = 0; j < keep; ++j) {
            _h[j + j * _m]   = T{_theta[j]};
            _s[j + j * keep] = T{1};
        }
        _size    = keep;
        _applied = keep;
    }

    /// ``X <- X S``, a block of rows at a time, so it needs no second basis.
    void rotate(std::vector<T> &x, std::size_t keep) {
        constexpr std::size_t kRows = 2048;
        std::vector<T>        turned(kRows * keep);
        for (std::size_t row = 0; row < _n; row += kRows) {
            std::size_t const rows = std::min(kRows, _n - row);
            gemm('n', rows, keep, _size, T{1}, x.data() + row, _n, _s.data(), _size, T{0}, turned.data(), rows);
            for (std::size_t j = 0; j < keep; ++j) {
                std::copy_n(turned.data() + j * rows, rows, x.data() + row + j * _n);
            }
        }
    }

    std::size_t       _n{0}, _k{0}, _m{0};
    std::size_t       _size{0};    ///< Basis vectors held.
    std::size_t       _applied{0}; ///< How many of them have an image.
    std::uint64_t     _random{0};
    Product const    *_product{nullptr};
    Correct const    *_correct{nullptr};
    DavidsonOutcome   _outcome;
    std::vector<T>    _v, _w, _r; ///< Basis, images, and the residuals or new directions.
    std::vector<T>    _h, _s;     ///< The projected operator and its eigenvectors.
    std::vector<Real> _theta;     ///< Its eigenvalues.
};

EINSUMS_NAMESPACE_END(compute_graph::detail)
