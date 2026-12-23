//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file DavidsonKernel.hpp
/// @brief The lowest eigenpairs of an operator known only through its products, Hermitian or not.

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
 * @brief The basis a Davidson solve grows: orthonormal columns of length ``size``, and their images.
 * @tparam T The element type.
 */
template <typename T>
class DavidsonBasis {
  public:
    using Real = RemoveComplexT<T>;
    /// Reads @p count columns and writes as many: ``f(columns, images, count)``.
    using Product = std::function<void(T const *, T *, std::size_t)>;
    /// Edits @p count columns in place.
    using Correct = std::function<void(T *, std::size_t)>;

  protected:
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

    static constexpr char kAdjoint = IsComplexV<T> ? 'c' : 't';

    void rescale(T *x, double by) const {
        Real const inverse = static_cast<Real>(1.0 / by);
        for (std::size_t i = 0; i < _n; ++i) {
            x[i] *= inverse;
        }
    }

    static T conjugate(T x) {
        if constexpr (IsComplexV<T>) {
            return std::conj(x);
        } else {
            return x;
        }
    }

    /// Empty the basis and size its storage, with room for @p block residuals.
    void reset(DavidsonProblem const &problem, std::size_t block, Correct const &correct) {
        _n       = problem.size;
        _k       = problem.roots;
        _m       = problem.max_space;
        _size    = 0;
        _applied = 0;
        _random  = 0;
        _correct = &correct;
        _v.resize(_n * _m);
        _w.resize(_n * _m);
        _r.resize(_n * block);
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

    /// Start the basis from @p guess, the smallest entries of @p diagonal, either of which may be null, and
    /// a pseudo-random vector.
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

    /// ``X <- X S`` for the first @p keep columns of @p s, a block of rows at a time, so it needs no second basis.
    void rotate(std::vector<T> &x, std::vector<T> const &s, std::size_t keep) const {
        constexpr std::size_t kRows = 2048;
        std::vector<T>        turned(kRows * keep);
        for (std::size_t row = 0; row < _n; row += kRows) {
            std::size_t const rows = std::min(kRows, _n - row);
            gemm('n', rows, keep, _size, T{1}, x.data() + row, _n, s.data(), _size, T{0}, turned.data(), rows);
            for (std::size_t j = 0; j < keep; ++j) {
                std::copy_n(turned.data() + j * rows, rows, x.data() + row + j * _n);
            }
        }
    }

    std::size_t     _n{0}, _k{0}, _m{0};
    std::size_t     _size{0};    ///< Basis vectors held.
    std::size_t     _applied{0}; ///< How many of them have an image.
    std::uint64_t   _random{0};
    Correct const  *_correct{nullptr};
    DavidsonOutcome _outcome;
    std::vector<T>  _v, _w, _r; ///< Basis, images, and the residuals or new directions.
};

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
class Davidson : private DavidsonBasis<T> {
    using Base = DavidsonBasis<T>;

  public:
    using typename Base::Correct;
    using typename Base::Product;
    using typename Base::Real;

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
        this->reset(problem, problem.roots, correct);
        _outcome = {};
        _product = &product;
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
    using Base::_applied, Base::_k, Base::_m, Base::_n, Base::_outcome, Base::_r, Base::_size, Base::_v, Base::_w;
    using Base::conjugate, Base::extend, Base::gemm, Base::kAdjoint, Base::kEpsilon, Base::kIndependent, Base::norm, Base::rotate,
        Base::start, Base::try_random;

    /// theta - d, kept away from zero.
    static Real denominator(Real theta, Real d) {
        Real const gap  = theta - d;
        Real const tiny = static_cast<Real>(1e-8) * std::max(Real{1}, std::abs(theta));
        return std::abs(gap) < tiny ? tiny : gap;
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
        rotate(_v, _s, keep);
        rotate(_w, _s, keep);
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

    Product const    *_product{nullptr};
    std::vector<T>    _h, _s; ///< The projected operator and its eigenvectors.
    std::vector<Real> _theta; ///< Its eigenvalues.
};

/// What a general Davidson solve did beyond the rest.
struct GeneralOutcome : DavidsonOutcome {
    std::vector<std::complex<double>> values;              ///< The eigenvalues, also those real storage cannot hold.
    bool                              complex_root{false}; ///< A real operator has a complex eigenvalue among the roots.
    bool                              unpaired{false};     ///< Left vectors were found that do not pair with the right ones.
};

/// Elements of a general solve's own storage: as @ref davidson_workspace, with room for a guard root, which may
/// be a complex pair, and copies of the right and left vectors.
[[nodiscard]] inline std::size_t general_davidson_workspace(std::size_t size, std::size_t space, std::size_t roots, bool left) {
    return size * (2 * space + (roots + 2) + roots * (left ? 2 : 1));
}

/**
 * @brief Block Davidson for an operator that need not be Hermitian: the eigenvalues with the smallest real
 *        parts, their right eigenvectors, and the left ones on request.
 *
 * As @ref Davidson, with these differences:
 *
 * - The projected matrix is not Hermitian, so its eigenvectors are not orthogonal. A restart keeps an
 *   orthonormal basis of the span of the best ones.
 * - A real operator can have complex eigenvalues, always in pairs. Such a pair is carried as the real and the
 *   imaginary part of one eigenvector, and is never split between what is kept and what is not. An imaginary
 *   part that is not large beside the residual is an artefact of the projection, so it is not believed until
 *   the residual is far below it.
 * - One root more than is wanted is followed, roughly. Nothing here bounds an eigenvalue from above as a
 *   Hermitian projection does, so a small residual says that a root is one, and not that none is lower. A
 *   solve that follows only what it wants can settle on a neighbour of the lowest root.
 * - The left eigenvectors are the eigenvectors of the adjoint. They are looked for near the eigenvalues
 *   already found, starting from the right ones, and scaled so that ``L^H R = 1``. Within a group of equal
 *   eigenvalues that also chooses the combination.
 *
 * @tparam T The element type.
 */
template <typename T>
class GeneralDavidson : private DavidsonBasis<T> {
    using Base    = DavidsonBasis<T>;
    using Complex = std::complex<RemoveComplexT<T>>;

  public:
    using typename Base::Correct;
    using typename Base::Product;
    using typename Base::Real;

    /**
     * @brief Solve. Afterwards @ref vectors and @ref left_vectors hold the best ones, converged or not. The two
     *        parts of a complex pair take two columns.
     * @param[in] problem  Checked by the caller; the iterations are for each side.
     * @param[in] diagonal The operator's diagonal, or null.
     * @param[in] guess    ``roots`` columns to start from, or null.
     * @param[in] product  The operator.
     * @param[in] adjoint  Its adjoint; empty when no left vectors are wanted.
     * @param[in] correct  Applied to every guess and correction of both sides; may be empty.
     * @param[in] go_on    Whether to look for left vectors when the right ones have not converged.
     * @throws std::runtime_error As @ref Davidson::solve.
     */
    GeneralOutcome solve(DavidsonProblem const &problem, T const *diagonal, T const *guess, Product const &product, Product const &adjoint,
                         Correct const &correct, bool go_on) {
        _outcome = {};
        _left    = false;
        _diagonal.assign(diagonal, diagonal + (diagonal != nullptr ? problem.size : 0));

        GeneralOutcome out;
        bool const     right = run(problem, guess, product, correct);
        out.values.assign(_theta.begin(), _theta.begin() + static_cast<std::ptrdiff_t>(_k));
        for (std::size_t j = 0; j < _k; ++j) {
            out.complex_root = out.complex_root || _pair[j] != 0;
        }
        _x.resize(_n * _k);
        gemm('n', _n, _k, _size, T{1}, _v.data(), _n, _s.data(), _size, T{0}, _x.data(), _n);
        out.converged = right;

        if (adjoint && !out.complex_root && (right || go_on)) {
            std::vector<double> const residuals = _outcome.residuals;
            _left                               = true;
            _right_residual                     = *std::ranges::max_element(residuals);
            _targets.resize(_k);
            for (std::size_t j = 0; j < _k; ++j) {
                _targets[j] = std::conj(_theta[j]);
            }
            for (T &d : _diagonal) {
                d = conjugate(d);
            }
            bool const left = run(problem, _x.data(), adjoint, correct);
            bool const pair = paired();
            _y.resize(_n * _k);
            std::vector<T> scaled(_size * _k);
            if (pair) {
                // L <- L (R^H L)^-1, which is what makes L^H R the identity.
                gemm('n', _size, _k, _k, T{1}, _s.data(), _size, _pairing.data(), _k, T{0}, scaled.data(), _size);
            } else {
                std::copy_n(_s.data(), _size * _k, scaled.data());
            }
            gemm('n', _n, _k, _size, T{1}, _v.data(), _n, scaled.data(), _size, T{0}, _y.data(), _n);
            for (std::size_t j = 0; j < _k; ++j) {
                _outcome.residuals[j] = std::max(_outcome.residuals[j], residuals[j]);
            }
            out.unpaired  = !pair;
            out.converged = right && left && pair;
        } else if (adjoint) {
            _y.assign(_n * _k, T{0});
        }
        out.iterations = _outcome.iterations;
        out.products   = _outcome.products;
        out.residuals  = std::move(_outcome.residuals);
        return out;
    }

    /// The right eigenvectors of the last solve, each of norm one: ``roots`` columns.
    [[nodiscard]] T const *vectors() const { return _x.data(); }
    /// The left ones, when they were asked for.
    [[nodiscard]] T const *left_vectors() const { return _y.data(); }

  private:
    using Base::_applied, Base::_k, Base::_m, Base::_n, Base::_outcome, Base::_r, Base::_size, Base::_v, Base::_w;
    using Base::conjugate, Base::extend, Base::gemm, Base::kAdjoint, Base::kEpsilon, Base::kIndependent, Base::norm, Base::rotate,
        Base::start, Base::try_random;

    /// Find the roots of one side. Afterwards the basis and ``_s`` hold them.
    bool run(DavidsonProblem const &problem, T const *guess, Product const &product, Correct const &correct) {
        this->reset(problem, problem.roots + 2, correct);
        _product   = &product;
        _tolerance = problem.tolerance;
        _h.assign(_m * _m, T{0});
        std::vector<Real> smallest(_diagonal.size());
        std::ranges::transform(_diagonal, smallest.begin(), [](T d) { return std::real(d); });
        _scale = 0.0;
        for (T const &d : _diagonal) {
            _scale = std::max(_scale, static_cast<double>(std::abs(d)));
        }
        start(smallest.empty() ? nullptr : smallest.data(), guess);

        for (std::size_t iteration = 1;; ++iteration) {
            project();
            if (_left && iteration == 1) {
                check_adjoint();
            }
            ritz();
            ++_outcome.iterations;
            residuals();
            bool const done = within(1.0) && paired();
            if (done && (iteration >= problem.max_iterations || guarded())) {
                return true;
            }
            if (iteration >= problem.max_iterations) {
                return false;
            }

            // The first ``active`` columns become the directions to add.
            std::size_t active = 0;
            for (std::size_t j = 0; j < _wanted; ++j) {
                if (_norms[j] <= wanted_norm(j)) {
                    continue;
                }
                std::copy_n(_r.data() + j * _n, _n, _r.data() + active * _n);
                if (_pair[j] == 1) {
                    std::copy_n(_r.data() + (j + 1) * _n, _n, _r.data() + (active + 1) * _n);
                    precondition_pair(_theta[j], _r.data() + active * _n, _r.data() + (active + 1) * _n);
                    active += 2;
                    ++j;
                } else {
                    precondition(_theta[j], _r.data() + active * _n);
                    ++active;
                }
            }
            std::size_t const room = std::max<std::size_t>(active, 1);
            if (_m < _n && _size + room > _m) {
                restart(std::min(_size, std::max(_wanted, std::min(_m / 2, _m - room))));
            }
            std::size_t const before = _size;
            if (active > 0) {
                extend(active);
            }
            if (_size == before && !try_random()) {
                // Nothing new is left to try, so what remains of a residual is round-off, or never goes.
                return within(std::max(1.0, kIndependent * _scale / wanted_norm(0))) && paired();
            }
        }
    }

    /// Whether every residual of a root is below @p factor times what is asked of it.
    [[nodiscard]] bool within(double factor) const {
        for (std::size_t j = 0; j < _needed; ++j) {
            if (!(_norms[j] <= factor * wanted_norm(j))) {
                return false;
            }
        }
        return true;
    }

    /// Whether the guard root is as good as it has to be.
    [[nodiscard]] bool guarded() const { return _wanted == _needed || _norms[_needed] <= wanted_norm(_needed); }

    /// The tolerance, no smaller than the round-off of a product.
    [[nodiscard]] double tolerance() const { return std::max(_tolerance, floor()); }
    [[nodiscard]] double floor() const { return kEpsilon * _scale * std::sqrt(static_cast<double>(_n)); }

    /// What column @p j has to reach. A complex pair has more to prove.
    [[nodiscard]] double wanted_norm(std::size_t j) const {
        if (j >= _needed) {
            return std::max(tolerance(), kGuard * _scale);
        }
        return _pair[j] == 0 ? tolerance()
                             : std::max(floor(), std::min(tolerance(), 1e-3 * std::abs(static_cast<double>(_theta[j].imag()))));
    }

    /// Apply the operator to the basis vectors it has not seen, and extend the projected matrix by their rows
    /// and columns.
    void project() {
        std::size_t const old = _applied, fresh = _size - _applied;
        if (fresh == 0) {
            return;
        }
        (*_product)(_v.data() + old * _n, _w.data() + old * _n, fresh);
        _outcome.products += fresh;
        for (std::size_t j = old; j < _size; ++j) {
            double const length = norm(_w.data() + j * _n, _n);
            if (!std::isfinite(length)) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "davidson: the product of a finite vector is not finite");
            }
            _scale = std::max(_scale, length);
        }
        gemm(kAdjoint, _size, fresh, _n, T{1}, _v.data(), _n, _w.data() + old * _n, _n, T{0}, _h.data() + old * _m, _m);
        if (old > 0) {
            gemm(kAdjoint, fresh, old, _n, T{1}, _v.data() + old * _n, _n, _w.data(), _n, T{0}, _h.data() + old, _m);
        }
        _applied = _size;
    }

    /**
     * @brief Refuse an adjoint body that computes something else.
     *
     * An operator and its transpose have the same eigenvalues, so the wrong one converges, and scaling its
     * vectors to ``L^H R = 1`` would hide the mistake. For a basis vector v and a right eigenvector x,
     * ``(A^H v)^H x = w v^H x`` up to the residual of x, and everything in it is at hand.
     */
    void check_adjoint() const {
        std::vector<T> image(_size * _k), inner(_size * _k);
        gemm(kAdjoint, _size, _k, _n, T{1}, _w.data(), _n, _x.data(), _n, T{0}, image.data(), _size);
        gemm(kAdjoint, _size, _k, _n, T{1}, _v.data(), _n, _x.data(), _n, T{0}, inner.data(), _size);
        double const allowed = 10 * _right_residual + kIndependent * _scale;
        for (std::size_t j = 0; j < _k; ++j) {
            T const value = narrow(std::conj(_targets[j]));
            for (std::size_t i = 0; i < _size; ++i) {
                if (std::abs(image[i + j * _size] - value * inner[i + j * _size]) > allowed) {
                    EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                            "davidson: the adjoint body does not compute the adjoint of what the solve's body computes");
                }
            }
        }
    }

    /// Diagonalize the projected matrix, and put the wanted eigenpairs first.
    void ritz() {
        using blas::int_t;
        std::vector<T>       matrix(_size * _size), packed(_size * _size);
        std::vector<Complex> values(_size);
        for (std::size_t j = 0; j < _size; ++j) {
            std::copy_n(_h.data() + j * _m, _size, matrix.data() + j * _size);
        }
        T           unused{};
        int_t const size = static_cast<int_t>(_size);
        if (blas::geev<T>('n', 'v', size, matrix.data(), size, values.data(), &unused, 1, packed.data(), size) != 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "davidson: the projected matrix could not be diagonalized");
        }

        // Real storage packs a complex pair into two columns, which stay together from here on.
        std::vector<std::size_t> first;
        for (std::size_t j = 0; j < _size; j += width(values[j])) {
            first.push_back(j);
        }
        order(first, values);

        _s.resize(_size * _size);
        _theta.resize(_size);
        _pair.assign(_size, 0);
        std::size_t to   = 0;
        bool        lone = false;
        for (std::size_t const from : first) {
            std::size_t const columns = width(values[from]);
            std::copy_n(packed.data() + from * _size, columns * _size, _s.data() + to * _size);
            _theta[to] = values[from];
            if (columns == 2) {
                T *const u = _s.data() + to * _size, *const v = u + _size;
                double const re = norm(u, _size), im = norm(v, _size);
                double const imag = std::abs(static_cast<double>(values[from].imag()));
                if (im > 0.0 && re > 0.0 && imag * std::max(re, im) <= tolerance() * std::min(re, im)) {
                    // As good as real: each part is an eigenvector of its own.
                    for (std::size_t i = 0; i < _size; ++i) {
                        u[i] /= static_cast<Real>(re);
                        v[i] /= static_cast<Real>(im);
                    }
                    _theta[to] = _theta[to + 1] = Complex{values[from].real(), Real{0}};
                } else if (to + 1 == _k && imag * im <= tolerance() * re) {
                    lone = true;
                    // Only one root is left to find, and the real part alone is an eigenvector: a double
                    // eigenvalue with one eigenvector, which round-off has split.
                    for (std::size_t i = 0; i < _size; ++i) {
                        u[i] /= static_cast<Real>(re);
                    }
                    _theta[to] = _theta[to + 1] = Complex{values[from].real(), Real{0}};
                } else {
                    _theta[to + 1] = std::conj(values[from]);
                    _pair[to]      = 1;
                    _pair[to + 1]  = 2;
                }
            }
            to += columns;
        }
        _needed = _k + (_pair[_k - 1] == 1 ? 1 : 0);
        _wanted = _needed;
        // The other half of a split pair is a guard already, and the left side knows what it is looking for.
        if (!_left && !lone && _needed == _k && _k < _size) {
            _wanted += _pair[_k] == 1 ? 2 : 1;
        }
    }

    static std::size_t width(Complex value) { return IsComplexV<T> || value.imag() == Real{0} ? 1 : 2; }

    /// Sort eigenpairs, named by their first columns: by real part, or by nearness to the targets.
    void order(std::vector<std::size_t> &first, std::vector<Complex> const &values) const {
        if (!_left) {
            std::ranges::stable_sort(first, [&](std::size_t a, std::size_t b) {
                return values[a].real() != values[b].real() ? values[a].real() < values[b].real() : values[a].imag() < values[b].imag();
            });
            return;
        }
        std::size_t done = 0;
        for (std::size_t column = 0; column < _k && done < first.size(); ++done) {
            auto const nearest = std::min_element(first.begin() + static_cast<std::ptrdiff_t>(done), first.end(),
                                                  [&, target = _targets[column]](std::size_t a, std::size_t b) {
                                                      return std::abs(values[a] - target) < std::abs(values[b] - target);
                                                  });
            column += width(values[*nearest]);
            std::iter_swap(first.begin() + static_cast<std::ptrdiff_t>(done), nearest);
        }
        auto const distance = [&](std::size_t a) {
            Real out = std::numeric_limits<Real>::infinity();
            for (Complex const &target : _targets) {
                out = std::min(out, std::abs(values[a] - target));
            }
            return out;
        };
        std::stable_sort(first.begin() + static_cast<std::ptrdiff_t>(done), first.end(),
                         [&](std::size_t a, std::size_t b) { return distance(a) < distance(b); });
    }

    static T narrow(Complex x) {
        if constexpr (IsComplexV<T>) {
            return x;
        } else {
            return x.real();
        }
    }

    /// The residuals of the wanted columns, into the residual block, and their norms.
    void residuals() {
        std::vector<T> scaled(_size * _wanted);
        for (std::size_t j = 0; j < _wanted; ++j) {
            T const *const u = _s.data() + j * _size;
            T *const       x = scaled.data() + j * _size;
            if (_pair[j] == 0) {
                T const theta = narrow(_theta[j]);
                for (std::size_t i = 0; i < _size; ++i) {
                    x[i] = theta * u[i];
                }
                continue;
            }
            // A (u + i v) = (a + i b)(u + i v), part by part.
            T const        a = static_cast<T>(_theta[j].real()), b = static_cast<T>(_theta[j].imag());
            T const *const v = u + _size;
            for (std::size_t i = 0; i < _size; ++i) {
                x[i]         = a * u[i] - b * v[i];
                x[i + _size] = b * u[i] + a * v[i];
            }
            ++j;
        }
        gemm('n', _n, _wanted, _size, T{1}, _w.data(), _n, _s.data(), _size, T{0}, _r.data(), _n);
        gemm('n', _n, _wanted, _size, T{-1}, _v.data(), _n, scaled.data(), _size, T{1}, _r.data(), _n);
        _norms.resize(_wanted);
        for (std::size_t j = 0; j < _wanted; ++j) {
            _norms[j] = norm(_r.data() + j * _n, _n);
            if (_pair[j] == 2) {
                _norms[j - 1] = _norms[j] = std::hypot(_norms[j - 1], _norms[j]);
            }
        }
        _outcome.residuals.assign(_norms.begin(), _norms.begin() + static_cast<std::ptrdiff_t>(_k));
    }

    /// theta - d, kept away from zero.
    template <typename U>
    static U gap(U theta, U d) {
        U const    out  = theta - d;
        Real const tiny = static_cast<Real>(1e-8) * std::max(Real{1}, std::abs(theta));
        return std::abs(out) < tiny ? U{tiny} : out;
    }

    void precondition(Complex theta, T *r) const {
        for (std::size_t i = 0; i < _diagonal.size(); ++i) {
            r[i] /= gap(narrow(theta), _diagonal[i]);
        }
    }

    void precondition_pair(Complex theta, T *u, T *v) const {
        for (std::size_t i = 0; i < _diagonal.size(); ++i) {
            Complex const x = Complex{std::real(u[i]), std::real(v[i])} / gap(theta, Complex{std::real(_diagonal[i])});
            u[i]            = static_cast<T>(x.real());
            v[i]            = static_cast<T>(x.imag());
        }
    }

    /// Replace the basis by an orthonormal one of the span of its first @p keep eigenvectors, or one fewer
    /// where that would split a pair.
    void restart(std::size_t keep) {
        // Never among the wanted columns, which hold whole pairs.
        if (_pair[keep - 1] == 1) {
            --keep;
        }
        std::vector<T> q;
        q.reserve(_size * keep);
        std::vector<T> overlap(keep), column(_size);
        std::size_t    held = 0;
        for (std::size_t j = 0; j < keep; ++j) {
            std::copy_n(_s.data() + j * _size, _size, column.data());
            double const length = norm(column.data(), _size);
            for (int pass = 0; pass < 2 && held > 0; ++pass) {
                gemm(kAdjoint, held, 1, _size, T{1}, q.data(), _size, column.data(), _size, T{0}, overlap.data(), held);
                gemm('n', _size, 1, held, T{-1}, q.data(), _size, overlap.data(), held, T{1}, column.data(), _size);
            }
            double const left = norm(column.data(), _size);
            // Eigenvectors that nearly coincide, as a defective operator's do, count once.
            if (left <= 100 * kEpsilon * length) {
                continue;
            }
            for (T &x : column) {
                x *= static_cast<Real>(1.0 / left);
            }
            q.insert(q.end(), column.begin(), column.end());
            ++held;
        }
        rotate(_v, q, held);
        rotate(_w, q, held);
        std::vector<T> half(_size * held), matrix(held * held);
        gemm('n', _size, held, _size, T{1}, _h.data(), _m, q.data(), _size, T{0}, half.data(), _size);
        gemm(kAdjoint, held, held, _size, T{1}, q.data(), _size, half.data(), _size, T{0}, matrix.data(), held);
        for (std::size_t j = 0; j < held; ++j) {
            std::copy_n(matrix.data() + j * held, held, _h.data() + j * _m);
        }
        _size = _applied = held;
        // The solve may end before another diagonalization, so the coefficients have to fit the new basis.
        ritz();
    }

    /// Whether the left vectors can be scaled to ``L^H R = 1``, and by what. Always so for the right side.
    bool paired() {
        if (!_left) {
            return true;
        }
        for (std::size_t j = 0; j < _k; ++j) {
            if (_pair[j] != 0) {
                return false;
            }
        }
        using blas::int_t;
        int_t const    k = static_cast<int_t>(_k);
        std::vector<T> inner(_size * _k), overlap(_k * _k);
        gemm(kAdjoint, _size, _k, _n, T{1}, _v.data(), _n, _x.data(), _n, T{0}, inner.data(), _size);
        // R^H L, the adjoint of L^H R.
        gemm(kAdjoint, _k, _k, _size, T{1}, inner.data(), _size, _s.data(), _size, T{0}, overlap.data(), _k);
        _pairing.assign(_k * _k, T{0});
        for (std::size_t j = 0; j < _k; ++j) {
            _pairing[j + j * _k] = T{1};
        }
        std::vector<int_t> pivots(_k);
        if (blas::gesv<T>(k, k, overlap.data(), k, pivots.data(), _pairing.data(), k) != 0) {
            return false;
        }
        // A residual r lets a vector be wrong by about sqrt(r) where the operator has fewer eigenvectors than
        // eigenvalues, and there the true overlap is zero. So an overlap m says something only when r / m^2 is
        // small beside the operator.
        double const residual = std::max({floor(), _right_residual, *std::ranges::max_element(_norms)});
        double const inverse  = norm(_pairing.data(), _k * _k);
        return residual * inverse * inverse <= 0.01 * _scale;
    }

    /// How far the residual of the guard root has to come, beside the size of the operator. At 3e-2 lowest roots
    /// were still missed among a few thousand crowded random spectra, and at 1e-2 none.
    static constexpr double kGuard = 1e-3;

    Product const       *_product{nullptr};
    bool                 _left{false};
    double               _tolerance{0}, _scale{0}, _right_residual{0};
    std::size_t          _needed{0}; ///< Columns that have to converge: the roots, and the rest of a pair they split.
    std::size_t          _wanted{0}; ///< Columns worked on: those, and the guard root.
    std::vector<T>       _h, _s;     ///< The projected operator and its eigenvectors, a pair as two columns.
    std::vector<Complex> _theta;     ///< Its eigenvalues.
    std::vector<int>     _pair;      ///< Of each column: 0 for a real or lone one, 1 and 2 for the parts of a pair.
    std::vector<double>  _norms;     ///< The residual norms of the wanted columns.
    std::vector<T>       _x, _y;     ///< The right and the left vectors.
    std::vector<T>       _diagonal;
    std::vector<Complex> _targets; ///< Where the left side looks.
    std::vector<T>       _pairing; ///< The inverse of R^H L.
};

EINSUMS_NAMESPACE_END(compute_graph::detail)
