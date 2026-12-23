//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file LinearSolveKernel.hpp
/// @brief Conjugate gradients and GMRES for an operator known only through its products.

#include <Einsums/BLAS.hpp>
#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/// What a linear solve did.
struct LinearOutcome {
    std::size_t         iterations{0}; ///< Steps taken, each one product per open vector.
    std::size_t         products{0};   ///< Vectors the operator was applied to.
    std::vector<double> residuals;     ///< Each vector's true residual norm over that of its right-hand side.
    bool                converged{false};
};

/// Elements of the solver's own storage. @p space is GMRES's basis, and 0 for conjugate gradients.
[[nodiscard]] inline std::size_t linear_workspace(std::size_t size, std::size_t space, std::size_t count) {
    return size * count * (space == 0 ? 6 : space + 6);
}

/**
 * @brief ``A x = b`` for ``count`` right-hand sides at once, held as columns of length ``size``.
 *
 * The columns do not mix; they share only the calls of the operator, and one that has converged is zero in
 * those that follow.
 *
 * Both methods carry a residual along that drifts from the true one. A column is therefore done only when
 * ``b - A x`` itself, computed anew, is small enough; otherwise the method starts again from there.
 *
 * @tparam T The element type.
 */
template <typename T>
class LinearSolver {
  public:
    using Real = RemoveComplexT<T>;
    /// Reads @p count columns and writes as many: ``f(columns, images, count)``.
    using Product = std::function<void(T const *, T *, std::size_t)>;
    /// Edits @p count columns in place.
    using Correct = std::function<void(T *, std::size_t)>;

    /// Size the solver. Fill @ref rhs and, for a guess, @ref solution before solving.
    void start(std::size_t size, std::size_t count) {
        _n     = size;
        _count = count;
        for (auto *block : {&_x, &_b, &_r, &_z, &_q}) {
            block->resize(size * count);
        }
        std::ranges::fill(_x, T{0});
    }
    [[nodiscard]] T *rhs() { return _b.data(); }
    [[nodiscard]] T *solution() { return _x.data(); }

    /**
     * @brief Solve. Afterwards @ref solution holds the best vectors, converged or not.
     * @param[in] space          Basis vectors of a GMRES cycle; 0 for conjugate gradients.
     * @param[in] tolerance      On the residual, relative to the right-hand side.
     * @param[in] max_iterations Steps before giving up.
     * @param[in] guess          Whether @ref solution holds a start.
     * @param[in] diagonal       What to divide a residual by, or null.
     * @param[in] product        The operator.
     * @param[in] correct        The preconditioner, after the diagonal; may be empty.
     * @throws std::runtime_error When a value is not finite, or conjugate gradients meets an operator or a
     *         preconditioner that is not positive definite.
     */
    LinearOutcome solve(std::size_t space, double tolerance, std::size_t max_iterations, bool guess, T const *diagonal,
                        Product const &product, Correct const &correct) {
        _product  = &product;
        _correct  = &correct;
        _diagonal = diagonal;
        _out      = {};
        _out.residuals.assign(_count, 0.0);
        _columns.assign(_count, Column{});
        if (diagonal != nullptr) {
            invert(diagonal);
        }
        for (std::size_t c = 0; c < _count; ++c) {
            _columns[c].rhs = norm(at(_b, c));
            if (_columns[c].rhs == 0.0) {
                std::fill_n(at(_x, c), _n, T{0});
                _columns[c].state = State::Done;
            }
        }
        for (bool first = true;; first = false) {
            residual(first && !guess);
            for (std::size_t c = 0; c < _count; ++c) {
                Column &column = _columns[c];
                if (column.state == State::Done || column.state == State::Stuck) {
                    continue;
                }
                double const r    = norm(at(_r, c));
                _out.residuals[c] = r / column.rhs;
                // Round-off allows no less than this. It is capped, since a solution that has blown up would
                // otherwise excuse any residual.
                double const attainable =
                    std::min(10 * kEpsilon * std::sqrt(static_cast<double>(_n)) * (column.scale * norm(at(_x, c)) + column.rhs),
                             std::sqrt(kEpsilon) * column.rhs);
                column.target = std::max(tolerance * column.rhs, attainable);
                if (r <= column.target) {
                    column.state = State::Done;
                } else if (column.singular || ((column.state == State::Exhausted || space == 0) && r > 0.5 * column.before)) {
                    // Starting again from here would only repeat what was just done.
                    column.state = State::Stuck;
                } else {
                    column.state = State::Open;
                }
                column.before = r;
            }
            if (!any_open() || _out.iterations >= max_iterations) {
                break;
            }
            if (space == 0) {
                conjugate_gradients(max_iterations);
            } else {
                gmres_cycle(space, max_iterations);
            }
        }
        _out.converged = std::ranges::all_of(_columns, [](Column const &c) { return c.state == State::Done; });
        return std::move(_out);
    }

  private:
    static constexpr double kEpsilon = static_cast<double>(std::numeric_limits<Real>::epsilon());
    static constexpr char   kAdjoint = IsComplexV<T> ? 'c' : 't';

    enum class State {
        Open,      ///< Being worked on.
        Paused,    ///< Small enough by the running residual; to be checked.
        Exhausted, ///< Its space holds nothing more; to be checked.
        Stuck,     ///< Checked, and not to be improved.
        Done,      ///< Checked, and small enough.
    };

    struct Column {
        State  state{State::Open};
        double rhs{0};    ///< The norm of the right-hand side.
        double scale{0};  ///< The largest growth of a vector under the operator, for what round-off allows.
        double target{0}; ///< The residual norm to reach.
        double before{std::numeric_limits<double>::infinity()}; ///< The last true residual.
        double rho{0};                                          ///< Conjugate gradients: <r, z>.
        // GMRES: the triangle of the reduced least-squares problem, its rotations and right-hand side.
        std::vector<T>      triangle, sine, reduced;
        std::vector<double> cosine;
        std::size_t         steps{0};
        bool                singular{false}; ///< The reduced problem was, to working precision.
    };

    T *at(std::vector<T> &block, std::size_t c) { return block.data() + c * _n; }

    double norm(T const *x) const {
        double const out = static_cast<double>(blas::nrm2(static_cast<blas::int_t>(_n), x, 1));
        if (!std::isfinite(out)) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "linear solve: a vector or its product is not finite");
        }
        return out;
    }

    /// ``op(V) x`` for @p k columns of length ``n``.
    void combine(char trans, std::size_t k, T alpha, T const *v, T const *x, T beta, T *y) const {
        using blas::int_t;
        std::size_t const rows = trans == 'n' ? _n : k, inner = trans == 'n' ? k : _n;
        blas::gemm(trans, 'n', static_cast<int_t>(rows), int_t{1}, static_cast<int_t>(inner), alpha, v, static_cast<int_t>(_n), x,
                   static_cast<int_t>(inner), beta, y, static_cast<int_t>(rows));
    }

    T dot(T const *x, T const *y) const {
        T out{0};
        combine(kAdjoint, 1, T{1}, x, y, T{0}, &out);
        return out;
    }

    void add(T alpha, T const *x, T *y) const {
        for (std::size_t i = 0; i < _n; ++i) {
            y[i] += alpha * x[i];
        }
    }

    [[nodiscard]] bool any_open() const {
        return std::ranges::any_of(_columns, [](Column const &c) { return c.state == State::Open; });
    }

    /// The reciprocal diagonal. An entry that is zero beside the others says nothing about its row's size,
    /// so it takes the largest one's place.
    void invert(T const *diagonal) {
        _inverse.resize(_n);
        double largest = 0.0;
        for (std::size_t i = 0; i < _n; ++i) {
            largest = std::max(largest, static_cast<double>(std::abs(diagonal[i])));
        }
        for (std::size_t i = 0; i < _n; ++i) {
            bool const small = static_cast<double>(std::abs(diagonal[i])) <= 1e-8 * largest;
            _inverse[i]      = T{1} / (small ? T{static_cast<Real>(largest > 0.0 ? largest : 1.0)} : diagonal[i]);
        }
    }

    /// Precondition the whole block @p z in place.
    void precondition(std::vector<T> &z) {
        if (_diagonal != nullptr) {
            for (std::size_t c = 0; c < _count; ++c) {
                T *const column = at(z, c);
                for (std::size_t i = 0; i < _n; ++i) {
                    column[i] *= _inverse[i];
                }
            }
        }
        if (*_correct) {
            (*_correct)(z.data(), _count);
        }
    }

    /// ``q <- A p``, with the columns that are not open zero.
    void apply(std::vector<T> &p, bool all_unfinished) {
        for (std::size_t c = 0; c < _count; ++c) {
            State const state = _columns[c].state;
            if (state == State::Open || (all_unfinished && state != State::Done && state != State::Stuck)) {
                ++_out.products;
            } else {
                std::fill_n(at(p, c), _n, T{0});
            }
        }
        (*_product)(p.data(), _q.data(), _count);
    }

    /// ``r <- b - A x`` for every column that is not finished.
    void residual(bool zero_solution) {
        bool const some = std::ranges::any_of(_columns, [](Column const &c) { return c.state != State::Done && c.state != State::Stuck; });
        if (zero_solution || !some) {
            _r = _b;
            return;
        }
        _z = _x;
        apply(_z, true);
        for (std::size_t i = 0; i < _r.size(); ++i) {
            _r[i] = _b[i] - _q[i];
        }
    }

    void conjugate_gradients(std::size_t max_iterations) {
        _p.assign(_n * _count, T{0});
        for (Column &column : _columns) {
            column.rho = 0.0;
        }
        while (any_open() && _out.iterations < max_iterations) {
            for (std::size_t c = 0; c < _count; ++c) {
                if (_columns[c].state == State::Open) {
                    std::copy_n(at(_r, c), _n, at(_z, c));
                } else {
                    std::fill_n(at(_z, c), _n, T{0});
                }
            }
            precondition(_z);
            for (std::size_t c = 0; c < _count; ++c) {
                Column &column = _columns[c];
                if (column.state != State::Open) {
                    continue;
                }
                double const rho = static_cast<double>(std::real(dot(at(_r, c), at(_z, c))));
                if (!(rho > 0.0)) {
                    EINSUMS_THROW_EXCEPTION(std::runtime_error, "cg: the preconditioner is not positive definite");
                }
                T const beta = static_cast<T>(static_cast<Real>(column.rho > 0.0 ? rho / column.rho : 0.0));
                T      *p    = at(_p, c);
                T      *z    = at(_z, c);
                for (std::size_t i = 0; i < _n; ++i) {
                    p[i] = z[i] + beta * p[i];
                }
                column.rho = rho;
            }
            apply(_p, false);
            ++_out.iterations;
            for (std::size_t c = 0; c < _count; ++c) {
                Column &column = _columns[c];
                if (column.state != State::Open) {
                    continue;
                }
                T const     *p         = at(_p, c);
                T const     *q         = at(_q, c);
                double const length    = norm(p);
                double const image     = norm(q);
                double const curvature = static_cast<double>(std::real(dot(p, q)));
                if (!(curvature > 0.0)) {
                    EINSUMS_THROW_EXCEPTION(std::runtime_error, "cg: the operator is not positive definite; GMRES does not need it to be");
                }
                column.scale  = std::max(column.scale, image / length);
                T const alpha = static_cast<T>(static_cast<Real>(column.rho / curvature));
                add(alpha, p, at(_x, c));
                add(-alpha, q, at(_r, c));
                if (norm(at(_r, c)) <= 0.5 * column.target) {
                    column.state = State::Paused;
                }
            }
        }
    }

    T *basis(std::size_t c, std::size_t j) { return _v.data() + (c * _held + j) * _n; }

    /// One cycle: grow a basis for every open column, then add the best combination of it to the solution.
    /// Preconditioned from the right, so the residual it minimizes is the true one.
    void gmres_cycle(std::size_t space, std::size_t max_iterations) {
        _held = space + 1;
        _v.resize(_n * _count * _held);
        for (std::size_t c = 0; c < _count; ++c) {
            Column &column = _columns[c];
            column.steps   = 0;
            if (column.state != State::Open) {
                continue;
            }
            column.triangle.assign(space * space, T{0});
            column.sine.assign(space, T{0});
            column.cosine.assign(space, 0.0);
            column.reduced.assign(space + 1, T{0});
            column.reduced[0] = T{static_cast<Real>(column.before)};
            T const *r        = at(_r, c);
            T       *v        = basis(c, 0);
            for (std::size_t i = 0; i < _n; ++i) {
                v[i] = r[i] * static_cast<Real>(1.0 / column.before);
            }
        }
        for (std::size_t j = 0; j < space && any_open() && _out.iterations < max_iterations; ++j) {
            for (std::size_t c = 0; c < _count; ++c) {
                if (_columns[c].state == State::Open) {
                    std::copy_n(basis(c, j), _n, at(_z, c));
                } else {
                    std::fill_n(at(_z, c), _n, T{0});
                }
            }
            precondition(_z);
            apply(_z, false);
            ++_out.iterations;
            for (std::size_t c = 0; c < _count; ++c) {
                if (_columns[c].state == State::Open) {
                    extend(_columns[c], c, j, space);
                }
            }
        }
        // x += M V y, with R y = the reduced right-hand side.
        for (std::size_t c = 0; c < _count; ++c) {
            Column &column = _columns[c];
            T      *z      = at(_z, c);
            if (column.steps == 0) {
                std::fill_n(z, _n, T{0});
                continue;
            }
            std::vector<T> y = coefficients(column, space);
            // On a singular operator the last direction can only cancel what is left with a step so long that
            // its round-off rivals the residual the cycle started from. The diagonal of the triangle does not
            // show it.
            while (column.steps > 0 && 10 * kEpsilon * column.scale * length(y) > 0.1 * column.before) {
                column.singular = true;
                --column.steps;
                y = coefficients(column, space);
            }
            if (column.steps == 0) {
                std::fill_n(z, _n, T{0});
                continue;
            }
            combine('n', column.steps, T{1}, basis(c, 0), y.data(), T{0}, z);
        }
        precondition(_z);
        for (std::size_t c = 0; c < _count; ++c) {
            if (_columns[c].steps > 0) {
                add(T{1}, at(_z, c), at(_x, c));
            }
        }
    }

    /// The solution of the reduced problem over the column's first ``steps`` directions.
    static std::vector<T> coefficients(Column const &column, std::size_t space) {
        std::vector<T> y(column.reduced.begin(), column.reduced.begin() + static_cast<std::ptrdiff_t>(column.steps));
        for (std::size_t j = column.steps; j-- > 0;) {
            y[j] /= column.triangle[j + j * space];
            for (std::size_t i = 0; i < j; ++i) {
                y[i] -= column.triangle[i + j * space] * y[j];
            }
        }
        return y;
    }

    static double length(std::vector<T> const &y) {
        double out = 0.0;
        for (T const &value : y) {
            out = std::hypot(out, static_cast<double>(std::abs(value)));
        }
        return out;
    }

    /// Orthogonalize column @p c's new image against its basis and update its least-squares problem.
    void extend(Column &column, std::size_t c, std::size_t j, std::size_t space) {
        T *const     w      = at(_q, c);
        double const image  = norm(w);
        double const length = norm(at(_z, c));
        if (length > 0.0) {
            column.scale = std::max(column.scale, image / length);
        }
        // Against the operator's size and not the image's: the image of a direction the operator takes to
        // zero is itself nothing but round-off.
        double const   noise = 100 * kEpsilon * column.scale * length;
        std::vector<T> h(j + 1, T{0}), again(j + 1);
        for (int pass = 0; pass < 2; ++pass) {
            combine(kAdjoint, j + 1, T{1}, basis(c, 0), w, T{0}, again.data());
            combine('n', j + 1, T{-1}, basis(c, 0), again.data(), T{1}, w);
            for (std::size_t i = 0; i <= j; ++i) {
                h[i] += again[i];
            }
        }
        double below = norm(w);
        // What is left of the image is round-off: the space is invariant.
        bool const invariant = below <= noise || j + 1 >= _n;
        if (invariant) {
            below = 0.0;
        } else {
            T *next = basis(c, j + 1);
            for (std::size_t i = 0; i < _n; ++i) {
                next[i] = w[i] * static_cast<Real>(1.0 / below);
            }
        }
        for (std::size_t i = 0; i < j; ++i) {
            T const top = static_cast<Real>(column.cosine[i]) * h[i] + column.sine[i] * h[i + 1];
            h[i + 1]    = -conjugate(column.sine[i]) * h[i] + static_cast<Real>(column.cosine[i]) * h[i + 1];
            h[i]        = top;
        }
        double const size = std::hypot(static_cast<double>(std::abs(h[j])), below);
        if (size <= noise) {
            // The operator takes this direction to what the others already reach, so it cannot help.
            column.state    = State::Exhausted;
            column.singular = true;
            return;
        }
        // A rotation that takes (h, below) to (its norm, 0), up to the phase of h.
        double const head  = static_cast<double>(std::abs(h[j]));
        T const      phase = head > 0.0 ? h[j] / static_cast<Real>(head) : T{1};
        column.cosine[j]   = head / size;
        column.sine[j]     = phase * static_cast<Real>(below / size);
        h[j]               = phase * static_cast<Real>(size);
        for (std::size_t i = 0; i <= j; ++i) {
            column.triangle[i + j * space] = h[i];
        }
        T const before        = column.reduced[j];
        column.reduced[j]     = static_cast<Real>(column.cosine[j]) * before;
        column.reduced[j + 1] = -conjugate(column.sine[j]) * before;
        column.steps          = j + 1;
        if (static_cast<double>(std::abs(column.reduced[j + 1])) <= 0.5 * column.target) {
            column.state = State::Paused;
        } else if (invariant) {
            column.state = State::Exhausted;
        }
    }

    static T conjugate(T x) {
        if constexpr (IsComplexV<T>) {
            return std::conj(x);
        } else {
            return x;
        }
    }

    std::size_t         _n{0}, _count{0}, _held{0};
    std::vector<T>      _x, _b, _r, _z, _p, _q; ///< Solution, right-hand side, residual, preconditioned, direction, image.
    std::vector<T>      _v;                     ///< GMRES: every column's basis.
    std::vector<T>      _inverse;
    T const            *_diagonal{nullptr};
    Product const      *_product{nullptr};
    Correct const      *_correct{nullptr};
    LinearOutcome       _out;
    std::vector<Column> _columns;
};

EINSUMS_NAMESPACE_END(compute_graph::detail)
