//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The vector routines against plain loops, over positive and negative increments.

#include "DenseReference.hpp"

using namespace dense_reference;
namespace blas = einsums::blas;

namespace {
constexpr int_t n = 23;
} // namespace

BLAS_TEST_CASE("axpy adds a scaled vector", "[blas][axpy]") {
    using T       = TestType;
    T const alpha = scalar<T>(1.5, -0.5);
    for (int_t const incx : {1, 2, -1, -2}) {
        for (int_t const incy : {1, 3, -1, -3}) {
            CAPTURE(incx, incy);
            auto const x = random_vector<T>(3 * n);
            auto       y = random_vector<T>(3 * n);
            auto       w = widen(y);
            for (int_t i = 0; i < n; i++) {
                w[at(n, i, incy)] += Wide<T>(alpha) * Wide<T>(x[at(n, i, incx)]);
            }
            blas::axpy(n, alpha, x.data(), incx, y.data(), incy);
            check_close(y, w);
        }
    }
}

// The scale of y was a scal with y's own increment, which takes only positive ones; Accelerate ended the
// process on a negative one.
BLAS_TEST_CASE("axpby scales the output and adds, whatever the increments", "[blas][axpby]") {
    using T       = TestType;
    T const alpha = scalar<T>(1.5, -0.5);
    for (T const beta : {scalar<T>(0.0), scalar<T>(1.0), scalar<T>(0.5, 0.25)}) {
        for (int_t const incx : {1, 2, -1, -2}) {
            for (int_t const incy : {1, 3, -1, -3}) {
                CAPTURE(beta, incx, incy);
                auto const x = random_vector<T>(3 * n);
                auto       y = random_vector<T>(3 * n);
                auto       w = widen(y);
                for (int_t i = 0; i < n; i++) {
                    auto &out = w[at(n, i, incy)];
                    out       = Wide<T>(alpha) * Wide<T>(x[at(n, i, incx)]) + Wide<T>(beta) * out;
                }
                blas::axpby(n, alpha, x.data(), incx, beta, y.data(), incy);
                check_close(y, w);
            }
        }
    }
}

// A zero beta multiplied y by zero, which keeps a NaN from uninitialized memory.
BLAS_TEST_CASE("axpby with a zero beta never reads the output", "[blas][axpby]") {
    using T = TestType;
    for (int_t const inc : {1, 2, -2}) {
        CAPTURE(inc);
        auto const     x = random_vector<T>(2 * n);
        std::vector<T> y(2 * n, nan_value<T>());
        blas::axpby(n, scalar<T>(2.0), x.data(), inc, T{0}, y.data(), inc);
        std::vector<T>       got;
        std::vector<Wide<T>> want;
        for (int_t i = 0; i < n; i++) {
            got.push_back(y[at(n, i, inc)]);
            want.push_back(2.0 * Wide<T>(x[at(n, i, inc)]));
        }
        check_close(got, want);
    }
}

BLAS_TEST_CASE("axpby on one vector, a zero increment and no elements", "[blas][axpby]") {
    using T = TestType;

    auto y = random_vector<T>(n);
    auto w = widen(y);
    for (auto &value : w) {
        value *= 2.5;
    }
    blas::axpby(n, scalar<T>(2.0), y.data(), 1, scalar<T>(0.5), y.data(), 1);
    check_close(y, w);

    // A zero output increment sums into one element.
    auto const x   = random_vector<T>(n);
    T          sum = scalar<T>(4.0);
    Wide<T>    want{2.0};
    for (auto const &value : x) {
        want += Wide<T>(value);
    }
    blas::axpby(n, scalar<T>(1.0), x.data(), 1, scalar<T>(0.5), &sum, 0);
    CHECK(std::abs(Wide<T>(sum) - want) <= tolerance<T>(n));

    T untouched = scalar<T>(3.0);
    blas::axpby(int_t{0}, scalar<T>(1.0), x.data(), 1, T{0}, &untouched, 1);
    blas::axpby(int_t{0}, scalar<T>(1.0), x.data(), 1, T{0}, &untouched, 0);
    CHECK(untouched == scalar<T>(3.0));
}

BLAS_TEST_CASE("copy and swap move elements between increments", "[blas][copy][swap]") {
    using T = TestType;
    for (int_t const incx : {1, 2, -1}) {
        for (int_t const incy : {1, 3, -3}) {
            CAPTURE(incx, incy);
            auto const x0 = random_vector<T>(3 * n), y0 = random_vector<T>(3 * n);

            auto y = y0, want_y = y0, want_x = x0;
            for (int_t i = 0; i < n; i++) {
                want_y[at(n, i, incy)] = x0[at(n, i, incx)];
                want_x[at(n, i, incx)] = y0[at(n, i, incy)];
            }
            blas::copy(n, x0.data(), incx, y.data(), incy);
            CHECK(y == want_y);

            auto x = x0;
            y      = y0;
            blas::swap(n, x.data(), incx, y.data(), incy);
            CHECK(x == want_x);
            CHECK(y == want_y);
        }
    }
}

BLAS_TEST_CASE("dot and dotc sum products", "[blas][dot]") {
    using T = TestType;
    for (int_t const incx : {1, 2, -1}) {
        for (int_t const incy : {1, 3, -3}) {
            CAPTURE(incx, incy);
            auto const x = random_vector<T>(3 * n), y = random_vector<T>(3 * n);
            Wide<T>    dot{0}, dotc{0};
            for (int_t i = 0; i < n; i++) {
                Wide<T> const a = x[at(n, i, incx)], b = y[at(n, i, incy)];
                dot += a * b;
                dotc += conj(a) * b;
            }
            CHECK(std::abs(Wide<T>(blas::dot(n, x.data(), incx, y.data(), incy)) - dot) <= tolerance<T>(n));
            if constexpr (einsums::IsComplexV<T>) {
                CHECK(std::abs(Wide<T>(blas::dotc(n, x.data(), incx, y.data(), incy)) - dotc) <= tolerance<T>(n));
            }
        }
    }
    CHECK(blas::dot(int_t{0}, static_cast<T const *>(nullptr), 1, static_cast<T const *>(nullptr), 1) == T{0});
}

BLAS_TEST_CASE("the norms and the largest element", "[blas][norms]") {
    using T = TestType;
    for (int_t const inc : {1, 2}) {
        CAPTURE(inc);
        auto   x       = random_vector<T>(2 * n);
        double squares = 0.0, moduli = 0.0, parts = 0.0;
        for (int_t i = 0; i < n; i++) {
            Wide<T> const value = x[at(n, i, inc)];
            squares += std::norm(value);
            moduli += std::abs(value);
            parts += std::abs(std::real(value)) + std::abs(std::imag(value));
        }
        CHECK(std::abs(blas::nrm2(n, x.data(), inc) - std::sqrt(squares)) <= tolerance<T>(n));
        CHECK(std::abs(blas::sum1(n, x.data(), inc) - moduli) <= tolerance<T>(n));
        // asum adds the magnitudes of the real and imaginary parts, where sum1 adds the moduli.
        CHECK(std::abs(blas::asum(n, x.data(), inc) - parts) <= tolerance<T>(n));

        // The index counts elements from zero, and a tie goes to the first.
        x[at(n, 7, inc)] = x[at(n, 11, inc)] = scalar<T>(-9.0);
        CHECK(blas::iamax(n, x.data(), inc) == 7);
    }
    T const one = scalar<T>(1.0);
    CHECK(blas::nrm2(int_t{0}, &one, 1) == Real<T>{0});
    CHECK(blas::asum(int_t{0}, &one, 1) == Real<T>{0});
    CHECK(blas::sum1(int_t{0}, &one, 1) == Real<T>{0});
}

// The squares of these overflow or vanish.
BLAS_TEST_CASE("nrm2 does not overflow or underflow", "[blas][norms]") {
    using T = TestType;
    for (double const magnitude :
         {static_cast<double>(std::numeric_limits<Real<T>>::max()) / 8.0, static_cast<double>(std::numeric_limits<Real<T>>::min()) * 8.0}) {
        std::vector<T> const x{scalar<T>(3.0 * magnitude / 4.0), scalar<T>(magnitude)};
        double const         got = blas::nrm2(int_t{2}, x.data(), 1);
        CHECK(std::abs(got / magnitude - 1.25) <= tolerance<T>(1.0));
    }
}

BLAS_TEST_CASE("scal and rscl multiply and divide", "[blas][scal]") {
    using T = TestType;
    for (int_t const inc : {1, 3}) {
        CAPTURE(inc);
        auto const x0    = random_vector<T>(3 * n);
        T const    alpha = scalar<T>(1.5, -0.5);

        auto x = x0;
        auto w = widen(x0), real = w, divided = w;
        for (int_t i = 0; i < n; i++) {
            w[at(n, i, inc)] *= Wide<T>(alpha);
            real[at(n, i, inc)] *= 2.5;
            divided[at(n, i, inc)] /= 2.5;
        }
        blas::scal(n, alpha, x.data(), inc);
        check_close(x, w);

        x = x0;
        blas::scal(n, Real<T>{2.5}, x.data(), inc);
        check_close(x, real);

        x = x0;
        blas::rscl(n, Real<T>{2.5}, x.data(), inc);
        check_close(x, divided);
    }
}

COMPLEX_BLAS_TEST_CASE("rscl divides by a complex number", "[blas][scal]") {
    using T       = TestType;
    T const alpha = scalar<T>(1.5, -0.5);
    auto    x     = random_vector<T>(n);
    auto    w     = widen(x);
    for (auto &value : w) {
        value /= Wide<T>(alpha);
    }
    blas::rscl(n, alpha, x.data(), 1);
    check_close(x, w);
}

BLAS_TEST_CASE("lacgv conjugates in place", "[blas][lacgv]") {
    using T = TestType;
    if constexpr (einsums::IsComplexV<T>) {
        for (int_t const inc : {1, 2}) {
            auto x = random_vector<T>(2 * n), want = x;
            for (int_t i = 0; i < n; i++) {
                want[at(n, i, inc)] = std::conj(want[at(n, i, inc)]);
            }
            blas::lacgv(n, x.data(), inc);
            CHECK(x == want);
        }
    }
}
