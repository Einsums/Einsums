//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Config.hpp>

#include <Einsums/BLASVendor/Vendor.hpp>
#include <Einsums/Print.hpp>
#include <Einsums/Profile.hpp>

#include <complex>
#include <cstddef>
#include <cstdlib>

#include "Common.hpp"

EINSUMS_NAMESPACE_BEGIN(blas::vendor)

extern "C" {
extern void FC_GLOBAL(saxpy, SAXPY)(int_t *, float *, float const *, int_t *, float *, int_t *);
extern void FC_GLOBAL(daxpy, DAXPY)(int_t *, double *, double const *, int_t *, double *, int_t *);
extern void FC_GLOBAL(caxpy, CAXPY)(int_t *, std::complex<float> *, std::complex<float> const *, int_t *, std::complex<float> *, int_t *);
extern void FC_GLOBAL(zaxpy, ZAXPY)(int_t *, std::complex<double> *, std::complex<double> const *, int_t *, std::complex<double> *,
                                    int_t *);
}

// The n guards: Accelerate aborts on a zero increment, which empty tensors carry (see copy.cpp).

void saxpy(int_t n, float alpha_x, float const *x, int_t inc_x, float *y, int_t inc_y) {
    WAGGLE_ZONE_FUNC();

    if (n <= 0)
        return;

    FC_GLOBAL(saxpy, SAXPY)(&n, &alpha_x, x, &inc_x, y, &inc_y);
}

void daxpy(int_t n, double alpha_x, double const *x, int_t inc_x, double *y, int_t inc_y) {
    WAGGLE_ZONE_FUNC();

    if (n <= 0)
        return;

    FC_GLOBAL(daxpy, DAXPY)(&n, &alpha_x, x, &inc_x, y, &inc_y);
}

void caxpy(int_t n, std::complex<float> alpha_x, std::complex<float> const *x, int_t inc_x, std::complex<float> *y, int_t inc_y) {
    WAGGLE_ZONE_FUNC();

    if (n <= 0)
        return;

    FC_GLOBAL(caxpy, CAXPY)(&n, &alpha_x, x, &inc_x, y, &inc_y);
}

void zaxpy(int_t n, std::complex<double> alpha_x, std::complex<double> const *x, int_t inc_x, std::complex<double> *y, int_t inc_y) {
    WAGGLE_ZONE_FUNC();

    if (n <= 0)
        return;

    FC_GLOBAL(zaxpy, ZAXPY)(&n, &alpha_x, x, &inc_x, y, &inc_y);
}

namespace {

/// y := b y, elementwise, for the output of an axpby. The order of the elements does not matter, so a
/// negative increment scales by its magnitude: scal takes only positive ones, and Accelerate ends the
/// process on any other. A zero b assigns, as BLAS does, so what y held is never read.
template <typename T, typename Scal>
void scale_output(int_t n, T b, T *y, int_t incy, Scal const &scal) {
    int_t const step = std::abs(incy);
    if (b == T{0}) {
        for (int_t i = 0; i < (step == 0 ? 1 : n); i++) {
            y[static_cast<std::ptrdiff_t>(i) * step] = T{0};
        }
    } else if (step == 0) {
        *y *= b;
    } else {
        scal(n, b, y, step);
    }
}

template <typename T, typename Scal, typename Axpy>
void axpby(int_t n, T a, T const *x, int_t incx, T b, T *y, int_t incy, Scal const &scal, Axpy const &axpy) {
    if (n <= 0) {
        return;
    }
    // x aliasing y: scaling y first would scale x too, so use y = (a + b) * y.
    if (x == y && incx == incy) {
        if (incy == 0) {
            *y *= (a + b);
        } else {
            scal(n, a + b, y, std::abs(incy));
        }
        return;
    }
    scale_output(n, b, y, incy, scal);
    axpy(n, a, x, incx, y, incy);
}

} // namespace

void saxpby(int_t const n, float const a, float const *x, int_t const incx, float const b, float *y, int_t const incy) {
    WAGGLE_ZONE_FUNC();

    axpby(n, a, x, incx, b, y, incy, sscal, saxpy);
}

void daxpby(int_t const n, double const a, double const *x, int_t const incx, double const b, double *y, int_t const incy) {
    WAGGLE_ZONE_FUNC();

    axpby(n, a, x, incx, b, y, incy, dscal, daxpy);
}

void caxpby(int_t const n, std::complex<float> const a, std::complex<float> const *x, int_t const incx, std::complex<float> const b,
            std::complex<float> *y, int_t const incy) {
    WAGGLE_ZONE_FUNC();

    axpby(n, a, x, incx, b, y, incy, cscal, caxpy);
}

void zaxpby(int_t const n, std::complex<double> const a, std::complex<double> const *x, int_t const incx, std::complex<double> const b,
            std::complex<double> *y, int_t const incy) {
    WAGGLE_ZONE_FUNC();

    axpby(n, a, x, incx, b, y, incy, zscal, zaxpy);
}

EINSUMS_NAMESPACE_END(blas::vendor)
