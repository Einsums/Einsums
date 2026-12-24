//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <Einsums/Assert.hpp>
#include <Einsums/BLAS/Types.hpp>
#include <Einsums/HPTT/HPTT.hpp>
#include <Einsums/HPTT/HPTTTypes.hpp>

#include <algorithm>
#include <cctype>
#include <complex>

#ifdef _OPENMP
#    include <omp.h>
#endif

#ifndef FC_SYMBOL
#    define FC_SYMBOL 2
#endif

#if FC_SYMBOL == 1
/* Mangling for Fortran global symbols without underscores. */
#    define FC_GLOBAL(name, NAME) name
#elif FC_SYMBOL == 2
/* Mangling for Fortran global symbols with underscores. */
#    define FC_GLOBAL(name, NAME) name##_
#elif FC_SYMBOL == 3
/* Mangling for Fortran global symbols without underscores. */
#    define FC_GLOBAL(name, NAME) NAME
#elif FC_SYMBOL == 4
/* Mangling for Fortran global symbols with underscores. */
#    define FC_GLOBAL(name, NAME) NAME##_
#endif

EINSUMS_NAMESPACE_BEGIN(blas::vendor)

inline bool lsame(char ca, char cb) {
    return std::tolower(ca) == std::tolower(cb);
}

/// The length of the work array a LAPACK workspace query asked for. Some versions answer 0 for an empty matrix, then
/// reject a work array that short or write to its first element.
template <typename T>
int_t workspace_size(T const &query) {
    return std::max(int_t{1}, static_cast<int_t>(std::real(query)));
}

enum class OrderMajor { Column, Row, C = Row, Fortran = Column };

// OrderMajor indicates the order of the input matrix. C is Row, Fortran is Column
template <OrderMajor Order, typename T>
void transpose(int_t m, int_t n, T const *in, int_t ldin, T *out, int_t ldout) {
    if (in == nullptr || out == nullptr) {
        return;
    }
    EINSUMS_ASSERT(m >= 0);
    EINSUMS_ASSERT(n >= 0);

    int    perm[]    = {1, 0};
    size_t size_in[] = {static_cast<unsigned long>(m), static_cast<unsigned long>(n)}, outer_size_in[2], outer_size_out[2];
    if constexpr (Order == OrderMajor::Row) {
        outer_size_in[0]  = static_cast<unsigned long>(m);
        outer_size_in[1]  = static_cast<unsigned long>(ldin);
        outer_size_out[0] = static_cast<unsigned long>(n);
        outer_size_out[1] = static_cast<unsigned long>(ldout);
    } else {
        outer_size_in[0]  = static_cast<unsigned long>(ldin);
        outer_size_in[1]  = static_cast<unsigned long>(n);
        outer_size_out[0] = static_cast<unsigned long>(ldout);
        outer_size_out[1] = static_cast<unsigned long>(m);
    }

#ifdef _OPENMP
    int const threads = omp_get_max_threads();
#else
    int const threads = 1;
#endif
    auto plan = hptt::create_plan(perm, 2, T{1.0}, in, size_in, outer_size_in, T{0.0}, out, outer_size_out, hptt::ESTIMATE, threads, {},
                                  Order == OrderMajor::Row);

    plan->execute();
}

template <OrderMajor Order, typename T, typename Alloc1>
void transpose(int_t m, int_t n, std::vector<T, Alloc1> const &in, int_t ldin, T *out, int_t ldout) {
    transpose<Order>(m, n, in.data(), ldin, out, ldout);
}

template <OrderMajor Order, typename T, typename Alloc2>
void transpose(int_t m, int_t n, T const *in, int_t ldin, std::vector<T, Alloc2> &out, int_t ldout) {
    transpose<Order>(m, n, in, ldin, out.data(), ldout);
}

template <OrderMajor Order, typename T, typename Alloc1, typename Alloc2>
void transpose(int_t m, int_t n, std::vector<T, Alloc1> const &in, int_t ldin, std::vector<T, Alloc2> &out, int_t ldout) {
    transpose<Order>(m, n, in.data(), ldin, out.data(), ldout);
}
EINSUMS_NAMESPACE_END(blas::vendor)
