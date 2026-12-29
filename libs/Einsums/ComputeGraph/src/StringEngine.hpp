//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/**
 * @file StringEngine.hpp
 * @brief The string einsum engine on runtime-rank views, compiled once for the whole library.
 *
 * Every caller in the library hands @ref string_einsum and @ref mixed_string_einsum the same view
 * types. Including this header makes a caller link the instantiations in StringEngine.cpp and
 * StringEngineMixed.cpp, where StringDispatch.hpp alone would have it compile the engine again.
 */

#include <Einsums/ComputeGraph/Detail/CommonTensorTypes.hpp>
#include <Einsums/ComputeGraph/StringDispatch.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/PackedGemm/PackedGemm.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>

#include <complex>
#include <string>
#include <vector>

/// @ref string_einsum for one element type.
#define EINSUMS_STRING_ENGINE(PREFIX, T)                                                                                                   \
    PREFIX void string_einsum<RuntimeTensorView<T>, RuntimeTensorView<T>, RuntimeTensorView<T>>(                                           \
        ParsedEinsumSpec const &, T, RuntimeTensorView<T> *, T, RuntimeTensorView<T> const &, RuntimeTensorView<T> const &, bool, bool,    \
        std::vector<std::string> const *, packed_gemm::ContractionSite *);

/// The packed engine @ref string_einsum hands a contraction to, for a caller that times it alone.
#define EINSUMS_PACKED_ENGINE(PREFIX, T)                                                                                                   \
    PREFIX bool try_packed_gemm<RuntimeTensorView<T>, RuntimeTensorView<T>, RuntimeTensorView<T>>(                                         \
        ContractionSpec const &, T, RuntimeTensorView<T> *, T, RuntimeTensorView<T> const &, RuntimeTensorView<T> const &, bool,           \
        ContractionSite *);

/// @ref mixed_string_einsum for one triple of element types.
#define EINSUMS_MIXED_ENGINE(PREFIX, TC, TA, TB)                                                                                           \
    PREFIX void mixed_string_einsum<RuntimeTensorView<TA>, RuntimeTensorView<TB>, RuntimeTensorView<TC>>(                                  \
        ParsedEinsumSpec const &, TC, RuntimeTensorView<TC> *, detail::PromoteT<TA, TB>, RuntimeTensorView<TA> const &,                    \
        RuntimeTensorView<TB> const &, bool, bool, std::vector<std::string> const *);

/// Every mixed triple with the real output @p TC, whose operands must then be real. @p TO is the other real type.
#define EINSUMS_MIXED_ENGINE_REAL(PREFIX, TC, TO)                                                                                          \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TC, TO)                                                                                               \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TO, TC)                                                                                               \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TO, TO)

/// Every mixed triple with the complex output @p TC. @p TO is the other complex type.
#define EINSUMS_MIXED_ENGINE_COMPLEX(PREFIX, TC, TO)                                                                                       \
    EINSUMS_MIXED_ENGINE_COMPLEX_A(PREFIX, TC, float, TC, TO)                                                                              \
    EINSUMS_MIXED_ENGINE_COMPLEX_A(PREFIX, TC, double, TC, TO)                                                                             \
    EINSUMS_MIXED_ENGINE_COMPLEX_A(PREFIX, TC, TO, TC, TO)                                                                                 \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TC, float)                                                                                            \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TC, double)                                                                                           \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TC, TO)
#define EINSUMS_MIXED_ENGINE_COMPLEX_A(PREFIX, TC, TA, TB1, TB2)                                                                           \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TA, float)                                                                                            \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TA, double)                                                                                           \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TA, TB1)                                                                                              \
    EINSUMS_MIXED_ENGINE(PREFIX, TC, TA, TB2)

/// Every mixed triple the engine accepts.
#define EINSUMS_MIXED_ENGINES(PREFIX)                                                                                                      \
    EINSUMS_MIXED_ENGINE_REAL(PREFIX, float, double)                                                                                       \
    EINSUMS_MIXED_ENGINE_REAL(PREFIX, double, float)                                                                                       \
    EINSUMS_MIXED_ENGINE_COMPLEX(PREFIX, std::complex<float>, std::complex<double>)                                                        \
    EINSUMS_MIXED_ENGINE_COMPLEX(PREFIX, std::complex<double>, std::complex<float>)

EINSUMS_NAMESPACE_BEGIN(packed_gemm)

#define EINSUMS_EXTERN_PACKED_ENGINE(T) EINSUMS_PACKED_ENGINE(extern template, T)
EINSUMS_CG_ELEMENT_TYPES(EINSUMS_EXTERN_PACKED_ENGINE)
#undef EINSUMS_EXTERN_PACKED_ENGINE

EINSUMS_NAMESPACE_END(packed_gemm)

EINSUMS_NAMESPACE_BEGIN(compute_graph::dispatch)

#define EINSUMS_EXTERN_STRING_ENGINE(T) EINSUMS_STRING_ENGINE(extern template, T)
EINSUMS_CG_ELEMENT_TYPES(EINSUMS_EXTERN_STRING_ENGINE)
#undef EINSUMS_EXTERN_STRING_ENGINE

EINSUMS_MIXED_ENGINES(extern template)

EINSUMS_NAMESPACE_END(compute_graph::dispatch)
