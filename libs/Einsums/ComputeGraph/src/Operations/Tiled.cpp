//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The tiled operations, compiled once per element type. Their bodies are in TiledRuntimeEinsum.hpp and
// TiledRuntimeElementwise.hpp, which TiledExpansion also draws on.

#include <Einsums/ComputeGraph/Detail/CommonTensorTypes.hpp>
#include <Einsums/ComputeGraph/Detail/ErasedTiledOperations.hpp>
#include <Einsums/ComputeGraph/Detail/TiledRuntimeEinsum.hpp>
#include <Einsums/ComputeGraph/Detail/TiledRuntimeElementwise.hpp>
#include <Einsums/ComputeGraph/EinsumSpec.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/Tensor/TiledTensor.hpp>

#include <algorithm>
#include <complex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

std::vector<::einsums::IndexSpace> index_spaces_of(std::vector<std::vector<std::pair<int, int>>> const &ranges) {
    std::vector<::einsums::IndexSpace> spaces;
    spaces.reserve(ranges.size());
    for (auto const &axis : ranges) {
        spaces.emplace_back(axis);
    }
    return spaces;
}

std::string misaligned_reduction_letter(std::vector<std::string> const &aidx, std::vector<std::vector<int>> const &a_sizes,
                                        std::vector<std::string> const &bidx, std::vector<std::vector<int>> const &b_sizes) {
    std::vector<std::pair<std::string, std::vector<int> const *>> seen;
    auto const absorb = [&](std::vector<std::string> const &idx, std::vector<std::vector<int>> const &sizes) -> std::string {
        for (std::size_t ax = 0; ax < idx.size(); ++ax) {
            auto const it = std::ranges::find_if(seen, [&](auto const &s) { return s.first == idx[ax]; });
            if (it == seen.end()) {
                seen.emplace_back(idx[ax], &sizes[ax]);
            } else if (*it->second != sizes[ax]) {
                return idx[ax];
            }
        }
        return {};
    };
    if (auto bad = absorb(aidx, a_sizes); !bad.empty()) {
        return bad;
    }
    return absorb(bidx, b_sizes);
}

template <typename T>
T tiled_returning_dot(TiledRuntimeTensor<T> const &A, TiledRuntimeTensor<T> const &B) {
    return linear_algebra::dot(A, B);
}

template <typename AType>
RemoveViewT<AType> tiled_returning_pow(AType const &A, RemoveComplexT<typename AType::ValueType> alpha,
                                       RemoveComplexT<typename AType::ValueType> cutoff) {
    return linear_algebra::pow(A, alpha, cutoff);
}

template <bool ComputeEigenvectors, typename AType>
auto tiled_returning_syev(AType const &A) -> std::tuple<RemoveViewT<AType>, BasicTensorLike<AType, typename AType::ValueType, 1>> {
    return linear_algebra::syev<ComputeEigenvectors>(A);
}

#define EINSUMS_TILED_OPERATIONS(T)                                                                                                        \
    template EINSUMS_EXPORT void tiled_scale<T>(T, TiledRuntimeTensor<T> *);                                                               \
    template EINSUMS_EXPORT void tiled_conj<T>(TiledRuntimeTensor<T> *);                                                                   \
    template EINSUMS_EXPORT void tiled_real<RemoveComplexT<T>, T>(TiledRuntimeTensor<T> const &, TiledRuntimeTensor<RemoveComplexT<T>> *); \
    template EINSUMS_EXPORT void tiled_imag<RemoveComplexT<T>, T>(TiledRuntimeTensor<T> const &, TiledRuntimeTensor<RemoveComplexT<T>> *); \
    template EINSUMS_EXPORT void tiled_abs<RemoveComplexT<T>, T>(TiledRuntimeTensor<T> const &, TiledRuntimeTensor<RemoveComplexT<T>> *);  \
    template EINSUMS_EXPORT void tiled_axpy<T>(T, TiledRuntimeTensor<T> const &, TiledRuntimeTensor<T> *);                                 \
    template EINSUMS_EXPORT void tiled_direct_division<T>(T, TiledRuntimeTensor<T> const &, TiledRuntimeTensor<T> const &, T,              \
                                                          TiledRuntimeTensor<T> *);                                                        \
    template EINSUMS_EXPORT void tiled_permute<T>(ParsedPermuteSpec const &, T, TiledRuntimeTensor<T> *, T,                                \
                                                  TiledRuntimeTensor<T> const &);                                                          \
    template EINSUMS_EXPORT T    tiled_dot<false, T>(TiledRuntimeTensor<T> const &, TiledRuntimeTensor<T> const &);                        \
    template EINSUMS_EXPORT T    tiled_dot<true, T>(TiledRuntimeTensor<T> const &, TiledRuntimeTensor<T> const &);                         \
    template EINSUMS_EXPORT T    tiled_trace<T>(TiledRuntimeTensor<T> const &);                                                            \
    template EINSUMS_EXPORT RemoveComplexT<T> tiled_norm<T>(linear_algebra::Norm, TiledRuntimeTensor<T> const &);                          \
    template EINSUMS_EXPORT T                 tiled_returning_dot<T>(TiledRuntimeTensor<T> const &, TiledRuntimeTensor<T> const &);        \
    template EINSUMS_EXPORT TiledTensor<T, 2> tiled_returning_pow<TiledTensor<T, 2>>(TiledTensor<T, 2> const &, RemoveComplexT<T>,         \
                                                                                     RemoveComplexT<T>);                                   \
    template EINSUMS_EXPORT TiledTensor<T, 2> tiled_returning_pow<TiledTensorView<T, 2>>(TiledTensorView<T, 2> const &, RemoveComplexT<T>, \
                                                                                         RemoveComplexT<T>);                               \
    EINSUMS_TILED_EINSUM_KERNELS(template EINSUMS_EXPORT, T)

EINSUMS_CG_ELEMENT_TYPES(EINSUMS_TILED_OPERATIONS)
#undef EINSUMS_TILED_OPERATIONS

#define EINSUMS_TILED_SYMMETRIC(T)                                                                                                         \
    template EINSUMS_EXPORT void tiled_syev<false, T>(TiledRuntimeTensor<T> *, TiledRuntimeTensor<T> *);                                   \
    template EINSUMS_EXPORT void tiled_syev<true, T>(TiledRuntimeTensor<T> *, TiledRuntimeTensor<T> *);                                    \
    template EINSUMS_EXPORT auto tiled_returning_syev<false, TiledTensor<T, 2>>(TiledTensor<T, 2> const &)                                 \
        -> std::tuple<TiledTensor<T, 2>, BasicTensorLike<TiledTensor<T, 2>, T, 1>>;                                                        \
    template EINSUMS_EXPORT auto tiled_returning_syev<true, TiledTensor<T, 2>>(TiledTensor<T, 2> const &)                                  \
        -> std::tuple<TiledTensor<T, 2>, BasicTensorLike<TiledTensor<T, 2>, T, 1>>;

EINSUMS_CG_REAL_ELEMENT_TYPES(EINSUMS_TILED_SYMMETRIC)
#undef EINSUMS_TILED_SYMMETRIC

template EINSUMS_EXPORT void tiled_heev<false, std::complex<float>>(TiledRuntimeTensor<std::complex<float>> *, TiledRuntimeTensor<float> *);
template EINSUMS_EXPORT void tiled_heev<true, std::complex<float>>(TiledRuntimeTensor<std::complex<float>> *, TiledRuntimeTensor<float> *);
template EINSUMS_EXPORT void tiled_heev<false, std::complex<double>>(TiledRuntimeTensor<std::complex<double>> *,
                                                                     TiledRuntimeTensor<double> *);
template EINSUMS_EXPORT void tiled_heev<true, std::complex<double>>(TiledRuntimeTensor<std::complex<double>> *,
                                                                    TiledRuntimeTensor<double> *);

EINSUMS_NAMESPACE_END(compute_graph::detail)
