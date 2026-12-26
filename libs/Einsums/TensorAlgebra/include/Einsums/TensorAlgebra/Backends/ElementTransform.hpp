//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <Einsums/Concepts/SubscriptChooser.hpp>
#include <Einsums/Concepts/TensorConcepts.hpp>
#include <Einsums/Hardware/CpuInfo.hpp>
#include <Einsums/Print.hpp>
#include <Einsums/Profile.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorAlgebra/Detail/Utilities.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <tuple>

EINSUMS_NAMESPACE_BEGIN(tensor_algebra)

template <CoreTensorConcept CType, typename UnaryOperator>
    requires requires {
        requires BasicTensorConcept<CType>;
        requires RankTensorConcept<CType>;
    }
auto element_transform(CType *C, UnaryOperator unary_opt) -> void {
    WAGGLE_ZONE_FUNC();
    using T               = typename CType::ValueType;
    constexpr size_t Rank = CType::Rank;

    detail::require_storage(*C, "element_transform");

    Stride<Rank> index_strides;
    size_t       elements = dims_to_strides(C->dims(), index_strides);

    EINSUMS_OMP_PARALLEL_FOR_IF(elements >= ::einsums::hardware::omp_min_parallel_elements())
    for (size_t item = 0; item < elements; item++) {
        size_t offset;
        sentinel_to_sentinels(item, index_strides, C->strides(), offset);

        T &target = C->data()[offset];

        target = unary_opt(target);
    }
}

template <CoreBasicTensorConcept CType, CoreBasicTensorConcept... MultiTensors, typename MultiOperator>
    requires requires { requires SameUnderlyingAndRank<CType, MultiTensors...>; }
auto element(MultiOperator multi_opt, CType *C, MultiTensors &...tensors) {
    WAGGLE_ZONE_FUNC();

    constexpr size_t Rank = CType::Rank;
    using T               = typename CType::ValueType;

    detail::require_storage(*C, "element");
    (detail::require_storage(tensors, "element"), ...);

    // Ensure the various tensors passed in are the same dimensionality
    if (((C->dims() != tensors.dims()) || ...)) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "element: at least one tensor does not have same dimensionality as destination");
    }

    Stride<Rank> index_strides;
    size_t       elements = dims_to_strides(C->dims(), index_strides);

    EINSUMS_OMP_PARALLEL_FOR_IF(elements >= ::einsums::hardware::omp_min_parallel_elements())
    for (size_t item = 0; item < elements; item++) {
        std::array<int64_t, Rank> index;

        sentinel_to_indices(item, index_strides, index);

        T &target_value = subscript_tensor(*C, index);

        target_value = multi_opt(target_value, subscript_tensor(tensors, index)...);
    }
}
EINSUMS_NAMESPACE_END(tensor_algebra)
