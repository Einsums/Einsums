//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The string einsum engine for operands of one element type. See StringEngine.hpp.

#include "StringEngine.hpp"

EINSUMS_NAMESPACE_BEGIN(packed_gemm)

#define EINSUMS_INSTANTIATE_PACKED_ENGINE(T) EINSUMS_PACKED_ENGINE(template, T)
EINSUMS_CG_ELEMENT_TYPES(EINSUMS_INSTANTIATE_PACKED_ENGINE)
#undef EINSUMS_INSTANTIATE_PACKED_ENGINE

EINSUMS_NAMESPACE_END(packed_gemm)

EINSUMS_NAMESPACE_BEGIN(compute_graph::dispatch)

#define EINSUMS_INSTANTIATE_STRING_ENGINE(T) EINSUMS_STRING_ENGINE(template, T)
EINSUMS_CG_ELEMENT_TYPES(EINSUMS_INSTANTIATE_STRING_ENGINE)
#undef EINSUMS_INSTANTIATE_STRING_ENGINE

EINSUMS_NAMESPACE_END(compute_graph::dispatch)
