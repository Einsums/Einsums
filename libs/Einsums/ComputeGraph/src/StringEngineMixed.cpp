//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The string einsum engine for operands whose element types differ. See StringEngine.hpp. Apart from
// StringEngine.cpp so that the two compile side by side.

#include "StringEngine.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::dispatch)

EINSUMS_MIXED_ENGINES(template)

EINSUMS_NAMESPACE_END(compute_graph::dispatch)
