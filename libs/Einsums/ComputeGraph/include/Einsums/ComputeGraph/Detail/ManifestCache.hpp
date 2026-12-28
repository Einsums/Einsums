//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file ManifestCache.hpp
/// @brief The manifest a graph last built, with what it was built from.

#include <Einsums/ComputeGraph/InterfaceManifest.hpp>
#include <Einsums/ComputeGraphTypes/Enums.hpp>
#include <Einsums/ComputeGraphTypes/Ids.hpp>
#include <Einsums/ComputeGraphTypes/Spaces.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/PackedGemm/ContractionKey.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/**
 * @brief The manifest @ref Graph::manifest last built, and a copy of everything it read.
 *
 * A bind needs the manifest and a rebinding loop changes none of what it says, so it is kept.
 * Whether it still holds is decided by comparing the inputs themselves, not a version counter:
 * several edits to a handle move no counter, and one of those would leave a counter vouching for a
 * manifest that is wrong. A field the build starts to read has to be added here.
 *
 * Two kinds of manifest are never kept. A control-flow node's uses are found by the addresses its
 * body names, and slots that share a name are folded by the storage they stand on; neither is among
 * the inputs below.
 */
struct ManifestCache {
    /// What the build reads of one handle. For a handle that is no entry, only the first four.
    struct HandleInputs {
        TensorId id{0};
        TensorId aliases{0};
        bool     is_intermediate{false};
        bool     withheld{false}; ///< Backed, or LU pivots: never an entry.

        bool                     spaces_inferred{false};
        TensorOwnership          ownership{TensorOwnership::Graph};
        packed_gemm::ScalarType  dtype{packed_gemm::ScalarType::Unknown};
        std::size_t              rank{0};
        std::string              name; ///< The interface name: the pinned one where a bind pinned it.
        std::vector<std::size_t> dims;
        std::vector<std::string> dim_symbols;
        std::vector<SpaceId>     spaces;
        std::vector<std::string> space_names; ///< As the registry spelled @ref spaces.
    };

    /// The manifest, or null when none is kept.
    std::shared_ptr<InterfaceManifest const> contract;

    std::vector<HandleInputs>              handles;   ///< In the registry's iteration order.
    std::vector<TensorId>                  operands;  ///< Per node: input count, inputs, output count, outputs.
    std::unordered_map<TensorId, TensorId> redirects; ///< The slot redirects.
};

EINSUMS_NAMESPACE_END(compute_graph::detail)
