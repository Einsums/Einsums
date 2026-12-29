//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file DiisOptions.hpp
/// @brief What a graph node records of a DIIS accelerator: its options, and a pointer to it by type.

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Python/Annotations.hpp>

#include <complex>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <variant>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

/// @brief Which snapshot a full history lets go to make room for the newest.
/// @versionadded{2.0.0}
enum class APIARY_EXPOSE APIARY_MODULE("graph") DiisEviction : std::uint8_t{
    /// The one that has been held longest.
    Oldest,
    /// The one with the largest error norm, and the oldest of those that tie.
    LargestError,
};

/// The name of an eviction rule, as Python and saved graphs spell it.
/// @versionadded{2.0.0}
[[nodiscard]] constexpr std::string_view diis_eviction_name(DiisEviction evict) {
    return evict == DiisEviction::Oldest ? "oldest" : "largest_error";
}

/// The rule @p name spells, or nothing.
/// @versionadded{2.0.0}
[[nodiscard]] constexpr std::optional<DiisEviction> diis_eviction_from_name(std::string_view name) {
    for (DiisEviction const evict : {DiisEviction::Oldest, DiisEviction::LargestError}) {
        if (name == diis_eviction_name(evict)) {
            return evict;
        }
    }
    return std::nullopt;
}

/// How a @ref DiisAccelerator runs. The defaults are plain Pulay DIIS.
/// @versionadded{2.0.0}
struct DiisOptions {
    /// The most snapshots to hold. A history of 1 has nothing to extrapolate between, so it needs a nonzero @ref beta to do anything.
    int k{8};
    /// The conditioning guard's threshold, at least 0 and below 1; 0 turns the guard off.
    double rcond{0.0};
    /// The first step that extrapolates, counting from 0 and at least 1. The steps before it only collect snapshots.
    int start{1};
    /// Which snapshot a full history lets go.
    DiisEviction evict{DiisEviction::Oldest};
    /// Start the history over when the newest error norm is more than this many times the smallest since it was last started. Above 1; 0
    /// never does.
    double restart{0.0};
    /// How much of the extrapolated error to add to the extrapolated amplitudes. The amplitudes already hold their step, so 0 takes the
    /// whole step, -1 takes none of it, and alpha - 1 damps it by alpha.
    double beta{0.0};
};

template <typename T>
class DiisAccelerator;

/// An accelerator of any element type a graph takes. Null, whichever type it names, stands for none.
/// @versionadded{2.0.0}
using AnyDiisAccelerator =
    std::variant<std::shared_ptr<DiisAccelerator<float>>, std::shared_ptr<DiisAccelerator<double>>,
                 std::shared_ptr<DiisAccelerator<std::complex<float>>>, std::shared_ptr<DiisAccelerator<std::complex<double>>>>;

EINSUMS_NAMESPACE_END(compute_graph)
