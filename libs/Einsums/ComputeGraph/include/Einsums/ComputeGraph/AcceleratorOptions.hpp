//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file AcceleratorOptions.hpp
/// @brief What a graph node records of a convergence accelerator: its method, its options, and a pointer to it by type.

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Python/Annotations.hpp>

#include <complex>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <variant>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

/// @brief How a convergence accelerator turns its history into the next amplitudes.
/// @versionadded{2.0.0}
enum class APIARY_EXPOSE APIARY_MODULE("graph") AcceleratorMethod : std::uint8_t{
    /// Pulay's DIIS; see @ref DiisAccelerator.
    Diis,
    /// The conjugate residual method with optimal trial vectors; see @ref CropAccelerator.
    Crop,
};

/// The name of a method, as Python and saved graphs spell it.
/// @versionadded{2.0.0}
[[nodiscard]] constexpr std::string_view accelerator_method_name(AcceleratorMethod method) {
    return method == AcceleratorMethod::Diis ? "diis" : "crop";
}

/// The method @p name spells, or nothing.
/// @versionadded{2.0.0}
[[nodiscard]] constexpr std::optional<AcceleratorMethod> accelerator_method_from_name(std::string_view name) {
    for (AcceleratorMethod const method : {AcceleratorMethod::Diis, AcceleratorMethod::Crop}) {
        if (name == accelerator_method_name(method)) {
            return method;
        }
    }
    return std::nullopt;
}

/// @brief Which snapshot a full history lets go to make room for the newest.
/// @versionadded{2.0.0}
enum class APIARY_EXPOSE APIARY_MODULE("graph") AcceleratorEviction : std::uint8_t{
    /// The one that has been held longest.
    Oldest,
    /// The one with the largest error norm, and the oldest of those that tie.
    LargestError,
};

/// The name of an eviction rule, as Python and saved graphs spell it.
/// @versionadded{2.0.0}
[[nodiscard]] constexpr std::string_view accelerator_eviction_name(AcceleratorEviction evict) {
    return evict == AcceleratorEviction::Oldest ? "oldest" : "largest_error";
}

/// The rule @p name spells, or nothing.
/// @versionadded{2.0.0}
[[nodiscard]] constexpr std::optional<AcceleratorEviction> accelerator_eviction_from_name(std::string_view name) {
    for (AcceleratorEviction const evict : {AcceleratorEviction::Oldest, AcceleratorEviction::LargestError}) {
        if (name == accelerator_eviction_name(evict)) {
            return evict;
        }
    }
    return std::nullopt;
}

/// How an @ref Accelerator runs, whatever its method. The defaults are plain Pulay DIIS.
/// @versionadded{2.0.0}
struct AcceleratorOptions {
    /// The most snapshots to hold. A history of 1 has nothing to extrapolate between, so it needs a nonzero @ref beta to do anything.
    /// CROP needs fewer than DIIS, and 3 is its usual number.
    int k{8};
    /// The conditioning guard's threshold, at least 0 and below 1; 0 turns the guard off.
    double rcond{0.0};
    /// The first step that extrapolates, counting from 0 and at least 1. The steps before it only collect snapshots.
    int start{1};
    /// Which snapshot a full history lets go.
    AcceleratorEviction evict{AcceleratorEviction::Oldest};
    /// Start the history over when the newest error norm is more than this many times the smallest since it was last started. Above 1; 0
    /// never does.
    double restart{0.0};
    /// How much of the extrapolated error to add to the extrapolated amplitudes. The amplitudes already hold their step, so 0 takes the
    /// whole step, -1 takes none of it, and alpha - 1 damps it by alpha.
    double beta{0.0};
};

template <typename T>
class Accelerator;

/// An accelerator of any element type a graph takes. Null, whichever type it names, stands for none.
/// @versionadded{2.0.0}
using AnyAccelerator = std::variant<std::shared_ptr<Accelerator<float>>, std::shared_ptr<Accelerator<double>>,
                                    std::shared_ptr<Accelerator<std::complex<float>>>, std::shared_ptr<Accelerator<std::complex<double>>>>;

EINSUMS_NAMESPACE_END(compute_graph)
