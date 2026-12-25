//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The decomposition headers with no other Einsums header before them. They called rmsd without including
// it, so a caller who did not happen to include it first could not compile them.

#include <Einsums/Decomposition/CP.hpp>
#include <Einsums/Decomposition/StringSpec/CP.hpp>
#include <Einsums/Decomposition/StringSpec/Tucker.hpp>
#include <Einsums/Decomposition/Tucker.hpp>

#include <cmath>
#include <cstddef>
#include <tuple>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;

TEST_CASE("Decomposition headers need no other include", "[decomposition]") {
    Tensor<double, 3> tensor("tensor", 3, 4, 2);
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            for (std::size_t k = 0; k < 2; ++k) {
                tensor(i, j, k) = 1.0 / static_cast<double>(1 + i + 2 * j + 3 * k);
            }
        }
    }

    // At full rank the orthogonal iteration reproduces the tensor.
    std::vector<std::size_t> ranks{3, 4, 2};
    auto const               check = [&](auto const &rebuilt) {
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {
                for (std::size_t k = 0; k < 2; ++k) {
                    CHECK(std::abs(rebuilt(i, j, k) - tensor(i, j, k)) < 1e-12);
                }
            }
        }
    };
    auto const [core, factors] = decomposition::tucker_ho_oi(tensor, ranks);
    check(decomposition::tucker_reconstruct(core, factors));
    auto const [string_core, string_factors] = decomposition::string_spec::tucker_ho_oi(tensor, ranks);
    check(decomposition::string_spec::tucker_reconstruct(string_core, string_factors));
}
