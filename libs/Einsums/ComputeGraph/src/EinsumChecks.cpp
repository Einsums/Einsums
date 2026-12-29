//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The checks every cg::einsum runs on its operands' shapes. They read only ranks and axis lengths, so
// they are compiled here once and not in each caller for each combination of tensor types.

#include <Einsums/ComputeGraph/Operations.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

namespace {

/// Every index name must denote ONE size wherever it appears. Checking at
/// capture (and on the eager path) puts the failure in the user's own stack
/// frame with names attached, instead of a garbage-dimension BLAS error, or
/// silent corruption, at execute time.
void validate_einsum_dims(ParsedEinsumSpec const &parsed, EinsumOperandShape const &A, EinsumOperandShape const &B,
                          EinsumOperandShape const &C) {
    // A handful of letters, so a flat table searched linearly: a hash map here allocated a node per
    // letter on every eager call, which for a small contraction cost more than its arithmetic.
    struct Extent {
        std::string_view letter;
        size_t           dim;
        char             who;
    };
    constexpr size_t            kInline = 24;
    std::array<Extent, kInline> inline_sizes{};
    std::vector<Extent>         spill;
    size_t                      count = 0;
    auto const                  find  = [&](std::string_view letter) -> Extent const                   *{
        for (size_t i = 0; i < std::min(count, kInline); ++i) {
            if (inline_sizes[i].letter == letter) {
                return &inline_sizes[i];
            }
        }
        for (auto const &e : spill) {
            if (e.letter == letter) {
                return &e;
            }
        }
        return nullptr;
    };

    auto scan = [&](std::vector<std::string> const &idx, EinsumOperandShape const &t, char who) {
        for (size_t d = 0; d < idx.size() && d < t.rank; d++) {
            size_t const dim = t.dim(d);
            if (Extent const *seen = find(idx[d])) {
                if (seen->dim != dim) {
                    EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                            "cg::einsum: index '{}' spans {} elements in operand {} but {} in operand {} - the operand "
                                            "shapes disagree for spec '{}'",
                                            idx[d], seen->dim, seen->who, dim, who, parsed.raw);
                }
                continue;
            }
            Extent const entry{std::string_view{idx[d]}, dim, who};
            if (count < kInline) {
                inline_sizes[count] = entry;
            } else {
                spill.push_back(entry);
            }
            ++count;
        }
    };
    scan(parsed.a_indices, A, 'A');
    scan(parsed.b_indices, B, 'B');
    scan(parsed.c_indices, C, 'C');

    // A permutation operator swaps output axes, so every axis it names has to be
    // the same length. Checked here, where the letter-to-extent map already
    // exists, rather than at parse time, which sees no tensors. The parser has
    // already established that each letter is an output index appearing once.
    for (auto const &op : parsed.operators) {
        auto const letters = op.letters();
        for (std::size_t i = 1; i < letters.size(); ++i) {
            Extent const *first = find(std::string_view{letters[0]});
            Extent const *other = find(std::string_view{letters[i]});
            if (first == nullptr || other == nullptr || first->dim == other->dim) {
                continue;
            }
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "cg::einsum: operator '{}' permutes index '{}' ({} elements) with '{}' ({} elements) - a "
                                    "permutation operator requires equal extents, for spec '{}'",
                                    op.render(), letters[0], first->dim, letters[i], other->dim, parsed.raw);
        }
    }
}

} // namespace

void check_einsum_shapes(ParsedEinsumSpec const &parsed, EinsumOperandShape const &A, EinsumOperandShape const &B,
                         EinsumOperandShape const &C, bool &conj_a, bool &conj_b) {
    // Each operand's rank has to match its index count. Checked for every spec, however it was built: a spec
    // that arrives as data (Python, a pass) is the common case, and a rank-3 A under "ij <- ik ; kj" otherwise
    // runs to completion reading the wrong elements.
    std::size_t const a_rank = A.rank;
    std::size_t const b_rank = B.rank;
    std::size_t const c_rank = C.rank;
    if (a_rank != parsed.a_indices.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::einsum: operand A has rank {} but spec '{}' gives A {} indices", a_rank,
                                parsed.raw, parsed.a_indices.size());
    }
    if (b_rank != parsed.b_indices.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::einsum: operand B has rank {} but spec '{}' gives B {} indices", b_rank,
                                parsed.raw, parsed.b_indices.size());
    }
    // Scalar-output convention: an empty C (``" <- i ; i"``) accepts a rank-0 or a rank-1 single-element tensor.
    if (parsed.c_indices.empty() ? c_rank > 1 : c_rank != parsed.c_indices.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::einsum: operand C has rank {} but spec '{}' gives C {} indices", c_rank,
                                parsed.raw, parsed.c_indices.size());
    }

    // A ``conj(...)`` wrapper in the spec ORs with the conj_a / conj_b kwargs. Conjugating a real operand
    // is the identity, so its flag is dropped here: the recorded node and every pass that declines a
    // conjugated contraction then see the plain contraction it is.
    conj_a = A.is_complex && (conj_a || parsed.conj_a);
    conj_b = B.is_complex && (conj_b || parsed.conj_b);

    validate_einsum_dims(parsed, A, B, C);
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
