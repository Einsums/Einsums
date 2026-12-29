//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file ReferenceEinsum.hpp
/// @brief A deliberately naive einsum and permute, for tests to check the real ones against.
///
/// The library has two einsum engines, and a test that compares one of them with the other, or
/// the string engine's eager path with its own graph replay, checks an engine against itself. This
/// is the oracle instead: nested loops over every assignment of the index letters, element access
/// through the strides, no fast paths, no BLAS, and its own spec parser. It shares no code with
/// either engine, so a bug in one of them cannot hide behind the same code here. It is slow on
/// purpose; keep the tensors small.
///
/// The loops are compiled once, in src/ReferenceEinsum.cpp of the testing library, which every test links.
///
/// Every form returns its result as a ReferenceResult, which carries each element's rounding bound;
/// none writes into a caller's tensor. Compare with ``require_tensors_close(got, ref)`` or
/// ``CHECK_THAT(got, close_to(ref))``, which take the tolerance from that bound. A start value C0 may
/// itself be a ReferenceResult, so a multi-step computation is a chain whose bound grows with it.
///
/// Semantics, for C = c_pf * C0 + ab_pf * sum A * B:
///
/// - A letter that appears in C is a free index; every other letter is summed.
/// - A letter repeated within one input takes that input's diagonal.
/// - A letter present in only one input and absent from C is summed over that input alone.
/// - A zero extent is valid: a summed zero extent makes the sum empty, so C = c_pf * C0; a free zero
///   extent leaves C with no elements.
/// - c_pf == 0 ignores C0, as BLAS ignores C when beta == 0.
/// - A letter repeated in C writes only C's diagonal along those axes. As in the engines' generic
///   loops, every element of C is first scaled by c_pf (zeroed when c_pf == 0), and the diagonal
///   then accumulates ab_pf * sum.
///
/// Specs are written as ``"ij <- ik ; kj"`` or ``"ik ; kj -> ij"``. An operand's letters are single
/// characters, or comma-separated names for multi-character indices (``"mu,nu <- mu,rho ; rho,nu"``).
/// Operators such as ``conj(...)`` or the antisymmetrizers are not part of the grammar; pass
/// conjugation as the flags.

#include <Einsums/Config.hpp>

#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(testing)

/// The index names of the three operands of one spec, as the reference parses it.
struct ReferenceSpec {
    std::vector<std::string> c, a, b;
};

namespace detail {

/// The type a contraction of A with B is summed in: complex if either is complex, at the wider of
/// the two precisions. Written out here rather than taken from the library, so a mistake in the
/// library's rule cannot hide behind the same rule in its oracle.
template <typename TA, typename TB>
struct Accumulator {
  private:
    template <typename T>
    struct Real {
        using type = T;
    };
    template <typename T>
    struct Real<std::complex<T>> {
        using type = T;
    };
    template <typename T>
    static constexpr bool complex = !std::is_same_v<typename Real<T>::type, T>;
    using RA                      = typename Real<TA>::type;
    using RB                      = typename Real<TB>::type;
    using R                       = std::conditional_t<(sizeof(RA) >= sizeof(RB)), RA, RB>;

  public:
    using type = std::conditional_t<complex<TA> || complex<TB>, std::complex<R>, R>;
};

template <typename TA, typename TB>
using AccumulatorT = typename Accumulator<TA, TB>::type;

} // namespace detail

/// Parse a spec into the index names of C, A and B.
ReferenceSpec parse_reference_spec(std::string_view spec);

namespace detail {

/// The type a reference value is formed in: complex<double> if complex, else double, so the oracle's
/// own rounding is negligible next to a float32 computation's.
template <typename T>
using WideT = std::conditional_t<IsComplexV<T>, std::complex<double>, double>;

} // namespace detail

/**
 * @brief An oracle's value together with the rounding bound a correct computation of it must meet.
 *
 * A computed sum of K terms is within about K u sum|term| of the exact sum, whatever order it was
 * added in, where u is the unit roundoff of the arithmetic. A result that cancels to near zero is
 * therefore only as accurate as its terms are large, and a tolerance relative to the result cannot
 * say so. This carries, per element, the magnitude of the terms that went into it (the same
 * computation over the operands' absolute values) and the number of products along the way, and
 * @ref compare_tensors turns them into the bound for the type under test.
 *
 * It exposes ``impl()`` and ``ValueType``, so it can be an operand of the next reference call: the
 * magnitudes and term counts then carry through the chain. Storage is column-major.
 */
template <typename T>
class ReferenceResult {
  public:
    using ValueType = T;

    ReferenceResult() = default;
    explicit ReferenceResult(std::vector<std::size_t> dims);

    /// The reference values. The view is writable only because TensorImpl has no const form.
    [[nodiscard]] einsums::detail::TensorImpl<T> impl() const { return {const_cast<T *>(_value.data()), _dims, false}; }
    /// The magnitude of the terms summed into each element, laid out as @ref impl.
    [[nodiscard]] einsums::detail::TensorImpl<double> magnitude() const { return {const_cast<double *>(_magnitude.data()), _dims, false}; }
    /// The number of products summed into each element along the whole chain.
    [[nodiscard]] std::size_t                     terms() const { return _terms; }
    [[nodiscard]] std::vector<std::size_t> const &dims() const { return _dims; }
    [[nodiscard]] std::size_t                     rank() const { return _dims.size(); }

    /**
     * @brief The values as a new tensor, for a test that builds an input with the oracle.
     *
     * ``auto half = ref.to_tensor<Tensor<double, 3>>("half")`` or ``to_tensor<RuntimeTensor<float>>``:
     * a static-rank tensor of the same rank or a runtime tensor, each element converted to its type.
     * Compare a result with @ref close_to instead; this is for feeding values to the code under test.
     */
    template <typename TensorType>
    [[nodiscard]] TensorType to_tensor(std::string name) const {
        auto out = [&] {
            if constexpr (std::is_constructible_v<TensorType, std::string, std::vector<std::size_t>, bool>) {
                return TensorType(std::move(name), _dims, false);
            } else {
                static_assert(requires { TensorType::Rank; }, "to_tensor needs a static-rank or runtime tensor type");
                if (_dims.size() != TensorType::Rank) {
                    EINSUMS_THROW_EXCEPTION(RankError, "to_tensor: the reference has rank {} but the tensor type has rank {}", _dims.size(),
                                            TensorType::Rank);
                }
                return [&]<std::size_t... I>(std::index_sequence<I...>) {
                    return TensorType(std::move(name), _dims[I]...);
                }(std::make_index_sequence<TensorType::Rank>{});
            }
        }();
        using V                       = typename TensorType::ValueType;
        auto                     dest = out.impl();
        std::size_t              flat = 0;
        std::vector<std::size_t> index(_dims.size(), 0);
        for (std::size_t n = 0; n < _value.size(); ++n) {
            std::size_t off = 0;
            for (std::size_t d = 0; d < index.size(); ++d) {
                off += index[d] * dest.stride(static_cast<int>(d));
            }
            dest.data()[off] = static_cast<V>(_value[flat++]);
            for (std::size_t d = 0; d < index.size(); ++d) {
                if (++index[d] < _dims[d]) {
                    break;
                }
                index[d] = 0;
            }
        }
        return out;
    }

    /**
     * @brief The block of extents @p extents starting at @p start, with its magnitudes and term count.
     *
     * For a result that holds only part of the output, such as one rank's tile of a distributed
     * tensor: ``require_tensors_close(local, ref.block({row0, col0}, {rows, cols}))``.
     */
    [[nodiscard]] ReferenceResult block(std::vector<std::size_t> const &start, std::vector<std::size_t> const &extents) const;

    /// For the reference functions that build one.
    [[nodiscard]] T            *value_data() { return _value.data(); }
    [[nodiscard]] double       *magnitude_data() { return _magnitude.data(); }
    [[nodiscard]] double const *magnitude_data() const { return _magnitude.data(); }
    void                        set_terms(std::size_t terms) { _terms = terms; }

  private:
    std::vector<std::size_t> _dims;
    std::vector<T>           _value;
    std::vector<double>      _magnitude;
    std::size_t              _terms{0};
};

namespace detail {

template <typename T>
inline constexpr bool IsReferenceResultV = false;
template <typename T>
inline constexpr bool IsReferenceResultV<ReferenceResult<T>> = true;

/**
 * @brief An operand of a reference call without its tensor type: where its elements are, their type,
 *        its extents and strides, and for an earlier ReferenceResult its magnitudes and term count.
 *
 * The oracle's loops take this, so they are compiled once in the testing library and not in every
 * test for every tensor type it passes. Refers to the operand's storage; use it within one call.
 */
struct ReferenceOperand {
    enum class Element : std::uint8_t { Float, Double, ComplexFloat, ComplexDouble };

    template <typename T>
    ReferenceOperand(einsums::detail::TensorImpl<T> const &tensor, double const *own_magnitude, std::size_t own_terms);

    void const              *data;
    Element                  element;
    std::size_t              size;
    std::vector<std::size_t> dims, strides;
    double const            *magnitude; ///< Laid out as the operand; null when each element's own absolute value is meant.
    std::size_t              terms;     ///< Zero for a plain tensor, which is exact.
};

template <typename X>
ReferenceOperand operand_of(X const &x) {
    if constexpr (IsReferenceResultV<X>) {
        return ReferenceOperand(x.impl(), x.magnitude_data(), x.terms());
    } else {
        return ReferenceOperand(x.impl(), nullptr, 0);
    }
}

/// Every form of reference_einsum: C = c_pf * C0 + ab_pf * contract(A, B), with no C0 when it is null.
template <typename W>
ReferenceResult<W> reference_result(std::string_view spec, W c_pf, ReferenceOperand const *C0, W ab_pf, ReferenceOperand const &A,
                                    ReferenceOperand const &B, bool conj_a, bool conj_b);

/// Every form of reference_permute: C = beta * C0 + alpha * permute(A), with no C0 when it is null.
template <typename W>
ReferenceResult<W> reference_permute_result(std::string_view spec, W beta, ReferenceOperand const *C0, W alpha, ReferenceOperand const &A,
                                            bool conj_a);

/// @ref reference_of on an erased operand.
template <typename W>
ReferenceResult<W> reference_values(ReferenceOperand const &x);

template <typename AType, typename BType>
using ResultTypeT = WideT<AccumulatorT<typename AType::ValueType, typename BType::ValueType>>;

} // namespace detail

/**
 * @brief A tensor's own values as a reference: exact, so its magnitude is |x| and it carries no roundings.
 *
 * For an oracle that keeps evolving state in one container, such as a program interpreted
 * statement by statement: the starting values go in as these, and each statement replaces its
 * output with the reference that consumed them.
 */
template <typename XType>
    requires requires(XType const &x) { x.impl(); }
ReferenceResult<detail::WideT<typename XType::ValueType>> reference_of(XType const &x) {
    return detail::reference_values<detail::WideT<typename XType::ValueType>>(detail::ReferenceOperand(x.impl(), nullptr, 0));
}

/**
 * @brief @p x added onto zero @p times times, as a loop body that accumulates it does.
 *
 * Each addition rounds, so the term count grows with every one on top of @p x's own, counted as a
 * chain of @ref reference_permute additions counts it: scaling @p x by @p times instead would
 * credit a loop of additions with one rounding.
 */
template <typename W>
ReferenceResult<W> reference_accumulated(ReferenceResult<W> const &x, std::size_t times);

/**
 * @brief contract(A, B), returned with its rounding bound. See @ref ReferenceResult.
 *
 * C's extents follow from A's and B's. A and B may be tensors or earlier ReferenceResults.
 */
template <typename AType, typename BType>
    requires requires(AType const &a, BType const &b) {
        a.impl();
        b.impl();
    }
ReferenceResult<detail::ResultTypeT<AType, BType>> reference_einsum(std::string_view spec, AType const &A, BType const &B) {
    using W = detail::ResultTypeT<AType, BType>;
    return detail::reference_result<W>(spec, W{0}, nullptr, W{1}, detail::operand_of(A), detail::operand_of(B), false, false);
}

/// ab_pf * contract(A, B), returned with its rounding bound.
template <typename AType, typename BType>
    requires requires(AType const &a, BType const &b) {
        a.impl();
        b.impl();
    }
ReferenceResult<detail::ResultTypeT<AType, BType>> reference_einsum(std::string_view spec, detail::ResultTypeT<AType, BType> ab_pf,
                                                                    AType const &A, BType const &B, bool conj_a = false,
                                                                    bool conj_b = false) {
    using W = detail::ResultTypeT<AType, BType>;
    return detail::reference_result<W>(spec, W{0}, nullptr, ab_pf, detail::operand_of(A), detail::operand_of(B), conj_a, conj_b);
}

/// c_pf * C0 + ab_pf * contract(A, B), returned with its rounding bound. C0 is read, never written.
template <typename C0Type, typename AType, typename BType>
    requires requires(C0Type const &c, AType const &a, BType const &b) {
        c.impl();
        a.impl();
        b.impl();
    }
ReferenceResult<detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, detail::ResultTypeT<AType, BType>>>>
reference_einsum(std::string_view                                                                                   spec,
                 detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, detail::ResultTypeT<AType, BType>>> c_pf, C0Type const &C0,
                 detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, detail::ResultTypeT<AType, BType>>> ab_pf, AType const &A,
                 BType const &B, bool conj_a = false, bool conj_b = false) {
    using W       = detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, detail::ResultTypeT<AType, BType>>>;
    auto const c0 = detail::operand_of(C0);
    return detail::reference_result<W>(spec, c_pf, &c0, ab_pf, detail::operand_of(A), detail::operand_of(B), conj_a, conj_b);
}

/// permute(A), returned with its rounding bound. See @ref ReferenceResult.
template <typename AType>
    requires requires(AType const &a) { a.impl(); }
ReferenceResult<detail::WideT<typename AType::ValueType>> reference_permute(std::string_view spec, AType const &A, bool conj_a = false) {
    using W = detail::WideT<typename AType::ValueType>;
    return detail::reference_permute_result<W>(spec, W{0}, nullptr, W{1}, detail::operand_of(A), conj_a);
}

/// beta * C0 + alpha * permute(A), returned with its rounding bound. C0 is read, never written.
template <typename C0Type, typename AType>
    requires requires(C0Type const &c, AType const &a) {
        c.impl();
        a.impl();
    }
ReferenceResult<detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, typename AType::ValueType>>>
reference_permute(std::string_view spec, detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, typename AType::ValueType>> beta,
                  C0Type const &C0, detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, typename AType::ValueType>> alpha,
                  AType const &A, bool conj_a = false) {
    using W       = detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, typename AType::ValueType>>;
    auto const c0 = detail::operand_of(C0);
    return detail::reference_permute_result<W>(spec, beta, &c0, alpha, detail::operand_of(A), conj_a);
}

EINSUMS_NAMESPACE_END(testing)
