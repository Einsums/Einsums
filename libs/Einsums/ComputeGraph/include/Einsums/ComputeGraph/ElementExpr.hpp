//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/**
 * @file ElementExpr.hpp
 * @brief An element-wise formula over several tensors, parsed to data.
 *
 * ``cg::elementwise("i,j,a,b <- g / (e[i] + e[j] - v[a] - v[b])", ...)`` names its operands, and this
 * is what the text becomes: a list of steps, each reading earlier ones, with no closure in it. A graph
 * node that holds one can therefore be saved, compared and rebuilt.
 *
 * @par The grammar
 * @code
 * spec       := indices "<-" expr
 * expr       := sum [ ("<" | "<=" | ">" | ">=" | "==" | "!=") sum ]
 * sum        := product { ("+" | "-") product }
 * product    := signed { ("*" | "/") signed }
 * signed     := ("-" | "+") signed | power
 * power      := primary [ "^" signed ]
 * primary    := number | name | name "[" indices "]" | function "(" expr { "," expr } ")" | "(" expr ")"
 * @endcode
 * ``-x^2`` is ``-(x^2)``. The exponent of ``^`` is a real constant. Index lists follow the einsum
 * rule: with a comma each entry is one index, and without one each character is.
 */

#include <Einsums/Config.hpp>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

/// @brief What one step of an @ref ElementExpr is.
/// @versionadded{2.0.0}
enum class ElementExprKind : std::uint8_t {
    Literal, ///< A number, the same for every element.
    Operand, ///< The current element of one operand.
    Call,    ///< An operation on earlier steps.
};

/**
 * @brief One step of an @ref ElementExpr.
 * @versionadded{2.0.0}
 */
struct ElementExprStep {
    ElementExprKind          kind{ElementExprKind::Literal};
    std::complex<double>     literal{};  ///< Literal: the value.
    std::size_t              operand{0}; ///< Operand: which one, as a position in the node's operand list.
    std::string              op;         ///< Call: a built-in operation or a name in the element-op registry.
    std::vector<std::size_t> args;       ///< Call: the steps it reads, each before this one.
    std::optional<double>    param;      ///< Call: the number a parameterized registry op is applied with.

    bool operator==(ElementExprStep const &) const = default; ///< Field-wise.
};

/**
 * @brief An element-wise formula: steps in the order they are computed, the last giving the result.
 *
 * Equal subexpressions share one step, so ``x*y + (x*y)^2`` multiplies once.
 * @versionadded{2.0.0}
 */
struct ElementExpr {
    std::vector<ElementExprStep> steps; ///< Never empty in a valid expression.

    bool operator==(ElementExpr const &) const = default; ///< Step-wise.
};

/// @brief How many arguments the built-in operation @p op takes; nothing when it is not built in.
///
/// The built-in operations are ``add``, ``sub``, ``mul``, ``div``, ``min``, ``max``, ``lt``, ``le``,
/// ``gt``, ``ge``, ``eq``, ``ne``, ``where`` and ``conj``. Every other name is looked up in the
/// element-op registry, whose operations take one.
/// @versionadded{2.0.0}
[[nodiscard]] EINSUMS_EXPORT std::optional<std::size_t> element_expr_arity(std::string_view op) noexcept;

/// @brief What is wrong with @p expr as data, or an empty string.
///
/// Checks that there is a result, that each step reads only earlier ones and @p operands operands, and
/// that every operation exists in this process and has the arguments and the number it needs.
/// @versionadded{2.0.0}
[[nodiscard]] EINSUMS_EXPORT std::string element_expr_problem(ElementExpr const &expr, std::size_t operands);

/// @brief A number a formula names. It is fixed when the formula is parsed.
/// @versionadded{2.0.0}
struct ElementwiseScalar {
    std::string          name;
    std::complex<double> value;
};

/// @brief One operand of a parsed formula: a tensor read with one index list.
///
/// A tensor read two ways, as in ``A[i,j] - A[j,i]``, is two of these.
/// @versionadded{2.0.0}
struct ElementwiseAccess {
    std::size_t              tensor{0};        ///< Which of the names given to the parser.
    std::vector<std::string> indices;          ///< One output index per axis.
    bool                     bracketed{false}; ///< Whether the formula spelled the indices out.
};

/// @brief A parsed ``"<output> <- <formula>"``.
/// @versionadded{2.0.0}
struct ParsedElementwise {
    std::string                    raw;       ///< The text as given.
    std::vector<std::string>       c_indices; ///< The output's indices, each once.
    std::vector<ElementwiseAccess> accesses;  ///< The operands, in the order the formula first reads them.
    ElementExpr                    expr;      ///< The formula, its operands being positions in @ref accesses.
};

/**
 * @brief Parse an element-wise formula.
 * @param[in] spec    ``"<output> <- <formula>"``.
 * @param[in] tensors The names that stand for tensors.
 * @param[in] scalars The names that stand for numbers.
 * @return The parsed formula, with numbers put in place of the scalars and constant arithmetic done.
 * @throws std::invalid_argument When the text is malformed, naming the column; when it uses a name that
 *         was not given, or a given name is not used or is given twice.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT ParsedElementwise parse_elementwise(std::string_view spec, std::span<std::string const> tensors,
                                                                 std::span<ElementwiseScalar const> scalars);

EINSUMS_NAMESPACE_END(compute_graph)
