//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>

#include <cstddef>
#include <stdexcept>
#include <type_traits>

EINSUMS_NAMESPACE_BEGIN(detail)

/// Whether @p tensor was moved from, or never given extents. Its implementation is then of rank 0 with no elements,
/// where a scalar has one, whatever rank its type names.
template <typename TensorType>
[[nodiscard]] bool has_no_extents(TensorType const &tensor) {
    auto const rank = static_cast<std::ptrdiff_t>(tensor.impl().rank());
    return (TensorType::Rank >= 0 && rank != static_cast<std::ptrdiff_t>(TensorType::Rank)) || (rank == 0 && tensor.impl().size() == 0);
}

/// The check behind @ref require_storage, for one operand.
template <typename Operand>
void require_operand_storage(char const *what, Operand const &operand) {
    if constexpr (std::is_null_pointer_v<Operand>) {
        return;
    } else if constexpr (std::is_pointer_v<Operand>) {
        if (operand != nullptr) {
            require_operand_storage(what, *operand);
        }
    } else if constexpr (requires {
                             operand.impl().rank();
                             operand.is_materialized();
                         }) {
        if (has_no_extents(operand)) {
            EINSUMS_THROW_EXCEPTION(std::logic_error, "{}: tensor '{}' has no extents: it was moved from, or never given any", what,
                                    operand.name());
        }
        if (!operand.is_materialized()) {
            EINSUMS_THROW_EXCEPTION(std::logic_error, "{}: tensor '{}' has no storage; call materialize() before using it", what,
                                    operand.name());
        }
    }
}

/**
 * @brief Refuses operands with no elements to use: a deferred or released tensor, or one moved from.
 *
 * A deferred tensor has its extents and a data pointer that is not one, so reading it faults. One moved from has
 * neither, and would pass for an empty tensor, which is a valid operand.
 *
 * @param[in] what     The operation, for the message.
 * @param[in] operands Tensors, or pointers to them. A null pointer, and anything but a dense tensor that owns its
 *                     storage, passes.
 * @throws std::logic_error When one of them has no storage.
 */
template <typename... Operands>
void require_storage(char const *what, Operands const &...operands) {
    (require_operand_storage(what, operands), ...);
}

EINSUMS_NAMESPACE_END(detail)
