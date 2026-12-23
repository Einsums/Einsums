//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Tensor/HostRead.hpp>

EINSUMS_NAMESPACE_BEGIN(detail)

namespace {
thread_local HostReadGuard current_guard;
} // namespace

HostReadGuard const &host_read_guard() noexcept {
    return current_guard;
}

void set_host_read_guard(HostReadGuard guard) noexcept {
    current_guard = guard;
}

EINSUMS_NAMESPACE_END(detail)
