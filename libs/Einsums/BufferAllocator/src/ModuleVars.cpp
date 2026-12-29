//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/BufferAllocator/ModuleVars.hpp>
#include <Einsums/BufferAllocator/Options.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Logging.hpp>
#include <Einsums/Print.hpp>
#include <Einsums/StringUtil/MemoryString.hpp>

EINSUMS_NAMESPACE_BEGIN(detail)

EINSUMS_SINGLETON_IMPL(Einsums_BufferAllocator_vars)

void Einsums_BufferAllocator_vars::update_max_size() {
    auto &singleton = get_singleton();
    auto  lock      = std::lock_guard(singleton);

    singleton._max_size = string_util::memory_string(config::get(option::BufferSize));

    if (singleton._max_size == 0) {
        singleton._max_size = std::allocator_traits<std::allocator<uint8_t>>::max_size(std::allocator<uint8_t>());
    }

    singleton._work_buffer = string_util::memory_string(config::get(option::WorkBufferSize));

    // An eighth of the budget. Copies between .etn entries, its only users, run on one thread, so it
    // is not divided among threads. No OpenMP call here: one would start the runtime during
    // option parsing, before the profiler is told its sources, and an OMPT tool could never attach.
    if (singleton._work_buffer == 0) {
        singleton._work_buffer = singleton._max_size / 8;
    }
}

size_t Einsums_BufferAllocator_vars::get_max_size() const {
    return _max_size;
}

void Einsums_BufferAllocator_vars::set_max_size(size_t val) {
    _max_size = val;
}

bool Einsums_BufferAllocator_vars::request_bytes(size_t bytes) {
    // Added first and taken back when it does not fit, so that every request is one atomic addition.
    // Checking first needs a compare-and-swap loop, whose retries made ten threads that only allocate
    // four times slower than the mutex had. The price: while a request that does not fit is being taken
    // back, another thread's request within that many bytes of the limit can be refused. The count
    // guards no other memory, so relaxed order is enough.
    size_t const limit = _max_size.load(std::memory_order_relaxed);
    // On its own, because adding it could wrap the count around.
    bool const   possible = bytes <= limit;
    size_t const current  = possible ? _curr_size.fetch_add(bytes, std::memory_order_relaxed) : _curr_size.load(std::memory_order_relaxed);
    if (possible && current <= limit - bytes) {
        return true;
    }
    if (possible) {
        _curr_size.fetch_sub(bytes, std::memory_order_relaxed);
    }
    EINSUMS_LOG_WARN("An allocator attempted to request too much memory! Einsums currently has {} bytes allocated to it, of which {} "
                     "are in use. The requested allocation would require {} more bytes for a total of {} bytes.",
                     limit, current, bytes, bytes + current);
    return false;
}

void Einsums_BufferAllocator_vars::release_bytes(size_t bytes) {
    size_t const current = _curr_size.fetch_sub(bytes, std::memory_order_relaxed);
    // More than was requested: the count wrapped, so add back what it lacked, which leaves it at zero.
    if (bytes > current) {
        _curr_size.fetch_add(bytes - current, std::memory_order_relaxed);
    }
}

size_t Einsums_BufferAllocator_vars::get_available() const {
    size_t const limit   = _max_size.load(std::memory_order_relaxed);
    size_t const current = _curr_size.load(std::memory_order_relaxed);
    return current > limit ? 0 : limit - current;
}

size_t Einsums_BufferAllocator_vars::get_work_buffer_size() const {
    return _work_buffer;
}

EINSUMS_NAMESPACE_END(detail)
