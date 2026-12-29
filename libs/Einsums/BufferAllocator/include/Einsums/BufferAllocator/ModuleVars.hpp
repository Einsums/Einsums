//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <Einsums/BufferAllocator/InitModule.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/TypeSupport/Lockable.hpp>
#include <Einsums/TypeSupport/Singleton.hpp>

#include <atomic>
#include <mutex>
#include <source_location>

EINSUMS_NAMESPACE_BEGIN()
namespace detail {

/**
 * Contains variables for the BufferAllocator module.
 *
 * @versionadded{1.1.0}
 */
class EINSUMS_EXPORT Einsums_BufferAllocator_vars final : public design_pats::Lockable<std::recursive_mutex> {
    EINSUMS_SINGLETON_DEF(Einsums_BufferAllocator_vars)

  public:
    // Put module-global variables here.

    /**
     * @brief Requests a number of bytes from the counter.
     *
     * @versionadded{1.1.0}
     */
    bool request_bytes(size_t bytes);

    /**
     * @brief Releases a number of bytes counter.
     *
     * @versionadded{1.1.0}
     */
    void release_bytes(size_t bytes);

    /**
     * @brief Re-derive the byte counts from the buffer-size options.
     *
     * Registered with cl::on_change, so it runs whenever either option is
     * assigned, from any source, holding no registry lock.
     *
     * @versionadded{1.1.0}
     * @versionchanged{2.0.0} reads the options rather than a map handed to it
     */
    static void update_max_size();

    /**
     * @brief Get the maximum size of the counter.
     *
     * @versionadded{1.1.0}
     */
    size_t get_max_size() const;

    /**
     * @brief Get the default size, in bytes, of the buffer copies between .etn entries use.
     *
     * @versionadded{2.0.0}
     */
    size_t get_work_buffer_size() const;

    /**
     * @brief Set the maximum size of the counter.
     */
    void set_max_size(size_t val);

    /**
     * @brief Get available bytes.
     *
     * @versionadded{1.1.0}
     */
    size_t get_available() const;

    ~Einsums_BufferAllocator_vars() { ; }

  private:
    explicit Einsums_BufferAllocator_vars() = default;

    /**
     * The maximum number of bytes available to the buffers.
     *
     * @versionadded{1.1.0}
     */
    std::atomic<size_t> _max_size{4294967296};

    /**
     * The current number of bytes allocated by Einsums. Every buffer passes through it on both ends of its
     * life, from any thread, so it is an atomic: a mutex here had threads with work of their own wait
     * for each other.
     *
     * @versionadded{1.1.0}
     */
    std::atomic<size_t> _curr_size{0};

    /**
     * The recommended size for a work buffer.
     *
     * @versionadded{2.0.0}
     */
    size_t _work_buffer{1024};
};

} // namespace detail
EINSUMS_NAMESPACE_END()
