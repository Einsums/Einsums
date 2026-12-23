//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file PendingWrites.hpp
/// @brief What the graph being captured will write, and the refusal to let host code read it.

#include <Einsums/ComputeGraphTypes/Ids.hpp>
#include <Einsums/Config/ExportDefinitions.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Tensor/HostRead.hpp>

#include <cstddef>
#include <memory>
#include <unordered_map>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

class Graph;
struct TensorHandle;

namespace detail {

/**
 * @brief The buffers the nodes recorded so far write, looked up when host code reads a tensor.
 *
 * A NumPy call inside a capture is not recorded: it runs at once, on storage the graph has not
 * filled. While a capture is active this refuses such a read, through the guard it installs in the
 * Tensor module (@ref einsums::detail::HostReadGuard). A tensor no recorded node writes stays
 * readable, so inputs can be inspected and a new tensor filled through NumPy.
 *
 * A read matches a write by the graph's alias links, which cover a view recorded in the capture
 * (its storage is a placeholder until the graph runs), or by storage block, which covers a view
 * taken outside it. Two raw views of one buffer whose byte spans are disjoint do not match.
 * Lifecycle nodes and View nodes write nothing.
 *
 * Not seen: a read inside a loop or branch body of a tensor only the enclosing graph writes, since
 * a body does not know its parent; and a pointer host code took before the write was recorded.
 *
 * The nodes are indexed as they are first asked about, so a capture that never reads a tensor pays
 * nothing and one that reads many does not walk the graph for each.
 */
class EINSUMS_EXPORT PendingWrites {
  public:
    /// @brief Start watching @p graph and install the guard on this thread.
    /// @param[in] graph The graph being captured; must outlive the matching @ref end.
    void begin(Graph const &graph);

    /// @brief Remove the guard and forget the graph.
    void end() noexcept;

  private:
    /// One write: the node making it, and the bytes it covers when those are known.
    struct Write {
        std::size_t         node{0};         ///< Position of the writing node in the graph.
        std::weak_ptr<void> token;           ///< The written tensor's liveness, so a reused block address cannot match.
        char const         *lo{nullptr};     ///< First byte written, or null when the whole buffer counts.
        char const         *hi{nullptr};     ///< One past the last byte written.
        void const         *object{nullptr}; ///< The written tiled tensor; set only in @ref _tiled.
        bool (*tile_in)(void const *object, einsums::detail::StorageBase const *block){nullptr}; ///< Its @ref TensorOps::tile_in.
    };

    void                       check(einsums::detail::HostRead const &read);
    [[nodiscard]] Write const *find(einsums::detail::HostRead const &read) const;
    void                       index_new_nodes();
    void                       add(TensorHandle const &handle, TensorId root, std::size_t node);

    Graph const                                                                 *_graph{nullptr};
    std::size_t                                                                  _indexed{0}; ///< Nodes already in the maps.
    std::unordered_map<TensorId, std::vector<Write>>                             _by_root;    ///< By the root of the alias links.
    std::unordered_map<einsums::detail::StorageBase const *, std::vector<Write>> _by_block;   ///< By storage block.
    std::vector<Write>                                                           _tiled;      ///< Writes to tiled tensors.
};

} // namespace detail

EINSUMS_NAMESPACE_END(compute_graph)
