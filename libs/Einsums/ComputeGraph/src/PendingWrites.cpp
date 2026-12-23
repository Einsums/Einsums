//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/Detail/MaintainedViews.hpp>
#include <Einsums/ComputeGraph/Detail/PendingWrites.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/TensorHandle.hpp>
#include <Einsums/Errors/ThrowException.hpp>

#include <stdexcept>
#include <utility>

#include "Graph/AliasGeometry.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

void PendingWrites::begin(Graph const &graph) {
    end();
    _graph = &graph;
    einsums::detail::set_host_read_guard(
        {.check = [](void *self, einsums::detail::HostRead const &read) { static_cast<PendingWrites *>(self)->check(read); },
         .state = this});
}

void PendingWrites::end() noexcept {
    einsums::detail::set_host_read_guard({});
    _graph   = nullptr;
    _indexed = 0;
    _by_root.clear();
    _by_block.clear();
    _tiled.clear();
}

void PendingWrites::add(TensorHandle const &handle, TensorId root, std::size_t node) {
    void const *object = handle.live_ptr();
    if (object == nullptr || (!untracked(handle.live_token) && handle.live_token.expired())) {
        return;
    }
    Write write{.node = node, .token = handle.live_token};

    if (handle.ops->tile_in != nullptr) {
        write.object  = object;
        write.tile_in = handle.ops->tile_in;
        _tiled.push_back(std::move(write));
        return;
    }

    // Only a view taken outside a capture has bytes of its own to go by. An owner counts whole, and
    // a view a View node maintains has a placeholder pointer until the graph runs.
    if (handle.ops->storage == nullptr && !is_maintained_view(object)) {
        alias_geometry::handle_byte_span(handle, write.lo, write.hi);
    }
    if (handle.ops->read_storage != nullptr) {
        if (auto const *block = handle.ops->read_storage(object); block != nullptr) {
            _by_block[block].push_back(write);
        }
    }
    if (root != 0) {
        _by_root[root].push_back(std::move(write));
    }
}

void PendingWrites::index_new_nodes() {
    auto const &nodes = _graph->nodes();
    // Recording only appends. Anything that shortened the list replaced it, so start over.
    if (nodes.size() < _indexed) {
        _indexed = 0;
        _by_root.clear();
        _by_block.clear();
        _tiled.clear();
    }
    for (; _indexed < nodes.size(); ++_indexed) {
        Node const &node = nodes[_indexed];
        if (is_lifecycle(node.kind) || node.kind == OpKind::View) {
            continue;
        }
        for (TensorId const id : node.outputs) {
            TensorId const root   = _graph->buffer_of(id);
            auto const    *handle = _graph->find_tensor(id);
            if (handle == nullptr) {
                continue;
            }
            // A recorded view names no storage until the graph runs, so it counts as a write to all
            // of the tensor it was taken from.
            if (auto const *owner = _graph->find_tensor(root); owner != nullptr && is_maintained_view(handle->live_ptr())) {
                handle = owner;
            }
            add(*handle, root, _indexed);
        }
        if (is_control_flow(node.kind)) {
            auto const body = _graph->subtree_buffers(node);
            for (void const *ptr : body.writes) {
                TensorId const id = _graph->find_tensor_id_by_ptr(ptr);
                add(body.handles.at(ptr), id != 0 ? _graph->buffer_of(id) : 0, _indexed);
            }
        }
    }
}

PendingWrites::Write const *PendingWrites::find(einsums::detail::HostRead const &read) const {
    auto const     maintained = maintained_view_life(read.tensor);
    TensorId const id         = _graph->live_tensor_id_by_ptr(read.tensor, maintained ? *maintained : read.token);
    TensorId const root       = id != 0 ? _graph->buffer_of(id) : 0;

    char const                         *lo    = nullptr;
    char const                         *hi    = nullptr;
    einsums::detail::StorageBase const *block = read.storage;
    if (!maintained) {
        strided_byte_span(read.data, read.dims, read.strides, read.element_size, lo, hi);
    } else if (auto const *owner = _graph->find_tensor(root); owner != nullptr && !is_maintained_view(owner->live_ptr())) {
        // A recorded view names no storage until the graph runs. The tensor it was taken from does,
        // and may itself be a view of a buffer the graph writes under another id.
        alias_geometry::handle_byte_span(*owner, lo, hi);
        if (owner->ops->read_storage != nullptr) {
            block = owner->ops->read_storage(owner->live_ptr());
        }
    }

    auto const match = [&](std::vector<Write> const &writes) -> Write const * {
        for (Write const &write : writes) {
            // The block or tensor a dead write names may have been reallocated to someone else.
            if (!untracked(write.token) && write.token.expired()) {
                continue;
            }
            if (lo != nullptr && write.lo != nullptr && (hi <= write.lo || write.hi <= lo)) {
                continue;
            }
            return &write;
        }
        return nullptr;
    };

    if (auto const it = _by_root.find(root); it != _by_root.end()) {
        if (Write const *write = match(it->second); write != nullptr) {
            return write;
        }
    }
    if (block == nullptr) {
        return nullptr;
    }
    if (auto const it = _by_block.find(block); it != _by_block.end()) {
        if (Write const *write = match(it->second); write != nullptr) {
            return write;
        }
    }
    for (Write const &write : _tiled) {
        if ((untracked(write.token) || !write.token.expired()) && write.tile_in(write.object, block)) {
            return &write;
        }
    }
    return nullptr;
}

void PendingWrites::check(einsums::detail::HostRead const &read) {
    index_new_nodes();
    Write const *write = find(read);
    if (write == nullptr) {
        return;
    }
    EINSUMS_THROW_EXCEPTION(std::logic_error,
                            "{}: tensor '{}' is written by '{}' in graph '{}', which is still being captured, so it does not hold "
                            "that result yet. NumPy and other code outside einsums is not recorded: it runs now, on whatever the "
                            "tensor holds. Read it after execute(), or record the operation with an einsums function. Its .shape "
                            "and .dtype can be read at any time.",
                            read.what, *read.name, _graph->nodes()[write->node].label, _graph->name());
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
