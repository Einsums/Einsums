//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/Detail/ErasedOperations.hpp>
#include <Einsums/ComputeGraph/ElementExpr.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/PackedGemm/ContractionKey.hpp>
#include <Einsums/Profile.hpp>

#include <fmt/format.h>

#include <complex>
#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "ElementExprKernels.hpp"
#include "Record.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

template <typename T>
void elementwise(CaptureContext *ctx, ParsedElementwise parsed, std::span<std::string const> names, Impl<T> &C,
                 std::span<Impl<T> const *const> tensors, std::function<TensorId()> const &c_id,
                 std::function<TensorId(std::size_t)> const &tensor_id) {
    ElementwiseDescriptor        desc{.c_indices = std::move(parsed.c_indices), .expr = std::move(parsed.expr)};
    std::vector<Impl<T> const *> operands;
    std::vector<std::string>     labels;
    for (auto const &access : parsed.accesses) {
        desc.operand_indices.push_back(access.indices);
        operands.push_back(tensors[access.tensor]);
        labels.push_back(names[access.tensor]);
    }
    check_elementwise<T>(desc, C, operands, labels);

    if (ctx == nullptr) {
        WAGGLE_ZONE("elementwise eager");
        ElementProgram<T>(desc.expr).run(desc, C, operands);
        return;
    }
    WAGGLE_ZONE("elementwise capture");
    std::vector<TensorId> inputs;
    for (auto const &access : parsed.accesses) {
        inputs.push_back(tensor_id(access.tensor));
    }
    TensorId const    out  = c_id();
    std::size_t const rank = desc.c_indices.size();
    // The output is overwritten in full. A formula that reads it lists it among its operands, so that
    // read is visible without the destination being an input again.
    ctx->record_built(OpKind::Elementwise, fmt::format("elementwise: {}", parsed.raw), packed_gemm::get_scalar_type<T>(), rank,
                      std::move(desc), inputs, std::span<TensorId const>{&out, 1}, inputs, {out});
}

#define EINSUMS_ELEMENTWISE_EXPRESSIONS(T)                                                                                                 \
    template EINSUMS_EXPORT void elementwise<T>(CaptureContext *, ParsedElementwise, std::span<std::string const>, Impl<T> &,              \
                                                std::span<Impl<T> const *const>, std::function<TensorId()> const &,                        \
                                                std::function<TensorId(std::size_t)> const &);

EINSUMS_CG_ELEMENT_TYPES(EINSUMS_ELEMENTWISE_EXPRESSIONS)
#undef EINSUMS_ELEMENTWISE_EXPRESSIONS

EINSUMS_NAMESPACE_END(compute_graph::detail)
