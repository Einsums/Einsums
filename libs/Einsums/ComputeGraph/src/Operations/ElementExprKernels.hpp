//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file ElementExprKernels.hpp
/// @brief Evaluating an element-wise formula, a block of elements at a time.

#include <Einsums/ComputeGraph/Detail/OperandOverlap.hpp>
#include <Einsums/ComputeGraph/ElementExpr.hpp>
#include <Einsums/ComputeGraph/ElementOps.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "BlockWalk.hpp"
#include "ExtremaKernels.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/**
 * @brief Check the output and the operands of a formula against its index lists.
 *
 * @param[in] desc     The formula.
 * @param[in] C        The output.
 * @param[in] operands One tensor per index list.
 * @param[in] names    What to call each operand; when empty, they are numbered.
 * @throws RankError When a rank differs from the number of indices.
 * @throws DimensionError When an axis and its index disagree on the extent.
 * @throws std::invalid_argument When the output overlaps an operand that is not the same elements read
 *         with the output's own indices.
 */
template <typename T>
void check_elementwise(ElementwiseDescriptor const &desc, ::einsums::detail::TensorImpl<T> const &C,
                       std::span<::einsums::detail::TensorImpl<T> const *const> operands, std::span<std::string const> names = {}) {
    if (C.rank() != desc.c_indices.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "elementwise: the output has rank {} but the formula gives it {} indices", C.rank(),
                                desc.c_indices.size());
    }
    for (std::size_t k = 0; k < operands.size(); ++k) {
        auto const &X       = *operands[k];
        auto const &indices = desc.operand_indices[k];
        auto const  name    = [&] { return names.empty() ? fmt::format("operand {}", k) : fmt::format("'{}'", names[k]); };
        if (X.rank() != indices.size()) {
            EINSUMS_THROW_EXCEPTION(RankError,
                                    "elementwise: {} has rank {} and is read with {} indices [{}]; an operand without the output's shape "
                                    "states its indices, as in e[i]",
                                    name(), X.rank(), indices.size(), fmt::join(indices, ","));
        }
        for (std::size_t p = 0; p < indices.size(); ++p) {
            auto const c = static_cast<std::size_t>(std::ranges::find(desc.c_indices, indices[p]) - desc.c_indices.begin());
            if (X.dim(p) != C.dim(c)) {
                EINSUMS_THROW_EXCEPTION(DimensionError, "elementwise: index '{}' has extent {} in the output and {} in {}", indices[p],
                                        C.dim(c), X.dim(p), name());
            }
        }
        if (provably_overlap(C, X) && !(same_layout(C, X) && indices == desc.c_indices)) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "elementwise: the output overlaps {}; a formula may read its own output only with the output's indices",
                                    name());
        }
    }
}

/**
 * @brief A formula made ready to run for one element type.
 *
 * Kernels are looked up and values are given places in scratch once, here, so an evaluation touches
 * neither the registry nor the names. Built from a formula @ref element_expr_problem passes.
 */
template <typename T>
class ElementProgram {
  public:
    /// @throws std::invalid_argument When an operation is not defined for @p T, or a number has an
    ///         imaginary part and @p T is real.
    explicit ElementProgram(ElementExpr const &expr) {
        std::vector<std::size_t> last_use(expr.steps.size(), 0);
        for (std::size_t k = 0; k < expr.steps.size(); ++k) {
            for (std::size_t const arg : expr.steps[k].args) {
                last_use[arg] = k;
            }
        }

        std::vector<Source>      sources(expr.steps.size());
        std::vector<std::size_t> free;
        for (std::size_t k = 0; k < expr.steps.size(); ++k) {
            auto const &step = expr.steps[k];
            if (step.kind == ElementExprKind::Literal) {
                sources[k] = {.kind = Source::Constant, .constant = value(step.literal)};
                continue;
            }
            if (step.kind == ElementExprKind::Operand) {
                sources[k] = {.kind = Source::Operand, .index = step.operand};
                continue;
            }

            Instruction instruction = decode(step);
            for (std::size_t const arg : step.args) {
                instruction.args.push_back(sources[arg]);
            }
            // A value read here for the last time gives up its place first: each element is read
            // before its own result is stored, so a step may write over what it reads.
            for (std::size_t a = 0; a < step.args.size(); ++a) {
                std::size_t const arg      = step.args[a];
                bool const        repeated = std::find(step.args.begin(), step.args.begin() + static_cast<std::ptrdiff_t>(a), arg) !=
                                             step.args.begin() + static_cast<std::ptrdiff_t>(a);
                if (last_use[arg] == k && sources[arg].kind == Source::Scratch && !repeated) {
                    free.push_back(sources[arg].index);
                }
            }
            if (free.empty()) {
                free.push_back(_places++);
            }
            sources[k] = {.kind = Source::Scratch, .index = free.back()};
            free.pop_back();
            instruction.result = sources[k].index;
            _instructions.push_back(std::move(instruction));
        }
        _result = sources.back();
        // A formula whose last step is an operand or a number reads none of the operations before it. A
        // parsed one has none; a loaded one may, and @ref run writes the last operation to the output.
        if (_result.kind != Source::Scratch) {
            _instructions.clear();
        }
    }

    /// Compute the formula into @p C. The operands have been checked against @p desc.
    void run(ElementwiseDescriptor const &desc, ::einsums::detail::TensorImpl<T> &C,
             std::span<::einsums::detail::TensorImpl<T> const *const> operands) const {
        if (C.size() == 0) {
            return;
        }
        // An operand steps along each output axis by the sum of its strides over the axes that name
        // it: none repeats it, and two walk a diagonal.
        StridedGeometry const          out   = geometry_of(C);
        std::vector<std::size_t> const order = block_axis_order(out.strides);
        BlockAccess const              target(order, out.dims, out.strides);
        std::vector<BlockAccess>       access;
        for (std::size_t k = 0; k < operands.size(); ++k) {
            std::vector<std::size_t> along(out.dims.size(), 0);
            for (std::size_t p = 0; p < desc.operand_indices[k].size(); ++p) {
                auto const c = std::ranges::find(desc.c_indices, desc.operand_indices[k][p]) - desc.c_indices.begin();
                along[static_cast<std::size_t>(c)] += operands[k]->stride(p);
            }
            access.emplace_back(order, out.dims, along);
        }

        // One block for each value alive at once, one for each operand that has to be collected, and
        // one for an output that is not adjacent in memory.
        std::size_t const blocks = _places + operands.size() + 1;
        // The work per element is the number of steps, so a long formula is worth a fork sooner.
        std::size_t const floor = std::max<std::size_t>(1, elementwise_fork_floor() / std::max<std::size_t>(1, _instructions.size()));
        T                *c     = C.data();
        for_each_block(
            C.size(), floor,
            [&] {
                Scratch scratch;
                scratch.values.resize(blocks * kBlockElements);
                scratch.operands.resize(operands.size());
                return scratch;
            },
            [&](Scratch &scratch, std::size_t begin, std::size_t n) {
                T *const place = scratch.values.data();
                for (std::size_t k = 0; k < operands.size(); ++k) {
                    T const *direct = access[k].direct(operands[k]->data(), begin, n);
                    if (direct == nullptr) {
                        T *collected = place + (_places + k) * kBlockElements;
                        access[k].gather(operands[k]->data(), begin, n, collected);
                        direct = collected;
                    }
                    scratch.operands[k] = direct;
                }

                T *const adjacent  = target.direct(c, begin, n);
                T *const out_block = adjacent != nullptr ? adjacent : place + (_places + operands.size()) * kBlockElements;
                for (std::size_t s = 0; s < _instructions.size(); ++s) {
                    // The last step writes the output itself. Everything it reads was read by then or
                    // is read at the same element.
                    bool const last = s + 1 == _instructions.size();
                    execute(_instructions[s], scratch, last ? out_block : place + _instructions[s].result * kBlockElements, n);
                }
                if (_instructions.empty()) {
                    with(_result, scratch, [&](auto x) {
                        for (std::size_t i = 0; i < n; ++i) {
                            out_block[i] = x(i);
                        }
                    });
                }
                if (adjacent == nullptr) {
                    target.scatter(c, begin, n, out_block);
                }
            });
    }

  private:
    enum class Op : std::uint8_t { Add, Sub, Mul, Div, Min, Max, Lt, Le, Gt, Ge, Eq, Ne, Where, Conj, Kernel };

    /// Where a step finds one of its arguments.
    struct Source {
        enum Kind : std::uint8_t { Constant, Operand, Scratch };
        Kind        kind{Constant};
        std::size_t index{0};
        T           constant{};
    };

    struct Instruction {
        Op                                    op{Op::Add};
        std::function<void(T *, std::size_t)> kernel; ///< Op::Kernel: the registered operation, in place.
        std::vector<Source>                   args;
        std::size_t                           result{0};
    };

    struct Scratch {
        std::vector<T>         values;
        std::vector<T const *> operands;
    };

    static T value(std::complex<double> x) {
        if constexpr (IsComplexV<T>) {
            return static_cast<T>(x);
        } else {
            if (x.imag() != 0.0) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "elementwise: the number ({}, {}) is complex and the output is real",
                                        x.real(), x.imag());
            }
            return static_cast<T>(x.real());
        }
    }

    static Instruction decode(ElementExprStep const &step) {
        constexpr std::array<std::pair<std::string_view, Op>, 14> names{{{"add", Op::Add},
                                                                         {"sub", Op::Sub},
                                                                         {"mul", Op::Mul},
                                                                         {"div", Op::Div},
                                                                         {"min", Op::Min},
                                                                         {"max", Op::Max},
                                                                         {"lt", Op::Lt},
                                                                         {"le", Op::Le},
                                                                         {"gt", Op::Gt},
                                                                         {"ge", Op::Ge},
                                                                         {"eq", Op::Eq},
                                                                         {"ne", Op::Ne},
                                                                         {"where", Op::Where},
                                                                         {"conj", Op::Conj}}};
        auto const found = std::ranges::find(names, std::string_view{step.op}, &std::pair<std::string_view, Op>::first);
        if (found == names.end()) {
            return {.op = Op::Kernel, .kernel = element_ops::global_element_op_registry().block_kernel<T>(step.op, step.param)};
        }
        if constexpr (IsComplexV<T>) {
            bool const arithmetic = found->second == Op::Add || found->second == Op::Sub || found->second == Op::Mul ||
                                    found->second == Op::Div || found->second == Op::Conj;
            if (!arithmetic) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "elementwise: '{}' orders its values, and complex numbers have no order",
                                        step.op);
            }
        }
        return {.op = found->second};
    }

    /// Call @p use with a function from a position in the block to the value of @p source there.
    template <typename Use>
    static void with(Source const &source, Scratch const &scratch, Use &&use) {
        if (source.kind == Source::Constant) {
            use([x = source.constant](std::size_t) { return x; });
            return;
        }
        T const *x =
            source.kind == Source::Operand ? scratch.operands[source.index] : scratch.values.data() + source.index * kBlockElements;
        use([x](std::size_t i) { return x[i]; });
    }

    template <typename Combine>
    static void binary(Instruction const &in, Scratch const &scratch, T *out, std::size_t n, Combine combine) {
        with(in.args[0], scratch, [&](auto a) {
            with(in.args[1], scratch, [&](auto b) {
                for (std::size_t i = 0; i < n; ++i) {
                    out[i] = combine(a(i), b(i));
                }
            });
        });
    }

    static void execute(Instruction const &in, Scratch const &scratch, T *out, std::size_t n) {
        switch (in.op) {
        case Op::Add:
            return binary(in, scratch, out, n, [](T a, T b) { return a + b; });
        case Op::Sub:
            return binary(in, scratch, out, n, [](T a, T b) { return a - b; });
        case Op::Mul:
            return binary(in, scratch, out, n, [](T a, T b) { return a * b; });
        case Op::Div:
            return binary(in, scratch, out, n, [](T a, T b) { return a / b; });
        case Op::Kernel:
        case Op::Conj:
            with(in.args[0], scratch, [&](auto x) {
                for (std::size_t i = 0; i < n; ++i) {
                    if constexpr (IsComplexV<T>) {
                        out[i] = in.op == Op::Conj ? std::conj(x(i)) : x(i);
                    } else {
                        out[i] = x(i);
                    }
                }
            });
            if (in.op == Op::Kernel) {
                in.kernel(out, n);
            }
            return;
        default:
            break;
        }
        if constexpr (!IsComplexV<T>) {
            auto const mask = [](bool holds) { return holds ? T{1} : T{0}; };
            switch (in.op) {
            case Op::Min:
                return binary(in, scratch, out, n, [](T a, T b) { return extremum(MaxMinOp::Min, a, b); });
            case Op::Max:
                return binary(in, scratch, out, n, [](T a, T b) { return extremum(MaxMinOp::Max, a, b); });
            case Op::Lt:
                return binary(in, scratch, out, n, [mask](T a, T b) { return mask(a < b); });
            case Op::Le:
                return binary(in, scratch, out, n, [mask](T a, T b) { return mask(a <= b); });
            case Op::Gt:
                return binary(in, scratch, out, n, [mask](T a, T b) { return mask(a > b); });
            case Op::Ge:
                return binary(in, scratch, out, n, [mask](T a, T b) { return mask(a >= b); });
            case Op::Eq:
                return binary(in, scratch, out, n, [mask](T a, T b) { return mask(a == b); });
            case Op::Ne:
                return binary(in, scratch, out, n, [mask](T a, T b) { return mask(a != b); });
            case Op::Where:
                with(in.args[0], scratch, [&](auto condition) {
                    with(in.args[1], scratch, [&](auto a) {
                        with(in.args[2], scratch, [&](auto b) {
                            for (std::size_t i = 0; i < n; ++i) {
                                out[i] = condition(i) != T{0} ? a(i) : b(i);
                            }
                        });
                    });
                });
                return;
            default:
                return;
            }
        }
    }

    std::vector<Instruction> _instructions;
    Source                   _result;
    std::size_t              _places{0};
};

EINSUMS_NAMESPACE_END(compute_graph::detail)
