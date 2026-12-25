//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Every shape of contraction with every mix of operand layouts, against the reference loops. A route that flattens
// a group of indices reads it in memory order, which is the right order only if the operands that share the group
// lay it out the same way.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <array>
#include <complex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

enum class Layout { ColumnMajor, RowMajor, Strided };
constexpr std::array layouts{Layout::ColumnMajor, Layout::RowMajor, Layout::Strided};

/// A tensor in the given layout. The strided one is every second element of a larger tensor.
template <typename T>
struct Laid {
    Laid(Layout layout, std::string const &letters) : parent("parent", parent_dims(layout, letters), layout == Layout::RowMajor) {
        T *const data = parent.data();
        for (size_t n = 0; n < parent.size(); n++) {
            if constexpr (IsComplexV<T>) {
                data[n] = T(static_cast<RemoveComplexT<T>>((n * 7) % 11) - 5, static_cast<RemoveComplexT<T>>((n * 5) % 7) - 3);
            } else {
                data[n] = static_cast<T>((n * 7) % 11) - 5;
            }
        }
        std::vector<size_t> const all = parent_dims(layout, letters);
        std::vector<size_t> const dims(all.begin() + 1, all.end());
        auto const               &strides = parent.impl().strides();
        view.emplace(detail::TensorImpl<T>(data, dims, std::vector<size_t>(strides.begin() + 1, strides.end())), parent.storage());
    }

    static std::vector<size_t> parent_dims(Layout layout, std::string const &letters) {
        constexpr std::array<size_t, 5> extents{3, 4, 2, 5, 3};
        std::vector<size_t>             dims{layout == Layout::Strided ? size_t{2} : size_t{1}};
        for (char const letter : letters) {
            dims.push_back(extents[static_cast<size_t>(letter - 'i')]);
        }
        return dims;
    }

    RuntimeTensor<T>                    parent;
    std::optional<RuntimeTensorView<T>> view;
};

struct Case {
    std::string c, a, b;
};

} // namespace

TEMPLATE_TEST_CASE("string einsums of every layout", "[ComputeGraph][einsum][layout]", double, std::complex<float>) {
    using T              = TestType;
    bool const  captured = GENERATE(false, true);
    auto const &test     = GENERATE(
        // outer products
        Case{"ij", "i", "j"}, Case{"ijk", "ij", "k"}, Case{"ijk", "k", "ij"}, Case{"ijkl", "ij", "kl"}, Case{"ijkl", "ji", "kl"},
        // matrix-vector products
        Case{"i", "ij", "j"}, Case{"i", "ji", "j"}, Case{"ij", "ijkl", "kl"}, Case{"ij", "klij", "kl"}, Case{"ij", "kl", "ijkl"},
        // matrix products
        Case{"ij", "ik", "kj"}, Case{"ij", "ikl", "klj"}, Case{"ij", "kli", "jkl"}, Case{"ijkl", "ijm", "mkl"}, Case{"klij", "ijm", "klm"},
        Case{"ij", "kil", "lkj"},
        // with a batch index
        Case{"ijm", "ikm", "kjm"}, Case{"mijk", "mijl", "mkl"}, Case{"mkij", "mijl", "mlk"},
        // element-wise
        Case{"ij", "ij", "ij"}, Case{"ijk", "ijk", "ijk"}, Case{"ij", "ij", "ji"}, Case{"ij", "ijk", "ijk"});
    auto const spec = fmt::format("{} <- {} ; {}", test.c, test.a, test.b);

    for (auto const c_layout : layouts) {
        for (auto const a_layout : layouts) {
            for (auto const b_layout : layouts) {
                CAPTURE(spec, captured, static_cast<int>(c_layout), static_cast<int>(a_layout), static_cast<int>(b_layout));
                Laid<T>    C(c_layout, test.c), A(a_layout, test.a), B(b_layout, test.b);
                auto const want = testing::reference_einsum(spec, T{2}, *C.view, T{0.5}, *A.view, *B.view);
                if (captured) {
                    cg::Graph graph("layouts");
                    {
                        cg::CaptureGuard const guard(graph);
                        cg::einsum(std::string_view(spec), T{2}, &*C.view, T{0.5}, *A.view, *B.view);
                    }
                    graph.execute();
                } else {
                    cg::einsum(std::string_view(spec), T{2}, &*C.view, T{0.5}, *A.view, *B.view);
                }
                CHECK_THAT(*C.view, testing::close_to(want));
            }
        }
    }
}
