//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/Tensor/Options.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "FileCalls.hpp"

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// Points the scratch directory at an empty one for its lifetime.
class ScratchDirectory {
  public:
    explicit ScratchDirectory(std::string const &name) : _before{config::get(option::ScratchDir)} {
        _path = std::filesystem::temp_directory_path() / ("einsums_accelerator_history_" + name);
        std::filesystem::remove_all(_path);
        std::filesystem::create_directories(_path);
        config::set(option::ScratchDir, _path.string());
    }
    ~ScratchDirectory() {
        config::set(option::ScratchDir, _before);
        std::filesystem::remove_all(_path);
    }
    ScratchDirectory(ScratchDirectory const &)            = delete;
    ScratchDirectory &operator=(ScratchDirectory const &) = delete;
    ScratchDirectory(ScratchDirectory &&)                 = delete;
    ScratchDirectory &operator=(ScratchDirectory &&)      = delete;

    [[nodiscard]] size_t files() const {
        return static_cast<size_t>(std::distance(std::filesystem::directory_iterator{_path}, std::filesystem::directory_iterator{}));
    }

  private:
    std::string           _before;
    std::filesystem::path _path;
};

/// What a run leaves behind that a test compares.
template <typename T>
struct Outcome {
    std::vector<T>      amplitudes;
    std::vector<double> norms;
    std::vector<double> coefficients;
    size_t              memory{0}, disk{0};
};

template <typename T>
T wave(double x) {
    if constexpr (IsComplexV<T>) {
        return T{static_cast<RemoveComplexT<T>>(std::cos(x)), static_cast<RemoveComplexT<T>>(std::sin(0.7 * x))};
    } else {
        return static_cast<T>(std::cos(x));
    }
}

/// Steps over a matrix of @p rows rows, a carried vector and, when @p strided, a transposed view of the matrix in place of itself. The
/// errors shrink and point in different directions, and what is fed in does not depend on what comes out.
template <typename T>
Outcome<T> drive(cg::AcceleratorMethod method, cg::AcceleratorOptions const &options, size_t rows, int steps, bool strided = false) {
    RuntimeTensor<T> t("t", std::vector<size_t>{rows, 3}), s("s", std::vector<size_t>{rows, 3});
    RuntimeTensor<T> c("c", std::vector<size_t>{7}), d("d", std::vector<size_t>{7});
    auto             acc = cg::make_accelerator<T>(method, options);
    if (strided) {
        auto tt = t.transpose_view(), st = s.transpose_view();
        cg::accelerator_add_pair(acc.get(), &tt, &st, 2.0);
    } else {
        cg::accelerator_add_pair(acc.get(), &t, &s, 2.0);
    }
    cg::accelerator_add_pair(acc.get(), &c, &d, 0.0);
    Outcome<T> out;
    for (int it = 0; it < steps; it++) {
        double const size = std::pow(0.6, it);
        for (auto [amplitude, step] : {std::pair{&t, &s}, std::pair{&c, &d}}) {
            for (size_t i = 0; i < step->size(); i++) {
                double const x       = 0.37 * static_cast<double>(i % 1009) * (it + 1) + it;
                step->data()[i]      = static_cast<T>(size) * wave<T>(x);
                amplitude->data()[i] = wave<T>(static_cast<double>(i % 613)) + step->data()[i];
            }
        }
        acc->step();
        out.norms.push_back(acc->diagnostics().error_norm);
        out.memory = std::max(out.memory, acc->history_bytes());
        out.disk   = std::max(out.disk, acc->history_disk_bytes());
    }
    out.amplitudes.assign(t.data(), t.data() + t.size());
    out.amplitudes.insert(out.amplitudes.end(), c.data(), c.data() + c.size());
    out.coefficients = acc->diagnostics().coefficients;
    return out;
}

template <typename T>
void require_close(Outcome<T> const &got, Outcome<T> const &want, double tol) {
    REQUIRE(got.coefficients.size() == want.coefficients.size());
    for (size_t i = 0; i < want.coefficients.size(); i++) {
        CHECK_THAT(got.coefficients[i], Catch::Matchers::WithinAbs(want.coefficients[i], tol));
    }
    for (size_t i = 0; i < want.norms.size(); i++) {
        CHECK_THAT(got.norms[i], Catch::Matchers::WithinRel(want.norms[i], tol));
    }
    double worst = 0.0;
    for (size_t i = 0; i < want.amplitudes.size(); i++) {
        worst = std::max(worst, static_cast<double>(std::abs(got.amplitudes[i] - want.amplitudes[i])));
    }
    CHECK(worst < tol);
}

} // namespace

// Tensors of more than one block, so the sums are split, and the smallest buffer there is, so that they are read in several goes.
TEMPLATE_TEST_CASE("AcceleratorHistory - on disk does what in memory does", "[TensorIO][DIIS][CROP]", float, double, std::complex<float>,
                   std::complex<double>) {
    using T           = TestType;
    auto const   kind = GENERATE(cg::AcceleratorMethod::Diis, cg::AcceleratorMethod::Crop);
    double const beta = GENERATE(0.0, -0.3);
    bool const   view = GENERATE(false, true);
    CAPTURE(cg::accelerator_method_name(kind), beta, view);
    ScratchDirectory const scratch("same");
    size_t const           rows  = 30011;
    size_t const           least = 4 * cg::detail::history_chunk * sizeof(T);
    cg::AcceleratorOptions options{.k = 3, .beta = beta};
    double const           tol    = std::is_same_v<RemoveComplexT<T>, float> ? 2e-3 : 1e-10;
    auto const             memory = drive<T>(kind, options, rows, 6, view);
    CHECK(memory.disk == 0);

    options.history      = cg::AcceleratorHistory::Disk;
    options.buffer_bytes = least;
    auto const small     = drive<T>(kind, options, rows, 6, view);
    require_close(small, memory, tol);
    CHECK(small.memory == least);
    // Three snapshots of the matrix and its step, and of the carried vector, whose step is kept only to be mixed in.
    CHECK(small.disk == 3 * (2 * 3 * rows + (beta != 0.0 ? 14 : 7)) * sizeof(T));

    // More buffer is fewer reads and not one bit of difference.
    options.buffer_bytes = 2 * least + 12345;
    auto const large     = drive<T>(kind, options, rows, 6, view);
    CHECK(large.memory == 4 * 2 * cg::detail::history_chunk * sizeof(T));
    CHECK(large.amplitudes == small.amplitudes);
    CHECK(large.norms == small.norms);
    CHECK(large.coefficients == small.coefficients);
    CHECK(scratch.files() == 0);
}

TEST_CASE("AcceleratorHistory - every option means on disk what it does in memory", "[TensorIO][DIIS][CROP]") {
    ScratchDirectory const scratch("options");
    auto const             kind = GENERATE(cg::AcceleratorMethod::Diis, cg::AcceleratorMethod::Crop);
    cg::AcceleratorOptions options =
        GENERATE(cg::AcceleratorOptions{.k = 4}, cg::AcceleratorOptions{.k = 4, .rcond = 0.05}, cg::AcceleratorOptions{.k = 4, .start = 3},
                 cg::AcceleratorOptions{.k = 3, .evict = cg::AcceleratorEviction::LargestError},
                 cg::AcceleratorOptions{.k = 4, .restart = 1.0001}, cg::AcceleratorOptions{.k = 1, .beta = -0.5});
    auto const memory = drive<double>(kind, options, 50, 9);
    options.history   = cg::AcceleratorHistory::Disk;
    auto const disk   = drive<double>(kind, options, 50, 9);
    require_close(disk, memory, 1e-9);
    // A buffer no larger than the tensors can use.
    CHECK(disk.memory == static_cast<size_t>(options.k + 1) * 150 * sizeof(double));
}

TEST_CASE("AcceleratorHistory - the file goes with the accelerator, a reset or a failed step", "[TensorIO][DIIS]") {
    ScratchDirectory const scratch("cleanup");
    RuntimeTensor<double>  t("t", std::vector<size_t>{4}), s("s", std::vector<size_t>{4});
    auto const             fill = [&](int it) {
        for (size_t i = 0; i < 4; i++) {
            t.data()[i] = std::sin(static_cast<double>(i) + it);
            s.data()[i] = std::cos(static_cast<double>(i * i) + it);
        }
    };
    {
        cg::DiisAccelerator<double> acc(cg::AcceleratorOptions{.k = 3, .history = cg::AcceleratorHistory::Disk});
        cg::accelerator_add_pair(&acc, &t, &s);
        CHECK(scratch.files() == 0);
        for (int it = 0; it < 5; it++) {
            fill(it);
            acc.step();
            CHECK(scratch.files() == 1);
        }
        CHECK(acc.history_disk_bytes() == 3 * 8 * sizeof(double));
        acc.reset();
        CHECK(scratch.files() == 0);
        CHECK(acc.history_bytes() == 0);
        CHECK(acc.history_disk_bytes() == 0);

        for (int it = 0; it < 2; it++) {
            fill(it);
            acc.step();
        }
        {
            tensor_io::file_calls::FileCallHook const full(
                [](tensor_io::detail::FileCall const &) -> bool { throw std::runtime_error("the disk is full"); });
            fill(2);
            CHECK_THROWS_AS(acc.step(), std::runtime_error);
        }
        CHECK(scratch.files() == 0);
        CHECK(acc.history_size() == 0);
        // It starts over.
        fill(3);
        acc.step();
        CHECK(acc.history_size() == 1);
        CHECK(scratch.files() == 1);
        // Another has a file of its own.
        cg::CropAccelerator<double> other(cg::AcceleratorOptions{.k = 3, .history = cg::AcceleratorHistory::Disk});
        cg::accelerator_add_pair(&other, &t, &s);
        other.step();
        CHECK(scratch.files() == 2);
    }
    CHECK(scratch.files() == 0);
}

TEST_CASE("AcceleratorHistory - what a history on disk refuses", "[TensorIO][DIIS]") {
    ScratchDirectory const scratch("refusals");
    size_t const           least = 9 * cg::detail::history_chunk * sizeof(double);
    CHECK_THROWS_AS(cg::DiisAccelerator<double>(cg::AcceleratorOptions{.history = cg::AcceleratorHistory::Disk, .buffer_bytes = least - 1}),
                    std::invalid_argument);
    // In memory the buffer is not used.
    CHECK_NOTHROW(cg::DiisAccelerator<double>(cg::AcceleratorOptions{.buffer_bytes = 0}));
    cg::DiisAccelerator<double> acc(cg::AcceleratorOptions{.history = cg::AcceleratorHistory::Disk, .buffer_bytes = least});
    TiledRuntimeTensor<double>  tiled("tiled", std::vector<std::vector<int>>{{2, 2}});
    CHECK_THROWS_AS(cg::accelerator_add_pair(&acc, &tiled, &tiled), std::invalid_argument);

    cg::DiisAccelerator<double> node(cg::AcceleratorOptions{.history = cg::AcceleratorHistory::Disk}, {1.0});
    RuntimeTensor<double>       a("a", std::vector<size_t>{2, 3}), b("b", std::vector<size_t>{3, 2});
    a.zero();
    b.zero();
    auto const step = [&](RuntimeTensor<double> &x) {
        cg::AcceleratorOperands<double> operands;
        operands.add_pair(RuntimeTensorView<double>(x), RuntimeTensorView<double>(x));
        node.step_over(operands);
    };
    step(a);
    CHECK_THROWS_AS(step(b), std::logic_error);
    // A shape is checked before anything is written, so the history stands.
    CHECK(node.history_size() == 1);
    node.reset();
    CHECK_NOTHROW(step(b));
}

TEST_CASE("AcceleratorHistory - a graph plans for the buffer", "[TensorIO][DIIS]") {
    ScratchDirectory const scratch("planning");
    size_t const           rows = GENERATE(size_t{50}, size_t{200000});
    RuntimeTensor<double>  t("t", std::vector<size_t>{rows}), s("s", std::vector<size_t>{rows});
    t.zero();
    s.zero();
    s.data()[0] = 1.0;
    auto acc    = std::make_shared<cg::DiisAccelerator<double>>(
        cg::AcceleratorOptions{.k = 3, .history = cg::AcceleratorHistory::Disk, .buffer_bytes = 3000000});
    cg::accelerator_add_pair(acc.get(), &t, &s);
    cg::Graph graph("spilled");
    {
        cg::CaptureGuard const guard(graph);
        cg::accelerator_step(acc);
    }
    size_t const planned = cg::detail::node_workspace_bytes(graph, graph.nodes().front());
    CHECK(planned <= 3000000);
    graph.execute();
    CHECK(acc->history_bytes() == planned);
    CHECK(graph.last_run().resident_bytes == planned + 2 * rows * sizeof(double));
}
