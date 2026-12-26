//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>

#include <algorithm>
#include <barrier>
#include <memory>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

TEMPLATE_TEST_CASE("Subset RuntimeTensorView", "[tensor]", float, double, std::complex<float>, std::complex<double>) {
    using namespace einsums;

    SECTION("Subset View 7x7[1,:] -> 1x7") {
        size_t const size = 7;
        size_t const row  = 1;

        RuntimeTensor<TestType> I_original = create_random_tensor<TestType>("Original", size, size);
        auto                    I_view     = I_original(row, All);

        for (size_t i = 0; i < size; i++) {
            REQUIRE(I_original(row, i) == I_view(i));
        }
    }

    SECTION("Subset RuntimeView 7x7x7[4,:,:] -> 7x7") {
        size_t const size = 7;
        size_t const d1   = 4;

        RuntimeTensor<TestType> I_original = create_random_tensor<TestType>("Original", size, size, size);
        auto                    I_view     = I_original(d1, All, All);

        for (size_t i = 0; i < size; i++) {
            for (size_t j = 0; j < size; j++) {
                REQUIRE(I_original(d1, i, j) == I_view(i, j));
            }
        }
    }

    SECTION("Subset RuntimeView 7x7x7[4,3,:] -> 7") {
        size_t const size = 7;
        size_t const d1   = 4;
        size_t const d2   = 3;

        RuntimeTensor<TestType> I_original = create_random_tensor<TestType>("Original", size, size, size);
        auto                    I_view     = I_original(d1, d2, All);

        for (size_t i = 0; i < size; i++) {
            REQUIRE(I_original(d1, d2, i) == I_view(i));
        }
    }
}

TEMPLATE_TEST_CASE("Subset RuntimeTensor Conversion", "[tensor]", float, double, std::complex<float>, std::complex<double>) {
    using namespace einsums;

    SECTION("Subset View 7x7[1,:] -> 1x7") {
        size_t const size = 7;
        size_t const row  = 1;

        RuntimeTensor<TestType> I_original = create_random_tensor<TestType>("Original", size, size);
        auto                    I_view     = (TensorView<TestType, 1>)I_original(row, All);

        for (size_t i = 0; i < size; i++) {
            REQUIRE(I_original(row, i) == I_view(i));
        }
    }

    SECTION("Subset RuntimeView 7x7x7[4,:,:] -> 7x7") {
        size_t const size = 7;
        size_t const d1   = 4;

        RuntimeTensor<TestType> I_original = create_random_tensor<TestType>("Original", size, size, size);
        auto                    I_view     = (TensorView<TestType, 2>)I_original(d1, All, All);

        for (size_t i = 0; i < size; i++) {
            for (size_t j = 0; j < size; j++) {
                REQUIRE(I_original(d1, i, j) == I_view(i, j));
            }
        }
    }

    SECTION("Subset RuntimeView 7x7x7[4,3,:] -> 7") {
        size_t const size = 7;
        size_t const d1   = 4;
        size_t const d2   = 3;

        RuntimeTensor<TestType> I_original = create_random_tensor<TestType>("Original", size, size, size);
        auto                    I_view     = (TensorView<TestType, 1>)I_original(d1, d2, All);

        for (size_t i = 0; i < size; i++) {
            REQUIRE(I_original(d1, d2, i) == I_view(i));
        }
    }

    SECTION("Full View") {
        size_t const size = 7;

        RuntimeTensor<TestType> I_original = create_random_tensor<TestType>("Original", size, size);
        auto                    I_view     = (TensorView<TestType, 2>)I_original;

        for (size_t i = 0; i < size; i++) {
            for (size_t j = 0; j < size; j++) {
                REQUIRE(I_original(i, j) == I_view(i, j));
            }
        }
    }
}

TEST_CASE("Runtime Tensor Assignment") {
    using namespace einsums;
    RuntimeTensor<double> A{"A", std::vector<size_t>{10, 10}};
    A = create_random_tensor("A", 10, 10);
    RuntimeTensor<double> C{std::vector<size_t>{10, 10}};
    C                       = create_random_tensor("C", 10, 10);
    RuntimeTensor<double> D = create_random_tensor("D", 20, 20);
    RuntimeTensor<double> E;
    RuntimeTensor<double> F = C;
    E                       = A;
    auto D_view             = D(Range{0, 10}, Range{0, 10});

    REQUIRE(A.rank() == 2);

    Tensor<double, 4> B_base = create_random_tensor("B", 10, 10, 10, 10);

    RuntimeTensor<double> B = (RuntimeTensor<double>)B_base(Range{0, 5}, Range{1, 6}, Range{2, 7}, Range{3, 8});

    REQUIRE(B.rank() == 4);

    REQUIRE(A.data() != nullptr);
    REQUIRE(B.data() != nullptr);
    REQUIRE(C.data() != nullptr);
    REQUIRE(D.data() != nullptr);
    REQUIRE((E.data() != nullptr && E.data() != A.data()));
    REQUIRE((F.data() != nullptr && F.data() != C.data()));

    REQUIRE(A.data(std::array<ptrdiff_t, 2>{-1, 1}) != nullptr);

    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            for (int k = 0; k < 5; k++) {
                for (int l = 0; l < 5; l++) {
                    REQUIRE(B(std::vector<ptrdiff_t>{i, j, k, l}) == B_base(i, j + 1, k + 2, l + 3));
                }
            }
        }
    }

    A = C;

    auto const &C_const = *&C;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            REQUIRE(A(i, j) == C_const(i, j));
        }
    }

    A                   = D_view;
    auto const &D_const = *&D;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            REQUIRE(A(std::array<int, 2>{i, j}) == D_const(std::array<int, 2>{i, j}));
        }
    }

    D_view.zero();

    D_view = 1.0;

    for (int i = 0; i < 20; i++) {
        for (int j = 0; j < 20; j++) {
            if (i < 10 && j < 10) {
                REQUIRE(D(i, j) == 1.0);
            }
        }
    }

    // initializer list constructors
    REQUIRE_NOTHROW(RuntimeTensor<double>("test_tensor", {}));
    REQUIRE_NOTHROW(RuntimeTensor<double>("test_tensor", {3, 4, 5}));
    REQUIRE_NOTHROW(RuntimeTensor<double>({3, 4, 5}));
}

TEST_CASE("Runtime Tensor View Creation") {
    using namespace einsums;

    RuntimeTensor<double>        Base       = create_random_tensor(false, "Base", 10, 10, 10);
    RuntimeTensor<double> const &const_base = Base;

    RuntimeTensorView<double>        base_view{Base};
    RuntimeTensorView<double> const &const_base_view = base_view;

    Tensor<double, 3>        rank_base       = create_random_tensor(false, "rank_base", 10, 10, 10);
    Tensor<double, 3> const &const_rank_base = rank_base;

    TensorView<double, 3>        rank_view       = rank_base(All, All, All);
    TensorView<double, 3> const &const_rank_view = rank_view;

    RuntimeTensorView<double> A{Base, std::vector<size_t>{10, 100}}, B{A, std::vector<size_t>{100, 10}},
        C{Base, std::vector<size_t>{5, 5, 5}, std::vector<size_t>{100, 10, 1}, std::vector<size_t>{1, 2, 3}},
        D{RuntimeTensorView<double>(Base), std::vector<size_t>{5, 5, 5}, std::vector<size_t>{100, 10, 1}, std::vector<size_t>{1, 2, 3}},
        E{rank_view}, F{rank_base};

    RuntimeTensorView<double> const G{const_base, std::vector<size_t>{10, 100}}, H{const_base_view, std::vector<size_t>{100, 10}},
        I{const_rank_view}, J{const_rank_base};

    RuntimeTensorView<double> K = A(All, Range{0, 10});

    RuntimeTensorView<double> const L = G(All, Range{0, 10});

    REQUIRE(A.rank() == 2);
    REQUIRE(B.rank() == 2);
    REQUIRE(C.rank() == 3);
    REQUIRE(D.rank() == 3);
    REQUIRE(E.rank() == 3);
    REQUIRE(F.rank() == 3);
    REQUIRE(G.rank() == 2);
    REQUIRE(H.rank() == 2);
    REQUIRE(I.rank() == 3);
    REQUIRE(J.rank() == 3);

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                REQUIRE(A(i, j + k * 10) == Base(i, j, k));
                REQUIRE(B(i + j * 10, k) == Base(i, j, k));
                REQUIRE(E(i, j, k) == rank_base(i, j, k));
                REQUIRE(F(i, j, k) == rank_base(i, j, k));
                REQUIRE(G(i, j + k * 10) == Base(i, j, k));
                REQUIRE(H(i + j * 10, k) == Base(i, j, k));
                REQUIRE(I(i, j, k) == rank_base(i, j, k));
                REQUIRE(J(i, j, k) == rank_base(i, j, k));
            }
        }
    }

    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            for (int k = 0; k < 5; k++) {
                REQUIRE(C(i, j, k) == Base(k + 1, j + 2, i + 3));
                REQUIRE(D(i, j, k) == Base(k + 1, j + 2, i + 3));
            }
        }
    }

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            REQUIRE(K(i, j) == A(i, j));
            REQUIRE(L(i, j) == G(i, j));
        }
    }
}

TEST_CASE("Runtime Tensor View Assignment") {
    using namespace einsums;

    RuntimeTensor<double> Base      = create_random_tensor("Base", 10, 10, 10);
    RuntimeTensor<double> Base_copy = Base;

    RuntimeTensorView<double>        A       = Base(Range{5, 10}, Range{5, 10}, Range{5, 10});
    RuntimeTensorView<double> const &const_A = A;

    RuntimeTensor<double>        B       = create_random_tensor("B", 5, 5, 5);
    RuntimeTensor<double> const &const_B = B;

    RuntimeTensor<double>            Base2   = create_random_tensor("Base2", 10, 10, 10);
    RuntimeTensorView<double>        C       = Base2(Range{0, 5}, Range{0, 5}, Range{0, 5});
    RuntimeTensorView<double> const &const_C = C;

    Tensor<double, 3>     D = create_random_tensor("D", 5, 5, 5);
    TensorView<double, 3> E = D(All, All, All);

    Tensor<double, 3> const    &const_D = D;
    TensorView<double, 3> const const_E = E;

    A.zero();

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == 0);
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }

    A = 1.0;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == 1);
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }

    A = B;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == B(i - 5, j - 5, k - 5));
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }

    A = C;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == C(i - 5, j - 5, k - 5));
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }

    A = const_B;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == B(i - 5, j - 5, k - 5));
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }

    A = const_C;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == C(i - 5, j - 5, k - 5));
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }

    A = D;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == D(i - 5, j - 5, k - 5));
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }

    A = E;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == E(i - 5, j - 5, k - 5));
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }

    A = const_D;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == D(i - 5, j - 5, k - 5));
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }

    A = const_E;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < 10; k++) {
                if (i >= 5 && j >= 5 && k >= 5) {
                    REQUIRE(Base(i, j, k) == E(i - 5, j - 5, k - 5));
                } else {
                    REQUIRE(Base(i, j, k) == Base_copy(i, j, k));
                }
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────
// Phase A: RuntimeTensor lifecycle methods
//
// Mirrors the deferred-allocation API on GeneralTensor so ComputeGraph's
// Materialization / FreeInsertion / GPU-shadow passes work uniformly on
// runtime-rank operands. Each test exercises one of the SFINAE probes
// in libs/Einsums/ComputeGraph/include/Einsums/ComputeGraph/TensorHandle.hpp.
// ─────────────────────────────────────────────────────────────────────

TEMPLATE_TEST_CASE("RuntimeTensor lifecycle: materialize/release/is_materialized", "[tensor][runtime][lifecycle]", float, double,
                   std::complex<float>, std::complex<double>) {
    using namespace einsums;

    SECTION("default-constructed tensor is materialized (rank-0)") {
        RuntimeTensor<TestType> t;
        REQUIRE(t.is_materialized());
    }

    SECTION("named-with-dims tensor allocates eagerly and is materialized") {
        auto t = create_random_tensor<TestType>("eager", 3, 4);
        REQUIRE(t.is_materialized());
        REQUIRE(t.data() != nullptr);
        REQUIRE(t.size() == 12);
    }

    SECTION("release returns to deferred state, materialize re-allocates") {
        auto t = create_random_tensor<TestType>("cycle", 5, 5);
        REQUIRE(t.is_materialized());
        TestType const original_value = t(2, 2);

        t.release();
        REQUIRE_FALSE(t.is_materialized());
        // Dims preserved across release (FreeInsertion contract).
        REQUIRE(t.dim(0) == 5);
        REQUIRE(t.dim(1) == 5);

        t.materialize();
        REQUIRE(t.is_materialized());
        REQUIRE(t.data() != nullptr);
        REQUIRE(t.size() == 25);
        // Buffer is fresh, but writable; verify by writing then reading.
        t(2, 2) = original_value;
        REQUIRE(t(2, 2) == original_value);
    }

    SECTION("materialize is idempotent") {
        auto t = create_random_tensor<TestType>("idem", 3, 3);
        REQUIRE(t.is_materialized());
        auto *ptr_before = t.data();
        t.materialize();
        REQUIRE(t.is_materialized());
        REQUIRE(t.data() == ptr_before);
    }

    SECTION("release is idempotent") {
        auto t = create_random_tensor<TestType>("idem-release", 4);
        t.release();
        REQUIRE_FALSE(t.is_materialized());
        t.release();
        REQUIRE_FALSE(t.is_materialized());
    }
}

TEMPLATE_TEST_CASE("RuntimeTensor::set_data — swap-pointer support for GPU shadows", "[tensor][runtime][lifecycle]", float, double) {
    using namespace einsums;
    auto t = create_random_tensor<TestType>("swap-test", 4, 4);
    REQUIRE(t.is_materialized());

    auto *original = t.data();

    // Parallel buffer of the same shape; swap the tensor's internal
    // pointer to it.
    std::vector<TestType> shadow(t.size(), TestType{});
    t.set_data(shadow.data());
    REQUIRE(t.data() == shadow.data());

    t.set_data(original);
    REQUIRE(t.data() == original);
}

TEMPLATE_TEST_CASE("RuntimeTensor::resize — runtime shape change", "[tensor][runtime][lifecycle]", float, double) {
    using namespace einsums;

    SECTION("resize to a different shape allocates and updates dims") {
        RuntimeTensor<TestType> t = create_random_tensor<TestType>("rs", 3, 4);
        REQUIRE(t.size() == 12);

        t.resize(std::vector<size_t>{2, 5, 3});
        REQUIRE(t.rank() == 3);
        REQUIRE(t.dim(0) == 2);
        REQUIRE(t.dim(1) == 5);
        REQUIRE(t.dim(2) == 3);
        REQUIRE(t.size() == 30);
        REQUIRE(t.is_materialized());
    }

    SECTION("resize to the same shape is a no-op (preserves buffer)") {
        RuntimeTensor<TestType> t          = create_random_tensor<TestType>("nop", 4, 4);
        auto                   *ptr_before = t.data();
        t.resize(std::vector<size_t>{4, 4});
        REQUIRE(t.data() == ptr_before);
    }

    SECTION("variadic resize") {
        RuntimeTensor<TestType> t{std::vector<size_t>{1}};
        t.resize(2, 3, 4);
        REQUIRE(t.rank() == 3);
        REQUIRE(t.size() == 24);
    }

    SECTION("initializer-list resize") {
        RuntimeTensor<TestType> t{std::vector<size_t>{1}};
        t.resize({5, 6});
        REQUIRE(t.rank() == 2);
        REQUIRE(t.size() == 30);
    }
}

TEMPLATE_TEST_CASE("RuntimeTensor::resize_deferred — shape change without allocation", "[tensor][runtime][lifecycle]", float, double) {
    using namespace einsums;

    SECTION("resize_deferred on a released tensor changes dims without allocating") {
        RuntimeTensor<TestType> t = create_random_tensor<TestType>("def", 5, 5);
        t.release();
        REQUIRE_FALSE(t.is_materialized());

        t.resize_deferred(std::vector<size_t>{3, 7});
        REQUIRE_FALSE(t.is_materialized());
        REQUIRE(t.rank() == 2);
        REQUIRE(t.dim(0) == 3);
        REQUIRE(t.dim(1) == 7);

        // After materialize, the new shape is honored.
        t.materialize();
        REQUIRE(t.is_materialized());
        REQUIRE(t.size() == 21);
    }

    // A zero-size tensor needs no storage, so is_materialized() reports it materialized, and
    // resize_deferred once asserted on that: a graph's deferred intermediate with a zero extent
    // aborted Debug builds when LayoutAssignment re-laid it out.
    SECTION("resize_deferred reshapes a zero-size tensor, which holds no storage") {
        RuntimeTensor<TestType> t{std::vector<size_t>{0, 3}};
        REQUIRE(t.is_materialized());

        t.resize_deferred(std::vector<size_t>{3, 0});
        REQUIRE(t.dim(0) == 3);
        REQUIRE(t.dim(1) == 0);

        t.resize_deferred(std::vector<size_t>{2, 3});
        REQUIRE_FALSE(t.is_materialized());
        t.materialize();
        REQUIRE(t.size() == 6);
    }

    SECTION("variadic and initializer-list overloads work") {
        RuntimeTensor<TestType> a{std::vector<size_t>{4, 4}};
        a.release();
        a.resize_deferred(2, 3, 4);
        REQUIRE(a.rank() == 3);

        RuntimeTensor<TestType> b{std::vector<size_t>{4, 4}};
        b.release();
        b.resize_deferred({6, 7});
        REQUIRE(b.rank() == 2);
        REQUIRE(b.dim(0) == 6);
        REQUIRE(b.dim(1) == 7);
    }
}

TEST_CASE("RuntimeTensor liveness token tracks destruction", "[tensor][runtime][lifecycle]") {
    using namespace einsums;

    SECTION("token from a live tensor is not expired") {
        RuntimeTensor<double> const t;
        std::weak_ptr<void> const   w = t.liveness_token();
        REQUIRE_FALSE(w.expired());
    }

    SECTION("token expires once the tensor is destroyed") {
        // The graph's runtime validator holds exactly this weak_ptr to detect a
        // destroyed (dangling) captured tensor without ever touching its memory.
        // Unlike the old canary, this is definitive and free of UB.
        std::weak_ptr<void> w;
        {
            RuntimeTensor<double> const t;
            w = t.liveness_token();
            REQUIRE_FALSE(w.expired());
        }
        REQUIRE(w.expired());
    }
}
TEST_CASE("RuntimeTensor::reshape_view reinterprets without copying", "[tensor][runtime][view]") {
    using namespace einsums;

    RuntimeTensor<double> A("A", std::vector<size_t>{3, 4, 5});
    for (size_t i = 0; i < A.size(); ++i) {
        A.data()[i] = static_cast<double>(i);
    }

    SECTION("merging adjacent axes shares storage") {
        auto V = A.reshape_view({3, 20});
        REQUIRE(V.dim(0) == 3);
        REQUIRE(V.dim(1) == 20);
        REQUIRE(V.data() == A.data());
        V.data()[7] = -1.0;
        REQUIRE(A.data()[7] == -1.0);
    }

    SECTION("splitting is the inverse") {
        auto back = A.reshape_view({60}).reshape_view({3, 4, 5});
        for (size_t i = 0; i < A.size(); ++i) {
            REQUIRE(back.data()[i] == A.data()[i]);
        }
    }

    SECTION("a wrong element count throws") {
        REQUIRE_FALSE(A.reshapable_as_view({3, 4, 6}));
        REQUIRE_THROWS(A.reshape_view({3, 4, 6}));
    }

    SECTION("a gap on the fastest axis cannot be merged") {
        // Slicing axis 0 leaves consecutive axis-1 elements 3 apart in a run of
        // 2, so the first two axes no longer abut.
        auto S = A(Range{0, 2}, All, All);
        REQUIRE_FALSE(S.reshapable_as_view({4, 10}));
        REQUIRE_THROWS(S.reshape_view({4, 10}));
        // Merging the axes that still abut is fine.
        REQUIRE(S.reshapable_as_view({2, 20}));
    }
}

TEST_CASE("RuntimeTensor refuses a view while it has no storage", "[tensor][runtime][view][lifecycle]") {
    using namespace einsums;

    // A view copies its parent's data pointer when it is made. Taken while the
    // tensor was deferred, it kept that missing pointer after materialize(), and
    // a graph einsum reading it through a captured slice faulted in the GEMM.
    RuntimeTensor<double> t(RuntimeTensor<double>::deferred_alloc, "deferred", std::vector<size_t>{4, 6});
    REQUIRE_FALSE(t.is_materialized());

    REQUIRE_THROWS_AS(t(All, Range{0, 2}), std::logic_error);
    REQUIRE_THROWS_AS(t.transpose_view(), std::logic_error);
    REQUIRE_THROWS_AS(t.permute_view(std::vector<size_t>{1, 0}), std::logic_error);
    REQUIRE_THROWS_AS(t.reshape_view(std::vector<size_t>{24}), std::logic_error);
    REQUIRE_THROWS_AS(t.at_view(std::vector<einsums::SliceSpec>(2)), std::logic_error);
    REQUIRE_THROWS_AS(RuntimeTensorView<double>(t, std::vector<size_t>{24}), std::logic_error);

    // Once storage exists, the same view reads it.
    t.materialize();
    t.set_all(2.0);
    RuntimeTensorView<double> const col = t(All, Range{1, 2});
    REQUIRE(col.data() == t.data() + t.stride(1));
    REQUIRE(col(3, 0) == 2.0);
}

// Without move members a move fell back to the copy constructor, copying the whole buffer, and
// std::vector copied on growth because the move was not noexcept.
TEST_CASE("RuntimeTensor move", "[tensor][runtime][lifecycle]") {
    using namespace einsums;

    static_assert(std::is_nothrow_move_constructible_v<RuntimeTensor<double>>);
    static_assert(std::is_copy_assignable_v<RuntimeTensor<double>>);

    RuntimeTensor<double> A("A", std::vector<size_t>{4, 3});
    A.set_all(1.5);
    double const *storage = A.data();

    SECTION("construction takes the buffer without copying") {
        RuntimeTensor<double> B(std::move(A));

        CHECK(B.data() == storage);
        CHECK(B.name() == "A");
        CHECK(B.dim(0) == 4);
        CHECK(B(3, 2) == 1.5);

        // The moved-from tensor is empty and usable.
        CHECK(A.size() == 0);
        A = B;
        CHECK(A(3, 2) == 1.5);
        CHECK(A.data() != B.data());
    }

    SECTION("construction does not move the liveness token") {
        // The token names the object at an address; a graph that captured A must still see A die.
        std::weak_ptr<void> const token = A.liveness_token();
        RuntimeTensor<double>     B(std::move(A));

        CHECK_FALSE(B.liveness_token().lock() == token.lock());
    }

    SECTION("a view of the source follows the data") {
        RuntimeTensorView<double> const view = A(All, All);
        RuntimeTensor<double>           B(std::move(A));

        B(1, 1) = 7.0;
        CHECK(view(1, 1) == 7.0);
    }

    SECTION("assignment takes the buffer when nothing shares the target's") {
        RuntimeTensor<double> B("B", std::vector<size_t>{2, 2});
        B = std::move(A);

        CHECK(B.data() == storage);
        CHECK(B.dim(0) == 4);
        CHECK(B(3, 2) == 1.5);
        CHECK(A.size() == 0);
    }

    SECTION("assignment writes into a target whose storage is shared") {
        // A captured graph holds a shallow alias of its operands. Reassigning an input and replaying
        // has to show the graph the new data, so the target's block must not be swapped out.
        RuntimeTensor<double>       B("B", std::vector<size_t>{4, 3});
        RuntimeTensor<double> const captured = B.shallow_alias();
        B                                    = std::move(A);

        CHECK(B(3, 2) == 1.5);
        CHECK(captured.data() == B.data());
        CHECK(captured(3, 2) == 1.5);
    }

    SECTION("assignment to itself keeps the buffer") {
        auto &self = A;
        A          = std::move(self);

        CHECK(A.data() == storage);
        CHECK(A(3, 2) == 1.5);
    }

    SECTION("std::vector growth moves the buffers") {
        std::vector<RuntimeTensor<double>> tensors;
        tensors.push_back(std::move(A));
        for (int i = 0; i < 8; i++) {
            tensors.emplace_back("filler", std::vector<size_t>{2});
        }

        CHECK(tensors.front().data() == storage);
    }
}

// Views had no move constructor, so std::vector copied them on growth because the move was not noexcept.
TEST_CASE("RuntimeTensorView move", "[tensor][runtime][view]") {
    using namespace einsums;

    static_assert(std::is_nothrow_move_constructible_v<RuntimeTensorView<double>>);
    static_assert(std::is_copy_assignable_v<RuntimeTensorView<double>>);

    RuntimeTensor<double> A("A", std::vector<size_t>{4, 3});
    RuntimeTensor<double> B("B", std::vector<size_t>{4, 3});
    A.set_all(1.5);
    B.set_all(0.0);

    SECTION("construction keeps viewing the same data") {
        RuntimeTensorView<double> view = A(All, Range{1, 3});
        double const             *data = view.data();
        RuntimeTensorView<double> moved(std::move(view));

        CHECK(moved.data() == data);
        CHECK(moved.dim(1) == 2);
        CHECK(moved(3, 1) == 1.5);
    }

    SECTION("construction does not move the liveness token") {
        RuntimeTensorView<double> view  = A(All, All);
        std::weak_ptr<void> const token = view.liveness_token();
        RuntimeTensorView<double> moved(std::move(view));

        CHECK_FALSE(moved.liveness_token().lock() == token.lock());
    }

    SECTION("the moved view keeps the parent's storage alive") {
        auto parent = std::make_unique<RuntimeTensor<double>>("P", std::vector<size_t>{2, 2});
        parent->set_all(4.0);
        RuntimeTensorView<double> view = (*parent)(All, All);
        RuntimeTensorView<double> moved(std::move(view));
        parent.reset();

        CHECK(moved(1, 1) == 4.0);
    }

    SECTION("assigning a temporary view writes into the viewed data") {
        RuntimeTensorView<double> view = B(All, All);
        view                           = A(All, All);

        CHECK(view.data() == B.data());
        CHECK(B(3, 2) == 1.5);
    }
}

// Threads that capture one const tensor into graphs of their own each ask for its token. The first
// request used to write an unguarded shared_ptr, so two threads could be given different tokens, one
// of which expired at once and reported a live tensor as destroyed.
TEMPLATE_TEST_CASE("the first request for a liveness token is safe from many threads", "[tensor][runtime][lifecycle]",
                   einsums::RuntimeTensor<double>, einsums::RuntimeTensorView<double>, (einsums::Tensor<double, 2>),
                   (einsums::Tensor<double, 0>), einsums::TiledRuntimeTensor<double>) {
    constexpr int threads = 8;
    int           bad     = 0;
    for (int round = 0; round < 300; ++round) {
        TestType const                   tensor;
        std::vector<std::weak_ptr<void>> tokens(threads);
        std::barrier                     start(threads); // blocks: spinning starved a runner with fewer cores
        {
            std::vector<std::jthread> pool;
            for (int t = 0; t < threads; ++t) {
                pool.emplace_back([&, t] {
                    start.arrive_and_wait();
                    tokens[t] = tensor.liveness_token();
                });
            }
        }
        auto const token = tensor.liveness_token().lock();
        for (auto const &seen : tokens) {
            bad += static_cast<int>(token == nullptr || seen.lock() != token);
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("a copy has a liveness token of its own", "[tensor][runtime][lifecycle]") {
    using namespace einsums;

    RuntimeTensor<double>           A("A", std::vector<size_t>{3, 3});
    RuntimeTensorView<double> const view  = A(All, All);
    auto const                      token = view.liveness_token().lock();
    RuntimeTensorView<double> const copy(view);
    CHECK(copy.liveness_token().lock() != token);

    TiledRuntimeTensor<double> const tiled("T", std::vector<std::vector<int>>{{2, 2}, {2, 2}});
    auto const                       tiled_token = tiled.liveness_token().lock();
    TiledRuntimeTensor<double> const tiled_copy(tiled);
    CHECK(tiled_copy.liveness_token().lock() != tiled_token);
}

// Every slice used to be called "(unnamed view)", so a graph that used two of them had two operands of
// one name and could be neither bound nor saved.
TEST_CASE("RuntimeTensor slices are named after what they cover", "[RuntimeTensor][View]") {
    using namespace einsums;
    RuntimeTensor<double> X("X", std::vector<size_t>{4, 5, 6});
    X.zero();
    auto const &C = X;

    CHECK(X(Range{0, 2}, All, 3).name() == "X[0:2,:,3]");
    CHECK(C(Range{0, 2}, All, 3).name() == "X[0:2,:,3]");
    CHECK(X(All, All, -1).name() == "X[:,:,5]");  // counted from the end
    CHECK(X(Range{1, 3}).name() == "X[1:3,:,:]"); // the axes left out are whole

    // A slice of a slice reads as it was written.
    auto top = X(Range{0, 4}, All, 0);
    CHECK(top(1, All).name() == "X[:,:,0][1,:]");

    // The path Python's subscript takes, which has a step.
    using Kind = SliceSpec::Kind;
    std::vector<SliceSpec> const specs{{.kind = Kind::Range, .start = 0, .stop = 4, .step = 2}, {.kind = Kind::Index, .index = 1}, {}};
    CHECK(X.at_view(specs).name() == "X[0:4:2,1,:]");
    CHECK(RuntimeTensorView<double>(X).at_view(specs).name() == "X[0:4:2,1,:]");

    top.set_name("top");
    CHECK(top.name() == "top");
    CHECK(top(1, All).name() == "top[1,:]");
}

// Every way to make a view, from a tensor and from a view, const and not: each names the same elements and keeps the
// storage alive once the tensor is gone.
TEST_CASE("RuntimeTensor views name the right elements and keep the storage", "[tensor][runtime][view]") {
    using namespace einsums;
    using View = RuntimeTensorView<double>;

    auto check = [](auto const &make, std::vector<size_t> const &dims, auto const &parent_index) {
        std::optional<View> view;
        {
            RuntimeTensor<double> tensor("a", {2, 3});
            for (size_t j = 0; j < 3; j++) {
                for (size_t i = 0; i < 2; i++) {
                    tensor(i, j) = static_cast<double>(10 * i + j);
                }
            }
            view.emplace(make(tensor));
            CHECK(view->storage() == tensor.storage());
        }
        REQUIRE(view->dims() == dims);
        for (size_t j = 0; j < (dims.size() > 1 ? dims[1] : 1); j++) {
            for (size_t i = 0; i < dims[0]; i++) {
                std::vector<size_t> at{i, j};
                at.resize(dims.size());
                auto const [row, column] = parent_index(i, j);
                CHECK(view->impl().subscript(at) == static_cast<double>(10 * row + column));
            }
        }
    };

    auto const same      = [](size_t i, size_t j) { return std::pair{i, j}; };
    auto const swapped   = [](size_t i, size_t j) { return std::pair{j, i}; };
    auto const flattened = [](size_t i, size_t) { return std::pair{i % 2, i / 2}; };
    auto const reshaped  = [](size_t i, size_t j) { return std::pair{(i + 3 * j) % 2, (i + 3 * j) / 2}; };

    // The operation on the tensor, on a const tensor, on a view of it, and on a const view.
    auto each = [&](auto const &op, std::vector<size_t> const &dims, auto const &parent_index) {
        check([&](RuntimeTensor<double> &a) -> View { return op(a); }, dims, parent_index);
        check([&](RuntimeTensor<double> &a) -> View { return op(std::as_const(a)); }, dims, parent_index);
        check(
            [&](RuntimeTensor<double> &a) -> View {
                View v(a);
                return op(v);
            },
            dims, parent_index);
        check(
            [&](RuntimeTensor<double> &a) -> View {
                View const v(a);
                return op(v);
            },
            dims, parent_index);
    };
    each([](auto &a) { return a.transpose_view(); }, {3, 2}, swapped);
    each([](auto &a) { return a.to_column_major(); }, {2, 3}, same);
    each([](auto &a) { return a.to_row_major(); }, {3, 2}, swapped);
    each([](auto &a) { return a.reshape_view(std::vector<size_t>{3, 2}); }, {3, 2}, reshaped);
    each([](auto &a) { return a.to_rank_1_view(); }, {6}, flattened);
    each([](auto &a) { return a.tie_indices(0, 1); }, {2}, [](size_t i, size_t) { return std::pair{i, i}; });
}

TEST_CASE("RuntimeTensorView flattens only what one increment reaches", "[tensor][runtime][view]") {
    using namespace einsums;
    RuntimeTensor<double> tensor("a", {4, 3});
    for (size_t n = 0; n < tensor.size(); n++) {
        tensor.data()[n] = static_cast<double>(n);
    }

    // One row: every fourth element.
    auto const row = tensor(Range{1, 2}, All).to_rank_1_view();
    REQUIRE(row.dims() == std::vector<size_t>{3});
    CHECK(row(0) == 1.0);
    CHECK(row(1) == 5.0);
    CHECK(row(2) == 9.0);

    // A block has gaps, and used to come back as the first four elements of the tensor's memory.
    auto const block = tensor(Range{0, 2}, Range{0, 2});
    CHECK_THROWS_AS(block.to_rank_1_view(), TensorCompatError);
}

TEST_CASE("RuntimeTensor element and slice access from Python's side", "[tensor][runtime]") {
    using namespace einsums;
    RuntimeTensor<double> tensor("a", {2, 3});
    tensor.zero();
    tensor(1, 2) = 7.0;
    RuntimeTensorView<double> view(tensor);

    CHECK(tensor.at_element({1, 2}) == 7.0);
    CHECK(view.at_element({1, 2}) == 7.0);
    CHECK_THROWS_AS(tensor.at_view({}), std::invalid_argument);
    CHECK_THROWS_AS(view.at_view({}), std::invalid_argument);
    CHECK(tensor.strides() == view.strides());
    CHECK(tensor.is_column_major());
    CHECK(view.is_column_major());
    CHECK_FALSE(view.is_row_major());
    CHECK(tensor.full_view_of_underlying());
    CHECK(view.full_view_of_underlying());

    double sum = 0.0;
    for (double &value : tensor) {
        value += 1.0;
    }
    for (double const value : std::as_const(tensor)) {
        sum += value;
    }
    CHECK(sum == 13.0);
    CHECK(tensor.cend() - tensor.cbegin() == 6);
    CHECK(tensor.exported_begin() == tensor.begin());

    TensorView<double, 2> const typed = view;
    CHECK(typed(1, 2) == 8.0);
    CHECK_THROWS_AS((static_cast<TensorView<double, 3>>(view)), DimensionError);

    // A rank-0 tensor's one element.
    RuntimeTensor<double> scalar("s", std::vector<size_t>{});
    scalar() = 3.0;
    CHECK(std::as_const(scalar)() == 3.0);
    RuntimeTensorView<double> one(scalar);
    one() = 4.0;
    CHECK(std::as_const(one)() == 4.0);
    CHECK(scalar() == 4.0);
}

TEST_CASE("RuntimeTensor - elements are iterated in storage order", "[tensor]") {
    using namespace einsums;

    RuntimeTensor<double> tensor("iterated", {2, 3}, /*row_major=*/false);
    double                next = 0.0;
    for (auto &element : tensor) {
        element = next++;
    }
    CHECK(tensor(1, 0) == 1.0);
    CHECK(tensor(0, 2) == 4.0);
    auto const &constant = tensor;
    CHECK(constant.end() - constant.begin() == 6);
    CHECK(constant.cend() - constant.cbegin() == 6);
    CHECK(*constant.cbegin() == 0.0);
    CHECK(*tensor.exported_begin() == 0.0);
    CHECK(tensor.at_element({1, 2}) == 5.0);
    CHECK_THROWS(tensor.at_view({}));

    // One with no storage has nothing to iterate, and refuses to be read.
    RuntimeTensor<double> const deferred(RuntimeTensor<double>::deferred_alloc, "deferred", {2, 3});
    CHECK(deferred.begin() == deferred.end());
    CHECK_THROWS_AS(deferred.at_element({0, 0}), std::logic_error);

    RuntimeTensor<double> scalar("scalar", std::vector<size_t>{});
    scalar() = 2.5;
    CHECK(std::as_const(scalar)() == 2.5);
}

// The source of an assignment may lie in the destination's own buffer, which assigning used to resize and overwrite
// while it was still being read.
TEST_CASE("Assigning a tensor from a view of itself", "[tensor]") {
    using namespace einsums;

    constexpr size_t n     = 37;
    auto const       value = [](size_t i, size_t j) { return static_cast<double>((100 * i) + j); };

    RuntimeTensor<double> original("original", {n, n});
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            original(i, j) = value(i, j);
        }
    }

    SECTION("RuntimeTensor, its transpose") {
        auto tensor  = original;
        tensor       = tensor.transpose_view();
        size_t wrong = 0;
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                wrong += tensor(i, j) != value(j, i);
            }
        }
        CHECK(wrong == 0);
    }
    SECTION("RuntimeTensor, a block") {
        auto tensor = original;
        tensor      = tensor(Range{3, 20}, Range{5, 30});
        REQUIRE(tensor.dims() == std::vector<size_t>{17, 25});
        size_t wrong = 0;
        for (size_t i = 0; i < 17; i++) {
            for (size_t j = 0; j < 25; j++) {
                wrong += tensor(i, j) != value(i + 3, j + 5);
            }
        }
        CHECK(wrong == 0);
    }
    SECTION("Tensor, its transpose") {
        Tensor<double, 2> tensor("tensor", n, n);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                tensor(i, j) = value(i, j);
            }
        }
        tensor       = tensor.transpose_view();
        size_t wrong = 0;
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                wrong += tensor(i, j) != value(j, i);
            }
        }
        CHECK(wrong == 0);
    }
    SECTION("A view, from an overlapping one") {
        auto tensor = original;
        auto lower = tensor(Range{1, n}, All), upper = tensor(Range{0, n - 1}, All);
        lower        = upper;
        size_t wrong = 0;
        for (size_t i = 1; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                wrong += tensor(i, j) != value(i - 1, j);
            }
        }
        CHECK(wrong == 0);
    }
}

// Assigning gives a tensor storage of its own and lets go of memory it held from a pool. That memory may be freed, or
// carved for another tensor, as soon as it is let go, so the copy out of it has to come first.
TEST_CASE("Assigning a pooled tensor from a view of itself", "[tensor][pool]") {
    using namespace einsums;

    constexpr size_t    n = 5;
    std::vector<double> memory(n * n);
    bool                released = false;

    RuntimeTensor<double> tensor(RuntimeTensor<double>::deferred_alloc, "pooled", {n, n});
    tensor.materialize_into(memory.data(), std::shared_ptr<void const>(memory.data(), [&](void const *) {
                                std::ranges::fill(memory, -1.0);
                                released = true;
                            }));
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            tensor(i, j) = static_cast<double>((10 * i) + j);
        }
    }

    size_t wrong = 0;
    SECTION("RuntimeTensorView") {
        tensor = tensor.transpose_view();
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                wrong += tensor(i, j) != static_cast<double>((10 * j) + i);
            }
        }
    }
    SECTION("TensorView") {
        tensor = TensorView<double, 2>(tensor.transpose_view());
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                wrong += tensor(i, j) != static_cast<double>((10 * j) + i);
            }
        }
    }
    SECTION("another handle on the same storage") {
        auto const alias = tensor.shallow_alias();
        tensor           = alias;
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                wrong += tensor(i, j) != static_cast<double>((10 * i) + j);
            }
        }
    }
    CHECK(wrong == 0);
    CHECK(released);
}

TEST_CASE("RuntimeTensor permute_view takes only a permutation of the axes", "[tensor][runtime][view]") {
    using namespace einsums;
    RuntimeTensor<double> tensor("a", {2, 3, 4});
    tensor.zero();
    tensor(1, 2, 3) = 5.0;

    auto const view = tensor.permute_view({2, 0, 1});
    CHECK(view.dims() == std::vector<size_t>{4, 2, 3});
    CHECK(view(3, 1, 2) == 5.0);
    CHECK(RuntimeTensorView<double>(view).permute_view({1, 2, 0})(1, 2, 3) == 5.0);

    // An axis past the last was read from beyond the extents, and the rest made views of the wrong elements.
    RuntimeTensorView<double> whole(tensor);
    for (std::vector<size_t> const &perm : {std::vector<size_t>{0, 1, 7}, {0, 1, 3}, {0, 0, 1}, {0, 1}, {0, 1, 2, 0}, {}}) {
        CAPTURE(perm);
        CHECK_THROWS_AS(tensor.permute_view(perm), std::invalid_argument);
        CHECK_THROWS_AS(whole.permute_view(perm), std::invalid_argument);
    }
}

TEST_CASE("reshapable_as_view says what reshape_view does", "[tensor][runtime][view]") {
    using namespace einsums;
    auto const agree = [](RuntimeTensorView<double> tensor, std::vector<size_t> const &dims, bool expected) {
        CAPTURE(tensor.dims(), dims);
        CHECK(tensor.reshapable_as_view(dims) == expected);
        if (expected) {
            CHECK(tensor.reshape_view(dims).dims() == dims);
        } else {
            CHECK_THROWS(tensor.reshape_view(dims));
        }
    };
    RuntimeTensor<double> const empty("empty", {0, 3});
    agree(empty, {5}, false);
    agree(empty, {}, false);
    agree(empty, {0}, true);
    agree(empty, {7, 0, 2}, true);

    RuntimeTensor<double> const single("single", {1, 1});
    agree(single, {}, true);
    agree(single, {1}, true);
    agree(single, {2}, false);

    RuntimeTensor<double> matrix("matrix", {4, 3});
    agree(matrix, {2, 6}, true);
    agree(matrix, {}, false);
    agree(matrix(Range{0, 2}, All), {6}, false);
}
