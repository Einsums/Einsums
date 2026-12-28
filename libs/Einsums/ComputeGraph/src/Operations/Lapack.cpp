//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/Detail/ErasedOperations.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/PackedGemm/ContractionKey.hpp>
#include <Einsums/Profile.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

#include "Record.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

// ── syev / heev ───────────────────────────────────────────────────────────────

namespace {
// The typed syev and heev both land here: the rank-erased syev handles a complex
// A with its real W. (The rank-erased heev overload drops the eigenvector flag,
// so it is not the one to call.)
template <typename T>
void run_syev(bool compute_eigenvectors, Impl<T> *A, Impl<RemoveComplexT<T>> *W) {
    if (compute_eigenvectors) {
        linear_algebra::detail::syev<true>(A, W);
    } else {
        linear_algebra::detail::syev<false>(A, W);
    }
}
} // namespace

template <typename T>
void eager_syev(bool compute_eigenvectors, Impl<T> &A, Impl<RemoveComplexT<T>> &W) {
    WAGGLE_ZONE(IsComplexV<T> ? "heev eager" : "syev eager");
    run_syev<T>(compute_eigenvectors, &A, &W);
}

template <typename T>
void capture_syev(CaptureContext &ctx, bool compute_eigenvectors, SlotRef a, SlotRef w) {
    constexpr bool hermitian = IsComplexV<T>;
    WAGGLE_ZONE(hermitian ? "heev capture" : "syev capture");

    // A is BOTH an input and an output: the decomposition overwrites it. Listing it only as
    // an output would let a reader of the original matrix be ordered after this node, and
    // listing it only as an input would leave the overwrite unordered against a later writer.
    //
    // The job flag is the one piece of state a saved file cannot recover from the operand lists,
    // because it is a template argument rather than a value. See SyevDescriptor and HeevDescriptor.
    std::vector<TensorId> const inputs{a.first};
    std::vector<TensorId> const outputs{a.first, w.first};
    constexpr auto              dtype = packed_gemm::get_scalar_type<T>();
    if constexpr (hermitian) {
        ctx.record_built(OpKind::Heev, "heev", dtype, 2, HeevDescriptor{.compute_eigenvectors = compute_eigenvectors}, inputs, outputs,
                         inputs, outputs);
    } else {
        ctx.record_built(OpKind::Syev, "syev", dtype, 2, SyevDescriptor{.compute_eigenvectors = compute_eigenvectors}, inputs, outputs,
                         inputs, outputs);
    }
}

// ── gesv ──────────────────────────────────────────────────────────────────────

template <typename T>
int eager_gesv(Impl<T> &A, Impl<T> &B) {
    WAGGLE_ZONE("gesv eager");
    return linear_algebra::detail::gesv(&A, &B);
}

template <typename T>
void capture_gesv(CaptureContext &ctx, SlotRef a, SlotRef b) {
    WAGGLE_ZONE("gesv capture");
    // Both operands are overwritten (B with X, A with its LU factors), so each is an input and
    // an output for the reason capture_syev gives for A.
    std::vector<TensorId> const ids{a.first, b.first};
    ctx.record_built(OpKind::Gesv, "gesv", packed_gemm::get_scalar_type<T>(), 2, GesvDescriptor{}, ids, ids, ids, ids);
}

// ── invert ────────────────────────────────────────────────────────────────────

template <typename T>
void eager_invert(Impl<T> &A) {
    WAGGLE_ZONE("invert eager");
    linear_algebra::detail::invert(&A);
}

template <typename T>
void capture_invert(CaptureContext &ctx, SlotRef a) {
    WAGGLE_ZONE("invert capture");
    ctx.record_built(OpKind::Invert, "invert", packed_gemm::get_scalar_type<T>(), 2, InvertDescriptor{},
                     std::span<TensorId const>{&a.first, 1}, std::span<TensorId const>{&a.first, 1}, {a.first}, {a.first});
}

// ── getrf / getrs ─────────────────────────────────────────────────────────────

namespace {
template <typename T>
int run_getrf(Impl<T> *A, std::vector<blas::int_t> *pivots) {
    // The typed linear_algebra::getrf grows a resizable pivot buffer to fit.
    auto const pivot_size = std::min(A->dim(0), A->dim(1));
    if (pivots->size() < pivot_size) {
        pivots->resize(pivot_size);
    }
    return linear_algebra::detail::getrf(A, pivots);
}
} // namespace

template <typename T>
int eager_getrf(Impl<T> &A, LuPivots &pivots) {
    WAGGLE_ZONE("getrf eager");
    return run_getrf<T>(&A, pivots.buffer().get());
}

template <typename T>
void capture_getrf(CaptureContext &ctx, SlotRef a, LuPivots const &pivots) {
    WAGGLE_ZONE("getrf capture");
    // The pivots are the node's second output: an operand, so a getrs reading them is ordered
    // after this node through the node lists. A is an input and an output, as for gesv.
    std::size_t const           order = a.second->dims.size() == 2 ? std::min(a.second->dims[0], a.second->dims[1]) : 0;
    TensorId const              p_id  = ctx.get_or_register_pivots(pivots, order);
    std::vector<TensorId> const inputs{a.first};
    std::vector<TensorId> const outputs{a.first, p_id};
    ctx.record_built(OpKind::Getrf, "getrf", packed_gemm::get_scalar_type<T>(), 2, GetrfDescriptor{}, inputs, outputs, inputs, outputs);
}

template <typename T>
int eager_getrs(Impl<T> const &A, LuPivots const &pivots, Impl<T> &B) {
    WAGGLE_ZONE("getrs eager");
    return linear_algebra::detail::getrs(A, *pivots.buffer(), &B);
}

template <typename T>
void capture_getrs(CaptureContext &ctx, SlotRef a, LuPivots const &pivots, SlotRef b) {
    WAGGLE_ZONE("getrs capture");
    // A and the pivots are read, and B is read and overwritten, so B is the trailing input.
    std::size_t const           order = a.second->dims.empty() ? 0 : a.second->dims[0];
    TensorId const              p_id  = ctx.get_or_register_pivots(pivots, order);
    std::vector<TensorId> const operands{a.first, p_id};
    ctx.record_built(OpKind::Getrs, "getrs", packed_gemm::get_scalar_type<T>(), b.second->rank, GetrsDescriptor{}, operands,
                     std::span<TensorId const>{&b.first, 1}, {a.first, p_id, b.first}, {b.first});
}

// ── posv / potrf / potrs / trtrs ─────────────────────────────────────────────

template <typename T>
int eager_posv(Impl<T> &A, Impl<T> &B) {
    WAGGLE_ZONE("posv eager");
    return linear_algebra::detail::posv(&A, &B);
}

template <typename T>
void capture_posv(CaptureContext &ctx, SlotRef a, SlotRef b) {
    WAGGLE_ZONE("posv capture");
    // Both operands are overwritten, as gesv's are.
    std::vector<TensorId> const ids{a.first, b.first};
    ctx.record_built(OpKind::Posv, "posv", packed_gemm::get_scalar_type<T>(), 2, PosvDescriptor{}, ids, ids, ids, ids);
}

template <typename T>
int eager_potrf(Impl<T> &A) {
    WAGGLE_ZONE("potrf eager");
    return linear_algebra::detail::potrf(&A);
}

template <typename T>
void capture_potrf(CaptureContext &ctx, SlotRef a) {
    WAGGLE_ZONE("potrf capture");
    ctx.record_built(OpKind::Potrf, "potrf", packed_gemm::get_scalar_type<T>(), 2, PotrfDescriptor{},
                     std::span<TensorId const>{&a.first, 1}, std::span<TensorId const>{&a.first, 1}, {a.first}, {a.first});
}

template <typename T>
void eager_potrs(Impl<T> const &A, Impl<T> &B) {
    WAGGLE_ZONE("potrs eager");
    linear_algebra::detail::potrs(A, &B);
}

template <typename T>
void capture_potrs(CaptureContext &ctx, SlotRef a, SlotRef b) {
    WAGGLE_ZONE("potrs capture");
    // The factor is read, and B is read and overwritten, so B is the trailing input.
    ctx.record_built(OpKind::Potrs, "potrs", packed_gemm::get_scalar_type<T>(), b.second->rank, PotrsDescriptor{},
                     std::span<TensorId const>{&a.first, 1}, std::span<TensorId const>{&b.first, 1}, {a.first, b.first}, {b.first});
}

template <typename T>
int eager_trtrs(bool lower, char trans, bool unit, Impl<T> const &A, Impl<T> &B) {
    WAGGLE_ZONE("trtrs eager");
    return linear_algebra::detail::trtrs(lower, trans, unit, A, &B);
}

template <typename T>
void capture_trtrs(CaptureContext &ctx, bool lower, char trans, bool unit, SlotRef a, SlotRef b) {
    WAGGLE_ZONE("trtrs capture");
    ctx.record_built(OpKind::Trtrs, "trtrs", packed_gemm::get_scalar_type<T>(), b.second->rank,
                     TrtrsDescriptor{.lower = lower, .trans = trans, .unit = unit}, std::span<TensorId const>{&a.first, 1},
                     std::span<TensorId const>{&b.first, 1}, {a.first, b.first}, {b.first});
}

// ── pow / qr / svd / det ─────────────────────────────────────────────────────

template <typename T>
void eager_pow(Impl<T> &C, Impl<T> const &A, double alpha, double cutoff) {
    WAGGLE_ZONE("pow eager");
    linear_algebra::detail::pow_into(A, static_cast<RemoveComplexT<T>>(alpha), static_cast<RemoveComplexT<T>>(cutoff), &C);
}

template <typename T>
void capture_pow(CaptureContext &ctx, SlotRef c, SlotRef a, double alpha, double cutoff) {
    WAGGLE_ZONE("pow capture");
    ctx.record_built(OpKind::Pow, "pow", packed_gemm::get_scalar_type<T>(), 2, PowDescriptor{.alpha = alpha, .cutoff = cutoff},
                     std::span<TensorId const>{&a.first, 1}, std::span<TensorId const>{&c.first, 1}, {a.first}, {c.first});
}

template <typename T>
void eager_qr(Impl<T> &Q, Impl<T> &R, Impl<T> const &A) {
    WAGGLE_ZONE("qr eager");
    linear_algebra::detail::qr_into(A, &Q, &R);
}

template <typename T>
void capture_qr(CaptureContext &ctx, SlotRef q, SlotRef r, SlotRef a) {
    WAGGLE_ZONE("qr capture");
    std::vector<TensorId> const inputs{a.first};
    std::vector<TensorId> const outputs{q.first, r.first};
    ctx.record_built(OpKind::Qr, "qr", packed_gemm::get_scalar_type<T>(), 2, QrDescriptor{}, inputs, outputs, inputs, outputs);
}

template <typename T>
void eager_svd(Impl<T> &U, Impl<RemoveComplexT<T>> &S, Impl<T> &Vt, Impl<T> const &A) {
    WAGGLE_ZONE("svd eager");
    linear_algebra::detail::svd_into(A, &U, &S, &Vt);
}

template <typename T>
void capture_svd(CaptureContext &ctx, SlotRef u, SlotRef s, SlotRef vt, SlotRef a) {
    WAGGLE_ZONE("svd capture");
    std::vector<TensorId> const inputs{a.first};
    std::vector<TensorId> const outputs{u.first, s.first, vt.first};
    ctx.record_built(OpKind::Svd, "svd", packed_gemm::get_scalar_type<T>(), 2, SvdDescriptor{}, inputs, outputs, inputs, outputs);
}

template <typename T>
auto returning_svd(bool divide, Impl<T> const &A, char job)
    -> std::tuple<std::optional<Tensor<T, 2>>, Tensor<RemoveComplexT<T>, 1>, std::optional<Tensor<T, 2>>> {
    return divide ? linear_algebra::detail::svd_dd(A, job) : linear_algebra::detail::svd(A, job, job);
}

template <typename T>
auto returning_truncated_svd(Impl<T> const &A, std::size_t k) -> std::tuple<Tensor<T, 2>, Tensor<RemoveComplexT<T>, 1>, Tensor<T, 2>> {
    return linear_algebra::truncated_svd(TensorView<T, 2>(A), k);
}

template <typename T>
auto returning_truncated_syev(Impl<T> const &A, std::size_t k) -> std::tuple<Tensor<T, 2>, Tensor<T, 1>> {
    return linear_algebra::truncated_syev(TensorView<T, 2>(A), k);
}

template <typename T>
auto returning_qr(Impl<T> const &A) -> std::tuple<Tensor<T, 2>, Tensor<T, 2>> {
    return linear_algebra::detail::qr(A);
}

template <typename T>
T eager_det(Impl<T> const &A) {
    WAGGLE_ZONE("det eager");
    return linear_algebra::detail::determinant(A);
}

template <typename T>
void capture_det(CaptureContext &ctx, TensorId r_id, SlotRef a, std::size_t rank) {
    WAGGLE_ZONE("det capture");
    ctx.record_built(OpKind::Det, "det", packed_gemm::get_scalar_type<T>(), rank, DetDescriptor{}, std::span<TensorId const>{&a.first, 1},
                     std::span<TensorId const>{&r_id, 1}, {a.first}, {r_id});
}

// ── sygv / gels ──────────────────────────────────────────────────────────────

template <typename T>
void eager_sygv(bool vectors, Impl<T> &A, Impl<T> &B, Impl<RemoveComplexT<T>> &W, std::string_view b_name) {
    WAGGLE_ZONE("sygv eager");
    linear_algebra::detail::sygv(vectors, &A, &B, &W, b_name);
}

template <typename T>
void capture_sygv(CaptureContext &ctx, bool vectors, SlotRef a, SlotRef b, SlotRef w) {
    WAGGLE_ZONE("sygv capture");
    std::vector<TensorId> const inputs{a.first, b.first};
    std::vector<TensorId> const outputs{a.first, b.first, w.first};
    ctx.record_built(OpKind::Sygv, IsComplexV<T> ? "hegv" : "sygv", packed_gemm::get_scalar_type<T>(), 2,
                     SygvDescriptor{.compute_eigenvectors = vectors}, inputs, outputs, inputs, outputs);
}

template <typename T>
void eager_gels(Impl<T> &A, Impl<T> &B, std::string_view a_name) {
    WAGGLE_ZONE("gels eager");
    linear_algebra::detail::gels(&A, &B, a_name);
}

template <typename T>
void capture_gels(CaptureContext &ctx, SlotRef a, SlotRef b) {
    WAGGLE_ZONE("gels capture");
    std::vector<TensorId> const ids{a.first, b.first};
    ctx.record_built(OpKind::Gels, "gels", packed_gemm::get_scalar_type<T>(), 2, GelsDescriptor{}, ids, ids, ids, ids);
}

#define EINSUMS_LAPACK_OPERATIONS(T)                                                                                                       \
    template EINSUMS_EXPORT void eager_syev<T>(bool, Impl<T> &, Impl<RemoveComplexT<T>> &);                                                \
    template EINSUMS_EXPORT void capture_syev<T>(CaptureContext &, bool, SlotRef, SlotRef);                                                \
    template EINSUMS_EXPORT int  eager_gesv<T>(Impl<T> &, Impl<T> &);                                                                      \
    template EINSUMS_EXPORT void capture_gesv<T>(CaptureContext &, SlotRef, SlotRef);                                                      \
    template EINSUMS_EXPORT void eager_invert<T>(Impl<T> &);                                                                               \
    template EINSUMS_EXPORT void capture_invert<T>(CaptureContext &, SlotRef);                                                             \
    template EINSUMS_EXPORT int  eager_getrf<T>(Impl<T> &, LuPivots &);                                                                    \
    template EINSUMS_EXPORT void capture_getrf<T>(CaptureContext &, SlotRef, LuPivots const &);                                            \
    template EINSUMS_EXPORT int  eager_getrs<T>(Impl<T> const &, LuPivots const &, Impl<T> &);                                             \
    template EINSUMS_EXPORT void capture_getrs<T>(CaptureContext &, SlotRef, LuPivots const &, SlotRef);                                   \
    template EINSUMS_EXPORT int  eager_posv<T>(Impl<T> &, Impl<T> &);                                                                      \
    template EINSUMS_EXPORT void capture_posv<T>(CaptureContext &, SlotRef, SlotRef);                                                      \
    template EINSUMS_EXPORT int  eager_potrf<T>(Impl<T> &);                                                                                \
    template EINSUMS_EXPORT void capture_potrf<T>(CaptureContext &, SlotRef);                                                              \
    template EINSUMS_EXPORT void eager_potrs<T>(Impl<T> const &, Impl<T> &);                                                               \
    template EINSUMS_EXPORT void capture_potrs<T>(CaptureContext &, SlotRef, SlotRef);                                                     \
    template EINSUMS_EXPORT int  eager_trtrs<T>(bool, char, bool, Impl<T> const &, Impl<T> &);                                             \
    template EINSUMS_EXPORT void capture_trtrs<T>(CaptureContext &, bool, char, bool, SlotRef, SlotRef);                                   \
    template EINSUMS_EXPORT void eager_sygv<T>(bool, Impl<T> &, Impl<T> &, Impl<RemoveComplexT<T>> &, std::string_view);                   \
    template EINSUMS_EXPORT void capture_sygv<T>(CaptureContext &, bool, SlotRef, SlotRef, SlotRef);                                       \
    template EINSUMS_EXPORT void eager_gels<T>(Impl<T> &, Impl<T> &, std::string_view);                                                    \
    template EINSUMS_EXPORT void capture_gels<T>(CaptureContext &, SlotRef, SlotRef);                                                      \
    template EINSUMS_EXPORT void eager_pow<T>(Impl<T> &, Impl<T> const &, double, double);                                                 \
    template EINSUMS_EXPORT void capture_pow<T>(CaptureContext &, SlotRef, SlotRef, double, double);                                       \
    template EINSUMS_EXPORT void eager_qr<T>(Impl<T> &, Impl<T> &, Impl<T> const &);                                                       \
    template EINSUMS_EXPORT void capture_qr<T>(CaptureContext &, SlotRef, SlotRef, SlotRef);                                               \
    template EINSUMS_EXPORT void eager_svd<T>(Impl<T> &, Impl<RemoveComplexT<T>> &, Impl<T> &, Impl<T> const &);                           \
    template EINSUMS_EXPORT void capture_svd<T>(CaptureContext &, SlotRef, SlotRef, SlotRef, SlotRef);                                     \
    template EINSUMS_EXPORT T    eager_det<T>(Impl<T> const &);                                                                            \
    template EINSUMS_EXPORT void capture_det<T>(CaptureContext &, TensorId, SlotRef, std::size_t);

EINSUMS_CG_ELEMENT_TYPES(EINSUMS_LAPACK_OPERATIONS)
#undef EINSUMS_LAPACK_OPERATIONS

#define EINSUMS_RETURNING_DECOMPOSITIONS(T)                                                                                                \
    template EINSUMS_EXPORT auto returning_svd<T>(bool, Impl<T> const &, char)                                                             \
        -> std::tuple<std::optional<Tensor<T, 2>>, Tensor<RemoveComplexT<T>, 1>, std::optional<Tensor<T, 2>>>;                             \
    template EINSUMS_EXPORT auto returning_truncated_svd<T>(Impl<T> const &, std::size_t)                                                  \
        -> std::tuple<Tensor<T, 2>, Tensor<RemoveComplexT<T>, 1>, Tensor<T, 2>>;                                                           \
    template EINSUMS_EXPORT auto returning_qr<T>(Impl<T> const &) -> std::tuple<Tensor<T, 2>, Tensor<T, 2>>;

EINSUMS_CG_ELEMENT_TYPES(EINSUMS_RETURNING_DECOMPOSITIONS)
#undef EINSUMS_RETURNING_DECOMPOSITIONS

template EINSUMS_EXPORT auto returning_truncated_syev<float>(Impl<float> const &, std::size_t)
    -> std::tuple<Tensor<float, 2>, Tensor<float, 1>>;
template EINSUMS_EXPORT auto returning_truncated_syev<double>(Impl<double> const &, std::size_t)
    -> std::tuple<Tensor<double, 2>, Tensor<double, 1>>;

EINSUMS_NAMESPACE_END(compute_graph::detail)
