//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file Solve.hpp
/// @brief Iterative solvers whose operator is a captured graph.

#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraphTypes/Ids.hpp>
#include <Einsums/Concepts/TensorConcepts.hpp>
#include <Einsums/Config/ExportDefinitions.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Python/Annotations.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>

#include <complex>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

/**
 * @brief A solve recorded in a graph: where to capture its operator, and how its last run went.
 *
 * Refers to the node's own bodies and state, so it stays valid while passes rewrite the graph.
 * @versionadded{2.0.0}
 */
class APIARY_EXPOSE APIARY_MODULE("graph") APIARY_HOLDER(std::shared_ptr) IterativeSolve {
  public:
    /// @param[in] descriptor The node's descriptor, whose bodies and state are shared.
    explicit IterativeSolve(SolveDescriptor const &descriptor)
        : _body(descriptor.body), _correction(descriptor.correction), _adjoint(descriptor.adjoint), _state(descriptor.state) {}

    /// Capture the product here: read every trial tensor, overwrite every image tensor.
    APIARY_EXPOSE APIARY_GETTER("body") APIARY_RVP(reference_internal) [[nodiscard]] Graph &body() const { return *_body; }

    /// Capture here what a correction goes through before it is used: a projection onto a symmetry, or a
    /// preconditioner the diagonal does not cover. It edits the trial tensors in place.
    /// @throws std::logic_error When the solve was added without one.
    APIARY_EXPOSE APIARY_GETTER("correction") APIARY_RVP(reference_internal) [[nodiscard]] Graph &correction() const {
        if (_correction == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::logic_error, "this solve has no correction body; ask for one when adding it");
        }
        return *_correction;
    }

    /// Capture the product with the operator's adjoint here, over the same trial and image tensors.
    /// @throws std::logic_error When the solve was added without left eigenvectors.
    APIARY_EXPOSE APIARY_GETTER("adjoint") APIARY_RVP(reference_internal) [[nodiscard]] Graph &adjoint() const {
        if (_adjoint == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::logic_error, "this solve has no adjoint body; name left eigenvectors when adding it");
        }
        return *_adjoint;
    }

    /// Iterations the last run took. An exponential counts the parts it split its factor into.
    APIARY_EXPOSE APIARY_GETTER("iterations") [[nodiscard]] std::size_t iterations() const { return _state->iterations; }
    /// Vectors the last run applied the operator to.
    APIARY_EXPOSE APIARY_GETTER("products") [[nodiscard]] std::size_t products() const { return _state->products; }
    /// The norm of each root's residual at the end of the last run, or each vector's error estimate.
    APIARY_EXPOSE APIARY_GETTER("residuals") [[nodiscard]] std::vector<double> residuals() const { return _state->residuals; }
    /// Whether the last run converged. False before the first.
    APIARY_EXPOSE APIARY_GETTER("converged") [[nodiscard]] bool converged() const { return _state->converged; }

  private:
    std::shared_ptr<Graph>      _body;
    std::shared_ptr<Graph>      _correction;
    std::shared_ptr<Graph>      _adjoint;
    std::shared_ptr<SolveState> _state;
};

/// A dense tensor of any type, named to a solve. Refers to the tensor only until the solve is added; from
/// then on the graph holds it as it holds any captured operand.
/// @versionadded{2.0.0}
class SolveTensor {
  public:
    /// @param[in] tensor The tensor.
    template <CoreBasicTensorConcept TensorType>
        requires(!TiledTensorConcept<TensorType>)
    SolveTensor(TensorType const &tensor) // NOLINT(google-explicit-constructor): so {X, SX} is a pair
        : _tensor(&tensor),
          _id([](CaptureContext &ctx, void const *t) { return ctx.get_slot(*static_cast<TensorType const *>(t)).first; }) {}

    /// Its id in the graph being captured, registering it when it is new.
    [[nodiscard]] TensorId id(CaptureContext &ctx) const { return _id(ctx, _tensor); }

  private:
    void const *_tensor;
    TensorId (*_id)(CaptureContext &, void const *);
};

/// How a Davidson solve runs.
/// @versionadded{2.0.0}
struct DavidsonOptions {
    double tolerance{1e-8};          ///< On each residual's norm. Not taken below the product's round-off.
    size_t max_space{0};             ///< Basis vectors held at once; 0 for the larger of 24 and 8 per root.
    size_t max_iterations{100};      ///< Subspace diagonalizations before the solve gives up.
    bool   guess{false};             ///< Start from what the eigenvector tensors hold.
    bool   correction{false};        ///< Give the solve a correction body.
    bool   allow_unconverged{false}; ///< Return the best vectors instead of throwing.
    bool   hermitian{true};          ///< Whether the operator is. See @ref add_davidson for one that is not.
};

/// The tensors of a Davidson solve; see @ref add_davidson.
/// @versionadded{2.0.0}
struct DavidsonTensors {
    std::vector<SolveTensor> trials;         ///< The parts of a trial vector, which the body reads.
    std::vector<SolveTensor> images;         ///< The operator times it, which the body writes.
    SolveTensor              values;         ///< The eigenvalues, one per root: real for a Hermitian operator.
    std::vector<SolveTensor> vectors;        ///< The eigenvectors: each part's shape, and a last axis of one per root.
    std::vector<SolveTensor> diagonal{};     ///< The operator's diagonal, part by part. May be empty.
    std::vector<SolveTensor> left_vectors{}; ///< The left eigenvectors, for an operator that is not Hermitian. May be empty.
};

/**
 * @brief Add a node that finds the lowest eigenpairs of an operator by Davidson's method.
 *
 * @code
 * auto solve = cg::add_davidson(graph, "roots", {.trials = {r1, r2}, .images = {s1, s2},
 *                               .values = w, .vectors = {x1, x2}, .diagonal = {d1, d2}}, {.tolerance = 1e-8});
 * {
 *     cg::CaptureGuard const guard(solve.body());
 *     // ... read r1 and r2, write s1 and s2 ...
 * }
 * graph.execute();
 * @endcode
 *
 * A vector may be several tensors, singles and doubles say; inner products run over all of them. The number of
 * roots is the last extent of the eigenvector tensors. When the trial and image tensors have one axis more
 * than a vector, that last axis holds several vectors, and the body is written for all of them at once;
 * those a step has no use for are zero.
 *
 * The trial and image tensors belong to the solve while it runs, and hold nothing useful after it. The operator
 * has to be Hermitian unless @ref DavidsonOptions::hermitian is false; that is not checked. The basis is held
 * between replays, about ``2 * max_space + roots`` vectors, and memory planning counts it.
 *
 * For an operator that is not Hermitian the roots are the eigenvalues with the smallest real parts, in that
 * order, and the eigenvalue tensor has the vectors' element type. A real operator can have complex eigenvalues;
 * when one is among the roots of a solve over real tensors, running the graph throws and names it. Each right
 * eigenvector has norm one. One root more is followed loosely, as a guard against settling on a neighbour of the
 * lowest; ``max_space`` has to leave room for it, at least ``2 * (roots + 2)``.
 *
 * Naming @ref DavidsonTensors::left_vectors asks for the left eigenvectors ``L^H A = w L^H`` too. The product
 * with the adjoint of the operator is then captured into @ref IterativeSolve::adjoint, over the same trial and
 * image tensors. They are paired with the right ones and scaled so that ``L^H R`` is the identity. A
 * correction body is applied to both sides, and the iterations are limited for each. Running the graph throws
 * when the adjoint body does not compute the adjoint.
 *
 * @param[in,out] graph   Where the node is added, at the end.
 * @param[in]     label   A name for reports and errors.
 * @param[in]     tensors The operands. All but the values, and a diagonal that is real, share one element type.
 * @param[in]     options See @ref DavidsonOptions.
 * @return Where to capture the operator, and how the last run went.
 * @throws std::invalid_argument When shapes, types or options do not fit together.
 *
 * Running the graph throws std::runtime_error when the solve does not converge, unless
 * @ref DavidsonOptions::allow_unconverged is set. The best vectors are in the outputs either way.
 * @versionadded{2.0.0}
 */
EINSUMS_EXPORT IterativeSolve add_davidson(Graph &graph, std::string label, DavidsonTensors const &tensors,
                                           DavidsonOptions const &options = {});

/// The tensors both Lanczos methods work with.
/// @versionadded{2.0.0}
struct LanczosTensors {
    std::vector<SolveTensor> trials; ///< The parts of a vector, which the body reads.
    std::vector<SolveTensor> images; ///< The operator times it, which the body writes.
    std::vector<SolveTensor> start;  ///< Where to start, shaped as the trials.
};

/// How a Lanczos exponential runs.
/// @versionadded{2.0.0}
struct LanczosExpOptions {
    double tolerance{1e-12};         ///< On the error relative to the result. Not taken below round-off.
    size_t max_space{40};            ///< Basis vectors held for each vector.
    size_t max_iterations{1000};     ///< Parts the factor may be split into before the solve gives up.
    bool   several{false};           ///< The last axis of every tensor counts separate vectors.
    bool   correction{false};        ///< Give the solve a correction body.
    bool   allow_unconverged{false}; ///< Return the vectors as far as they came instead of throwing.
};

/// How Lanczos coefficients are computed.
/// @versionadded{2.0.0}
struct LanczosOptions {
    bool orthogonalize{false}; ///< Hold the whole basis and orthogonalize against it.
    bool several{false};       ///< The last axis of every tensor counts separate vectors.
    bool correction{false};    ///< Give the solve a correction body.
};

/**
 * @brief Add a node that applies the exponential of a Hermitian operator, ``result = exp(factor A) start``.
 *
 * A step of time propagation has the factor ``-i dt`` and complex vectors. A real factor works for vectors of
 * any type. The operator is captured into the solve's body as for @ref add_davidson.
 *
 * The basis grows until the estimated error is below the tolerance. When it is full first, the part of the
 * factor it does support is applied and a new one starts there.
 *
 * With @ref LanczosExpOptions::several the last axis of every tensor counts vectors that are propagated side by
 * side, each on its own, with one replay of the body for all of them.
 *
 * A correction body is applied to the start and to every product.
 *
 * @param[in,out] graph   Where the node is added, at the end.
 * @param[in]     label   A name for reports and errors.
 * @param[in]     tensors The operands, of one element type.
 * @param[in]     result  Shaped as the start. May be the same tensors, which then advance in place.
 * @param[in]     factor  What multiplies the operator. Fixed when the node is added.
 * @param[in]     options See @ref LanczosExpOptions.
 * @return Where to capture the operator, and how the last run went. Its residuals are error estimates.
 * @throws std::invalid_argument When shapes, types or options do not fit together.
 * @versionadded{2.0.0}
 */
EINSUMS_EXPORT IterativeSolve add_lanczos_exp(Graph &graph, std::string label, LanczosTensors const &tensors,
                                              std::vector<SolveTensor> const &result, std::complex<double> factor,
                                              LanczosExpOptions const &options = {});

/**
 * @brief Add a node that computes the Lanczos coefficients of a Hermitian operator.
 *
 * They are the tridiagonal matrix the operator becomes in the basis grown from the start: @p alphas is its
 * diagonal and ``betas[1:]`` its off-diagonal. ``betas[0]`` is the norm of the start. When the space is
 * exhausted early the rest is zero, which leaves the matrix valid. Its eigenvalues, and the squared first
 * components of its eigenvectors times ``betas[0]^2``, are the spectrum of the start.
 *
 * @param[in,out] graph   Where the node is added, at the end.
 * @param[in]     label   A name for reports and errors.
 * @param[in]     tensors The operands, of one element type.
 * @param[in]     alphas  Real, one per step; with several vectors a second axis counts them.
 * @param[in]     betas   Likewise.
 * @param[in]     options See @ref LanczosOptions.
 * @return Where to capture the operator, and how the last run went.
 * @throws std::invalid_argument When shapes or types do not fit together.
 * @versionadded{2.0.0}
 */
EINSUMS_EXPORT IterativeSolve add_lanczos(Graph &graph, std::string label, LanczosTensors const &tensors, SolveTensor const &alphas,
                                          SolveTensor const &betas, LanczosOptions const &options = {});

/// The tensors of a linear solve; see @ref add_cg and @ref add_gmres.
/// @versionadded{2.0.0}
struct LinearTensors {
    std::vector<SolveTensor> trials;     ///< The parts of a vector, which the body reads.
    std::vector<SolveTensor> images;     ///< The operator times it, which the body writes.
    std::vector<SolveTensor> rhs;        ///< The right-hand side, shaped as the trials.
    std::vector<SolveTensor> solution;   ///< Likewise. May be the right-hand side, which it then replaces.
    std::vector<SolveTensor> diagonal{}; ///< The operator's diagonal, which preconditions. May be empty.
};

/// How a linear solve runs.
/// @versionadded{2.0.0}
struct LinearOptions {
    double tolerance{1e-10};         ///< On the residual relative to the right-hand side. Not taken below round-off.
    size_t max_space{0};             ///< GMRES: basis vectors held before it restarts; 0 for 30. Not for add_cg.
    size_t max_iterations{1000};     ///< Steps before the solve gives up.
    bool   guess{false};             ///< Start from what the solution tensors hold.
    bool   several{false};           ///< The last axis of every tensor but the diagonal counts right-hand sides.
    bool   correction{false};        ///< Give the solve a correction body, its preconditioner.
    bool   allow_unconverged{false}; ///< Return the best vectors instead of throwing.
};

/**
 * @brief Add a node that solves ``A x = b`` for a Hermitian positive definite operator by conjugate gradients.
 *
 * The operator is captured into the solve's body as for @ref add_davidson. A correction body is the
 * preconditioner: it replaces a residual in the trial tensors by an approximate solution for it. It has to be
 * linear, Hermitian and positive definite, as does the diagonal.
 *
 * @param[in,out] graph   Where the node is added, at the end.
 * @param[in]     label   A name for reports and errors.
 * @param[in]     tensors The operands, of one element type but for a diagonal, which may be real.
 * @param[in]     options See @ref LinearOptions.
 * @return Where to capture the operator, and how the last run went. Its residuals are relative, and true ones.
 * @throws std::invalid_argument When shapes, types or options do not fit together.
 *
 * Running the graph throws std::runtime_error when the solve does not converge, unless
 * @ref LinearOptions::allow_unconverged is set, and when it finds the operator or the preconditioner not to be
 * positive definite.
 * @versionadded{2.0.0}
 */
EINSUMS_EXPORT IterativeSolve add_cg(Graph &graph, std::string label, LinearTensors const &tensors, LinearOptions const &options = {});

/**
 * @brief Add a node that solves ``A x = b`` for any operator by restarted GMRES.
 *
 * As @ref add_cg, without a condition on the operator, and with a basis of @ref LinearOptions::max_space vectors
 * for each right-hand side. The preconditioner has to be linear.
 *
 * For one short cycle whose result is taken as it is, inside a Newton step for example, set
 * @ref LinearOptions::max_iterations to its length and @ref LinearOptions::allow_unconverged.
 *
 * @param[in,out] graph   Where the node is added, at the end.
 * @param[in]     label   A name for reports and errors.
 * @param[in]     tensors The operands, of one element type but for a diagonal, which may be real.
 * @param[in]     options See @ref LinearOptions.
 * @return Where to capture the operator, and how the last run went. Its residuals are relative, and true ones.
 * @throws std::invalid_argument When shapes, types or options do not fit together.
 *
 * Running the graph throws std::runtime_error when the solve does not converge, unless
 * @ref LinearOptions::allow_unconverged is set.
 * @versionadded{2.0.0}
 */
EINSUMS_EXPORT IterativeSolve add_gmres(Graph &graph, std::string label, LinearTensors const &tensors, LinearOptions const &options = {});

namespace detail {
/// A linear solve over registered tensors. @p diagonal may be empty.
EINSUMS_EXPORT IterativeSolve add_linear(Graph &graph, std::string label, SolveMethod method, std::vector<TensorId> const &trials,
                                         std::vector<TensorId> const &images, std::vector<TensorId> const &rhs,
                                         std::vector<TensorId> const &solution, std::vector<TensorId> const &diagonal,
                                         LinearOptions const &options);

/// The two Lanczos nodes over registered tensors; @p outputs are the results, or the two coefficient tensors.
EINSUMS_EXPORT IterativeSolve add_lanczos(Graph &graph, std::string label, SolveDescriptor descriptor, std::vector<TensorId> const &trials,
                                          std::vector<TensorId> const &images, std::vector<TensorId> const &start,
                                          std::vector<TensorId> const &outputs, bool correction);

/// @ref compute_graph::add_davidson over tensors already registered with @p graph.
EINSUMS_EXPORT IterativeSolve add_davidson(Graph &graph, std::string label, std::vector<TensorId> const &trials,
                                           std::vector<TensorId> const &images, TensorId values, std::vector<TensorId> const &vectors,
                                           std::vector<TensorId> const &diagonal, std::vector<TensorId> const &left,
                                           DavidsonOptions const &options);
} // namespace detail

/// The compiled half of ``einsums.graph.add_davidson``: register a tensor with a graph and return its id.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept TensorType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_INSTANTIATE_AS("_solve_tensor_id", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("_solve_tensor_id", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("_solve_tensor_id", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("_solve_tensor_id", einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("_solve_tensor_id", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("_solve_tensor_id", einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("_solve_tensor_id", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("_solve_tensor_id", einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
std::size_t solve_tensor_id(Graph &graph, TensorType const &tensor) {
    CaptureGuard const guard(graph);
    return static_cast<std::size_t>(CaptureContext::current().get_slot(tensor).first);
}

/// The compiled half of ``einsums.graph.add_davidson``; the ids are from @ref solve_tensor_id.
/// @versionadded{2.0.0}
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_RENAME("_add_davidson")
// clang-format on
EINSUMS_EXPORT std::shared_ptr<IterativeSolve>
add_davidson_python(Graph &graph, std::string label, std::vector<std::size_t> const &trials, std::vector<std::size_t> const &images,
                    std::size_t values, std::vector<std::size_t> const &vectors, std::vector<std::size_t> const &diagonal,
                    std::vector<std::size_t> const &left, double tolerance, std::size_t max_space, std::size_t max_iterations, bool guess,
                    bool correction, bool allow_unconverged, bool hermitian);

/// The compiled half of ``einsums.graph.add_lanczos_exp`` and ``add_lanczos``; the ids are from
/// @ref solve_tensor_id. An exponential has @p exponential set.
/// @versionadded{2.0.0}
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_RENAME("_add_lanczos")
// clang-format on
EINSUMS_EXPORT std::shared_ptr<IterativeSolve>
add_lanczos_python(Graph &graph, std::string label, bool exponential, std::vector<std::size_t> const &trials,
                   std::vector<std::size_t> const &images, std::vector<std::size_t> const &start, std::vector<std::size_t> const &outputs,
                   std::complex<double> factor, double tolerance, std::size_t max_space, std::size_t max_iterations, bool several,
                   bool orthogonalize, bool correction, bool allow_unconverged);

/// The compiled half of ``einsums.graph.add_cg`` and ``add_gmres``; the ids are from @ref solve_tensor_id.
/// @versionadded{2.0.0}
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_RENAME("_add_linear")
// clang-format on
EINSUMS_EXPORT std::shared_ptr<IterativeSolve>
add_linear_python(Graph &graph, std::string label, bool gmres, std::vector<std::size_t> const &trials,
                  std::vector<std::size_t> const &images, std::vector<std::size_t> const &rhs, std::vector<std::size_t> const &solution,
                  std::vector<std::size_t> const &diagonal, double tolerance, std::size_t max_space, std::size_t max_iterations, bool guess,
                  bool several, bool correction, bool allow_unconverged);

EINSUMS_NAMESPACE_END(compute_graph)
