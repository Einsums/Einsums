//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/Solve.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

IterativeSolve detail::add_davidson(Graph &graph, std::string label, std::vector<TensorId> const &trials,
                                    std::vector<TensorId> const &images, TensorId values, std::vector<TensorId> const &vectors,
                                    std::vector<TensorId> const &diagonal, std::vector<TensorId> const &left,
                                    DavidsonOptions const &options) {
    if (options.hermitian && !left.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "davidson '{}': the left eigenvectors of a Hermitian operator are the right ones; leave them out, or set "
                                "hermitian to false",
                                label);
    }
    if (!left.empty() && left.size() != trials.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "davidson '{}': {} left eigenvector tensor(s) for vectors of {} part(s)", label,
                                left.size(), trials.size());
    }
    if (trials.empty() || images.size() != trials.size() || vectors.size() != trials.size() ||
        (!diagonal.empty() && diagonal.size() != trials.size())) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "davidson '{}': {} trial, {} image, {} eigenvector and {} diagonal tensor(s); a vector has as many parts in "
            "each, and at least one",
            label, trials.size(), images.size(), vectors.size(), diagonal.size());
    }
    SolveDescriptor desc;
    desc.method            = options.hermitian ? SolveMethod::Davidson : SolveMethod::GeneralDavidson;
    desc.parts             = trials.size();
    desc.has_diagonal      = !diagonal.empty();
    desc.guess             = options.guess;
    desc.tolerance         = options.tolerance;
    desc.max_space         = options.max_space;
    desc.max_iterations    = options.max_iterations;
    desc.allow_unconverged = options.allow_unconverged;

    std::vector<TensorId> inputs(images);
    inputs.insert(inputs.end(), diagonal.begin(), diagonal.end());
    if (options.guess) {
        inputs.insert(inputs.end(), vectors.begin(), vectors.end());
    }
    std::vector<TensorId> outputs(vectors);
    outputs.insert(outputs.end(), trials.begin(), trials.end());
    outputs.push_back(values);
    outputs.insert(outputs.end(), left.begin(), left.end());
    return IterativeSolve(
        graph.add_solve(std::move(label), std::move(desc), std::move(inputs), std::move(outputs), options.correction, !left.empty()));
}

IterativeSolve add_davidson(Graph &graph, std::string label, DavidsonTensors const &tensors, DavidsonOptions const &options) {
    std::vector<TensorId> trials, images, vectors, diagonal, left;
    TensorId              values{};
    {
        CaptureGuard const guard(graph);
        auto              &ctx = CaptureContext::current();
        auto const         ids = [&ctx](std::vector<SolveTensor> const &from) {
            std::vector<TensorId> out;
            for (auto const &tensor : from) {
                out.push_back(tensor.id(ctx));
            }
            return out;
        };
        trials   = ids(tensors.trials);
        images   = ids(tensors.images);
        vectors  = ids(tensors.vectors);
        diagonal = ids(tensors.diagonal);
        left     = ids(tensors.left_vectors);
        values   = tensors.values.id(ctx);
    }
    return detail::add_davidson(graph, std::move(label), trials, images, values, vectors, diagonal, left, options);
}

std::shared_ptr<IterativeSolve> add_davidson_python(Graph &graph, std::string label, std::vector<std::size_t> const &trials,
                                                    std::vector<std::size_t> const &images, std::size_t values,
                                                    std::vector<std::size_t> const &vectors, std::vector<std::size_t> const &diagonal,
                                                    std::vector<std::size_t> const &left, double tolerance, std::size_t max_space,
                                                    std::size_t max_iterations, bool guess, bool correction, bool allow_unconverged,
                                                    bool hermitian) {
    auto const ids = [](std::vector<std::size_t> const &from) {
        std::vector<TensorId> out;
        for (std::size_t const id : from) {
            out.push_back(static_cast<TensorId>(id));
        }
        return out;
    };
    DavidsonOptions const options{.tolerance         = tolerance,
                                  .max_space         = max_space,
                                  .max_iterations    = max_iterations,
                                  .guess             = guess,
                                  .correction        = correction,
                                  .allow_unconverged = allow_unconverged,
                                  .hermitian         = hermitian};
    return std::make_shared<IterativeSolve>(detail::add_davidson(
        graph, std::move(label), ids(trials), ids(images), static_cast<TensorId>(values), ids(vectors), ids(diagonal), ids(left), options));
}

IterativeSolve detail::add_lanczos(Graph &graph, std::string label, SolveDescriptor desc, std::vector<TensorId> const &trials,
                                   std::vector<TensorId> const &images, std::vector<TensorId> const &start,
                                   std::vector<TensorId> const &outputs, bool correction) {
    bool const exponential = desc.method == SolveMethod::LanczosExponential;
    if (trials.empty() || images.size() != trials.size() || start.size() != trials.size() ||
        outputs.size() != (exponential ? trials.size() : 2)) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "lanczos '{}': {} trial, {} image, {} starting and {} output tensor(s); a vector has as many parts in each, "
            "and at least one",
            label, trials.size(), images.size(), start.size(), outputs.size());
    }
    desc.parts = trials.size();
    std::vector<TensorId> in(images);
    in.insert(in.end(), start.begin(), start.end());
    std::vector<TensorId> out(exponential ? outputs : trials);
    auto const           &rest = exponential ? trials : outputs;
    out.insert(out.end(), rest.begin(), rest.end());
    return IterativeSolve(graph.add_solve(std::move(label), std::move(desc), std::move(in), std::move(out), correction));
}

namespace {
/// Register a Lanczos node's tensors with the graph and add it.
IterativeSolve register_lanczos(Graph &graph, std::string label, SolveDescriptor desc, LanczosTensors const &tensors,
                                std::vector<SolveTensor> const &outputs, bool correction) {
    std::vector<TensorId> trials, images, start, out;
    {
        CaptureGuard const guard(graph);
        auto              &ctx = CaptureContext::current();
        for (auto const &[from, to] : {std::pair{&tensors.trials, &trials}, std::pair{&tensors.images, &images},
                                       std::pair{&tensors.start, &start}, std::pair{&outputs, &out}}) {
            for (auto const &tensor : *from) {
                to->push_back(tensor.id(ctx));
            }
        }
    }
    return detail::add_lanczos(graph, std::move(label), std::move(desc), trials, images, start, out, correction);
}
} // namespace

IterativeSolve add_lanczos_exp(Graph &graph, std::string label, LanczosTensors const &tensors, std::vector<SolveTensor> const &result,
                               std::complex<double> factor, LanczosExpOptions const &options) {
    SolveDescriptor desc;
    desc.method            = SolveMethod::LanczosExponential;
    desc.factor            = factor;
    desc.tolerance         = options.tolerance;
    desc.max_space         = options.max_space;
    desc.max_iterations    = options.max_iterations;
    desc.several           = options.several;
    desc.allow_unconverged = options.allow_unconverged;
    return register_lanczos(graph, std::move(label), std::move(desc), tensors, result, options.correction);
}

IterativeSolve add_lanczos(Graph &graph, std::string label, LanczosTensors const &tensors, SolveTensor const &alphas,
                           SolveTensor const &betas, LanczosOptions const &options) {
    SolveDescriptor desc;
    desc.method        = SolveMethod::Lanczos;
    desc.orthogonalize = options.orthogonalize;
    desc.several       = options.several;
    return register_lanczos(graph, std::move(label), std::move(desc), tensors, {alphas, betas}, options.correction);
}

std::shared_ptr<IterativeSolve> add_lanczos_python(Graph &graph, std::string label, bool exponential,
                                                   std::vector<std::size_t> const &trials, std::vector<std::size_t> const &images,
                                                   std::vector<std::size_t> const &start, std::vector<std::size_t> const &outputs,
                                                   std::complex<double> factor, double tolerance, std::size_t max_space,
                                                   std::size_t max_iterations, bool several, bool orthogonalize, bool correction,
                                                   bool allow_unconverged) {
    auto const      ids = [](std::vector<std::size_t> const &from) { return std::vector<TensorId>(from.begin(), from.end()); };
    SolveDescriptor desc;
    desc.method            = exponential ? SolveMethod::LanczosExponential : SolveMethod::Lanczos;
    desc.factor            = factor;
    desc.tolerance         = tolerance;
    desc.max_space         = max_space;
    desc.max_iterations    = max_iterations;
    desc.several           = several;
    desc.orthogonalize     = orthogonalize;
    desc.allow_unconverged = allow_unconverged;
    return std::make_shared<IterativeSolve>(
        detail::add_lanczos(graph, std::move(label), std::move(desc), ids(trials), ids(images), ids(start), ids(outputs), correction));
}

IterativeSolve detail::add_linear(Graph &graph, std::string label, SolveMethod method, std::vector<TensorId> const &trials,
                                  std::vector<TensorId> const &images, std::vector<TensorId> const &rhs,
                                  std::vector<TensorId> const &solution, std::vector<TensorId> const &diagonal,
                                  LinearOptions const &options) {
    std::size_t const parts = trials.size();
    if (parts == 0 || images.size() != parts || rhs.size() != parts || solution.size() != parts ||
        (!diagonal.empty() && diagonal.size() != parts)) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "{} '{}': {} trial, {} image, {} right-hand side, {} solution and {} diagonal tensor(s); a vector has as many "
            "parts in each, and at least one",
            solve_method_name(method), label, parts, images.size(), rhs.size(), solution.size(), diagonal.size());
    }
    if (method == SolveMethod::ConjugateGradient && options.max_space != 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg '{}': max_space is for GMRES; conjugate gradients hold no basis", label);
    }
    SolveDescriptor desc;
    desc.method            = method;
    desc.parts             = parts;
    desc.has_diagonal      = !diagonal.empty();
    desc.guess             = options.guess;
    desc.several           = options.several;
    desc.tolerance         = options.tolerance;
    desc.max_space         = options.max_space;
    desc.max_iterations    = options.max_iterations;
    desc.allow_unconverged = options.allow_unconverged;

    std::vector<TensorId> inputs(images);
    inputs.insert(inputs.end(), rhs.begin(), rhs.end());
    inputs.insert(inputs.end(), diagonal.begin(), diagonal.end());
    if (options.guess) {
        inputs.insert(inputs.end(), solution.begin(), solution.end());
    }
    std::vector<TensorId> outputs(solution);
    outputs.insert(outputs.end(), trials.begin(), trials.end());
    return IterativeSolve(graph.add_solve(std::move(label), std::move(desc), std::move(inputs), std::move(outputs), options.correction));
}

namespace {
IterativeSolve register_linear(Graph &graph, std::string label, SolveMethod method, LinearTensors const &tensors,
                               LinearOptions const &options) {
    std::vector<TensorId> trials, images, rhs, solution, diagonal;
    {
        CaptureGuard const guard(graph);
        auto              &ctx = CaptureContext::current();
        for (auto const &[from, to] :
             {std::pair{&tensors.trials, &trials}, std::pair{&tensors.images, &images}, std::pair{&tensors.rhs, &rhs},
              std::pair{&tensors.solution, &solution}, std::pair{&tensors.diagonal, &diagonal}}) {
            for (auto const &tensor : *from) {
                to->push_back(tensor.id(ctx));
            }
        }
    }
    return detail::add_linear(graph, std::move(label), method, trials, images, rhs, solution, diagonal, options);
}
} // namespace

IterativeSolve add_cg(Graph &graph, std::string label, LinearTensors const &tensors, LinearOptions const &options) {
    return register_linear(graph, std::move(label), SolveMethod::ConjugateGradient, tensors, options);
}

IterativeSolve add_gmres(Graph &graph, std::string label, LinearTensors const &tensors, LinearOptions const &options) {
    return register_linear(graph, std::move(label), SolveMethod::Gmres, tensors, options);
}

std::shared_ptr<IterativeSolve> add_linear_python(Graph &graph, std::string label, bool gmres, std::vector<std::size_t> const &trials,
                                                  std::vector<std::size_t> const &images, std::vector<std::size_t> const &rhs,
                                                  std::vector<std::size_t> const &solution, std::vector<std::size_t> const &diagonal,
                                                  double tolerance, std::size_t max_space, std::size_t max_iterations, bool guess,
                                                  bool several, bool correction, bool allow_unconverged) {
    auto const          ids = [](std::vector<std::size_t> const &from) { return std::vector<TensorId>(from.begin(), from.end()); };
    LinearOptions const options{.tolerance         = tolerance,
                                .max_space         = max_space,
                                .max_iterations    = max_iterations,
                                .guess             = guess,
                                .several           = several,
                                .correction        = correction,
                                .allow_unconverged = allow_unconverged};
    return std::make_shared<IterativeSolve>(detail::add_linear(graph, std::move(label),
                                                               gmres ? SolveMethod::Gmres : SolveMethod::ConjugateGradient, ids(trials),
                                                               ids(images), ids(rhs), ids(solution), ids(diagonal), options));
}

EINSUMS_NAMESPACE_END(compute_graph)
