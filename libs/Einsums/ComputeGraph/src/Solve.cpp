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
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

IterativeSolve detail::add_davidson(Graph &graph, std::string label, std::vector<TensorId> const &trials,
                                    std::vector<TensorId> const &images, TensorId values, std::vector<TensorId> const &vectors,
                                    std::vector<TensorId> const &diagonal, DavidsonOptions const &options) {
    if (trials.empty() || images.size() != trials.size() || vectors.size() != trials.size() ||
        (!diagonal.empty() && diagonal.size() != trials.size())) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "davidson '{}': {} trial, {} image, {} eigenvector and {} diagonal tensor(s); a vector has as many parts in "
            "each, and at least one",
            label, trials.size(), images.size(), vectors.size(), diagonal.size());
    }
    SolveDescriptor desc;
    desc.method            = SolveMethod::Davidson;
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
    return IterativeSolve(graph.add_solve(std::move(label), std::move(desc), std::move(inputs), std::move(outputs), options.correction));
}

IterativeSolve add_davidson(Graph &graph, std::string label, DavidsonTensors const &tensors, DavidsonOptions const &options) {
    std::vector<TensorId> trials, images, vectors, diagonal;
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
        values   = tensors.values.id(ctx);
    }
    return detail::add_davidson(graph, std::move(label), trials, images, values, vectors, diagonal, options);
}

std::shared_ptr<IterativeSolve> add_davidson_python(Graph &graph, std::string label, std::vector<std::size_t> const &trials,
                                                    std::vector<std::size_t> const &images, std::size_t values,
                                                    std::vector<std::size_t> const &vectors, std::vector<std::size_t> const &diagonal,
                                                    double tolerance, std::size_t max_space, std::size_t max_iterations, bool guess,
                                                    bool correction, bool allow_unconverged) {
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
                                  .allow_unconverged = allow_unconverged};
    return std::make_shared<IterativeSolve>(detail::add_davidson(graph, std::move(label), ids(trials), ids(images),
                                                                 static_cast<TensorId>(values), ids(vectors), ids(diagonal), options));
}

EINSUMS_NAMESPACE_END(compute_graph)
