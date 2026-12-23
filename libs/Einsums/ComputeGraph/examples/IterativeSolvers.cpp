//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file IterativeSolvers.cpp
/// @brief Eigenvalues, a propagation and a linear solve for an operator that is never written down.
///
/// Two particles on a line. A state is the matrix c(x1, x2), and the Hamiltonian acts on it as
/// H c = h c + c h^T + V * c, where a matrix for H would have n^2 rows. Shows how to:
///   - Capture that product into the body of a solver
///   - Find the lowest states with add_davidson
///   - Move the ground state on in time with add_lanczos_exp
///   - Solve (H - s) y = b with add_cg

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/Print.hpp>
#include <Einsums/Runtime.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>

#include <cmath>
#include <complex>
#include <cstdlib>

namespace cg = einsums::compute_graph;
using einsums::RuntimeTensor;

namespace {

constexpr int n = 16;

double position(int i) {
    return -4.0 + 8.0 * i / (n - 1);
}

/// Kinetic energy and a harmonic trap for one particle.
template <typename T>
RuntimeTensor<T> one_particle() {
    RuntimeTensor<T> h("h", {n, n});
    double const     step = position(1) - position(0);
    h.zero();
    for (int i = 0; i < n; ++i) {
        h(i, i) = 1.0 / (step * step) + 0.5 * position(i) * position(i);
        if (i > 0) {
            h(i, i - 1) = h(i - 1, i) = -0.5 / (step * step);
        }
    }
    return h;
}

/// The repulsion between the two.
template <typename T>
RuntimeTensor<T> repulsion() {
    RuntimeTensor<T> v("v", {n, n});
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            v(i, j) = 1.0 / (1.0 + std::abs(position(i) - position(j)));
        }
    }
    return v;
}

/// Capture Hc = H c into the body of a solver.
template <typename T>
void capture_product(cg::Graph &body, RuntimeTensor<T> const &h, RuntimeTensor<T> const &v, RuntimeTensor<T> const &c, RuntimeTensor<T> &Hc,
                     double shift = 0.0) {
    cg::CaptureGuard const guard(body);
    cg::einsum("ij <- ik ; kj", T{0.0}, &Hc, T{1.0}, h, c);
    cg::einsum("ij <- ik ; jk", T{1.0}, &Hc, T{1.0}, c, h);
    cg::elementwise("i,j <- s + (v - e) * c", &Hc, {{"s", Hc}, {"v", v}, {"c", c}}, {{"e", shift}});
}

} // namespace

int einsums_main() {
    auto const h = one_particle<double>(), v = repulsion<double>();

    RuntimeTensor<double> c("c", {n, n}), Hc("Hc", {n, n}); // A trial vector and H times it

    // The two lowest states.
    RuntimeTensor<double> energies("energies", {2}), states("states", {n, n, 2}), diagonal("diagonal", {n, n});
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            diagonal(i, j) = h(i, i) + h(j, j) + v(i, j);
        }
    }
    cg::Graph eigen("states");
    auto      davidson =
        cg::add_davidson(eigen, "states", {.trials = {c}, .images = {Hc}, .values = energies, .vectors = {states}, .diagonal = {diagonal}},
                         {.tolerance = 1e-10});
    capture_product(davidson.body(), h, v, c, Hc);
    eigen.optimize();
    eigen.execute();
    einsums::println("energies {:.8f} and {:.8f} after {} iterations", energies(0), energies(1), davidson.iterations());

    // An eigenstate does not change in time but for its phase, exp(-i E t).
    using Complex             = std::complex<double>;
    double const           dt = 0.1;
    auto const             hz = one_particle<Complex>(), vz = repulsion<Complex>();
    RuntimeTensor<Complex> z("z", {n, n}), Hz("Hz", {n, n}), state("state", {n, n});
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            state(i, j) = states(i, j, 0);
        }
    }
    cg::Graph propagation("propagation");
    auto      step = cg::add_lanczos_exp(propagation, "step", {.trials = {z}, .images = {Hz}, .start = {state}}, {state}, {0.0, -dt});
    capture_product(step.body(), hz, vz, z, Hz);
    for (int i = 0; i < 10; ++i) {
        propagation.execute(); // state moves on by dt
    }
    Complex const phase = std::exp(Complex{0.0, -10 * dt * energies(0)});
    double        drift = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            drift = std::max(drift, std::abs(state(i, j) - phase * states(i, j, 0)));
        }
    }
    einsums::println("largest error of the propagated ground state {:.1e}", drift);

    // (H - s) y = b, with s below every energy. For b the ground state the answer is b / (E - s).
    double const          shift = 1.0;
    RuntimeTensor<double> b("b", {n, n}), y("y", {n, n});
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            b(i, j) = states(i, j, 0);
        }
    }
    cg::Graph linear("response");
    auto      cg_solve = cg::add_cg(linear, "response", {.trials = {c}, .images = {Hc}, .rhs = {b}, .solution = {y}});
    capture_product(cg_solve.body(), h, v, c, Hc, shift);
    linear.execute();
    double error = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            error = std::max(error, std::abs(y(i, j) - b(i, j) / (energies(0) - shift)));
        }
    }
    einsums::println("largest error of the linear solve {:.1e} after {} iterations", error, cg_solve.iterations());

    einsums::finalize();
    return drift < 1e-8 && error < 1e-7 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv) {
    return einsums::start(einsums_main, argc, argv);
}
