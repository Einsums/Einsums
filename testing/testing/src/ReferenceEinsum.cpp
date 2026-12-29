//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file ReferenceEinsum.cpp
/// @brief The oracle's parser and loops. See ReferenceEinsum.hpp.

#include <Einsums/Config.hpp>

#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>

#include <fmt/ranges.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(testing)

namespace detail {

namespace {

std::string_view trim(std::string_view text) {
    auto const first = text.find_first_not_of(" \t\n");
    if (first == std::string_view::npos) {
        return {};
    }
    auto const last = text.find_last_not_of(" \t\n");
    return text.substr(first, last - first + 1);
}

std::vector<std::string> parse_operand(std::string_view text, std::string_view spec) {
    text = trim(text);
    std::vector<std::string> names;
    if (text.empty()) {
        return names;
    }
    auto const check = [&](std::string_view name) {
        if (name.empty()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: empty index name in '{}'", spec);
        }
        for (char const ch : name) {
            if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_')) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                        "reference_einsum: '{}' in '{}' is not an index name; operators are not supported", ch, spec);
            }
        }
        names.emplace_back(name);
    };
    if (text.find(',') != std::string_view::npos) {
        while (true) {
            auto const comma = text.find(',');
            check(trim(text.substr(0, comma)));
            if (comma == std::string_view::npos) {
                break;
            }
            text = text.substr(comma + 1);
        }
    } else {
        for (char const ch : text) {
            if (ch != ' ' && ch != '\t') {
                check(std::string_view(&ch, 1));
            }
        }
    }
    return names;
}

template <typename W>
W maybe_conj(W value, bool conjugate) {
    if constexpr (std::is_same_v<W, std::complex<double>>) {
        return conjugate ? std::conj(value) : value;
    } else {
        return value;
    }
}

/// |x| as a double, for the magnitude of a term.
template <typename T>
double magnitude_of(T value) {
    return static_cast<double>(std::abs(value));
}

/**
 * @brief The brute-force contraction behind every form of reference_einsum and the returning reference_permute.
 *
 * C = c_pf * C + ab_pf * sum A * B, summed in @p W. When @p c_mag is given it is updated alongside C
 * to |c_pf| * c_mag + |ab_pf| * sum |A| * |B|: the magnitude of the terms that went into each
 * element. @p a_mag and @p b_mag give the magnitude of each operand element, laid out with that
 * operand's strides; null means the element's own absolute value. @p c_mag uses C's strides.
 *
 * @returns The number of products summed into each element of C: the product of the summed
 * extents, zero for an empty sum.
 */
template <typename W>
std::size_t reference_contract(ReferenceSpec const &parsed, std::string_view spec, W c_pf, einsums::detail::TensorImpl<W> *C, double *c_mag,
                               W ab_pf, einsums::detail::TensorImpl<W> const &A, double const *a_mag,
                               einsums::detail::TensorImpl<W> const &B, double const *b_mag, bool conj_a, bool conj_b) {
    if (parsed.a.size() != A.rank() || parsed.b.size() != B.rank()) {
        EINSUMS_THROW_EXCEPTION(RankError, "reference_einsum: '{}' names {} axes of A (rank {}) and {} of B (rank {})", spec,
                                parsed.a.size(), A.rank(), parsed.b.size(), B.rank());
    }
    // A spec with no output letters writes one element: a rank-0 C, or a rank-1 C of extent one.
    bool const scalar_output = parsed.c.empty();
    if (scalar_output ? C->size() != 1 : parsed.c.size() != C->rank()) {
        EINSUMS_THROW_EXCEPTION(RankError, "reference_einsum: '{}' names {} axes of C (rank {})", spec, parsed.c.size(), C->rank());
    }

    // Every distinct name, with its extent, checked for agreement wherever it appears.
    std::vector<std::string> names;
    std::vector<size_t>      extents;
    auto id_of  = [&](std::string const &name) -> size_t { return static_cast<size_t>(std::ranges::find(names, name) - names.begin()); };
    auto record = [&](std::vector<std::string> const &operand, auto const &tensor, char const *which) {
        for (size_t axis = 0; axis < operand.size(); ++axis) {
            size_t const id = id_of(operand[axis]);
            if (id == names.size()) {
                names.push_back(operand[axis]);
                extents.push_back(tensor.dim(static_cast<int>(axis)));
            } else if (extents[id] != tensor.dim(static_cast<int>(axis))) {
                EINSUMS_THROW_EXCEPTION(DimensionError, "reference_einsum: '{}' has extent {} in {} but {} elsewhere", operand[axis],
                                        tensor.dim(static_cast<int>(axis)), which, extents[id]);
            }
        }
    };
    record(parsed.a, A, "A");
    record(parsed.b, B, "B");
    size_t const input_names     = names.size();
    bool         repeated_output = false;
    for (size_t axis = 0; axis < parsed.c.size(); ++axis) {
        repeated_output |= std::ranges::count(parsed.c, parsed.c[axis]) != 1;
    }
    if (!scalar_output) {
        record(parsed.c, *C, "C");
    }
    if (names.size() != input_names) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: '{}' has an output index in neither input", spec);
    }

    std::vector<size_t> free_ids, summed_ids;
    for (auto const &name : parsed.c) {
        if (std::ranges::find(free_ids, id_of(name)) == free_ids.end()) {
            free_ids.push_back(id_of(name));
        }
    }
    for (size_t id = 0; id < names.size(); ++id) {
        if (std::ranges::find(free_ids, id) == free_ids.end()) {
            summed_ids.push_back(id);
        }
    }
    std::size_t terms = 1;
    for (size_t const id : summed_ids) {
        terms *= extents[id];
    }

    auto ids_of = [&](std::vector<std::string> const &operand) {
        std::vector<size_t> ids;
        for (auto const &name : operand) {
            ids.push_back(id_of(name));
        }
        return ids;
    };
    std::vector<size_t> const a_ids = ids_of(parsed.a), b_ids = ids_of(parsed.b), c_ids = ids_of(parsed.c);

    std::vector<size_t> value(names.size(), 0);
    auto                offset = [&](std::vector<size_t> const &ids, auto const &tensor) {
        size_t off = 0;
        for (size_t axis = 0; axis < ids.size(); ++axis) {
            off += value[ids[axis]] * tensor.stride(static_cast<int>(axis));
        }
        return off;
    };
    // Advance the letters in `ids` like an odometer; false once every assignment has been seen.
    auto advance = [&](std::vector<size_t> const &ids) {
        for (size_t k = ids.size(); k-- > 0;) {
            if (++value[ids[k]] < extents[ids[k]]) {
                return true;
            }
            value[ids[k]] = 0;
        }
        return false;
    };
    auto any_empty = [&](std::vector<size_t> const &ids) { return std::ranges::any_of(ids, [&](size_t id) { return extents[id] == 0; }); };

    if (any_empty(free_ids)) {
        return terms;
    }
    double const c_pf_mag  = magnitude_of(c_pf);
    double const ab_pf_mag = magnitude_of(ab_pf);
    if (repeated_output) {
        // Scale every element of C first; the loop below then only accumulates onto the diagonal.
        std::vector<size_t> at(C->rank(), 0);
        do {
            size_t off = 0;
            for (size_t axis = 0; axis < at.size(); ++axis) {
                off += at[axis] * C->stride(static_cast<int>(axis));
            }
            W &element = C->data()[off];
            element    = (c_pf == W{0}) ? W{0} : c_pf * element;
            if (c_mag != nullptr) {
                c_mag[off] = (c_pf == W{0}) ? 0.0 : c_pf_mag * c_mag[off];
            }
        } while ([&] {
            for (size_t k = at.size(); k-- > 0;) {
                if (++at[k] < C->dim(static_cast<int>(k))) {
                    return true;
                }
                at[k] = 0;
            }
            return false;
        }());
    }
    // One step of a letter moves an operand by the sum of the strides of the axes that letter names,
    // so a letter repeated within an operand walks its diagonal. The sum below still visits every
    // assignment of the summed letters; it moves the two offsets by these steps as the odometer turns
    // instead of recomputing them for each term, which is what keeps a 400^3 product to a fraction of
    // a second.
    std::vector<size_t> step_a(names.size(), 0), step_b(names.size(), 0);
    for (size_t axis = 0; axis < a_ids.size(); ++axis) {
        step_a[a_ids[axis]] += A.stride(static_cast<int>(axis));
    }
    for (size_t axis = 0; axis < b_ids.size(); ++axis) {
        step_b[b_ids[axis]] += B.stride(static_cast<int>(axis));
    }
    W const *const a_data = A.data();
    W const *const b_data = B.data();
    bool const     track  = c_mag != nullptr;

    bool const empty_sum = any_empty(summed_ids);
    if (empty_sum) {
        terms = 0;
    }
    do {
        W      sum{0};
        double sum_mag = 0.0;
        if (!empty_sum) {
            // Only the summed letters restart; the free ones say which element of C this is.
            for (size_t const id : summed_ids) {
                value[id] = 0;
            }
            size_t oa   = offset(a_ids, A);
            size_t ob   = offset(b_ids, B);
            bool   more = true;
            while (more) {
                W const a = maybe_conj(a_data[oa], conj_a);
                W const b = maybe_conj(b_data[ob], conj_b);
                sum += a * b;
                if (track) {
                    sum_mag += (a_mag != nullptr ? a_mag[oa] : magnitude_of(a)) * (b_mag != nullptr ? b_mag[ob] : magnitude_of(b));
                }
                more = false;
                for (size_t k = summed_ids.size(); k-- > 0;) {
                    size_t const id = summed_ids[k];
                    if (++value[id] < extents[id]) {
                        oa += step_a[id];
                        ob += step_b[id];
                        more = true;
                        break;
                    }
                    oa -= (extents[id] - 1) * step_a[id];
                    ob -= (extents[id] - 1) * step_b[id];
                    value[id] = 0;
                }
            }
        }
        size_t const out_index = scalar_output ? 0 : offset(c_ids, *C);
        W           &out       = C->data()[out_index];
        if (repeated_output) {
            out = out + ab_pf * sum;
        } else if (c_pf == W{0}) {
            out = ab_pf * sum;
        } else {
            out = c_pf * out + ab_pf * sum;
        }
        if (track) {
            double &m = c_mag[out_index];
            if (repeated_output) {
                m += ab_pf_mag * sum_mag;
            } else if (c_pf == W{0}) {
                m = ab_pf_mag * sum_mag;
            } else {
                m = c_pf_mag * m + ab_pf_mag * sum_mag;
            }
        }
    } while (advance(free_ids));
    return terms;
}

/// The extents of C that @p parsed implies from A's and B's.
std::vector<std::size_t> output_dims(ReferenceSpec const &parsed, std::string_view spec, ReferenceOperand const &A,
                                     ReferenceOperand const &B) {
    // A rank mismatch first: otherwise a letter past an operand's last axis reads as missing from it.
    if (parsed.a.size() != A.dims.size() || parsed.b.size() != B.dims.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "reference_einsum: '{}' names {} axes of A (rank {}) and {} of B (rank {})", spec,
                                parsed.a.size(), A.dims.size(), parsed.b.size(), B.dims.size());
    }
    std::vector<std::size_t> dims;
    for (auto const &name : parsed.c) {
        if (auto const at = std::ranges::find(parsed.a, name); at != parsed.a.end()) {
            dims.push_back(A.dims[static_cast<std::size_t>(at - parsed.a.begin())]);
        } else if (auto const bt = std::ranges::find(parsed.b, name); bt != parsed.b.end()) {
            dims.push_back(B.dims[static_cast<std::size_t>(bt - parsed.b.begin())]);
        } else {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: '{}' has an output index in neither input", spec);
        }
    }
    return dims;
}

/// The index names of a permute spec's two sides, checked to be a permutation: one input, each name
/// once on each side, the same names on both.
std::pair<std::vector<std::string>, std::vector<std::string>> parse_permute_spec(std::string_view spec) {
    std::string_view c_text, a_text;
    if (auto const at = spec.find("<-"); at != std::string_view::npos) {
        c_text = spec.substr(0, at);
        a_text = spec.substr(at + 2);
    } else if (auto const at2 = spec.find("->"); at2 != std::string_view::npos) {
        a_text = spec.substr(0, at2);
        c_text = spec.substr(at2 + 2);
    } else {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_permute: '{}' has no '<-' or '->'", spec);
    }
    if (a_text.find(';') != std::string_view::npos) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_permute: '{}' takes one input", spec);
    }
    auto c_names = parse_operand(c_text, spec);
    auto a_names = parse_operand(a_text, spec);
    if (c_names.size() != a_names.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "reference_permute: '{}' names {} axes of C but {} of A", spec, c_names.size(), a_names.size());
    }
    for (size_t axis = 0; axis < c_names.size(); ++axis) {
        if (std::ranges::count(c_names, c_names[axis]) != 1 || std::ranges::count(a_names, a_names[axis]) != 1) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_permute: '{}' repeats an index", spec);
        }
        if (std::ranges::find(a_names, c_names[axis]) == a_names.end()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_permute: '{}' has '{}' in C but not in A", spec, c_names[axis]);
        }
    }
    return {std::move(c_names), std::move(a_names)};
}

template <typename T>
struct ElementOf;
template <>
struct ElementOf<float> {
    static constexpr auto value = ReferenceOperand::Element::Float;
};
template <>
struct ElementOf<double> {
    static constexpr auto value = ReferenceOperand::Element::Double;
};
template <>
struct ElementOf<std::complex<float>> {
    static constexpr auto value = ReferenceOperand::Element::ComplexFloat;
};
template <>
struct ElementOf<std::complex<double>> {
    static constexpr auto value = ReferenceOperand::Element::ComplexDouble;
};

/// Call @p visit(flat, element, magnitude) on each element of @p x in column-major order. The
/// magnitude is the operand's own, or else |element| taken in the operand's type.
template <typename T, typename Visit>
void visit_elements(ReferenceOperand const &x, Visit const &visit) {
    auto const              *data = static_cast<T const *>(x.data);
    std::vector<std::size_t> index(x.dims.size(), 0);
    for (std::size_t flat = 0; flat < x.size; ++flat) {
        std::size_t off = 0;
        for (std::size_t d = 0; d < index.size(); ++d) {
            off += index[d] * x.strides[d];
        }
        visit(flat, data[off], x.magnitude != nullptr ? x.magnitude[off] : magnitude_of(data[off]));
        for (std::size_t d = 0; d < index.size(); ++d) {
            if (++index[d] < x.dims[d]) {
                break;
            }
            index[d] = 0;
        }
    }
}

/// Write @p x's elements as @p W, column-major, to @p value and their magnitudes to @p magnitude.
template <typename W>
void load(ReferenceOperand const &x, W *value, double *magnitude) {
    auto const store = [&](std::size_t flat, auto element, double size) {
        if constexpr (IsComplexV<decltype(element)> && !IsComplexV<W>) {
            EINSUMS_THROW_EXCEPTION(std::logic_error, "reference_einsum: a real reference was given a complex operand");
        } else {
            value[flat]     = static_cast<W>(element);
            magnitude[flat] = size;
        }
    };
    switch (x.element) {
    case ReferenceOperand::Element::Float:
        return visit_elements<float>(x, store);
    case ReferenceOperand::Element::Double:
        return visit_elements<double>(x, store);
    case ReferenceOperand::Element::ComplexFloat:
        return visit_elements<std::complex<float>>(x, store);
    case ReferenceOperand::Element::ComplexDouble:
        return visit_elements<std::complex<double>>(x, store);
    }
}

/// The common body of the einsum and permute forms, on a spec already parsed.
template <typename W>
ReferenceResult<W> contract_result(ReferenceSpec const &parsed, std::string_view spec, W c_pf, ReferenceOperand const *C0, W ab_pf,
                                   ReferenceOperand const &A, ReferenceOperand const &B, bool conj_a, bool conj_b) {
    ReferenceResult<W> result(output_dims(parsed, spec, A, B));
    std::size_t        c0_terms = 0;
    if (C0 != nullptr && c_pf != W{0}) {
        // A scalar output takes its start from any one-element C0, as compare_tensors matches a
        // rank-0 result against one element.
        bool const scalar_c0 = result.rank() == 0 && C0->size == 1;
        if (!scalar_c0 && C0->dims != result.dims()) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "reference_einsum: '{}' gives C extents ({}) but C0 has ({})", spec,
                                    fmt::join(result.dims(), ", "), fmt::join(C0->dims, ", "));
        }
        // Copy C0 in with its magnitudes; the contraction then scales both by c_pf.
        load(*C0, result.value_data(), result.magnitude_data());
        c0_terms = C0->terms;
    } else {
        c_pf = W{0};
    }

    // Widening is exact, so the sum over the widened copies is the sum over the operands. A plain
    // operand's magnitudes stay null: the contraction takes them from the widened elements.
    ReferenceResult<W> a(A.dims), b(B.dims);
    load(A, a.value_data(), a.magnitude_data());
    load(B, b.value_data(), b.magnitude_data());

    auto              c     = result.impl();
    std::size_t const terms = reference_contract<W>(parsed, spec, c_pf, &c, result.magnitude_data(), ab_pf, a.impl(),
                                                    A.magnitude != nullptr ? a.magnitude_data() : nullptr, b.impl(),
                                                    B.magnitude != nullptr ? b.magnitude_data() : nullptr, conj_a, conj_b);
    // Every product along both operands' chains and this sum, one rounding to store, and C0's chain
    // when it is added in. Summing the counts is conservative; the bound has room for it.
    result.set_terms(A.terms + B.terms + terms + 1 + c0_terms);
    return result;
}

} // namespace

template <typename T>
ReferenceOperand::ReferenceOperand(einsums::detail::TensorImpl<T> const &tensor, double const *own_magnitude, std::size_t own_terms)
    : data(tensor.data()), element(ElementOf<T>::value), size(tensor.size()), magnitude(own_magnitude), terms(own_terms) {
    for (std::size_t d = 0; d < tensor.rank(); ++d) {
        dims.push_back(tensor.dim(static_cast<int>(d)));
        strides.push_back(tensor.stride(static_cast<int>(d)));
    }
}

template <typename W>
ReferenceResult<W> reference_result(std::string_view spec, W c_pf, ReferenceOperand const *C0, W ab_pf, ReferenceOperand const &A,
                                    ReferenceOperand const &B, bool conj_a, bool conj_b) {
    return contract_result<W>(parse_reference_spec(spec), spec, c_pf, C0, ab_pf, A, B, conj_a, conj_b);
}

// A contraction of A with a rank-0 one, so the oracle has one summation loop to trust.
template <typename W>
ReferenceResult<W> reference_permute_result(std::string_view spec, W beta, ReferenceOperand const *C0, W alpha, ReferenceOperand const &A,
                                            bool conj_a) {
    auto [c_names, a_names] = parse_permute_spec(spec);
    ReferenceSpec const parsed{.c = std::move(c_names), .a = std::move(a_names), .b = {}};

    W                                    one{1};
    einsums::detail::TensorImpl<W> const unit(&one, std::vector<std::size_t>{}, false);
    return contract_result<W>(parsed, spec, beta, C0, alpha, A, ReferenceOperand(unit, nullptr, 0), conj_a, false);
}

template <typename W>
ReferenceResult<W> reference_values(ReferenceOperand const &x) {
    ReferenceResult<W> result(x.dims);
    load(x, result.value_data(), result.magnitude_data());
    return result;
}

} // namespace detail

ReferenceSpec parse_reference_spec(std::string_view spec) {
    std::string_view output, inputs;
    if (auto const at = spec.find("<-"); at != std::string_view::npos) {
        output = spec.substr(0, at);
        inputs = spec.substr(at + 2);
    } else if (auto const at2 = spec.find("->"); at2 != std::string_view::npos) {
        inputs = spec.substr(0, at2);
        output = spec.substr(at2 + 2);
    } else {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: '{}' has no '<-' or '->'", spec);
    }
    auto const semicolon = inputs.find(';');
    if (semicolon == std::string_view::npos || inputs.find(';', semicolon + 1) != std::string_view::npos) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: '{}' needs exactly two inputs separated by ';'", spec);
    }
    return ReferenceSpec{.c = detail::parse_operand(output, spec),
                         .a = detail::parse_operand(inputs.substr(0, semicolon), spec),
                         .b = detail::parse_operand(inputs.substr(semicolon + 1), spec)};
}

template <typename T>
ReferenceResult<T>::ReferenceResult(std::vector<std::size_t> dims) : _dims(std::move(dims)) {
    std::size_t size = 1;
    for (std::size_t const d : _dims) {
        size *= d;
    }
    _value.assign(size, T{0});
    _magnitude.assign(size, 0.0);
}

template <typename T>
ReferenceResult<T> ReferenceResult<T>::block(std::vector<std::size_t> const &start, std::vector<std::size_t> const &extents) const {
    if (start.size() != _dims.size() || extents.size() != _dims.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "block: the reference has rank {} but the block is given {} starts and {} extents", _dims.size(),
                                start.size(), extents.size());
    }
    for (std::size_t d = 0; d < _dims.size(); ++d) {
        if (start[d] + extents[d] > _dims[d]) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "block: axis {} runs [{}, {}) past the reference's extent {}", d, start[d],
                                    start[d] + extents[d], _dims[d]);
        }
    }
    ReferenceResult out(extents);
    out._terms = _terms;
    std::vector<std::size_t> index(extents.size(), 0);
    for (std::size_t n = 0; n < out._value.size(); ++n) {
        std::size_t off = 0, stride = 1;
        for (std::size_t d = 0; d < index.size(); ++d) {
            off += (start[d] + index[d]) * stride;
            stride *= _dims[d];
        }
        out._value[n]     = _value[off];
        out._magnitude[n] = _magnitude[off];
        for (std::size_t d = 0; d < index.size(); ++d) {
            if (++index[d] < extents[d]) {
                break;
            }
            index[d] = 0;
        }
    }
    return out;
}

template <typename W>
ReferenceResult<W> reference_accumulated(ReferenceResult<W> const &x, std::size_t times) {
    ReferenceResult<W> sum(x.dims());
    auto const        *value     = x.impl().data();
    auto const        *magnitude = x.magnitude().data();
    std::size_t const  size      = x.impl().size();
    for (std::size_t n = 0; n < times; ++n) {
        for (std::size_t flat = 0; flat < size; ++flat) {
            sum.value_data()[flat] += value[flat];
            sum.magnitude_data()[flat] += magnitude[flat];
        }
    }
    sum.set_terms(times * (x.terms() + 2)); // x's own, the permute's one product, the addition
    return sum;
}

#define EINSUMS_REFERENCE_OPERAND(T)                                                                                                       \
    template detail::ReferenceOperand::ReferenceOperand(einsums::detail::TensorImpl<T> const &, double const *, std::size_t);
EINSUMS_REFERENCE_OPERAND(float)
EINSUMS_REFERENCE_OPERAND(double)
EINSUMS_REFERENCE_OPERAND(std::complex<float>)
EINSUMS_REFERENCE_OPERAND(std::complex<double>)
#undef EINSUMS_REFERENCE_OPERAND

#define EINSUMS_REFERENCE_RESULT(W)                                                                                                        \
    template class ReferenceResult<W>;                                                                                                     \
    template ReferenceResult<W> reference_accumulated(ReferenceResult<W> const &, std::size_t);                                            \
    template ReferenceResult<W> detail::reference_result(std::string_view, W, ReferenceOperand const *, W, ReferenceOperand const &,       \
                                                         ReferenceOperand const &, bool, bool);                                            \
    template ReferenceResult<W> detail::reference_permute_result(std::string_view, W, ReferenceOperand const *, W,                         \
                                                                 ReferenceOperand const &, bool);                                          \
    template ReferenceResult<W> detail::reference_values(ReferenceOperand const &);
EINSUMS_REFERENCE_RESULT(double)
EINSUMS_REFERENCE_RESULT(std::complex<double>)
#undef EINSUMS_REFERENCE_RESULT

EINSUMS_NAMESPACE_END(testing)
