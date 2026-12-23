//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/ElementExpr.hpp>
#include <Einsums/ComputeGraph/ElementOps.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <system_error>
#include <utility>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

namespace {

struct Builtin {
    std::string_view name;
    std::size_t      arity;
};

constexpr std::array<Builtin, 14> kBuiltins{{{"add", 2},
                                             {"sub", 2},
                                             {"mul", 2},
                                             {"div", 2},
                                             {"min", 2},
                                             {"max", 2},
                                             {"lt", 2},
                                             {"le", 2},
                                             {"gt", 2},
                                             {"ge", 2},
                                             {"eq", 2},
                                             {"ne", 2},
                                             {"where", 3},
                                             {"conj", 1}}};

/// The built-in operations a formula calls by name; the others are spelled as operators.
constexpr std::array<std::string_view, 4> kCallable{"min", "max", "where", "conj"};

bool is_name_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

bool is_name_char(char c) {
    return is_name_start(c) || is_digit(c);
}

/// Real arithmetic where both sides are real, so that a constant is the one a reader computes.
std::complex<double> fold(std::string_view op, std::complex<double> a, std::complex<double> b) {
    bool const real = a.imag() == 0.0 && b.imag() == 0.0;
    if (op == "add") {
        return a + b;
    }
    if (op == "sub") {
        return a - b;
    }
    if (op == "mul") {
        return real ? std::complex<double>{a.real() * b.real()} : a * b;
    }
    return real ? std::complex<double>{a.real() / b.real()} : a / b;
}

class Parser {
  public:
    Parser(std::string_view spec, std::span<std::string const> tensors, std::span<ElementwiseScalar const> scalars)
        : _spec(spec), _tensors(tensors), _scalars(scalars), _tensor_used(tensors.size(), false), _scalar_used(scalars.size(), false) {
        _out.raw = std::string(spec);
    }

    ParsedElementwise parse() {
        check_names();

        // The output side holds no '<', so the first arrow is the separator even when the formula
        // goes on to compare with a negative number, as "a<-1" does.
        std::size_t const arrow = _spec.find("<-");
        if (arrow == std::string_view::npos) {
            fail(_spec.size(), "expected '<output indices> <- <formula>'");
        }
        _out.c_indices = index_list(0, arrow);
        for (std::size_t i = 0; i < _out.c_indices.size(); ++i) {
            if (std::find(_out.c_indices.begin(), _out.c_indices.begin() + static_cast<std::ptrdiff_t>(i), _out.c_indices[i]) !=
                _out.c_indices.begin() + static_cast<std::ptrdiff_t>(i)) {
                fail(0, fmt::format("output index '{}' appears more than once", _out.c_indices[i]));
            }
        }

        _at               = arrow + 2;
        Term const result = expression();
        skip_space();
        if (_at != _spec.size()) {
            fail(_at, fmt::format("unexpected '{}'", _spec[_at]));
        }
        // Every step feeds the result, so the result is the last of them; a constant formula has none yet.
        (void)step_of(result);

        for (std::size_t k = 0; k < _tensors.size(); ++k) {
            if (!_tensor_used[k]) {
                fail(std::nullopt, fmt::format("the tensor '{}' is not used in the formula", _tensors[k]));
            }
        }
        for (std::size_t k = 0; k < _scalars.size(); ++k) {
            if (!_scalar_used[k]) {
                fail(std::nullopt, fmt::format("the number '{}' is not used in the formula", _scalars[k].name));
            }
        }
        return std::move(_out);
    }

  private:
    /// A parsed subexpression: a constant that no step holds yet, or a step.
    struct Term {
        std::optional<std::complex<double>> literal;
        std::size_t                         step{0};
    };

    [[noreturn]] void fail(std::optional<std::size_t> at, std::string const &message) const {
        if (at.has_value()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "elementwise '{}': column {}: {}", _spec, *at + 1, message);
        }
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "elementwise '{}': {}", _spec, message);
    }

    void check_names() const {
        std::vector<std::string_view> names(_tensors.begin(), _tensors.end());
        for (auto const &scalar : _scalars) {
            names.push_back(scalar.name);
        }
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (names[i].empty() || !is_name_start(names[i].front()) || !std::ranges::all_of(names[i], is_name_char)) {
                fail(std::nullopt, fmt::format("'{}' is not a name a formula can use", names[i]));
            }
            if (std::find(names.begin(), names.begin() + static_cast<std::ptrdiff_t>(i), names[i]) !=
                names.begin() + static_cast<std::ptrdiff_t>(i)) {
                fail(std::nullopt, fmt::format("the name '{}' is given twice", names[i]));
            }
        }
    }

    void skip_space() {
        while (_at < _spec.size() && (_spec[_at] == ' ' || _spec[_at] == '\t' || _spec[_at] == '\n' || _spec[_at] == '\r')) {
            ++_at;
        }
    }

    /// Take @p token when it is next, after any space.
    bool take(std::string_view token) {
        skip_space();
        if (_spec.substr(_at, token.size()) != token) {
            return false;
        }
        _at += token.size();
        return true;
    }

    void expect(std::string_view token) {
        if (!take(token)) {
            fail(_at, _at < _spec.size() ? fmt::format("expected '{}', found '{}'", token, _spec[_at])
                                         : fmt::format("expected '{}', found the end", token));
        }
    }

    /// The index list in ``[begin, end)`` of the text.
    std::vector<std::string> index_list(std::size_t begin, std::size_t end) const {
        std::string_view const   text   = _spec.substr(begin, end - begin);
        bool const               commas = text.find(',') != std::string_view::npos;
        std::vector<std::string> out;
        std::string              current;
        auto const               close = [&](std::size_t at) {
            if (current.empty()) {
                fail(at, "expected an index");
            }
            out.push_back(std::exchange(current, {}));
        };
        for (std::size_t k = 0; k < text.size(); ++k) {
            char const c = text[k];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                continue;
            }
            if (c == ',') {
                close(begin + k);
            } else if (!is_name_char(c)) {
                fail(begin + k, fmt::format("'{}' cannot be part of an index", c));
            } else {
                current += c;
                if (!commas) {
                    close(begin + k);
                }
            }
        }
        if (commas) {
            close(end);
        }
        return out;
    }

    /// The step computing @p step, shared with an equal one that is already there.
    std::size_t intern(ElementExprStep step) {
        auto      &steps = _out.expr.steps;
        auto const found = std::ranges::find(steps, step);
        if (found != steps.end()) {
            return static_cast<std::size_t>(found - steps.begin());
        }
        steps.push_back(std::move(step));
        return steps.size() - 1;
    }

    std::size_t step_of(Term const &term) {
        return term.literal.has_value() ? intern({.kind = ElementExprKind::Literal, .literal = *term.literal}) : term.step;
    }

    Term call(std::string_view op, std::vector<Term> const &terms, std::optional<double> param = std::nullopt) {
        ElementExprStep step{.kind = ElementExprKind::Call, .op = std::string(op), .param = param};
        for (auto const &term : terms) {
            step.args.push_back(step_of(term));
        }
        return {.step = intern(std::move(step))};
    }

    Term binary(std::string_view op, Term const &a, Term const &b) {
        if (a.literal.has_value() && b.literal.has_value()) {
            return {.literal = fold(op, *a.literal, *b.literal)};
        }
        return call(op, {a, b});
    }

    /// Count one more level of recursion. Deep enough for anything a person writes, and shallow
    /// enough for any thread's stack.
    void descend() {
        constexpr std::size_t max_depth = 200;
        if (++_depth > max_depth) {
            fail(_at, "the formula is nested too deeply");
        }
    }

    Term expression() {
        descend();
        Term left = sum();
        if (auto const op = comparison()) {
            left = call(*op, {left, sum()});
            skip_space();
            std::size_t const at = _at;
            if (comparison().has_value()) {
                fail(at, "comparisons do not chain; multiply two of them to require both");
            }
        }
        --_depth;
        return left;
    }

    std::optional<std::string_view> comparison() {
        // The two-character spellings first, or "<=" would be read as "<".
        constexpr std::array<std::pair<std::string_view, std::string_view>, 6> spellings{
            {{"<=", "le"}, {">=", "ge"}, {"==", "eq"}, {"!=", "ne"}, {"<", "lt"}, {">", "gt"}}};
        for (auto const &[text, op] : spellings) {
            if (take(text)) {
                return op;
            }
        }
        return std::nullopt;
    }

    Term sum() {
        Term left = product();
        while (true) {
            if (take("+")) {
                left = binary("add", left, product());
            } else if (take("-")) {
                left = binary("sub", left, product());
            } else {
                return left;
            }
        }
    }

    Term product() {
        Term left = signed_term();
        while (true) {
            skip_space();
            if (_spec.substr(_at, 2) == "**") {
                fail(_at, "a power is written '^'");
            }
            if (take("*")) {
                left = binary("mul", left, signed_term());
            } else if (take("/")) {
                left = binary("div", left, signed_term());
            } else {
                return left;
            }
        }
    }

    Term signed_term() {
        bool negative = false;
        while (true) {
            if (take("-")) {
                negative = !negative;
            } else if (!take("+")) {
                break;
            }
        }
        Term const term = power();
        if (!negative) {
            return term;
        }
        return term.literal.has_value() ? Term{.literal = -*term.literal} : call("negate", {term});
    }

    /// The real constant @p term is, for an exponent or an operation's number.
    double constant(Term const &term, std::size_t at, std::string_view what) const {
        if (!term.literal.has_value() || term.literal->imag() != 0.0) {
            fail(at, fmt::format("{} must be a real constant", what));
        }
        return term.literal->real();
    }

    Term power() {
        Term const base = primary();
        if (!take("^")) {
            return base;
        }
        skip_space();
        std::size_t const at = _at;
        descend();
        double const exponent = constant(signed_term(), at, "an exponent");
        --_depth;
        if (base.literal.has_value()) {
            return {.literal = base.literal->imag() == 0.0 ? std::complex<double>{std::pow(base.literal->real(), exponent)}
                                                           : std::pow(*base.literal, exponent)};
        }
        // The two powers that are one arithmetic operation, exact where the logarithm of a complex
        // power is not.
        if (exponent == 1.0) {
            return base;
        }
        if (exponent == 2.0) {
            return call("square", {base});
        }
        if (exponent == -1.0) {
            return call("recip", {base});
        }
        return call("power", {base}, exponent);
    }

    Term primary() {
        skip_space();
        if (_at == _spec.size()) {
            fail(_at, "expected a value, found the end");
        }
        char const c = _spec[_at];
        if (take("(")) {
            Term const inner = expression();
            expect(")");
            return inner;
        }
        if (is_digit(c) || c == '.') {
            return number();
        }
        if (!is_name_start(c)) {
            fail(_at, fmt::format("expected a value, found '{}'", c));
        }

        std::size_t const start = _at;
        while (_at < _spec.size() && is_name_char(_spec[_at])) {
            ++_at;
        }
        std::string_view const name = _spec.substr(start, _at - start);
        if (take("(")) {
            return function(name, start);
        }
        for (std::size_t k = 0; k < _scalars.size(); ++k) {
            if (_scalars[k].name == name) {
                _scalar_used[k] = true;
                return {.literal = _scalars[k].value};
            }
        }
        auto const found = std::ranges::find(_tensors, name);
        if (found == _tensors.end()) {
            fail(start, fmt::format("'{}' is not the name of an operand", name));
        }
        return access(static_cast<std::size_t>(found - _tensors.begin()));
    }

    Term number() {
        std::size_t const start = _at;
        double            value = 0.0;
        // Scanned by hand and converted from exactly that text, since the library's own scan takes
        // spellings a formula does not have.
        auto digits = [&] {
            while (_at < _spec.size() && is_digit(_spec[_at])) {
                ++_at;
            }
        };
        digits();
        if (_at < _spec.size() && _spec[_at] == '.') {
            ++_at;
            digits();
        }
        if (_at < _spec.size() && (_spec[_at] == 'e' || _spec[_at] == 'E')) {
            ++_at;
            if (_at < _spec.size() && (_spec[_at] == '+' || _spec[_at] == '-')) {
                ++_at;
            }
            digits();
        }
        std::string const text(_spec.substr(start, _at - start));
        auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (error == std::errc::result_out_of_range) {
            fail(start, fmt::format("'{}' is out of range", text));
        }
        if (error != std::errc{} || end != text.data() + text.size()) {
            fail(start, fmt::format("'{}' is not a number", text));
        }
        if (_at < _spec.size() && is_name_char(_spec[_at])) {
            fail(_at, fmt::format("unexpected '{}' after a number", _spec[_at]));
        }
        return {.literal = value};
    }

    Term access(std::size_t tensor) {
        ElementwiseAccess entry{.tensor = tensor, .indices = _out.c_indices};
        if (take("[")) {
            std::size_t const close = _spec.find(']', _at);
            if (close == std::string_view::npos) {
                fail(_at, "expected ']', found the end");
            }
            entry.bracketed = true;
            entry.indices   = index_list(_at, close);
            for (auto const &index : entry.indices) {
                if (std::ranges::find(_out.c_indices, index) == _out.c_indices.end()) {
                    fail(_at, fmt::format("index '{}' is not one of the output's; an element-wise formula sums over nothing", index));
                }
            }
            _at = close + 1;
        }
        _tensor_used[tensor] = true;

        auto      &accesses = _out.accesses;
        auto const same =
            std::ranges::find_if(accesses, [&](auto const &other) { return other.tensor == tensor && other.indices == entry.indices; });
        auto const position = static_cast<std::size_t>(same - accesses.begin());
        if (same == accesses.end()) {
            accesses.push_back(std::move(entry));
        }
        return {.step = intern({.kind = ElementExprKind::Operand, .operand = position})};
    }

    Term function(std::string_view name, std::size_t start) {
        std::vector<Term>        args;
        std::vector<std::size_t> columns;
        do {
            skip_space();
            columns.push_back(_at);
            args.push_back(expression());
        } while (take(","));
        expect(")");

        if (std::ranges::find(kCallable, name) != kCallable.end()) {
            std::size_t const arity = *element_expr_arity(name);
            if (args.size() != arity) {
                fail(start, fmt::format("'{}' takes {} argument{}, not {}", name, arity, arity == 1 ? "" : "s", args.size()));
            }
            return call(name, args);
        }

        auto const &registry = element_ops::global_element_op_registry();
        if (element_expr_arity(name).has_value() || !registry.contains(name)) {
            fail(start,
                 fmt::format("no function '{}'; the functions are min, max, where, conj and {}", name, fmt::join(registry.names(), ", ")));
        }
        auto const        signature = registry.signature(name);
        std::size_t const most      = signature.parameterized ? 2 : 1;
        std::size_t const least     = signature.param_required ? 2 : 1;
        if (args.size() < least || args.size() > most) {
            fail(start, fmt::format("'{}' takes {}, not {} arguments", name,
                                    least == 2  ? "a value and a constant"
                                    : most == 2 ? "a value and an optional constant"
                                                : "one value",
                                    args.size()));
        }
        std::optional<double> param;
        if (args.size() == 2) {
            param = constant(args[1], columns[1], fmt::format("the second argument of '{}'", name));
        }
        return call(name, {args[0]}, param);
    }

    std::string_view                   _spec;
    std::span<std::string const>       _tensors;
    std::span<ElementwiseScalar const> _scalars;
    std::vector<bool>                  _tensor_used;
    std::vector<bool>                  _scalar_used;
    std::size_t                        _at{0};
    std::size_t                        _depth{0};
    ParsedElementwise                  _out;
};

} // namespace

std::optional<std::size_t> element_expr_arity(std::string_view op) noexcept {
    auto const found = std::ranges::find(kBuiltins, op, &Builtin::name);
    return found == kBuiltins.end() ? std::nullopt : std::optional{found->arity};
}

std::string element_expr_problem(ElementExpr const &expr, std::size_t operands) {
    if (expr.steps.empty()) {
        return "the formula has no steps";
    }
    auto const &registry = element_ops::global_element_op_registry();
    for (std::size_t k = 0; k < expr.steps.size(); ++k) {
        auto const &step = expr.steps[k];
        if (step.kind == ElementExprKind::Operand && step.operand >= operands) {
            return fmt::format("step {} reads operand {}, and there are {}", k, step.operand, operands);
        }
        if (step.kind != ElementExprKind::Call) {
            continue;
        }
        if (std::ranges::any_of(step.args, [k](std::size_t arg) { return arg >= k; })) {
            return fmt::format("step {} ('{}') reads a step that is not before it", k, step.op);
        }
        auto const builtin = element_expr_arity(step.op);
        if (!builtin.has_value() && !registry.contains(step.op)) {
            return fmt::format("step {} calls '{}', which is not registered in this process. Registered: [{}]", k, step.op,
                               fmt::join(registry.names(), ", "));
        }
        if (step.args.size() != builtin.value_or(1)) {
            return fmt::format("step {} gives '{}' {} arguments, and it takes {}", k, step.op, step.args.size(), builtin.value_or(1));
        }
        auto const signature = builtin.has_value() ? element_ops::ElementOpSignature{} : registry.signature(step.op);
        if (step.param.has_value() && !signature.parameterized) {
            return fmt::format("step {} gives '{}' a parameter, and it takes none", k, step.op);
        }
        if (!step.param.has_value() && signature.param_required) {
            return fmt::format("step {} gives '{}' no parameter, and it needs one", k, step.op);
        }
    }
    return {};
}

ParsedElementwise parse_elementwise(std::string_view spec, std::span<std::string const> tensors,
                                    std::span<ElementwiseScalar const> scalars) {
    return Parser(spec, tensors, scalars).parse();
}

EINSUMS_NAMESPACE_END(compute_graph)
