#pragma once

#include <cctype>
#include <cstddef>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <collkal/collkal.hpp>

namespace collkal::query {

enum class TokenKind { Ident, String, Number, Op, And, Or, LParen, RParen, LBracket, RBracket, Comma, End };

struct Token {
    TokenKind kind = TokenKind::End;
    std::string text;
};

inline std::vector<Token> lex(const std::string& input) {
    std::vector<Token> out;
    std::size_t i = 0;
    const std::size_t n = input.size();
    while (i < n) {
        const char c = input[i];
        if (std::isspace(static_cast<unsigned char>(c))) {
            ++i;
            continue;
        }
        if (c == '(') { out.push_back({TokenKind::LParen, "("}); ++i; continue; }
        if (c == ')') { out.push_back({TokenKind::RParen, ")"}); ++i; continue; }
        if (c == '[') { out.push_back({TokenKind::LBracket, "["}); ++i; continue; }
        if (c == ']') { out.push_back({TokenKind::RBracket, "]"}); ++i; continue; }
        if (c == ',') { out.push_back({TokenKind::Comma, ","}); ++i; continue; }

        if (c == '"' || c == '\'') {
            const char quote = c;
            ++i;
            std::string val;
            while (i < n && input[i] != quote) {
                if (input[i] == '\\' && i + 1 < n) {
                    val.push_back(input[i + 1]);
                    i += 2;
                } else {
                    val.push_back(input[i++]);
                }
            }
            if (i < n) ++i;
            out.push_back({TokenKind::String, val});
            continue;
        }

        if (c == '=' || c == '!' || c == '<' || c == '>') {
            std::string op(1, c);
            ++i;
            if (i < n && input[i] == '=') op.push_back(input[i++]);
            out.push_back({TokenKind::Op, op});
            continue;
        }

        if (std::isdigit(static_cast<unsigned char>(c)) || (c == '-' && i + 1 < n && std::isdigit(static_cast<unsigned char>(input[i + 1])))) {
            std::size_t start = i++;
            while (i < n && (std::isdigit(static_cast<unsigned char>(input[i])) || input[i] == '.')) ++i;
            out.push_back({TokenKind::Number, input.substr(start, i - start)});
            continue;
        }

        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            std::size_t start = i++;
            while (i < n && (std::isalnum(static_cast<unsigned char>(input[i])) || input[i] == '_' || input[i] == '.')) ++i;
            const std::string word = input.substr(start, i - start);
            const std::string lower = detail::to_lower_copy(word);
            if (lower == "and") out.push_back({TokenKind::And, word});
            else if (lower == "or") out.push_back({TokenKind::Or, word});
            else if (lower == "contains" || lower == "in" || lower == "eq" || lower == "neq" || lower == "gt" || lower == "gte" || lower == "lt" || lower == "lte") {
                out.push_back({TokenKind::Op, lower});
            } else {
                out.push_back({TokenKind::Ident, word});
            }
            continue;
        }
        throw CollkalError("invalidArgument", std::string("Unexpected character in filter query: ") + c);
    }
    out.push_back({TokenKind::End, ""});
    return out;
}

inline FilterOperator parse_operator(const std::string& raw) {
    const std::string s = detail::to_lower_copy(raw);
    if (s == "=" || s == "==" || s == "eq") return FilterOperator::Eq;
    if (s == "!=" || s == "neq") return FilterOperator::Neq;
    if (s == ">" || s == "gt") return FilterOperator::Gt;
    if (s == ">=" || s == "gte") return FilterOperator::Gte;
    if (s == "<" || s == "lt") return FilterOperator::Lt;
    if (s == "<=" || s == "lte") return FilterOperator::Lte;
    if (s == "contains") return FilterOperator::Contains;
    if (s == "in") return FilterOperator::In;
    throw CollkalError("invalidArgument", "Unknown filter operator: " + raw);
}

inline MetadataFilter parse_filter(const std::string& dsl) {
    const auto tokens = lex(dsl);
    std::size_t pos = 0;
    MetadataFilter filter;
    filter.combinator = FilterCombinator::And;
    bool combinator_set = false;

    while (tokens[pos].kind != TokenKind::End) {
        if (tokens[pos].kind == TokenKind::And || tokens[pos].kind == TokenKind::Or) {
            const FilterCombinator c = (tokens[pos].kind == TokenKind::Or) ? FilterCombinator::Or : FilterCombinator::And;
            if (!combinator_set) {
                filter.combinator = c;
                combinator_set = true;
            }
            ++pos;
            continue;
        }
        if (tokens[pos].kind != TokenKind::Ident) {
            throw CollkalError("invalidArgument", "Expected field identifier in filter query near: " + tokens[pos].text);
        }
        FilterCondition cond;
        cond.key = tokens[pos++].text;
        if (tokens[pos].kind != TokenKind::Op) {
            throw CollkalError("invalidArgument", "Expected operator after field: " + cond.key);
        }
        cond.op = parse_operator(tokens[pos++].text);

        if (cond.op == FilterOperator::In && tokens[pos].kind == TokenKind::LBracket) {
            ++pos;
            while (tokens[pos].kind != TokenKind::RBracket && tokens[pos].kind != TokenKind::End) {
                if (tokens[pos].kind == TokenKind::Comma) {
                    ++pos;
                    continue;
                }
                cond.values.push_back(tokens[pos++].text);
            }
            if (tokens[pos].kind != TokenKind::RBracket) {
                throw CollkalError("invalidArgument", "Unterminated list in IN filter clause");
            }
            ++pos;
        } else if (tokens[pos].kind == TokenKind::String || tokens[pos].kind == TokenKind::Number || tokens[pos].kind == TokenKind::Ident) {
            cond.value = tokens[pos++].text;
        } else {
            throw CollkalError("invalidArgument", "Expected literal value for field: " + cond.key);
        }
        filter.conditions.push_back(std::move(cond));
    }
    return filter;
}

inline std::string explain_filter(const MetadataFilter& filter) {
    if (filter.conditions.empty()) return "<match-all>";
    std::ostringstream os;
    const char* joiner = (filter.combinator == FilterCombinator::Or) ? " OR " : " AND ";
    for (std::size_t i = 0; i < filter.conditions.size(); ++i) {
        if (i > 0) os << joiner;
        const auto& c = filter.conditions[i];
        os << c.key << " ";
        switch (c.op) {
            case FilterOperator::Eq: os << "=="; break;
            case FilterOperator::Neq: os << "!="; break;
            case FilterOperator::Gt: os << ">"; break;
            case FilterOperator::Gte: os << ">="; break;
            case FilterOperator::Lt: os << "<"; break;
            case FilterOperator::Lte: os << "<="; break;
            case FilterOperator::Contains: os << "CONTAINS"; break;
            case FilterOperator::In: os << "IN"; break;
        }
        os << " ";
        if (c.op == FilterOperator::In) {
            os << "[";
            for (std::size_t j = 0; j < c.values.size(); ++j) {
                if (j > 0) os << ", ";
                os << "\"" << c.values[j] << "\"";
            }
            os << "]";
        } else {
            os << "\"" << c.value << "\"";
        }
    }
    return os.str();
}

}  // namespace collkal::query
