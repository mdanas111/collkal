"""Metadata filter DSL parser and AST validator for Python Collkal."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .engine import CollkalError, _matches_filter

_TOKEN_RE = re.compile(
    r"""\s*(?:
        (?P<LPAREN>\()|
        (?P<RPAREN>\))|
        (?P<LBRACK>\[)|
        (?P<RBRACK>\])|
        (?P<COMMA>,)|
        (?P<OP>==|!=|>=|<=|=|>|<)|
        (?P<STRING>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|
        (?P<NUMBER>-?\d+(?:\.\d+)?)|
        (?P<WORD>[A-Za-z_][A-Za-z0-9_.-]*)
    )""",
    re.VERBOSE,
)

_OP_MAP = {
    "=": "eq",
    "==": "eq",
    "eq": "eq",
    "!=": "neq",
    "neq": "neq",
    ">": "gt",
    "gt": "gt",
    ">=": "gte",
    "gte": "gte",
    "<": "lt",
    "lt": "lt",
    "<=": "lte",
    "lte": "lte",
    "contains": "contains",
    "in": "in",
}


@dataclass
class Token:
    kind: str
    value: str


def tokenize_filter(dsl: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    length = len(dsl)
    while pos < length:
        if dsl[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(dsl, pos)
        if not match:
            raise CollkalError("invalidArgument", f"Unexpected character in filter near: {dsl[pos:pos + 16]!r}")
        kind = match.lastgroup or "WORD"
        raw = match.group(kind)
        if kind == "STRING":
            raw = raw[1:-1].replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\")
        tokens.append(Token(kind, raw))
        pos = match.end()
    return tokens


def _coerce_literal(tok: Token) -> Any:
    if tok.kind == "NUMBER":
        return float(tok.value) if "." in tok.value else int(tok.value)
    if tok.kind == "WORD":
        lower = tok.value.lower()
        if lower == "true":
            return True
        if lower == "false":
            return False
        if lower == "null":
            return None
    return tok.value


def parse_filter_dsl(dsl: str) -> dict[str, Any]:
    """Parse a human-readable filter string into a Collkal MetadataFilter dict.

    Examples:
        category == "storage" AND year >= 2025
        tag IN ["core", "search"] OR title CONTAINS "wal"
    """
    stripped = dsl.strip()
    if not stripped:
        return {"combinator": "and", "conditions": []}
    tokens = tokenize_filter(stripped)
    idx = 0
    combinator = "and"
    combinator_set = False
    conditions: list[dict[str, Any]] = []

    while idx < len(tokens):
        tok = tokens[idx]
        if tok.kind == "WORD" and tok.value.lower() in ("and", "or"):
            if not combinator_set:
                combinator = tok.value.lower()
                combinator_set = True
            idx += 1
            continue
        if tok.kind != "WORD":
            raise CollkalError("invalidArgument", f"Expected field name, got {tok.value!r}")
        field_name = tok.value
        idx += 1
        if idx >= len(tokens):
            raise CollkalError("invalidArgument", f"Expected operator after field {field_name!r}")
        op_tok = tokens[idx]
        op_key = op_tok.value.lower()
        if op_key not in _OP_MAP:
            raise CollkalError("invalidArgument", f"Unsupported operator {op_tok.value!r}")
        op = _OP_MAP[op_key]
        idx += 1
        if idx >= len(tokens):
            raise CollkalError("invalidArgument", f"Expected value after operator {op!r}")

        val: Any
        if op == "in" and tokens[idx].kind == "LBRACK":
            idx += 1
            items: list[Any] = []
            while idx < len(tokens) and tokens[idx].kind != "RBRACK":
                if tokens[idx].kind == "COMMA":
                    idx += 1
                    continue
                items.append(_coerce_literal(tokens[idx]))
                idx += 1
            if idx >= len(tokens) or tokens[idx].kind != "RBRACK":
                raise CollkalError("invalidArgument", "Unterminated list literal in IN clause")
            idx += 1
            val = items
        else:
            val = _coerce_literal(tokens[idx])
            idx += 1

        conditions.append({"field": field_name, "op": op, "value": val})

    return {"combinator": combinator, "conditions": conditions}


def explain_filter(flt: dict[str, Any] | None) -> str:
    """Format a MetadataFilter dict back into readable DSL syntax."""
    if not flt or not flt.get("conditions"):
        return "<match-all>"
    joiner = " OR " if flt.get("combinator") == "or" else " AND "
    parts: list[str] = []
    for cond in flt["conditions"]:
        field_name = cond.get("field", "")
        op = cond.get("op", "eq")
        val = cond.get("value")
        parts.append(f"{field_name} {op.upper()} {val!r}")
    return joiner.join(parts)


def evaluate_dsl(payload: dict[str, Any], dsl: str) -> bool:
    return _matches_filter(payload, parse_filter_dsl(dsl))
