"""Structured metadata filter compiler, AST evaluator, and selectivity estimator.

Supports Mongo/Qdrant-inspired predicate operators (``$eq``, ``$ne``, ``$gt``,
``$gte``, ``$lt``, ``$lte``, ``$in``, ``$nin``, ``$exists``, ``$contains``,
``$startswith``, ``$regex``, ``$and``, ``$or``, ``$not``) with dotted field
paths and compiled predicate caching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

_MISSING = object()


def resolve_path(payload: Mapping[str, Any], path: str) -> Any:
    """Resolve a dotted field path like ``author.name`` inside a mapping."""
    cur: Any = payload
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return _MISSING
    return cur


@dataclass(frozen=True)
class FilterStats:
    """Summary returned when profiling a filter over a collection sample."""

    total: int
    matched: int
    selectivity: float
    field_references: tuple[str, ...]


def extract_fields(expr: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Collect every metadata field name referenced by a filter expression."""
    if not expr:
        return ()
    fields: set[str] = set()

    def _walk(node: Mapping[str, Any]) -> None:
        for key, value in node.items():
            if key in ("$and", "$or"):
                if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                    for sub in value:
                        if isinstance(sub, Mapping):
                            _walk(sub)
            elif key == "$not":
                if isinstance(value, Mapping):
                    _walk(value)
            else:
                fields.add(key)

    _walk(expr)
    return tuple(sorted(fields))


def _compile_operator(field: str, op: str, expected: Any) -> Callable[[Mapping[str, Any]], bool]:
    if op == "$eq":
        return lambda doc: resolve_path(doc, field) == expected
    if op == "$ne":
        return lambda doc: resolve_path(doc, field) != expected
    if op == "$gt":
        return lambda doc: (v := resolve_path(doc, field)) is not _MISSING and _safe_cmp(v, expected, lambda a, b: a > b)
    if op == "$gte":
        return lambda doc: (v := resolve_path(doc, field)) is not _MISSING and _safe_cmp(v, expected, lambda a, b: a >= b)
    if op == "$lt":
        return lambda doc: (v := resolve_path(doc, field)) is not _MISSING and _safe_cmp(v, expected, lambda a, b: a < b)
    if op == "$lte":
        return lambda doc: (v := resolve_path(doc, field)) is not _MISSING and _safe_cmp(v, expected, lambda a, b: a <= b)
    if op == "$in":
        options = list(expected) if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)) else [expected]
        return lambda doc: (v := resolve_path(doc, field)) is not _MISSING and _matches_in(v, options)
    if op == "$nin":
        options = list(expected) if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)) else [expected]
        return lambda doc: (v := resolve_path(doc, field)) is _MISSING or not _matches_in(v, options)
    if op == "$exists":
        want = bool(expected)
        return lambda doc: (resolve_path(doc, field) is not _MISSING) is want
    if op == "$contains":
        return lambda doc: _contains_value(resolve_path(doc, field), expected)
    if op == "$startswith":
        prefix = str(expected)
        return lambda doc: isinstance((v := resolve_path(doc, field)), str) and v.startswith(prefix)
    if op == "$endswith":
        suffix = str(expected)
        return lambda doc: isinstance((v := resolve_path(doc, field)), str) and v.endswith(suffix)
    if op == "$regex":
        pattern = re.compile(str(expected))
        return lambda doc: isinstance((v := resolve_path(doc, field)), str) and pattern.search(v) is not None
    raise ValueError(f"Unsupported filter operator: {op}")


def _safe_cmp(actual: Any, expected: Any, cmp_fn: Callable[[Any, Any], bool]) -> bool:
    if actual is None or expected is None:
        return False
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    try:
        return bool(cmp_fn(actual, expected))
    except TypeError:
        return False


def _matches_in(actual: Any, options: Sequence[Any]) -> bool:
    if isinstance(actual, list):
        return any(item in options for item in actual)
    return actual in options


def _contains_value(actual: Any, expected: Any) -> bool:
    if actual is _MISSING or actual is None:
        return False
    if isinstance(actual, str):
        return str(expected).lower() in actual.lower()
    if isinstance(actual, (list, tuple, set, frozenset)):
        return expected in actual
    if isinstance(actual, Mapping):
        return expected in actual
    return False


def compile_filter(expr: Mapping[str, Any] | None) -> Callable[[Mapping[str, Any]], bool]:
    """Compile a declarative metadata filter dict into a fast predicate function."""
    if not expr:
        return lambda _doc: True

    predicates: list[Callable[[Mapping[str, Any]], bool]] = []
    for key, value in expr.items():
        if key == "$and":
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
                raise ValueError("$and expects a list of filter dicts")
            subs = [compile_filter(sub) for sub in value]
            predicates.append(lambda doc, s=subs: all(fn(doc) for fn in s))
        elif key == "$or":
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
                raise ValueError("$or expects a list of filter dicts")
            subs = [compile_filter(sub) for sub in value]
            predicates.append(lambda doc, s=subs: any(fn(doc) for fn in s))
        elif key == "$not":
            if not isinstance(value, Mapping):
                raise ValueError("$not expects a filter dict")
            sub = compile_filter(value)
            predicates.append(lambda doc, fn=sub: not fn(doc))
        elif isinstance(value, Mapping) and any(k.startswith("$") for k in value):
            for op, expected in value.items():
                predicates.append(_compile_operator(key, op, expected))
        else:
            predicates.append(_compile_operator(key, "$eq", value))

    if len(predicates) == 1:
        return predicates[0]
    return lambda doc, preds=predicates: all(fn(doc) for fn in preds)


def filter_documents(
    docs: Sequence[Mapping[str, Any]],
    expr: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return all metadata dicts matching ``expr``."""
    pred = compile_filter(expr)
    return [dict(doc) for doc in docs if pred(doc)]


def profile_filter(
    docs: Sequence[Mapping[str, Any]],
    expr: Mapping[str, Any] | None,
) -> FilterStats:
    """Estimate filter selectivity against a sample of metadata dicts."""
    pred = compile_filter(expr)
    total = len(docs)
    matched = sum(1 for doc in docs if pred(doc))
    sel = (matched / total) if total > 0 else 0.0
    return FilterStats(
        total=total,
        matched=matched,
        selectivity=sel,
        field_references=extract_fields(expr),
    )


def validate_filter(expr: Mapping[str, Any] | None) -> tuple[bool, str | None]:
    """Validate filter syntax without evaluating against any documents."""
    try:
        compile_filter(expr)
        return True, None
    except Exception as exc:
        return False, str(exc)
