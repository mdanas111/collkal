"""Typed metadata payload schema validation, coercion, and evolution diffs.

Allows Collkal collections to declare strict or permissive schemas over
point metadata, validate/coerce incoming documents, fill default values,
and detect breaking changes between schema versions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

VALID_TYPES = frozenset({"string", "integer", "number", "boolean", "array", "object"})


class SchemaValidationError(ValueError):
    """Raised when strict payload validation fails."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class FieldSpec:
    """Validation specification for a single metadata field."""

    name: str
    field_type: str
    required: bool = False
    nullable: bool = False
    default: Any = None
    has_default: bool = False
    min_value: float | None = None
    max_value: float | None = None
    min_length: int | None = None
    max_length: int | None = None
    enum_values: tuple[Any, ...] | None = None
    pattern: str | None = None
    item_type: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.field_type not in VALID_TYPES:
            raise ValueError(f"Unsupported field_type {self.field_type!r} for field {self.name!r}")
        if self.item_type is not None and self.item_type not in VALID_TYPES:
            raise ValueError(f"Unsupported item_type {self.item_type!r} for field {self.name!r}")
        if self.pattern is not None:
            re.compile(self.pattern)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a metadata payload against a ``CollectionSchema``."""

    valid: bool
    payload: dict[str, Any]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class SchemaDiff:
    """Compatibility report comparing an older schema with a newer one."""

    added_fields: tuple[str, ...]
    removed_fields: tuple[str, ...]
    type_changes: dict[str, tuple[str, str]]
    newly_required: tuple[str, ...]
    newly_optional: tuple[str, ...]
    enum_narrowed: tuple[str, ...]
    breaking: bool


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return False


def _coerce_value(value: Any, expected: str) -> tuple[bool, Any]:
    if _matches_type(value, expected):
        return True, value
    if expected == "string" and isinstance(value, (int, float, bool)):
        return True, str(value)
    if expected == "integer":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, float) and value.is_integer():
            return True, int(value)
        if isinstance(value, str):
            text = value.strip()
            if re.fullmatch(r"[+-]?\d+", text):
                return True, int(text)
    if expected == "number":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, str):
            try:
                return True, float(value.strip())
            except ValueError:
                return False, value
    if expected == "boolean" and isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True, True
        if low in ("false", "0", "no"):
            return True, False
    return False, value


@dataclass
class CollectionSchema:
    """Metadata schema attached to a Collkal collection."""

    name: str
    version: int = 1
    fields: dict[str, FieldSpec] = field(default_factory=dict)
    allow_additional: bool = True

    def add_field(self, spec: FieldSpec) -> "CollectionSchema":
        """Register or replace a field specification."""
        self.fields[spec.name] = spec
        return self

    def validate(
        self,
        payload: Mapping[str, Any] | None,
        *,
        coerce: bool = False,
        apply_defaults: bool = True,
        strict: bool = False,
    ) -> ValidationResult:
        """Validate a metadata dictionary and optionally coerce / apply defaults."""
        src = dict(payload or {})
        out: dict[str, Any] = {}
        errors: list[str] = []
        warnings: list[str] = []

        for field_name, spec in self.fields.items():
            if field_name not in src:
                if apply_defaults and spec.has_default:
                    out[field_name] = spec.default
                elif spec.required:
                    errors.append(f"missing required field '{field_name}'")
                continue

            value = src[field_name]
            if value is None:
                if spec.nullable:
                    out[field_name] = None
                else:
                    errors.append(f"field '{field_name}' cannot be null")
                continue

            if not _matches_type(value, spec.field_type):
                if coerce:
                    ok, coerced = _coerce_value(value, spec.field_type)
                    if ok:
                        warnings.append(f"coerced field '{field_name}' to {spec.field_type}")
                        value = coerced
                    else:
                        errors.append(
                            f"field '{field_name}' expected {spec.field_type}, got {type(value).__name__}"
                        )
                        continue
                else:
                    errors.append(
                        f"field '{field_name}' expected {spec.field_type}, got {type(value).__name__}"
                    )
                    continue

            self._check_constraints(spec, value, errors)
            out[field_name] = value

        for key, value in src.items():
            if key in self.fields:
                continue
            if self.allow_additional:
                out[key] = value
            else:
                errors.append(f"unexpected additional field '{key}'")

        result = ValidationResult(
            valid=not errors,
            payload=out,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )
        if strict and not result.valid:
            raise SchemaValidationError(result.errors)
        return result

    def _check_constraints(self, spec: FieldSpec, value: Any, errors: list[str]) -> None:
        if spec.enum_values is not None and value not in spec.enum_values:
            errors.append(f"field '{spec.name}' value {value!r} not in enum {list(spec.enum_values)}")
        if spec.field_type in ("integer", "number"):
            if spec.min_value is not None and value < spec.min_value:
                errors.append(f"field '{spec.name}' value {value} < min {spec.min_value}")
            if spec.max_value is not None and value > spec.max_value:
                errors.append(f"field '{spec.name}' value {value} > max {spec.max_value}")
        if spec.field_type == "string":
            if spec.min_length is not None and len(value) < spec.min_length:
                errors.append(f"field '{spec.name}' length {len(value)} < min_length {spec.min_length}")
            if spec.max_length is not None and len(value) > spec.max_length:
                errors.append(f"field '{spec.name}' length {len(value)} > max_length {spec.max_length}")
            if spec.pattern is not None and re.search(spec.pattern, value) is None:
                errors.append(f"field '{spec.name}' does not match pattern {spec.pattern!r}")
        if spec.field_type == "array":
            if spec.min_length is not None and len(value) < spec.min_length:
                errors.append(f"field '{spec.name}' has fewer than {spec.min_length} items")
            if spec.max_length is not None and len(value) > spec.max_length:
                errors.append(f"field '{spec.name}' has more than {spec.max_length} items")
            if spec.item_type is not None:
                for idx, item in enumerate(value):
                    if not _matches_type(item, spec.item_type):
                        errors.append(
                            f"field '{spec.name}[{idx}]' expected {spec.item_type}, got {type(item).__name__}"
                        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize schema definition to a portable dictionary."""
        serialized_fields: dict[str, Any] = {}
        for name, spec in self.fields.items():
            entry: dict[str, Any] = {
                "type": spec.field_type,
                "required": spec.required,
                "nullable": spec.nullable,
            }
            if spec.has_default:
                entry["default"] = spec.default
            if spec.min_value is not None:
                entry["min_value"] = spec.min_value
            if spec.max_value is not None:
                entry["max_value"] = spec.max_value
            if spec.min_length is not None:
                entry["min_length"] = spec.min_length
            if spec.max_length is not None:
                entry["max_length"] = spec.max_length
            if spec.enum_values is not None:
                entry["enum"] = list(spec.enum_values)
            if spec.pattern is not None:
                entry["pattern"] = spec.pattern
            if spec.item_type is not None:
                entry["item_type"] = spec.item_type
            if spec.description:
                entry["description"] = spec.description
            serialized_fields[name] = entry
        return {
            "name": self.name,
            "version": self.version,
            "allow_additional": self.allow_additional,
            "fields": serialized_fields,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CollectionSchema":
        """Restore a schema from ``to_dict()`` output."""
        schema = cls(
            name=str(data["name"]),
            version=int(data.get("version", 1)),
            allow_additional=bool(data.get("allow_additional", True)),
        )
        raw_fields = data.get("fields", {})
        if not isinstance(raw_fields, Mapping):
            raise ValueError("schema fields must be a mapping")
        for name, spec_data in raw_fields.items():
            has_default = "default" in spec_data
            enum_raw = spec_data.get("enum")
            schema.add_field(
                FieldSpec(
                    name=str(name),
                    field_type=str(spec_data["type"]),
                    required=bool(spec_data.get("required", False)),
                    nullable=bool(spec_data.get("nullable", False)),
                    default=spec_data.get("default") if has_default else None,
                    has_default=has_default,
                    min_value=spec_data.get("min_value"),
                    max_value=spec_data.get("max_value"),
                    min_length=spec_data.get("min_length"),
                    max_length=spec_data.get("max_length"),
                    enum_values=tuple(enum_raw) if enum_raw is not None else None,
                    pattern=spec_data.get("pattern"),
                    item_type=spec_data.get("item_type"),
                    description=str(spec_data.get("description", "")),
                )
            )
        return schema


def infer_schema(
    name: str,
    samples: Sequence[Mapping[str, Any]],
    *,
    required_ratio: float = 0.99,
) -> CollectionSchema:
    """Infer a baseline ``CollectionSchema`` from a sample of metadata dicts."""
    if not samples:
        return CollectionSchema(name=name)
    counts: dict[str, int] = {}
    type_sets: dict[str, set[str]] = {}
    for doc in samples:
        for key, value in doc.items():
            if value is None:
                continue
            counts[key] = counts.get(key, 0) + 1
            inferred = _infer_type_name(value)
            type_sets.setdefault(key, set()).add(inferred)

    schema = CollectionSchema(name=name)
    total = float(len(samples))
    for key in sorted(counts):
        tset = type_sets[key]
        if len(tset) == 1:
            ftype = next(iter(tset))
        elif tset == {"integer", "number"}:
            ftype = "number"
        else:
            ftype = "string"
        schema.add_field(
            FieldSpec(
                name=key,
                field_type=ftype,
                required=(counts[key] / total) >= required_ratio,
            )
        )
    return schema


def _infer_type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def diff_schemas(old: CollectionSchema, new: CollectionSchema) -> SchemaDiff:
    """Detect additive and breaking differences between two schema revisions."""
    old_keys = set(old.fields)
    new_keys = set(new.fields)
    added = tuple(sorted(new_keys - old_keys))
    removed = tuple(sorted(old_keys - new_keys))
    type_changes: dict[str, tuple[str, str]] = {}
    newly_required: list[str] = []
    newly_optional: list[str] = []
    enum_narrowed: list[str] = []

    for key in sorted(old_keys & new_keys):
        o = old.fields[key]
        n = new.fields[key]
        if o.field_type != n.field_type:
            type_changes[key] = (o.field_type, n.field_type)
        if not o.required and n.required:
            newly_required.append(key)
        elif o.required and not n.required:
            newly_optional.append(key)
        if o.enum_values is not None and n.enum_values is not None:
            if not set(o.enum_values).issubset(set(n.enum_values)):
                enum_narrowed.append(key)
        elif o.enum_values is None and n.enum_values is not None:
            enum_narrowed.append(key)

    for key in added:
        spec = new.fields[key]
        if spec.required and not spec.has_default:
            newly_required.append(key)

    breaking = bool(removed or type_changes or newly_required or enum_narrowed)
    return SchemaDiff(
        added_fields=added,
        removed_fields=removed,
        type_changes=type_changes,
        newly_required=tuple(sorted(newly_required)),
        newly_optional=tuple(sorted(newly_optional)),
        enum_narrowed=tuple(sorted(enum_narrowed)),
        breaking=breaking,
    )
