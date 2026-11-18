"""Dependency-free validator for the JSON-Schema subset used by ``schema_spatial_result_v1.json``.

Supported keywords: type, const, enum, required, properties, additionalProperties (bool or schema),
items, minItems, maxItems, minLength, uniqueItems, oneOf, format (date-time), pattern (ECMA-style
unanchored search, as JSON Schema specifies), minimum. Annotation keywords
($schema, $id, title, description) are ignored. ANY other keyword raises SchemaUnsupported, so a
future schema edit that this validator would silently skip is caught instead.
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from typing import Any, List

SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema_spatial_result_v1.json")
_ANNOTATIONS = {"$schema", "$id", "title", "description"}
_SUPPORTED = {"type", "const", "enum", "required", "properties", "additionalProperties", "items", "minItems",
              "maxItems", "minLength", "uniqueItems", "oneOf", "format", "pattern", "minimum"} | _ANNOTATIONS
_DATE_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")


class SchemaUnsupported(ValueError):
    pass


def _ecma(pattern: str) -> str:
    """ECMA-262 `$` (no multiline) matches only at the very end; Python's also matches before a
    trailing newline, so a final unescaped `$` becomes `\\Z`."""
    if pattern.endswith("$") and not pattern.endswith("\\$"):
        return pattern[:-1] + r"\Z"
    return pattern


def load_schema() -> dict:
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _is_type(v: Any, t: str) -> bool:
    if t == "null":
        return v is None
    if t == "boolean":
        return isinstance(v, bool)
    if t == "integer":
        return (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and math.isfinite(v)
                                                                    and v.is_integer())
    if t == "number":
        return (isinstance(v, (int, float)) and not isinstance(v, bool)
                and (not isinstance(v, float) or math.isfinite(v)))
    if t == "string":
        return isinstance(v, str)
    if t == "array":
        return isinstance(v, list)
    if t == "object":
        return isinstance(v, dict)
    raise SchemaUnsupported(f"unknown type {t!r}")


def _canon(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"))


def validate(instance: Any, schema: dict, path: str = "$") -> List[str]:
    errs: List[str] = []
    unknown = set(schema) - _SUPPORTED
    if unknown:
        raise SchemaUnsupported(f"schema keyword(s) not supported at {path}: {sorted(unknown)}")
    if "type" in schema:
        ts = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(instance, t) for t in ts):
            return [f"{path}: expected type {ts}, got {type(instance).__name__}"]
    if "const" in schema and _canon(instance) != _canon(schema["const"]):
        errs.append(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and _canon(instance) not in {_canon(e) for e in schema["enum"]}:
        errs.append(f"{path}: {instance!r} is not one of {schema['enum']}")
    if "minLength" in schema and isinstance(instance, str) and len(instance) < schema["minLength"]:
        errs.append(f"{path}: shorter than {schema['minLength']}")
    if "pattern" in schema and isinstance(instance, str) and not re.search(_ecma(schema["pattern"]), instance):
        errs.append(f"{path}: does not match pattern {schema['pattern']!r}")
    if "minimum" in schema and _is_type(instance, "number") and instance < schema["minimum"]:
        errs.append(f"{path}: less than minimum {schema['minimum']}")
    if schema.get("format") == "date-time" and isinstance(instance, str):
        ok = bool(_DATE_TIME.match(instance))
        if ok:
            try:
                datetime.fromisoformat(re.sub(r"\.\d+", "", instance).replace("Z", "+00:00"))
            except ValueError:
                ok = False
        if not ok:
            errs.append(f"{path}: not an RFC 3339 date-time")
    elif "format" in schema and schema["format"] != "date-time":
        raise SchemaUnsupported(f"format {schema['format']!r} not supported at {path}")
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errs.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errs.append(f"{path}: more than {schema['maxItems']} items")
        if schema.get("uniqueItems") and len({_canon(x) for x in instance}) != len(instance):
            errs.append(f"{path}: items are not unique")
        if "items" in schema:
            for i, x in enumerate(instance):
                errs += validate(x, schema["items"], f"{path}[{i}]")
    if isinstance(instance, dict):
        for k in schema.get("required", []):
            if k not in instance:
                errs.append(f"{path}: missing required field {k!r}")
        props = schema.get("properties", {})
        for k, v in instance.items():
            if k in props:
                errs += validate(v, props[k], f"{path}.{k}")
            else:
                ap = schema.get("additionalProperties", True)
                if ap is False:
                    errs.append(f"{path}: unexpected field {k!r}")
                elif isinstance(ap, dict):
                    errs += validate(v, ap, f"{path}.{k}")
    if "oneOf" in schema:
        n_ok = sum(1 for s in schema["oneOf"] if not validate(instance, s, path))
        if n_ok != 1:
            errs.append(f"{path}: matches {n_ok} of the oneOf alternatives (exactly 1 required)")
    return errs
