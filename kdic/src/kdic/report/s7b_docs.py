"""R5's hand reader of the S7b run-folder documents (lead ruling 51 1.1 (g), (h); plan S9 part R, R-d):
diagnostics.json (kdic-run-diagnostics/1), reference_average.json (kdic-reference-average/1) and sweep.json
(kdic-sweep/1), checked against the contract kdic_s7b_outputs.schema.json by hand (no jsonschema at runtime).

Provenance: written by S9 part R from plans/S7B_TRACKS.md section 1 ("Run folder", :230-255 on main) and the
contract validation/contracts/kdic_s7b_outputs.schema.json (lane/S7b 007f3b4b; its package copy io/ is byte-pinned
by test_s7b_docs.py); no third-party code. The check interprets the contract's keywords as JSON Schema 2020-12
states them, as S8's `metrology.floors_io.check_document` does for kdic_s8_outputs (that interpreter resolves
only S8's contract and has no `unevaluatedProperties`, so this module carries its own). The reader adds what the
contract says JSON Schema cannot state: len(sources) equals n in a reference-average record, and each sweep
member's index is its place in `members`. NaN and Infinity are refused (strict JSON). The report lines that read
these documents (counts, saturated pixels, masked points, the saturation sentence) come with S7b-1's landing.
"""
from __future__ import annotations

import functools
import json
import re
from pathlib import Path

SCHEMA_FILE = "kdic_s7b_outputs.schema.json"
KINDS = {"run-diagnostics": ("run_diagnostics", "diagnostics.json"),
         "reference-average": ("reference_average_record", "reference_average.json"),
         "sweep": ("sweep_document", "sweep.json")}


@functools.lru_cache(maxsize=1)
def _contract() -> dict:
    return json.loads((Path(__file__).resolve().parents[1] / "io" / SCHEMA_FILE).read_text(encoding="utf-8"))


def _kind(kind: str) -> str:
    name = kind[5:-2] if kind.startswith("kdic-") and kind.endswith("/1") else kind
    if name not in KINDS:
        raise ValueError(f"unknown S7b document kind {kind!r}; this reader reads {tuple(KINDS)}")
    return name


def _is(value, t: str) -> bool:
    if t == "null":
        return value is None
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or (
            isinstance(value, float) and value.is_integer())
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, {"string": str, "array": list, "object": dict}[t])


def _equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if _is(a, "number") and _is(b, "number"):
        return a == b
    return type(a) is type(b) and a == b


def _at(path: str, key) -> str:
    return f"{path}/{key}" if path else str(key)


def _resolve(ref: str) -> dict:
    node = _contract()
    for part in ref.removeprefix("#/").split("/"):
        node = node[part]
    return node


def _evaluated(schema) -> set:
    """The property names a schema evaluates in place (properties, through $ref and allOf), for
    unevaluatedProperties; a failing subschema has already made the document invalid, so the verdict is the same."""
    if not isinstance(schema, dict):
        return set()
    names = set(schema.get("properties", {}))
    if "$ref" in schema:
        names |= _evaluated(_resolve(schema["$ref"]))
    for s in schema.get("allOf", ()):
        names |= _evaluated(s)
    return names


def _errors(schema, value, path: str) -> list[str]:
    """Every error of `value` against `schema` as 'path: message' ([] = valid)."""
    if schema is True:
        return []
    if schema is False:
        return [f"{path}: no value is allowed here"]
    out: list[str] = []
    if "$ref" in schema:
        out += _errors(_resolve(schema["$ref"]), value, path)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is(value, t) for t in types):
            out.append(f"{path}: {value!r} is not of type {' or '.join(types)}")
    if "enum" in schema and not any(_equal(value, e) for e in schema["enum"]):
        out.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if "const" in schema and not _equal(value, schema["const"]):
        out.append(f"{path}: {value!r} is not {schema['const']!r}")
    out += _object(schema, value, path) + _array(schema, value, path) + _scalar(schema, value, path)
    for s in schema.get("allOf", ()):
        out += _errors(s, value, path)
    if "oneOf" in schema:
        good = sum(not _errors(s, value, path) for s in schema["oneOf"])
        if good != 1:
            out.append(f"{path}: {value!r} matches {good} of the oneOf branches, not exactly one")
    return out


def _object(schema, value, path) -> list[str]:
    if not isinstance(value, dict):
        return []
    out = [f"{_at(path, k)}: required key missing" for k in schema.get("required", ()) if k not in value]
    if len(value) < schema.get("minProperties", 0):
        out.append(f"{path}: needs at least {schema['minProperties']} keys")
    props, seen = schema.get("properties", {}), _evaluated(schema)
    for k, v in value.items():
        if "propertyNames" in schema:
            out += _errors(schema["propertyNames"], k, _at(path, k))
        if k in props:
            out += _errors(props[k], v, _at(path, k))
        elif "additionalProperties" in schema:
            out += _errors(schema["additionalProperties"], v, _at(path, k))
        elif schema.get("unevaluatedProperties") is False and k not in seen:
            out.append(f"{_at(path, k)}: key {k!r} is not allowed")
    return out


def _array(schema, value, path) -> list[str]:
    if not isinstance(value, list):
        return []
    out, prefix = [], schema.get("prefixItems", [])
    for i, (s, v) in enumerate(zip(prefix, value)):
        out += _errors(s, v, _at(path, i))
    if "items" in schema:
        for i in range(len(prefix), len(value)):
            out += _errors(schema["items"], value[i], _at(path, i))
    if len(value) < schema.get("minItems", 0):
        out.append(f"{path}: needs at least {schema['minItems']} items, got {len(value)}")
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        out.append(f"{path}: allows at most {schema['maxItems']} items, got {len(value)}")
    if schema.get("uniqueItems") and any(_equal(a, b) for i, a in enumerate(value) for b in value[i + 1:]):
        out.append(f"{path}: items must be unique")
    return out


def _scalar(schema, value, path) -> list[str]:
    out = []
    if _is(value, "number"):
        for key, bad in (("minimum", lambda x, b: x < b), ("maximum", lambda x, b: x > b),
                         ("exclusiveMinimum", lambda x, b: x <= b), ("exclusiveMaximum", lambda x, b: x >= b)):
            if key in schema and bad(value, schema[key]):
                out.append(f"{path}: {value!r} breaks {key} {schema[key]}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            out.append(f"{path}: shorter than {schema['minLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            out.append(f"{path}: {value!r} does not match {schema['pattern']}")
    return out


def _reader_rules(name: str, doc: dict) -> list[str]:
    """What the contract says JSON Schema cannot state; run only on a schema-valid document."""
    if name == "reference-average" and len(doc["sources"]) != doc["n"]:
        return [f"sources: {len(doc['sources'])} sources for n = {doc['n']} (len(sources) must equal n)"]
    if name == "sweep":
        return [f"members/{i}/index: {m['index']} is not the member's place {i}"
                for i, m in enumerate(doc["members"]) if m["index"] != i]
    return []


def schema_errors(kind, doc) -> list[str]:
    """[] when `doc` satisfies the contract's kind (the verdict test_s7b_docs.py compares with jsonschema's)."""
    name = _kind(kind)
    head = [] if isinstance(doc, dict) and doc.get("schema") == f"kdic-{name}/1" else [
        f"schema: the document is not a kdic-{name}/1 document"]
    return head + _errors({"$ref": f"#/$defs/{KINDS[name][0]}"}, doc, "")


def check_document(kind, doc) -> list[str]:
    """[] when valid: the contract (`schema_errors`), then the reader's own rules. `kind`: "run-diagnostics",
    "reference-average" or "sweep" (or "kdic-<kind>/1")."""
    return schema_errors(kind, doc) or _reader_rules(_kind(kind), doc)


def _strict(text: str, where) -> dict:
    def refuse(token):
        raise ValueError(f"{where}: {token} is not JSON (NaN and Infinity are refused)")
    return json.loads(text, parse_constant=refuse)


def load_document(folder, kind) -> dict:
    """The kdic-<kind>/1 document of a run or sweep folder, checked. Raises FileNotFoundError without the file and
    ValueError when it is not strict JSON or breaks the contract or the reader's rules (each problem named)."""
    name = _kind(kind)
    path = Path(folder) / KINDS[name][1]
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no {KINDS[name][1]} in this folder (a kdic-{name}/1 document)")
    doc = _strict(path.read_text(encoding="utf-8"), path)
    errors = check_document(name, doc)
    if errors:
        raise ValueError(f"{path} breaks kdic-{name}/1: " + "; ".join(errors))
    return doc


def load_diagnostics(run_dir) -> dict:
    return load_document(run_dir, "run-diagnostics")


def load_reference_average(run_dir) -> dict:
    return load_document(run_dir, "reference-average")


def load_sweep(sweep_dir) -> dict:
    return load_document(sweep_dir, "sweep")
