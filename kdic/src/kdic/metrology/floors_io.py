"""Saved noise floors and the S8 output documents (kdic-<kind>/1 of validation/contracts/
kdic_s8_outputs.schema.json; KR-202; plan S8 track A, A0 and A1).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md section 2 (interface stubs); bodies
written by the S8 track A builder from the plan (A0, A1) and the contract; no third-party code.

At runtime the documents are checked by hand (`check_document`), never with jsonschema: the contract's own text is
carried in the package (`kdic/io/kdic_s8_outputs.schema.json`, byte-identical to the contract, a test pins it) and
read by a small interpreter of the JSON Schema keywords the contract uses ($ref, type, enum, const, properties,
required, additionalProperties, propertyNames, items, prefixItems, minItems, maxItems, uniqueItems, minimum,
maximum, exclusiveMinimum, exclusiveMaximum, minLength, pattern, allOf, anyOf, oneOf, if/then/else), so its verdict
is the contract's (A0's test compares it with jsonschema on every example and on their mutations). An error names
the field as "path: message". An S8 output folder holds '<file>.json' (strict JSON, sorted keys) or an npz whose
'meta_json' member is the document, and manifest.json written last.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA_FILE = "kdic_s8_outputs.schema.json"
FILES = {"noise-floor": "floor.json", "calibration": "calibration.json", "bias": "bias.json",
         "strain-sigma": "strain_sigma.npz", "vsg-study": "vsg_study.json", "gauges": "gauges.json",
         "pretest": "pretest.json", "budget": "budget.json", "gradient-covariance": "gradient_covariance.npz",
         "strain": "strain.json", "strain-derived": "strain_derived.npz"}      # SC-1's strain folder (ruling 58 A-o)
# The versions of a kind other than /1 (lane VSG-CONTRACT, lead rulings 105 (g), 112 (d)): an explicit kind
# ("kdic-vsg-study/2") checks that version; a bare kind ("vsg-study") accepts each of them.
VERSIONS = {"vsg-study": (1, 2)}
MANIFEST = "manifest.json"
WITHIN, ABOVE = "within target", "above target"


@dataclass(frozen=True)
class FloorTarget:
    """A user noise-floor target with its justification (KR-202, KR:1659): value at k for one group."""

    value: float
    k: float
    group: str
    why: str

    def verdict(self, floor) -> str | None:
        """'within target' or 'above target' for a NoiseFloor at this k; None when the floor or the group's
        components are absent."""
        if floor is None:
            return None
        got = floor.displacement_summary(self.k) if self.group == "displacement" else floor.strain_summary(self.k)
        return None if got is None else (WITHIN if got <= self.value else ABOVE)


# ------------------------------------------------------------------ the contract, interpreted
@functools.lru_cache(maxsize=1)
def _contract() -> dict:
    return json.loads((Path(__file__).resolve().parents[1] / "io" / SCHEMA_FILE).read_text(encoding="utf-8"))


def _schemas(kind: str) -> tuple[str, tuple[str, ...]]:
    """(name, the 'schema' strings a document of `kind` may carry): the one version of "kdic-<name>/<n>", or every
    version of a bare name (VERSIONS; /1 for every other kind)."""
    m = re.fullmatch(r"kdic-(.+)/([0-9]+)", kind)
    name = m.group(1) if m else kind
    versions = VERSIONS.get(name, (1,))
    if name not in FILES or (m and int(m.group(2)) not in versions):
        raise ValueError(f"unknown S8 document kind {kind!r}; choose from {tuple(FILES)}")
    return name, tuple(f"kdic-{name}/{v}" for v in ((int(m.group(2)),) if m else versions))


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


def _errors(schema, value, path: str) -> list[str]:
    """Every error of `value` against `schema` as 'path: message' ([] = valid)."""
    if schema is True:
        return []
    if schema is False:
        return [f"{path}: no value is allowed here"]
    out: list[str] = []
    if "$ref" in schema:
        node = _contract()
        for part in schema["$ref"].lstrip("#/").split("/"):
            node = node[part]
        out += _errors(node, value, path)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is(value, t) for t in types):
            out.append(f"{path}: {value!r} is not of type {' or '.join(types)}")
    if "enum" in schema and not any(_equal(value, e) for e in schema["enum"]):
        out.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if "const" in schema and not _equal(value, schema["const"]):
        out.append(f"{path}: {value!r} is not {schema['const']!r}")
    out += _object(schema, value, path) + _array(schema, value, path) + _scalar(schema, value, path)
    out += _combined(schema, value, path)
    return out


def _object(schema, value, path) -> list[str]:
    if not isinstance(value, dict):
        return []
    out = [f"{_at(path, k)}: required key missing" for k in schema.get("required", ()) if k not in value]
    props = schema.get("properties", {})
    for k, v in value.items():
        if k in props:
            out += _errors(props[k], v, _at(path, k))
        elif "additionalProperties" in schema:
            extra = schema["additionalProperties"]
            out += ([f"{_at(path, k)}: key {k!r} is not allowed ('extra' keys are refused)"] if extra is False
                    else _errors(extra, v, _at(path, k)))
        if "propertyNames" in schema:
            out += _errors(schema["propertyNames"], k, _at(path, k))
    return out


def _array(schema, value, path) -> list[str]:
    if not isinstance(value, list):
        return []
    out = []
    prefix = schema.get("prefixItems", [])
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


def _combined(schema, value, path) -> list[str]:
    out = []
    for s in schema.get("allOf", ()):
        out += _errors(s, value, path)
    for key in ("anyOf", "oneOf"):
        if key not in schema:
            continue
        branches = [_errors(s, value, path) for s in schema[key]]
        good = sum(not b for b in branches)
        if good == 0:
            out.append(f"{path}: {value!r} matches none of the {key} branches")
            inner = [b for b in branches if any(not e.startswith(f"{path}: ") for e in b)]
            out += [e for b in inner for e in b]
        elif key == "oneOf" and good > 1:
            out.append(f"{path}: {value!r} matches {good} oneOf branches, not exactly one")
    if "if" in schema:
        branch = schema.get("then") if not _errors(schema["if"], value, path) else schema.get("else")
        if branch is not None:
            out += _errors(branch, value, path)
    return out


def check_document(kind, doc) -> list[str]:
    """[] when valid; the same verdict as kdic_s8_outputs.schema.json (A0's test). `kind`: "noise-floor" or
    "kdic-noise-floor/1" (and so on; "vsg-study" is kdic-vsg-study/1 or /2, VERSIONS). Raises ValueError for an
    unknown kind."""
    _, wanted = _schemas(kind)
    out = [] if isinstance(doc, dict) and doc.get("schema") in wanted else [
        f"schema: the document is not a {' or '.join(wanted)} document"]
    return out + _errors(_contract(), doc, "")


# ------------------------------------------------------------------ files
def _strict(text: str, where) -> dict:
    def refuse(token):
        raise ValueError(f"{where}: {token} is not JSON (NaN and Infinity are refused)")
    return json.loads(text, parse_constant=refuse)


def dumps(doc) -> str:
    """The one serialisation of an S8 document: strict JSON, sorted keys, one-space indent."""
    return json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def load_document(folder, kind) -> dict:
    """The kdic-<kind>/1 document of an S8 output folder (its .json, or the npz's meta_json member), checked by
    `check_document` (a bare "vsg-study" reads kdic-vsg-study/1 or /2). Raises FileNotFoundError without the file,
    ValueError when the document breaks the contract."""
    name, wanted = _schemas(kind)
    label = " or ".join(wanted)
    path = Path(folder) / FILES[name]
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no {FILES[name]} in this folder (a {label} folder holds it)")
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            text = str(z["meta_json"][()])
    else:
        text = path.read_text(encoding="utf-8")
    doc = _strict(text, path)
    errors = check_document(kind, doc)
    if errors:
        raise ValueError(f"{path} breaks {label}: " + "; ".join(errors))
    return doc


def new_folder(folder) -> Path:
    """Create an output folder; an existing non-empty folder is refused (an output folder is never rewritten)."""
    folder = Path(folder)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise FileExistsError(f"{folder} exists and is not empty; fix: give a new folder (an S8 output folder is "
                              "never rewritten)")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_manifest(folder: Path) -> Path:
    """manifest.json, written last: the sha256 of every other file of the folder."""
    files = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(folder.rglob("*")) if p.is_file() and p.name != MANIFEST}
    path = folder / MANIFEST
    path.write_text(json.dumps({"files": files}, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return path


def write_document(folder, kind, doc) -> Path:
    """Check `doc` against kdic-<kind>/1 (or the version `kind` names), write it into a new folder, then
    manifest.json."""
    name, wanted = _schemas(kind)
    errors = check_document(kind, doc)
    if errors:
        raise ValueError(f"refusing to write a document that breaks {' or '.join(wanted)}: " + "; ".join(errors))
    folder = new_folder(folder)
    path = folder / FILES[name]
    path.write_text(dumps(doc), encoding="utf-8", newline="\n")
    write_manifest(folder)
    return path


# ------------------------------------------------------------------ the noise floor
def _floor_doc(floor) -> dict:
    return {"components": [{"component": c.component, "spatial_sigma": c.spatial_sigma,
                            "temporal_sigma": c.temporal_sigma, "pooled_sigma": c.pooled_sigma}
                           for c in floor.components],
            "rigour": floor.rigour, "image_sha256": list(floor.image_sha256), "settings_id": floor.settings_id,
            "displacement_floor_key": floor.displacement_floor_key, "spacing": floor.spacing, "qoi": floor.qoi,
            "statistic": floor.statistic}


def floor_document(report) -> dict:
    """The kdic-noise-floor/1 document of a FloorReport."""
    from kdic.release import release_identity  # noqa: PLC0415
    floor, target = report.floor, getattr(report, "target", None)
    return {"schema": "kdic-noise-floor/1", "release": release_identity(), "measured": floor is not None,
            "floor": None if floor is None else _floor_doc(floor),
            "floor_id": None if floor is None else floor.floor_id, "n_floor_frames": report.n_floor_frames,
            "labels": list(report.labels), "images": list(report.images),
            "target": None if target is None else {"value": target.value, "k": target.k, "group": target.group,
                                                   "why": target.why, "verdict": target.verdict(floor)},
            "r22": _r22_doc(getattr(report, "r22", None))}


def _r22_doc(block):
    """floor.json's `r22` (KR-082; T7-21 B4j): `floors.r22_block` as plain JSON values, or None."""
    return None if block is None else json.loads(json.dumps(dict(block), allow_nan=False))


def save_floor(report, folder):
    """Write a FloorReport as a kdic-noise-floor/1 folder; returns the folder's floor.json path."""
    return write_document(folder, "noise-floor", floor_document(report))


def _num(value):
    return None if value is None else (float(value) if not isinstance(value, int) or isinstance(value, bool)
                                       else value)


def load_floor(folder):
    """The FloorReport of a kdic-noise-floor/1 folder; refuses a floor whose floor_id is not its digest."""
    from kdic.metrology.floors import FloorReport  # noqa: PLC0415  (floors imports nothing from here)
    from kdic.metrology.records import ComponentFloor, NoiseFloor  # noqa: PLC0415
    doc = load_document(folder, "noise-floor")
    floor = None
    if doc["floor"] is not None:
        f = doc["floor"]
        comps = tuple(ComponentFloor(c["component"], float(c["spatial_sigma"]), _num(c["temporal_sigma"]),
                                     float(c["pooled_sigma"])) for c in f["components"])
        floor = NoiseFloor(components=comps, rigour=f["rigour"], image_sha256=tuple(f["image_sha256"]),
                           settings_id=f["settings_id"], displacement_floor_key=f["displacement_floor_key"],
                           spacing=f["spacing"], qoi=f["qoi"], statistic=f["statistic"])
        if floor.floor_id != doc["floor_id"]:
            raise ValueError(f"{folder}: floor_id {doc['floor_id']} is not the digest of the floor it holds "
                             f"({floor.floor_id}); the floor was edited after it was saved")
    t = doc["target"]
    target = None if t is None else FloorTarget(_num(t["value"]), _num(t["k"]), t["group"], t["why"])
    return FloorReport(floor, doc["n_floor_frames"], tuple(doc["labels"]), tuple(doc["images"]), target, doc["r22"])
