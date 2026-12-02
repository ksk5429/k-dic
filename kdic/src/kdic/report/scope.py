"""The per-run scope guard against the verified envelope of scope.json (KR-225; D-81g, D-81h, D-83a, D-87b, D-87c;
plan S9 part R, R1).

Provenance: written by S9 part R from plans/S8_S9_TRACKS.md (section 2 rules 5 and 8, section 3 R1) and part H's
contract validation/contracts/scope.schema.json (kdic-scope/2, H0); no third-party code, nothing read from the
harness (rule 9). The I0 agent wrote the signatures.

The guard places a run in a cell by its categorical key, read from the run itself by the value rules of the
contract's `cell_key` description (H1, eba73bb8; lead ruling 51 1.13 (a)), the rules part H's envelope writer
applies: family and solver (`shape_function`), the interpolant degree as text ("5"), the reference mode, the QOI
quantities, the strain method (`qoi.strain_method.kind`, then " order <n>" when its order is not null: "CD", "WG",
"PLS order 1"; null when `qoi.strain_method` is null) and `qoi.measure`, the image type, the sorted distinct
image-operation names (each `image_filtering` op by its kind, an op of kind "preprocess" by its params entry "name";
the `preprocess` argument adds names as given), and the reference's contrast and pattern classes from the run's
recorded `pattern` (the provenance `inputs.pattern` block, R5: `image_type`, S5's `contrast_flag`, `periodic`,
`one_dimensional`). Numeric ranges: `subset.size`, `points.spacing`, `qoi.window_points` (may be null) and
`solver.max_iter`. Every other leaf of the settings dict except `roi`, `scale` and `provenance_of_choice` (Q12) must
equal a value the cell's PASS rows ran; `image_filtering` is such a leaf, with its parameters (cell_key (G3)). A
single-value axis whose path is one of these dimension paths (today `interpolant.degree`) is a documented limit only
and is never compared: its cell judges it (lead ruling 58 1.36 (a)). Reasons are sorted, so the text is
deterministic. A record without an envelope, a missing pattern record or an unreadable axis gives "outside" (the safe
side, rule 5).

Unit SCOPE-GUARD (written from its brief, section 6): before the run's settings are read, three checks each give ONE
reason alone, never sorted among others: a NON-RECORD run (`record_class`, the record block of provenance.json), a
run of the robust profile (`profile`, resolved as `kdic.robust.profile.resolve` resolves it; the author's sentence of
16 Nov 2026 with the record's own id), and a run made by another code identity or recording none (`run_identity`).
Rule R-KACC, applied only when the caller gives `applied_acceptance` (the value of "acceptance" in the meta of the
run's K-DIC result file; None: the result file records none): the run used K-DIC's default size-aware acceptance rule
when (1) its settings echo states the acceptance origin "default" (`provenance_of_choice` holds the pair
["acceptance", "default"]) and its `acceptance.rule` is "noise_referenced", and (2) where the result file records an
acceptance, every rule it records has the state of a default rule (kdic.core.default_state; its own state for one
rule, the state of every entry of its `per_frame` list). Such a run's leaves acceptance.k_acc, acceptance.k_acc_ungated and
acceptance.noise_share_gate (whichever are present) are compared as ONE leaf acceptance.k_acc = DEFAULT_RULE_TOKEN,
the leaf the harness writes into a default-rule cell; every other leaf, and every other run (origin "user", "advisor"
or not stated, the zncc rule, any recorded state "fallback", "settings", "mutant" or a state unknown here), is
compared by value as before. A caller that cannot read a result file that should exist passes a value that fails (2).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from kdic.core import default_state

INSIDE = "inside verified scope"
OUTSIDE = "outside verified scope"
NO_ENVELOPE = "this record states no settings envelope"
NO_SCOPE = "this record has no scope.json"
NO_PATTERN = "no pattern class recorded"
NO_IMAGE_TYPE = "no image type recorded"
PERIODIC_CLASS, NEITHER_CLASS = "periodic or one-dimensional", "neither"
CATEGORICAL = ("family", "solver", "interpolant", "reference_mode", "qoi", "strain_method", "measure", "image_type",
               "image_operations", "contrast_class", "pattern_class")
RANGES = ("subset_size", "step", "strain_window", "max_iter")
_UNITS = {"subset_size": " px", "step": " px", "strain_window": " data points", "max_iter": ""}
# settings paths read as dimensions or ranges, as cell_key (G3) lists them; every other leaf is a non-dimension field
# (Q12), image_filtering included (the operations with their parameters; its op names are also the image_operations key)
DIMENSION_PATHS = ("shape_function.family", "shape_function.solver", "interpolant.degree", "reference.mode",
                   "qoi.quantities", "qoi.strain_method", "qoi.measure", "subset.size", "points.spacing",
                   "qoi.window_points", "solver.max_iter")
NOT_IN_SETTINGS_ID = ("roi", "scale", "provenance_of_choice")    # settings.py _NOT_IN_ID
# unit SCOPE-GUARD's texts (brief section 6)
PROFILE_REASON = ("this run used the robust profile. {kvr_id} verified the strict profile; the robust profile is "
                  "checked by the bad-image benchmark. For a verified result, use the strict profile.")
RUN_IDENTITY_REASON = "this run was made by another build (code identity {run} against {record}'s {verified})"
NO_RUN_IDENTITY_REASON = "this run records no code identity"
NON_RECORD_REASON = "this run is NON-RECORD ({reasons}), and a NON-RECORD run is never verified"
UNREADABLE_REASON = "this run folder could not be read ({what})"
# rule R-KACC: the one leaf of a default-rule run (the state of a default rule is kdic.core.default_state's)
DEFAULT_RULE_TOKEN = "default (size-aware rule of this build)"
_KACC_LEAVES = ("acceptance.k_acc", "acceptance.k_acc_ungated", "acceptance.noise_share_gate")
class _NotGiven:
    """A keyword the caller did not give (None stays a value). One fixed printed form, so run_scope's signature reads
    the same in every process (a bare object() printed its memory address)."""
    __slots__ = ()

    def __repr__(self) -> str:
        return "NOT_GIVEN"


_NOT_GIVEN = _NotGiven()


@dataclass(frozen=True)
class ScopeState:
    state: str              # "none", "mismatch", "inside" or "outside"
    text: str
    reasons: tuple[str, ...]
    kvr_id: str | None
    limitations: tuple[str, ...]


def _settings_dict(settings) -> dict:
    if hasattr(settings, "to_dict"):
        return settings.to_dict()
    if isinstance(settings, Mapping) and "settings" in settings and "schema" in settings:
        return dict(settings["settings"])
    if isinstance(settings, Mapping):
        return dict(settings)
    raise TypeError(f"settings must be AnalysisSettings, its dict or its document, got {type(settings).__name__}")


def _value_text(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True)


def _get(d: Mapping, path: str):
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            raise KeyError(path)
        cur = cur[part]
    return cur


def _operations(s: dict, preprocess) -> list[str]:
    ops = set()
    for op in s.get("image_filtering") or ():
        ops.add(str(dict(op.get("params") or ()).get("name")) if op["kind"] == "preprocess" else op["kind"])
    for op in preprocess or ():
        ops.add(op if isinstance(op, str) else str(getattr(op, "name", None) or getattr(op, "kind")))
    return sorted(ops)


def _strain_method(q: dict) -> str | None:
    m = q.get("strain_method")
    if m is None:
        return None
    return m["kind"] if m.get("order") is None else f"{m['kind']} order {m['order']}"


def run_key(s: dict, *, preprocess=None, pattern=None) -> tuple[dict, dict, tuple[str, ...]]:
    """(categorical key, numeric values, reasons) of a run; reasons name what cannot be read (the safe side)."""
    q = s["qoi"]
    key = {"family": s["shape_function"]["family"], "solver": s["shape_function"]["solver"],
           "interpolant": str(s["interpolant"]["degree"]), "reference_mode": s["reference"]["mode"],
           "qoi": q["quantities"], "strain_method": _strain_method(q), "measure": q.get("measure"),
           "image_operations": _operations(s, preprocess)}
    reasons = []
    if pattern is None:
        reasons.append(NO_PATTERN)
    else:
        if pattern.get("image_type"):
            key["image_type"] = pattern["image_type"]
        else:
            reasons.append(NO_IMAGE_TYPE)
        if pattern.get("contrast_flag") is None or pattern.get("periodic") is None \
                or pattern.get("one_dimensional") is None:
            reasons.append(NO_PATTERN)
        else:
            key["contrast_class"] = pattern["contrast_flag"]
            key["pattern_class"] = PERIODIC_CLASS if pattern["periodic"] or pattern["one_dimensional"] \
                else NEITHER_CLASS
    points = s["points"]
    numbers = {"subset_size": s["subset"]["size"], "step": None if points["kind"] == "points" else points["spacing"],
               "strain_window": q.get("window_points"), "max_iter": s["solver"]["max_iter"]}
    if numbers["step"] is None:
        reasons.append("step: an explicit point list has no step")
    return key, numbers, tuple(sorted(set(reasons)))


def _leaves(d: Mapping, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, Mapping):
            out.update(_leaves(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def non_dimension_fields(s: dict) -> dict:
    """Q12 (D-87c): every leaf of the settings_id payload that is not read as a scope dimension."""
    kept = {k: v for k, v in s.items() if k not in NOT_IN_SETTINGS_ID}
    return {p: v for p, v in _leaves(kept).items()
            if not any(p == d or p.startswith(d + ".") for d in DIMENSION_PATHS)}


def _cell_id(key: dict) -> str:
    def text(name):
        v = key.get(name)
        if name == "image_operations":
            return "+".join(v) if v else "none"
        return "-" if v is None else str(v)
    return "/".join(text(n) for n in CATEGORICAL)


def _dimension_reasons(key: dict, cells: Sequence[Mapping]) -> list[str]:
    """One reason per dimension whose run value no cell has; else the combination (or nothing)."""
    reasons = []
    for name in CATEGORICAL:
        if name not in key:
            continue
        seen = [c["key"][name] for c in cells]
        if name == "image_operations":
            verified = {op for ops in seen for op in ops}
            reasons += [f"image operation {op} is not verified" for op in key[name] if op not in verified]
            if not key[name] and [] not in seen:
                reasons.append("image operations: none is not in the verified envelope")
        elif key[name] not in seen:
            reasons.append(f"{name} = {'-' if key[name] is None else key[name]} is not in the verified envelope")
    if not reasons:
        reasons.append(f"no verified cell holds this combination ({_cell_id(key)})")
    return reasons


def _not_verified_text(cell: Mapping) -> str:
    """Why the cell is not verified: its reasons' texts as scope.json holds them, sorted without regard to case
    (D-207b)."""
    texts = sorted({r["text"] for r in cell["reasons"]}, key=lambda t: (t.casefold(), t))
    return f"{cell['cell_id']} is not verified: {'; '.join(texts) or 'no reason named'}"


def _range_reasons(numbers: dict, cell: Mapping) -> list[str]:
    reasons, rng = [], cell["ranges"]
    for name in RANGES:
        v = numbers[name]
        if v is None:
            continue
        r = rng.get(name)
        if r is None:
            reasons.append(f"{name} = {v}{_UNITS[name]}: cell {cell['cell_id']} verified no {name.replace('_', ' ')}")
        elif not r["min"] <= v <= r["max"]:
            reasons.append(f"{name} = {v}{_UNITS[name]} is outside the verified range {r['min']}-{r['max']} of cell "
                           f"{cell['cell_id']}")
    return reasons


def _states_default(s: dict) -> bool:
    """R-KACC (1): the echo states the acceptance origin "default" and its rule is "noise_referenced"."""
    acc, origins = s.get("acceptance"), s.get("provenance_of_choice")
    return (isinstance(acc, Mapping) and acc.get("rule") == "noise_referenced" and isinstance(origins, (list, tuple))
            and any(isinstance(p, (list, tuple)) and list(p) == ["acceptance", "default"] for p in origins))


def _applied_default(applied) -> bool:
    """R-KACC (2): None (no acceptance recorded), or every recorded rule in the state of a default rule
    (kdic.core.default_state; an empty per_frame list records none and fails, the safe side)."""
    if applied is None:
        return True
    if not isinstance(applied, Mapping):
        return False
    rules = applied["per_frame"] if "per_frame" in applied else [applied]
    return isinstance(rules, list) and bool(rules) and all(
        isinstance(r, Mapping) and default_state.is_default(r.get("state")) for r in rules)


def _compared_fields(s: dict, applied) -> dict:
    """The run's non-dimension leaves as compared: R-KACC's one token leaf for a default-rule run, else by value."""
    fields = non_dimension_fields(s)
    if applied is _NOT_GIVEN or not (_states_default(s) and _applied_default(applied)):
        return fields
    kept = {p: v for p, v in fields.items() if p not in _KACC_LEAVES}
    return {**kept, "acceptance.k_acc": DEFAULT_RULE_TOKEN} if len(kept) < len(fields) else fields


def _field_reasons(s: dict, cell: Mapping, applied=_NOT_GIVEN) -> list[str]:
    values = cell["non_dimension_values"]
    return [f"{path} = {json.dumps(v, sort_keys=True)} was not verified"
            for path, v in _compared_fields(s, applied).items() if v not in values.get(path, ())]


def _axis_reasons(s: dict, axes: Sequence[Mapping]) -> list[str]:
    reasons = []
    for a in axes:
        if a["axis"] in DIMENSION_PATHS:                # a cell-dimension axis: its cell judges it (ruling 58 1.36 (a))
            continue
        try:
            v = _get(s, a["axis"])
        except KeyError:
            reasons.append(f"single-value axis {a['axis']} ({a['requirement']}) cannot be read from the run settings")
            continue
        if _value_text(v) != a["value"]:
            reasons.append(f"{a['axis']} = {_value_text(v)} was not verified (single-value axis of "
                           f"{a['requirement']}: {a['value']})")
    return reasons


def _outside(reasons, kvr_id) -> ScopeState:
    rs = tuple(sorted(set(reasons)))
    return ScopeState("outside", f"{OUTSIDE}: " + "; ".join(rs), rs, kvr_id, ())


def _alone(reason: str, kvr_id) -> ScopeState:
    return ScopeState("outside", f"{OUTSIDE}: {reason}", (reason,), kvr_id, ())


def _non_record(block) -> str | None:
    """None for a record block of class "RECORD"; else its reasons joined, or "no record class"."""
    if isinstance(block, Mapping) and block.get("class") == "RECORD":
        return None
    reasons = block.get("reasons") if isinstance(block, Mapping) else None
    return "; ".join(str(r) for r in reasons) if isinstance(reasons, (list, tuple)) and reasons else "no record class"


def _run_reason(record: Mapping, robust: bool, run_identity, record_class) -> str | None:
    """The one reason a run is outside before its settings are read (module docstring), or None."""
    why = None if record_class is _NOT_GIVEN else _non_record(record_class)
    if why is not None:
        return NON_RECORD_REASON.format(reasons=why)
    if robust:
        return PROFILE_REASON.format(kvr_id=record["kvr_id"])
    if run_identity is _NOT_GIVEN:
        return None
    if run_identity is None or run_identity == "":
        return NO_RUN_IDENTITY_REASON
    if run_identity != record["code_identity"]:
        return RUN_IDENTITY_REASON.format(run=str(run_identity)[:12], record=record["kvr_id"],
                                          verified=record["code_identity"][:12])
    return None


def run_scope(settings_effective, *, record=None, scope=None, preprocess=None, pattern=None, profile=None,
              applied_acceptance=_NOT_GIVEN, run_identity=_NOT_GIVEN, record_class=_NOT_GIVEN) -> ScopeState:
    """`pattern`: the run's contrast and periodicity class (D-83a; Q11's one-dimensional reading, D-87b).
    `profile`: the analysis profile ("strict" or "robust"; None: the library default). `applied_acceptance`,
    `run_identity` (the run's code identity) and `record_class` (its record block): compared only when given
    (module docstring)."""
    from kdic.robust.profile import ROBUST, resolve  # noqa: PLC0415
    from kdic.verification import DEV_BUILD, IDENTITY_MISMATCH, record_state  # noqa: PLC0415
    robust = resolve(profile) == ROBUST                  # an unknown name: ValueError
    state = record_state(record)
    if state == "none":
        return ScopeState("none", DEV_BUILD, (), None, ())
    kvr_id = record["kvr_id"]
    if state == "mismatch":
        return ScopeState("mismatch", IDENTITY_MISMATCH, (), kvr_id, ())
    early = _run_reason(record, robust, run_identity, record_class)
    if early is not None:
        return _alone(early, kvr_id)
    if scope is None:
        return _outside([NO_SCOPE], kvr_id)
    if scope.get("schema") != "kdic-scope/2":
        return _outside([NO_ENVELOPE], kvr_id)
    s = _settings_dict(settings_effective)
    key, numbers, reasons = run_key(s, preprocess=preprocess, pattern=pattern)
    if reasons:
        return _outside(reasons, kvr_id)
    cells = scope["cells"]
    cell = next((c for c in cells if c["key"] == key), None)
    if cell is None:
        return _outside(_dimension_reasons(key, cells), kvr_id)
    if cell["state"] != "verified":
        return _outside([_not_verified_text(cell)], kvr_id)
    reasons = (_range_reasons(numbers, cell) + _field_reasons(s, cell, applied_acceptance)
               + _axis_reasons(s, scope["single_value_axes"]))
    if reasons:
        return _outside(reasons, kvr_id)
    lims = limitations(cell)
    text = f"{INSIDE} ({kvr_id})" + (f"; open limitations: {'; '.join(lims)}" if lims else "")
    return ScopeState("inside", text, (), kvr_id, lims)


def _limitation_text(lim: Mapping) -> str:
    return f"row {lim['register_row']} ({lim['requirement']}): {lim['text']}"


def limitations(scope) -> tuple[str, ...]:
    """D-83a's named limitations; every output that states the scope takes them from here.

    `scope` is a kdic-scope/2 document (every cell's limitations, each once), one of its cells, or a ScopeState;
    None and a document without an envelope have none. Ordered by register row, then text."""
    if scope is None:
        return ()
    if isinstance(scope, ScopeState):
        return scope.limitations
    if "cell_id" in scope:
        lims = scope["limitations"]
    elif scope.get("schema") == "kdic-scope/2":
        lims = [lim for c in scope["cells"] for lim in c["limitations"]]
    else:
        return ()
    unique = {(lim["register_row"], _limitation_text(lim)) for lim in lims}
    return tuple(text for _, text in sorted(unique))
