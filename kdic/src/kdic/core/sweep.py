"""Settings sweeps: the members of a grid and the pair parts they share (plan S7b track R1; KR-131; rule 6).

Provenance: written by the S7b track R1 builder from plans/S7B_TRACKS.md sections 1-3 (public API, the stubs of
section 2, rule 6, track R1), KDIC_REQUIREMENTS.md KR-131 and lead ruling 27 (a) (specification level); no
third-party code. The stub interface was the I0 agent's.

Rule 6: `SweepCache` implements I0's `core.frame_context.PairParts` for the kinds "image_pair", "noise_tables" and
"guide"; each key is `cache_key(kind, inputs)` over every argument of the cached computation, which the engine passes
as `inputs` (`core.pairsolve.build_pair`, `core.frame_loop`); a member never reads an entry made under another key,
and `SweepCache.shared` lists, per member, the members it shared each kind with. Each member runs through
`commands._analyse_run.run(..., context=FrameContext(parts=cache, ...))` (`commands.sweep`).

The grid maps a settings path to its values. A path is a dotted path into `AnalysisSettings.to_dict()` (any field of
rows A2-A9 and the K-DIC rows, for example "subset.size", "acceptance.k_acc", "reference"), or one of `ALIASES`:
"subset" (the size), "step" (the spacing of the base's lattice, line or band), "shape_function" (a whole
`ShapeFunction`, family and solver, or a family name; lead ruling 105 (c)(5)), "degree",
"tap_rule", "k_acc", "reference" (a mode name or a `Reference`), "strain" (a method name of `k-dic analyse
--strain-method`, on the base's strain measure, with the base's window for PLS and none for the other methods) and
"strain_window"; plus "preprocess", PREP's `PreprocessConfig`
values (`commands.sweep` applies them through PREP's `preprocess_series` and `preprocess_settings`). The members are
the grid's product, the first axis outermost; a value is set as `analyse` would get it, so the settings refuse what
they refuse, in their own words. A swept field's origin is "user" (`AnalysisSettings.provenance_of_choice`, outside
the settings_id): the value was chosen in the grid, so an acceptance-threshold sweep applies each k_acc it names.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, TypeVar

import numpy as np

from kdic.core.frame_context import KINDS, PairParts
from kdic.settings import GPGRuleWarning, QOIProcessing, Reference, ShapeFunction, StrainMethod, band, lattice, line

if TYPE_CHECKING:
    from kdic.settings import AnalysisSettings

T = TypeVar("T")
STATE = "built"
STUBS: tuple[str, ...] = ()
KEY_SCHEMA = "kdic-sweep-cache-key/1"
PREPROCESS = "preprocess"

# KR-131's axes (:1210) and the grid paths that sweep each (W6; D-81e)
KR131_AXES = {
    "subset size": ("subset.size", "subset"), "step": ("step",),
    "shape function": ("shape_function.family", "shape_function"),
    "interpolant": ("interpolant.degree", "interpolant.tap_rule", "degree", "tap_rule"),
    "image pre-filter": (PREPROCESS,), "subset weighting": ("subset.weighting",),
    "strain method and window": ("strain", "strain_window", "qoi.strain_method", "qoi.window_points"),
    "post-filter": ("qoi.postfilter",), "reference strategy": ("reference", "reference.mode"),
    "acceptance threshold": ("acceptance.k_acc", "k_acc"),
}
ALIASES = {"subset": "subset.size", "shape_function": "shape_function.family", "degree": "interpolant.degree",
           "tap_rule": "interpolant.tap_rule", "k_acc": "acceptance.k_acc", "strain_window": "qoi.window_points"}
# The axes on which K-DIC 1.0 offers one value (D-81e), for scope.json (W6), and the restricted ones
SINGLE_VALUE_AXES = {"subset.weighting": ("uniform",), "qoi.postfilter": ("none",)}
_REQUIREMENTS = {"subset.weighting": "KR-208 (Should (v1.0)): Gaussian and Epanechnikov weightings at S10.6",
                 "qoi.postfilter": "KR-209 (Should (v1.0)): strain post-filters at S12"}
RESTRICTED_AXES = ({"path": "interpolant.degree", "values": [3, 5],
                    "requirement": "KR-032 (Could (v1.0)): degrees 7 and 9 at S10.6"},)


def scope_document() -> dict:
    """The single-value and restricted axes of this build with their 1.0 values (sweep.json; scope.json, W6)."""
    return {"single_value_axes": [{"path": p, "values": list(v), "requirement": _REQUIREMENTS[p]}
                                  for p, v in SINGLE_VALUE_AXES.items()],
            "restricted_axes": [dict(a) for a in RESTRICTED_AXES]}


# ------------------------------------------------------------------ rule 6: keys and the cache
def _token(value: Any, where: str) -> Any:
    """A JSON form of `value` that changes whenever any part of it changes: arrays by dtype, shape and the sha256 of
    their C-order bytes; floats by `float.hex` (exact, NaN and -0.0 included); dataclasses field by field."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, np.bool_):
        return {"int": int(value)}
    if isinstance(value, (float, np.floating)):
        return {"float": float(value).hex()}
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        a = np.ascontiguousarray(value)
        return {"ndarray": [a.dtype.str, list(a.shape), hashlib.sha256(a.tobytes(order="C")).hexdigest()]}
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise TypeError(f"cache key: {where} has a non-text key; every argument is named")
        return {"mapping": {k: _token(v, f"{where}.{k}") for k, v in value.items()}}
    if isinstance(value, (list, tuple)):
        return {"sequence": [_token(v, f"{where}[{i}]") for i, v in enumerate(value)]}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        name = f"{type(value).__module__}.{type(value).__qualname__}"
        return {"dataclass": name, "fields": {f.name: _token(getattr(value, f.name), f"{where}.{f.name}")
                                              for f in dataclasses.fields(value)}}
    raise TypeError(f"cache key: {where} is a {type(value).__name__}, which the key cannot hash; every argument of "
                    "the cached call enters the key, none is dropped (plan S7b rule 6)")


def cache_key(kind: str, inputs: Mapping[str, Any]) -> str:
    """sha256 over every argument of the cached call of `kind` (rule 6), nothing chosen: the kind and each entry of
    `inputs`, arrays by the bytes actually passed. Raises TypeError for an argument it cannot hash."""
    if kind not in KINDS:
        raise ValueError(f"unknown pair part {kind!r}; parts: {KINDS}")
    payload = {"schema": KEY_SCHEMA, "kind": kind, "inputs": _token(dict(inputs), kind)}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


class SweepCache(PairParts):
    """The pair-part cache of one sweep (a `PairParts`), with its per-member sharing log. `begin(member)` names the
    member whose run the next `get` calls serve."""

    def __init__(self) -> None:
        self._entries: dict[str, Any] = {}
        self._users: dict[str, list[int]] = {}
        self._kind: dict[str, str] = {}
        self._member: int | None = None

    def begin(self, member: int) -> None:
        """The member (its grid index) whose run uses the cache from now on."""
        self._member = int(member)

    def get(self, kind: str, inputs: Mapping[str, Any], make: Callable[[], T]) -> T:
        """The cached part of `kind` for `inputs`, made once per key."""
        key = cache_key(kind, inputs)
        if key not in self._entries:
            self._entries[key] = make()
            self._kind[key] = kind
            self._users[key] = []
        users = self._users[key]
        if self._member is not None and self._member not in users:
            users.append(self._member)
        return self._entries[key]

    def shared(self, member: int, served: Mapping[int, tuple[int, ...]] | None = None) -> dict[str, tuple[int, ...]]:
        """Per kind, the other members that used an entry `member` used (sorted). served: per run member, the members
        its run serves (members that differ only in row A9 share one displacement run); None: each run serves its own
        member."""
        out: dict[str, set[int]] = {k: set() for k in KINDS}
        for key, users in self._users.items():
            if member in users:
                out[self._kind[key]].update(m for u in users for m in (served or {}).get(u, (u,)))
        return {k: tuple(sorted(v - {member})) for k, v in out.items()}

    def made(self, kind: str) -> int:
        """How many entries of `kind` were made."""
        return sum(1 for k in self._kind.values() if k == kind)


# ------------------------------------------------------------------ members of a grid
@dataclass(frozen=True)
class SweepPoint:
    """One grid point: its settings (the grid's values set on the base), its preprocessing configuration (PREP's
    PreprocessConfig, or None: no "preprocess" axis) and its strain specification (the member's row A9 when it names
    a strain, else None)."""

    settings: Any
    preprocess: Any = None
    strain: Any = None


def _plain(value: Any) -> Any:
    """A settings value as `AnalysisSettings.to_dict` holds it (dataclasses and tuples to JSON)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return json.loads(json.dumps(dataclasses.asdict(value)))
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def _set_path(d: dict, path: str, value: Any) -> None:
    *head, last = path.split(".")
    node = d
    for i, name in enumerate(head):
        if not isinstance(node, dict) or not isinstance(node.get(name), dict):
            raise KeyError(".".join(head[:i + 1]))
        node = node[name]
    if not isinstance(node, dict) or last not in node:
        raise KeyError(path)
    node[last] = _plain(value)


def _step(points, value):
    if points.kind == "lattice":
        return lattice(value)
    if points.kind == "line":
        return line(points.row, value)
    if points.kind == "band":
        return band(points.row, points.m, value)
    raise ValueError("an explicit point list has no step; fix: sweep the step on a lattice, line or band")


def _strain(qoi: QOIProcessing, value: str) -> QOIProcessing:
    from kdic.commands._analyse_options import STRAIN_METHODS  # noqa: PLC0415  (the analyse option's names)
    if value not in STRAIN_METHODS:
        raise ValueError(f"strain method {value!r} is not one of {', '.join(STRAIN_METHODS)} (k-dic analyse "
                         "--strain-method)")
    if not qoi.has_strain:
        raise ValueError("the strain axis keeps the base's strain measure, and the base settings ask for "
                         "displacement only; fix: give the base a strain QOI (--strain-method M --strain-measure "
                         "MEASURE)")
    kind, order = STRAIN_METHODS[value]
    window = qoi.window_points if kind == "PLS" else None        # a PLS window is the base's; the others take none
    return QOIProcessing(quantities=qoi.quantities, strain_method=StrainMethod(kind, order), measure=qoi.measure,
                         window_points=window)


_FIELD = {"step": "points", "strain": "qoi"}


def _field_of(path: str) -> str:
    """The `AnalysisSettings` field a grid path sets."""
    return _FIELD.get(path) or ALIASES.get(path, path).split(".")[0]


def _apply(settings: AnalysisSettings, path: str, value: Any) -> AnalysisSettings:
    """`settings` with the grid value set (the settings' own refusals propagate)."""
    from kdic.settings import AnalysisSettings  # noqa: PLC0415
    if path == "step":
        return dataclasses.replace(settings, points=_step(settings.points, value))
    if path == "strain":
        return dataclasses.replace(settings, qoi=_strain(settings.qoi, value))
    if path == "reference" and isinstance(value, str):
        value = Reference(value)
    target = ALIASES.get(path, path)
    if path == "shape_function" and not isinstance(value, str):
        if not isinstance(value, ShapeFunction):
            raise ValueError(f"sweep grid: shape_function={value!r} is refused: the shape_function axis takes a "
                             f"ShapeFunction or a family name, got a {type(value).__name__}; fix: give "
                             "ShapeFunction(family, solver=...) values or family names such as 'affine6'")
        target = "shape_function"                        # the whole value, family and solver (ruling 105 (c)(5))
    d = settings.to_dict()
    try:
        _set_path(d, target, value)
    except KeyError as exc:
        raise ValueError(f"sweep grid: {path!r} names no settings field ({exc.args[0]!r} is not in "
                         "AnalysisSettings.to_dict()); fix: give a dotted settings path or one of "
                         f"{', '.join(sorted({*ALIASES, 'step', 'strain', PREPROCESS}))}") from None
    return AnalysisSettings.from_dict(d)


def _member(settings: AnalysisSettings, axes, combo) -> SweepPoint:
    s, preprocess = settings, None
    origins = dict(settings.provenance_of_choice)
    for path, value in zip(axes, combo):
        if path == PREPROCESS:
            preprocess = value
            continue
        try:
            s = _apply(s, path, value)
        except (ValueError, TypeError) as exc:
            if str(exc).startswith("sweep grid:"):
                raise
            fix = "" if "fix:" in str(exc) else (f"; fix: give {path} a value the settings take (the cause names "
                                                 "them), as k-dic analyse would get it, or leave it out of the grid")
            raise ValueError(f"sweep grid: {path}={value!r} is refused: {exc}{fix}") from exc
        origins[_field_of(path)] = "user"
    s = dataclasses.replace(s, provenance_of_choice=tuple(sorted(origins.items())))
    return SweepPoint(s, preprocess, s.qoi if s.qoi.has_strain else None)


def sweep_members(settings: AnalysisSettings, grid: Mapping[str, Any]) -> tuple[SweepPoint, ...]:
    """The members of `grid` ({settings path: values}; the axis "preprocess" included), in grid order (the product,
    the first axis outermost). Raises ValueError naming the axis and value for a value the settings refuse, in the
    settings' words, and for an unknown path or an empty axis."""
    if not isinstance(grid, Mapping) or not grid:
        raise ValueError(f"sweep grid: give at least one axis, {{settings path: values}}, got {grid!r}; fix: name an "
                         "axis and its values, for example {'subset.size': (21, 31)}")
    axes, values = [], []
    for path, vals in grid.items():
        if not isinstance(path, str):
            raise ValueError(f"sweep grid: axis {path!r} is not a settings path; fix: name the axis by its dotted "
                             "settings path, a string such as 'subset.size'")
        if isinstance(vals, (str, bytes)) or not hasattr(vals, "__iter__"):
            raise ValueError(f"sweep grid: axis {path!r} needs a sequence of values, got {vals!r}; fix: give the axis "
                             f"a list or tuple of values, for example {{{path!r}: ({vals!r},)}}")
        vals = tuple(vals)
        if not vals:
            raise ValueError(f"sweep grid: axis {path!r} has no values; fix: give it at least one value, or leave "
                             "the axis out of the grid")
        axes.append(path)
        values.append(vals)
    with warnings.catch_warnings():               # the members' rule-of-thumb warnings are the runs' (KR-026)
        warnings.simplefilter("ignore", GPGRuleWarning)
        return tuple(_member(settings, axes, combo) for combo in itertools.product(*values))
