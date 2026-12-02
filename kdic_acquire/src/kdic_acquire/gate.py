"""The settings gate: the plan against the camera's read-back, row by row, before every image (FR-013, D-47a
"refuse to shoot otherwise"); the operator's checklist for what the cable cannot read (FR-014). Every block setting
is planned (FR-011). The gate is never overridden (FR-013, FR-021): only a failed block acceptance check (P10) may
be, and P10 is not in this build, so a plan that lists any override is refused at start (``refuse_overrides``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .devices import ChecklistItem, Reading
from .plan import CameraSettings
from .refusal import refuse

RULE_OF = {"quality": "R-QUAL", "raw_type": "R-QUAL", "aspect": "R-ASPECT", "iso": "R-ISO"}
OVERRIDABLE_IN_THIS_BUILD: frozenset[str] = frozenset()  # FR-021: P10 only, and P10 is not built yet
_REL_EQ = 1e-6  # numbers read back as floats (an exposure of 1/20 s) compare equal to this relative precision


@dataclass(frozen=True)
class GateRow:
    setting: str
    plan: Any
    camera: Any
    source: str | None
    tag: str | None
    status: str  # ok | mismatch | not_readable | not_planned
    rule_id: str

    def to_dict(self) -> dict:
        return {"setting": self.setting, "plan": self.plan, "camera": self.camera, "source": self.source,
                "tag": self.tag, "status": self.status, "rule_id": self.rule_id}


@dataclass(frozen=True)
class GateVerdict:
    rows: tuple[GateRow, ...]

    def to_dict(self) -> dict:
        return {"verdict": "ok", "rows": [r.to_dict() for r in self.rows]}


def refuse_overrides(overrides: Iterable[str]) -> None:
    """FR-021: only a failed P10 check may be overridden; the settings gate, the per-file check, the live-view
    exclusion and the Training/lab separation never. P10 is not in this build, so every listed override is refused."""
    listed = tuple(overrides)
    bad = [o for o in listed if o not in OVERRIDABLE_IN_THIS_BUILD]
    if bad:
        raise refuse("R-OVERRIDE", f"the plan lists the override(s) {', '.join(bad)}; nothing can be overridden in "
                                   "this build (only a failed block acceptance check P10 may be, and P10 is not "
                                   "built yet)", {"overrides": list(listed)})


def _same(plan: Any, camera: Any) -> bool:
    if isinstance(plan, (int, float)) and isinstance(camera, (int, float)) and not isinstance(camera, bool):
        return abs(float(plan) - float(camera)) <= _REL_EQ * max(abs(float(plan)), abs(float(camera)), 1e-300)
    return str(plan).strip().lower() == str(camera).strip().lower()


def compare(settings: CameraSettings, readback: dict[str, Reading]) -> tuple[GateRow, ...]:
    rows = []
    for name, planned in settings.planned().items():
        rule = RULE_OF.get(name, "R-PLAN")
        got = readback.get(name)
        cam = got.value if got is not None else None
        src = got.source if got is not None else None
        tag = got.tag if got is not None else None
        if planned is None:
            status = "not_planned"
        elif got is None:
            status = "not_readable"
        else:
            status = "ok" if _same(planned, got.value) else "mismatch"
        rows.append(GateRow(name, planned, cam, src, tag, status, rule))
    return tuple(rows)


def require(rows: Iterable[GateRow], checklist: Iterable[ChecklistItem], *,
            confirmed: Iterable[str]) -> GateVerdict:
    """Pass, or raise the first refusal: the checklist, then the plan's open settings, then the rows."""
    rows = tuple(rows)
    items = {c.item_id: c for c in checklist}
    confirmed = set(confirmed)
    open_items = [c for c in items.values() if c.item_id not in confirmed]
    if open_items:
        listing = "; ".join(f"{c.text} ({c.menu_path})" for c in open_items)
        raise refuse("R-CHECKLIST", f"not ticked yet: {listing}",
                     {"items": [c.to_dict() for c in open_items]})
    unplanned = [r for r in rows if r.status == "not_planned"]
    if unplanned:
        names = ", ".join(r.setting for r in unplanned)
        raise refuse("R-PLAN", f"the plan leaves {names} open; enter the block's planned value of every setting "
                               "(FR-011)", {"rows": [r.to_dict() for r in unplanned]})
    for r in rows:
        if r.status == "mismatch" or (r.status == "not_readable" and r.setting not in items):
            bad = [q for q in rows if q.rule_id == r.rule_id and (q.status == "mismatch" or (
                q.status == "not_readable" and q.setting not in items))]
            parts = []
            for q in bad:
                if q.status == "mismatch":
                    parts.append(f"{q.setting}: plan {q.plan}, camera {q.camera}" + (f" ({q.tag})" if q.tag else ""))
                else:
                    parts.append(f"the camera did not report {q.setting} (planned {q.plan})")
            raise refuse(r.rule_id, "; ".join(parts), {"rows": [q.to_dict() for q in bad]})
    return GateVerdict(rows)
