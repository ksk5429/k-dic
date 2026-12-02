"""Settings writes on the a7 II over PC Remote (author D-70a, spec 001 FR-013a).

Only the settings a plan names (``ptp.SETTINGS``: exposure mode, shutter, F-number, ISO, white balance, drive, focus
mode, quality, exposure compensation), only where the camera's own descriptor (0x9209) declares the property
settable, and only to a value the camera lists as allowed (its enumeration or range). Each write (0x9205) is read
back: 0x9209 is polled until it reports the written value in two consecutive reads (the settle rule), within
``READBACK_S``. A setting already at its planned value is not written. A write is never sent for a setting the camera
declares not settable, for a value it does not list, or for RAW File Type (no PTP property); those are recorded as
``declined``. A write the camera answers with an error is ``refused`` (one 0x9209 read then records what the body
holds); a read-back that never shows the value is ``differs``. A write cut short by an error (a lost device, the
guard) is ``interrupted``, "not read back": its row is kept in the writer's ``rows`` before the error goes on, so the
caller's record shows every write sent (review r2, W2).

``probe`` (the bring-up only): when the setting already holds its planned value, first write the neighbouring value
of the camera's own list, read it back, then write the planned value and read it back, so that the write is seen
to change the body. The planned value is always written last.
"""
from __future__ import annotations

from typing import Any

from .. import clock as ck
from ..refusal import Refusal
from . import ptp

READBACK_S, POLL_S = 3.0, 0.2
STATUSES = ("written", "unchanged", "declined", "refused", "differs", "interrupted")
NOT_READ_BACK = "not read back"


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-6 * max(abs(float(a)), abs(float(b)), 1e-300)
    return str(a).strip().lower() == str(b).strip().lower()


def target_raw(s: ptp.Setting, d: dict, planned: Any) -> tuple[int | None, str]:
    """The raw value for ``planned`` that the camera lists as allowed, or None and why not."""
    if s.encode is not None:
        try:
            raw = s.encode(planned)
        except (TypeError, ValueError, ArithmeticError) as exc:
            return None, f"the planned value {planned!r} cannot be encoded ({exc})"
        if ptp.is_allowed(d, raw):
            return raw, "encoded"
        if d.get("form_flag") != 2:
            return None, f"the camera does not list {planned} (raw {raw}) as allowed ({_allowed_text(s, d)})"
    found = [v for v in d.get("enum", ()) if ptp.is_allowed(d, v) and _same(ptp.in_words(s, v), planned)]
    if len(found) == 1:
        return found[0], "the camera's own list"
    if not found:
        return None, f"the camera does not list {planned} as allowed ({_allowed_text(s, d)})"
    return None, f"{planned} matches several of the camera's values ({found}); plan one of them by code"


def _allowed_text(s: ptp.Setting, d: dict) -> str:
    if d.get("form_flag") == 2:
        return "allowed: " + ", ".join(str(ptp.in_words(s, v)) for v in d.get("enum", ()))
    if d.get("form_flag") == 1:
        lo, hi, step = d["range"]
        return f"allowed: raw {lo} to {hi} in steps of {step}"
    return "the camera lists no allowed values"


def neighbour(d: dict, raw: int) -> int | None:
    """The next value of the camera's own list (the previous one at its end), for the bring-up's probe."""
    if d.get("form_flag") == 2:
        vals = [v for v in d.get("enum", ()) if ptp.is_allowed(d, v)]
        if raw in vals and len(vals) > 1:
            i = vals.index(raw)
            return vals[i + 1] if i + 1 < len(vals) else vals[i - 1]
        return None
    if d.get("form_flag") == 1:
        lo, hi, step = d["range"]
        for v in (raw + step, raw - step):
            if step > 0 and ptp.is_allowed(d, v):
                return v
    return None


def _interrupted(step: dict, exc: BaseException) -> str:
    """Why a write step did not end, in words: what was sent and seen before ``exc``."""
    err = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, Refusal) and step.get("response") is None:
        return f"not sent: {exc.rule_id}: {exc.cause}"
    if step.get("response") is None:
        return f"no answer to the write ({err}); whether the body took it is not known; {NOT_READ_BACK}"
    if step["response"] == f"0x{ptp.OK:04X}":
        return f"the camera accepted the write, then its read-back failed ({err}); {NOT_READ_BACK}"
    return f"the camera answered {step['response']} to the write, then {err}"


class Writer:
    """Writes one plan's settings on one opened camera (``A7iiCamera``) and records each outcome. ``rows`` (the
    caller's list, when given) receives each row as it is made, an interrupted write's row too (review r2, W2)."""

    def __init__(self, cam: Any, rows: list[dict] | None = None) -> None:
        self.cam = cam
        self.rows: list[dict] = [] if rows is None else rows

    def _props(self, name: str) -> dict[int, dict]:
        return self.cam.descriptors(name)[0]

    def _send(self, code: int, d: dict, raw: int) -> tuple[int, dict]:
        try:
            rep = self.cam._tx(f"SetExtProp 0x{code:04X} = {raw}", ptp.SDIO_SET_EXT_PROP, (code,),
                               data_out=ptp.encode(d["datatype"], raw))
        except ck.BracketedError as exc:  # the guard's refusal arrives wrapped by the bracket
            if isinstance(exc.__cause__, Refusal):
                raise exc.__cause__ from None
            raise
        return rep.code, self.cam.last.entry("settings_write")

    def _read(self, code: int, name: str) -> tuple[Any, dict]:
        props, b = self.cam.descriptors(name)
        cur = props.get(code, {}).get("current")
        return cur, dict(b.entry("settings_readback"), value=cur)

    def _readback(self, code: int, raw: int, reads: list[dict]) -> tuple[bool, Any]:
        """Poll 0x9209 until two consecutive reads show ``raw`` (the settle rule), within READBACK_S; each read is
        appended to ``reads`` as it is made."""
        clock, t0, seen = self.cam.clock, self.cam.clock.now_ns(), 0
        while True:
            cur, entry = self._read(code, f"read back 0x{code:04X}")
            reads.append(entry)
            seen = seen + 1 if cur == raw else 0
            if seen >= 2:
                return True, cur
            if (clock.now_ns() - t0) / 1e9 > READBACK_S:
                return False, cur
            clock.sleep_ns(int(POLL_S * 1e9))

    def _step(self, s: ptp.Setting, d: dict, step: dict) -> None:
        """One write and its read-back. ``step`` (role, raw, value) is filled as the write goes, so that a write cut
        short leaves what was sent and seen (review r2, W2)."""
        raw = step["raw"]
        resp, sent = self._send(s.code, d, raw)
        step.update(response=f"0x{resp:04X}", bracket=sent)
        if resp != ptp.OK:
            step.update(status="refused", reason=f"the camera answered 0x{resp:04X} to the write", readback=[])
            try:  # what the body holds after the refusal (review r1, G6); the run is refused either way
                cur, entry = self._read(s.code, f"read after the refused write 0x{s.code:04X}")
            except Exception as exc:  # recorded, not hidden: the next setting's read meets the same fault
                step["readback_error"] = f"{type(exc).__name__}: {exc}"
                return
            step.update(readback=[entry], readback_raw=cur, readback_value=ptp.in_words(s, cur))
            return
        step["readback"] = []
        ok, cur = self._readback(s.code, raw, step["readback"])
        step.update(readback_raw=cur, readback_value=ptp.in_words(s, cur))
        if not ok:
            step.update(status="differs", reason=f"read back {ptp.in_words(s, cur)} (raw {cur}), not "
                                                 f"{ptp.in_words(s, raw)} (raw {raw}), within {READBACK_S:g} s")
            return
        step["status"] = "written"

    def one(self, name: str, planned: Any, props: dict[int, dict], *, probe: bool = False) -> dict:
        row: dict = {"setting": name, "plan": planned, "writes": []}
        if name in ptp.NO_PROPERTY:
            return dict(row, status="declined", reason=ptp.NO_PROPERTY[name])
        s = ptp.SETTINGS.get(name)
        if s is None:
            return dict(row, status="declined", reason=f"{name} is not a setting K-DIC may write (D-70a)")
        row["code"] = f"0x{s.code:04X}"
        d = props.get(s.code)
        if planned is None:
            return dict(row, status="declined", reason="the plan names the setting but gives no value")
        if d is None:
            return dict(row, status="declined", reason=f"the camera does not report property 0x{s.code:04X}")
        row.update(descriptor=ptp.describe(d), before_raw=d.get("current"), before=ptp.in_words(s, d.get("current")))
        if not ptp.settable(d):
            return dict(row, status="declined", reason=(
                f"the camera declares 0x{s.code:04X} not settable (get/set {d.get('getset')}, enabled "
                f"{d.get('is_enabled')}); set it on the body"))
        raw, why = target_raw(s, d, planned)
        if raw is None:
            return dict(row, status="declined", reason=why)
        row["raw"] = raw
        plan_steps = [("plan", raw)]
        if d.get("current") == raw:
            other = neighbour(d, raw) if probe else None
            if other is None:
                return dict(row, status="unchanged", after_raw=raw, after=ptp.in_words(s, raw),
                            reason="already at the planned value; no write sent")
            plan_steps.insert(0, ("probe", other))
        status, reason = "written", None
        for role, value in plan_steps:
            step = {"role": role, "raw": value, "value": ptp.in_words(s, value), "response": None}
            row["writes"].append(step)
            try:
                self._step(s, d, step)
            except BaseException as exc:  # the row of a write cut short is kept, then the error goes on (r2, W2)
                step.update(status="interrupted", reason=_interrupted(step, exc))
                self.rows.append(dict(row, status="interrupted", after_raw=None, after=NOT_READ_BACK,
                                      reason=f"{role} write: {step['reason']}"))
                raise
            if step["status"] != "written" and status == "written":
                status, reason = step["status"], f"{role} write: {step['reason']}"
            # a failed probe is still followed by the planned value, so the body is left as planned where it can be
        last = row["writes"][-1]
        row.update(after_raw=last.get("readback_raw"), after=last.get("readback_value"))
        return dict(row, status=status, reason=reason)

    def write(self, planned: dict[str, Any], names: tuple[str, ...], *, probe: bool = False) -> list[dict]:
        """The rows of these settings, in order; each is in ``rows`` too, as soon as it is made."""
        start = len(self.rows)
        for name in names:
            props = self._props(f"0x9209 before writing {name}")
            self.rows.append(self.one(name, planned.get(name), props, probe=probe))
        return self.rows[start:]


def failed(rows: list[dict], *, declined_fails: bool = True) -> list[dict]:
    """The rows that refuse a run before its first image (FR-013a): refused, differs, interrupted and, for a run,
    declined."""
    bad = {"refused", "differs", "interrupted"} | ({"declined"} if declined_fails else set())
    return [r for r in rows if r["status"] in bad]
