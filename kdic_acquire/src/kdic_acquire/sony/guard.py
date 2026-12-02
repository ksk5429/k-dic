"""The PTP guard on every connection to the real a7 II (D-69b, D-70a): it sends only the operations of the identify,
release and settings path and refuses any other before it reaches the body.

Allowed: GetDeviceInfo; GetObjectInfo and GetObject on the shot handle 0xFFFFC001 only; Sony SDIO Connect phases
1-3, GetExtDeviceInfo 0xC8, GetAllExtDevicePropInfo; Control S1/S2 (half and full press, values 1 and 2); and
SetExtDeviceProp for PriorityMode 0xD25A = 1 (the handshake) or 0 (libgphoto2's 'Camera' value, at the end of a
session; bench 2026-10-26), or for a D-70a setting (``ptp.SETTINGS``) whose last
descriptor read through this guard declares it settable, with a value of the property's own datatype that the camera
lists as allowed, and, when the guard was given ``writes``, only for those properties. Never DeleteObject,
FormatStore, a firmware or storage operation, another property or another value. Every operation sent is logged
with its host bracket (QPC, integer ns) and its response.
"""
from __future__ import annotations

import struct
from typing import Any, Callable

from .. import clock as ck
from ..refusal import refuse
from . import ptp

_ON = (struct.pack("<H", 1), struct.pack("<H", 2))
_PRIORITY = (struct.pack("<b", ptp.PRIORITY_PC), struct.pack("<b", ptp.PRIORITY_BODY))
_ALLOWED: dict[int, Callable[[tuple, bytes | None], bool]] = {
    ptp.GET_DEVICE_INFO: lambda p, d: p == () and d is None,
    ptp.GET_OBJECT_INFO: lambda p, d: p == (ptp.SHOT,) and d is None,
    ptp.GET_OBJECT: lambda p, d: p == (ptp.SHOT,) and d is None,
    ptp.SDIO_CONNECT: lambda p, d: p in ((1, 0, 0), (2, 0, 0), (3, 0, 0)) and d is None,
    ptp.SDIO_GET_EXT_INFO: lambda p, d: p == (0xC8,) and d is None,
    ptp.SDIO_CONTROL: lambda p, d: p in ((ptp.S1,), (ptp.S2,)) and d in _ON,
    ptp.SDIO_GET_ALL_PROPS: lambda p, d: p == () and d is None,
}


class GuardedTransport:
    """A transport that passes only the allowed operations to ``inner`` (see the module text)."""

    def __init__(self, inner: Any, clock: ck.HostClock | None = None, *,
                 writes: frozenset[int] | None = None) -> None:
        self.inner, self.clock = inner, clock or ck.HostClock()
        self.simulated = bool(getattr(inner, "simulated", False))
        self.writes = ptp.WRITE_CODES if writes is None else frozenset(writes) & ptp.WRITE_CODES
        self.props: dict[int, dict] = {}  # the last descriptors read through this guard
        self.log: list[dict] = []

    def _write_ok(self, params: tuple, data: bytes | None) -> str | None:
        """None when this 0x9205 may pass, else why not."""
        if len(params) != 1 or data is None:
            return "a settings write takes one property code and a data phase"
        code = params[0]
        if code == ptp.PRIORITY:
            return None if data in _PRIORITY else ("PriorityMode is written only as 1 (the handshake) or 0 "
                                                   "(libgphoto2's 'Camera' value, at the end)")
        if code not in self.writes:
            return "not a setting this connection may write (D-70a list, and the plan's own settings)"
        d = self.props.get(code)
        if d is None:
            return "the camera has not reported this property through this connection"
        if not ptp.settable(d):
            return f"the camera declares it not settable (get/set {d.get('getset')}, enabled {d.get('is_enabled')})"
        raw = ptp.decode_value(d["datatype"], data)
        if raw is None:
            return f"the data is not one value of the property's datatype 0x{d['datatype']:04X}"
        if not ptp.is_allowed(d, raw):
            return f"the camera does not list the value {raw} as allowed"
        return None

    def transaction(self, opcode: int, params: tuple = (), data_out: bytes | None = None,
                    read: bool = False) -> ptp.Reply:
        params = tuple(params)
        if opcode == ptp.SDIO_SET_EXT_PROP:
            why = self._write_ok(params, data_out)
        else:
            allowed = _ALLOWED.get(opcode)
            why = None if allowed is not None and allowed(params, data_out) else "not an operation of this path"
        if why is not None:
            raise refuse("R-OUTPUT", f"the guard refused to send PTP operation 0x{opcode:04X} (parameters "
                                     f"{[hex(p) for p in params]}, data {data_out.hex() if data_out else None}): "
                                     f"{why}; only the identify, release and settings path's operations reach the "
                                     "camera")
        entry = {"opcode": f"0x{opcode:04X}", "params": [f"0x{p:X}" for p in params],
                 "data_out_hex": data_out.hex() if data_out else None, "read": bool(read), "lo": self.clock.now_ns()}
        self.log.append(entry)
        try:
            rep = self.inner.transaction(opcode, params, data_out, read)
        except BaseException as exc:
            entry.update(hi=self.clock.now_ns(), error=f"{type(exc).__name__}: {exc}")
            raise
        entry.update(hi=self.clock.now_ns(), response=f"0x{rep.code:04X}", data_in_bytes=len(rep.data or b""))
        if opcode == ptp.SDIO_GET_ALL_PROPS and rep.code == ptp.OK:
            try:
                self.props = ptp.parse_all_props(rep.data or b"")
            except (ValueError, struct.error):
                self.props = {}  # an unreadable block allows no settings write
        return rep

    def close(self) -> None:
        self.inner.close()
