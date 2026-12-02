"""PTP transactions through the Windows Portable Devices MTP-extension pass-through, on the stock driver.

Ported from session 53's camera lab (``camera_lab/t1_wpd_capture.py``, class ``Wpd`` and its comtypes helpers,
2026-10-23; reuse allowed for this lane), without its logging. WPD keys from WpdMtpExtensions.h and PortableDevice.h.
The camera is found by its hardware id only, never by an index; nothing is installed and no driver is changed.
comtypes is imported only when this module is used, so the plug-in loads on a PC without it.
"""
from __future__ import annotations

import ctypes
import struct
from ctypes import POINTER, byref, c_ubyte, c_ulong, c_wchar_p
from typing import Any

from ..refusal import CAMERA_CONNECT_FIX, CAMERA_HUNG_FIX, refuse
from .ptp import Reply

C_EXEC_NO_DATA, C_EXEC_READ, C_EXEC_WRITE, C_READ_DATA, C_WRITE_DATA, C_END_TRANSFER = 12, 13, 14, 15, 16, 17
P_OPCODE, P_OPPARAMS, P_RESPCODE, P_RESPPARAMS = 1001, 1002, 1003, 1004
P_CONTEXT, P_TOTAL, P_TO_READ, P_READ, P_TO_WRITE, P_WRITTEN, P_DATA = 1006, 1007, 1008, 1009, 1010, 1011, 1012
VT_UI2, VT_UI4, VT_UINT = 18, 19, 23
CHUNK = 1 << 20
# WinError.h: the device is hung. At the bench (2026-10-26) Windows Photos held the a7 II's WPD session and the
# handshake's 0x9202 read failed with it after 33.6 s.
E_WPD_DEVICE_IS_HUNG = 0x802A0006


def hresult_text(hr: int) -> str:
    return f"HRESULT {hr:#010x}" + (" (E_WPD_DEVICE_IS_HUNG)" if hr == E_WPD_DEVICE_IS_HUNG else "")


def hung_cause(during: str) -> str:
    return (f"Windows reports the camera's WPD session hung during {during} (E_WPD_DEVICE_IS_HUNG, HRESULT "
            "0x802A0006): another program holds it, most often Windows Photos or its background process")


class WpdError(ConnectionError):
    """A WPD call failed (``hresult``, unsigned, when Windows gave one); the a7 II plug-in reports it as the device
    lost, and a hung session (E_WPD_DEVICE_IS_HUNG) by its name and fix."""

    def __init__(self, message: str, hresult: int | None = None) -> None:
        super().__init__(message)
        self.hresult = hresult


def _lib() -> Any:
    import comtypes
    import comtypes.client
    comtypes.client.GetModule("portabledeviceapi.dll")
    comtypes.client.GetModule("portabledevicetypes.dll")
    import comtypes.gen.PortableDeviceApiLib as api
    import comtypes.gen.PortableDeviceTypesLib as types
    guid = comtypes.GUID
    return {"comtypes": comtypes, "client": comtypes.client, "api": api, "types": types,
            "MTP": guid("{4D545058-1A2E-4106-A357-771E0819FC56}"), "COMMON": guid("{F0422A9C-5DC8-4440-B5BD-5DF28835658A}"),
            "CLIENT": guid("{204D9F0C-2292-4080-9F42-40664E70F859}")}


def _arg_struct(obj: Any, method: str, index: int) -> Any:
    for cls in type(obj).__mro__:
        for m in cls.__dict__.get("_methods_", ()):
            if m.name == method:
                return m.argtypes[index]._type_
    raise LookupError(f"{method} not found on {type(obj)!r}")


def _vset(v: Any, setter: str, fmtid: Any, pid: int, *args: Any) -> None:
    k = _arg_struct(v, setter, 0)()
    k.fmtid, k.pid = fmtid, pid
    getattr(v, setter)(byref(k), *args)


def _vget(v: Any, getter: str, fmtid: Any, pid: int) -> Any:
    k = _arg_struct(v, getter, 0)()
    k.fmtid, k.pid = fmtid, pid
    return getattr(v, getter)(byref(k))


def list_device_ids() -> list[str]:
    """WPD device ids (an enumeration by the Windows service; no device is opened)."""
    L = _lib()
    mgr = L["client"].CreateObject(L["api"].PortableDeviceManager, interface=L["api"].IPortableDeviceManager)
    _, n = mgr.GetDevices(POINTER(c_wchar_p)(), 0)
    arr = (c_wchar_p * n)()
    mgr.GetDevices(ctypes.cast(arr, POINTER(c_wchar_p)), n)
    return [arr[i] for i in range(n)]


def open_by_hardware_id(hardware_id: str) -> "WpdTransport":
    ids = [i for i in list_device_ids() if hardware_id in i.lower()]
    if not ids:
        raise refuse("R-DEVICE", f"no WPD device with hardware id {hardware_id.upper()} (camera off, charging, or "
                                 "not in PC Remote)", fix=CAMERA_CONNECT_FIX)
    if len(ids) > 1:  # AS-13: never a body chosen by the order Windows lists them (the hardware-id rule)
        raise refuse("R-DEVICE", f"{len(ids)} cameras found: {len(ids)} WPD devices have the hardware id "
                                 f"{hardware_id.upper()}; K-DIC does not choose between camera bodies",
                     {"cameras_found": len(ids)},  # not a camera away: the open's wait refuses it at once (ACQ-FIX2 5)
                     fix="Connect only the one camera body this session uses: switch the other off or unplug it.")
    return WpdTransport(ids[0])


class WpdTransport:
    simulated = False

    def __init__(self, dev_id: str) -> None:
        self.L = L = _lib()
        client = self._values()
        _vset(client, "SetStringValue", L["CLIENT"], 2, "K-DIC kdic-acquire")
        for pid, val in ((3, 0), (4, 1), (5, 0), (8, 0x20000)):
            _vset(client, "SetUnsignedIntegerValue", L["CLIENT"], pid, val)
        self.dev = L["client"].CreateObject(L["api"].PortableDevice, interface=L["api"].IPortableDevice)
        try:
            self.dev.Open(dev_id, client)
        except L["comtypes"].COMError as exc:
            hr = exc.hresult & 0xFFFFFFFF
            if hr == E_WPD_DEVICE_IS_HUNG:
                raise refuse("R-LOCK", hung_cause("its opening"), fix=CAMERA_HUNG_FIX) from exc
            raise refuse("R-DEVICE", f"Windows could not open the camera's WPD session ({hresult_text(hr)})",
                         fix=CAMERA_CONNECT_FIX) from exc
        self.is_open = True

    def _values(self) -> Any:
        return self.L["client"].CreateObject(self.L["types"].PortableDeviceValues,
                                             interface=self.L["types"].IPortableDeviceValues)

    def _ui4(self, values: tuple) -> Any:
        coll = self.L["client"].CreateObject(self.L["types"].PortableDevicePropVariantCollection,
                                             interface=self.L["types"].IPortableDevicePropVariantCollection)
        pv_cls = _arg_struct(coll, "Add", 0)
        for x in values:
            pv = pv_cls()
            ctypes.memset(ctypes.addressof(pv), 0, ctypes.sizeof(pv))
            blob = struct.pack("<HHHHI", VT_UI4, 0, 0, 0, x)
            ctypes.memmove(ctypes.addressof(pv), blob, len(blob))
            coll.Add(byref(pv))
        return coll

    def _cmd(self, pid: int, context: str | None = None, opcode: int | None = None, params: tuple = ()) -> Any:
        v = self._values()
        _vset(v, "SetGuidValue", self.L["COMMON"], 1001, byref(self.L["MTP"]))
        _vset(v, "SetUnsignedIntegerValue", self.L["COMMON"], 1002, pid)
        if context is not None:
            _vset(v, "SetStringValue", self.L["MTP"], P_CONTEXT, context)
        if opcode is not None:
            _vset(v, "SetUnsignedIntegerValue", self.L["MTP"], P_OPCODE, opcode)
            _vset(v, "SetIPortableDevicePropVariantCollectionValue", self.L["MTP"], P_OPPARAMS, self._ui4(params))
        return v

    def _send(self, v: Any, what: str) -> Any:
        try:
            r = self.dev.SendCommand(0, v)
        except self.L["comtypes"].COMError as exc:
            hr = exc.hresult & 0xFFFFFFFF
            raise WpdError(f"{what}: SendCommand COMError {hresult_text(hr)}", hr) from exc
        hr = _vget(r, "GetErrorValue", self.L["COMMON"], 1003)
        if hr != 0:
            hr &= 0xFFFFFFFF
            raise WpdError(f"{what}: {hresult_text(hr)}", hr)
        return r

    def _response(self, r: Any) -> tuple[int, tuple]:
        code = _vget(r, "GetUnsignedIntegerValue", self.L["MTP"], P_RESPCODE)
        try:
            coll = _vget(r, "GetIPortableDevicePropVariantCollectionValue", self.L["MTP"], P_RESPPARAMS)
            n = c_ulong(0)
            coll.GetCount(byref(n))
            params = []
            for i in range(n.value):
                pv = _arg_struct(coll, "GetAt", 1)()
                coll.GetAt(i, byref(pv))
                raw = ctypes.string_at(ctypes.addressof(pv), ctypes.sizeof(pv))
                params.append(struct.unpack_from("<I", raw, 8)[0])
        except self.L["comtypes"].COMError:
            params = []
        return code, tuple(params)

    def transaction(self, opcode: int, params: tuple = (), data_out: bytes | None = None,
                    read: bool = False) -> Reply:
        mtp = self.L["MTP"]
        if read:
            r = self._send(self._cmd(C_EXEC_READ, opcode=opcode, params=params), f"read {opcode:#06x}")
            ctx = _vget(r, "GetStringValue", mtp, P_CONTEXT)
            try:
                total = _vget(r, "GetUnsignedLargeIntegerValue", mtp, P_TOTAL)
            except self.L["comtypes"].COMError:
                total = _vget(r, "GetUnsignedIntegerValue", mtp, P_TOTAL)
            buf = bytearray()
            while len(buf) < total:
                n = min(CHUNK, total - len(buf))
                v = self._cmd(C_READ_DATA, ctx)
                _vset(v, "SetUnsignedIntegerValue", mtp, P_TO_READ, n)
                _vset(v, "SetBufferValue", mtp, P_DATA, (c_ubyte * n)(), n)
                r2 = self._send(v, f"READ_DATA at {len(buf)}")
                got = _vget(r2, "GetUnsignedIntegerValue", mtp, P_READ)
                ptr, size = _vget(r2, "GetBufferValue", mtp, P_DATA)
                try:
                    buf += (ctypes.string_at(ptr, size) if size else b"")[:got]
                finally:
                    ctypes.windll.ole32.CoTaskMemFree(ptr)
                if got == 0:
                    break
            code, rp = self._response(self._send(self._cmd(C_END_TRANSFER, ctx), "END_DATA_TRANSFER"))
            return Reply(code, rp, bytes(buf))
        if data_out is not None:
            v = self._cmd(C_EXEC_WRITE, opcode=opcode, params=params)
            _vset(v, "SetUnsignedLargeIntegerValue", mtp, P_TOTAL, len(data_out))
            ctx = _vget(self._send(v, f"write {opcode:#06x}"), "GetStringValue", mtp, P_CONTEXT)
            w = self._cmd(C_WRITE_DATA, ctx)
            _vset(w, "SetUnsignedIntegerValue", mtp, P_TO_WRITE, len(data_out))
            _vset(w, "SetBufferValue", mtp, P_DATA, (c_ubyte * len(data_out)).from_buffer_copy(data_out),
                  len(data_out))
            self._send(w, "WRITE_DATA")
            code, rp = self._response(self._send(self._cmd(C_END_TRANSFER, ctx), "END_DATA_TRANSFER"))
            return Reply(code, rp, None)
        code, rp = self._response(self._send(self._cmd(C_EXEC_NO_DATA, opcode=opcode, params=params), f"{opcode:#06x}"))
        return Reply(code, rp, None)

    def close(self) -> None:
        if self.is_open:
            self.dev.Close()
            self.is_open = False
