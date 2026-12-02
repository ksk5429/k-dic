"""Read-only bring-up of a real NI USB-6212 into a dated write-once raw_data record (D-44; lane hardware rules).

Reads only, with nothing wired: the driver listing, the device's identity and line names, a short continuous AI read
through the backend (DIFF, 10 kS/s, the tie channel included, no output task), one static digital-input read, and
on-demand reads of counter 1 counting the 20 MHz timebase (the H2 tie observation of R_DAQ section 3.3). No analog
or digital output is written and no counter output is generated. Serial numbers appear only inside the record.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import platform
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from .. import clock as ck
from ..plan import DaqChannel, DaqPlan
from ..record import RecordWriter, csv_line, folder_name
from ..refusal import refuse
from ..roots import lab_record_writer
from ..verify import verify_record
from . import usb6212 as ni
from . import usbid

AI_SECONDS = 2.0
H2_READS = 20
BRINGUP_PLAN = DaqPlan(rate_hz=10_000.0, channels=(DaqChannel("ai0", "unconnected (floating)"),
                                                   DaqChannel("ai1", "unconnected (floating)")))


def _try(fn: Any) -> Any:
    try:
        v = fn()
        return list(v) if isinstance(v, (tuple, list)) else v
    except Exception as exc:  # a property the device does not support is recorded as such
        return f"not available ({type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''})"


def _identity(dev: Any) -> dict:
    return {"name": dev.name, "product_type": dev.product_type, "serial_num_hex": format(int(dev.serial_num), "X"),
            "is_simulated": bool(dev.is_simulated),
            "ai_physical_chans": _try(lambda: dev.ai_physical_chans.channel_names),
            "do_lines": _try(lambda: dev.do_lines.channel_names), "di_lines": _try(lambda: dev.di_lines.channel_names),
            "ci_physical_chans": _try(lambda: dev.ci_physical_chans.channel_names),
            "co_physical_chans": _try(lambda: dev.co_physical_chans.channel_names),
            "ai_max_single_chan_rate": _try(lambda: dev.ai_max_single_chan_rate),
            "ai_max_multi_chan_rate": _try(lambda: dev.ai_max_multi_chan_rate),
            "ai_voltage_rngs": _try(lambda: dev.ai_voltage_rngs),
            "self_cal_last": _try(lambda: str(dev.self_cal_last_date_and_time)),
            "ext_cal_last": _try(lambda: str(dev.ext_cal_last_date_and_time))}


def _tie_line(do_lines: Any, device: str) -> str:
    """The reserved tie line for this device: port1/line0 if listed, else the first DO line (only configured)."""
    names = [n.split("/", 1)[1] for n in do_lines] if isinstance(do_lines, list) and do_lines else []
    return "port1/line0" if "port1/line0" in names or not names else names[0]


def _ai(w: RecordWriter, backend: ni.NiUsb6212, clock: ck.HostClock, tie_line: str) -> dict:
    # read-only whatever the approvals table holds: no output task is created (D-69c adds an entry for SA2)
    rb = backend.configure(dataclasses.replace(BRINGUP_PLAN, tie_do_line=tie_line), tie_output=False)
    ok, why = backend.outputs_permitted()
    out = w.open_stream("ai_int16.bin")
    blocks = w.open_stream("ai_blocks.csv")
    blocks.write(csv_line(["first_index", "n_samples", "read_host_lo_ns", "read_host_hi_ns"]))
    try:
        start = ck.bracket(clock, backend.start)
        chunks, deadline = [], start.hi + int(AI_SECONDS * 1e9)
        while clock.now_ns() < deadline:
            clock.sleep_ns(100_000_000)
            b = ck.bracket(clock, backend.read)
            if b.result is not None:
                codes = np.ascontiguousarray(b.result.codes, dtype="<i2")
                out.write(codes.tobytes())
                blocks.write(csv_line([b.result.first_index, codes.shape[0], b.lo, b.hi]))
                chunks.append(codes)
    except BaseException:
        backend.close()  # a read that failed (the device lost) still closes the AI task (audit 2, ACQNI-2)
        raise
    summary = backend.stop()
    backend.close()
    out.close()
    blocks.close()
    data = np.concatenate(chunks) if chunks else np.zeros((0, len(rb["scan_order"])), dtype=np.int16)
    stats = {ch: {"mean_code": float(data[:, i].mean()) if data.size else None,
                  "sd_code": float(data[:, i].std()) if data.size else None,
                  "mean_v": float(data[:, i].mean() * rb["scaling"][ch][1] + rb["scaling"][ch][0]) if data.size else None}
             for i, ch in enumerate(rb["scan_order"])}
    return {"readback": rb, "outputs_permitted": ok, "outputs_reason": why,
            "output_task": "none (read-only bring-up)", "start_bracket": start.entry("daq_start"),
            "samples_per_channel": int(data.shape[0]), "summary": summary, "stats_floating_inputs": stats,
            "note": "inputs unconnected (floating): the statistics describe a floating input, not a measurement"}


def _di(nx: Any, device: str, lines: list[str], clock: ck.HostClock) -> dict:
    if not isinstance(lines, list) or not lines:
        return {"status": "not available", "reason": "the device lists no DI lines"}
    with nx.Task("kdic_bringup_di") as task:
        task.di_channels.add_di_chan(",".join(lines), line_grouping=nx.constants.LineGrouping.CHAN_PER_LINE)
        b = ck.bracket(clock, task.read)
    return {"lines": lines, "values": [bool(v) for v in np.atleast_1d(b.result)], "read": b.entry("di_read"),
            "note": "nothing wired: the levels are those of unconnected inputs (internal pull-down)"}


def _h2(w: RecordWriter, nx: Any, device: str, clock: ck.HostClock) -> dict:
    out = w.open_stream("counter_h2.csv")
    out.write(csv_line(["read_index", "count_20mhz_ticks", "read_host_lo_ns", "read_host_hi_ns"]))
    widths = []
    try:
        with nx.Task("kdic_bringup_h2") as task:
            ch = task.ci_channels.add_ci_count_edges_chan(f"{device}/ctr1")
            ch.ci_count_edges_term = f"/{device}/20MHzTimebase"
            task.start()
            for i in range(H2_READS):
                clock.sleep_ns(50_000_000)
                b = ck.bracket(clock, task.read)
                out.write(csv_line([i, int(b.result), b.lo, b.hi]))
                widths.append(b.hi - b.lo)
            task.stop()
    finally:
        out.close()  # a failed counter read still leaves a closed, listed file
    return {"counter": f"{device}/ctr1", "source": f"/{device}/20MHzTimebase", "reads": H2_READS,
            "read_bracket_us": {"min": min(widths) / 1e3, "median": float(np.median(widths)) / 1e3,
                                "max": max(widths) / 1e3}, "file": "counter_h2.csv"}


def _readme(name: str, device: str, session: str, when: dt.datetime, command: str | None, ident: dict) -> str:
    return (f"# {name}\n\nNI USB-6212 ({device}) read-only bring-up by kdic-acquire {__version__} "
            f"(session {session}, {when:%Y-%m-%d %H:%M} local).\n\n"
            f"Device: NI USB-6212, DAQmx name {device}, {usbid.readme_words(ident['usb'])}; the serial "
            "number is in identity.json only.\n\n"
            f"Command: `{command or 'kdic_acquire.ni.bringup.bringup() called from Python'}`\n\n"
            "Read-only: AI (DIFF, 10 kS/s, about 2 s, ai7 = the reserved tie channel, ai0 and ai1), one static "
            "digital-input read, and on-demand reads of ctr1 counting the 20 MHz timebase. No analog or digital "
            "output was written; no counter output was generated. Nothing was wired to the device, so the AI and "
            "DI values describe unconnected inputs, not measurements.\n\n"
            "Files: manifest.json, listing.json (devices; serial numbers only in this record), identity.json, "
            "results.json (read-backs, statistics, bracket widths), ai_int16.bin (raw codes, interleaved in scan "
            "order), ai_blocks.csv, counter_h2.csv, run_end.json, SHA256SUMS.\n")


def bringup(root: Path | str, *, device: str = "Dev1", session: str = "s53", nidaqmx_module: Any | None = None,
            clock: ck.HostClock | None = None, now_local: Any = None, command: str | None = None,
            root_note: dict | None = None, root_policy: Any = None) -> Path:
    """Run the read-only bring-up and return the sealed record folder. The README names the device, its USB id (the
    running id read from the Windows device list, and the loader's; usbid) and the exact command (D-44b README
    contents; review R1, G11); the manifest carries ``root_note`` (W-G2). With ``root_policy`` (the command's), the
    root is checked again just before the writer, which never creates it. An NI simulated device or a simulated
    (virtual) clock makes the record's data origin "simulated", and roots.lab_record_writer then sends it where a
    simulated record goes, or refuses it under the lab records folder (D-2, lead ruling 227 LD 28)."""
    clock = clock or ck.HostClock()
    nx = ni._nidaqmx(nidaqmx_module)
    when = (now_local or dt.datetime.now)()
    try:  # read-only driver checks before any record, as the backend's own open (audit 2, ACQNI-3)
        system = nx.system.System.local()
        listing = [{"name": d.name, "product_type": d.product_type, "is_simulated": bool(d.is_simulated),
                    "serial_num_hex": format(int(d.serial_num), "X")} for d in system.devices]
        ver = system.driver_version
    except nx.errors.Error as exc:
        raise refuse("R-DRIVER", f"the NI driver did not answer: {exc}") from exc
    # D-2 (lead ruling 227, LD 28): the data origin comes from the device's is_simulated and the clock's kind; a
    # simulated bring-up goes where roots sends a simulated record, or is refused there
    listed_simulated = any(d["is_simulated"] for d in listing if d["name"] == device)
    origin = "simulated" if listed_simulated or clock.simulated else "physical"
    w = lab_record_writer(root, folder_name(when, devices="usb6212", purpose="acq-bringup", session=session),
                          clock=clock, policy=root_policy, data_origin=origin)
    try:  # from here on a failed step, whichever, marks the record incomplete (ACQNI-3)
        w.write_json("manifest.json", {
            "format": "kdic bringup 1", "record": w.path.name, "created_local": when.isoformat(timespec="seconds"),
            "host_clock": ck.host_clock_record(clock, role="bringup"), "data_origin": origin,
            "rule": "read-only: AI, digital input and counter input reads; no analog or digital output, no counter "
                    "output; nothing wired to the device",
            "software": {"kdic_acquire": __version__, "nidaqmx": str(getattr(nx, "__version__", "unknown")),
                         "ni_daqmx": f"{ver.major_version}.{ver.minor_version}.{ver.update_version}",
                         "python": platform.python_version()},
            **({"records_root": root_note} if root_note is not None else {})})
        w.write_json("listing.json", {"probe": ni.probe().to_dict(), "devices": listing})
        backend = ni.NiUsb6212(clock, device=device, nidaqmx_module=nx)
        ident = dict(_identity(backend.dev), usb=usbid.read(backend.dev.product_type))
        w.write_json("identity.json", ident)
        if ident["is_simulated"] and origin == "physical":  # the opened device disagrees with its listing (D-2)
            raise RuntimeError(f"{device} answered as an NI simulated device after the driver listed it as real; "
                               "a simulated bring-up is never recorded as physical")
        results = {"ai": _ai(w, backend, clock, _tie_line(ident["do_lines"], device))}
        results["di"] = _try(lambda: _di(nx, device, ident["di_lines"], clock))
        results["counter_h2"] = _try(lambda: _h2(w, nx, device, clock))
        w.write_json("results.json", results)
        w.write_json("run_end.json", {"format": "kdic run_end 1", "clean": True, "end_reason": "bring-up completed",
                                      "t_end": {"host_mono_ns": clock.now_ns(), "host_utc_ns": clock.utc_ns()}})
        w.seal(_readme(w.path.name, device, session, when, command, ident))
    except BaseException as exc:  # a failed bring-up is recorded as incomplete, never sealed
        cause = exc.__cause__ if isinstance(exc, ck.BracketedError) and exc.__cause__ else exc  # ACQNI-2
        reason = f"bring-up failed: {type(cause).__name__}: {cause}"
        if not w.has("run_end.json"):
            with contextlib.suppress(OSError):  # a full disk: the mark below still says why
                w.write_json("run_end.json", {"format": "kdic run_end 1", "clean": False, "end_reason": reason})
        w.mark_incomplete(reason, f"# {w.path.name}\n\nINCOMPLETE read-only bring-up: {reason}\n")
        if cause is not exc:
            raise cause from None  # the DeviceLost itself, so the command says DEVICE LOST, no traceback (N5)
        raise
    if verify_record(w.path).state != "sealed":
        raise RuntimeError(f"bring-up record {w.path} did not verify")
    return w.path
