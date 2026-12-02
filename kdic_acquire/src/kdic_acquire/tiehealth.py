"""The clock-tie health view of a record (the time-base panel and ``kdic-acquire verify``): marker counts, bracket
widths, edges missing, links refused as ambiguous, and the tie fit with its residuals and uncertainty, per window
and over the whole run. Its status is "ok", "suspect" (a fit, with pairs outside their bracket or refused links:
ruling 230) or "not provided".

Computed from the record's own files on demand and never written back into the record (V13). No image time on the
DAQ clock is given here or anywhere in this build: the view carries D-74a's 'not calibrated' label (lead ruling 99 (t)),
also for a record sealed before the label existed, since the view is computed when asked.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from . import clocktie as ct
from .record import SUMS
from .recordtexts import NOT_CALIBRATED, SENSOR_LOG_LABEL

WINDOW_S = 300.0  # R_DAQ section 4: fit over windows of about 300 s when the run is longer
NEEDED = ("manifest.json", "daq/markers.csv", "daq/events.csv")  # besides daq/timebase_raw.json
# Review W1 (lead ruling 113): run.py writes manifest.json before DaqSession.start writes daq/timebase_raw.json, and
# run() makes a failure in between an incomplete record, so a record whose manifest names a DAQ can lack that file.
TIE_FILE_MISSING = ("the record names a DAQ but its tie file daq/timebase_raw.json is missing: the record is "
                    "incomplete (cut before the DAQ start wrote that file, or the file was removed), so the tie "
                    "cannot be fitted")
# Lead ruling 115 (b)(2): a tie file that SHA256SUMS lists was written, so its absence is damage (verify's head line).
TIE_FILE_DAMAGED = ("the record names a DAQ but its tie file daq/timebase_raw.json is missing although SHA256SUMS "
                    "lists it: the record is damaged (the file was removed after it was written), so the tie cannot "
                    "be fitted")
# Review G7 (ruling 115 (b)(4)): without a readable manifest it is not known whether the record has a DAQ.
MANIFEST_UNREADABLE = ("the record's manifest.json cannot be read (missing, or not a JSON object), so whether the "
                       "record has a DAQ is not known and no clock tie can be shown")
TIE_FILE = "daq/timebase_raw.json"
# Ruling 230, F15: the view does not read "ok" over a link that lies outside its bracket or that was refused.
SUSPECT = (": the links in daq/events.csv are not all to be trusted; the AI codes and the marker brackets in the "
           "record are what was measured")


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _manifest(folder: Path) -> dict | None:
    try:
        man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return man if isinstance(man, dict) else None


def _listed_in_sums(folder: Path, rel: str) -> bool:
    try:
        lines = (folder / SUMS).read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    return any(line.partition("  ")[2] == rel for line in lines)


def tie_file_missing(folder: Path | str) -> str | None:
    """Why a DAQ record lacks its tie file (damaged when SHA256SUMS lists it, else incomplete), or None when the
    file is there or the manifest names no DAQ (its daq_link is an object for a DAQ record, a string for none)."""
    folder = Path(folder)
    man = _manifest(folder)
    if (folder / TIE_FILE).is_file() or man is None or not isinstance(man.get("daq_link"), dict):
        return None
    return TIE_FILE_DAMAGED if _listed_in_sums(folder, TIE_FILE) else TIE_FILE_MISSING


def tie_health(folder: Path | str, window_s: float = WINDOW_S) -> dict:
    folder = Path(folder)
    tb_path = folder / TIE_FILE
    if not tb_path.is_file():
        if _manifest(folder) is None:
            return {"status": "not provided", "reason": MANIFEST_UNREADABLE}
        missing = tie_file_missing(folder)
        if missing is not None:
            return {"status": "not provided", "reason": missing, "calibration": NOT_CALIBRATED}
        if "sensor_log" in (_manifest(folder) or {}):  # a logging run: sensors on the host clock, no tie made
            return {"status": "not provided", "reason": SENSOR_LOG_LABEL}
        return {"status": "not provided", "reason": "traditional DIC: no DAQ time"}
    tb = json.loads(tb_path.read_text(encoding="utf-8"))
    if tb["tie"]["status"] != "active":
        return {"status": "not provided", "reason": tb["tie"]["reason"], "calibration": NOT_CALIBRATED}
    for rel in NEEDED:  # a record cut mid-run (kill, crash, power cut) has no events.csv: the DAQ stop writes it
        if not (folder / rel).is_file():
            return {"status": "not provided", "reason": f"the record has no {rel}: it was cut before that file was "
                                                        "written (killed, crashed or power cut), so the tie cannot "
                                                        "be fitted", "calibration": NOT_CALIBRATED}
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    ai = tb["ai"]
    tie_k = ai["scan_order"].index(tb["tie"]["ai_channel"])
    off = ct.channel_offset_s(tie_k, conv_rate_hz=ai["ai_conv_rate_hz"], sample_to_convert_s=ai["sample_to_convert_s"],
                              start_delay_s=ai["start_delay_s"])
    markers = [ct.Marker(int(r["marker_seq"]), r["edge"], int(r["host_lo_ns"]), int(r["host_hi_ns"]))
               for r in _rows(folder / "daq" / "markers.csv")]
    events = _rows(folder / "daq" / "events.csv")
    pairs = [ct.Pair(int(e["link_marker_seq"]), (int(e["raw_value"]) + float(e["raw_fraction"])) / ai["rate_hz"] + off,
                     int(e["link_host_lo_ns"]), int(e["link_host_hi_ns"]))
             for e in events if e["status"] == "ok" and e["edge"] == "active"]
    active = [m for m in markers if m.edge == "active"]
    quant_s = 1.0 / (ai["rate_hz"] * math.sqrt(12.0))
    tick_ns = man["host_clock"].get("resolution_ns", 100)
    out = {"status": "ok", "n_markers": len(active), "n_pairs": len(pairs),
           "n_edge_missing": sum(1 for e in events if e["status"] == "edge_missing" and e["edge"] == "active"),
           "n_unpaired_edges": sum(1 for e in events if e["status"] == "unpaired"),
           "n_ambiguous": sum(1 for e in events if e["status"] == "ambiguous"),
           "bracket_stats": ct.bracket_stats(active), "edge_quantisation_sd_us": quant_s * 1e6,
           "label": f"fit: a health view computed from the record; {NOT_CALIBRATED}", "calibration": NOT_CALIBRATED}
    refused = (f"{out['n_ambiguous']} marker edges have an ambiguous link, which was not made"
               if out["n_ambiguous"] else "")
    try:
        fit = ct.fit_tie(pairs, quant_s=quant_s, tick_ns=tick_ns)
    except ct.TieUnavailable as exc:
        out.update(status="not provided", reason=str(exc) + (f"; {refused}" if refused else ""))
        return out
    out["fit"] = fit.to_dict()
    outside = (f"{fit.n_outside} of {fit.n} pairs lie outside their bracket plus the fit's own 3 sd"
               if fit.n_outside else "")
    if outside or refused:
        out.update(status="suspect", reason="; ".join(t for t in (outside, refused) if t) + SUSPECT)
    span = pairs[-1].t_daq_s - pairs[0].t_daq_s if pairs else 0.0
    windows = []
    if span > window_s:
        start = pairs[0].t_daq_s
        while start < pairs[-1].t_daq_s:
            chunk = [p for p in pairs if start <= p.t_daq_s < start + window_s]
            try:
                windows.append(dict(ct.fit_tie(chunk, quant_s=quant_s, tick_ns=tick_ns).to_dict(), t0_s=start,
                                    t1_s=start + window_s))
            except ct.TieUnavailable as exc:
                windows.append({"t0_s": start, "t1_s": start + window_s, "status": "not provided",
                                "reason": str(exc)})
            start += window_s
    out["windows"] = windows
    return out
