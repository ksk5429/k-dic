"""The SA2 record's timing bounds and its verdicts on the release, transfer, time-stamp and file capabilities of the
a7 II plug-in, from the releases alone (``sa2_record.Sa2Record.capabilities``). Moved out of sa2_record.py (the
400-line limit), unchanged."""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import TYPE_CHECKING

from .. import clock as ck

if TYPE_CHECKING:
    from .sa2_record import Release


def _ms(ns: int) -> float:
    return round(ns / 1e6, 3)


def _spread(values: list[float]) -> dict:
    return ({"n": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)}
            if values else {"n": 0})


def _event(timing: list[dict], name: str) -> dict | None:
    return next((e for e in timing if e.get("event") == name and "lo" in e), None)


def latency(timing: list[dict], size: int) -> dict:
    """Bounds from the host brackets (never a mid-point): release (S2 down) to ready (0xD215 seen), the transfer
    (GetObject), and release to file on disk (the durable rename)."""
    cmd, ready, xfer, dur = (_event(timing, n) for n in ("command_issued", "ready_observed", "transfer_end",
                                                          "file_durable"))
    span = (xfer["hi"] - xfer["lo"]) / 1e9
    return {"command_issued_lo_ns": cmd["lo"], "command_issued_hi_ns": cmd["hi"],
            "ready_observed_lo_ns": ready["lo"], "ready_observed_hi_ns": ready["hi"],
            "transfer_lo_ns": xfer["lo"], "transfer_hi_ns": xfer["hi"], "durable_lo_ns": dur["lo"],
            "durable_hi_ns": dur["hi"], "release_to_ready_min_ms": _ms(ready["lo"] - cmd["hi"]),
            "release_to_ready_max_ms": _ms(ready["hi"] - cmd["lo"]), "transfer_ms": _ms(xfer["hi"] - xfer["lo"]),
            "transfer_mb_s": round(size / 1e6 / span, 3) if span > 0 else None,
            "release_to_file_min_ms": _ms(dur["lo"] - cmd["hi"]), "release_to_file_max_ms": _ms(dur["hi"] - cmd["lo"])}


def _released(done: list[Release], complete: bool, short: str) -> tuple[bool, str]:
    names = [r.camera_file_name for r in done]
    if not complete:
        return False, short
    if len(set(names)) != len(names):
        return False, f"{short}, but the camera file names repeat: {', '.join(names)}"
    return True, (f"{short}; each S1/S2 press gave one new object in camera memory (0xD215 >= 0x8000): "
                  f"{', '.join(names)}")


def _transfer(done: list[Release], complete: bool, short: str) -> tuple[bool, str]:
    bad = [f"{Path(r.file).name}: {r.size} B of {r.object_size} B" for r in done if r.size != r.object_size]
    if bad or not complete:
        return False, "; ".join(bad) or short
    t = _spread([r.latency["transfer_ms"] for r in done])
    rate = _spread([r.latency["transfer_mb_s"] for r in done if r.latency["transfer_mb_s"]])
    sizes = sorted(r.size for r in done)
    return True, (f"{len(done)} files by GetObject on the shot handle, each of the size GetObjectInfo announced "
                  f"({sizes[0]}-{sizes[-1]} B); transfer {t['min']}-{t['max']} ms"
                  + (f" ({rate['min']}-{rate['max']} MB/s)" if rate["n"] else ""))


def _stamps(done: list[Release], complete: bool, short: str, name: str) -> tuple[bool, str]:
    if not complete:
        return False, short
    before = {"command_issued": None, "ready_observed": "command_issued", "transfer_end": "ready_observed"}[name]
    problems, widths = [], []
    for r in done:
        e, prev = _event(r.timing, name), _event(r.timing, before) if before else None
        if e is None or e.get("clock") != ck.CLOCK_HOST or not e["lo"] <= e["hi"]:
            problems.append(f"{Path(r.file).name}: no host_mono bracket for {name}")
        elif prev is not None and e["lo"] < prev["hi"]:
            problems.append(f"{Path(r.file).name}: {name} began before {before} ended")
        else:
            widths.append(_ms(e["hi"] - e["lo"]))
    if problems:
        return False, "; ".join(problems)
    extra = {"command_issued": "", "ready_observed": "release to ready", "transfer_end": "release to file"}[name]
    key = {"ready_observed": "release_to_ready_max_ms", "transfer_end": "release_to_file_max_ms"}.get(name)
    tail = (f"; {extra} at most {_spread([r.latency[key] for r in done])['max']} ms" if key else "")
    return True, (f"{name} bracketed on host_mono for {len(done)} releases (bracket widths {min(widths)}-"
                  f"{max(widths)} ms){tail}")


def _files(done: list[Release], complete: bool, short: str) -> tuple[bool, str]:
    if not done:
        return False, short
    lines, ok = [], complete
    for r in done:
        d = r.own.get("details", {})
        own = (f"Compression {d.get('compression')}, {d.get('bits_per_sample')} bits, {d.get('width')} x "
               f"{d.get('height')}, mod-4 zero share {d.get('mod4_zero_share')}"
               + ("" if r.own.get("passed") else f" (refused: {r.own.get('cause')})"))
        if r.kdic.get("ran") and r.kdic.get("parsed"):
            failed = [c["name"] for c in r.kdic["conditions"] if not c["passed"]]
            kd = (f"kdic: all {len(r.kdic['conditions'])} conditions passed" if not failed
                  else f"kdic: failed {', '.join(failed)}")
        else:
            kd = f"kdic's check did not run ({r.kdic.get('reason')})"
        lines.append(f"{Path(r.file).name}: {own}; {kd}")
        ok = ok and bool(r.own.get("passed")) and bool(r.kdic.get("passed"))
    return ok, "; ".join(lines) + ("" if complete else f"; {short}")


def _agreement(done: list[Release], complete: bool, short: str) -> tuple[bool, str]:
    if not done:
        return False, short
    problems = []
    for r in done:
        n = Path(r.file).name
        if not (r.kdic.get("ran") and r.kdic.get("parsed")):
            problems.append(f"{n}: no independent reading (kdic's check did not run: {r.kdic.get('reason')})")
            continue
        d, k = r.own.get("details", {}), {c["name"]: c["passed"] for c in r.kdic["conditions"]}
        for what, own_ok, kdic_ok in (("Compression 1", d.get("compression") == 1, k.get("uncompressed")),
                                      ("14 bits", d.get("bits_per_sample") == 14, k.get("single_shooting"))):
            if own_ok != kdic_ok:
                problems.append(f"{n}: the two checks disagree on {what} (kdic_acquire {own_ok}, kdic {kdic_ok})")
    if problems:
        return False, "; ".join(problems)
    return complete, (f"kdic_acquire's own check ran on {len(done)} files and agreed with kdic's independent "
                      "reading on Compression and BitsPerSample for each" + ("" if complete else f"; {short}"))
