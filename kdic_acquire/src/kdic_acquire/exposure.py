"""The glare and exposure check at capture (X2-GLARE, D-167f): a captured image is judged at the machine, so that a
clipped colour, a steep light gradient or an under-exposed frame is seen before the specimen is loaded and not at
analysis. The check reports numbers (``exposure_stats``), a status OK, WARN or BAD and ONE plain sentence of advice
with a number. It never blocks a capture and never raises: an image it cannot read is "not checked", with the
reason. The report goes into the image's sidecar (``exposure_check``), so the analysis can read it.

What is judged is the region when one is given (the specimen: x, y, width, height in analysis pixels, the Analyse
tab's region of interest), otherwise the whole frame, where background and grips count too. The light gradient is
judged on a region only.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from . import clipcheck
from . import exposure_stats as es

FORMAT = "kdic exposure_check 1"
OK, WARN, BAD, NOT_CHECKED = "OK", "WARN", "BAD", "not checked"
_RANK = {NOT_CHECKED: 0, OK: 1, WARN: 2, BAD: 3}
# [prop] limits (the author has not set them): tighten or loosen after the next lab day
CLIP_WARN, CLIP_BAD = clipcheck.CLIP_LIMIT, 0.05   # share of the judged cells with a clipped photosite
GRADIENT_WARN, GRADIENT_BAD = 2.0, 4.0             # p95 / p5 of the block means across the region
UNDER_WARN_STOPS, UNDER_BAD_STOPS = 1.0, 3.0       # the bright end lies this many stops under clipping
SAFETY_STOPS = 1 / 3                               # kept free when the advice is to lengthen the shutter
LIMITS = {"clip_warn": CLIP_WARN, "clip_bad": CLIP_BAD, "gradient_warn": GRADIENT_WARN,
          "gradient_bad": GRADIENT_BAD, "under_warn_stops": UNDER_WARN_STOPS, "under_bad_stops": UNDER_BAD_STOPS,
          "near_fraction": clipcheck.NEAR_FRACTION, "tail_share": es.TAIL_SHARE, "dark_fraction": es.DARK_FRACTION}


_COLOUR = {label: name for name, idx in clipcheck.COLOURS.items() for label in (clipcheck.CHANNELS[i] for i in idx)}


def stops_text(stops: float) -> str:
    """An exposure change in thirds of a stop, as on the camera's dial: "1/3 stop", "2/3 stop", "1 1/3 stops"."""
    whole, third = divmod(max(1, round(abs(stops) * 3)), 3)
    words = " ".join(p for p in (str(whole) if whole else "", f"{third}/3" if third else "") if p)
    return f"{words} {'stop' if (whole, third) in ((0, 1), (0, 2), (1, 0)) else 'stops'}"


def _level(value: float, warn: float, bad: float) -> str:
    return BAD if value >= bad else WARN if value >= warn else OK


def _percent(share: float) -> str:
    return f"{100 * share:.1f} %"


def _clipped(s: dict) -> list[dict]:
    """The channels with more than the tail share of their photosites flagged."""
    return [c for c in s["channels"].values() if c["near_white"] > es.TAIL_SHARE]


def _clipping(s: dict, where: str, note: str) -> dict:
    worst, status = s["worst_colour"], _level(s["any"], CLIP_WARN, CLIP_BAD)
    share = _percent(s["colours"][worst])
    out = {"kind": "clipping", "status": status, "value": s["any"], "stops": None,
           "text": (f"{worst} is at or near the white level on {share} of {where}{note}" if s["any"]
                    else f"no photosite of {where}{note} is at or near the white level")}
    if status == OK:
        return out
    need = min(_clipped(s), key=lambda c: c["stops_to_clipping"])
    size = stops_text(need["stops_to_clipping"])
    by = (f"by {size} or more," if need["stops_at_least"]
          else f"by roughly {size}" if need["stops_basis"] == es.TAIL else f"by about {size}")
    kind = s["clusters"]["kind"]
    remedy = (f"diffuse the lamps or shorten the shutter {by.rstrip(',')}" if kind == "scattered spots"
              else f"shorten the shutter {by} or diffuse the lamps")
    return dict(out, stops=need["stops_to_clipping"], stops_basis=need["stops_basis"],
                stops_at_least=need["stops_at_least"],
                text=f"{worst} clips on {share} of {where}{note}, in {kind}: {remedy}")


def _under(s: dict, where: str) -> dict | None:
    """Under-exposure: no channel clips and even the channel nearest clipping has stops to spare."""
    if _clipped(s):
        return None
    label, near = min(s["channels"].items(), key=lambda kv: kv[1]["stops_to_clipping"])
    head = near["stops_to_clipping"]
    status = _level(head, UNDER_WARN_STOPS, UNDER_BAD_STOPS)
    if status == OK:
        return {"kind": "under-exposure", "status": OK, "value": head, "stops": None,
                "text": f"the bright end of {where} lies {head:.1f} stops under clipping"}
    gain = math.floor((head - SAFETY_STOPS) * 3 + 1e-9) / 3
    return {"kind": "under-exposure", "status": status, "value": head, "stops": gain,
            "stops_basis": es.MEASURED, "stops_at_least": False,
            "text": f"{where} is under-exposed: its brightest colour ({_COLOUR.get(label, label)}) reaches only "
                    f"{100 * near['bright_end']:.0f} % of the range: lengthen the shutter by about "
                    f"{stops_text(gain)}"}


def _gradient(s: dict, where: str) -> dict | None:
    g = s["gradient"]
    if g["p95_over_p5"] is None and g.get("dark_blocks"):  # X2-GLARER W1: no light on part of it is never OK
        return {"kind": "light gradient", "status": BAD, "value": g["dark_blocks"], "stops": None,
                "text": f"at least {_percent(g['dark_blocks'])} of {where} is at or near the black level (little or "
                        "no light reaches it): add a lamp or move the lamps to both sides"}  # a lower bound (W2)
    if g["p95_over_p5"] is None:
        return None
    ratio, way = g["p95_over_p5"], g["direction"] or "side to side"
    dark = way.rsplit(" ", 1)[-1]
    remedy = ("move the lamps to both sides" if dark in ("top", "bottom", "side")
              else f"add a lamp on the {dark} or move the lamps to both sides")
    status = _level(ratio, GRADIENT_WARN, GRADIENT_BAD)
    text = (f"light falls {ratio:.1f}x from {way} across {where}: {remedy}" if status != OK
            else f"light is even across {where} (p95/p5 of the block means {ratio:.1f})")
    return {"kind": "light gradient", "status": status, "value": ratio, "stops": None, "text": text}


def judge(frame: dict, region: dict | None, region_rejected: bool = False) -> dict:
    """Status, the one sentence and every finding, from the numbers of the frame and of the region (or None).
    ``region_rejected``: a region was given but does not lie inside the image, so the frame is judged."""
    s = region if region is not None else frame
    where = "the specimen" if region is not None else "the frame"
    why = "the region given does not lie inside the image" if region_rejected else "no region given"
    note = "" if region is not None else f" ({why}: background and grips count)"
    found = [_clipping(s, where, note), _under(s, where), _gradient(s, where) if region is not None else None]
    found = [f for f in found if f is not None]
    top = max(found, key=lambda f: _RANK[f["status"]])  # the first of the worst: clipping, exposure, gradient
    if top["status"] == OK:
        advice = "exposure OK: " + "; ".join(f["text"] for f in found)
    else:
        advice = top["text"]
    return {"status": top["status"], "advice": advice[0].upper() + advice[1:] + ".",
            "judged": "region" if region is not None else "frame", "exposure_change_stops": top["stops"],
            "findings": found}


def check_channels(ch: es.Channels, region=None) -> dict:
    """The report of one image given as channel planes. A region that does not lie inside the image is not used
    (the frame is judged) and ``region_note`` says so."""
    frame, inside, note = es.region_stats(ch, None), None, None
    if region is not None:
        try:
            inside = es.region_stats(ch, region)
        except ValueError as exc:
            note = f"{exc}: the region was not used"
    out = {"format": FORMAT, **judge(frame, inside, note is not None), "limits": dict(LIMITS),
           "levels": {"channels": list(ch.labels), "black": list(ch.black), "white": list(ch.white),
                      "flag_threshold": list(ch.thresholds), "basis": ch.levels},
           "grid": ch.grid, "frame": frame, "region": inside}
    if note:
        out["region_note"] = note
    return out


def read_channels(data: bytes, raster: tuple[int, int] | None = None) -> es.Channels:
    """The channel planes of a camera file: an a7 II ARW (four colour planes) or the simulated camera's 16-bit grey
    TIFF. ``sony.rawlevels.NotReadable`` (a ValueError) for anything else, with the reason."""
    from .fakes import tiff
    from .sony import rawlevels
    grey = tiff.decode_uint16(data)
    if grey is not None:
        return es.from_grey(grey, 65535.0, "16-bit grey TIFF: black 0, white 65535 (the file's full scale)")
    mosaic, layout = rawlevels.read_mosaic(data, raster)
    return es.from_mosaic(mosaic, (layout.black,) * 4, (layout.white,) * 4, layout.basis)


def not_checked(reason: str) -> dict:
    return {"format": FORMAT, "status": NOT_CHECKED, "advice": f"Exposure not checked: {reason}.", "reason": reason}


def check_bytes(data: bytes, region=None, raster: tuple[int, int] | None = None) -> dict:
    """The report of one camera file's bytes. Never raises: whatever goes wrong, the image is "not checked"."""
    try:
        return check_channels(read_channels(data, raster), region)
    except Exception as exc:  # noqa: BLE001 (the check never stops a capture)
        return not_checked(str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}")


def check_file(path: Any, region=None) -> dict:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        return not_checked(f"the file could not be read ({type(exc).__name__}: {exc})")
    return check_bytes(data, region)


def brief(report: dict) -> dict:
    """The short form kept with an image's row in run_end.json and sent with the run's event."""
    return {"status": report["status"], "advice": report["advice"]}


def summary(rows: list[tuple[str, dict]]) -> dict:
    """A series in one block: how many images at each status, the worst status, and the worst image's sentence.
    ``rows``: (image name, report or its short form) in order; the first of the worst is named."""
    counts = {k: sum(1 for _n, r in rows if r["status"] == k) for k in (OK, WARN, BAD, NOT_CHECKED)}
    out = {"format": "kdic exposure_check_summary 1", "n_images": len(rows), "counts": counts,
           "status": NOT_CHECKED, "worst_image": None, "advice": "Exposure not checked: no image."}
    if rows:
        name, worst = max(rows, key=lambda nr: _RANK[nr[1]["status"]])
        out.update(status=worst["status"], worst_image=name, advice=worst["advice"])
    return out
