"""The offline part of the clock-tie output bring-up (D-69c): the edges on the AI copy of the tie line, linked to
their writes by predicted time, the level of every plateau, and the host-DAQ tie fit (``clocktie``; health view).

The level bands come from NI's USB-6212 Specifications (HTML, "Digital Output Characteristics", Figures 6 and 7):
with no load the high level starts at about 4.5 V (55 C, Vdd 4.5 V), 5.0 V (25 C, Vdd 5.0 V) and 5.5 V (0 C, Vdd
5.5 V), and the low level at 0 V. Here the load is the 50 kOhm (20 kOhm minimum) pull-down and the AI input
(>10 GOhm): at most 0.28 mA, about 10 mV on those curves. The margins cover that, the AI's few-mV accuracy on
+-10 V and the reading of the curves.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import clocktie as ct

HIGH_BAND_V = (4.3, 5.6)
LOW_BAND_V = (-0.2, 0.2)
BAND_SOURCE = ("NI USB-6212 Specifications (https://www.ni.com/docs/en-US/bundle/usb-6212-specs/page/specs.html), "
               "Digital Output Characteristics, Figure 6 (Ioh versus Voh) and Figure 7 (Iol versus Vol)")
SETTLE_SAMPLES = 3  # samples after an edge left out of its plateau
GUARD_SAMPLES = 2  # samples before the next edge left out of a plateau


def band(level: bool) -> tuple[float, float]:
    return HIGH_BAND_V if level else LOW_BAND_V


def plateaus(v: np.ndarray, edges: list[ct.Edge]) -> list[dict]:
    """The median level after each edge, up to the next one, and whether it is in the band the edge leads to."""
    out = []
    for k, e in enumerate(edges):
        end = edges[k + 1].index + 1 - GUARD_SAMPLES if k + 1 < len(edges) else v.size
        seg = v[e.index + 1 + SETTLE_SAMPLES:end]
        high = e.edge == "active"
        lo, hi = band(high)
        med = float(np.median(seg)) if seg.size else None
        out.append({"edge_index": k, "sample_index": e.index, "edge": e.edge, "expected": "high" if high else "low",
                    "n_samples": int(seg.size), "median_v": med, "in_band": med is not None and lo <= med <= hi})
    return out


def _fit(markers: list[ct.Marker], res: ct.PairResult, rate: float, off: float, tick_ns: float) -> dict:
    pairs = [ct.Pair(2 * m.seq + (m.edge == "inactive"), (e.index + e.fraction) / rate + off, m.lo, m.hi)
             for m in markers if (e := res.links.get((m.seq, m.edge))) is not None]
    quant_s = 1.0 / (rate * math.sqrt(12.0))
    tie = {"edges_used": "rising and falling, each with its own write bracket", "n_writes": len(markers),
           "bracket_stats": ct.bracket_stats(markers), "edge_quantisation_sd_us": quant_s * 1e6}
    try:
        fit = ct.fit_tie(sorted(pairs, key=lambda p: p.lo_ns), quant_s=quant_s, tick_ns=tick_ns)
    except ct.TieUnavailable as exc:
        return dict(tie, status="not provided", reason=str(exc), ok=False)
    return dict(tie, status="ok", fit=fit.to_dict(), ok=fit.n_outside == 0 and fit.n == len(markers))


def analyse(codes: np.ndarray, coeffs: tuple, tie_k: int, rb: dict[str, Any], markers: list[ct.Marker],
            start_bracket: tuple[int, int], tick_ns: float) -> dict:
    """Edges (expected, found, missing, extra, the table), plateaus and the tie fit of one bring-up's AI copy."""
    v = ct.to_volts(codes, coeffs)
    edges = ct.detect_edges(codes, coeffs)
    off = ct.channel_offset_s(tie_k, conv_rate_hz=rb["ai_conv_rate_hz"], sample_to_convert_s=rb["sample_to_convert_s"],
                              start_delay_s=rb["start_delay_s"])
    res = ct.pair_markers(markers, edges, start_bracket=start_bracket, fs_hz=rb["rate_hz"], edge_offset_s=off)
    linked = {(e.index, e.edge): key for key, e in res.links.items()}
    missing = [{"marker_seq": m.seq, "edge": m.edge} for m in markers if (m.seq, m.edge) not in res.links]
    plats = plateaus(v, edges)
    table = [{"sample_index": e.index, "fraction": e.fraction, "edge": e.edge,
              "t_daq_s": (e.index + e.fraction) / rb["rate_hz"] + off, "marker": linked.get((e.index, e.edge)),
              "plateau_median_v": p["median_v"], "plateau_in_band": p["in_band"]} for e, p in zip(edges, plats)]
    extra = [dict(t, marker=None) for t in table if t["marker"] is None]
    return {"edges": {"expected": len(markers), "found": len(edges), "missing": missing, "extra": extra,
                      "table": table, "edge_offset_s": off},
            "plateaus": plats, "tie": _fit(markers, res, rb["rate_hz"], off, tick_ns)}
