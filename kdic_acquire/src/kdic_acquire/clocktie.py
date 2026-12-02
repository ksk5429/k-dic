"""The PC-to-DAQ clock tie (D-59c; R_DAQ section 3.3, H1; 55's R4 and R8).

The host writes the reserved DO line high and low, stamping QPC before and after each write (a marker bracket).
The line is wired to the reserved AI channel, so each write appears as an edge in the AI copy on the DAQ clock.
This module finds those edges (sample index plus fraction: observations), links each to its marker by the place
its write's host bracket gives it (never by file order, and only where one link is possible: ruling 230), and fits
host = epoch + (1 + rate) * t_daq to the active-edge pairs with residuals and uncertainty.

The fit is a health view for the operator and for ``kdic-acquire verify``. Records hold observations only (V13):
no fitted offset, rate or mapped time is written into a record (spec Q3, recommendation A).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TTL_THRESHOLD_V = 1.4  # between the TTL input levels (0.8 V low, 2.0 V high)
MIN_EDGE_GAP_SAMPLES = 3  # crossings closer than this are one edge (bounce or noise at the threshold)
PAIR_WINDOW_S = 0.25  # the most the clocks' rate difference may move an edge from where its bracket puts it
SAMPLE_SLACK = 3.0  # samples: an edge time is known to one sample period and two are compared, plus one
RATE_SLACK = 1e-3  # host and DAQ seconds differ by far less than this fraction (crystals: tens of ppm)
OUTSIDE_K = 3.0  # "outside its bracket" allows the fitted line this many of its own standard uncertainties


@dataclass(frozen=True)
class Edge:
    index: int  # the crossing lies between sample index and index + 1 of the AI copy
    fraction: float  # in [0, 1): position of the crossing between those two samples
    edge: str  # active (rising) | inactive (falling)


@dataclass(frozen=True)
class Marker:
    seq: int
    edge: str
    lo: int  # host_mono ns just before the DO write
    hi: int  # host_mono ns just after it


@dataclass(frozen=True)
class Pair:
    marker_seq: int
    t_daq_s: float
    lo_ns: int
    hi_ns: int


@dataclass(frozen=True)
class PairResult:
    pairs: tuple[Pair, ...]
    missing: tuple[int, ...]
    unpaired_edges: tuple[Edge, ...]
    links: dict = field(default_factory=dict)  # (marker seq, edge) -> Edge
    ambiguous: tuple[tuple[int, str], ...] = ()  # (marker seq, edge): more than one link was possible, none made
    contested_edges: tuple[Edge, ...] = ()  # the unlinked edges that an ambiguous marker could own


class TieUnavailable(Exception):
    """No tie fit can be made; the message says why."""


def channel_offset_s(scan_index: int, *, conv_rate_hz: float, sample_to_convert_s: float = 0.0,
                     start_delay_s: float = 0.0) -> float:
    """Time of a channel's conversion after the AI start trigger within scan 0 (R_DAQ section 2.2; 55's R4)."""
    return float(start_delay_s) + float(sample_to_convert_s) + scan_index / float(conv_rate_hz)


def to_volts(codes: np.ndarray, coeffs: tuple[float, ...]) -> np.ndarray:
    """Raw codes to volts with the device's polynomial scaling coefficients (c0 + c1 x + ...)."""
    x = np.asarray(codes, dtype=np.float64)
    out = np.zeros_like(x)
    for power, c in enumerate(coeffs):
        out += c * x ** power
    return out


def detect_edges(codes: np.ndarray, coeffs: tuple[float, ...], threshold_v: float = TTL_THRESHOLD_V,
                 first_index: int = 0) -> list[Edge]:
    v = to_volts(codes, coeffs)
    above = v > threshold_v
    idx = np.flatnonzero(above[1:] != above[:-1])
    edges: list[Edge] = []
    last = -10 * MIN_EDGE_GAP_SAMPLES
    for k in idx:
        if k - last < MIN_EDGE_GAP_SAMPLES:
            continue
        last = int(k)
        a, b = v[k], v[k + 1]
        # The fraction is taken at the mid-level of the local levels before and after the edge, so that a sharp
        # step (the DO line switches in ns) reads as the midpoint between the two samples: unbiased, with a
        # rectangular error of one sample period (sd T / sqrt(12)), whatever the detection threshold.
        before = float(np.median(v[max(0, k - 4):k + 1]))
        after = float(np.median(v[k + 1:k + 6]))
        mid = (before + after) / 2.0
        frac = (mid - a) / (b - a) if b != a else 0.0
        edges.append(Edge(int(k) + first_index, float(min(max(frac, 0.0), np.nextafter(1.0, 0.0))),
                          "active" if b > a else "inactive"))
    return edges


def _place(m: Marker, anchor: tuple[int, int, float], fs_hz: float, window_s: float) -> tuple[float, float]:
    """Where marker ``m``'s edge can lie on the DAQ clock, given an anchor (host lo, host hi, DAQ time). Each edge
    lies inside its write's host bracket, so two edges are apart by the distance of their brackets, give or take
    the sampling of the two edge times and the clocks' rate difference over that distance."""
    lo, hi = (m.lo - anchor[1]) / 1e9, (m.hi - anchor[0]) / 1e9
    slack = SAMPLE_SLACK / fs_hz + min(RATE_SLACK * max(abs(lo), abs(hi)), window_s)
    return anchor[2] + lo - slack, anchor[2] + hi + slack


def pair_markers(markers: list[Marker], edges: list[Edge], *, start_bracket: tuple[int, int], fs_hz: float,
                 edge_offset_s: float, window_s: float = PAIR_WINDOW_S) -> PairResult:
    """Link markers to edges one to one, in marker order, and only where the link is the only one possible
    (ruling 230, F15: markers lie as close as two pulses, so the nearest edge within a window is not the marker's).

    The place of a marker's edge follows from host brackets (``_place``): from the AI-start bracket (DAQ t = 0)
    first, then from the last link made. A marker is linked when exactly one edge later than the last linked one
    lies in its place and that edge lies in no other unlinked marker's place. With no edge there the marker is
    missing; with more than one, or with an edge another marker could own, it is ambiguous and no link is made.
    Only a link moves the anchor, so a missing or refused marker changes nothing for the markers after it, and a
    link lies where its own bracket puts it, so it cannot carry the next marker to a neighbour's edge."""
    pairs, missing, ambiguous, links, used, contested = [], [], [], {}, set(), set()
    for kind in ("active", "inactive"):
        times = sorted(((e.index + e.fraction) / fs_hz + edge_offset_s, i) for i, e in enumerate(edges)
                       if e.edge == kind)
        t_arr = np.array([t for t, _ in times], dtype=np.float64)
        ms = sorted((m for m in markers if m.edge == kind), key=lambda m: m.lo)
        anchor, first_edge, first_marker = (start_bracket[0], start_bracket[1], 0.0), 0, 0
        for k, m in enumerate(ms):
            lo, hi = _place(m, anchor, fs_hz, window_s)
            inside = range(max(int(np.searchsorted(t_arr, lo, side="left")), first_edge),
                           int(np.searchsorted(t_arr, hi, side="right")))
            if len(inside) == 0:
                if kind == "active":
                    missing.append(m.seq)
                continue
            t_e = float(t_arr[inside[0]])
            shared = len(inside) > 1
            for step in (1, -1):  # the unlinked markers after and before this one, nearest first
                j = k + step
                while first_marker <= j < len(ms):
                    o_lo, o_hi = _place(ms[j], anchor, fs_hz, window_s)
                    if not o_lo <= t_e <= o_hi:
                        break  # places follow the markers' order: the markers beyond are further still
                    shared, j = True, j + step
            if shared:
                ambiguous.append((m.seq, kind))
                contested.update(times[j][1] for j in inside)
                continue
            ei = times[inside[0]][1]
            used.add(ei)
            links[(m.seq, kind)] = edges[ei]
            anchor, first_edge, first_marker = (m.lo, m.hi, t_e), inside[0] + 1, k + 1
            if kind == "active":
                pairs.append(Pair(m.seq, t_e, m.lo, m.hi))
    unpaired = tuple(e for i, e in enumerate(edges) if i not in used and e.edge == "active")
    return PairResult(tuple(pairs), tuple(missing), unpaired, links, tuple(ambiguous),
                      tuple(e for i, e in enumerate(edges) if i in contested and i not in used))


@dataclass(frozen=True)
class TieFit:
    epoch_ns: float  # host_mono time of DAQ t = 0 (the AI start trigger)
    rate_ppm: float  # host seconds per DAQ second minus 1, in ppm
    sigma_epoch_ns: float
    sigma_rate_ppm: float
    n: int
    residuals_ns: tuple[float, ...]
    rms_ns: float
    max_abs_ns: float
    n_outside: int
    outside_seqs: tuple[int, ...]
    birge: float
    t_ref_s: float
    _a_ref: float  # host at t_ref, relative to _h0
    _h0: int
    _b: float  # host ns per DAQ s
    _cov: tuple[float, float, float]  # var(a_ref), var(b), cov(a_ref, b)

    def host_to_daq(self, t_host_ns: int) -> tuple[float, float]:
        """A host time on the DAQ clock, with its standard uncertainty from the fit (s)."""
        rel = float(t_host_ns - self._h0) - self._a_ref
        t = self.t_ref_s + rel / self._b
        x = t - self.t_ref_s
        var_a, var_b, cov_ab = self._cov
        sigma_host = math.sqrt(max(var_a + x * x * var_b + 2 * x * cov_ab, 0.0))
        return t, sigma_host / self._b

    def to_dict(self) -> dict:
        return {"epoch_ns": self.epoch_ns, "rate_ppm": self.rate_ppm, "sigma_epoch_ns": self.sigma_epoch_ns,
                "sigma_rate_ppm": self.sigma_rate_ppm, "n_pairs": self.n, "residual_rms_us": self.rms_ns / 1e3,
                "residual_max_abs_us": self.max_abs_ns / 1e3, "n_outside_bracket": self.n_outside,
                "outside_marker_seqs": list(self.outside_seqs), "birge_ratio": self.birge,
                "label": "health view; not calibrated (D-74a): this build computes no image time on the DAQ clock"}


def fit_tie(pairs: list[Pair] | tuple[Pair, ...], *, quant_s: float, tick_ns: float) -> TieFit:
    """Weighted least squares of the bracket centres against the edge times; each centre's standard uncertainty
    is the bracket width / sqrt(12) with the edge quantisation and the QPC tick added; the covariance is scaled
    by the Birge ratio squared when the scatter exceeds it."""
    pairs = list(pairs)
    if len(pairs) < 2:
        raise TieUnavailable(f"a tie fit needs at least 2 marker pairs; the record has {len(pairs)}")
    h0 = pairs[0].lo_ns
    t = np.array([p.t_daq_s for p in pairs], dtype=np.float64)
    y = np.array([(p.lo_ns - h0) + (p.hi_ns - p.lo_ns) / 2.0 for p in pairs], dtype=np.float64)
    half = np.array([(p.hi_ns - p.lo_ns) / 2.0 for p in pairs], dtype=np.float64)
    sig2 = (2 * half) ** 2 / 12.0 + (1e9 * quant_s) ** 2 + tick_ns ** 2 / 12.0
    w = 1.0 / np.maximum(sig2, 1.0)
    t_ref = float(np.average(t, weights=w))
    x = t - t_ref
    s, sx, sxx = w.sum(), (w * x).sum(), (w * x * x).sum()
    sy, sxy = (w * y).sum(), (w * x * y).sum()
    det = s * sxx - sx * sx
    if det <= 0:
        raise TieUnavailable("the marker edges do not span any DAQ time")
    b = (s * sxy - sx * sy) / det
    a_ref = (sy - b * sx) / s
    resid = y - (a_ref + b * x)
    dof = len(pairs) - 2
    chi2 = float((w * resid * resid).sum())
    birge = math.sqrt(chi2 / dof) if dof > 0 else 1.0
    scale = max(1.0, birge * birge)
    var_a, var_b, cov_ab = sxx / det * scale, s / det * scale, -sx / det * scale
    epoch = a_ref - b * t_ref
    var_epoch = var_a + t_ref * t_ref * var_b - 2 * t_ref * cov_ab
    # A correct pair's residual is bounded by its bracket half-width, the edge quantisation half-width, the tick
    # and 1 ns (integer stamps), plus the fitted line's own error at that point, allowed up to OUTSIDE_K sd (C6).
    line_sd = np.sqrt(np.maximum(var_a + x * x * var_b + 2 * x * cov_ab, 0.0))
    allowed = half + 1e9 * quant_s * math.sqrt(3.0) + tick_ns + 1.0 + OUTSIDE_K * line_sd
    outside = tuple(p.marker_seq for p, r, lim in zip(pairs, resid, allowed) if abs(r) > lim)
    return TieFit(epoch_ns=float(h0 + epoch), rate_ppm=float((b / 1e9 - 1.0) * 1e6), sigma_epoch_ns=math.sqrt(var_epoch),
                  sigma_rate_ppm=math.sqrt(var_b) / 1e9 * 1e6, n=len(pairs),
                  residuals_ns=tuple(float(r) for r in resid), rms_ns=float(np.sqrt(np.mean(resid ** 2))),
                  max_abs_ns=float(np.max(np.abs(resid))), n_outside=len(outside), outside_seqs=outside,
                  birge=birge, t_ref_s=t_ref, _a_ref=float(a_ref), _h0=h0, _b=float(b),
                  _cov=(float(var_a), float(var_b), float(cov_ab)))


def bracket_stats(markers: list[Marker]) -> dict:
    widths = np.array([m.hi - m.lo for m in markers], dtype=np.float64) / 1e3
    if widths.size == 0:
        return {"n": 0}
    return {"n": int(widths.size), "min_us": float(widths.min()), "median_us": float(np.median(widths)),
            "p95_us": float(np.percentile(widths, 95)), "max_us": float(widths.max())}
