# Adapted from figkit/cvd.py (42_figure_generator_v2, session 42, commit 9670f31), itself ported from
# 30_design_system qa/cvd_sim.py; copied under BSD-3 with the author's grant D-76d (2026-10-26); figkit is
# BSD 3-Clause, (c) 2026 Kyeong-Sun Kim (figkit commit 3f2ddfd). The code below this header is figkit's, unchanged
# (spec 004, lane FIG); its docstring keeps figkit's sources. The no-value fill's distance and min_de00 = 10 under
# deutan and protan are engine conventions, not standards; only WCAG 3:1 is a standard.
#
# figkit's notice (BSD 3-Clause License, kept under its clause 1):
#
# Copyright (c) 2026, Kyeong-Sun Kim
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Colour-vision-deficiency, greyscale and contrast checks for categorical palettes.

Ported on 2026-10-13 from 30_design_system\\academic_engineering_design_system\\qa\\cvd_sim.py
(the slide design system), without its CLI and gallery. What it computes:
- CVD simulation after Machado, Oliveira & Fernandes (2009), IEEE TVCG 15(6):1291-1298, severity 1.0
  matrices from the authors' page, applied to linear RGB (sRGB decoded) and re-encoded. Tritan is
  indicative only (not validated with tritanopes by the authors).
- CIELAB (D65) and CIEDE2000 (Sharma, Wu & Dalal 2005), checked by `selftest()` against the published pairs.
- WCAG relative luminance and contrast ratio (SC 1.4.11 asks at least 3:1 for graphical objects).
- Greyscale proxy: CIELAB L* spacing.

`check_palette(hexes)` returns the numbers and a verdict. The CVD threshold is an engine convention
(min_de00 = 10 under deutan and protan simulation); the WCAG 3:1 floor is the standard's.

Provenance: adapted from figkit's cvd.py (session 42), itself ported from qa/cvd_sim.py of the slide design
system; copied under BSD 3-Clause with the author's grant D-76d (2026-10-26). The code is figkit's, unchanged
(spec 004, lane FIG); the comment header above this docstring names the commits and keeps figkit's notice. This
paragraph is not figkit's: it was added so that every figure module has its Provenance paragraph.
"""
from __future__ import annotations

import itertools

import numpy as np

MACHADO_1_0 = {
    "protan": np.array([[0.152286, 1.052583, -0.204868],
                        [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779],
                        [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]]),
}
D65_WHITE = np.array([0.95047, 1.0, 1.08883])
SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])


def hex_to_rgb(hexes) -> np.ndarray:
    out = []
    for h in hexes:
        h = h.strip().lstrip("#")
        if len(h) != 6:
            raise ValueError(f"bad hex colour: {h!r}")
        out.append([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])
    return np.array(out, dtype=float)


def rgb_to_hex(rgb: np.ndarray) -> list[str]:
    q = np.clip(np.round(np.asarray(rgb) * 255), 0, 255).astype(int)
    return ["#%02X%02X%02X" % tuple(c) for c in q]


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def simulate(rgb: np.ndarray, kind: str) -> np.ndarray:
    """sRGB as seen under `kind` in {normal, protan, deutan, tritan, grey}."""
    if kind == "normal":
        return np.asarray(rgb, dtype=float)
    lin = srgb_to_linear(rgb)
    if kind == "grey":
        y = lin @ SRGB_TO_XYZ[1]
        return linear_to_srgb(np.repeat(y[:, None], 3, axis=1))
    return linear_to_srgb(lin @ MACHADO_1_0[kind].T)


def relative_luminance(rgb: np.ndarray) -> np.ndarray:
    return srgb_to_linear(rgb) @ SRGB_TO_XYZ[1]


def contrast_ratio(rgb: np.ndarray, bg_hex: str = "#FFFFFF") -> np.ndarray:
    y = relative_luminance(rgb)
    yb = relative_luminance(hex_to_rgb([bg_hex]))[0]
    hi, lo = np.maximum(y, yb), np.minimum(y, yb)
    return (hi + 0.05) / (lo + 0.05)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    xyz = srgb_to_linear(rgb) @ SRGB_TO_XYZ.T / D65_WHITE
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 (kL = kC = kH = 1), vectorised; Sharma, Wu & Dalal (2005)."""
    L1, a1, b1 = np.atleast_2d(lab1).T
    L2, a2, b2 = np.atleast_2d(lab2).T
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cbar7 = ((C1 + C2) / 2) ** 7
    G = 0.5 * (1 - np.sqrt(Cbar7 / (Cbar7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0.0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hsum = h1p + h2p
    hbp = np.where(np.abs(h1p - h2p) > 180, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2), hsum / 2)
    hbp = np.where(C1p * C2p == 0, hsum, hbp)
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dtheta = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def min_pairwise_de(rgb: np.ndarray) -> tuple[float, tuple[int, int]]:
    lab = rgb_to_lab(rgb)
    pairs = list(itertools.combinations(range(len(rgb)), 2))
    d = ciede2000(lab[[i for i, _ in pairs]], lab[[j for _, j in pairs]])
    k = int(np.argmin(d))
    return float(d[k]), pairs[k]


def evaluate(hexes: list[str], bg: str = "#FFFFFF") -> dict:
    rgb = hex_to_rgb(hexes)
    row = {"n": len(hexes)}
    for kind in ("normal", "deutan", "protan", "tritan"):
        if len(hexes) > 1:
            de, pair = min_pairwise_de(simulate(rgb, kind))
        else:
            de, pair = float("nan"), (0, 0)
        row[f"de_{kind}"], row[f"pair_{kind}"] = de, (hexes[pair[0]], hexes[pair[1]])
    L = np.sort(rgb_to_lab(rgb)[:, 0])
    row["min_dL_grey"] = float(np.min(np.diff(L))) if len(L) > 1 else float("nan")
    row["L_range"] = float(L[-1] - L[0])
    cr = contrast_ratio(rgb, bg)
    row["min_contrast_bg"] = float(cr.min())
    row["n_below_3to1"] = int((cr < 3.0).sum())
    row["worst_cvd"] = min(row["de_deutan"], row["de_protan"])
    row["simulated"] = {k: rgb_to_hex(simulate(rgb, k)) for k in ("deutan", "protan", "tritan", "grey")}
    return row


def check_palette(hexes: list[str], bg: str = "#FFFFFF", min_de00: float = 10.0, min_contrast: float = 3.0,
                  min_dL_grey: float = 10.0) -> dict:
    """Verdict on a categorical palette: CVD separation, contrast against the background, greyscale spacing."""
    r = evaluate(hexes, bg)
    problems, warnings = [], []
    if r["n"] > 1 and r["worst_cvd"] < min_de00:
        problems.append(f"worst CVD dE00 {r['worst_cvd']:.1f} < {min_de00:g} (pair {r['pair_deutan']})")
    if r["n_below_3to1"]:
        problems.append(f"{r['n_below_3to1']} colour(s) below {min_contrast:g}:1 against {bg}")
    if r["n"] > 1 and r["min_dL_grey"] < min_dL_grey:
        # Hue-separated pairs can share a lightness (dense #176D9C / medium-dense #C35320: dL* 5.8). A
        # greyscale print then needs the second channel (marker, line style, hatch, position); warn, not fail.
        warnings.append(f"greyscale L* spacing {r['min_dL_grey']:.1f} < {min_dL_grey:g}: carry identity by a "
                        "second channel as well as colour")
    return {"ok": not problems, "problems": problems, "warnings": warnings, **r}


def report(colors: list[str], bg: str = "#FFFFFF", **thresholds) -> dict:
    """Interface for figkit.verify: `check_palette` plus a one-line summary string.

    Keys: ok, problems, warnings, de_normal/deutan/protan/tritan (min pairwise CIEDE2000 under each
    simulation), pair_*, min_dL_grey, L_range, min_contrast_bg, n_below_3to1, worst_cvd, simulated, summary."""
    r = check_palette(list(colors), bg, **thresholds)
    r["summary"] = (f"n={r['n']} dE00 normal {r['de_normal']:.1f} deutan {r['de_deutan']:.1f} protan "
                    f"{r['de_protan']:.1f} tritan {r['de_tritan']:.1f}; grey dL* {r['min_dL_grey']:.1f}; "
                    f"min contrast {r['min_contrast_bg']:.2f}:1; " + ("PASS" if r["ok"] else "FAIL")
                    + (" with warnings" if r["warnings"] else ""))
    return r


SHARMA_PAIRS = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
    ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
    ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
    ((50.0, 2.5, 0.0), (61.0, -5.0, 29.0), 22.8977),
    ((50.0, 2.5, 0.0), (56.0, -27.0, -3.0), 31.9030),
    ((50.0, 2.5, 0.0), (58.0, 24.0, 15.0), 19.4535),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
]


def selftest() -> bool:
    """CIEDE2000 against the Sharma pairs; white, black and grey invariant under every simulation;
    contrast(black, white) = 21; L*(white) = 100."""
    ok = True
    for a, b, ref in SHARMA_PAIRS:
        got = float(ciede2000(np.array([a]), np.array([b]))[0])
        sym = float(ciede2000(np.array([b]), np.array([a]))[0])
        ok &= abs(got - ref) < 5e-4 and abs(got - sym) < 1e-9
    wb = hex_to_rgb(["#FFFFFF", "#000000", "#808080"])
    for kind in MACHADO_1_0:
        sim = simulate(wb, kind)
        ok &= bool(np.allclose(sim[:2], wb[:2], atol=2 / 255) and np.ptp(sim[2]) < 3 / 255)
    cr = float(contrast_ratio(hex_to_rgb(["#000000"]), "#FFFFFF")[0])
    lw = float(rgb_to_lab(hex_to_rgb(["#FFFFFF"]))[0, 0])
    ok &= abs(cr - 21) < 1e-4 and abs(lw - 100) < 1e-3
    return bool(ok)
