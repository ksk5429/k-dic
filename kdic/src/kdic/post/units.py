"""The unit a result states displacement in: mm when the run has an image scale, px beside; px, said plainly, when
it has none (RQ6 (d); D-166c: "in results i want not as px but as mm for displacement"; KR-103).

Provenance: written by the TRAIN8 RQ6 builder from D-166c, D-166d and KR-103 ("with s_x and s_y given separately,
every mm value uses its own axis's scale"); no oracle or third-party code.

One owner of the words every export, figure note and report repeats (`displacement_statement`) and of the derived
mm columns (`mm_columns`). The record itself (kdic-refresults/2) stays in px: mm = px / (px per mm) is derived, by
each component's own axis, and strain is a ratio of lengths and has no unit.
"""
from __future__ import annotations

import numpy as np

NO_SCALE = ("px (no image scale in this run, so mm is not stated; give one with k-dic scale and "
            "k-dic analyse --scale FILE)")
STRAIN_UNIT = "strain has no unit (a ratio of lengths)"
MM_ORDER = ("x", "y", "u", "v", "sigma_u", "sigma_v")


def _field(scale, name):
    return scale.get(name) if isinstance(scale, dict) else getattr(scale, name, None)


def factors(scale) -> tuple[float, float] | None:
    """(px per mm along x, along y), or None without a scale. `scale`: a settings Scale or its document dict."""
    if scale is None:
        return None
    return float(_field(scale, "px_per_mm_x")), float(_field(scale, "px_per_mm_y"))


def displacement_statement(scale) -> tuple[str, str]:
    """(unit, sentence): ("mm", "mm (u_mm = u_px / s_x, ...; source ...); px beside") or ("px", NO_SCALE)."""
    f = factors(scale)
    if f is None:
        return "px", NO_SCALE
    sx, sy = f
    note = _field(scale, "note")
    source = f"source {_field(scale, 'source')}" + ("" if note is None else f": {note}")
    u = [_field(scale, "u_x"), _field(scale, "u_y")]
    unc = "uncertainty not given" if any(v is None for v in u) else f"uncertainty {u[0]:g}, {u[1]:g} px/mm"
    return "mm", (f"mm (u_mm = u_px / {sx:g}, v_mm = v_px / {sy:g}; image scale {sx:g} px/mm (x), {sy:g} px/mm (y), "
                  f"{unc}; {source}); px beside")


def mm_columns(arrays, scale) -> dict[str, np.ndarray]:
    """The derived mm columns of the arrays present, in a fixed order: x_mm, y_mm, u_mm, v_mm, sigma_u_mm,
    sigma_v_mm, cov_uv_mm2; {} without a scale. x, u and sigma_u use the x scale, y, v and sigma_v the y scale."""
    f = factors(scale)
    if f is None:
        return {}
    sx, sy = f
    div = dict(zip(MM_ORDER, (sx, sy, sx, sy, sx, sy)))
    out = {f"{k}_mm": np.asarray(arrays[k]) / div[k] for k in MM_ORDER if k in arrays}
    if "cov_uv" in arrays:
        out["cov_uv_mm2"] = np.asarray(arrays["cov_uv"]) / (sx * sy)
    return out
