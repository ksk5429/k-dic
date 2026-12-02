"""The measurement-design calculator of `k-dic design` (KR-205, KR:1751-1767; KR-085's design text, KR:884; plan S9
part D, D1 and D2). It needs no image and no correlation.

Relations (iDICs GPG Ed. 2; thin-lens theory, "not exact ... close enough to use for setting up DIC", GPG2:6015-6020):
- detector width L_CS = pixel count x pixel pitch (GPG2:6050-6055);
- FOV from SOD, Eqn. B.1: L_FOV = L_CS (L_SOD - L_FL) / L_FL; SOD from FOV, Eqn. B.2: L_SOD = L_FL (L_FOV / L_CS + 1);
- image scale S = image width [px] / L_FOV [px/mm] (Tip 2.35);
- DOF, Eqn. B.3: L_DOF ~ 2 F_s L_c (L_SOD / L_FL)^2, with the circle of confusion L_c = the pixel pitch (GPG2:6100-6110);
- physical feature size, Eqn. 2.3: L_physical = L_image / S, for the 3-5 px optimum (GPG2 sec. 2.3.2.1);
- false strain, Eqn. 2.1c: d1 / (d1 + delta) - 1 at d1 = SOD (design.out_of_plane, the one owner, KR-085);
- motion blur, Eqn. 2.2: blur [px] = velocity [mm/s] x S [px/mm] x exposure [s], solved for the exposure;
- acquisition rate (Example 2.3): at least 2 x the oscillation frequency (Nyquist-Shannon), 5-10 x suggested; the
  inter-frame motion starting point is half the subset, so the minimum rate is velocity / (subset / 2 / S).

Units: lengths in mm, pixel pitch in um, speed in mm/s, frequency in Hz, strain targets and the expected QOI in
microstrain. A Design is frozen; `text()` is the command's output and `to_dict()` its `--json` document
(`kdic-design/1`).

Provenance: written from KDIC_REQUIREMENTS.md KR-205 and KR-085 and the GPG2 text they cite (Appendix B, GPG2:6010-6127;
Example 2.1, E2p:1635-1711; Example 2.3 and Tip 2.10, E2p:2028-2146; Tip 2.35 and Table 2.2, E2p:2989-3030). No
third-party code.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from typing import Any

from kdic.design.out_of_plane import false_strain

__all__ = ["BLUR_THRESHOLDS_PX", "FEATURE_PX", "RATE_FACTORS", "SCHEMA", "THIN_LENS_LIMIT", "Design", "calculate"]

SCHEMA = "kdic-design/1"
FEATURE_PX = (3, 5)                  # [lit] optimum pattern feature size 3-5 px (GPG2 sec. 2.3.2.1, E2p:2961-2963)
BLUR_THRESHOLDS_PX = (0.01, 0.1, 0.3)  # [lit] Tip 2.10 (E2p:2125-2131): the ~0.01 px noise floor; 0.1-0.3 px
NYQUIST_FACTOR = 2                   # [lit] Example 2.3 (E2p:2059-2063): at least 2 x the oscillation frequency
RATE_FACTORS = (5, 10)               # [lit] Example 2.3 (E2p:2066-2067): 5-10 x suggested
HALF_SUBSET = 0.5                    # [lit] Example 2.3 (E2p:2089-2091): about half the subset per frame
THIN_LENS_LIMIT = 2.0                # [lit] GPG2:6018-6020: FOV at or below twice the detector size
MICRO = 1e6                          # strain -> microstrain

OUT_OF_PLANE_ADVICE = (
    "stereo-DIC is recommended over 2D-DIC for all tests if possible (GPG2 Caution 2.1, E2p:1595-1596)",
    "for small out-of-plane translations a bi-telecentric lens mitigates the error (GPG2 Rec. 2.4); otherwise use a "
    "long focal length to maximise the SOD (Example 2.1)",
    "out-of-plane rotations and large out-of-plane translations still cause errors in 2D-DIC, with a telecentric "
    "lens too (GPG2 Rec. 2.4)",
)


def _real(name: str, value, *, positive: bool = True, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out}")
    if positive and not (out > 0.0 or (allow_zero and out == 0.0)):
        raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {out}")
    return out


def _count(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 1:
        raise ValueError(f"{name} must be a whole number >= 1, got {value!r}")
    return int(value)


def _optional(name: str, value, **kw) -> float | None:
    return None if value is None else _real(name, value, **kw)


@dataclass(frozen=True)
class Design:
    """Every input and output of one `k-dic design` call (KR-205)."""
    pixels: tuple[int, int]
    pitch_um: float
    focal_mm: float
    f_number: float
    fov_given: bool
    sod_given: bool
    detector_mm: tuple[float, float]
    fov_mm: tuple[float, float]
    sod_mm: float
    scale_px_per_mm: float
    dof_mm: float
    feature_mm: dict[int, float]
    feature_input_mm: float | None
    feature_px: float | None
    dz_mm: float | None
    rotation_deg: float | None
    false_strain: float | None
    floor_target: float | None
    false_strain_vs_floor: float | None
    expected_qoi: float | None
    false_strain_vs_qoi: float | None
    speed_mm_s: float | None
    max_exposure_s: dict[float, float]
    freq_hz: float | None
    min_rate_nyquist_hz: float | None
    suggested_rate_hz: tuple[float, float] | None
    subset: int | None
    max_motion_mm: float | None
    min_rate_half_subset_hz: float | None
    warnings: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {"schema": SCHEMA}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, dict):
                value = {str(k): v for k, v in value.items()}
            elif isinstance(value, tuple):
                value = list(value)
            doc[name] = value
        return doc

    def text(self) -> str:
        return design_text(self)


def _geometry(pixels, pitch_um, focal_mm, fov_mm, sod_mm):
    width_px, height_px = pixels
    detector = (width_px * pitch_um / 1000.0, height_px * pitch_um / 1000.0)
    if (fov_mm is None) == (sod_mm is None):
        raise ValueError("give exactly one of fov_mm (the FOV width) and sod_mm (the stand-off distance)")
    if fov_mm is not None:
        fov_w = _real("fov_mm", fov_mm)
        sod = focal_mm * (fov_w / detector[0] + 1.0)                            # Eqn. B.2
    else:
        sod = _real("sod_mm", sod_mm)
        if sod <= focal_mm:
            raise ValueError(f"sod_mm ({sod}) must exceed the focal length focal_mm ({focal_mm}) (Eqn. B.1)")
        fov_w = detector[0] * (sod - focal_mm) / focal_mm                       # Eqn. B.1
    return detector, (fov_w, fov_w * height_px / width_px), sod


def _pixels(pixels) -> tuple[int, int]:
    if not isinstance(pixels, (tuple, list)) or len(pixels) != 2:
        raise ValueError(f"pixels must be (width, height), got {pixels!r}")
    return _count("pixels width", pixels[0]), _count("pixels height", pixels[1])


def calculate(*, pixels, pitch_um, focal_mm, f_number, fov_mm=None, sod_mm=None, dz_mm=None, rotation_deg=None,
              speed_mm_s=None, freq_hz=None, subset=None, floor_target=None, expected_qoi=None, feature_mm=None,
              blur_px=None) -> Design:
    """The KR-205 design for one camera, lens and test (see the module text for the relations and units)."""
    px = _pixels(pixels)
    pitch = _real("pitch_um", pitch_um)
    focal = _real("focal_mm", focal_mm)
    f_num = _real("f_number", f_number)
    detector, fov, sod = _geometry(px, pitch, focal, fov_mm, sod_mm)
    scale = px[0] / fov[0]
    dof = 2.0 * f_num * (pitch / 1000.0) * (sod / focal) ** 2                   # Eqn. B.3, L_c = pitch
    dz = _optional("dz_mm", dz_mm, positive=False)
    rot = _optional("rotation_deg", rotation_deg, positive=False)
    speed = _optional("speed_mm_s", speed_mm_s, allow_zero=True)
    freq = _optional("freq_hz", freq_hz)
    sub = None if subset is None else _count("subset", subset)
    target = _optional("floor_target", floor_target)
    qoi = _optional("expected_qoi", expected_qoi)
    feat_in = _optional("feature_mm", feature_mm)
    blurs = BLUR_THRESHOLDS_PX if blur_px is None else (_real("blur_px", blur_px),)

    fs = None if dz is None else false_strain(sod, dz)                          # Eqn. 2.1c at d1 = SOD
    motion = None if sub is None else HALF_SUBSET * sub / scale
    exposure = {} if not speed else {b: b / (speed * scale) for b in blurs}     # Eqn. 2.2
    design = Design(
        pixels=px, pitch_um=pitch, focal_mm=focal, f_number=f_num, fov_given=fov_mm is not None,
        sod_given=sod_mm is not None, detector_mm=detector, fov_mm=fov, sod_mm=sod, scale_px_per_mm=scale,
        dof_mm=dof, feature_mm={n: n / scale for n in FEATURE_PX},             # Eqn. 2.3
        feature_input_mm=feat_in, feature_px=None if feat_in is None else feat_in * scale,
        dz_mm=dz, rotation_deg=rot, false_strain=fs, floor_target=target,
        false_strain_vs_floor=None if fs is None or target is None else abs(fs) * MICRO / target,
        expected_qoi=qoi, false_strain_vs_qoi=None if fs is None or qoi is None else abs(fs) * MICRO / qoi,
        speed_mm_s=speed, max_exposure_s=exposure, freq_hz=freq,
        min_rate_nyquist_hz=None if freq is None else NYQUIST_FACTOR * freq,
        suggested_rate_hz=None if freq is None else tuple(k * freq for k in RATE_FACTORS),
        subset=sub, max_motion_mm=motion,
        min_rate_half_subset_hz=None if motion is None or speed is None else speed / motion,
    )
    return _with_warnings(design)


def _with_warnings(d: Design) -> Design:
    out = []
    if d.fov_mm[0] <= THIN_LENS_LIMIT * d.detector_mm[0]:
        out.append(f"thin-lens limit: the FOV width {d.fov_mm[0]:.4g} mm is at or below twice the detector width "
                   f"{d.detector_mm[0]:.4g} mm; Eqns. B.1-B.3 should not be relied upon for high accuracy "
                   "(GPG2:6018-6020)")
    if d.feature_px is not None and d.feature_px < FEATURE_PX[0]:
        out.append(f"features below 3 px: a {d.feature_input_mm:.4g} mm feature is {d.feature_px:.3g} px at "
                   f"{d.scale_px_per_mm:.4g} px/mm; aim for {d.feature_mm[3]:.3g}-{d.feature_mm[5]:.3g} mm "
                   "(GPG2 sec. 2.3.2.1, Eqn. 2.3)")
    if d.false_strain_vs_floor is not None and d.false_strain_vs_floor > 1.0:
        out.append(f"false strain above the noise-floor target: {abs(d.false_strain) * MICRO:.4g} microstrain from "
                   f"{d.dz_mm:+.4g} mm out of plane exceeds the {d.floor_target:.4g} microstrain target "
                   "(GPG2 Example 2.1, Rec. 2.3)")
    if d.rotation_deg:
        out.append(f"out-of-plane rotation: the expected {d.rotation_deg:+.4g} deg rotation causes errors in 2D-DIC "
                   "that neither this estimate nor a bi-telecentric lens removes (GPG2 Rec. 2.4); use stereo-DIC")
    return Design(**{**{n: getattr(d, n) for n in d.__dataclass_fields__}, "warnings": tuple(out)})


def _g(value: float) -> str:
    return f"{value:.4g}"


def _out_of_plane_lines(d: Design) -> list[str]:
    lines = ["Out-of-plane motion (KR-085; GPG2 Example 2.1, Eqn. 2.1c)"]
    if d.false_strain is None:
        lines.append("  no out-of-plane translation given (--dz-mm); GPG2 Rec. 2.3 asks for an estimate")
    else:
        way = "away from the camera" if d.dz_mm > 0 else "towards the camera" if d.dz_mm < 0 else "no motion"
        kind = ("apparent contraction" if d.false_strain < 0 else "apparent expansion" if d.false_strain > 0
                else "no false strain")
        lines.append(f"  false strain d1 / (d1 + dz) - 1 at d1 = SOD {_g(d.sod_mm)} mm, dz = {d.dz_mm:+.4g} mm "
                     f"({way}): {d.false_strain * MICRO:+.4g} microstrain ({100 * d.false_strain:+.4g} %), {kind}")
        if d.false_strain_vs_floor is not None:
            lines.append(f"  against the noise-floor target {_g(d.floor_target)} microstrain: "
                         f"{d.false_strain_vs_floor:.3g} x the target")
        if d.false_strain_vs_qoi is not None:
            lines.append(f"  against the expected QOI {_g(d.expected_qoi)} microstrain: "
                         f"{100 * d.false_strain_vs_qoi:.3g} % of the expected QOI")
    if d.rotation_deg is not None:
        lines.append(f"  expected out-of-plane rotation: {d.rotation_deg:+.4g} deg (not estimated; see the warnings)")
    lines += [f"  - {text}" for text in OUT_OF_PLANE_ADVICE]
    return lines


def _timing_lines(d: Design) -> list[str]:
    lines = ["Exposure time (GPG2 Tip 2.10, Eqn. 2.2: blur = velocity x scale x exposure)"]
    if not d.max_exposure_s:
        lines.append("  no test-piece speed given (--speed-mm-s > 0)")
    for blur, seconds in d.max_exposure_s.items():
        lines.append(f"  at most {_g(seconds * 1000.0)} ms for {blur:g} px of blur at {_g(d.speed_mm_s)} mm/s")
    lines.append("Image acquisition rate (GPG2 Example 2.3)")
    if d.freq_hz is None:
        lines.append("  no oscillation frequency given (--freq-hz)")
    else:
        lo, hi = d.suggested_rate_hz
        lines.append(f"  at least {_g(d.min_rate_nyquist_hz)} Hz (2 x {_g(d.freq_hz)} Hz, Nyquist-Shannon); "
                     f"{_g(lo)}-{_g(hi)} Hz suggested (5-10 x)")
    if d.max_motion_mm is not None:
        lines.append(f"  inter-frame motion starting point: half the {d.subset} px subset = {_g(d.max_motion_mm)} mm")
        if d.min_rate_half_subset_hz is not None:
            lines.append(f"  at {_g(d.speed_mm_s)} mm/s that needs at least {_g(d.min_rate_half_subset_hz)} Hz")
    return lines


def design_text(d: Design) -> str:
    """The `k-dic design` report: every KR-205 output with its GPG equation, then the warnings."""
    given = "FOV given" if d.fov_given else "SOD given"
    lines = [
        "K-DIC measurement design (KR-205; thin-lens relations, GPG2 Appendix B)",
        f"Camera: {d.pixels[0]} x {d.pixels[1]} px at {_g(d.pitch_um)} um; detector "
        f"{_g(d.detector_mm[0])} x {_g(d.detector_mm[1])} mm; lens f = {_g(d.focal_mm)} mm at f/{_g(d.f_number)}",
        f"Field of view and stand-off ({given}; Eqns. B.1-B.2)",
        f"  FOV {_g(d.fov_mm[0])} x {_g(d.fov_mm[1])} mm; SOD {_g(d.sod_mm)} mm",
        f"Image scale: {_g(d.scale_px_per_mm)} px/mm ({_g(1000.0 / d.scale_px_per_mm)} um/px)",
        f"Depth of field (Eqn. B.3, circle of confusion = pixel pitch): {_g(d.dof_mm)} mm",
        "Pattern feature size (GPG2 Tip 2.35, Eqn. 2.3; optimum 3-5 px)",
        "  " + "; ".join(f"{n} px = {_g(mm)} mm" for n, mm in d.feature_mm.items()),
    ]
    if d.feature_px is not None:
        lines.append(f"  the planned {_g(d.feature_input_mm)} mm feature is {_g(d.feature_px)} px")
    lines += _out_of_plane_lines(d) + _timing_lines(d)
    lines.append("Warnings" + ("" if d.warnings else ": none"))
    lines += [f"  - {w}" for w in d.warnings]
    return "\n".join(lines)
