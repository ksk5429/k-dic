"""The user's own noise floor from static images, with the run's exact settings (METRIC_DEFINITIONS F9; KR-202;
D-24; D-64c; spec 002 FR-023).

Provenance: written by the Lab Release 1.0 ENG-3 builder from METRIC_DEFINITIONS F9 items 1-4, KR-202 and spec 002
FR-023 alone (clean-room: no oracle, harness or dicbench code was opened). No third-party code.

Statistics per component (u, v in px; exx, eyy, exy dimensionless), ddof = 1, over valid (finite) values only:
- spatial sigma: the standard deviation over the valid points of each floor frame, averaged over the frames with at
  least two valid points (a frame with fewer is left out and labelled);
- temporal sigma: the standard deviation of each point over its own valid floor frames, averaged over the points
  with at least two such frames (failures scattered across frames are routine; review round 1 W1, the NaN rule of
  the oracle card's `dicbench.noise_floor`); it needs at least two floor frames (two static images besides the
  floor's reference), and one from fewer than three frames carries the label "temporal floor from n < 3 frames"
  (F9 item 2), never refused;
- pooled sigma: one standard deviation over all valid values of all floor frames ("pooled (GPG2 Ex. 5.1)").
Each is reported at k = 1 and k = 3; the A10 summary is S1's `NoiseFloor` rule (D-24). Without static images the
state is "noise floor: not measured (no static images)". Static images with equal raw samples (one exposure written
more than once, as the a7 II does under bracketing) are refused before the engine runs, by FR-009's duplicate rule
(`kdic.io.equal_samples`; lead ruling 32 (c)): they would give a zero floor.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from kdic.metrology.floors_r22 import (  # noqa: F401  (R22's n, KR-082; its own module by KR-155, names kept here)
    R22_COLUMNS, R22_LABEL, R22_NO_LINE, r22_block, r22_line, r22_n)
from kdic.metrology.records import DERIVED_COMPONENTS, FLOOR_COMPONENTS, A10Binding, ComponentFloor, NoiseFloor, \
    attach_floor

K_VALUES = (1, 3)                                    # F9 item 2 (GPG2:3356-3359)
NOT_MEASURED = "noise floor: not measured (no static images)"
TEMPORAL_FEW = "temporal floor from n < 3 frames"
SPATIAL_ONLY = ("temporal floor: not measured (it needs at least two static images besides the reference; "
                "KR-202)")
NO_COMMON_POINT = "temporal floor: not measured (no point is valid in at least two floor frames)"
FRAMES_LEFT_OUT = "spatial floor from {used} of {n} floor frames (a frame with fewer than two valid points is left out)"
CAPTION = ("Abbreviated level: a lower bound on the noise during deformation (GPG2:3367-3370). For strains a "
           "deformed-pattern floor can be orders of magnitude higher (GPG2:3392-3393).")
PREDICTED_ONLY = ("the uncertainty shown is the predicted per-point uncertainty only (predicted; random part only; "
                  "bias not included)")
STATISTICS = ("spatial", "temporal", "pooled (GPG2 Ex. 5.1)")
EQUAL_STATIC = "; static images with equal raw samples would give a zero noise floor"
UNITS = {"u": "px", "v": "px", "exx": "1", "eyy": "1", "exy": "1", "e1": "1", "e2": "1", "von_mises": "1"}
NO_STRAIN = "strain floor: not measured (no strain value in the floor frames)"                    # N7
NO_STRAIN_SCALES = "strain floor: not measured ({refusal})"       # lead ruling 25 (l); ruling 105 (b) (3): u, v kept
TARGET_LINE = "Target (KR-202): {value:.6g}{unit} at k = {k:g} ({group}): {verdict}; why: {why}"
AVERAGE_TOO_FEW = ("rule: the floor's reference is the average of the first N static images, as the run's was "
                   "(average_n = {n}; S7b plan section 1), and a floor needs at least one floor frame besides it; "
                   "cause: {count} static images, fewer than N + 1 = {need}; fix: give at least {need} static images "
                   "(N + 2 = {temporal} for a temporal floor); next step: run the noise floor again")


class FloorError(ValueError):
    """The floor arrays cannot give a floor (no frame, or no frame with two valid points)."""


def _values(values, valid=None) -> np.ndarray:
    a = np.array(values, dtype=float, copy=True)
    if a.ndim != 2:
        raise FloorError(f"floor values must be (floor frames, points), got shape {a.shape}")
    if a.shape[0] < 1:
        raise FloorError("a noise floor needs at least one floor frame besides the floor's reference")
    if valid is not None:
        a[~np.broadcast_to(np.asarray(valid, dtype=bool), a.shape)] = np.nan
    return a


def spatial_frames(values, valid=None) -> int:
    """The number of floor frames with at least two valid points (the frames the spatial sigma uses)."""
    return int(np.count_nonzero(np.isfinite(_values(values, valid)).sum(axis=1) >= 2))


def spatial_sigma(values, valid=None) -> float:
    """Mean over the floor frames with >= 2 valid points of the standard deviation (ddof 1) over the valid points
    of each frame; a frame with fewer is left out. FloorError when no frame is left."""
    a = _values(values, valid)
    sigmas = [np.std(frame[np.isfinite(frame)], ddof=1) for frame in a if np.isfinite(frame).sum() >= 2]
    if not sigmas:
        raise FloorError("no floor frame has two valid points; there is no spatial sigma")
    return float(np.mean(sigmas))


def temporal_sigma(values, valid=None) -> float | None:
    """Mean over the points with >= 2 finite floor frames of each point's standard deviation (ddof 1) over its own
    finite frames; None with fewer than two floor frames or no such point."""
    a = _values(values, valid)
    ok = np.isfinite(a)
    count = ok.sum(axis=0)
    keep = count >= 2
    if a.shape[0] < 2 or not keep.any():
        return None
    a, ok, count = a[:, keep], ok[:, keep], count[keep]
    mean = np.where(ok, a, 0.0).sum(axis=0) / count                      # two passes, as np.std
    var = np.where(ok, (a - mean) ** 2, 0.0).sum(axis=0) / (count - 1)
    return float(np.mean(np.sqrt(var)))


def pooled_sigma(values, valid=None) -> float:
    """One standard deviation (ddof 1) over all valid values of all floor frames (GPG2 Example 5.1)."""
    a = _values(values, valid)
    good = a[np.isfinite(a)]
    if good.size < 2:
        raise FloorError("the floor has fewer than two valid values; it gives no pooled sigma")
    return float(np.std(good, ddof=1))


def component_floor(component: str, values, valid=None) -> ComponentFloor:
    if component not in FLOOR_COMPONENTS:
        raise ValueError(f"unknown floor component {component!r}; choose from {FLOOR_COMPONENTS}")
    return ComponentFloor(component, spatial_sigma(values, valid), temporal_sigma(values, valid),
                          pooled_sigma(values, valid))


@dataclass(frozen=True)
class FloorRow:
    component: str
    unit: str
    statistic: str
    k: int
    value: float
    label: str


@dataclass(frozen=True)
class FloorReport:
    """A measured floor (with its labels and floor images) or the "not measured" state; target: the user's
    `floors_io.FloorTarget` (KR-202, KR:1659), or None."""

    floor: NoiseFloor | None
    n_floor_frames: int
    labels: tuple[str, ...]
    images: tuple[str, ...] = ()
    target: object = None
    r22: Mapping | None = None      # R22's line-cut n (`r22_block`; KR-082, T7-21 B4j); None: no floor run's result

    @property
    def measured(self) -> bool:
        return self.floor is not None

    def binding(self, settings) -> A10Binding:
        """Row A10's binding: S1's `attach_floor` (COMPLIANT, STEP-RELAXED, NON-COMPLIANT; a floor with other
        settings raises), with this floor's labels; NO-FLOOR with the "not measured" text when there is none."""
        if self.floor is None:
            return A10Binding("NO-FLOOR", NOT_MEASURED, None, PREDICTED_ONLY)
        b = attach_floor(_bound(settings, self.floor), self.floor)
        text = "; ".join((b.text,) + self.labels)
        return A10Binding(b.compliance, text, b.floor_id, b.summary)

    def rows(self) -> tuple[FloorRow, ...]:
        if self.floor is None:
            return ()
        out = []
        for c in self.floor.components:
            for stat, sigma in zip(STATISTICS, (c.spatial_sigma, c.temporal_sigma, c.pooled_sigma)):
                if sigma is None:
                    continue
                label = TEMPORAL_FEW if stat == "temporal" and self.n_floor_frames < 3 else ""
                out += [FloorRow(c.component, UNITS[c.component], stat, k, k * sigma, label) for k in K_VALUES]
        return tuple(out)

    def text(self) -> str:
        """The floor block of the report: values at k = 1 and 3, the method (F9 item 4) and the caption."""
        if self.floor is None:
            return f"{NOT_MEASURED}. {PREDICTED_ONLY}."
        f = self.floor
        names = self.images or ("",) * len(f.image_sha256)
        imgs = "; ".join(f"{n} ({h[:12]})".strip() for n, h in zip(names, f.image_sha256))
        lines = [f"Noise floor measured from static images with the run's settings (settings_id {f.settings_id}).",
                 f"Source images (the first is the floor's reference): {imgs}.",
                 f"Rigour: {f.rigour}; floor frames: {self.n_floor_frames}; statistics: spatial, temporal and "
                 f"pooled, ddof 1, at k = {K_VALUES[0]} and k = {K_VALUES[1]}.", ""]
        lines += [f"| Component | Unit | Statistic | k = {K_VALUES[0]} | k = {K_VALUES[1]} | Note |",
                  "|---|---|---|---|---|---|"]
        rows = self.rows()
        for c in f.components:
            for stat in STATISTICS:
                got = {r.k: r for r in rows if r.component == c.component and r.statistic == stat}
                if got:
                    a, b = got[K_VALUES[0]], got[K_VALUES[1]]
                    lines.append(f"| {c.component} | {a.unit} | {stat} | {a.value:.6g} | {b.value:.6g} | "
                                 f"{a.label} |")
        if self.r22 is not None:
            lines += ["", r22_line(self.r22)]
        if self.target is not None:
            t = self.target
            lines += ["", TARGET_LINE.format(value=t.value, unit=" px" if t.group == "displacement" else "", k=t.k,
                                             group=t.group, verdict=t.verdict(f), why=t.why)]
        lines += ["", f"A10 summary: {f.summary_text()}"]
        lines += [f"Label: {lab}" for lab in self.labels]
        if f.lower_bound_note:
            lines.append(f"Note: {f.lower_bound_note}.")
        lines.append(CAPTION)
        return "\n".join(lines)


def not_measured() -> FloorReport:
    return FloorReport(None, 0, (NOT_MEASURED,))


def measure_floor(settings, components: Mapping[str, np.ndarray], *, image_sha256: Sequence[str],
                  images: Sequence[str] = (), valid=None, rigour: str = "abbreviated") -> FloorReport:
    """The floor of the per-component arrays (floor frames, points) of a static series analysed with `settings`.
    NaN marks a failed point; `valid` (same shape) excludes more. `image_sha256` (and `images`) name the static
    images, the floor's reference first."""
    order = [c for c in FLOOR_COMPONENTS if c in components]
    unknown = sorted(set(components) - set(FLOOR_COMPONENTS))
    if unknown or not order:
        raise ValueError(f"unknown or missing floor component {unknown}; choose from {FLOOR_COMPONENTS}")
    counts = {c: _values(components[c]).shape[0] for c in order}
    if len(set(counts.values())) > 1:
        raise FloorError(f"the floor-frame counts differ between components ({counts}); fix: give every component "
                         "the same floor frames (N4)")
    comps = tuple(component_floor(c, components[c], valid) for c in order)
    n = _values(components[order[0]]).shape[0]
    labels = []
    if n == 1:
        labels.append(SPATIAL_ONLY)
    elif any(c.temporal_sigma is None for c in comps):
        labels.append(NO_COMMON_POINT)
    if n == 2:
        labels.append(TEMPORAL_FEW)
    for c in order:
        used = spatial_frames(components[c], valid)
        if used < n:
            labels.append(f"{c}: " + FRAMES_LEFT_OUT.format(used=used, n=n))
    floor = NoiseFloor.from_settings(settings, components=comps, rigour=rigour, image_sha256=tuple(image_sha256))
    return FloorReport(floor, n, tuple(labels), tuple(str(i) for i in images))


def _scales_refusal(settings) -> str | None:
    """The label of a strain floor that lead ruling 25 (l) refuses (Scale y differs from Scale x), else None."""
    from kdic.metrology.vsg import UnequalScalesError, check_equal_scales  # noqa: PLC0415
    try:
        check_equal_scales(settings.scale)
    except UnequalScalesError as exc:
        return NO_STRAIN_SCALES.format(refusal=exc)
    return None


def floor_from_result(settings, result, strain=None, *, rigour: str = "abbreviated",
                      derived: bool = False) -> FloorReport:
    """The floor of a static series's `DisplacementResult` (S7 field names), analysed with `settings`; with a
    strain QOI the strain floor uses the same strain settings (`strain`, else computed here), and with
    derived=True also KR-072's principal values and von Mises (post.measures, D-81l). A strain QOI whose floor
    frames hold no strain value keeps the displacement floor with the N7 label; one under unequal x and y scales
    keeps it with the strain refusal as its label (ruling 105 (b) (3): only the strain parts are refused)."""
    comps, labels = {"u": result.u, "v": result.v}, ()
    refused = _scales_refusal(settings) if settings.qoi.has_strain else None
    if refused is not None:
        labels = (refused,)
    elif settings.qoi.has_strain:
        from kdic.metrology import strain as st  # noqa: PLC0415 (strain imports nothing from here)
        if strain is None:
            strain = st.strain_for_result(result, settings)
        ok = np.asarray(strain.status) == st.STRAIN_OK       # status-OK strain only (review round 2 W2; ENG-3 N9)
        if spatial_frames(np.where(ok, strain.strain.exx, np.nan)) == 0:
            labels = (NO_STRAIN,)
        else:
            comps.update({c: np.where(ok, getattr(strain.strain, c), np.nan) for c in ("exx", "eyy", "exy")})
            if derived:
                from kdic.post.measures import ASSUMPTION  # noqa: PLC0415
                from kdic.post.measures import derived as derive_measures  # noqa: PLC0415
                d = derive_measures(strain, assumption=ASSUMPTION)
                comps.update({c: np.where(ok, getattr(d, c), np.nan) for c in DERIVED_COMPONENTS})
    rep = measure_floor(settings, comps, image_sha256=result.image_sha256, images=result.images, rigour=rigour)
    return FloorReport(rep.floor, rep.n_floor_frames, rep.labels + labels, rep.images, rep.target,
                       r22_block(settings, result))


def _bound(settings, floor):
    """The settings A10 binds `floor` to: `settings`, or their echo with the PROVISIONAL k_acc applied when the floor
    carries that echo (a floor stamped with its run's effective settings, lead ruling 105 (c)(7)); the echo differs
    from `settings` only by the applied acceptance, as calibration's `_same` allows."""
    from kdic.core import accept  # noqa: PLC0415  (the engine's modules load only when a floor is bound)
    if floor.displacement_floor_key == settings.displacement_floor_key or not accept.uses_provisional_k_acc(settings):
        return settings
    from kdic.core.subset import SubsetGeometry  # noqa: PLC0415
    n_pixels = int(SubsetGeometry.from_settings(settings.subset).dx.size)
    echo = accept.echo_settings(settings, accept.resolve_rule(settings.acceptance, provisional=True,
                                                              noise_available=True, n_pixels=n_pixels))
    return echo if echo.displacement_floor_key == floor.displacement_floor_key else settings


def effective_settings(result, settings):
    """The settings the floor run applied: its result's settings block (the PROVISIONAL k_acc in place of the
    default's, KR-026), else `settings` (a result without the block)."""
    doc = (result.blocks or {}).get("settings")
    if doc is None:
        return settings
    from kdic.settings import AnalysisSettings, GPGRuleWarning  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)       # the run's own settings: warned when it was made
        return AnalysisSettings.from_document(doc)


def _engine():
    import kdic  # noqa: PLC0415

    try:
        return kdic.analyse
    except AttributeError as exc:
        raise RuntimeError("the field engine kdic.analyse (plan S7) is not in this build; pass analyse=") from exc


def static_floor(images: Sequence | None, settings, *, analyse=None, rigour: str = "abbreviated",
                 **analyse_kwargs) -> FloorReport:
    """D-64c: analyse the static images (the first is the floor's reference) with exactly the run's `settings`
    through `kdic.analyse` (or `analyse`), then measure the floor; "not measured" without static images. Static
    images with equal raw samples raise `kdic.io.images.EqualSamplesError` before the engine runs (FR-009).
    The floor is stamped with the floor run's effective settings (`effective_settings`), as calibrate's `floor_of`
    does, so one floor gets one floor_id wherever it is measured (`k-dic noise-floor`, `kdic.noise_floor`,
    `k-dic run --static`, the sweep's floor link and the KR-083 pre-test; lead rulings 105 (c)(7), 112 (b)(4) and
    118 (b)); A10 binds it to the run's settings through `_bound`.
    The engine gets the noise model of these same static images, built as `k-dic analyse --static` builds it
    (`floor_noise`), unless the caller passes `noise` (lead ruling 127 (b)): static images are a static pair by
    construction, and S5's single-image estimate is a fallback with no bound on its error. The noise model is not a
    setting, so the floor's settings_id does not depend on it."""
    if not images:
        return not_measured()
    n_avg = int(getattr(getattr(settings, "reference", None), "average_n", 1) or 1)
    if n_avg > 1 and len(images) < n_avg + 1:
        raise FloorError(AVERAGE_TOO_FEW.format(n=n_avg, count=len(images), need=n_avg + 1, temporal=n_avg + 2))
    if len(images) < 2:
        raise ValueError("a noise floor needs at least two static images: the floor's reference and one more")
    run = analyse if analyse is not None else _engine()
    from kdic.io.equal_samples import refuse_equal_samples  # noqa: PLC0415 (keeps the image readers out of import)
    refuse_equal_samples(images, context="the noise floor's static images", note=EQUAL_STATIC)
    if "noise" not in analyse_kwargs:
        analyse_kwargs = {**analyse_kwargs, "noise": floor_noise(images)}
    result = run(list(images), settings, **analyse_kwargs)
    return floor_from_result(effective_settings(result, settings), result, rigour=rigour)


def floor_noise(images: Sequence, noise=None):
    """The noise model a floor of these static images is measured with: `noise` when the caller gives one, else the
    images' own model (`_static_noise`). The one owner of that rule (lead rulings 127 (b) and 129 (b)): static_floor
    (`k-dic noise-floor`, `kdic.noise_floor`, `k-dic run --static`), the sweep's floor link and the VSG study's floor
    take it here."""
    return _static_noise(images) if noise is None else noise


def _static_noise(images: Sequence):
    """The noise model of the static images as `k-dic analyse --static` builds it:
    `image.noise_model.build_noise_model(reference_static=...)` of each image (`read_input(path)` for a path; a read
    image or an array as given), the first the floor's reference (lead ruling 127 (b)). A path goes in as the read
    image, not its samples, so a refusal names the file (IMG-2, ruling 87 (b); T7-21 E2); the model is the same."""
    from pathlib import Path  # noqa: PLC0415

    from kdic.core.fieldtypes import read_input  # noqa: PLC0415 (the engine's reader, as k-dic analyse reads)
    from kdic.image import noise_model as nm  # noqa: PLC0415
    return nm.build_noise_model(reference_static=[read_input(i) if isinstance(i, (str, Path)) else i
                                                  for i in images])
