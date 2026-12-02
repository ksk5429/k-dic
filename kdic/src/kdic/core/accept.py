"""Noise-referenced acceptance of converged points (ARCH 3 `core/accept.py`; ARCH 6.1; KR-011; D-21, D-22;
plan mutation 15).

Provenance: written from ARCH 6.1 and KR-011 (specification level), the B-spline and Fourier interpolation models
of S5 (`kdic.image.bspline`, `kdic.image.fourier`); no third-party code.

A subset whose reference grey levels have variance var_f and whose current subset at the solution has variance
var_g, with mean noise variances s1 (reference) and s2 (current; both from the S5 noise model over the subset's
pixels), has at a correct registration ZNCC0 = sqrt((1 - s1/var_f)(1 - s2/var_g)): f = s + n1 and g = a s + n2 give
cov = a sigma_s^2, var_f = sigma_s^2 + s1, var_g = a^2 sigma_s^2 + s2. With s1 = s2 = sigma_n^2 and a = 1 this is
ARCH 6.1's sigma_s^2/(sigma_s^2 + sigma_n^2), so ZNSSD0 = 2(1 - ZNCC0) = 2 sigma_n^2/(sigma_s^2 + sigma_n^2). A
subset whose variance does not exceed its noise has no ZNSSD0 and is rejected (there is no signal to match).

Interpolation term (fix round 1, W3; plans/logs/S6.md). The current subset is sampled through the spline s of the
current image, so a correct registration also leaves the interpolation error s(x') - g(x') of the band-limited image
g in the residual; on noise-free or 16-bit images it exceeds the noise, and without it ZNSSD0 = 0 refused every
correct point. For band-limited content g is the Fourier interpolation F, and the error of a separable spline is
largest at the half-pixel offset in both axes (measured: 0.93-1.04 of the true residual at (1/2, 1/2), 1.6-46 times
it at smaller offsets), so s2 gains the mean over the warped footprint of D^2 - gamma var_cur, with D(p) =
s(p + 1/2) - F(p + 1/2) and gamma the white-noise variance gain of D (0.196 at degree 3, 0.129 at degree 5; its noise
part is already in s2). Not covered: aliased content (an under-sampled pattern), where F itself is in error.

Beside clipped pixels (TRAIN9 G22c, ruling 262 (d), lead ruling 282 (b); robust profile only). A clipped highlight is
such aliased content: its step makes F ring (Gibbs) for tens of pixels, D^2 there grows a hundredfold although the
spline's own error does not, ZNSSD0 is inflated and znssd_ratio collapses (measured on kdic/tests/
test_t9_sigma_glare.py's fixture: median 0.15 beside the highlight against 0.8 on clean texture), so a match bent by
the highlight's halo passed (0.33 px off) and `core.seed_doubt.keep`'s factor stayed 1. For a pair whose current
image has clipped pixels (`clip_judged`: D-166e's clip map, which only the robust profile builds) the term is the
smaller of the current image's and the reference image's over the subset (`reference_table`,
`reference_interpolation_variance`): the matched texture is the same material in both photos, and a highlight that
moves inflates only the photo it is in. A highlight fixed to the sensor inflates both and keeps the old term. The field
engine's dense and guide solves take the same rule through `core.seed_doubt.clip_judged`.

A converged point is accepted when ZNSSD <= k_acc ZNSSD0 (status REJECTED_NOISE otherwise; the solved values stay in
the diagnostics layer). The default k_acc is size-aware (unit S6.1-L, lead ruling 35 (b)): the PROVISIONAL derivation
evaluated at the subset's own pixel count N, k_acc(N) = ceil(100 chi2.ppf(1 - alpha, nu) / nu) / 100 with nu = N / c
(1.83 at S = 9, 1.32 at S = 21, 1.17 at S = 39), the same chi-square test at its true degrees of freedom, applied only
where its noise-only null holds (lead ruling 58 1.9 (a), (b), plans/d92a/ACCEPT_DESIGN.md candidate (ii)): on a subset
whose noise_share tr C / tr H exceeds core/icgn.py's ANDERSON_GATE = 1/2 (strict >) the threshold is min(k_acc(N),
1.83), and elsewhere it is the file's value 1.83 (S6's rule), because a signal-dominated subset's residual carries
shape-function misfit and interpolation error that the noise-only bound does not describe. The file is
validation/criteria/provisional/s6_k_acc.json, schema /2 (state PROVISIONAL: from theory, kept by the second
calibration run on synthetic images, not checked on real photos), read from its byte-identical package-data copy
kdic/core/s6_k_acc.json so that an installed kdic finds it (S10 rehearsal R-04, lead ruling 20 (c); a kdic test checks
the copy against the criteria file), exactly when S1's origin of the acceptance field is "default"
(`AnalysisSettings.origin`: a value equal to the default without a stated origin, or the stated origin "default"; fix
round 2, W6); any other Acceptance is used as given (W4). `default_acceptance_rule()` (public as
`kdic.default_acceptance_rule`) describes that default rule read-only: the form's id and parameters, the gate and the
ungated threshold (lead ruling 90 (a)). Without any noise
estimate the fixed rule ZNCC >= 0.9 is used and flagged (ARCH 6.1); KDIC_MUTANT=T13 forces that fixed rule (teeth
T13, NON-RECORD).
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from types import MappingProxyType

import numpy as np

import kdic._testing as _testing        # a submodule import (kdic.__getattr__ would load kdic.api mid-import)
from kdic.core import default_state
from kdic.core.icgn import ANDERSON_GATE       # the kernel's own gate (ruling 58 1.9 (b)), read, not copied
from kdic.image import frame_cache, grid_eval
from kdic.image.bspline import BSplineImage
from kdic.image.fourier import fourier_shift
from kdic.settings import Acceptance, AnalysisSettings, GPGRuleWarning
from kdic.status import Status

PROVISIONAL_NAME = "s6_k_acc.json"       # package data of kdic.core (pyproject.toml), as kdic/io/heldout.py's list
PROVISIONAL_PATH = Path(str(resources.files("kdic.core").joinpath(PROVISIONAL_NAME)))
SCHEMA = "kdic-provisional-k-acc/2"
FALLBACK_TAU = 0.9                        # ARCH 6.1: fixed ZNCC only when no noise estimate exists
BLOCK = 4096                             # points per block of the footprint gather (memory bound)


def _positive(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v > 0


@dataclass(frozen=True)
class ProvisionalKAcc:
    value: float                           # k_acc at the derivation's subset (S = 9, N = 81)
    state: str
    label: str
    path: str
    c: float                               # nu = N / c, c = c_rho c_h of the derivation
    alpha: float                           # false rejections per correct point

    def at(self, n_pixels: int) -> float:
        """k_acc(N) = ceil(100 chi2.ppf(1 - alpha, nu) / nu) / 100, nu = N / c: the file's formula at N pixels."""
        return _k_acc_of_n(n_pixels, self.c, self.alpha)


def _k_acc_of_n(n_pixels: int, c: float, alpha: float) -> float:
    from scipy.stats import chi2
    if isinstance(n_pixels, bool) or int(n_pixels) != n_pixels or n_pixels < 1:
        raise ValueError(f"n_pixels must be a positive pixel count, got {n_pixels!r}")
    nu = int(n_pixels) / c
    return math.ceil(100.0 * float(chi2.ppf(1.0 - alpha, nu)) / nu) / 100.0


def load_provisional_k_acc(path=None) -> ProvisionalKAcc:
    p = Path(path) if path is not None else PROVISIONAL_PATH
    if not p.is_file():
        raise FileNotFoundError(f"the provisional k_acc file {p} is absent; give Acceptance.noise_referenced(k_acc) "
                                "explicitly (the file ships inside the K-DIC package: reinstall K-DIC to restore it)")
    doc = json.loads(p.read_text(encoding="utf-8"))
    default_state.check(doc, p, SCHEMA)                    # PROVISIONAL, or FROZEN with its frozen_as block
    value, f = doc.get("value"), doc.get("formula") or {}
    if not _positive(value):
        raise ValueError(f"{p}: k_acc must be a positive number, got {value!r}")
    if not (_positive(f.get("c")) and _positive(f.get("alpha")) and f["alpha"] < 1):
        raise ValueError(f"{p}: the formula needs c > 0 and 0 < alpha < 1, got {f!r}")
    pk = ProvisionalKAcc(float(value), doc["state"], str(doc.get("label", "")), str(p), float(f["c"]),
                         float(f["alpha"]))
    n0 = doc.get("derivation", {}).get("n_pixels")
    if n0 is None or pk.at(n0) != pk.value:
        raise ValueError(f"{p}: value {value!r} is not the formula's k_acc at the derivation's N = {n0!r}")
    return pk


@dataclass(frozen=True)
class AcceptanceRule:
    rule: str                              # "noise_referenced" or "zncc"
    k_acc: float | None
    tau: float | None
    source: str
    state: str                             # the file's "PROVISIONAL" or "FROZEN", "settings", "fallback" or "mutant"
    flags: tuple[str, ...] = ()
    n_pixels: int | None = None            # the subset's pixel count (k_acc(N) of the PROVISIONAL form)
    k_acc_ungated: float | None = None     # PROVISIONAL: the file's value where noise_share <= the gate (ruling 58)
    noise_share_gate: float | None = None  # PROVISIONAL: k_acc applies where noise_share exceeds it, else k_acc_ungated

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flags"] = list(self.flags)
        return d


def uses_provisional_k_acc(settings: AnalysisSettings) -> bool:
    """True when the run takes the PROVISIONAL k_acc: S1's origin of the acceptance field is "default" (a value equal
    to the default with no stated origin, or the stated origin "default"; fix round 2, W6). The applied rule and the
    GPG origin therefore agree, and value-equal copies (a saved settings file, a worker process) run as the original
    does; a caller who means the class value of `Acceptance` itself (the file's value, form E) as a fixed threshold
    states the origin "user" (the CLI's --k-acc does)."""
    return settings.origin("acceptance") == "default"


def resolve_rule(acceptance, *, provisional: bool, noise_available: bool, n_pixels: int | None = None) -> AcceptanceRule:
    """The rule a run uses, from `AnalysisSettings.acceptance`, `uses_provisional_k_acc`, whether a noise estimate
    exists and the subset's pixel count n_pixels. The PROVISIONAL k_acc(N) needs n_pixels: without it a ValueError,
    never the file's S = 9 value at another subset size (verify round 1, W2)."""
    if _testing.mutant_is("T13"):
        return AcceptanceRule("zncc", None, FALLBACK_TAU, "KDIC_MUTANT=T13: fixed ZNCC (teeth T13)", "mutant",
                              ("MUTANT_T13",), n_pixels)
    if acceptance.rule == "zncc":
        return AcceptanceRule("zncc", None, acceptance.tau, "settings", "settings", (), n_pixels)
    if not noise_available:
        return AcceptanceRule("zncc", None, FALLBACK_TAU, "no noise estimate: fixed ZNCC fallback (ARCH 6.1)",
                              "fallback", ("NO_NOISE_ESTIMATE",), n_pixels)
    if provisional:
        if n_pixels is None:
            raise ValueError("the PROVISIONAL k_acc(N) needs the subset's pixel count: pass n_pixels (lead ruling "
                             "35 (b))")
        pk = load_provisional_k_acc()
        return AcceptanceRule("noise_referenced", min(pk.at(n_pixels), pk.value), None,
                              f"kdic/core/{PROVISIONAL_NAME} ({pk.label}; min(k_acc(N), {pk.value}) at N = {n_pixels} "
                              f"where noise_share > {ANDERSON_GATE}, {pk.value} elsewhere (lead rulings 35 (b), "
                              "58 1.9))",
                              pk.state, (), n_pixels, pk.value, ANDERSON_GATE)
    return AcceptanceRule("noise_referenced", acceptance.k_acc, None, "settings", "settings", (), n_pixels,
                          acceptance.k_acc_ungated, acceptance.noise_share_gate)    # a gated form as given (r. 72 (d))


DEFAULT_FORM = "k_acc_n/1"               # the id of the default k_acc form (lead ruling 90 (a))


@dataclass(frozen=True)
class DefaultAcceptanceRule:
    """K-DIC's default acceptance rule, a read-only description (lead ruling 90 (a); public as
    `kdic.default_acceptance_rule()`, beside `kdic.Acceptance`): the rule `resolve_rule` applies when S1's origin of
    the acceptance field is "default" (`uses_provisional_k_acc`). Noise-referenced. On a subset of N pixels whose
    noise share tr C / tr H exceeds `noise_share_gate` (strict >) the threshold is the form `form` at N,
    min(k_acc(N), k_acc_ungated), with k_acc(N) = ceil(100 chi2.ppf(1 - alpha, nu) / nu) / 100 and
    nu = N / (c_rho c_h) (`parameters`); elsewhere it is `k_acc_ungated`. A defaults record states acceptance.k_acc as
    `form_value()` (the form's id and parameters, never a scalar), beside acceptance.k_acc_ungated and
    acceptance.noise_share_gate."""

    rule: str
    form: str
    parameters: Mapping[str, float]        # read-only: alpha, c_rho, c_h
    k_acc_ungated: float
    noise_share_gate: float
    state: str
    source: str

    def k_acc(self, n_pixels: int) -> float:
        """The threshold of a gated subset of n_pixels pixels: min(k_acc(N), k_acc_ungated)."""
        p = self.parameters
        return min(_k_acc_of_n(n_pixels, p["c_rho"] * p["c_h"], p["alpha"]), self.k_acc_ungated)

    def form_value(self) -> dict:
        """What a defaults record states for acceptance.k_acc: {"form": id, "parameters": {...}} (a new dict)."""
        return {"form": self.form, "parameters": dict(self.parameters)}

    def to_dict(self) -> dict:
        return {"rule": self.rule, "k_acc": self.form_value(), "k_acc_ungated": self.k_acc_ungated,
                "noise_share_gate": self.noise_share_gate, "state": self.state, "source": self.source}

    def describe(self) -> str:
        p = self.parameters
        return (f"noise-referenced, gated at noise_share > {self.noise_share_gate}: k_acc = {self.form} "
                f"min(k_acc(N), {self.k_acc_ungated}) above the gate, k_acc(N) = ceil(100 chi2.ppf(1 - alpha, nu) / "
                f"nu) / 100 with nu = N / (c_rho c_h), alpha = {p['alpha']}, c_rho = {p['c_rho']}, c_h = {p['c_h']}; "
                f"{self.k_acc_ungated} elsewhere (ARCH 6.1; {self.state})")


def default_acceptance_rule() -> DefaultAcceptanceRule:
    """K-DIC's default acceptance rule (lead ruling 90 (a)), from the PROVISIONAL file `resolve_rule` reads and the
    kernel's gate. The file's c is c_rho c_h of its derivation, or a ValueError: the description never states
    parameters the engine does not apply."""
    pk = load_provisional_k_acc()
    der = json.loads(Path(pk.path).read_text(encoding="utf-8")).get("derivation") or {}
    c_rho, c_h = der.get("c_rho"), der.get("c_h")
    if not (_positive(c_rho) and _positive(c_h)) or c_rho * c_h != pk.c:
        raise ValueError(f"{pk.path}: the derivation's c_rho = {c_rho!r} and c_h = {c_h!r} do not give the formula's "
                         f"c = {pk.c!r}; the default rule is stated by c_rho and c_h (lead ruling 90 (a))")
    return DefaultAcceptanceRule("noise_referenced", DEFAULT_FORM,
                                 MappingProxyType({"alpha": pk.alpha, "c_h": float(c_h), "c_rho": float(c_rho)}),
                                 pk.value, ANDERSON_GATE, pk.state, f"kdic/core/{PROVISIONAL_NAME} ({pk.label})")


def echo_settings(settings: AnalysisSettings, rule: AcceptanceRule) -> AnalysisSettings:
    """The settings echo of a run that applied the PROVISIONAL `rule` (KR-026; lead ruling 72 (d)), origin "default":
    the gated form (both thresholds and the gate) where the rule's two thresholds differ, so a re-run from the echo
    applies the same rule with either origin, never one k_acc that would then judge every point; else its k_acc."""
    if rule.noise_share_gate is None or rule.k_acc_ungated == rule.k_acc:
        acceptance = Acceptance.noise_referenced(rule.k_acc)
    else:
        acceptance = Acceptance("noise_referenced", rule.k_acc, None, rule.k_acc_ungated, rule.noise_share_gate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        return dataclasses.replace(settings, acceptance=acceptance,
                                   provenance_of_choice={**dict(settings.provenance_of_choice), "acceptance": "default"})


def predicted_znssd0(var_f, var_g, noise_ref, noise_cur) -> np.ndarray:
    """2(1 - sqrt((1 - s1/var_f)(1 - s2/var_g))); NaN where a subset's variance does not exceed its noise."""
    var_f, var_g = np.asarray(var_f, dtype=np.float64), np.asarray(var_g, dtype=np.float64)
    a = 1.0 - np.asarray(noise_ref, dtype=np.float64) / var_f
    b = 1.0 - np.asarray(noise_cur, dtype=np.float64) / var_g
    ok = (a > 0) & (b > 0)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    out[ok] = 2.0 * (1.0 - np.sqrt(a[ok] * b[ok]))
    return out


# ------------------------------------------------------------------ the interpolation term of ZNSSD0 (W3)
def half_pixel_error(image, degree: int, compat: bool) -> np.ndarray:
    """D(p) = s(p + (1/2, 1/2)) - F(p + (1/2, 1/2)) at every pixel p: s the image's B-spline (S5), F its Fourier
    interpolation (S5's shift theorem on the half-sample symmetric extension); the last row and column repeat their
    neighbours. Within about 5 px of the edge both extensions differ from the true continuation (measured: D tracks
    the true residual from 5 px inside; a whole-sample pre-pad added a second kink and inflated D everywhere).
    Inside a run's `frame_cache.scope` the table of an image is computed once (the same bytes for the same image,
    degree and tap rule; read-only then), and the spline is evaluated by `grid_eval.spline_on_grid` (X6-PERF)."""
    img = np.asarray(image, dtype=np.float64)
    return frame_cache.cached("half_pixel_error", (img, int(degree), bool(compat)),
                              lambda: _half_pixel_error(img, degree, compat))


def _half_pixel_error(img: np.ndarray, degree: int, compat: bool) -> np.ndarray:
    h, w = img.shape
    four = fourier_shift(img, -0.5, -0.5)
    spline = BSplineImage.from_image(img, degree, "compat" if compat else "correct")
    if compat:
        yy, xx = np.mgrid[0:h - 1, 0:w - 1].astype(np.float64)
        half = spline.values(xx + 0.5, yy + 0.5)
    else:                                   # the same numbers, no coordinate images (image/grid_eval.py)
        half = grid_eval.spline_on_grid(spline.coeffs, degree, offset=(0.5, 0.5), shape=(h - 1, w - 1),
                                        gradients=False)[0]
    d = np.empty((h, w))
    d[:-1, :-1] = half - four[:-1, :-1]
    d[-1, :-1] = d[-2, :-1]
    d[:, -1] = d[:, -2]
    return d


@functools.cache
def interpolation_noise_gain(degree: int, compat: bool) -> float:
    """Var(D) / Var(e) for white noise e (a centred delta image; 0.196 at degree 3, 0.129 at degree 5)."""
    n = 129
    delta = np.zeros((n, n))
    delta[n // 2, n // 2] = 1.0
    return float(np.sum(half_pixel_error(delta, degree, compat) ** 2))


def interpolation_variance(pair, model, geometry, xs, ys, u, v, solved) -> np.ndarray:
    """(n,) interpolation term in GL^2 of every solved point (NaN elsewhere): the mean over the subset footprint at
    floor(centre + (u, v)) of D^2 - gamma var_cur(I_cur) (the noise part of D removed with the S5 model), clamped
    at 0."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    out = np.full(xs.size, np.nan)
    idx = np.flatnonzero(np.asarray(solved, dtype=bool))
    if idx.size == 0:
        return out
    d2 = half_pixel_error(pair.current, pair.degree, pair.compat) ** 2
    if model is not None:
        d2 -= interpolation_noise_gain(pair.degree, pair.compat) * model.current.variance_at(pair.current)
    h, w = d2.shape
    for start in range(0, idx.size, BLOCK):
        sel = idx[start:start + BLOCK]
        cx = np.floor(xs[sel] + np.asarray(u, dtype=np.float64)[sel]).astype(np.int64)
        cy = np.floor(ys[sel] + np.asarray(v, dtype=np.float64)[sel]).astype(np.int64)
        rows = np.clip(cy[:, None] + geometry.dy[None, :], 0, h - 1)
        cols = np.clip(cx[:, None] + geometry.dx[None, :], 0, w - 1)
        out[sel] = np.maximum(d2[rows, cols].mean(axis=1), 0.0)
    if clip_judged(pair):                                   # G22c, the robust profile's clipped pairs only
        out = np.fmin(out, reference_interpolation_variance(reference_table(pair, model), geometry, xs, ys, solved))
    return out


# ------------------------------------------------------------------ G22c: beside clipped pixels (robust profile only)
def clip_judged(pair) -> bool:
    """True for a pair whose current image has clipped pixels (`ImagePair.cur_clip`, D-166e). Only the robust profile
    builds clip maps (`core.pair_prep.clipping`), so a strict pair is never one and its term never changes."""
    return getattr(pair, "cur_clip", None) is not None


def reference_table(pair, model) -> np.ndarray:
    """The table of the interpolation term made of the reference image: D^2 - gamma var_ref(I_ref) at every pixel,
    as `interpolation_variance` makes it of the current image (a new array). Inside a run's `frame_cache.scope` the
    half-pixel table of a reference image is made once (its own kind, kept as the reference tables are: frame 0's and
    the frame's reference), so it never displaces a current image's table."""
    img = np.asarray(pair.reference, dtype=np.float64)
    d2 = frame_cache.cached("half_pixel_error_reference", (img, int(pair.degree), bool(pair.compat)),
                            lambda: _half_pixel_error(img, pair.degree, pair.compat), keep=frame_cache.REFERENCES) ** 2
    if model is not None:
        d2 -= interpolation_noise_gain(pair.degree, pair.compat) * model.reference.variance_at(pair.reference)
    return d2


def reference_interpolation_variance(table, geometry, xs, ys, solved) -> np.ndarray:
    """(n,) the mean of `table` (`reference_table`) over every solved point's reference footprint, the subset
    centred at the integer (xs, ys), clamped at 0; NaN elsewhere. G22c (module docstring): the term of the same
    texture in the photo that holds no clipped highlight at the point."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    out = np.full(xs.size, np.nan)
    idx = np.flatnonzero(np.asarray(solved, dtype=bool))
    h, w = table.shape
    for start in range(0, idx.size, BLOCK):
        sel = idx[start:start + BLOCK]
        rows = np.clip(ys[sel].astype(np.int64)[:, None] + geometry.dy[None, :], 0, h - 1)
        cols = np.clip(xs[sel].astype(np.int64)[:, None] + geometry.dx[None, :], 0, w - 1)
        out[sel] = np.maximum(table[rows, cols].mean(axis=1), 0.0)
    return out


def apply(rule: AcceptanceRule, exit_status, zncc, znssd, znssd0, *,
          noise_share=None) -> tuple[np.ndarray, np.ndarray]:
    """(status, znssd_ratio): CONVERGED points that fail the rule become REJECTED_NOISE; other labels stay. A gated
    rule (PROVISIONAL) needs every point's noise_share: k_acc where it exceeds the gate, k_acc_ungated elsewhere (a NaN
    share never exceeds it); without it a ValueError wherever the two thresholds differ, never a silent choice."""
    status = np.array(exit_status, dtype=np.int8, copy=True)
    znssd0 = np.asarray(znssd0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.asarray(znssd, dtype=np.float64) / znssd0
    converged = status == Status.CONVERGED
    if rule.rule == "zncc":
        passed = np.asarray(zncc, dtype=np.float64) >= rule.tau
    elif rule.noise_share_gate is None or (noise_share is None and rule.k_acc == rule.k_acc_ungated):
        passed = ratio <= rule.k_acc                 # no gate, or one whose two thresholds are equal (S <= 9)
    else:
        if noise_share is None:
            raise ValueError("the PROVISIONAL rule is gated by the subset's noise share: pass noise_share (lead ruling "
                             "58 1.9 (b))")
        passed = ratio <= np.where(gated_points(rule, noise_share), rule.k_acc, rule.k_acc_ungated)
    status[converged & ~passed] = Status.REJECTED_NOISE
    return status, ratio


def gated_points(rule: AcceptanceRule, noise_share) -> np.ndarray:
    """(n,) bool: the points whose noise_share exceeds the rule's gate (none without a gate; NaN is not above it)."""
    share = np.asarray(noise_share, dtype=np.float64)
    if rule.noise_share_gate is None:
        return np.zeros(share.shape, dtype=bool)
    return np.nan_to_num(share, nan=-np.inf) > rule.noise_share_gate
