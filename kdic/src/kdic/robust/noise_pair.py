"""The first pair's noise check of a robust run without static images (TRAIN9 unit T9-REAL-F, gap G14; lead ruling
282 (b)): `PairWatch` (photo 1 of a solve under the single-image estimate), `pair_estimate` (the correlated model
from the first pair's subset residuals) and `pair_record` (its record in blocks["robust"]["noise"]["pair_estimate"]).

Provenance: PAIR_NAME to PAIR_METHOD, `PairWatch`, `pair_record`, `_lag_rho` and `pair_estimate` were moved here
unchanged from `robust/noise_choice.py` by unit T9-INT3 (KR-155: noise_choice.py had grown to 419 lines with
T9-NOISE-F's subset rule); their provenance is noise_choice.py's (unit T9-REAL-F; the autocorrelation as
`image.noise_model.pair_autocorrelation`). No third-party code. `robust/noise_choice.py` imports all of them back, so
every caller reads them there as before (`noise_choice.pair_estimate`, `noise_choice.PAIR_NAME` and so on).
"""
from __future__ import annotations

import numpy as np

PAIR_NAME = "the noise estimated from the first pair of photos"
PAIR_REASON = "the engine's own single-image noise estimate set aside"
PAIR_NOISE_RATIO = 2.0      # the typical subset's residual over what the single-image noise explains [prop]
PAIR_TYPICAL_SHARE = 0.8    # a noise is the same over the image: this share of subsets within a factor 2 [prop]
PAIR_POINTS = 400           # the first pair's points the estimate reads, spread over the solved ones [prop]
PAIR_MIN_POINTS = 20        # fewer converged points: no estimate [prop]
PAIR_METHOD = ("normalised autocorrelation of the subset residuals e = (f - mean f) - lambda (g - mean g) of the "
               "first pair of photos (core.residual.parts at the pair's converged points), each divided by the noise "
               "the single-image estimate predicts there, on the pixel pairs inside one subset, over the subsets whose "
               "residual is within a factor 2 of the median subset's")


class PairWatch:
    """Photo 1 of a solve under the engine's own single-image noise estimate (T9-REAL-F, gap G14; `progress.solving`
    gives it the photo's counts): `tripped` when the noise rule rejected more than 1 - `need` of photo 1's points
    (REJECTED_NOISE). It never stops a solve."""

    def __init__(self, need: float):
        self.need, self.photos, self.tripped = float(need), 0, False

    def seen(self, kept: int, points: int, rejected: int | None = None, refused: int | None = None, *,
             status=None, flags=None) -> None:
        self.photos += 1
        if self.photos == 1 and points and rejected is not None and rejected / points > 1.0 - self.need:
            self.tripped = True


def pair_record(points: int, ratio, *, why: str, rho_max=None, rho_lag1=None, sigma=None, single=None,
                used: bool = False, bulk: int = 0) -> dict:
    """blocks["robust"]["noise"]["pair_estimate"]: what the first pair's check found (`pair_estimate`)."""
    return {"pair": [0, 1], "points": int(points), "typical_points": int(bulk), "residual_ratio": ratio,
            "rho_max": rho_max, "rho_lag_1": rho_lag1, "sigma_gl": sigma, "single_image_sigma_gl": single,
            "used": bool(used), "why": why, "method": PAIR_METHOD}


def _lag_rho(z: np.ndarray, geometry, max_lag: int) -> tuple[list, list, int]:
    """(lags, rho, pixels) of the rows `z` (subsets in the geometry's raster order) pooled over the subsets: rho at
    every lag of the half plane up to `max_lag` px (as `image.noise_model.pair_autocorrelation`), over the pixel pairs
    inside one subset."""
    h = int(geometry.half)
    grid = np.full((z.shape[0], 2 * h + 1, 2 * h + 1), np.nan)
    grid[:, geometry.dy + h, geometry.dx + h] = z
    side = grid.shape[1]
    lags, rho = [], []
    for dy in range(max_lag + 1):
        for dx in range(-max_lag, max_lag + 1):
            if dy == 0 and dx <= 0:
                continue
            x0, x1 = max(0, -dx), side - max(0, dx)
            p, q = grid[:, :side - dy, x0:x1], grid[:, dy:, x0 + dx:x1 + dx]
            both = np.isfinite(p) & np.isfinite(q)
            den = float(np.sqrt((p[both] ** 2).sum() * (q[both] ** 2).sum()))
            lags.append((dx, dy))
            rho.append(float((p[both] * q[both]).sum()) / den if den > 0 else float("nan"))
    return lags, rho, int(np.count_nonzero(np.isfinite(grid)))


def pair_estimate(solver, batch):
    """(model or None, record) of the noise of the first pair of photos (T9-REAL-F, gap G14; lead ruling 282 (b), its
    Q1 to T9-NOISE): for a run without static images, the engine's own estimate is the single-image one
    (`image.noise_model.single_image_curve`), which reads a smoothed noise (a denoising camera, a compressed image)
    many times too low, so the noise-referenced rule refuses the points and the stated sigma ignores the correlation.
    The pair's subset residuals (`core.residual.parts`) hold both images' noise. Over the typical subsets (within a
    factor 2 of the median subset's residual, so a few subsets on a crack, a shadow's edge or glare do not decide) the
    residual is compared with the noise the single-image estimate predicts (`residual_ratio`, the median), and its
    autocorrelation is read as `image.noise_model.pair_autocorrelation` reads a static pair's difference. The
    correlated model is returned only when both hold: the residual is more than PAIR_NOISE_RATIO times the predicted
    noise, and its correlation between pixels exceeds the engine's own RHO_THRESHOLD; then sigma_I is the typical
    residual's rms over sqrt 2 (two images of equal noise), homoscedastic, with the measured autocorrelation, so the
    engine's correlated model (`metrology.uncertainty.rho_table`) states sigma. White noise, which the single-image
    estimate reads right, gives a ratio near 1 and no model, so its run is unchanged."""
    from kdic.core import residual  # noqa: PLC0415  (the solver chain is loaded by the run already)
    from kdic.image import noise_model as nm  # noqa: PLC0415
    idx, e, var_ref, var_cur, _, _ = residual.parts(solver, batch)
    if idx.size < PAIR_MIN_POINTS:
        return None, pair_record(idx.size, None, why=f"only {idx.size} point(s) of the first pair converged, fewer "
                                                      f"than {PAIR_MIN_POINTS}: the noise was not estimated")
    predicted = var_ref + var_cur
    ratio = np.mean(e * e, axis=1) / predicted
    typical = float(np.median(ratio))
    bulk = (ratio >= typical / 2.0) & (ratio <= typical * 2.0)
    lags, rho, pixels = _lag_rho(e[bulk] / np.sqrt(predicted[bulk])[:, None], solver.geometry, nm.MAX_LAG)
    finite = [abs(r) for r in rho if np.isfinite(r)]
    rho_max = float(max(finite)) if finite else float("nan")
    sigma = float(np.sqrt(np.mean(e[bulk] ** 2) / 2.0))
    single = float(np.sqrt(np.mean(predicted[bulk]) / 2.0))
    lag1 = {"x": rho[lags.index((1, 0))], "y": rho[lags.index((0, 1))]}
    share = float(np.count_nonzero(bulk)) / idx.size
    used = bool(rho_max > nm.RHO_THRESHOLD and typical > PAIR_NOISE_RATIO and share >= PAIR_TYPICAL_SHARE)
    told = (f"on the first pair of photos the typical subset's residual is {typical:.1f} times the noise the "
            f"single-image estimate predicts ({single:.2f} GL), {share:.0%} of the subsets lie within a factor 2 of "
            f"it, and neighbouring pixels' residuals correlate up to {rho_max:.2f} (the engine names a noise "
            f"correlated above {nm.RHO_THRESHOLD:g})")
    why = (told + f": the photos' noise is smoothed (a denoising camera or a compressed image), which the single-image "
           f"estimate understates, so the run uses a correlated noise of {sigma:.1f} GL estimated from that pair, "
           "and the stated sigma allows for the correlation (KR-223)") if used else (
        told + f"; the single-image estimate stands (a correlated model needs the residual above "
        f"{PAIR_NOISE_RATIO:g} times the predicted noise, the correlation above {nm.RHO_THRESHOLD:g}, and at least "
        f"{PAIR_TYPICAL_SHARE:.0%} of the subsets alike: a residual that differs from subset to subset is a misfit "
        "(glare, a light change, a large deformation), not a noise)")
    found = pair_record(idx.size, typical, why=why, rho_max=rho_max, rho_lag1=lag1, sigma=sigma, single=single,
                        used=used, bulk=int(np.count_nonzero(bulk)))
    if not used:
        return None, found
    curve = nm.homoscedastic_curve(sigma)
    ac = nm.Autocorrelation(tuple(lags), tuple(rho), rho_max, True, nm.RHO_THRESHOLD, pixels, PAIR_METHOD)
    return nm.NoiseModel(curve, curve, ac, ("estimated by the robust profile from the first pair of photos "
                                            "(TRAIN9 G14): no static images were given",)), found
