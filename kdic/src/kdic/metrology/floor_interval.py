"""The confidence interval of a measured noise floor for its effective number of independent points (KR-080 (b) on a
single realisation; plan S6 fix round 3, W5; the lead's ruling of 2026-10-25).

Provenance: written from the chi-square law of a sample variance (Cochran's theorem) with Satterthwaite's effective
degrees of freedom for correlated Gaussian samples, and the influence-function covariance of metrology/uncertainty.py
(ARCH 6.4 item 4; KR-223); no third-party code.

A measured floor n (the standard deviation of one displacement component over N points of one realisation) has, for
Gaussian errors with correlation rho_ij between points i and j, Var(n^2) = 2 sigma^4 sum_ij rho_ij^2 / N^2. Matching
a chi-square law gives the effective number of independent points
    N_eff = N^2 / sum_ij rho_ij^2,  so the correlation length is L = N / N_eff = 1 + (2/N) sum_{i<j} rho_ij^2,
and nu = N_eff - 1 degrees of freedom (N_eff when the mean is known and not removed). The two-sided interval of the
true sigma at level c is [n sqrt(nu / chi2_{(1+c)/2}(nu)), n sqrt(nu / chi2_{(1-c)/2}(nu))]. KR-080 (b) for Lab
Release 1.0 (the lead's ruling 8, fix round 4; it replaces fix round 3's "inside the interval") is one-sided, since
the danger is a predicted sigma that is too small: it passes when pred / n >= (lo / n) (1 - band) and pred / n <=
upper (1.35, a 1.0 working limit); above the interval's upper end, within upper, it passes "conservative by x %"
(x = 100 (pred / n - 1)). rho_ij is K-DIC's own prediction: the cross-covariance of the two points'
influence functions over the reference pixels their subsets share (independent noise; zero beyond the subset
overlap), averaged per offset over `sample` points and applied to every pair at that offset (a stationary row or
lattice).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from kdic.metrology import uncertainty as uq
from kdic.status import Status


def rms_interval(measured: float, n_eff: float, level: float, *, mean_removed: bool = True) -> tuple[float, float]:
    """Two-sided `level` interval of the true sigma from a measured standard deviation (or RMS about a known mean)."""
    nu = float(n_eff) - (1.0 if mean_removed else 0.0)
    if not (nu > 0.0 and 0.0 < level < 1.0 and measured >= 0.0):
        raise ValueError(f"need n_eff above {1 if mean_removed else 0}, 0 < level < 1, measured >= 0; got "
                         f"{n_eff!r}, {level!r}, {measured!r}")
    hi_q, lo_q = chi2.ppf(0.5 + level / 2.0, nu), chi2.ppf(0.5 - level / 2.0, nu)
    return float(measured * math.sqrt(nu / hi_q)), float(measured * math.sqrt(nu / lo_q))


def effective_points(xs, ys, rho: dict) -> float:
    """N^2 / sum_ij rho(offset_ij)^2 over the point set (integer offsets; a missing offset has rho = 0)."""
    pts = {(int(x), int(y)) for x, y in zip(np.asarray(xs).tolist(), np.asarray(ys).tolist())}
    n = len(pts)
    total = 0.0
    for (ox, oy), r in rho.items():
        if r:
            total += r * r * sum((x + ox, y + oy) in pts for x, y in pts)
    return n * n / total


def predicted_correlation(pair, geometry, basis, xs, ys, q, s2, *, component: str = "v", sample=16,
                          solver: str = "icgn", gain_rule: str = "norm_ratio", threads=None) -> dict:
    """Mean predicted correlation of `component` (u or v) by integer offset (dx, dy), from `sample` points (a count,
    spread evenly, or a list of indices) to every point of the set within the subset reach; NaN rows are skipped."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    good = np.flatnonzero(np.isfinite(np.asarray(s2)[:, 0]) & np.all(np.isfinite(q), axis=1))
    index = (good[np.linspace(0, good.size - 1, min(int(sample), good.size)).astype(int)]
             if np.isscalar(sample) else np.asarray(sample, dtype=int))
    c = 0 if component == "u" else basis.n_mono
    reach = 2 * geometry.half
    sums: dict = {}
    for i in index:
        near = good[(np.abs(xs[good] - xs[i]) <= reach) & (np.abs(ys[good] - ys[i]) <= reach)]
        a = uq.influence_functions(pair, geometry, basis, xs[near], ys[near], q[near], threads=threads,
                                   gain_rule=gain_rule, solver=solver)
        k = int(np.flatnonzero(near == i)[0])
        var_i = uq.cross_covariance(geometry, a[k], a[k], s2[i], (0, 0))[c, c]
        for m, j in enumerate(near):
            off = (int(xs[j] - xs[i]), int(ys[j] - ys[i]))
            cov = uq.cross_covariance(geometry, a[k], a[m], s2[i], off)[c, c]
            var_j = uq.cross_covariance(geometry, a[m], a[m], s2[j], (0, 0))[c, c]
            total, count = sums.get(off, (0.0, 0))
            sums[off] = (total + cov / math.sqrt(var_i * var_j), count + 1)
    rho = {off: total / count for off, (total, count) in sums.items()}
    rho[(0, 0)] = 1.0
    return rho


@dataclass(frozen=True)
class FloorInterval:
    measured: float              # standard deviation (or RMS about the known mean) of the component, accepted points
    predicted_rms: float         # RMS of the predicted sigma over the same points
    lo: float
    hi: float
    n_points: int
    n_eff: float
    correlation_length: float    # N / N_eff
    level: float

    @property
    def inside(self) -> bool:
        return self.lo <= self.predicted_rms <= self.hi


def kr080b_verdict(ci: FloorInterval, band: float, upper: float) -> tuple[bool, str]:
    """(passed, verdict) of KR-080 (b) by the lead's ruling 8: ratios to the measured floor n (module docstring)."""
    ratio, lo, hi = ci.predicted_rms / ci.measured, ci.lo / ci.measured, ci.hi / ci.measured
    floor = lo * (1.0 - band)
    head = f"pred / n {ratio:.4f}, interval [{lo:.4f}, {hi:.4f}] at {ci.level:g}, N_eff {ci.n_eff:.1f}"
    if ratio < floor:
        return False, f"{head}: too small (below {floor:.4f} = lower end x (1 - {band:g})): error bars over-trusted"
    if ratio > upper:
        return False, f"{head}: above the conservative limit {upper:g}"
    if ratio > hi:
        return True, f"{head}: conservative by {100.0 * (ratio - 1.0):.1f} % (above the interval, within {upper:g})"
    if ratio < lo:
        return True, f"{head}: below the interval, within the band ({floor:.4f})"
    return True, f"{head}: inside the interval"


def interval_for_result(result, reference, current, noise, *, level: float, component: str = "v",
                        mean_removed: bool = True, truth: float = 0.0, sample: int = 16) -> FloorInterval:
    """The interval for one `kdic.solve_points` result (its accepted points) on the pair it was solved from, with the
    noise model it used. With mean_removed=False the RMS is taken about `truth` (nu = N_eff). A smoothed result given
    no noise is refused: its run had no noise estimate (lead ruling 176 (g) R-2; red team of round 4b-F, G-4)."""
    from kdic.commands.solve_points import _noise, smoothed_ops
    from kdic.core import screen
    from kdic.core.basis import get_basis
    from kdic.core.subset import SubsetGeometry
    from kdic.settings import AnalysisSettings
    settings = AnalysisSettings.from_document(result.blocks["settings"])
    if noise is None and smoothed_ops(settings):
        from kdic.image.prefilter import NO_SINGLE_IMAGE_ESTIMATE  # noqa: PLC0415
        raise ValueError("KR-080 (b)'s interval needs the noise model the run used, and this result's run had none: "
                         + NO_SINGLE_IMAGE_ESTIMATE.format(ops=smoothed_ops(settings)))
    basis, geometry = get_basis(settings.shape_function.family), SubsetGeometry.from_settings(settings.subset)
    pair = screen.ImagePair.build(reference, current, degree=settings.interpolant.degree,
                                  tap_rule=settings.interpolant.tap_rule,
                                  full_scale=result.blocks["screening"]["full_scale"])
    model = _noise(noise, pair.reference, pair.current)[0]
    d, ok = result.blocks["diagnostics"], np.asarray(result.status[0]) == Status.CONVERGED
    xs, ys = np.asarray(result.x, dtype=np.float64), np.asarray(result.y, dtype=np.float64)
    s2 = uq.residual_noise(pair, model, geometry, basis, xs, ys, d["q_solved"], d["gain"], ok).s2
    rho = predicted_correlation(pair, geometry, basis, xs, ys, d["q_solved"], s2, component=component, sample=sample,
                                solver=result.blocks["solver"]["method"], gain_rule=result.blocks["solver"]["gain_rule"])
    values = np.asarray(getattr(result, component)[0])[ok]
    sigma = np.asarray(getattr(result, "sigma_" + component)[0])[ok]
    measured = float(np.std(values, ddof=1)) if mean_removed else float(np.sqrt(np.mean((values - truth) ** 2)))
    n_eff = effective_points(xs[ok], ys[ok], rho)
    lo, hi = rms_interval(measured, n_eff, level, mean_removed=mean_removed)
    return FloorInterval(measured, float(np.sqrt(np.mean(sigma ** 2))), lo, hi, int(ok.sum()), float(n_eff),
                         float(ok.sum() / n_eff), float(level))
