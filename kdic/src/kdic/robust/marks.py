"""The warning marks of a robust run that rest on the stated uncertainty (TRAIN8 fix unit FIX-SEED; lead ruling 240,
decision D3; the benchmark RQ-BENCHRUN's three unmarked values beyond 0.5 px).

Provenance: written by the FIX-SEED builder from ruling 240's D3 ("A kept value whose own stated uncertainty admits
half a pixel (3 sigma at or above 0.5 px [prop]) carries a warning mark (HIGH_UNCERTAINTY) ... The third case (far
from the guide, a stated sigma ten times too small, missed by the outlier test) is found and marked by the cheapest
honest rule the fix unit can show on the benchmark") and the benchmark's stored arrays
(the unit's own benchmark run); no third-party code.

Three rules, applied by `robust.run._frames` to every frame after its ladder, in this order (`after_ladder`):
1. `neighbours`: a kept value whose sigma does not already hold its distance from its neighbours (KEPT_LOW_QUALITY
   does: `ladder.recheck` and the relaxed rung put that distance into it; this is not a doubt test, so a value with
   any other warning mark, SEED_DOUBTFUL alone among them, is tested) and lies farther from the median prediction of
   its kept neighbours (`ladder.predictions`: the trusted ones, with no warning mark of the register, where there are
   at least three, `neighbours.doubtful`, unit SIGMA; or, when it disagrees more with them, the neighbours that
   passed the run's own rule (the predictor before unit SIGMA) or all its kept neighbours, `neighbours.widest`: a
   doubtful neighbour never vouches for a value, but may raise doubt about it; each
   neighbour within `neighbour_steps` lattice steps carried to the point by the median of their measured gradients,
   at least NEIGHBOURS_MIN of them) than both RESIDUAL_PX and RESIDUAL_K times its stated sigma has that distance
   added to its stated sigma in quadrature, component by component. Its sigma then covers what its neighbours say,
   and rule 2 marks it (its sigma now exceeds RESIDUAL_PX, and HIGH_K x RESIDUAL_PX > HIGH_PX). A value that already
   carries a warning mark of the register has ANY distance added (unit SIGMA, item 2 (b)): RESIDUAL_PX and RESIDUAL_K
   are there so that a small disagreement does not mark an unmarked value, while a marked value's sigma must cover
   whatever its trusted neighbours say (D-167e; the prediction's own error is then in its sigma too, which errs on
   the safe side), and the LENGTH of the disagreement enters both components (the neighbours tell how far such a
   value may be off, not reliably in which direction: at the 11 Nov plate's hole a value 0.15 px off in v stated its
   neighbours' disagreement in u); it gains no mark unless its 3 sigma then reach HIGH_PX. The benchmark's marked values
   beyond 3 sigma at 3a60e94a were such values: SATURATED ones pulled by partly clipped, image-fixed glare (0.005 to
   0.05 px off, stating 0.002 to 0.012 px, with a residual near the noise) and RECOVERED ones re-acquired against
   frame 0 (0.01 to 0.14 px off, stating the one pair's 0.003 to 0.009 px). On the benchmark's
   stored arrays (both robust runs, 43 cases; a plane fit of the neighbours there) this rule marks the 11 Nov worst
   case's unmarked 0.51 px value (stated 0.039, 0.050 px; its neighbours are right), and nowhere a value within
   0.1 px of the truth; on the 9 clean cases it marks 10 (settings as set) and 8 (automatic) values, all beside the
   hole of the plate in tension and all more than 0.1 px off. The cheaper rule "GUIDE_FAR is a warning" would mark 2
   and 3 values of the clean cases but 2 749 and 1 071 values of the imperfect ones (occlusion, shadow), all but two
   within 0.05 px of the truth, so it is not the honest one.
1b. `Pull` (unit SIGMA, items 2 (b) and 3): a kept value whose subset holds saturated pixels (share > 0, flag
   SATURATED) states their pull: partly clipped photosites are image-fixed and pull the match towards zero motion
   between the pair's two images by a part of that motion that grows with their share (THEORY E1b), with a residual
   near the noise; in a chained run each increment's pull adds to the total. B = B_before + share x |d| per
   component (d: the value's motion from the image it was solved against; B starts again for a value solved against
   frame 0: a single reference, a ladder rung, a RECOVERED value), and sigma becomes hypot(sigma, PULL_KAPPA x B).
   PULL_KAPPA is calibrated on half of the benchmark's cases and checked on the other half (register SSIGMA.pull_kappa).
1r. `posterior` (unit SIGMA2, rule R): a kept value without KEPT_LOW_QUALITY (and without SEED_DOUBTFUL, unit SIGMA4:
   both marks carry the factor) states sigma x sqrt(max(1, ratio)), the a
   posteriori variance factor (its docstring); after rule 1, so that rule 1 judges the noise sigma as before. The
   factor scales the whole covariance of the solve (unit SIGMA3): cov_uv and, in a run that keeps it, the gradient
   covariance are multiplied by max(1, ratio) at the same values, so the stated u-v correlation is the solve's. No
   other rule of this module touches cov_uv or the gradient covariance: each adds an independent error to the
   variance of u and of v.
1s. `shape` (unit SIGMA2, rule S; ruling 248 (c)): every kept value with at least NEIGHBOURS_MIN trusted neighbours
   states the first-order subset's model error where the strain varies inside it, M (M + 1) / 6 (|u_xx| + |u_yy|)
   per component (its docstring derives it), the second derivatives from a plane through the measured gradients.
   At 37031f23 the plate with a hole held 265 of the benchmark's 555 unmarked values beyond 3 stated sigma (up to
   0.24 px off stating 0.01 px), 207 of them within 3 sigma of the field projected on the first-order shape function.
   With the run's subset information (`robust.subset_info`, unit T8-SPARSE, ruling 263) the term is, per component,
   the larger of that one and the subset's OWN: sum_c |B_c| |c_c| over the six curvatures c (u_xx, u_xy, u_yy, v_xx,
   v_xy, v_yy; u_xy the mean of d F00 / dy and d F01 / dx), B the translation rows of H^-1 G in the reference image.
   M (M + 1) / 6 is that term for a subset whose information is spread evenly; RED3's kirsch_sparse2 kept a value
   0.736 px off stating 0.153 px because its subset's pattern sat in one or two spots off the centre, where the same
   curvature moves the centre several times more (plans/logs/T8-SPARSE.md). The larger of the two: a sigma only grows.
1t. `bend` (unit T9-SIGMA, gap G16), right after rule S, which it leaves as it was: every value rule S judged
   states at least hypot(the sigma before rule S, the uniform term with each curvature's size the larger of the
   plane's and the largest, over the subset's own extent (offsets -M, 0, M in x and y, read at most
   `neighbours.REACH` times the fitted points' span beyond them), of the same derivative of a quadratic fit
   through the same trusted gradients, where at least `neighbours.QUAD_MIN` points give it full rank).
   T8-SPARSE's review M1: the plane is the neighbourhood's mean, and beside a hole the curvature grows towards the
   hole, whose side has no neighbours: with exact gradients of a field of Kirsch's form the plane's term fell short
   of the subset's own first-order model error at about half the points beside the hole, by up to a factor 2
   (kdic/tests/test_t9_sigma_curvature.py). A sigma only grows; rule 3's weighted terms stay rule S's.
   A quadratic's derivative counts only beyond `neighbours.GATE_Z` standard errors predicted from the value's own
   sigma before rule S (T9-SIGMA-F3, ruling 284 (b): on T9-NOISE's fixture the fit read noise as curvature and
   marked 12 values no worse than the unmarked; kdic/tests/test_t9_sigma_noise_gate.py).
1c. `below_floor` (unit SIGMA2): an unmarked value whose disagreement with its neighbours exceeds RESIDUAL_K times
   its sigma states it, with no RESIDUAL_PX floor (268 of the 555: dark, unevenly lit or shadowed subsets, 0.01 to
   0.33 px off, their neighbours 0.01 to 0.25 px away). Rule 1 itself is unchanged. Its fourth predictor (unit
   T9-SIGMA, gap G22b; PENDING_FIXES, ruling 250 (b)1) is `value_plane`, a least-squares plane through the trusted
   neighbours' VALUES (at least PLANE_MIN, full rank, unweighted; the rule stated before any benchmark number): the
   larger disagreement of it and `widest` is the one stated, because the gradient-carried median carries every
   neighbour with one gradient, which in dark noisy subsets can be biased and, from a one-sided neighbourhood, put
   the median prediction on a wrong value.
2. `high_uncertainty`: a kept value whose stated uncertainty admits half a pixel, HIGH_K x hypot(sigma_u, sigma_v)
   >= HIGH_PX, or whose sigma is not finite, carries Flag.HIGH_UNCERTAINTY: a warning mark that keeps the value
   (D-167b). On the benchmark it marks the two strong-noise values (stated 0.27, 0.16 and 0.49, 0.57 px) and no value
   of a clean case.
3. `thin` (unit T8-SPARSE, ruling 263): with the run's subset information, a kept value whose solved subset holds
   fewer than `subset_info.MIN_FEATURES` of the preflight's pattern features (GPG2 5.2.7: "a minimum of three DIC
   pattern features") and whose weighted model error (rule S's own term) exceeds, in u or v, the sigma it stated
   before rule S carries Flag.SPARSE_PATTERN, a warning that keeps the value. On such a subset rule S's estimate is
   itself short: its curvature comes from a plane through the neighbours' gradients, which their own subsets smooth,
   and a local quadratic misses higher terms (RED3's draw d: estimated 0.12 px, off 0.65 px). Where the weighted term
   stays below the noise sigma the field is first-order within the noise, and a thin subset is as good as its noise
   says (the benchmark's clean spray_sparse holds a quarter of its 31 px subsets thin; p95 0.013 px).
No rule ever touches a lost point, a value or a status; rule 1 changes the sigma of an unmarked value only where
rule 2 then marks it, rules S and 1c change it wherever their term is there (a mark only by rule 2).
Measured at the unit's tip with RQ-BENCHRUN's own script (scored by the unit's scoring script
against RQ-BENCHRUN's rows): every value and status of the 43 cases (settings
as set) and of 11 cases (automatic) equals the earlier run's; the three unmarked values beyond 0.5 px are marked
(the 0.51 px value now states 0.054, 0.362 px); on the 9 clean cases 10 (as set) and 4 (automatic) values are
newly marked, all on the plate with a hole and all where the benchmark has no answer (their subsets reach into the
hole), none with a known answer (rule 1 also moved the sigma of 2 values beside the hole that RECOVERED had marked
already); marked values beyond 3 stated sigma went from 85 to 80 (as set) and stayed 12 (automatic).
"""
from __future__ import annotations

import numpy as np
from numpy.linalg import _umath_linalg

from kdic.robust.neighbours import WARNING, balls, curvature_terms, doubtful, padded, value_plane, widest
from kdic.robust.subset_info import MIN_FEATURES
from kdic.status import Flag

HIGH_K, HIGH_PX = 3.0, 0.5      # [prop] D3: 3 sigma at or above 0.5 px is a warning
RESIDUAL_PX = 0.25              # [prop] half the 0.5 px bound: a smaller disagreement with the neighbours is not news
RESIDUAL_K = 3.0                # [prop] and it must exceed 3 stated sigma: the point's own noise does not explain it
NEIGHBOURS_MIN = 3              # [prop] fewer predicting neighbours say nothing
PULL_KAPPA = 0.01               # SIGMA (rule 1b): the pull per unit share and motion; register SSIGMA.pull_kappa
#                                 (calibrated on the benchmark's split: FIT half 35 of 3564, CHECK half 40 of 4258)
OWN_RUNG = 0                    # `ladder.OWN`: the engine's own (chained) solve; every rung solves against frame 0
HIGH = np.uint16(Flag.HIGH_UNCERTAINTY)
DOUBT = np.uint16(Flag.KEPT_LOW_QUALITY)   # rule 1's exemption: its sigma holds its distance (not the doubt set)
FACTORED = np.uint16(Flag.KEPT_LOW_QUALITY | Flag.SEED_DOUBTFUL)   # rule R's exemption: the marks of a kept value
#                                 that carries the variance factor already (`posterior`; SEED_DOUBTFUL: unit SIGMA4)
RECOVERED = np.uint16(Flag.RECOVERED)
SPARSE = np.uint16(Flag.SPARSE_PATTERN)


def neighbours(fr, xs, ys, radius: float) -> int:
    """Rule 1 (module docstring) on the frame's working arrays; returns how many values it changed."""
    carried = getattr(fr, "from_mark", None)          # SIGMA: KEPT_LOW_QUALITY from a marked start holds no distance
    held = ((fr.flags & DOUBT) != 0) & (True if carried is None else ~carried)
    at = np.flatnonzero(fr.alive & ~held & np.isfinite(fr.u) & np.isfinite(fr.v))
    if at.size == 0:
        return 0
    du, dv, n, _, _ = widest(fr, xs, ys, at, radius, fr.u[at], fr.v[at])      # SIGMA: doubt may raise doubt
    far = np.hypot(du, dv)
    sig = np.hypot(fr.sigma_u[at], fr.sigma_v[at])
    marked = (fr.flags[at] & WARNING) != 0                             # SIGMA: a marked value, any size (rule 1)
    news = np.where(marked, far > 0.0, (far > RESIDUAL_PX) & ~(far <= RESIDUAL_K * sig))
    hit = (n >= NEIGHBOURS_MIN) & np.isfinite(far) & news
    idx = at[hit]
    length = np.hypot(du[hit], dv[hit])                  # SIGMA: a marked value takes the length in each component
    add_u, add_v = np.where(marked[hit], length, du[hit]), np.where(marked[hit], length, dv[hit])
    fr.sigma_u[idx] = np.hypot(np.nan_to_num(fr.sigma_u[idx]), add_u)
    fr.sigma_v[idx] = np.hypot(np.nan_to_num(fr.sigma_v[idx]), add_v)
    return int(idx.size)


class Pull:
    """Rule 1b (module docstring), the pull of saturated pixels on a value, frame by frame of one run: per point the
    pull B (px, per component) of the chain its value stands on and that value. chained: the run's reference is not
    the single one (its values add increments)."""

    def __init__(self, n_points: int, chained: bool):
        self.chained = bool(chained)
        self.bu, self.bv = np.zeros(n_points), np.zeros(n_points)
        self.lu, self.lv = np.zeros(n_points), np.zeros(n_points)    # the last kept value (frame 0: at rest)

    def apply(self, fr) -> int:
        """Add PULL_KAPPA x B to the stated sigma of every kept value whose subset holds saturated pixels, in
        quadrature per component; returns how many values it changed."""
        alive = fr.alive & np.isfinite(fr.u) & np.isfinite(fr.v)
        again = (fr.rung != OWN_RUNG) | ((fr.flags & RECOVERED) != 0) | (not self.chained)   # against frame 0
        share = np.where(alive, np.nan_to_num(fr.share), 0.0)
        bu = np.where(again, 0.0, self.bu) + share * np.abs(np.nan_to_num(fr.u) - np.where(again, 0.0, self.lu))
        bv = np.where(again, 0.0, self.bv) + share * np.abs(np.nan_to_num(fr.v) - np.where(again, 0.0, self.lv))
        self.bu, self.bv = np.where(alive, bu, self.bu), np.where(alive, bv, self.bv)
        self.lu, self.lv = np.where(alive, fr.u, self.lu), np.where(alive, fr.v, self.lv)
        at = np.flatnonzero(alive & (share > 0))
        fr.sigma_u[at] = np.hypot(fr.sigma_u[at], PULL_KAPPA * self.bu[at])
        fr.sigma_v[at] = np.hypot(fr.sigma_v[at], PULL_KAPPA * self.bv[at])
        return int(at.size)


def posterior(fr) -> int:
    """Rule R (unit SIGMA2; the whole covariance: unit SIGMA3, rulings 254 (c)4 and 255): the residual a kept value
    left is znssd_ratio times what the noise model explains, and a least-squares covariance scales with the residual
    variance, so sigma_u, sigma_v -> x sqrt(max(1, ratio)) and cov_uv and the gradient covariance (the WG block of
    the same solve, in a run that keeps it) -> x max(1, ratio): the a posteriori variance factor
    core/adaptive_subset.py gives its kept low-quality points (KEPT_LOW_QUALITY values are left alone: they carry
    it, or their sigma holds their distance; SEED_DOUBTFUL values alike, unit SIGMA4: `core.seed_doubt.keep` gives
    the factor to a value it keeps, which rule R scaled a second time, by sqrt(ratio) = 2 to 10 on T8-SEED's pair;
    the mark is wider than the factor, as KEPT_LOW_QUALITY's is: a value of a doubtful seed that passed the noise
    rule itself states the engine's sigma). The stated u-v correlation cov_uv / (sigma_u sigma_v) is then the
    solve's, to 4.5 eps (five roundings of half an ulp here, two in each quotient), and the 2 x 2 matrix stays
    positive semi-definite; every other rule adds an independent error to the variance of u and of v and leaves the
    rest. The rule acts where its sigma factor sqrt(ratio) is above 1 in float64 (ratio = 1 + 2^-52 scales nothing).
    Returns how many values it changed."""
    at = np.flatnonzero(fr.alive & ((fr.flags & FACTORED) == 0) & np.isfinite(fr.ratio) & (fr.ratio > 1.0))
    f = np.sqrt(fr.ratio[at])
    at, f = at[f > 1.0], f[f > 1.0]
    fr.sigma_u[at] = fr.sigma_u[at] * f
    fr.sigma_v[at] = fr.sigma_v[at] * f
    fr.cov_uv[at] = fr.cov_uv[at] * fr.ratio[at]
    if fr.gradient_cov is not None:
        fr.gradient_cov[at] = fr.gradient_cov[at] * fr.ratio[at][:, None, None]
    return int(at.size)


def shape(fr, xs, ys, radius: float, info=None, terms=None) -> int:
    """Rule S (unit SIGMA2): the first-order subset's model error where the strain varies inside it, added in
    quadrature to every kept value with at least NEIGHBOURS_MIN trusted kept neighbours within `radius`. The least-
    squares line through u0 + u' x + u'' x^2 / 2 over x = -M .. M is off at its centre by u'' M (M + 1) / 6, so
    c_u = M (M + 1) / 6 (|u_xx| + |u_yy|) (c_v alike; M the value's own half-width), the second derivatives from a
    least-squares plane through the measured gradients F of the value and its trusted neighbours (a doubtful
    gradient never enters). In a chained run F is the total gradient, whose curvature sums the increments'.
    The planes of the points with the same number of trusted neighbours are solved in one stack (T8-RESP), each
    exactly as one call per point solved it. info: the run's `subset_info.SubsetInfo` (unit T8-SPARSE): c_u and c_v
    are then the larger of that term and the subset's own weighted one (module docstring, 1s), and `terms` (P, 2),
    when given, receives the weighted terms (NaN where none was made). Returns how many values it changed."""
    alive = fr.alive & np.isfinite(fr.u) & np.isfinite(fr.v) & np.isfinite(fr.F).all(axis=(1, 2))
    src = np.flatnonzero(alive)
    if src.size == 0:
        return 0
    row, col = balls(xs, ys, src, src, radius)
    j = src[col]
    sure = ~doubtful(fr)[j]
    row, j = row[sure], j[sure]
    them, count = padded(row, j, src.size, -1)
    changed = 0
    for m in np.unique(count[count >= NEIGHBOURS_MIN]):      # T8-RESP: the points with m trusted neighbours at once
        rows = np.flatnonzero(count == m)
        p = src[rows]
        at = np.concatenate([p[:, None], them[rows, :m]], axis=1)       # the value first, then its neighbours in order
        a = np.stack([np.ones(at.shape), (xs[at] - xs[p][:, None]).astype(np.float64),
                      (ys[at] - ys[p][:, None]).astype(np.float64)], axis=-1)
        coef = _planes(a, fr.F[at].reshape(at.shape[0], at.shape[1], 4))    # rows 1, 2: d/dx, d/dy of F
        half = (fr.subset[p].astype(np.float64) - 1.0) / 2.0
        k = half * (half + 1.0) / 6.0
        cu = k * (np.abs(coef[:, 1, 0]) + np.abs(coef[:, 2, 1]))      # u_xx = d F00 / dx, u_yy = d F01 / dy
        cv = k * (np.abs(coef[:, 1, 2]) + np.abs(coef[:, 2, 3]))      # v_xx = d F10 / dx, v_yy = d F11 / dy
        if info is not None:                                          # T8-SPARSE: the subset's own information
            wu, wv = _weighted(info, p, fr.subset[p], coef)
            if terms is not None:
                terms[p, 0], terms[p, 1] = wu, wv
            cu, cv = np.fmax(cu, wu), np.fmax(cv, wv)                 # fmax: no weights (NaN) keeps the uniform term
        fr.sigma_u[p], fr.sigma_v[p] = np.hypot(fr.sigma_u[p], cu), np.hypot(fr.sigma_v[p], cv)
        changed += rows.size
    return changed


def _weighted(info, p: np.ndarray, sizes: np.ndarray, coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(w_u, w_v): sum_c |B_c| |c_c| per point p (module docstring, 1s), B at each point's own subset size."""
    curv = np.abs(np.stack([coef[:, 1, 0], 0.5 * (coef[:, 2, 0] + coef[:, 1, 1]), coef[:, 2, 1],
                            coef[:, 1, 2], 0.5 * (coef[:, 2, 2] + coef[:, 1, 3]), coef[:, 2, 3]], axis=1))
    rows = np.empty((p.size, 2, 6))
    for size in np.unique(sizes):
        at = sizes == size
        rows[at] = info.rows(p[at], int(size))
    w = np.einsum("nkc,nc->nk", np.abs(rows), curv)
    return w[:, 0], w[:, 1]


def _planes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """np.linalg.lstsq(a[i], b[i], rcond=None)[0] for every i of a stack of equal shapes, bit for bit: the kernel that
    call runs, with its rcond and its error state, one matrix at a time inside (T8-RESP: one call per stack, not per
    point; the per-point call held the window's screen thread off the interpreter lock)."""
    m, n = a.shape[-2:]
    with np.errstate(call=np.linalg._linalg._raise_linalgerror_lstsq, invalid="call", over="ignore",
                     divide="ignore", under="ignore"):
        x, _, _, _ = _umath_linalg.lstsq(a, b.astype(np.float64), np.finfo(np.float64).eps * max(n, m),
                                         signature="ddd->ddid")
    return x


def below_floor(fr, xs, ys, radius: float) -> int:
    """Rule 1c (unit SIGMA2): an UNMARKED kept value whose widest disagreement with its neighbours (`widest`, as rule
    1) exceeds RESIDUAL_K times its stated sigma, with at least NEIGHBOURS_MIN predicting, has the disagreement added
    in quadrature per component: rule 1 without its RESIDUAL_PX floor, so a value 0.1 to 0.25 px from its neighbours
    no longer states a few hundredths of a pixel. It makes no mark itself (rule 2 marks a value whose 3 sigma then
    reach HIGH_PX). Returns how many values it changed."""
    at = np.flatnonzero(fr.alive & ((fr.flags & WARNING) == 0) & np.isfinite(fr.u) & np.isfinite(fr.v))
    if at.size == 0:
        return 0
    du, dv, n, _, _ = widest(fr, xs, ys, at, radius, fr.u[at], fr.v[at])
    qu, qv, qn = value_plane(fr, xs, ys, at, radius)                  # T9-SIGMA (G22b): the fourth predictor
    pu, pv = fr.u[at] - qu, fr.v[at] - qv
    far, plane = np.hypot(du, dv), np.hypot(pu, pv)
    take = np.isfinite(plane) & ~(plane <= far)                       # the larger disagreement (NaN: none predicts)
    du, dv, n, far = np.where(take, pu, du), np.where(take, pv, dv), np.where(take, qn, n), np.where(take, plane, far)
    hit = (n >= NEIGHBOURS_MIN) & np.isfinite(far) & (far > RESIDUAL_K * np.hypot(fr.sigma_u[at], fr.sigma_v[at]))
    idx = at[hit]
    fr.sigma_u[idx] = np.hypot(fr.sigma_u[idx], du[hit])
    fr.sigma_v[idx] = np.hypot(fr.sigma_v[idx], dv[hit])
    return int(idx.size)


def bend(fr, xs, ys, radius: float, noise_u: np.ndarray, noise_v: np.ndarray) -> int:
    """Rule 1t (module docstring; unit T9-SIGMA, gap G16), after rule S: every value rule S judged states at least
    hypot(noise, c) per component, noise the sigma it stated before rule S (`noise_u`, `noise_v`), c the term of
    `neighbours.curvature_terms`, gated by the same noise (T9-SIGMA-F3). np.maximum: a NaN sigma stays NaN (rule 2
    marks it). Returns how many grew."""
    idx, cu, cv = curvature_terms(fr, xs, ys, radius, noise_u, noise_v)      # T9-SIGMA-F3: the noise gate
    su, sv = np.hypot(noise_u[idx], cu), np.hypot(noise_v[idx], cv)
    grew = (su > fr.sigma_u[idx]) | (sv > fr.sigma_v[idx])
    fr.sigma_u[idx], fr.sigma_v[idx] = np.maximum(fr.sigma_u[idx], su), np.maximum(fr.sigma_v[idx], sv)
    return int(np.count_nonzero(grew))


def moved(stack, result) -> np.ndarray:
    """bool (F, P): the stated sigma or cov_uv of the frames (`stack(name)`, the ladder's arrays) differs from the
    engine's `result` (NaN equal to NaN), so `robust.finish.assemble` takes the point: a sigma the rules enlarged
    without a new mark is reported (unit SIGMA; before, only a moved status or flag made a point "touched"), and the
    result never states a covariance the frame does not hold (cov_uv: unit SIGMA3; rule R moves it with the sigma)."""
    out = np.zeros(np.shape(result.status), dtype=bool)
    for name in ("sigma_u", "sigma_v", "cov_uv"):
        a, b = stack(name), np.asarray(getattr(result, name), dtype=np.float64)
        out |= ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return out


def after_ladder(fr, xs, ys, radius: float, pull: Pull, info=None) -> None:
    """Rules 1, R, S, 1t, 1c, 1b, 2 and 3 in this order on a frame of a robust run (`robust.run._frames`): no rule can
    then take a mark away (rules R, S, 1t, 1c, 1b and rule 1's sigma only grow, rules 2 and 3 mark last); rule 1
    judges a value against its noise sigma before R scales it, and rules R, S and 1t come before rule 1c, so a
    disagreement the residual
    or the model error explains adds nothing more (unit SIGMA2). info: the run's `subset_info.SubsetInfo` (unit
    T8-SPARSE): rule S with the subset's own weights, and rule 3 after rule 2 (its mark changes no sigma of this
    frame: every rule before it judged the neighbours as they were). Without it, rules 1 to 2 as before."""
    neighbours(fr, xs, ys, radius)
    posterior(fr)
    noise_u, noise_v = fr.sigma_u.copy(), fr.sigma_v.copy()          # T8-SPARSE: the sigma stated before rule S
    terms = None if info is None else np.full((fr.status.size, 2), np.nan)
    if info is None:
        shape(fr, xs, ys, radius)              # the call of before (T8-RESP's point-by-point oracle patches `shape`)
    else:
        shape(fr, xs, ys, radius, info, terms)
    bend(fr, xs, ys, radius, noise_u, noise_v)                        # T9-SIGMA (G16): rule 1t
    below_floor(fr, xs, ys, radius)
    pull.apply(fr)
    high_uncertainty(fr)
    if info is not None:
        thin(fr, info, noise_u, noise_v, terms)


def thin(fr, info, noise_u: np.ndarray, noise_v: np.ndarray, terms: np.ndarray) -> int:
    """Rule 3 (module docstring; unit T8-SPARSE): Flag.SPARSE_PATTERN on every kept value whose solved subset holds
    fewer than MIN_FEATURES pattern features (`info.count` at its own size) and whose weighted model error `terms`
    (P, 2) exceeds the sigma it stated before rule S (`noise_u`, `noise_v`) in u or in v; NaN terms (no weights or
    too few trusted neighbours) mark nothing. It changes no value, sigma or status. Returns how many it marked."""
    at = np.flatnonzero(fr.alive & np.isfinite(fr.u) & np.isfinite(fr.v))
    if at.size == 0:
        return 0
    with np.errstate(invalid="ignore"):
        bends = (terms[at, 0] > noise_u[at]) | (terms[at, 1] > noise_v[at])
    held = np.full(at.size, np.inf)
    sizes = fr.subset[at]
    for size in np.unique(sizes):
        sel = sizes == size
        held[sel] = info.count(at[sel], int(size))
    hit = at[bends & (held < MIN_FEATURES)]
    fr.flags[hit] |= SPARSE
    return int(hit.size)


def high_uncertainty(fr) -> int:
    """Rule 2 (module docstring); returns how many kept values carry the mark."""
    sig = np.hypot(fr.sigma_u, fr.sigma_v)
    at = fr.alive & ~(HIGH_K * sig < HIGH_PX)
    fr.flags[at] |= HIGH
    return int(np.count_nonzero(at))
