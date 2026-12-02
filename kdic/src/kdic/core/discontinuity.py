"""Discontinuity detection level 1: three tests owned by the tested point (plan S7b track D; KR-090; ARCH 6.6).

Provenance: written by the S7b track D builder from plans/S7B_TRACKS.md section 1 ("Status precedence", "Order
inside after_dense", "Detection is on by default"), section 2 (stubs, rules 1-2) and the derivation of
validation/criteria/provisional/s7b_discontinuity.json (specification level), on S6's acceptance and covariance
(`core.accept`, `metrology.uncertainty.point_covariance`); no third-party code. A signature change is the lead's.

Rule 2: (a) the point's residual beyond a smooth warp one order above its own (ruling 78 (a)) against its chi-square
null; (b) its ZNSSD ratio against the median of N_b(p), the accepted guide nodes at Chebyshev distance <= g; (c) the
two-sided displacement jump predicted by the nearest accepted guide nodes at axial distance >= S in p's lattice row and
column: u and v, two axes, two sign patterns. Each of the N_TESTS = 10 one-sided tests runs at alpha_test = alpha_field
/ (N_px(ROI) x N_TESTS), so a frame of n_requested points gets any flag with probability <= alpha_field x n_requested /
N_px(ROI) (`field_bound`). alpha_field: `Discontinuity.alpha_field`, or the PROVISIONAL file when it is None. Every
threshold is a function of the settings and the ROI only (rule 1), and every statistic belongs to the tested point.

`core.frame_hooks.after_dense` (I0's dispatch) calls, per frame: `load_rule`, `test_level`, `field_bound`,
`tests_run`, `guide_predictors` (on the guide whose saturated nodes M marked MASKED) and `point_tests`. Tests import
this module, never the name `test_level` itself, which pytest would collect as a test.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

from kdic.core import discontinuity_sides as sides_mod, residual
from kdic.core.accept import PROVISIONAL_PATH as K_ACC_PATH, predicted_znssd0
from kdic.metrology import uncertainty as uq
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import DenseSolution, Guide
    from kdic.core.pairsolve import PairSolver
    from kdic.settings import AnalysisSettings

STATE = "built"
STUBS = ()
N_TESTS = 10                                   # one-sided tests per point: (a) 1, (b) 1, (c) 8 (rule 2)
TESTS = ("a", "b", "c")
# the uint8 `tests` of a point (diagnostics.npz); the two r_t gates of rule 2 (lead ruling 46 (d)): (c) not run because
# the own or either predictor's r_t exceeds r_max, and (c) run with no r_t gate because the batch carries no r_t
TEST_BITS = (("a", 1), ("b", 2), ("c", 4), ("c_not_run_r_t_above_r_max", 8), ("c_r_t_gate_not_available", 16))
# package data (core/provisional/, as s7b_mask_margin.json), byte-identical to CRITERIA_FILE (a test pins it), so
# that an installed or frozen kdic finds it without a repository (lead ruling 190 (c)(1)); a rule names CRITERIA_FILE
PROVISIONAL_PATH = _PACKAGED = Path(__file__).resolve().parent / "provisional" / "s7b_discontinuity.json"
CRITERIA_FILE = "validation/criteria/provisional/s7b_discontinuity.json"
SCHEMA = "kdic-provisional-discontinuity/1"
NO_R_T = "r_t gate not available (S6.1 not on main)"
SINGLE_IMAGE = sides_mod.SINGLE_IMAGE                # the reason, ruling 118 (a)(1)'s cost and (a)(6)'s own-node words
GUIDE_ORDER = ("u", "u_x", "u_y", "v", "v_x", "v_y")
_BIT = dict(TEST_BITS)


@dataclass(frozen=True)
class DiscontinuityRule:
    """The applied rule: alpha_field (per frame), its state ("PROVISIONAL", "user" or "stub"), basis and source."""

    alpha_field: float | None
    state: str
    basis: str
    source: str | None


def _empty(*shape) -> np.ndarray:
    return np.zeros((0, *shape))


@dataclass(frozen=True, eq=False)
class GuidePredictors:
    """The accepted guide nodes that may predict (never a node M marked MASKED), in the pair's reference image.

    xs, ys (n,) node centres; usable (n,) bool: CONVERGED (accepted, not MASKED); params (n, 6) true units in
    GUIDE_ORDER; cov (n, 6, 6) their full parameter covariance (true units), None without a predicted sigma; ratio
    (n,) ZNSSD / ZNSSD0 (ZNSSD itself without a noise model); g the lattice step; size S; nu the chi-square degrees of
    freedom of the run's subsets; run: the state of each test (`tests_run`); r_t (n,) the nodes' translation noise
    fraction (S6.1; the larger of u and v, NaN at a node that never predicts), None when the solver carries none;
    solver: the pair's solver (test (a)'s noise and interpolation terms), None on fakes (then r_a = residual^2);
    unsolved (n,) bool: the nodes the guide never solved to convergence or never reached (a status other than
    CONVERGED, REJECTED_NOISE or MASKED); status (n,) the nodes' statuses, neighbours (n, k) their lattice neighbours
    (-1: none) (lead ruling 123 (a)); all three for `discontinuity_sides.own_unsolved`, None on fakes."""

    xs: np.ndarray = field(default_factory=lambda: _empty())
    ys: np.ndarray = field(default_factory=lambda: _empty())
    usable: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    params: np.ndarray = field(default_factory=lambda: _empty(6))
    cov: np.ndarray | None = None
    ratio: np.ndarray = field(default_factory=lambda: _empty())
    g: int = 1
    size: int = 1
    nu: float = float("nan")
    run: Mapping[str, str] = field(default_factory=lambda: {t: "not run: no guide" for t in TESTS})
    r_t: np.ndarray | None = None
    solver: Any = None
    unsolved: np.ndarray | None = None
    status: np.ndarray | None = None
    neighbours: np.ndarray | None = None
    budget: np.ndarray | None = None      # T8-DISC: test (a)'s factor per dense point (`core.discontinuity_budget`)


# ------------------------------------------------------------------ the rule and its levels
def _relative(path: Path) -> str:
    return CRITERIA_FILE if Path(path) == _PACKAGED else Path(path).as_posix()


def load_rule(settings: AnalysisSettings) -> DiscontinuityRule:
    """The applied rule of `settings.discontinuity` (alpha_field from the settings, else the PROVISIONAL file)."""
    gate = f"; {NO_R_T}"
    given = settings.discontinuity.alpha_field
    if given is not None:
        return DiscontinuityRule(float(given), "user", f"Discontinuity.alpha_field (plan S7b rule 2){gate}", "settings")
    p = PROVISIONAL_PATH
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA or doc.get("state") != "PROVISIONAL":
        raise ValueError(f"{p} is not a {SCHEMA} file in state PROVISIONAL")
    alpha = doc.get("alpha_field")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 < alpha < 1.0:
        raise ValueError(f"{p}: alpha_field must be a number in (0, 1), got {alpha!r}")
    return DiscontinuityRule(float(alpha), "PROVISIONAL", f"{doc.get('label', '')}{gate}", _relative(p))


def test_level(rule: DiscontinuityRule, roi_pixels: int, n_tests: int) -> tuple[float, float]:
    """(alpha_test, z): the Bonferroni level alpha_field / (roi_pixels x n_tests) and its one-sided normal quantile
    (rule 2; a function of the settings and the ROI only, rule 1)."""
    if rule.alpha_field is None:
        return float("nan"), float("nan")
    alpha_test = rule.alpha_field / (int(roi_pixels) * int(n_tests))
    return alpha_test, float(stats.norm.isf(alpha_test))


def field_bound(rule: DiscontinuityRule, roi_pixels: int, n_requested: int) -> float:
    """alpha_field x n_requested / roi_pixels: the bound on any flag in an intact frame (rule 2)."""
    if rule.alpha_field is None:
        return float("nan")
    return rule.alpha_field * int(n_requested) / int(roi_pixels)


def threshold_a(nu: float, alpha: float) -> float:
    """Test (a) fires when r_a > chi2.isf(alpha, nu) / nu (the chi-square model of provisional/s6_k_acc.json)."""
    return float(stats.chi2.isf(alpha, nu) / nu)


def median_floor_b(nu: float, alpha: float) -> float:
    """c = chi2.ppf(alpha / 4, nu) / nu: the floor of test (b)'s denominator (r_b divides by max(median, c))."""
    return float(stats.chi2.ppf(alpha / 4, nu) / nu)


def threshold_b(nu: float, alpha: float) -> float:
    """Test (b) fires when r_b > t_b: P(ratio_p > t_b c) <= alpha / 2 and P(median < c) <= 2 F(c) = alpha / 2, with
    c = chi2.ppf(alpha / 4, nu) / nu (the union bound and Markov's inequality on the count; no independence)."""
    return float((stats.chi2.isf(alpha / 2, nu) / nu) / median_floor_b(nu, alpha))


def _k_acc_model() -> tuple[float, float]:
    """(c_rho, c_h) of the chi-square model of provisional/s6_k_acc.json (its derivation, cited)."""
    d = json.loads(Path(K_ACC_PATH).read_text(encoding="utf-8"))["derivation"]
    return float(d["c_rho"]), float(d["c_h"])


def degrees_of_freedom(solver: PairSolver) -> float:
    """nu = N / (c_rho c_h); c_rho from the S5 model's lag table for a 'correlated' model, else s6_k_acc.json's."""
    c_rho, c_h = _k_acc_model()
    rho = getattr(solver, "_rho", None)
    if rho is not None:
        c_rho = float(np.sum(np.asarray(rho, dtype=np.float64) ** 2))
    return solver.geometry.n_pix / (c_rho * c_h)


def tests_run(rule: DiscontinuityRule, solver: PairSolver) -> dict[str, str]:
    """Per test of TESTS, "run" or "not run: <reason>" (no noise model: (b) only; FA-GN: no predicted sigma, so no
    (c); a single-image noise estimate: (c) only; a solver without an image pair (S7's fakes): none).

    Tests (a) and (b) read the point's residual against the noise model's chi-square null, so their level holds only
    when intact residual is the model's noise. S5's single-image estimate (confidence "lower") gives no such bound:
    on real photos the residual of a rigid registration exceeds it at most points from image content that does not
    follow the motion, which S6 already reports as REJECTED_NOISE (plans/logs/STEPI_DISC2.md). Test (c) judges the
    displacement itself against sigma_pred, which an estimate that its own record calls an upper bound (texture
    leaks into it) can only widen."""
    if rule.alpha_field is None:
        return {t: "not run: no alpha_field" for t in TESTS}
    if getattr(solver, "pair", None) is None:
        return {t: "not run: no image pair" for t in TESTS}
    model = getattr(solver, "_model", None)
    if model is None:
        return {"a": "not run: no noise model", "b": "run", "c": "not run: no noise model"}
    c = "not run: no predicted sigma (FA-GN)" if getattr(solver, "method", "icgn") == "fagn" else "run"
    if getattr(model, "confidence", "normal") == "lower":
        return {"a": SINGLE_IMAGE, "b": SINGLE_IMAGE, "c": c}
    return {"a": "run", "b": "run", "c": c}


# ------------------------------------------------------------------ the predictors
_lattice_step = sides_mod.lattice_step             # moved to core.discontinuity_sides (KR-155)


def guide_predictors(guide: Guide, solver: PairSolver) -> GuidePredictors:
    """The predictors of tests (b) and (c) from the guide's accepted nodes (a node that is not CONVERGED, a node the
    saturation rule marked MASKED included, never predicts): their warps in true units, S6's ZNSSD ratio at the
    converged guide warp (NaN where (b) is not run) and the full parameter covariance
    (`metrology.uncertainty.point_covariance`; None where (c) is not run)."""
    from kdic.core import field as _field                 # field imports frame_hooks, which imports this module
    run = tests_run(_any_rule(), solver)
    n = guide.nodes.n
    basis = solver.guide_basis
    gb = _field._guide_batch(guide, basis, solver.geometry.scale)
    order = [basis.param_names.index(name) for name in GUIDE_ORDER]
    usable = (guide.status == Status.CONVERGED) & np.all(np.isfinite(guide.q), axis=1)
    out = dict(xs=gb.xs.astype(np.float64), ys=gb.ys.astype(np.float64), usable=usable, params=gb.params[:, order],
               g=_lattice_step(guide), size=int(solver.geometry.size), run=run,
               unsolved=~np.isin(guide.status, (Status.CONVERGED, Status.REJECTED_NOISE, Status.MASKED)),
               status=np.asarray(guide.status), neighbours=np.asarray(guide.nodes.neighbours))
    if run["b"] != "run" and run["c"] != "run":
        return GuidePredictors(ratio=np.full(n, np.nan), **out)
    znssd = 2.0 * (1.0 - gb.zncc)
    ratio = np.where(usable, znssd, np.nan) if run["b"] == "run" else np.full(n, np.nan)
    cov = None
    if getattr(solver, "_model", None) is not None:
        part = residual.parts(solver, gb)
        idx = part.idx
        q = gb.q[idx]
        if run["b"] == "run":                             # a single-image estimate runs (c) only (`tests_run`)
            nm = basis.n_mono
            interp = solver._interpolation_variance(gb.xs[idx], gb.ys[idx], q[:, 0], q[:, nm],
                                                    np.ones(idx.size, bool))
            znssd0 = predicted_znssd0(part.var_f, part.var_g, part.var_ref, part.var_cur + interp)
            ratio = np.full(n, np.nan)
            ratio[idx] = znssd[idx] / znssd0
        if run["c"] == "run" and idx.size:
            gain = np.sqrt(part.var_f / part.var_g)
            rn = uq.residual_noise(solver.pair, solver._model, solver.geometry, basis, gb.xs[idx], gb.ys[idx], q, gain,
                                   np.ones(idx.size, bool), solver.execution.threads)
            c = uq.to_true_units(basis, solver.geometry.scale, uq.point_covariance(
                solver.pair, solver.geometry, basis, gb.xs[idx], gb.ys[idx], q, rn.s2, solver._rho,
                threads=solver.execution.threads, gain_rule=solver._options.gain_rule))
            cov = np.full((n, 6, 6), np.nan)
            cov[idx] = c[:, order][:, :, order]
    return GuidePredictors(cov=cov, ratio=ratio, nu=degrees_of_freedom(solver), solver=solver,
                           r_t=_node_r_t(solver, gb, usable), **out)


def _node_r_t(solver: PairSolver, nodes, usable: np.ndarray) -> np.ndarray | None:
    """(n,) the nodes' r_t, max of u and v (NaN where not usable), None without S6.1's stats. `Guide` holds no r_t
    (pinned): the usable nodes are solved again from their warps (r_t is reference-side, S6.1 eq. 11)."""
    from kdic.core import pairsolve                       # local, like field above
    if not set(pairsolve.R_T) <= set(pairsolve.STAT_NAMES) or not usable.any():
        return None
    idx = np.flatnonzero(usable)
    out = np.full(nodes.n, np.nan)
    out[idx] = _r_t_max(solver.solve(nodes.xs[idx], nodes.ys[idx], nodes.q[idx], guide=True).r_t)
    return out


def _r_t_max(r_t: np.ndarray) -> np.ndarray | None:
    """Per point the larger of r_t_u and r_t_v (rule 2's gate reads either); None for an absent (n, 0) block."""
    return np.max(np.asarray(r_t, dtype=np.float64), axis=1) if np.shape(r_t)[1] else None


def _any_rule() -> DiscontinuityRule:
    """A rule with an alpha (the run states of `tests_run` do not depend on its value)."""
    return DiscontinuityRule(1e-3, "PROVISIONAL", "", None)


# ------------------------------------------------------------------ the tests
def _stat_a(dense: DenseSolution, norm: np.ndarray, pred: GuidePredictors) -> tuple[np.ndarray, Any, np.ndarray]:
    """(r_a, share, kept): r_a = mean e'^2 / (s1 + s2 + s_i), s_i S6's interpolation term and e' the residual beyond a
    smooth warp one order above the run's (`residual.beyond_smooth`), unless the run is affine and the misfit that the
    guide's curvature across p predicts (`discontinuity_sides.hessian`) is below 1 / nu, one of the null's nu degrees
    of freedom (the null already leaves 2 + n_p of them unremoved): then e itself, so a step between rigid or affine
    faces keeps test (a)'s full power (ruling 78 (a)). share for (b); fakes: residual^2, None. Means over the pixels
    beyond the ROI edge's margin (`residual.roi_keep`); kept: their fraction, which scales (a)'s nu (ruling 105 (e))."""
    solver, b = pred.solver, dense.batch
    if solver is None:
        return np.asarray(norm, dtype=np.float64) ** 2, None, np.ones(b.n)
    part = residual.parts(solver, b)
    idx = part.idx
    r_a, share, frac = np.full(b.n, np.nan), np.ones(b.n), np.ones(b.n)
    if idx.size:
        nm = solver.basis.n_mono
        si = solver._interpolation_variance(b.xs[idx], b.ys[idx], b.q[idx, 0], b.q[idx, nm], np.ones(idx.size, bool))
        hess = sides_mod.hessian(pred, b)[idx] if solver.basis.degree == 1 else None
        keep = residual.roi_keep(solver, b, idx)                        # None: every pixel beyond the margin
        kept, part_share, misfit = residual.beyond_smooth(solver, b, part, hess, keep)
        flat = misfit < 1.0 / pred.nu                                   # NaN (no estimate): the smooth residual
        kept[flat], part_share[flat] = residual.kept_mean(part.e[flat] ** 2, None if keep is None else keep[flat]), 1.0
        share[idx], frac[idx] = part_share, 1.0 if keep is None else keep.mean(axis=1)
        r_a[idx] = kept / (part.var_ref + part.var_cur + si)
    return r_a, share, frac


def _has_model(pred: GuidePredictors) -> bool:
    return pred.solver is None or pred.solver._model is not None


def _stat_b(dense: DenseSolution, pred: GuidePredictors, floor: float, share=None) -> np.ndarray:
    """r_b: the point's ratio (times test (a)'s share, <= 1) over max(median ratio of N_b(p), floor); NaN with an
    empty N_b(p) or a denominator <= 0. With a noise model the floor is c (`median_floor_b`), so a flag implies
    ratio_p > t_b c and the level holds without the median term; without one it is 0 (ZNSSD's scale is unknown)."""
    b = dense.batch
    own = b.znssd_ratio * (1.0 if share is None else share) if _has_model(pred) else 2.0 * (1.0 - b.zncc)
    ok = pred.usable & np.isfinite(pred.ratio)
    out = np.full(b.n, np.nan)
    pair = cKDTree(np.c_[b.xs, b.ys]).sparse_distance_matrix(cKDTree(np.c_[pred.xs[ok], pred.ys[ok]]),
                                                            pred.g + 1e-9, p=np.inf, output_type="ndarray")
    count = np.bincount(pair["i"], minlength=b.n)          # N_b(p) of every point as (point, node) pairs
    ratios, ends = pred.ratio[ok][pair["j"][np.argsort(pair["i"], kind="stable")]], np.cumsum(count)
    for k in np.unique(count[count > 0]):                  # one median per size of N_b(p), no call per point (T9-PERF)
        at = np.flatnonzero(count == k)
        med = np.median(ratios[ends[at, None] - k + np.arange(k)], axis=1)
        den = np.where(floor > med, floor, med)            # max(median, floor), the median when they are equal
        out[at[den > 0.0]] = own[at[den > 0.0]] / den[den > 0.0]
    return out


_rows, _side_nodes = sides_mod.lattice_line, sides_mod.side_nodes      # moved to core.discontinuity_sides (KR-155)
fires_c = sides_mod.fires_c                         # moved to core.discontinuity_sides unchanged (KR-155)
roi_edge = residual.roi_edge                       # point_tests' argument `residual` shadows the module there


def _test_c(dense: DenseSolution, pred: GuidePredictors, z: float, r_t_p) -> tuple[np.ndarray, np.ndarray,
                                                                                    np.ndarray]:
    """(fired, ran, gated) per point for test (c) (rule 2); a miss counts beyond z sigma_pred plus the node's
    smooth-field allowance (`discontinuity_sides.allowance`, lead ruling 78 (a))."""
    b = dense.batch
    nm = (b.params.shape[1]) // 2
    value = (b.params[:, 0], b.params[:, nm])
    sigma = (b.sigma_u, b.sigma_v)
    fired, ran, gated = np.zeros(b.n, bool), np.zeros(b.n, bool), np.zeros(b.n, bool)
    gate = r_t_p is not None and pred.r_t is not None
    r_max = _r_max() if gate else math.inf
    if gate:
        gated |= np.asarray(r_t_p, dtype=np.float64) > r_max
    sides = [_side_nodes(pred, b, axis) for axis in (0, 1)]
    if gate:
        for left, right in sides:
            for nodes in (left, right):
                ok = nodes >= 0
                gated[ok] |= np.asarray(pred.r_t, dtype=np.float64)[nodes[ok]] > r_max
    for axis, (left, right) in enumerate(sides):
        # a predictor needs a usable node beyond it for its allowance; without one that side does not predict
        far = (sides_mod.beyond(pred, left, axis, -1), sides_mod.beyond(pred, right, axis, 1))
        both = (far[0] >= 0) & (far[1] >= 0) & np.isfinite(sigma[0]) & np.isfinite(sigma[1]) & ~gated
        if not both.any():
            continue
        ran |= both
        i = np.flatnonzero(both)
        for c, (base, blk) in enumerate(((0, slice(0, 3)), (3, slice(3, 6)))):
            miss, spread = [], []
            for nodes, beyond in zip((left, right), far):
                n_ = nodes[i]
                d = np.c_[np.ones(i.size), b.xs[i] - pred.xs[n_], b.ys[i] - pred.ys[n_]]
                pr = np.einsum("ij,ij->i", pred.params[n_][:, blk], d)
                var_n = np.einsum("ij,ijk,ik->i", d, pred.cov[n_][:, blk, blk], d)
                miss.append(pr - value[c][i])
                s = sides_mod.allowance(pred, b.xs[i], b.ys[i], n_, beyond[i], axis, blk)
                spread.append(np.sqrt(sigma[c][i] ** 2 + var_n) + s / z)
            fired[i] |= fires_c(miss[0], spread[0], miss[1], spread[1], z)
    return fired, ran, gated


def _r_max() -> float:
    return float(json.loads(PROVISIONAL_PATH.read_text(encoding="utf-8"))["r_max"])


def point_tests(dense: DenseSolution, residual: np.ndarray, pred: GuidePredictors, rule: DiscontinuityRule,
                z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(flag bool (P,), tests uint8 (P,) of TEST_BITS, prior_status int8 (P,)): rule 2's tests on the points of
    `dense` whose solver exit reason is converged (status CONVERGED or REJECTED_NOISE); the status before a flag is
    kept (status precedence, section 1). On the single-image path a CONVERGED point whose own guide nodes are all
    unsolved or unreached, where the guide solved a node in its neighbourhood, is also flagged, with no test bit
    (`discontinuity_sides.own_unsolved`; rulings 112 (c)(1), 123 (a))."""
    b = dense.batch
    prior = np.array(b.status, dtype=np.int8)
    tests = np.zeros(b.n, np.uint8)
    judged = (b.exit_reason == Status.CONVERGED) & np.isin(b.status, (Status.CONVERGED, Status.REJECTED_NOISE))
    if rule.alpha_field is None or not math.isfinite(z) or not judged.any():
        return np.zeros(b.n, bool), tests, prior
    alpha = float(stats.norm.sf(z))
    with np.errstate(invalid="ignore", divide="ignore"):
        no_a = (np.full(b.n, np.nan), None, 1)
        r_a, share, f = _stat_a(dense, residual, pred) if pred.run.get("a") == "run" else no_a
        t_a = np.where(f < 1, stats.chi2.isf(alpha, pred.nu * f) / (pred.nu * f), threshold_a(pred.nu, alpha))
        tests[judged & (r_a > (t_a if pred.budget is None else t_a * pred.budget))] |= _BIT["a"]
        if pred.run.get("b") == "run" and math.isfinite(pred.nu):      # (b)'s own ratio is S6's, over the subset
            floor, edge = median_floor_b(pred.nu, alpha) if _has_model(pred) else 0.0, roi_edge(pred.solver, b)
            tests[judged & ~edge & (_stat_b(dense, pred, floor, share) > threshold_b(pred.nu, alpha))] |= _BIT["b"]
        if pred.run.get("c") == "run" and pred.cov is not None:
            r_t_p = _r_t_max(b.r_t)
            fired, ran, gated = _test_c(dense, pred, z, r_t_p)
            tests[judged & fired] |= _BIT["c"]
            tests[judged & gated] |= _BIT["c_not_run_r_t_above_r_max"]
            if r_t_p is None or pred.r_t is None:
                tests[judged & ran] |= _BIT["c_r_t_gate_not_available"]
    alone = judged & (b.status == Status.CONVERGED) & (pred.run.get("a") == SINGLE_IMAGE)     # ruling 112 (c)(1)
    flag = judged & (((tests & (_BIT["a"] | _BIT["b"] | _BIT["c"])) != 0) | sides_mod.own_unsolved(pred, b, alone))
    return flag, tests, prior
