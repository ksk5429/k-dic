"""`PairSolver`: S6's solve_points pipeline prepared once for one image pair, solved at many point batches (plan S7).

Provenance: written by the S7 interface builder (step I0) and completed by the S7 track B builder from
plans/S7_LAB_TRACKS.md sections 2-3 and kdic/commands/solve_points.py (S6, through its functions); no third-party
code. A field or signature change is the lead's, announced by notes file (kdic/tests/test_s7_interfaces.py pins them).

`build` runs, once per pair, what `kdic.solve_points` runs per call: the B-spline prefilter (`screen.ImagePair.build`),
the ROI mask, the noise model (S5; a given model, sigma_I in GL, or single-image estimates, flagged), the reference
noise image of the compensated increment, the pixel-noise correlation table, the acceptance rule
(`accept.resolve_rule` at the subset's pixel count, the PROVISIONAL gated k_acc(N) when the acceptance origin is
"default"; unit S6.1-L, ruling 58 1.9) and the table of the interpolation term of ZNSSD0 (`accept.half_pixel_error`).
`solve` then runs S6's per-batch steps in S6's order: prescreen, IC-GN or FA-GN, residual noise, the interpolation
term, ZNSSD0, acceptance (each point's noise share selects its threshold) and (on request) the point covariance. The
run-basis solves record which subsets lie above the gate, so `gated_count` gives a result's `gated_points`. It
equals `kdic.solve_points` bit for bit at the same points and initial warps (test B1, lead ruling 4: solve_points
delegating to PairSolver waits for 1.1). The input helpers are S6's own (`commands.solve_points`), so
the image hashing, the noise fallbacks, the gain rule and the refusal of a Gaussian pre-filter (GPG row A2) are one
implementation. Only the gather of the interpolation term is restated here, from a table built once per pair
instead of once per call (`_interpolation_variance`, the lines of `accept.interpolation_variance`; B1 pins them).
Every computation is per point, so a batch's split never changes a value (KR-044, KR-060).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

import kdic._testing as _testing
from kdic.commands.solve_points import _check_filtering, _gain_rule, _image, _noise, no_estimate, smoothed_ops
from kdic.core import accept as acc
from kdic.core import compat, gradient_cov, pair_prep, pixel_mask, screen
from kdic.core.pair_refusals import finite_refusals, full_scale_refusals  # noqa: F401  (a pure move, MERGE3B)
from kdic.core.basis import get_basis
from kdic.core.fagn import run_fagn
from kdic.core.fieldtypes import SolvedBatch
from kdic.core.frame_context import NO_CACHE, PairParts
from kdic.core.icgn import SolverOptions, run_icgn
from kdic.core.screen import STAT_NAMES
from kdic.core.subset import SubsetGeometry
from kdic.execution import Execution
from kdic.image import match_prefilter
from kdic.io.images import read_image
from kdic.metrology import uncertainty as uq
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.core.accept import AcceptanceRule
    from kdic.core.basis import Basis
    from kdic.core.screen import ImagePair
    from kdic.settings import AnalysisSettings

TRANSPORTED = ("u", "u_x", "u_y", "v", "v_x", "v_y")     # the guide-family terms carried to a child (ARCH 6.2)
INTO = ("guide", "run")


@dataclass(frozen=True, eq=False)
class PairSolver:
    """One reference-current pair, ready to solve.

    pair: the S6 `ImagePair` (prefiltered current image, reference tables); roi_mask: read-only bool (H, W) or None (no
    ROI); geometry: the run's `SubsetGeometry` (GPG row A6); basis: the run's shape-function `Basis` (row A8);
    guide_basis: the guide family's `Basis` (`Propagation.guide_family`, affine6); rule: the applied
    `AcceptanceRule`; noise_doc: the noise-model document of the result's `noise_model` block (source and model, or
    {"available": False}); image_sha256: (reference, current). The private fields hold what `solve` needs once per
    pair: the noise model, the reference noise image, the correlation table, the interpolation-term table, the solver
    options and method, the execution profile and the WG keep decision (A-H1, plan S8 rule 3); `_gated` is written by
    the run-basis solves (`gated_count`).
    """

    pair: ImagePair
    roi_mask: np.ndarray | None
    geometry: SubsetGeometry
    basis: Basis
    guide_basis: Basis
    rule: AcceptanceRule
    noise_doc: Mapping[str, Any]
    image_sha256: tuple[str, str]
    _model: Any = field(default=None, repr=False)
    _ref_var: np.ndarray | None = field(default=None, repr=False)
    _rho: np.ndarray | None = field(default=None, repr=False)
    _interp_table: np.ndarray | None = field(default=None, repr=False)
    _options: SolverOptions = field(default_factory=SolverOptions, repr=False)
    _method: str = field(default="icgn", repr=False)
    _execution: Execution = field(default_factory=Execution, repr=False)
    _saturation: tuple = field(default=(None, None), repr=False)          # plan S7b I0 (D-81b)
    _saturation_sources: tuple = field(default=((), ()), repr=False)
    _keep_gradient: bool = field(default=False, repr=False)               # S8 A-H1 (plan S8 rule 3)
    _gated: np.ndarray | None = field(default=None, repr=False)   # (H, W) bool: run-basis subsets above the gate
    rebuilt: tuple = field(default=(None, None), repr=False)     # X1-CHAN: `pair_prep.rebuilt_parts` per image

    @property
    def saturation(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(reference, current) read-only bool maps of saturated pixels, or None (`core.pair_prep`; D-81b)."""
        return self._saturation

    @property
    def saturation_sources(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The sources of the two maps (`core.pair_prep.saturation_sources`)."""
        return self._saturation_sources

    @property
    def shape(self) -> tuple[int, int]:
        """(H, W) of the pair's images."""
        return self.pair.shape

    @property
    def execution(self) -> Execution:
        return self._execution

    @property
    def keeps_gradient(self) -> bool:
        """True when `solve` keeps the WG gradient-covariance block (the run's strain method is WG; A-H1)."""
        return self._keep_gradient

    @property
    def method(self) -> str:
        """"icgn" or "fagn" (`ShapeFunction.solver`)."""
        return self._method

    @classmethod
    def build(cls, reference, current, settings: AnalysisSettings, *, roi_mask=None, noise=None, execution=None,
              full_scale=None, profile=None) -> PairSolver:
        """Prepare the pair (reference, current) once.

        reference, current: paths, `kdic.io.images.LoadedImage` or 2-D arrays (float arrays need `full_scale`);
        settings: the run's `AnalysisSettings`; roi_mask: bool (H, W) from `core.grid.roi_mask_for`, or None;
        noise: an S5 `NoiseModel`, one sigma_I in GL, or None (single-image estimates for this pair, flagged; on
        smoothed images none, so KR-011's fallback, flagged NO_NOISE_ESTIMATE: lead ruling 176 (g) R-2);
        execution: `kdic.Execution` (threads, chunk, profile; never part of any key but the profile); profile: the
        run's analysis profile (None: the one default; D-166e's clip maps under "robust" only, FIX-GATE).
        Raises ValueError on a refused setting (a Gaussian pre-filter, as S6) or images of different sizes.
        The body is plan S7b's `build_pair` with no cache (I0 item 4).
        """
        return build_pair(reference, current, settings, roi_mask=roi_mask, noise=noise, execution=execution,
                          full_scale=full_scale, profile=profile)

    # ------------------------------------------------------------------ solve
    def _points(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        xs = np.ascontiguousarray(np.asarray(xs, dtype=np.float64).reshape(-1))
        ys = np.ascontiguousarray(np.asarray(ys, dtype=np.float64).reshape(-1))
        if xs.shape != ys.shape:
            raise ValueError(f"xs and ys must have one length, got {xs.size} and {ys.size}")
        if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(xs == np.rint(xs))
                and np.all(ys == np.rint(ys))):
            raise ValueError("subset centres must be integer pixel positions (non-integer points: not in this build)")
        return xs, ys

    def _interpolation_variance(self, xs, ys, u, v, solved) -> np.ndarray:
        """`accept.interpolation_variance` from the per-pair table (the same gather, the same order)."""
        out = np.full(xs.size, np.nan)
        idx = np.flatnonzero(np.asarray(solved, dtype=bool))
        d2, geometry = self._interp_table, self.geometry
        h, w = d2.shape
        for start in range(0, idx.size, acc.BLOCK):
            sel = idx[start:start + acc.BLOCK]
            cx = np.floor(xs[sel] + np.asarray(u, dtype=np.float64)[sel]).astype(np.int64)
            cy = np.floor(ys[sel] + np.asarray(v, dtype=np.float64)[sel]).astype(np.int64)
            rows = np.clip(cy[:, None] + geometry.dy[None, :], 0, h - 1)
            cols = np.clip(cx[:, None] + geometry.dx[None, :], 0, w - 1)
            out[sel] = np.maximum(d2[rows, cols].mean(axis=1), 0.0)
        return out

    def response(self, xs, ys, q, gain, solved, *, basis, covariance: bool = False):
        """(rn, cov): S6's residual noise of the solved subsets and, with covariance=True, the point covariance of
        the parameters in true units (n, n_p, n_p), NaN where not solved (A-H1, plan S8 rule 3).

        The one place in kdic that calls `residual_noise`, `point_covariance` and `to_true_units` in that order, with
        the solver's own gain column and gain rule: `solve` calls it once per batch, and S8's predictor calls it too.
        (None, None) without a noise model; cov is None unless covariance=True and a subset was solved.
        """
        if self._model is None:
            return None, None
        threads = self._execution.threads
        rn = uq.residual_noise(self.pair, self._model, self.geometry, basis, xs, ys, q, gain, solved, threads)
        if not (covariance and np.any(solved)):
            return rn, None
        return rn, uq.to_true_units(basis, self.geometry.scale, uq.point_covariance(
            self.pair, self.geometry, basis, xs, ys, q, rn.s2, self._rho, threads=threads,
            gain_rule=self._options.gain_rule, solver=self._method))

    def solve(self, xs, ys, q0, *, guide: bool = False, uncertainty: bool = False) -> SolvedBatch:
        """Solve the subsets centred at integer (xs, ys) from the scaled initial warps q0 (n, n_p).

        guide=True solves with `guide_basis` (the guide family), else with the run's `basis`. uncertainty=True also
        computes sigma_u, sigma_v and cov_uv (KR-080, `metrology.uncertainty`) for IC-GN, else they are NaN (FA-GN:
        withheld in Lab Release 1.0, as S6's solve_points, the lead's rulings 18 and 19 (d)). One call is one
        S6 batch: screening, IC-GN or FA-GN (`ShapeFunction.solver`), the ARCH 6.1 acceptance; no cross-thread
        reduction, so the result does not depend on the thread count (KR-044). With `keeps_gradient`, a run-basis solve
        with the uncertainty also keeps `gradient_cov` (n, 6, 6), the WG sub-block of the same covariance array.
        """
        basis = self.guide_basis if guide else self.basis
        xs, ys = self._points(xs, ys)
        n, n_p, nm = xs.size, basis.n_params, basis.n_mono
        q0 = np.asarray(q0, dtype=np.float64)
        if q0.shape != (n, n_p):
            raise ValueError(f"q0 must have shape ({n}, {n_p}) ({basis.family}, scaled), got {q0.shape}")
        if n == 0:
            return _empty(n_p)
        pair, geometry, options = self.pair, self.geometry, self._options
        preset = screen.prescreen(geometry, xs, ys, pair, q0, self.roi_mask)
        raw = (run_fagn if self._method == "fagn" else run_icgn)(pair, geometry, basis, xs, ys, q0, options, preset,
                                                                 self._ref_var)
        solved = raw.status == Status.CONVERGED
        col = raw.column
        rn, cov = self.response(xs, ys, raw.q, col("gain"), solved, basis=basis,     # FA-GN: rulings 18, 19 (d)
                                covariance=uncertainty and self._method != "fagn")
        interp = (self._interpolation_variance(xs, ys, raw.q[:, 0], raw.q[:, nm], solved) if rn is not None
                  else np.full(n, np.nan))
        znssd0 = (acc.predicted_znssd0(col("var_f"), col("var_g"), rn.var_ref_mean, rn.var_cur_mean + interp)
                  if rn is not None else np.full(n, np.nan))
        share = col("noise_share")
        status, ratio = acc.apply(self.rule, raw.status, col("zncc"), col("znssd"), znssd0, noise_share=share)
        status = compat.c_status(raw.status, col("compat_c")) if options.compat_c else status   # track X
        if not guide and self._gated is not None:     # a subset's share depends on its reference side, not on q0
            ran = np.isfinite(share)
            self._gated[ys[ran].astype(np.int64), xs[ran].astype(np.int64)] = acc.gated_points(self.rule, share[ran])
        sig_u = sig_v = cov_uv = np.full(n, np.nan)
        if cov is not None:
            with np.errstate(invalid="ignore"):
                sig_u, sig_v = np.sqrt(cov[:, 0, 0]), np.sqrt(cov[:, nm, nm])
            cov_uv = cov[:, 0, nm]
        order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)
        q_solved = np.where(np.isfinite(col("zncc"))[:, None], raw.q, np.nan)
        keep = None
        if self._keep_gradient and uncertainty and not guide:
            keep = np.full((n, 6, 6), np.nan) if cov is None else gradient_cov.block(cov, basis)
        return SolvedBatch(xs, ys, q_solved, q_solved / geometry.scale ** order, raw.status, status, col("zncc"),
                           ratio, raw.iterations, sig_u, sig_v, cov_uv, r_t=_r_t(raw), gradient_cov=keep)

    def gated_count(self, batch: SolvedBatch) -> int:
        """The points of `batch` (from this solver's run-basis solves, guide=False) that the kernel converged and whose
        noise share exceeds the rule's gate: the count `kdic.solve_points` reports as `gated_points` (ruling 13; the
        review's CW-1). 0 for a rule without a gate."""
        if self._gated is None:
            return 0
        conv = np.asarray(batch.exit_reason) == Status.CONVERGED
        return int(np.count_nonzero(self._gated[batch.ys[conv].astype(np.int64), batch.xs[conv].astype(np.int64)]))

    # ------------------------------------------------------------------ transport
    def transport(self, q_parent, dx, dy, *, into: str = "guide") -> np.ndarray:
        """Initial warps at offsets (dx, dy) px from the parent nodes (ARCH 6.2): u0 = u + u_x dX + u_y dY, likewise v;
        higher-order terms start at 0.

        q_parent (n, 6): scaled guide-family warps of the parents; dx, dy (n,): integer offsets child - parent;
        into: "guide" (a guide node: guide_basis layout) or "run" (a dense point: the run's basis layout).
        Returns the scaled q0 (n, n_p) for `solve`. In scaled terms (s = the subset half-width), u_x dX = q_ux dX / s.
        """
        if into not in INTO:
            raise ValueError(f"into must be one of {INTO}, got {into!r}")
        src = self.guide_basis
        qp = np.asarray(q_parent, dtype=np.float64)
        if qp.ndim != 2 or qp.shape[1] != src.n_params:
            raise ValueError(f"q_parent must have shape (n, {src.n_params}) ({src.family}, scaled), got {qp.shape}")
        dx = np.asarray(dx, dtype=np.float64).reshape(-1)
        dy = np.asarray(dy, dtype=np.float64).reshape(-1)
        if dx.shape != (qp.shape[0],) or dy.shape != (qp.shape[0],):
            raise ValueError(f"dx and dy must hold one offset per parent ({qp.shape[0]}), got {dx.size}, {dy.size}")
        target = src if into == "guide" else self.basis
        s = self.geometry.scale
        i = [src.param_names.index(name) for name in TRANSPORTED]
        j = [target.param_names.index(name) for name in TRANSPORTED]
        out = np.zeros((qp.shape[0], target.n_params))
        for c in (0, 3):                                   # u, then v
            value, gx, gy = qp[:, i[c]], qp[:, i[c + 1]], qp[:, i[c + 2]]
            out[:, j[c]] = value + (gx * dx + gy * dy) / s
            out[:, j[c + 1]], out[:, j[c + 2]] = gx, gy
        return out


def build_pair(reference, current, settings: AnalysisSettings, *, roi_mask=None, noise=None, execution=None,
               full_scale=None, parts: PairParts = NO_CACHE, saturation=(None, None), profile=None) -> PairSolver:
    """`PairSolver.build`'s body (plan S7b I0 item 4), the pair parts through `parts` (rule 6): the B-spline image
    pair (`screen.ImagePair.build`, then `pair_prep.prepare_pair`) as "image_pair" and the noise model with its
    per-pair tables as "noise_tables", each with every argument of its computation as `inputs`; `NO_CACHE` makes
    both, as `PairSolver.build` does. saturation: the caller's masks for (reference, current) (on the field path the
    series' masks, `FrameContext.saturation`), which `pair_prep.saturation_maps` unites with an ArwImage's map and the
    full-scale pixels into the solver's `saturation` (D-81b). Other arguments (profile too) as `PairSolver.build`."""
    _check_filtering(settings)
    execution = Execution() if execution is None else execution
    ref_obj, cur_obj = (read_image(o) if isinstance(o, (str, Path)) else o for o in (reference, current))
    ref_obj, cur_obj, grey = pair_prep.rebuilt(ref_obj, cur_obj, settings, roi_mask)    # X1-CHAN: the objects when off
    ref, _, ref_sha, ref_fs = _image(ref_obj, "reference")
    cur, _, cur_sha, _ = _image(cur_obj, "current")
    tap_rule = "compat" if _testing.mutant_is("T1") else settings.interpolant.tap_rule
    fs = full_scale if full_scale is not None else ref_fs
    ref, cur, fs = match_prefilter.filtered(ref, cur, settings, fs, (ref_obj, cur_obj))   # unit RQ5 (off: as given)
    grey = pair_prep.filtered_grey(grey, settings, fs, (ref_obj, cur_obj))     # the noise's grey alike (MERGE3B)
    sat_given = tuple(saturation)
    pair_in = {"reference": ref, "current": cur, "reference_saturated": getattr(ref_obj, "saturated", None),
               "current_saturated": getattr(cur_obj, "saturated", None), "clipping": pair_prep.clipping(profile),
               "reference_clipped": getattr(ref_obj, "clipped", None),         # D-166e: on the pair (clip maps)
               "current_clipped": getattr(cur_obj, "clipped", None), "degree": settings.interpolant.degree,
               "tap_rule": tap_rule, "full_scale": fs, "w_max": pixel_mask.load_w_max().w_max,
               "compat": asdict(settings.compat), "saturation": sat_given}
    pair = parts.get("image_pair", pair_in, lambda: pair_prep.build(      # = prepare_pair(ImagePair.build(...))
        ref, cur, settings, ref_obj, cur_obj, tap_rule=tap_rule, full_scale=fs, saturation=sat_given,
        profile=profile))
    maps = pair_prep.saturation_maps(ref_obj, cur_obj, pair, sat_given)
    sources = pair_prep.saturation_sources(ref_obj, cur_obj, pair, sat_given)
    mask = None
    if roi_mask is not None:
        given = np.asarray(roi_mask)
        if given.dtype != np.bool_ or given.shape != pair.shape:
            raise ValueError(f"roi_mask must be a {pair.shape} bool image, got {given.dtype} {given.shape}")
        mask = given.copy()
        mask.setflags(write=False)
    options = compat.solver_options(SolverOptions(                          # track X (KR-140)
        tol_px=settings.solver.tol_px, max_iter=settings.solver.max_iter, gain_rule=_gain_rule(settings),
        compat_c=settings.compat.c_metric or _testing.mutant_is("T5"), threads=execution.threads, chunk=execution.chunk,
        fastmath=execution.profile == "fast" or _testing.mutant_is("T12"),
        translation_only=_testing.mutant_is("T2")), settings)
    smoothed = smoothed_ops(settings)                # R-2: no single-image estimate of smoothed images
    model, source, rho, table, ref_var = parts.get("noise_tables", {**pair_in, "noise": noise} | (
        {"smoothed": smoothed} if smoothed else {}), lambda: _noise_tables(pair, noise, smoothed, grey))
    geometry = SubsetGeometry.from_settings(settings.subset)
    rule = acc.resolve_rule(settings.acceptance, provisional=acc.uses_provisional_k_acc(settings),
                            noise_available=model is not None, n_pixels=int(geometry.dx.size))
    doc = {"source": source, **(model.to_dict() if model is not None else {"available": False})}
    return PairSolver(pair, mask, geometry,
                      get_basis(settings.shape_function.family), get_basis(settings.propagation.guide_family), rule,
                      doc, (ref_sha, cur_sha), model, ref_var, rho, table, options, settings.shape_function.solver,
                      execution, maps, sources, gradient_cov.keeps(settings),                  # S8 A-H1
                      np.zeros(pair.shape, dtype=bool),                                        # ruling 58 1.9
                      pair_prep.rebuilt_parts(ref_obj, cur_obj))                               # unit X1-CHAN


def _noise_tables(pair: ImagePair, noise, smoothed: str = "", grey=(None, None)):
    """(model, source, rho, table, ref_var): the pair's noise model (S6's `_noise`), its pixel-noise correlation table,
    the table of the interpolation term of ZNSSD0 and the reference noise image (`screen.reference_noise`)."""
    model, source = no_estimate(smoothed) if smoothed and noise is None else _noise(noise, *pair_prep.plain(pair, grey))
    rho, table = None, None
    if model is not None:
        rho = uq.rho_table(model.autocorrelation) if model.model == "correlated" else None
        table = acc.half_pixel_error(pair.current, pair.degree, pair.compat) ** 2
        table -= acc.interpolation_noise_gain(pair.degree, pair.compat) * model.current.variance_at(pair.current)
        table.setflags(write=False)
    return model, source, rho, table, screen.reference_noise(pair, model)


R_T = ("r_t_u", "r_t_v")   # S6.1's stats of the translation noise fraction (S6_1_DESIGN 5.2 item 1)


def _r_t(raw) -> np.ndarray | None:
    """(n, 2) r_t of u and v from the solver's stats when its kernels write them (S6.1), else None (SolvedBatch then
    holds (n, 0)): the r_t carrier of S7b track D's hook commit (plan S7b rule 2; STAGE_B_SEAMS F5, L16)."""
    return np.stack([raw.column(k) for k in R_T], axis=1) if set(R_T) <= set(STAT_NAMES) else None


def _empty(n_p: int) -> SolvedBatch:
    e = np.zeros(0)
    return SolvedBatch(e, e, np.zeros((0, n_p)), np.zeros((0, n_p)), e.astype(np.int8), e.astype(np.int8), e, e,
                       e.astype(np.int32), e, e, e)


def noise_refusals(noise) -> list[str]:
    """The refusal of `build`'s noise rule (S6's `_noise`: an S5 NoiseModel, one sigma_I in GL that is a finite int or
    float >= 0, or None), stated before a run starts (S7 check 5, CW-6). [] when every pair can take it."""
    if noise is None:
        return []
    try:
        _noise(noise, None, None)                 # a given noise never touches the images
    except (ValueError, TypeError, OverflowError) as exc:
        return [f"noise: {exc}; fix: give noise=None (estimated from each pair, flagged; none on smoothed images, which "
                "then take KR-011's fallback), an S5 NoiseModel, or one sigma_I in grey levels >= 0 (k-dic analyse "
                "--noise-sigma GL)"]
    return []
