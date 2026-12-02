"""`kdic.solve_points` and `k-dic solve-points`: the subset solver at given points (plan S6; ARCH 3, 5.1-5.2, 6.1-6.4).

Provenance: written by the plan S6 track 2 builder over kdic.core (screen, icgn, fagn, accept) and
kdic.metrology.uncertainty; no third-party code.

One reference-current pair, integer subset centres and initial guesses in, one `DisplacementResult` (one frame) out:
- screening and every exit reason (KR-012, KR-024, KR-027), then IC-GN (or FA-GN, `ShapeFunction.solver`);
- noise-referenced acceptance (ARCH 6.1): the S5 noise model and the current image's interpolation term give ZNSSD0
  per subset (core/accept.py); k_acc is K-DIC's provisional default rule of the package data kdic/core/s6_k_acc.json
  (byte-identical to validation/criteria/provisional/s6_k_acc.json) at the subset's pixel count: the smaller of
  k_acc(N) and the file's value on subsets whose noise share exceeds the gate, the file's value elsewhere (lead
  rulings 35 (b), 58 1.9), when the acceptance setting's origin is "default" (S1's `origin`), else the settings value
  as given; the acceptance block names both values, the gate and the count of gated points (ruling 13); a run
  without any noise estimate uses the flagged fixed ZNCC >= 0.9;
- predicted sigma_u, sigma_v and the parameter covariance (KR-080) from the Jacobian of IC-GN's fixed-point equation
  at its solution (metrology/uncertainty.py), labelled "predicted; random part only". FA-GN results carry no predicted
  sigma in Lab Release 1.0 (the lead's rulings 18 and 19 (d)): NaN in every sigma column, and the reason
  `uncertainty.FAGN_SIGMA_WITHHELD` as the sigma label, in the record block, the CLI text and the --json document.
Reported fields of a point that is not CONVERGED and accepted hold NaN (KR-024); its solver values stay in
`blocks["diagnostics"]`. Parameters are true derivatives (Taylor's 1/2 convention, KR-022). The effective settings
are echoed with the point list and the k_acc applied (KR-026), so the echo reproduces the run. A Gaussian pre-filter
in `settings.image_filtering` (GPG row A2) is refused, not ignored: this command does not apply it, and a filtered
run would need a noise model of the filtered images. KDIC_MUTANT hooks (NON-RECORD): T1 compat tap rule, T3 plain
SSD, T5 the compat C criterion (track X), T12 fastmath kernels, T13 fixed ZNCC.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import kdic._testing as _testing        # not "from kdic import _testing": that reaches kdic.__getattr__ -> kdic.api
from kdic.commands._solve_points_cli import _cli_points, _document       # moved for KR-155
from kdic.conventions import QUADRATIC_NOTE, convention_block
from kdic.core import accept as acc
from kdic.core import compat
from kdic.core import default_state
from kdic.core import icgn, pair_prep, pixel_mask, screen
from kdic.core.basis import get_basis
from kdic.core.fagn import run_fagn
from kdic.core.icgn import SolverOptions, run_icgn
from kdic.core.subset import SubsetGeometry, roi_mask
from kdic.execution import Execution
from kdic.image import noise_model as nm
from kdic.image import match_prefilter, prefilter
from kdic.io.heldout import HeldOutListError
from kdic.io.images import LoadedImage, read_image
from kdic.io.provenance import record_status
from kdic.io.schema import result_digest
from kdic.metrology import uncertainty as uq
from kdic.result import DisplacementResult
from kdic.settings import (Acceptance, AnalysisSettings, GPGRuleWarning, Interpolant, ShapeFunction, Solver, Subset,
                           points as point_set)
from kdic.status import Status

COMMAND = "solve-points"
API = ("solve_points",)
HELP = ("solve subsets at given points (IC-GN or FA-GN): exit reasons, noise-referenced acceptance, predicted sigma; "
        "a study tool: the strict profile (lead ruling 247 (e)7)")
EXIT_FAILED = 1


# ------------------------------------------------------------------ inputs
def _image(obj, role: str) -> tuple[np.ndarray, str, str, float | None]:
    if isinstance(obj, (str, Path)):
        obj = read_image(obj)
    if isinstance(obj, LoadedImage):
        return obj.data, obj.info.name, obj.info.sha256, obj.info.full_scale
    arr = np.asarray(obj)
    h = hashlib.sha256(f"{arr.dtype.str}|{arr.shape}|".encode("ascii") + np.ascontiguousarray(arr).tobytes())
    return arr, f"{role} (array)", h.hexdigest(), None


def _points(points, settings: AnalysisSettings) -> tuple[np.ndarray, np.ndarray]:
    if points is None:
        if settings.points.kind != "points":
            raise ValueError("give the points (an (n, 2) array of integer x, y) or settings with kdic.points(...)")
        points = settings.points.coords
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 1:
        raise ValueError(f"points must be an (n, 2) array of x, y, got shape {p.shape}")
    return np.ascontiguousarray(p[:, 0]), np.ascontiguousarray(p[:, 1])


def _initial(guess, basis, scale: float, n: int) -> np.ndarray:
    q = np.zeros((n, basis.n_params))
    if guess is None:
        return q
    g = np.asarray(guess, dtype=np.float64)
    g = np.broadcast_to(g, (n, g.shape[-1])) if g.ndim == 1 else g
    if g.shape == (n, 2):
        q[:, 0], q[:, basis.n_mono] = g[:, 0], g[:, 1]
        return q
    if g.shape == (n, basis.n_params):
        order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)
        return g * scale ** order                      # true derivatives -> scaled parameters (NaN kept)
    raise ValueError(f"initial_guess must be (n, 2) u, v or (n, {basis.n_params}) {basis.family} parameters, "
                     f"got {g.shape}")


def _noise(noise, ref: np.ndarray, cur: np.ndarray) -> tuple[nm.NoiseModel | None, str]:
    if isinstance(noise, nm.NoiseModel):
        return noise, "given noise model"
    if isinstance(noise, (int, float)) and not isinstance(noise, bool):
        return nm.build_noise_model(sigma=float(noise)), "homoscedastic sigma_I"
    if noise is not None:
        raise TypeError(f"noise must be a kdic.image.noise_model.NoiseModel, a sigma in GL or None, got {noise!r}")
    try:
        return nm.build_noise_model(reference_image=ref, current_image=cur), "single-image estimates (lower confidence)"
    except ValueError as exc:
        return None, f"no noise estimate ({exc})"


def smoothed_ops(settings: AnalysisSettings) -> str:
    """The run's smoothing pre-filters in words ("" for none): `_noise` takes no single-image estimate of them."""
    return "; ".join(op.describe() for op in prefilter.smoothing_ops(settings))


def no_estimate(ops: str) -> tuple[None, str]:
    """`_noise`'s result for a run smoothed by `ops` and given no noise: no estimate (lead ruling 176 (g) R-2)."""
    return None, f"no noise estimate ({prefilter.NO_SINGLE_IMAGE_ESTIMATE.format(ops=ops)})"


def _gain_rule(settings: AnalysisSettings) -> str:
    if _testing.mutant_is("T3"):
        return "ssd"
    return "least_squares" if settings.compat.gain else "norm_ratio"


def _check_filtering(settings: AnalysisSettings) -> None:
    gaussians = [op.describe() for op in settings.image_filtering if op.kind == "gaussian"]
    if gaussians:
        raise ValueError(f"solve_points does not apply the Gaussian pre-filter of GPG row A2 ({'; '.join(gaussians)}); "
                         "it is refused rather than ignored (a filtered run needs a noise model of the filtered images)")


def _echo(settings: AnalysisSettings, xs, ys, rule: acc.AcceptanceRule) -> AnalysisSettings:
    """The effective settings: the point list, and the applied PROVISIONAL rule in place of the default's (origin
    default; `accept.echo_settings`, lead ruling 72 (d))."""
    if default_state.is_default(rule.state):
        settings = acc.echo_settings(settings, rule)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        return dataclasses.replace(settings, points=point_set(zip(xs.tolist(), ys.tolist())))


# ------------------------------------------------------------------ the solver
def solve_points(reference, current, points=None, *, settings: AnalysisSettings | None = None, initial_guess=None,
                 noise=None, execution: Execution | None = None, roi_mask_image=None, full_scale=None,
                 uncertainty: bool = True, profile=None) -> DisplacementResult:
    """Solve the subsets centred at integer `points` (x, y) of `reference` in `current`.

    reference, current: paths, `kdic.io.images.LoadedImage` or 2-D arrays (float arrays need full_scale).
    initial_guess: None (zero), (n, 2) u, v, or (n, n_p) true-derivative parameters of the shape function.
    noise: a `NoiseModel` (S5), one sigma_I in grey levels, or None (single-image estimates, flagged).
    profile: "strict" or "robust" (None: `kdic.robust.profile.DEFAULT_PROFILE`), as `kdic.analyse` takes it: the
    saturation rule is D-166e's under "robust" and D-75c's under "strict" (FIX-GATE, ruling 240 D1).
    """
    return _solve(reference, current, points, settings=settings, initial_guess=initial_guess, noise=noise,
                  execution=execution, roi_mask_image=roi_mask_image, full_scale=full_scale, uncertainty=uncertainty,
                  profile=profile)


def _solve(reference, current, points=None, *, settings=None, initial_guess=None, noise=None, execution=None,
           roi_mask_image=None, full_scale=None, uncertainty=True, image_pair=None, profile=None) -> DisplacementResult:
    """`solve_points` on `image_pair`, the prepared pair of these images (a run's `PairSolver.pair`), if given."""
    settings = AnalysisSettings() if settings is None else settings
    _check_filtering(match_prefilter.one_size(settings, "solve_points"))        # unit RQ5: refused, never ignored
    execution = Execution() if execution is None else execution
    reference, current = (read_image(o) if isinstance(o, (str, Path)) else o for o in (reference, current))  # S7b M
    ref, ref_name, ref_sha, ref_fs = _image(reference, "reference")
    cur, cur_name, cur_sha, _ = _image(current, "current")
    xs, ys = _points(points, settings)
    basis, geometry = get_basis(settings.shape_function.family), SubsetGeometry.from_settings(settings.subset)
    tap_rule = "compat" if _testing.mutant_is("T1") else settings.interpolant.tap_rule
    pair = image_pair if image_pair is not None else pair_prep.prepare_pair(screen.ImagePair.build(  # S7b track M
        ref, cur, degree=settings.interpolant.degree, tap_rule=tap_rule,
        full_scale=full_scale if full_scale is not None else ref_fs), settings, reference, current,
        profile=profile)                                                                            # rule 7's margin
    roi = roi_mask(settings.roi, pair.shape, roi_mask_image)
    q0 = _initial(initial_guess, basis, geometry.scale, xs.size)
    preset = screen.prescreen(geometry, xs, ys, pair, q0, roi)
    method = settings.shape_function.solver
    options = compat.solver_options(SolverOptions(                          # track X (KR-140)
        tol_px=settings.solver.tol_px, max_iter=settings.solver.max_iter, gain_rule=_gain_rule(settings),
        compat_c=settings.compat.c_metric or _testing.mutant_is("T5"), threads=execution.threads, chunk=execution.chunk,
        fastmath=execution.profile == "fast" or _testing.mutant_is("T12"),
        translation_only=_testing.mutant_is("T2")), settings)
    ops = smoothed_ops(settings)                # R-2: no single-image estimate of smoothed images
    model, noise_source = no_estimate(ops) if ops and noise is None else _noise(noise, pair.reference, pair.current)
    ref_var = screen.reference_noise(pair, model)
    raw = (run_fagn if method == "fagn" else run_icgn)(pair, geometry, basis, xs, ys, q0, options, preset, ref_var)
    solved = raw.status == Status.CONVERGED
    col = raw.column
    n, n_p = xs.size, basis.n_params
    rn = (uq.residual_noise(pair, model, geometry, basis, xs, ys, raw.q, col("gain"), solved, execution.threads)
          if model is not None else None)
    interp = (acc.interpolation_variance(pair, model, geometry, xs, ys, raw.q[:, 0], raw.q[:, basis.n_mono], solved)
              if rn is not None else np.full(n, np.nan))
    znssd0 = (acc.predicted_znssd0(col("var_f"), col("var_g"), rn.var_ref_mean, rn.var_cur_mean + interp)
              if rn is not None else np.full(n, np.nan))
    rule = acc.resolve_rule(settings.acceptance, provisional=acc.uses_provisional_k_acc(settings),
                            noise_available=rn is not None, n_pixels=int(geometry.dx.size))
    status, ratio = acc.apply(rule, raw.status, col("zncc"), col("znssd"), znssd0, noise_share=col("noise_share"))
    status = compat.c_status(raw.status, col("compat_c")) if options.compat_c else status       # track X
    status, saturated = pixel_mask.saturation_status(status, pair_prep.saturation_maps(reference, current, pair),
                                                     settings, geometry, basis, xs, ys, raw.q, col("zncc"),
                                                     clips=(pair.ref_clip, pair.cur_clip),  # S7b M, D-166e
                                                     profile=profile)
    cov = np.full((n, n_p, n_p), np.nan)
    if uncertainty and rn is not None and solved.any() and method != "fagn":   # FA-GN: withheld (rulings 18, 19 (d))
        rho = uq.rho_table(model.autocorrelation) if model.model == "correlated" else None
        cov = uq.to_true_units(basis, geometry.scale, uq.point_covariance(pair, geometry, basis, xs, ys, raw.q, rn.s2,
                                                                          rho, threads=execution.threads,
                                                                          gain_rule=options.gain_rule,
                                                                          solver=method))
    return pixel_mask.flag_saturated(_result(  # plan S7b track M, D-166e: flag SATURATED (kept or MASKED)
        settings, execution, pair, basis, geometry, xs, ys, raw, status, ratio, (znssd0, interp), cov, rn,
        rule, model, noise_source, (ref_name, cur_name), (ref_sha, cur_sha), method, options), saturated)


def _cap_note(options) -> str | None:
    """The lead's ruling 6 (Lab Release 1.0): a cap above the default is stated with its known risk."""
    default = Solver().max_iter
    if options.max_iter <= default:
        return None
    return (f"max_iter {options.max_iter} is above the default {default} (lead ruling 6, Lab Release 1.0): on "
            "low-contrast images subsets matched against unrelated content can reach spurious fixed points that pass "
            "the acceptance rule, so wrong matches become possible. Above the default cap the Anderson tail can also "
            "reach fixed points the plain iteration does not (2 of 2000 realisations beyond 3 sigma at cap 500 in the "
            "AUD2-ENGINE study, lead ruling 147)")


def _acceleration(options, method: str, pair, raw) -> dict:
    """The IC-GN Anderson tail as applied (lead rulings 13 and 35 (a); core/icgn.py)."""
    applied = method == "icgn" and options.accelerate and options.gain_rule == "norm_ratio" and not pair.compat
    return {"method": "Anderson type II (Walker and Ni 2011) inside KR-023: the same equation, test and cap",
            "start_pass": icgn.ANDERSON_START, "depth": icgn.ANDERSON_DEPTH, "noise_share_gate": icgn.ANDERSON_GATE,
            "applied": bool(applied),
            "accelerated_points": int(np.sum(raw.accelerated)) if raw.accelerated is not None else 0}


def _result(settings, execution, pair, basis, geometry, xs, ys, raw, status, ratio, znssd0_terms, cov, rn, rule, model,
            noise_source, names, hashes, method, options) -> DisplacementResult:
    znssd0, interp = znssd0_terms
    nm_ = basis.n_mono
    order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)
    evaluated = np.isfinite(raw.column("zncc"))
    q_solved = np.where(evaluated[:, None], raw.q, np.nan)
    params = q_solved / geometry.scale ** order
    sig_u, sig_v, cov_uv = np.sqrt(cov[:, 0, 0]), np.sqrt(cov[:, nm_, nm_]), cov[:, 0, nm_]
    one = lambda a: np.asarray(a)[None, ...]  # noqa: E731
    reported = dict(u=one(params[:, 0]), v=one(params[:, nm_]), zncc=one(raw.column("zncc")), status=one(status),
                    iterations=one(raw.iterations), sf_dudx=one(params[:, 1]), sf_dudy=one(params[:, 2]),
                    sf_dvdx=one(params[:, nm_ + 1]), sf_dvdy=one(params[:, nm_ + 2]), znssd_ratio=one(ratio),
                    sigma_u=one(sig_u), sigma_v=one(sig_v), cov_uv=one(cov_uv), params=one(params))
    probe = DisplacementResult(x=xs, y=ys, images=names, image_sha256=hashes, frame_index=[1], pair_ref_index=[0],
                               **reported)
    arrays = {k: getattr(probe, k) for k in reported}
    record_class, reasons = record_status(execution)
    withheld = uq.FAGN_SIGMA_WITHHELD if method == "fagn" else None
    diagnostics = {"exit_reason": raw.status, "iterations": raw.iterations, "q_solved": q_solved,
                   "params_solved": params, "znssd0": znssd0, "znssd_ratio": ratio, "covariance": cov,
                   "sigma_u_all": sig_u, "sigma_v_all": sig_v,
                   "noise_var_ref_mean": rn.var_ref_mean if rn is not None else np.full(xs.size, np.nan),
                   "noise_var_cur_mean": rn.var_cur_mean if rn is not None else np.full(xs.size, np.nan),
                   "interp_var_mean": interp}
    diagnostics.update({name: raw.column(name) for name in screen.STAT_NAMES})
    for a in diagnostics.values():
        a.setflags(write=False)
    blocks = {
        "convention": convention_block(),
        "settings": _echo(settings, xs, ys, rule).to_document(),
        "execution": {**execution.to_dict(), "fastmath": options.fastmath},
        "solver": {"method": method, "family": basis.family, "param_names": list(basis.param_names),
                   "parameters": "true derivatives; " + QUADRATIC_NOTE, "tol_px": options.tol_px,
                   "max_iter": options.max_iter, "gain_rule": options.gain_rule, "scale_px": geometry.scale,
                   "convergence": ("unscaled ||dp||_2 <= tol_px (OpteCAL compat, KR-140)" if options.unscaled else
                                   "scaled edge increment |dq| <= tol_px (KR-023)"), "cap_note": _cap_note(options),
                   "acceleration": _acceleration(options, method, pair, raw)},
        "acceptance": {**rule.to_dict(), "gated_points": int(np.sum(
            acc.gated_points(rule, raw.column("noise_share")) & (raw.status == Status.CONVERGED))),
                       "judged_points": int(np.sum(raw.status == Status.CONVERGED))},   # ruling 72 (d)
        "screening": {"flat_gradient_gl_per_px": screen.flat_threshold(pair.full_scale),
                      "flat_gradient_gl_per_px_by_bit_depth": screen.thresholds_by_bit_depth(),
                      "flat_rule": "max(sum f_x^2, sum f_y^2) / N < tau^2 (KR-012)", "full_scale": pair.full_scale,
                      "condition_limit": screen.KAPPA_MAX,
                      "noise_aware": {"z": screen.SCREEN_Z,
                                      "rules": "with a noise model: FLAT also when the grey-level spread is within z "
                                               "noise standard deviations or the gradient measure net of G sum var is "
                                               "below tau^2 N; DEGENERATE also when the smaller eigenvalue of the "
                                               "subset's translation structure tensor (Scharr's derivative at its "
                                               "interior pixels) is not significant above its noise expectation at z "
                                               "(W8, lead rulings 7, 16, 21)"}},
        "noise_model": {"source": noise_source, **(model.to_dict() if model is not None else {"available": False})},
        "labels": {"sigma": withheld or uq.PREDICTED_LABEL},
        "record": {"class": record_class, "reasons": list(reasons), "sigma_withheld": withheld},
        "mutant": _testing.active_mutant(),
        "diagnostics": diagnostics,
        "result_digest": result_digest(arrays),
    }
    return DisplacementResult(x=xs, y=ys, images=names, image_sha256=hashes, frame_index=[1], pair_ref_index=[0],
                              blocks=blocks, **reported)


# ------------------------------------------------------------------ CLI
def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("reference", help="reference image")
    p.add_argument("current", help="current (deformed) image")
    p.add_argument("--point", action="append", default=[], metavar="X,Y", help="an integer subset centre (repeat)")
    p.add_argument("--points", metavar="CSV", help="CSV with columns x,y and optionally u,v (initial guesses)")
    p.add_argument("--guess", metavar="U,V", help="initial guess of every --point (default 0,0)")
    p.add_argument("--subset", type=int, default=Subset().size, help="subset size in px (odd)")
    p.add_argument("--shape-function", choices=("affine6", "quadratic12"), default="affine6")
    p.add_argument("--solver", choices=("icgn", "fagn"), default="icgn")
    p.add_argument("--degree", type=int, choices=(3, 5), default=Interpolant().degree, help="B-spline degree")
    p.add_argument("--tol", type=float, default=Solver().tol_px, help="convergence tolerance in px (KR-023)")
    p.add_argument("--max-iter", type=int, default=Solver().max_iter)
    p.add_argument("--noise-sigma", type=float, help="image noise sigma_I in GL (both images)")
    p.add_argument("--static", nargs=2, metavar=("A", "B"), help="a static image pair for the noise model (KR-081)")
    p.add_argument("--k-acc", type=float, help="acceptance factor k_acc (default: K-DIC's provisional k_acc(N), from "
                                               "theory and synthetic images)")              # D-251, line 6
    p.add_argument("--threads", type=int, help="numba threads")
    p.add_argument("--json", action="store_true", help="print the results as JSON")


def run(args) -> int:
    try:
        given = ({} if args.k_acc is None else         # absent: the untouched default (the PROVISIONAL k_acc)
                 {"acceptance": Acceptance.noise_referenced(args.k_acc),
                  "provenance_of_choice": (("acceptance", "user"),)})
        settings = AnalysisSettings(subset=Subset(args.subset), interpolant=Interpolant(degree=args.degree),
                                    shape_function=ShapeFunction(args.shape_function, args.solver),
                                    solver=Solver(tol_px=args.tol, max_iter=args.max_iter), **given)
        pts, guess = _cli_points(args)
        noise = args.noise_sigma
        if args.static:
            if noise is not None:
                raise ValueError("--static and --noise-sigma both give the noise; fix: give one or the other")
            noise = nm.build_noise_model(reference_static=[read_image(p) for p in args.static])     # IMG-2: file names
        res = solve_points(args.reference, args.current, pts, settings=settings, initial_guess=guess, noise=noise,
                           execution=Execution(threads=args.threads))
    except (FileNotFoundError, ValueError, TypeError, HeldOutListError) as exc:
        print(f"k-dic solve-points: {exc}", file=sys.stderr)
        return EXIT_FAILED
    doc = _document(res)
    if args.json:
        print(json.dumps(doc, indent=1))
        return 0
    print(f"{'x':>8} {'y':>8} {'status':<15} {'u':>11} {'v':>11} {'it':>3} {'zncc':>8} {'sigma_u':>9} {'sigma_v':>9}")
    for p in doc["points"]:
        fmt = lambda v, w, d: f"{v:{w}.{d}f}" if v is not None else f"{'nan':>{w}}"  # noqa: E731
        print(f"{p['x']:8.1f} {p['y']:8.1f} {p['status']:<15} {fmt(p['u'], 11, 5)} {fmt(p['v'], 11, 5)} "
              f"{p['iterations']:3d} {fmt(p['zncc'], 8, 5)} {fmt(p['sigma_u'], 9, 5)} {fmt(p['sigma_v'], 9, 5)}")
    print(f"acceptance: {doc['acceptance']['rule']} ({doc['acceptance']['state']}); sigma: {doc['labels']['sigma']}")
    print("profile strict (k-dic solve-points runs the strict profile)")
    if res.blocks["solver"]["cap_note"]:
        print(f"note: {res.blocks['solver']['cap_note']}")
    return 0
