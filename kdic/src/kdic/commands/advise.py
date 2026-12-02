"""`k-dic advise`: theory-only settings advisor (KR-083; ARCH 5.2; plan S5 track A).

Provenance: written by the plan S5 track A builder over kdic.metrology.advisor; no third-party code.
Prints the sweep table (n, l10%, MEI and, with a strain method, n_e, l10%_e, MEI_e and the VSG), the
recommendation against a target noise and/or spatial resolution, the GPG rule-of-thumb flags and the
labels "predicted; random part only ..." and "theory only ...", or the same as JSON with --json.
"""
from __future__ import annotations

import dataclasses
import json
import sys

from kdic.metrology.advisor import (
    SHAPE_ORDERS, THEORY_VERSION, StrainSpec, advise, sigma_d_from_image, sweep_table,
)
from kdic.theory.windows import WINDOWS

COMMAND = "advise"
API = ("advise",)
HELP = "predict noise, l10%, MEI and VSG from the equivalent-kernel theory and recommend a subset size"
EXIT_FAILED = 1


def add_parser(sub) -> None:
    text = HELP.replace("%", "%%")                      # argparse %-formats help, not the description
    p = sub.add_parser(COMMAND, help=text, description=HELP)
    p.add_argument("--shape", default="affine",
                   help=f"shape function: {', '.join(sorted(SHAPE_ORDERS))} or an order 1-6 (default affine)")
    p.add_argument("--window", default="square", choices=WINDOWS, help="subset weighting (default square)")
    p.add_argument("--sigma-w", type=float, help="Gaussian sigma_w in px (default S / 4)")
    p.add_argument("--radius", type=float, help="disc or Epanechnikov radius in px (default S / 2)")
    p.add_argument("--sizes", default="9:10:59", help="candidate subset sizes, 'first:step:last' or 'a,b,c'")
    p.add_argument("--step", type=int, help="lattice step in px (strain operators, step-ratio flag)")
    p.add_argument("--sigma-d", type=float, help="per-pixel displacement-equivalent noise in px")
    p.add_argument("--sigma-i", type=float, help="image noise sigma_I in GL (with --grad-rms)")
    p.add_argument("--grad-rms", type=float, help="rms grey-level gradient in GL/px (with --sigma-i)")
    p.add_argument("--target-noise", type=float, help="target displacement noise n in px")
    p.add_argument("--target-l10", type=float, help="target spatial resolution l10%% in px")
    p.add_argument("--strain", choices=("none", "WG", "CD", "PLS1", "PLS3"), default="none",
                   help="strain method of the strain predictions (default none)")
    p.add_argument("--half-width", type=int, help="PLS half-width R in data points (window 2R + 1)")
    p.add_argument("--feature-size", type=float, help="measured speckle feature size in px (KR-084)")
    p.add_argument("--expected-displacement", type=float, help="expected inter-frame displacement in px")
    p.add_argument("--initial-guess", action="store_true", help="an initial guess is supplied")
    p.add_argument("--json", action="store_true", help="print the advice as JSON")
    img = p.add_argument_group("image predictor (KR-080 n on the reference image; plan S8 track P)")
    img.add_argument("--reference", metavar="IMAGE", help="the reference image: n from the KR-080 predictor")
    img.add_argument("--static", nargs="+", metavar="IMAGE", help="a static pair or series: the noise source")
    img.add_argument("--line-row", type=int, metavar="Y", help="point set: the line cut along row Y, 1 px apart")
    img.add_argument("--points", metavar="X,Y;...", help="point set: integer pixel centres")
    img.add_argument("--grid", type=int, metavar="STEP", help="point set: the lattice of step STEP px")
    img.add_argument("--roi", metavar="X0,Y0,W,H", help="rectangular ROI of the --grid point set")
    pre = p.add_argument_group("pre-test (KR-083 (i); plan S8 track P): --static, --settings, --sizes and these")
    pre.add_argument("--pretest", action="store_true", help="propose provisional settings and measure their floor")
    pre.add_argument("--floor-target", type=float, metavar="V", help="the noise-floor target in px (KR-202)")
    pre.add_argument("--k", type=float, default=3.0, metavar="K", help="coverage factor of the target, 1-3 (default 3)")
    pre.add_argument("--why", metavar="TEXT", help="the target's justification (KR-202, KR:1659)")
    run = p.add_argument_group("run prediction (kdic-prediction/1, KR-224; plan S8 track P)")
    run.add_argument("--predict-run", action="store_true", help="print the prediction of one run (or --jobs -)")
    run.add_argument("--settings", metavar="FILE", help="the run's settings.json (kdic-settings document)")
    run.add_argument("--noise-sigma", type=float, metavar="GL", help="sigma_I of the noise rule (no static pair)")
    run.add_argument("--row", metavar="ROW_ID", help="the register row of the run")
    run.add_argument("--run-key", metavar="KEY", help="the run's job key")
    run.add_argument("--jobs", metavar="-", help="'-': JSON Lines jobs on stdin, one document per line on stdout")


def _shape(text: str):
    return int(text) if text.isdigit() else text


def _sigma_d(args) -> float:
    has_d, has_i = args.sigma_d is not None, (args.sigma_i is not None, args.grad_rms is not None)
    if has_d and not any(has_i):
        return args.sigma_d
    if not has_d and all(has_i):
        return sigma_d_from_image(args.sigma_i, args.grad_rms)
    raise ValueError("give exactly one noise source: --sigma-d, or --sigma-i with --grad-rms")


def _strain(args) -> StrainSpec | None:
    if args.strain == "none":
        if args.half_width is not None:              # N-R2R7-1: refused, as for CD and WG, not dropped
            raise ValueError("--half-width is the half-width R of the PLS strain methods: give it with --strain "
                             "PLS1 or PLS3")
        return None
    if args.strain.startswith("PLS") and args.half_width is None:
        raise ValueError(f"{args.strain} needs --half-width R (and --step)")
    step = None if args.strain == "WG" else args.step
    return StrainSpec(args.strain, step=step, half_width=args.half_width)


def _window_params(args) -> dict:
    out = {}
    if args.sigma_w is not None:
        out["sigma"] = args.sigma_w
    if args.radius is not None:
        out["radius"] = args.radius
    return out


def _document(advice) -> dict:
    return {
        "theory_version": THEORY_VERSION,
        "rows": [dict(vars(r)) for r in advice.rows],
        "recommended": advice.recommended,
        "recommendation": advice.recommendation,
        "warnings": list(advice.warnings),
        "labels": list(advice.labels),
        "tradeoff": advice.tradeoff,
        "inputs": {k: v for k, v in advice.inputs},
    }


# ------------------------------------------------------------------ track P: the image predictor's options
def _xy_list(text: str) -> list[tuple[int, int]]:
    try:
        pts = [tuple(int(v) for v in item.split(",")) for item in text.split(";") if item.strip()]
    except ValueError:
        pts = []
    if not pts or any(len(p) != 2 for p in pts):
        raise ValueError(f"--points must be integer pixel centres X,Y;X,Y;..., got {text!r}")
    return pts


def _point_settings(args, size: int):
    """The user's settings of the image predictor: S5's shape, the subset, the one point set and the ROI."""
    import warnings  # noqa: PLC0415

    from kdic.metrology.advisor_image import shape_family  # noqa: PLC0415
    from kdic.settings import ROI, AnalysisSettings, GPGRuleWarning, ShapeFunction, Subset, lattice, line, points

    given = [o for o, v in (("--line-row", args.line_row), ("--points", args.points), ("--grid", args.grid))
             if v is not None]
    if len(given) != 1:
        cause = "it has none" if not given else f"it has {len(given)} ({', '.join(given)})"
        raise ValueError("KR-083 (d): the image predictor computes n on one point set and never chooses one, but "
                         f"{cause}; fix: give one point set: --line-row Y, --points X,Y;... or --grid STEP "
                         "[--roi X0,Y0,W,H]")
    if args.roi is not None and args.grid is None:
        raise ValueError("KR-083 (d): --roi bounds the --grid lattice only; fix: drop --roi or use --grid STEP")
    if args.window != "square":
        raise ValueError(f"KR-083 (d): the engine's subset is uniform square, not {args.window!r}; fix: use "
                         "--window square with --reference")
    roi = None
    if args.roi is not None:
        parts = args.roi.split(",")
        if len(parts) != 4 or not all(t.strip().isdigit() for t in parts):
            raise ValueError(f"--roi must be four non-negative integers X0,Y0,W,H, got {args.roi!r}")
        roi = ROI.rectangle(*(int(t) for t in parts))
    pts = (line(args.line_row) if args.line_row is not None else lattice(args.grid) if args.grid is not None
           else points(_xy_list(args.points)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)    # the advisor prints the GPG flags itself (KR-083 (ii))
        return AnalysisSettings(subset=Subset(size), points=pts, roi=roi,
                                shape_function=ShapeFunction(shape_family(args.shape)))


def _reference_sweep(args) -> int:
    from kdic.metrology import advisor_image as ai  # noqa: PLC0415
    from kdic.metrology.advisor import parse_sizes  # noqa: PLC0415

    try:
        if args.sigma_d is not None or args.grad_rms is not None:
            raise ValueError("KR-083 (d): --sigma-d and --grad-rms are the theory-only inputs; with --reference the "
                             "noise source is --static or --sigma-i; fix: drop them")
        settings = _point_settings(args, parse_sizes(args.sizes)[0])
        noise = ai.noise_source(static=args.static, sigma_i=args.sigma_i)
        doc = ai.image_sweep(args.reference, noise, settings, args.sizes, target_noise=args.target_noise,
                             target_l10=args.target_l10, feature_size_px=args.feature_size)
    except (FileNotFoundError, ValueError, TypeError, RuntimeError) as exc:
        return _refused(str(exc))
    print(json.dumps(doc, indent=1) if args.json else "\n".join(ai.sweep_lines(doc)))
    return 0


def _predict_run(args) -> int:
    """`--predict-run`: the one-job form (line or point list, no lattice option, STAGE_B_SEAMS P2) or `--jobs -`."""
    from kdic.io.images import read_image  # noqa: PLC0415
    from kdic.metrology import advisor_image as ai  # noqa: PLC0415
    from kdic.settings import AnalysisSettings  # noqa: PLC0415

    if args.jobs is not None:
        if args.jobs != "-":
            return _refused(f"--jobs takes '-' (JSON Lines on stdin), got {args.jobs!r}")
        ai.predict_stream(sys.stdin, sys.stdout)
        return 0
    try:
        missing = [o for o, v in (("--settings", args.settings), ("--reference", args.reference), ("--row", args.row),
                                  ("--run-key", args.run_key)) if v is None]
        if missing:
            raise ValueError(f"KR-224: the one-job prediction needs {', '.join(missing)}; fix: give them")
        if args.grid is not None or args.roi is not None:
            raise ValueError("KR-083 (d): the one-job form has no lattice option (STAGE_B_SEAMS P2); fix: use "
                             "--line-row Y or --points X,Y;..., or the --jobs - stream with the run's options")
        if args.static is not None and args.noise_sigma is not None:
            raise ValueError("KR-083: give one noise source, --static A B or --noise-sigma GL, not both; fix: drop one")
        with open(args.settings, encoding="utf-8") as fh:
            base = AnalysisSettings.from_document(json.load(fh))
        settings = dataclasses.replace(base, points=_point_settings(args, base.subset.size).points)
        noise = ai.noise_source(static=args.static, sigma_i=args.noise_sigma)
        pts = ai.run_points(settings, read_image(args.reference).data.shape)
        doc = ai.predict_run(settings, args.reference, noise, points=pts, row_id=args.row, run_key=args.run_key)
    except (FileNotFoundError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        return _refused(str(exc))
    print(ai.dumps(doc))
    return 0


def _pretest(args) -> int:
    from kdic.metrology import advisor_image as ai  # noqa: PLC0415
    from kdic.settings import AnalysisSettings  # noqa: PLC0415

    try:
        if args.settings is None:
            raise ValueError("KR-083 (i): the pre-test needs the user's settings; fix: give --settings FILE; next: "
                             "save the planned analysis settings (settings.json of a trial run)")
        with open(args.settings, encoding="utf-8") as fh:
            settings = AnalysisSettings.from_document(json.load(fh))
        pre = ai.pretest(args.static, settings, target=args.floor_target, k=args.k, why=args.why, sizes=args.sizes)
    except (FileNotFoundError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        return _refused(str(exc))
    print(json.dumps(pre.document, indent=1) if args.json else "\n".join(pre.lines()))
    return 0


def _refused(text: str) -> int:
    print(f"k-dic advise: {text}", file=sys.stderr)
    return EXIT_FAILED


def run(args) -> int:
    if args.predict_run:                                # track P's modes; S5's path below is unchanged
        return _predict_run(args)
    if args.pretest:
        return _pretest(args)
    if args.reference is not None:
        return _reference_sweep(args)
    try:
        result = advise(args.sizes, _shape(args.shape), _sigma_d(args), target_noise=args.target_noise,
                        target_l10=args.target_l10, window=args.window, step=args.step, strain=_strain(args),
                        feature_size_px=args.feature_size, expected_displacement_px=args.expected_displacement,
                        initial_guess=args.initial_guess, **_window_params(args))
    except ValueError as exc:
        print(f"k-dic advise: {exc}", file=sys.stderr)
        return EXIT_FAILED
    if args.json:
        print(json.dumps(_document(result), indent=1, default=list))
        return 0
    lines = ["K-DIC settings advisor (theory only)", ""] + sweep_table(result) + ["", result.recommendation]
    lines += [f"GPG flag: {w}" for w in result.warnings]
    lines += ["", result.tradeoff, ""] + [f"Label: {label}" for label in result.labels]
    print("\n".join(lines))
    return 0
