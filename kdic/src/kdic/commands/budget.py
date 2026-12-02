"""`k-dic budget IMAGE --settings FILE (--points X,Y;... | --points-from RUN) [--static A B... | --noise-sigma GL]
[--mask PATH] --out DIR`: the ultimate-error budget on a reference image, saved as kdic-budget/1 (KR-173 (a)(b);
plan S8 track G, G5). `--points-from RUN` reads the run's own requested points from its primary file
(STAGE_B_SEAMS J10; ruling 24 item 6).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md sections 1 and 2; bodies written by the S8
track G builder from plan section 1, G5 and the contract validation/contracts/kdic_s8_outputs.schema.json
(kdic-budget/1; specification level); no third-party code.

The settings FILE is a kdic-settings/1 document (a run folder's settings.json). The noise of the copies follows the
predictor's one noise rule with `k-dic advise --predict-run`'s parsing (lead ruling 51 1.11 (c); STAGE_B_SEAMS P2,
P3; track P's `advisor_image.noise_source`): `--static A B...` (a static pair or series) builds S5's KR-081 model,
`--noise-sigma GL` a given sigma_I, both together are refused, and neither gives a noise-free budget, labelled, with no
seed. The noise seeds come from `kdic.seeds.local_job_key` of the input images' sha256 (the reference, then the static
images in order) and the settings id: the caller's key of inputs and settings (ruling 27 (a)). `--points-from RUN` takes
the x and y of every point of the run's primary result_refresults2.npz, in order (the points the run requested,
failed points included), after checking that the folder is complete and the primary has its manifest's sha256.
A mask-ROI run's budget takes the run's mask image (lead ruling 197 (b) CW-C), read as `k-dic noise-floor` and
`k-dic strain --sigma exact` read it (`metrology.run_mask`; STEPI-V1FIX (8)): the path run_info.json or
roi_mask.json records in the settings document's folder, or `--mask PATH`, each checked against the settings' ROI
sha256; without one the command refuses with the fix "--mask PATH", and `--mask` on a run whose ROI is not a mask
is refused. A run whose ROI is not a mask is solved as before (`error_budget`).
Output: budget.json and manifest.json (last) in a new folder (the rules of `k-dic gauges`). Exit codes: 0 done,
1 failed, 3 refused.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

COMMAND = "budget"
API = ("error_budget",)
HELP = "compute the ultimate-error budget on a reference image (KR-173)"


def error_budget(reference, settings, *, points, shifts=None, axes=("x", "y"), noise=None, seed_key):
    """An UltimateError through metrology.budget.ultimate_error; shifts None: 0 to 1 px in 0.1 px steps (KR-173)."""
    from kdic.image.fourier import ULTIMATE_SHIFTS  # noqa: PLC0415
    from kdic.metrology.budget import ultimate_error  # noqa: PLC0415
    return ultimate_error(reference, settings, points=points, shifts=ULTIMATE_SHIFTS if shifts is None else shifts,
                          axes=axes, noise=noise, seed_key=seed_key)


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("image", metavar="IMAGE", help="the reference image")
    p.add_argument("--settings", required=True, metavar="FILE", help="a kdic-settings/1 file (a run's settings.json)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--points", metavar="X,Y;...", help="the points (integer px), separated by ';'")
    src.add_argument("--points-from", metavar="RUN", help="a run folder whose requested points are used")
    p.add_argument("--static", nargs="+", metavar="IMAGE", help="a static pair or series: the noise source (KR-081)")
    p.add_argument("--noise-sigma", type=float, metavar="GL", help="sigma_I of the noise rule (no static pair)")
    p.add_argument("--mask", metavar="PATH", help="the mask image of a mask-ROI run whose folder records none")
    p.add_argument("--out", required=True, metavar="DIR", help="a new output folder")


def _points(args, g):
    if args.points is not None:
        try:
            pts = [tuple(float(v) for v in t.split(",")) for t in args.points.split(";")]
        except ValueError:
            pts = [()]
        if not pts or any(len(q) != 2 for q in pts):
            raise g.Refused(f"--points: takes X,Y;X,Y;... (numbers), got {args.points!r}", fix="give --points X,Y;...")
        return np.array(pts, dtype=float), "explicit", None
    arrays = g.load(g.record(args.points_from, g.PRIMARY, "run folder"))
    return (np.stack([arrays["x"], arrays["y"]], axis=1), "run", g.run_block(args.points_from, arrays))


def _settings(path):
    from kdic.settings import AnalysisSettings, GPGRuleWarning  # noqa: PLC0415
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", GPGRuleWarning)
            return AnalysisSettings.from_document(doc)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"--settings: {path} is not a kdic-settings/1 file ({exc}); fix: give a run folder's "
                         "settings.json") from None


def _mask(args, settings, g):
    """The mask image of a mask-ROI run (None for another ROI): `metrology.run_mask`'s rule, in this command's words
    (lead ruling 197 (b) CW-C), as `k-dic noise-floor` reads it."""
    from kdic.metrology import run_mask  # noqa: PLC0415
    rule = ("the budget solves the copies with the run's settings, and a mask ROI needs the run's mask image "
            "(KR-173; lead ruling 197 (b))")
    if args.mask is not None and (settings.roi is None or settings.roi.kind != "mask"):
        raise g.Refused(f"{rule}: --mask given, but the run's ROI is not a mask", fix="leave --mask out for this run")
    try:
        return run_mask.mask_of_run(Path(args.settings).parent, settings.to_dict(), args.mask)
    except run_mask.MaskRefused as exc:
        raise g.Refused(f"{rule}: {exc.cause}", "run k-dic budget again with --mask PATH", run_mask.FIX) from exc


def _document(args, g) -> dict:
    from kdic.io.images import read_image  # noqa: PLC0415
    from kdic.image.fourier import ULTIMATE_SHIFTS  # noqa: PLC0415
    from kdic.metrology import advisor_image as ai  # noqa: PLC0415
    from kdic.metrology.budget import ultimate_error_with_mask  # noqa: PLC0415
    from kdic.release import release_identity  # noqa: PLC0415
    from kdic.seeds import local_job_key  # noqa: PLC0415
    settings = _settings(args.settings)
    mask = _mask(args, settings, g)
    pts, source, run = _points(args, g)
    ref = read_image(args.image)
    if args.static is not None and args.noise_sigma is not None:
        raise ValueError("KR-083: give one noise source, --static A B or --noise-sigma GL, not both; fix: drop one")
    noise = ai.noise_source(static=args.static, sigma_i=args.noise_sigma)
    images = [ref.info.sha256, *(() if noise is None else noise.static_sha256)]
    key = local_job_key(images, settings.settings_id)
    ue = (error_budget(ref, settings, points=pts, noise=noise, seed_key=key) if mask is None else
          ultimate_error_with_mask(ref, settings, points=pts, shifts=ULTIMATE_SHIFTS, noise=noise, seed_key=key,
                                   roi_mask_image=mask))
    curves = [{"axis": c.axis, "shift_px": c.shift_px, "bias_px": g.num(c.bias_px), "se_px": g.num(c.se_px),
               "random_px": g.num(c.random_px), "n_valid": c.n_valid} for c in ue.curves]
    return {"schema": "kdic-budget/1", "release": release_identity(),
            "inputs": {"reference_sha256": ref.info.sha256, "settings_id": settings.settings_id,
                       "points_source": source, "run": run},
            "points": {"x_px": ue.x.tolist(), "y_px": ue.y.tolist()}, "shifts_px": list(ue.shifts),
            "axes": list(ue.axes), "noise": None if ue.noise is None else dict(ue.noise), "curves": curves,
            "seeds": dict(ue.seeds), "labels": list(ue.labels)}


def run(args) -> int:
    """`k-dic budget`: 0 when the folder is written, 3 when refused, 1 when an input cannot be read."""
    from kdic.commands import gauges as g  # noqa: PLC0415  (the shared folder rules of the S8 commands)
    try:
        g.seal(g.check_output(args.out, [args.image, *(args.static or ())]), {"budget.json": _document(args, g)})
    except g.Refused as exc:
        print(f"k-dic budget: refused: {exc}", file=sys.stderr)
        return g.EXIT_REFUSED
    except ValueError as exc:
        print(f"k-dic budget: refused: {g.Refused(str(exc))}", file=sys.stderr)
        return g.EXIT_REFUSED
    except (g.Failed, OSError, KeyError) as exc:
        print(f"k-dic budget: failed: {exc}", file=sys.stderr)
        return g.EXIT_FAILED
    print(f"k-dic budget: wrote {args.out}")
    return 0
