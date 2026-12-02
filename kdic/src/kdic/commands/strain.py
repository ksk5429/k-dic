"""`k-dic strain RUN --method WG|CD|PLS1|PLS3|FE_triangle [--window N] --measure M [--sigma stationary|exact]
[--axes X0,Y0,DEG[,yup]] --out DIR`: strain, its derived measures and its sigma from a run folder
(result_strain_refresults2.npz, strain_sigma.npz as kdic-strain-sigma/1, strain.json; KR-070 to KR-075, KR-103,
KR-223; plan S8 track B, B10; FE_triangle: track F).

Without `--method`, a run of the robust profile gets its robust strain, every value with its flags, and a strict
run is refused (`commands._strain_robust`; TRAIN8 fix unit FIX-STRAIN, lead decision D6).

`--sigma` goes with CD, PLS and FE_triangle only; `--method WG` refuses it with rule, cause and fix (the kept
gradient-covariance block is the sigma; STAGE_B_SEAMS J8; ruling 24 item 7). The Python strain of a run stays the
facade's `kdic.strain`.

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md sections 1 and 2; the command written by
the S8 track B builder from section 1 ("Every S8 command writes a new folder ..."), rule 3 and the kdic-strain-sigma/1
contract; no third-party code. `to_axes` is post.coords' (one owner).

The run is read back from its canonical record (`k-dic export`'s check: complete folder, manifest sha256), with the
run's effective settings and the strain settings of row A9 given here (as `kdic.strain` does). The output folder
(default `<RUN>-strain` beside the run) is new, never inside a run or image folder, and created only after every
check passed: result_strain_refresults2.npz (S7's export with the gradients and native strains), strain_derived.npz
(KR-072's derived quantities and, with --axes, the user-axes columns beside the image-axis ones of the record),
strain_sigma.npz when a sigma is computed, strain.json, and manifest.json last. Exit codes: 0 done, 1 failed,
3 refused.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import warnings
from pathlib import Path

from kdic.post.coords import to_axes

COMMAND = "strain"
API = ("strain_derived", "to_axes")
HELP = "compute strain, its measures and its sigma from a run folder (KR-070 to KR-075, KR-223)"
EXIT_FAILED, EXIT_REFUSED = 1, 3
METHODS = {"WG": ("WG", None), "CD": ("CD", None), "PLS1": ("PLS", 1), "PLS3": ("PLS", 3),
           "FE_triangle": ("FE_triangle", None)}
QUANTITIES = ("dudx", "dudy", "dvdx", "dvdy", "exx", "eyy", "exy")
PLS_DEFAULT_WINDOW = 5                                     # KR-070: PLS order 1, m = 2
WG_SIGMA_FIX = "re-run the analysis with strain method WG in the settings (row A9)"

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "strain_derived", "to_axes"]


class Refused(Exception):
    """A refusal with its rule, cause, fix and next step (exit 3)."""

    def __init__(self, rule: str, cause: str, fix: str, next_step: str) -> None:
        super().__init__(f"refused: rule: {rule}; cause: {cause}; fix: {fix}; next: {next_step}")


def strain_derived(field):
    """A DerivedStrain: principal values and directions, von Mises, Tresca and the polar rotation (KR-072), under
    D-81l's plane incompressibility (printed in its labels)."""
    from kdic.post.measures import ASSUMPTION, derived
    return derived(field, assumption=ASSUMPTION)


def add_parser(sub) -> None:
    from kdic.result import MEASURES
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("run", metavar="RUN", help="a complete run folder of `k-dic analyse`")
    p.add_argument("--method", default=None, choices=tuple(METHODS),
                   help="strain method (GPG row A9); left out on a run of the robust profile: the robust strain, "
                        "every value with its flags (FIX-STRAIN, D6)")
    p.add_argument("--window", type=int, default=None, metavar="N",
                   help=f"PLS window in data points (odd; default {PLS_DEFAULT_WINDOW}); CD uses 3")
    p.add_argument("--measure", default=None, choices=MEASURES,
                   help="strain measure (row A9b; needed with --method; the robust strain's default: the run's own, "
                        "else green_lagrange)")
    p.add_argument("--sigma", choices=("stationary", "exact"), default=None,
                   help="propagate the predicted sigma (CD, PLS, FE_triangle; WG reads its kept block)")
    p.add_argument("--axes", default=None, metavar="X0,Y0,DEG[,yup]", help="user axes (KR-103)")
    p.add_argument("--mask", default=None, metavar="PATH", help="a mask-ROI run's mask image for --sigma exact (its "
                   "sha256 is checked; default: the path the run folder records)")
    p.add_argument("--out", default=None, metavar="DIR", help="a new folder (default <RUN>-strain beside RUN)")


# ------------------------------------------------------------------ inputs
def _quiet(make):
    from kdic.settings import GPGRuleWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)    # the run's own settings: warned when it was made
        return make()


def load_run(run_dir):
    """(DisplacementResult with its settings and grid blocks, the run block, the record's arrays) of a complete
    run folder, read from its canonical record; with the run's noise_model block when run_info.json records the
    given noise (`_noise_block`)."""
    import numpy as np

    from kdic.commands.export import _record
    from kdic.io.runstore import MANIFEST, sha256_file
    from kdic.io.schema import load_npz
    from kdic.result import DisplacementResult
    run = Path(run_dir)
    try:
        arrays = load_npz(_record(run))
        prov = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError) as exc:
        raise Refused("run folder", str(exc), "give a complete run folder written by k-dic analyse",
                      "run k-dic strain on that folder") from exc
    from kdic.settings import AnalysisSettings
    meta = json.loads(str(arrays["meta_json"][()]))
    doc = _quiet(lambda: AnalysisSettings.from_dict(prov["settings"]["effective"])).to_document()  # the run's echo
    opt = {k: arrays[k] for k in ("sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy", "znssd_ratio", "flags", "sigma_u",
                                  "sigma_v", "cov_uv") if k in arrays}
    result = DisplacementResult(
        x=arrays["x"], y=arrays["y"], images=tuple(str(i) for i in arrays["images"]),
        image_sha256=tuple(str(h) for h in arrays["image_sha256"]), frame_index=arrays["frame_index"],
        pair_ref_index=arrays["pair_ref_index"], u=arrays["u"], v=arrays["v"], zncc=arrays["zncc"],
        status=arrays["status"].astype(np.int8), iterations=arrays["iterations"], **opt,
        blocks={"settings": doc, "grid": {"shape": meta["inputs"]["staging"]["original_shape"],
                                          "roi_pixels": meta["inputs"]["roi"]["pixels"]},
                "result_digest": prov["outputs"]["result_digest"]}           # the sidecar's binding (rule 3)
        | _noise_block(run, len(arrays["frame_index"])))
    block = {"run_id": prov["run_id"], "result_digest": prov["outputs"]["result_digest"],
             "manifest_sha256": sha256_file(run / MANIFEST)}
    return result, block, arrays


def _noise_block(run: Path, n_pairs: int) -> dict:
    """{"noise_model": one document per pair} as the engine built it (pairsolve: {"source", **model.to_dict()} by
    solve_points' rule), from run_info.json's given noise (kdic.run_analysis; lead ruling 58 1.29 (f), B-l); {} when
    the run has no run_info.json or was given no noise (its single-image estimates are not recorded)."""
    from kdic.commands.solve_points import _noise
    from kdic.io.runstore import MANIFEST, sha256_file
    from kdic.metrology.linear_forms import noise_from_document
    path = run / "run_info.json"
    if not path.is_file():
        return {}
    info = json.loads(path.read_text(encoding="utf-8"))
    if info.get("manifest_sha256") != sha256_file(run / MANIFEST):
        raise Refused("run folder", f"{run.name}/run_info.json names another manifest (sha256 differs)",
                      "give the run folder as kdic.run_analysis wrote it", "run k-dic strain on that folder")
    doc = info.get("noise") or {}
    given = None
    if doc.get("kind") == "sigma_gl":
        given = doc["value"]
    elif doc.get("kind") == "model":
        given = noise_from_document(doc.get("document") or {})
    if given is None:
        return {}
    model, source = _noise(given, None, None)
    return {"noise_model": [{"source": source, **model.to_dict()} for _ in range(n_pairs)]}


def _out_folder(run: Path, out, images) -> Path:
    target = (run.parent / f"{run.name}-{COMMAND}") if out is None else Path(out)
    t = target.resolve()
    if target.exists() and any(target.iterdir()):
        raise Refused("output folder", f"{target} exists and is not empty", "name a new or empty folder with --out",
                      "run k-dic strain again")
    for parent, what in [(run.resolve(), "the run folder")] + [(Path(i).resolve().parent, "an image folder")
                                                               for i in images]:
        if t == parent or parent in t.parents:
            raise Refused("output folder", f"{target} lies inside {what} {parent} (results are never rewritten)",
                          "write the strain folder outside the run and image folders", "run k-dic strain again")
    return target


def _settings(result, args):
    from kdic.settings import AnalysisSettings, QOIProcessing, StrainMethod
    if args.method == "WG" and args.sigma is not None:
        raise Refused("WG sigma", "--sigma propagates a predicted sigma through a strain window, and WG has none: "
                      "its sigma is the solver's kept gradient-covariance block (plan rule 3)",
                      "drop --sigma; k-dic strain --method WG reads the block from the run's gradient_covariance.npz",
                      "run k-dic strain --method WG without --sigma")
    if args.measure is None:
        raise Refused("strain measure (GPG row A9b)", f"--method {args.method} needs --measure",
                      "give --measure, e.g. --measure small", "run k-dic strain again")
    kind, order = METHODS[args.method]
    window = PLS_DEFAULT_WINDOW if (kind == "PLS" and args.window is None) else args.window
    base = _quiet(lambda: AnalysisSettings.from_document(result.blocks["settings"]))
    try:
        qoi = QOIProcessing(quantities=base.qoi.quantities if base.qoi.has_strain else "both",
                            strain_method=StrainMethod(kind, order=order), measure=args.measure, window_points=window)
        return _quiet(lambda: dataclasses.replace(base, qoi=qoi))
    except ValueError as exc:
        raise Refused("strain settings (GPG row A9)", str(exc), "choose a method, window and measure that row A9 "
                      "accepts", "run k-dic strain again") from exc


def _axes(text):
    from kdic.post.coords import Axes
    if text is None:
        return None
    parts = text.split(",")
    try:
        if len(parts) not in (3, 4) or (len(parts) == 4 and parts[3] != "yup"):
            raise ValueError(text)
        return Axes((float(parts[0]), float(parts[1])), float(parts[2]), len(parts) == 4)
    except ValueError as exc:
        raise Refused("axes", f"--axes {text!r} is not X0,Y0,DEG[,yup]", "give the origin in px, the angle in "
                      "degrees and optionally yup, e.g. --axes 100.5,80,30,yup", "run k-dic strain again") from exc


# ------------------------------------------------------------------ sigma (track A's functions)
def _sigma(run, result, field, settings, args, images):
    from kdic.metrology import propagate
    if args.method == "WG":
        if not (run / "gradient_covariance.npz").is_file():
            return None, {"state": "not computed", "file": None, "sigma_method": "gradient covariance block",
                          "reason": "not computed: the run kept no gradient-covariance block (gradient_covariance."
                                    f"npz), because its strain method was not WG; fix: {WG_SIGMA_FIX}"}
        cov = propagate.load_gradient_covariance(run, result)
        return ("gradient covariance block", propagate.wg_strain_sigma(result, field, gradient_cov=cov)), None
    if args.sigma is None:
        return None, {"state": "not requested", "file": None, "sigma_method": None,
                      "reason": "no --sigma given (k-dic strain --sigma stationary|exact)"}
    kw = {"method": args.sigma} if args.sigma == "stationary" else {"method": "exact", "images": images}
    if args.sigma == "exact":                         # track A: the run's mask image (lead ruling 58 1.28 (e), A-u)
        from kdic.metrology import run_mask
        try:
            kw["mask"] = run_mask.mask_of_run(run, result.blocks["settings"], getattr(args, "mask", None))
        except run_mask.MaskRefused as exc:
            raise Refused(exc.rule, exc.cause, exc.fix, exc.next_step) from exc
    return (args.sigma, propagate.strain_sigma(result, field, settings, **kw)), None


def _sigma_document(kind, sig, run_block, field, args):
    import numpy as np

    from kdic.release import release_identity
    arrays, quantities, labels = {}, {}, []
    for q in QUANTITIES:
        s = sig[q]
        if s.sigma is None:
            quantities[q] = {"state": "not computed", "array": None, "label": s.label, "reason": s.reason}
            continue
        arrays[f"sigma_{q}"] = np.asarray(s.sigma, dtype=np.float64)
        quantities[q] = {"state": "computed", "array": f"sigma_{q}", "label": s.label, "reason": None}
        labels += [s.label] if s.label and s.label not in labels else []
    done = [sig[q] for q in QUANTITIES if sig[q].sigma is not None]
    check = next((s.exact_check for s in done if s.exact_check is not None), None)
    if check is not None and not isinstance(check, dict):
        check = {"n_points": int(check.n_points), "max_rel_diff": float(check.max_rel_diff)}
    doc = {"schema": "kdic-strain-sigma/1", "release": release_identity(), "run": run_block, "method": args.method,
           "window_points": field.strain.window_points, "measure": args.measure, "sigma_method": kind,
           "model": done[0].model if done else "independent", "quantities": quantities,
           "arrays": {k: {"dtype": "f8", "shape": ["F", "P"]} for k in sorted(arrays)}, "exact_check": check,
           "labels": labels}
    return arrays, doc


# ------------------------------------------------------------------ outputs
def _derived_arrays(result, field, settings, axes, args):
    import numpy as np
    d = strain_derived(field)
    out = {k: getattr(d, k) for k in ("e1", "e2", "e3", "angle_deg", "von_mises", "tresca", "rotation_deg")}
    if axes is not None:
        st = field.strain
        cols = {"x": result.x, "y": result.y, "u": result.u, "v": result.v, "measure": args.measure,
                **{k: getattr(st, k) for k in QUANTITIES}}
        rotated = to_axes(cols, axes, scale=settings.scale, unit="mm")
        out.update({k: np.asarray(v, dtype=np.float64) for k, v in rotated.items() if k.endswith("_axes")})
        axes_doc = {"origin_px": list(map(float, axes.origin_px)), "angle_deg": float(axes.angle_deg),
                    "y_up": bool(axes.y_up), "length_unit": rotated["length_unit"], "scale": rotated["scale"],
                    "text": rotated["axes"]}
    else:
        axes_doc = None
    return out, d, axes_doc


def _checked(kind, doc):
    """Track A's floors_io.check_document on a document before it is written; ValueError (exit 1) if invalid."""
    from kdic.metrology import floors_io
    errors = floors_io.check_document(kind, doc)
    if errors:
        raise ValueError(f"the {kind} document fails its contract (kdic_s8_outputs.schema.json): "
                         + "; ".join(errors))


def _dumps(doc) -> str:
    return json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def _write_record(path: Path, result, field, settings, record) -> None:
    """result_strain_refresults2.npz: S7's export with the gradients and native strains, carrying the strain field's
    own flags (REDUCED_WINDOW where its window is reduced), never the displacement record's, and its per-point status
    as the stencil pair with `meta.stencil_codes` (refresults/2 section 2): OK where a stencil is set, NO_WINDOW where
    the point is valid and has none, NO_POINT where it is not valid (`strain_for_result` runs here with no mask, so
    its NO_POINT is exactly the displacement's failure). Lead ruling 105 (c)(6), S8v item 1."""
    import numpy as np

    from kdic.io.export import result_arrays, write_arrays
    from kdic.io.schema import validate
    from kdic.metrology.strain import STENCILS
    blocks = {**result.blocks, "settings": settings.to_document()}
    own = dataclasses.replace(result, blocks=blocks, flags=field.flags)
    arrays = result_arrays(own, strain=field.strain, image_paths=[str(i) for i in record["images"]])
    meta = json.loads(str(arrays["meta_json"][()]))
    meta["stencil_codes"] = {str(k): name for k, name in enumerate(STENCILS)}
    arrays = {**arrays, "stencil_x": np.asarray(field.stencil_x, np.int8),
              "stencil_y": np.asarray(field.stencil_y, np.int8),
              "meta_json": np.array(json.dumps(meta, sort_keys=True, ensure_ascii=False))}
    errors = validate(arrays)
    if errors:
        raise ValueError("refusing to write a strain record that breaks kdic-refresults/2: " + "; ".join(errors))
    write_arrays(arrays, path, "npz")


def _write(out: Path, result, field, settings, run_block, record, args, axes, sig):
    import numpy as np

    from kdic.io.runstore import sha256_file
    from kdic.io.schema import save_npz
    from kdic.post.coords import scale_check, scale_compared
    from kdic.release import release_identity
    sdoc_of = None if sig[0] is None else _sigma_document(sig[0][0], sig[0][1], run_block, field, args)
    if sdoc_of is not None and sdoc_of[0]:
        _checked("kdic-strain-sigma/1", sdoc_of[1])                  # before any file is written (B-e)
    out.mkdir(parents=True, exist_ok=True)
    _write_record(out / "result_strain_refresults2.npz", result, field, settings, record)
    derived, d, axes_doc = _derived_arrays(result, field, settings, axes, args)
    meta = {"schema": "kdic-strain-derived/1", "release": release_identity(), "run": run_block, "measure": d.measure,
            "assumption": d.assumption, "axes": axes_doc,
            "definitions": {k: d.labels[k] for k in ("measure", "angle", "von_mises", "tresca", "rotation")},
            "arrays": {k: {"dtype": "f8", "shape": ["P"] if k in ("x_axes", "y_axes") else ["F", "P"]}
                       for k in sorted(derived)}}                     # kdic-strain-derived/1 (SC-1; B-c)
    save_npz(out / "strain_derived.npz", {**derived, "meta_json": np.array(_dumps(meta))})
    sigma_state = sig[1]
    if sdoc_of is not None:
        arrays, sdoc = sdoc_of
        if arrays:
            save_npz(out / "strain_sigma.npz", {**arrays, "meta_json": np.array(_dumps(sdoc))})
            sigma_state = {"state": "computed", "file": "strain_sigma.npz", "sigma_method": sdoc["sigma_method"],
                           "reason": None}
        else:
            sigma_state = {"state": "not computed", "file": None, "sigma_method": sdoc["sigma_method"],
                           "reason": next(q["reason"] for q in sdoc["quantities"].values())}
    status = field.status
    doc = {"schema": "kdic-strain/1", "release": release_identity(), "run": run_block, "method": args.method,
           "window_points": field.strain.window_points, "measure": args.measure,
           "requested": {"window": args.window, "sigma": args.sigma, "axes": args.axes},
           "settings_id": settings.settings_id, "label": field.label,
           "vsg": {"px": float(field.vsg.px), "mm": None if field.vsg_mm is None else list(field.vsg_mm),
                   "label": field.vsg.label},
           "counts": {"frames": int(status.shape[0]), "points": int(status.shape[1]),
                      **{n: int((status == k).sum()) for k, n in enumerate(("ok", "no_point", "no_window"))}},
           "derived": {"file": "strain_derived.npz", "assumption": d.assumption}, "axes": axes_doc,
           "scale_flag": scale_check(settings.scale), "scale_compared": scale_compared(settings.scale),
           "sigma": sigma_state}
    (out / "strain.json").write_text(_dumps(doc), encoding="utf-8", newline="\n")
    files = {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out / "manifest.json").write_text(_dumps({"files": files}), encoding="utf-8", newline="\n")


def strain_folder(run_dir, args) -> Path:
    """Compute and write the strain folder of `run_dir` for the parsed arguments; raises Refused or ValueError."""
    from kdic.metrology.strain import strain_for_result
    from kdic.metrology.vsg import BandPitchError, UnequalScalesError
    run = Path(run_dir)
    result, run_block, record = load_run(run)
    images = [str(i) for i in record["images"]]
    out = _out_folder(run, args.out, images)
    settings = _settings(result, args)
    axes = _axes(args.axes)
    try:
        field = strain_for_result(result, settings)
    except UnequalScalesError as exc:                     # lead ruling 25 (l): the scales, not the method
        raise Refused("strain scales (lead ruling 25 (l))", str(exc), "analyse again with Scale y equal to Scale x "
                      "in the settings (one scale for both axes)", "run k-dic strain on that run") from exc
    except BandPitchError as exc:                         # the run's points, not the method (T7-21 E9): one fix
        raise Refused("points (GPG row A7)", exc.cause, exc.fix, "analyse again with such points, then run "
                      "k-dic strain on that run") from exc
    except ValueError as exc:
        raise Refused("strain settings (GPG row A9)", str(exc), "choose a method this build computes (WG, CD, "
                      "PLS1, PLS3, FE_triangle); CD, PLS and FE_triangle need a lattice of points",
                      "run k-dic strain again") from exc
    sig = _sigma(run, result, field, settings, args, images)
    _write(out, result, field, settings, run_block, record, args, axes, sig)
    return out


def run(args) -> int:
    from kdic.commands import _strain_robust as robust  # FIX-STRAIN (D6): a robust run's default is the robust strain
    try:
        if args.method is None:
            out, lines = robust.default_strain(args)
        else:
            out = strain_folder(args.run, args)
            lines = robust.thin_lines(args.run, out, args.method)          # [] for a strict run
    except Refused as exc:
        print(f"k-dic strain: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (FileNotFoundError, FileExistsError, ValueError, NotImplementedError, OSError) as exc:  # FIX-STRAIN2 W6
        print(f"k-dic strain: failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    for line in lines:
        print(line)
    print(f"k-dic strain: wrote {out}")
    return 0
