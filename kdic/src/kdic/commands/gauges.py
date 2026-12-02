"""`k-dic gauges RUN --strain DIR [--rect X0,Y0,X1,Y1 ...] [--polygon X,Y;X,Y;... ...] [--extensometer X0,Y0,X1,Y1
...] [--grid NXxNY --gauge-mm W,H [--origin-mm X,Y]] --out DIR`: virtual gauges on a strain folder, saved as
kdic-gauges/1 (KR-112; D-81i; plan S8 track G, G4).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md sections 1 and 2; the command written by
the S8 track G builder from plan section 1 (output folders, exit codes) and the contract
validation/contracts/kdic_s8_outputs.schema.json (kdic-gauges/1; specification level); no third-party code.
`gauges` is post.gauges.gauge_values (one owner, the same signature).

Inputs: RUN, a complete run folder of `k-dic analyse` (its result_refresults2.npz must still have the sha256 its
manifest lists); DIR, a complete `k-dic strain` folder of that run (result_strain_refresults2.npz: the run's points,
images and displacements, with the gradients and native strains; its effective settings name the strain method,
measure and window, and give the image scale). Output: a new folder with gauges.json and manifest.json (written
last); refused when it exists and is not empty, or lies in a run folder or an image folder. Exit codes: 0 done, 1
failed, 3 refused (rule, cause, fix and next step on stderr). The folder helpers below are shared with `k-dic budget`.
"""
from __future__ import annotations

import json
import math
import re
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np

from kdic.post import gauges as gg
from kdic.post.gauges import gauge_values as gauges

COMMAND = "gauges"
API = ("gauges",)
HELP = "virtual gauges, extensometers and gauge grids on a strain folder (KR-112)"
EXIT_FAILED, EXIT_REFUSED = 1, 3
PRIMARY, STRAIN_PRIMARY, MANIFEST, INDEX = ("result_refresults2.npz", "result_strain_refresults2.npz",
                                            "manifest.json", "index.json")
_NEXT = "run the command again with the corrected input"

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "gauges"]


class Refused(ValueError):
    """A refusal: '<rule>: <cause>; fix: <fix>' and the next step."""

    def __init__(self, text: str, next_step: str = _NEXT, fix: str = "correct the input named above"):
        super().__init__(f"{text}{'' if 'fix:' in text else f'; fix: {fix}'}; next: {next_step}")


# ------------------------------------------------------------------ folders (shared with k-dic budget)
def check_output(out, inputs) -> Path:
    """Refuse an output folder that exists and is not empty, or lies in a run folder or an image folder."""
    p = Path(out)
    if p.exists() and (not p.is_dir() or any(p.iterdir())):
        raise Refused(f"output folder: {p} exists and is not empty; outputs are never rewritten",
                      fix="give a new folder with --out")
    target = p.resolve()
    for folder in (target, *target.parents):
        if (folder / INDEX).is_file():
            raise Refused(f"output folder: {p} lies in the run folder {folder}; a sealed run folder is never "
                          "written (ARCH 4.8)", fix="give a folder outside the run folder with --out")
    for q in inputs:
        folder = Path(q).resolve().parent
        if target == folder or target.is_relative_to(folder):
            raise Refused(f"output folder: {p} lies in the image folder {folder}; nothing is written beside the "
                          "input images (KR-116)", fix="give a folder outside the image folder with --out")
    return p


def seal(out, documents: dict) -> Path:
    """Check every document against the S8 contract (track A's `floors_io.check_document`, by its own "schema"),
    then write each as strict JSON, then manifest.json (sha256 of every file) last. A document that breaks its
    contract fails (exit 1) before any file is written."""
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    from kdic.metrology.floors_io import check_document  # noqa: PLC0415
    for name, doc in documents.items():
        try:
            errors = check_document(str(doc.get("schema")), doc)
        except ValueError as exc:
            errors = [str(exc)]
        if errors:
            raise Failed(f"{name}: refusing to write a document that breaks {doc.get('schema')}: " + "; ".join(errors))
    p = Path(out)
    p.mkdir(parents=True, exist_ok=True)
    for name, doc in documents.items():
        with open(p / name, "x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n")
    files = {q.name: sha256_file(q) for q in sorted(p.iterdir()) if q.name != MANIFEST}
    with open(p / MANIFEST, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"files": files}, indent=1, sort_keys=True) + "\n")
    return p


def record(folder, name: str, what: str) -> Path:
    """The record `name` of a complete folder, checked against the sha256 its manifest lists."""
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    root = Path(folder)
    if not root.is_dir():
        raise Refused(f"{what}: {root} is not a folder", fix=f"give a {what}")
    if not (root / MANIFEST).is_file():
        raise Refused(f"{what}: {root} has no {MANIFEST}, so it is not complete", fix=f"give a complete {what}")
    if not (root / name).is_file():
        raise Refused(f"{what}: {root} has no primary file {name}", fix=f"give a {what} that holds {name}")
    listed = json.loads((root / MANIFEST).read_text(encoding="utf-8")).get("files", {}).get(name)
    if listed != sha256_file(root / name):
        raise Refused(f"{what}: {root / name} does not have the sha256 its manifest lists; records are never "
                      "rewritten", fix=f"give the {what} as it was written")
    return root / name


class Failed(RuntimeError):
    """An input that exists but cannot be read (exit 1)."""


def load(path) -> dict:
    """The arrays of an npz record, or Failed when the file cannot be read."""
    from kdic.io.schema import load_npz  # noqa: PLC0415
    try:
        return load_npz(path)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise Failed(f"{path} cannot be read as an npz record ({exc})") from None


def run_block(run, arrays) -> dict:
    """{run_id, result_digest, manifest_sha256} of a run folder (kdic-result-digest/1 of its primary)."""
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    from kdic.io.schema import result_digest  # noqa: PLC0415
    root = Path(run)
    try:
        run_id = json.loads((root / "provenance.json").read_text(encoding="utf-8"))["run_id"]
    except (OSError, KeyError, json.JSONDecodeError):
        raise Refused(f"run folder: {root} has no provenance.json with a run_id", fix="give a run folder of "
                      "k-dic analyse") from None
    return {"run_id": run_id, "result_digest": result_digest(arrays), "manifest_sha256": sha256_file(root / MANIFEST)}


def num(value):
    """A finite float, or None (strict JSON)."""
    v = float(value)
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------ the run and its strain folder
def _settings(meta):
    from kdic.settings import AnalysisSettings, GPGRuleWarning  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        return AnalysisSettings.from_dict(meta["parameters"]["effective"])


def _block(run):
    """The run's WG gradient-covariance block (F, P, 6, 6) from its sidecar, None when the run folder holds none (a
    run analysed with another strain method). The sidecar must be the file the run's manifest lists and name the
    result digest of the run's provenance.json (rule 3), as `k-dic strain --method WG` binds it (unit SIGMA4:
    without the block a WG gauge of a WG run got no sigma, with the reason of a run that kept none)."""
    from kdic.core import gradient_cov  # noqa: PLC0415
    if not (Path(run) / gradient_cov.SIDECAR).is_file():
        return None
    try:
        prov = json.loads(record(run, "provenance.json", "run folder").read_text(encoding="utf-8"))
        digest = prov["outputs"]["result_digest"]
    except (KeyError, TypeError, json.JSONDecodeError):
        raise Refused(f"run folder: {run} has no provenance.json with the run's result digest, which binds its "
                      f"{gradient_cov.SIDECAR}", fix="give a run folder of k-dic analyse") from None
    try:
        return gradient_cov.read_sidecar(record(run, gradient_cov.SIDECAR, "run folder").parent, digest)
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        raise Failed(f"{Path(run) / gradient_cov.SIDECAR} cannot be read as an npz record ({exc})") from None


def _result(a, s, block=None):
    """The run's DisplacementResult from its primary, with the settings block A's sigma reads (rule 3) and, for a
    WG strain, the run's gradient-covariance block (`_block`)."""
    from kdic.result import DisplacementResult  # noqa: PLC0415
    f, p = a["valid"].shape
    opt = {k: a[k] for k in ("sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy", "znssd_ratio", "flags", "sigma_u", "sigma_v",
                             "cov_uv") if k in a}
    zncc = a["zncc"] if "zncc" in a else 1.0 - a["corr"] / 2
    return DisplacementResult(x=a["x"], y=a["y"], images=tuple(Path(q).name for q in a["images"].tolist()),
                              image_sha256=tuple(a["image_sha256"].tolist()), frame_index=a["frame_index"],
                              pair_ref_index=a["pair_ref_index"], u=a["u"], v=a["v"], zncc=zncc,
                              status=a["status"].astype(np.int8) if "status" in a else np.where(a["valid"], 0, 2),
                              iterations=a["iterations"] if "iterations" in a else np.zeros((f, p), np.int16),
                              blocks={"settings": s.to_document()}, gradient_cov=block, **opt)


def _strain_input(a, s, meta) -> gg.StrainInput:
    q = s.qoi
    if not q.has_strain or "native_exx" not in a:
        raise Refused("strain folder: its record holds no strain (no native strain columns)",
                      fix="give a folder written by k-dic strain")
    kind = q.strain_method.kind
    comps = [a[f"native_{c}"] for c in gg.COMPONENTS]
    ok = np.asarray(a["valid"], bool) & np.isfinite(comps[0]) & np.isfinite(comps[1]) & np.isfinite(comps[2])
    vsg = meta["strain"]["vsg_px"]
    grad = tuple(a[g] for g in ("dudx", "dudy", "dvdx", "dvdy")) if all(
        g in a for g in ("dudx", "dudy", "dvdx", "dvdy")) else None     # a nonlinear measure's first-order sigma
    return gg.StrainInput(*comps, ok, f"PLS{q.strain_method.order}" if kind == "PLS" else kind,
                          meta["strain"]["native_measure"], q.effective_window, None if vsg is None else vsg[0],
                          grad=grad)


def _same_run(r, s) -> bool:
    keys = ("x", "y", "image_sha256", "u", "v")
    return all(k in s and r[k].shape == s[k].shape and np.array_equal(r[k], s[k], equal_nan=r[k].dtype.kind == "f")
               for k in keys)


# ------------------------------------------------------------------ options
def _floats(text: str, n: int, form: str, option: str) -> tuple[float, ...]:
    try:
        vals = tuple(float(t) for t in text.split(","))
    except ValueError:
        vals = ()
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise Refused(f"{option}: takes {form} (numbers), got {text!r}", fix=f"give {option} {form}")
    return vals


def _named(args) -> tuple[dict, dict | None]:
    named = {}
    for k, t in enumerate(args.rect or (), 1):
        named[f"rect-{k}"] = gg.RectGauge(*_floats(t, 4, "X0,Y0,X1,Y1", "--rect"))
    for k, t in enumerate(args.polygon or (), 1):
        named[f"poly-{k}"] = gg.PolygonGauge([_floats(v, 2, "X,Y;X,Y;...", "--polygon") for v in t.split(";")])
    for k, t in enumerate(args.extensometer or (), 1):
        x0, y0, x1, y1 = _floats(t, 4, "X0,Y0,X1,Y1", "--extensometer")
        named[f"ext-{k}"] = gg.Extensometer((x0, y0), (x1, y1))
    if (args.grid is None) != (args.gauge_mm is None) or (args.origin_mm is not None and args.grid is None):
        raise Refused("gauge grid: --grid NXxNY and --gauge-mm W,H go together (--origin-mm X,Y only with them)",
                      fix="give both --grid and --gauge-mm")
    grid = None
    if args.grid is not None:
        m = re.fullmatch(r"(\d+)x(\d+)", args.grid)
        if m is None:
            raise Refused(f"--grid: takes NXxNY (for example 14x12), got {args.grid!r}", fix="give --grid NXxNY")
        w, h = _floats(args.gauge_mm, 2, "W,H", "--gauge-mm")
        ox, oy = (0.0, 0.0) if args.origin_mm is None else _floats(args.origin_mm, 2, "X,Y", "--origin-mm")
        grid = {"nx": int(m[1]), "ny": int(m[2]), "w_mm": w, "h_mm": h, "origin_mm": [ox, oy]}
    if not named and grid is None:
        raise Refused("gauges: no gauge given", fix="give --rect, --polygon, --extensometer or --grid")
    return named, grid


def _item(g) -> dict:
    if isinstance(g, gg.ExtensometerValue):
        mm = None if g.elongation_mm is None else [num(v) for v in g.elongation_mm]
        return {"id": g.id, "kind": "extensometer", "p0_given_px": list(g.p0_given), "p1_given_px": list(g.p1_given),
                "p0_px": list(g.p0), "p1_px": list(g.p1), "length_px": g.length_px, "length_mm": g.length_mm,
                "elongation_px": [num(v) for v in g.elongation_px], "elongation_mm": mm,
                "sigma_px": None if g.sigma_px is None else [num(v) for v in g.sigma_px],
                "sigma_label": g.sigma_label, "reason": g.reason}
    per = lambda d: None if d is None else {c: [num(v) for v in d[c]] for c in gg.COMPONENTS}  # noqa: E731
    return {"id": g.id, "kind": g.kind, "vertices_px": [list(v) for v in g.vertices_px],
            "vertices_mm": None if g.vertices_mm is None else [list(v) for v in g.vertices_mm],
            "area_px2": g.area_px2, "area_mm2": g.area_mm2, "n_points": g.n_points,
            "vsg_px": None if g.vsg_px is None else float(g.vsg_px), "values": per(g.values), "sigma": per(g.sigma),
            "sigma_label": g.sigma_label, "reason": g.reason}


def _document(args) -> tuple[dict, list]:
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    from kdic.release import release_identity  # noqa: PLC0415
    named, grid = _named(args)
    run_arrays = load(record(args.run, PRIMARY, "run folder"))
    strain_arrays = load(record(args.strain, STRAIN_PRIMARY, "strain folder"))
    if not _same_run(run_arrays, strain_arrays):
        raise Refused(f"strain folder: {args.strain} was not computed from the run {args.run} (its points, images or "
                      "displacements differ)", fix="give the strain folder of this run (k-dic strain RUN)")
    meta = json.loads(str(strain_arrays["meta_json"][()]))
    s = _settings(meta)
    strain = _strain_input(strain_arrays, s, meta)
    if grid is not None:
        cells = gg.gauge_grid_mm(grid["nx"], grid["ny"], grid["w_mm"], grid["h_mm"], origin_mm=grid["origin_mm"],
                                 scale=s.scale)
        named.update({f"grid-r{k // grid['nx']}-c{k % grid['nx']}": g for k, g in enumerate(cells)})
    block = _block(args.run) if strain.method == "WG" else None
    res = gauges(_result(run_arrays, s, block), strain, named, s)
    doc = {"schema": "kdic-gauges/1", "release": release_identity(), "run": run_block(args.run, run_arrays),
           "strain": {"manifest_sha256": sha256_file(Path(args.strain) / MANIFEST), "method": strain.method,
                      "window_points": strain.window_points, "measure": strain.measure,
                      "vsg_px": None if strain.vsg_px is None else float(strain.vsg_px)},
           "scale": None if res.scale is None else {"px_per_mm_x": res.scale[0], "px_per_mm_y": res.scale[1]},
           "grid": grid, "gauges": [_item(g) for g in res.gauges], "labels": list(res.labels)}
    return doc, run_arrays["images"].tolist()


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("run", metavar="RUN", help="a complete run folder of k-dic analyse")
    p.add_argument("--strain", required=True, metavar="DIR", help="the k-dic strain folder of RUN")
    p.add_argument("--rect", action="append", metavar="X0,Y0,X1,Y1", help="a rectangle gauge in px (repeatable)")
    p.add_argument("--polygon", action="append", metavar="X,Y;X,Y;...", help="a polygon gauge in px (repeatable)")
    p.add_argument("--extensometer", action="append", metavar="X0,Y0,X1,Y1", help="a two-point extensometer in px")
    p.add_argument("--grid", metavar="NXxNY", help="a gauge grid of NX x NY gauges (needs the image scale)")
    p.add_argument("--gauge-mm", metavar="W,H", help="the grid's gauge size in mm")
    p.add_argument("--origin-mm", metavar="X,Y", help="the grid's top-left corner in mm (default 0,0)")
    p.add_argument("--out", required=True, metavar="DIR", help="a new output folder")


def run(args) -> int:
    """`k-dic gauges`: 0 when the folder is written, 3 when refused, 1 when an input cannot be read."""
    try:
        doc, images = _document(args)
        seal(check_output(args.out, images), {"gauges.json": doc})
    except Refused as exc:
        print(f"k-dic gauges: refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except ValueError as exc:
        print(f"k-dic gauges: refused: {Refused(str(exc))}", file=sys.stderr)
        return EXIT_REFUSED
    except (Failed, OSError, KeyError) as exc:
        print(f"k-dic gauges: failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(f"k-dic gauges: wrote {args.out}")
    return 0
