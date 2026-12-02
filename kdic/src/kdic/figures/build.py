"""The run of one figure request: every check first, then the figures one by one, the plotted data, the index and
the manifest last (spec 004 FR-001-FR-006, FR-041-FR-045; contract §2, §5, §8).

Provenance: written by the lane FIG builder from spec 004 and its contract; no third-party code. `iter_figures`
draws without writing (tests read the artists); `make_figures` writes. Both run every check before anything else
and raise `FiguresRefused` with all refusals at once (FR-005). A cancel between figures raises `Cancelled` and
leaves the folder without its manifest (FR-045).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np

from kdic.figures import captions, items as I, quantities as Q, save
from kdic.figures.cuts import default_lines, degenerate
from kdic.figures.refusals import Cancelled, FigureFiles, FigureProgress, FiguresRefused, FigureSet, refusal
from kdic.figures.request import (
    FigureRequest, available, line_text, name_refusals, option_refusals, out_refusals, resolve_units, run_refusals,
)
from kdic.figures.rundata import load_run

MAP_ORDER = ("u", "v", "status", "sigma_u", "sigma_v", "exx", "eyy", "exy")
LINE_RUN_CUTS = "a line run is drawn as u and v profiles along its own line, not along a named line"


def _frames(req: FigureRequest, run) -> list[int]:
    fi = [int(i) for i in run.view.frame_index.tolist()]
    if req.frames is None:
        return [len(fi) - 1]
    if req.frames == "all":
        return list(range(len(fi)))
    return [fi.index(int(f)) for f in dict.fromkeys(req.frames)]          # a frame named twice is drawn once


def _quantities(req: FigureRequest, run, floor) -> list[str]:
    if req.figure_set == "summary":
        return ["summary"]
    have = available(run)
    if req.quantities is not None:
        return [q for q in dict.fromkeys(req.quantities) if q in have]
    out = [q for q in MAP_ORDER if q in have] + ["cuts"]
    return out + (["floor"] if floor is not None else [])


def plan(req: FigureRequest, run, floor) -> tuple[list[I.Item], list[str]]:
    """The figures of the request, in order, and what is not drawn (and why) for the index."""
    qs = _quantities(req, run, floor)
    is_line = run.effective.points.kind == "line"
    strain = run.effective.qoi.has_strain
    out, not_drawn, skipped = [], [], {}
    if "sigma_u" not in run.arrays:
        not_drawn.append("σ: not in this run")
    if not strain:
        not_drawn.append("strain: not computed in this run (GPG row A9: displacement)")
    for k in _frames(req, run):
        f = f"f{int(run.view.frame_index[k]):03d}"
        valid = np.asarray(run.view.valid[k])
        lines = req.cuts or tuple(ln for ln in default_lines(run.view.x, run.view.y, valid) if not degenerate(ln))
        for q in qs:
            if q in MAP_ORDER and is_line:
                if q in ("u", "v"):
                    p0, p1 = (float(run.view.x.min()), float(run.view.y[0])), (float(run.view.x.max()),
                                                                               float(run.view.y[0]))
                    out.append(I.Item(f"{f}_{q}_profile", "profile", q, k, ((p0, p1),)))
                else:
                    skipped[q] = "a line of points has no map, and its profiles are of u and v only"
            elif q in MAP_ORDER:
                out.append(I.Item(f"{f}_{q}", "map", q, k))
            elif q == "cuts" and not is_line and lines:
                groups = ["displacement"] + (["strain"] if strain else [])
                if req.cuts is None:
                    out += [I.Item(f"{f}_cuts_{g}", "cut", None, k, tuple(lines), g) for g in groups]
                else:
                    out += [I.Item(f"{f}_cut{i}_{g}", "cut", None, k, (ln,), g) for i, ln in enumerate(lines, 1)
                            for g in groups]
            elif q == "cuts":
                skipped[q] = LINE_RUN_CUTS if is_line else "the run's points give no line of two distinct end points"
            elif q == "summary":
                out.append(I.Item(f"summary_{f}", "summary", None, k, tuple(lines[:1])))
    if "floor" in qs and floor is not None:
        kf = floor.view.n_frames - 1
        out.append(I.Item(f"floor_f{int(floor.view.frame_index[kf]):03d}", "floor", None, kf))
    if floor is None:
        not_drawn.append("noise floor: not measured (no static images)")
    if is_line:
        not_drawn.append("maps: a line of points has no second dimension; u and v are drawn as profiles along it")
    if req.quantities is not None:                       # FIG-A6: an asked quantity that is not drawn
        not_drawn += [f"{q}: {why}" for q, why in skipped.items() if q != "cuts" or all(i.kind != "cut" for i in out)]
    if req.cuts:                                         # FIG-A4, FIG-A6: an accepted --cut that is not drawn
        used = {ln for it in out for ln in it.lines}
        why = (LINE_RUN_CUTS if is_line else "the summary figure draws only the first line given" if "summary" in qs
               else "cuts is not among the asked quantities")
        not_drawn += [f"{line_text(c)}: {why}" for c in dict.fromkeys(req.cuts) if c not in used]
    return out, not_drawn


def _image_dirs(run) -> list[Path]:
    return sorted({Path(e.path).parent for e in run.entries})


def prepare(run_dir, out=None, **options) -> tuple[I.Context, Path]:
    """Every check of the request (FR-001-FR-005, FR-047); the shared context of its figures."""
    req = FigureRequest.make(run_dir, out, **options)
    refused = option_refusals(req)
    run, found = load_run(req.run_dir)
    refused += found
    floor = None
    if req.floor_run is not None:
        floor, found = load_run(req.floor_run, floor=True)
        refused += found
    if run is not None:
        req = resolve_units(req, run, floor)             # "auto": mm with the run's image scale, else px (RQ6)
        refused += run_refusals(req, run, floor)
        if req.figure_set == "summary" and run.effective.points.kind == "line":
            refused.append(refusal("figures set", "the summary set needs a lattice or band run, not a line",
                                   subject="figure_set"))
        if run.effective.points.kind == "points":
            refused.append(refusal("figures run folder", "an explicit point list has no lattice to draw cells on",
                                   subject=run.name))
    refused += name_refusals(run, floor)                                 # FR-033: before any folder is made
    ctx = I.Context(run, floor, req)
    if run is not None and floor is not None:
        from kdic.metrology.records import FloorMismatchError  # noqa: PLC0415
        try:
            ctx.report = Q.floor_report(floor)
            ctx.binding = Q.floor_binding(ctx.report, run)
        except FloorMismatchError as exc:
            refused.append(refusal("figures floor settings", f"the floor run's effective settings differ from the "
                                   f"run's in more than the step (KR-202 (d)): {exc}", subject=floor.name))
    target = Path(out) if out is not None else req.run_dir.parent / f"{req.run_dir.name}-figures"
    dirs = [] if run is None else _image_dirs(run) + ([] if floor is None else _image_dirs(floor))
    refused += out_refusals(target, req.run_dir, req.floor_run, dirs)
    if refused:
        raise FiguresRefused(refused)
    ctx.sf = Q.strain_field(run)
    ctx.floor_sf = Q.strain_field(floor) if floor is not None else None
    if run.effective.points.kind != "points":
        ctx.grid = Q.Grid.of_run(run)
    ctx.drawn = captions.drawn_by(run)
    return ctx, target


def _draw(ctx: I.Context, item: I.Item) -> I.Drawn:
    import matplotlib  # noqa: PLC0415
    from kdic.figures.style import rc  # noqa: PLC0415
    with matplotlib.rc_context(rc()):
        return I.DRAW[item.kind](ctx, item)


def iter_figures(run_dir, out=None, **options) -> Iterator[I.Drawn]:
    """Every figure of the request, drawn but not written (for tests and previews)."""
    ctx, _ = prepare(run_dir, out, **options)
    todo, _ = plan(ctx.request, ctx.run, ctx.floor)
    for item in todo:
        yield _draw(ctx, item)


def count(run_dir, **options) -> int:
    ctx, _ = prepare(run_dir, None if "out" not in options else options.pop("out"), **options)
    return len(plan(ctx.request, ctx.run, ctx.floor)[0])


def _cancelled(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled("figure generation cancelled by the caller; the figures folder has no manifest")


def make_figures(run_dir, out=None, *, frames=None, quantities=None, cuts=None, floor_run=None, units="auto",
                 limits=None, figure_set="all", progress=None, cancel=None) -> FigureSet:
    """Draw the figures of a complete run folder into a new folder (spec 004; contract §2)."""
    ctx, target = prepare(run_dir, out, frames=frames, quantities=quantities, cuts=cuts, floor_run=floor_run,
                          units=units, limits=limits, figure_set=figure_set)
    todo, not_drawn = plan(ctx.request, ctx.run, ctx.floor)
    folder = save.new_folder(target)
    creator = f"K-DIC {ctx.drawn['version']}"
    written, entries, data = [], [], {}
    for i, item in enumerate(todo):
        _cancelled(cancel)
        drawn = _draw(ctx, item)
        save.refuse_private(drawn.doc)
        png, pdf = save.save_figure(drawn.fig, folder, item.name, creator)
        doc = {**drawn.doc, "files": captions.files_block(png, pdf)}
        cj = save.write_json_new(folder, f"{item.name}.caption.json", doc)
        cm = save.write_text_new(folder, f"{item.name}.caption.md", captions.caption_md(doc))
        written.append(FigureFiles(item.name, item.kind, png, pdf, cm, cj))
        entries.append({"name": item.name, "caption": doc["caption"]})
        data.update(drawn.arrays)
        if progress is not None:
            progress(FigureProgress(i + 1, len(todo), item.name))
    _cancelled(cancel)
    run = ctx.run
    data["meta_json"] = np.array(json.dumps({"schema": "kdic-figure-data/1", "run_id": run.run_id,
                                             "result_digest": run.result_digest}, sort_keys=True))
    data_path = save.save_data(folder, data)
    index = save.write_text_new(folder, "index.md", captions.index_md(run, entries, not_drawn, list(run.warnings)))
    head = {"run": {"folder": run.name, "run_id": run.run_id, "manifest_sha256": run.manifest_sha256,
                    "result_digest": run.result_digest},
            "floor_run": None if ctx.floor is None else {"folder": ctx.floor.name, "run_id": ctx.floor.run_id,
                                                         "manifest_sha256": ctx.floor.manifest_sha256,
                                                         "result_digest": ctx.floor.result_digest},
            "drawn_by": ctx.drawn}
    manifest = save.write_manifest(folder, head)
    return FigureSet(folder, tuple(written), index, data_path, manifest, tuple(run.warnings))
