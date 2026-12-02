# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Export files and saved reports (T076; FR-024, FR-025): always inside the member's project, never in an input.

The files themselves (columns with units, the label, the build identity, the reference image) are written by
`kdic.export_result`; the report text is `kdic.report_run`'s. Those keep the engine's own units (px and 1). The GUI's
one file of its own, `<run>_<units>.csv` (LR1.0 P4), holds the shown quantities in the units chosen on Results
(a length unit other than px has the engine's own px value beside every length: RQ7a item 1, D-166c), a
failed point as an empty cell, and records in its `#` lines the run's labels and settings_id (review round 1 W2),
whether the code identity is the released build's (FR-003; review round 2 W3), the units, both scales, the factors
and the rule. With a matching verification record a `# scope:` line states the run's scope state (unit SCOPE-WIN).

On the real engine an Export's files are written in a child process (`outproc`; SC-010, lead ruling 97 (d)(1)): the
writers hold the GIL for most of a few seconds, which stalled the window's thread late in an export under load. The
window's process keeps the journal lines and computes the shown columns (numpy, frame by frame); the fake (test) engine,
which lives only in the test process, writes in it as before.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from kdic_gui.screens.analyse.model import outproc
from kdic_gui.screens.analyse.model.units import STRAIN_FACTORS

FORMATS = {"csv": ".csv", "npz": ".npz", "h5": ".h5"}
SHOWN_FORMAT = "csv in the shown units"
RULE = ("value_in_unit = value_px / Scale(axis) [px/mm] * factor_from_mm (KR-103; kdic.conventions."
        "UNIT_FACTORS_FROM_MM; µm = 1000 per mm): x, u and sigma_u by Scale x; y, v and sigma_v by Scale y; "
        "strain = the engine's value * strain_factor")
ENGINE_FILES = ("this run's CSV, NPZ and HDF5 written by the engine keep its own units (px and 1), each column named "
                "with its unit")
IDENTITY_DIFFERS = "code identity differs from the released build"     # FR-003's words


def _exact(value: float) -> str:
    """The shortest text that reads back as the same float ("10", not "10.0"; never rounded)."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def export_path(project, run_dir: Path, fmt: str) -> Path:
    if fmt not in FORMATS:
        raise ValueError(f"export format {fmt!r} is not one of {tuple(FORMATS)}")
    return project.exports_dir() / f"{Path(run_dir).name}{FORMATS[fmt]}"


def export_run(engine, project, outcome, formats) -> list[Path]:
    written = []
    for fmt in formats:
        path = export_path(project, outcome.run_dir, fmt)
        engine.export_result(outcome.result, path, fmt, strain=outcome.strain,
                             image_paths=[str(p) for p in outcome.spec.images])
        written.append(path)
        project.log("export", run=outcome.run_dir.name, format=fmt, path=str(path))
    return written


def shown_columns(fields, units) -> dict[str, np.ndarray]:
    """Column title (with its unit) -> values of every frame, frame by frame; NaN at a failed point. With a length
    unit other than px, each length is followed by its px column, the engine's own value (D-166c)."""
    n, nf = len(fields.x), fields.n_frames
    fx, fy = (units.factor("length", axis, fields.scale) for axis in ("x", "y"))
    beside = units.length != "px"
    cols = {"frame [1]": np.repeat(np.asarray(fields.result.frame_index), n)}
    for name, values, factor in (("x", fields.x, fx), ("y", fields.y, fy)):
        cols[f"{name} [{units.length}]"] = np.tile(values * factor, nf)
        if beside:
            cols[f"{name} [px]"] = np.tile(values, nf)
    for q in fields.quantities():
        values = np.concatenate([fields.shown(q.key, k, units) for k in range(nf)])
        if q.key == "status":
            cols["status [code]"] = values.astype(int)
        else:
            cols[fields.title(q.key, units)] = values
            if beside and q.kind == "length":
                cols[f"{q.name} [px]"] = np.concatenate([fields.values(q.key, k) for k in range(nf)])
    return cols


def identity_statement(release) -> str:
    """FR-003: a build whose identity is not the released one says so in each result (review round 2 W3)."""
    if release.identity_matches:
        return "matches the released build"
    released = release.released_identity or "none recorded in this build"
    return f"{IDENTITY_DIFFERS} (released identity: {released})"


def units_metadata(fields, units, release, *, labels, settings_id: str, scope: str | None = None) -> dict[str, str]:
    """The `#` lines: the run's labels (record labels, "from an incomplete record", "demonstration, no acceptance
    claim"; data-model §7, FR-002, FR-010, FR-030) and its settings_id (§9) with the units, scales and factors."""
    return _metadata(fields.scale, Path(fields.result.images[0]).name, units, release, labels=labels,
                     settings_id=settings_id, scope=scope)


def run_scope(outcome) -> str | None:
    """The scope the CSV in the shown units states (unit SCOPE-WIN): the run's output label read on the engine worker
    at the run's end, or, when that call raised, its reason, so a matched build's file never carries its label alone."""
    return outcome.scope_label if outcome.scope_label is not None else outcome.scope_unread


def _metadata(s, reference_image: str, units, release, *, labels, settings_id: str,
              scope: str | None = None) -> dict[str, str]:
    """`scope`: `run_scope`; its text (without the label before it, its lines joined into one) follows the label only
    when it is not the build label itself (no matching record: the file is as before)."""
    given = s is not None and s.given
    fx, fy = (units.factor("length", axis, s) for axis in ("x", "y"))
    stated = ({} if scope is None or scope == release.label else
              {"scope": " ".join(scope.removeprefix(f"{release.label}; ").splitlines())})
    return {"label": release.label, **stated, "labels": "; ".join(labels) if labels else "none",
            "settings_id": settings_id, "build_identity": release.code_identity,
            "identity": identity_statement(release), "reference_image": reference_image,
            "units_length": units.length, "units_strain": units.strain,
            "scale_px_per_mm_x": _exact(s.px_per_mm("x")) if given else "none",
            "scale_px_per_mm_y": _exact(s.px_per_mm("y")) if given else "none",
            "scale_source": s.source if given else "none (no image scale: lengths in px)",
            "scale_uncertainty_px_per_mm": ("not provided" if s.u_x is None else _exact(s.u_x)) if given else "none",
            "scale_basis": (getattr(s, "basis", None) or "none") if given else "none",
            "second_unit": ("none" if units.length == "px" else "the px columns beside the lengths hold the engine's "
                            "own values"),
            "length_factor_x": _exact(fx), "length_factor_y": _exact(fy),
            "strain_factor": _exact(STRAIN_FACTORS[units.strain]), "conversion": RULE,
            "engine_files": ENGINE_FILES, "failed_points": "empty cell: a failed point has no value; its status code "
                                                           "says why"}


def export_shown(project, run_dir: Path, fields, units, release, *, labels, settings_id: str,
                 extra: dict | None = None, scope: str | None = None) -> Path:
    """Write `<run>_<units tag>.csv` into the project's exports (refused, before any file, for a unit the run lacks);
    `labels` and `settings_id` are the run's (its RunSpec), required so that no file leaves them out."""
    cols = shown_columns(fields, units)
    meta = {**units_metadata(fields, units, release, labels=labels, settings_id=settings_id, scope=scope),
            **(extra or {})}
    target = write_shown(project.exports_dir() / f"{Path(run_dir).name}_{units.tag()}.csv", cols, meta)
    _log_shown(project, run_dir, units, target)
    return target


def _log_shown(project, run_dir, units, target: Path) -> None:
    project.log("export", run=Path(run_dir).name, format=SHOWN_FORMAT, units=f"{units.length}, {units.strain}",
                path=str(target))


def write_shown(target: Path, cols: dict, meta: dict) -> Path:
    """The file in the shown units: `meta` as `#` lines, then the columns, a NaN as an empty cell; atomic."""
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        for key, value in meta.items():
            fh.write(f"# {key}: {value}\n")
        writer = csv.writer(fh)
        writer.writerow(list(cols))
        for row in zip(*(c.tolist() for c in cols.values())):
            writer.writerow(["" if isinstance(x, float) and x != x else x for x in row])
    os.replace(tmp, target)
    return target


def write_exports(engine, project, outcome, formats, shown: dict | None = None) -> list[Path]:
    """One Export press, run on the engine worker (G06; SC-010): the engine's files, then, when `shown` holds the
    Results view's fields, units, labels, settings_id and colour lines (taken on the GUI thread), the file in the
    shown units with this build's release info. On the real engine the files are written by a child process."""
    if not engine.fake:
        return _write_in_child(project, outcome, formats, shown)
    paths = export_run(engine, project, outcome, formats)
    if shown is not None:
        paths.append(export_shown(project, outcome.run_dir, shown["fields"], shown["units"], engine.release_info(),
                                  labels=shown["labels"], settings_id=shown["settings_id"], extra=shown["extra"],
                                  scope=run_scope(outcome)))
    return paths


def _write_in_child(project, outcome, formats, shown: dict | None) -> list[Path]:
    """`write_exports` with the writing done by `child_export` in a child process. The shown columns are made here
    first (a unit the run lacks is refused then, and raised after the engine's files, as before); each file written
    gets its journal line here, in the order written."""
    targets = [(export_path(project, outcome.run_dir, fmt), fmt) for fmt in formats]
    job = {"result": outcome.result, "strain": outcome.strain, "image_paths": [str(p) for p in outcome.spec.images],
           "targets": targets, "shown": None}
    refused = None
    if shown is not None:
        f, u = shown["fields"], shown["units"]
        try:
            job["shown"] = {"target": project.exports_dir() / f"{Path(outcome.run_dir).name}_{u.tag()}.csv",
                            "cols": shown_columns(f, u), "scale": f.scale, "units": u,
                            "reference_image": Path(f.result.images[0]).name, "labels": shown["labels"],
                            "settings_id": shown["settings_id"], "extra": shown["extra"], "scope": run_scope(outcome)}
        except ValueError as exc:
            refused = exc
    done = outproc.CHILD.call(child_export, job)
    for path, fmt in done["written"]:
        project.log("export", run=outcome.run_dir.name, format=fmt, path=str(path))
    for exc in (done["error"], refused):
        if exc is not None:
            raise exc
    paths = [path for path, _ in done["written"]]
    if done["shown"] is not None:
        _log_shown(project, outcome.run_dir, shown["units"], done["shown"])
        paths.append(done["shown"])
    return paths


def child_export(job: dict) -> dict:
    """In the child process: the engine's files in order (stopping at the first error, returned with those written),
    then the file in the shown units, with the release info read here."""
    from kdic_gui.screens.analyse.backend import real_engine  # noqa: PLC0415 - the child's own engine facade
    engine, written, error, shown = real_engine(), [], None, None
    try:
        for path, fmt in job["targets"]:
            engine.export_result(job["result"], path, fmt, strain=job["strain"], image_paths=job["image_paths"])
            written.append((path, fmt))
    except Exception as exc:  # noqa: BLE001 - raised in the window's process once the written files are logged
        error = outproc.portable(exc)
    s = job["shown"]
    if error is None and s is not None:
        meta = _metadata(s["scale"], s["reference_image"], s["units"], engine.release_info(), labels=s["labels"],
                         settings_id=s["settings_id"], scope=s.get("scope"))
        shown = write_shown(s["target"], s["cols"], {**meta, **(s["extra"] or {})})
    return {"written": written, "error": error, "shown": shown}


def report_and_save(report_run, project, run_dir: Path, text: str | None, floor=None,
                    preamble: str | None = None) -> tuple[str, Path]:
    """Save report, run on the engine worker (G06): the engine's report when the run brought none (with the run's
    floor folder when it has one), then the file. `preamble`: the window's own words on a floor the report does not
    hold (`model.floor_record.note`), written above the engine's text as a quoted line, never inside it."""
    if text is None:
        text = report_run(run_dir) if floor is None else report_run(run_dir, floor=floor)
    return text, save_report(project, run_dir, text if not preamble else f"> {preamble}\n\n{text}")


def save_report(project, run_dir: Path, text: str) -> Path:
    folder = project.root / "reports"
    folder.mkdir(exist_ok=True)
    target = folder / f"{Path(run_dir).name}_report.md"
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)
    project.log("save_report", run=Path(run_dir).name, path=str(target))
    return target
