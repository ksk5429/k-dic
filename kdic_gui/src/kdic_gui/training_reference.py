# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""`kdic-gui --training-reference TRAINING`: the release's training reference run (D-65a; D-109d, lead ruling 71 (c)).

The release makes it in the frozen bundle, whose runtime hook pins NUMBA_CPU_NAME=generic and numpy's SIMD dispatch
to its x86-64 baseline (NPY_DISABLE_CPU_FEATURES, lead ruling 78 (b)); the report and BUILD.txt state both targets
as numba and numpy have them in the process. So every installation
(also pinned) can reproduce it bit for bit: `kdic-gui --training-check` compares against it (training_install). This
analyses the six images of TRAINING (a staged copy of the training project, outside any install folder) with exactly
its `settings.json` into `reference_run/run`, then writes `reference_run/TRAINING_CHECK.json` (training_check.check_run
on frames 1-5, the verdict as it comes out; the limits are never moved, SC-002), `BUILD.txt` (version, build identity,
date, command, where it was made and numba's CPU target) and `SHA256SUMS`. A reference run is written once: a copy
that already holds one is refused. No path of the build machine goes into BUILD.txt; training_check is imported
without writing bytecode, so the copy holds no __pycache__ (PKG round 5).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from kdic_gui.training_install import EXPORT, IMAGES, RUN

COMMAND = "kdic-gui.exe --training-reference <training copy>"
ANALYSE = (f"kdic.analyse({IMAGES!r}, settings=AnalysisSettings.from_document(settings.json), "
           f"out='reference_run/run', export={EXPORT!r}, image_base='.')")   # portable (ruling 73 (a))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonable(obj):
    import numpy as np  # noqa: PLC0415
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def this_build(*, frozen: bool | None = None) -> dict:
    """{version, build_id} of this program: the bundle's build record when frozen, else the source checkout's."""
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if frozen:
        record = json.loads((Path(sys._MEIPASS) / "kdic_build.json").read_text(encoding="utf-8"))  # noqa: SLF001
        return {"version": record["version"], "build_id": record["build_id"]}
    from kdic_gui import __version__  # noqa: PLC0415
    return {"version": __version__, "build_id": "none (a source checkout, not a build)"}


def refusal(training: Path) -> str | None:
    """Why no reference run can be made in `training`, or None."""
    if not (training / "training_check.py").is_file() or not (training / "settings.json").is_file():
        return f"not a training project (training_check.py or settings.json missing): {training.name}"
    run = training / RUN
    if run.exists() and any(run.iterdir()):
        return "this training copy already holds a reference run (a reference run is written once)"
    return None


def _import_training_check(training: Path):
    sys.path.insert(0, str(training))
    writes_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True          # no __pycache__ in the release's training folder (critic (a))
    try:
        sys.modules.pop("training_check", None)
        import training_check  # noqa: PLC0415
        return training_check
    finally:
        sys.dont_write_bytecode = writes_bytecode
        sys.path.remove(str(training))


def _targets() -> dict:
    """What the run's numbers were computed for, as numba and numpy have it in this process: numba's CPU target
    (numba.config.CPU_NAME, read once at numba's import; PKG round 6 review G2) and numpy's SIMD set (ruling 78 (b))."""
    import numba  # noqa: PLC0415

    from kdic_gui.smoke import numpy_simd  # noqa: PLC0415
    return {"cpu_name": numba.config.CPU_NAME, "numpy_simd": numpy_simd()}


def make_reference(training: Path, build: dict | None = None, *, frozen: bool | None = None) -> dict:
    """The reference run of the training project in `training` (see the module text); returns its report:
    status "made" (verdict, files, frozen, cpu_name, build_id, version), "refused" or "run failed" (error)."""
    training = Path(training)
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    build = build or this_build(frozen=frozen)
    cpu = os.environ.get("NUMBA_CPU_NAME") or None
    report = {"frozen": frozen, "cpu_name": cpu, "build_id": build["build_id"], "version": build["version"]}
    reason = refusal(training)
    if reason:
        return {**report, "status": "refused", "error": reason}
    try:
        import kdic  # noqa: PLC0415  (kdic's public names only: kdic_gui/tests/test_boundaries.py)
        training_check = _import_training_check(training)
        ref = training / RUN.parent
        doc = json.loads((training / "settings.json").read_text(encoding="utf-8"))
        result = kdic.analyse([str(training / p) for p in IMAGES], kdic.AnalysisSettings.from_document(doc),
                              out=training / RUN, export=EXPORT, image_base=training)
        limits, known = training_check.load(training)
        frames = {int(k): (result.x, result.y, result.u[i], result.v[i], result.valid[i])
                  for i, k in enumerate(result.frame_index)}
        check = training_check.check_run(limits, known, frames)
        report.update(_targets())
    except Exception as exc:  # noqa: BLE001  the release records why, in words
        return {**report, "status": "run failed", "error": f"{type(exc).__name__}: {exc}"}
    cpu, simd = report["cpu_name"], report["numpy_simd"]
    (ref / "TRAINING_CHECK.json").write_text(json.dumps(_jsonable(check), indent=1), encoding="utf-8")
    made_in = "the frozen bundle" if frozen else "a source checkout (not a release reference run)"
    (ref / "BUILD.txt").write_text(
        f"package version: {build['version']}\nbuild identity: {build['build_id']}\n"
        f"date: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\ncommand: {COMMAND}\n"
        f"analysis: {ANALYSE}\nexecution: engine default (execution=None)\nmade in: {made_in}\n"
        f"numba CPU target: {cpu or 'this CPU (NUMBA_CPU_NAME not set)'} (D-109d)\n"
        f"numpy SIMD: baseline {', '.join(simd['baseline'])}; above it: {', '.join(simd['active']) or 'none'} "
        "(ruling 78 (b))\n", encoding="utf-8")
    files = sorted(p for p in ref.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS", "README.md"))
    (ref / "SHA256SUMS").write_text("".join(f"{_sha(p)}  {p.relative_to(ref).as_posix()}\n" for p in files),
                                    encoding="utf-8")
    return {**report, "status": "made", "verdict": check["verdict"],
            "files": [p.relative_to(ref).as_posix() for p in files]}


def text(report: dict) -> str:
    """The answer for a person."""
    if report["status"] == "made":
        return (f"training reference run: made ({report['verdict']}), build {report['build_id']}, numba CPU target "
                f"{report['cpu_name'] or 'this CPU'}, {len(report['files'])} files")
    return f"training reference run: {report['status'].upper()}: {report.get('error')}"
