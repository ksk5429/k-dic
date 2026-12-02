# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""`kdic-gui --training-check`: the installation check of D-65a (spec 002 SC-002).

This installation analyses the training project with exactly its `settings.json` (the six images in name order,
train_00 the reference) into a temporary folder, then compares every array of every NPZ file of the release's
reference run (`training/reference_run/run`) with its own, bit for bit: dtype, shape and bytes. It passes only when
all are the same. Three things may differ because they describe where and how the run was made, not what it
computed: the image folders (the names must be the same), and in `meta_json` the input paths and the `runtime` block
(machine, thread counts, times). The accuracy against the known answer is the training check of the Analyse tab; it
is not repeated here.

Qt-free; kdic is imported only when the check runs (`--version` and `--verify-install` stay fast). Nothing is written
into the training folder or the install folder: the run goes to a new temporary folder, removed afterwards.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path, PureWindowsPath
from typing import Mapping

import numpy as np

IMAGES = tuple(f"images/train_0{i}.tif" for i in range(6))
RUN = Path("reference_run") / "run"
EXPORT = ("csv", "npz", "h5")                  # as the release's reference run (packaging/pkgtools/rel_training.py)
PATH_KEYS = ("images",)                        # NPZ arrays of image paths: compared by file name
META_KEY = "meta_json"
SHOWN = 20                                     # differences listed in a report


def default_training(*, frozen: bool | None = None, environ: Mapping[str, str] = os.environ) -> Path:
    """The training project of this installation: `<bundle>\\training` when frozen (nothing else is looked at, so an
    installation checks its own copy); in a source checkout KDIC_TRAINING_DIR or the checkout's `training\\`."""
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if frozen:
        return Path(sys.executable).resolve().parent / "training"
    if environ.get("KDIC_TRAINING_DIR"):
        return Path(environ["KDIC_TRAINING_DIR"])
    return Path(__file__).resolve().parents[3] / "training"


def reference_files(training: Path) -> list[str]:
    """The NPZ files of the release's reference run, as POSIX paths relative to its run folder; [] when empty."""
    run = Path(training) / RUN
    return sorted(p.relative_to(run).as_posix() for p in run.rglob("*.npz")) if run.is_dir() else []


def _name(path: str) -> str:
    return PureWindowsPath(path).name


def _meta(text: str) -> dict:
    doc = json.loads(text)
    doc.pop("runtime", None)
    for image in (doc.get("inputs") or {}).get("images") or []:
        if isinstance(image, dict) and "path" in image:
            image["path"] = _name(str(image["path"]))
    return doc


def _flat(obj, prefix: str = "") -> dict[str, object]:
    if isinstance(obj, dict):
        return {k: v for key, value in obj.items() for k, v in _flat(value, f"{prefix}/{key}").items()} or {prefix: {}}
    if isinstance(obj, list):
        return {k: v for i, value in enumerate(obj) for k, v in _flat(value, f"{prefix}[{i}]").items()} or {prefix: []}
    return {prefix: obj}


def _names(paths: np.ndarray) -> np.ndarray:
    """The file names of an array of paths, as Python strings: numpy stores paths as `<U{longest path}`, so the dtype
    names the folder's length, which may differ (PKG round 6, the review's CW)."""
    return np.vectorize(lambda p: _name(str(p)), otypes=[object])(paths)


def _array_difference(key: str, ref: np.ndarray, new: np.ndarray) -> str | None:
    if key == META_KEY:
        a, b = _flat(_meta(str(ref))), _flat(_meta(str(new)))
        fields = sorted(k for k in a.keys() | b.keys() if a.get(k, KeyError) != b.get(k, KeyError))
        return f"fields differ: {', '.join(fields[:SHOWN])}" if fields else None
    if key in PATH_KEYS:                          # names first, then dtype and shape
        ref, new = _names(ref), _names(new)
    if ref.dtype != new.dtype:
        return f"dtype {new.dtype} here, {ref.dtype} in the reference run"
    if ref.shape != new.shape:
        return f"shape {new.shape} here, {ref.shape} in the reference run"
    if ref.size == 0:
        return None
    if ref.dtype.kind in "biufc":                  # bit for bit: the same NaNs, the same signed zeros
        same = (np.ascontiguousarray(ref).view(np.uint8).reshape(ref.size, -1)
                == np.ascontiguousarray(new).view(np.uint8).reshape(new.size, -1)).all(axis=1).reshape(ref.shape)
    else:
        same = ref == new
    if np.all(same):
        return None
    first = tuple(int(i) for i in np.argwhere(~np.asarray(same))[0])
    return f"{int((~np.asarray(same)).sum())} of {ref.size} values differ (first at index {first})"


def compare_runs(reference: Path, run: Path) -> list[str]:
    """Every difference between the reference run's NPZ files and this run's; [] when the run reproduces it."""
    out = []
    for rel in sorted(p.relative_to(reference).as_posix() for p in Path(reference).rglob("*.npz")):
        mine = Path(run) / rel
        if not mine.is_file():
            out.append(f"{rel}: missing from this installation's run")
            continue
        with np.load(Path(reference) / rel, allow_pickle=False) as ref, np.load(mine, allow_pickle=False) as new:
            for key in ref.files:
                if key not in new.files:
                    out.append(f"{rel}: {key}: missing from this installation's run")
                    continue
                difference = _array_difference(key, ref[key], new[key])
                if difference:
                    out.append(f"{rel}: {key}: {difference}")
            out += [f"{rel}: {key}: not in the reference run" for key in new.files if key not in ref.files]
    return out


def run_check(training: Path, work: Path, engine="kdic") -> dict:
    """Run the training project into `work/run` with this installation's engine and compare it with the reference
    run. `engine`: the kdic module (default), or a stand-in with `analyse` and `AnalysisSettings` (tests)."""
    training = Path(training)
    report = {"training": str(training), "ok": False, "differences": [], "reference_files": reference_files(training)}
    if not report["reference_files"]:
        return {**report, "status": "no reference run",
                "detail": f"{training / RUN} holds no reference run (the release fills it, D-65a)"}
    if engine == "kdic":
        import kdic as engine  # noqa: PLC0415
    try:
        doc = json.loads((training / "settings.json").read_text(encoding="utf-8"))
        engine.analyse([training / p for p in IMAGES], engine.AnalysisSettings.from_document(doc),
                       out=Path(work) / "run", export=EXPORT)
    except Exception as exc:  # noqa: BLE001  a refusal or a failure is the check's answer, said in words
        return {**report, "status": "run failed", "error": f"{type(exc).__name__}: {exc}"}
    differences = compare_runs(training / RUN, Path(work) / "run")
    return {**report, "ok": not differences, "status": "differs" if differences else "reproduces",
            "differences": differences[:SHOWN], "differences_count": len(differences)}


def text(report: dict) -> str:
    """The check's answer for a person."""
    head = {"reproduces": "training check (installation): OK: this installation reproduces the release's reference "
                          "run exactly (D-65a)",
            "differs": "training check (installation): FAILED: this installation's run differs from the release's "
                       "reference run",
            "no reference run": "training check (installation): not available: this build carries no reference run",
            "run failed": "training check (installation): FAILED: the training run did not complete"}[report["status"]]
    lines = [head, f"training project: {report['training']}"]
    lines += [f"- {d}" for d in report.get("differences", [])]
    lines += [report[k] for k in ("detail", "error") if report.get(k)]
    return "\n".join(lines)
