# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The training project (spec 002 Story 1; FR-004, FR-005, SC-002 as D-65a) on the landed `training\\` folder.

The folder ships with the release (images, known answer, frozen limits, `training_check.py`). The GUI never writes
into it: "Open training project" makes the member's project with a working copy of the images, and "Restore" copies
back any image that changed and resets the suggested settings and ROI. The check is the training lane's frozen rule,
loaded from `training_check.py` (numpy only); the GUI holds no limit value. It passes the whole ROI lattice of the
run, failed points marked (PENDING_FIXES, TRAIN fix round 1), and refuses limits whose sha256 differs from
`FROZEN_SHA256`. Its label: "training check: a teaching aid, not a verification of K-DIC".
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.project import Project

WORK_IMAGES = "training_images"
PROJECT_NAME = "training.kdicproj"
# the windowed kdic-gui.exe prints to PowerShell only through a pipe (Quick Start; lead ruling 80 (c))
VERIFY_INSTALL = 'Check the installation in PowerShell: & "<K-DIC folder>\\kdic-gui.exe" --verify-install | Out-Host'


class TrainingRefused(Exception):
    def __init__(self, refusal: R.ShownRefusal) -> None:
        super().__init__(refusal.text())
        self.refusal = refusal


def _refuse(rule, cause, fix, next_step, subject=None):
    return TrainingRefused(R.own(rule, cause, fix, next_step, subject))


def locate(environ: Mapping[str, str] = os.environ) -> Path:
    """The release's training folder: KDIC_TRAINING_DIR, the frozen bundle's, or the source checkout's."""
    candidates = []
    if environ.get("KDIC_TRAINING_DIR"):
        candidates.append(Path(environ["KDIC_TRAINING_DIR"]))
    if getattr(sys, "frozen", False):
        candidates += [Path(sys.executable).parent / "training", Path(getattr(sys, "_MEIPASS", ".")) / "training"]
    candidates.append(Path(__file__).resolve().parents[6] / "training")
    for c in candidates:
        if (c / "training_check.py").is_file():
            return c
    raise _refuse("the training project ships with the release", "no training folder was found "
                  f"(looked in {', '.join(str(c) for c in candidates)}).", "Reinstall K-DIC, or set KDIC_TRAINING_DIR.",
                  VERIFY_INSTALL, "training")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out[name.strip().lstrip("*")] = digest
    return out


@dataclass(frozen=True)
class TrainingProject:
    root: Path
    images: tuple[Path, ...]
    settings_doc: dict
    limits: dict
    known: dict
    evaluator: object
    changed_files: tuple[str, ...]

    @property
    def label(self) -> str:
        return self.evaluator.LABEL

    def suggested_settings(self, engine):
        return engine.AnalysisSettings.from_document(self.settings_doc)


def _evaluator(root: Path):
    spec = importlib.util.spec_from_file_location("kdic_training_check", root / "training_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(root) -> TrainingProject:
    root = Path(root)
    frozen = _sums(root / "FROZEN_SHA256")
    for name, digest in frozen.items():
        if not (root / name).is_file() or _sha(root / name) != digest:
            raise _refuse("the training limits are frozen and checked by sha256 before every check (SC-002)",
                          f"{name} differs from FROZEN_SHA256.", "Reinstall K-DIC (or unzip a fresh copy); "
                          "the limits are never edited.", VERIFY_INSTALL, name)
    sums = _sums(root / "SHA256SUMS")
    changed = tuple(n for n, d in sums.items() if not (root / n).is_file() or _sha(root / n) != d)
    limits, known = (json.loads((root / n).read_text(encoding="utf-8"))
                     for n in ("limits.json", "truth/known_answer.json"))
    images = tuple(sorted((root / "images").glob("train_*.tif")))
    settings_doc = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    return TrainingProject(root, images, settings_doc, limits, known, _evaluator(root), changed)


# ---------------------------------------------------------------- the member's training project
def open_training(projects_root, *, created_by: dict) -> tuple[Project, TrainingProject]:
    tp = load(locate())
    root = Path(projects_root) / PROJECT_NAME
    proj = Project.open(root) if (root / "project.json").is_file() else Project.create(
        root, kind="training", created_by=created_by)
    work = root / WORK_IMAGES
    work.mkdir(exist_ok=True)
    for src in tp.images:
        if not (work / src.name).exists():
            shutil.copyfile(src, work / src.name)
    _reset_sections(proj, tp)       # opened with the suggested settings and ROI, every time (audit GA-2, GA-3)
    proj.log("open_training", training=str(tp.root))
    return proj, tp


def working_images(proj: Project, tp: TrainingProject) -> list[Path]:
    return [proj.root / WORK_IMAGES / p.name for p in tp.images]


def working_changes(proj: Project, tp: TrainingProject) -> list[str]:
    return [p.name for p, w in zip(tp.images, working_images(proj, tp)) if not w.is_file() or _sha(w) != _sha(p)]


def _reset_sections(proj: Project, tp: TrainingProject) -> None:
    s = tp.settings_doc["settings"]
    proj.doc["roi"] = {"kind": "rectangle", "rect": list(s["roi"]["rect"]), "vertices": []}
    proj.doc["settings"] = tp.settings_doc
    proj.doc["scale"] = None
    proj.save()


def restore(proj: Project, tp: TrainingProject) -> list[str]:
    """Copy back every working image that changed; reset the suggested settings and ROI (FR-004)."""
    changed = working_changes(proj, tp)
    for name in changed:
        shutil.copyfile(tp.root / "images" / name, proj.root / WORK_IMAGES / name)
    _reset_sections(proj, tp)
    proj.log("restore_training", restored=changed)
    return changed


# ---------------------------------------------------------------- the check
@dataclass(frozen=True)
class CheckOutcome:
    applies: bool
    mismatches: tuple[str, ...]
    report: dict | None
    label: str


def check(tp: TrainingProject, result, settings, image_names) -> CheckOutcome:
    """The frozen rule on the whole lattice of a finished training run (images in analysis order)."""
    wanted = [p.name for p in tp.images]
    if list(image_names) != wanted:
        raise _refuse("the training check covers the training images in name order, train_00 as the reference",
                      f"this run analysed {', '.join(image_names)}.", "Open the training project and keep its order.",
                      "Run the training project again.", "order")
    mismatches = tuple(tp.evaluator.settings_mismatches(tp.limits, settings.to_dict()))
    if mismatches:
        return CheckOutcome(False, mismatches, None, tp.label)
    valid = np.asarray(result.valid, dtype=bool)
    frames = {k: (result.x, result.y, result.u[k - 1], result.v[k - 1], valid[k - 1])
              for k in tp.limits["rule"]["frames"]}
    try:
        report = tp.evaluator.check_run(tp.limits, tp.known, frames)
    except ValueError as exc:
        raise TrainingRefused(R.from_engine(f"training check: {exc}")) from None
    return CheckOutcome(True, (), report, tp.label)


def reference_run_status(tp: TrainingProject) -> str:
    slot = tp.root / "reference_run"
    files = [p for p in slot.rglob("*") if p.is_file() and p.name != "README.md"] if slot.is_dir() else []
    if not files:
        return ("Reference run: not yet in this build (the release lane fills it). The installation check, your "
                "run equal to the release's own run, becomes available then.")
    return f"Reference run: {len(files)} files in {slot}."
